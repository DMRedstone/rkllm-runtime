"""RealEngine：ctypes 封装的板端引擎（迁移自旧 cli/rkllm.py，S1）。

迁移要点：
- 保活纪律不变：_keep（引擎寿命缓冲）/ _run_keep（单次推理缓冲）；
- _stream_guard 语义不变：同一引擎并发 stream 显式失败（D15 之外的既有防线）；
- 回调异常永不 unwind 进 C（沿用旧版 _on_result 的防御）；
- D15：增量 UTF-8 解码器兜底多字节汉字被回调切成两块的场景。

多模态（待办事项 §3.2.3/A5）：`stream(images=[...])` 时走
`RKLLM_INPUT_MULTIMODAL`——图片先由 `worker/vision.py` 编码成 float32
embedding，再填 `_MultiModalInput.image`（image_embed / n_image_tokens /
n_image / image_start/end/content / width/height）。embedding 缓冲必须活到
`rkllm_run` 返回，因此挂在 `_run_keep` 上。
"""

from __future__ import annotations

import codecs
import ctypes
import logging
import os
import queue
import sys
import threading

from ..abi import (RKLLMError, RKLLM_INFER_GENERATE, RKLLM_INPUT_PROMPT,
                   describe_rc,
                   RKLLM_RUN_ERROR, RKLLM_RUN_FINISH, RKLLM_RUN_NORMAL,
                   BIG_CORE_PLATFORMS, CPU_MASK_HIGH, CPU_MASK_LOW,
                   MODEL_SUFFIX, _Callback, _InferParam, _Input, _LoraAdapter,
                   _LoraParam, _Param, _PromptCacheParam, _ResultCallback,
                   _SamplingParam, _TokenizerCallback,
                   _EmbedCallback, bind_library, load_library)

STREAM_JOIN_TIMEOUT_S = 60

# /usr/include/rkllm/rkllm.h 的 RKLLMInputType：
#   RKLLM_INPUT_PROMPT=0 / TOKEN=1 / EMBED=2 / MULTIMODAL=3
# abi.py 目前只导出了 PROMPT（多模态结构体已定义但未接线），这里补一个常量，
# 不去改 abi.py 的导出面（修改 abi 属另一条工作线）。
RKLLM_INPUT_MULTIMODAL = 3

# Qwen3.5 图像占位符/标签（与官方 main.cpp 默认一致）；集中定义在 vision.py，
# 免得 engine / conversation 两处漂移。
from .vision import (VISION_CONTENT, VISION_END, VISION_PLACEHOLDER,
                     VISION_START, VisionEncoder, VisionError)

# 请求级采样参数的基线（与 1.3.1-15 及 _Param 的加载默认值一致）。
#
# 为什么必须有这份基线：rkllm 的 sampling_params 是指向结构体的指针，
# 结构体里**每个字段都生效**。旧实现按请求里出现的键新建结构体，没给的
# 字段就是 ctypes 的 0——top_k=0 / top_p=0.0 / repeat_penalty=0.0 全部非法，
# 采样直接崩坏（真机表现为词语重复、`</think>` 标签残留）。
# 正确语义是"请求字段覆盖基线"，不是"重建结构体"。
DEFAULT_SAMPLING = {
    "top_k": 1, "top_p": 0.9, "temperature": 0.8, "repeat_penalty": 1.1,
    "frequency_penalty": 0.0, "presence_penalty": 0.0,
    "mirostat": 0, "mirostat_tau": 5.0, "mirostat_eta": 0.1,
}


def _sanitize_sampling(param: dict) -> None:
    """夹紧非法取值（原地修改）。

    这些不是"用户设了个怪值"，而是结构体默认 0 或客户端传了越界值时必须
    兜住的底线——采样器不接受 top_k<=0 / top_p<=0 / repeat_penalty<1。
    """
    if param["top_k"] is None or param["top_k"] < 1:
        param["top_k"] = DEFAULT_SAMPLING["top_k"]
    if param["top_p"] is None or not (0.0 < param["top_p"] <= 1.0):
        param["top_p"] = DEFAULT_SAMPLING["top_p"]
    if param["temperature"] is None or param["temperature"] < 0:
        param["temperature"] = DEFAULT_SAMPLING["temperature"]
    if param["repeat_penalty"] is None or param["repeat_penalty"] < 1.0:
        param["repeat_penalty"] = DEFAULT_SAMPLING["repeat_penalty"]
    for key in ("frequency_penalty", "presence_penalty"):
        if param[key] is None:
            param[key] = 0.0
    if param["mirostat"] is None:
        param["mirostat"] = 0


def build_sampling(sampling: dict | None) -> dict:
    """请求字段覆盖基线，得到完整的 _SamplingParam 字段集（纯函数，可单测）。"""
    merged = dict(DEFAULT_SAMPLING)
    if sampling:
        merged.update({k: v for k, v in sampling.items()
                       if k in DEFAULT_SAMPLING and v is not None})
    _sanitize_sampling(merged)
    return merged


class _Failure(Exception):
    pass


_END = object()


class RealEngine:
    """ctypes wrapper around a live RKLLM model."""

    def __init__(self, model_path, platform, context_len=4096,
                 max_new_tokens=2048, keep_history=False,
                 threads=4, system_prompt=None, lib_path=None, verbose=False,
                 prompt_cache=None, lora_paths=(),
                 vision_encoder_path="", vision_device="auto",
                 vision_lib=None):
        self.model_path = model_path
        self.model_name = model_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        if self.model_name.endswith(MODEL_SUFFIX):
            self.model_name = self.model_name[:-len(MODEL_SUFFIX)]
        self.context_len = context_len
        self.max_new_tokens = max_new_tokens
        self.keep_history = 1 if keep_history else 0
        # platform=auto 必须解析成实际 SoC：CPU mask 的选择依赖它，
        # 未解析时 "auto" 会落到小核（A55），prefill/解码慢 3-4 倍（真机实测）。
        from ..platform.soc import resolve_platform
        self.platform = resolve_platform(platform)
        self.lib, self.lib_path, self.lib_fingerprint = load_library(lib_path)
        bind_library(self.lib)
        # 2026-11-20 审计：load_loras 里读 self.verbose，但此前只用了构造参数
        # （`if verbose:`），实例属性从未赋值——配置任一 LoRA 时构造期
        # AttributeError 直接导致服务起不来。测试替身手工补了该字段，掩盖了缺陷。
        self.verbose = bool(verbose)

        # 视觉编码器（多模态）：model.vision_encoder_path 非空时在**加载期**
        # 就 init，失败即整个 worker 起不来（不静默降级成"图片被忽略"）。
        # 也让 ready 帧能带上探测到的 n_image_tokens/embed_size 供
        # /v1/capabilities 使用。
        # 顺序很重要：**先 rkllm_init，再 imgenc**（与官方 main.cpp 一致）。
        # 反向顺序会让 rknn 先占住 NPU/DMA 内存，随后 LLM 的 3.5 GB
        # rkllm_init 分配直接失败（板端实测：failed to malloc npu memory,
        # size: 3565158400, errno 14）。真正的初始化在 rkllm_init 之后。
        self.vision_encoder_path = (vision_encoder_path or "").strip()
        self.vision_device = vision_device or "auto"
        self.vision_lib = vision_lib
        self.vision: VisionEncoder | None = None
        self.vision_error: str | None = None
        if self.vision_encoder_path and not os.path.isfile(self.vision_encoder_path):
            raise RKLLMError(
                "视觉编码器模型不存在：%s（model.vision_encoder_path；"
                "留空表示禁用图像输入）" % self.vision_encoder_path)

        self._keep = []            # 引擎寿命缓冲（model path 等）
        self._run_keep = []        # 单次推理缓冲，run 结束即清
        self._sink = None
        self._sink_lock = threading.Lock()
        self._stream_guard = threading.Lock()
        self._last_perf = None
        self._handle = ctypes.c_void_p()
        self._destroyed = False
        # D15：增量解码器——回调可能把多字节字符切在两个 chunk
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        # 前缀缓存（cache.*）：None = 关闭；由 cli 按配置构造后注入
        self.prompt_cache = prompt_cache

        param = _Param()
        param.model_path = model_path.encode("utf-8")
        self._keep.append(param.model_path)
        param.max_context_len = int(context_len)
        param.max_new_tokens = int(max_new_tokens)
        param.n_keep = -1
        # 加载期默认值与请求期基线同源（DEFAULT_SAMPLING），避免两处漂移
        param.top_k = DEFAULT_SAMPLING["top_k"]
        param.top_p = DEFAULT_SAMPLING["top_p"]
        param.temperature = DEFAULT_SAMPLING["temperature"]
        param.repeat_penalty = DEFAULT_SAMPLING["repeat_penalty"]
        param.skip_special_token = True
        param.ignore_eos_token = False
        param.is_async = False
        param.extend_param.base_domain_id = 0
        param.extend_param.embed_flash = 1
        param.extend_param.n_batch = 1
        cpu_count = int(threads) if threads else 4
        base_mask = (CPU_MASK_HIGH if self.platform in BIG_CORE_PLATFORMS
                     else CPU_MASK_LOW)
        candidates = [i for i in range(32) if base_mask & (1 << i)]
        chosen = candidates[:max(1, min(cpu_count, len(candidates)))]
        param.extend_param.enabled_cpus_num = len(chosen)
        param.extend_param.enabled_cpus_mask = sum(1 << i for i in chosen)

        self._callback_type = _ResultCallback(self._on_result)
        callback = _Callback()
        callback.result_callback = self._callback_type
        callback.tokenizer_callback = _TokenizerCallback()
        callback.embed_callback = _EmbedCallback()
        self._callback = callback
        self._param = param

        if self.verbose:
            sys.stderr.write("[rkllm] loading %s with %s\n" % (model_path, self.lib_path))
        code = self.lib.rkllm_init(ctypes.byref(self._handle),
                                   ctypes.byref(param), ctypes.byref(callback))
        if code != 0:
            raise RKLLMError("rkllm_init 失败：%s。常见原因：模型文件不是本 runtime "
                             "版本的有效 .rkllm，或 NPU 内存耗尽。"
                             % describe_rc(code))

        # 多模态视觉编码器：LLM 句柄就绪后再加载（见上面顺序说明）。
        # 失败时先释放刚建好的 LLM 句柄再抛，避免 worker 退出前占着 NPU。
        if self.vision_encoder_path:
            try:
                self.vision = self._open_vision()
            except RKLLMError:
                try:
                    self.lib.rkllm_destroy(self._handle)
                except Exception:           # noqa: BLE001 - 清理失败不掩盖原始错误
                    pass
                self._handle = ctypes.c_void_p()
                self._destroyed = True
                raise

        self._infer = _InferParam()
        ctypes.memset(ctypes.byref(self._infer), 0, ctypes.sizeof(_InferParam))
        self._infer.mode = RKLLM_INFER_GENERATE
        self._infer.keep_history = self.keep_history
        self._infer.max_new_tokens = 0
        # LoRA：handle 级加载，推理时按名字选中（infer_params.lora_params）
        self._lora_params = {}
        self.load_loras(lora_paths)
        self.system_prompt = (system_prompt or "").strip()

    # -- LoRA ---------------------------------------------------------------

    def load_loras(self, paths) -> dict:
        """把 adapter 挂到 handle 上，返回 {名字: _LoraParam}。

        名字取文件名 stem（`domain.rkllm` → `domain`），请求里用 `lora` 字段选。
        三条显性失败路径（都不静默）：
        * runtime 不导出 `rkllm_load_lora`（旧库）→ 报错，让用户在配置里去掉；
        * adapter 文件不存在 → 报错；
        * `rkllm_load_lora` 返回非 0 → 报错并带 code。
        """
        loaded: dict = {}
        paths = [str(p).strip() for p in (paths or []) if str(p).strip()]
        if not paths:
            return loaded
        missing = getattr(self.lib, "rkllm_optional_missing", ())
        if "rkllm_load_lora" in missing:
            raise RKLLMError(
                "当前 librkllmrt.so 不导出 rkllm_load_lora，无法加载 LoRA adapter；"
                "请升级 runtime，或清空 model.lora_paths")
        for path in paths:
            if not os.path.isfile(path):
                raise RKLLMError("LoRA adapter 不存在：%s" % path)
            name = os.path.splitext(os.path.basename(path))[0]
            name_bytes = name.encode("utf-8")
            adapter = _LoraAdapter(lora_adapter_path=path.encode("utf-8"),
                                   lora_adapter_name=name_bytes, scale=1.0)
            code = self.lib.rkllm_load_lora(self._handle,
                                            ctypes.byref(adapter))
            if code != 0:
                raise RKLLMError("rkllm_load_lora(%s) 失败：%s（%s）"
                                 % (name, describe_rc(code), path))
            infer_lora = _LoraParam(lora_adapter_name=name_bytes)
            # 结构体与字节串都要活到推理结束（ctypes 不留引用会被回收）
            self._keep.extend([adapter, adapter.lora_adapter_path,
                               adapter.lora_adapter_name, infer_lora,
                               name_bytes])
            loaded[name] = infer_lora
            if self.verbose:
                sys.stderr.write("[rkllm] LoRA adapter 已加载：%s\n" % name)
        self._lora_params.update(loaded)      # 推理时按名字查这张表
        return loaded

    @property
    def loras(self) -> tuple:
        return tuple(self._lora_params)

    # -- 视觉编码器（多模态）--------------------------------------------------

    def _open_vision(self) -> "VisionEncoder":
        try:
            return VisionEncoder(self.vision_encoder_path,
                                 device=self.vision_device,
                                 lib_path=self.vision_lib)
        except VisionError as exc:
            raise RKLLMError(
                "视觉编码器初始化失败（model.vision_encoder_path=%s，"
                "model.vision_device=%s）：%s"
                % (self.vision_encoder_path, self.vision_device, exc)) from exc

    def vision_info(self) -> dict | None:
        """探测到的视觉模型尺寸（写入 worker ready 帧 → /v1/capabilities）。"""
        if self.vision is None:
            return None
        info = self.vision.describe()
        info.pop("cache_entries", None)
        info.pop("encodes", None)
        return info

    def _encode_images(self, images, prompt: str) -> tuple[list[bytes], dict]:
        """把图片路径编码成 float32 bytes 列表；同时校验占位符数量 + 预算。

        返回 (embeds, meta)。任一图片失败抛 RKLLMError（请求级错误，worker
        进程本身仍健康，supervisor 转 503 而不是重启）。

        context 预算：服务端（agent/pipeline.py）只能按文本估算 token；image
        token 数只有加载 .rknn 后才知道，所以在这里用真实 n_image_tokens 复核
        ——prompt+max_new_tokens+image 超 context 时 rkllm_run 只会返回含义
        模糊的 -1，先给出可读错误。
        """
        if self.vision is None:
            raise RKLLMError(
                "收到图像输入，但视觉编码器未启用：请配置 "
                "model.vision_encoder_path 指向与 .rkllm 配对的 .rknn")
        placeholders = prompt.count(VISION_PLACEHOLDER)
        if placeholders != len(images):
            raise RKLLMError(
                "图像占位符数量不匹配：prompt 里 %d 个 %s，请求携带 %d 张图"
                % (placeholders, VISION_PLACEHOLDER, len(images)))
        meta = self.vision.meta.as_dict()
        image_tokens = int(meta["n_image_tokens"]) * len(images)
        if self.context_len:
            # 与 agent/tokens.py 同口径的保守估算（bytes/3），margin 64。
            est_text_tokens = max(1, len(prompt.encode("utf-8")) // 3)
            reserved = int(self.max_new_tokens or 0)
            if est_text_tokens + image_tokens + reserved + 64 > self.context_len:
                raise RKLLMError(
                    "多模态输入超出 context：文本约 %d + 图像 %d 张×%d = %d "
                    "tokens，加 max_new_tokens %d 超过 max_context_len %d；"
                    "请调大 model.context 或减少图片/max_tokens"
                    % (est_text_tokens, len(images), meta["n_image_tokens"],
                       image_tokens, reserved, self.context_len))
        embeds = []
        for path in images:
            try:
                embeds.append(self.vision.encode(path))
            except VisionError as exc:
                raise RKLLMError("图像编码失败：%s" % exc) from exc
        return embeds, meta

    def _fill_multimodal(self, rkllm_input, prompt_bytes: bytes,
                         embeds: list[bytes], meta: dict) -> list:
        """填 `_MultiModalInput`（A5），返回需保活到 rkllm_run 返回的对象列表。

        RKLLMImageInput 语义（/usr/include/rkllm/rkllm.h）：
          image_embed       n_image * n_image_tokens * embed_size * n_output 个 float
          n_image_tokens    每张图的 token 数
          n_image           图片数
          image_start/end/content：运行时把 prompt 里的 <image> 展开成
                            start + content×n_tokens + end
        """
        n_tokens = int(meta["n_image_tokens"])
        embed_size = int(meta["embed_size"])
        n_output = int(meta["n_output"])
        per_image = n_tokens * embed_size * n_output
        total = per_image * len(embeds)
        buffer = (ctypes.c_float * total)()
        for index, data in enumerate(embeds):
            if len(data) != per_image * 4:
                raise RKLLMError(
                    "图像编码结果尺寸异常：第 %d 张 %d 字节，期望 %d 字节"
                    % (index, len(data), per_image * 4))
            ctypes.memmove(ctypes.byref(buffer, index * per_image * 4),
                           data, len(data))

        start = VISION_START.encode("utf-8")
        end = VISION_END.encode("utf-8")
        content = VISION_CONTENT.encode("utf-8")
        rkllm_input.input_type = RKLLM_INPUT_MULTIMODAL
        rkllm_input.multimodal_input.prompt = prompt_bytes
        image = rkllm_input.multimodal_input.image
        image.image_embed = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_float))
        image.n_image_tokens = ctypes.c_size_t(n_tokens)
        image.n_image = ctypes.c_size_t(len(embeds))
        image.image_start = start
        image.image_end = end
        image.image_content = content
        image.image_width = ctypes.c_size_t(int(meta["model_width"]))
        image.image_height = ctypes.c_size_t(int(meta["model_height"]))
        # 缓冲/字节串/输入结构都必须活到 rkllm_run 返回（ctypes 不持有引用）
        return [prompt_bytes, buffer, start, end, content, rkllm_input]

    # -- 回调（绝不 unwind 进 C）--------------------------------------------

    def _on_result(self, result, userdata, state):
        sink = self._sink
        try:
            if state == RKLLM_RUN_NORMAL:
                chunk = result.contents.text
                if chunk and sink is not None:
                    text = self._decoder.decode(chunk)
                    if text:
                        sink.put(text)
            elif state == RKLLM_RUN_FINISH:
                try:
                    perf = result.contents.perf
                    self._last_perf = (int(perf.prefill_tokens),
                                       int(perf.generate_tokens))
                except Exception:
                    pass
            elif state == RKLLM_RUN_ERROR:
                if sink is not None:
                    sink.put(_Failure("the runtime reported RKLLM_RUN_ERROR"))
        except Exception:
            if sink is not None:
                try:
                    sink.put(_Failure("callback failure"))
                except Exception:
                    pass
        return 0

    # -- 推理 ----------------------------------------------------------------

    def stream(self, prompt, role="user", enable_thinking=False,
               sampling=None, max_new_tokens=None, cache_hint=True, lora=None,
               images=None):
        """产出文本片段。同一引擎并发调用显式失败（_stream_guard）。

        前缀缓存（cache.*）在这里决策：命中则让 runtime 加载缓存、只算新增
        部分；未命中则本次推理后保存。若加载失败（缓存文件损坏或语义不兼容）
        且尚未吐出任何 token，则清槽重试一次不带缓存的推理——缓存只能是加速
        器，不能成为可用性的单点。

        `images`：图片路径列表（A5）。非空时走 RKLLM_INPUT_MULTIMODAL，
        不读写 prompt 前缀缓存（图像 embedding 无法用文本前缀复用，且缓存
        文件会因 image token 占位膨胀）。
        """
        if self._destroyed:
            raise RKLLMError("engine already destroyed")
        images = list(images or ())
        lora_name = (lora or "").strip() or None
        if lora_name is not None and lora_name not in self._lora_params:
            # 显性拒绝：配了不存在的 adapter 就报错，不要静默按基座模型跑
            raise RKLLMError(
                "未知 LoRA adapter: %s（已加载：%s）"
                % (lora_name, ", ".join(self._lora_params) or "无"))
        if not self._stream_guard.acquire(blocking=False):
            raise RKLLMError("concurrent stream() calls on one engine are not supported")
        try:
            if self.system_prompt:
                prompt = "%s\n\n%s" % (self.system_prompt, prompt)
            cache_path, save = (None, 0)
            # cache_hint：只有"后续还会以这段 prompt 为前缀"的请求才值得存缓存。
            # 单轮请求（messages 只有一条）存了也不会命中——实测 35 次单轮请求
            # 每次写 185 MB 缓存文件，纯属 I/O 浪费与存储磨损。
            # 多模态请求一律不碰缓存（图像 token 不走文本前缀）。
            if self.prompt_cache is not None and cache_hint and not images:
                cache_path, save = self.prompt_cache.prepare(prompt)
            recovered = False
            while True:
                produced = False
                try:
                    for item in self._stream_once(
                            prompt, role, enable_thinking, sampling,
                            max_new_tokens, cache_path, save, lora_name,
                            images=images):
                        produced = True
                        yield item
                    break
                except RKLLMError:
                    # 缓存加载失败（rkllm_run -1 / 内部码 10000）：实测换 save=1
                    # 重跑仍失败——失败后运行时状态已脏，唯一可靠出路是
                    # **完全不带缓存**干净重跑，并熔断本进程的缓存功能。
                    # 若重跑也失败（状态确实坏了），向上抛由 supervisor 重启。
                    if (not produced and cache_path is not None
                            and not recovered and self.prompt_cache is not None):
                        recovered = True
                        self.prompt_cache.invalidate()
                        self.prompt_cache.disable()
                        cache_path, save = None, 0
                        continue
                    raise
            if self.prompt_cache is not None and cache_path:
                self.prompt_cache.commit(prompt)
        finally:
            self._stream_guard.release()

    def _stream_once(self, prompt, role, enable_thinking, sampling,
                     max_new_tokens, cache_path=None, save=0, lora=None,
                     images=None):
        """一次完整推理尝试；并发锁与缓存命中判断由 stream() 负责。"""
        self._last_perf = None
        self._decoder.reset()
        # 多模态：编码必须在启动推理线程/设置 sink 之前完成——编码失败直接抛
        # RKLLMError，不留下一个悬空的 _sink（否则下一次推理的回调会串流）。
        embeds = None
        vision_meta = None
        if images:
            embeds, vision_meta = self._encode_images(images, prompt)
        sink = queue.Queue()
        with self._sink_lock:
            self._sink = sink

        rkllm_input = _Input()
        role_bytes = role.encode("utf-8")
        rkllm_input.role = role_bytes
        rkllm_input.enable_thinking = bool(enable_thinking)
        encoded = prompt.encode("utf-8")
        if embeds:
            run_keep = self._fill_multimodal(rkllm_input, encoded, embeds,
                                             vision_meta)
        else:
            rkllm_input.input_type = RKLLM_INPUT_PROMPT
            rkllm_input.prompt_input = encoded
            run_keep = [role_bytes, encoded]
        self._run_keep = run_keep                 # 保活到 run 返回

        sampling_ptr = None
        run_sampling = None
        if sampling is not None:
            run_sampling = _SamplingParam(**build_sampling(sampling))
            sampling_ptr = ctypes.pointer(run_sampling)
        self._infer.sampling_params = sampling_ptr
        # LoRA 选择：每次推理显式设置（None = 不挂 adapter），避免上一次的选择泄漏
        lora_param = self._lora_params.get(lora) if lora else None
        self._infer.lora_params = (ctypes.pointer(lora_param)
                                   if lora_param is not None else None)
        self._infer.max_new_tokens = int(max_new_tokens) if max_new_tokens else 0

        # 前缀缓存指针：结构体与路径 bytes 都必须活到 rkllm_run 返回
        cache_param = None
        if cache_path:
            cache_bytes = cache_path.encode("utf-8")
            cache_param = _PromptCacheParam(int(save), cache_bytes)
            self._run_keep.append(cache_bytes)
            self._infer.prompt_cache_params = ctypes.pointer(cache_param)
        else:
            self._infer.prompt_cache_params = None

        def runner():
            try:
                code = self.lib.rkllm_run(self._handle, ctypes.byref(rkllm_input),
                                          ctypes.byref(self._infer), None)
                if code != 0:
                    sink.put(_Failure("rkllm_run 失败：%s" % describe_rc(code)))
            except Exception as exc:
                sink.put(_Failure("inference crashed: %s" % exc))
            finally:
                sink.put(_END)

        # P2-4（设计决定，非缺陷）：单 NPU 单槽串行，同一时刻只有一个推理线程，
        # 每次推理新建线程的开销可忽略（生命周期 <= 单次请求）；不引入线程池，
        # 以免引入跨请求的线程状态与关闭语义，收益不抵复杂度。
        thread = threading.Thread(target=runner, name="rkllm-infer", daemon=True)
        thread.start()
        try:
            while True:
                item = sink.get()
                if item is _END:
                    break
                if isinstance(item, _Failure):
                    raise RKLLMError(str(item))
                yield item
        finally:
            timed_out = False
            try:
                thread.join(timeout=STREAM_JOIN_TIMEOUT_S)
            except Exception:
                timed_out = True
                self._destroyed = True
            if thread.is_alive():
                timed_out = True
                self._destroyed = True
                try:
                    sys.stderr.write(
                        "[rkllm] inference thread did not exit within %ds; "
                        "marking the engine unusable\n"
                        % STREAM_JOIN_TIMEOUT_S)
                    sys.stderr.flush()
                except (OSError, ValueError):
                    pass
            with self._sink_lock:
                self._sink = None
            if not timed_out:
                # 正常收尾：线程已退出，缓冲与指针可安全释放
                self._run_keep = []
                self._infer.sampling_params = None
                self._infer.prompt_cache_params = None
                self._infer.max_new_tokens = 0
            # P1-6：超时/线程仍存活时，prompt_input 的唯一强引用在 _run_keep，
            # 采样/缓存 ctypes 指针也仍被 rkllm_run 使用——此时一律不清理，
            # 避免 use-after-free；引擎已标记 destroyed，进程退出时统一释放。

    def last_perf(self):
        return self._last_perf

    def abort(self):
        try:
            return self.lib.rkllm_abort(self._handle)
        except Exception as exc:
            logging.getLogger(__name__).warning("abort failed: %r", exc)
            return None

    def destroy(self):
        if self._destroyed:
            return
        self._destroyed = True
        # 视觉编码器先释放（rknn 上下文与 librkllmrt 句柄互不依赖，但先放
        # 小的一方，崩溃时至少 LLM 侧还能被 supervisor 感知）
        vision, self.vision = self.vision, None
        if vision is not None:
            try:
                vision.close()
            except Exception as exc:      # noqa: BLE001 - 释放失败只记录
                logging.getLogger(__name__).warning(
                    "vision encoder close failed: %r", exc)
        try:
            self.lib.rkllm_destroy(self._handle)
        except Exception:
            pass
