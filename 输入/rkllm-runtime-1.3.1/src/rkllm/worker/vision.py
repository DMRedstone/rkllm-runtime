"""视觉编码器薄封装：ctypes 调 libimgenc.so（待办事项 §3.2.3/A3）。

本模块**不做任何像素运算**：预处理（BGR→RGB / expand2square / resize）与
rknn 推理全部在 C++ 侧（`输入/rkllm-runtime-1.3.1/vision/`），这里只负责：

- 定位并加载 `libimgenc.so`（deb 装在 /usr/lib/rkllm-runtime/；开发机可用
  仓库 `工具/prebuilt/libimgenc.so`；测试可注入假库）；
- ctypes 句柄生命周期（init → encode → release）与线程串行化；
- 把 C 返回的 float32 缓冲转成 bytes（worker 侧再交给 rkllm 的
  `_ImageInput.image_embed`，见 worker/engine.py）；
- 小容量 LRU 复用：多轮对话里同一张图不必重复编码（编码 ≈2s/张，实测
  RK3588 + Qwen3.5-4B vision，见 audit/mm_vision.md）。

C ABI 见 `输入/rkllm-runtime-1.3.1/vision/rkllm_vision_api.h`。
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

__all__ = ["VisionError", "VisionMeta", "VisionEncoder", "load_library",
           "find_library", "library_candidates", "device_to_core_num",
           "describe_error", "encode_image", "probe", "LIB_NAME",
           "ABI_VERSION", "VISION_START", "VISION_END", "VISION_CONTENT"]

log = logging.getLogger("rkllm.worker.vision")

LIB_NAME = "libimgenc.so"
ABI_VERSION = 1

# Qwen3.5 系列的图像占位符与运行时标签（与官方 main.cpp 默认值一致）。
# prompt 里出现的是占位符 <image>；RKLLM runtime 按 image_start/content/end
# 把它展开成 n_image_tokens 个 image_content。其它模型族（Gemma4 等）标签不同，
# 需要换模型时改这里；当前板端只有 Qwen3.5-4B 配对资产。
VISION_PLACEHOLDER = "<image>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
VISION_CONTENT = "<|image_pad|>"

# 单张图 embedding ≈ 1.9 MiB（196 tokens × 2560 × 4B），与 frames.MAX_FRAME_BYTES
# 的关系见 frames.py：embedding 不穿帧，走「worker 内部编码 + 图片路径入帧」。
CACHE_ENTRIES = 4

ERRORS = {
    0: "成功",
    -1: "入参非法（模型路径/图片路径/缓冲区）",
    -2: "视觉编码器初始化失败（.rknn 无效、与 librknnrt 版本不匹配或 NPU 不可用）",
    -3: "图片解码失败（文件不存在或不是可解码图片）",
    -4: "输出缓冲区不足",
    -5: "NPU 推理失败（rknn_run / rknn_inputs_set / rknn_outputs_get）",
    -6: "视觉编码器句柄非法（或 libimgenc.so ABI 版本不匹配）",
}


class VisionError(Exception):
    """libimgenc 调用失败（带返回码；文案可直接给客户端看）。"""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


def describe_error(code: int) -> str:
    reason = ERRORS.get(code)
    return "libimgenc 返回 %d（%s）" % (code, reason) if reason else \
        "libimgenc 返回 %d" % code


def device_to_core_num(device) -> int:
    """配置 model.vision_device（auto/1/2/3）→ C 侧 core_num。

    上游语义：1 = 单核（RKNN_NPU_CORE_AUTO）、2 = CORE_0_1、3 = CORE_0_1_2，
    其他值也等价 AUTO。配置层已把取值限制为 auto/1/2/3，这里只做转换与兜底。
    """
    if device is None:
        return 1
    text = str(device).strip().lower()
    if not text or text == "auto":
        return 1
    try:
        value = int(text)
    except ValueError as exc:
        raise VisionError(
            "model.vision_device 非法：%r（可选 auto/1/2/3）" % (device,)) from exc
    if value < 1 or value > 3:
        raise VisionError(
            "model.vision_device 非法：%r（可选 auto/1/2/3）" % (device,))
    return value


def _repo_prebuilt_candidate() -> str:
    """开发态候选：<repo>/工具/prebuilt/libimgenc.so（源码运行时）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    # src/rkllm/worker/vision.py → 上溯 3 层到 <repo>/输入/rkllm-runtime-1.3.1，
    # 再上溯 2 层到 <repo>；装到 /usr/lib/rkllm/current 时该路径不存在（无副作用）。
    package = os.path.dirname(os.path.dirname(os.path.dirname(here)))
    repo = os.path.dirname(os.path.dirname(package))
    return os.path.join(repo, "工具", "prebuilt", LIB_NAME)


def library_candidates(lib_path: str | None = None) -> list[str]:
    """按优先级列出候选 .so 路径（去重，保持顺序）。"""
    candidates: list[str] = []
    env = os.environ.get("RKLLM_VISION_LIB")
    for item in (lib_path, env, "/usr/lib/rkllm-runtime/" + LIB_NAME,
                 "/usr/lib/aarch64-linux-gnu/" + LIB_NAME,
                 "/usr/local/lib/" + LIB_NAME, _repo_prebuilt_candidate()):
        if item and item not in candidates:
            candidates.append(item)
    return candidates


def find_library(lib_path: str | None = None) -> str | None:
    for candidate in library_candidates(lib_path):
        if os.path.isfile(candidate):
            return candidate
    return None


def load_library(lib_path: str | None = None):
    """加载并绑定 libimgenc.so；找不到/ABI 不符时抛 VisionError（显式失败）。"""
    path = find_library(lib_path)
    if path is None:
        raise VisionError(
            "找不到 %s（候选：%s）。构建：工具/编译工具链/build_imgenc.sh；"
            "或设置 RKLLM_VISION_LIB。"
            % (LIB_NAME, ", ".join(library_candidates(lib_path))))
    try:
        lib = ctypes.CDLL(path)
    except OSError as exc:
        raise VisionError("加载 %s 失败：%s" % (path, exc)) from exc
    try:
        lib.rkllm_vision_abi_version.restype = ctypes.c_int
        lib.rkllm_vision_build_info.restype = ctypes.c_char_p
        lib.rkllm_vision_init.restype = ctypes.c_void_p
        lib.rkllm_vision_init.argtypes = [
            ctypes.c_char_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int)]
        lib.rkllm_vision_encode_handle.restype = ctypes.c_int
        lib.rkllm_vision_encode_handle.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        lib.rkllm_vision_release.restype = None
        lib.rkllm_vision_release.argtypes = [ctypes.c_void_p]
        lib.rkllm_vision_encode.restype = ctypes.c_int
        lib.rkllm_vision_encode.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    except AttributeError as exc:
        raise VisionError(
            "%s 缺少 rkllm_vision_* 导出（不是本项目构建的视觉编码器？）：%s"
            % (path, exc)) from exc
    abi = int(lib.rkllm_vision_abi_version())
    if abi != ABI_VERSION:
        raise VisionError(
            "%s ABI 版本 %d != 期望 %d（.so 与 Python 封装不同源，请重跑 "
            "工具/编译工具链/build_imgenc.sh）" % (path, abi, ABI_VERSION))
    lib.rkllm_vision_lib_path = path
    try:
        build = lib.rkllm_vision_build_info()
        lib.rkllm_vision_build = build.decode("utf-8", "replace") if build else ""
    except Exception:                          # noqa: BLE001 - 诊断信息可选
        lib.rkllm_vision_build = ""
    log.info("已加载视觉编码器 %s（%s）", path, lib.rkllm_vision_build or "?")
    return lib


@dataclass(frozen=True)
class VisionMeta:
    """一次 init 探测到的模型尺寸（A3 的 model_width/height/n_tokens/embed）。"""

    n_tokens: int
    embed_size: int
    n_output: int
    model_width: int
    model_height: int
    model_channel: int

    @property
    def total_floats(self) -> int:
        return self.n_tokens * self.embed_size * self.n_output

    @property
    def total_bytes(self) -> int:
        return self.total_floats * 4

    def as_dict(self) -> dict:
        return {"n_image_tokens": self.n_tokens, "embed_size": self.embed_size,
                "n_output": self.n_output, "model_width": self.model_width,
                "model_height": self.model_height,
                "model_channel": self.model_channel,
                "embed_bytes": self.total_bytes}


class VisionEncoder:
    """rknn 视觉编码器句柄（一个实例 = 一份常驻 NPU 上下文）。

    线程安全：worker 单推理线程串行调用，这里仍加锁——`/v1/capabilities`
    探测与测试可能并发；rknn 上下文本身不可重入。
    """

    def __init__(self, model_path: str, device="auto", lib_path: str | None = None):
        if not model_path:
            raise VisionError("视觉编码器模型路径为空（model.vision_encoder_path）")
        self.model_path = model_path
        self.device = device
        self.core_num = device_to_core_num(device)
        self.lib = load_library(lib_path)
        self.lib_path = getattr(self.lib, "rkllm_vision_lib_path", lib_path)
        self._lock = threading.Lock()
        self._handle = ctypes.c_void_p()
        self._cache: "OrderedDict[tuple, bytes]" = OrderedDict()
        self._closed = False
        self.last_load_s: float | None = None
        self.last_encode_s: float | None = None
        self.encode_count = 0

        n_tokens = ctypes.c_size_t()
        embed = ctypes.c_size_t()
        n_output = ctypes.c_size_t()
        width = ctypes.c_int()
        height = ctypes.c_int()
        channel = ctypes.c_int()
        started = time.monotonic()
        handle = self.lib.rkllm_vision_init(
            model_path.encode("utf-8"), self.core_num,
            ctypes.byref(n_tokens), ctypes.byref(embed),
            ctypes.byref(n_output), ctypes.byref(width),
            ctypes.byref(height), ctypes.byref(channel))
        self.last_load_s = time.monotonic() - started
        if not handle:
            raise VisionError(
                "视觉编码器初始化失败：%s。可能原因："
                "① .rknn 与 .rkllm 不是同平台/同批次；② librknnrt.so 版本不匹配；"
                "③ NPU 地址空间不足——RK3588 的 RKNPU IOMMU 地址空间约 4 GiB，"
                "4B LLM 权重已占 ~3.3 GiB，同一时刻再加载视觉塔会分配失败"
                "（板端 dmesg 报 `failed to allocate IOVA: -12` / "
                "`rknpu_gem_get_pages: dma map ... fail`）。8G 板实测该模型对"
                "无法共存，详见 audit/mm_vision.md。" % model_path)
        self._handle = ctypes.c_void_p(handle)
        self.meta = VisionMeta(n_tokens=int(n_tokens.value),
                               embed_size=int(embed.value),
                               n_output=int(n_output.value),
                               model_width=int(width.value),
                               model_height=int(height.value),
                               model_channel=int(channel.value))
        log.info("视觉编码器就绪：%s（%s，n_tokens=%d，embed=%d，n_output=%d，"
                 "输入 %dx%dx%d，加载 %.2fs）",
                 model_path, self.lib_path, self.meta.n_tokens,
                 self.meta.embed_size, self.meta.n_output,
                 self.meta.model_width, self.meta.model_height,
                 self.meta.model_channel, self.last_load_s)

    # -- 编码 ---------------------------------------------------------------

    def _cache_key(self, image_path: str):
        try:
            st = os.stat(image_path)
        except OSError:
            return None
        return (os.path.realpath(image_path), st.st_mtime_ns, st.st_size)

    def encode(self, image_path: str, *, use_cache: bool = True) -> bytes:
        """编码一张图 → float32 little-endian 字节串（长度 = total_floats*4）。

        失败抛 VisionError；同一路径+mtime 的图命中 LRU（避免多轮重复编码）。
        """
        if self._closed:
            raise VisionError("视觉编码器已释放")
        if not image_path:
            raise VisionError("图片路径为空")
        key = self._cache_key(image_path) if use_cache else None
        with self._lock:
            if key is not None and key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            total = self.meta.total_floats
            buffer = (ctypes.c_float * total)()
            n_tokens = ctypes.c_size_t()
            embed = ctypes.c_size_t()
            n_output = ctypes.c_size_t()
            started = time.monotonic()
            ret = self.lib.rkllm_vision_encode_handle(
                self._handle, str(image_path).encode("utf-8"), buffer,
                ctypes.c_size_t(total), ctypes.byref(n_tokens),
                ctypes.byref(embed), ctypes.byref(n_output))
            self.last_encode_s = time.monotonic() - started
            if ret != 0:
                raise VisionError(
                    "%s：%s" % (describe_error(int(ret)), image_path), int(ret))
            if int(n_tokens.value) != self.meta.n_tokens or \
                    int(embed.value) != self.meta.embed_size or \
                    int(n_output.value) != self.meta.n_output:
                raise VisionError(
                    "编码器回传尺寸与 init 不一致：init=(%d,%d,%d) now=(%d,%d,%d)"
                    % (self.meta.n_tokens, self.meta.embed_size,
                       self.meta.n_output, n_tokens.value, embed.value,
                       n_output.value))
            data = bytes(buffer)
            self.encode_count += 1
            if key is not None:
                self._cache[key] = data
                while len(self._cache) > CACHE_ENTRIES:
                    self._cache.popitem(last=False)
            return data

    # -- 生命周期 -----------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.lib.rkllm_vision_release(self._handle)
        except Exception as exc:               # noqa: BLE001 - 释放失败只记录
            log.warning("rkllm_vision_release 失败：%r", exc)
        self._handle = ctypes.c_void_p()
        self._cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:                      # noqa: BLE001 - 析构不抛
            pass

    def describe(self) -> dict:
        info = self.meta.as_dict()
        info.update({"model": self.model_path, "device": str(self.device),
                     "lib": self.lib_path,
                     "load_s": round(self.last_load_s or 0.0, 3),
                     "last_encode_s": round(self.last_encode_s or 0.0, 3),
                     "encodes": self.encode_count,
                     "cache_entries": len(self._cache)})
        return info


def encode_image(model_path: str, image_path: str, device="auto",
                 lib_path: str | None = None) -> tuple[bytes, VisionMeta]:
    """一次性编码（测试 / 命令行用；常驻场景请用 VisionEncoder 复用上下文）。"""
    encoder = VisionEncoder(model_path, device=device, lib_path=lib_path)
    try:
        return encoder.encode(image_path, use_cache=False), encoder.meta
    finally:
        encoder.close()


def probe(model_path: str, device="auto", lib_path: str | None = None) -> VisionMeta:
    """只探测模型尺寸（会加载一次 .rknn，约 3s）。"""
    encoder = VisionEncoder(model_path, device=device, lib_path=lib_path)
    try:
        return encoder.meta
    finally:
        encoder.close()
