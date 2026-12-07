"""OpenAI 兼容能力三档表 —— 单一事实源（改造设计 §4.4 / §7，需求 G5/F11）。

三档定义：
- native      语义与 OpenAI 一致，参数真实生效
- emulated    尽力实现，行为可验证但非等价（提示词/校验/重试），响应头标注
- unsupported 返回 400 + code:"unsupported_parameter"（reject 策略）或
              忽略并写 X-RKLLM-Unsupported 头（warn 策略）
- ignored     新 SDK 默认字段，记录但不生效，不 400（否则会打挂客户端）

任何能力变化只改本文件；/v1/capabilities、启动日志摘要、文档支持矩阵、
请求参数检查全部由此渲染。request_params() 是 HTTP 层参数检查的唯一入口。
"""

from __future__ import annotations

from typing import Any

__all__ = ["CAPS", "capabilities", "endpoint_tier", "param_tier",
           "check_request_params", "reject_message", "JSON_OBJECT_SCHEMA"]

# ---------------------------------------------------------------------------
# 端点三档
# ---------------------------------------------------------------------------

ENDPOINTS: dict[str, str] = {
    "chat.completions": "native",
    # 多模态（待办事项 §3.2.3/A6）：内容 part 支持 text + image_url；image_url
    # 只收 data URI / 裸 base64 / 板端本地路径，远程 http(s) 不代抓（见
    # UNSUPPORTED_PARAMS 的 image_url.remote）。视觉能力还取决于
    # model.vision_encoder_path：未配置时 capabilities(cfg) 动态降为
    # unsupported（静态表按"已配置"的目标态渲染）。
    "completions": "native",          # 薄封装：prompt 直喂 runtime
    "responses": "emulated",          # 翻译层：Responses -> Chat（02 §4）
    "models": "native",               # 单模型；models/{id} 返回同一对象
    "embeddings": "unsupported",      # 仅当配置 embedding 模型才可用，不假装支持
    "messages(anthropic)": "unsupported",
    "moderations": "unsupported",     # 有根路径别名（双前缀挂载），故必须显式 501 而非 404
    # 语音转写（待办事项 §3.3/B4）：wav 走 sherpa-onnx + SenseVoice 的 CPU
    # 子进程；asr.enabled=false 时由 capabilities(cfg) 动态降为 unsupported
    # （静态表按默认 true 的目标态渲染）。
    "audio.transcriptions": "native",
    "audio.transcriptions.jobs": "native",
    "health": "native",               # 非标准扩展
    "ready": "native",
    "metrics": "native",
    "capabilities": "native",         # 本项目自定扩展
    "reset": "native",
    "admin.models": "native",         # 只读：当前模型 + 搜索目录里的 .rkllm
}

# ---------------------------------------------------------------------------
# 参数四档（native / emulated / ignored / unsupported）
# ---------------------------------------------------------------------------

NATIVE_PARAMS: tuple[str, ...] = (
    "model", "messages", "stream", "stream_options", "stop",
    "max_tokens", "max_completion_tokens",
    "temperature", "top_p", "top_k", "repeat_penalty",
    "presence_penalty", "frequency_penalty",
    "enable_thinking",
    # 多模态 §3.2.3/A6：messages[].content 的 part 级参数。native 仅指
    # data URI/裸 base64/本地路径；远程抓取是 image_url.remote（unsupported）。
    "image_url",
)

EMULATED_PARAMS: tuple[str, ...] = (
    # reasoning_effort 只有 none/非 none 两档语义（runtime 仅 enable_thinking
    # 布尔开关），low/medium/high 行为完全相同——标 native 属名不副实
    # （2026-11-20 审计）。
    "reasoning_effort",
    "tools", "tool_choice",
    "response_format.json_object", "response_format.json_schema",
)

IGNORED_PARAMS: tuple[str, ...] = (
    "user", "metadata", "store", "service_tier", "verbosity",
)

UNSUPPORTED_PARAMS: tuple[str, ...] = (
    "n>1", "seed", "logprobs", "top_logprobs", "logit_bias",
    "modalities", "audio", "prediction",
    # 多模态 §3.2.3/A6：image_url 本身 native（data URI/base64/本地路径），
    # 但远程 http(s) 由服务端代抓不实现——SSRF 面 + 板端网络不可控；请求在
    # server/schemas.py 里就 400，不落到 worker。
    "image_url.remote",
    # P2-1：此前标 emulated 但没有任何实现——`parallel_tool_calls=false` 的
    # "最多一个工具调用"语义无法保证（模型可能一次吐出多个），`true` 也没有
    # 额外的并行保证。按诚实原则降级为 unsupported（warn 策略只写响应头，
    # reject 策略 400），不再让它冒充已实现能力。
    "parallel_tool_calls",
)

# json_object 的校验口径（与 OpenAI 一致：必须是一个 JSON 对象，不是任意值）。
JSON_OBJECT_SCHEMA: dict[str, Any] = {"type": "object"}

_PARAM_TIER: dict[str, str] = {
    **{p: "native" for p in NATIVE_PARAMS},
    **{p: "emulated" for p in EMULATED_PARAMS},
    **{p: "ignored" for p in IGNORED_PARAMS},
    **{p: "unsupported" for p in UNSUPPORTED_PARAMS},
}

# ---------------------------------------------------------------------------
# 运行时上限（按档位默认值可被 config 覆盖；此处为 schema 兜底值）
# ---------------------------------------------------------------------------

LIMITS: dict[str, Any] = {
    "context_len": 4096,
    "max_output": 2048,
    "concurrency": 1,
    "queue": 32,
    "request_timeout_s": 900,
    # 多模态口径（待办事项 §3.2.3/A6 / §3.3/B6）：告诉客户端"能收什么、
    # 多长、图会花多少 token"，避免把远程 URL 或超长音频当成功发进来。
    # 视觉解码只承诺这几种容器格式（OpenCV 静态链接可解的常见集合）。
    "image_formats": ["png", "jpeg", "webp", "bmp"],
    # 一期只承诺 wav（标准库 wave 解码）；其他格式要 ffmpeg，缺失时明确报错。
    "audio_formats": ["wav"],
    # 请求 response_format 支持（verbose_json/srt/vtt 带 VAD 段级时间戳）
    "audio_response_formats": ["json", "text", "verbose_json", "srt", "vtt"],
    "audio_timestamp_source": "silero_vad_segments",
    "audio_job_chunk_seconds": 60,
    "audio_job_overlap_s": 1.0,
    # 与 asr.max_seconds 默认值同源；实际生效值由 /v1/capabilities 按配置覆盖。
    "audio_max_seconds": 60,
    # 编码器探测值：0 = 尚未探测/未启用视觉。真实值（随 .rknn 模型而变，
    # 写死会误导客户端）由 worker/vision.py 探测后回填到 /v1/capabilities。
    "n_image_tokens": 0,
    "embed_size": 0,
}

NOTES: dict[str, str] = {
    # 硬件现实而非缺陷：RK3588 只有一个 NPU 上下文，请求必然串行（limits.
    # concurrency=1）。写进能力表 + 503 文案，避免客户端误判为可并行。
    "concurrency": "single NPU context: requests are serialized; concurrent "
                   "requests are queued (queue.max_wait) or rejected with 503",
    "json_schema": "prompt+validate+retry on non-stream requests; streaming "
                   "returns 400 (cannot correct frames already sent)",
    "json_object": "prompt hint on every request; non-stream output is validated "
                   "as a JSON object and retried (openai.json_schema_retries); "
                   "streaming cannot retry once frames are sent",
    "reasoning": "thinking content is streamed incrementally as "
                 "delta.reasoning_content (chat) / response.reasoning_text.* "
                 "(responses) while the model thinks; non-stream responses "
                 "expose the full reasoning_content field",
    "parallel_tool_calls": "not implemented: the runtime has no request-level "
                           "parallel-tool flag, and 'false' (at most one tool "
                           "call) cannot be enforced; explicit values are "
                           "reported via X-RKLLM-Unsupported or rejected",
    "repeat_penalty": "values >= 1.0 are passed to the runtime; values < 1.0 "
                      "are rejected (400) because the runtime silently clamps "
                      "them to 1.1 instead of honoring them",
    "reasoning_effort": "only two states are real: none (thinking off) vs "
                        "any other value (thinking on); low/medium/high behave "
                        "identically because rkllm exposes a boolean switch",
    "tools": "prompt-injected; accuracy depends on model; handle-level "
             "rkllm_set_function_tools avoided by design",
    "tool_choice": "auto/none are honored (none suppresses tool injection); "
                   "required/named choices are not implemented and return 400 "
                   "unsupported_parameter instead of being ignored",
    "seed": "RKLLM runtime exposes no RNG seed interface",
    "logprobs": "per-token logit copy too costly on 27B; not implemented",
    "balance": "no billing concept in a local shell; /user/balance is N/A",
    "fim": "FIM/prefix completion not supported by rkllm; a suffix request is rejected (400)",
    # 多模态（待办事项 §3.2.3/A6）：image_url 是 messages[].content 的 part，
    # 值可以是 data URI（data:image/<fmt>;base64,...）、裸 base64 或板端本地
    # 路径；远程 http(s) 明确 400（image_url.remote unsupported），服务端不代抓。
    # 视觉编码需 model.vision_encoder_path 指向与 .rkllm 配对同批次的 .rknn；
    # 未配置时该能力降为 unsupported。图 token 数/embedding 维度见 limits。
    "image_url": "native for data URI / bare base64 / local filesystem paths on "
                 "the board; requires the paired .rknn vision encoder "
                 "(model.vision_encoder_path, otherwise unsupported); remote "
                 "http(s) URLs are never fetched and are rejected with 400",
    "image_url.remote": "remote http(s) URL fetching is not implemented: the "
                        "board will not fetch user-supplied URLs (SSRF and "
                        "offline-network reasons); use a data URI, bare base64 "
                        "or a local path instead (request is rejected at the "
                        "schema layer with 400 unsupported_parameter)",
    # 语音转写（待办事项 §3.3/B4/B6）：sherpa-onnx + SenseVoice 的 CPU 子进程；
    # wav 由标准库解成 float32/16k/mono，非 wav 走 ffmpeg（缺失明确报错）。
    # verbose_json/srt/vtt 用 silero VAD 段级时间戳；asr.enabled=false 时端点 501。
    "audio.transcriptions.jobs": "native: long audio is automatically split into 60s chunks (1s overlap), transcribed and merged with global timestamps; accepts board-local audio_path or chunked upload; no hard total size; result polled via GET/DELETE jobs/{id}; summary is a separate capability",
    "audio.transcriptions": "native: POST multipart (file/model/language/"
                            "response_format/temperature) -> json {text}, plain "
                            "text, verbose_json or srt/vtt with VAD segment "
                            "timestamps; wav native (other formats need ffmpeg); "
                            "requires asr.enabled=true and the SenseVoice model "
                            "files in asr.model_dir; length limit asr.max_seconds",
}

CAPS: dict[str, Any] = {
    "endpoints": ENDPOINTS,
    "params": {
        "native": list(NATIVE_PARAMS),
        "emulated": list(EMULATED_PARAMS),
        "ignored": list(IGNORED_PARAMS),
        "unsupported": list(UNSUPPORTED_PARAMS),
    },
    "limits": LIMITS,
    "notes": NOTES,
}


# ---------------------------------------------------------------------------
# 配置感知的能力视图（多模态：视觉编码器/ASR 是否启用）
# ---------------------------------------------------------------------------


def _cfg_value(config: Any, section: str, name: str, default: Any) -> Any:
    """从 Config 对象 / 嵌套 dict / 扁平 dict 里取一个配置值（容错）。

    caps.py 不能 import config.py（config 会反向依赖 server.auth，存在循环
    风险，且能力表要对"任何长得像 Config 的对象"可用），所以这里 duck-typing：
    - `Config`：`config.<section>.<name>`（AttributeError/KeyError → default）；
    - 嵌套 dict：`config[section][name]`；
    - 扁平 dict：`config["section.name"]`（连接器侧就是这种形状）。
    """
    if config is None:
        return default
    if isinstance(config, dict):
        section_data = config.get(section)
        if isinstance(section_data, dict) and name in section_data:
            return section_data[name]
        value = config.get("%s.%s" % (section, name), default)
        return default if value is None else value
    try:
        section_view = getattr(config, section)
    except (AttributeError, KeyError):
        return default
    try:
        value = getattr(section_view, name)
    except (AttributeError, KeyError):
        return default
    return default if value is None else value


def _caps_view() -> dict[str, Any]:
    """CAPS 的可变副本：列表/嵌套 dict 都复制，调用方改不到单一事实源。"""
    return {
        "endpoints": dict(ENDPOINTS),
        "params": {tier: list(items) for tier, items in CAPS["params"].items()},
        "limits": dict(LIMITS),
        "notes": dict(NOTES),
    }


def capabilities(config: Any = None) -> dict[str, Any]:
    """返回按**实际配置**收敛后的能力表（`/v1/capabilities` 应使用本函数）。

    静态 `CAPS` 是"构建支持的目标态"（文档/支持矩阵由它渲染）；部署里能不能
    真用取决于配置，二者不能混为一谈（表说 native、请求却 400 就是失信）：

    - `asr.enabled=false` → `audio.transcriptions` 降为 unsupported；
    - `model.vision_encoder_path` 为空（默认=视觉关闭）→ `image_url` 从
      native 移到 unsupported（远程 `image_url.remote` 恒 unsupported）。

    `config=None` 返回静态目标态（供文档渲染/未接线调用方使用）；真实服务路径
    应传 `svc.cfg`，这样 `/v1/capabilities`、audio 端点的 501 判定与
    「能力表与行为一致」审计口径同源。
    """
    view = _caps_view()
    if config is None:
        return view
    # 显式属性读取：tests/test_config_coverage.py 的机械口径要求键有读取点，
    # 而这两个键的读取点就在这里（合法），不要只走 _cfg_value 的动态字符串。
    try:
        asr_enabled = bool(config.asr.enabled)
    except (AttributeError, KeyError, TypeError):
        asr_enabled = bool(_cfg_value(config, "asr", "enabled", True))
    try:
        vision_path = str(config.model.vision_encoder_path or "")
    except (AttributeError, KeyError, TypeError):
        vision_path = str(_cfg_value(config, "model",
                                     "vision_encoder_path", "") or "")
    if not asr_enabled:
        view["endpoints"]["audio.transcriptions"] = "unsupported"
    if not vision_path:
        params = view["params"]
        if "image_url" in params["native"]:
            params["native"].remove("image_url")
        if "image_url" not in params["unsupported"]:
            params["unsupported"].append("image_url")
    return view


def endpoint_tier(name: str, config: Any = None) -> str:
    """端点档位（比 `ENDPOINTS.get` 多一层配置收敛：asr/vision 动态降级）。

    未知端点按 unsupported 处理（与 `param_tier` 同一诚实原则）。
    """
    return capabilities(config)["endpoints"].get(name, "unsupported")


# ---------------------------------------------------------------------------
# 查询与请求检查
# ---------------------------------------------------------------------------


def param_tier(param: str) -> str:
    """返回参数档位；未知参数按 'unsupported' 处理（诚实原则）。"""
    if param in _PARAM_TIER:
        return _PARAM_TIER[param]
    if param.startswith("response_format."):
        return _PARAM_TIER.get(param, "unsupported")
    return "unsupported"


def check_request_params(body: dict[str, Any], *,
                         policy: str = "warn",
                         stream: bool = False) -> tuple[list[str], list[str]]:
    """对请求体做参数档位检查，返回 (unsupported_to_reject, unsupported_to_warn)。

    策略（openai.param_policy）：
    - reject：所有 unsupported 项 400；
    - warn：无害项写 X-RKLLM-Unsupported 头放行，语义关键项仍 400。
    ignored 项永不进入这两个列表（D2 的反面：新 SDK 默认字段不能打挂服务）。

    json_schema 是 emulated（提示 + 校验 + 重试），只在**非流式**放行：
    流式响应一旦开始发帧，就无法在结尾"撤回并重答"，因此流式下明确拒绝而不是
    假装支持（设计 §6.1 emulated 的诚实实现方式）。
    """
    reject: list[str] = []
    warn: list[str] = []

    n = body.get("n")
    if n is not None and n != 1:
        # n=0/-1 是无效值、n>1 是不支持——分开标注，别把无效值也说成 n>1。
        # responses 路径的 body 未过 pydantic，n 可能不是 int，先归一。
        try:
            reject.append("n<1" if int(n) < 1 else "n>1")
        except (TypeError, ValueError, OverflowError):
            reject.append("n")
    # tool_choice 与 json_schema 同属语义关键项：声明为「必须拦」就必须真的拦
    # ——旧实现只在注释里拒绝、代码里静默忽略（审计 P2-8）。
    tc = body.get("tool_choice")
    if tc is not None:
        # P1-15：只拒绝"强制指定"模式；auto/none 无强制语义，放行（新 SDK 默认
        # 发 tool_choice="auto"，一律 400 会打挂 langchain-openai / Agents SDK）。
        if isinstance(tc, str) and tc in ("auto", "none"):
            pass
        else:
            reject.append("tool_choice")
    for name in ("seed", "logprobs", "top_logprobs", "logit_bias",
                 "modalities", "audio", "prediction"):
        # 2026-11-20 审计：旧写法 `not in (None, False, [])` 依赖 0 == False，
        # seed=0 / top_logprobs=0 会被当成"未提供"静默放行；用身份判断区隔
        # 0 与 False，空容器单独判空。
        if name not in body:
            continue
        value = body[name]
        if value is None or value is False:
            continue
        # 空容器（modalities=[] / logit_bias={}）等同未提供；0 不是容器，
        # 因此 seed=0 会正常进入 reject/warn。
        if isinstance(value, (list, dict)) and not value:
            continue
        (reject if policy == "reject" else warn).append(name)
    rf = body.get("response_format") or {}
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        if stream:
            reject.append("response_format.json_schema(stream)")
        # 非流式：交由 Pipeline 注入提示 + 校验重试（emulated），不在此拦截
    elif isinstance(rf, dict) and rf.get("type") == "json_object":
        pass  # emulated：由 agent/pipeline.py 追加 json_hint 提示，不在此拦截
    # P2-1：parallel_tool_calls 降级为 unsupported（见 UNSUPPORTED_PARAMS 注释）。
    # 只有显式给出时才处理：新 SDK 不发该字段时不打扰客户端。
    if body.get("parallel_tool_calls") is not None:
        (reject if policy == "reject" else warn).append("parallel_tool_calls")
    # P2-1：repeat_penalty < 1.0 会被 worker 的 build_sampling 静默夹到 1.1，
    # 等于"接受了参数但不按它执行"。语义关键项恒 400（不随 warn 策略放行）。
    rp = body.get("repeat_penalty")
    if rp is not None:
        try:
            rp_value = float(rp)
        except (TypeError, ValueError):
            reject.append("repeat_penalty")
        else:
            if rp_value < 1.0:
                reject.append("repeat_penalty")
    for name in IGNORED_PARAMS:
        body.pop(name, None)   # 静默剥离：不生效、不告警、不打挂
    return reject, warn


def reject_message(params: list[str], body: dict[str, Any] | None = None
                   ) -> str:
    """把 reject 列表渲染成对客户端有信息量的错误文案（P2-1）。

    参数名本身不够时（例如 repeat_penalty 只在 <1.0 时被拒）给出具体范围，
    避免客户端把"支持 1.2"读成"完全不支持"。
    """
    body = body or {}
    if params and params[0] == "repeat_penalty":
        return ("repeat_penalty must be >= 1.0; the runtime silently clamps "
                "values below 1.0 to 1.1, so they are rejected instead")
    return "unsupported parameter(s): %s" % ", ".join(params)
