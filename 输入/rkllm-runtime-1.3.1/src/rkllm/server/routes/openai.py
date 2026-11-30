"""OpenAI 端点：chat/completions、completions、models（F9）。

流式：SseSession 固定 id（D4）+ 心跳（D9）+ 错误帧（D8）+ 可选 usage 帧。
S3 的 agent 能力（tools 解析 / reasoning / json_schema）在推理管线里以
可插拔管线接入：本文件只负责 OpenAI 信封与流式帧，不解析模型输出。

本批新增（审计整改）：
- 心跳：token 拉取放在工作线程，主生成器按 `openai.stream_heartbeat_s` 超时
  发注释帧——无 token 期间也有字节，27B 慢流不会被客户端误判超时；
- 断连传导：生成器被关闭（客户端断开）时调 supervisor.abort()，释放 NPU；
- json_schema（非流式）：提示注入 + 校验 + 重试，重试次数取
  `openai.json_schema_retries`（流式在 caps 层直接 400，见 caps.py）；
- usage 帧：`stream_options.include_usage` 或 `openai.include_usage_default`。

多模态（待办事项 §3.2.3/A6）：
- messages[].content 数组的 image_url part 支持 data URI / 裸 base64 / 本地
  文件路径；data URI/base64 在这里落成 0600 临时文件（worker 读路径编码），
  请求结束后（含流式生成结束/断开）统一 `shutil.rmtree` 清理；
- 远程 http(s) 明确 400（服务端不代抓）；非图片魔数 400；
- `model.vision_encoder_path` 未配置时图像请求 400（诚实反映禁用态，
  与 caps.capabilities(cfg) 的降级口径一致）；
- 纯文本请求路径完全不变（不建临时目录、不碰 config）。
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ...agent.conversation import (classify_image_url, parse_bare_base64,
                                   parse_data_uri, sniff_image_mime)
from ...agent.pipeline import Pipeline
from ..errors import JSON_OBJECT_SCHEMA as _JSON_OBJECT_SCHEMA
from ..errors import http_error as _http_error
from ..errors import validate_response_format as _validate_response_format
from ..pipeline_runner import (BUSY_MESSAGE,
                               DISCONNECTED as _DISCONNECTED,
                               SchemaError as _SchemaError,
                               build_pipeline as _pipeline,
                               client_disconnected_response as _client_disconnected,
                               run_blocking as _run_blocking,
                               run_blocking_checked as _run_blocking_checked,
                               run_blocking_disconnect as _run_blocking_disconnect,
                               service_of as _svc)
from ..schemas import ChatCompletionRequest, CompletionRequest
from ..sse import SseSession, sse_response_headers
from ..queue import QueueBusy, QueueTimeout
from ..supervisor import WorkerDown
from ... import caps
from .sse_stream import stream_events

# 前缀由 app.create_app 在挂载时给（同一 router 挂 /v1 与根路径两份），
# 这里不再自带 prefix，否则双前缀会叠成 /v1/v1/...
router = APIRouter()

log = logging.getLogger("rkllm.server.openai")

# /v1/models 的 `created` 是模型时间戳：优先取模型文件 mtime（稳定可复现），
# 文件不可读时退回进程启动时间（同一进程内 /v1/models 与 /models 必须一致）。
_STARTED_AT = int(time.time())

# 多模态输入上限：单请求图片数与单张解码后字节数。与 caps.LIMITS 的
# image_formats 同步；server.max_body_bytes（默认 8 MiB）是更外层的硬限制，
# data URI 请求还要受它约束（base64 膨胀 4/3）。
MAX_IMAGES_PER_REQUEST = 4
MAX_IMAGE_BYTES = 20 * 1024 * 1024
_IMAGE_MAGIC_PROBE = 32


class _ImagePrepError(Exception):
    """图像请求规范化失败 → OpenAI 400（不是 500，也不进 runtime）。"""

    def __init__(self, message: str, *, code: str = "invalid_image",
                 param: str = "messages"):
        super().__init__(message)
        self.code = code
        self.param = param


class _TempImages:
    """data URI / base64 图片的临时文件生命周期（仅本请求可见）。

    目录权限 0700、文件 0600；worker 与 HTTP 进程同用户（同一服务进程组的
    子进程），因此子进程能读。cleanup 幂等，流式响应在生成器 finally 里调用。
    """

    def __init__(self):
        self._dir: str | None = None
        self.files: list[str] = []

    def add(self, data: bytes) -> str:
        if len(data) > MAX_IMAGE_BYTES:
            raise _ImagePrepError(
                "image is too large: %d bytes > %d"
                % (len(data), MAX_IMAGE_BYTES), code="image_too_large")
        sniffed = sniff_image_mime(data)
        if sniffed is None:
            raise _ImagePrepError(
                "unsupported image format (only png/jpeg/webp/bmp/gif/tiff "
                "are decodable)", code="unsupported_image_format")
        _mime, suffix = sniffed
        if self._dir is None:
            self._dir = tempfile.mkdtemp(prefix="rkllm-vision-")
            try:
                os.chmod(self._dir, 0o700)
            except OSError:
                pass
        fd, path = tempfile.mkstemp(prefix="img-", suffix=suffix, dir=self._dir)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        except OSError:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        self.files.append(path)
        return path

    def cleanup(self) -> None:
        directory, self._dir = self._dir, None
        self.files = []
        if directory:
            shutil.rmtree(directory, ignore_errors=True)


def _vision_enabled(svc) -> bool:
    """model.vision_encoder_path 非空才算启用（与 caps.capabilities(cfg) 同口径）。"""
    model = getattr(getattr(svc, "cfg", None), "model", None)
    return bool((getattr(model, "vision_encoder_path", "") or "").strip())


def _iter_image_parts(messages):
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                yield part


def _part_url(part: dict) -> str:
    value = part.get("image_url")
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("url"), str):
        return value["url"]
    raise _ImagePrepError(
        "image_url part must contain image_url.url", code="invalid_image")


def _set_part_url(part: dict, path: str) -> None:
    if isinstance(part.get("image_url"), dict):
        part["image_url"]["url"] = path
    else:
        part["image_url"] = {"url": path}


def _validate_local_image(path: str) -> str:
    """校验本地图片路径：存在、可读、大小与魔数合法；返回 realpath。"""
    expanded = os.path.expanduser(path)
    real = os.path.realpath(os.path.abspath(expanded))
    if not os.path.isfile(real):
        raise _ImagePrepError(
            "local image not found: %s" % path, code="image_not_found")
    try:
        size = os.path.getsize(real)
    except OSError as exc:
        raise _ImagePrepError("cannot stat image %s: %s" % (path, exc),
                              code="image_not_readable") from exc
    if size <= 0:
        raise _ImagePrepError("empty image file: %s" % path,
                              code="invalid_image")
    if size > MAX_IMAGE_BYTES:
        raise _ImagePrepError(
            "image is too large: %d bytes > %d" % (size, MAX_IMAGE_BYTES),
            code="image_too_large")
    try:
        with open(real, "rb") as handle:
            head = handle.read(_IMAGE_MAGIC_PROBE)
    except OSError as exc:
        raise _ImagePrepError("cannot read image %s: %s" % (path, exc),
                              code="image_not_readable") from exc
    if sniff_image_mime(head) is None:
        raise _ImagePrepError(
            "unsupported image format: %s" % path,
            code="unsupported_image_format")
    return real


def _prepare_images(raw: dict, svc) -> _TempImages | None:
    """规范化 chat 请求里的图像 part；无图返回 None。

    data URI / 裸 base64 → 临时文件；本地路径 → 校验后 realpath；
    远程 http(s) → 400。所有临时文件挂在返回的注册表上，由调用方清理。
    纯文本请求零副作用（不建目录）。
    """
    messages = raw.get("messages") or []
    parts = list(_iter_image_parts(messages))
    if not parts:
        return None
    if not _vision_enabled(svc):
        raise _ImagePrepError(
            "image input is disabled: set model.vision_encoder_path to the "
            "paired .rknn vision encoder (and model.vision_device if needed)",
            code="image_not_supported")
    if len(parts) > MAX_IMAGES_PER_REQUEST:
        raise _ImagePrepError(
            "too many images: %d > %d" % (len(parts), MAX_IMAGES_PER_REQUEST),
            code="too_many_images")
    registry = _TempImages()
    try:
        for part in parts:
            url = _part_url(part)
            category = classify_image_url(url)
            if category == "remote":
                raise _ImagePrepError(
                    "remote image URLs are not supported (server does not "
                    "fetch them); send a data URI or a local path: %s" % url,
                    code="image_url_remote")
            if category == "data":
                _mime, data = parse_data_uri(url)
                _set_part_url(part, registry.add(data))
            elif category == "base64":
                _set_part_url(part, registry.add(parse_bare_base64(url)))
            else:
                _set_part_url(part, _validate_local_image(url))
        return registry
    except ValueError as exc:            # data URI/base64 解析错误 → 400
        registry.cleanup()
        raise _ImagePrepError(str(exc), code="invalid_image") from exc
    except Exception:
        registry.cleanup()
        raise


def _cleanup_stream(generator, registry: _TempImages):
    """把临时目录清理挂到流式生成器的 finally（客户端断连也会走到）。

    `sse_stream.stream_events` 返回的是 **async generator**（P2 起流式层改
    async，以便心跳/断连在事件循环里处理），因此必须区分同步/异步包装。
    """
    if hasattr(generator, "__aiter__"):
        async def wrapper_async():
            try:
                async for chunk in generator:
                    yield chunk
            finally:
                registry.cleanup()
        return wrapper_async()

    def wrapper():
        try:
            yield from generator
        finally:
            registry.cleanup()
    return wrapper()


def _model_object(svc) -> dict:
    try:
        created = int(os.stat(svc.model_path).st_mtime)
    except (OSError, TypeError, ValueError):
        created = _STARTED_AT
    return {"id": svc.model_name, "object": "model", "created": created,
            "owned_by": "rkllm-runtime", "context_len": svc.context_len,
            "model_class": svc.model_class}


@router.get("/models")
def list_models(request: Request):
    return {"object": "list", "data": [_model_object(_svc(request))]}


@router.get("/models/{model_id}")
def get_model(model_id: str, request: Request):
    """单模型：任意 id 返回同一对象（设计 §4.1）。"""
    return _model_object(_svc(request))


@router.post("/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    svc = _svc(request)
    raw = body.model_dump()
    streaming = bool(raw.get("stream"))
    # caps 参数策略：unsupported 按 reject/warn，ignored 剥离（D2）
    reject, warn = caps.check_request_params(raw, policy=svc.param_policy,
                                            stream=streaming)
    if reject:
        return _http_error(400, "invalid_request_error",
                           caps.reject_message(reject, raw),
                           code="unsupported_parameter",
                           param=reject[0])
    # P2-1：非法 response_format（缺 schema / schema 不是对象 / 类型拼错）
    # 必须显式 400，不能静默当成"没有 response_format"。
    json_mode, schema, format_error = _validate_response_format(
        raw.get("response_format"))
    if format_error is not None:
        return format_error
    if raw.get("tool_choice") == "none":
        # tool_choice=none 的契约是“禁止调用工具”。runtime 没有请求级工具开关，
        # 这里做等效实现：不向 Pipeline 注入工具（也就不会装解析器），模型即使
        # 输出 <tool_call> 文本也只作为普通 content 返回，不会产生 tool_calls。
        raw["tools"] = None
    max_tokens = raw.get("max_tokens") or raw.get("max_completion_tokens") \
        or svc.default_max_tokens
    headers = {"X-RKLLM-Unsupported": ",".join(warn)} if warn else {}

    # 多模态（A6）：image_url part 规范化成本地临时文件（data URI/base64）
    # 或校验过的 realpath（本地路径）。temp_images 的生命周期覆盖整个请求：
    # 非流式在 finally 里清理；流式把清理挂到响应生成器的 finally。
    temp_images = None
    handoff_to_stream = False
    try:
        try:
            temp_images = _prepare_images(raw, svc)
        except _ImagePrepError as exc:
            return _http_error(400, "invalid_request_error", str(exc),
                               code=exc.code, param=exc.param)

        if streaming:
            # 效率：仅流式路径构造 Pipeline；非流式交给 _run_blocking_checked
            # 自行构建，避免重复做一次全量 prompt 构建（原实现两条路径各建一次）。
            try:
                pipe = _pipeline(svc, {**raw, "max_tokens": max_tokens},
                                 chat=True, endpoint="chat.completions")
            except ValueError as exc:
                return _http_error(400, "invalid_request_error", str(exc))
            if pipe.max_tokens_clamped:
                headers["X-RKLLM-Max-Tokens-Clamped"] = str(pipe.max_tokens)
            stream = _stream_chat(request, svc, pipe, raw)
            if temp_images is not None:
                # 生命周期交给生成器：正常结束/客户端断开都会在 finally 清理。
                stream = _cleanup_stream(stream, temp_images)
                handoff_to_stream = True
            return StreamingResponse(
                stream,
                media_type="text/event-stream",
                headers={**sse_response_headers(), **headers})

        checked_schema = (schema if json_mode == "json_schema"
                          else (_JSON_OBJECT_SCHEMA
                                if json_mode == "json_object" else None))
        try:
            # P2.2：非流式也监听 http.disconnect——客户端在 200 前断开即取消排队/
            # abort worker，不再把请求算完（或干等 queue.request_timeout_s）。
            outcome = await _run_blocking_disconnect(
                request,
                lambda **kw: _run_blocking_checked(svc, raw, max_tokens,
                                                   checked_schema, **kw),
                supervisor=svc.supervisor)
            if outcome is _DISCONNECTED:
                return _client_disconnected()
            result, pipe = outcome
        except ValueError as exc:
            return _http_error(400, "invalid_request_error", str(exc))
        except _SchemaError as exc:
            if json_mode == "json_object":
                # P2-1：json_object 也必须保证 content 是合法 JSON 对象；重试耗尽
                # 后明确失败，不能把非 JSON 文本当成功返回（客户端 json.loads 崩）。
                return _http_error(
                    422, "invalid_request_error",
                    "model output was not a valid JSON object after retries: %s"
                    % exc, code="json_object_invalid")
            return _http_error(422, "invalid_request_error",
                               "response did not match response_format.json_schema "
                               "after retries: %s" % exc, code="schema_mismatch")
        except QueueBusy as exc:
            return _http_error(503, "server_error", BUSY_MESSAGE,
                               code="queue_full",
                               headers={"Retry-After": str(exc.retry_after_s)})
        except QueueTimeout:
            return _http_error(503, "server_error", "queue timeout",
                               code="queue_timeout",
                               headers={"Retry-After":
                                        str(svc.queue.busy_retry_after_s)})
        except WorkerDown as exc:
            return _http_error(503, "server_error", str(exc)[:300],
                               code="worker_down",
                               headers={"Retry-After":
                                        str(svc.queue.busy_retry_after_s)})
        if pipe.max_tokens_clamped:
            headers["X-RKLLM-Max-Tokens-Clamped"] = str(pipe.max_tokens)
        return JSONResponse(_completion_payload(svc, pipe, result,
                                                pipe.max_tokens or max_tokens),
                            headers=headers)
    finally:
        if temp_images is not None and not handoff_to_stream:
            temp_images.cleanup()


def _stream_chat(request: Request, svc, pipe: Pipeline, raw: dict):
    """chat.completion.chunk 信封的 SSE 生成器（帧序列见 routes/sse_stream）。"""
    session = SseSession(model=svc.model_name,
                         reasoning_field=svc.reasoning_field)
    return stream_events(request, svc, pipe, session, raw,
                         first_role="assistant", trailing=True)


def _completion_payload(svc, pipe: Pipeline, result: dict,
                        max_tokens: int) -> dict:
    usage = pipe.usage(result)
    content = result["text"]
    if "json" in result:
        # json_schema 校验成功后用解析结果回填，保证 content 本身是合法 JSON
        # （原始 result["text"] 可能带 ``` 围栏；校验器已剥壳，此处同步剥壳）。
        content = json.dumps(result["json"], ensure_ascii=False)
    message: dict = {"role": "assistant", "content": content}
    reasoning = result.get("reasoning") or getattr(pipe, "reasoning_text", "")
    if reasoning and svc.reasoning_field != "none":
        message[svc.reasoning_field] = reasoning
    if result.get("tool_calls"):
        # OpenAI 语义：带 tool_calls 时 content 是模型**调用前**输出的文本。
        # `result["text"]` 正是这部分——Pipeline._route_content 只把
        # kind=="content" 的片段 yield 成文本，tool_call 块走 dict，
        # _run_blocking 的 parts 就是这些文本的拼接。
        # 此前这里用 `result.get("content_before_tools", "")` 覆盖，而该键
        # 从未被产出，等于把前置文本抹成空串（已修）。
        message["tool_calls"] = result["tool_calls"]
    return {
        "id": "chatcmpl-" + str(id(result))[-8:],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": svc.model_name,
        "choices": [{"index": 0, "message": message,
                     "finish_reason": pipe.finish_reason(result)}],
        "usage": usage,
    }


@router.post("/completions")
async def completions(body: CompletionRequest, request: Request):
    """legacy completions：prompt 直喂 runtime（设计 §4.1 native）。

    流式与非流式同 chat 语义；流式用 legacy text + cmpl- id（P1-O1）。
    """
    svc = _svc(request)
    raw = body.model_dump()
    streaming = bool(raw.get("stream"))
    # completions 同样走 caps 参数策略（审计 P3-9）
    reject, warn = caps.check_request_params(raw, policy=svc.param_policy,
                                            stream=streaming)
    if reject:
        return _http_error(400, "invalid_request_error",
                           caps.reject_message(reject, raw),
                           code="unsupported_parameter",
                           param=reject[0])
    headers = {"X-RKLLM-Unsupported": ",".join(warn)} if warn else {}
    max_tokens = raw.get("max_tokens") or svc.default_max_tokens

    if streaming:
        try:
            pipe = _pipeline(svc, {**raw, "max_tokens": max_tokens}, chat=False,
                           endpoint="completions")
        except ValueError as exc:
            return _http_error(400, "invalid_request_error", str(exc))
        if pipe.max_tokens_clamped:
            headers["X-RKLLM-Max-Tokens-Clamped"] = str(pipe.max_tokens)
        return StreamingResponse(
            _stream_completions(request, svc, pipe, raw),
            media_type="text/event-stream",
            headers={**sse_response_headers(), **headers})

    try:
        pipe = _pipeline(svc, {**raw, "max_tokens": max_tokens}, chat=False,
                           endpoint="completions")
    except ValueError as exc:
        return _http_error(400, "invalid_request_error", str(exc))
    try:
        # P2.2：同上，非流式断连取消。
        result = await _run_blocking_disconnect(
            request,
            lambda **kw: _run_blocking(svc, pipe, **kw),
            supervisor=svc.supervisor)
        if result is _DISCONNECTED:
            return _client_disconnected()
    except QueueBusy as exc:
        return _http_error(503, "server_error", BUSY_MESSAGE,
                           code="queue_full",
                           headers={"Retry-After": str(exc.retry_after_s)})
    except QueueTimeout:
        return _http_error(503, "server_error", "queue timeout",
                           code="queue_timeout",
                           headers={"Retry-After":
                                    str(svc.queue.busy_retry_after_s)})
    except WorkerDown as exc:
        return _http_error(503, "server_error", str(exc)[:200],
                           code="worker_down",
                           headers={"Retry-After":
                                    str(svc.queue.busy_retry_after_s)})
    if pipe.max_tokens_clamped:
        headers["X-RKLLM-Max-Tokens-Clamped"] = str(pipe.max_tokens)
    return JSONResponse({
        "id": "cmpl-" + str(id(result))[-8:],
        "object": "text_completion",
        "created": int(time.time()),
        "model": svc.model_name,
        "choices": [{"index": 0, "text": result["text"],
                     "finish_reason": pipe.finish_reason(result)}],
        "usage": pipe.usage(result),
    }, headers=headers)


def _stream_completions(request: Request, svc, pipe: Pipeline, raw: dict):
    """text_completion 信封的 SSE 生成器（无 role、无 trailing_frames）。

    `legacy=True`：帧形状是 OpenAI legacy completions——`choices[0].text`
    而非 `delta.text`，id 前缀 `cmpl-`（与非流式 completions 一致）。
    """
    session = SseSession(model=svc.model_name,
                         object_name="text_completion",
                         delta_field="text", legacy=True)
    return stream_events(request, svc, pipe, session, raw,
                         first_role=None, trailing=False)
