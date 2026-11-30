"""pydantic 请求模型 + 参数策略（D2/D7：不校验与静默忽略都不可接受）。

多模态共享契约（待办事项 §3.2.3/A6）：chat message 的 `content` 支持 part 数组：

- `{"type": "text", "text": "..."}`；
- `{"type": "image_url", "image_url": {"url": ...}}`（url 也接受直接给字符串）；
  url 仅接受 **data URI**（`data:image/<fmt>;base64,...`）、**裸 base64** 或
  **板端本地路径**。远程 `http(s)://`（以及其它带 scheme 的 URL）明确 400，
  服务端绝不代抓（SSRF/板端网络不可控），由全局 RequestValidationError
  handler 渲染成 OpenAI 形状的 400。图片真正能否编码仍取决于
  `model.vision_encoder_path`（caps.capabilities 会按配置降级）。

只做结构校验：本地路径是否存在、图片能否解码、编码器是否可用，分别由路由/
worker/vision.py 在真实执行时给明确错误；schema 层不做文件系统访问。
`CompletionRequest` 保持纯文本契约不变（其 prompt 是 str，不是 content 数组）。
"""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

__all__ = ["ChatCompletionRequest", "CompletionRequest"]

# content part 只承诺 text 与 image_url（多模态一期；音频输入走
# POST /v1/audio/transcriptions，不在 chat messages 里）。
_CONTENT_PART_TYPES = ("text", "image_url")

# data URI：只接受图片 + base64（OpenAI image_url 的线上形状）。
_DATA_IMAGE_RE = re.compile(
    r"^data:image/(?P<fmt>[A-Za-z0-9.+-]+);base64,"
    r"(?P<payload>[A-Za-z0-9+/=\s]+)$", re.IGNORECASE)
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")

# 远程 URL 的拒绝文案：客户端据此知道改用什么，而不是猜"参数写错了"。
_REMOTE_IMAGE_HINT = (
    "remote image_url is not supported: this service does not fetch "
    "http(s) URLs (unsupported_parameter); use a data URI "
    "(data:image/<fmt>;base64,...), bare base64, or a local filesystem "
    "path on the board instead")


def _has_image_magic(raw: bytes) -> bool:
    """裸 base64 必须能看出图片魔数才当图片收（否则无法与路径/垃圾区分）。"""
    if raw.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff",
                       b"GIF87a", b"GIF89a")):
        return True
    if raw.startswith(b"BM"):
        return True
    return raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"


def _looks_like_base64(value: str) -> bool:
    compact = "".join(value.split())
    if len(compact) < 16 or len(compact) % 4 != 0 or not _BASE64_RE.match(compact):
        return False
    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        return False
    return _has_image_magic(raw)


def _is_local_path(value: str) -> bool:
    """本地路径的保守判定（不访问文件系统；存在性由执行层校验）。"""
    if not value or "\x00" in value:
        return False
    if value.startswith(("/", "~", "./", "../", ".\\", "..\\")):
        return True
    if _WINDOWS_DRIVE_RE.match(value):
        return True
    # 相对路径兜底：带分隔符，或看起来是图片文件名（如 "cat.png"）。
    if "/" in value or "\\" in value:
        return True
    return value.lower().endswith(
        (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"))


def _validate_image_url(value: Any) -> str:
    """校验 image_url 的 URL 取值；非法一律 ValueError（→ HTTP 400）。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "image_url.url 必须是非空字符串：data URI、裸 base64 或本地路径")
    url = value.strip()
    low = url.lower()
    if low.startswith("data:"):
        match = _DATA_IMAGE_RE.match(url)
        if match is None:
            raise ValueError(
                "image_url 的 data URI 必须是 data:image/<fmt>;base64,<payload>"
                "（仅图片，且必须 base64 编码）")
        payload = "".join(match.group("payload").split())
        if len(payload) < 8 or len(payload) % 4 != 0:
            raise ValueError(
                "image_url 的 data URI base64 载荷无效（需非空且长度为 4 的倍数）")
        try:
            base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("image_url 的 data URI base64 载荷无法解码") from None
        return url
    if low.startswith(("http://", "https://")):
        raise ValueError(_REMOTE_IMAGE_HINT)
    scheme = _URL_SCHEME_RE.match(url)
    if scheme is not None:
        raise ValueError(
            "unsupported image_url scheme %r：仅接受 data URI、裸 base64 或"
            "本地文件路径（远程抓取不支持）" % scheme.group(0))
    if _looks_like_base64(url):
        return url
    if _is_local_path(url):
        return url
    raise ValueError(
        "image_url.url 不是可识别的图片来源：仅接受 data URI、裸 base64 或"
        "本地文件路径")


def _validate_content_parts(content: Any, where: str) -> None:
    """校验 message.content：字符串（纯文本，兼容旧行为）或 part 数组。"""
    if content is None or isinstance(content, str):
        return
    if not isinstance(content, list):
        raise ValueError(
            "%s 必须是字符串或 content part 数组" % where)
    for index, part in enumerate(content):
        loc = "%s[%d]" % (where, index)
        if not isinstance(part, dict):
            raise ValueError(
                "%s 必须是对象（如 {\"type\": \"text\"} / "
                "{\"type\": \"image_url\"}）" % loc)
        part_type = part.get("type")
        if part_type == "text":
            if not isinstance(part.get("text"), str):
                raise ValueError("%s.text 必须是字符串（type=text 的 part）" % loc)
        elif part_type == "image_url":
            image = part.get("image_url")
            if isinstance(image, str):
                _validate_image_url(image)
            elif isinstance(image, dict):
                if "url" not in image:
                    raise ValueError("%s.image_url 缺少 url 字段" % loc)
                _validate_image_url(image["url"])
            else:
                raise ValueError(
                    "%s.image_url 必须是 {url: ...} 对象或字符串" % loc)
        elif part_type is None:
            raise ValueError(
                "%s 缺少 type 字段（仅支持 %s）"
                % (loc, " / ".join(_CONTENT_PART_TYPES)))
        else:
            raise ValueError(
                "%s 的 content part 类型 %r 不支持（仅支持 %s）"
                % (loc, part_type, " / ".join(_CONTENT_PART_TYPES)))


class _OpenAICompat:
    """chat 与 completions 共享的 OpenAI 兼容字段（caps ignored/unsupported 档）。

    两处曾各写一份且漏了 6 个字段（top_logprobs/modalities/audio/n/seed/
    logprobs + stream_options），`extra:"forbid"` 下客户端一发就 422，caps 的
    reject/warn 策略走不到——2026-10-25 审计发现后合并为单一来源，杜绝再漂移。

    stream_options 属 native 档（流式 usage），其余：ignored 档必须能进 schema
    才能被 caps 剥离（否则 pydantic 先 422，与「新 SDK 默认字段不能打挂服务」
    的 caps 口径矛盾，DSH 发送 store 即中招）；unsupported 档同样先接受，
    交给 caps 按 param_policy 返回 400/警告。
    """

    stream_options: dict | None = None
    user: str | None = None
    metadata: dict | None = None
    store: bool | None = None
    service_tier: str | None = None
    verbosity: str | None = None
    top_logprobs: int | None = None
    logit_bias: dict | None = None
    modalities: list[str] | None = None
    audio: dict | None = None
    prediction: dict | None = None
    n: int | None = None
    seed: int | None = None
    logprobs: bool | None = None


def _reject_non_finite(v):
    """float 入参：显式拒绝 NaN/Inf（M-10，避免只报模糊的边界错误）。"""
    if v is None:
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError("需为有限数值（不接受 NaN/Inf）")
    return v


class ChatCompletionRequest(_OpenAICompat, BaseModel):
    model: str = "rkllm"
    messages: list[dict]
    stream: bool = False
    # 非 OpenAI 标准扩展：选中已加载的 LoRA adapter（名字取 adapter 文件名 stem）
    lora: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=128)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    stop: str | list[str] | None = None
    tools: list[dict] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool | None = None
    response_format: dict | None = None
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    enable_thinking: bool | None = None

    model_config = {"extra": "forbid"}

    @field_validator("messages")
    @classmethod
    def _messages_nonempty(cls, v: list[dict]) -> list[dict]:
        if not v:
            raise ValueError("messages 不能为空")
        for index, m in enumerate(v):
            if not isinstance(m, dict) or "role" not in m:
                raise ValueError("messages 元素必须含 role")
            # 多模态：content 为数组时逐 part 校验；纯文本路径完全不变。
            _validate_content_parts(m.get("content"),
                                    "messages[%d].content" % index)
        return v

    @field_validator("temperature", mode="before")
    @classmethod
    def _temperature_finite(cls, v):
        return _reject_non_finite(v)


class CompletionRequest(_OpenAICompat, BaseModel):
    model: str = "rkllm"
    prompt: str
    stream: bool = False
    # 与 chat 一致：可选 LoRA adapter 名字
    lora: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    # 2026-11-20 审计：caps 把 completions 标 native 且 NATIVE_PARAMS 含这些键，
    # 但本 schema 缺字段 + extra=forbid → 客户端按能力表发参数直接 422，
    # 能力表与实现对不上。补齐后由 Pipeline.sampling()/enable_thinking 正常接线。
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=128)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    enable_thinking: bool | None = None

    @field_validator("temperature", mode="before")
    @classmethod
    def _temperature_finite(cls, v):
        return _reject_non_finite(v)
    stop: str | list[str] | None = None

    model_config = {"extra": "forbid"}
