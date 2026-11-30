"""messages → prompt（修 D6：tool 历史与 assistant.tool_calls 不再整条丢弃）。

无 tokenizer 时退化为结构化文本转录（设计 §6.4(2) 允许的兜底），
但 tool 轮必须保留 tool_call_id 与工具名——父级 agent 每轮都带回 tool 结果，
丢掉等于每轮失忆。

多模态（待办事项 §3.2.3/A5/A6）：
- `build_prompt_with_images()` 额外返回按出现顺序排列的图片路径列表，并在
  prompt 原位置写入 `<image>` 占位符（RKLLM runtime 按 image_start/end/content
  把占位符展开成 n_image_tokens 个 image token）；
- `build_prompt()` 保持"纯文本转录器"语义：遇到图像 part 抛 ValueError
  （这是既有合同，测试 test_agent.py 依赖它），多模态调用方用新函数；
- URL 只接受本地路径 / data URI / 裸 base64；**远程 http(s) 明确拒绝**
  （A6：服务端不代抓，客户端应自己下载后转 data URI 或落盘），
  其它 scheme（ftp/file 等）同样拒绝。
- data URI / 裸 base64 的落盘（临时文件）由 HTTP 层（routes/openai.py）
  负责，这里只做纯函数分类/解码，便于单测。
"""

from __future__ import annotations

import base64
import binascii
import json
import re

__all__ = ["build_prompt", "build_prompt_with_images", "classify_image_url",
           "parse_data_uri", "parse_bare_base64", "sniff_image_mime",
           "IMAGE_PLACEHOLDER"]

IMAGE_PLACEHOLDER = "<image>"

# 路径嗅探：绝对路径 / 显式相对路径 / Windows 盘符路径
_PATH_PREFIXES = ("/", "./", "../", "~", "file:")
_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")


def classify_image_url(url: str) -> str:
    """把 image_url.url 分类为 ``data`` / ``base64`` / ``path`` / ``remote``。

    remote = 任何带具体 scheme 的远程地址（http(s)/ftp/...），一期根本不支持，
    调用方必须返回 400 而不是尝试抓取。
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("image_url.url must be a non-empty string")
    text = url.strip()
    if text.startswith("data:"):
        return "data"
    if text.startswith(_PATH_PREFIXES) or _DRIVE_RE.match(text):
        return "path"
    if "://" in text:
        return "remote"
    # 无 scheme、无路径前缀：够长且只含 base64 字符才当裸 base64，否则按路径。
    if len(text) >= 64 and _BASE64_RE.match(text):
        return "base64"
    return "path"


def parse_data_uri(url: str) -> tuple[str, bytes]:
    """解析 ``data:[<mime>][;base64],<payload>``，返回 (mime, 原始字节)。"""
    if not url.startswith("data:"):
        raise ValueError("not a data URI")
    header, _, payload = url[5:].partition(",")
    if not _:
        raise ValueError("malformed data URI: missing ','")
    parts = header.split(";") if header else []
    mime = (parts[0] or "").strip().lower()
    is_base64 = any(p.strip().lower() == "base64" for p in parts[1:])
    try:
        if is_base64:
            raw = base64.b64decode(re.sub(r"\s+", "", payload), validate=True)
        else:
            from urllib.parse import unquote_to_bytes
            raw = unquote_to_bytes(payload)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("malformed base64 payload in data URI: %s" % exc)
    if not raw:
        raise ValueError("empty data URI payload")
    if mime and not mime.startswith("image/"):
        raise ValueError("data URI is not an image (mime=%r)" % mime)
    return mime or "application/octet-stream", raw


def parse_bare_base64(url: str) -> bytes:
    """解裸 base64（A6 兼容旧客户端）。"""
    try:
        raw = base64.b64decode(re.sub(r"\s+", "", url), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("malformed bare base64 image: %s" % exc)
    if not raw:
        raise ValueError("empty base64 image payload")
    return raw


_MAGIC = (
    (b"\xff\xd8\xff", "image/jpeg", ".jpg"),
    (b"\x89PNG\r\n\x1a\n", "image/png", ".png"),
    (b"GIF87a", "image/gif", ".gif"),
    (b"GIF89a", "image/gif", ".gif"),
    (b"BM", "image/bmp", ".bmp"),
    (b"II*\x00", "image/tiff", ".tiff"),
    (b"MM\x00*", "image/tiff", ".tiff"),
)


def sniff_image_mime(data: bytes) -> tuple[str, str] | None:
    """按魔数嗅探图片格式，返回 (mime, 扩展名)；未知格式返回 None。

    OpenCV 3.4.5 能解码 jpeg/png/bmp/webp/tiff/gif（gif 仅首帧）；这里只放行
    确定可解码的格式，避免把任意字节丢给 C++ 再报一个模糊的"解码失败"。
    """
    if not data:
        return None
    for magic, mime, ext in _MAGIC:
        if data.startswith(magic):
            return mime, ext
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", ".webp"
    return None


def _extract_image_url(part: dict) -> str:
    """从 OpenAI content part 取 url；兼容 {"image_url": "...str..."} 形式。"""
    value = part.get("image_url")
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        url = value.get("url")
        if isinstance(url, str):
            return url
    raise ValueError(
        "image_url part must be {\"type\":\"image_url\",\"image_url\":{\"url\":...}}")


def _render_messages(messages: list[dict], *, system: str,
                     tools_json: str | None,
                     image_collector: list | None) -> str:
    """共享转录逻辑；image_collector 为 None 时遇到图像 part 抛错。"""
    lines: list[str] = []
    if system:
        lines.append("System: " + system)
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, list):
            texts = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("content part must be an object")
                kind = part.get("type")
                if kind == "text":
                    texts.append(part.get("text", ""))
                elif kind == "image_url":
                    if image_collector is None:
                        raise ValueError(
                            "multimodal content (%s) requires "
                            "build_prompt_with_images(); use text only with "
                            "build_prompt()" % kind)
                    url = _extract_image_url(part)
                    category = classify_image_url(url)
                    if category == "remote":
                        raise ValueError(
                            "remote image URLs are not supported: %s "
                            "(download the image and send a data URI or a "
                            "local path)" % url)
                    if category == "data":
                        raise ValueError(
                            "data URI must be decoded to a local file before "
                            "building the prompt")
                    image_collector.append(url)
                    texts.append(IMAGE_PLACEHOLDER)
                else:
                    raise ValueError(
                        "multimodal content (%s) is not supported; "
                        "only text and image_url parts are accepted" % kind)
            content = "\n".join(t for t in texts if t)
        if role == "user":
            if content:
                lines.append("User: " + content)
        elif role == "assistant":
            calls = msg.get("tool_calls") or []
            if calls:
                rendered = "\n".join(_render_tool_call(c) for c in calls)
                lines.append("Assistant:\n" + rendered)
            elif content:
                lines.append("Assistant: " + content)
        elif role == "tool":
            call_id = msg.get("tool_call_id", "")
            name = msg.get("name", "")
            body = content if isinstance(content, str) else json.dumps(
                content, ensure_ascii=False)
            lines.append('Tool result (%s) for %s:\n%s'
                         % (call_id, name or "tool", body))
        elif role == "system":
            lines.append("System: " + (content or ""))
    lines.append("Assistant:")
    if tools_json:
        lines.insert(0, tools_json)
    return "\n\n".join(lines)


def _render_tool_call(call: dict) -> str:
    name = call.get("function", {}).get("name") or call.get("name") or ""
    args = call.get("function", {}).get("arguments")
    if not isinstance(args, str):
        args = json.dumps(args or {}, ensure_ascii=False)
    return '<tool_call>{"name": "%s", "arguments": %s}</tool_call>' % (name, args)


def build_prompt(messages: list[dict], *, system: str = "",
                 tools_json: str | None = None) -> str:
    """把 OpenAI messages 转录为单条 user prompt（纯文本；遇图像显式报错）。"""
    return _render_messages(messages, system=system, tools_json=tools_json,
                            image_collector=None)


def build_prompt_with_images(messages: list[dict], *, system: str = "",
                             tools_json: str | None = None
                             ) -> tuple[str, list[str]]:
    """转录 + 收集图片路径。

    返回 ``(prompt, images)``：images 为本地文件路径（按消息中出现顺序，
    与 prompt 里的 ``<image>`` 占位符一一对应）。data URI / 裸 base64 会被
    拒绝——HTTP 层必须先落成临时文件（生命周期由 routes/openai.py 管理）。
    """
    images: list[str] = []
    prompt = _render_messages(messages, system=system, tools_json=tools_json,
                              image_collector=images)
    return prompt, images
