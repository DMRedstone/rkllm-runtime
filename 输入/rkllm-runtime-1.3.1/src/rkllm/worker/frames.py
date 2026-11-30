"""推理 worker：UDS 帧协议 + 引擎隔离（改造设计 §6.1，S1）。

进程模型：
- HTTP 进程（S2）只做协议与调度，不加载模型；
- 本 worker 进程持有 ctypes 句柄与 NPU，段错误只死自己；
- 控制通道与 token 流在同一 socket 上按帧复用：abort 帧由控制线程消费
  （rkllm_abort 从非推理线程调用，与旧实现行为一致）。

帧格式：4 字节大端长度前缀 + UTF-8 JSON。op 一览：
  客户端 → worker: run / abort / ping / shutdown
  worker → 客户端: ready / token / end / error / state / heartbeat

多模态（待办事项 §3.2.3/A5）：**图片 embedding 不穿帧**。embedding 体积
约 `n_tokens*embed_size*4`（Qwen3.5-4B 实测 196×2560×4 ≈ 1.96 MiB/张，
多图即逼近 8 MiB 上限），而且编码必须发生在持有 NPU 的 worker 内（HTTP
进程不加载模型）。因此 `run` 帧只携带**图片路径列表**（data URI 由 HTTP
层先落成临时文件），worker 在推理线程内调 `worker/vision.py` 编码。
`normalize_images()` 对路径列表做上限/长度/类型校验，`ensure_frame_fits()`
保证序列化后的帧仍在上限内——这样就不必新增二进制帧类型，协议保持 v2
向后兼容。
"""

from __future__ import annotations

import json
import struct
from typing import Any

__all__ = ["FrameError", "read_frame", "write_frame", "MAX_FRAME_BYTES",
           "PROTOCOL_VERSION", "OP_RUN", "OP_ABORT", "OP_PING", "OP_SHUTDOWN",
           "OP_TOKEN", "OP_END", "OP_ERROR", "OP_READY", "OP_STATE",
           "OP_HEARTBEAT", "MAX_IMAGE_PATHS", "MAX_IMAGE_PATH_BYTES",
           "ensure_frame_fits", "normalize_images", "frame_bytes"]

MAX_FRAME_BYTES = 8 * 1024 * 1024   # 与 MCP 消息上限同源

# 多图输入的硬上限：一期实现按「每张图单独编码 + 顺序拼接」工作，图片越多
# embedding 越大、RKLLM context 消耗越大；4 张足够常见用例，超限显式拒绝
# 而不是让 worker OOM。
MAX_IMAGE_PATHS = 4
MAX_IMAGE_PATH_BYTES = 4096

# ---- 帧协议版本与 op 常量（A-8）-------------------------------------------
# 原先 "run"/"token"/"end"/"error"/"ready" 等字面量散落在 worker 与 server
# 两侧，改一个 op 要 grep 两个文件、拼错只会在运行期变成"未知帧"。收敛到
# 这里，并在 ready 帧带 `v` 供 supervisor 校验版本错配（部署时 worker 与
# server 同源发布，但灰度/回滚时会出现版本不一致）。
PROTOCOL_VERSION = 2

OP_RUN = "run"            # client → worker
OP_ABORT = "abort"
OP_PING = "ping"
OP_SHUTDOWN = "shutdown"
OP_TOKEN = "token"        # worker → client
OP_END = "end"
OP_ERROR = "error"
OP_READY = "ready"
OP_STATE = "state"
OP_HEARTBEAT = "heartbeat"    # worker → supervisor，推理期间周期性上报存活


class FrameError(Exception):
    pass


def read_frame(rfile) -> dict[str, Any]:
    """从二进制文件对象读一帧；对端正常关闭返回 {}（EOF 语义由调用方判定）。"""
    head = rfile.read(4)
    if not head:
        return {}
    if len(head) < 4:
        raise FrameError("truncated frame header")
    (length,) = struct.unpack(">I", head)
    if length == 0 or length > MAX_FRAME_BYTES:
        raise FrameError("bad frame length %d" % length)
    body = rfile.read(length)
    if len(body) < length:
        raise FrameError("truncated frame body")
    try:
        frame = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FrameError("bad frame json: %s" % exc)
    if not isinstance(frame, dict) or "op" not in frame:
        raise FrameError("frame must be an object with 'op'")
    return frame


def frame_bytes(frame: dict[str, Any]) -> bytes:
    """把帧对象序列化成 JSON 字节串（供尺寸校验与测试复用）。"""
    return json.dumps(frame, ensure_ascii=False).encode("utf-8")


def ensure_frame_fits(frame: dict[str, Any]) -> int:
    """帧序列化后必须 <= MAX_FRAME_BYTES，返回字节数；超限抛 FrameError。"""
    size = len(frame_bytes(frame))
    if size > MAX_FRAME_BYTES:
        raise FrameError(
            "frame too large: %d bytes > limit %d（多模态 embedding 不要穿帧，"
            "传图片路径，见模块 docstring）" % (size, MAX_FRAME_BYTES))
    return size


def normalize_images(images) -> list[str]:
    """校验 run 帧里的图片路径列表（A5：传路径而不是 embedding）。

    - None/[] → []（纯文本请求）；
    - 必须是 str 列表，最多 MAX_IMAGE_PATHS 张；
    - 每项非空、长度 <= MAX_IMAGE_PATH_BYTES（防超长字符串撑爆帧）。
    失败抛 FrameError：worker 侧把它当"请求级错误"回 error 帧，不重启进程。
    """
    if not images:
        return []
    if not isinstance(images, (list, tuple)):
        raise FrameError("images must be a list of paths")
    if len(images) > MAX_IMAGE_PATHS:
        raise FrameError("too many images: %d > %d"
                         % (len(images), MAX_IMAGE_PATHS))
    result: list[str] = []
    for index, item in enumerate(images):
        if not isinstance(item, str) or not item:
            raise FrameError("images[%d] must be a non-empty string path" % index)
        if len(item.encode("utf-8")) > MAX_IMAGE_PATH_BYTES:
            raise FrameError("images[%d] path too long (> %d bytes)"
                             % (index, MAX_IMAGE_PATH_BYTES))
        result.append(item)
    return result


def write_frame(wfile, frame: dict[str, Any]) -> None:
    body = frame_bytes(frame)
    if len(body) > MAX_FRAME_BYTES:
        raise FrameError("frame too large: %d" % len(body))
    wfile.write(struct.pack(">I", len(body)))
    wfile.write(body)
    wfile.flush()
