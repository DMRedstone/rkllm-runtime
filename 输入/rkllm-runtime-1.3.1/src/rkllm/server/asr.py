"""ASR 管理器：sherpa-onnx 子进程的生命周期、重启与超时（§3.3 B3）。

与推理 `server/supervisor.py` 同一套进程模型，但更简单：

- 子进程是 `python -m rkllm.worker.asr_main`，走 UDS 帧协议（复用
  `worker/frames.py`），CPU 推理、不占 NPU，与 LLM 请求真并行；
- 单实例串行：`transcribe()` 用进程内锁串行化（一张 CPU 上多路并发只会
  互相拖慢；HTTP 侧并发请求在锁上排队，超时报 503）；
- 崩溃/超时：连接中断或帧超时后杀掉子进程、下一次请求按需重启；
- 依赖缺失（`import sherpa_onnx` 失败/模型文件不全）：`preflight()` 给
  可执行的修复命令（pip 重装/模型清单），由 HTTP 层转成明确的 503，
  不静默降级成"空转写"。

`asr.enabled=false` 时整条链路不创建 AsrManager（HTTP 端点 501，见
server/routes/audio.py 与 caps.endpoint_tier）。
"""

from __future__ import annotations

import array
import base64
import importlib.util
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from ..worker.asr_main import (CHUNK_BYTES, OP_CHUNK, OP_END, OP_ERROR,
                               OP_READY, OP_RUN, OP_RUN_END, OP_SHUTDOWN,
                               SAMPLE_RATE)
from ..worker.frames import (PROTOCOL_VERSION, FrameError, read_frame,
                             write_frame)

SRC_DIR = str(Path(__file__).resolve().parents[2])
log = logging.getLogger("rkllm.server.asr")

ASR_PIP_COMMAND = ("sudo PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install "
                   "--break-system-packages sherpa-onnx")
ASR_MODEL_FILES = "model.int8.onnx（或 model.onnx）+ tokens.txt（asr.vad=true 时还需 silero_vad.onnx）"


class AsrError(Exception):
    """ASR 请求失败（模型内部错误等），HTTP 层转 500/503。"""

    def __init__(self, message: str, *, kind: str = "asr"):
        super().__init__(message)
        self.kind = kind


class AsrUnavailable(AsrError):
    """ASR 暂不可用（依赖/模型缺失、子进程重启中）：HTTP 层回 503。"""

    def __init__(self, message: str, *, retry_after_s: int | None = 5,
                 kind: str = "unavailable"):
        super().__init__(message, kind=kind)
        self.retry_after_s = retry_after_s


class AsrTimeout(AsrUnavailable):
    """单次转写超时（子进程被回收，下一次请求重启）。"""


class AsrBusy(AsrUnavailable):
    """排队等待执行槽超时（并发请求超过单实例处理能力）。"""


def _model_files(model_dir: str) -> tuple[bool, list[str]]:
    """返回 (是否齐全, 缺失清单)；与 worker/asr_main.py 的检查同源口径。"""
    if not model_dir or not os.path.isdir(model_dir):
        return False, ["目录不存在：" + repr(model_dir)]
    model_ok = any(os.path.isfile(os.path.join(model_dir, name))
                   for name in ("model.int8.onnx", "model.onnx"))
    missing = []
    if not model_ok:
        missing.append("model.int8.onnx（或 model.onnx）")
    if not os.path.isfile(os.path.join(model_dir, "tokens.txt")):
        missing.append("tokens.txt")
    return not missing, missing


class AsrManager:
    """sherpa-onnx 子进程管理器（接口对齐 supervisor：start/stop/状态）。"""

    def __init__(self, model_dir: str, *, num_threads: int = 4,
                 language: str = "auto", vad: bool = True,
                 max_seconds: int = 60, load_timeout_s: int = 60,
                 request_timeout_s: int = 120, transport: str = "auto",
                 fake: bool = False):
        self.model_dir = model_dir
        self.num_threads = max(1, int(num_threads))
        self.language = language or "auto"
        self.vad = bool(vad)
        self.max_seconds = max(1, int(max_seconds))
        self.load_timeout_s = max(5, int(load_timeout_s))
        self.request_timeout_s = max(5, int(request_timeout_s))
        self.transport = transport
        self.fake = bool(fake)
        self.state = "stopped"            # stopped/loading/ready/error
        self.last_error: str | None = None
        self.metrics = {"restarts_total": 0, "timeouts_total": 0,
                        "requests_total": 0}
        self._proc: subprocess.Popen | None = None
        self._conn = None
        self._rfile = None
        self._wfile = None
        self._write_lock = threading.Lock()
        self._lock = threading.RLock()    # 串行化一次转写（start 内可重入）
        self._stop = threading.Event()
        self._stderr_tail_buf = None

    # -- 便捷 ----------------------------------------------------------------

    @property
    def available(self) -> bool:
        return self.state == "ready"

    def status(self) -> dict:
        return {"enabled": True, "state": self.state,
                "model_dir": self.model_dir, "language": self.language,
                "vad": self.vad, "max_seconds": self.max_seconds,
                "restarts": self.metrics["restarts_total"],
                "last_error": self.last_error}

    # -- 预检（不 spawn） ----------------------------------------------------

    def preflight(self) -> None:
        """依赖/模型存在性检查；缺失时抛含修复命令的 AsrUnavailable。"""
        if self.fake:
            return
        if importlib.util.find_spec("sherpa_onnx") is None:
            raise AsrUnavailable(
                "ASR 已启用（asr.enabled=true）但未安装 sherpa-onnx。"
                "安装：%s；或设置 asr.enabled=false 关闭语音端点。"
                % ASR_PIP_COMMAND, retry_after_s=30)
        ok, missing = _model_files(self.model_dir)
        if not ok:
            raise AsrUnavailable(
                "ASR 已启用但模型不可用：%s。请把 %s 放到 asr.model_dir=%s；"
                "或设置 asr.enabled=false 关闭语音端点。"
                % ("；".join(missing), ASR_MODEL_FILES, self.model_dir),
                retry_after_s=30)

    # -- 子进程管理 ----------------------------------------------------------

    def _make_address(self) -> tuple[str, bool]:
        if self.transport == "unix" or (
                self.transport == "auto" and hasattr(socket, "AF_UNIX")):
            return "/tmp/rkllm-asr-%d.sock" % id(self), False
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        addr = "127.0.0.1:%d" % srv.getsockname()[1]
        srv.close()
        return addr, True

    def _command(self, address: str, tcp: bool) -> list[str]:
        cmd = [sys.executable, "-m", "rkllm.worker.asr_main",
               "--address", address, "--model-dir", self.model_dir,
               "--num-threads", str(self.num_threads),
               "--language", self.language,
               "--max-seconds", str(self.max_seconds)]
        if tcp:
            cmd.append("--tcp")
        if not self.vad:
            cmd.append("--no-vad")
        if self.fake:
            cmd.append("--fake")
        return cmd

    def _drain(self, which: str) -> None:
        if which == "stderr":
            import collections
            self._stderr_tail_buf = collections.deque(maxlen=32)
        proc = self._proc
        if proc is None:
            return
        stream = proc.stdout if which == "stdout" else proc.stderr

        def _pump() -> None:
            try:
                for raw in iter(lambda: stream.read(256), b""):
                    if which == "stderr" and self._stderr_tail_buf is not None:
                        self._stderr_tail_buf.append(
                            raw.decode("utf-8", "replace"))
            except (ValueError, OSError):
                pass

        threading.Thread(target=_pump, daemon=True,
                         name="rkllm-asr-%s-drain" % which).start()

    def _stderr_tail(self, limit: int = 2000) -> str:
        return "".join(self._stderr_tail_buf or ())[-limit:]

    def _close_conn(self) -> None:
        conn = self._conn
        self._conn = None
        for stream in (self._rfile, self._wfile):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
        self._rfile = self._wfile = None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def _kill_proc(self, *, grace_s: float = 5) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=grace_s)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=3)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
        except OSError:
            pass

    def _teardown(self, *, kill: bool) -> None:
        self._close_conn()
        if kill:
            self._kill_proc()
        self.state = "stopped"

    def _spawn(self) -> None:
        """拉起子进程并等 ready 帧；失败时清理并抛 AsrUnavailable。"""
        address, tcp = self._make_address()
        if os.path.exists(address) and not tcp:
            try:
                os.unlink(address)
            except OSError:
                pass
        cmd = self._command(address, tcp)
        log.info("启动 ASR 子进程：%s", " ".join(cmd))
        try:
            self._proc = subprocess.Popen(
                cmd, cwd=SRC_DIR, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        except OSError as exc:
            self.state = "error"
            raise AsrUnavailable("无法启动 ASR 子进程：%s" % exc) from exc
        self._drain("stdout")
        self._drain("stderr")
        deadline = time.monotonic() + self.load_timeout_s
        conn = None
        while conn is None:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                self._kill_proc()
                self.state = "error"
                raise AsrUnavailable(
                    "ASR 子进程启动失败（退出码 %s）：%s"
                    % (proc.returncode if proc is not None else "?",
                       self._stderr_tail() or "无 stderr 输出"),
                    retry_after_s=5)
            if time.monotonic() > deadline:
                self._kill_proc()
                self.state = "error"
                raise AsrUnavailable(
                    "ASR 子进程 %.0fs 内未就绪（加载模型超时）"
                    % self.load_timeout_s, retry_after_s=10)
            try:
                if tcp:
                    host, _, port = address.rpartition(":")
                    conn = socket.create_connection((host, int(port)),
                                                    timeout=5)
                else:
                    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    conn.settimeout(5)
                    conn.connect(address)
            except OSError:
                if conn is not None:
                    conn.close()
                    conn = None
                time.sleep(0.05)
        conn.settimeout(self.load_timeout_s)
        rfile = conn.makefile("rb")
        try:
            ready = read_frame(rfile)
        except (FrameError, OSError, ValueError) as exc:
            try:
                conn.close()
            except OSError:
                pass
            self._kill_proc()
            self.state = "error"
            raise AsrUnavailable("ASR ready 帧读取失败：%s" % exc) from exc
        if ready.get("op") != OP_READY:
            try:
                conn.close()
            except OSError:
                pass
            self._kill_proc()
            self.state = "error"
            raise AsrUnavailable("ASR 子进程未发送 ready 帧：%r" % ready)
        proto = ready.get("v")
        if proto is not None and proto != PROTOCOL_VERSION:
            self._teardown(kill=True)
            raise AsrUnavailable("ASR 帧协议 v%s != server v%s"
                                 % (proto, PROTOCOL_VERSION))
        conn.settimeout(self.request_timeout_s)
        self._conn = conn
        self._rfile = rfile
        self._wfile = conn.makefile("wb")
        self.state = "ready"
        self.last_error = None

    def start(self) -> None:
        """启动/重启子进程（幂等：已 ready 时不重复 spawn）。"""
        if self.state == "ready" and self._proc is not None \
                and self._proc.poll() is None:
            return
        with self._lock:
            if self.state == "ready" and self._proc is not None \
                    and self._proc.poll() is None:
                return
            self._teardown(kill=True)
            self.preflight()
            self.state = "loading"
            try:
                self._spawn()
            except AsrUnavailable:
                raise
            except Exception as exc:         # pragma: no cover（兜底）
                self._teardown(kill=True)
                self.state = "error"
                raise AsrUnavailable("ASR 启动异常：%s" % exc) from exc

    def stop(self) -> None:
        self._stop.set()
        if self._conn is not None and self._wfile is not None:
            try:
                with self._write_lock:
                    write_frame(self._wfile, {"op": OP_SHUTDOWN})
            except (OSError, ValueError):
                pass
        self._teardown(kill=True)
        self.state = "stopped"

    # -- 转写 ----------------------------------------------------------------

    def _send_frame(self, frame: dict) -> None:
        with self._write_lock:
            write_frame(self._wfile, frame)

    def _read_reply(self, req_id: str, deadline: float) -> dict:
        """读到本请求的 end/error 帧；超时抛 AsrTimeout。"""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AsrTimeout("ASR 转写超时（%.0fs）" % self.request_timeout_s)
            conn = self._conn
            if conn is None:
                raise AsrUnavailable("ASR 连接已关闭")
            try:
                conn.settimeout(remaining)
            except OSError:
                pass
            try:
                frame = read_frame(self._rfile)
            except socket.timeout as exc:
                raise AsrTimeout("ASR 转写超时（%.0fs）"
                                 % self.request_timeout_s) from exc
            except (FrameError, OSError) as exc:
                raise AsrUnavailable("ASR 子进程连接中断：%s" % exc) from exc
            if not frame:
                raise AsrUnavailable("ASR 子进程关闭了连接")
            if frame.get("op") in (OP_END, OP_ERROR):
                fid = frame.get("id")
                if fid is not None and str(fid) != req_id:
                    continue
                return frame
            # state 等控制帧：继续读

    def transcribe(self, samples, *, language: str | None = None,
                   timeout_s: float | None = None) -> dict:
        """转写一段 16 kHz / mono 的 float32 采样（`array('f')` 或 list）。

        返回 worker 的结果 dict：`{text, language, duration_s, asr_s}`。
        并发调用在进程内锁上排队；等锁超过 `timeout_s` 抛 AsrBusy。
        """
        request_timeout = float(timeout_s or self.request_timeout_s)
        if not self._lock.acquire(timeout=request_timeout):
            raise AsrBusy("ASR 正忙：排队等待超过 %.0fs" % request_timeout)
        try:
            self.metrics["requests_total"] += 1
            if self.state != "ready":
                self.start()
            return self._transcribe_locked(samples, request_timeout)
        finally:
            self._lock.release()

    def _transcribe_locked(self, samples, request_timeout: float) -> dict:
        try:
            audio = samples
            if not isinstance(audio, array.array):
                audio = array.array("f", audio)
            if sys.byteorder != "little":
                audio = array.array("f", audio)
                audio.byteswap()
            payload = audio.tobytes()
            req_id = uuid.uuid4().hex[:10]
            deadline = time.monotonic() + request_timeout
            self._send_frame({"op": OP_RUN, "id": req_id,
                              "params": {"sample_rate": SAMPLE_RATE,
                                         "language": self.language}})
            for offset in range(0, len(payload), CHUNK_BYTES):
                block = payload[offset:offset + CHUNK_BYTES]
                self._send_frame({"op": OP_CHUNK, "id": req_id,
                                  "data": base64.b64encode(block).decode("ascii")})
            self._send_frame({"op": OP_RUN_END, "id": req_id})
            frame = self._read_reply(req_id, deadline)
        except AsrError:
            self._handle_failure()
            raise
        except (OSError, ValueError, FrameError) as exc:
            self._handle_failure()
            raise AsrUnavailable("ASR 通信失败：%s" % exc) from exc
        if frame.get("op") == OP_ERROR:
            message = str(frame.get("message") or "ASR 内部错误")[:500]
            kind = str(frame.get("kind") or "asr")
            if kind == "model":
                raise AsrUnavailable(message)
            raise AsrError(message, kind=kind)
        try:
            self._conn.settimeout(self.request_timeout_s)
        except OSError:
            pass
        result = {"text": str(frame.get("text") or ""),
                  "language": frame.get("language") or self.language,
                  "duration_s": float(frame.get("duration_s") or 0.0),
                  "asr_s": float(frame.get("asr_s") or 0.0),
                  "vad_segments": int(frame.get("vad_segments") or 0),
                  "segments": list(frame.get("segments") or [])}
        log.debug("ASR 转写完成：%.3fs 音频 → %d 字符（asr_s=%.3f, "
                  "vad_segments=%d）", result["duration_s"],
                  len(result["text"]), result["asr_s"],
                  result["vad_segments"])
        return result

    def _handle_failure(self) -> None:
        """转写失败/超时：回收子进程并置 error，下一次请求重启。

        只回收不立即重启：把重启成本放到下一次请求，避免故障时无限重启
        循环；HTTP 层收到 AsrUnavailable 并带 Retry-After。
        """
        self.metrics["restarts_total"] += 1
        self.state = "error"
        self.last_error = self._stderr_tail(500) or "transcription failed"
        self._teardown(kill=True)


def build_manager(asr_cfg, *, transport: str = "auto",
                  fake: bool = False) -> AsrManager:
    """按 `cfg.asr` 构造管理器（`asr.enabled=false` 时调用方不应调用）。"""
    return AsrManager(
        getattr(asr_cfg, "model_dir", "/var/lib/rkllm/asr"),
        num_threads=int(getattr(asr_cfg, "num_threads", 4) or 4),
        language=str(getattr(asr_cfg, "language", "auto") or "auto"),
        vad=bool(getattr(asr_cfg, "vad", True)),
        max_seconds=int(getattr(asr_cfg, "max_seconds", 60) or 60),
        transport=transport, fake=fake)


__all__ = ["AsrManager", "AsrError", "AsrUnavailable", "AsrTimeout", "AsrBusy",
           "build_manager", "SAMPLE_RATE"]
