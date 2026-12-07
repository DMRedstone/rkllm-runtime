"""ASR 子进程：sherpa-onnx + SenseVoice（CPU），与推理 worker 并列。

设计（文档/待办事项.md §3.3）：
- **独立进程、CPU 推理**：不占 NPU，可与 LLM 真并行；onnxruntime 的线程/GIL
  行为不受主服务影响；
- **复用 `worker/frames.py` 的 UDS 帧协议**（4 字节大端长度 + UTF-8 JSON），
  不引入第二套 IPC；
- 音频以 float32（16 kHz / mono）原始采样分块发送，避免 8 MiB 单帧上限：
    client → worker: run / chunk* / run_end / ping / shutdown
    worker → client: ready / end / error / state
  一帧 `run` 开启一次转写（带 language 等参数），随后若干 `chunk` 携带
  base64(float32 LE) 采样，`run_end` 触发识别并回 `end`。
- 不在这里做 wav 解码/重采样（标准库 `wave` + ffmpeg 都在 HTTP 进程做，
  见 server/routes/audio.py）：worker 只接收已归一化的 float32 采样。

模型目录（`asr.model_dir`）：
    model.int8.onnx（或 model.onnx）  SenseVoice 模型
    tokens.txt                        tokens 词表
    silero_vad.onnx                   可选；asr.vad=true 时使用
"""

from __future__ import annotations

import argparse
import array
import base64
import json
import logging
import os
import socket
import sys
import threading
import time

from .frames import (PROTOCOL_VERSION, FrameError, read_frame, write_frame)

log = logging.getLogger("rkllm.worker.asr")

# 帧 op（与推理 worker 的 op 同族；run/chunk/run_end 是 ASR 专有的流式上传）
OP_RUN = "run"
OP_CHUNK = "chunk"
OP_RUN_END = "run_end"
OP_ABORT = "abort"
OP_PING = "ping"
OP_SHUTDOWN = "shutdown"
OP_END = "end"
OP_ERROR = "error"
OP_READY = "ready"
OP_STATE = "state"

SAMPLE_RATE = 16000
FLOAT_BYTES = 4
# 单帧原始采样上限（base64 后约 1.33 倍，留足余量低于 frames.MAX_FRAME_BYTES）
CHUNK_BYTES = 512 * 1024
# SenseVoice 支持的语言（asr.language 的枚举在 config.py 同源）
SENSEVOICE_LANGUAGES = ("auto", "zh", "en", "ja", "ko", "yue")


class AsrModelError(RuntimeError):
    """模型/依赖不可用；消息面向运维，含修复命令。"""


# ---------------------------------------------------------------------------
# 引擎：真实 SenseVoice / 测试用 fake
# ---------------------------------------------------------------------------


def _import_sherpa():
    try:
        import sherpa_onnx  # noqa: F401
        return sherpa_onnx
    except Exception as exc:            # ImportError / 平台 so 加载失败
        raise AsrModelError(
            "ASR 依赖缺失：import sherpa_onnx 失败（%s）。"
            "请安装：sudo PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install "
            "--break-system-packages sherpa-onnx" % exc) from exc


class SenseVoiceEngine:
    """sherpa-onnx OfflineRecognizer.from_sense_voice 的薄封装。

    只做"已归一化 float32 采样 → 文本"，不做 wav 解码/重采样/VAD 以外的
    音频处理。VAD 用 sherpa 自带的 silero 实现（配置 asr.vad）。
    进程内单实例、串行调用（worker 单线程处理 run）。
    """

    def __init__(self, model_dir: str, *, num_threads: int = 4,
                 language: str = "auto", vad: bool = True,
                 use_itn: bool = True, max_seconds: int = 60):
        self.model_dir = model_dir
        self.language = language if language in SENSEVOICE_LANGUAGES else "auto"
        self.vad_enabled = bool(vad)
        self.max_seconds = max(1, int(max_seconds))
        self._sherpa = _import_sherpa()
        model_path, tokens_path, vad_path = self._check_files(model_dir)
        try:
            # from_sense_voice(language="") 等价 auto；显式 auto 也接受。
            self._recognizer = self._sherpa.OfflineRecognizer.from_sense_voice(
                model=model_path,
                tokens=tokens_path,
                num_threads=max(1, int(num_threads)),
                sample_rate=SAMPLE_RATE,
                language="" if self.language == "auto" else self.language,
                use_itn=bool(use_itn),
                debug=False,
            )
        except Exception as exc:
            raise AsrModelError(
                "ASR 模型加载失败（model_dir=%s）：%s。"
                "请核对 model.int8.onnx / tokens.txt 是否与 sherpa-onnx 版本匹配。"
                % (model_dir, exc)) from exc
        self._vad = None
        if self.vad_enabled:
            if not vad_path:
                # 显式要求 VAD 但文件缺失：不静默降级——启动即报错并给出清单
                raise AsrModelError(
                    "asr.vad=true 但 %s 下没有 silero_vad.onnx。"
                    "请放置 silero VAD 模型（约 2 MB），或配置 asr.vad=false。"
                    % model_dir)
            self._vad_config = self._sherpa.VadModelConfig()
            self._vad_config.sample_rate = SAMPLE_RATE
            self._vad_config.num_threads = max(1, int(num_threads))
            self._vad_config.silero_vad.model = vad_path
            self._vad_config.silero_vad.threshold = 0.5
            self._vad_config.silero_vad.min_silence_duration = 0.5
            self._vad_config.silero_vad.min_speech_duration = 0.25
            self._vad_config.silero_vad.max_speech_duration = 20
            self._vad = self._sherpa.VoiceActivityDetector(
                self._vad_config, buffer_size_in_seconds=60)

    @staticmethod
    def _check_files(model_dir: str) -> tuple[str, str, str]:
        """返回 (model, tokens, vad)；缺失时抛含清单的可读错误。"""
        if not model_dir or not os.path.isdir(model_dir):
            raise AsrModelError(
                "ASR 模型目录不存在：%r（asr.model_dir）。"
                "请把 SenseVoice 模型放到该目录：model.int8.onnx + tokens.txt "
                "（+ silero_vad.onnx）；或设置 asr.enabled=false 关闭语音。"
                % (model_dir,))
        candidates = ("model.int8.onnx", "model.onnx", "model.onnx.int8.onnx")
        model_path = next((os.path.join(model_dir, name) for name in candidates
                           if os.path.isfile(os.path.join(model_dir, name))), "")
        tokens_path = os.path.join(model_dir, "tokens.txt")
        vad_path = os.path.join(model_dir, "silero_vad.onnx")
        missing = []
        if not model_path:
            missing.append("model.int8.onnx（或 model.onnx）")
        if not os.path.isfile(tokens_path):
            missing.append("tokens.txt")
        if missing:
            raise AsrModelError(
                "ASR 模型文件缺失（%s）：%s。文件清单见 文档/待办事项.md §3.4.4。"
                % (model_dir, "、".join(missing)))
        return model_path, tokens_path, vad_path if os.path.isfile(vad_path) else ""

    def _decode(self, samples: array.array) -> str:
        """对一段采样做离线识别，返回文本（去首尾空白）。"""
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._recognizer.decode_stream(stream)
        result = stream.result
        return str(result.text or "").strip()

    def _decode_segment(self, samples, index: int,
                        start_sample: int) -> dict | None:
        """识别单个 VAD 语音段；返回带时间戳的段，单段失败返回 None。"""
        try:
            text = self._decode(array.array("f", samples))
        except Exception as exc:            # 单段特征提取失败：跳过该段
            log.warning("ASR VAD 段识别失败（已跳过）：%r", exc)
            return None
        text = text.strip()
        if not text:
            return None
        start_s = max(0.0, float(start_sample) / SAMPLE_RATE)
        end_s = start_s + len(samples) / float(SAMPLE_RATE)
        return {"id": index, "start_s": round(start_s, 3),
                "end_s": round(end_s, 3), "text": text}

    def _decode_with_vad(self, samples: array.array) -> tuple[str, list[dict]]:
        """用 silero VAD 切出语音段后逐段识别，返回文本+段时间戳。

        `SpeechSegment.start` 是该段在输入流中的采样下标（sherpa-onnx
        2.x 语义），据此生成 start_s/end_s；无语音时 segments=[]。
        """
        vad = self._vad
        vad.reset()
        window = 512                      # Silero v4/v5 在 16 kHz 的窗口
        first_text: list[str] = []
        segments: list[dict] = []
        cut = 0
        try:
            for offset in range(0, len(samples), window):
                vad.accept_waveform(samples[offset:offset + window])
                while not vad.empty():
                    segment = vad.front
                    vad.pop()
                    cut += 1
                    item = self._decode_segment(
                        segment.samples, len(segments),
                        int(getattr(segment, "start", 0) or 0))
                    if item is not None:
                        segments.append(item)
                        first_text.append(item["text"])
            vad.flush()
            while not vad.empty():
                segment = vad.front
                vad.pop()
                cut += 1
                item = self._decode_segment(
                    segment.samples, len(segments),
                    int(getattr(segment, "start", 0) or 0))
                if item is not None:
                    segments.append(item)
                    first_text.append(item["text"])
        finally:
            vad.reset()
        text = " ".join(first_text).strip()
        if not text and cut:
            # VAD 切出了段但全部识别失败（例如 mel 特征异常）：退回整段识别，
            # 避免把"VAD 优化路径的失败"放大成整个请求失败；时间戳退化为
            # 单段 0-duration，不伪造切分。
            log.warning("ASR VAD 段全部识别失败（segments=%d），回退整段识别",
                        cut)
            text = self._decode(samples)
            if text:
                segments = [{"id": 0, "start_s": 0.0,
                             "end_s": round(len(samples) / SAMPLE_RATE, 3),
                             "text": text}]
        return text, segments

    def transcribe(self, samples: array.array) -> dict:
        duration = len(samples) / float(SAMPLE_RATE)
        if duration > self.max_seconds + 0.05:
            raise AsrModelError(
                "音频时长 %.1fs 超过 asr.max_seconds=%d"
                % (duration, self.max_seconds))
        started = time.monotonic()
        segments: list[dict] = []
        if self.vad_enabled and len(samples) > 0:
            text, segments = self._decode_with_vad(samples)
        elif len(samples) > 0:
            text = self._decode(samples)
            if text:
                segments = [{"id": 0, "start_s": 0.0,
                             "end_s": round(duration, 3), "text": text}]
        else:
            text = ""
        return {"text": text,
                "language": self.language,
                "duration_s": round(duration, 3),
                "asr_s": round(time.monotonic() - started, 3),
                "vad_segments": len(segments),
                "segments": segments}


class FakeAsrEngine:
    """测试/CI 用的零依赖替身：与真实引擎同返回形状。

    识别结果是确定性的，便于断言帧协议与 HTTP 链路；`fake_text` 参数
    可由请求覆盖，用于测试不同文本/空文本路径。
    """

    def __init__(self, max_seconds: int = 60):
        self.max_seconds = max(1, int(max_seconds))
        self.language = "auto"

    def transcribe(self, samples: array.array) -> dict:
        duration = len(samples) / float(SAMPLE_RATE)
        if duration > self.max_seconds + 0.05:
            raise AsrModelError("音频时长 %.1fs 超过 asr.max_seconds=%d"
                                % (duration, self.max_seconds))
        text = ""
        if len(samples) > 0:
            # 采样非零即视为"有语音"，静音返回空串（覆盖 OpenAI 空 text 语义）
            if any(abs(sample) > 1e-6 for sample in samples[:SAMPLE_RATE]):
                text = "fake transcript"
        return {"text": text, "language": self.language,
                "duration_s": round(duration, 3), "asr_s": 0.0,
                "vad_segments": 1 if text else 0,
                "segments": ([{"id": 0, "start_s": 0.0,
                               "end_s": round(duration, 3), "text": text}]
                             if text else [])}


# ---------------------------------------------------------------------------
# worker 进程
# ---------------------------------------------------------------------------


class AsrWorker:
    """单连接、串行处理的 ASR 服务端（与推理 worker 同一进程模型）。"""

    def __init__(self, engine, *, max_seconds: int = 60):
        self.engine = engine
        self.max_seconds = max(1, int(max_seconds))
        self._shutdown = threading.Event()
        self._write_lock = threading.Lock()
        self._conn = None

    def _send(self, wfile, frame: dict) -> bool:
        try:
            with self._write_lock:
                write_frame(wfile, frame)
            return True
        except (OSError, ValueError) as exc:
            log.warning("asr worker 写帧失败（连接已断）：%r", exc)
            self._shutdown.set()
            conn = self._conn
            if conn is not None:
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            return False

    def _run_transcribe(self, wfile, req_id: str, samples: array.array,
                        params: dict) -> None:
        try:
            result = self.engine.transcribe(samples)
        except AsrModelError as exc:
            self._send(wfile, {"op": OP_ERROR, "id": req_id,
                               "message": str(exc)[:500], "kind": "model"})
            return
        except Exception as exc:            # 识别失败不拖垮 worker 进程
            log.exception("asr 识别失败")
            self._send(wfile, {"op": OP_ERROR, "id": req_id,
                               "message": str(exc)[:500], "kind": "asr"})
            return
        frame = {"op": OP_END, "id": req_id, "text": result.get("text", ""),
                 "language": result.get("language", "auto"),
                 "duration_s": result.get("duration_s", 0.0),
                 "asr_s": result.get("asr_s", 0.0),
                 "vad_segments": result.get("vad_segments", 0),
                 "segments": result.get("segments") or []}
        self._send(wfile, frame)

    def serve_connection(self, conn, rfile, wfile) -> None:
        self._conn = conn
        pending_id: str | None = None
        pending_params: dict = {}
        buffer = bytearray()
        try:
            while not self._shutdown.is_set():
                frame = read_frame(rfile)
                if not frame:
                    break                     # EOF：客户端关闭
                op = frame.get("op")
                req_id = str(frame.get("id", ""))
                if op == OP_RUN:
                    if pending_id is not None:
                        self._send(wfile, {"op": OP_ERROR, "id": req_id,
                                           "message": "busy: 上一次转写尚未结束"})
                        continue
                    pending_id = req_id
                    pending_params = frame.get("params") or {}
                    buffer = bytearray()
                elif op == OP_CHUNK:
                    if pending_id is None or req_id != pending_id:
                        continue             # 过期/未知请求的分块直接丢弃
                    try:
                        data = base64.b64decode(frame.get("data") or "",
                                                validate=True)
                    except (ValueError, TypeError) as exc:
                        self._send(wfile, {"op": OP_ERROR, "id": req_id,
                                           "message": "音频分块 base64 非法：%s"
                                                      % exc})
                        pending_id = None
                        continue
                    limit = self.max_seconds * SAMPLE_RATE * FLOAT_BYTES
                    if len(buffer) + len(data) > limit:
                        self._send(wfile, {"op": OP_ERROR, "id": req_id,
                                           "message": "音频超过 asr.max_seconds=%d"
                                                      % self.max_seconds})
                        pending_id = None
                        continue
                    buffer.extend(data)
                elif op == OP_RUN_END:
                    if pending_id is None or req_id != pending_id:
                        continue
                    try:
                        samples = array.array("f")
                        samples.frombytes(bytes(buffer))
                        if sys.byteorder != "little":
                            samples.byteswap()
                        if len(buffer) % FLOAT_BYTES:
                            raise ValueError("采样字节数不是 float32 的整数倍")
                    except (ValueError, TypeError) as exc:
                        self._send(wfile, {"op": OP_ERROR, "id": req_id,
                                           "message": "音频采样非法：%s" % exc})
                    else:
                        self._run_transcribe(wfile, req_id, samples,
                                             pending_params)
                    pending_id = None
                    buffer = bytearray()
                elif op == OP_ABORT:
                    # 当前实现串行处理，未进入转写前可丢弃；转写中由服务端
                    # 超时关连接打断（见 server/asr.py）。这里只清暂存。
                    if pending_id is None or req_id in ("", pending_id):
                        pending_id = None
                        buffer = bytearray()
                elif op == OP_PING:
                    self._send(wfile, {"op": OP_STATE, "state": "ready"})
                elif op == OP_SHUTDOWN:
                    self._shutdown.set()
                    break
        except (FrameError, OSError, ValueError) as exc:
            log.warning("asr worker 连接结束：%r", exc)
        finally:
            for stream in (rfile, wfile):
                try:
                    stream.close()
                except OSError:
                    pass
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()
            self._conn = None

    def serve_forever(self, address: str, *, tcp: bool = False) -> None:
        if tcp:
            host, _, port = address.rpartition(":")
            srv = socket.create_server((host or "127.0.0.1", int(port)))
        else:
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                os.unlink(address)
            except FileNotFoundError:
                pass
            srv.bind(address)
        srv.listen(1)
        first = True
        try:
            while not self._shutdown.is_set():
                conn, _ = srv.accept()
                rfile = wfile = None
                try:
                    if first:
                        # ready 帧走连接本身（与推理 worker 一致）：C 库/onnxruntime
                        # 日志可能写 stdout，不能把 stdout 当协议线。
                        wfile = conn.makefile("wb")
                        try:
                            write_frame(wfile, {"op": OP_READY,
                                                "v": PROTOCOL_VERSION,
                                                "backend": "sherpa-onnx",
                                                "language": getattr(
                                                    self.engine, "language",
                                                    "auto")})
                        finally:
                            try:
                                wfile.close()
                            except OSError:
                                pass
                            wfile = None
                        first = False
                        rfile = conn.makefile("rb")
                        wfile = conn.makefile("wb")
                    else:
                        rfile = conn.makefile("rb")
                        wfile = conn.makefile("wb")
                    self.serve_connection(conn, rfile, wfile)
                except Exception:            # 单个连接失败不杀服务进程
                    log.exception("asr 连接处理异常")
                    try:
                        conn.close()
                    except OSError:
                        pass
        finally:
            srv.close()


# ---------------------------------------------------------------------------
# CLI（由 server/asr.py 拉起）
# ---------------------------------------------------------------------------


def build_engine(args):
    if args.fake:
        return FakeAsrEngine(max_seconds=args.max_seconds)
    return SenseVoiceEngine(args.model_dir,
                            num_threads=args.num_threads,
                            language=args.language,
                            vad=not args.no_vad,
                            use_itn=not args.no_itn,
                            max_seconds=args.max_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rkllm-asr-worker")
    parser.add_argument("--address", required=True,
                        help="unix socket 路径或 host:port（--tcp）")
    parser.add_argument("--tcp", action="store_true",
                        help="用 TCP 而非 unix socket（测试/跨机）")
    parser.add_argument("--model-dir", default="/var/lib/rkllm/asr")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--language", default="auto",
                        choices=SENSEVOICE_LANGUAGES)
    parser.add_argument("--max-seconds", type=int, default=60)
    parser.add_argument("--no-vad", action="store_true",
                        help="关闭 silero VAD 预切分（asr.vad=false）")
    parser.add_argument("--no-itn", action="store_true",
                        help="关闭逆文本归一化（保留原始数字/标点）")
    parser.add_argument("--fake", action="store_true",
                        help="用确定性假引擎（测试/CI，无需 sherpa-onnx）")
    args = parser.parse_args(argv)
    if args.num_threads <= 0 or args.max_seconds <= 0:
        parser.error("--num-threads/--max-seconds 必须为正整数")
    try:
        engine = build_engine(args)
    except AsrModelError as exc:
        # 进程退出码 2 且 stderr 带可读原因：server/asr.py 把 stderr 尾部
        # 原样放进 503/启动错误，运维看到的是修复命令而不是 traceback。
        sys.stderr.write("[rkllm-asr] %s\n" % exc)
        return 2
    try:
        AsrWorker(engine, max_seconds=args.max_seconds).serve_forever(
            args.address, tcp=args.tcp)
    finally:
        destroy = getattr(engine, "destroy", None)
        if callable(destroy):
            try:
                destroy()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
