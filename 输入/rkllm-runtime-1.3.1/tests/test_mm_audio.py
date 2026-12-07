"""语音（ASR）多模态测试：配置/caps、HTTP 端点、子进程协议、MCP 工具。

覆盖（待办事项 §3.3/§3.4）：
1. 真实 `load_config()`（临时环境变量/K 表默认值）+ 真实 `create_app()` +
   FastAPI `TestClient`：multipart 上传 → json/text 响应；不 monkeypatch
   load_config；
2. multipart 解析、WAV 解码（16-bit / 8-bit / 24-bit / stereo / 重采样）；
3. `asr.enabled=false` → 端点 501 + caps unsupported；
   启用但依赖/模型缺失 → 503 + Retry-After + 可执行修复命令（不静默降级）；
4. response_format（srt/vtt/verbose_json → 501）、非法参数、超长音频；
5. ASR 管理器的真实子进程路径（`--fake` 引擎，走 frames.py UDS/TCP 帧协议）；
6. MCP `local_llm_transcribe`：工具 schema、inputSchema、handler、
   multipart 请求形状、tools/call 同步路径、mcp.tools 白名单；
7. sherpa-onnx 真机转写仅在板端/装有依赖时运行（本地 skip）。
"""

from __future__ import annotations

import array
import base64
import io
import json
import math
import os
import socket
import struct
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from rkllm import caps
from rkllm.config import load_config
from rkllm.server import asr as asr_mod
from rkllm.server.app import create_app
from rkllm.server.routes import audio as audio_route

SR = 16000


# ---------------------------------------------------------------------------
# 工具函数：造 WAV / 假管理器
# ---------------------------------------------------------------------------

def _pcm16(samples: list[float]) -> bytes:
    return b"".join(struct.pack("<h", max(-32768, min(32767, int(x * 32767))))
                    for x in samples)


def make_wav(seconds: float = 0.5, *, rate: int = SR, channels: int = 1,
             sampwidth: int = 2, freq: float = 440.0,
             amplitude: float = 0.5) -> bytes:
    frames = int(seconds * rate)
    mono = [amplitude * math.sin(2 * math.pi * freq * i / rate)
            for i in range(frames)]
    if sampwidth == 2:
        payload = b"".join(
            _pcm16([value] * channels) for value in mono)
    elif sampwidth == 1:
        payload = b"".join(
            bytes(max(0, min(255, int(value * 127 + 128)))
                  for _ in range(channels)) for value in mono)
    elif sampwidth == 3:
        payload = b"".join(
            int(value * 8388607).to_bytes(3, "little", signed=True) * channels
            for value in mono)
    else:                                   # pragma: no cover
        raise AssertionError(sampwidth)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sampwidth)
        handle.setframerate(rate)
        handle.writeframes(payload)
    return buf.getvalue()


def make_cfg(**env):
    """真实 load_config（不 monkeypatch）；env 覆盖按 RKLLM_* 键名传。"""
    return load_config(env=dict(env))


class FakeAsrManager:
    """替身：记录调用参数、返回固定文本；不 spawn 子进程、不加载模型。"""

    def __init__(self, *, text: str = "这是一段测试转写", language: str = "auto",
                 max_seconds: int = 60, fail: Exception | None = None):
        self.text = text
        self.language = language
        self.max_seconds = max_seconds
        self.vad = True
        self.model_dir = "/fake/asr"
        self.fail = fail
        self.calls: list[dict] = []
        self.started = 0
        self.stopped = 0

    def preflight(self) -> None:
        return None

    def status(self) -> dict:
        return {"enabled": True, "state": "ready",
                "model_dir": self.model_dir, "language": self.language,
                "vad": self.vad, "max_seconds": self.max_seconds,
                "restarts": 0, "last_error": None}

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1

    def transcribe(self, samples, *, language=None, timeout_s=None):
        self.calls.append({"count": len(samples), "language": language,
                           "timeout_s": timeout_s})
        if self.fail is not None:
            raise self.fail
        duration = len(samples) / SR
        return {"text": self.text, "language": self.language,
                "duration_s": duration, "asr_s": 0.1,
                "vad_segments": 2 if self.text else 0,
                "segments": ([{"id": 0, "start_s": 0.0,
                               "end_s": round(duration / 2, 3),
                               "text": self.text},
                              {"id": 1, "start_s": round(duration / 2, 3),
                               "end_s": round(duration, 3),
                               "text": self.text + "2"}]
                             if self.text else [])}


def _client_with_manager(cfg, manager):
    """创建真实 app，但把 ASR 管理器替换成替身（HTTP 层仍真实）。"""
    app = create_app(cfg, supervisor=None)
    app.state.asr = manager
    return TestClient(app), app


def _post_audio(client, wav_bytes, *, url="/v1/audio/transcriptions",
                wav_name="a.wav", fields=None):
    data = {"model": "whisper-1"}
    if fields:
        data.update(fields)
    return client.post(url, files={"file": (wav_name, wav_bytes,
                                            "audio/wav")}, data=data)


# ---------------------------------------------------------------------------
# 1. multipart 解析 / WAV 解码（纯函数）
# ---------------------------------------------------------------------------

def _multipart_body(boundary: str, parts: list[tuple[str, str, bytes]]) -> bytes:
    out = bytearray()
    for name, filename, data in parts:
        out += ("--%s\r\n" % boundary).encode()
        if filename:
            out += ('Content-Disposition: form-data; name="%s"; filename="%s"'
                    "\r\nContent-Type: application/octet-stream\r\n\r\n"
                    % (name, filename)).encode()
        else:
            out += ('Content-Disposition: form-data; name="%s"\r\n\r\n'
                    % name).encode()
        out += data + b"\r\n"
    out += ("--%s--\r\n" % boundary).encode()
    return bytes(out)


def test_parse_multipart_fields_and_binary_payload():
    wav = make_wav(0.2)
    body = _multipart_body("XyZ", [("file", "a.wav", wav),
                                   ("model", "", b"whisper-1"),
                                   ("language", "", b"zh")])
    fields = audio_route.parse_multipart(
        body, "multipart/form-data; boundary=XyZ")
    assert set(fields) == {"file", "model", "language"}
    assert fields["file"][0] == "a.wav" and fields["file"][1] == wav
    assert fields["model"][1] == b"whisper-1"


def test_parse_multipart_missing_boundary_rejected():
    with pytest.raises(audio_route.AudioDecodeError):
        audio_route.parse_multipart(b"--x--\r\n", "multipart/form-data")


def test_decode_wav_16bit_16k_mono():
    wav = make_wav(1.0)
    samples, duration = audio_route.decode_wav(wav)
    assert abs(duration - 1.0) < 0.01
    assert len(samples) == SR
    assert max(abs(value) for value in samples) > 0.1


def test_decode_wav_stereo_downmix_and_resample():
    wav = make_wav(0.5, rate=48000, channels=2)
    samples, duration = audio_route.decode_wav(wav)
    assert abs(duration - 0.5) < 0.01
    assert abs(len(samples) - SR * 0.5) < 80      # 16k 重采样后长度
    assert max(abs(value) for value in samples) > 0.1


def test_decode_wav_8bit_and_24bit():
    for width in (1, 3):
        wav = make_wav(0.2, sampwidth=width)
        samples, _ = audio_route.decode_wav(wav)
        assert len(samples) == int(SR * 0.2)
        assert max(abs(value) for value in samples) > 0.1


def test_decode_wav_silence_is_zero_and_empty_rejected():
    silence = make_wav(0.3, amplitude=0.0)
    samples, _ = audio_route.decode_wav(silence)
    assert max(abs(value) for value in samples) == 0.0
    with pytest.raises(audio_route.AudioDecodeError):
        audio_route.decode_wav(b"RIFF\x00\x00\x00\x00WAVEnope")


def test_decode_non_wav_without_ffmpeg_errors_clearly():
    if __import__("shutil").which("ffmpeg"):
        pytest.skip("本机有 ffmpeg，缺失分支在板端验证")
    with pytest.raises(audio_route.AudioDecodeError) as info:
        audio_route.decode_audio(b"not audio at all", timeout_s=10)
    assert "ffmpeg" in str(info.value)


# ---------------------------------------------------------------------------
# 2. HTTP 端点：真实 create_app + TestClient（管理器为替身）
# ---------------------------------------------------------------------------

def test_transcription_json_success_and_wav_decoded():
    cfg = make_cfg()
    manager = FakeAsrManager(text="你好世界")
    client, app = _client_with_manager(cfg, manager)
    with client:
        response = _post_audio(client, make_wav(0.5),
                               fields={"language": "auto",
                                       "response_format": "json"})
    assert response.status_code == 200, response.text
    assert response.json() == {"text": "你好世界"}
    assert response.headers["X-RKLLM-ASR-Language"] == "auto"
    assert float(response.headers["X-RKLLM-ASR-Audio-Seconds"]) == pytest.approx(
        0.5, abs=0.02)
    assert manager.calls and manager.calls[0]["count"] == int(SR * 0.5)


def test_transcription_text_response_is_plain_text():
    cfg = make_cfg()
    client, _app = _client_with_manager(cfg, FakeAsrManager(text="纯文本结果"))
    with client:
        response = _post_audio(client, make_wav(0.2),
                               fields={"response_format": "text"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "纯文本结果"


def test_transcription_root_alias_works():
    cfg = make_cfg()
    client, _app = _client_with_manager(cfg, FakeAsrManager(text="别名"))
    with client:
        response = _post_audio(client, make_wav(0.2),
                               url="/audio/transcriptions")
    assert response.status_code == 200
    assert response.json()["text"] == "别名"


def test_srt_timestamps():
    cfg = make_cfg()
    client, _app = _client_with_manager(cfg, FakeAsrManager(text="你好"))
    with client:
        response = _post_audio(client, make_wav(0.4),
                               fields={"response_format": "srt"})
    assert response.status_code == 200
    assert "application/x-subrip" in response.headers["content-type"]
    body = response.text
    assert "1\n00:00:00,000 -->" in body
    assert "你好" in body
    assert response.headers["X-RKLLM-ASR-Segments"] == "2"


def test_vtt_timestamps():
    cfg = make_cfg()
    client, _app = _client_with_manager(cfg, FakeAsrManager(text="你好"))
    with client:
        response = _post_audio(client, make_wav(0.4),
                               fields={"response_format": "vtt"})
    assert response.status_code == 200
    assert "text/vtt" in response.headers["content-type"]
    assert response.text.startswith("WEBVTT")
    assert "00:00:00.000 -->" in response.text


def test_verbose_json_has_segments_and_start_end():
    cfg = make_cfg()
    client, _app = _client_with_manager(cfg, FakeAsrManager(text="你好"))
    with client:
        response = _post_audio(client, make_wav(0.4),
                               fields={"response_format": "verbose_json"})
    assert response.status_code == 200
    data = response.json()
    assert data["task"] == "transcribe"
    assert data["text"] == "你好"
    assert data["duration"] > 0
    assert len(data["segments"]) == 2
    first = data["segments"][0]
    assert first["start"] == 0.0
    assert first["end"] > first["start"]
    assert first["text"] == "你好"


def test_invalid_response_format_400():
    cfg = make_cfg()
    client, _app = _client_with_manager(cfg, FakeAsrManager())
    with client:
        response = _post_audio(client, make_wav(0.2),
                               fields={"response_format": "nope"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_response_format"


def test_missing_file_and_non_multipart_400():
    cfg = make_cfg()
    client, _app = _client_with_manager(cfg, FakeAsrManager())
    with client:
        missing = client.post("/v1/audio/transcriptions",
                              files={"model": (None, "whisper-1")})
        not_multi = client.post("/v1/audio/transcriptions",
                                json={"file": "x"})
        empty = client.post("/v1/audio/transcriptions", files={
            "file": ("a.wav", b"", "audio/wav")})
    assert missing.status_code == 400
    assert missing.json()["error"]["code"] == "missing_file"
    assert not_multi.status_code == 400
    assert not_multi.json()["error"]["code"] == "invalid_content_type"
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "empty_file"


def test_language_conflict_400_and_matching_ok():
    cfg = make_cfg(RKLLM_ASR_LANGUAGE="en")
    manager = FakeAsrManager(language="en")
    client, _app = _client_with_manager(cfg, manager)
    with client:
        conflict = _post_audio(client, make_wav(0.2),
                               fields={"language": "zh"})
        matching = _post_audio(client, make_wav(0.2),
                               fields={"language": "en"})
    assert conflict.status_code == 400
    assert conflict.json()["error"]["code"] == "unsupported_parameter"
    assert matching.status_code == 200


def test_invalid_language_and_temperature_400():
    cfg = make_cfg()
    client, _app = _client_with_manager(cfg, FakeAsrManager())
    with client:
        bad_lang = _post_audio(client, make_wav(0.2), fields={"language": "xx"})
        bad_temp = _post_audio(client, make_wav(0.2),
                               fields={"temperature": "abc"})
        out_temp = _post_audio(client, make_wav(0.2),
                               fields={"temperature": "2"})
    assert bad_lang.status_code == 400
    assert bad_lang.json()["error"]["code"] == "invalid_language"
    assert bad_temp.status_code == 400
    assert out_temp.status_code == 400


def test_audio_over_single_limit_auto_jobs():
    cfg = make_cfg(RKLLM_ASR_MAX_SECONDS="1")
    manager = FakeAsrManager(max_seconds=1)
    client, _app = _client_with_manager(cfg, manager)
    with client:
        response = _post_audio(client, make_wav(2.0))
    assert response.status_code == 202
    assert response.json()["object"] == "audio.transcription.job"
    assert response.json()["status"] in ("queued", "running", "succeeded")


def test_extra_multipart_fields_ignored():
    cfg = make_cfg()
    manager = FakeAsrManager(text="ignored")
    client, _app = _client_with_manager(cfg, manager)
    with client:
        response = _post_audio(client, make_wav(0.2),
                               fields={"prompt": "x", "model": "whisper-1",
                                       "timestamp_granularities[]": "word"})
    assert response.status_code == 200
    assert response.json()["text"] == "ignored"


# ---------------------------------------------------------------------------
# 3. 禁用 / 依赖缺失语义 + caps 同源
# ---------------------------------------------------------------------------

def test_asr_disabled_returns_501_and_caps_unsupported():
    cfg = make_cfg(RKLLM_ASR_ENABLED="0")
    assert caps.endpoint_tier("audio.transcriptions", cfg) == "unsupported"
    app = create_app(cfg, supervisor=None)
    assert app.state.asr is None
    client = TestClient(app)
    with client:
        response = _post_audio(client, make_wav(0.2))
        capabilities = client.get("/v1/capabilities").json()
    assert response.status_code == 501
    assert response.json()["error"]["code"] == "unsupported_endpoint"
    assert capabilities["endpoints"]["audio.transcriptions"] == "unsupported"


def test_asr_enabled_without_dependency_503_with_fix_hint():
    # 本地 CI 没有 sherpa-onnx/模型：真实管理器应给出 503 + 可执行修复命令，
    # 而不是空转写或 500。
    if __import__("importlib.util", fromlist=["find_spec"]).find_spec(
            "sherpa_onnx") is not None:
        pytest.skip("本机装了 sherpa-onnx，缺失分支在干净环境验证")
    cfg = make_cfg()
    assert caps.endpoint_tier("audio.transcriptions", cfg) == "native"
    app = create_app(cfg, supervisor=None)
    with TestClient(app) as client:
        response = _post_audio(client, make_wav(0.2))
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "asr_unavailable"
    assert "sherpa" in error["message"]
    assert response.headers.get("Retry-After")
    # 启动失败必须留痕（日志 ERROR），不是静默降级
    assert app.state.asr_error


def test_manager_errors_map_to_http_codes():
    cases = [
        (asr_mod.AsrBusy("忙", retry_after_s=2), 503, "asr_unavailable"),
        (asr_mod.AsrTimeout("超时", retry_after_s=5), 503, "asr_unavailable"),
        (asr_mod.AsrUnavailable("不可用", retry_after_s=7), 503,
         "asr_unavailable"),
        (asr_mod.AsrError("内部错", kind="asr"), 500, "asr_error"),
    ]
    for exc, status, code in cases:
        cfg = make_cfg()
        client, _app = _client_with_manager(cfg, FakeAsrManager(fail=exc))
        with client:
            response = _post_audio(client, make_wav(0.2))
        assert response.status_code == status, (exc, response.text)
        assert response.json()["error"]["code"] == code


def test_health_reports_asr_state():
    cfg = make_cfg()
    client, _app = _client_with_manager(cfg, FakeAsrManager(text="health"))
    data = client.get("/health").json()
    assert data["asr"]["enabled"] is True
    assert data["asr"]["state"] == "ready"
    assert data["asr"]["language"] == "auto"


def test_health_reports_disabled_asr():
    cfg = make_cfg(RKLLM_ASR_ENABLED="0")
    client = TestClient(create_app(cfg, supervisor=None))
    data = client.get("/health").json()
    assert data["asr"] == {"enabled": False, "state": "disabled"}


# ---------------------------------------------------------------------------
# 4. ASR 管理器 ↔ 子进程（真实 frames.py 帧协议，--fake 引擎）
# ---------------------------------------------------------------------------

def test_asr_manager_fake_subprocess_roundtrip():
    manager = asr_mod.AsrManager("/nonexistent-model-dir", fake=True,
                                 transport="tcp", load_timeout_s=60,
                                 request_timeout_s=60, max_seconds=10)
    try:
        manager.preflight()               # fake 模式跳过依赖检查
        manager.start()
        assert manager.state == "ready"
        samples = array.array("f", ([0.3, -0.3] * 4000))    # 0.5 s 非静音
        result = manager.transcribe(samples, timeout_s=60)
        assert result["text"] == "fake transcript"
        assert result["duration_s"] == pytest.approx(0.5, abs=0.01)
        # 静音（全零）→ 空文本，覆盖 OpenAI 空 text 语义
        silent = manager.transcribe(array.array("f", bytes(4 * SR)),
                                    timeout_s=60)
        assert silent["text"] == ""
    finally:
        manager.stop()
    assert manager.state == "stopped"


def test_asr_manager_rejects_missing_model_dir():
    if __import__("importlib.util", fromlist=["find_spec"]).find_spec(
            "sherpa_onnx") is not None:
        pytest.skip("本机装了 sherpa-onnx，缺失分支在干净环境验证")
    manager = asr_mod.AsrManager("/nonexistent-model-dir", fake=False)
    with pytest.raises(asr_mod.AsrUnavailable) as info:
        manager.preflight()
    # 依赖缺失优先报安装命令（比模型清单更前置）；两条修复路径都要可执行
    message = str(info.value)
    assert "sherpa" in message and "pip" in message
    assert "asr.enabled=false" in message


def test_asr_manager_fake_start_is_idempotent():
    manager = asr_mod.AsrManager("/nonexistent-model-dir", fake=True,
                                 transport="tcp")
    try:
        manager.start()
        before = manager.metrics["restarts_total"]
        manager.start()                   # 已 ready：不重复 spawn
        assert manager.state == "ready"
        assert manager.metrics["restarts_total"] == before
    finally:
        manager.stop()


# ---------------------------------------------------------------------------
# 5. MCP local_llm_transcribe
# ---------------------------------------------------------------------------

def _mcp_handlers(backend, cfg=None):
    from rkllm.mcp import tools
    cfg = dict(cfg or {"default_temperature": 0.3, "default_max_tokens": 512,
                       "max_result_chars": 20000, "batch_max_segments": 20})
    return tools.build_handlers(backend, cfg, jobs=None)


class _FakeMcpBackend:
    def __init__(self, text="mcp 转写", error=None):
        self.text = text
        self.error = error
        self.calls: list[dict] = []

    def chat(self, *args, **kwargs):     # pragma: no cover - 本测试不用
        return {"text": "x"}

    def status(self):
        return {}

    def transcribe(self, audio, **kwargs):
        self.calls.append({"audio": bytes(audio), **kwargs})
        if self.error is not None:
            raise self.error
        return {"text": self.text, "language": kwargs.get("language", "auto"),
                "duration_s": 0.5,
                "segments": ([{"id": 0, "start": 0.1, "end": 0.4,
                               "text": self.text}] if self.text else [])}

    def start_audio_upload(self):
        self.calls.append({"upload": True})
        return {"job_id": "aud_test", "status": "uploading"}

    def append_audio_chunk(self, job_id, data, *, last=False):
        self.calls.append({"chunk": len(data), "last": last})
        return {"job_id": job_id, "status": "queued" if last else "uploading"}


def test_mcp_tool_definition_has_transcribe_schema():
    from rkllm.mcp import tools
    definitions = {item["name"]: item for item in tools.tool_definitions()}
    assert "local_llm_transcribe" in definitions
    schema = definitions["local_llm_transcribe"]["inputSchema"]
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"audio_path", "audio_base64",
                                        "language", "response_format"}
    assert set(schema["properties"]["language"]["enum"]) == {
        "auto", "zh", "en", "ja", "ko", "yue"}
    assert "required" not in schema          # 二选一由 handler 校验


def test_mcp_transcribe_handler_base64_and_path(tmp_path):
    backend = _FakeMcpBackend(text="mcp 转写结果")
    handlers = _mcp_handlers(backend)
    payload = make_wav(0.2)
    encoded = base64.b64encode(payload).decode()
    result = handlers["transcribe"]({"audio_base64": encoded,
                                     "language": "zh"})
    assert result["content"][0]["text"] == "mcp 转写结果"
    assert result["_meta"]["bytes"] == len(payload)
    assert backend.calls[-1]["language"] == "zh"

    audio_file = tmp_path / "a.wav"
    audio_file.write_bytes(payload)
    result = handlers["transcribe"]({"audio_path": str(audio_file),
                                     "response_format": "text"})
    assert result["content"][0]["text"] == "mcp 转写结果"
    assert backend.calls[-1]["response_format"] == "text"


def test_mcp_transcribe_verbose_json_returns_segments():
    backend = _FakeMcpBackend(text="带时间戳")
    handlers = _mcp_handlers(backend)
    encoded = base64.b64encode(make_wav(0.2)).decode()
    result = handlers["transcribe"]({"audio_base64": encoded,
                                     "response_format": "verbose_json"})
    assert backend.calls[-1]["response_format"] == "verbose_json"
    assert result["_meta"]["segments"][0]["text"] == "带时间戳"
    assert result["structuredContent"]["segments"][0]["start"] == 0.1
    assert result["content"][0]["text"] == "带时间戳"


def test_mcp_transcribe_srt_passthrough():
    backend = _FakeMcpBackend(text="1\n00:00:00,000 --> 00:00:00,400\n字幕")
    handlers = _mcp_handlers(backend)
    encoded = base64.b64encode(make_wav(0.2)).decode()
    result = handlers["transcribe"]({"audio_base64": encoded,
                                     "response_format": "srt"})
    assert backend.calls[-1]["response_format"] == "srt"
    assert "00:00:00,000" in result["content"][0]["text"]


def test_mcp_transcribe_large_file_auto_job(tmp_path):
    backend = _FakeMcpBackend(text="long")
    handlers = _mcp_handlers(backend)
    audio = tmp_path / "long.wav"
    audio.write_bytes(b"x" * (7 * 1024 * 1024 + 1))
    result = handlers["transcribe"]({"audio_path": str(audio)})
    assert result["_meta"]["job_kind"] == "audio"
    assert result["_meta"]["job_id"] == "aud_test"
    assert any(call.get("upload") for call in backend.calls)
    assert any(call.get("last") for call in backend.calls)


@pytest.mark.parametrize("arguments", [
    {},
    {"audio_base64": "eA==", "audio_path": "/tmp/x.wav"},
    {"audio_path": "/no/such/audio.wav"},
    {"audio_base64": "!!!not-base64!!!"},
    {"audio_base64": "eA==", "language": "xx"},
    {"audio_base64": "eA==", "response_format": "nope"},
    {"audio_base64": ""},
])
def test_mcp_transcribe_invalid_arguments(arguments):
    from rkllm.mcp.protocol import JsonRpcError
    handlers = _mcp_handlers(_FakeMcpBackend())
    with pytest.raises(JsonRpcError):
        handlers["transcribe"](arguments)


def test_mcp_transcribe_empty_text_is_error():
    handlers = _mcp_handlers(_FakeMcpBackend(text=""))
    result = handlers["transcribe"]({"audio_base64": "UklGRg=="})
    assert result.get("isError") is True
    assert "未识别" in result["content"][0]["text"]


def test_mcp_transcribe_oversize_auto_job():
    from rkllm.mcp import tools
    handlers = _mcp_handlers(_FakeMcpBackend())
    huge = base64.b64encode(b"x" * (tools.MAX_AUDIO_BYTES + 10)).decode()
    result = handlers["transcribe"]({"audio_base64": huge})
    assert result["_meta"]["job_kind"] == "audio"
    assert result["_meta"]["job_id"] == "aud_test"


def test_mcp_tools_whitelist_accepts_transcribe():
    from rkllm.mcp.__main__ import _TOOL_SHORT, _validate_cfg, default_cfg
    assert "transcribe" in _TOOL_SHORT
    cfg = default_cfg("http://127.0.0.1:8080/v1", "")
    cfg["tools"] = ["transcribe"]
    _validate_cfg(cfg)
    assert cfg["tools"] == ["transcribe"]


def test_mcp_stdio_tools_call_transcribe_is_sync():
    """tools/call local_llm_transcribe 必须同步返回结果（不转 job）。"""
    from rkllm.mcp.__main__ import default_cfg
    from rkllm.mcp.stdio import StdioServer
    cfg = default_cfg("http://127.0.0.1:9/v1", "")
    cfg["tools"] = ["transcribe"]
    backend = _FakeMcpBackend(text="stdio 转写")
    server = StdioServer(backend, cfg, model_class="4b")
    try:
        result = server._tools_call({
            "name": "local_llm_transcribe",
            "arguments": {"audio_base64": base64.b64encode(
                make_wav(0.1)).decode()}})
        assert result["content"][0]["text"] == "stdio 转写"
        assert "job_id" not in json.dumps(result)
        assert backend.calls, "backend.transcribe 未被调用"
        # 白名单外的工具不暴露；transcribe 在列表里
        names = [d["name"] for d in _tools_list_names(server)]
        assert "local_llm_transcribe" in names
    finally:
        _stop_stdio(server)


def _tools_list_names(server):
    from rkllm.mcp import tools as tools_mod
    prefix = server.cfg["tool_prefix"]
    return [d for d in tools_mod.tool_definitions(prefix)
            if server._tool_enabled(
                d["name"][len(prefix):]
                if prefix and d["name"].startswith(prefix) else d["name"])]


def _stop_stdio(server):
    """测试用：停掉 StdioServer 的后台线程池（生产路径走 serve_forever 退出）。"""
    server._board_refresh_stop.set()
    server._pool.shutdown(wait=False, cancel_futures=True)
    server._control_pool.shutdown(wait=False, cancel_futures=True)


def test_mcp_stdio_disabled_tool_raises_invalid_params():
    from rkllm.mcp.__main__ import default_cfg
    from rkllm.mcp.protocol import JsonRpcError
    from rkllm.mcp.stdio import StdioServer
    cfg = default_cfg("http://127.0.0.1:9/v1", "")
    cfg["tools"] = ["ask"]                    # transcribe 未在白名单
    server = StdioServer(_FakeMcpBackend(), cfg, model_class="4b")
    try:
        with pytest.raises(JsonRpcError):
            server._tools_call({"name": "local_llm_transcribe",
                                "arguments": {}})
    finally:
        _stop_stdio(server)


def test_mcp_http_backend_transcribe_multipart_shape():
    """HttpBackend.transcribe 必须发 multipart 到 /audio/transcriptions。"""
    from rkllm.mcp.backend import HttpBackend
    captured: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length)
            captured.append({"path": self.path, "body": body,
                             "ctype": self.headers.get("Content-Type", ""),
                             "auth": self.headers.get("Authorization", "")})
            raw = json.dumps({"text": "板端转写"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = HttpBackend("http://127.0.0.1:%d/v1"
                              % server.server_address[1], api_key="k")
        result = backend.transcribe(make_wav(0.2), filename="a.wav",
                                    language="zh", response_format="json",
                                    timeout_s=20)
    finally:
        server.shutdown()
    assert result["text"] == "板端转写"
    assert captured and captured[0]["path"] == "/v1/audio/transcriptions"
    assert captured[0]["ctype"].startswith("multipart/form-data; boundary=")
    assert b'name="file"; filename="a.wav"' in captured[0]["body"]
    assert b'name="language"' in captured[0]["body"]
    assert captured[0]["auth"] == "Bearer k"


def test_mcp_http_backend_transcribe_error_mapping():
    from rkllm.mcp.backend import BackendError, HttpBackend

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            raw = json.dumps({"error": {"message": "asr disabled",
                                        "code": "unsupported"}}).encode()
            self.send_response(501)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = HttpBackend("http://127.0.0.1:%d/v1"
                              % server.server_address[1])
        with pytest.raises(BackendError) as info:
            backend.transcribe(make_wav(0.1), timeout_s=20)
    finally:
        server.shutdown()
    assert info.value.kind == "unsupported"
    assert info.value.http_status == 501


# ---------------------------------------------------------------------------
# 6. 真机/装有 sherpa-onnx 时才跑（板端证据另记）
# ---------------------------------------------------------------------------

def _sherpa_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("sherpa_onnx") is not None


@pytest.mark.skipif(not _sherpa_available(),
                    reason="需要板端 sherpa-onnx + SenseVoice 模型（board-only）")
def test_sensevoice_real_transcription_in_process():
    from rkllm.worker.asr_main import SenseVoiceEngine
    model_dir = os.environ.get("RKLLM_ASR_MODEL_DIR", "/var/lib/rkllm/asr")
    wav_path = os.environ.get("RKLLM_ASR_TEST_WAV",
                              os.path.join(model_dir, "test_wavs", "zh.wav"))
    if not (os.path.isfile(wav_path) and os.path.isdir(model_dir)):
        pytest.skip("板端模型/样例音频不存在")
    engine = SenseVoiceEngine(model_dir, num_threads=4, language="auto",
                              vad=True, max_seconds=60)
    with wave.open(wav_path, "rb") as handle:
        values = array.array("h")
        values.frombytes(handle.readframes(handle.getnframes()))
    samples = array.array("f", (value / 32768.0 for value in values))
    result = engine.transcribe(samples)
    assert result["text"], result
    assert result["duration_s"] > 0
