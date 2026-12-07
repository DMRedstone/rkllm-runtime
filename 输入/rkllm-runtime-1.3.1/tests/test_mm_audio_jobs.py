"""长音频自动任务：60s 分段、时间戳合并、分块上传与自动转 job。"""
from __future__ import annotations

import io
import sys
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "src"))

from rkllm.config import load_config              # noqa: E402
from rkllm.server.audio_jobs import AudioJobManager  # noqa: E402
from rkllm.server.app import create_app          # noqa: E402


def make_wav(seconds: float, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\0\0" * int(seconds * rate))
    return buf.getvalue()


class FakeAsr:
    language = "auto"
    max_seconds = 60

    def __init__(self):
        self.calls = 0

    def transcribe(self, samples, *, language=None, timeout_s=None):
        self.calls += 1
        duration = len(samples) / 16000.0
        return {"text": "段落%d" % self.calls,
                "language": "auto", "duration_s": duration, "asr_s": 0.01,
                "vad_segments": 1,
                "segments": [{"id": 0, "start_s": 0.0,
                              "end_s": round(duration, 3),
                              "text": "段落%d" % self.calls}]}


def _wait(manager, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        if job["status"] in ("succeeded", "failed", "cancelled"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish: %r" % manager.get(job_id))


def test_local_path_job_splits_60s_and_merges_segments(tmp_path):
    wav = tmp_path / "long.wav"
    wav.write_bytes(make_wav(130.0))
    mgr = AudioJobManager(upload_dir=str(tmp_path / "up"))
    asr = FakeAsr()
    job = mgr.submit(str(wav), asr)
    done = _wait(mgr, job["job_id"])
    assert done["status"] == "succeeded"
    assert done["result"]["chunks"] == 3
    assert done["result"]["duration"] == pytest.approx(130.0, abs=0.1)
    assert len(done["result"]["segments"]) == 3
    assert done["result"]["segments"][1]["start"] > 50
    assert done["result"]["segments"][-1]["end"] <= 130.1


def test_http_job_endpoint_and_poll(tmp_path):
    wav = tmp_path / "long.wav"
    wav.write_bytes(make_wav(70.0))
    cfg = load_config(env={})
    app = create_app(cfg, supervisor=None)
    app.state.asr = FakeAsr()
    client = TestClient(app)
    with client:
        resp = client.post("/v1/audio/transcriptions/jobs",
                           json={"audio_path": str(wav)})
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            data = client.get("/v1/audio/transcriptions/jobs/" + job_id).json()
            if data["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.02)
    assert data["status"] == "succeeded"
    assert data["result"]["chunks"] == 2


def test_chunk_upload_job(tmp_path):
    cfg = load_config(env={})
    app = create_app(cfg, supervisor=None)
    app.state.asr = FakeAsr()
    client = TestClient(app)
    payload = make_wav(65.0)
    with client:
        created = client.post("/v1/audio/transcriptions/jobs/upload")
        assert created.status_code == 202
        job_id = created.json()["job_id"]
        half = len(payload) // 2
        assert client.post(
            "/v1/audio/transcriptions/jobs/%s/chunks?last=0" % job_id,
            content=payload[:half]).status_code == 202
        assert client.post(
            "/v1/audio/transcriptions/jobs/%s/chunks?last=1" % job_id,
            content=payload[half:]).status_code == 202
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            data = client.get("/v1/audio/transcriptions/jobs/" + job_id).json()
            if data["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.02)
    assert data["status"] == "succeeded"
    assert data["result"]["chunks"] == 2


def test_sync_endpoint_auto_jobs_over_max_seconds(tmp_path):
    wav = tmp_path / "long.wav"
    wav.write_bytes(make_wav(65.0))
    cfg = load_config(env={"RKLLM_ASR_MAX_SECONDS": "60"})
    app = create_app(cfg, supervisor=None)
    app.state.asr = FakeAsr()
    client = TestClient(app)
    with client:
        resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("long.wav", wav.read_bytes(), "audio/wav")})
    assert resp.status_code == 202
    assert resp.json()["status"] in ("queued", "running")
