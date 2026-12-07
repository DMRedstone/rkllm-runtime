"""长音频转写任务：后台自动按 60s 分段、逐段识别并合并时间戳。

设计约束（2026-12-07 决策）：
- 调用方不需要显式选择“长任务”：给本地文件路径或分块上传后，服务端自动
  建 job；单次 HTTP 只负责接收 ≤ server.max_body_bytes 的分块，总大小不设
  硬上限。
- 每段最长 60s（asr.max_seconds 默认/上限仍约束单段 ASR），段间重叠 1s；
  段内时间戳来自 silero VAD，合并时平移到全局时间并去掉重叠处重复段。
- **不做总结**：总结是独立通用能力，不塞进转写 job。
- CPU ASR 串行；job 队列串行，支持进度/取消/TTL 清理。
"""
from __future__ import annotations

import array
import io
import logging
import os
import shutil
import subprocess
import threading
import time
import uuid
import wave
from collections import deque
from pathlib import Path

log = logging.getLogger("rkllm.server.audio_jobs")

CHUNK_SECONDS = 60          # 单段 ASR 上限
OVERLAP_SECONDS = 1.0       # 避免切词；合并时去重
UPLOAD_DIR = "/tmp/rkllm-audio-uploads"
JOB_TTL_S = 3600


class AudioJobError(Exception):
    pass


class AudioJobManager:
    """单线程后台任务队列；job 结果保留 JOB_TTL_S，上传临时文件随 job 清理。"""

    def __init__(self, *, upload_dir: str = UPLOAD_DIR):
        self.upload_dir = upload_dir
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._queue: deque[str] = deque()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._loop, daemon=True,
                                        name="rkllm-audio-jobs")
        self._worker.start()

    # -- 公共 API ---------------------------------------------------------
    def submit(self, path: str, asr_manager, *, language: str = "auto",
               response_format: str = "verbose_json", temporary: bool = False
               ) -> dict:
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(path):
            raise AudioJobError("音频文件不存在：%s" % path)
        if not os.access(path, os.R_OK):
            raise AudioJobError("音频文件不可读：%s" % path)
        job_id = "aud_" + uuid.uuid4().hex[:16]
        job = {
            "job_id": job_id, "object": "audio.transcription.job",
            "status": "queued", "created_at": time.time(),
            "started_at": None, "finished_at": None,
            "path": path, "temporary": bool(temporary),
            "language": language, "response_format": response_format,
            "progress": {"processed_s": 0.0, "duration_s": None,
                         "percent": 0.0, "chunks": 0},
            "result": None, "error": None,
            "_cancel": threading.Event(), "_asr": asr_manager,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._queue.append(job_id)
        self._wake.set()
        return self.get(job_id)

    def create_upload(self, asr_manager, *, language: str = "auto",
                      response_format: str = "verbose_json") -> dict:
        os.makedirs(self.upload_dir, exist_ok=True)
        job_id = "aud_" + uuid.uuid4().hex[:16]
        path = os.path.join(self.upload_dir, job_id + ".part")
        open(path, "wb").close()
        job = {
            "job_id": job_id, "object": "audio.transcription.job",
            "status": "uploading", "created_at": time.time(),
            "started_at": None, "finished_at": None,
            "path": path, "temporary": True,
            "language": language, "response_format": response_format,
            "progress": {"processed_s": 0.0, "duration_s": None,
                         "percent": 0.0, "chunks": 0},
            "result": None, "error": None,
            "_cancel": threading.Event(), "_asr": asr_manager,
        }
        with self._lock:
            self._jobs[job_id] = job
        return self.get(job_id)

    def append_chunk(self, job_id: str, data: bytes, *, last: bool = False) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise AudioJobError("未知 job_id：%s" % job_id)
            if job["status"] != "uploading":
                raise AudioJobError("job %s 当前状态 %s，不接受分块"
                                    % (job_id, job["status"]))
            path = job["path"]
        with open(path, "ab") as handle:
            handle.write(data)
        if last:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job["status"] != "uploading":
                    raise AudioJobError("job 已结束或未知")
                job["status"] = "queued"
                self._queue.append(job_id)
            self._wake.set()
        return self.get(job_id)

    def get(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise AudioJobError("未知 job_id：%s" % job_id)
            return self._view(job)

    def cancel(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise AudioJobError("未知 job_id：%s" % job_id)
            job["_cancel"].set()
            if job["status"] in ("queued", "uploading"):
                job["status"] = "cancelled"
                job["finished_at"] = time.time()
                job["error"] = "cancelled"
                self._cleanup(job)
        return self.get(job_id)

    def cleanup(self) -> None:
        now = time.time()
        with self._lock:
            dead = [jid for jid, j in self._jobs.items()
                    if j["status"] in ("succeeded", "failed", "cancelled")
                    and j.get("finished_at")
                    and now - j["finished_at"] > JOB_TTL_S]
            for jid in dead:
                job = self._jobs.pop(jid, None)
                if job:
                    self._cleanup(job)

    # -- 内部 -------------------------------------------------------------
    def _cleanup(self, job: dict) -> None:
        if job.get("temporary"):
            try:
                os.unlink(job.get("path", ""))
            except OSError:
                pass

    def _view(self, job: dict) -> dict:
        data = {k: v for k, v in job.items() if not k.startswith("_")}
        # 不把本地绝对路径暴露给非必要客户端（仍保留文件名便于排查）
        data["source"] = os.path.basename(job.get("path") or "")
        data.pop("path", None)
        return data

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._wake.wait(1.0)
                self._wake.clear()
                self.cleanup()
                while True:
                    with self._lock:
                        if not self._queue:
                            break
                        job_id = self._queue.popleft()
                        job = self._jobs.get(job_id)
                    if job is None:
                        continue
                    if job["status"] == "cancelled":
                        continue
                    self._run_job(job)
            except Exception:       # 后台线程不能死
                log.exception("audio job loop error")

    def _run_job(self, job: dict) -> None:
        job["status"] = "running"
        job["started_at"] = time.time()
        try:
            self._process(job)
            if job["_cancel"].is_set():
                job["status"] = "cancelled"
                job["error"] = "cancelled"
            else:
                job["status"] = "succeeded"
        except Exception as exc:        # noqa: BLE001
            log.warning("audio job %s failed: %r", job["job_id"], exc)
            if job["_cancel"].is_set():
                job["status"] = "cancelled"
                job["error"] = "cancelled"
            else:
                job["status"] = "failed"
                job["error"] = str(exc)[:800]
        finally:
            job["finished_at"] = time.time()
            job["_cancel"] = threading.Event()
            self._cleanup(job)

    def _process(self, job: dict) -> None:
        path = job["path"]
        duration = _probe_duration(path)
        job["progress"]["duration_s"] = round(duration, 3)
        manager = job["_asr"]
        if manager is None:
            raise AudioJobError("ASR 未启用/管理器不可用")
        chunk_seconds = min(CHUNK_SECONDS,
                            int(getattr(manager, "max_seconds", CHUNK_SECONDS) or CHUNK_SECONDS))
        overlap = min(OVERLAP_SECONDS, chunk_seconds / 4.0)
        step = chunk_seconds - overlap
        segments: list[dict] = []
        texts: list[str] = []
        start = 0.0
        chunk_count = 0
        asr_total = 0.0
        result = {}
        while start < duration - 0.05:
            if job["_cancel"].is_set():
                return
            length = min(chunk_seconds, duration - start)
            samples = _read_chunk(path, start, length)
            if not samples:
                break
            result = manager.transcribe(samples, timeout_s=max(
                60.0, length * 4.0 + 30.0))
            asr_total += float(result.get("asr_s") or 0.0)
            chunk_count += 1
            for item in result.get("segments") or []:
                try:
                    seg_start = start + float(item.get("start_s", 0.0))
                    seg_end = start + float(item.get("end_s", 0.0))
                except (TypeError, ValueError):
                    continue
                seg_text = str(item.get("text") or "").strip()
                if not seg_text:
                    continue
                if segments:
                    prev = segments[-1]
                    # 重叠区同文本只保留一次；时间取并集
                    if (prev["text"] == seg_text
                            and seg_start <= prev["end"] + 2.0):
                        prev["end"] = max(prev["end"], round(seg_end, 3))
                        continue
                segments.append({"id": len(segments),
                                 "start": round(seg_start, 3),
                                 "end": round(seg_end, 3),
                                 "text": seg_text})
                texts.append(seg_text)
            if not result.get("segments"):
                text = str(result.get("text") or "").strip()
                if text:
                    segments.append({"id": len(segments),
                                     "start": round(start, 3),
                                     "end": round(min(start + length, duration), 3),
                                     "text": text})
                    texts.append(text)
            job["progress"].update({
                "processed_s": round(min(start + length, duration), 3),
                "percent": round(min(100.0, 100.0 * (start + length) / duration), 1)
                if duration else 0.0,
                "chunks": chunk_count,
            })
            start += step
        job["result"] = {
            "text": " ".join(texts).strip(),
            "language": result.get("language") if chunk_count else job["language"],
            "duration": round(duration, 3),
            "segments": segments,
            "chunks": chunk_count,
            "asr_s": round(asr_total, 3),
        }


# ---------------------------------------------------------------------------
# 音频探测/分块（wav 用标准库；其他容器走 ffmpeg，缺失时明确报错）
# ---------------------------------------------------------------------------

def _probe_duration(path: str) -> float:
    try:
        with wave.open(path, "rb") as wav:
            frames, rate = wav.getnframes(), wav.getframerate()
            if rate > 0 and frames > 0:
                return frames / float(rate)
    except (wave.Error, EOFError, OSError):
        pass
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise AudioJobError("非 wav 音频需要 ffprobe（apt install ffmpeg）")
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise AudioJobError("ffprobe 读取音频失败：%s" % proc.stderr[-300:])
    try:
        return float(proc.stdout.strip())
    except ValueError as exc:
        raise AudioJobError("ffprobe 未返回时长") from exc


def _wav_chunk(path: str, start: float, length: float) -> tuple[array.array, float]:
    with wave.open(path, "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        wav.setpos(min(wav.getnframes(), int(start * rate)))
        frames = wav.readframes(int(length * rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(frames)
    from .routes.audio import decode_wav
    samples, duration = decode_wav(buf.getvalue())
    return samples, duration


def _read_chunk(path: str, start: float, length: float):
    try:
        with wave.open(path, "rb"):
            return _wav_chunk(path, start, length)[0]
    except (wave.Error, EOFError, OSError):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise AudioJobError("非 wav 音频需要 ffmpeg（apt install ffmpeg）")
        proc = subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-ss", "%.3f" % start,
             "-t", "%.3f" % length, "-i", path, "-f", "f32le",
             "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000", "-"],
            capture_output=True, timeout=max(60.0, length * 4.0 + 30.0))
        if proc.returncode != 0:
            raise AudioJobError("ffmpeg 分块解码失败：%s"
                                % proc.stderr.decode("utf-8", "replace")[-300:])
        return array.array("f", proc.stdout)
