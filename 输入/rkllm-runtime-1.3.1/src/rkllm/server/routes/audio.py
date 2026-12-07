"""OpenAI 兼容的语音转写端点（待办事项 §3.3 B2/B4）。

`POST /v1/audio/transcriptions`（multipart/form-data）：

    file            必填；wav（标准库解码）。其他容器走 ffmpeg（Suggests），
                    缺失时返回明确 400/501，不静默失败。
    model           可选；本服务单模型，忽略（OpenAI 客户端必发，不能 400）。
    language        可选；SenseVoice 支持 auto/zh/en/ja/ko/yue。运行期识别器
                    的语言在 asr.language 固定（sherpa 的 language 是加载期
                    参数），请求值与之冲突时显式 400 而不是假装生效。
    response_format json（默认）→ {"text": ...}；text → 纯文本；
                    verbose_json → 带 segments/start/end 的结构；srt/vtt →
                    字幕（段时间戳来自 silero VAD 段；无 VAD 时为整段 0-duration）。
    temperature     可选；CPU ASR 无采样温度，接受但忽略（响应头标注）。

解码链全部在 HTTP 进程：标准库 `wave` → float32 / 16 kHz / mono；非 wav 用
ffmpeg 管道转 f32le。真正的识别在独立子进程（server/asr.py + worker/
asr_main.py，sherpa-onnx + SenseVoice，CPU），不占 NPU，与 LLM 并行。

能力/关闭语义与 `caps.endpoint_tier("audio.transcriptions", cfg)` 同源：
`asr.enabled=false` → 501（端点不支持）；启用但依赖/模型缺失 → 503 + 可执行
的修复命令（postinst 装 sherpa-onnx，模型目录清单见 §3.4.4）。
"""

from __future__ import annotations

import array
import io
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from ... import caps
from .. import asr as asr_manager
from .. import audio_jobs
from ..errors import http_error, invalid_request

log = logging.getLogger("rkllm.server.audio")

router = APIRouter()

SAMPLE_RATE = 16000
# asr.language 的合法取值（与 config.py choices 同源）
LANGUAGES = ("auto", "zh", "en", "ja", "ko", "yue")
# response_format：json/text + verbose_json/srt/vtt（段时间戳来自 VAD）
SUPPORTED_FORMATS = ("json", "text", "verbose_json", "srt", "vtt")
# 兼容旧常量名（测试/外部可能 import）；现已没有“声明但不支持”的格式。
UNSUPPORTED_FORMATS: tuple[str, ...] = ()
# ffmpeg 解码超时：与 asr.max_seconds 同量级，防止畸形文件挂死
FFMPEG_TIMEOUT_MIN_S = 20


class AudioDecodeError(ValueError):
    """音频无法解码（容器/编码不支持/ffmpeg 失败）。"""


class FfmpegMissingError(AudioDecodeError):
    """非 wav 需要 ffmpeg，但服务端未安装（能力缺失，不是客户端错误）。"""


# ---------------------------------------------------------------------------
# multipart/form-data 解析（纯标准库）
# ---------------------------------------------------------------------------
# 不依赖 python-multipart：板端 deb 的 Depends 里没有它，也不值得为一个端点
# 新增系统依赖（pip/apt 都可能装不上）。OpenAI 音频请求的 multipart 形状很
# 固定，按边界切分 + Content-Disposition 取名即可。


def parse_multipart(body: bytes, content_type: str) -> dict[str, tuple[str, bytes]]:
    """解析 multipart/form-data，返回 {字段名: (filename, 原始字节)}。

    只实现请求解析需要的最小子集：忽略嵌套 multipart、Content-Transfer-
    Encoding；同名多值取最后一个（OpenAI 音频字段都是单值）。
    """
    match = re.search(r'boundary="?([^";]+)"?', content_type or "", re.I)
    if not match:
        raise AudioDecodeError("multipart/form-data 缺少 boundary 参数")
    boundary = match.group(1).strip().encode("utf-8")
    if not boundary:
        raise AudioDecodeError("multipart/form-data 的 boundary 为空")
    delimiter = b"--" + boundary
    fields: dict[str, tuple[str, bytes]] = {}
    for chunk in body.split(delimiter)[1:]:
        if chunk.startswith(b"--"):        # 结束分隔符
            break
        # boundary 行之后的 CRLF
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        head, sep, data = chunk.partition(b"\r\n\r\n")
        if not sep:
            continue                       # 非法/空 part：跳过
        if data.endswith(b"\r\n"):
            data = data[:-2]
        headers: dict[str, str] = {}
        for line in head.split(b"\r\n"):
            name, colon, value = line.partition(b":")
            if colon:
                headers[name.strip().decode("latin-1").lower()] = \
                    value.strip().decode("latin-1")
        disposition = headers.get("content-disposition", "")
        name_match = re.search(r'name="([^"]*)"', disposition)
        filename_match = re.search(r'filename="([^"]*)"', disposition)
        field = name_match.group(1) if name_match else ""
        if not field:
            continue
        fields[field] = (filename_match.group(1) if filename_match else "",
                         data)
    return fields


# ---------------------------------------------------------------------------
# 音频解码：wav（标准库）与 ffmpeg 兜底
# ---------------------------------------------------------------------------


def _pcm_to_float(raw: bytes, sampwidth: int) -> array.array:
    """PCM 小端整数 → float32 采样（范围 [-1, 1]，与 sherpa 输入同口径）。"""
    if sampwidth == 1:                     # WAV 8-bit 是无符号
        return array.array("f", ((byte - 128) / 128.0 for byte in raw))
    if sampwidth == 2:
        values = array.array("h")
        values.frombytes(raw)
        if sys.byteorder != "little":
            values.byteswap()
        return array.array("f", (value / 32768.0 for value in values))
    if sampwidth == 3:
        out = array.array("f", bytes(4 * (len(raw) // 3)))
        view = memoryview(raw)
        for index in range(len(out)):
            offset = index * 3
            sample = (view[offset] | (view[offset + 1] << 8)
                      | (view[offset + 2] << 16))
            if sample & 0x800000:
                sample -= 0x1000000
            out[index] = sample / 8388608.0
        return out
    if sampwidth == 4:
        values = array.array("i")
        values.frombytes(raw)
        if sys.byteorder != "little":
            values.byteswap()
        return array.array("f", (value / 2147483648.0 for value in values))
    raise AudioDecodeError("不支持的 WAV 位深：%d 字节/采样" % sampwidth)


def _to_mono(samples: array.array, channels: int) -> array.array:
    if channels == 1:
        return samples
    if channels < 1:
        raise AudioDecodeError("WAV 声道数非法：%d" % channels)
    frames = len(samples) // channels
    out = array.array("f", bytes(4 * frames))
    for index in range(frames):
        base = index * channels
        out[index] = sum(samples[base:base + channels]) / channels
    return out


def _resample(samples: array.array, source_rate: int,
              target_rate: int = SAMPLE_RATE) -> array.array:
    """线性插值重采样（ASR 只需 16k 单声道，不值得引入 libsamplerate）。"""
    if source_rate == target_rate or not samples:
        return samples
    if source_rate <= 0:
        raise AudioDecodeError("WAV 采样率非法：%d" % source_rate)
    out_len = int(round(len(samples) * target_rate / float(source_rate)))
    out = array.array("f", bytes(4 * out_len))
    ratio = source_rate / float(target_rate)
    last = len(samples) - 1
    for index in range(out_len):
        position = index * ratio
        left = int(position)
        if left >= last:
            out[index] = samples[last]
            continue
        fraction = position - left
        first = samples[left]
        out[index] = first + (samples[left + 1] - first) * fraction
    return out


def decode_wav(data: bytes) -> tuple[array.array, float]:
    """WAV → (float32 单声道 16 kHz 采样, 原始时长秒)。"""
    try:
        with wave.open(io.BytesIO(data), "rb") as handle:
            channels = handle.getnchannels()
            sampwidth = handle.getsampwidth()
            rate = handle.getframerate()
            nframes = handle.getnframes()
            comptype = handle.getcomptype()
            if comptype != "NONE":
                raise AudioDecodeError("不支持的 WAV 压缩类型：%s" % comptype)
            raw = handle.readframes(nframes)
    except wave.Error as exc:
        raise AudioDecodeError("WAV 解析失败：%s" % exc) from exc
    if nframes <= 0 or not raw:
        raise AudioDecodeError("WAV 不含音频采样")
    duration = nframes / float(rate) if rate else 0.0
    samples = _pcm_to_float(raw, sampwidth)
    samples = _to_mono(samples, channels)
    samples = _resample(samples, rate)
    return samples, duration


def _is_wav(data: bytes) -> bool:
    return (len(data) >= 12 and data[:4] == b"RIFF"
            and data[8:12] == b"WAVE")


def decode_with_ffmpeg(data: bytes, *, timeout_s: float) -> tuple[array.array, float]:
    """非 wav：ffmpeg 管道转 f32le / 16 kHz / mono。缺失 ffmpeg 明确报错。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FfmpegMissingError(
            "非 wav 音频需要 ffmpeg，但服务端未安装（apt install ffmpeg）。"
            "也可直接上传标准 WAV（PCM 16 kHz 单声道最佳）。")
    command = [ffmpeg, "-hide_banner", "-v", "error", "-nostdin",
               "-i", "pipe:0", "-f", "f32le", "-ac", "1",
               "-ar", str(SAMPLE_RATE), "pipe:1"]
    try:
        completed = subprocess.run(command, input=data, capture_output=True,
                                   timeout=max(FFMPEG_TIMEOUT_MIN_S, timeout_s))
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("ffmpeg 解码超时（>%.0fs）" % timeout_s) from exc
    except OSError as exc:
        raise AudioDecodeError("ffmpeg 无法执行：%s" % exc) from exc
    if completed.returncode != 0:
        detail = (completed.stderr or b"").decode("utf-8", "replace").strip()
        raise AudioDecodeError("ffmpeg 解码失败：%s" % (detail[-300:] or
                                                     "未知错误"))
    raw = completed.stdout or b""
    if len(raw) < 4:
        raise AudioDecodeError("ffmpeg 未输出音频采样（文件为空或非音频）")
    samples = array.array("f")
    samples.frombytes(raw[:len(raw) - len(raw) % 4])
    if sys.byteorder != "little":
        samples.byteswap()
    return samples, len(samples) / float(SAMPLE_RATE)


def decode_audio(data: bytes, *, timeout_s: float) -> tuple[array.array, float]:
    if _is_wav(data):
        return decode_wav(data)
    return decode_with_ffmpeg(data, timeout_s=timeout_s)


# ---------------------------------------------------------------------------
# 端点
# ---------------------------------------------------------------------------


def _svc_cfg(request: Request):
    svc = getattr(request.app.state, "svc", None)
    return getattr(svc, "cfg", None) if svc is not None else None


def _endpoint_tier(cfg) -> str:
    """与 /v1/capabilities 同源：capacity 表决定端点是否可用。"""
    try:
        return caps.endpoint_tier("audio.transcriptions", cfg)
    except (AttributeError, TypeError, KeyError):
        section = getattr(cfg, "asr", None) if cfg is not None else None
        return "native" if getattr(section, "enabled", False) else "unsupported"


def _unsupported_response(cfg, reason: str = "") -> JSONResponse:
    message = ("endpoint /v1/audio/transcriptions is not implemented by this "
               "service (capability=unsupported).")
    if reason:
        message += " " + reason
    message += (" Set asr.enabled=true and provide the SenseVoice model files "
                "in asr.model_dir to enable it.")
    return http_error(501, "invalid_request_error", message,
                      param=None, code="unsupported_endpoint",
                      headers={"X-RKLLM-Endpoint": "unsupported"})


def _normalize_segments(result: dict, duration: float,
                        text: str) -> list[dict]:
    """把 worker 返回的段规范成 OpenAI verbose_json 的 start/end/text。

    worker 若有 VAD 段就用其 start_s/end_s；没有段（静音、旧 worker、无 VAD）
    时返回空列表——srt/vtt 针对有文本但无段的情况退化为整段一条，不伪造
    多个时间点。
    """
    raw = result.get("segments") or []
    out: list[dict] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        try:
            start = max(0.0, float(item.get("start_s", 0.0)))
            end = float(item.get("end_s", start))
        except (TypeError, ValueError):
            continue
        if end < start:
            end = start
        seg_text = str(item.get("text") or "").strip()
        if not seg_text:
            continue
        out.append({"id": int(item.get("id", i)), "start": round(start, 3),
                    "end": round(min(end, duration) if duration else end, 3),
                    "text": seg_text})
    if not out and text:
        out = [{"id": 0, "start": 0.0, "end": round(float(duration), 3),
                "text": text}]
    return out


def _srt_ts(seconds: float) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(total_ms, 3600000)
    minutes, rem = divmod(rem, 60000)
    secs, millis = divmod(rem, 1000)
    return "%02d:%02d:%02d,%03d" % (hours, minutes, secs, millis)


def _vtt_ts(seconds: float) -> str:
    return _srt_ts(seconds).replace(",", ".")


def _render_srt(segments: list[dict]) -> str:
    lines = []
    for index, seg in enumerate(segments, 1):
        lines.append(str(index))
        lines.append("%s --> %s" % (_srt_ts(seg["start"]), _srt_ts(seg["end"])))
        lines.append(seg["text"])
        lines.append("")
    return "\n".join(lines)


def _render_vtt(segments: list[dict]) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        lines.append("%s --> %s" % (_vtt_ts(seg["start"]), _vtt_ts(seg["end"])))
        lines.append(seg["text"])
        lines.append("")
    return "\n".join(lines)


def _unavailable_response(message: str,
                          retry_after_s: int | None = None) -> JSONResponse:
    headers = {"X-RKLLM-ASR": "unavailable"}
    if isinstance(retry_after_s, int) and retry_after_s >= 0:
        headers["Retry-After"] = str(retry_after_s)
    return http_error(503, "server_error", message, param=None,
                      code="asr_unavailable", headers=headers)


@router.post("/audio/transcriptions", include_in_schema=False)
async def audio_transcriptions(request: Request):
    cfg = _svc_cfg(request)
    if _endpoint_tier(cfg) != "native":
        return _unsupported_response(
            cfg, "asr.enabled=false（配置显式关闭语音端点）。")
    manager = getattr(request.app.state, "asr", None)
    if manager is None:
        return _unsupported_response(cfg, "ASR 管理器未初始化（服务未配置）。")

    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        return invalid_request(
            "POST /v1/audio/transcriptions 需要 multipart/form-data 请求体",
            param="file", code="invalid_content_type")
    body = await request.body()
    if not body:
        return invalid_request("请求体为空：缺少 file 字段",
                               param="file", code="missing_file")
    try:
        fields = parse_multipart(body, content_type)
    except AudioDecodeError as exc:
        return invalid_request(str(exc), param="file",
                               code="invalid_multipart")
    log.debug("multipart: %d bytes → fields=%r", len(body),
              {name: len(raw) for name, (_, raw) in fields.items()})
    file_info = fields.get("file")
    # 隐藏自动 job：显式给板端路径（长音频）时不走单请求，直接建任务。
    path_field = (fields.get("audio_path") or ("", b""))[1].decode(
        "utf-8", "replace").strip()
    if path_field:
        language = (fields.get("language") or ("", b""))[1].decode(
            "utf-8", "replace").strip().lower() or "auto"
        response_format = (fields.get("response_format") or ("", b""))[1].decode(
            "utf-8", "replace").strip().lower() or "verbose_json"
        if language not in LANGUAGES:
            return invalid_request("非法 language=%r" % language,
                                   param="language", code="invalid_language")
        try:
            job = _get_jobs(request).submit(
                path_field, manager, language=language,
                response_format=response_format)
        except audio_jobs.AudioJobError as exc:
            return invalid_request(str(exc), code="audio_job_error")
        return JSONResponse(job, status_code=202,
                            headers={"Location":
                                     "/v1/audio/transcriptions/jobs/%s"
                                     % job["job_id"]})
    if file_info is None:
        return invalid_request("缺少 multipart 字段 file（音频文件）",
                               param="file", code="missing_file")
    filename, audio_bytes = file_info
    if not audio_bytes:
        return invalid_request("file 字段为空（0 字节音频）",
                               param="file", code="empty_file")

    # -- 参数：model（忽略）/ language / response_format / temperature ------
    response_format = (fields.get("response_format") or ("", b""))[1] \
        .decode("utf-8", "replace").strip() or "json"
    if response_format not in SUPPORTED_FORMATS:
        return invalid_request(
            "非法 response_format=%r（支持 %s）"
            % (response_format, "/".join(SUPPORTED_FORMATS)),
            param="response_format", code="invalid_response_format")

    language = (fields.get("language") or ("", b""))[1] \
        .decode("utf-8", "replace").strip().lower()
    effective_language = getattr(manager, "language", "auto")
    headers: dict[str, str] = {}
    if language and language != "auto":
        if language not in LANGUAGES:
            return invalid_request(
                "非法 language=%r（支持 %s）" % (language, "/".join(LANGUAGES)),
                param="language", code="invalid_language")
        if effective_language != "auto" and language != effective_language:
            return invalid_request(
                "language=%r 与运行期 asr.language=%r 不一致：sherpa-onnx 的"
                " SenseVoice 语言是加载期参数，运行期不支持按请求切换；"
                "请改 asr.language 并重启服务，或传 auto。"
                % (language, effective_language),
                param="language", code="unsupported_parameter")
        if effective_language == "auto":
            # auto 本身覆盖所有支持语言；显式提示"已按 auto 处理"不假装切换
            headers["X-RKLLM-Unsupported"] = "language"

    raw_temperature = (fields.get("temperature") or ("", b""))[1] \
        .decode("utf-8", "replace").strip()
    if raw_temperature:
        try:
            temperature = float(raw_temperature)
        except (TypeError, ValueError):
            return invalid_request("temperature 必须是数字",
                                   param="temperature")
        if not math.isfinite(temperature) or not 0.0 <= temperature <= 1.0:
            return invalid_request("temperature 必须在 [0, 1] 内",
                                   param="temperature")
        # CPU SenseVoice 是非自回归识别，没有采样温度；接受并标注不支持
        headers["X-RKLLM-Unsupported"] = (
            headers.get("X-RKLLM-Unsupported") + ",temperature"
            if "X-RKLLM-Unsupported" in headers else "temperature")

    # -- 解码（wav 标准库 / 其他 ffmpeg） -----------------------------------
    max_seconds = int(getattr(manager, "max_seconds", 60) or 60)
    timeout_s = max(60.0, float(max_seconds) * 4.0 + 30.0)
    try:
        samples, duration = decode_audio(audio_bytes, timeout_s=timeout_s)
    except FfmpegMissingError as exc:
        return http_error(501, "invalid_request_error", str(exc), param=None,
                          code="unsupported_audio_format",
                          headers={"X-RKLLM-Endpoint": "unsupported"})
    except AudioDecodeError as exc:
        return invalid_request(str(exc), param="file", code="invalid_audio",
                               status=415)
    if duration > max_seconds + 0.05:
        # 隐藏自动 job：超过单段上限的文件不再 400，落临时文件后按 60s
        # 分段转写；响应 202 + job_id，客户端用 jobs/{id} 轮询。
        os.makedirs(audio_jobs.UPLOAD_DIR, exist_ok=True)
        tmp_path = os.path.join(
            audio_jobs.UPLOAD_DIR,
            "aud_" + __import__("uuid").uuid4().hex + ".upload")
        with open(tmp_path, "wb") as handle:
            handle.write(audio_bytes)
        try:
            job = _get_jobs(request).submit(
                tmp_path, manager, language=language or "auto",
                response_format=response_format, temporary=True)
        except audio_jobs.AudioJobError as exc:
            return invalid_request(str(exc), code="audio_job_error")
        return JSONResponse(job, status_code=202,
                            headers={"Location":
                                     "/v1/audio/transcriptions/jobs/%s"
                                     % job["job_id"]})
    if not samples:
        return invalid_request("音频解码后没有采样", param="file",
                               code="empty_audio")
    log.debug("audio transcription: %d bytes → %d samples (%.2fs), "
              "format=%s", len(audio_bytes), len(samples), duration,
              response_format)

    # -- 识别 ---------------------------------------------------------------
    try:
        result = manager.transcribe(samples, timeout_s=timeout_s)
    except asr_manager.AsrBusy as exc:
        return _unavailable_response(str(exc), retry_after_s=2)
    except asr_manager.AsrTimeout as exc:
        return _unavailable_response(str(exc), retry_after_s=5)
    except asr_manager.AsrUnavailable as exc:
        return _unavailable_response(
            "%s（asr.enabled=true，但依赖/模型不可用；修复后重试）" % exc,
            retry_after_s=getattr(exc, "retry_after_s", 5))
    except asr_manager.AsrError as exc:
        return http_error(500, "server_error", str(exc)[:300], param=None,
                          code="asr_error",
                          headers={"X-RKLLM-ASR": "error"})

    text = str(result.get("text") or "")
    asr_duration = float(result.get("duration_s") or duration)
    segments = _normalize_segments(result, asr_duration, text)
    headers["X-RKLLM-ASR-Language"] = str(
        result.get("language") or effective_language)
    headers["X-RKLLM-ASR-Audio-Seconds"] = "%.3f" % asr_duration
    headers["X-RKLLM-ASR-Segments"] = str(len(segments))
    if response_format == "text":
        return PlainTextResponse(text, headers=headers)
    if response_format == "verbose_json":
        return JSONResponse({
            "task": "transcribe",
            "language": str(result.get("language") or effective_language),
            "duration": round(asr_duration, 3),
            "text": text,
            "segments": segments,
        }, headers=headers)
    if response_format == "srt":
        return PlainTextResponse(
            _render_srt(segments), media_type="application/x-subrip",
            headers=headers)
    if response_format == "vtt":
        return PlainTextResponse(
            _render_vtt(segments), media_type="text/vtt", headers=headers)
    return JSONResponse({"text": text}, headers=headers)


def _get_jobs(request: Request):
    app = request.app
    manager = getattr(app.state, "audio_jobs", None)
    if manager is None:
        manager = audio_jobs.AudioJobManager()
        app.state.audio_jobs = manager
    return manager


def _job_asr(request: Request):
    manager = getattr(request.app.state, "asr", None)
    if manager is None:
        return None
    return manager


@router.post("/audio/transcriptions/jobs", include_in_schema=False)
async def create_transcription_job(request: Request):
    """创建长音频任务（板端本地路径或 multipart 文件）。

    这是“隐藏自动 job”的服务端入口：调用方只需给路径/文件，服务端自动
    60s 分段、转写、合并时间戳；不需要预先知道音频多长。
    """
    asr = _job_asr(request)
    if asr is None:
        return _unavailable_response(
            "ASR 未启用（asr.enabled=false）；长音频任务不可用", 30)
    ctype = (request.headers.get("content-type") or "").lower()
    language = "auto"
    response_format = "verbose_json"
    path = None
    if "application/json" in ctype:
        try:
            payload = await request.json()
        except Exception:
            return invalid_request("请求体不是合法 JSON", code="invalid_json")
        path = str(payload.get("audio_path") or "").strip()
        language = str(payload.get("language") or "auto").lower()
        response_format = str(payload.get("response_format") or "verbose_json").lower()
    else:
        try:
            fields = parse_multipart(await request.body(), ctype)
        except AudioDecodeError as exc:
            return invalid_request(str(exc), code="invalid_multipart")
        path = (fields.get("audio_path") or ("", b""))[1].decode(
            "utf-8", "replace").strip()
        language = (fields.get("language") or ("", b""))[1].decode(
            "utf-8", "replace").strip().lower() or "auto"
        response_format = (fields.get("response_format") or ("", b""))[1].decode(
            "utf-8", "replace").strip().lower() or "verbose_json"
        file_info = fields.get("file")
        if file_info and file_info[1]:
            # 单请求文件仍受 server.max_body_bytes；更大的文件走分块上传。
            os.makedirs(audio_jobs.UPLOAD_DIR, exist_ok=True)
            path = os.path.join(audio_jobs.UPLOAD_DIR,
                                "aud_" + __import__("uuid").uuid4().hex + ".upload")
            with open(path, "wb") as handle:
                handle.write(file_info[1])
    if not path:
        return invalid_request(
            "缺少 audio_path 或 file；长音频建议用 audio_path 或分块上传",
            code="missing_audio")
    if language not in LANGUAGES:
        return invalid_request("非法 language=%r" % language,
                               param="language", code="invalid_language")
    try:
        job = _get_jobs(request).submit(
            path, asr, language=language, response_format=response_format,
            temporary=path.endswith((".upload", ".part")))
    except audio_jobs.AudioJobError as exc:
        return invalid_request(str(exc), code="audio_job_error")
    return JSONResponse(job, status_code=202,
                        headers={"Location": "/v1/audio/transcriptions/jobs/%s"
                                 % job["job_id"]})


@router.post("/audio/transcriptions/jobs/upload", include_in_schema=False)
async def create_upload_job(request: Request):
    """创建分块上传任务；随后 POST /{job_id}/chunks 逐块上传。"""
    asr = _job_asr(request)
    if asr is None:
        return _unavailable_response("ASR 未启用；长音频任务不可用", 30)
    try:
        job = _get_jobs(request).create_upload(asr)
    except audio_jobs.AudioJobError as exc:
        return invalid_request(str(exc), code="audio_job_error")
    return JSONResponse(job, status_code=202)


@router.post("/audio/transcriptions/jobs/{job_id}/chunks",
             include_in_schema=False)
async def append_upload_chunk(job_id: str, request: Request,
                              last: int = 0):
    """上传一块原始音频字节（每块 ≤ server.max_body_bytes）；last=1 触发任务。"""
    manager = _get_jobs(request)
    data = await request.body()
    if not data:
        return invalid_request("分块为空", code="empty_chunk")
    try:
        job = manager.append_chunk(job_id, data, last=bool(last))
    except audio_jobs.AudioJobError as exc:
        return invalid_request(str(exc), code="audio_job_error")
    return JSONResponse(job, status_code=202)


@router.get("/audio/transcriptions/jobs/{job_id}", include_in_schema=False)
def get_transcription_job(job_id: str, request: Request):
    try:
        return _get_jobs(request).get(job_id)
    except audio_jobs.AudioJobError as exc:
        return invalid_request(str(exc), code="unknown_job", status=404)


@router.delete("/audio/transcriptions/jobs/{job_id}",
               include_in_schema=False)
def cancel_transcription_job(job_id: str, request: Request):
    try:
        return _get_jobs(request).cancel(job_id)
    except audio_jobs.AudioJobError as exc:
        return invalid_request(str(exc), code="unknown_job", status=404)


__all__ = ["router", "parse_multipart", "decode_wav", "decode_audio"]
