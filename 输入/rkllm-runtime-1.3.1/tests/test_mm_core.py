# -*- coding: utf-8 -*-
"""多模态共享契约（待办事项 §3.6）：配置 / caps / schema 的真实路径测试。

任务 task-20 的验收口径：**不 mock load_config**——全部用真实 `load_config()`
读临时 TOML / 真实 `.d` 目录 / 真实 conffile 文本（经 systemd EnvironmentFile
同款解析），验证：

1. SCHEMA 84→92：视觉 2 键 + 语音 6 键的类型/默认/范围/枚举；
2. `config docs` / `config init` 代码层模板同步（文档正文由 Lead 统一生成）；
3. caps：`image_url` native（远程 http(s) 明确 unsupported）、
   `audio.transcriptions` native（`asr.enabled=false` 时动态 unsupported）、
   notes/limits 的格式/长度/n_image_tokens/embed_size 口径、render_caps_doc 可渲染；
4. schemas：content part 的 text / image_url（data URI、裸 base64、本地路径）
   与 http(s)/非法类型的 400 行为，CompletionRequest 不被破坏；
5. release_check.EXPECTED_KEYS 与 92 键同源。

已知集成项（不在本文件断言，属 Lead 收口）：仓库里 4 处硬编码 84 的旧测试
（test_config.py / test_config_coverage.py / test_cli_config.py）需要同步到
92；`文档/对话接口用法.md` 的支持矩阵需要 `render_caps_doc.py` 重新生成。
"""

from __future__ import annotations

import base64
import importlib.util
import pathlib
import re
import sys
import tomllib

import pytest

HERE = pathlib.Path(__file__).resolve()
PACKAGING = HERE.parents[1]             # 输入/rkllm-runtime-1.3.1
REPO = HERE.parents[3]                  # rkllm-runtime
sys.path.insert(0, str(PACKAGING / "src"))

from rkllm import caps                                        # noqa: E402
from rkllm.config import (SCHEMA, ConfigError, config_docs,   # noqa: E402
                          config_init, load_config)
from rkllm.server.schemas import (ChatCompletionRequest,      # noqa: E402
                                  CompletionRequest)

# 8 个新增键：视觉 2 + 语音 6（多模态设计 §3.6）
VISION_KEYS = ("model.vision_encoder_path", "model.vision_device")
ASR_KEYS = ("asr.enabled", "asr.model_dir", "asr.language",
            "asr.num_threads", "asr.max_seconds", "asr.vad")
NEW_KEYS = VISION_KEYS + ASR_KEYS

# 1x1 PNG（透明像素），用于 data URI / 裸 base64 用例
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGA"
    "hKmMIQAAAABJRU5ErkJggg==")
PNG_B64 = base64.b64encode(PNG_BYTES).decode("ascii")
PNG_DATA_URI = "data:image/png;base64," + PNG_B64


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _parse_conffile(path: pathlib.Path) -> dict[str, str]:
    """按 systemd EnvironmentFile 的规则解析 conffile（真实文件 + 真实格式）。"""
    env: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        if key:
            env[key] = val
    return env


def _load_script(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. SCHEMA：84 → 92，8 个新键的类型/默认/范围/枚举
# ---------------------------------------------------------------------------


def test_schema_is_92_keys_with_multimodal_groups():
    counts: dict[str, int] = {}
    for key in SCHEMA:
        counts[key.section] = counts.get(key.section, 0) + 1
    assert len(SCHEMA) == 92
    assert counts == {
        "server": 13, "model": 15, "asr": 6, "engine": 10, "queue": 5,
        "openai": 9, "cache": 5, "mcp": 22, "logging": 5, "metrics": 2,
    }
    fulls = [key.full for key in SCHEMA]
    assert len(fulls) == len(set(fulls))
    assert set(NEW_KEYS) <= set(fulls)


def test_new_keys_types_defaults_and_constraints():
    by_full = {key.full: key for key in SCHEMA}
    vision_path = by_full["model.vision_encoder_path"]
    assert vision_path.type is str and vision_path.default == ""
    assert vision_path.choices == ()            # 任意路径；空=禁用
    vision_device = by_full["model.vision_device"]
    assert vision_device.type is str and vision_device.default == "auto"
    assert vision_device.choices == ("auto", "1", "2", "3")

    enabled = by_full["asr.enabled"]
    assert enabled.type is bool and enabled.default is True
    model_dir = by_full["asr.model_dir"]
    assert model_dir.type is str and model_dir.default == "/var/lib/rkllm/asr"
    language = by_full["asr.language"]
    assert language.type is str and language.default == "auto"
    assert language.choices == ("auto", "zh", "en", "ja", "ko", "yue")
    threads = by_full["asr.num_threads"]
    assert threads.type is int and threads.default == 4
    assert (threads.min_v, threads.max_v) == (1, 8)
    seconds = by_full["asr.max_seconds"]
    assert seconds.type is int and seconds.default == 60
    assert (seconds.min_v, seconds.max_v) == (1, 600)
    vad = by_full["asr.vad"]
    assert vad.type is bool and vad.default is True
    # 全表默认只有 queue.max_concurrent 允许"未接线"（审计口径）
    assert [key.full for key in SCHEMA if not key.implemented] == [
        "queue.max_concurrent"]


def test_real_load_config_defaults_all_92_keys():
    # system=False：不读板端 /etc/rkllm/rkllm.toml 与 .d，保证隔离输入
    cfg = load_config(env={}, system=False)
    assert len(cfg.values) == 92
    assert cfg.model.vision_encoder_path == ""
    assert cfg.model.vision_device == "auto"
    assert cfg.asr.enabled is True
    assert cfg.asr.model_dir == "/var/lib/rkllm/asr"
    assert cfg.asr.language == "auto"
    assert cfg.asr.num_threads == 4
    assert cfg.asr.max_seconds == 60
    assert cfg.asr.vad is True
    for full in NEW_KEYS:
        assert cfg.source_of(full) == "default"


# ---------------------------------------------------------------------------
# 2. 真实 TOML / .d / conffile 的加载、优先级与校验
# ---------------------------------------------------------------------------


def test_real_toml_sets_multimodal_keys(tmp_path):
    toml = _write(tmp_path / "rkllm.toml", """
[model]
vision_encoder_path = "/var/lib/rkllm/vision/qwen3.5-4b_vision.rknn"
vision_device = "2"

[asr]
enabled = false
model_dir = "/opt/asr-models"
language = "zh"
num_threads = 2
max_seconds = 30
vad = false
""")
    cfg = load_config(file=str(toml), env={})
    assert cfg.model.vision_encoder_path == (
        "/var/lib/rkllm/vision/qwen3.5-4b_vision.rknn")
    assert cfg.model.vision_device == "2"
    assert cfg.asr.enabled is False
    assert cfg.asr.model_dir == "/opt/asr-models"
    assert cfg.asr.language == "zh"
    assert cfg.asr.num_threads == 2
    assert cfg.asr.max_seconds == 30
    assert cfg.asr.vad is False
    for full in NEW_KEYS:
        assert cfg.source_of(full) == "file"


def test_real_dropin_overrides_toml_but_empty_does_not_clear(tmp_path, monkeypatch):
    from rkllm import config

    toml = _write(tmp_path / "rkllm.toml", """
[model]
vision_encoder_path = "/toml/vision.rknn"

[asr]
language = "en"
model_dir = "/toml/asr"
""")
    dropin = tmp_path / "rkllm-server.d"
    _write(dropin / "10-mm.conf",
           "# 部署覆盖层：非空覆盖 TOML；空值=未配置（P1-C1），不得清空 TOML\n"
           "RKLLM_MODEL_VISION_ENCODER_PATH=\n"
           "RKLLM_ASR_LANGUAGE=zh\n"
           "RKLLM_ASR_MODEL_DIR=\n")
    _write(dropin / "20-mm-later.conf", "RKLLM_ASR_NUM_THREADS=2\n")
    monkeypatch.setattr(config, "DEFAULT_DROPIN_DIR", str(dropin))

    cfg = load_config(file=str(toml), env={}, use_dropins=True)
    assert cfg.asr.language == "zh"
    assert cfg.source_of("asr.language") == ".d"
    assert cfg.asr.num_threads == 2
    assert cfg.source_of("asr.num_threads") == ".d"
    # .d 的空串不覆盖 TOML（P1-C1 语义）
    assert cfg.model.vision_encoder_path == "/toml/vision.rknn"
    assert cfg.source_of("model.vision_encoder_path") == "file"
    assert cfg.asr.model_dir == "/toml/asr"
    assert cfg.source_of("asr.model_dir") == "file"


def test_real_conffile_env_and_precedence(tmp_path):
    conffile = _write(tmp_path / "rkllm-server", """
# /etc/default/rkllm-server（旧 conffile 形状）
RKLLM_ASR_ENABLED=0
RKLLM_ASR_MODEL_DIR=/srv/asr
RKLLM_MODEL_VISION_ENCODER_PATH=/srv/vision.rknn
RKLLM_MODEL_VISION_DEVICE=3
""")
    toml = _write(tmp_path / "rkllm.toml", """
[asr]
max_seconds = 100
""")
    env = _parse_conffile(conffile)
    cfg = load_config(file=str(toml), env=env)
    assert cfg.asr.enabled is False
    assert cfg.source_of("asr.enabled") == "env"
    assert cfg.asr.model_dir == "/srv/asr"
    assert cfg.model.vision_encoder_path == "/srv/vision.rknn"
    assert cfg.model.vision_device == "3"
    # conffile 没给 RKLLM_ASR_MAX_SECONDS，因此没有被 env 层清空，TOML 的 100 生效
    assert cfg.asr.max_seconds == 100
    assert cfg.source_of("asr.max_seconds") == "file"


def test_real_conffile_env_overrides_toml_for_new_keys(tmp_path):
    conffile = _write(tmp_path / "rkllm-server", """
RKLLM_ASR_MAX_SECONDS=45
RKLLM_ASR_LANGUAGE=ja
""")
    toml = _write(tmp_path / "rkllm.toml", """
[asr]
max_seconds = 100
language = "en"
""")
    cfg = load_config(file=str(toml), env=_parse_conffile(conffile))
    assert cfg.asr.max_seconds == 45
    assert cfg.source_of("asr.max_seconds") == "env"
    assert cfg.asr.language == "ja"
    assert cfg.source_of("asr.language") == "env"


def test_multimodal_validation_errors_are_collected():
    with pytest.raises(ConfigError) as excinfo:
        load_config(env={
            "RKLLM_MODEL_VISION_DEVICE": "0",        # 枚举外
            "RKLLM_ASR_ENABLED": "maybe",            # 非布尔
            "RKLLM_ASR_LANGUAGE": "fr",              # 枚举外
            "RKLLM_ASR_NUM_THREADS": "0",            # < 1
            "RKLLM_ASR_MAX_SECONDS": "601",          # > 600
        }, system=False)
    errors = "\n".join(excinfo.value.errors)
    for full in ("model.vision_device", "asr.enabled", "asr.language",
                 "asr.num_threads", "asr.max_seconds"):
        assert full in errors, errors
    # 一次性列出全部问题，不是首个即停
    assert len(excinfo.value.errors) >= 5


def test_multimodal_boundary_values_accepted():
    cfg = load_config(env={
        "RKLLM_ASR_NUM_THREADS": "8",
        "RKLLM_ASR_MAX_SECONDS": "600",
        "RKLLM_ASR_ENABLED": "1",
        "RKLLM_ASR_VAD": "false",
        "RKLLM_MODEL_VISION_DEVICE": "auto",
    }, system=False)
    assert cfg.asr.num_threads == 8
    assert cfg.asr.max_seconds == 600
    assert cfg.asr.enabled is True
    assert cfg.asr.vad is False
    assert cfg.model.vision_device == "auto"


# ---------------------------------------------------------------------------
# 3. 代码层配置文档 / 模板同步
# ---------------------------------------------------------------------------


def test_config_docs_and_init_cover_multimodal_keys():
    docs = config_docs()
    for full in NEW_KEYS:
        assert f"`{full}`" in docs
    board = config_init("board")
    assert "92 键" in board
    for fragment in ("vision_encoder_path", "vision_device",
                     "[asr]", "model_dir", "max_seconds", "vad"):
        assert fragment in board
    # 模板本身必须是合法 TOML（注释项被注释掉，[asr] 是空表也合法）
    data = tomllib.loads(board)
    assert "asr" in data and "model" in data


# ---------------------------------------------------------------------------
# 4. caps：静态目标态 + 配置感知视图 + 渲染
# ---------------------------------------------------------------------------


def test_caps_static_multimodal_contract():
    # image_url 由 unsupported 升为 native（仅本地/data URI；远程单独标）
    assert caps.param_tier("image_url") == "native"
    assert caps.param_tier("image_url.remote") == "unsupported"
    assert "image_url" in caps.CAPS["params"]["native"]
    assert "image_url.remote" in caps.CAPS["params"]["unsupported"]
    # 语音端点 native（默认 asr.enabled=true 的目标态）
    assert caps.ENDPOINTS["audio.transcriptions"] == "native"
    assert caps.endpoint_tier("audio.transcriptions") == "native"
    # limits：格式/长度/n_image_tokens/embed_size 口径
    limits = caps.LIMITS
    assert "png" in limits["image_formats"]
    assert limits["audio_formats"] == ["wav"]
    assert limits["audio_max_seconds"] == 60
    assert limits["n_image_tokens"] == 0        # 0=运行时探测后回填
    assert limits["embed_size"] == 0
    # notes：远程 http(s) 明确拒绝 + wav/asr 限制说明
    image_note = caps.NOTES["image_url"].lower()
    assert "http" in image_note and "400" in image_note
    assert "data uri" in image_note
    assert "http" in caps.NOTES["image_url.remote"].lower()
    audio_note = caps.NOTES["audio.transcriptions"].lower()
    assert "wav" in audio_note and "verbose_json" in audio_note
    assert "segments" in audio_note or "timestamp" in audio_note
    assert limits["audio_response_formats"] == [
        "json", "text", "verbose_json", "srt", "vtt"]
    assert "asr.enabled" in audio_note
    # 端点/参数表结构不变（render_caps_doc 与旧测试依赖这四个顶层键）
    assert set(caps.CAPS) == {"endpoints", "params", "limits", "notes"}


def test_capabilities_follow_real_config():
    # 默认配置：视觉编码器未配置 → image_url 降级；ASR 默认开启 → native
    default_cfg = load_config(env={}, system=False)
    view = caps.capabilities(default_cfg)
    assert view["endpoints"]["audio.transcriptions"] == "native"
    assert "image_url" not in view["params"]["native"]
    assert "image_url" in view["params"]["unsupported"]
    assert caps.endpoint_tier("audio.transcriptions", default_cfg) == "native"

    # 显式启用视觉后 image_url 回到 native；关闭 ASR 后端点降级
    cfg = load_config(env={
        "RKLLM_MODEL_VISION_ENCODER_PATH": "/srv/vision.rknn",
        "RKLLM_ASR_ENABLED": "false",
    }, system=False)
    view = caps.capabilities(cfg)
    assert view["endpoints"]["audio.transcriptions"] == "unsupported"
    assert caps.endpoint_tier("audio.transcriptions", cfg) == "unsupported"
    assert "image_url" in view["params"]["native"]
    assert "image_url" not in view["params"]["unsupported"]
    # 未知端点仍按 unsupported（诚实原则）
    assert caps.endpoint_tier("no.such.endpoint", cfg) == "unsupported"


def test_capabilities_returns_isolated_copy():
    view = caps.capabilities()
    view["endpoints"]["chat.completions"] = "unsupported"
    view["params"]["native"].remove("image_url")
    view["limits"]["context_len"] = 1
    # 单一事实源不被调用方污染
    assert caps.ENDPOINTS["chat.completions"] == "native"
    assert "image_url" in caps.CAPS["params"]["native"]
    assert caps.LIMITS["context_len"] == 4096
    again = caps.capabilities()
    assert again["endpoints"]["chat.completions"] == "native"
    assert "image_url" in again["params"]["native"]


def test_render_caps_doc_renders_multimodal_rows():
    module = _load_script(
        "render_caps_doc",
        REPO / "工具" / "编译工具链" / "render_caps_doc.py")
    text = module.render()
    assert "audio.transcriptions" in text
    assert "| `image_url` | native |" in text
    assert "| `image_url.remote` | unsupported |" in text
    assert "n_image_tokens" in text and "embed_size" in text
    assert "audio_max_seconds" in text


# ---------------------------------------------------------------------------
# 5. schemas：content part（text / image_url）与 400 语义
# ---------------------------------------------------------------------------


def _chat(content):
    return ChatCompletionRequest(
        messages=[{"role": "user", "content": content}])


def test_schema_accepts_text_string_and_array_text():
    assert _chat("hello").messages[0]["content"] == "hello"
    parts = [{"type": "text", "text": "看图"},
             {"type": "text", "text": "再回答"}]
    assert _chat(parts).messages[0]["content"] == parts
    # assistant/tool 消息里 content=None 仍是合法形状（工具调用轮）
    req = ChatCompletionRequest(messages=[
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ])
    assert req.messages[0]["content"] is None


def test_schema_accepts_data_uri_bare_base64_and_local_paths():
    # data URI
    assert _chat([{"type": "image_url",
                   "image_url": {"url": PNG_DATA_URI}}]).messages
    # image_url 直接给字符串（部分客户端形状）
    assert _chat([{"type": "image_url",
                   "image_url": PNG_DATA_URI}]).messages
    # 裸 base64（带 PNG 魔数，避免把任意串当图片）
    assert _chat([{"type": "image_url",
                   "image_url": {"url": PNG_B64}}]).messages
    # 本地路径：绝对 / 相对 / Windows 盘符 / 裸文件名
    for path in ("/var/lib/rkllm/img.png", "./tests/data/cat.jpg",
                 "images/photo.webp", "cat.png", "C:\\data\\img.bmp"):
        req = _chat([{"type": "text", "text": "x"},
                     {"type": "image_url",
                      "image_url": {"url": path, "detail": "auto"}}])
        assert req.messages[0]["content"][1]["image_url"]["url"] == path


@pytest.mark.parametrize("url", [
    "http://example.com/a.png",
    "https://example.com/a.png",
])
def test_schema_rejects_remote_http_image_url(url):
    from pydantic import ValidationError
    with pytest.raises(ValidationError) as excinfo:
        _chat([{"type": "image_url", "image_url": {"url": url}}])
    message = str(excinfo.value)
    assert "http" in message.lower()
    assert "data" in message.lower()            # 文案告诉客户端该改用什么


@pytest.mark.parametrize("url", [
    "ftp://example.com/a.png",                  # 其它 scheme
    "file:///var/lib/rkllm/a.png",              # file:// 也不代读（只收裸路径）
    "data:text/plain;base64,aGVsbG8=",          # 非图片 data URI
    "data:image/png;base64,%%%%",               # 非法 base64
    "data:image/png;base64,",                   # 空载荷
])
def test_schema_rejects_bad_image_url_values(url):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        _chat([{"type": "image_url", "image_url": {"url": url}}])


@pytest.mark.parametrize("content", [
    [{"type": "input_audio", "input_audio": {"data": PNG_B64}}],  # 未知 part 类型
    [{"type": "text"}],                                           # text 缺 text
    [{"type": "text", "text": 123}],                              # text 类型错
    [{"type": "image_url"}],                                      # 缺 image_url
    [{"type": "image_url", "image_url": {}}],                     # 缺 url
    [{"type": "image_url", "image_url": {"url": 123}}],           # url 类型错
    [{"type": "image_url", "image_url": {"url": ""}}],            # 空 url
    ["not-a-part"],                                               # part 非对象
    [{"text": "no-type"}],                                        # 缺 type
    {"type": "text", "text": "not-a-list"},                       # content 非数组
])
def test_schema_rejects_invalid_content_parts(content):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        _chat(content)


def test_schema_keeps_messages_and_completion_contracts():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        ChatCompletionRequest(messages=[])                 # 空 messages
    with pytest.raises(ValidationError):
        ChatCompletionRequest(messages=[{"content": "no-role"}])
    # CompletionRequest 保持纯文本契约，不受多模态改动破坏
    req = CompletionRequest(prompt="hi")
    assert req.prompt == "hi" and req.model == "rkllm"
    with pytest.raises(ValidationError):
        CompletionRequest(prompt="hi", unknown_field=1)    # extra=forbid 不变


def test_http_remote_image_url_returns_openai_400():
    """真实 app 路径：schema 校验失败 → 全局 handler → OpenAI 形状 400。"""
    from fastapi.testclient import TestClient

    from rkllm.server.app import create_app

    client = TestClient(create_app(load_config(env={}, system=False),
                                   supervisor=None))
    response = client.post("/v1/chat/completions", json={
        "model": "rkllm",
        "messages": [{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": "https://example.com/cat.png"}}]}],
    })
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert "http" in error["message"].lower()
    assert error["type"] == "invalid_request_error"


# ---------------------------------------------------------------------------
# 6. release_check 键数断言同源 92
# ---------------------------------------------------------------------------


def test_release_check_expects_92_keys():
    text = (REPO / "工具" / "编译工具链" / "release_check.py").read_text(
        encoding="utf-8")
    assert re.search(r"^EXPECTED_KEYS = 92$", text, re.M)
    # 键数来源必须仍是 SCHEMA，不能写成魔法数旁路
    assert "from rkllm.config import SCHEMA" in text
