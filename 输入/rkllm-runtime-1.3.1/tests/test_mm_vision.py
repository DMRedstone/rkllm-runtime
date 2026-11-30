"""视觉多模态（task-21 / 待办事项 §3.2.3 A2–A6）单元与集成测试。

覆盖分层（不依赖 NPU；真实 C++/真机编码器用例在文件末尾按环境变量跳过）：

1. `agent/conversation.py`：content part 数组 → (prompt, images)，`<image>` 占位符
   原位置保留；远程 http(s)/data URI 的拒绝语义；URL 分类/data URI/裸 base64/
   魔数嗅探的纯函数行为。
2. `worker/frames.py`：run 帧只传图片路径（embedding 不穿帧）；`normalize_images`
   数量/长度校验；8 MiB 上限对超大 embedding 帧显式报错。
3. `worker/vision.py`：ctypes 封装的句柄生命周期/缓存/错误映射（假 libimgenc.so
   注入，不加载真库）；真实库缺失时给出构建提示。
4. `worker/engine.py`：`RKLLM_INPUT_MULTIMODAL` 分支填 struct 的字段/指针/保活，
   占位符数量、context 预算、未启用视觉时的显式错误（不加载 librkllmrt）。
5. `agent/pipeline.py`：images 经 supervisor.execute 透传，纯文本路径不变。
6. `server/routes/openai.py` + 真实 `create_app`/`TestClient`：data URI/裸 base64/
   本地路径的落盘与清理、远程 400、视觉禁用 400、非法图片 400、纯文本不产生
   临时文件（tempfile.mkdtemp 未被调用）。
"""

from __future__ import annotations

import base64
import ctypes
import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rkllm import caps  # noqa: E402
from rkllm.abi import _Input  # noqa: E402
from rkllm.agent import conversation  # noqa: E402
from rkllm.agent.conversation import (  # noqa: E402
    build_prompt, build_prompt_with_images, classify_image_url,
    parse_bare_base64, parse_data_uri, sniff_image_mime)
from rkllm.agent.pipeline import Pipeline  # noqa: E402
from rkllm.config import load_config  # noqa: E402
from rkllm.server.app import create_app  # noqa: E402
from rkllm.server import routes as _routes_pkg  # noqa: E402,F401  (确保路由模块导入)
from rkllm.worker import frames, vision  # noqa: E402
from rkllm.worker.engine import RKLLM_INPUT_MULTIMODAL, RealEngine  # noqa: E402

# 1x1 PNG（67 字节）：仅用于魔数嗅探与落盘，不参与真实解码。
PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8"
    "z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
PNG_DATA_URI = "data:image/png;base64," + base64.b64encode(PNG_1PX).decode()


# ---------------------------------------------------------------------------
# 1. conversation：prompt + images
# ---------------------------------------------------------------------------


def test_text_only_prompt_unchanged():
    prompt, images = build_prompt_with_images([
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！"},
        {"role": "user", "content": [
            {"type": "text", "text": "再见"}]},
    ])
    assert images == []
    assert "User: 你好" in prompt and "Assistant: 你好！" in prompt
    assert prompt.rstrip().endswith("Assistant:")


def test_image_parts_become_placeholders_and_paths(tmp_path):
    first = tmp_path / "a.png"
    second = tmp_path / "b.jpg"
    first.write_bytes(PNG_1PX)
    second.write_bytes(b"\xff\xd8\xff\xe0jpeg")
    prompt, images = build_prompt_with_images([
        {"role": "user", "content": [
            {"type": "text", "text": "图一"},
            {"type": "image_url", "image_url": {"url": str(first)}},
            {"type": "image_url", "image_url": {"url": str(second)}},
        ]},
    ])
    assert images == [str(first), str(second)]
    assert prompt.count("<image>") == 2
    # 占位符在文本之后、按出现顺序
    assert prompt.index("图一") < prompt.index("<image>")


def test_build_prompt_still_text_only_contract():
    """既有合同：纯文本构建器遇到图像 part 必须报错（不静默丢图）。"""
    with pytest.raises(ValueError):
        build_prompt([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://x/y.png"}}]}])


def test_remote_image_rejected():
    with pytest.raises(ValueError, match="remote|http"):
        build_prompt_with_images([{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": "https://example.com/a.png"}}]}])
    # 纯文本构建器对任何图像 part 都报错（既有合同，不静默丢图）
    with pytest.raises(ValueError):
        build_prompt([{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": "https://example.com/a.png"}}]}])


def test_data_uri_must_be_decoded_by_router():
    with pytest.raises(ValueError, match="data URI"):
        build_prompt_with_images([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": PNG_DATA_URI}}]}])


def test_unknown_content_part_rejected():
    with pytest.raises(ValueError, match="not supported"):
        build_prompt_with_images([{"role": "user", "content": [
            {"type": "audio", "audio": {}}]}])


def test_classify_image_url():
    assert classify_image_url("data:image/png;base64,AAAA") == "data"
    assert classify_image_url("/var/lib/x.png") == "path"
    assert classify_image_url("./x.png") == "path"
    assert classify_image_url("C:\\data\\x.png") == "path"
    assert classify_image_url("https://example.com/x.png") == "remote"
    assert classify_image_url("ftp://example.com/x.png") == "remote"
    assert classify_image_url(base64.b64encode(b"x" * 100).decode()) == "base64"
    assert classify_image_url("images/x.png") == "path"


def test_parse_data_uri_and_bare_base64():
    mime, data = parse_data_uri(PNG_DATA_URI)
    assert mime == "image/png" and data == PNG_1PX
    assert parse_bare_base64(base64.b64encode(PNG_1PX).decode()) == PNG_1PX
    with pytest.raises(ValueError):
        parse_data_uri("data:text/plain;base64,aGVsbG8=")
    with pytest.raises(ValueError):
        parse_data_uri("data:image/png;base64,!!!not-base64!!!")
    with pytest.raises(ValueError):
        parse_bare_base64("!!!not-base64!!!")


def test_sniff_image_mime():
    assert sniff_image_mime(PNG_1PX) == ("image/png", ".png")
    assert sniff_image_mime(b"\xff\xd8\xff\xe0rest") == ("image/jpeg", ".jpg")
    assert sniff_image_mime(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == ("image/webp", ".webp")
    assert sniff_image_mime(b"BM\x00\x00") == ("image/bmp", ".bmp")
    assert sniff_image_mime(b"GIF89a....") == ("image/gif", ".gif")
    assert sniff_image_mime(b"not an image") is None
    assert sniff_image_mime(b"") is None


# ---------------------------------------------------------------------------
# 2. frames：图片路径入帧、embedding 不穿帧
# ---------------------------------------------------------------------------


def test_normalize_images():
    assert frames.normalize_images(None) == []
    assert frames.normalize_images(["/a.png", "/b.png"]) == ["/a.png", "/b.png"]
    with pytest.raises(frames.FrameError):
        frames.normalize_images(["x"] * (frames.MAX_IMAGE_PATHS + 1))
    with pytest.raises(frames.FrameError):
        frames.normalize_images("/not-a-list")
    with pytest.raises(frames.FrameError):
        frames.normalize_images([""])
    with pytest.raises(frames.FrameError):
        frames.normalize_images(["x" * (frames.MAX_IMAGE_PATH_BYTES + 1)])


def test_run_frame_with_image_paths_fits():
    run = {"op": "run", "id": "r1", "prompt": "User: <image>hi",
           "params": {"images": ["/tmp/rkllm-vision-xxxx/img-%d.png" % i
                                 for i in range(frames.MAX_IMAGE_PATHS)],
                      "sampling": {"temperature": 0.7}}}
    size = frames.ensure_frame_fits(run)
    assert 0 < size < frames.MAX_FRAME_BYTES
    # embedding（≈2 MiB/张）绝不入帧：模拟 5 张图的原始 float 文本必然超限
    huge = {"op": "run", "id": "r2", "prompt": "x",
            "params": {"images": [], "embed": [0.5] * (5 * 1024 * 1024)}}
    with pytest.raises(frames.FrameError):
        frames.ensure_frame_fits(huge)


def test_write_frame_rejects_oversized_payload():
    import io
    with pytest.raises(frames.FrameError):
        frames.write_frame(io.BytesIO(), {"op": "run", "blob": "x" * (frames.MAX_FRAME_BYTES + 1)})


# ---------------------------------------------------------------------------
# 3. vision.py：ctypes 封装（假 libimgenc.so 注入）
# ---------------------------------------------------------------------------


class _FakeLib:
    """最小假库：实现 vision.load_library 绑定后的调用面。

    vision.py 用 `ctypes.byref(...)` 传出参；真 CDLL 会先解成指针，但 Python
    替身拿到的是 `CArgObject`（其 `_obj` 才是底层 ctypes 实例），所以这里用
    `_store()` 统一取底层对象再赋值。
    """

    def __init__(self, n_tokens=2, embed=3, n_output=1):
        self.n_tokens, self.embed, self.n_output = n_tokens, embed, n_output
        self.rkllm_vision_lib_path = "/fake/libimgenc.so"
        self.rkllm_vision_build = "fake libimgenc"
        self.init_calls = []
        self.released = 0
        self.encode_calls = 0

    @staticmethod
    def _store(cell, value):
        target = getattr(cell, "_obj", cell)
        target.value = value

    def rkllm_vision_init(self, path, core_num, n_tokens, embed, n_output,
                          width, height, channel):
        self.init_calls.append((path, core_num))
        self._store(n_tokens, self.n_tokens)
        self._store(embed, self.embed)
        self._store(n_output, self.n_output)
        self._store(width, 448)
        self._store(height, 448)
        self._store(channel, 3)
        return 0xDEADBEEF

    def rkllm_vision_encode_handle(self, handle, image_path, out_buf,
                                   capacity, n_tokens, embed, n_output):
        self.encode_calls += 1
        total = self.n_tokens * self.embed * self.n_output
        # 注意：本机 Python 构建里 int(c_ulonglong) 走的是 buffer 路径
        # （int(bytes) 报错），必须读 .value。
        capacity_value = getattr(capacity, "value", capacity)
        if int(capacity_value) < total:
            return -4
        for index in range(total):
            out_buf[index] = float(index) + 0.5
        self._store(n_tokens, self.n_tokens)
        self._store(embed, self.embed)
        self._store(n_output, self.n_output)
        return 0

    def rkllm_vision_release(self, handle):
        self.released += 1


def test_vision_encoder_lifecycle_and_cache(tmp_path, monkeypatch):
    fake = _FakeLib()
    monkeypatch.setattr(vision, "load_library", lambda path=None: fake)
    image = tmp_path / "x.png"
    image.write_bytes(PNG_1PX)

    encoder = vision.VisionEncoder("model.rknn", device="auto")
    assert encoder.meta.n_tokens == 2 and encoder.meta.embed_size == 3
    assert encoder.meta.total_floats == 6
    assert fake.init_calls and fake.init_calls[0][1] == 1     # auto → 单核(auto)
    data = encoder.encode(str(image))
    assert len(data) == 6 * 4
    floats = [ctypes.c_float.from_buffer_copy(data, i * 4).value
              for i in range(6)]
    assert floats == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    # 同一文件第二次命中 LRU（不重复编码）
    assert encoder.encode(str(image)) == data
    assert fake.encode_calls == 1
    # mtime 变化 → 重新编码
    os.utime(image, (0, 0))
    encoder.encode(str(image), use_cache=False)
    assert fake.encode_calls == 2
    encoder.close()
    assert fake.released == 1
    encoder.close()                                          # 幂等
    assert fake.released == 1


def test_vision_encoder_device_mapping():
    assert vision.device_to_core_num("auto") == 1
    assert vision.device_to_core_num(None) == 1
    assert vision.device_to_core_num("1") == 1
    assert vision.device_to_core_num("2") == 2
    assert vision.device_to_core_num("3") == 3
    with pytest.raises(vision.VisionError):
        vision.device_to_core_num("4")


def test_vision_encoder_init_failure_message(monkeypatch):
    class _BadLib(_FakeLib):
        def rkllm_vision_init(self, *args):
            return 0

    monkeypatch.setattr(vision, "load_library", lambda path=None: _BadLib())
    with pytest.raises(vision.VisionError, match="初始化失败"):
        vision.VisionEncoder("model.rknn")


def test_vision_library_missing_error(monkeypatch):
    monkeypatch.setattr(vision, "find_library", lambda path=None: None)
    with pytest.raises(vision.VisionError, match="build_imgenc|build:"):
        vision.load_library("/nonexistent/libimgenc.so")


def test_vision_encode_error_mapping(monkeypatch):
    class _ErrLib(_FakeLib):
        def rkllm_vision_encode_handle(self, *args):
            return -3

    monkeypatch.setattr(vision, "load_library", lambda path=None: _ErrLib())
    encoder = vision.VisionEncoder("model.rknn")
    with pytest.raises(vision.VisionError, match="图片解码失败") as excinfo:
        encoder.encode("/no/such/image.jpg")
    assert excinfo.value.code == -3


# ---------------------------------------------------------------------------
# 4. engine：RKLLM_INPUT_MULTIMODAL 分支（不加载 librkllmrt）
# ---------------------------------------------------------------------------


class _FakeVision:
    """与 VisionEncoder 同接口的替身（engine 只用到 meta/encode）。"""

    def __init__(self, n_tokens=2, embed=3, n_output=1):
        self.meta = vision.VisionMeta(n_tokens=n_tokens, embed_size=embed,
                                      n_output=n_output, model_width=448,
                                      model_height=448, model_channel=3)
        self.encoded = []

    def encode(self, path, **_kw):
        self.encoded.append(path)
        total = self.meta.total_floats
        return bytes((ctypes.c_float * total)(
            *[float(i + 0.5) for i in range(total)]))

    def describe(self):
        return self.meta.as_dict()


def _bare_engine(vision_encoder, *, context_len=4096, max_new_tokens=64):
    engine = object.__new__(RealEngine)
    engine.context_len = context_len
    engine.max_new_tokens = max_new_tokens
    engine.vision = vision_encoder
    engine._destroyed = False
    return engine


def test_engine_multimodal_struct_filled():
    fake_vision = _FakeVision()
    engine = _bare_engine(fake_vision)
    embeds, meta = engine._encode_images(["/a.png"], "User: <image>hi")
    assert fake_vision.encoded == ["/a.png"]
    assert meta["n_image_tokens"] == 2 and meta["n_output"] == 1

    rkllm_input = _Input()
    keep = engine._fill_multimodal(rkllm_input, b"User: <image>hi", embeds, meta)
    assert rkllm_input.input_type == RKLLM_INPUT_MULTIMODAL == 3
    image = rkllm_input.multimodal_input.image
    assert image.n_image_tokens == 2
    assert image.n_image == 1
    assert image.image_start == b"<|vision_start|>"
    assert image.image_end == b"<|vision_end|>"
    assert image.image_content == b"<|image_pad|>"
    assert image.image_width == 448 and image.image_height == 448
    pointer = image.image_embed
    assert bool(pointer)
    values = [pointer[i] for i in range(6)]
    assert values == pytest.approx([0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    # 保活：缓冲/字节串/结构都在 run_keep 里
    assert any(isinstance(item, ctypes.Array) for item in keep)
    assert rkllm_input in keep


def test_engine_multimodal_two_images_concatenated():
    fake_vision = _FakeVision(n_tokens=2, embed=3)
    engine = _bare_engine(fake_vision)
    embeds, meta = engine._encode_images(
        ["/a.png", "/b.png"], "User: <image>和<image>")
    rkllm_input = _Input()
    engine._fill_multimodal(rkllm_input, b"User: <image>x<image>", embeds, meta)
    image = rkllm_input.multimodal_input.image
    assert image.n_image == 2
    assert [image.image_embed[i] for i in range(12)] == pytest.approx(
        [0.5, 1.5, 2.5, 3.5, 4.5, 5.5,
         0.5, 1.5, 2.5, 3.5, 4.5, 5.5])


def test_engine_multimodal_requires_encoder():
    engine = _bare_engine(None)
    with pytest.raises(Exception, match="视觉编码器未启用"):
        engine._encode_images(["/a.png"], "User: <image>hi")


def test_engine_placeholder_count_mismatch():
    engine = _bare_engine(_FakeVision())
    with pytest.raises(Exception, match="占位符数量不匹配"):
        engine._encode_images(["/a.png", "/b.png"], "User: <image>hi")


def test_engine_image_context_budget_guard():
    engine = _bare_engine(_FakeVision(n_tokens=8192, embed=3),
                          context_len=4096, max_new_tokens=64)
    with pytest.raises(Exception, match="超出 context"):
        engine._encode_images(["/a.png"], "User: <image>hi")


# ---------------------------------------------------------------------------
# 5. pipeline：images 透传给 supervisor
# ---------------------------------------------------------------------------


class _FakeQueue:
    request_timeout_s = 30
    max_wait = 8

    def bump(self, *_args, **_kw):
        pass


class _FakeSupervisor:
    def __init__(self):
        self.seen = {}

    def execute(self, prompt, **kwargs):
        self.seen = {"prompt": prompt, **kwargs}
        yield "你"
        yield "好"
        yield {"perf": {"prefill_tokens": 3, "generate_tokens": 2}}

    def abort(self):
        pass


def _fake_svc(supervisor):
    class _Svc:
        model_name = "fake-model"
        system_prompt = ""
        tools_mode = "prompt"
        tool_parser = "qwen"
        max_tool_calls = 2
        json_hint = ""
        default_sampling = {}
        max_tokens_limit = 0
        context_len = 4096
        default_max_tokens = 64
        loras = ()
        queue = _FakeQueue()
        reasoning_field = "reasoning_content"

        def __init__(self):
            self.supervisor = supervisor

        def ttft_log(self, _seconds):
            pass

    return _Svc()


def test_pipeline_passes_images(tmp_path):
    image = tmp_path / "x.png"
    image.write_bytes(PNG_1PX)
    supervisor = _FakeSupervisor()
    pipeline = Pipeline(_fake_svc(supervisor), {
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "看图"},
            {"type": "image_url", "image_url": {"url": str(image)}}]}],
        "max_tokens": 8}, chat=True)
    list(pipeline.iter_tokens())
    assert supervisor.seen["images"] == [str(image)]
    assert "<image>" in supervisor.seen["prompt"]
    assert pipeline.images == [str(image)]


def test_pipeline_text_only_images_empty():
    supervisor = _FakeSupervisor()
    pipeline = Pipeline(_fake_svc(supervisor), {
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        chat=True)
    list(pipeline.iter_tokens())
    assert supervisor.seen["images"] == []
    assert pipeline.images == []


# ---------------------------------------------------------------------------
# 6. HTTP 端点（真实 load_config + create_app + TestClient，fake supervisor）
# ---------------------------------------------------------------------------


class _HttpSupervisor:
    state = "ready"
    metrics = {"worker_restarts_total": 0}
    vision_info = {"n_image_tokens": 196, "embed_size": 2560, "n_output": 1,
                   "model_width": 448, "model_height": 448}

    def __init__(self, tokens=("你", "好")):
        self.tokens = list(tokens)
        self.seen_images = None
        self.existed = None

    def is_ready(self):
        return True

    def execute(self, prompt, **kwargs):
        self.seen_images = kwargs.get("images")
        self.prompt = prompt
        self.existed = ([os.path.exists(path) for path in self.seen_images]
                        if self.seen_images else [])
        for token in self.tokens:
            yield token
        yield {"perf": {"prefill_tokens": 10, "generate_tokens": 2}}

    def abort(self):
        pass


def _make_client(tmp_path, *, vision_enabled=True):
    cfg = load_config(env={})
    model_path = tmp_path / "vision.rknn"
    if vision_enabled:
        model_path.write_bytes(b"\x00" * 16)
        cfg.values["model.vision_encoder_path"] = str(model_path)
    else:
        cfg.values["model.vision_encoder_path"] = ""
    supervisor = _HttpSupervisor()
    app = create_app(cfg, supervisor=supervisor)
    return TestClient(app), supervisor


def test_http_data_uri_image_flow_and_cleanup(tmp_path):
    client, supervisor = _make_client(tmp_path)
    with client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "这是什么"},
                {"type": "image_url", "image_url": {"url": PNG_DATA_URI}}]}],
            "max_tokens": 8})
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "你好"
    assert len(supervisor.seen_images) == 1
    temp_path = supervisor.seen_images[0]
    assert supervisor.existed == [True]         # 生成期间临时文件存在
    assert "rkllm-vision-" in temp_path
    assert not os.path.exists(temp_path)        # 请求结束后清理
    assert not os.path.exists(os.path.dirname(temp_path))


def test_http_bare_base64_image(tmp_path):
    client, supervisor = _make_client(tmp_path)
    with client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url":
                 {"url": base64.b64encode(PNG_1PX).decode()}}]}]})
        assert response.status_code == 200
    assert len(supervisor.seen_images) == 1
    assert not os.path.exists(supervisor.seen_images[0])


def test_http_local_path_image(tmp_path):
    local = tmp_path / "photo.png"
    local.write_bytes(PNG_1PX)
    client, supervisor = _make_client(tmp_path)
    with client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": str(local)}}]}]})
        assert response.status_code == 200
    assert supervisor.seen_images == [os.path.realpath(str(local))]


def test_http_remote_image_400(tmp_path):
    client, _ = _make_client(tmp_path)
    with client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": "https://example.com/x.png"}}]}]})
    assert response.status_code == 400
    body = response.json()
    assert "error" in body
    assert "remote" in json.dumps(body, ensure_ascii=False).lower()


def test_http_image_disabled_400(tmp_path):
    client, supervisor = _make_client(tmp_path, vision_enabled=False)
    with client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": PNG_DATA_URI}}]}]})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "image_not_supported"
    assert supervisor.seen_images is None
    # caps 同步降级：视觉关闭时 image_url 不在 native 列表
    with client:
        caps_json = client.get("/v1/capabilities").json()
    assert "image_url" not in caps_json["params"]["native"]
    assert "image_url" in caps_json["params"]["unsupported"]


def test_http_vision_capabilities_probe_values(tmp_path):
    client, _ = _make_client(tmp_path)
    with client:
        caps_json = client.get("/v1/capabilities").json()
    assert caps_json["params"]["native"].count("image_url") == 1
    limits = caps_json["limits"]
    assert limits["n_image_tokens"] == 196
    assert limits["embed_size"] == 2560


def test_http_bad_image_bytes_400(tmp_path):
    payload = base64.b64encode(b"definitely not an image").decode()
    client, _ = _make_client(tmp_path)
    with client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url":
                 {"url": "data:image/png;base64," + payload}}]}]})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_image_format"


def test_http_too_many_images_400(tmp_path):
    client, _ = _make_client(tmp_path)
    parts = [{"type": "image_url", "image_url": {"url": PNG_DATA_URI}}
             for _ in range(6)]
    with client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": parts}]})
    assert response.status_code in (400, 422)
    assert "too many images" in json.dumps(response.json(), ensure_ascii=False)


def test_http_missing_local_image_400(tmp_path):
    client, _ = _make_client(tmp_path)
    with client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": str(tmp_path / "missing.png")}}]}]})
    assert response.status_code == 400
    body = json.dumps(response.json(), ensure_ascii=False)
    assert "image_not_found" in body or "not found" in body


def test_http_stream_image_cleanup(tmp_path):
    client, supervisor = _make_client(tmp_path)
    with client:
        with client.stream("POST", "/v1/chat/completions", json={
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": PNG_DATA_URI}}]}],
                "stream": True}) as response:
            lines = [line for line in response.iter_lines()
                     if line.startswith("data:")]
    assert lines and lines[-1] == "data: [DONE]"
    temp_path = supervisor.seen_images[0]
    assert supervisor.existed == [True]
    assert not os.path.exists(temp_path)


def test_http_text_only_no_tempdir(tmp_path, monkeypatch):
    """纯文本请求不得创建视觉临时目录（零副作用）。"""
    created = []
    real_mkdtemp = __import__("tempfile").mkdtemp

    def _spy(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created.append(path)
        return path

    monkeypatch.setattr("tempfile.mkdtemp", _spy)
    client, supervisor = _make_client(tmp_path)
    with client:
        response = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 200
    assert supervisor.seen_images == []
    assert created == []


# ---------------------------------------------------------------------------
# 7. 真实 C++ 编码器（板端 only，默认跳过）
# ---------------------------------------------------------------------------


def test_real_vision_encoder_board_only():
    """真机：设置 RKLLM_TEST_VISION_MODEL(+_IMAGE) 后在板端跑真实 libimgenc.so。"""
    model = os.environ.get("RKLLM_TEST_VISION_MODEL")
    image = os.environ.get("RKLLM_TEST_VISION_IMAGE")
    if not model or not image:
        pytest.skip("board-only：需要 RKLLM_TEST_VISION_MODEL / RKLLM_TEST_VISION_IMAGE")
    if vision.find_library() is None:
        pytest.skip("board-only：找不到 libimgenc.so")
    data, meta = vision.encode_image(model, image)
    assert len(data) == meta.total_floats * 4
    assert meta.n_tokens > 0 and meta.embed_size > 0
