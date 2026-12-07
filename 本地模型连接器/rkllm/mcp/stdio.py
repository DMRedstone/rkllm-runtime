"""stdio 传输：读线程 + 推理池 + 控制池 + 取消传导 + 进度通知（MCP 设计 §6.1）。

线程模型：
- reader 线程只做三件事：读一行、处理通知（cancelled/ping）、把 tools/call
  提交给线程池。**绝不在 reader 里执行工具**——否则一次 ask（最长 45 s）
  期间收不到取消通知，也收不到 job 轮询，job 机制形同虚设。
- 两个池：推理池 max_workers=mcp.max_concurrent（默认 1，板端串行）；控制池
  固定 2 线程，只跑 status/job。长同步 ask 占住推理池时，job/status 仍能秒回
  （审计项：单池时 job 轮询会被排队的同步调用挡住）。
- stdout 写入全局锁：一条协议报文绝不拆开。
- 单条消息上限 8 MiB；非法 JSON 回 -32700 后继续服务，不退出。
- 取消：notifications/cancelled 用 JSON-RPC 请求 id 匹配，命中后置位取消标志，
  工具层把它传给 Backend → 在 SSE chunk 边界中断。
- 进度：独立心跳线程在任务执行期间按 interval 发 notifications/progress，
  不再像旧实现那样先睡满 12 个周期才真正开始推理。
- 进程退出时取消在飞任务。
"""
from __future__ import annotations

import json
import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .backend import BackendError, SEMANTIC_KINDS
from .jobs import (JobTable, DEFAULT_BYTES_PER_TOKEN, estimate_seconds,
                   estimate_tokens, job_timeout_s, sync_token_cap)
from .protocol import (Dispatcher, JsonRpcError, INVALID_PARAMS, INVALID_REQUEST,
                       PARSE_ERROR, PROTOCOL_2026, SERVER_INFO,
                       TOOLS_LIST_CACHE_META_2026, default_protocol_version,
                       detect_protocol)
from . import tools as tools_mod

MAX_MESSAGE_BYTES = 8 * 1024 * 1024
# 板端能力/实测速率的刷新周期（秒）。A 方案的性能快照必须周期性重读：
# 构造时板端通常还没跑过推理、tok_s_hist 无样本（source=cold），只在 __init__
# 刷一次会让实测 decode_tok_s 永远拿不到（P1-A）。30 s 足够让首批样本出现后
# 很快生效，且 /health 是廉价探针。做成常量而非配置项：属运行时机制，不暴露。
BOARD_REFRESH_INTERVAL_S = 30
# 判定 job 时的"预期生成 token"上限：典型短回答长度。它不是模型参数
# （真实上限来自板端 `limits.default_max_tokens`），只用于估算"要不要转 job"。
ESTIMATE_TOKENS_CAP = 128
# 客户端硬超时的安全余量（秒）：MCP 调用方通常 60 s 硬超时，留出网络与序列化
# 开销，避免同步请求刚好卡在边界被掐断。这是**客户端**约束，不是模型参数。
CLIENT_TIMEOUT_MARGIN_S = 15
# job 读超时：估算的倍数与上限。属传输层常量（板端不知道客户端会等多久），
# 因此不做成配置项；上限与板端 job_timeout_max_s 默认对齐。
JOB_TIMEOUT_FACTOR = 1.5
JOB_TIMEOUT_MAX_S = 4200.0


def _finite(value: float) -> bool:
    """JSON/TOML 可带 Infinity/NaN，落进快照前统一判有限（P2.5 配置/性能路径）。"""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


class CancelFlag:
    """同步调用的取消句柄（不占 job 表，避免伪 job 把真 job 挤掉）。"""

    __slots__ = ("_event",)

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> bool:
        self._event.set()
        return True

    def is_set(self) -> bool:
        return self._event.is_set()


class StdioServer:
    def __init__(self, backend, cfg: dict, model_class: str = "4b",
                 protocol_version: str | None = None,
                 job_estimate: Callable[[dict], float] | None = None):
        self.backend = backend
        self.cfg = cfg
        self.model_class = model_class
        self._job_estimate = job_estimate
        self.jobs = JobTable(ttl_s=cfg.get("job_ttl_s", 600),
                             max_jobs=cfg.get("job_max", 8))
        self._write_lock = threading.Lock()
        # O-3：协议输出走私有 fd（serve_forever 里 dup 出来），None 时回退 sys.stdout
        self._out = None
        self._inflight: dict[str, Any] = {}     # request_id -> Job | CancelFlag
        self._lock = threading.Lock()
        self._sessions: dict[str, list[dict]] = {}
        self._sessions_lock = threading.Lock()
        self._protocol_version = protocol_version
        # mcp.max_concurrent：同时在飞**推理**工具数（默认 1，板端串行）。
        # status/job 不改推理状态，走独立控制池，长 ask 期间仍可秒回。
        # 显式判 None 而非 falsy：配 0 是"不要并发"的合法表达，不能被
        # `or POOL_WORKERS` 吞成 4 路并发（2026-11-19 审计 P2）。
        _concurrent = cfg.get("max_concurrent")
        try:
            workers = max(1, int(1 if _concurrent is None else _concurrent))
        except (TypeError, ValueError):
            workers = 1
        self._pool = ThreadPoolExecutor(max_workers=workers,
                                        thread_name_prefix="mcp-call")
        self._control_pool = ThreadPoolExecutor(max_workers=2,
                                                thread_name_prefix="mcp-ctl")
        # P2：推理并发统一闸门——同步工具走 _pool，异步 job 用裸线程会绕过
        # _pool 的 max_concurrent，job_max=8 时 8 路推理同打板端。用同一信号量
        # 把同步与异步都限制在 max_concurrent。
        self._infer_sem = threading.Semaphore(workers)
        self._handlers = tools_mod.build_handlers(
            backend, cfg, self.jobs,
            extract_retries=cfg.get("extract_retries", 2),
            sessions=self._sessions, sessions_lock=self._sessions_lock)
        self.dispatcher = self._build_dispatcher()
        # 板端能力/实测速率：启动即刷一次，之后周期重刷（P1-A）。
        # 失败不影响启动，退回 env 默认/cold 兜底。
        self._board_refresh_stop = threading.Event()
        threading.Thread(target=self._board_refresh_loop, daemon=True,
                         name="mcp-board-refresh").start()

    def _board_refresh_loop(self) -> None:
        """周期性重读 `/health`，让实测速率在板端跑过样本后能被刷新到。

        wait(interval) 可被 `_board_refresh_stop` 立即唤醒退出，进程退出不残留
        线程；单次刷新由 `_refresh_model_class` 自己吞异常，循环不会因板端暂时
        不可达而中断（P1-A）。
        """
        while not self._board_refresh_stop.is_set():
            self._refresh_model_class()
            if self._board_refresh_stop.wait(BOARD_REFRESH_INTERVAL_S):
                break

    def _refresh_model_class(self) -> None:
        """从板端 `/health` 拉取能力与实测性能，写进只读快照 `cfg["_board"]`。

        连接器不再自带"档位表 + 阈值"这套判断参数：解码速率、上下文、输出上限、
        队列超时全部由板端给出（`/health.perf` 与 `/health.limits`）。
        `_board` 以下划线开头，且不在 `default_cfg()` 里，因此 TOML/env 都写不进来
        （`load_cfg` 只覆盖已存在的键），它纯粹是运行时快照。
        """
        try:
            info = self.backend.status()
            if not isinstance(info, dict):
                return
            board: dict = dict(self.cfg.get("_board") or {})

            found = info.get("model_class")
            # 非字符串真值（旧版板端/异常响应）调 .endswith 会抛 AttributeError，
            # 被外层 except 吞掉后整轮 perf/limits 都解析不到（2026-11-19 审计 P2）。
            if isinstance(found, str) and found.endswith("b"):
                self.model_class = found
                self.cfg["model_class"] = found
            context_len = info.get("context_len")
            if isinstance(context_len, int) and context_len > 0:
                # 工具层的输入预算按板端实际上下文收窄（避免 4k+ 汉字 400）
                self.cfg["context_len"] = context_len

            perf = info.get("perf")
            if isinstance(perf, dict):
                tok_s = perf.get("decode_tok_s")
                if isinstance(tok_s, (int, float)) and tok_s > 0:
                    board["decode_tok_s"] = float(tok_s)
                # P2.5：prefill 用板端实测 ttft_s（首 token 延迟），不再依赖
                # 连接器里写死的 44 tok/s 常量。冷启动（无 ttft）时由 jobs.py
                # 用 COLD_PREFILL_TOK_S 兜底。
                ttft = perf.get("ttft_s")
                if isinstance(ttft, (int, float)) and ttft > 0 \
                        and _finite(float(ttft)):
                    board["ttft_s"] = float(ttft)
                board["perf_source"] = perf.get("source") or "cold"

            # P2.5：token 预算与板端 tokenizer 对齐。/health.tokens 带
            # bytes_per_token（板端 agent/tokens.py 的自校准值），连接器的
            # 输入裁剪/prompt 预算/prefill 估算统一按它折算。
            tokens_info = info.get("tokens")
            if isinstance(tokens_info, dict):
                bpt = tokens_info.get("bytes_per_token")
                if isinstance(bpt, (int, float)) and 1.0 <= float(bpt) <= 16.0 \
                        and _finite(float(bpt)):
                    board["bytes_per_token"] = float(bpt)

            limits = info.get("limits")
            if isinstance(limits, dict):
                for src, dst in (("max_tokens_limit", "max_tokens_limit"),
                                 ("default_max_tokens", "default_max_tokens"),
                                 ("context_margin_tokens", "context_margin_tokens"),
                                 ("request_timeout_s", "request_timeout_s")):
                    value = limits.get(src)
                    if isinstance(value, int) and value > 0:
                        board[dst] = value
                        # P1-C：默认生成长度回写 cfg，让 tools.py 各 handler 的
                        # `cfg["default_max_tokens"]` 正常路径也拿到板端值，而不是
                        # 只有 _out_tokens 的 except 分支才读快照。回写时机与周期
                        # 刷新一致（见 _board_refresh_loop），换模型后自动跟随。
                        if dst == "default_max_tokens":
                            self.cfg["default_max_tokens"] = value

            self.cfg["_board"] = board
        except Exception:
            pass

    # -- 底层 IO ------------------------------------------------------------

    def _send(self, obj: dict) -> None:
        with self._write_lock:
            handle = self._out if self._out is not None else sys.stdout
            handle.write(json.dumps(obj, ensure_ascii=False) + "\n")
            handle.flush()

    def _notify_progress(self, progress_token, progress: float,
                         total: float | None = None) -> None:
        if not self.cfg.get("progress_interval_s", 5):
            return
        note: dict = {"jsonrpc": "2.0",
                      "method": "notifications/progress",
                      "params": {"progressToken": progress_token,
                                 "progress": progress}}
        if total is not None:
            note["params"]["total"] = total
        self._send(note)

    def _tool_enabled(self, short: str) -> bool:
        """mcp.tools：启用的工具（短名）；空=全部；status/job 控制工具恒可用。

        配置来源有三条路径（TOML 数组 / env 逗号串 / 程序内 list），归一化后
        可能是 list 也可能是字符串。**必须按元素比较**——直接 `set(字符串)`
        会打散成单字符，导致所有工具被判禁用（2026-11-19 审计 P0）。
        """
        enabled = self.cfg.get("tools") or ()
        if isinstance(enabled, str):
            enabled = [s.strip() for s in enabled.split(",") if s.strip()]
        if not enabled:
            return True
        return short in ("status", "job") or short in set(enabled)

    # -- 方法注册 ------------------------------------------------------------

    def _build_dispatcher(self) -> Dispatcher:
        supported = self.cfg.get("protocol_versions") or None
        # P2.5：未显式判定版本时，回退版本必须落在 mcp.protocol_versions 内，
        # 否则收缩支持范围后 initialize 会返回一个"不支持"的版本。
        version = self._protocol_version or default_protocol_version(supported)
        disp = Dispatcher(version, supported=supported)
        version = disp.protocol_version          # 归一化后的生效版本
        prefix = self.cfg["tool_prefix"]

        def initialize(params: dict) -> dict:
            return {"protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO}

        def tools_list(params: dict) -> dict:
            defs = [d for d in tools_mod.tool_definitions(prefix)
                    if self._tool_enabled(
                        d["name"][len(prefix):]
                        if prefix and d["name"].startswith(prefix) else d["name"])]
            result = {"tools": defs}
            if version == PROTOCOL_2026:
                # 2026 列表结果必须带缓存元数据（设计 §1.1；工具表是静态的）。
                # 元数据常量集中在 protocol.py，传输层不再写版本分支。
                result.update(TOOLS_LIST_CACHE_META_2026)
            return result

        def server_discover(params: dict) -> dict:
            # 全版本实现：新客户端探针 + 旧客户端兼容探测（设计 §1.2）
            return {"serverInfo": SERVER_INFO,
                    "protocolVersion": version,
                    "supportedVersions": list(disp.supported),
                    "capabilities": {"tools": {}},
                    "tools": [t["name"] for t in tools_mod.tool_definitions(prefix)
                              if self._tool_enabled(
                                  t["name"][len(prefix):]
                                  if prefix and t["name"].startswith(prefix)
                                  else t["name"])]}

        def ping(params: dict) -> dict:
            return {}

        def tools_call(params: dict) -> dict:
            return self._tools_call(params)

        def cancelled(params: dict) -> dict:
            request_id = str(params.get("requestId"))
            with self._lock:
                handle = self._inflight.get(request_id)
            if handle is not None:
                handle.cancel()
            return {}

        disp.register("initialize", initialize)
        disp.register("tools/list", tools_list)
        disp.register("tools/call", tools_call)
        disp.register("ping", ping)
        disp.register("notifications/cancelled", cancelled)
        disp.register("server/discover", server_discover)
        return disp

    # -- tools/call 编排：job 判定 + 进度 + 取消 ------------------------------

    def _tools_call(self, params: dict) -> dict:
        if not isinstance(params, dict):
            raise JsonRpcError(INVALID_PARAMS, "tools/call params 必须是对象")
        name = str(params.get("name", ""))
        meta = params.get("_meta")
        progress_token = (meta.get("progressToken")
                          if isinstance(meta, dict) else None)
        request_id = self.dispatcher.current_request_id
        prefix = self.cfg["tool_prefix"]
        short = name[len(prefix):] if name.startswith(prefix) else name
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise JsonRpcError(INVALID_PARAMS, "arguments 必须是对象")
        if not self._tool_enabled(short):
            raise JsonRpcError(INVALID_PARAMS, "tool 已禁用: %s" % name)

        if short == "job":
            return self._job_tool(arguments)
        handler = self._handlers.get(short)
        if handler is None:
            raise JsonRpcError(INVALID_PARAMS, f"unknown tool: {name}")
        # P2.5：extract 的 schema 在"转 job"之前先做结构校验。否则畸形
        # schema 会先被转成 job（extract 默认估算必然超阈值），-32602 要等到
        # 轮询终帧才出现，客户端拿不到即时的参数错误。
        if short == "extract":
            tools_mod.validate_schema_definition(arguments.get("schema"))

        # status 只读不推理，恒同步秒回（实测发现：job 化判定按 max_tokens
        # 估算会把 status 也转后台，违反设计 §4.1「秒回」语义）
        if short == "status":
            return handler(arguments)

        # 语音转写（local_llm_transcribe）：板端 CPU 子进程执行、不占 NPU，
        # 耗时与音频时长线性（通常 <10 s），不适用为 NPU 生成设计的 job 判定/
        # 推理闸门。恒同步；失败按 BackendError.kind 归一为有语义 isError。
        if short == "transcribe":
            try:
                return handler(
                    arguments, should_cancel=None,
                    timeout_s=float(self.cfg.get("target_timeout_s", 120)))
            except BackendError as exc:
                if getattr(exc, "kind", "") in SEMANTIC_KINDS:
                    return self._backend_error_result(exc)
                raise

        # job 化判定：估算耗时超过阈值（task_mode=never 强制同步 / always 强制 job）
        estimator = self._job_estimate
        estimate = (estimator(arguments) if estimator
                    else self._default_estimate(arguments, short))
        task_mode = self.cfg.get("task_mode", "auto")
        threshold = self._task_threshold()
        force_job = task_mode == "always"
        if task_mode != "never" and (force_job or estimate > threshold):
            # job 的读超时必须覆盖"真的生成满 max_tokens"的最坏情况，而不是
            # 只覆盖判定用的预期值（否则默认 ask 判 job 后仍会被超时掐断）。
            worst = self._job_worst_estimate(arguments, short)
            return self._run_as_job(short, handler, arguments, progress_token,
                                    request_id, estimate=estimate,
                                    timeout_s=self._job_timeout(worst))

        # 同步执行：复用 reader 在入池前预注册的 CancelFlag（排队期间也能
        # 被 notifications/cancelled 取消）。若未预注册则兜底新建。
        key = str(request_id) if request_id is not None else None
        with self._lock:
            flag = self._inflight.get(key) if key is not None else None
        if flag is None:
            flag = CancelFlag()
            if key is not None:
                with self._lock:
                    self._inflight[key] = flag
        try:
            with self._infer_sem:
                # 同步调用的生成上限夹到"估算仍落在阈值内"的安全值：默认
                # max_tokens=512 不再把短任务恒转 job，也不会真跑过客户端
                # 60 s 硬超时；被夹断时 finish_reason=length 会给出提示。
                result = handler(
                    arguments, should_cancel=flag.is_set,
                    max_tokens_cap=self._sync_token_cap(arguments, short),
                    timeout_s=float(self.cfg.get("target_timeout_s", 120)))
            if flag.is_set():
                return {"content": [{"type": "text", "text": "任务已取消"}],
                        "isError": True, "_meta": {"cancelled": True}}
            return result
        except tools_mod.Cancelled:
            return {"content": [{"type": "text", "text": "任务已取消"}],
                    "isError": True, "_meta": {"cancelled": True}}
        except BackendError as exc:
            # P2-B：板端忙/加载中是"可重试"的临时状态，不是内部错误。
            # P2.5：400/401/流中错误也归一为有语义的 isError 结果（_meta.kind/
            # httpStatus/retryAfter），不再统一 -32603；非语义的通用错误仍
            # 原样抛出（dispatcher 兜成 -32603，保留旧行为与既有回归）。
            if getattr(exc, "kind", "") in SEMANTIC_KINDS:
                return self._backend_error_result(exc)
            raise
        finally:
            if key is not None:
                with self._lock:
                    self._inflight.pop(key, None)

    @staticmethod
    def _backend_error_result(exc: BackendError) -> dict:
        """把有语义的 BackendError 转成 MCP tool result（isError + _meta）。"""
        kind = getattr(exc, "kind", "backend")
        meta = exc.meta()
        retry = getattr(exc, "retry_after_s", None)
        if kind in ("busy", "loading", "rate_limited"):
            meta["busy"] = True
            hint = ("建议 %s 秒后重试" % retry
                    if isinstance(retry, (int, float)) else "请稍后重试")
            text = "板端繁忙，%s：%s" % (hint, str(exc)[:300])
        elif kind == "auth":
            text = ("板端鉴权失败：请检查连接器 mcp.toml 的 target_api_key / "
                    "RKLLM_API_KEY 是否与板端 server.api_key 一致。%s"
                    % str(exc)[:240])
        elif kind == "bad_request":
            text = ("板端拒绝了本次请求（参数或输入超出上下文预算），"
                    "请缩短输入/降低 max_tokens 后重试。%s" % str(exc)[:240])
        elif kind == "not_found":
            text = "板端端点不存在：请检查 target_endpoint 是否指向板端 /v1。%s" \
                   % str(exc)[:240]
        elif kind == "unsupported":
            text = ("板端未启用该能力（capability=unsupported）："
                    "语音转写需要在板端设置 asr.enabled=true、安装 sherpa-onnx "
                    "并放置 SenseVoice 模型；%s" % str(exc)[:240])
        elif kind == "stream":
            text = "板端推理流中断：%s" % str(exc)[:300]
        else:                                   # upstream / http
            text = "板端服务错误：%s" % str(exc)[:300]
        return {"content": [{"type": "text", "text": text}],
                "isError": True, "_meta": meta}

    def _estimate_decode_tokens(self, arguments: dict,
                                short: str | None) -> int:
        """判定 job 时用的"预期生成 token"。

        旧实现直接拿 max_tokens 当预期输出：默认 512 在 4B 上估算 114 s，
        导致 ask/chat/batch/extract **恒转 job**。现在：
        - 未显式传 max_tokens 时按 ESTIMATE_TOKENS_CAP 估（典型短回答长度）；
        - ask 显式传 max_tokens 时按显式值估（大请求继续转 job，避免超时）；
        - extract 按 (重试次数+1) 次尝试估（校验重试是真实的多次推理）；
        - batch 按段数估（串行逐段推理，旧估算漏乘段数）。
        """
        cap = ESTIMATE_TOKENS_CAP
        # 生成上限优先用板端给的默认值（`/health.limits.default_max_tokens`），
        # 板端未给（老版本）才回落配置/512。
        try:
            default = int(self._board_val("default_max_tokens", 0)
                          or self.cfg.get("default_max_tokens", 512) or 512)
        except (TypeError, ValueError):
            default = 512
        per_call = min(default, cap)
        explicit = arguments.get("max_tokens")
        if explicit is not None:
            try:
                per_call = max(1, int(explicit))
            except (TypeError, ValueError, OverflowError):
                # OverflowError：JSON 里的 Infinity（json.loads 默认接受）转 int
                # 会抛，且不是 ValueError——漏捕会变成 -32603（2026-11-19 审计 P2）。
                per_call = min(default, cap)
        if short == "extract":
            try:
                retries = max(0, int(self.cfg.get("extract_retries", 2) or 0))
            except (TypeError, ValueError):
                retries = 0
            return min(default * 2, cap) * (retries + 1)
        if short == "batch":
            segments = arguments.get("segments")
            count = len(segments) if isinstance(segments, list) else 1
            try:
                max_segments = max(1, int(self.cfg.get("batch_max_segments", 20) or 1))
            except (TypeError, ValueError):
                max_segments = 1
            return per_call * max(1, min(count, max_segments))
        return per_call

    def _board_val(self, key: str, default=None):
        """读板端能力快照（`_board`）；未刷新到就是 default。"""
        board = self.cfg.get("_board") or {}
        value = board.get(key, default)
        return default if value is None else value

    def _bytes_per_token(self) -> float:
        """板端 tokenizer 口径（`/health.tokens.bytes_per_token`）。"""
        try:
            value = float(self._board_val("bytes_per_token",
                                          DEFAULT_BYTES_PER_TOKEN))
        except (TypeError, ValueError, OverflowError):
            return DEFAULT_BYTES_PER_TOKEN
        return value if value > 0 and _finite(value) \
            else DEFAULT_BYTES_PER_TOKEN

    def _prefill_tokens(self, arguments: dict) -> int:
        """按板端 tokenizer 估算 prompt token（与输入裁剪/预算同口径）。"""
        text = json.dumps(arguments, ensure_ascii=False)
        return estimate_tokens(text, self._bytes_per_token())

    def _board_ttft(self) -> float | None:
        """板端实测首 token 延迟；无样本返回 None（走冷启动兜底）。"""
        value = self._board_val("ttft_s")
        if isinstance(value, (int, float)) and value > 0 and _finite(value):
            return float(value)
        return None

    def _task_threshold(self) -> float:
        """转 job 的耗时阈值 = 客户端硬超时 − 安全余量。

        这是**客户端**约束（MCP 调用方通常 60 s 硬超时），不属于模型能力，
        因此留在连接器；模型侧参数（速率/上下文/输出上限）全部来自板端。
        """
        try:
            client = float(self.cfg.get("client_timeout_s", 60) or 60)
        except (TypeError, ValueError):
            client = 60.0
        return max(5.0, client - CLIENT_TIMEOUT_MARGIN_S)

    def _default_estimate(self, arguments: dict, short: str | None = None) -> float:
        return estimate_seconds(self.model_class,
                                self._prefill_tokens(arguments),
                                self._estimate_decode_tokens(arguments, short),
                                decode_tok_s=self._board_val("decode_tok_s"),
                                ttft_s=self._board_ttft())

    def _sync_token_cap(self, arguments: dict, short: str | None) -> int:
        """同步路径的安全生成上限（见 jobs.sync_token_cap）。"""
        cap = sync_token_cap(self.model_class, self._prefill_tokens(arguments),
                             self._task_threshold(),
                             decode_tok_s=self._board_val("decode_tok_s"),
                             ttft_s=self._board_ttft())
        if short == "batch":
            segments = arguments.get("segments")
            count = len(segments) if isinstance(segments, list) else 1
            try:
                max_segments = max(1, int(self.cfg.get("batch_max_segments", 20) or 1))
            except (TypeError, ValueError):
                max_segments = 1
            cap = max(8, cap // max(1, min(count, max_segments)))
        return cap

    def _job_worst_estimate(self, arguments: dict,
                            short: str | None) -> float:
        """job 的最坏耗时估算（按实际会请求的 max_tokens/段数/重试次数）。

        判定 job 用"预期生成"（_estimate_decode_tokens，含 cap），但 job 路径
        实际会按 default_max_tokens 生成：读超时必须按最坏值放宽，否则
        默认 ask（预期 85 s 判 job、实际可能 341 s）仍会被 120 s 掐断。
        """
        # 生成上限优先用板端给的默认值（`/health.limits.default_max_tokens`），
        # 板端未给（老版本）才回落配置/512。
        try:
            default = int(self._board_val("default_max_tokens", 0)
                          or self.cfg.get("default_max_tokens", 512) or 512)
        except (TypeError, ValueError):
            default = 512
        explicit = arguments.get("max_tokens")
        if short == "extract":
            try:
                retries = max(0, int(self.cfg.get("extract_retries", 2) or 0))
            except (TypeError, ValueError):
                retries = 0
            tokens = default * 2 * (retries + 1)
        elif short == "batch":
            segments = arguments.get("segments")
            count = len(segments) if isinstance(segments, list) else 1
            try:
                max_segments = max(1, int(self.cfg.get("batch_max_segments", 20) or 1))
            except (TypeError, ValueError):
                max_segments = 1
            tokens = default * max(1, min(count, max_segments))
        else:
            try:
                tokens = max(1, int(explicit)) if explicit is not None else default
            except (TypeError, ValueError, OverflowError):
                # OverflowError 同 _estimate_decode_tokens：Infinity 转 int 抛出
                tokens = default
        text = json.dumps(arguments, ensure_ascii=False)
        prefill = estimate_tokens(text, self._bytes_per_token())
        return estimate_seconds(self.model_class, prefill, tokens,
                                decode_tok_s=self._board_val("decode_tok_s"),
                                ttft_s=self._board_ttft())

    def _job_timeout(self, estimate: float) -> float:
        """job 读超时 = max(板端请求超时, 估算×factor+30)，上限为传输层常量。

        旧实现 job 与同步共用 120 s：27B 档 512 token（估算 341 s）必被掐断。
        `base` 取板端 `limits.request_timeout_s`（板端已给），拿不到才用
        `target_timeout_s` 兜底。
        """
        try:
            base = float(self._board_val("request_timeout_s", 0)
                         or self.cfg.get("target_timeout_s", 120) or 120)
        except (TypeError, ValueError):
            base = 120.0
        return job_timeout_s(estimate, base_s=base,
                             factor=JOB_TIMEOUT_FACTOR, max_s=JOB_TIMEOUT_MAX_S)

    def _run_as_job(self, short: str, handler, arguments: dict,
                    progress_token, request_id=None, *,
                    estimate: float | None = None,
                    timeout_s: float | None = None) -> dict:
        job = self.jobs.create(short=short)
        if self.jobs.get(job.id) is None:      # 防御：刚建即被逐出
            raise JsonRpcError(-32603, "job table overflow")
        job_timeout = float(timeout_s or self.cfg.get("target_timeout_s", 120))
        key = str(request_id) if request_id is not None else None
        # 复用 reader 在入池前预注册的 CancelFlag：若已取消则立即 job.cancel()
        with self._lock:
            pre_flag = self._inflight.get(key) if key is not None else None
        if isinstance(pre_flag, CancelFlag):
            if pre_flag.is_set():
                job.cancel()
        if key is not None:
            with self._lock:
                self._inflight[key] = job

        def runner():
            stop_progress = threading.Event()

            def heartbeat() -> None:
                interval = max(1, int(self.cfg.get("progress_interval_s", 5)))
                step = 0
                while not stop_progress.wait(interval):
                    if job.cancel_requested:
                        return
                    step += 1
                    self._notify_progress(progress_token, step * interval, None)

            progress_thread = None
            if progress_token is not None and self.cfg.get("progress_interval_s", 5):
                progress_thread = threading.Thread(
                    target=heartbeat, daemon=True, name="mcp-job-progress-" + job.id)
                progress_thread.start()
            try:
                if job.cancel_requested:
                    return
                # 注意：必须传**可调用对象**——`job.cancel_requested` 是 property，
                # 直接传会得到当时的 bool（永远 False），取消检查就等于没接
                # （2026-10-21 真机发现：cancel 后槽位仍被占到任务结束）。
                def _should_cancel():
                    if isinstance(pre_flag, CancelFlag) and pre_flag.is_set():
                        job.cancel()
                        return True
                    return job.cancel_requested
                with self._infer_sem:
                    result = handler(arguments, should_cancel=_should_cancel,
                                     max_tokens_cap=None,
                                     timeout_s=job_timeout)
                if job.cancel_requested:
                    job.cancel()          # batch 等吞掉 Cancelled 时仍要记取消
                    return
                job.complete(result)
            except tools_mod.Cancelled:
                job.cancel()
            except BackendError as exc:
                # P2-B 的 isError+retryAfter 只覆盖同步路径（2026-11-19 审计 P2）。
                # P2.5：job 路径把同类语义（busy/auth/bad_request/stream）带进
                # error 文本与 error_meta，客户端轮询时能区分"可重试/需改配置/
                # 内部错误"，而不是只有一段字符串。
                if job.cancel_requested:
                    return
                kind = getattr(exc, "kind", "backend")
                if kind in SEMANTIC_KINDS:
                    retry = getattr(exc, "retry_after_s", None)
                    hint = ("建议 %s 秒后重试" % retry
                            if isinstance(retry, (int, float)) else "请检查配置或稍后重试")
                    job.fail("%s（%s）" % (str(exc)[:260], hint),
                             meta=exc.meta())
                else:
                    job.fail(str(exc)[:300])
            except Exception as exc:
                if job.cancel_requested:
                    return
                job.fail(str(exc)[:300])
            finally:
                stop_progress.set()
                if key is not None:
                    with self._lock:
                        self._inflight.pop(key, None)

        thread = threading.Thread(target=runner, daemon=True,
                                  name="mcp-job-" + job.id)
        thread.start()
        info = {"job_id": job.id, "status": "working",
                "poll_hint_s": self.cfg.get("job_poll_hint_s", 2),
                "estimated_s": round(float(estimate), 1) if estimate else None,
                "timeout_s": int(job_timeout),
                "message": "任务预计超过 %d 秒，已转后台任务；请用 %sjob 轮询"
                           % (self._task_threshold(),
                              self.cfg["tool_prefix"])}
        reply = {"content": [{"type": "text",
                              "text": json.dumps(info, ensure_ascii=False)}]}
        # MCP 客户端会对**每一次** tools/call 结果按 outputSchema 校验，包括
        # 「已转 job、正在运行」这个首次响应。extract 声明了 outputSchema，
        # 所以首帧也必须带 structuredContent；这里给出 job 信封（extract 的
        # outputSchema 是宽松 object），客户端随后按 job_id 轮询最终结果。
        if short == "extract":
            reply["structuredContent"] = dict(info)
        return reply

    def _job_tool(self, arguments: dict) -> dict:
        job_id = str(arguments.get("job_id", ""))
        action = arguments.get("action", "get")
        # 长音频自动任务（服务端 aud_ job）：由板端 /audio/transcriptions/jobs
        # 直接管理，不进连接器 jobs 表。
        if job_id.startswith("aud_"):
            try:
                if action == "cancel":
                    st = self.backend.cancel_audio_job(job_id)
                else:
                    st = self.backend.get_audio_job(job_id)
            except Exception as exc:        # noqa: BLE001
                return {"content": [{"type": "text",
                                     "text": "查询板端音频任务失败：%s" % exc}],
                        "isError": True}
            status = st.get("status")
            if status == "succeeded":
                result = st.get("result") or {}
                return {"content": [{"type": "text",
                                     "text": json.dumps(result,
                                                        ensure_ascii=False)}],
                        "structuredContent": result,
                        "_meta": {"job_id": job_id, "job_kind": "audio",
                                  "status": status}}
            if status in ("failed", "cancelled"):
                return {"content": [{"type": "text",
                                     "text": st.get("error") or status}],
                        "isError": True,
                        "_meta": {"job_id": job_id, "job_kind": "audio",
                                  "status": status}}
            return {"content": [{"type": "text",
                                 "text": json.dumps(st, ensure_ascii=False)}],
                    "_meta": {"job_id": job_id, "job_kind": "audio",
                              "status": status}}
        job = self.jobs.get(job_id)
        if job is None:
            return {"content": [{"type": "text",
                                 "text": "job 不存在或已过期：" + job_id}],
                    "isError": True}
        if action == "cancel":
            job.cancel()
            return {"content": [{"type": "text",
                                 "text": json.dumps(job.summary(),
                                                    ensure_ascii=False)}]}
        # 任务完成时把原始工具结果原样返回，尤其要保留 structuredContent /
        # isError：声明了 output_schema 的工具（目前是 extract）如果只在
        # content[0].text 里塞一段 JSON，客户端会判定「有 output schema 却没有
        # structuredContent」并抛 -32600。同步路径本来就直通 handler 结果，
        # 这里只修 job 轮询这条旁路。
        if job.state == "completed":
            if isinstance(job.result, dict):
                payload = dict(job.result)
                payload.setdefault("content", [{
                    "type": "text",
                    "text": json.dumps({**job.summary(), "result": job.result},
                                       ensure_ascii=False)}])
                return payload
            # M-5：非 dict 结果也要能返回；extract 声明了 outputSchema，
            # 必须带 structuredContent，否则客户端校验会报 -32600。
            text = (job.result if isinstance(job.result, str)
                    else json.dumps(job.result, ensure_ascii=False))
            reply = {"content": [{"type": "text", "text": text}]}
            if job.short == "extract":
                reply["structuredContent"] = {"result": job.result}
            return reply
        if job.state == "failed":
            reply = {"content": [{"type": "text",
                                  "text": job.error or "job failed"}],
                     "isError": True,
                     "job_id": job.id,
                     "status": job.state}
            # P2.5：失败终帧带上与同步路径同源的语义（kind/httpStatus/
            # retryAfter），客户端据 meta 决定退避或改配置，无需解析文案。
            if getattr(job, "error_meta", None):
                reply["_meta"] = dict(job.error_meta)
            if job.short == "extract":
                # extract 声明了 outputSchema：轮询结果也带宽松 object，避免
                # 客户端对失败终帧做 schema 校验时报 -32600。
                reply["structuredContent"] = {"error": job.error or "job failed",
                                               "job_id": job.id}
            return reply
        summary = {**job.summary(),
                   "result": job.result if job.state == "completed" else None,
                   "error": job.error if job.state == "failed" else None}
        reply = {"content": [{"type": "text",
                              "text": json.dumps(summary, ensure_ascii=False)}]}
        if job.state == "cancelled":
            # M-4：取消终帧要带 isError，与同步取消路径一致，避免客户端把
            # 「已取消」当正常完成。
            reply["isError"] = True
        if job.short == "extract":
            # working / cancelled 的轮询也返回宽松 object 形状
            reply["structuredContent"] = dict(summary)
        return reply

    # -- 主循环 ---------------------------------------------------------------

    def serve_forever(self) -> None:
        # O-3：fd 隔离（对齐 Python SDK stdio_server 的 _claim_fd）。
        # 协议走 dup 出的私有 fd；把 fd 0/1 重定向到空设备/stderr，此后
        # print()、子进程输出、C 库日志都无法污染 JSON-RPC 线。
        try:
            import os
            # 仅在真实 fd 0/1 上隔离；测试注入 StringIO 等非 fd 流时跳过，
            # 回退 sys.stdin/sys.stdout（行为与改动前一致）。
            if sys.stdin.fileno() != 0 or sys.stdout.fileno() != 1:
                raise OSError("stdio not bound to real fd 0/1")
            rfd = os.dup(0)
            wfd = os.dup(1)
            devnull = os.open(os.devnull, os.O_RDONLY)
            os.dup2(devnull, 0)
            os.close(devnull)
            os.dup2(2, 1)
            sys.stdin = os.fdopen(rfd, "r", encoding="utf-8", newline="")
            self._out = os.fdopen(wfd, "w", encoding="utf-8",
                                  newline="\n", buffering=1)
            sys.stdout = sys.stderr          # print() 不再进协议线
        except (OSError, ValueError, AttributeError):
            self._out = None
        reader = threading.Thread(target=self._read_loop, daemon=True,
                                  name="mcp-reader")
        reader.start()
        reader.join()
        # 进程退出：取消在飞任务（M4：断开后 NPU 不空转）
        # P2：原实现只取消 job，排队/执行中的**同步**调用（_inflight 里的
        # CancelFlag）没人置位，NPU 会把这些请求一路算完。这里一并取消；
        # Job 与 CancelFlag 都有幂等的 cancel()，重复调用无副作用。
        with self._lock:
            handles = list(self._inflight.values())
        for handle in handles:
            try:
                handle.cancel()
            except Exception:
                pass
        for job in self.jobs.all():
            job.cancel()
        self._board_refresh_stop.set()      # 唤醒并停止 /health 周期刷新线程
        self._control_pool.shutdown(wait=False, cancel_futures=True)
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _read_loop(self) -> None:
        """按行读 stdin；超长行只读前 `MAX_MESSAGE_BYTES` 字节就处理（P2.5）。

        旧实现 `for line in sys.stdin` 会把整行（可能数百 MB）先读进内存再检查
        8 MiB 上限，恶意/误配客户端可直接 OOM。这里用 `readline(limit)` 把单次
        读入量钳在 8 MiB 附近：一旦超限立即回 -32700，再分块丢弃该行剩余内容，
        不保存、不解析。
        """
        stream = sys.stdin
        limit = MAX_MESSAGE_BYTES + 2
        while True:
            try:
                line = stream.readline(limit)
            except (OSError, ValueError, AttributeError):
                break                           # 流关闭/伪 stdin：正常退出
            if not line:
                break
            if not line.endswith("\n") and len(line) >= limit:
                # 整行未读完（无换行且已读满上限）：8 MiB 限制在整行读入前生效
                try:
                    self._send({"jsonrpc": "2.0", "id": None,
                                "error": {"code": PARSE_ERROR,
                                          "message": "message too large"}})
                except Exception:
                    break
                self._drain_oversize(stream)
                continue
            try:
                self._read_line(line)
            except Exception as exc:          # P0-1：单条畸形消息不得杀死 reader 线程
                try:
                    self._send({"jsonrpc": "2.0", "id": None,
                                "error": {"code": -32603,
                                          "message": "internal error: %s"
                                                     % str(exc)[:200]}})
                except Exception:
                    pass

    @staticmethod
    def _drain_oversize(stream) -> None:
        """丢弃超长行的剩余部分（分块读，不整行入内存）。"""
        while True:
            try:
                chunk = stream.readline(MAX_MESSAGE_BYTES + 1)
            except (OSError, ValueError, AttributeError):
                return
            if not chunk or chunk.endswith("\n"):
                return

    def _read_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        if len(line.encode("utf-8", "ignore")) > MAX_MESSAGE_BYTES:
            self._send({"jsonrpc": "2.0", "id": None,
                        "error": {"code": PARSE_ERROR,
                                  "message": "message too large"}})
            return
        # P2.5：无 id 的非通知请求（典型：tools/call 漏 id）不能静默执行——
        # 旧实现会在 reader 线程同步跑完（最长 16 s）再以 id=null 回包，既阻塞
        # 后续请求又让客户端无法匹配。JSON-RPC 里无 id 即通知，不应触发有
        # 副作用的执行；统一 -32600 拒绝（扫描器/客户端立即得到可诊断错误）。
        first_msg = self._parse_json(line)
        if isinstance(first_msg, dict):
            method = first_msg.get("method")
            if isinstance(method, str) and not method.startswith("notifications/") \
                    and first_msg.get("id") is None:
                self._send({"jsonrpc": "2.0", "id": None,
                            "error": {"code": INVALID_REQUEST,
                                      "message": "request id required: "
                                                 "%s needs an id (not a notification)"
                                                 % method}})
                return
        if self._protocol_version is None:
            first = first_msg
            # 首包必须是 JSON 对象；数组/null/数字是合法 JSON 但不是对象（P0-1）
            if isinstance(first, dict):
                try:
                    self._protocol_version = detect_protocol(
                        first, self.cfg.get("protocol_versions") or None)
                    self.dispatcher = self._build_dispatcher()
                    self._log_first_connect(first)
                except Exception:
                    pass
        if self.dispatcher is None:
            self._send({"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32600,
                                  "message": "expected initialize"}})
            return
        # tools/call 交给线程：reader 必须随时可读，才能收到 cancelled。
        # status/job 走控制池，长同步 ask 占住推理池时它们仍能秒回。
        # 入池前先把 CancelFlag 预注册到 in-flight：排队期间收到
        # notifications/cancelled 也能生效（审计 P2-4）。
        route, request_id = self._tool_route(line)
        if route in ("control", "work"):
            flag = CancelFlag()
            if request_id is not None:
                with self._lock:
                    self._inflight[str(request_id)] = flag
            pool = (self._control_pool if route == "control"
                    else self._pool)
            pool.submit(self._handle_and_send, line, flag, request_id)
            return
        response = self.dispatcher.handle_message(line)
        if response is not None:
            self._send(response)

    @staticmethod
    def _parse_json(line: str):
        """解析一行 JSON；失败返回 None（错误码由 dispatcher 统一回 -32700）。"""
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return None

    def _tool_route(self, line: str) -> tuple[str | None, str | None]:
        """tools/call 分流：status/job/transcribe → control，其余推理工具 → work。

        transcribe 在板端 CPU 子进程跑、不占 NPU，放控制池避免被在飞的长
        ask 挡住（控制池 2 线程：status 恒秒回，transcribe 不被推理排队）。

        返回 (route, request_id)：request_id 用于入池前预注册 CancelFlag。
        """
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return None, None
        if not (isinstance(msg, dict) and msg.get("method") == "tools/call"
                and msg.get("id") is not None):
            return None, None
        params = msg.get("params")
        name = str(params.get("name", "")) if isinstance(params, dict) else ""
        prefix = self.cfg.get("tool_prefix", "")
        short = name[len(prefix):] if prefix and name.startswith(prefix) else name
        route = "control" if short in ("status", "job", "transcribe") else "work"
        return route, msg.get("id")

    def _handle_and_send(self, line: str, _flag: CancelFlag | None = None,
                         request_id=None) -> None:
        # _flag 由 reader 预注册；具体取消检查在 _tools_call/_run_as_job 中
        # 通过 request_id 从 self._inflight 复用，这里不直接使用。
        try:
            response = self.dispatcher.handle_message(line)
        except Exception as exc:              # 兜底：工作线程异常不能静默
            response = {"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32603, "message": str(exc)[:300]}}
        # P2（task-8）：此前只在错误响应时清理预注册的 CancelFlag；status/job
        # 的成功响应走控制池直通，导致 _inflight 永久残留（job 轮询按次数增长）。
        # 仅当条目仍是当初预注册的 flag 时清理（Job 接管后身份不同，不能误删）。
        if request_id is not None and isinstance(response, dict):
            key = str(request_id)
            with self._lock:
                if self._inflight.get(key) is _flag:
                    self._inflight.pop(key, None)
        if response is not None:
            self._send(response)

    def _log_first_connect(self, first: dict) -> None:
        """首连事实记录（M10）：协议版本、clientInfo、时间——实测回写配置的依据。

        stderr 在 WorkBuddy 拉起下不可见，落文件；路径可由
        RKLLM_MCP_CONNECT_LOG 覆盖，默认 ~/.config/rkllm/connect.log。
        """
        import os
        import time as _time
        try:
            path = os.environ.get(
                "RKLLM_MCP_CONNECT_LOG",
                os.path.join(os.path.expanduser("~"), ".config", "rkllm",
                             "connect.log"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            params = first.get("params") or {}
            entry = {
                "ts": _time.strftime("%Y-%m-%dT%H:%M:%S"),
                "method": first.get("method"),
                "detected_protocol": self._protocol_version,
                "requested_protocol": (params.get("_meta") or
                                       {}).get("protocolVersion")
                                       or params.get("protocolVersion"),
                "clientInfo": params.get("clientInfo"),
                "meta_keys": sorted((params.get("_meta") or {}).keys()),
            }
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass                                   # 记录失败不影响服务
