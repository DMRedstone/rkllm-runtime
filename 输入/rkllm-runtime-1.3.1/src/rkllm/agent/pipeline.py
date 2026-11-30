"""推理管线：conversation 回填 → worker token 流 → reasoning/tools 解析。

iter_tokens() 产出 str（内容 token）或 dict（一次性元数据：perf/reasoning_delta/
tool_calls/parse_error）。`reasoning_delta` 在**思考阶段即时产出**（P2-1：不再
等到流结束一次性回填），SSE 层据此逐帧下发 reasoning 增量；`_reasoning` 仍
累积全文，供非流式响应的 reasoning_content 与 usage 计数使用。
finish_reason() 与 usage() 在流结束后可用。
json_object/json_schema 仿真由 apply_response_format 在 prompt 侧注入，
校验重试在非流式路径由 complete_with_retry 处理（设计 §6.4(3)）。
"""

from __future__ import annotations

import json
import logging
from typing import Iterator

from .conversation import build_prompt_with_images
from .gateway import InferenceGateway
from .reasoning import ReasoningSplitter
from .tokens import count_tokens
from .tools import ToolCallParser, build_tools_prefix, detect_parser


_SAMPLING_KEYS = ("top_k", "top_p", "temperature", "repeat_penalty",
                  "presence_penalty", "frequency_penalty")

# 预算估算：`tokens.count_tokens()` —— 有词表用精确 tokenizer，否则按
# runtime 的 prefill_tokens 自校准过的 bytes/token 折算。
# 宁可少生成，也不把 prompt+max_tokens 送过 context 让 rkllm_run 返回 -1。
CONTEXT_MARGIN_TOKENS = 32
MIN_NEW_TOKENS = 8


class Pipeline:
    def __init__(self, svc: InferenceGateway, body: dict, *, chat: bool,
                 endpoint: str = "chat.completions"):
        # A-5：svc 只需满足 InferenceGateway 契约（模型名/tool 配置/system/
        # supervisor/queue/ttft_log），不再要求完整 ServiceState。
        self.svc = svc
        self.body = body
        self.chat = chat
        # 指标维度：chat.completions / completions / responses（见 metricsutil）
        self.endpoint = endpoint
        self.max_tokens = int(body.get("max_tokens") or 0) or None
        # LoRA（非 OpenAI 标准扩展）：lora 字段选 adapter，名字来自
        # model.lora_paths 的文件名 stem。未知名字显性拒绝，不静默退回基座模型。
        self.lora = (body.get("lora") or "").strip() or None
        if self.lora is not None:
            known = tuple(getattr(svc, "loras", ()) or ())
            if self.lora not in known:
                raise ValueError(
                    "unknown lora adapter: %s（可用：%s）"
                    % (self.lora, ", ".join(known) or "无；请在 model.lora_paths 配置"))
        # P1-14：reasoning_effort 真正接线——非 none 即开启思考（runtime 只有
        # enable_thinking 布尔开关）；显式 enable_thinking 存在时优先。
        _re = body.get("reasoning_effort")
        enable_thinking = bool(body.get("enable_thinking", False))
        if _re is not None:
            enable_thinking = (_re != "none")
        self._enable_thinking = enable_thinking
        self._splitter = ReasoningSplitter(enabled=enable_thinking)
        # P1-14：stop 序列真正接线（流式截断 + 命中 abort，见 _emit_text）
        self._stop = self._norm_stop(body.get("stop"))
        self._stop_hit = False
        self._stopbuf = ""
        tools = body.get("tools") or None
        # tools_mode 只影响"是否把工具注入提示词"；native 已在 app 层降级为 prompt
        if tools and getattr(svc, "tools_mode", "prompt") == "off":
            tools = None
        self._parser = ToolCallParser(
            detect_parser(svc.model_name, svc.tool_parser),
            max_calls=svc.max_tool_calls) if (chat and tools) else None
        tools_prefix = build_tools_prefix(tools) if (chat and tools) else None
        # 多模态（A5）：conversation 返回 (prompt, images)；images 为本地图片
        # 路径列表（HTTP 层已把 data URI 落成临时文件）。纯文本路径完全不变。
        if chat:
            prompt, self._images = build_prompt_with_images(
                body.get("messages") or [],
                system=body.get("_system_override") or svc.system_prompt or "",
                tools_json=tools_prefix)
        else:
            prompt = str(body.get("prompt", ""))
            self._images = []
        rf = body.get("response_format") or {}
        if isinstance(rf, dict) and rf.get("type") == "json_object":
            # 提示语可配（openai.json_hint，兼容 15 版 conffile 的
            # RKLLM_JSON_HINT）：空=用内置默认，填 "none"=不追加任何提示。
            # 此前直读 os.environ，绕开了配置表（违反「影响行为的参数必须
            # 进表」），现已改为读 svc.json_hint。
            hint = (getattr(svc, "json_hint", "") or "").strip()
            if hint.lower() == "none":
                hint = ""
            elif not hint:
                hint = ("Respond with a single valid JSON object and "
                        "nothing else.")
            if hint:
                prompt += "\n\n" + hint
        elif isinstance(rf, dict) and rf.get("type") == "json_schema":
            # emulated：schema 提示注入；校验与重试在非流式路径（openai.py）
            spec = rf.get("json_schema") or {}
            schema = spec.get("schema") if isinstance(spec, dict) else None
            prompt += ("\n\nRespond with a single JSON value that conforms to "
                       "this JSON Schema and nothing else:\n"
                       + json.dumps(schema or {}, ensure_ascii=False))
        self._prompt = prompt
        self._apply_token_budget()
        self._reasoning: list[str] = []
        self._content_before: list[str] = []
        self._tool_calls: list[dict] = []
        self._perf: dict = {}      # end 帧 perf（generate_tokens 等）

    def _apply_token_budget(self) -> None:
        """把 prompt + max_tokens 约束在 context 内（P0：修 rkllm_run -1）。

        runtime 在 prompt+max_new_tokens 超过 max_context_len 时直接返回 -1；
        此前这里原样透传客户端 max_tokens，DSH 作为主模型带长 system prompt
        时必现。规则：
        - model.max_tokens_limit > 0 时，显式请求超过该值直接 400（部署策略）；
        - 剩余预算 = context - prompt_est - margin，< MIN_NEW_TOKENS 则 400；
        - 否则把 max_tokens 裁到剩余预算（max_tokens 未给时按默认生成长度，
          再按预算裁剪）。裁剪结果经 `max_tokens_clamped` 暴露给路由。

        多模态：本函数只按**文本**估算。image token 数（每张 n_image_tokens）
        由模型决定、只有 worker 加载 .rknn 后才知道，因此配额判断放到
        `worker/engine.py::_encode_images`（拿到真实 n_tokens 后按
        `文本估算 + 图片 token + margin` 复核并给出明确错误）。
        """
        requested = self.max_tokens
        limit = int(getattr(self.svc, "max_tokens_limit", 0) or 0)
        if limit and requested and requested > limit:
            raise ValueError(
                "max_tokens=%d exceeds model.max_tokens_limit=%d; lower "
                "max_tokens or raise model.max_tokens_limit" % (requested, limit))
        self.prompt_tokens = count_tokens(self._prompt)
        # 校准用：本请求提交的 prompt 字节数（pipeline_runner 与 perf 对账）
        self.prompt_bytes = len(self._prompt.encode("utf-8"))
        self.max_tokens_clamped = False
        context = int(getattr(self.svc, "context_len", 0) or 0)
        if context <= 0:
            return
        available = context - self.prompt_tokens - CONTEXT_MARGIN_TOKENS
        if available < MIN_NEW_TOKENS:
            raise ValueError(
                "prompt too long: about %d tokens, context=%d, margin=%d; "
                "shorten the prompt (max_new_tokens would be %d)"
                % (self.prompt_tokens, context, CONTEXT_MARGIN_TOKENS,
                   max(0, available)))
        wanted = requested or int(getattr(self.svc, "default_max_tokens", 0)
                                   or available)
        if limit and wanted > limit:
            wanted = limit
            self.max_tokens_clamped = True
        if wanted > available:
            wanted = available
            self.max_tokens_clamped = True
        self.max_tokens = wanted
        if self.max_tokens_clamped:
            queue = getattr(self.svc, "queue", None)
            # 走 queue.bump 保持原子（并发请求下 += 会丢计数）
            if hasattr(queue, "bump"):
                queue.bump("max_tokens_clamped_total")
            elif isinstance(getattr(queue, "metrics", None), dict):
                m = queue.metrics
                m["max_tokens_clamped_total"] = m.get("max_tokens_clamped_total", 0) + 1

    # -- token 流 -----------------------------------------------------------

    def iter_tokens(self) -> Iterator[str | dict]:
        """经队列调用：从 supervisor 拉 token，流经 reasoning/tools 解析，
        流结束后自动 drain（tool_calls 汇总、未闭合块降级、reasoning 收尾）。"""
        import time as _time
        _t0 = _time.monotonic()
        stream = self.svc.supervisor.execute(
            self._prompt, enable_thinking=self._enable_thinking,
            max_new_tokens=self.max_tokens,
            sampling=self.sampling(),
            # 多轮对话才值得写前缀缓存（单轮存了不会命中）
            cache_hint=len(self.body.get("messages") or []) >= 2,
            request_timeout_s=self.svc.queue.request_timeout_s,
            lora=self.lora,
            # 多模态（A5）：图片路径随请求下发，worker 内用视觉编码器编码。
            # 纯文本请求为 []，与旧行为完全一致。
            images=self._images)
        _first = True
        for token in stream:
            if isinstance(token, dict):
                # 管线元数据（perf / tool_calls / parse_error）原样向上传，
                # 非流式路径由 run_blocking 收进 result；perf 另存一份，
                # 供 finish_reason()/usage() 无参调用（流式路径）。
                if token.get("perf"):
                    self._perf = token["perf"]
                yield token
                continue
            if _first:
                _first = False
                # TTFT 打点：supervisor 层返回首个 token 的耗时（N3 定位用）
                self.svc.ttft_log(_time.monotonic() - _t0)
            yield from self._consume(token)
            if self._stop_hit:
                # stop 命中即终止生成并释放 NPU（不是丢弃后续 token 继续转）
                try:
                    self.svc.supervisor.abort()
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "supervisor.abort failed on cancel: %r", exc)
                break
        yield from self.drain()

    def sampling(self) -> dict | None:
        """请求级采样参数 → runtime 的 _SamplingParam。

        顺序：进程默认（serve 的 --temperature 等 / default_sampling）
              < 请求体（OpenAI 的 temperature / top_p / top_k / *_penalty）。
        此前这些参数只进了 usage 估算、从未传给 runtime —— 能力表却标成
        native（审计发现的"静默不生效"），这里补上真正的传递。
        """
        merged: dict = dict(getattr(self.svc, "default_sampling", None) or {})
        for key in _SAMPLING_KEYS:
            value = self.body.get(key)
            if value is not None:
                merged[key] = value
        return merged or None

    @staticmethod
    def _norm_stop(stop) -> list[str]:
        if stop is None:
            return []
        if isinstance(stop, str):
            return [stop] if stop else []
        return [s for s in stop if isinstance(s, str) and s]

    def _emit_text(self, text: str, flush: bool = False) -> Iterator[str]:
        """P1-14：真实 stop 序列处理。命中则截断并置 _stop_hit；未命中保留可能
        构成 stop 前缀的尾巴，以捕获跨 chunk 的序列；flush=True 输出全部残留。"""
        if self._stop_hit:
            return
        if not self._stop:
            if text:
                yield text
            return
        self._stopbuf += text
        hit = None
        for s in self._stop:
            idx = self._stopbuf.find(s)
            if idx >= 0 and (hit is None or idx < hit[0]):
                hit = (idx, len(s))
        if hit is not None:
            emit = self._stopbuf[:hit[0]]
            self._stopbuf = ""
            self._stop_hit = True
            if emit:
                yield emit
            return
        if flush:
            emit = self._stopbuf
            self._stopbuf = ""
            if emit:
                yield emit
            return
        keep = 0
        for s in self._stop:
            for k in range(min(len(s) - 1, len(self._stopbuf)), 0, -1):
                if self._stopbuf.endswith(s[:k]):
                    keep = max(keep, k)
                    break
        if keep:
            emit, self._stopbuf = self._stopbuf[:-keep], self._stopbuf[-keep:]
        else:
            emit, self._stopbuf = self._stopbuf, ""
        if emit:
            yield emit

    def _consume(self, token: str) -> Iterator[str | dict]:
        reasoning, content = self._splitter.feed(token)
        if reasoning:
            self._reasoning.append(reasoning)
            # P2-1：思考阶段即时产出 reasoning 增量（SSE 层转 delta 帧），
            # 不再只在 trailing_frames 里一次性回填。
            yield {"reasoning_delta": reasoning}
        if content:
            yield from self._route_content(content)

    def _route_content(self, text: str) -> Iterator[str | dict]:
        if self._parser is None:
            self._content_before.append(text)
            yield from self._emit_text(text)
            return
        for kind, payload in self._parser.feed(text):
            if kind == "content":
                self._content_before.append(payload)
                yield from self._emit_text(payload)
            else:
                yield {"tool_call": payload}

    def drain(self) -> Iterator[str | dict]:
        """流收尾：finish 段、tool_calls 汇总、perf。"""
        reasoning, content = self._splitter.finish()
        if reasoning:
            self._reasoning.append(reasoning)
            # 未闭合的 think 段：同样作为增量下发，而不是终点一次性回填。
            yield {"reasoning_delta": reasoning}
        if content:
            yield from self._route_content(content)
        if self._parser is not None:
            for kind, payload in self._parser.finish():
                if kind == "content":
                    self._content_before.append(payload)
                    yield from self._emit_text(payload)
            calls = self._parser.tool_calls()
            if calls:
                self._tool_calls = calls
                yield {"tool_calls": calls}
            if self._parser.parse_failed:
                yield {"parse_error": True}
        # 输出可能被 stop 前缀判断扣住的尾巴
        yield from self._emit_text("", flush=True)

    # -- 收尾视图 ------------------------------------------------------------

    def last_perf(self) -> dict | None:
        """end 帧带回来的 perf（prefill/generate token 数），供 metrics 精确计数。

        流式路径拿不到 `result`，指标只能从管线侧取——此前 `/metrics` 的
        token 计数因此只覆盖非流式。
        """
        return self._perf or None

    def finish_reason(self, result: dict | None = None) -> str:
        if self._tool_calls:
            return "tool_calls"
        if self._stop_hit:
            return "stop"
        # length 判定口径复刻 1.3.1-15（git 950005f 的 _finish_reason）：
        # runtime 的 generate_tokens 触顶时比 max_new_tokens 少 1（真机实测
        # 8→7、40→39、6→5），自然结束远低于上限，故 >= limit-1 判 length。
        # max_tokens 未给时不判（引擎默认上限对上层不可见，15 版同口径）。
        perf = (result or {}).get("perf") or self._perf or {}
        generated = perf.get("generate_tokens")
        if self.max_tokens and generated and generated >= self.max_tokens - 1:
            return "length"
        return "stop"

    def usage(self, result: dict | None = None) -> dict:
        text = "".join(self._content_before)
        usage = {"prompt_tokens": count_tokens(self._prompt),
                 "completion_tokens": count_tokens(
                     text + "".join(self._reasoning)),
                 "total_tokens": 0}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        usage["estimated"] = True      # 无 tokenizer：估算并标注（设计 §4.3）
        perf = (result or {}).get("perf") or self._perf or None
        if perf:
            usage["prompt_tokens"] = perf.get("prefill_tokens",
                                              usage["prompt_tokens"])
            usage["completion_tokens"] = perf.get("generate_tokens",
                                                  usage["completion_tokens"])
            usage["total_tokens"] = (usage["prompt_tokens"]
                                     + usage["completion_tokens"])
            usage["estimated"] = False
        return usage

    @property
    def reasoning_text(self) -> str:
        return "".join(self._reasoning)

    @property
    def images(self) -> list[str]:
        """本请求的图片路径（多模态；纯文本为 []）。"""
        return list(self._images)

    @property
    def thinking_enabled(self) -> bool:
        """本请求是否开启思考（供流式层决定是否提前宣告 reasoning item）。"""
        return self._enable_thinking

    @staticmethod
    def _tool_call_delta(call: dict) -> dict:
        """parser 的 tool_call → OpenAI `delta.tool_calls[]` 元素。

        P0（2026-10-27 审核）：`agent/tools.py` 产出的是 OpenAI 标准的嵌套结构
        `{"index","id","type","function":{"name","arguments"}}`，此前这里按扁平
        字段 `c["name"]` / `c["arguments"]` 读取，流式 chat + tools 会在
        `trailing_frames` 抛 KeyError：客户端只收到首帧，既没有 finish_reason
        也没有 [DONE]，请求被静默截断。这里按嵌套结构读取，同时保留对早期扁平
        结构的兼容（迁移期防御，避免再次 500）。
        """
        fn = call.get("function")
        if not isinstance(fn, dict):
            fn = {}
        return {
            "index": int(call.get("index", 0) or 0),
            "id": call.get("id") or "",
            "type": call.get("type") or "function",
            "function": {
                "name": fn.get("name") or call.get("name") or "",
                "arguments": (fn.get("arguments")
                              if fn.get("arguments") is not None
                              else call.get("arguments") or ""),
            },
        }

    def trailing_frames(self, session) -> list[str]:
        """流式收尾附加帧：tool_calls 增量帧。

        P2-1：reasoning 已改为思考阶段逐帧下发（`reasoning_delta`），不再在
        终点用 trailing_frames 一次性回填——否则客户端会在正文之后才拿到
        思考内容，顺序错误且长思考期间没有任何增量。
        """
        frames = []
        if self._tool_calls:
            frames.append(session.delta_frame(
                tool_calls=[self._tool_call_delta(c) for c in self._tool_calls]))
        return frames
