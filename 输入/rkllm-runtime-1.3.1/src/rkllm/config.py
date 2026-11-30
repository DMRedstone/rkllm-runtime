"""92 键 TOML 配置表（MCP 接入设计 §7 / 总体设计 §7.1，需求 N11/F13）。

多模态共享契约（待办事项 §3.6）：视觉 2 键（model.vision_encoder_path /
model.vision_device）与语音 6 键（asr.*）使键数由 84 → 92；配置层只负责
类型/范围/枚举校验，视觉编码器探测与 sherpa_onnx 依赖失败等运行时检查在
worker/vision.py、server/asr.py 里做（本模块保持纯 stdlib、无文件系统副作用）。

设计要点：
- 所有影响行为的参数必须进表；代码中不得出现魔法数（协议常量与安全下限除外）。
- 优先级：内置默认 < 配置文件（TOML）< `.d` 目录 < 环境变量（RKLLM_*）< 命令行。
  其中 `.d` 与 env 的非空值都会覆盖 TOML；但**空值语义分层**（2026-11-20 审核
  P1-C1）：`.d` 里的空串对 str/list 视为"未配置"（不覆盖、不清空 TOML），env 里
  的空串仍是"显式清空"（旧 conffile `RKLLM_SERVER_API_KEY=` 依赖它）。打包的
  `default/rkllm-server.d/10-model.conf` 因此不再存在任何生效赋值，只留注释示例。
  优先级链描述的是**部署**里 `rkllm serve` 的实际生效值：显式 `RKLLM_TOML`
  只是替换 TOML 这一层，`.d` 仍是它之上的部署覆盖层（serve 传
  `use_dropins=True`）。程序化 `load_config(file=...)` 默认不读系统 `.d`——
  测试 / 客户端要的是隔离输入（2026-11-20 审核的既有契约）；需要系统层时显式
  `use_dropins=True`，要完全离线装配（如 selftest）则 `system=False`。
- 直接读 `os.environ` 的运行时开关（RKLLM_TOML / RKLLM_TOKENIZER_JSON /
  RKLLM_RUNTIME_VERSION / RKLLM_DEBUG）不进 92 键表、也不参与上面的优先级链，
  统一登记在 `RUNTIME_ENV_VARS`，并由 `rkllm config docs` 一并列出，避免出现
  "某个模块偷偷读环境变量"的隐性配置。
- 启动校验：类型、范围、互斥项；错误一次性列出并拒绝启动（不再静默回退）。
  serve 路径（require_model_path=True）额外做 P1-S1 安全 fail-closed 校验：
  api_key_file 不可用拒绝启动；非回环地址 + 无 key 拒绝启动。
- 纯 stdlib（tomllib 为 3.13 内置）：客户端连接器零第三方依赖的前提。
- 键计数由 release_check.py（EXPECTED_KEYS）与 tests/test_mm_core.py 守住：
  server 13 + model 15 + asr 6 + engine 10 + queue 5 + openai 9 + cache 5
  + mcp 22 + logging 5 + metrics 2 = 92。
  （mcp 原 24 键；A 方案移除 task_threshold_s / max_input_chars 两个孤儿键
  → 84；多模态设计 §3.6 新增视觉 2 + 语音 6 键 → 92）

环境变量映射规则：RKLLM_<SECTION>_<NAME>（大写，如 RKLLM_SERVER_PORT）。
旧 conffile（/etc/default/rkllm-server）经 LEGACY_ENV_MAP 迁移。
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Key", "SCHEMA", "Config", "ConfigError", "load_config",
           "config_docs", "config_init", "config_show",
           "RUNTIME_ENV_VARS"]

log = logging.getLogger("rkllm.config")

# ---------------------------------------------------------------------------
# schema 定义
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Key:
    """单个配置键的契约：类型、默认值、约束、说明。"""

    section: str
    name: str
    type: type                  # str / int / float / bool / list
    default: Any
    min_v: Any = None           # 数值下限（含）；list 时为长度下限
    max_v: Any = None           # 数值上限（含）；list 时为长度上限
    choices: tuple = ()         # 枚举取值
    desc: str = ""
    implemented: bool = True    # False = schema 存在但运行时尚未接线（G5 诚实）
    unwired_reason: str = ""     # implemented=False 时必填：为何不接线

    @property
    def full(self) -> str:
        return f"{self.section}.{self.name}"

    @property
    def env(self) -> str:
        return f"RKLLM_{self.section}_{self.name}".upper()


def _k(section: str, name: str, type_: type, default: Any, *,
       min_v: Any = None, max_v: Any = None, choices: tuple = (),
       desc: str = "", implemented: bool = True,
       unwired_reason: str = "") -> Key:
    return Key(section, name, type_, default,
               min_v=min_v, max_v=max_v, choices=choices, desc=desc,
               implemented=implemented, unwired_reason=unwired_reason)


# 92 键全量 schema。分组顺序与《MCP 接入与配置设计》§7.2 一致（asr 为
# 多模态设计 §3.6 新增分组，紧随 model 之后）。
SCHEMA: tuple[Key, ...] = (
    # -- server（13）--------------------------------------------------------
    _k("server", "bind_host", str, "127.0.0.1", desc="监听地址；默认只本机，对外需显式改"),
    _k("server", "port", int, 8080, min_v=1, max_v=65535, desc="监听端口"),
    _k("server", "api_key", str, "", desc="Bearer 鉴权；空=不鉴权"),
    _k("server", "api_key_file", str, "", desc="key 文件（0600），优先于 api_key"),
    _k("server", "cors_origins", list, (), desc="CORS 白名单；空=不发 CORS 头"),
    _k("server", "max_body_bytes", int, 8388608, min_v=1024, max_v=67108864,
       desc="请求体上限（默认 8 MiB）"),
    _k("server", "read_timeout_s", int, 30, min_v=1, max_v=600,
       desc="HTTP keep-alive 空闲超时（uvicorn timeout_keep_alive）；"
            "不限制慢速请求体，请求体上限由 max_body_bytes 兜"),
    _k("server", "request_queue_size", int, 128, min_v=1, max_v=1024,
       desc="内核 accept 队列"),
    _k("server", "max_connections", int, 256, min_v=1, max_v=4096, desc="并发连接上限"),
    _k("server", "shutdown_grace_s", int, 30, min_v=0, max_v=300,
       desc="SIGTERM 后在飞请求排空时间"),
    _k("server", "tls_cert", str, "", desc="TLS 证书；与 tls_key 成对给出才启用"),
    _k("server", "tls_key", str, "", desc="TLS 私钥"),
    _k("server", "access_log", bool, True, desc="访问日志开关"),
    # -- model（15）---------------------------------------------------------
    _k("model", "path", str, "", desc=".rkllm 模型路径；serve 必填"),
    _k("model", "search_dirs", list, (), desc="裸模型名的搜索目录"),
    _k("model", "freq_helper", str, "auto",
       desc="锁频脚本路径；auto=用内建 sysfs 方案，给了路径则交给脚本"),
    _k("model", "class", str, "auto", choices=("auto", "4b", "7b", "14b", "27b"),
       desc="模型档位（参数量 4b/7b/14b/27b）；auto 按文件名与大小推导"),
    _k("model", "lora_paths", list, (),
       desc="LoRA adapter 文件列表（逗号分隔）；名字取文件 stem，"
            "请求里用 lora 字段选中；runtime 无 rkllm_load_lora 时按不支持拒绝"),
    _k("model", "context", int, 4096, min_v=512, max_v=32768,
       desc="上下文长度；与内存预算联动校验"),
    _k("model", "min_context", int, 1024, min_v=256, max_v=8192,
       desc="内存不足时最低降到此值，再低则拒绝启动"),
    _k("model", "max_tokens", int, 0, min_v=0, max_v=1_000_000,
       desc="默认生成长度；0=按档位（4b 512 / 7b 384；更大需手动配置）"),
    _k("model", "max_tokens_limit", int, 0, min_v=0, max_v=1_000_000,
       desc="请求 max_tokens 上限；0=按档位（4b 2048 / 7b 1536），"
            "更大档位不额外限制（仅受 context 预算约束）"),
    _k("model", "threads", int, 4, min_v=1, max_v=8, desc="CPU 线程数"),
    _k("model", "platform", str, "auto",
       choices=("auto", "rk3588", "rk3576", "rk3562", "rv1126b"), desc="SoC 平台"),
    _k("model", "freq_lock", bool, True,
       desc="NPU/CPU 锁频（需 root；非 root 或 sysfs 不支持时告警跳过）"),
    _k("model", "keep_history", bool, False, desc="服务端保历史；默认无状态"),
    # 多模态（待办事项 §3.2.3/A6 / §3.6）：.rkllm 必须与同平台同批次的 .rknn
    # 视觉编码器成对使用；路径为空即"视觉关闭"，请求里的 image_url 会被明确
    # 拒绝（caps 标 unsupported），而不是让 worker 拿到空编码器后崩溃。
    _k("model", "vision_encoder_path", str, "",
       desc="视觉编码器 .rknn 路径；空=禁用图像输入（image_url 按不支持拒绝）"),
    _k("model", "vision_device", str, "auto", choices=("auto", "1", "2", "3"),
       desc="视觉编码器 NPU core mask；auto=运行时探测，1/2/3=绑定单核"),
    # -- asr（6）-----------------------------------------------------------
    # 语音转写（待办事项 §3.3）：sherpa-onnx + SenseVoice 独立子进程跑 CPU，
    # 与 NPU 上的 LLM 真并行。enabled=true 是默认档；依赖缺失时由启动侧
    # fail-closed（不是静默降级），显式 false 才允许 audio 端点 501。
    _k("asr", "enabled", bool, True,
       desc="语音转写总开关；false=audio 端点 501、caps 标 unsupported"),
    _k("asr", "model_dir", str, "/var/lib/rkllm/asr",
       desc="ASR 模型目录（model.int8.onnx + tokens.txt + silero_vad.onnx）"),
    _k("asr", "language", str, "auto",
       choices=("auto", "zh", "en", "ja", "ko", "yue"),
       desc="语言提示；auto=自动识别（SenseVoice 支持集）"),
    _k("asr", "num_threads", int, 4, min_v=1, max_v=8,
       desc="ASR CPU 线程数（不占 NPU，可与 LLM 并行）"),
    _k("asr", "max_seconds", int, 60, min_v=1, max_v=600,
       desc="单次音频时长上限（秒）；超长请求明确 400"),
    _k("asr", "vad", bool, True, desc="是否用 silero VAD 预切分长音频"),
    # -- engine（10）--------------------------------------------------------
    _k("engine", "mode", str, "subprocess", choices=("subprocess", "in_process"),
       desc="推理进程隔离；subprocess 崩溃不拖垮 HTTP"),
    _k("engine", "load_timeout_s", int, 300, min_v=30, max_v=900, desc="模型冷加载超时"),
    _k("engine", "restart_backoff_s", int, 5, min_v=1, max_v=120,
       desc="worker 重启退避起点（指数）"),
    _k("engine", "restart_backoff_max_s", int, 120, min_v=5, max_v=600,
       desc="重启退避上限"),
    _k("engine", "restart_max_per_hour", int, 3, min_v=0, max_v=60,
       desc="每小时自愈次数上限，超过停止自愈并告警"),
    _k("engine", "memory_check", bool, True, desc="启动前内存预算校验"),
    _k("engine", "memory_reserve_mb", int, 1024, min_v=256, max_v=8192,
       desc="给系统与 NPU 驱动的内存预留"),
    _k("engine", "health_interval_s", int, 10, min_v=1, max_v=60,
       desc="supervisor 巡检间隔"),
    _k("engine", "heartbeat_interval_s", int, 5, min_v=1, max_v=60,
       desc="worker 推理期间心跳帧间隔"),
    _k("engine", "heartbeat_timeout_s", int, 20, min_v=5, max_v=300,
       desc="推理中无心跳多久判定 NPU 卡死并杀 worker"),
    # -- queue（5）----------------------------------------------------------
    _k("queue", "max_wait", int, 32, min_v=0, max_v=256, desc="允许等待的请求数；0=不排队"),
    _k("queue", "wait_timeout_s", int, 600, min_v=1, max_v=3600, desc="排队超时"),
    _k("queue", "request_timeout_s", int, 900, min_v=1, max_v=7200,
       desc="单请求总时长上限"),
    _k("queue", "busy_retry_after_s", int, 5, min_v=0, max_v=120,
       desc="忙时 Retry-After 秒数"),
    # implemented=False：键保留（旧的排队配置在这里有落点），但运行时恒夹紧
    # 为 1——单 NPU 单引擎串行，>1 只会有害无益。值与行为无关，故诚实标注
    # 「未接线」，config show/docs 会带 [未接线] 标记。
    _k("queue", "max_concurrent", int, 1, min_v=1, max_v=1,
       desc="并发上限；单 NPU 恒为 1（配置值不生效）", implemented=False,
       unwired_reason="单 NPU 单引擎恒夹紧为 1，配置值不生效；保留旧配置落点"),
    # -- openai（9）---------------------------------------------------------
    _k("openai", "param_policy", str, "warn", choices=("warn", "reject"),
       desc="不支持参数的处理策略（语义关键项恒为 reject）"),
    _k("openai", "tools_mode", str, "prompt", choices=("prompt", "native"),
       desc="prompt=提示词注入+解析；native=rkllm_set_function_tools（污染句柄，不用）"),
    _k("openai", "tool_parser", str, "auto",
       choices=("auto", "qwen", "llama3", "deepseek", "hermes"), desc="工具调用解析模板"),
    _k("openai", "json_schema_retries", int, 2, min_v=0, max_v=5,
       desc="json_schema 校验失败重试次数"),
    _k("openai", "reasoning_field", str, "reasoning_content",
       choices=("reasoning_content", "reasoning", "none"), desc="思考内容字段名"),
    _k("openai", "stream_heartbeat_s", int, 15, min_v=5, max_v=60,
       desc="SSE 心跳间隔"),
    _k("openai", "max_tool_calls", int, 8, min_v=1, max_v=32,
       desc="单条消息允许的最大 tool_call 数"),
    _k("openai", "include_usage_default", bool, False, desc="默认是否在流末尾发 usage 帧"),
    # 1.3.1-15 的 conffile 变量 RKLLM_JSON_HINT：json_object 追加的提示语。
    # 此前 pipeline 直读 os.environ，绕过本表（违反「影响行为的参数必须进表」），
    # 现已进表；旧变量名经 LEGACY_ENV_MAP 继续生效。
    _k("openai", "json_hint", str, "",
       desc="response_format=json_object 时追加的提示语；空=内置默认，"
            "填 none=不追加"),
    # -- cache（5）----------------------------------------------------------
    # 单槽前缀缓存（ADR-07）：上一轮 prompt 是新 prompt 的前缀时复用其 KV，
    # 避免多轮对话反复全量 prefill。worker/promptcache.py 实现，加载失败自动
    # 清槽重试一次不带缓存的推理（R5 的兜底）。
    _k("cache", "enabled", bool, False,
       desc="prompt 前缀缓存开关；默认关闭——当前 runtime 版本加载缓存文件"
            "返回 rkllm_run -1（内部码 10000），待上游修复后再开"),
    _k("cache", "dir", str, "/dev/shm/rkllm/prefix",
       desc="缓存目录；默认 tmpfs（内存），不可写时自动回退 /tmp/rkllm/prefix"),
    _k("cache", "max_mb", int, 512, min_v=0, max_v=8192,
       desc="缓存目录容量上限；按档位（4b 512 / 7b 1024）；超出按最旧淘汰；0=不限"),
    _k("cache", "ttl_s", int, 604800, min_v=0, max_v=2592000,
       desc="缓存文件 TTL；0=不过期"),
    # 是否接管单槽的判据：低于阈值视为「另一个会话」，不加载也不覆盖缓存
    # （worker/promptcache.py）。此前是模块级常量，不可配。
    _k("cache", "similarity", float, 0.5, min_v=0.0, max_v=1.0,
       desc="前缀相似度阈值；低于该值判定为无关会话（llama.cpp 默认 0.5）"),
    # -- mcp（22）-----------------------------------------------------------
    _k("mcp", "enabled", bool, True, desc="MCP 连接器总开关"),
    _k("mcp", "transport", str, "stdio", choices=("stdio", "http"), desc="传输方式"),
    _k("mcp", "http_path", str, "/mcp", desc="HTTP 模式端点路径"),
    _k("mcp", "backend", str, "auto", choices=("auto", "local", "http"),
       desc="板端=local（进程内），客户端=http"),
    _k("mcp", "target_endpoint", str, "http://127.0.0.1:8080/v1", desc="http 后端地址"),
    _k("mcp", "target_api_key", str, "", desc="板端 key；客户端配置文件 0600"),
    _k("mcp", "target_timeout_s", int, 120, min_v=5, max_v=3600, desc="单次 HTTP 读超时"),
    _k("mcp", "protocol_versions", list,
       ("2026-07-28", "2025-11-25", "2025-06-18", "2024-11-05"),
       desc="协议兼容矩阵，首个为主版本"),
    _k("mcp", "tools", list, (), desc="启用的工具列表；空=全部 6 个"),
    _k("mcp", "tool_prefix", str, "local_llm_", desc="工具名前缀"),
    _k("mcp", "task_mode", str, "auto", choices=("auto", "always", "never"),
       desc="长任务策略；第一期 job 工具恒可用"),
    _k("mcp", "job_ttl_s", int, 600, min_v=60, max_v=3600, desc="job 结果保留时长"),
    _k("mcp", "job_max", int, 8, min_v=1, max_v=64, desc="并存 job 上限"),
    _k("mcp", "job_poll_hint_s", int, 2, min_v=1, max_v=30, desc="建议客户端轮询间隔"),
    _k("mcp", "progress_interval_s", int, 5, min_v=0, max_v=30,
       desc="notifications/progress 间隔；0=不发"),
    _k("mcp", "max_result_chars", int, 20000, min_v=1000, max_v=200000,
       desc="工具结果字符上限；超出截断并标注"),
    _k("mcp", "default_max_tokens", int, 512, min_v=1, max_v=8192,
       desc="工具未指定时的生成上限"),
    _k("mcp", "default_temperature", float, 0.3, min_v=0.0, max_v=2.0,
       desc="辅助任务偏确定"),
    _k("mcp", "batch_max_segments", int, 20, min_v=1, max_v=100,
       desc="batch 工具的分段上限"),
    _k("mcp", "max_concurrent", int, 1, min_v=1, max_v=1,
       desc="单 NPU 固定 1（与 queue.max_concurrent 同源）"),
    _k("mcp", "extract_retries", int, 2, min_v=0, max_v=5,
       desc="结构化抽取校验失败重试次数"),
    _k("mcp", "allow_remote_origin", list, (), desc="HTTP 模式 Origin 白名单"),
    # -- logging（5）--------------------------------------------------------
    _k("logging", "level", str, "info",
       choices=("debug", "info", "warning", "error"), desc="日志级别"),
    _k("logging", "format", str, "text", choices=("text", "json"),
       desc="json 便于采集"),
    _k("logging", "file", str, "", desc="日志文件；空=只 stderr/journal"),
    _k("logging", "max_bytes", int, 10485760, min_v=1048576, max_v=1073741824,
       desc="文件轮转阈值"),
    _k("logging", "backup_count", int, 5, min_v=0, max_v=100, desc="保留旧日志数"),
    # -- metrics（2）--------------------------------------------------------
    _k("metrics", "enabled", bool, True, desc="/metrics 开关"),
    _k("metrics", "path", str, "/metrics", desc="metrics 路径"),
)

assert len(SCHEMA) == len(set(k.full for k in SCHEMA)), "配置键名重复（N11）"

# 板端默认 TOML 落点。此前键表只有 RKLLM_TOML 环境变量一个入口，deb 也不
# 提供模板，运维根本看不见这张表；现在 load_config 会自动读它（不存在则静默
# 跳过，默认行为零变化），模板由 `rkllm config init --board` 生成。
DEFAULT_TOML_PATH = "/etc/rkllm/rkllm.toml"
DEFAULT_DROPIN_DIR = "/etc/default/rkllm-server.d"

# 直接读 os.environ 的运行时开关：它们**不是** 92 键配置的一部分（不参与优先级
# 链，`config show` 的 values 里也没有），但确实影响行为，所以必须显式登记，
# 不能散落在各模块的 `os.environ.get()` 里。登记项的实现读取点由
# tests/test_p2_config.py 逐条交叉核对，`config docs` 会打印这张表。
RUNTIME_ENV_VARS: dict[str, str] = {
    "RKLLM_TOML": "serve：显式 TOML 路径（替换默认 /etc/rkllm/rkllm.toml；"
                  "`.d` 部署层照常生效）",
    "RKLLM_TOKENIZER_JSON": "精确 token 计数用的 tokenizer.json 路径"
                            "（需可选依赖 tokenizers；否则用自校准估算）",
    "RKLLM_RUNTIME_VERSION": "构建/发布流水线注入的版本号"
                             "（默认取 src/rkllm/__init__.py 的 DEFAULT_VERSION）",
    "RKLLM_DEBUG": "非空时 CLI 失败打印堆栈（排障用，不改变配置）",
}

_BY_SECTION: dict[str, list[Key]] = {}
for _key in SCHEMA:
    _BY_SECTION.setdefault(_key.section, []).append(_key)


# ---------------------------------------------------------------------------
# 旧 conffile 迁移（MCP 设计 §7.4）
# ---------------------------------------------------------------------------

LEGACY_ENV_MAP: dict[str, str] = {
    "RKLLM_MODEL": "model.path",
    "RKLLM_MODEL_DIR": "model.search_dirs",
    "RKLLM_BIND": "server.bind_host",
    "RKLLM_PORT": "server.port",
    "RKLLM_API_KEY": "server.api_key",
    "RKLLM_MAX_QUEUE": "queue.max_wait",
    "RKLLM_QUEUE_TIMEOUT": "queue.wait_timeout_s",
    "RKLLM_READ_TIMEOUT": "server.read_timeout_s",
    "RKLLM_MAX_BODY": "server.max_body_bytes",
    "RKLLM_THREADS": "model.threads",
    "RKLLM_PLATFORM": "model.platform",
    "RKLLM_NO_HISTORY": "model.keep_history",
    "RKLLM_FREQ_HELPER": "model.freq_helper",
    "RKLLM_NO_FREQ_LOCK": "model.freq_lock",
    "RKLLM_UNSUPPORTED_POLICY": "openai.param_policy",
    "RKLLM_LOG_LEVEL": "logging.level",
    # 1.3.1-15 的 conffile 用的是单数 RKLLM_CORS_ORIGIN：新栈的对应键是
    # server.cors_origins（列表），加载时按逗号切分，旧设置继续生效。
    "RKLLM_CORS_ORIGIN": "server.cors_origins",
    # 1.3.1-15 的 json_object 提示语变量：新键 openai.json_hint（进表后仍认旧名）
    "RKLLM_JSON_HINT": "openai.json_hint",
    # 2026-10-27 审核 P1-3：下面 6 个旧名此前只在 conffile 里"有文档、无读取点"。
    # serve 的 argparse 参数全部 defer=None（cli.py `_add_engine_args(defer=True)`），
    # 不会走 _env_default，因此必须在这里映射，否则运维按 conffile 改
    # context / 生成长度 / 安静模式 / 内存预算全部静默无效。目标键以 schema 为准
    # （model.max_tokens、logging.level、engine.memory_check 等）。
    "RKLLM_CONTEXT": "model.context",
    "RKLLM_MAX_NEW_TOKENS": "model.max_tokens",
    "RKLLM_QUIET": "logging.level",
    "RKLLM_MEMORY_CHECK": "engine.memory_check",
    "RKLLM_MEMORY_RESERVE_MB": "engine.memory_reserve_mb",
    "RKLLM_MIN_CONTEXT": "model.min_context",
}


# 反义开关：旧变量为真表示"关闭"，映射到新键时必须取反，否则语义完全相反。
_NEGATED_LEGACY: frozenset[str] = frozenset({
    "RKLLM_NO_HISTORY", "RKLLM_NO_FREQ_LOCK",
})

_TRUE_WORDS = ("1", "true", "yes", "on")


def _quiet_to_level(raw: str) -> str:
    """`RKLLM_QUIET=1`（1.3.1-15 的开关）→ `logging.level` 枚举值。

    旧变量是布尔开关，新键是 debug/info/warning/error 四选一：直接把 "1"
    复制过去会被 _coerce 判成非法枚举并回退默认值（=仍然无效）。语义对齐
    `_legacy_cli_overrides` 的 --quiet：开=warning，关=info。
    """
    return "warning" if raw.strip().lower() in _TRUE_WORDS else "info"


# 值转换表：旧变量 → 新键时连取值也要转换的项（普通项直接复制字符串）。
_LEGACY_VALUE_TRANSFORM = {
    "RKLLM_QUIET": _quiet_to_level,
    # 旧 conffile 的模型搜索目录用 `:` 分隔；list 值现在原生同时接受 `:` 与
    # `,`（见 `_split_list_value`），这里保留显式转换只为兼容历史调用路径。
    "RKLLM_MODEL_DIR": lambda raw: raw.replace(":", ","),
}


# ---------------------------------------------------------------------------
# 加载与校验
# ---------------------------------------------------------------------------


class ConfigError(Exception):
    """启动校验失败；errors 为全部问题的可读列表（一次性列出）。"""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("配置校验失败：\n  - " + "\n  - ".join(errors))


@dataclass
class Config:
    """按 section 命名空间的生效配置（config.server.port 风格访问）。"""

    values: dict[str, Any] = field(default_factory=dict)   # "server.port" -> value
    sources: dict[str, str] = field(default_factory=dict)  # "server.port" -> 来源

    def __getattr__(self, section: str) -> Any:
        if section.startswith("_") or section not in _BY_SECTION:
            raise AttributeError(section)
        ns = _SectionView(self, section)
        object.__setattr__(self, section, ns)   # 缓存，避免重复构造
        return ns

    def source_of(self, full_key: str) -> str:
        return self.sources.get(full_key, "default")


class _SectionView:
    """section 视图：前缀与 values 引用预先算好，热路径只做一次 dict 查找。

    审查项（效率）：原实现每次属性访问都做 f-string 拼接 + 两次
    `object.__getattribute__` + `in` 判断 + 再取值（两次 dict 查找）。
    `Config.values` 只会被原地修改（`cli.py` 的 `cfg.values[...] = ...`），
    dict 对象本身不替换，因此缓存引用是安全的。
    """

    __slots__ = ("_cfg", "_section", "_prefix", "_values")

    def __init__(self, cfg: Config, section: str):
        object.__setattr__(self, "_cfg", cfg)
        object.__setattr__(self, "_section", section)
        object.__setattr__(self, "_prefix", section + ".")
        object.__setattr__(self, "_values", cfg.values)

    def __getattr__(self, name: str) -> Any:
        key = self._prefix + name
        try:
            return self._values[key]
        except KeyError:
            raise AttributeError(key) from None


def _split_list_value(raw: str) -> tuple[str, ...]:
    """切分 list 类型的 TOML/env 值：逗号为主，POSIX 路径列表额外接受冒号。

    旧 conffile 用 `:` 分隔模型搜索目录（`RKLLM_MODEL_DIR=/a:/b`，example 与
    `cli_engine._search_dirs` 都是这个约定），而 list 键过去只按逗号切分，
    于是 `RKLLM_MODEL_SEARCH_DIRS=/a:/b` 会变成单个非法元素。这里同时接受两
    种分隔符，但只把"每一段都以 `/` 开头"的冒号串当作分隔：URL
    （http://host:8080）与 Windows 盘符路径（C:\\models）不会被误切。
    """
    out: list[str] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        parts = [part.strip() for part in token.split(":")]
        if len(parts) > 1 and all(part.startswith("/") for part in parts):
            out.extend(parts)
        else:
            out.append(token)
    return tuple(out)


def _overrides(key: Key, raw: Any, *, empty_clears: bool = True) -> bool:
    """该来源（`.d` / env）的值是否参与覆盖。

    空串对 **str/list** 键：env 来源是"显式清空上游层"（如
    `RKLLM_SERVER_API_KEY=` 关掉 TOML 里的 key）；**`.d` 来源不是**——drop-in
    是部署级补充，空值应等同"未配置"（systemd EnvironmentFile 约定），否则打包的
    `10-model.conf` 里 `RKLLM_LOGGING_FILE=` 会把运维在 TOML 里写的值清空
    （2026-11-20 审核 P1-C1）。数值/布尔键空值一律"未设置"。
    """
    if raw is None:
        return False
    if raw != "":
        return True
    return empty_clears and key.type in (str, list)


def _coerce(key: Key, raw: Any, origin: str, errors: list[str]) -> Any:
    """把原始值收敛为 schema 类型；问题记入 errors 而不中断（一次性列出）。"""
    try:
        if key.type is bool:
            if isinstance(raw, bool):
                return raw
            if isinstance(raw, str):
                low = raw.strip().lower()
                if low in ("1", "true", "yes", "on"):
                    return True
                if low in ("0", "false", "no", "off"):
                    return False
            raise ValueError("需为布尔（true/false）")
        if key.type is int:
            if isinstance(raw, bool):
                raise ValueError("需为整数")
            # 2026-11-20 审计：TOML `inf` 是合法字面量，int(inf) 抛 OverflowError
            # （非 ValueError）会逃成启动 traceback；浮点带小数静默截断属有损转换。
            if isinstance(raw, float) and (raw != raw or raw in (
                    float("inf"), float("-inf"))):
                raise ValueError("需为有限整数")
            if isinstance(raw, float) and raw != int(raw):
                raise ValueError("需为整数（不接受小数）")
            val = int(raw)
            if key.min_v is not None and val < key.min_v:
                raise ValueError(f"需 ≥ {key.min_v}")
            if key.max_v is not None and val > key.max_v:
                raise ValueError(f"需 ≤ {key.max_v}")
            return val
        if key.type is float:
            if isinstance(raw, bool):
                raise ValueError("需为数值")
            val = float(raw)
            # P1-5：NaN/Inf 会绕过 min/max（nan<x 恒为 False），显式拒绝
            if val != val or val in (float("inf"), float("-inf")):
                raise ValueError("需为有限数值（不接受 NaN/Inf）")
            if key.min_v is not None and val < key.min_v:
                raise ValueError(f"需 ≥ {key.min_v}")
            if key.max_v is not None and val > key.max_v:
                raise ValueError(f"需 ≤ {key.max_v}")
            return val
        if key.type is list:
            if isinstance(raw, str):
                items = _split_list_value(raw)
            elif isinstance(raw, (list, tuple)):
                # 元素统一字符串化并丢空项：`cors_origins = [1, 2]` 原样进 tuple
                # 会让下游 join/比较抛 TypeError（2026-11-20 审计）
                items = tuple(str(v).strip() for v in raw if str(v).strip())
            else:
                raise ValueError("需为列表")
            if key.min_v is not None and len(items) < key.min_v:
                raise ValueError(f"长度需 ≥ {key.min_v}")
            if key.max_v is not None and len(items) > key.max_v:
                raise ValueError(f"长度需 ≤ {key.max_v}")
            return items
        # str
        if not isinstance(raw, str):
            val = str(raw)
        else:
            val = raw
        if key.choices and val not in key.choices:
            raise ValueError(f"取值需为 {'/'.join(key.choices)}")
        return val
    except (ValueError, TypeError) as exc:
        errors.append(f"{key.full}（{origin}）：{exc}")
        return None


def _load_dropins(directory: str) -> dict[str, str]:
    """读取 `/etc/default/rkllm-server.d/*.conf`（KEY=value，与 conffile 同格式）。

    按文件名排序，后文件覆盖先文件；目录不存在返回空 dict（旧部署零变化）。
    与 env 层的唯一差别：**空值视为"未配置"**（不覆盖也不清空 TOML），见
    `_overrides()`——drop-in 是部署级"补充覆盖"，不是清空手段（P1-C1）。
    """
    out: dict[str, str] = {}
    try:
        names = sorted(n for n in os.listdir(directory) if n.endswith(".conf"))
    except OSError:
        return out
    for name in names:
        try:
            with open(os.path.join(directory, name), encoding="utf-8") as fh:
                for line in fh:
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
                        out[key] = val
        except OSError:
            continue
    return out


def _normalize_legacy(values: dict[str, str]) -> dict[str, str]:
    """把旧 conffile 的 `RKLLM_*` 名映射到新键（新键名优先，旧名兜底）。"""
    env = dict(values)
    for legacy, target in LEGACY_ENV_MAP.items():
        section, name = target.split(".", 1)
        new_env = f"RKLLM_{section}_{name}".upper()
        if legacy in env and new_env not in env and env[legacy].strip():
            raw = env[legacy]
            if legacy in _NEGATED_LEGACY:
                env[new_env] = ("false" if raw.strip().lower() in _TRUE_WORDS
                                else "true")
            elif legacy in _LEGACY_VALUE_TRANSFORM:
                env[new_env] = _LEGACY_VALUE_TRANSFORM[legacy](raw)
            else:
                env[new_env] = raw
    return env


def load_config(*, file: str | None = None, cli: dict[str, Any] | None = None,
                env: dict[str, str] | None = None,
                require_model_path: bool = False,
                system: bool = True,
                use_dropins: bool | None = None) -> Config:
    """按 优先级 default < file(TOML) < .d < env < cli 装配配置并整体校验。

    `.d` 与 env 的非空值覆盖 TOML；`.d` 的空串视为"未配置"（P1-C1），env 的空串
    对 str/list 仍是显式清空（旧 conffile 兼容）。详见 `_overrides()`。

    require_model_path：serve 子命令置 True；同时启用 P1-S1 安全 fail-closed
    校验（api_key_file 必须可用；非回环地址必须有 key）。config 命令与客户端
    连接器置 False（model.path 仅板端推理需要，也允许先排障再修 safe 配置）。

    system=False：不读系统部署层（`DEFAULT_TOML_PATH` 与 `.d`），只装配显式
    file/env/cli——selftest 用，避免板端 `/etc/rkllm/rkllm.toml` 或损坏的
    `.d` 让安装自检失败。

    use_dropins：是否读 `.d` 目录。None（默认）= 仅在未显式 file= 时读；这是
    测试/客户端"显式 file= 即隔离输入"的既有契约。`rkllm serve` 显式传 True：
    部署优先级文档写明 `.d` 覆盖 TOML，因此即使 `RKLLM_TOML` 换掉了 TOML 文件，
    部署级 `.d` 仍然生效。
    """
    env = dict(os.environ if env is None else env)
    errors: list[str] = []
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}

    env = _normalize_legacy(env)
    # `.d` 是 TOML 之上的部署层（文档优先级：TOML < .d），所以 serve 即使显式
    # 指定 RKLLM_TOML 也照读；程序化 file= 默认不读系统 .d，保持隔离契约。
    # system=False 时连默认 TOML 与 .d 都不读（selftest / 离线装配）。
    if use_dropins is None:
        use_dropins = file is None
    if not system:
        use_dropins = False
    dropin = (_normalize_legacy(_load_dropins(DEFAULT_DROPIN_DIR))
              if use_dropins else {})

    file_data: dict[str, Any] = {}
    # 未显式指定时，板端的默认 TOML 存在就用它（键表的落点；此前只有
    # RKLLM_TOML 环境变量一条路，deb 也没打模板，等于运维看不见这张表）。
    # 文件不存在是正常状态，不算错误。
    explicit_file = bool(file)
    path = file if explicit_file else (DEFAULT_TOML_PATH if system else "")
    if path and (explicit_file or os.path.isfile(path)):
        try:
            with open(path, "rb") as fh:
                file_data = tomllib.load(fh)
        except FileNotFoundError:
            if file:
                errors.append(f"配置文件不存在：{file}")
        except tomllib.TOMLDecodeError as exc:
            errors.append(f"配置文件 TOML 语法错误：{exc}")
        except UnicodeDecodeError as exc:
            # 非 UTF-8 文件：tomllib 抛的不是 TOMLDecodeError
            errors.append(f"配置文件编码错误（需 UTF-8）：{exc}")
        except OSError as exc:
            # 权限不足 / 路径是目录等：转成一次性错误，不能以 traceback 退出
            errors.append(f"配置文件读取失败：{path}：{exc}")

    # 未知键不是错误（旧配置常带拼错段名），但静默丢弃会让用户以为生效了
    # （2026-11-20 审计）。只对 TOML 告警：env/`.d` 里有大量由 cli 层消费的
    # 历史变量（RKLLM_HOST/SYSTEM/TOP_K…），按 SCHEMA 逐键比对会大面积误报。
    if file_data:
        known = {(k.section, k.name) for k in SCHEMA}
        for section, payload in file_data.items():
            if not isinstance(payload, dict):
                continue          # 非表 section 已在下面报错误
            for name in payload:
                if (section, name) not in known:
                    log.warning("配置文件未知键被忽略：%s.%s（不在 92 键表内）",
                                section, name)

    bad_sections: set[str] = set()
    for key in SCHEMA:
        value, source = key.default, "default"
        section_data = file_data.get(key.section, {})
        # 2026-11-20 审计：section 被写成标量/数组（`server = 1`）时，
        # `key.name in raw` 抛 TypeError（int 不可迭代）或按子串误判。
        # 每段只报一次，避免 92 个键重复同一条错误。
        if not isinstance(section_data, dict):
            if key.section not in bad_sections:
                bad_sections.add(key.section)
                errors.append("配置文件：%s 段必须是表（[%s]），实际是 %s"
                              % (key.section, key.section,
                                 type(section_data).__name__))
            section_data = {}
        raw = section_data
        if key.name in raw:
            value, source = _coerce(key, raw[key.name], "file", errors), "file"
        # 空串语义分层（2026-11-20 审核 P1-C1）：
        # - `.d`：空值 = "未配置"，不得清空 TOML（打包的 10-model.conf 曾用
        #   `RKLLM_LOGGING_FILE=` 等空串把运维的 TOML 配置清掉）；
        # - env：空值对 str/list 仍是"显式清空上游层"（旧 conffile 的
        #   `RKLLM_SERVER_API_KEY=` 依赖它）；数值/布尔键空值一律"未设置"。
        drop_val = dropin.get(key.env)
        if _overrides(key, drop_val, empty_clears=False):
            value, source = _coerce(key, drop_val, ".d", errors), ".d"
        env_val = env.get(key.env)
        if _overrides(key, env_val):
            value, source = _coerce(key, env_val, "env", errors), "env"
        if cli and key.full in cli and cli[key.full] is not None:
            value, source = _coerce(key, cli[key.full], "cli", errors), "cli"
        values[key.full] = value
        sources[key.full] = source

    _cross_validate(values, errors, require_model_path)
    if errors:
        raise ConfigError(errors)
    return Config(values=values, sources=sources)


def _cross_validate(values: dict[str, Any], errors: list[str],
                    require_model_path: bool) -> None:
    """跨键校验与安全下限（设计 §7.1 / MCP 设计 §2.1）。

    单键校验失败的键值为 None（错误已入列表），此处跳过含 None 的组合判断，
    避免二次异常掩盖原始错误。
    """
    if require_model_path and not values.get("model.path"):
        errors.append("model.path：serve 需要模型路径（必填）")
    min_ctx, ctx = values.get("model.min_context"), values.get("model.context")
    if min_ctx is not None and ctx is not None and min_ctx > ctx:
        errors.append("model.min_context 不得大于 model.context")
    backoff, backoff_max = (values.get("engine.restart_backoff_s"),
                            values.get("engine.restart_backoff_max_s"))
    if backoff is not None and backoff_max is not None and backoff_max < backoff:
        errors.append("engine.restart_backoff_max_s 不得小于 engine.restart_backoff_s")
    cert, key_pem = values.get("server.tls_cert"), values.get("server.tls_key")
    if cert is not None and key_pem is not None and bool(cert) != bool(key_pem):
        errors.append("server.tls_cert 与 server.tls_key 必须成对给出")
    if values.get("mcp.transport") == "http" and not values.get("mcp.allow_remote_origin"):
        errors.append("mcp.transport=http 时必须配置 mcp.allow_remote_origin（安全边界）")
    # 2026-11-20 审计：两键各自合法但可组合出 timeout < interval —— 每次心跳
    # 检查都判"NPU 卡死"，worker 被反复杀掉重启。默认 20 = 2×5 留足余量。
    hb_interval, hb_timeout = (values.get("engine.heartbeat_interval_s"),
                               values.get("engine.heartbeat_timeout_s"))
    if hb_interval is not None and hb_timeout is not None \
            and hb_timeout < 2 * hb_interval:
        errors.append("engine.heartbeat_timeout_s 必须 ≥ 2 × "
                      "engine.heartbeat_interval_s（否则缺一次心跳即误杀 worker）")
    # P1-S1 安全 fail-closed（仅 serve 路径）：api_key_file 不可用即拒绝启动；
    # 非回环地址无 key 即拒绝启动（不能只 warning 后把模型暴露到局域网）。
    # 放在这里而不是 cli_serve：serve / 未来其它起服务入口共用同一道校验。
    if require_model_path:
        from .server.auth import security_errors
        errors.extend(security_errors(Config(values=values)))


# ---------------------------------------------------------------------------
# 命令入口（rkllm config show / validate / docs / init）
# ---------------------------------------------------------------------------


def config_show(cfg: Config, as_json: bool = False) -> str:
    """打印生效值与来源（default/file/env/cli）。未接线的键如实标注。"""
    import json
    if as_json:
        return json.dumps({"values": cfg.values,
                           "sources": cfg.sources,
                           "not_implemented": [k.full for k in SCHEMA
                                               if not k.implemented]},
                          ensure_ascii=False, indent=2)
    lines = []
    for section, keys in _BY_SECTION.items():
        lines.append(f"[{section}]")
        for key in keys:
            mark = "" if key.implemented else "  [未接线]"
            lines.append(f"  {key.name} = {cfg.values[key.full]!r}"
                         f"    # {cfg.sources[key.full]}  {key.desc}{mark}")
    return "\n".join(lines)


def config_docs() -> str:
    """由 schema 生成 Markdown 键表（文档同源，杜绝漂移）。"""
    lines = ["| 键 | 默认 | 取值/范围 | 说明 |", "|---|---|---|---|"]
    for key in SCHEMA:
        rng = "/".join(key.choices) if key.choices else ""
        if key.min_v is not None or key.max_v is not None:
            rng = (rng + " " if rng else "") + f"[{key.min_v}, {key.max_v}]"
        mark = "" if key.implemented else "（未接线）"
        lines.append(f"| `{key.full}` | `{key.default!r}` | {rng} "
                     f"| {key.desc}{mark} |")
    # 运行时环境变量不在 92 键表里（不参与优先级链），但同样影响行为；
    # 与上表一起输出，避免"只有读源码才知道还有这些开关"。
    lines += ["", "### 运行时环境变量（不经配置表 / not in the 92-key table）",
              "", "| 变量 | 说明 |", "|---|---|"]
    for name, desc in RUNTIME_ENV_VARS.items():
        lines.append(f"| `{name}` | {desc} |")
    return "\n".join(lines)


def config_init(target: str = "board") -> str:
    """生成 TOML 模板（设计 §7.2 `rkllm config init --board|--client`）。

    只输出注释 + 少量必填项，保持与 `config docs` 的 92 键同源但不重复抄写
    全部默认值——默认值本来就不需要写进文件（优先级链已保证）。
    """
    if target == "client":
        return """# <连接器安装目录>/mcp.toml - rkllm-mcp 客户端配置
# 优先级：内置默认 < 本文件 < RKLLM_* 环境变量
# 完整键表：见板端 `rkllm config docs` 的 [mcp] 组

[mcp]
# 板端 OpenAI 兼容端点（也可用 RKLLM_ENDPOINT 环境变量）
target_endpoint = "http://127.0.0.1:8080/v1"
# 板端 server.api_key（留空表示板端未启用鉴权）
target_api_key = ""
# 单次 HTTP 读超时（秒）；板端 /health.limits.request_timeout_s 优先
target_timeout_s = 120
# MCP 调用方硬超时（秒）：转 job 阈值 = client_timeout_s − 15
client_timeout_s = 60
# 工具结果上限（字符）；输入按板端 /health 的上下文预算裁剪
max_result_chars = 20000
"""
    return """# /etc/rkllm/rkllm.toml - 板端 FastAPI 栈配置（`rkllm serve`）
# 优先级：内置默认 < 本文件 < RKLLM_* 环境变量 < 命令行
# 全部 92 键与默认值：  rkllm config docs
# 生效值与来源：        rkllm config show
# 只填需要改的项即可。

[server]
# 默认只监听本机；对局域网提供服务时显式改这里，并同时配置 api_key。
#bind_host = "127.0.0.1"
#port = 8080
#api_key = ""              # 空 = 不鉴权（与 1.3.1-15 行为一致）
#api_key_file = ""         # 优先于 api_key；建议 0600

[model]
# serve 必须提供；也可用裸文件名并在 search_dirs 中查找
path = "/var/lib/rkllm/models/your-model.rkllm"
#search_dirs = ["/var/lib/rkllm/models"]
#class = "auto"            # auto 按文件名与体积推导
#context = 4096            # 内存不足时按 2048 / 1024 逐级降，不低于 min_context
#min_context = 1024
#max_tokens = 0            # 0 = 按档位（4b 512 / 7b 384；更大需手动配置）
#max_tokens_limit = 0      # 请求 max_tokens 上限；0=仅受 context 预算约束
# 视觉多模态：.rkllm 与同平台同批次的 .rknn 视觉编码器成对使用；
# 留空 = 禁用图像输入（image_url 请求会被明确拒绝，不会静默丢图）。
#vision_encoder_path = "/var/lib/rkllm/vision/your-model_vision.rknn"
#vision_device = "auto"    # auto / "1" / "2" / "3"（NPU core mask）

[asr]
# 语音转写（sherpa-onnx + SenseVoice，CPU，不占 NPU）。
#enabled = true             # false = audio 端点 501、caps 标 unsupported
#model_dir = "/var/lib/rkllm/asr"
#language = "auto"          # auto/zh/en/ja/ko/yue
#num_threads = 4
#max_seconds = 60           # 单次音频上限（秒）
#vad = true                 # silero VAD 预切分长音频

[engine]
#mode = "subprocess"        # in_process 为排障/回滚开关（崩溃不隔离）
#memory_check = true        # 启动前内存预算校验
#memory_reserve_mb = 1024
#heartbeat_interval_s = 5   # worker 推理中心跳间隔
#heartbeat_timeout_s = 20   # 推理中无心跳判定 NPU 卡死

[queue]
#max_wait = 32
#request_timeout_s = 900

[openai]
#param_policy = "warn"      # 语义关键项（n>1 / tool_choice / 流式 json_schema）恒 400
#tool_parser = "auto"
#stream_heartbeat_s = 15

[logging]
#level = "info"
#format = "text"            # json 便于采集
#file = ""                  # 空 = 只 stderr/journal
"""
