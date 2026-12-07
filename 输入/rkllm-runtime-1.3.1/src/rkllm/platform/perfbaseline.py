"""官方性能基线判定（待办事项 §3.1 PI-1）。

目的只有一个：**判断板端是否降频/未定频**，不是设定新的性能目标，也不参与
队列调度。基线来自上游发行包 `benchmark.md`（RK3588、满频、
`optimization_level=0`、seqlen=128/new_tokens=64）；匹配不到时只报
“无基线可比”，绝不猜。

报告只进 `/health.perf.baseline` 与 `rkllm info`/日志；改频率仍由
`model.freq_lock` / `freq_helper` 负责，本模块只读 sysfs，不写任何文件。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

__all__ = ["BASELINE_SOURCE", "Baseline", "baseline_for", "baseline_rows",
           "judge_perf", "diagnose_downclock"]

BASELINE_SOURCE = ("rknpu-llm v1.3.1 benchmark.md / RK3588 / 满频 / "
                   "optimization_level=0 / seqlen=128 / new_tokens=64")

# RK3588 w8a8 基线（只收录 benchmark.md 第一张 RK3588 表；w4a16 表属于
# RK3576，不能混用）。memory_mb 是官方模型常驻值，不是本进程 RSS。
# 行定义见 Baseline 类之后（dataclass 必须先定义）。

_FAMILY_PATTERNS = (
    ("qwen3.5", ("qwen3.5", "qwen3_5", "qwen35")),
    ("qwen3-vl", ("qwen3-vl", "qwen3_vl", "qwen3vl")),
    ("minicpm3", ("minicpm3", "minicpm-3")),
)


def _norm(value: str | None) -> str:
    return (value or "").strip().lower().replace("_", "-")


def _norm_class(value: str | None) -> str:
    value = _norm(value)
    # "4B" / "4b" / "4" 都归一为 4b；auto/空不猜。
    if value.endswith("b"):
        return value
    return value + "b" if value and value[0].isdigit() else value


def _family(model_name: str | None) -> str | None:
    name = _norm(model_name)
    for family, patterns in _FAMILY_PATTERNS:
        if any(p in name for p in patterns):
            return family
    return None


@dataclass(frozen=True)
class Baseline:
    family: str
    model_class: str
    dtype: str
    ttft_ms: float
    decode_tok_s: float
    memory_mb: float

    @property
    def ttft_s(self) -> float:
        return self.ttft_ms / 1000.0

    def as_dict(self) -> dict:
        data = asdict(self)
        data["ttft_s"] = self.ttft_s
        return data


_ROWS = (
    Baseline("qwen3.5", "4b", "w8a8", 2068.88, 6.22, 4575.78),
    Baseline("qwen3.5", "2b", "w8a8", 776.95, 13.59, 2121.91),
    Baseline("qwen3.5", "0.8b", "w8a8", 587.74, 27.05, 1039.66),
    Baseline("minicpm3", "4b", "w8a8", 1408.49, 5.94, 4384.02),
    Baseline("qwen3-vl", "2b", "w8a8", 383.62, 14.98, 1868.98),
)


def baseline_rows() -> tuple[Baseline, ...]:
    return _ROWS


def baseline_for(model_name: str | None, model_class: str | None,
                 dtype: str = "w8a8") -> Baseline | None:
    """按模型名族 + 档位 + 量化匹配；匹配不到返回 None（只报无基线）。"""
    family = _family(model_name)
    cls = _norm_class(model_class)
    if not family or not cls:
        return None
    dtype = _norm(dtype) or "w8a8"
    for row in _ROWS:
        if row.family == family and row.model_class == cls \
                and row.dtype == dtype:
            return row
    return None


def _read(path: str, default: str = "") -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return default


def _devfreq() -> list[dict]:
    root = Path("/sys/class/devfreq")
    out: list[dict] = []
    if not root.is_dir():
        return out
    for entry in list(root.iterdir())[:64]:
        name = _read(str(entry / "name")) or entry.name
        if "npu" not in name.lower() and "rknpu" not in name.lower():
            continue
        out.append({
            "name": name,
            "governor": _read(str(entry / "governor")),
            "cur_freq": _read(str(entry / "cur_freq")),
            "min_freq": _read(str(entry / "min_freq")),
            "max_freq": _read(str(entry / "max_freq")),
            "available_frequencies": _read(
                str(entry / "available_frequencies"))[:300],
        })
    return out


def _cpu_governors() -> list[str]:
    values: list[str] = []
    root = Path("/sys/devices/system/cpu")
    if not root.is_dir():
        return values
    for entry in list(root.glob("cpu[0-9]*/cpufreq/scaling_governor"))[:32]:
        value = _read(str(entry))
        if value and value not in values:
            values.append(value)
    return values


def diagnose_downclock() -> list[str]:
    """固定四项诊断；只读，不修改频率。缺 sysfs 时明确写“无法读取”。"""
    notes: list[str] = []
    devs = _devfreq()
    if not devs:
        notes.append("NPU devfreq：未发现 rknpu 设备节点，无法核对 governor/频率")
    for dev in devs:
        gov = dev["governor"] or "?"
        cur, lo, hi = dev["cur_freq"], dev["min_freq"], dev["max_freq"]
        ok = (gov == "userspace" and lo and hi and lo == hi)
        notes.append(
            "NPU devfreq %s：governor=%s cur=%s min=%s max=%s，%s"
            % (dev["name"], gov, cur or "?", lo or "?", hi or "?",
               "已锁最高档" if ok else "疑似未锁最高档（应为 userspace 且 min=max=最高档）"))
    governors = _cpu_governors()
    if governors:
        notes.append("CPU governor：%s（期望 performance；userspace 需核对频率）"
                     % ", ".join(governors))
    else:
        notes.append("CPU governor：无法读取")
    load = _read("/sys/kernel/debug/rknpu/load", "")
    if load:
        notes.append("NPU load：%s" % load.replace("\n", " ")[:200])
    else:
        notes.append("NPU 占用：无法读取 /sys/kernel/debug/rknpu/load；"
                     "用 ps/其他进程检查是否共用 NPU")
    notes.append("optimization_level：无法从 .rkllm 反查；请确认转换时使用 0")
    return notes


def judge_perf(*, decode_tok_s: float | None, ttft_s: float | None,
               model_name: str | None, model_class: str | None,
               dtype: str = "w8a8", samples: int = 0) -> dict:
    """把实测值与官方基线比较；返回报告 dict（无基线也返回明确原因）。

    官方基线是预热、满频下的稳定值；首个请求的 prefill/冷启动会显著拉低
    TTFT，不能拿单样本判降频。samples < 3 时只报 warming，不输出诊断。
    """
    base = baseline_for(model_name, model_class, dtype)
    if base is None:
        return {"matched": False, "source": BASELINE_SOURCE,
                "model": model_name, "model_class": model_class,
                "dtype": dtype,
                "verdict": "no_baseline",
                "reason": "无基线可比（模型族/档位/量化未匹配）"}
    if samples < 3:
        return {"matched": True, "source": BASELINE_SOURCE,
                "baseline": base.as_dict(), "model": model_name,
                "model_class": model_class, "dtype": dtype,
                "ratios": {}, "verdict": "warming",
                "reason": "实测样本不足 3 个（首个请求含冷 prefill），"
                          "暂不判定降频"}
    ratios: dict[str, float] = {}
    if decode_tok_s is not None and base.decode_tok_s > 0:
        ratios["decode"] = round(float(decode_tok_s) / base.decode_tok_s, 3)
    if ttft_s is not None and ttft_s > 0:
        ratios["ttft"] = round(base.ttft_s / float(ttft_s), 3)
    if not ratios:
        return {"matched": True, "source": BASELINE_SOURCE,
                "baseline": base.as_dict(), "model": model_name,
                "model_class": model_class, "dtype": dtype,
                "ratios": {}, "verdict": "no_sample",
                "reason": "尚无 TTFT/decode 实测样本"}
    worst = min(ratios.values())
    if worst >= 0.85:
        verdict = "normal"
    elif worst >= 0.60:
        verdict = "suspect"
    else:
        verdict = "downclocked"
    result = {"matched": True, "source": BASELINE_SOURCE,
              "baseline": base.as_dict(), "model": model_name,
              "model_class": model_class, "dtype": dtype,
              "ratios": ratios, "verdict": verdict,
              "worst_ratio": worst}
    if verdict != "normal":
        result["diagnostics"] = diagnose_downclock()
    return result
