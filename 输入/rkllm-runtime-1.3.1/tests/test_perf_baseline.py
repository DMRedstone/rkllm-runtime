"""PI-1 性能基线：静态表、匹配、比值判定与诊断（只读，不写 sysfs）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rkllm.platform.perfbaseline import (BASELINE_SOURCE, baseline_for,
                                         baseline_rows, diagnose_downclock,
                                         judge_perf)


def test_table_has_official_rk3588_w8a8_rows():
    rows = baseline_rows()
    assert len(rows) >= 5
    assert all(row.dtype == "w8a8" for row in rows)
    qwen = [r for r in rows if r.family == "qwen3.5" and r.model_class == "4b"]
    assert len(qwen) == 1
    assert qwen[0].ttft_ms == 2068.88
    assert qwen[0].decode_tok_s == 6.22
    assert "benchmark.md" in BASELINE_SOURCE


def test_match_requires_family_class_and_dtype():
    row = baseline_for("qwen3.5-4b_w8a8_rk3588", "4b")
    assert row is not None and row.family == "qwen3.5"
    assert baseline_for("qwen3.5-4b_w4a16_rk3588", "4b", "w4a16") is None
    assert baseline_for("unknown-4b", "4b") is None
    assert baseline_for("qwen3.5-4b", "7b") is None


def test_judge_thresholds_and_diagnostics():
    normal = judge_perf(decode_tok_s=6.0, ttft_s=2.1,
                        model_name="qwen3.5-4b", model_class="4b", samples=3)
    assert normal["matched"] is True
    assert normal["verdict"] == "normal"
    assert "diagnostics" not in normal

    suspect = judge_perf(decode_tok_s=4.0, ttft_s=2.1,
                         model_name="qwen3.5-4b", model_class="4b", samples=3)
    assert suspect["verdict"] == "suspect"
    assert suspect["diagnostics"]

    down = judge_perf(decode_tok_s=2.0, ttft_s=8.0,
                      model_name="qwen3.5-4b", model_class="4b", samples=3)
    assert down["verdict"] == "downclocked"


def test_judge_uses_warmup_gate():
    report = judge_perf(decode_tok_s=1.0, ttft_s=9.0,
                        model_name="qwen3.5-4b", model_class="4b", samples=1)
    assert report["verdict"] == "warming"
    assert "diagnostics" not in report


def test_judge_without_samples_is_not_downclock():
    report = judge_perf(decode_tok_s=None, ttft_s=None, samples=0,
                        model_name="qwen3.5-4b", model_class="4b")
    assert report["matched"] is True
    assert report["verdict"] == "warming"


def test_diagnostics_are_read_only_strings():
    notes = diagnose_downclock()
    assert isinstance(notes, list) and notes
    assert all(isinstance(n, str) for n in notes)
