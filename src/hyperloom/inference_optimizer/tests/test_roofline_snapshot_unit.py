# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for structured roofline snapshot extraction + rendering."""

from __future__ import annotations

import json

import pytest

from hyperloom.inference_optimizer import roofline_snapshot as rs


_EXEC_MD = """\
# analysis
| Metric | Value |
|--------|-------|
| Compute % | 70.5% |
| Idle % | 12.0% |
| Exposed Communication % | 3.2% |
| Top Bottleneck Category | MoE_fused (28.78%) |
| Memory % | 85.0% |
"""


# ---- extract_workload_summary ----


def test_extract_workload_summary_reads_only_the_number_a_cell_holds(tmp_path):
    """A cell with no number is missing, not zero; a thousands separator does not cut the number short."""
    md = tmp_path / "analysis.md"
    md.write_text("| Compute % | n/a |\n| Idle % | 1,234.5 |\n", encoding="utf-8")
    out = rs.extract_workload_summary(md)
    assert out["compute_pct"] is None
    assert out["idle_pct"] == 1234.5
    assert out["top_bottleneck"] is None


_GPU_TIMELINE_CSV = """\
type,time ms,percent
computation_time,1295.08,96.05
exposed_comm_time,0.0,0.0
exposed_memcpy_time,0.24,0.0179
total_memcpy_time,0.74,0.0550
"""


def _write_tracelens(tmp_path, timeline=_GPU_TIMELINE_CSV):
    md = tmp_path / "analysis.md"
    md.write_text(_EXEC_MD, encoding="utf-8")
    csvs = tmp_path / "perf_report_csvs"
    csvs.mkdir()
    (csvs / "gpu_timeline.csv").write_text(timeline, encoding="utf-8")
    return md


def test_analysis_json_names_top_bottleneck_and_top_kernel(tmp_path):
    member = {"kernel_name": ["Cijk_gemm_a"], "pct_e2e": 40.0, "efficiency_percent": 65.0, "bound": "compute"}
    other = {"kernel_name": ["norm_b"], "pct_e2e": 5.0, "efficiency_percent": None, "bound": None}
    report = tmp_path / "analysis.json"
    report.write_text(
        json.dumps(
            {
                "top_operations": [{"rank": 1, "category": "gemm"}, {"rank": 2, "category": "norm"}],
                "compute_optimizations": [
                    {"operation": "op_b", "members": [other]},
                    {"operation": "op_a", "members": [member]},
                ],
            }
        ),
        encoding="utf-8",
    )
    # The agent route writes category_data/ beside analysis.json but passes analysis.md; the suffix decides.
    (tmp_path / "category_data").mkdir()

    assert rs.extract_workload_summary(report)["top_bottleneck"] == "gemm"
    assert rs.extract_top_kernel(report) == {
        "name": "op_a",
        "gpu_pct": 40.0,
        "efficiency_pct": 65.0,
        "bound_type": "compute",
    }


def test_profiler_digest_reports_memcpy(tmp_path):
    snap = rs.build_roofline_snapshot(snapshot_id=1, ts="t1", analysis_md_path=str(_write_tracelens(tmp_path)))
    first = rs.build_profiler_digest([snap], None).splitlines()[0]
    assert snap["memcpy_pct"] == 0.02
    assert first == "bound_kind=unknown  compute=70.5%  idle=12.0%  comm=3.2%  memcpy=0.0%"


# ---- extract_top_kernel ----


def test_extract_top_kernel_picks_highest(tmp_path):
    md = tmp_path / "analysis.md"
    md.write_text("x", encoding="utf-8")
    cat = tmp_path / "category_data"
    cat.mkdir()
    (cat / "gemm_metrics.json").write_text(
        json.dumps(
            {
                "category": "gemm",
                "operations": [
                    {"name": "small", "percent_of_total": 5.0},
                    {
                        "name": "big",
                        "percent_of_total": 40.0,
                        "efficiency": {"efficiency_percent": "65%", "bound_type": "compute"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (cat / "bad_metrics.json").write_text("{not json", encoding="utf-8")
    top = rs.extract_top_kernel(md)
    assert top["name"] == "big"
    assert top["gpu_pct"] == 40.0
    assert top["efficiency_pct"] == 65.0
    assert top["bound_type"] == "compute"


def test_extract_top_kernel_unnamed_returns_none(tmp_path):
    md = tmp_path / "analysis.md"
    md.write_text("x", encoding="utf-8")
    cat = tmp_path / "category_data"
    cat.mkdir()
    (cat / "x_metrics.json").write_text(
        json.dumps(
            {
                "operations": [{"name": "", "percent_of_total": 10.0}],
            }
        ),
        encoding="utf-8",
    )
    assert rs.extract_top_kernel(md) is None


# ---- within_roofline_pct / _clamp_within ----


def test_direction_saturation_threshold(monkeypatch):
    monkeypatch.delenv("INFERENCE_OPTIMIZER_SATURATION_WITHIN_PCT", raising=False)
    snap = {
        "compute_pct": 80.0,
        "idle_pct": 1.0,
        "comm_pct": 2.0,
        "within_roofline_pct": 95.0,
        "gap_to_roofline_pct": 5.0,
        "roofline_bound_kind": "compute",
    }
    out = rs.direction_saturation(snap)
    assert out["direction"] == "compute"
    assert out["saturated"] is True
    assert out["domain_hint"]["domain"] == "kernel_switch_specialist"


def test_direction_saturation_missing_within_not_saturated(monkeypatch):
    monkeypatch.setenv("INFERENCE_OPTIMIZER_SATURATION_WITHIN_PCT", "90")
    out = rs.direction_saturation({"comm_pct": 99.0})
    assert out["direction"] == "comm"
    assert out["saturated"] is False


# ---- build_roofline_snapshot ----


def test_build_roofline_snapshot_with_analysis(tmp_path):
    md = tmp_path / "analysis.md"
    md.write_text(_EXEC_MD, encoding="utf-8")
    cat = tmp_path / "category_data"
    cat.mkdir()
    (cat / "g_metrics.json").write_text(
        json.dumps(
            {
                "operations": [{"name": "k", "percent_of_total": 30.0, "efficiency": {"efficiency_percent": "50%"}}],
            }
        ),
        encoding="utf-8",
    )
    snap = rs.build_roofline_snapshot(snapshot_id=2, ts="t1", analysis_md_path=str(md))
    assert snap["compute_pct"] == 70.5
    assert snap["top_kernel"]["name"] == "k"


# ---- build_roofline_comparison_from_history ----


def test_comparison_from_history_before_after():
    snaps = [
        {"snapshot_id": 1, "compute_pct": 50.0, "idle_pct": 5.0, "top_kernel": {"efficiency_pct": 40.0}},
        {"snapshot_id": 2, "compute_pct": 60.0, "top_kernel": {"efficiency_pct": 55.0}},
    ]
    out = rs.build_roofline_comparison_from_history(snaps)
    assert out["mode"] == "before_after"
    assert out["delta"]["compute_pct"] == 10.0
    assert out["delta"]["top_kernel_efficiency_pct"] == 15.0
    assert out["delta"]["idle_pct"] is None
    assert out["ceilings_comparable"] is True


def test_comparison_withholds_saturation_delta_across_moved_ceiling():
    """A dtype change moves the denominator, so the within/gap Δ is not reported."""
    snaps = [
        {
            "snapshot_id": 1,
            "theoretical_peak_tok_per_sec": 1000.0,
            "within_roofline_pct": 50.0,
            "gap_to_roofline_pct": 50.0,
            "compute_pct": 50.0,
        },
        {
            "snapshot_id": 2,
            "theoretical_peak_tok_per_sec": 2000.0,
            "within_roofline_pct": 40.0,
            "gap_to_roofline_pct": 60.0,
            "compute_pct": 60.0,
        },
    ]
    out = rs.build_roofline_comparison_from_history(snaps)
    assert out["ceilings_comparable"] is False
    assert out["delta"]["within_roofline_pct"] is None
    assert out["delta"]["gap_to_roofline_pct"] is None
    # Ceiling-independent metrics still get their delta.
    assert out["delta"]["compute_pct"] == 10.0


# ---- formatters ----


@pytest.mark.parametrize(
    ("bound_kind", "unit", "named", "absent"),
    [
        ("memory", "tok/s", "memory-roofline ceiling", "compute-roofline"),
        ("compute", "img/s", "compute-roofline ceiling", "memory-roofline"),
    ],
)
def test_format_table_ceiling_note_follows_the_bound_kind_and_unit(bound_kind, unit, named, absent):
    snap = {"roofline_bound_kind": bound_kind, "throughput_unit": unit, "theoretical_peak_tok_per_sec": 2.0}
    body = "\n".join(rs.format_roofline_metrics_table({"mode": "single_snapshot", "baseline": snap}))
    assert named in body
    assert f"({unit})" in body
    assert absent not in body


def test_format_table_before_after():
    cmp = {
        "mode": "before_after",
        "baseline": {
            "compute_pct": 70.0,
            "top_kernel": {"name": "a", "efficiency_pct": 40.0},
            "theoretical_peak_tok_per_sec": 100.0,
        },
        "latest": {"compute_pct": 80.0, "top_kernel": {"name": "b", "efficiency_pct": 55.0}},
        "delta": {"compute_pct": 10.0, "top_kernel_efficiency_pct": 15.0},
    }
    lines = rs.format_roofline_metrics_table(cmp)
    body = "\n".join(lines)
    assert "| Metric | Base | Opt | Δ |" in body
    assert "+10.0" in body
    assert "`a`" in body and "`b`" in body
    assert "| Achieved output_throughput | — | — | — |" in body
    assert "single-source ceiling" in body


def test_format_table_single_snapshot_surfaces_ceiling_overshoot():
    """The capped 100% / 0% must not hide that the ceiling model is understated."""
    cmp = {
        "mode": "single_snapshot",
        "baseline": {
            "theoretical_peak_tok_per_sec": 100.0,
            "achieved_tok_per_sec": 130.0,
            "within_roofline_pct": 100.0,
            "gap_to_roofline_pct": 0.0,
            "within_roofline_pct_uncapped": 130.0,
            "roofline_ceiling_exceeded": True,
        },
    }
    body = "\n".join(rs.format_roofline_metrics_table(cmp))
    assert "| Within roofline % (uncapped) | 130.0% |" in body
    assert "Ceiling model exceeded" in body


def test_format_table_before_after_surfaces_ceiling_overshoot():
    cmp = {
        "mode": "before_after",
        "baseline": {
            "theoretical_peak_tok_per_sec": 100.0,
            "within_roofline_pct": 80.0,
            "gap_to_roofline_pct": 20.0,
        },
        "latest": {
            "theoretical_peak_tok_per_sec": 100.0,
            "within_roofline_pct": 100.0,
            "gap_to_roofline_pct": 0.0,
            "within_roofline_pct_uncapped": 142.0,
            "roofline_ceiling_exceeded": True,
        },
        "delta": {"within_roofline_pct": 20.0},
    }
    body = "\n".join(rs.format_roofline_metrics_table(cmp))
    assert "| Within roofline % (uncapped) | — | 142.0% | — |" in body
    assert "Ceiling model exceeded (Opt)" in body


def test_format_table_reports_both_ceilings_when_incomparable():
    cmp = {
        "mode": "before_after",
        "baseline": {"theoretical_peak_tok_per_sec": 1000.0, "within_roofline_pct": 50.0},
        "latest": {"theoretical_peak_tok_per_sec": 2000.0, "within_roofline_pct": 40.0},
        "delta": {"within_roofline_pct": None},
        "ceilings_comparable": False,
    }
    body = "\n".join(rs.format_roofline_metrics_table(cmp))
    assert "1000.0 tok/s" in body
    assert "2000.0 tok/s" in body
    assert "single-source ceiling" not in body
    assert "Ceilings differ" in body
