# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for structured roofline snapshot extraction + rendering."""

from __future__ import annotations


import pytest

from hyperloom.inference_optimizer import roofline_snapshot as rs
from hyperloom.inference_optimizer.roofline_ceiling import RooflineBreakdown


_WORKLOAD = {
    "compute_pct": 70.5,
    "idle_pct": 12.0,
    "comm_pct": 3.2,
    "memcpy_pct": 0.02,
    "top_bottleneck": "MoE",
    "top_kernel": {"name": "fused_moe", "gpu_pct": 28.78, "efficiency_pct": None, "bound_type": "", "category": "MoE"},
}


def test_profiler_digest_reports_memcpy():
    snap = rs.build_roofline_snapshot(snapshot_id=1, ts="t1", workload=_WORKLOAD)
    first = rs.build_profiler_digest([snap], None).splitlines()[0]
    assert snap["memcpy_pct"] == 0.02
    assert first == "bound_kind=unknown  compute=70.5%  idle=12.0%  comm=3.2%  memcpy=0.0%"


# ---- within_roofline_pct / _clamp_within ----


def test_within_roofline_pct():
    assert rs.within_roofline_pct(peak=0, achieved=10) is None
    assert rs.within_roofline_pct(peak=100, achieved=80) == 80.0


def test_build_roofline_snapshot_reports_ceiling_overshoot():
    snap = rs.build_roofline_snapshot(
        snapshot_id=1,
        ts="t0",
        reading=rs.RooflineReading(
            ceiling=RooflineBreakdown(
                mem_tok_per_sec=0.0, cmp_tok_per_sec=0.0, peak_tok_per_sec=100.0, bound_kind="unknown"
            ),
            achieved_tok_per_sec=130.0,
        ),
    )
    assert snap["within_roofline_pct"] == 100.0
    assert snap["gap_to_roofline_pct"] == 0.0
    assert snap["within_roofline_pct_uncapped"] == 130.0
    assert snap["roofline_ceiling_exceeded"] is True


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


def test_build_roofline_snapshot_no_analysis():
    snap = rs.build_roofline_snapshot(
        snapshot_id=1,
        ts="t0",
        reading=rs.RooflineReading(
            ceiling=RooflineBreakdown(
                mem_tok_per_sec=0.0, cmp_tok_per_sec=0.0, peak_tok_per_sec=100.0, bound_kind="unknown"
            ),
            achieved_tok_per_sec=80.0,
        ),
    )
    assert snap["within_roofline_pct"] == 80.0
    assert snap["theoretical_peak_tok_per_sec"] == 100.0
    assert snap["compute_pct"] is None
    assert snap["throughput_unit"] == "tok/s"


def test_build_roofline_snapshot_diffusion_unit():
    snap = rs.build_roofline_snapshot(
        snapshot_id=1,
        ts="t0",
        reading=rs.RooflineReading(
            ceiling=RooflineBreakdown(
                mem_tok_per_sec=0.0, cmp_tok_per_sec=0.0, peak_tok_per_sec=31.5, bound_kind="memory"
            ),
            achieved_tok_per_sec=0.156,
            throughput_unit="img/s",
        ),
    )
    assert snap["throughput_unit"] == "img/s"
    assert snap["roofline_bound_kind"] == "memory"


def test_build_roofline_snapshot_empty_unit_defaults_tok_s():
    snap = rs.build_roofline_snapshot(
        snapshot_id=1,
        ts="t0",
        reading=rs.RooflineReading(
            ceiling=RooflineBreakdown(
                mem_tok_per_sec=0.0, cmp_tok_per_sec=0.0, peak_tok_per_sec=10.0, bound_kind="unknown"
            ),
            throughput_unit="",
        ),
    )
    assert snap["throughput_unit"] == "tok/s"


def test_build_roofline_snapshot_with_analysis():
    snap = rs.build_roofline_snapshot(snapshot_id=2, ts="t1", workload=_WORKLOAD)
    assert (snap["compute_pct"], snap["top_bottleneck"]) == (70.5, "MoE")
    assert snap["top_kernel"] == {"name": "fused_moe", "gpu_pct": 28.78, "efficiency_pct": None, "bound_type": None}


# ---- build_roofline_comparison_from_history ----


def test_comparison_from_history_empty():
    assert rs.build_roofline_comparison_from_history(None) is None
    assert rs.build_roofline_comparison_from_history([]) is None


def test_comparison_from_history_single():
    snaps = [{"snapshot_id": 1, "compute_pct": 50.0}]
    out = rs.build_roofline_comparison_from_history(snaps)
    assert out["mode"] == "single_snapshot"
    assert "delta" not in out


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


def test_ceilings_comparable_detects_moved_ceiling():
    same = {"theoretical_peak_tok_per_sec": 1000.0}
    close = {"theoretical_peak_tok_per_sec": 1005.0}
    moved = {"theoretical_peak_tok_per_sec": 1400.0}
    assert rs.ceilings_comparable(same, close) is True
    assert rs.ceilings_comparable(same, moved) is False
    # No ceiling on one side: nothing was derived from it.
    assert rs.ceilings_comparable(same, {}) is True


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


def test_format_table_single_snapshot():
    cmp = {
        "mode": "single_snapshot",
        "baseline": {
            "compute_pct": 70.0,
            "idle_pct": 10.0,
            "comm_pct": 2.0,
            "top_bottleneck": "moe",
            "top_kernel": {"efficiency_pct": 50.0, "name": "k"},
            "theoretical_peak_tok_per_sec": 100.0,
            "achieved_tok_per_sec": 80.0,
            "within_roofline_pct": 80.0,
            "gap_to_roofline_pct": 20.0,
        },
    }
    lines = rs.format_roofline_metrics_table(cmp)
    body = "\n".join(lines)
    assert "| Compute % | 70.0% |" in body
    assert "`k`" in body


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


def test_format_table_omits_overshoot_row_when_within_ceiling():
    cmp = {
        "mode": "single_snapshot",
        "baseline": {
            "theoretical_peak_tok_per_sec": 100.0,
            "within_roofline_pct": 80.0,
            "gap_to_roofline_pct": 20.0,
            "within_roofline_pct_uncapped": 80.0,
            "roofline_ceiling_exceeded": False,
        },
    }
    body = "\n".join(rs.format_roofline_metrics_table(cmp))
    assert "uncapped" not in body
    assert "Ceiling model exceeded" not in body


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
