# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Roofline Comparison pipeline tests — `report.py` ↔ `roofline_snapshots`."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.orchestrator.actions.executors.report import (
    _build_summary_dict,
    _format_roofline_comparison_section,
)


# Test fixtures
def _snapshot(
    *,
    snapshot_id: int,
    analysis_md_path: str,
    ts: str,
    compute_pct: float | None = 67.26,
    idle_pct: float | None = 32.72,
    comm_pct: float | None = 0.0,
    top_bottleneck: str | None = "GEMM",
    top_kernel_name: str | None = "aten::mm",
    top_kernel_efficiency_pct: float | None = 65.16,
    top_kernel_gpu_pct: float | None = 17.64,
    top_kernel_bound_type: str | None = "compute",
    trace_input: str = "/tmp/trace",
    kernel_roofline_path: str = "",
) -> dict[str, Any]:
    """Build a roofline_snapshots entry matching the new schema."""
    return {
        "snapshot_id": snapshot_id,
        "analysis_md_path": analysis_md_path,
        "trace_input": trace_input,
        "ts": ts,
        "kernel_roofline_path": kernel_roofline_path,
        "compute_pct": compute_pct,
        "idle_pct": idle_pct,
        "comm_pct": comm_pct,
        "top_bottleneck": top_bottleneck,
        "top_kernel": (
            {
                "name": top_kernel_name,
                "gpu_pct": top_kernel_gpu_pct,
                "efficiency_pct": top_kernel_efficiency_pct,
                "bound_type": top_kernel_bound_type,
            }
            if top_kernel_name is not None
            else None
        ),
    }


def _mock_state(
    *,
    roofline_snapshots: list[dict[str, Any]] | None = None,
    last_trace_analyze: dict[str, Any] | None = None,
) -> SimpleNamespace:
    """Minimal state for `_build_summary_dict`; omits the removed `last_trace_analyze_baseline` field."""
    return SimpleNamespace(
        session_id="test-session",
        model_name="test-model",
        model_path="/tmp/model",
        model_class="dense",
        stop_reason="report_emitted",
        baseline_tput=4309.2,
        baseline_accuracy=0.0,
        current_best={"action": "params", "tput": 4357.27},
        cumulative_gain_validated=0.33,
        cumulative_gain_validated_ts="2026-05-24T13:47:22+00:00",
        cumulative_gain_validated_stack_len=2,
        optimization_stack=[
            {"action": "params", "variant_name": "v1"},
            {"action": "params", "variant_name": "v2"},
        ],
        crash_count=0,
        pruned_families=[],
        max_minutes=150,
        last_trace_analyze=last_trace_analyze or {},
        roofline_snapshots=list(roofline_snapshots or []),
        pending_kernel_integrations={},
        kernel_integrate_attempts={},
        rejected_kernel_ids=[],
        kernel_rewrite_controller_result={},
        optimization_stack_has_unvalidated_keeps=lambda: False,
    )


@pytest.fixture
def analysis_md(tmp_path):
    """Materialise a minimal TraceLens-shaped analysis.md on disk."""

    def _make(name: str, marker_text: str = "from snapshot") -> str:
        path = tmp_path / name
        path.write_text(
            "# TraceLens Report\n\n"
            "## Executive Summary\n\n"
            f"This is the executive summary {marker_text}.\n\n"
            "| Metric | Value |\n|--------|-------|\n"
            "| Compute % | 67.26 |\n",
            encoding="utf-8",
        )
        return str(path)

    return _make


def test_build_summary_two_snapshots_emits_before_after_with_delta(analysis_md):
    """Two snapshots → mode='before_after' with baseline=first, latest=last, and a populated delta."""
    p1 = analysis_md("analysis_1.md", "baseline snapshot")
    p2 = analysis_md("analysis_2.md", "post-optimization snapshot")
    snap1 = _snapshot(
        snapshot_id=1,
        analysis_md_path=p1,
        ts="2026-05-24T13:00:00+00:00",
        compute_pct=67.26,
        idle_pct=32.72,
        top_kernel_name="aten::mm",
        top_kernel_efficiency_pct=65.16,
    )
    snap2 = _snapshot(
        snapshot_id=2,
        analysis_md_path=p2,
        ts="2026-05-24T13:45:00+00:00",
        compute_pct=75.10,
        idle_pct=24.90,
        top_kernel_name="aten::addmm",
        top_kernel_efficiency_pct=72.40,
    )
    state = _mock_state(
        roofline_snapshots=[snap1, snap2],
        last_trace_analyze={
            "roofline_snapshot_id": 2,
            "analysis_md_path": p2,
            "ts": "2026-05-24T13:45:00+00:00",
        },
    )
    summary = _build_summary_dict(state, ev_counts={}, highlights=[])
    cmp = summary.get("roofline_comparison")
    assert cmp is not None
    assert cmp.get("mode") == "before_after"
    base = cmp["baseline"]
    latest = cmp["latest"]
    assert base["snapshot_id"] == 1
    assert latest["snapshot_id"] == 2
    delta = cmp.get("delta") or {}
    assert pytest.approx(delta.get("compute_pct"), abs=0.01) == 7.84
    assert pytest.approx(delta.get("idle_pct"), abs=0.01) == -7.82
    assert pytest.approx(delta.get("top_kernel_efficiency_pct"), abs=0.01) == 7.24


# _format_roofline_comparison_section — markdown prose tests
def test_format_section_zero_snapshots_says_none_captured():
    """Rendering with no baseline/latest surfaces the explicit 'no snapshot captured' marker."""
    md = "\n".join(_format_roofline_comparison_section({}))
    assert "## Roofline Comparison" in md
    assert "No roofline snapshot was captured" in md


def test_format_section_single_snapshot_no_n31_wording(tmp_path):
    """A single-snapshot section drops the 'none captured' wording and explains the watermark mechanism."""
    p = tmp_path / "analysis.md"
    p.write_text(
        "# TraceLens\n\n## Executive Summary\n\nbody\n",
        encoding="utf-8",
    )
    snap = _snapshot(
        snapshot_id=1,
        analysis_md_path=str(p),
        ts="2026-05-24T13:00:00+00:00",
    )
    cmp = {"mode": "single_snapshot", "baseline": snap, "latest": snap}
    md = "\n".join(_format_roofline_comparison_section(cmp))
    assert "## Roofline Comparison" in md
    assert "No roofline snapshot was captured" not in md
    assert "Per N31 design" not in md
    assert "N31" not in md
    assert "watermark" in md.lower() or "10% gain" in md.lower()


def test_format_section_before_after_renders_both_blocks(tmp_path):
    """Two-snapshot mode renders distinct baseline and post-optimization blocks."""
    p1 = tmp_path / "a1.md"
    p1.write_text("# TL\n\n## Executive Summary\n\nbody1\n", encoding="utf-8")
    p2 = tmp_path / "a2.md"
    p2.write_text("# TL\n\n## Executive Summary\n\nbody2\n", encoding="utf-8")
    snap1 = _snapshot(
        snapshot_id=1,
        analysis_md_path=str(p1),
        ts="2026-05-24T13:00:00+00:00",
    )
    snap2 = _snapshot(
        snapshot_id=2,
        analysis_md_path=str(p2),
        ts="2026-05-24T13:45:00+00:00",
        compute_pct=75.10,
    )
    cmp = {
        "mode": "before_after",
        "baseline": snap1,
        "latest": snap2,
        "delta": {"compute_pct": 7.84},
    }
    md = "\n".join(_format_roofline_comparison_section(cmp))
    assert "## Roofline Comparison" in md
    assert "Baseline snapshot #1" in md
    assert "Post-optimization snapshot #2" in md
    assert "N31" not in md


class TestRecordTraceAnalyzeStampsCeiling:
    """``record_trace_analyze`` stamps ceiling + achieved + within + gap onto every history snapshot."""

    @staticmethod
    def _mock_breakdown(monkeypatch, *, mem=0.0, cmp=0.0, peak=0.0, kind="unknown"):
        """Patch ``compute_roofline_breakdown_from_state`` to return a stub ``RooflineBreakdown``."""
        from hyperloom.inference_optimizer import roofline_ceiling
        from hyperloom.inference_optimizer.roofline_ceiling import (
            RooflineBreakdown,
        )

        br = RooflineBreakdown(mem, cmp, peak, kind)
        monkeypatch.setattr(
            roofline_ceiling,
            "compute_roofline_breakdown_from_state",
            lambda _state, **_kw: br,
        )

    def test_unknown_roofline_arm_falls_back_to_inference(self, tmp_path, monkeypatch):
        """An invalid roofline_arm is ignored and the recorder infers from current_best.tput (here a promoted optimized arm)."""
        from hyperloom.orchestrator.state.shared_state import SharedState

        self._mock_breakdown(
            monkeypatch,
            mem=1000.0,
            cmp=5000.0,
            peak=1000.0,
            kind="memory",
        )
        md = tmp_path / "analysis.md"
        md.write_text("# TL\n\n## Executive Summary\n\nbody\n", encoding="utf-8")
        state = SharedState()
        state.baseline_tput = 527.5
        state.current_best = {"tput": 900.0}
        state.record_trace_analyze(
            {"trace_input": "/tmp/trace.json", "roofline_arm": "bogus"},
            {
                "hot_kernels": [],
                "trace_report_path": str(md),
                "candidates_path": "/tmp/kc.json",
            },
        )
        snap = state.roofline_snapshots[0]
        assert snap["achieved_tok_per_sec"] == 900.0


class TestBuildSnapshotTwoSidedRoofline:
    """``build_roofline_snapshot`` carries T_mem / T_cmp / bound_kind alongside the legacy peak field."""

    def test_two_sided_fields_populated_when_provided(self):
        from hyperloom.inference_optimizer.roofline_ceiling import RooflineBreakdown
        from hyperloom.inference_optimizer.roofline_snapshot import (
            RooflineReading,
            build_roofline_snapshot,
        )

        snap = build_roofline_snapshot(
            snapshot_id=1,
            ts="2026-05-30T07:00:00Z",
            analysis_md_path="",
            reading=RooflineReading(
                ceiling=RooflineBreakdown(
                    mem_tok_per_sec=8000.0, cmp_tok_per_sec=40_000.0, peak_tok_per_sec=8000.0, bound_kind="memory"
                ),
                achieved_tok_per_sec=6244.0,
            ),
        )
        assert snap["roofline_mem_ceiling_tok_per_sec"] == 8000.0
        assert snap["roofline_cmp_ceiling_tok_per_sec"] == 40_000.0
        assert snap["roofline_bound_kind"] == "memory"
        # Caller-provided primary ceiling is persisted separately from sides.
        assert snap["theoretical_peak_tok_per_sec"] == 8000.0


class TestRecordTraceAnalyzeStampsTwoSidedRoofline:
    """``record_trace_analyze`` propagates the four breakdown fields into the history snapshot."""

    @staticmethod
    def _mock_breakdown(monkeypatch, *, mem, cmp, peak, kind):
        from hyperloom.inference_optimizer import roofline_ceiling
        from hyperloom.inference_optimizer.roofline_ceiling import (
            RooflineBreakdown,
        )

        br = RooflineBreakdown(mem, cmp, peak, kind)
        monkeypatch.setattr(
            roofline_ceiling,
            "compute_roofline_breakdown_from_state",
            lambda _state, **_kw: br,
        )

    def _record(self, tmp_path, state):
        md = tmp_path / "analysis.md"
        md.write_text("# TL\n\n## Executive Summary\n\nbody\n", encoding="utf-8")
        state.record_trace_analyze(
            {"trace_input": "/tmp/trace.json"},
            {
                "hot_kernels": [],
                "trace_report_path": str(md),
                "candidates_path": "/tmp/kc.json",
            },
        )
        return state.roofline_snapshots[0]

    def test_perfmodel_breakdown_persists_decode_sides_and_bound(
        self,
        tmp_path,
        monkeypatch,
    ):
        from hyperloom.inference_optimizer import roofline_ceiling, roofline_model_meta
        from hyperloom.orchestrator.state.shared_state import SharedState

        self._mock_breakdown(
            monkeypatch,
            mem=8000.0,
            cmp=40_000.0,
            peak=7900.0,
            kind="memory",
        )
        meta = roofline_model_meta.ModelMeta(
            weight_bytes=1,
            num_layers=1,
            num_kv_heads=1,
            head_dim=1,
            weight_dtype_bytes=2.0,
            expert_weight_dtype_bytes=2.0,
        )
        monkeypatch.setattr(roofline_model_meta, "load_model_meta", lambda *a, **kw: meta)
        monkeypatch.setattr(
            roofline_ceiling,
            "compute_roofline_from_perfmodel",
            lambda **kw: SimpleNamespace(
                decode_tok_per_s=7900.0,
                prefill_tok_per_s=123.0,
                decode_mem_tok_per_s=8000.0,
                decode_cmp_tok_per_s=40_000.0,
                bound_kind="memory",
                hbm_bw_gbps=5300.0,
                peak_achievable_tflops=708.0,
                ops=[],
            ),
        )
        state = SharedState()
        state.baseline_tput = 1000.0
        snap = self._record(tmp_path, state)
        perf = snap["perfmodel_breakdown"]

        assert perf["decode_tok_per_s"] == 7900.0
        assert perf["decode_mem_tok_per_s"] == 8000.0
        assert perf["decode_cmp_tok_per_s"] == 40_000.0
        assert perf["bound_kind"] == "memory"
