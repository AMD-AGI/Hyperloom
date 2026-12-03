# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Alignment / credibility unit tests for the GEAK e2e gain path."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.kernel.geak_config import (
    _geak_result_has_artifact,
    _geak_rebench_confirms,
    _normalize_geak_overlay_dir,
)
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.task_registry import Task

from ._geak_helpers import resume_pending, set_resume_pending


# ── #3: same-harness (2b) revalidation decision ──────────────────────────────


#: What the report mapper stamps on every AgentX round it accepts as evidence.
_AGENTX_EVIDENCE = {"valid_measurement": True, "diagnostic_only": False, "workload_identity": "agentx-workload"}


@pytest.mark.parametrize(
    ("measured", "baseline", "got_hash", "expected_hash", "current_best", "confirmed"),
    [
        pytest.param(115.0, 100.0, "abc", "abc", None, True, id="identity-and-engagement-hold"),
        pytest.param(115.0, 100.0, "WRONG", "abc", None, False, id="config-identity-mismatch"),
        pytest.param(101.0, 100.0, "abc", "abc", None, False, id="win-collapsed-to-baseline"),
        pytest.param(115.0, 100.0, "", "", None, True, id="no-expected-hash-skips-identity"),
        pytest.param(9623.0, 7380.7, "abc", "abc", 10067.9, False, id="not-beating-current-best"),
        pytest.param(10500.0, 7380.7, "abc", "abc", 10067.9, True, id="beating-current-best"),
        pytest.param(0.0, 100.0, "abc", "abc", None, False, id="no-measurement"),
        pytest.param(115.0, 0.0, "abc", "abc", None, False, id="no-baseline"),
        pytest.param(None, 100.0, "abc", "abc", None, False, id="unmeasured-axis"),
    ],
)
def test_a_rebench_confirms_only_its_own_engaged_config(
    measured, baseline, got_hash, expected_hash, current_best, confirmed
) -> None:
    assert (
        _geak_rebench_confirms(
            measured=measured,
            baseline=baseline,
            got_hash=got_hash,
            expected_hash=expected_hash,
            current_best=current_best,
        )
        is confirmed
    )


def test_normalize_geak_overlay_dir_picks_overlay_subdir(tmp_path: Path) -> None:
    final = tmp_path / "final"
    (final / "overlay").mkdir(parents=True)
    assert _normalize_geak_overlay_dir(str(final)) == str(final / "overlay")


# ── Shared Coordinator fixture ───────────────────────────────────────────────


def _coord(tmp_path: Path, *, baseline: float, best_tput: float) -> Coordinator:
    coord = Coordinator.__new__(Coordinator)
    coord.session_dir = tmp_path
    coord.bus = SimpleNamespace(append_and_seq=AsyncMock(), record_observation=AsyncMock())
    coord.shared_state = SharedState(
        baseline_tput=baseline,
        current_best={"action": "explore", "tput": best_tput},
        model_path="/models/gemma",
        gpu_type="mi300x",
        isl=1024,
        osl=1024,
        conc=64,
    )
    return coord


def _agentx_rebench_coord(tmp_path: Path) -> Coordinator:
    coord = _coord(tmp_path, baseline=100.0, best_tput=150.0)
    state = coord.shared_state
    state.benchmark_mode = "agentx"
    state.framework = "vllm"
    state.baseline_perf = {
        "output_throughput": 100.0,
        "total_throughput": 500.0,
        "e2e_norm_intvty_p90": 5.0,
        "e2e_norm_intvty_p50": 5.0,
        "duration_seconds": 900.0,
        "request_error_rate": 0.0,
        **_AGENTX_EVIDENCE,
    }
    state.current_best.update(
        {
            "input_throughput": 450.0,
            "total_throughput": 600.0,
            "e2e_norm_intvty_p90": 6.0,
            "e2e_norm_intvty_p50": 6.0,
            "duration_seconds": 900.0,
            "request_error_rate": 0.0,
            **_AGENTX_EVIDENCE,
        }
    )
    state.optimization_stack = [{"action": "explore", "variant_name": "prior-winner", "tput": 150.0}]
    state.cumulative_gain = 20.0
    state.cumulative_gain_validated = 20.0
    state.cumulative_gain_validated_stack_len = 1
    state.cumulative_gain_validated_ts = "2026-09-08T00:00:00Z"
    set_resume_pending(state, True)
    state.geak_pending = {"status": "awaiting_rebench", "revalidation_task_id": "reval-1"}
    state.geak_result = {
        "status": "ok",
        "throughput_speedup": 2.0,
        "accepted_config": {"flags": "--max-num-batched-tokens 4096", "env": ""},
        "validated_regimes": [{"isl": 1024, "osl": 1024, "conc": 64}],
        # Proposal measurements must never fill missing canonical rebench axes.
        "input_throughput": 9999.0,
        "total_throughput": 10000.0,
        "e2e_norm_intvty_p90": 99.0,
        "e2e_norm_intvty_p50": 99.0,
        "duration_seconds": 900.0,
        "request_error_rate": 0.0,
        **_AGENTX_EVIDENCE,
    }
    return coord


@pytest.mark.asyncio
@pytest.mark.parametrize("measurement_location", ["flat", "bench_result", "measurement"])
@pytest.mark.parametrize(
    "case",
    [
        "positive",
        "output_drop",
        "missing_axes",
        "missing_output",
        "identity_mismatch",
        "lift_refused",
    ],
)
async def test_agentx_2b_uses_current_canonical_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, measurement_location: str
) -> None:
    monkeypatch.delenv("HYPERLOOM_BENCHMARK_CONFIG", raising=False)
    monkeypatch.delenv("HYPERLOOM_PERF_METRIC", raising=False)
    coord = _agentx_rebench_coord(tmp_path)
    state = coord.shared_state
    before_best = dict(state.current_best)
    before_stack = list(state.optimization_stack)
    before_proposal = dict(state.geak_result)
    measured = 140.0 if case == "output_drop" else 200.0
    measurement = {
        "fingerprint": "drifted" if case == "identity_mismatch" else "accepted",
        "tput": measured,
        "input_throughput": 800.0 - measured,
        "total_throughput": 800.0,
        "e2e_norm_intvty_p90": 8.0,
        "e2e_norm_intvty_p50": 8.0,
        "duration_seconds": 900.0,
        "request_error_rate": 0.0,
        **_AGENTX_EVIDENCE,
    }
    if case == "missing_axes":
        measurement.pop("e2e_norm_intvty_p90")
    elif case == "missing_output":
        measured = None
        measurement.pop("tput")
    elif case == "lift_refused":
        monkeypatch.setattr(coord.phase_kernel, "promote_geak_from_candidate", lambda *_args, **_kwargs: False)

    variant = measurement
    if measurement_location != "flat":
        variant = {
            "fingerprint": measurement.pop("fingerprint"),
            measurement_location: measurement,
            "total_throughput": 10000.0,
            "e2e_norm_intvty_p90": 99.0,
            "e2e_norm_intvty_p50": 99.0,
            "duration_seconds": 900.0,
            "request_error_rate": 0.0,
            **_AGENTX_EVIDENCE,
        }
    result = {"status": "succeeded", "output_throughput": measured, "best_variant": variant, "winners": []}
    await coord.writeback.promote_to_shared_state("explore", result, task=_revalidate_task(expected_hash="accepted"))

    assert not state.geak_pending
    # Output throughput guards nothing, so ``output_drop`` promotes like ``positive``.
    if case in {"positive", "output_drop"}:
        assert state.current_best["tput"] == measured
        assert state.current_best["input_throughput"] == 800.0 - measured
        assert state.current_best["total_throughput"] == 800.0
        assert state.current_best["e2e_norm_intvty_p90"] == 8.0
        assert state.current_best_measurement["tput"] == measured
        assert state.cumulative_gain_validated == pytest.approx(60.0)
        assert state.cumulative_gain_validated_stack_len == 2
        assert resume_pending(state) is False
    else:
        assert state.current_best == before_best
        assert state.optimization_stack == before_stack
        assert state.cumulative_gain == 20.0
        assert state.cumulative_gain_validated == 20.0
        assert state.cumulative_gain_validated_stack_len == 1
        assert state.cumulative_gain_validated_ts == "2026-09-08T00:00:00Z"
        assert resume_pending(state) is True
        if case == "missing_output":
            assert state.geak_result["revalidation_status"] == "failed"
            assert state.geak_result["revalidation_error_class"] == "rebench_no_measurement"
            assert result["status"] == "failed"
        else:
            assert state.geak_result["revalidation_status"] == "no_promote"
            assert result["status"] == "no_promote"
    assert {key: state.geak_result[key] for key in before_proposal} == before_proposal


# ── 2b: validated is stamped ONLY from the same-harness (orchestrator) rebench ─


def _revalidate_task(*, expected_hash: str, recipe_generation: int | None = None) -> Task:
    params: dict = {
        "source": "stack_revalidate",
        "geak_fallback": True,
        "expected_cfg_hash": expected_hash,
    }
    if recipe_generation is not None:
        params["recipe_generation"] = recipe_generation
    return Task(
        task_id="reval-1",
        kind="explore",
        state="succeeded",
        params=params,
        idempotency_key="reval-1",
    )


# ── Rebench-first: candidate recorded, headline deferred to measured rebench ──


def _journey_with_validated_keeps(tmp_path: Path, ratios: list[float]) -> str:
    """Write a journey whose KEEPs each carry a validated ``(base,new)`` pair.

    Those KEEPs land in the per-KERNEL ledger. They are deliberately NOT part
    of the attribution total, which is summed from the stack ledger alone.
    """
    path = tmp_path / "kernel_journey.json"
    path.write_text(
        json.dumps(
            {
                "kernels": [
                    {
                        "kernel_id": f"k{i}",
                        "e2e": {
                            "kernel_id": f"k{i}",
                            "integrated": True,
                            "validated": True,
                            "decision": "KEEP",
                            "base_tput": 1000.0,
                            "new_tput": 1000.0 * r,
                            "e2e_gain_pct": (r - 1.0) * 100.0,
                        },
                    }
                    for i, r in enumerate(ratios)
                ]
            }
        ),
        encoding="utf-8",
    )
    return str(path)


# ── 2b material guard: same-config rebench noise must not stamp kernel gain ───


def test_2b_empty_geak_result_is_not_measured(tmp_path: Path) -> None:
    """A lost or never-populated GEAK result has nothing to measure."""
    coord = _coord(tmp_path, baseline=8668.5946, best_tput=8900.0)
    coord.shared_state.geak_result = {}

    assert coord.writeback.geak_rebench_params(reason="geak_e2e_win") == {
        "skipped": True,
        "reason": "geak_no_material",
    }


# ── artifact helper unit boundaries ──────────────────────────────────────────


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"accepted_kernels": ["", "  "]}, False),
        ({"accepted_kernels": ["fused_rope"]}, True),
        ({"accepted_heads": ["attention"]}, True),
        ({"final_overlay": "   "}, False),
        ({"final_patch": "/geak/final.patch"}, True),
    ],
)
def test_geak_result_has_artifact_boundaries(result, expected) -> None:
    assert _geak_result_has_artifact(result) is expected


# ── B5: a stack entry may only name kernels the overlay was proven to carry ──
