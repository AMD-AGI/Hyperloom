# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The grading chokepoint reads candidate and reference off ONE axis, interactivity under AgentX."""

from __future__ import annotations


import pytest

from hyperloom.common.perf_metric import (
    DECODE_SPEED_P50,
    GRADED_DURATION,
    GRADED_ERROR_RATE,
    GRADED_INTVTY_P50,
    TPOT_P50_MS,
    graded_axes_of,
    perf_snapshot_from_mapping,
)


# A measured AgentX round: prefill dominates, so the two axes cannot be confused.
# e2e_norm_intvty_p90 is P10 of per-request OSL/E2EL_s (the slow-tail users).
_ANCHOR = {
    "tput": 183.44,
    "input_throughput": 25801.36,
    "output_throughput": 183.44,
    "total_throughput": 25984.80,
    "e2e_norm_intvty_p90": 22.56,
    "e2e_norm_intvty_p50": 56.55,
    "duration_seconds": 924.98,
    "request_error_rate": 0.0,
}


class _State:
    """Minimal SharedState double: the attributes the resolvers read."""

    def __init__(
        self,
        *,
        current_best=None,
        baseline_perf=None,
        baseline_tput=0.0,
        framework="vllm",
        benchmark_mode="",
    ):
        self.current_best = current_best if current_best is not None else {}
        self.baseline_perf = baseline_perf if baseline_perf is not None else {}
        self.baseline_tput = baseline_tput
        self.framework = framework
        self.benchmark_mode = benchmark_mode


def _agentx(monkeypatch, native_benchmark) -> None:
    monkeypatch.delenv("HYPERLOOM_PERF_METRIC", raising=False)
    monkeypatch.setenv("HYPERLOOM_BENCHMARK_CONFIG", str(native_benchmark))


def _synthetic(monkeypatch) -> None:
    monkeypatch.delenv("HYPERLOOM_PERF_METRIC", raising=False)
    monkeypatch.delenv("HYPERLOOM_BENCHMARK_CONFIG", raising=False)


def _full_measurement(
    *,
    total: float,
    output: float,
    intvty: float,
    intvty_p50: float | None = None,
    duration: float | None = None,
    error_rate: float = 0.0,
) -> dict:
    # The median tracks the slow tail unless a case overrides it, so a round that moved interactivity moves both.
    scaled = _ANCHOR["e2e_norm_intvty_p50"] * intvty / _ANCHOR["e2e_norm_intvty_p90"]
    return {
        "output_throughput": output,
        "input_throughput": total - output,
        "total_token_throughput": total,
        "e2e_norm_intvty_p90": intvty,
        "e2e_norm_intvty_p50": scaled if intvty_p50 is None else intvty_p50,
        "duration_seconds": _ANCHOR["duration_seconds"] if duration is None else duration,
        "request_error_rate": error_rate,
    }


# --- both sides, one axis ---


def _with_decode_speed(source: dict, decode_speed: float | None) -> dict:
    return dict(source) if decode_speed is None else {**source, TPOT_P50_MS: 1000.0 / decode_speed}


def test_snapshot_derives_the_decode_speed_from_the_tpot():
    assert perf_snapshot_from_mapping({**_ANCHOR, TPOT_P50_MS: 20.0})[DECODE_SPEED_P50] == pytest.approx(50.0)
    assert DECODE_SPEED_P50 not in perf_snapshot_from_mapping({**_ANCHOR, TPOT_P50_MS: 0.0})


# --- the interactivity constraint travels with the objective ---


# --- grading against the session baseline ---


# --- the native integrate lane reads the same chokepoint ---


# --- the anchor chokepoint stays on the output axis ---


# --- a KEEP must not strip the axes off the anchor ---


def test_graded_axes_of_omits_what_was_not_measured():
    assert graded_axes_of({"output_throughput": 190.0}) == {}
    assert graded_axes_of({"total_token_throughput": 26500.0}) == {"total_throughput": 26500.0}
    assert graded_axes_of(None) == {}


# --- the persisted marker reaches the chokepoint ---


# --- what a baseline promotion leaves for the next comparison ---


# Comparability inputs ride the same snapshot as the graded axes, so an anchor carries what the gates read.
_COMPARABILITY = {
    GRADED_INTVTY_P50: 56.55,
    GRADED_DURATION: 924.98,
    GRADED_ERROR_RATE: 0.0,
}


def test_snapshot_carries_the_comparability_inputs():
    """P50, duration and error rate travel with the graded axes so an anchor can be read for them."""
    snap = perf_snapshot_from_mapping({**_ANCHOR, **_COMPARABILITY})
    assert snap is not None
    assert snap[GRADED_INTVTY_P50] == 56.55
    assert snap[GRADED_DURATION] == 924.98
    assert snap[GRADED_ERROR_RATE] == 0.0


def test_snapshot_keeps_a_zero_error_rate():
    """Zero is a measured flawless run, not a missing reading; dropping it would fail the gate on a perfect round."""
    snap = perf_snapshot_from_mapping({**_ANCHOR, GRADED_ERROR_RATE: 0.0})
    assert snap is not None
    assert GRADED_ERROR_RATE in snap
    assert snap[GRADED_ERROR_RATE] == 0.0


def test_snapshot_omits_an_unreported_error_rate():
    """Absent stays absent: a round that reported no rate must not read as a flawless one."""
    snap = perf_snapshot_from_mapping({**_ANCHOR, GRADED_ERROR_RATE: None})
    assert snap is not None
    assert GRADED_ERROR_RATE not in snap


def test_graded_axes_stamp_the_comparability_inputs_onto_a_winner():
    """A KEEP's current_best becomes the next anchor, so it must carry what the next round compares against."""
    axes = graded_axes_of({**_ANCHOR, **_COMPARABILITY})
    assert axes[GRADED_INTVTY_P50] == 56.55
    assert axes[GRADED_DURATION] == 924.98
    assert axes[GRADED_ERROR_RATE] == 0.0


def test_the_mlperf_backend_grades_on_output(monkeypatch):
    """The harness has no per-request interactivity series, so asking for it would degrade every round."""
    from hyperloom.common.perf_metric import INTVTY_V1, intvty_grading_enabled

    monkeypatch.setenv("HYPERLOOM_AGENTIC_BACKEND", "mlperf")
    monkeypatch.setenv("HYPERLOOM_PERF_METRIC", INTVTY_V1)
    assert intvty_grading_enabled(benchmark_mode="agentx") is False
