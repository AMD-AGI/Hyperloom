# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The grading chokepoint reads candidate and reference off ONE axis, interactivity under AgentX."""

from __future__ import annotations

import json
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from hyperloom.common.perf_metric import (
    DECODE_SPEED_P50,
    GRADED_DURATION,
    GRADED_ERROR_RATE,
    GRADED_INTVTY_P50,
    GRADED_INTVTY_P50_CHECKPOINT,
    GRADED_OUTPUT,
    GRADED_REQUESTS_TOTAL,
    GRADED_UNSERVED_REQUESTS,
    TPOT_P50_MS,
    VERDICT_KEEP,
    VERDICT_REVERT,
    graded_axes_of,
    perf_snapshot_from_mapping,
    resolve_grading_anchor_perf,
)
from inference_suite.contracts import LaunchDelta, RunLayout
from inference_suite.tests.test_compose import _launch as _compose_launch
from hyperloom.orchestrator.state.shared_state import (
    resolve_graded_comparison,
    resolve_grading_anchor_tput,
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


def test_agentx_reads_both_sides_on_the_intvty_axis(native_benchmark, monkeypatch):
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(
        state, _full_measurement(total=26500.0, output=190.0, intvty=24.0), keep_threshold_pct=2.0
    )

    assert graded.objective == GRADED_INTVTY_P50
    assert graded.candidate == pytest.approx(_ANCHOR["e2e_norm_intvty_p50"] * 24.0 / 22.56)
    assert graded.reference == pytest.approx(_ANCHOR["e2e_norm_intvty_p50"])
    assert graded.degrade_reason == ""


def test_agentx_keep_verdict_when_intvty_clears_threshold(native_benchmark, monkeypatch):
    """A candidate that improves the median past the bar with both guards in band is KEEP."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    # +10% interactivity, same tput
    graded = resolve_graded_comparison(
        state, _full_measurement(total=25984.0, output=183.0, intvty=24.8), keep_threshold_pct=2.0
    )
    assert graded.verdict == VERDICT_KEEP
    assert graded.refused_by == ""


def test_agentx_revert_when_both_axes_worse(native_benchmark, monkeypatch):
    """Both interactivity AND tput regressed beyond the noise band -> REVERT, naming every gate that failed."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(
        state, _full_measurement(total=20000.0, output=130.0, intvty=15.0), keep_threshold_pct=2.0
    )
    assert graded.verdict == VERDICT_REVERT
    assert graded.refused_by == "p50_gain_below_threshold,p90_regressed,total_regressed"


def test_agentx_revert_when_median_gain_is_below_threshold(native_benchmark, monkeypatch):
    """A median gain the guards tolerate is still short of the bar, and short of the bar is REVERT."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    # +1% median, well inside both guard bands.
    graded = resolve_graded_comparison(
        state, _full_measurement(total=25984.0, output=183.0, intvty=22.79), keep_threshold_pct=2.0
    )
    assert graded.verdict == VERDICT_REVERT
    assert graded.refused_by == "p50_gain_below_threshold"


def test_agentx_revert_when_the_slow_tail_guard_fails(native_benchmark, monkeypatch):
    """The median can rise while the slow tail collapses; the guard is what catches it."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=25984.0, output=183.0, intvty=20.0, intvty_p50=62.0),
        keep_threshold_pct=2.0,
    )
    assert graded.verdict == VERDICT_REVERT
    assert graded.refused_by == "p90_regressed"


def test_agentx_keeps_a_median_gain_on_the_shared_two_percent_bar(native_benchmark, monkeypatch):
    """+2.5% on the median clears the bar single-lineage and MB share."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=25984.0, output=183.0, intvty=22.56, intvty_p50=_ANCHOR["e2e_norm_intvty_p50"] * 1.025),
        keep_threshold_pct=2.0,
    )
    assert graded.verdict == VERDICT_KEEP
    assert graded.refused_by == ""


def test_agentx_an_output_drop_alone_does_not_refuse(native_benchmark, monkeypatch):
    """Output throughput follows the window's output-length mix, so it is recorded, not guarded."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=25984.0, output=150.0, intvty=24.0),
        keep_threshold_pct=2.0,
    )
    assert graded.verdict == VERDICT_KEEP
    assert graded.refused_by == ""


def test_agentx_revert_when_the_total_guard_fails(native_benchmark, monkeypatch):
    """A median win bought by dropping total token throughput past the band is not a win."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=_ANCHOR["total_throughput"] * 0.94, output=183.0, intvty=24.0),
        keep_threshold_pct=2.0,
    )
    assert graded.verdict == VERDICT_REVERT
    assert graded.refused_by == "total_regressed"


@pytest.mark.parametrize(
    ("slower_pct", "verdict", "refused_by"), [(6.0, VERDICT_REVERT, "decode_speed_regressed"), (4.0, VERDICT_KEEP, "")]
)
def test_agentx_holds_each_user_s_decode_speed_within_the_band(
    native_benchmark, monkeypatch, slower_pct, verdict, refused_by
):
    """A median win bought with slower decode, a faster first token paying for it, is not a win past the band."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best={**_ANCHOR, TPOT_P50_MS: 20.0}, baseline_tput=180.0)
    candidate = {
        **_full_measurement(total=25984.0, output=183.0, intvty=24.0),
        TPOT_P50_MS: 20.0 / (1.0 - slower_pct / 100.0),
    }
    graded = resolve_graded_comparison(state, candidate, keep_threshold_pct=2.0)
    assert (graded.verdict, graded.refused_by) == (verdict, refused_by)


@pytest.mark.parametrize(("anchor_tpot", "candidate_tpot"), [(20.0, None), (None, 20.0)], ids=["candidate", "anchor"])
def test_agentx_a_side_without_a_tpot_breaks_the_decode_speed_guard(
    native_benchmark, monkeypatch, anchor_tpot, candidate_tpot
):
    """Neither side's missing decode speed reads as 0.0, which the band would let pass."""
    _agentx(monkeypatch, native_benchmark)
    anchor = _ANCHOR if anchor_tpot is None else {**_ANCHOR, TPOT_P50_MS: anchor_tpot}
    state = _State(current_best=anchor, baseline_tput=180.0)
    candidate = _full_measurement(total=25984.0, output=183.0, intvty=24.0)
    if candidate_tpot is not None:
        candidate = {**candidate, TPOT_P50_MS: candidate_tpot}
    graded = resolve_graded_comparison(state, candidate, keep_threshold_pct=2.0)
    assert (graded.verdict, graded.refused_by) == (VERDICT_REVERT, "decode_speed_regressed")


def _with_decode_speed(source: dict, decode_speed: float | None) -> dict:
    return dict(source) if decode_speed is None else {**source, TPOT_P50_MS: 1000.0 / decode_speed}


@pytest.mark.parametrize(
    ("baseline_speed", "candidate_speed", "verdict", "refused_by"),
    [
        (50.0, 47.0, VERDICT_REVERT, "decode_speed_below_root"),
        (50.0, 48.0, VERDICT_KEEP, ""),
        (None, 47.0, VERDICT_REVERT, "decode_speed_below_root"),
    ],
    ids=["6pct-below", "4pct-below", "baseline-without-tpot"],
)
def test_agentx_holds_decode_speed_within_a_fixed_floor_of_the_baseline(
    native_benchmark, monkeypatch, baseline_speed, candidate_speed, verdict, refused_by
):
    """The parent already slipped 5% from the baseline; a step inside the band of it still owes the baseline's floor,
    which the band does not widen."""
    _agentx(monkeypatch, native_benchmark)
    monkeypatch.setenv("HYPERLOOM_PERF_NOISE_PCT", "8")
    state = _State(
        current_best=_with_decode_speed(_ANCHOR, 47.5),
        baseline_perf=_with_decode_speed(_ANCHOR, baseline_speed),
        baseline_tput=180.0,
    )
    candidate = _with_decode_speed(_full_measurement(total=25984.0, output=183.0, intvty=24.0), candidate_speed)
    graded = resolve_graded_comparison(state, candidate, keep_threshold_pct=2.0)
    assert (graded.verdict, graded.refused_by) == (verdict, refused_by)


def test_agentx_without_a_decode_speed_on_either_side_holds_nothing_to_the_baseline(native_benchmark, monkeypatch):
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_perf=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(
        state, _full_measurement(total=25984.0, output=183.0, intvty=24.0), keep_threshold_pct=2.0
    )
    assert (graded.verdict, graded.refused_by) == (VERDICT_KEEP, "")


def test_snapshot_derives_the_decode_speed_from_the_tpot():
    assert perf_snapshot_from_mapping({**_ANCHOR, TPOT_P50_MS: 20.0})[DECODE_SPEED_P50] == pytest.approx(50.0)
    assert DECODE_SPEED_P50 not in perf_snapshot_from_mapping({**_ANCHOR, TPOT_P50_MS: 0.0})


def test_a_degraded_pair_never_reports_a_keep_verdict(native_benchmark, monkeypatch):
    """The resolver chokepoint must not emit KEEP on a substitute output axis."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(state, {"output_throughput": 190.0})
    assert graded.degrade_reason == "candidate_axes_missing"
    assert graded.comparable is False
    assert graded.verdict == VERDICT_REVERT


@pytest.mark.parametrize(
    "missing_axes",
    [
        pytest.param(("input_throughput", "total_token_throughput"), id="tput"),
        pytest.param(("e2e_norm_intvty_p90",), id="intvty"),
        pytest.param(("input_throughput", "total_token_throughput", "e2e_norm_intvty_p90"), id="both"),
    ],
)
def test_a_candidate_without_the_graded_axes_degrades_both_sides_together(native_benchmark, monkeypatch, missing_axes):
    """Degrading one side alone would grade an output figure against interactivity.

    Either axis going missing degrades the pair: the verdict is 2-D, so a candidate that can supply only one of them
    cannot be placed on the frontier at all.
    """
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    measurement = _full_measurement(total=26500.0, output=190.0, intvty=24.0)
    for axis in missing_axes:
        measurement.pop(axis)
    graded = resolve_graded_comparison(state, measurement)

    assert graded.objective == GRADED_OUTPUT
    assert graded.candidate == pytest.approx(190.0)
    assert graded.reference == pytest.approx(_ANCHOR["output_throughput"])
    assert graded.degrade_reason == "candidate_axes_missing"
    assert graded.comparable is False
    assert graded.verdict == VERDICT_REVERT


@pytest.mark.parametrize(
    "missing_axes",
    [
        pytest.param(("input_throughput", "total_throughput"), id="tput"),
        pytest.param(("e2e_norm_intvty_p90",), id="intvty"),
        pytest.param(("input_throughput", "total_throughput", "e2e_norm_intvty_p90"), id="both"),
    ],
)
def test_an_anchor_without_the_graded_axes_degrades_both_sides_together(native_benchmark, monkeypatch, missing_axes):
    """A ``current_best`` missing an axis must degrade, not fall through to a complete ``baseline_perf``.

    Falling through would anchor the candidate against a recipe it was never measured on, which reads as a win or a
    loss that no measurement supports.
    """
    _agentx(monkeypatch, native_benchmark)
    anchor = dict(_ANCHOR)
    for axis in missing_axes:
        anchor.pop(axis)
    state = _State(current_best=anchor, baseline_perf=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(state, _full_measurement(total=26500.0, output=190.0, intvty=24.0))

    assert graded.objective == GRADED_OUTPUT
    assert graded.candidate == pytest.approx(190.0)
    assert graded.reference == pytest.approx(183.44)
    assert graded.degrade_reason == "current_best_axes_missing"
    assert graded.comparable is False
    assert graded.verdict == VERDICT_REVERT


def test_a_synthetic_run_grades_output_against_output(monkeypatch):
    _synthetic(monkeypatch)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(state, _full_measurement(total=26500.0, output=190.0, intvty=24.0))

    assert graded.objective == GRADED_OUTPUT
    assert graded.candidate == pytest.approx(190.0)
    assert graded.reference == pytest.approx(_ANCHOR["output_throughput"])
    assert graded.degrade_reason == ""
    assert graded.comparable is True


@pytest.mark.parametrize("mode", ["explicit-output", "synthetic", "scriptable"])
def test_output_only_measurements_are_comparable_when_intvty_is_not_requested(native_benchmark, monkeypatch, mode):
    """An output-only measurement is not a degraded pair when nobody asked for the interactivity axis.

    ``degrade_reason`` names a session that wanted interactivity and could not have it. A session that never asked
    must not report one, or every synthetic run would read as failing closed.
    """
    _agentx(monkeypatch, native_benchmark)
    if mode == "explicit-output":
        monkeypatch.setenv("HYPERLOOM_PERF_METRIC", "output_throughput")
    elif mode == "synthetic":
        _synthetic(monkeypatch)
    state = _State(current_best={"tput": 100.0}, framework="xdit" if mode == "scriptable" else "vllm")

    graded = resolve_graded_comparison(state, {"output_throughput": 200.0})

    assert graded.objective == GRADED_OUTPUT
    assert graded.candidate == 200.0
    assert graded.reference == 100.0
    assert graded.degrade_reason == ""
    assert graded.comparable is True


def test_a_scriptable_framework_keeps_output_grading_under_agentx(monkeypatch, native_benchmark):
    """A scriptable framework reports an image-quality gate, not a total axis."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0, framework="xdit")
    graded = resolve_graded_comparison(state, _full_measurement(total=26500.0, output=190.0, intvty=24.0))

    assert graded.objective == GRADED_OUTPUT


# --- the interactivity constraint travels with the objective ---


def test_an_interactivity_regression_bought_with_throughput_is_revert(native_benchmark, monkeypatch):
    """Buying total throughput with interactivity no longer earns a middle verdict."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(
        state, _full_measurement(total=40000.0, output=190.0, intvty=10.0), keep_threshold_pct=2.0
    )

    assert graded.graded_on_intvty
    assert graded.verdict == VERDICT_REVERT


def test_both_axes_worse_is_revert(native_benchmark, monkeypatch):
    """Both interactivity AND throughput regress -> hard REVERT."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    # Both regress strongly beyond the 5% noise band
    graded = resolve_graded_comparison(
        state, _full_measurement(total=18000.0, output=100.0, intvty=10.0), keep_threshold_pct=2.0
    )
    assert graded.graded_on_intvty
    assert graded.verdict == VERDICT_REVERT


def test_a_collapsed_interactivity_does_not_block_a_synthetic_run(monkeypatch):
    """The interactivity axis belongs to the AgentX objective and only to it."""
    _synthetic(monkeypatch)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)
    graded = resolve_graded_comparison(state, _full_measurement(total=40000.0, output=190.0, intvty=1.0))

    assert graded.objective == GRADED_OUTPUT
    assert graded.verdict == VERDICT_KEEP


# --- grading against the session baseline ---


def test_cumulative_gain_reads_the_baseline_on_the_graded_axis(native_benchmark, monkeypatch):
    _agentx(monkeypatch, native_benchmark)
    state = _State(baseline_perf=_ANCHOR, baseline_tput=183.44)
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=26500.0, output=190.0, intvty=24.0),
        against_baseline=True,
    )

    assert graded.objective == GRADED_INTVTY_P50
    assert graded.reference == pytest.approx(_ANCHOR["e2e_norm_intvty_p50"])


def test_cumulative_gain_falls_back_to_baseline_tput_together(native_benchmark, monkeypatch):
    """A resumed session that never wrote ``baseline_perf`` still grades one axis."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(baseline_perf={}, baseline_tput=183.44)
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=26500.0, output=190.0, intvty=24.0),
        against_baseline=True,
    )

    assert graded.objective == GRADED_OUTPUT
    assert graded.candidate == pytest.approx(190.0)
    assert graded.reference == pytest.approx(183.44)
    assert graded.degrade_reason == "baseline_axes_missing"
    assert graded.comparable is False


# --- the native integrate lane reads the same chokepoint ---


@pytest.mark.parametrize("missing_from", ["candidate", "reference"])
@pytest.mark.parametrize("missing_axis", ["tput", "intvty"])
@pytest.mark.parametrize(
    "output,stack",
    [
        pytest.param(200.0, False, id="large-output-gain"),
        pytest.param(50.0, False, id="output-regression"),
        pytest.param(100.75, True, id="stack-output-gain"),
    ],
)
def test_native_performance_requires_requested_axes(
    native_benchmark, monkeypatch, missing_from, missing_axis, output, stack
):
    """A native integration that could not be graded on the requested axis fails closed.

    The output figure survives as a diagnostic, but neither a large output win nor a stacked layer's lowered
    threshold may turn it into a KEEP: nothing measured the axis the session is optimising.
    """
    from hyperloom.orchestrator.measurement.integrate_performance import assess_integrate_performance

    _agentx(monkeypatch, native_benchmark)
    anchor = {"tput": 100.0, **_full_measurement(total=1000.0, output=100.0, intvty=100.0)}
    state = _State(current_best=dict(anchor), baseline_perf=anchor, baseline_tput=100.0)
    state.current_best["action"] = "integrate" if stack else "baseline"
    state.optimization_stack = [{"action": "integrate"}] if stack else []
    measurement = _full_measurement(total=1100.0, output=output, intvty=100.0)
    incomplete = measurement if missing_from == "candidate" else state.current_best
    for axis in ("input_throughput", "total_token_throughput") if missing_axis == "tput" else ("e2e_norm_intvty_p90",):
        incomplete.pop(axis)

    performance = assess_integrate_performance(
        state,
        measurement,
        base_tput=100.0,
        keep_threshold_pct=1.0,
        stack_incremental_keep_threshold_pct=0.5,
    )

    assert performance.decision == "NEEDS_REVIEW"
    assert performance.stack_positive_keep is False
    assert performance.gain_pct == pytest.approx(output - 100.0)
    assert performance.stack_incremental_gain_pct == pytest.approx(output - 100.0)
    assert performance.graded.objective == GRADED_OUTPUT
    assert performance.graded.candidate == output
    assert performance.graded.reference == 100.0
    assert performance.graded.degrade_reason == (
        "candidate_axes_missing" if missing_from == "candidate" else "current_best_axes_missing"
    )


def test_native_performance_does_not_promote_a_recorded_point(native_benchmark, monkeypatch):
    """RECORDED is a different point on the frontier; the stack's lowered threshold must not promote it."""
    from hyperloom.orchestrator.measurement.integrate_performance import assess_integrate_performance

    _agentx(monkeypatch, native_benchmark)
    anchor = {"tput": 100.0, **_full_measurement(total=1000.0, output=100.0, intvty=100.0)}
    state = _State(current_best=dict(anchor), baseline_perf=anchor, baseline_tput=100.0)
    state.current_best["action"] = "integrate"
    state.optimization_stack = [{"action": "integrate"}]
    # +1% interactivity: above the caller's 0.5% stack threshold, below the AgentX 2% floor.
    performance = assess_integrate_performance(
        state,
        _full_measurement(total=1000.0, output=101.0, intvty=101.0),
        base_tput=100.0,
        keep_threshold_pct=0.5,
        stack_incremental_keep_threshold_pct=0.5,
    )

    assert performance.graded.verdict == VERDICT_REVERT
    assert performance.stack_positive_keep is False
    assert performance.decision == "REVERT"


# --- the anchor chokepoint stays on the output axis ---


@pytest.mark.parametrize("agentx", [True, False])
def test_the_anchor_chokepoint_is_the_output_axis_on_every_session(native_benchmark, monkeypatch, agentx):
    """It seeds ``base_tput``, backs the drift check, and answers the two objective resolvers, whose targets are operator-supplied output figures."""
    _agentx(monkeypatch, native_benchmark) if agentx else _synthetic(monkeypatch)
    state = _State(current_best=_ANCHOR, baseline_tput=180.0)

    assert resolve_grading_anchor_tput(state) == pytest.approx(_ANCHOR["tput"])


def test_the_anchor_falls_back_to_the_baseline_before_any_layer_lands(native_benchmark, monkeypatch):
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best={}, baseline_tput=180.0)

    assert resolve_grading_anchor_tput(state) == pytest.approx(180.0)


# --- a KEEP must not strip the axes off the anchor ---


def test_graded_axes_survive_a_winner_record(native_benchmark, monkeypatch):
    """The defect this guards: AgentX grading dies after the first KEEP, because ``current_best`` is the next
    round's anchor and a winner record carrying no graded axes writes an anchor with none.
    """
    _agentx(monkeypatch, native_benchmark)
    measurement = _full_measurement(total=26500.0, output=190.0, intvty=24.0)
    winner = {"name": "v", "tput": 190.0, **graded_axes_of(measurement)}

    graded = resolve_graded_comparison(_State(current_best=winner, baseline_tput=180.0), measurement)
    assert graded.objective == GRADED_INTVTY_P50
    assert graded.reference == pytest.approx(measurement["e2e_norm_intvty_p50"])


def test_graded_axes_of_omits_what_was_not_measured():
    assert graded_axes_of({"output_throughput": 190.0}) == {}
    assert graded_axes_of({"total_token_throughput": 26500.0}) == {"total_throughput": 26500.0}
    assert graded_axes_of(None) == {}


# --- the persisted marker reaches the chokepoint ---


def test_a_round_without_the_env_var_still_grades_on_intvty(monkeypatch):
    """A re-baseline or integrate round can be driven from a shell that never saw it; the seeded mode covers it."""
    _synthetic(monkeypatch)
    state = _State(current_best=dict(_ANCHOR), benchmark_mode="agentx")
    graded = resolve_graded_comparison(
        state, _full_measurement(total=27000.0, output=190.0, intvty=23.0), keep_threshold_pct=2.0
    )
    assert graded.objective == GRADED_INTVTY_P50
    assert graded.candidate == pytest.approx(_ANCHOR["e2e_norm_intvty_p50"] * 23.0 / 22.56)
    assert graded.reference == pytest.approx(_ANCHOR["e2e_norm_intvty_p50"])


def test_a_synthetic_session_is_untouched_by_the_marker_check(monkeypatch):
    _synthetic(monkeypatch)
    state = _State(current_best=dict(_ANCHOR))
    graded = resolve_graded_comparison(state, _full_measurement(total=27000.0, output=190.0, intvty=23.0))
    assert graded.objective == GRADED_OUTPUT
    assert graded.reference == pytest.approx(resolve_grading_anchor_tput(state))


# --- what a baseline promotion leaves for the next comparison ---


@pytest.fixture
def baseline_writer(native_benchmark, monkeypatch, tmp_path):
    from hyperloom.inference_optimizer.session.optimization_journal import Verdict
    from hyperloom.orchestrator.loop._promote_outcome import _PromoteOutcome

    from .conftest import make_coordinator

    _agentx(monkeypatch, native_benchmark)
    coord = make_coordinator(tmp_path, shared_state_overrides={"framework": "vllm", "benchmark_mode": "agentx"})
    writer = coord.writeback
    monkeypatch.setattr(writer, "drain_queued_baselines", AsyncMock())
    monkeypatch.setattr(writer, "_should_run_prelude_bootstrap", lambda: False)
    return writer, _PromoteOutcome(verdict=Verdict.RECORDED)


@pytest.mark.parametrize("baseline_enablement", [True, False], ids=["enablement", "validated-layer"])
async def test_baseline_perf_updates_without_resetting_the_stack(baseline_writer, tmp_path, baseline_enablement):
    """A re-baseline refreshes the graded anchor; it does not unwind the layers measured on top of it."""
    writer, outcome = baseline_writer
    state = writer.shared_state
    state.baseline_tput = 0.0 if baseline_enablement else _ANCHOR["tput"]
    state.baseline_perf = {} if baseline_enablement else dict(_ANCHOR)
    stack = [
        {
            "action": "integrate_patch",
            "baseline_enablement": baseline_enablement,
            "extra_server_args": "--enable-prefix-caching",
            "extra_envs": {"VLLM_USE_V1": "1"},
        }
    ]
    current_best = {
        "action": "integrate_patch",
        "tput": 210.0,
        "extra_server_args": "--enable-prefix-caching",
        "extra_envs": {"VLLM_USE_V1": "1"},
        "optimization_stack": deepcopy(stack),
        "measurement": {"tput": 210.0, "declared_launch_identity": "stack-identity"},
    }
    state.optimization_stack = deepcopy(stack)
    state.current_best = deepcopy(current_best)
    state.current_best_measurement = dict(current_best["measurement"])
    result = {
        **_full_measurement(total=26500.0, output=190.0, intvty=24.0),
        "materialized_config": str(tmp_path / "baseline.yaml"),
        "workspace": str(tmp_path / "baseline"),
    }

    await writer._promote_baseline(result, task=None, outcome=outcome)

    assert state.last_baseline["decision"] == "promoted"
    assert state.baseline_tput == 190.0
    assert state.baseline_config_path == result["materialized_config"]
    assert state.baseline_perf == {
        "e2e_norm_intvty_p90": 24.0,
        "e2e_norm_intvty_p50": pytest.approx(_ANCHOR["e2e_norm_intvty_p50"] * 24.0 / 22.56),
        "total_throughput": 26500.0,
        "input_throughput": 26310.0,
        "output_throughput": 190.0,
        "duration_seconds": _ANCHOR["duration_seconds"],
        "request_error_rate": 0.0,
    }
    assert state.optimization_stack == stack
    assert state.current_best == current_best
    assert state.current_best_measurement == current_best["measurement"]
    graded = resolve_graded_comparison(state, result, against_baseline=True)
    assert graded.objective == GRADED_INTVTY_P50
    assert graded.reference == pytest.approx(_ANCHOR["e2e_norm_intvty_p50"] * 24.0 / 22.56)


@pytest.mark.parametrize("stacked", [False, True])
async def test_rejected_baseline_preserves_the_entire_anchor(baseline_writer, tmp_path, stacked):
    """A rejected re-baseline must leave every ``baseline_*`` field alone, not just the throughput."""
    writer, outcome = baseline_writer
    state = writer.shared_state
    state.baseline_tput = _ANCHOR["tput"]
    state.baseline_perf = dict(_ANCHOR)
    state.baseline_config_path = str(tmp_path / "old.yaml")
    state.baseline_accuracy = 0.9
    state.baseline_workload_extra = {"workload_mode": "old"}
    state.baseline_runtime_sec = 60.0
    state.baseline_warm_runtime_sec = 40.0
    state.baseline_post_ready_runtime_sec = 20.0
    state.optimization_stack = [{"action": "integrate_patch"}] if stacked else []
    state.current_best = dict(_ANCHOR)
    state.current_best_measurement = {"declared_launch_identity": "old-identity"}
    prior_baseline = {key: deepcopy(value) for key, value in vars(state).items() if key.startswith("baseline_")}
    result = {
        **_full_measurement(total=30000.0, output=180.0, intvty=25.0),
        "materialized_config": str(tmp_path / "rejected.yaml"),
        "accuracy": 0.95,
        "subprocess_runtime_sec": 50.0,
        "measure_round_runtime_sec": 30.0,
        "post_ready_runtime_sec": 10.0,
    }

    await writer._promote_baseline(result, task=None, outcome=outcome)

    assert state.last_baseline["decision"] == "no_promote"
    assert {key: getattr(state, key) for key in prior_baseline} == prior_baseline
    assert state.current_best == _ANCHOR
    assert state.current_best_measurement == {"declared_launch_identity": "old-identity"}


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize(
    "missing_axes", [("e2e_norm_intvty_p90",), ("input_throughput", "total_token_throughput")], ids=["intvty", "tput"]
)
async def test_accepted_baseline_without_axes_clears_stale_perf(baseline_writer, tmp_path, stacked, missing_axes):
    """A promoted baseline that carries no graded axes must clear ``baseline_perf``, not keep the old one.

    Keeping it would grade the next candidate's interactivity against a recipe that is no longer the baseline.
    """
    writer, outcome = baseline_writer
    state = writer.shared_state
    old_config = tmp_path / "old.yaml"
    new_config = tmp_path / "new.yaml"
    old_config.write_text("benchmark:\n  envs:\n    EXTRA_VLLM_ARGS: --max-num-seqs 4\n", encoding="utf-8")
    new_config.write_text("benchmark:\n  envs:\n    EXTRA_VLLM_ARGS: --max-num-seqs 8\n", encoding="utf-8")
    state.baseline_tput = _ANCHOR["tput"]
    state.baseline_perf = dict(_ANCHOR)
    state.baseline_config_path = str(old_config)
    state.optimization_stack = [{"action": "integrate_patch"}] if stacked else []
    state.current_best = dict(_ANCHOR)
    for name, launch in (
        ("old-measurement", _compose_launch()),
        ("new-measurement", _compose_launch(user=LaunchDelta(args_add=("--tp", "4")))),
    ):
        RunLayout(tmp_path / name).root.mkdir()
        RunLayout(tmp_path / name).launch.write_text(json.dumps(launch.to_document()), encoding="utf-8")
    writer._stamp_current_best_measurement({"workspace": str(tmp_path / "old-measurement")})
    prior_best = deepcopy(state.current_best)
    result = {
        **_full_measurement(total=26500.0, output=190.0, intvty=24.0),
        "materialized_config": str(new_config),
        "workspace": str(tmp_path / "new-measurement"),
    }
    for axis in missing_axes:
        result.pop(axis)

    await writer._promote_baseline(result, task=None, outcome=outcome)

    assert state.last_baseline["decision"] == "promoted"
    assert state.baseline_tput == 190.0
    assert state.baseline_config_path == result["materialized_config"]
    assert state.baseline_perf == {}
    if stacked:
        assert state.optimization_stack == [{"action": "integrate_patch"}]
        assert state.current_best == prior_best
        assert state.current_best_measurement == prior_best["measurement"]
    else:
        assert state.current_best["tput"] == 190.0
        assert state.current_best_measurement["benchmark_workspace"] == result["workspace"]
        assert (
            state.current_best_measurement["declared_launch_identity"]
            != prior_best["measurement"]["declared_launch_identity"]
        )
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=27000.0, output=195.0, intvty=24.0),
        against_baseline=True,
    )
    assert graded.objective == GRADED_OUTPUT
    assert graded.reference == 190.0
    assert graded.degrade_reason == "baseline_axes_missing"


async def test_promoted_baseline_arms_the_agentx_checkpoint(baseline_writer, tmp_path, monkeypatch):
    """The anchor an explore round reads right after baseline promotion carries the checkpoint median."""
    from hyperloom.common.agentx_early_stop import EARLY_STOP_ENV
    from hyperloom.orchestrator.actions.executors.workload._agentx_checkpoint import AgentxCheckpoint, round_checkpoint

    monkeypatch.delenv(EARLY_STOP_ENV, raising=False)
    writer, outcome = baseline_writer
    result = {
        **_full_measurement(total=26500.0, output=190.0, intvty=24.0),
        GRADED_INTVTY_P50_CHECKPOINT: 55.0,
        "workspace": str(tmp_path / "baseline-measurement"),
    }

    await writer._promote_baseline(result, task=None, outcome=outcome)

    anchor, _ = resolve_grading_anchor_perf(writer.shared_state)
    assert writer.shared_state.last_baseline["decision"] == "promoted"
    assert round_checkpoint(anchor) == AgentxCheckpoint(55.0, enforce=True)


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


def test_agentx_revert_when_the_windows_differ(native_benchmark, monkeypatch):
    """A round that replayed a shorter slice of the corpus measured different work, so it cannot win."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=dict(_ANCHOR))
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=25984.0, output=183.0, intvty=24.8, duration=293.0),
        keep_threshold_pct=2.0,
    )
    assert graded.verdict == VERDICT_REVERT
    assert graded.refused_by == "duration_drift"


def test_agentx_keeps_when_the_window_drifts_inside_the_allowance(native_benchmark, monkeypatch):
    """Full rounds drift by a few percent; that is not a truncation."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=dict(_ANCHOR))
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=25984.0, output=183.0, intvty=24.8, duration=893.2),
        keep_threshold_pct=2.0,
    )
    assert graded.verdict == VERDICT_KEEP


def test_agentx_revert_when_more_requests_failed_than_the_anchor(native_benchmark, monkeypatch):
    """A rate that rose because requests dropped out is not an improvement."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best={**_ANCHOR, "request_error_rate": 1.0})
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=25984.0, output=183.0, intvty=24.8, error_rate=2.0),
        keep_threshold_pct=2.0,
    )
    assert graded.verdict == VERDICT_REVERT
    assert graded.refused_by == "extra_failed_requests"


def test_agentx_keeps_through_one_extra_failure_inside_the_slack(native_benchmark, monkeypatch):
    """One extra failure in a full round cannot carry the gain: it moves the median's rank by a fraction of a point."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=dict(_ANCHOR))
    graded = resolve_graded_comparison(
        state,
        _full_measurement(total=25984.0, output=183.0, intvty=24.8, error_rate=0.18),
        keep_threshold_pct=2.0,
    )
    assert graded.verdict == VERDICT_KEEP


@pytest.mark.parametrize(
    ("unserved", "verdict"),
    [(0.0, VERDICT_KEEP), (9.0, VERDICT_REVERT)],
    ids=["short-replies-only", "unserved-requests"],
)
def test_agentx_reverts_on_unserved_requests_not_on_short_replies(native_benchmark, monkeypatch, unserved, verdict):
    """A gain whose extra failures are all short replies keeps; one that left requests unserved does not."""
    _agentx(monkeypatch, native_benchmark)
    counts = {GRADED_UNSERVED_REQUESTS: 0.0, GRADED_REQUESTS_TOTAL: 1000.0}
    state = _State(current_best={**_ANCHOR, **counts})
    measurement = {
        **_full_measurement(total=25984.0, output=183.0, intvty=24.8, error_rate=5.0),
        **counts,
        GRADED_UNSERVED_REQUESTS: unserved,
    }
    graded = resolve_graded_comparison(state, measurement, keep_threshold_pct=2.0)
    assert graded.verdict == verdict
    assert graded.refused_by == ("" if verdict == VERDICT_KEEP else "extra_failed_requests")


def test_agentx_revert_when_a_comparability_input_is_unreported(native_benchmark, monkeypatch):
    """No evidence is not evidence of comparability: the gate fails closed."""
    _agentx(monkeypatch, native_benchmark)
    state = _State(current_best=dict(_ANCHOR))
    measurement = _full_measurement(total=25984.0, output=183.0, intvty=24.8)
    measurement.pop("duration_seconds")
    graded = resolve_graded_comparison(state, measurement, keep_threshold_pct=2.0)
    assert graded.verdict == VERDICT_REVERT
    assert graded.refused_by == "comparability_inputs_missing"


def test_the_mlperf_backend_grades_on_output(monkeypatch):
    """The harness has no per-request interactivity series, so asking for it would degrade every round."""
    from hyperloom.common.perf_metric import INTVTY_V1, intvty_grading_enabled

    monkeypatch.setenv("HYPERLOOM_AGENTIC_BACKEND", "mlperf")
    monkeypatch.setenv("HYPERLOOM_PERF_METRIC", INTVTY_V1)
    assert intvty_grading_enabled(benchmark_mode="agentx") is False
