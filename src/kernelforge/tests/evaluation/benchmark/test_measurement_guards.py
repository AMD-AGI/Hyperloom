# Copyright Advanced Micro Devices, Inc. All rights reserved.

"""Measurement guards: the KEEP margin, aggregate consistency, drift."""

from __future__ import annotations

from kernelforge.tests.workflows.forge_loop.iteration._iteration_loop import lane_agents

import asyncio
import json
import math
import statistics

import pytest

from kernelforge.workflows.forge_loop.bootstrap.errors import InvalidOptionValue
from kernelforge.workflows.forge_loop.bootstrap.run import _load_external_baseline
from kernelforge.workflows.forge_loop.memory import kb_warmstart as warmstart
from kernelforge.evaluation.benchmark.baseline import (
    BaselineReferenceError,
    check_baseline_against_reference,
)
from kernelforge.knowledge.kb_store.identity.run import LoopKernel
from kernelforge.workflows.forge_loop.campaign.run_state import (
    RunState,
)
from kernelforge.workflows.forge_loop.iteration import runner as runner_module
from kernelforge.workflows.forge_loop.iteration.runner import IterationResult
from kernelforge.evaluation.scoring import (
    KEEP_MEASUREMENT_COUNT,
    KEEP_MIN_MARGIN_FRACTION,
    SIGMA_REMEASURE_BATCH,
    SIGMA_REMEASURE_MAX_ROUNDS,
    attribute_sigma,
    keep_t_critical,
    measurement_sigma,
    passes_keep_threshold,
    required_keep_speedup,
    warm_start_improvement_flags,
)
from kernelforge.tests.workflows.forge_loop.iteration._iteration_loop import (
    _make_loop,
    _measurement_loop,
    _no_change_agent,
    _unused_supervisor,
)
from kernelforge.workflows.forge_loop.iteration import iteration_types
from kernelforge.tests.conftest import patch_iteration_name

# A modest speedup, well inside anything the loop has ever argued about.
MODEST_SPEEDUP = 5.72


# ── Guard 1: the noise-relative KEEP margin ───────────────────────────────────


def test_a_sigma_estimated_from_more_samples_is_charged_the_df_it_earned():
    """A re-measure buys degrees of freedom; charging df = 2 wastes what it bought."""
    assert keep_t_critical(3) > keep_t_critical(6) > keep_t_critical(9)
    # Between tabulated points, and below and above the table.
    assert keep_t_critical(8) == keep_t_critical(6)
    assert keep_t_critical(50) == keep_t_critical(9)
    assert keep_t_critical(1) == keep_t_critical(3)

    scores = [1.010, 1.014, 1.021]
    sigma = measurement_sigma(scores)
    nine = required_keep_speedup(1.0, scores, sigma=sigma, sigma_sample_size=9)
    three = required_keep_speedup(1.0, scores, sigma=sigma, sigma_sample_size=3)

    assert nine < three
    # The sample size changes the critical value only.
    assert nine - 1.0 == pytest.approx(keep_t_critical(9) * sigma / math.sqrt(len(scores)))


def test_an_unmeasured_spread_leaves_the_bar_at_the_floor():
    """A crashed bench reports no scores, and no scores is not zero noise."""
    assert measurement_sigma([]) is None
    assert required_keep_speedup(2.5, []) == pytest.approx(2.5 * (1.0 + KEEP_MIN_MARGIN_FRACTION))
    assert not passes_keep_threshold([], best_mean_case_speedup=2.5)


# The load-independent timing floor every case collapsed onto, and the one genuinely expensive case whose 1.1232 ms
# divided by that floor reads 714.60x.
TIMING_FLOOR_MS = 0.001572
EXPENSIVE_PRISTINE_MS = 1.1232


def _floored_case_times() -> tuple[dict[str, float], dict[str, float]]:
    """Pristine and candidate suites whose per-case mean reads 19.29x."""
    pristine = {"k001": EXPENSIVE_PRISTINE_MS}
    pristine.update({f"k{index:03d}": TIMING_FLOOR_MS for index in range(2, 40)})
    return pristine, dict.fromkeys(pristine, TIMING_FLOOR_MS)


def _try_prior_solution(monkeypatch, tmp_path, candidate: dict[str, float], pristine_bench: dict):
    """Trial a correct KB prior solution whose bench reads ``candidate`` per case against ``pristine_bench``."""
    monkeypatch.setattr(warmstart, "_apply_candidate_patch", lambda *_a, **_k: "")
    monkeypatch.setattr(warmstart, "_force_jit_rebuild", lambda *_a, **_k: None)
    monkeypatch.setattr(warmstart, "_correctness_once", lambda *_a, **_k: True)
    monkeypatch.setattr(
        warmstart,
        "_bench_once",
        lambda *_a, **_k: {
            "success": True,
            "median_ms": TIMING_FLOOR_MS,
            "case_times": dict(candidate),
            "unscored_cases": [],
        },
    )

    return warmstart._try_apply_candidate(
        {"solution_slug": "prior-solution"},
        warmstart._CandidateField(
            LoopKernel(kernel_path=str(tmp_path / "kernel.py"), kernel_backend="", workspace=str(tmp_path)),
            warmstart.WarmStartHarness(str(tmp_path / "driver.py"), snr_threshold=30.0),
            pristine_bench=pristine_bench,
            allowed_paths=None,
        ),
        pre_untracked=set(),
    )


# ── Guard 2: best_ms < baseline_ms invariant ──────────────────────────────────


def test_a_warm_start_that_gained_nothing_claims_nothing():
    """Adopting a prior solution that only matched pristine is not an improvement."""
    flags = warm_start_improvement_flags(
        pristine_ms=10.0,
        best_ms=10.0,
        mean_case_speedup=1.0,
    )

    assert flags["improved"] is False
    assert flags["total_improved"] is False
    assert flags["aggregate_regression"] == ""


def test_a_warm_start_without_a_pristine_aggregate_refuses_to_adopt(
    monkeypatch,
    tmp_path,
):
    """The aggregate gate must not go quiet when it has nothing to compare to."""
    pristine, _ = _floored_case_times()
    candidate = {case_id: baseline_ms / MODEST_SPEEDUP for case_id, baseline_ms in pristine.items()}
    discarded: list[str] = []
    monkeypatch.setattr(
        warmstart,
        "_git_discard_worktree",
        lambda workspace, **_k: discarded.append(str(workspace)),
    )

    trial = _try_prior_solution(monkeypatch, tmp_path, candidate, {"case_times": pristine})

    # Named apart from aggregate_regression: nothing was compared at all.
    assert trial.reject_reason == "pristine_aggregate_missing"
    assert trial.adoptable_ms is None
    assert trial.adoptable_mean_case_speedup is None
    assert trial.adoptable_bench is None
    # The suite still ran, so the record this candidate came from is still owed the amendment; only the adoption is
    # refused.
    assert trial.measured_mean_case_speedup == pytest.approx(MODEST_SPEEDUP)
    assert discarded == [str(tmp_path)]


# ── Guard 3: pristine baseline vs the task's shipped reference ────────────────


# The operator-facing name of the drift override.
DRIFT_TOLERANCE_ENV = "FORGE_BASELINE_DRIFT_TOLERANCE"


def _write_reference(workspace, cases: dict[str, float]) -> None:
    lines = ["test_cases:"]
    for case_id, ms in cases.items():
        lines.extend(
            [
                f"- test_case_id: {case_id}",
                f"  execution_time_ms: {ms!r}",
                "  shape:",
                "  - (64,8,128) bf16",
            ]
        )
    (workspace / "baseline_perf.yaml").write_text("\n".join(lines) + "\n")


def _write_partly_readable_reference(
    workspace,
    readable: dict[str, float],
    unreadable: list[str],
) -> None:
    """A reference where only ``readable`` carries the timing field."""
    lines = ["test_cases:"]
    for case_id, ms in readable.items():
        lines.extend(
            [
                f"- test_case_id: {case_id}",
                f"  execution_time_ms: {ms!r}",
            ]
        )
    for case_id in unreadable:
        lines.extend(
            [
                f"- test_case_id: {case_id}",
                "  execution_time_msec: 1.0",
            ]
        )
    (workspace / "baseline_perf.yaml").write_text("\n".join(lines) + "\n")


def test_a_fully_unreadable_reference_names_every_entry_it_lost(tmp_path):
    """Nothing left to compare is a no-op, and it must not read as a thin check."""
    _write_partly_readable_reference(tmp_path, {}, ["k001", "k002"])

    check = check_baseline_against_reference(str(tmp_path), {"k001": 1.0})

    assert "k001" in check.unverified_reason
    assert check.compared_case_count == 0


def test_only_a_measured_disagreement_stops_the_run(tmp_path):
    """The asymmetry this whole check turns on, pinned in one place."""
    _write_reference(tmp_path, {"case": 1.0})

    with pytest.raises(BaselineReferenceError):
        check_baseline_against_reference(str(tmp_path), {"case": 10.0})

    for workspace in (tmp_path / "absent", tmp_path / "empty", tmp_path / "other"):
        workspace.mkdir()
    (tmp_path / "empty" / "baseline_perf.yaml").write_text("test_cases: []\n")
    _write_reference(tmp_path / "other", {"a-case-nobody-measured": 1.0})

    assert all(
        check_baseline_against_reference(str(tmp_path / name), {"case": 1.0}).unverified_reason
        for name in ("absent", "empty", "other")
    )


def test_an_unreadable_drift_override_fails_instead_of_defaulting(
    tmp_path,
    monkeypatch,
):
    """An override that quietly does nothing is the failure mode being fixed."""
    _write_reference(tmp_path, {"case": 1.0})
    monkeypatch.setenv(DRIFT_TOLERANCE_ENV, "40%")

    with pytest.raises(BaselineReferenceError) as excinfo:
        check_baseline_against_reference(str(tmp_path), {"case": 1.0})

    assert DRIFT_TOLERANCE_ENV in str(excinfo.value)


def test_loop_startup_announces_a_widened_drift_tolerance(
    tmp_path,
    monkeypatch,
    capsys,
):
    """The escape hatch has to be as visible as the failure it suppresses."""
    loop, workspace = _make_loop(tmp_path, monkeypatch)
    _write_reference(workspace, {"case": 1.4})
    monkeypatch.setenv(DRIFT_TOLERANCE_ENV, "0.5")

    asyncio.run(loop.run(lane_agents(_no_change_agent, supervisor_fn=_unused_supervisor)))

    output = capsys.readouterr().out
    assert "drift tolerance widened to 50%" in output
    assert DRIFT_TOLERANCE_ENV in output


# ── Guard 5: which case set the bar ───────────────────────────────────────────

# The 2026-08 GQA campaign's pristine per-case baselines, from its run_state.json.
GQA_BASELINE = {
    "m3-decode-q61": 0.0871,
    "m3-prefill-b2-q8131p60": 0.716913,
    "m3-prefill-b2-q8073p60": 0.7232,
}
# A typical candidate on that suite: ~8.4x on the 10 us decode case, ~1.02x on the two prefills that carry 94% of the
# wall time.
GQA_CANDIDATE = {
    "m3-decode-q61": 0.010369,
    "m3-prefill-b2-q8131p60": 0.700000,
    "m3-prefill-b2-q8073p60": 0.706000,
}
# Median relative spreads decomposed from that run's archived measurement groups: 1.15% on the decode case against
# 0.30% and 0.33% on the prefills.
GQA_SPREAD = {
    "m3-decode-q61": 0.0115,
    "m3-prefill-b2-q8131p60": 0.0030,
    "m3-prefill-b2-q8073p60": 0.0033,
}


def _gqa_runs(scale: float = 1.0, *, level: float = 1.0) -> list[dict[str, float]]:
    """Three measurements of the GQA candidate at ``level`` times its spread."""
    return [
        {
            case_id: GQA_CANDIDATE[case_id] * scale * (1.0 + step * level * GQA_SPREAD[case_id])
            for case_id in GQA_CANDIDATE
        }
        for step in (-1.0, 0.0, 1.0)
    ]


# An incumbent inside the near-miss band of the default `_gqa_runs()` profile: the candidate's three scores mean
# 3.483106 and the measured sigma draws a bar of t * sigma / sqrt(3) = 0.057921 over the incumbent, so sigma decides
# the verdict only for 3.4252 < incumbent < 3.4814.
GQA_NEAR_MISS_INCUMBENT = 3.45


def _bench(runs: list[dict[str, float]]) -> dict:
    return {
        "success": True,
        "median_ms": statistics.fmean(sum(run.values()) for run in runs),
        "case_times": {case_id: statistics.fmean([run[case_id] for run in runs]) for case_id in runs[0]},
        "unscored_cases": [],
        "measurement_count": len(runs),
        "measurements": [{"success": True, "case_times": dict(run), "unscored_cases": []} for run in runs],
        "message": "three measurements",
    }


def _case_scores(runs: list[dict[str, float]], baseline: dict[str, float]) -> list[float]:
    return [sum(baseline[case_id] / run[case_id] for case_id in baseline) / len(baseline) for run in runs]


def _attributed_loop(monkeypatch, baseline, runs, extra_rounds=()):
    """A measurement loop whose re-measure rounds return ``extra_rounds`` in turn."""
    loop, calls = _measurement_loop(monkeypatch, _bench(runs))
    loop._baseline_case_times = dict(baseline)
    loop._best_case_times = dict(baseline)
    rounds = [list(extra) for extra in extra_rounds]

    async def fake_benchmark(_run, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return _bench(runs)
        if not rounds:
            return _bench(runs)
        return _bench(rounds[min(len(calls) - 2, len(rounds) - 1)])

    patch_iteration_name(monkeypatch, "measure_wallclock", fake_benchmark)
    return loop, calls


def _bench_line(capsys) -> str:
    return next(line for line in capsys.readouterr().out.splitlines() if "[bench] pristine-relative scores=" in line)


def test_a_cheap_dominant_case_is_re_measured_and_the_bar_comes_down(monkeypatch, capsys):
    """q61 held 87% of sigma on 5.7% of the wall time; six more runs settled it."""
    runs = _gqa_runs()
    quiet = _gqa_runs(level=0.02)
    loop, calls = _attributed_loop(monkeypatch, GQA_BASELINE, runs, [quiet, quiet])
    # An incumbent just under the candidate's weakest score: a candidate the re-measure is for, and the only kind that
    # pays for one.
    loop.best_mean_case_speedup = GQA_NEAR_MISS_INCUMBENT

    result = asyncio.run(loop.run_one_iteration(1))
    line = _bench_line(capsys)
    scores = _case_scores(runs, GQA_BASELINE)
    aggregate_bar = required_keep_speedup(GQA_NEAR_MISS_INCUMBENT, scores)

    assert len(calls) == 1 + SIGMA_REMEASURE_MAX_ROUNDS
    assert "sigma attributed to case 'm3-decode-q61'" in line
    assert f"bought {SIGMA_REMEASURE_MAX_ROUNDS} extra bench(es)" in line
    assert (
        f"sigma over "
        f"{KEEP_MEASUREMENT_COUNT + SIGMA_REMEASURE_MAX_ROUNDS * SIGMA_REMEASURE_BATCH}"
        " samples per case" in line
    )
    assert "did not lower its spread" not in line
    bar = float(line.split("required=")[1].split("x;")[0])
    # The aggregate estimate put the bar out of this candidate's reach; the per-case one, taken over nine samples,
    # brings it back under every score.
    assert aggregate_bar > min(scores)
    assert bar < aggregate_bar
    # The rule is untouched: the bar is still the incumbent plus k sigma.
    assert bar > GQA_NEAR_MISS_INCUMBENT
    assert result.kept is True


# ── Guard 6: a rejected candidate that beat the incumbent on one case ─────────


def _revert_result(iteration: int, runs: list[dict[str, float]]) -> IterationResult:
    return IterationResult(
        iteration=iteration,
        duration_sec=1.0,
        validation_passed=True,
        validation_summary="PASS",
        mean_case_speedup=0.995,
        kept=False,
        bench_detail=_bench(runs),
    )


def _pin_after(runs: list[dict[str, float]], incumbent: dict[str, float]) -> list[int]:
    state = RunState()
    runner_module.IterationLoop._record_direction_verdict(
        state,
        iteration=21,
        decision_label="REVERT_PERF",
        evidence=iteration_types.DirectionEvidence(
            mean_case_speedup=0.995,
            best_mean_case_speedup=1.0,
            bench_detail=_revert_result(21, runs).bench_detail,
            incumbent_case_times=incumbent,
        ),
    )
    return state.pinned_iterations


def test_a_revert_beating_the_incumbent_on_one_case_beyond_spread_is_pinned():
    """Iteration 21 won 2.0% on q8073 and left no trace under the aggregate test."""
    runs = [
        {
            "m3-decode-q61": GQA_CANDIDATE["m3-decode-q61"] * factor,
            "m3-prefill-b2-q8131p60": 0.700000 * factor,
            "m3-prefill-b2-q8073p60": 0.692000 * factor,
        }
        for factor in (0.9993, 1.0, 1.0007)
    ]
    incumbent = dict(GQA_CANDIDATE)

    assert _pin_after(runs, incumbent) == [21]
    # The gate is untouched: this candidate is a REVERT either way.
    scores = _case_scores(runs, GQA_BASELINE)
    assert not passes_keep_threshold(scores, best_mean_case_speedup=max(scores) + 1.0)


def test_attribution_declines_rather_than_guesses():
    """Every uncertain input returns None, which is what keeps today's sigma."""
    baseline = {"a": 1.0, "b": 1.0}

    # One measurement: no spread was measured at all.
    assert attribute_sigma({"a": [0.5], "b": [0.5]}, baseline) is None
    # A case the baseline scores but this candidate never timed.
    assert attribute_sigma({"a": [0.5, 0.51]}, baseline) is None
    # Measurements of unequal length: the runs are not comparable groups.
    assert attribute_sigma({"a": [0.5, 0.51], "b": [0.5]}, baseline) is None
    # Three identical runs: a real zero, and nothing to attribute it to.
    assert attribute_sigma({"a": [0.5] * 3, "b": [0.5] * 3}, baseline) is None
    # A non-positive timing, which the scoring path already refuses to divide by.
    assert attribute_sigma({"a": [0.5, 0.0, 0.5], "b": [0.5] * 3}, baseline) is None


# ── a scoring anchor measured outside the loop ───────────────────────────────


def _anchor_file(tmp_path, payload):
    path = tmp_path / "baseline.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
    return str(path)


def test_a_usable_anchor_file_is_read_whole(tmp_path):
    wall_ms, case_times = _load_external_baseline(_anchor_file(tmp_path, {"wall_ms": 101, "case_times": {"a": 1.5}}))

    assert wall_ms == pytest.approx(101.0)
    assert case_times == {"a": 1.5}


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"case_times": {"a": 1.0}}, id="no wall time"),
        pytest.param({"wall_ms": 1.0}, id="no cases"),
        pytest.param({"wall_ms": 1.0, "case_times": {}}, id="empty cases"),
        pytest.param({"wall_ms": 0.0, "case_times": {"a": 1.0}}, id="zero wall time"),
        pytest.param({"wall_ms": 1.0, "case_times": {"a": 0.0}}, id="zero case time"),
        pytest.param({"wall_ms": 1.0, "case_times": {"a": "fast"}}, id="non-numeric case time"),
        pytest.param("[]", id="not an object"),
        pytest.param("{", id="not JSON"),
    ],
)
def test_an_anchor_that_cannot_divide_a_speedup_is_refused(tmp_path, payload):
    """Every number the run publishes divides by this file, so a bad entry must cost an exit code, not a ratio."""
    with pytest.raises(InvalidOptionValue):
        _load_external_baseline(_anchor_file(tmp_path, payload))


def test_a_missing_anchor_file_is_refused(tmp_path):
    with pytest.raises(InvalidOptionValue):
        _load_external_baseline(str(tmp_path / "absent.json"))
