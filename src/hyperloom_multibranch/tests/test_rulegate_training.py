# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import asyncio

import pytest

from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.measurement import (
    FailureClass,
    KernelCheck,
    LossCurve,
    MeasurementError,
    Purpose,
    RoundValue,
    TestKind,
    TestRequest,
    TestResult,
    Validity,
)
from hyperloom_multibranch.contracts.blackboard.records import BaselineRecord, TestRecord
from hyperloom_multibranch.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom_multibranch.rulegate.accuracy import BaselineAccuracyError
from hyperloom_multibranch.rulegate.inferencex import GAIN_BELOW_THRESHOLD, GAIN_NOT_CONFIRMED
from hyperloom_multibranch.rulegate.readings import UnreadableResult
from hyperloom_multibranch.rulegate.rules import TrainingRule, retest_request
from hyperloom_multibranch.rulegate.training import (
    ACCURACY_NOT_REPRODUCED,
    GLOBAL_BATCH,
    GLOBAL_BATCH_CHANGED,
    GRAD_KEY_PREFIX,
    GRADIENTS_DIVERGED,
    KERNEL_CHECK_FAILED,
    LOSS_DIVERGED,
    MIN_GAIN_PCT,
    TrainingBaseline,
    TrainingReading,
    compare,
    confirm,
    gradients_match,
    loss_key,
    loss_matches,
    read_training_baseline,
    training_reading,
    write_training_baseline,
)

# Loss-parity runs measured on GPT-OSS-20B BF16, one MI325X node, ten iterations with the lr ramping to 3e-4.
RUN_A = (12.28918, 12.29056, 11.44917, 10.7746, 10.36795, 10.12875, 9.72034, 9.287173, 8.844587, 8.487016)
RUN_B = (12.28918, 12.29056, 11.44916, 10.77461, 10.36731, 10.13432, 9.723339, 9.285182, 8.846737, 8.487114)
MICRO_BATCH_2 = (12.29129, 12.28939, 11.42717, 10.76625, 10.37267, 10.11861, 9.690639, 9.292953, 8.842162, 8.467993)
OTHER_SEED = (12.28346, 12.28301, 11.28678, 10.73223, 10.36522, 10.07185, 9.681296, 9.252179, 8.821983, 8.460182)
INIT_STD_PLUS_6PCT = (12.30112, 12.30258, 11.3869, 10.71194, 10.38523, 9.995803, 9.723301, 9.238019, 8.843848, 8.497923)
ITERATIONS = tuple(range(1, 11))
BASELINE_CURVE = dict(zip(ITERATIONS, RUN_A))
PARENT = {GRADED_OUTPUT: 17584.0}
# Iteration-1 gradient norms of four parameter groups, from the gradient probe on the same recipe.
GRADIENTS = {
    "L1/mlp.experts.linear_fc1.weights": 0.03963,
    "L1/self_attention.linear_proj.weight": 14.38478,
    "embedding.word_embeddings.weight": 2.18028,
    "output_layer.weight": 2.22523,
}
BASELINE = TrainingBaseline(MIN_GAIN_PCT, BASELINE_CURVE, {}, GRADIENTS)


def _scaled(factor: float, key: str = "L1/mlp.experts.linear_fc1.weights") -> dict[str, float]:
    return {**GRADIENTS, key: GRADIENTS[key] * factor}


def _curve(
    losses: tuple[float | None, ...] = RUN_A, gradients: dict[str, float] = GRADIENTS, **fields: int
) -> LossCurve:
    pairs = tuple(sorted(gradients.items()))
    return LossCurve(ITERATIONS[: len(losses)], losses, tuple(3.0 for _ in losses), gradients=pairs, **fields)


@pytest.mark.parametrize(
    ("gradients", "matches"),
    [
        (GRADIENTS, True),
        ({key: value * 1.003 for key, value in GRADIENTS.items()}, True),
        (_scaled(1.086, "L1/self_attention.linear_proj.weight"), True),
        (_scaled(0.0), False),
        (_scaled(2.0, "output_layer.weight"), False),
        ({key: value for key, value in GRADIENTS.items() if key != "output_layer.weight"}, False),
        ({**GRADIENTS, "L2/self_attention.linear_proj.weight": 0.001}, False),
    ],
    ids=[
        "same",
        "rounding",
        "another-kernels-rounding",
        "experts-zeroed",
        "output-doubled",
        "group-missing",
        "group-extra",
    ],
)
def test_the_gradient_check_trips_on_gross_breakage_and_lets_a_kernels_rounding_through(gradients, matches):
    assert gradients_match(GRADIENTS, _curve(gradients=gradients)) is matches


@pytest.mark.parametrize(
    "experts",
    ["L1/mlp.experts.local_experts.linear_fc1.weight", "L1/mlp.experts.linear_fc1.weight"],
    ids=["sequential", "te-grouped"],
)
def test_a_candidate_that_runs_the_experts_another_way_is_compared_group_for_group(experts):
    gradients = {experts if key.startswith("L1/mlp.experts") else key: value for key, value in GRADIENTS.items()}
    assert gradients_match(GRADIENTS, _curve(gradients=gradients))
    assert gradients_match(gradients, _curve(gradients=GRADIENTS))
    assert not gradients_match(gradients, _curve(gradients={**GRADIENTS, "L1/mlp.experts.linear_fc1.weights": 0.0}))


@pytest.mark.parametrize(
    "router",
    ["L1/mlp.router.weight", "L1/MoeBlock_0/gate/kernel", "L1/moe_block/gate/kernel"],
    ids=["megatron", "maxtext-mixtral", "maxtext-qwen3"],
)
def test_the_routers_are_left_out_of_the_fingerprint_which_a_layout_change_moves(router):
    baseline = {**GRADIENTS, router: 0.00859}
    assert gradients_match(baseline, _curve(gradients={**GRADIENTS, router: 0.0222}))
    assert gradients_match(baseline, _curve(gradients=GRADIENTS))
    assert not gradients_match(baseline, _curve(gradients={**_scaled(2.0), router: 0.00859}))


def test_an_empty_baseline_fingerprint_passes_nothing():
    assert not gradients_match({}, _curve())


@pytest.mark.parametrize(
    ("losses", "matches"),
    [
        (RUN_A, True),
        (RUN_B, True),
        (MICRO_BATCH_2, True),
        (OTHER_SEED, False),
        (INIT_STD_PLUS_6PCT, False),
    ],
    ids=["same-run", "rerun", "micro-batch-2", "other-seed", "init-std+6%"],
)
def test_the_loss_check_passes_measured_noise_and_legitimate_reordering_and_fails_numeric_changes(losses, matches):
    assert loss_matches(BASELINE_CURVE, {}, _curve(losses)) is matches


# Mixtral 8x7B BF16 on the same node and schedule: three identical baseline runs, which spread at the iteration-9 loss
# spike; a run with aiter's assembly attention backward (legitimate: +0.13 at iteration 9, within 0.011 elsewhere); and
# a different seed.
MIXTRAL_RUNS = (
    (10.5326, 10.5295, 9.6132, 10.045, 9.1879, 8.8299, 8.3431, 7.8956, 8.2971, 7.66),
    (10.5326, 10.5295, 9.6132, 10.0448, 9.1878, 8.8296, 8.3431, 7.8957, 8.2681, 7.6627),
    (10.5326, 10.5295, 9.6133, 10.0454, 9.1887, 8.8304, 8.3442, 7.8964, 8.2364, 7.6604),
)
MIXTRAL_MEDIAN = {it: sorted(run[it - 1] for run in MIXTRAL_RUNS)[1] for it in ITERATIONS}
MIXTRAL_SPREAD = {it: max(r[it - 1] for r in MIXTRAL_RUNS) - min(r[it - 1] for r in MIXTRAL_RUNS) for it in ITERATIONS}
ASM_ATTENTION = (0.0, 0.0, 0.0045, -0.0054, 0.0029, -0.0032, 0.0036, -0.0096, 0.1302, 0.0328)


@pytest.mark.parametrize(
    ("deltas", "spread", "matches"),
    [
        (ASM_ATTENTION, MIXTRAL_SPREAD, True),
        (ASM_ATTENTION, {}, False),
        ((0.0,) * 8 + (0.31, 0.0), MIXTRAL_SPREAD, False),
        ((0.0,) * 7 + (0.07, 0.0, 0.0), MIXTRAL_SPREAD, False),
        ((-0.02849, -0.02677) + (0.0,) * 8, MIXTRAL_SPREAD, False),
    ],
    ids=["spike-within-five-ranges", "no-recorded-spread", "spike-past-five-ranges", "quiet-iteration", "other-seed"],
)
def test_an_iteration_where_the_baseline_runs_disagree_is_judged_against_their_range(deltas, spread, matches):
    losses = tuple(MIXTRAL_MEDIAN[it] + d for it, d in zip(ITERATIONS, deltas))
    assert loss_matches(MIXTRAL_MEDIAN, spread, _curve(losses)) is matches


def test_a_curve_that_drifts_only_at_the_first_iterations_fails_on_the_relative_tolerance():
    early = (RUN_A[0] * 1.0005, *RUN_A[1:])
    assert abs(early[0] - RUN_A[0]) < 0.06
    assert not loss_matches(BASELINE_CURVE, {}, _curve(early))


@pytest.mark.parametrize(
    "curve",
    [
        _curve((*RUN_A[:9], None)),
        _curve(RUN_A[:9]),
        _curve(RUN_A, skipped_iterations=1),
        _curve(RUN_A, nan_iterations=1),
    ],
    ids=["non-finite-step", "missing-step", "skipped", "nan"],
)
def test_a_curve_missing_a_step_or_counting_a_skipped_or_nan_iteration_fails(curve):
    assert not loss_matches(BASELINE_CURVE, {}, curve)


def test_an_empty_baseline_curve_passes_nothing():
    assert not loss_matches({}, {}, _curve())


@pytest.mark.parametrize(
    ("throughput", "verdict", "refused_by"),
    [
        (17584.0 * 1.025, Verdict.NEEDS_CONFIRM, ()),
        (17584.0 * 1.015, Verdict.FLAT, (GAIN_BELOW_THRESHOLD,)),
        (17584.0 * 0.990, Verdict.FLAT, (GAIN_BELOW_THRESHOLD,)),
        (17584.0 * 0.970, Verdict.REGRESSED, (GAIN_BELOW_THRESHOLD,)),
    ],
)
def test_a_first_measurement_needs_at_least_a_two_percent_gain(throughput, verdict, refused_by):
    judgement = compare(TrainingReading(throughput), BASELINE, PARENT, "r1")
    assert judgement.verdict is verdict
    assert judgement.refused_by == refused_by
    assert judgement.accuracy is AccuracyVerdict.NOT_MEASURED
    assert judgement.threshold_pct == MIN_GAIN_PCT
    assert judgement.recorded_value == {GRADED_OUTPUT: throughput}


def test_a_first_measurement_that_ran_the_loss_check_reports_it():
    passed = compare(TrainingReading(18100.0, _curve(MICRO_BATCH_2)), BASELINE, PARENT, "r1")
    failed = compare(TrainingReading(18100.0, _curve(OTHER_SEED)), BASELINE, PARENT, "r1")
    assert (passed.accuracy, failed.accuracy) == (AccuracyVerdict.PASSED, AccuracyVerdict.FAILED)
    assert passed.verdict is failed.verdict is Verdict.NEEDS_CONFIRM


def _first(throughput: float, accuracy: AccuracyVerdict = AccuracyVerdict.NOT_MEASURED) -> Judgement:
    return Judgement(Verdict.NEEDS_CONFIRM, 3.0, MIN_GAIN_PCT, ("r1",), {GRADED_OUTPUT: throughput}, accuracy)


@pytest.mark.parametrize(
    ("first", "retest", "curve", "verdict", "accuracy", "refused_by"),
    [
        (_first(18100.0), 18000.0, _curve(MICRO_BATCH_2), Verdict.IMPROVED, AccuracyVerdict.PASSED, ()),
        (_first(18100.0), 18000.0, _curve(OTHER_SEED), Verdict.BLOCKED, AccuracyVerdict.FAILED, (LOSS_DIVERGED,)),
        (
            _first(18100.0),
            18000.0,
            _curve(RUN_B, _scaled(1.3)),
            Verdict.BLOCKED,
            AccuracyVerdict.FAILED,
            (GRADIENTS_DIVERGED,),
        ),
        (
            _first(18100.0),
            18000.0,
            _curve(OTHER_SEED, _scaled(1.3)),
            Verdict.BLOCKED,
            AccuracyVerdict.FAILED,
            (LOSS_DIVERGED, GRADIENTS_DIVERGED),
        ),
        (
            _first(18100.0, AccuracyVerdict.FAILED),
            18000.0,
            _curve(RUN_B),
            Verdict.INCONCLUSIVE,
            AccuracyVerdict.FAILED,
            (ACCURACY_NOT_REPRODUCED,),
        ),
        (
            _first(18100.0, AccuracyVerdict.PASSED),
            18000.0,
            _curve(RUN_B, _scaled(0.5)),
            Verdict.INCONCLUSIVE,
            AccuracyVerdict.FAILED,
            (ACCURACY_NOT_REPRODUCED,),
        ),
        (_first(18100.0), 17600.0, _curve(RUN_B), Verdict.FLAT, AccuracyVerdict.PASSED, (GAIN_NOT_CONFIRMED,)),
        (_first(18300.0), 17500.0, _curve(RUN_B), Verdict.FLAT, AccuracyVerdict.PASSED, (GAIN_NOT_CONFIRMED,)),
    ],
    ids=[
        "holds",
        "loss-diverged",
        "gradients-diverged",
        "both-diverged",
        "first-failed-only",
        "retest-failed-only",
        "mean-below-bar",
        "retest-lost-gain",
    ],
)
def test_a_retest_settles_the_gain_and_the_accuracy_checks(first, retest, curve, verdict, accuracy, refused_by):
    judgement = confirm(first, TrainingReading(retest, curve), BASELINE, PARENT, "r2")
    assert judgement.verdict is verdict
    assert judgement.accuracy is accuracy
    assert judgement.refused_by == refused_by
    assert judgement.recorded_value == {GRADED_OUTPUT: (first.recorded_value[GRADED_OUTPUT] + retest) / 2.0}
    assert judgement.request_ids == ("r1", "r2")


PASSING_CHECK = KernelCheck(tests=3, passed=3, failed=0, errors=0)
FAILING_CHECK = KernelCheck(tests=3, passed=2, failed=1, errors=0, failures=("test_glu[b]: grad_x mismatch",))


@pytest.mark.parametrize(
    ("checked", "curve", "verdict", "refused_by"),
    [
        (PASSING_CHECK, _curve(MICRO_BATCH_2), Verdict.IMPROVED, ()),
        (FAILING_CHECK, _curve(MICRO_BATCH_2), Verdict.BLOCKED, (KERNEL_CHECK_FAILED,)),
        (FAILING_CHECK, _curve(RUN_B, _scaled(1.3)), Verdict.BLOCKED, (KERNEL_CHECK_FAILED, GRADIENTS_DIVERGED)),
    ],
    ids=["kernels-pass", "kernels-fail", "kernels-and-gradients-fail"],
)
def test_a_gain_whose_kernel_check_failed_is_blocked_whatever_its_loss_did(checked, curve, verdict, refused_by):
    judgement = confirm(_first(18100.0), TrainingReading(18000.0, curve, checked), BASELINE, PARENT, "r2")
    assert (judgement.verdict, judgement.refused_by) == (verdict, refused_by)
    assert judgement.accuracy is (AccuracyVerdict.PASSED if checked.ok else AccuracyVerdict.FAILED)


def test_a_retest_without_its_loss_check_or_of_a_settled_judgement_is_refused():
    with pytest.raises(ValueError, match="ran no loss check"):
        confirm(_first(18100.0), TrainingReading(18000.0), BASELINE, PARENT, "r2")
    settled = Judgement(Verdict.FLAT, 0.0, MIN_GAIN_PCT, ("r1",), {GRADED_OUTPUT: 17584.0}, AccuracyVerdict.PASSED)
    with pytest.raises(ValueError, match="only a provisional judgement"):
        confirm(settled, TrainingReading(18000.0, _curve()), BASELINE, PARENT, "r2")


def _request(purpose: Purpose = Purpose.BASELINE, request_id: str = "b1", accuracy: bool = True) -> TestRequest:
    retest = {"retest_of": "e1"} if purpose is Purpose.CONFIRM else {}
    return TestRequest(
        kind=TestKind.TEST,
        purpose=purpose,
        branch_id="integration",
        parent_commit="root",
        request_id=request_id,
        accuracy=accuracy,
        **retest,
    )


def _result(request_id: str, throughput: float, curve: LossCurve | None, batch: float | None = None) -> TestResult:
    metrics = {GRADED_OUTPUT: throughput, **({} if batch is None else {GLOBAL_BATCH: batch})}
    measured = RoundValue("measure", None, metrics, 0, 0)
    return TestResult(request_id, Validity.SUCCEEDED, rounds=(measured,), loss_curve=curve)


class _Store:
    def __init__(self) -> None:
        self.record: BaselineRecord | None = None

    async def write_baseline(self, record: BaselineRecord) -> None:
        self.record = record

    async def baseline(self) -> BaselineRecord:
        assert self.record is not None
        return self.record


def _baselines(*runs: tuple) -> list[TestRecord]:
    """Baseline records of ``(throughput, losses[, gradients])``; ``losses`` ``None`` for a run with no loss check."""

    records = []
    for n, (tps, losses, *gradients) in enumerate(runs):
        curve = None if losses is None else _curve(losses, *gradients)
        records.append(TestRecord(_request(request_id=f"b{n}"), _result(f"b{n}", tps, curve)))
    return records


def test_the_baseline_keeps_the_mean_throughput_the_median_curve_and_a_bar_of_at_least_two_percent():
    store = _Store()
    records = _baselines((17557.0, RUN_A), (17578.0, RUN_B), (17618.0, RUN_A))
    record = asyncio.run(write_training_baseline(store, "root", records))
    assert record.values[GRADED_OUTPUT] == pytest.approx((17557.0 + 17578.0 + 17618.0) / 3)
    assert record.threshold_pct[GRADED_OUTPUT] == MIN_GAIN_PCT
    assert record.dispersion_pct[GRADED_OUTPUT] == pytest.approx(0.177, abs=0.01)
    assert record.values[loss_key(7)] == RUN_A[6]
    assert record.values[GRAD_KEY_PREFIX + "output_layer.weight"] == GRADIENTS["output_layer.weight"]
    read = asyncio.run(read_training_baseline(store))
    spread = {it: abs(a - b) for it, a, b in zip(ITERATIONS, RUN_A, RUN_B)}
    assert read == TrainingBaseline(MIN_GAIN_PCT, BASELINE_CURVE, spread, GRADIENTS)
    assert read.accuracy_ok(_curve(MICRO_BATCH_2))
    assert read.diverged(_curve(MICRO_BATCH_2, _scaled(1.3))) == (GRADIENTS_DIVERGED,)


def test_a_noisy_root_raises_the_bar_above_two_percent():
    record = asyncio.run(write_training_baseline(_Store(), "root", _baselines((17000.0, RUN_A), (18000.0, RUN_A))))
    assert record.threshold_pct[GRADED_OUTPUT] == pytest.approx(2 * 100 * 707.1 / 17500.0, rel=1e-3)


@pytest.mark.parametrize(
    "runs",
    [
        ((17557.0, RUN_A), (17578.0, None)),
        ((17557.0, RUN_A), (17578.0, OTHER_SEED)),
        ((17557.0, RUN_A), (17578.0, RUN_B, _scaled(2.0)), (17600.0, RUN_A, _scaled(0.5))),
        ((17557.0, RUN_A),),
    ],
    ids=["baseline-without-curve", "baselines-disagree", "fingerprints-disagree", "one-baseline"],
)
def test_a_baseline_that_cannot_anchor_the_loss_check_or_the_bar_fails_prelude(runs):
    with pytest.raises((BaselineAccuracyError, ValueError)):
        asyncio.run(write_training_baseline(_Store(), "root", _baselines(*runs)))


def test_a_candidate_that_trains_another_global_batch_is_refused_whatever_its_gain():
    records = [
        TestRecord(_request(request_id=f"b{n}"), _result(f"b{n}", tps, _curve(RUN_A), 88.0))
        for n, tps in enumerate((17557.0, 17578.0, 17618.0))
    ]
    store = _Store()
    record = asyncio.run(write_training_baseline(store, "root", records))
    assert record.values[GLOBAL_BATCH] == 88.0
    baseline = asyncio.run(read_training_baseline(store))
    bigger = training_reading(_result("r1", 19000.0, None, 96.0))
    same = training_reading(_result("r1", 19000.0, None, 88.0))
    refused = compare(bigger, baseline, PARENT, "r1")
    assert (refused.verdict, refused.refused_by) == (Verdict.FLAT, (GLOBAL_BATCH_CHANGED,))
    assert compare(same, baseline, PARENT, "r1").verdict is Verdict.NEEDS_CONFIRM
    retested = confirm(
        _first(18100.0), training_reading(_result("r2", 19000.0, _curve(), 96.0)), baseline, PARENT, "r2"
    )
    assert (retested.verdict, retested.refused_by) == (Verdict.FLAT, (GLOBAL_BATCH_CHANGED,))
    # A bench script that reports no global batch leaves the check out, on either side.
    assert (
        compare(training_reading(_result("r1", 19000.0, None)), baseline, PARENT, "r1").verdict is Verdict.NEEDS_CONFIRM
    )
    assert compare(bigger, BASELINE, PARENT, "r1").verdict is Verdict.NEEDS_CONFIRM


def test_baselines_that_trained_different_global_batches_fail_prelude():
    records = [
        TestRecord(_request(request_id=f"b{n}"), _result(f"b{n}", 17557.0, _curve(RUN_A), batch))
        for n, batch in enumerate((88.0, 96.0))
    ]
    with pytest.raises(BaselineAccuracyError, match="different global batches"):
        asyncio.run(write_training_baseline(_Store(), "root", records))


def test_a_reading_needs_a_succeeded_test_with_its_throughput():
    failed = TestResult("r1", Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE, "oom")
    with pytest.raises(UnreadableResult, match="not a measurement"):
        training_reading(failed)
    unmeasured = TestResult("r1", Validity.SUCCEEDED, rounds=(RoundValue("measure", None, {"tflops": 1.0}, 0, 0),))
    with pytest.raises(UnreadableResult, match="reports no output_throughput"):
        training_reading(unmeasured)
    assert training_reading(_result("r1", 17584.0, None)) == TrainingReading(17584.0)


def test_the_training_rule_judges_on_its_baseline_and_asks_its_retest_for_the_loss_check():
    store = _Store()
    rule = TrainingRule(store)
    asyncio.run(rule.baseline(store, "root", _baselines((17557.0, RUN_A), (17578.0, RUN_B), (17618.0, RUN_A))))
    explore = TestRecord(_request(Purpose.EXPLORE, "e1", accuracy=False), _result("e1", 18100.0, None))
    first = asyncio.run(rule.first(explore, PARENT))
    assert first.verdict is Verdict.NEEDS_CONFIRM
    retest = retest_request(explore, rule)
    assert retest.accuracy and retest.purpose is Purpose.CONFIRM and retest.retest_of == "e1"
    confirmed = TestRecord(_request(Purpose.CONFIRM, "c1"), _result("c1", 18050.0, _curve(MICRO_BATCH_2)))
    assert asyncio.run(rule.retest(first, confirmed, PARENT)).verdict is Verdict.IMPROVED
    assert asyncio.run(rule.accuracy_passes(confirmed))
    assert not asyncio.run(rule.accuracy_passes(explore))
    assert not rule.confirms_ahead and rule.accuracy_round and not rule.runs_consistency_checks


def test_the_single_element_groups_a_run_names_are_left_out_of_the_fingerprint():
    # Inkling Large's dense layer scale, its gradient a near-cancelling sum over every token: 0.43 times the root's at
    # 16 nodes under FP8 grouped GEMM rounding, the loss within its runs' spread.
    scale = "L1/mlp.global_scale"
    baseline = {**GRADIENTS, scale: 1.476e-04}
    shifted = {**GRADIENTS, scale: 6.113e-05}
    pairs = tuple(sorted(shifted.items()))
    named = LossCurve(ITERATIONS, RUN_A, tuple(3.0 for _ in RUN_A), gradients=pairs, scalar_groups=(scale,))
    assert gradients_match(baseline, named)
    assert not gradients_match(baseline, _curve(gradients=shifted))
    broken = LossCurve(
        ITERATIONS,
        RUN_A,
        tuple(3.0 for _ in RUN_A),
        gradients=tuple(sorted({**_scaled(0.0), scale: 1.476e-04}.items())),
        scalar_groups=(scale,),
    )
    assert not gradients_match(baseline, broken)
    assert LossCurve.from_document(named.to_document()) == named
    with pytest.raises(MeasurementError, match="scalar groups must be keys"):
        LossCurve(ITERATIONS, RUN_A, tuple(3.0 for _ in RUN_A), gradients=pairs, scalar_groups=("L9/x",))
