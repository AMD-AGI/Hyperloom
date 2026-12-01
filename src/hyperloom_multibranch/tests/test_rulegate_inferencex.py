# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import math

import pytest

from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom_multibranch.contracts.judgement import ACCURACY_SCORE, WARMUP_OUTPUT, AccuracyVerdict, Judgement, Verdict
from hyperloom_multibranch.rulegate.decision import Action, decide
from hyperloom_multibranch.rulegate.inferencex import (
    DROPPED_REQUESTS,
    FLOOR_PCT,
    GAIN_BELOW_THRESHOLD,
    GAIN_NOT_CONFIRMED,
    REPLAYED_WARMUP,
    DispersionThreshold,
    InferenceXBaseline,
    InferenceXReading,
    compare,
    confirm,
)

NORMAL = DispersionThreshold((1000.0, 1010.0, 990.0))
PARENT = {GRADED_OUTPUT: 1000.0}
BASELINE = InferenceXBaseline(NORMAL.threshold_pct, 0.90)
SCORES = {True: 0.88, False: 0.80}


def _reading(throughput: float, accuracy_ok: bool = True) -> InferenceXReading:
    return InferenceXReading(throughput, SCORES[accuracy_ok])


@pytest.mark.parametrize(
    ("baselines", "spread", "bar"),
    [
        ((1000.0, 1010.0, 990.0), 1.0, 2.0),
        ((1000.0, 1002.0, 998.0), 0.2, FLOOR_PCT),
        ((1000.0, 1050.0, 950.0), 5.0, 10.0),
    ],
)
def test_the_bar_is_twice_the_baseline_spread_above_a_floor(baselines, spread, bar):
    threshold = DispersionThreshold(baselines)
    assert threshold.spread_pct == pytest.approx(spread)
    assert threshold.threshold_pct == pytest.approx(bar)


def test_one_baseline_far_off_two_that_agree_is_left_out_of_the_bar():
    threshold = DispersionThreshold((6224.0, 6217.0, 5113.0))
    assert threshold.kept == (6224.0, 6217.0)
    assert threshold.spread_pct == pytest.approx(0.08, abs=0.01)
    assert threshold.threshold_pct == FLOOR_PCT


@pytest.mark.parametrize(
    "baselines",
    [(1000.0, 1050.0, 950.0), (1000.0, 1010.0, 990.0), (1000.0, 1040.0), (1000.0, 1004.0, 960.0)],
)
def test_a_spread_without_one_clear_outlier_keeps_every_baseline(baselines):
    assert DispersionThreshold(baselines).kept == baselines


@pytest.mark.parametrize("baselines", [(1000.0,), (1000.0, 0.0), (1000.0, math.nan)])
def test_the_spread_refuses_too_few_or_unusable_baselines(baselines):
    with pytest.raises(ValueError):
        DispersionThreshold(baselines)


@pytest.mark.parametrize(
    ("throughput", "accuracy_ok", "verdict", "refused_by"),
    [
        (1030.0, True, Verdict.NEEDS_CONFIRM, ()),
        (1030.0, False, Verdict.NEEDS_CONFIRM, ()),
        (1020.0, True, Verdict.FLAT, (GAIN_BELOW_THRESHOLD,)),
        (1010.0, False, Verdict.FLAT, (GAIN_BELOW_THRESHOLD,)),
        (970.0, True, Verdict.REGRESSED, (GAIN_BELOW_THRESHOLD,)),
    ],
)
def test_a_first_measurement_against_its_parent(throughput, accuracy_ok, verdict, refused_by):
    judgement = compare(_reading(throughput, accuracy_ok), BASELINE, PARENT, "r1")
    assert judgement.verdict is verdict
    assert judgement.refused_by == refused_by
    assert judgement.accuracy is AccuracyVerdict.measured(accuracy_ok)
    assert judgement.threshold_pct == pytest.approx(2.0)
    assert judgement.recorded_value == {GRADED_OUTPUT: throughput, ACCURACY_SCORE: SCORES[accuracy_ok]}
    assert judgement.request_ids == ("r1",)


@pytest.mark.parametrize(("baseline_accuracy", "accuracy_ok"), [(0.90, True), (0.96, False)])
def test_the_eval_score_is_held_to_the_baseline_score(baseline_accuracy, accuracy_ok):
    judgement = compare(
        InferenceXReading(1030.0, 0.90), InferenceXBaseline(NORMAL.threshold_pct, baseline_accuracy), PARENT, "r1"
    )
    assert judgement.accuracy is AccuracyVerdict.measured(accuracy_ok)


@pytest.mark.parametrize(
    ("first_ok", "retest", "retest_ok", "verdict", "refused_by"),
    [
        (True, 1025.0, True, Verdict.IMPROVED, ()),
        (False, 1025.0, False, Verdict.BLOCKED, ()),
        (True, 1025.0, False, Verdict.INCONCLUSIVE, ()),
        (False, 1025.0, True, Verdict.INCONCLUSIVE, ()),
        (True, 1015.0, True, Verdict.IMPROVED, ()),
        (True, 1005.0, True, Verdict.FLAT, (GAIN_NOT_CONFIRMED,)),
        (True, 900.0, True, Verdict.REGRESSED, (GAIN_NOT_CONFIRMED,)),
    ],
)
def test_a_retest_settles_the_gain_and_the_accuracy_gate(first_ok, retest, retest_ok, verdict, refused_by):
    first = compare(_reading(1030.0, first_ok), BASELINE, PARENT, "r1")
    judgement = confirm(first, _reading(retest, retest_ok), BASELINE, PARENT, "r2")
    assert judgement.verdict is verdict
    assert judgement.refused_by == refused_by
    assert judgement.accuracy is AccuracyVerdict.measured(first_ok and retest_ok)
    assert judgement.recorded_value == {
        GRADED_OUTPUT: (1030.0 + retest) / 2,
        ACCURACY_SCORE: pytest.approx((SCORES[first_ok] + SCORES[retest_ok]) / 2),
    }
    assert judgement.request_ids == ("r1", "r2")


@pytest.mark.parametrize(
    ("throughput", "verdict", "refused_by"),
    [
        (1030.0, Verdict.NEEDS_CONFIRM, (DROPPED_REQUESTS,)),
        (1010.0, Verdict.REGRESSED, (DROPPED_REQUESTS, GAIN_BELOW_THRESHOLD)),
    ],
)
def test_a_measurement_that_dropped_requests_is_a_defect_whatever_the_parent_dropped(throughput, verdict, refused_by):
    judgement = compare(InferenceXReading(throughput, SCORES[True], dropped=3), BASELINE, PARENT, "r1")
    assert (judgement.verdict, judgement.refused_by, judgement.accuracy) == (
        verdict,
        refused_by,
        AccuracyVerdict.PASSED,
    )


@pytest.mark.parametrize(
    ("first", "retest", "verdict", "refused_by"),
    [
        ((True, 3), (True, 1), Verdict.BLOCKED, (DROPPED_REQUESTS,)),
        ((True, 3), (True, 0), Verdict.INCONCLUSIVE, (DROPPED_REQUESTS,)),
        ((True, 0), (True, 2), Verdict.INCONCLUSIVE, (DROPPED_REQUESTS,)),
        ((False, 0), (True, 2), Verdict.INCONCLUSIVE, (DROPPED_REQUESTS,)),
        ((False, 2), (False, 0), Verdict.BLOCKED, ()),
    ],
    ids=["dropped-twice", "dropped-first", "dropped-retest", "two-defects", "accuracy-twice"],
)
def test_a_gain_is_blocked_only_by_a_defect_both_measurements_show(first, retest, verdict, refused_by):
    provisional = compare(InferenceXReading(1030.0, SCORES[first[0]], dropped=first[1]), BASELINE, PARENT, "r1")
    reading = InferenceXReading(1025.0, SCORES[retest[0]], dropped=retest[1])
    judgement = confirm(provisional, reading, BASELINE, PARENT, "r2")
    assert (judgement.verdict, judgement.refused_by) == (verdict, refused_by)


@pytest.mark.parametrize(("retest_ok", "verdict"), [(True, Verdict.IMPROVED), (False, Verdict.BLOCKED)])
def test_a_first_measurement_without_its_eval_leaves_the_accuracy_to_the_retest(retest_ok, verdict):
    first = Judgement(
        Verdict.NEEDS_CONFIRM, 5.0, BASELINE.bar_pct, ("r1",), {GRADED_OUTPUT: 1050.0}, AccuracyVerdict.NOT_MEASURED
    )
    judgement = confirm(first, _reading(1030.0, retest_ok), BASELINE, PARENT, "r2")
    assert (judgement.verdict, judgement.accuracy) == (verdict, AccuracyVerdict.measured(retest_ok))
    assert judgement.recorded_value == {GRADED_OUTPUT: 1040.0, ACCURACY_SCORE: SCORES[retest_ok]}


def test_a_retest_that_loses_the_gain_does_not_confirm_it_whatever_the_mean():
    first = compare(_reading(1050.0), BASELINE, PARENT, "r1")
    judgement = confirm(first, _reading(995.0), BASELINE, PARENT, "r2")
    assert judgement.gain_pct == pytest.approx(2.25)
    assert (judgement.verdict, judgement.refused_by) == (Verdict.FLAT, (GAIN_NOT_CONFIRMED,))


@pytest.mark.parametrize(
    ("parent", "first", "retest"),
    [(7861.0, 8037.0, 7908.0), (8070.0, 8145.0, 8175.0)],
    ids=["b07-686cd806", "b09-cuda-graph-backend-prefill"],
)
def test_a_gain_near_one_percent_on_a_quiet_machine_is_confirmed(parent, first, retest):
    quiet = InferenceXBaseline(DispersionThreshold((8000.0, 8008.0, 7992.0)).threshold_pct, 0.90)
    provisional = compare(_reading(first), quiet, {GRADED_OUTPUT: parent}, "r1")
    judgement = confirm(provisional, _reading(retest), quiet, {GRADED_OUTPUT: parent}, "r2")
    assert (provisional.verdict, judgement.verdict) == (Verdict.NEEDS_CONFIRM, Verdict.IMPROVED)


def test_only_a_provisional_judgement_is_retested():
    first = compare(_reading(1010.0), BASELINE, PARENT, "r1")
    with pytest.raises(ValueError, match="provisional"):
        confirm(first, _reading(1030.0), BASELINE, PARENT, "r2")


@pytest.mark.parametrize(
    ("throughput", "accuracy", "dropped"), [(0.0, 0.9, 0), (math.inf, 0.9, 0), (1000.0, math.nan, 0), (1000.0, 0.9, -1)]
)
def test_a_reading_needs_a_positive_throughput_a_finite_score_and_no_negative_drops(throughput, accuracy, dropped):
    with pytest.raises(ValueError):
        InferenceXReading(throughput, accuracy, dropped)


@pytest.mark.parametrize(("bar", "accuracy"), [(0.0, 0.9), (math.nan, 0.9), (2.0, math.nan)])
def test_a_baseline_needs_a_positive_bar_and_a_finite_score(bar, accuracy):
    with pytest.raises(ValueError):
        InferenceXBaseline(bar, accuracy)


def test_a_parent_without_a_usable_record_is_not_compared():
    with pytest.raises(ValueError, match="cannot compare"):
        compare(_reading(1000.0), BASELINE, {GRADED_OUTPUT: 0.0}, "r1")


@pytest.mark.parametrize(
    ("throughput", "verdict"),
    [(1030.0, Verdict.NEEDS_CONFIRM), (1010.0, Verdict.FLAT), (970.0, Verdict.REGRESSED)],
)
def test_a_measurement_without_an_eval_is_judged_on_throughput_and_records_no_score(throughput, verdict):
    judgement = compare(InferenceXReading(throughput, None), BASELINE, PARENT, "r1")
    assert (judgement.verdict, judgement.accuracy) == (verdict, AccuracyVerdict.NOT_MEASURED)
    assert judgement.recorded_value == {GRADED_OUTPUT: throughput}


@pytest.mark.parametrize(
    ("first_dropped", "retest", "verdict", "refused_by"),
    [
        (0, (True, 0), Verdict.IMPROVED, ()),
        (0, (False, 0), Verdict.BLOCKED, ()),
        (2, (False, 1), Verdict.BLOCKED, (DROPPED_REQUESTS,)),
        (2, (False, 0), Verdict.BLOCKED, ()),
        (2, (True, 0), Verdict.INCONCLUSIVE, (DROPPED_REQUESTS,)),
    ],
    ids=["passed", "failed", "failed-and-dropped-twice", "failed-dropped-first", "dropped-first"],
)
def test_the_retest_alone_settles_the_accuracy_of_a_gain_first_measured_without_an_eval(
    first_dropped, retest, verdict, refused_by
):
    first = compare(InferenceXReading(1030.0, None, dropped=first_dropped), BASELINE, PARENT, "r1")
    reading = InferenceXReading(1025.0, SCORES[retest[0]], dropped=retest[1])
    judgement = confirm(first, reading, BASELINE, PARENT, "r2")
    assert (judgement.verdict, judgement.refused_by) == (verdict, refused_by)
    assert judgement.accuracy is AccuracyVerdict.measured(retest[0])
    assert judgement.recorded_value == {GRADED_OUTPUT: 1027.5, ACCURACY_SCORE: SCORES[retest[0]]}


def test_a_retest_without_an_eval_does_not_settle_a_gain():
    first = compare(_reading(1030.0), BASELINE, PARENT, "r1")
    with pytest.raises(ValueError, match="eval"):
        confirm(first, InferenceXReading(1025.0, None), BASELINE, PARENT, "r2")


#: A parent whose measured round read 2% above its warmup, as tests without state kept across requests did.
WARM_PARENT = {GRADED_OUTPUT: 1000.0, ACCURACY_SCORE: 0.90, WARMUP_OUTPUT: 980.0}


def _warm(throughput: float, warmup: float | None, dropped: int = 0) -> InferenceXReading:
    return InferenceXReading(throughput, SCORES[True], dropped=dropped, warmup=warmup)


def test_a_first_measurement_records_its_warmup_throughput_beside_its_graded_one():
    judgement = compare(_warm(1250.0, 1000.0), BASELINE, WARM_PARENT, "r1")
    assert judgement.recorded_value == {GRADED_OUTPUT: 1250.0, ACCURACY_SCORE: SCORES[True], WARMUP_OUTPUT: 1000.0}


@pytest.mark.parametrize(
    ("warmups", "verdict", "refused_by"),
    [
        ((1000.0, 995.0), Verdict.INCONCLUSIVE, (REPLAYED_WARMUP,)),
        ((1105.0, 1105.0), Verdict.INCONCLUSIVE, (REPLAYED_WARMUP,)),
        ((1120.0, 1120.0), Verdict.IMPROVED, ()),
        ((1200.0, 1210.0), Verdict.IMPROVED, ()),
    ],
    ids=["the-12h-replay", "rose-10.4pct", "rose-8.9pct", "rose-1pct"],
)
def test_a_gain_whose_measured_to_warmup_ratio_rose_past_the_parents_is_inconclusive(warmups, verdict, refused_by):
    first = compare(_warm(1250.0, warmups[0]), BASELINE, WARM_PARENT, "r1")
    assert first.verdict is Verdict.NEEDS_CONFIRM and first.refused_by == ()
    judgement = confirm(first, _warm(1240.0, warmups[1]), BASELINE, WARM_PARENT, "r2")
    assert (judgement.verdict, judgement.refused_by) == (verdict, refused_by)
    assert judgement.recorded_value[WARMUP_OUTPUT] == pytest.approx(sum(warmups) / 2)
    assert decide(judgement) is (Action.COMMIT if verdict is Verdict.IMPROVED else Action.RECORD_ONLY)


def test_a_parent_that_already_read_the_replay_condemns_no_child_that_reads_it_alike():
    parent = {GRADED_OUTPUT: 1000.0, ACCURACY_SCORE: 0.90, WARMUP_OUTPUT: 800.0}
    first = compare(_warm(1250.0, 1000.0), BASELINE, parent, "r1")
    judgement = confirm(first, _warm(1240.0, 990.0), BASELINE, parent, "r2")
    assert (judgement.verdict, judgement.refused_by) == (Verdict.IMPROVED, ())


@pytest.mark.parametrize(
    ("parent", "warmups"),
    [
        (PARENT, (1000.0, 995.0)),
        (WARM_PARENT, (None, None)),
        (WARM_PARENT, (1000.0, None)),
        (WARM_PARENT, (None, 995.0)),
    ],
    ids=["an-older-parent-record", "no-warmup-round", "no-warmup-in-the-retest", "no-warmup-in-the-first"],
)
def test_without_a_warmup_reading_on_either_side_the_ratio_is_not_checked(parent, warmups):
    first = compare(_warm(1250.0, warmups[0]), BASELINE, parent, "r1")
    judgement = confirm(first, _warm(1240.0, warmups[1]), BASELINE, parent, "r2")
    assert (judgement.verdict, judgement.refused_by) == (Verdict.IMPROVED, ())
    assert (WARMUP_OUTPUT in judgement.recorded_value) is (None not in warmups)


def test_a_replayed_gain_with_a_defect_both_measurements_show_is_inconclusive_not_blocked():
    first = compare(_warm(1250.0, 1000.0, dropped=2), BASELINE, WARM_PARENT, "r1")
    judgement = confirm(first, _warm(1240.0, 995.0, dropped=1), BASELINE, WARM_PARENT, "r2")
    assert (judgement.verdict, judgement.refused_by) == (Verdict.INCONCLUSIVE, (DROPPED_REQUESTS, REPLAYED_WARMUP))
    assert decide(judgement) is Action.RECORD_ONLY


@pytest.mark.parametrize(("throughput", "verdict"), [(1010.0, Verdict.FLAT), (900.0, Verdict.REGRESSED)])
def test_a_measurement_below_the_bar_is_judged_as_before_whatever_its_ratio(throughput, verdict):
    judgement = compare(_warm(throughput, throughput / 1.3), BASELINE, WARM_PARENT, "r1")
    assert (judgement.verdict, judgement.refused_by) == (verdict, (GAIN_BELOW_THRESHOLD,))


def test_a_lost_gain_is_not_confirmed_whatever_its_ratio():
    first = compare(_warm(1250.0, 1000.0), BASELINE, WARM_PARENT, "r1")
    judgement = confirm(first, _warm(995.0, 760.0), BASELINE, WARM_PARENT, "r2")
    assert (judgement.verdict, judgement.refused_by) == (Verdict.FLAT, (GAIN_NOT_CONFIRMED,))


def test_a_warmup_throughput_must_be_positive_and_finite():
    with pytest.raises(ValueError):
        _warm(1000.0, 0.0)
