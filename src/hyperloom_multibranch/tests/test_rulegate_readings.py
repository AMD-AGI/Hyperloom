# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import pytest

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.common.perf_metric import (
    DECODE_SPEED_P50,
    GRADED_DURATION,
    GRADED_ERROR_RATE,
    GRADED_INTVTY_P50,
    GRADED_OUTPUT,
    GRADED_REQUESTS_TOTAL,
    GRADED_UNSERVED_REQUESTS,
    TPOT_P50_MS,
)
from hyperloom.contracts.measurement import AccuracyValue, RequestClasses, RoundValue, TestResult, Validity
from hyperloom_multibranch.rulegate.inferencex import InferenceXReading
from hyperloom_multibranch.rulegate.power import GPU_POWER_MAX_W, GPU_POWER_TOTAL_W, PowerReading
from hyperloom_multibranch.rulegate.readings import (
    GRADED_SHORT_REQUESTS,
    UnreadableResult,
    agentx_reading,
    dropped_requests,
    inferencex_reading,
    power_reading,
)

STRICT, FLEXIBLE, _, ACC = ACCURACY_METRICS
GSM8K = "gsm8k"
CONC = 64
MEASURE = "measure"
SCORES = (AccuracyValue(GSM8K, STRICT, 0.61), AccuracyValue(GSM8K, FLEXIBLE, 0.64))


def _result(*rounds: RoundValue, accuracy=SCORES, validity=Validity.SUCCEEDED, classes=()) -> TestResult:
    return TestResult("r1", validity, rounds=rounds, accuracy=tuple(accuracy), request_classes=tuple(classes))


def _classes(point: int, transport: int, empty: int | None, short: int | None) -> RequestClasses:
    no_content = None if empty is None else empty + short
    counts = (100, transport + no_content, transport, no_content) if no_content is not None else (None,) * 4
    reason = "" if empty is not None else "the export carries no output token count"
    return RequestClasses(point, "", None, *counts, empty, short, reason)


def _agentx_rounds(*classes: RequestClasses) -> TestResult:
    rounds = [RoundValue(MEASURE, None, {GRADED_INTVTY_P50: 40.0}) for _ in range(2)]
    return _result(RoundValue("warmup", None, {GRADED_INTVTY_P50: 1.0}), *rounds, accuracy=(), classes=classes)


def test_inferencex_reads_the_measure_rounds_at_the_graded_concurrency_and_the_strict_score():
    result = _result(
        RoundValue("warmup", CONC, {GRADED_OUTPUT: 500.0}),
        RoundValue(MEASURE, CONC, {GRADED_OUTPUT: 1000.0}),
        RoundValue(MEASURE, CONC, {GRADED_OUTPUT: 1020.0}),
        RoundValue(MEASURE, 128, {GRADED_OUTPUT: 1800.0}),
    )
    assert inferencex_reading(result, CONC) == InferenceXReading(1010.0, 0.61)


@pytest.mark.parametrize(
    ("accuracy", "score"),
    [
        ((AccuracyValue(GSM8K, FLEXIBLE, 0.64),), 0.64),
        ((AccuracyValue("mmlu", ACC, 0.70), AccuracyValue(GSM8K, STRICT, 0.61)), 0.70),
        ((AccuracyValue(GSM8K, "other,none", 0.99), AccuracyValue(GSM8K, FLEXIBLE, 0.64)), 0.64),
    ],
)
def test_the_eval_score_is_picked_as_the_old_flow_picks_it(accuracy, score):
    result = _result(RoundValue(MEASURE, CONC, {GRADED_OUTPUT: 1000.0}), accuracy=accuracy)
    assert inferencex_reading(result, CONC).accuracy == score


@pytest.mark.parametrize(
    "result",
    [
        _result(validity=Validity.MEASUREMENT_FAILED),
        _result(validity=Validity.CANDIDATE_FAILED),
        _result(RoundValue(MEASURE, 128, {GRADED_OUTPUT: 1000.0})),
        _result(RoundValue(MEASURE, CONC, {GRADED_INTVTY_P50: 40.0})),
        _result(RoundValue(MEASURE, CONC, {GRADED_OUTPUT: 1000.0}), accuracy=()),
        _result(RoundValue(MEASURE, CONC, {GRADED_OUTPUT: 1000.0}), accuracy=(AccuracyValue(GSM8K, "bleu", 0.3),)),
        _result(RoundValue(MEASURE, CONC, {GRADED_OUTPUT: 0.0})),
    ],
    ids=[
        "measurement-failed",
        "candidate-failed",
        "other-concurrency",
        "no-throughput",
        "no-score",
        "unknown-metric",
        "zero-throughput",
    ],
)
def test_inferencex_refuses_what_it_cannot_judge(result):
    with pytest.raises(UnreadableResult):
        inferencex_reading(result, CONC)


def test_the_dropped_requests_are_those_of_the_measure_rounds_at_the_graded_concurrency():
    result = _result(
        RoundValue("warmup", CONC, {GRADED_OUTPUT: 500.0}, completed_requests=90, failed_requests=10),
        RoundValue(MEASURE, CONC, {GRADED_OUTPUT: 1000.0}, completed_requests=99, failed_requests=1),
        RoundValue(MEASURE, CONC, {GRADED_OUTPUT: 1020.0}, completed_requests=98, failed_requests=2),
        RoundValue(MEASURE, 128, {GRADED_OUTPUT: 1800.0}, completed_requests=50, failed_requests=50),
    )
    assert dropped_requests(result, CONC) == 3


def test_a_graded_round_that_does_not_count_its_requests_leaves_the_drops_unread():
    result = _result(
        RoundValue(MEASURE, CONC, {GRADED_OUTPUT: 1000.0}, completed_requests=100, failed_requests=0),
        RoundValue(MEASURE, CONC, {GRADED_OUTPUT: 1020.0}),
    )
    with pytest.raises(UnreadableResult, match="does not count the requests it dropped in 1 of its rounds"):
        dropped_requests(result, CONC)
    assert inferencex_reading(result, CONC) == InferenceXReading(1010.0, 0.61)


def _powered(throughput: float, total: float, highest: float) -> dict[str, float]:
    return {GRADED_OUTPUT: throughput, GPU_POWER_TOTAL_W: total, GPU_POWER_MAX_W: highest}


def test_the_power_reading_is_the_mean_over_the_measure_rounds_at_the_graded_concurrency():
    result = _result(
        RoundValue("warmup", CONC, _powered(500.0, 2000.0, 600.0)),
        RoundValue(MEASURE, CONC, _powered(1000.0, 3300.0, 840.0)),
        RoundValue(MEASURE, CONC, _powered(1020.0, 3400.0, 860.0)),
        RoundValue(MEASURE, 128, _powered(1800.0, 3900.0, 990.0)),
    )
    assert power_reading(result, CONC) == PowerReading(3350.0, 850.0)


@pytest.mark.parametrize(
    "metrics",
    [
        {GRADED_OUTPUT: 1020.0},
        {GRADED_OUTPUT: 1020.0, GPU_POWER_TOTAL_W: 3400.0},
        {GRADED_OUTPUT: 1020.0, GPU_POWER_MAX_W: 860.0},
    ],
    ids=["no-power", "no-highest-card", "no-sum"],
)
def test_a_graded_round_that_reports_no_power_leaves_the_test_without_a_power_reading(metrics):
    measured = RoundValue(MEASURE, CONC, _powered(1000.0, 3300.0, 840.0))
    assert power_reading(_result(measured, RoundValue(MEASURE, CONC, metrics)), CONC) is None


def test_a_round_that_is_not_graded_does_not_need_a_power_reading():
    result = _result(
        RoundValue("warmup", CONC, {GRADED_OUTPUT: 500.0}),
        RoundValue(MEASURE, CONC, _powered(1000.0, 3300.0, 840.0)),
        RoundValue(MEASURE, 128, {GRADED_OUTPUT: 1800.0}),
    )
    assert power_reading(result, CONC) == PowerReading(3300.0, 840.0)


@pytest.mark.parametrize(
    "result",
    [_result(validity=Validity.MEASUREMENT_FAILED), _result(RoundValue(MEASURE, 128, _powered(1800.0, 3900.0, 990.0)))],
    ids=["measurement-failed", "other-concurrency"],
)
def test_the_power_of_a_result_with_no_graded_round_is_not_read(result):
    with pytest.raises(UnreadableResult):
        power_reading(result, CONC)


def test_agentx_carries_the_power_figures_only_when_every_measure_round_reports_them():
    first = {GRADED_INTVTY_P50: 40.0, GPU_POWER_TOTAL_W: 3300.0, GPU_POWER_MAX_W: 840.0}
    second = {GRADED_INTVTY_P50: 42.0, GPU_POWER_TOTAL_W: 3400.0, GPU_POWER_MAX_W: 860.0}
    warmup = RoundValue("warmup", None, {GRADED_INTVTY_P50: 1.0})
    both = _result(warmup, RoundValue(MEASURE, None, first), RoundValue(MEASURE, None, second), accuracy=())
    assert PowerReading.of(agentx_reading(both, GRADED_INTVTY_P50)) == PowerReading(3350.0, 850.0)
    unsampled = RoundValue(MEASURE, None, {GRADED_INTVTY_P50: 42.0})
    one = _result(warmup, RoundValue(MEASURE, None, first), unsampled, accuracy=())
    assert PowerReading.of(agentx_reading(one, GRADED_INTVTY_P50)) is None


def test_agentx_averages_the_measure_rounds_and_leaves_out_a_metric_one_round_lacks():
    result = _result(
        RoundValue("warmup", None, {GRADED_INTVTY_P50: 1.0}),
        RoundValue(MEASURE, None, {GRADED_INTVTY_P50: 40.0, GRADED_DURATION: 600.0, GRADED_ERROR_RATE: 0.0}),
        RoundValue(MEASURE, None, {GRADED_INTVTY_P50: 42.0, GRADED_DURATION: 610.0}),
        accuracy=(),
    )
    assert agentx_reading(result, GRADED_INTVTY_P50) == {GRADED_DURATION: 605.0, GRADED_INTVTY_P50: 41.0}


def test_agentx_reads_the_decode_speed_as_the_inverse_of_the_mean_tpot():
    result = _result(
        RoundValue("warmup", None, {GRADED_INTVTY_P50: 1.0, TPOT_P50_MS: 100.0}),
        RoundValue(MEASURE, None, {GRADED_INTVTY_P50: 40.0, TPOT_P50_MS: 20.0}),
        RoundValue(MEASURE, None, {GRADED_INTVTY_P50: 42.0, TPOT_P50_MS: 30.0}),
        accuracy=(),
    )
    reading = agentx_reading(result, GRADED_INTVTY_P50)
    assert reading[TPOT_P50_MS] == 25.0
    assert reading[DECODE_SPEED_P50] == pytest.approx(40.0)


@pytest.mark.parametrize(
    "tpots",
    [(20.0, None), (0.0, 0.0)],
    ids=["a-round-without-tpot", "zero-tpot"],
)
def test_agentx_has_no_decode_speed_without_a_positive_tpot_in_every_round(tpots):
    rounds = (
        RoundValue(MEASURE, None, {GRADED_INTVTY_P50: 40.0, **({} if tpot is None else {TPOT_P50_MS: tpot})})
        for tpot in tpots
    )
    assert DECODE_SPEED_P50 not in agentx_reading(_result(*rounds, accuracy=()), GRADED_INTVTY_P50)


@pytest.mark.parametrize(
    "result",
    [
        _result(validity=Validity.MEASUREMENT_FAILED),
        _result(RoundValue("warmup", None, {GRADED_INTVTY_P50: 1.0})),
        _result(RoundValue(MEASURE, None, {GRADED_DURATION: 600.0, GRADED_ERROR_RATE: 0.0})),
    ],
    ids=["measurement-failed", "no-measure-round", "no-p50"],
)
def test_agentx_refuses_what_it_cannot_judge(result):
    with pytest.raises(UnreadableResult):
        agentx_reading(result, GRADED_INTVTY_P50)


def test_agentx_sums_the_unserved_and_the_short_requests_over_the_measured_rounds():
    reading = agentx_reading(_agentx_rounds(_classes(0, 1, 2, 3), _classes(1, 4, 0, 5)), GRADED_INTVTY_P50)
    assert reading[GRADED_UNSERVED_REQUESTS] == 7.0
    assert reading[GRADED_SHORT_REQUESTS] == 8.0
    assert reading[GRADED_REQUESTS_TOTAL] == 200.0


@pytest.mark.parametrize(
    "classes",
    [(), (_classes(0, 1, 2, 3),), (_classes(0, 1, 2, 3), _classes(1, 0, None, None))],
    ids=["no-classes", "a-round-without-classes", "an-uncounted-round"],
)
def test_agentx_leaves_the_request_classes_out_when_a_round_does_not_count_them(classes):
    reading = agentx_reading(_agentx_rounds(*classes), GRADED_INTVTY_P50)
    assert GRADED_UNSERVED_REQUESTS not in reading
    assert GRADED_SHORT_REQUESTS not in reading


def test_agentx_sums_the_requests_of_rounds_that_counted_them_but_did_not_classify_the_failures():
    unsplit = RequestClasses(1, "", None, 100, 3, 1, 2, None, None, "the export carries no output token count")
    reading = agentx_reading(_agentx_rounds(_classes(0, 1, 2, 3), unsplit), GRADED_INTVTY_P50)
    assert GRADED_UNSERVED_REQUESTS not in reading
    assert reading[GRADED_REQUESTS_TOTAL] == 200.0


@pytest.mark.parametrize(
    "classes",
    [
        (),
        (_classes(0, 1, 2, 3),),
        (_classes(0, 1, 2, 3), RequestClasses(1, "", None, reason="the round left no export")),
    ],
    ids=["no-classes", "a-round-without-classes", "an-uncounted-round"],
)
def test_agentx_leaves_the_requests_total_out_when_a_round_does_not_count_its_requests(classes):
    assert GRADED_REQUESTS_TOTAL not in agentx_reading(_agentx_rounds(*classes), GRADED_INTVTY_P50)
