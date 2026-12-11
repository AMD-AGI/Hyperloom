# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the rule gate compares, read from a measured test: its measure-phase rounds and its eval score."""

from __future__ import annotations

import statistics

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.common.perf_metric import (
    DECODE_SPEED_P50,
    E2EL_MEAN_MS,
    GRADED_OUTPUT,
    GRADED_REQUESTS_TOTAL,
    GRADED_UNSERVED_REQUESTS,
    decode_speed_of,
)
from hyperloom.contracts.measurement import RequestClasses, RoundValue, TestResult, Validity
from hyperloom_multibranch.rulegate.inferencex import InferenceXReading
from hyperloom_multibranch.rulegate.power import PowerReading

_MEASURE = "measure"
#: Requests answered with output tokens the client still counted failed, summed over the measured rounds.
GRADED_SHORT_REQUESTS = "graded_short_requests"


class UnreadableResult(ValueError):
    """A result the rule gate does not judge: no successful measurement, or without what its rule compares."""


def inferencex_reading(result: TestResult, concurrency: int) -> InferenceXReading:
    """The mean graded throughput of the measure-phase rounds at ``concurrency``, and the test's eval score."""
    return _inferencex(result, _graded_throughput(result, concurrency), eval_score(result))


def unscored_reading(result: TestResult, concurrency: int) -> InferenceXReading:
    """The mean graded throughput of a test that ran no eval, with no score."""
    return _inferencex(result, _graded_throughput(result, concurrency), None)


def graded_latency_ms(result: TestResult, concurrency: int) -> float | None:
    """The mean end-to-end latency of the measure-phase rounds at ``concurrency``; ``None`` when one reports none."""
    rounds = _graded(result, concurrency)
    if any(E2EL_MEAN_MS not in r.metrics for r in rounds):
        return None
    return statistics.fmean(r.metrics[E2EL_MEAN_MS] for r in rounds)


def dropped_requests(result: TestResult, concurrency: int) -> int:
    """The requests the measure-phase rounds at ``concurrency`` sent but did not complete; a candidate whose round does
    not count them is not judged, since its throughput may be over fewer requests than were sent."""
    rounds = _graded(result, concurrency)
    counts = [r.failed_requests for r in rounds if r.failed_requests is not None]
    if len(counts) < len(rounds):
        uncounted = len(rounds) - len(counts)
        raise UnreadableResult(
            f"{result.request_id} does not count the requests it dropped in {uncounted} of its rounds"
        )
    return sum(counts)


def power_reading(result: TestResult, concurrency: int) -> PowerReading | None:
    """What the test's serving cards drew over its measure-phase rounds at ``concurrency``, each figure the mean over
    them; ``None`` when one of them reports no power, which a power budget reads as unmeasured."""
    rounds = [PowerReading.of(r.metrics) for r in _graded(result, concurrency)]
    measured = [reading for reading in rounds if reading is not None]
    if len(measured) < len(rounds):
        return None
    return PowerReading(
        statistics.fmean(reading.total_w for reading in measured),
        statistics.fmean(reading.max_w for reading in measured),
    )


def eval_score(result: TestResult) -> float:
    """Read as the old flow reads it: the first task reporting one of ``ACCURACY_METRICS``, by that order."""
    _require_measurement(result)
    by_task: dict[str, dict[str, float]] = {}
    for value in result.accuracy:
        by_task.setdefault(value.task, {})[value.metric] = value.score
    for scores in by_task.values():
        for metric in ACCURACY_METRICS:
            if metric in scores:
                return scores[metric]
    raise UnreadableResult(f"{result.request_id} has no eval score of {', '.join(ACCURACY_METRICS)}")


def agentx_reading(result: TestResult, graded: str) -> dict[str, float]:
    """Each metric every measure-phase round reports, averaged over them, and the request classes summed over them.

    A guard or comparability metric some round lacks stays out, so the comparison fails closed on it rather than
    trusting a partial reading; without the ``graded`` metric there is nothing to compare. The decode speed is the
    inverse of the mean TPOT, ``1000 / tpot_p50_ms`` on the average over rounds rather than the average of each
    round's inverse, read only where that TPOT is positive. No round reports it, so a test's rounds record what they
    did.
    """
    rounds = _measured(result)
    if not rounds:
        raise UnreadableResult(f"{result.request_id} has no measure-phase round")
    shared = set(rounds[0].metrics).intersection(*(r.metrics for r in rounds[1:]))
    if graded not in shared:
        raise UnreadableResult(f"{result.request_id} does not report {graded} in every measure-phase round")
    reading = {key: statistics.fmean(r.metrics[key] for r in rounds) for key in sorted(shared)}
    decode_speed = decode_speed_of(reading)
    if decode_speed is not None:
        reading[DECODE_SPEED_P50] = decode_speed
    return {**reading, **_request_classes(result.request_classes, len(rounds))}


def _request_classes(classes: tuple[RequestClasses, ...], measured: int) -> dict[str, float]:
    """Each count only when every measured round counted it: an uncounted round is no "none"."""
    if len(classes) != measured:
        return {}
    counts: dict[str, float] = {}
    if all(c.requests_total is not None for c in classes):
        counts[GRADED_REQUESTS_TOTAL] = float(sum(c.requests_total for c in classes))
    if all(c.failed_empty is not None and c.failed_transport is not None for c in classes):
        counts[GRADED_UNSERVED_REQUESTS] = float(sum(c.failed_transport + c.failed_empty for c in classes))
        counts[GRADED_SHORT_REQUESTS] = float(sum(c.failed_short for c in classes))
    return counts


def _graded_throughput(result: TestResult, concurrency: int) -> float:
    rounds = _graded(result, concurrency)
    missing = [r for r in rounds if GRADED_OUTPUT not in r.metrics]
    if missing:
        raise UnreadableResult(f"{result.request_id} reports no {GRADED_OUTPUT} in {len(missing)} of its rounds")
    return statistics.fmean(r.metrics[GRADED_OUTPUT] for r in rounds)


def _inferencex(result: TestResult, throughput: float, score: float | None) -> InferenceXReading:
    try:
        return InferenceXReading(throughput, score)
    except ValueError as error:
        raise UnreadableResult(f"{result.request_id}: {error}") from error


def _measured(result: TestResult) -> list[RoundValue]:
    _require_measurement(result)
    return [r for r in result.rounds if r.phase == _MEASURE]


def _graded(result: TestResult, concurrency: int) -> list[RoundValue]:
    rounds = [r for r in _measured(result) if r.concurrency == concurrency]
    if not rounds:
        raise UnreadableResult(f"{result.request_id} has no measure-phase round at concurrency {concurrency}")
    return rounds


def _require_measurement(result: TestResult) -> None:
    if result.validity is not Validity.SUCCEEDED:
        raise UnreadableResult(f"{result.request_id} is {result.validity.value}, not a measurement")


__all__ = [
    "GRADED_SHORT_REQUESTS",
    "UnreadableResult",
    "agentx_reading",
    "dropped_requests",
    "eval_score",
    "graded_latency_ms",
    "inferencex_reading",
    "power_reading",
    "unscored_reading",
]
