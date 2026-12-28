# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The PRELUDE baseline the rule gate writes, and what judging a candidate reads back from it.

The root's value, its eval score and the bar are set once at PRELUDE and hold for the whole session, so every candidate
is held to the same bar; judging reads them back from the record, so nothing it judges by lives only in memory.
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Mapping, Sequence

from hyperloom.common.perf_metric import (
    BASELINE_OVER_LATENCY_BUDGET,
    BASELINE_OVER_LATENCY_BUDGET_EXPLANATION,
    GRADED_DURATION,
    GRADED_ERROR_RATE,
    GRADED_OUTPUT,
    latency_veto_reason,
)
from hyperloom.contracts.measurement import Purpose, TestResult
from hyperloom.contracts.judgement import ACCURACY_SCORE
from hyperloom.contracts.blackboard.interfaces import CommitQuery, GateRecords
from hyperloom.contracts.blackboard.records import BaselineRecord, TestRecord
from hyperloom.rulegate.accuracy import baseline_accuracy
from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom.rulegate.inferencex import DispersionThreshold, InferenceXBaseline, relative_spread_pct
from hyperloom.rulegate.power import PowerBudget, PowerReading
from hyperloom.rulegate.readings import (
    UnreadableResult,
    agentx_reading,
    graded_latency_ms,
    inferencex_reading,
    power_reading,
)

logger = logging.getLogger(__name__)

# Without these and the objective's metric and guards an AgentX comparison is graded on nothing, or found incomparable
# or guard-broken for every candidate.
_AGENTX_COMPARABILITY = (GRADED_DURATION, GRADED_ERROR_RATE)


class BaselineOverBudget(ValueError):
    """The root's own baselines break a session budget, so no candidate measured against them could clear it."""


def require_baseline_latency(
    baselines: Sequence[TestRecord], root_commit: str, concurrency: int, budget_ms: float
) -> None:
    """Raise :class:`BaselineOverBudget` when the mean end-to-end latency of the root's ``baselines`` is over
    ``budget_ms``, or one of them reports none."""
    latencies = [graded_latency_ms(_root_result(record, root_commit), concurrency) for record in baselines]
    measured = None if None in latencies else statistics.fmean(latencies)
    veto = latency_veto_reason(measured, budget_ms)
    if veto:
        seen = "reported no end-to-end latency" if measured is None else f"measured {measured:.1f} ms"
        raise BaselineOverBudget(
            f"{BASELINE_OVER_LATENCY_BUDGET} ({veto}): the budget is {budget_ms:g} ms and the baseline {seen}. "
            f"{BASELINE_OVER_LATENCY_BUDGET_EXPLANATION}"
        )


class BaselinePowerError(ValueError):
    """A root test the baseline is read from breaks the session's power budget, or left its power unmeasured."""


def _require_within_budget(budget: PowerBudget, request_id: str, reading: PowerReading | None) -> None:
    """Raise :class:`BaselinePowerError` unless the root test ``request_id``, which drew ``reading``, keeps ``budget``:
    every candidate is held to the budget as the root is, so a session whose root breaks it can commit nothing."""
    defect = budget.defect(reading)
    if not defect:
        return
    ceilings = " and ".join(
        f"{watts:g} W {scope}"
        for watts, scope in (
            (budget.total_w, "in total (--max-power-w)"),
            (budget.per_gpu_w, "per GPU (--max-per-gpu-power-w)"),
        )
        if watts is not None
    )
    if reading is None:
        drew = "its measured rounds report no valid power (see reasons in the power section of their report.json)"
    else:
        drew = f"its serving cards drew {reading.total_w:.1f} W in total and {reading.max_w:.1f} W on the highest card"
    raise BaselinePowerError(f"the root test {request_id} is {defect}: {drew}, under a power budget of {ceilings}")


async def write_inferencex_baseline(
    store: GateRecords,
    root_commit: str,
    baselines: Sequence[TestRecord],
    concurrency: int,
    budget: PowerBudget = PowerBudget(),
) -> BaselineRecord:
    """Fewer than two baselines, or a mean eval score below the floor, fails PRELUDE, and so does any of the baselines
    breaking ``budget`` (:class:`BaselinePowerError`), one the bar leaves out included. The root's value and the bar
    are read from the baselines :attr:`DispersionThreshold.kept` keeps, all but one far off the others."""
    results = [_root_result(record, root_commit) for record in baselines]
    readings = [inferencex_reading(result, concurrency) for result in results]
    for record, result in zip(baselines, results):
        _require_within_budget(budget, record.request_id, power_reading(result, concurrency))
    throughputs = tuple(reading.throughput for reading in readings)
    threshold = DispersionThreshold(throughputs)
    if threshold.kept != throughputs:
        logger.warning(
            "the root's baselines %s leave out one far off the others: the bar reads %s", throughputs, threshold.kept
        )
    accuracy = baseline_accuracy([reading.accuracy for reading in readings])
    record = BaselineRecord(
        root_commit,
        values={GRADED_OUTPUT: statistics.fmean(threshold.kept), ACCURACY_SCORE: accuracy},
        dispersion_pct={GRADED_OUTPUT: threshold.spread_pct},
        threshold_pct={GRADED_OUTPUT: threshold.threshold_pct},
        request_ids=tuple(record.request_id for record in baselines),
    )
    await store.write_baseline(record)
    return record


async def read_inferencex_baseline(store: CommitQuery) -> InferenceXBaseline:
    current = await store.baseline()
    return InferenceXBaseline(
        current.threshold_pct[GRADED_OUTPUT],
        current.values[ACCURACY_SCORE],
    )


async def write_agentx_baseline(
    store: GateRecords,
    root_commit: str,
    baselines: Sequence[TestRecord],
    objective: AgentXObjective,
    budget: PowerBudget = PowerBudget(),
) -> BaselineRecord:
    """The baseline read from the root tests ``baselines``, two or more: the median of each metric all of them report,
    its bar on ``objective``. One that breaks ``budget`` fails PRELUDE (:class:`BaselinePowerError`), and so does one
    without a metric every comparison reads."""
    readings = [agentx_root_reading(_root_result(record, root_commit), objective, budget) for record in baselines]
    objectives = [reading[objective.metric] for reading in readings]
    logger.info("the root's %d baselines read %s on %s", len(readings), objectives, objective.metric)
    shared = sorted(set(readings[0]).intersection(*readings[1:]))
    record = BaselineRecord(
        root_commit,
        values={key: statistics.median(reading[key] for reading in readings) for key in shared},
        dispersion_pct={objective.metric: relative_spread_pct(objectives)},
        threshold_pct={objective.metric: objective.bar_pct},
        request_ids=tuple(record.request_id for record in baselines),
    )
    await store.write_baseline(record)
    return record


def agentx_root_reading(result: TestResult, objective: AgentXObjective, budget: PowerBudget) -> Mapping[str, float]:
    """What the root test's ``result`` reads. Raises :class:`BaselinePowerError` when it breaks ``budget`` and
    :class:`UnreadableResult` without a metric every comparison reads: no baseline holds such a test."""
    reading = agentx_reading(result, objective.metric)
    _require_within_budget(budget, result.request_id, PowerReading.of(reading))
    required = (objective.metric, *(guard.metric for guard in objective.guards), *_AGENTX_COMPARABILITY)
    missing = [key for key in required if key not in reading]
    if missing:
        raise UnreadableResult(f"the AgentX baseline {result.request_id} does not report {', '.join(missing)}")
    return reading


def _root_result(record: TestRecord, root_commit: str) -> TestResult:
    if record.request.purpose is not Purpose.BASELINE or record.request.parent_commit != root_commit:
        raise ValueError(f"{record.request_id} is not a baseline test of the root {root_commit}")
    if record.result is None:
        raise UnreadableResult(f"{record.request_id} has no result yet")
    return record.result


__all__ = [
    "BaselineOverBudget",
    "BaselinePowerError",
    "agentx_root_reading",
    "read_inferencex_baseline",
    "require_baseline_latency",
    "write_agentx_baseline",
    "write_inferencex_baseline",
]
