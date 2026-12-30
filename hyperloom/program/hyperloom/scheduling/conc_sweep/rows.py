# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The rows of a conc sweep's report: what one test of an arm leaves for each of its concurrencies, and which rows of an
earlier run a later one keeps."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from hyperloom.contracts.measurement import TestResult, Validity

BASELINE, OPTIMIZED = "baseline", "optimized"
MEASURE_PHASE = "measure"
SKIPPED_BUDGET = "skipped_budget"
SUCCEEDED = "succeeded"


def points_of(arm: str, concs: Sequence[int], result: TestResult) -> list[dict[str, Any]]:
    """One report row per concurrency of ``concs``: the mean of every metric over the test's measure rounds there,
    and the node the test ran on, ``None`` when its result names none."""
    measured: defaultdict[int, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in result.rounds:
        if row.phase == MEASURE_PHASE and row.concurrency in concs:
            for key, value in row.metrics.items():
                measured[row.concurrency][key].append(value)
    node = None if result.sandbox is None else result.sandbox.node_name
    rows = []
    for conc in concs:
        metrics = {key: statistics.fmean(values) for key, values in measured[conc].items()}
        ok = result.validity is Validity.SUCCEEDED and bool(metrics)
        error = None if ok else result.failure_reason or "the test measured nothing at this concurrency"
        status = SUCCEEDED if ok else "failed"
        row = {"arm": arm, "conc": conc, "status": status, "request_id": result.request_id, "error": error}
        rows.append({**row, "node": node, **metrics})
    return rows


def failed_points(arm: str, concs: Sequence[int], error: str) -> list[dict[str, Any]]:
    """One report row per concurrency of a test that ended without a result: failed, with ``error``."""
    return [{"arm": arm, "conc": conc, "status": "failed", "error": error} for conc in concs]


def arm_name(arm: str, concs: Sequence[int]) -> str:
    return f"{arm}-c{'-'.join(map(str, concs))}"


def kept_arms(points: Mapping[str, Mapping[str, Any]], arms: int, here: str) -> set[str]:
    """The arms of one concurrency whose earlier points a run on the node ``here`` keeps; ``points`` is each arm's
    measured point there, ``arms`` how many arms the sweep runs.

    A point measured on this node is kept: what its concurrency still lacks is measured here, beside it. So is one
    whose row names no node, as a result without sandbox facts leaves it: nothing says it was measured elsewhere. A
    point measured on another node is kept only where the concurrency is whole, every arm measured on that one
    node: half a pair from elsewhere would be compared with a half measured here, and the two nodes' difference
    would read as the change's.
    """
    elsewhere = {arm for arm, point in points.items() if point.get("node") not in (None, here)}
    whole = len(points) == arms and len({point.get("node") for point in points.values()}) == 1
    return set(points) if whole else set(points) - elsewhere


def points_left_for_time(report: Mapping[str, Any]) -> int:
    """How many points of a sweep's ``report`` ended without a test of theirs having ended: those not started because
    they would have ended past the sweep's deadline (:data:`SKIPPED_BUDGET`), and those whose test was taken back
    before it ended, which leave no row. A later run with more time measures them. A point that was measured and
    failed, or whose test the toolbox refused or failed in the sweep itself, is none of them: its test ended, and the
    report says how.

    It tells two sweeps apart that both end ``partial``: one that ran out of time, which a run that follows can go on
    with, and one that is as done as it gets. A sweep that measured nothing (``skipped``) has none."""

    arms = [BASELINE] if report[OPTIMIZED].get("commit") is None else [BASELINE, OPTIMIZED]
    left = 0
    for arm in arms:
        rows = {point["conc"]: point["status"] for point in report[arm]["points"]}
        left += sum(1 for conc in report.get("concs", ()) if rows.get(conc, SKIPPED_BUDGET) == SKIPPED_BUDGET)
    return left


def sweep_went_on(before: Mapping[str, Any] | None, after: Mapping[str, Any] | None) -> bool:
    """Whether the run of a sweep that left the report ``after`` got further than the one that left ``before``: a point
    more was measured, or a test ended for one that had been left for want of time. With no report before it, a run is
    taken to have."""

    if before is None or after is None:
        return True
    return points_left_for_time(after) < points_left_for_time(before) or _measured(after) > _measured(before)


def _measured(report: Mapping[str, Any]) -> int:
    return sum(point["status"] == SUCCEEDED for arm in (BASELINE, OPTIMIZED) for point in report[arm]["points"])


__all__ = [
    "BASELINE",
    "MEASURE_PHASE",
    "OPTIMIZED",
    "SKIPPED_BUDGET",
    "SUCCEEDED",
    "arm_name",
    "failed_points",
    "kept_arms",
    "points_left_for_time",
    "points_of",
    "sweep_went_on",
]
