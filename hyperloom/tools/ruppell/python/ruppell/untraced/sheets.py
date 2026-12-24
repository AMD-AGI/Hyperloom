# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Between a report's tables and the estimators.

A report has, for each rank and step kind, the kernels a traced step runs and their recorded time (birdeye's
``steps`` table), and every recorded step's period on the host, traced or not, by the requests it ran
(``step_periods``). ``inputs`` makes a step kind's ``Inputs`` from those rows, as plain dicts; ``row``,
``summary`` and ``sentences`` turn the answers back into a table's row, an entry of the report's JSON and the
lines a report prints.

A kind's periods are taken at the numbers of requests that have ``steps.MIN_STEPS`` or more steps of each sort:
the traced period is the median of the traced medians over them, and the untraced period is that less the median
of the differences, which is how the report already says what tracing costs a step. A kind with no such number
of requests has no untraced period, and the estimator that needs one says so.
"""

from __future__ import annotations

import statistics
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ruppell.untraced import Estimate, Inputs, answer, estimate
from ruppell.untraced.steps import MIN_STEPS

RANK, KIND, STEPS = "rank", "step kind", "steps"
KERNELS, KERNEL_US = "kernels per step_mean", "kernel time (µs) per step_median"
REQUESTS, TRACED, PERIOD_US = "requests", "traced", "host period (µs)_median"
YES, NO = "yes", "no"
# the keys of a kind's entry in a report's JSON
ESTIMATOR, RECORDED, UNTRACED = "estimator", "recorded_us", "untraced_us"
IN_RECORDS, RESTS_ON = "in_the_records", "rests_on"

#: The columns of the table of answers, one row a rank and step kind.
COLUMNS = (
    RANK,
    KIND,
    ESTIMATOR,
    "kernels per step",
    "kernel time (µs) per step_recorded",
    "kernel time (µs) per step_low",
    "kernel time (µs) per step_high",
    "cost (µs) per kernel_low",
    "cost (µs) per kernel_high",
    "rests on",
)


def _periods(rows: Sequence[Mapping], rank: str, kind: str) -> Tuple[Optional[float], Optional[float], int, int]:
    """A kind's traced period, its untraced period (None when no number of requests has enough steps of each
    sort), and the traced and untraced steps they are over."""
    by: Dict[object, Dict[str, Tuple[int, float]]] = {}
    for r in rows:
        if r[RANK] == rank and r[KIND] == kind:
            by.setdefault(r[REQUESTS], {})[r[TRACED]] = (int(r[STEPS]), float(r[PERIOD_US]))
    both = [v for v in by.values() if min(v.get(YES, (0, 0.0))[0], v.get(NO, (0, 0.0))[0]) >= MIN_STEPS]
    if both:
        traced = statistics.median(v[YES][1] for v in both)
        longer = statistics.median(v[YES][1] - v[NO][1] for v in both)
        return traced, traced - longer, sum(v[YES][0] for v in both), sum(v[NO][0] for v in both)
    only = [v[YES] for v in by.values() if YES in v]
    if not only:
        return None, None, 0, 0
    return statistics.median(p for _, p in only), None, sum(n for n, _ in only), 0


def inputs(
    steps_rows: Sequence[Mapping],
    period_rows: Sequence[Mapping],
    rank: str,
    references: Optional[Mapping[str, float]] = None,
) -> List[Inputs]:
    """One ``Inputs`` a step kind of ``rank`` that has traced steps with kernels, from the rows of the ``steps``
    and ``step_periods`` tables (each a dict by column). ``references``: an untraced step period a kind, in
    microseconds, given from outside."""
    out: List[Inputs] = []
    for r in steps_rows:
        if r[RANK] != rank or not float(r[KERNELS] or 0):
            continue
        traced, untraced, n_traced, n_untraced = _periods(period_rows, rank, r[KIND])
        if traced is None:
            continue
        out.append(
            Inputs(
                kind=r[KIND],
                traced_period_us=traced,
                untraced_period_us=untraced,
                kernels_per_step=float(r[KERNELS]),
                kernel_us_per_step=float(r[KERNEL_US]),
                steps_traced=n_traced,
                steps_untraced=n_untraced,
                reference_period_us=(references or {}).get(r[KIND]),
            )
        )
    return out


def answers(found: Sequence[Inputs]) -> List[Estimate]:
    """The estimate a report prints for each step kind that has one."""
    best = (answer(estimate(i)) for i in found)
    return [e for e in best if e is not None]


def row(rank: str, e: Estimate, kernels_per_step: float) -> list:
    """An answer as a row of ``COLUMNS``."""
    return [
        rank,
        e.kind,
        e.estimator,
        kernels_per_step,
        e.recorded_us,
        e.untraced_us.low,
        e.untraced_us.high,
        e.cost_us_per_kernel.low,
        e.cost_us_per_kernel.high,
        e.rests_on,
    ]


def summary(found: Sequence[Estimate]) -> Dict[str, dict]:
    """The answers as an entry of a report's JSON: by step kind, the recorded kernel time a step, the pair
    without the tracer, the cost a kernel, whether the records hold what tracing costs, the estimator and what it
    rests on."""
    return {
        e.kind: {
            ESTIMATOR: e.estimator,
            RECORDED: e.recorded_us,
            UNTRACED: [e.untraced_us.low, e.untraced_us.high],
            "cost_us_per_kernel": [e.cost_us_per_kernel.low, e.cost_us_per_kernel.high],
            IN_RECORDS: e.untraced_us.high < e.recorded_us,
            RESTS_ON: e.rests_on,
        }
        for e in found
    }


def sentences(rank: str, entry: Optional[Mapping[str, Mapping]]) -> List[str]:
    """What a report says of the kernel time without the tracer on ``rank``, from ``summary``'s entry as the
    report's JSON holds it: one line, or none."""
    parts = []
    for kind, e in sorted((entry or {}).items()):
        low, high = e[UNTRACED]
        pair = f"{low:,.1f} to {high:,.1f} µs"
        if e[IN_RECORDS]:
            parts.append(
                f"a traced {kind} step's kernels record {e[RECORDED]:,.1f} µs, more than the step takes "
                f"untraced: the records hold what tracing costs, and without the tracer the kernels take {pair}"
            )
        else:
            parts.append(
                f"a traced {kind} step's kernels record {e[RECORDED]:,.1f} µs, which fits in the untraced "
                f"step: without the tracer they take {pair}, the record at most"
            )
    if not parts:
        return []
    rests = "; ".join(sorted({e[RESTS_ON] for e in entry.values()}))
    return [f"Kernel time without the tracer on {rank}: " + "; ".join(parts) + f" ({rests})."]
