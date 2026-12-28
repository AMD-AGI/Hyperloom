# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's root measured again in FINAL, beside the candidates.

The session's baseline is measured at its start, hours before FINAL measures the commit it hands on. A machine that was
slow then, or an engine that still compiled, leaves a baseline that is too low, and a gain over it that is too high.
So FINAL cold-starts the root in the same queue as its candidates, and the gain it reports is over that value.

One cold start that reads what the baseline does, within :func:`drift_bar`, settles it. Otherwise one of the two is off,
and the root is started again: until two starts agree, or :data:`MOST_ROOT_TESTS` were made, and their median counts.
A start that measured nothing counts as one of them, in whichever leg on this node it was made, and a value no two
starts agree on is said to be one. A value that still differs from the baseline by more than that is said as a warning
(:attr:`RootBeside.warning`): what the session recorded before FINAL was read against that baseline.
"""

from __future__ import annotations

import statistics
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from hyperloom.common.gain_math import gain_pct
from hyperloom.contracts.toolbox import RequestRejected, TestWithdrawn
from hyperloom.scheduling.final_steps import Step

#: What the root is called among FINAL's steps.
ROOT_LABEL = "root"
#: How many cold starts of the root FINAL makes at most.
MOST_ROOT_TESTS = 3
#: How far apart two measurements of the root may read before one of them is taken to be off, in percent.
DRIFT_PCT = 2.0


@dataclass(frozen=True)
class RootStart:
    """What one cold start of the root left: the ``value`` it read, or in ``error`` why it read none."""

    value: float | None = None
    error: str = ""


#: The cold starts of the root, each a step of its own: a FINAL that a leg cut goes on after the last one that ended,
#: with a value or without.
COLD_STARTS = tuple(Step(f"cold-start-{number}", RootStart) for number in range(1, MOST_ROOT_TESTS + 1))


@dataclass(frozen=True)
class RootBeside:
    """The root as FINAL measured it: ``value``, the median of its cold starts ``values``, ``None`` when none measured;
    the session's ``baseline`` and how far, in percent, that lies from ``value`` (``baseline_off_pct``); what a reader
    of the gains must know, in ``warning``, empty when the two agree; and whether a second measurement of the root,
    the baseline or another cold start, reads the same (``confirmed``, :func:`settled`)."""

    baseline: float
    values: tuple[float, ...] = ()
    value: float | None = None
    baseline_off_pct: float | None = None
    warning: str = ""
    confirmed: bool = False


def drift_bar(bar_pct: float) -> float:
    """How far apart two measurements of the root may read, in a session whose smallest gain is ``bar_pct``."""

    return max(DRIFT_PCT, bar_pct)


def settled(values: Sequence[float], baseline: float, drift_pct: float) -> bool:
    """Whether the cold starts ``values`` say what the root measures: one does when it reads what ``baseline`` does, and
    more when two of them read the same."""

    ordered = sorted(values if len(values) > 1 else (*values, baseline))
    return any(_apart_pct(low, high) <= drift_pct for low, high in zip(ordered, ordered[1:], strict=False))


def root_beside(values: Sequence[float], baseline: float, drift_pct: float, error: str = "") -> RootBeside:
    """What the cold starts ``values`` say against the session's ``baseline``; ``error`` is why there are no more."""

    if not values:
        warning = (
            f"the root was not measured beside the candidates ({error or 'no reason given'}), so no gain over it is"
            " reported: the one over the session's baseline is not checked"
        )
        return RootBeside(baseline, warning=warning)
    value = statistics.median(values)
    off = gain_pct(baseline, value)
    warnings = []
    if _apart_pct(value, baseline) > drift_pct and off is not None:
        lower = baseline < value
        warnings.append(
            f"the session's baseline ({baseline:.2f}) is {abs(off):.1f}% {'below' if lower else 'above'} the root as it"
            f" was measured beside the candidates ({value:.2f}): every gain recorded over that baseline before FINAL is"
            f" too {'high' if lower else 'low'}"
        )
    confirmed = settled(values, baseline, drift_pct)
    if not confirmed:
        warnings.append(f"no two tests of the root agree on {value:.2f}{f' ({error})' if error else ''}")
    return RootBeside(baseline, tuple(values), value, off, "; ".join(warnings), confirmed)


async def cold_started(
    start: Callable[[Step[RootStart]], Awaitable[RootStart | None]], baseline: float, drift_pct: float
) -> RootBeside | None:
    """The root by its cold starts, which ``start`` makes one of at a time, until they say what it measures
    (:func:`settled`) or were all made; ``None`` when ``start`` left one to a later leg."""

    values: list[float] = []
    error = ""
    for step in COLD_STARTS:
        try:
            ended = await start(step)
        except (TestWithdrawn, RequestRejected) as exc:
            error = str(exc)
            break
        if ended is None:
            return None
        if ended.value is None:
            error = ended.error
            continue
        values.append(ended.value)
        if settled(values, baseline, drift_pct):
            break
    return root_beside(values, baseline, drift_pct, error)


def _apart_pct(one: float, other: float) -> float:
    low, high = sorted((one, other))
    return float("inf") if low <= 0 else (high / low - 1.0) * 100.0


__all__ = [
    "COLD_STARTS",
    "DRIFT_PCT",
    "MOST_ROOT_TESTS",
    "ROOT_LABEL",
    "RootBeside",
    "RootStart",
    "cold_started",
    "drift_bar",
    "root_beside",
    "settled",
]
