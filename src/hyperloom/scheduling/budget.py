# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's wall-clock budget: EXPLORE ends as late as still lets FINAL start.

EXPLORE runs until one longest root test of the baseline (one test of this workload) and one CLOSE grace are left: the
grace for EXPLORE to wind down so that FINAL starts before the deadline, the test for FINAL's validation, whose tests
run concurrently. FINAL waits for the validation tests it started, past the deadline and the hard stop if need be, so
its reserve is the time it is expected to take, not a bound on it. CLOSE keeps nothing before the deadline: the deadline
plus the CLOSE grace is the hard stop, and a FINAL that ends later leaves CLOSE one CLOSE grace from its end. A GPU-hour
budget keeps FINAL its share (:data:`MB_FINAL_SHARE`): EXPLORE ends once the tests' GPU time plus the card time any
lease holds has used the rest of it. A session that runs inside a limit of its own caller, such as a hosted run's grant,
may be given a cap (:data:`ExploreCap`): EXPLORE then ends no later than the cap says, so that FINAL ends inside that
limit too.

A session may run in legs, each a job of a scheduler that holds its node for a few hours. A leg is told when its
time is over (:data:`LEG_UNTIL_ENV`, :func:`leg_hand_off`). One CLOSE grace before that time the session hands itself
over: EXPLORE ends, or what else runs is cut, CLOSE has the grace, and the next leg takes the session up.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from hyperloom_common.timeutil import SECONDS_PER_HOUR
from hyperloom.session.clock import Clock

MB_DEFAULT_MAX_HOURS = 2.0
# 14 days: what a budget of 0, which means unlimited, runs under
MB_UNLIMITED_HOURS = 14 * 24
MB_EXPLORE_SHARE = 85
MB_FINAL_SHARE = 5
MB_CLOSE_GRACE_CAP_SECONDS = 120.0
MB_CLOSE_GRACE_FRACTION = 0.02
#: The environment variable that tells a session's process when the leg it runs in is over, in Unix seconds: the
#: time its scheduler's job ends, less whatever the job needs after the session.
LEG_UNTIL_ENV = "HYPERLOOM_LEG_UNTIL"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FinalWork:
    """The validation FINAL would run: ``seconds``, the wall seconds of each of its tests once, added up; ``longest``,
    the longest of them; ``test_seconds``, one test of the workload at its primary conc (``0`` when the session
    measured none), which an infrastructure retry repeats; and ``parallel``, how many of its tests run at once."""

    seconds: float
    longest: float
    test_seconds: float
    parallel: int

    @property
    def run_seconds(self) -> float:
        """How long the tests take at the most on ``parallel`` slots of a queue that leaves no slot idle while a test
        waits: a slot's share of every test, and the rest of the longest one, which no other slot can take over."""

        return self.seconds / self.parallel + (1.0 - 1.0 / self.parallel) * self.longest


#: The latest time, clock seconds, EXPLORE may end at for FINAL to end inside a limit the session's caller has, given
#: the validation FINAL would run; a hosted run's grant is such a limit.
ExploreCap = Callable[[FinalWork], float]


def leg_hand_off(environ: Mapping[str, str]) -> float:
    """When the leg this process runs in is over, as ``environ`` says (:data:`LEG_UNTIL_ENV`), in clock seconds;
    ``math.inf`` when it says nothing. Raises ValueError for a value that is no time."""

    given = environ.get(LEG_UNTIL_ENV, "").strip()
    if not given:
        return math.inf
    try:
        at = float(given)
    except ValueError:
        at = math.nan
    if not math.isfinite(at) or at <= 0:
        raise ValueError(f"{LEG_UNTIL_ENV}={given!r} is no time: give the Unix seconds at which the leg is over")
    return at


def budget_seconds(max_hours: float) -> float:
    """``--max-hours`` in seconds; 0 means :data:`MB_UNLIMITED_HOURS`."""
    return (max_hours or MB_UNLIMITED_HOURS) * SECONDS_PER_HOUR


def leg_work_end(hand_off: float, max_hours: float) -> float | None:
    """When work that follows a closed session in its leg must have ended (its conc sweep): one CLOSE grace of a
    session of ``max_hours`` before the leg's ``hand_off``. ``None`` for a leg that is told no time."""

    if math.isinf(hand_off):
        return None
    return hand_off - SessionBudget.from_hours(max_hours, 0.0).close_grace_seconds


def explore_gpu_seconds(max_gpu_hours: float) -> float:
    """The GPU seconds the session may use before EXPLORE ends, tests' GPU time plus card time any lease holds:
    ``--max-gpu-hours`` less FINAL's share, ``math.inf`` when it is 0. FINAL is not cut when it uses more than its
    share."""

    if not max_gpu_hours:
        return math.inf
    return max_gpu_hours * SECONDS_PER_HOUR * MB_EXPLORE_SHARE / (MB_EXPLORE_SHARE + MB_FINAL_SHARE)


@dataclass(frozen=True)
class SessionBudget:
    """A wall-clock budget of ``total_seconds`` that started at ``started_at`` (clock seconds)."""

    started_at: float
    total_seconds: float

    @classmethod
    def from_hours(cls, max_hours: float, started_at: float) -> SessionBudget:
        """Build from ``--max-hours``, which the command line checked."""
        return cls(started_at=started_at, total_seconds=budget_seconds(max_hours))

    @property
    def deadline(self) -> float:
        return self.started_at + self.total_seconds

    @property
    def close_grace_seconds(self) -> float:
        return min(MB_CLOSE_GRACE_CAP_SECONDS, self.total_seconds * MB_CLOSE_GRACE_FRACTION)

    @property
    def hard_stop_at(self) -> float:
        """The deadline plus the CLOSE grace: nothing of the session but FINAL may run past it."""
        return self.deadline + self.close_grace_seconds

    def remaining(self, now: float) -> float:
        return max(0.0, self.deadline - now)

    def explore_end(self, now: float, final_test_seconds: float, cap: float = math.inf) -> float:
        """When EXPLORE ends: ``final_test_seconds`` and one CLOSE grace before the deadline, but no sooner than
        ``now``; and no later than ``cap`` (an :data:`ExploreCap`'s answer), unless that is sooner than ``now``, which
        is logged."""

        if cap <= now:
            logger.warning(
                "EXPLORE gets no time: the session's limit leaves FINAL only what it keeps for its validation"
                " (EXPLORE had to end %.0f s ago); FINAL validates what the session has",
                now - cap,
            )
        reserve = final_test_seconds + self.close_grace_seconds
        return min(self.deadline - min(reserve, self.remaining(now)), max(now, cap))


class HardStop:
    """When nothing of the session may run any longer: the budget's hard stop until :meth:`bring_forward` or
    :meth:`follow_final` moves it.

    A stop signal or an unhandled error brings it forward to the CLOSE grace from that moment, once, so the unwinding
    of the phases and CLOSE share that one grace. FINAL does not stop at it: once FINAL ends, the hard stop is no
    sooner than one CLOSE grace from then.
    """

    def __init__(self, budget: SessionBudget, clock: Clock) -> None:
        self._grace = budget.close_grace_seconds
        self._clock = clock
        self._at = budget.hard_stop_at
        self._brought_forward = False

    @property
    def at(self) -> float:
        return self._at

    def bring_forward(self) -> float:
        """Move the hard stop to the CLOSE grace from now, unless it is sooner or was moved already; return it."""

        if not self._brought_forward:
            self._at = min(self._at, self._clock.now() + self._grace)
            self._brought_forward = True
        return self._at

    def follow_final(self) -> float:
        """Move the hard stop to the CLOSE grace from now, as FINAL ends, unless it is later or was brought forward;
        return it."""

        if not self._brought_forward:
            self._at = max(self._at, self._clock.now() + self._grace)
        return self._at

    def extend(self, seconds: float) -> float:
        """Move the hard stop ``seconds`` later, as the deadline moves past a person's review, unless it was brought
        forward; return it."""

        if not self._brought_forward:
            self._at += max(seconds, 0.0)
        return self._at


__all__ = [
    "MB_CLOSE_GRACE_CAP_SECONDS",
    "MB_CLOSE_GRACE_FRACTION",
    "MB_DEFAULT_MAX_HOURS",
    "MB_EXPLORE_SHARE",
    "MB_FINAL_SHARE",
    "MB_UNLIMITED_HOURS",
    "LEG_UNTIL_ENV",
    "ExploreCap",
    "FinalWork",
    "HardStop",
    "SessionBudget",
    "budget_seconds",
    "leg_hand_off",
    "leg_work_end",
    "explore_gpu_seconds",
]
