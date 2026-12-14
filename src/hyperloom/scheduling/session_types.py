# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a session runs, what it calls out to, and how it ended."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from hyperloom.recipe_kb.client import RemoteRecipeClient
from hyperloom.contracts.blackboard.interfaces import UsageSink
from hyperloom.contracts.llm import Completion
from hyperloom.rulegate.critic import FixReviewer
from hyperloom.session.clock import Clock
from hyperloom.scheduling.close import CloseReport
from hyperloom.scheduling.final import FinalChoice
from hyperloom.session.layout import SessionLayout
from hyperloom.session.processes import ProcessRegistry
from hyperloom.scheduling.stops import EXIT_HANDED_OVER, SessionStatus, SessionStopReason, session_status


@dataclass(frozen=True)
class SessionOutcome:
    """How the session ended (:func:`~hyperloom.scheduling.stops.session_status`); ``close`` is ``None``
    only while CLOSE has not run, and a session CLOSE did not stop cleanly did not complete."""

    stop_reason: SessionStopReason
    final: FinalChoice | None
    close: CloseReport | None
    error: str

    @property
    def status(self) -> SessionStatus:
        chose = self.final is not None and self.final.chosen is not None
        clean = self.close is not None and self.close.stop.clean
        return session_status(self.stop_reason, chose, self.error, clean)

    @property
    def completed(self) -> bool:
        return self.status is SessionStatus.COMPLETED

    @property
    def exit_code(self) -> int:
        """0 for a session that completed, :data:`~hyperloom.scheduling.stops.EXIT_HANDED_OVER` for one its leg
        handed over, which goes on in its next leg, and 1 for any other."""
        if self.status is SessionStatus.HANDED_OVER:
            return EXIT_HANDED_OVER
        return 0 if self.completed else 1


@dataclass(frozen=True)
class SessionHost:
    """Where and when the session runs: its directory, the registry of every process it starts itself (production
    passes a registry on ``layout.pids``) and its clock; and ``hand_off``, the clock time the leg this process runs
    in is over, by which the session must have closed (``math.inf`` for a session that is told none)."""

    layout: SessionLayout
    processes: ProcessRegistry
    clock: Clock
    hand_off: float = math.inf


@dataclass(frozen=True)
class SessionServices:
    """What the session calls out to besides its peers: the completions the judge and the patch resolver ask, the
    Recipe KB PRELUDE reads the warm-start leads from and CLOSE writes the final recipe back to (``None`` when none is
    configured), what builds the critic the rule gate asks whether a proven correctness fix matters under the
    workload, on the scheduler's blackboard handle its spend is recorded through, and the completion CLOSE asks to change
    the scheduling playbook and to curate the RSI lesson pool, with ``author_model`` the model it runs on;
    ``resolver_model`` is the model the patch resolver runs on, which every patch it writes names."""

    judge_completion: Completion
    resolver_completion: Completion
    recipe_kb: RemoteRecipeClient | None
    critic: Callable[[UsageSink], FixReviewer]
    author_completion: Completion
    author_model: str
    resolver_model: str


__all__ = ["SessionHost", "SessionOutcome", "SessionServices"]
