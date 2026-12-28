# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Decision logs: one JSON line per decision, with its reason, so a post-mortem can replay why the session went the
way it did.

The scheduler's log, ``MB-scheduling/MB-decisions.jsonl``, gets every phase change, branch opened, forked, repaired,
re-sized or stopped, judge call, event the judge is shown, profile of the integration head, final choice and session
stop. The integrator keeps its merges in a log of its own, ``MB-integration/MB-merges.jsonl``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from hyperloom_common.io import append_shared_jsonl
from hyperloom_common.jsonio import read_jsonl
from hyperloom_common.shared_storage import write_shared_text
from hyperloom.blackboard.codec import encode
from hyperloom.session.clock import Clock

#: The file beside a session's decision log that its driver writes its clock to while the session's flow is driven.
ALIVE_FILE = "MB-alive"
#: How far apart the driver writes it, in seconds: the most a session that was killed gets back of time it ran.
ALIVE_SECONDS = 60.0


class DecisionKind(str, Enum):
    PHASE = "phase"
    PRELUDE = "prelude"
    OPEN = "open"
    FORK = "fork"
    REPAIR = "repair"
    SHARE = "share"
    SET_K = "set_k"
    STOP = "stop"
    JUDGE = "judge"
    JUDGE_FAILED = "judge_failed"
    MERGE = "merge"
    EVENT = "event"
    PROFILE = "profile"
    FINAL = "final"
    SESSION_STOP = "session_stop"


@dataclass(frozen=True)
class Decision:
    """``branch`` is empty for a session-wide decision; ``detail`` holds JSON-encodable facts behind it."""

    kind: DecisionKind
    reason: str
    branch: str = ""
    detail: Mapping[str, object] = field(default_factory=dict)


class DecisionLog:
    def __init__(self, path: Path, clock: Clock) -> None:
        self._path = path
        self._clock = clock

    def record(self, decision: Decision) -> None:
        append_shared_jsonl(
            self._path,
            {
                "at": self._clock.now(),
                "kind": decision.kind.value,
                "reason": decision.reason,
                "branch": decision.branch,
                "detail": encode(dict(decision.detail)),
            },
        )


def alive_file(path: Path) -> Path:
    """The sign of life of the session whose decision log is at ``path``: a file beside the log."""

    return path.with_name(ALIVE_FILE)


def note_alive(path: Path, now: float) -> None:
    """Write ``now``, the session's clock, as the sign of life of the session whose decision log is at ``path``."""

    write_shared_text(alive_file(path), repr(now))


def downtime_until(path: Path, now: float) -> float:
    """The seconds the session whose decision log is at ``path`` was down until ``now``, from its last sign of
    life: its last decision, or the clock its driver last wrote beside the log (:func:`note_alive`) when that is
    later. A session that was stopped decided so last. One that was killed decided nothing as it died, and its
    last decision is as old as its phase is quiet: the time since would be given back to it as time it was down."""

    last = float(read_jsonl(path)[-1]["at"])
    with contextlib.suppress(OSError, ValueError):
        last = max(last, float(alive_file(path).read_text(encoding="utf-8")))
    return max(now - last, 0.0)


def stage_reached(rows: Iterable[Mapping[str, Any]]) -> str:
    """The furthest phase toward the final choice, ``prelude``, ``explore`` or ``final``, the scheduler's decision log
    ``rows`` record the session entering; empty when they record none. ``resume`` and ``close`` reach no further."""

    entered = {row["reason"] for row in rows if row["kind"] == DecisionKind.PHASE.value}
    return next((phase for phase in ("final", "explore", "prelude") if phase in entered), "")


def stopped_at(rows: Iterable[Mapping[str, Any]]) -> float | None:
    """When the session last stopped everything, by the scheduler's decision log ``rows``; ``None`` before it has."""

    stops = [float(row["at"]) for row in rows if row["kind"] == DecisionKind.SESSION_STOP.value]
    return stops[-1] if stops else None


__all__ = [
    "ALIVE_FILE",
    "ALIVE_SECONDS",
    "Decision",
    "DecisionKind",
    "DecisionLog",
    "alive_file",
    "downtime_until",
    "note_alive",
    "stage_reached",
    "stopped_at",
]
