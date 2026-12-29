# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Past sessions' learnings beside this session's, for a branch's next decision.

:class:`PastLearning` is a past session's learning as the session's one learnings finder
(:class:`~hyperloom.blackboard.rsi.lesson_recall.LessonRecall`) shows it: the conditions it differs in from this
session's, whether tests backed it, and how often later sessions bore it out. :class:`Notes` is the one list a query
gets, this session's learnings and past sessions' together.
"""

from __future__ import annotations

from dataclasses import dataclass

from hyperloom.contracts.blackboard.records import LearningRecord

MEASURED = "measured"
#: The status of past sessions' notes that were read, as the retrieval log records it.
COMPLETED = "completed"


@dataclass(frozen=True)
class PastLearning:
    """A past session's learning; ``differing`` names the conditions it was learnt under that are not this session's,
    and ``confirmations`` how often later sessions bore it out."""

    experience_id: str
    content: str
    measured: bool
    source_run_id: str
    differing: tuple[str, ...]
    confirmations: int = 0

    def render(self) -> str:
        where = f"{', '.join(self.differing)} differ" if self.differing else "same conditions"
        backed = MEASURED if self.measured else "unmeasured"
        borne = f", borne out {self.confirmations} times" if self.confirmations else ""
        return f"- [{self.source_run_id}, {where}, {backed}{borne}] {self.content} [{self.experience_id}]"


@dataclass(frozen=True)
class PastLearnings:
    """Past sessions' learnings as one retrieval showed them; ``status`` is what the retrieval log records of them."""

    status: str
    items: tuple[PastLearning, ...] = ()


@dataclass(frozen=True)
class Notes:
    """The notes that bear on a query in one list, best first, as ``lines``, each ``mine`` when it is this session's;
    which of them are this session's learnings (``here``) and which past sessions' (``past``)."""

    lines: tuple[str, ...] = ()
    here: tuple[LearningRecord, ...] = ()
    past: tuple[PastLearning, ...] = ()
    mine: tuple[bool, ...] = ()

    def logged(self) -> PastLearnings | None:
        """The past sessions' notes as a read the retrieval log records; ``None`` for none."""

        return PastLearnings(COMPLETED, items=self.past) if self.past else None

    def __add__(self, other: Notes) -> Notes:
        return Notes(
            (*self.lines, *other.lines), (*self.here, *other.here), (*self.past, *other.past), (*self.mine, *other.mine)
        )


__all__ = [
    "Notes",
    "PastLearning",
    "PastLearnings",
]
