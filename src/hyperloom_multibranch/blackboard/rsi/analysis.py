# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What this session's own record says before the next decision.

* Failure tiers: a failed test of a branch's concern is ``same_state`` when it was tried on the branch head itself,
  ``ancestor`` when on a commit the head builds on, ``elsewhere`` otherwise. A later commit of the same intent on the
  same state redeems it.

Whether two branches converge is the scheduler's call and is not analysed here.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from hyperloom_multibranch.contracts.blackboard.records import BlackboardSnapshot
from hyperloom_multibranch.contracts.blackboard.vocab import COMMITTING, Conclusion
from hyperloom_multibranch.blackboard.knowledge.lessons import LessonKind, lesson_of

_REDEEMING = COMMITTING | {Conclusion.MERGED}
_FAILING = frozenset({LessonKind.FAILED, LessonKind.PITFALL})


class FailureTier(str, Enum):
    SAME_STATE = "same_state"
    ANCESTOR = "ancestor"
    ELSEWHERE = "elsewhere"


_TIER_ORDER = list(FailureTier)


@dataclass(frozen=True)
class FailedTest:
    tier: FailureTier
    request_id: str
    parent_commit: str
    direction: str
    outcome: str


def failures_at(snapshot: BlackboardSnapshot, head: str) -> tuple[FailedTest, ...]:
    """Every failed test no commit redeemed, tiered by how close the state it was tried on is to ``head``."""

    ancestry = set(snapshot.lineage.ancestry(head)) if head else set()
    redeemed = {
        (record.request.parent_commit, record.request.intent_fingerprint)
        for record in snapshot.records
        if record.conclusion in _REDEEMING and not record.landed_retraction
    }
    failed = []
    for record in snapshot.records:
        lesson = lesson_of(record, snapshot)
        key = (record.request.parent_commit, record.request.intent_fingerprint)
        if lesson is None or lesson.kind not in _FAILING or key in redeemed:
            continue
        if lesson.parent_commit == head:
            tier = FailureTier.SAME_STATE
        else:
            tier = FailureTier.ANCESTOR if lesson.parent_commit in ancestry else FailureTier.ELSEWHERE
        failed.append(
            FailedTest(
                tier,
                record.request_id,
                lesson.parent_commit,
                lesson.direction,
                lesson.outcome,
            )
        )
    return tuple(sorted(failed, key=lambda item: _TIER_ORDER.index(item.tier)))


def repeated_failures(failures: Sequence[FailedTest]) -> tuple[tuple[str, int], ...]:
    """The directions that failed more than once, most often first."""

    counts = Counter(item.direction for item in failures)
    return tuple((direction, count) for direction, count in counts.most_common() if count > 1)


__all__ = [
    "FailedTest",
    "FailureTier",
    "failures_at",
    "repeated_failures",
]
