# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether a candidate is still correct enough to commit: its eval score on InferenceX, its error rate on AgentX, whose
root and final candidates are held to the score of an accuracy test besides."""

from __future__ import annotations

import statistics
from collections.abc import Sequence

from hyperloom.common.gain_math import (
    ACCURACY_THRESHOLD,
    AGENTX_ERROR_RATE_THRESHOLD_PCT,
    DEFAULT_ENABLEMENT_ACCURACY_FLOOR,
    accuracy_meets_floor,
    accuracy_passed,
    finite_score,
)
from hyperloom.contracts.blackboard.records import BlackboardSnapshot, TestRecord
from hyperloom.contracts.gate import AccuracyGrade
from hyperloom.contracts.measurement import Purpose, TestKind


class BaselineAccuracyError(ValueError):
    """PRELUDE fails the session on this: no candidate can be judged against the baseline it measured."""


def baseline_accuracy(scores: Sequence[float | None]) -> float:
    """The reference every InferenceX candidate's score is held to: the mean of the PRELUDE baselines' scores."""
    usable = [finite_score(score) for score in scores]
    if not usable or None in usable:
        raise BaselineAccuracyError(f"every baseline must report an accuracy score, got {list(scores)!r}")
    mean = statistics.fmean(usable)
    if not accuracy_meets_floor(mean, DEFAULT_ENABLEMENT_ACCURACY_FLOOR):
        raise BaselineAccuracyError(
            f"baseline accuracy {mean:.3f} is below the floor {DEFAULT_ENABLEMENT_ACCURACY_FLOOR}"
        )
    return mean


def inferencex_accuracy_ok(baseline: float, candidate: float | None) -> bool:
    """Above the floor and within the allowed drop of ``baseline``; a missing score fails."""
    if not accuracy_meets_floor(candidate, DEFAULT_ENABLEMENT_ACCURACY_FLOOR):
        return False
    return accuracy_passed(baseline, candidate)


def agentx_accuracy_ok(error_rate_pct: float | None) -> bool:
    """Upstream's submission bar on the request error rate; a run that reported no rate fails."""
    rate = finite_score(error_rate_pct)
    return rate is not None and rate <= AGENTX_ERROR_RATE_THRESHOLD_PCT


def agentx_accuracy_grade(score: float, floor: float, root: float | None) -> AccuracyGrade:
    """The grade of an AgentX accuracy test that scored ``score``: at least ``floor`` and, for a candidate, within the
    allowed drop of the ``root``'s score, ``None`` for the root's own test."""
    if not accuracy_meets_floor(score, floor):
        return AccuracyGrade(False, score, f"GSM8K accuracy {score:.3f} is below the floor {floor:.2f}")
    if root is not None and not accuracy_passed(root, score):
        said = f"GSM8K accuracy {score:.3f} is more than {ACCURACY_THRESHOLD:g} below the root's {root:.3f}"
        return AccuracyGrade(False, score, said)
    return AccuracyGrade(True, score)


def root_accuracy_tests(snapshot: BlackboardSnapshot) -> list[TestRecord]:
    """The accuracy test PRELUDE ran on an AgentX session's root; none in any other session."""
    return [
        record
        for record in snapshot.records
        if record.request.kind is TestKind.ACCURACY and record.request.purpose is Purpose.BASELINE
    ]


__all__ = [
    "BaselineAccuracyError",
    "agentx_accuracy_grade",
    "agentx_accuracy_ok",
    "baseline_accuracy",
    "inferencex_accuracy_ok",
    "root_accuracy_tests",
]
