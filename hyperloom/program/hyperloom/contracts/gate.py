# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The rule gate as the scheduler calls it, for the tests the scheduler submits itself.

PRELUDE establishes the baseline from its root tests, the integrator compares a merge test, FINAL checks a candidate.
The gate judges them as it judges a specialist's candidate, the confirming retest included, and for FINAL settles two
tests that disagree on a speed gate with a third (:meth:`SessionGate.compare_by_majority`). What a judgement leads to
is the caller's.

:class:`ResultVerifier` is the other direction: what the gate asks of the toolbox before a decision rests on a result.
:class:`RegressionCheck` is the regression set the integrator runs before a merge and FINAL on every candidate.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.contracts.judgement import Judgement
from hyperloom.contracts.blackboard.records import BaselineRecord, RecordedValue


#: How many tests settle a speed gate that the first two disagree on.
TIEBREAK_TESTS = 3
#: Asked with the first test's request id before the third is submitted: whether it may be.
StartTiebreak = Callable[[str], Awaitable[bool]]


class NotMeasured(Exception):
    """The tests gave the gate nothing to judge by: withdrawn, not measured, measured without a value the rule reads,
    a result that does not re-verify (:class:`ResultUnverified`), or, for the baseline, root tests whose eval score is
    below the floor."""


class ResultUnverified(NotMeasured):
    """The blackboard's result of ``request_id`` is not backed by its archived signed bundle, or the bundle cannot be
    read; ``reason`` says which. Final: the gate does not ask again."""

    def __init__(self, request_id: str, reason: str) -> None:
        super().__init__(f"{request_id} did not re-verify: {reason}")
        self.request_id = request_id
        self.reason = reason


@dataclass(frozen=True)
class AccuracyGrade:
    """What an accuracy test found: whether it ``passed`` the floor, its eval ``score``, ``None`` for a test that gave
    none, and the ``reason`` it did not pass. ``undecided`` marks a test without a score that did not end as the
    candidate's failure: it may give one when it runs again."""

    passed: bool
    score: float | None = None
    reason: str = ""
    undecided: bool = False


class ResultVerifier(Protocol):
    """What the gate asks before a decision rests on a result; the toolbox implements it."""

    async def reverify(self, request_id: str) -> None:
        """Check the blackboard's result of ``request_id`` against its archived signed bundle, its values included;
        raises :class:`ResultUnverified` when it does not match or cannot be checked."""


class SessionGate(Protocol):
    """Each call waits for the tests it names; one that ends without a measurement raises :class:`NotMeasured`."""

    async def baseline_test_count(self) -> int:
        """How many root tests PRELUDE submits for the baseline."""

    async def establish_baseline(self, root_commit: str, request_ids: Sequence[str]) -> BaselineRecord:
        """Write the session's baseline and bar from the root tests that measured; the rule says how many it needs,
        and their eval score must clear the floor."""

    async def compare(self, request_id: str) -> Judgement:
        """Judge the test against its parent's recorded value, retesting a gain before it counts."""

    async def compare_by_majority(
        self, request_id: str, guards: frozenset[str], *, start_tiebreak: StartTiebreak | None = None
    ) -> Judgement | None:
        """:meth:`compare`, with a refusal of ``guards`` that only one of its two tests showed settled by a third.

        ``guards`` are speed gates of the rule. Two tests of three that broke none of them clear the judgement of
        them all; otherwise it keeps every one a test broke. Its values are then the means of the three. A refusal
        that is no speed gate, and a failed accuracy, are not outvoted: no third is asked for after one, and one the
        third shows stands.

        ``start_tiebreak`` is asked with ``request_id`` once the two disagree and before the third is submitted: when
        it denies the test, the vote is not settled and this returns ``None``. A later call with the same
        ``request_id`` reads the tests that measured back and runs only the one that is missing."""

    async def remeasure(self, request_id: str) -> RecordedValue:
        """Take the test, one of a commit as it stands, as that commit's recorded value from here on, and return it.

        A session carried on to another node measures there the commits its next tests are judged against: a value
        is a node's, and a test here judged against a value recorded elsewhere is judged on the difference between
        the two nodes. The root is measured again as a baseline (:meth:`establish_baseline`); this is for a commit a
        judgement made, whose value only that judgement recorded. The test is judged as any is, its confirming retest
        included, and what the judgement records is what the commit is worth here, slower than its record or not. A
        judgement refused for anything but speed records nothing (:class:`NotMeasured`): no merge would have landed
        on such a test. A test that carries a change is refused (``ValueError``): it measures the change, not the
        commit."""

    async def reading(self, request_id: str) -> Mapping[str, float]:
        """What the test measured of its commit, per metric, as a judgement of it alone would record it: no retest
        is asked for and nothing is written. A test a judgement would refuse for anything but speed gives none
        (:class:`NotMeasured`)."""

    async def request_confirm(self, request_id: str) -> str:
        """Submit the test's confirming retest before it has a result, returning its id, where the rule's tests are
        short enough to spend one the judgement may not need; ``""`` for a rule whose are not. :meth:`compare` judges a
        gain with it, and a caller whose test needs no confirm withdraws it."""

    async def accuracy_passes(self, request_id: str) -> bool:
        """Whether the test clears the accuracy gate every commit clears: the eval score on InferenceX, the request
        error rate on AgentX."""

    async def grade_accuracy(self, request_id: str) -> AccuracyGrade:
        """Hold the eval score of an AgentX accuracy test to the session's floor and, for a candidate, to the allowed
        drop under the root's; one that ended without a score fails."""

    async def root_accuracy(self) -> float:
        """The score the root of an AgentX session passed its accuracy test with in PRELUDE."""

    async def speed_gates(self) -> frozenset[str]:
        """The refusals of the session's rule that say only that a candidate is not faster than its parent."""

    async def root_gates(self) -> frozenset[str]:
        """Those of :meth:`speed_gates` that read a candidate against the root's baseline and nothing of its parent's
        record: they hold on the node the baseline was measured on, wherever the parent's value was recorded."""


@dataclass(frozen=True)
class RegressionOutcome:
    """What the regression set found: ``passed``, or why not in ``reason``, naming each failed case and its cause, and
    how many ``cases`` it checked, so a set with no case is told from one whose cases all ran clean. ``carried`` names
    the cases that reproduced on the root as well, the root's defects a commit lacking their fixes still carries, which
    :meth:`RegressionCheck.check_every_case` names rather than fails on. ``undecided`` marks a set that method failed on
    cases without a verdict alone: it may pass when they run again."""

    passed: bool
    reason: str = ""
    cases: int = 0
    carried: tuple[str, ...] = ()
    undecided: bool = False


class RegressionCheck(Protocol):
    """Runs the reproduction case of every correctness fix ``base_commit`` or a commit in ``sources`` builds on, once
    each, as a repro test of ``base_commit`` with ``candidate_delta`` applied.

    The integrator names the commit a merge brings in as ``sources``: a fix only that commit's ancestry holds is not in
    the integration head's.

    It passes only when every case ran clean, and passes without a test, checking no case, when there is no case. A
    case that reproduced, or ended without a verdict for any reason, fails it; a test outcome is never raised. A caller
    that is cancelled takes the repro tests back.
    """

    async def check(
        self, base_commit: str, candidate_delta: RecipeDelta, *, sources: tuple[str, ...]
    ) -> RegressionOutcome: ...

    async def collect_cases(self) -> frozenset[str]:
        """Run the cases of other sessions on the root, which is done once, and register those that ran clean there.
        Returns every case the session then holds, by the request id of its repro test: the ones
        :meth:`check_every_case` runs."""

    async def collect_seconds(self, pooled_seconds: float) -> tuple[float, ...]:
        """The wall seconds of each run :meth:`collect_cases` would make on the root now, each ``pooled_seconds``;
        none once it has run them."""

    async def check_every_case(self, commit: str) -> RegressionOutcome:
        """Run every case the session registered on ``commit``, its fix in ``commit``'s ancestry or not, as FINAL
        holds a candidate to every defect the session found: a candidate that lacks a fix still carries its defect.
        A case that reproduces there and on the root too is a defect of the root, named in ``carried``; one that
        reproduces there but not on the root, or ends without a verdict, fails it as it fails :meth:`check`."""

    async def final_case_seconds(self, commits: tuple[str, ...], pooled_seconds: float) -> tuple[float, ...]:
        """The wall seconds of each run :meth:`check_every_case` would still make on each of ``commits`` and on the
        root, which reruns a case one of them reproduced; each commit once, and each run as long as the case's own
        repro test took. A case whose verdict on a commit's recipe is known already runs there again nowhere. A case
        of other sessions not yet run on the root runs there first and then as a case of the root, each run taking
        ``pooled_seconds``, since no record of this session says how long it takes."""


__all__ = [
    "NotMeasured",
    "RegressionCheck",
    "RegressionOutcome",
    "ResultUnverified",
    "ResultVerifier",
    "SessionGate",
    "TIEBREAK_TESTS",
]
