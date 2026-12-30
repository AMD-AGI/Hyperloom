# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The rule gate the scheduler calls, over the blackboard and the toolbox.

Every test it judges is read back from the blackboard, so a scheduler that asks again after a restart finds the retest
it asked for before instead of paying for another.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from statistics import fmean
from typing import Protocol

from hyperloom.contracts.measurement import Purpose, TestResult, Validity
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.contracts.gate import AccuracyGrade, NotMeasured, ResultVerifier, StartTiebreak
from hyperloom.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom.contracts.blackboard.interfaces import CommitQuery, GateRecords, RecordSearch, SnapshotQuery
from hyperloom.contracts.blackboard.interfaces import BlackboardError
from hyperloom.contracts.blackboard.records import BaselineRecord, RecordedValue, TestRecord
from hyperloom.contracts.toolbox import Toolbox
from hyperloom.rulegate.accuracy import BaselineAccuracyError, agentx_accuracy_grade, root_accuracy_tests
from hyperloom.rulegate.baseline import BaselineOverBudget, BaselinePowerError
from hyperloom.rulegate.cache_states import with_cache_states
from hyperloom.rulegate.readings import UnreadableResult, eval_score
from hyperloom.rulegate.regression import ended
from hyperloom.rulegate.rules import Rule, repeats, retest_request, root_values


class GateBlackboard(RecordSearch, SnapshotQuery, CommitQuery, GateRecords, Protocol):
    """The gate's handle: it writes the baseline and reads every test and recorded value."""


class GateService:
    """The session's :class:`~hyperloom.contracts.gate.SessionGate`; ``rule`` judges its workload.

    Every measured test it judges by is first re-verified with ``verifier``; one that does not re-verify raises
    :class:`~hyperloom.contracts.gate.ResultUnverified`, a :class:`NotMeasured`. ``accuracy_floor`` is the score
    every AgentX accuracy test must reach; no other workload has one.
    """

    def __init__(
        self,
        blackboard: GateBlackboard,
        toolbox: Toolbox,
        rule: Rule,
        verifier: ResultVerifier,
        *,
        accuracy_floor: float | None = None,
    ) -> None:
        self._blackboard = blackboard
        self._toolbox = toolbox
        self._rule = rule
        self._verifier = verifier
        self._accuracy_floor = accuracy_floor

    async def baseline_test_count(self) -> int:
        return self._rule.baseline_tests

    async def establish_baseline(self, root_commit: str, request_ids: Sequence[str]) -> BaselineRecord:
        records = [await ended(self._blackboard, request_id) for request_id in request_ids]
        measured = [record for record in records if _succeeded(record)]
        if len(measured) < self._rule.min_baselines:
            needed = self._rule.min_baselines
            raise NotMeasured(f"{len(measured)} of {len(records)} root tests measured; the baseline needs {needed}")
        for record in measured:
            await self._verifier.reverify(record.request_id)
        with _judgeable():
            return await self._rule.baseline(self._blackboard, root_commit, measured)

    async def compare(self, request_id: str) -> Judgement:
        first = await self._measured(request_id)
        recorded = await self._blackboard.recorded_value(first.request.parent_commit)
        parent = recorded.values
        root = await root_values(self._blackboard, first)
        with _judgeable():
            judgement = await self._rule.first(first, parent, root)
        if judgement.verdict is Verdict.NEEDS_CONFIRM:
            retest = await self._measured(await self._retest_of(first))
            with _judgeable():
                judgement = await self._rule.retest(judgement, retest, parent, root)
        return await self._flagged(judgement, recorded)

    async def compare_by_majority(
        self, request_id: str, guards: frozenset[str], *, start_tiebreak: StartTiebreak | None = None
    ) -> Judgement | None:
        judgement = await self.compare(request_id)
        refused_by = frozenset(judgement.refused_by)
        settled = not refused_by & guards or not refused_by <= self._rule.speed_gates
        if len(judgement.request_ids) < 2 or settled or judgement.accuracy is AccuracyVerdict.FAILED:
            return judgement
        tests = [await self._measured(asked) for asked in judgement.request_ids]
        recorded = await self._blackboard.recorded_value(tests[0].request.parent_commit)
        root = await root_values(self._blackboard, tests[0])
        with _judgeable():
            alone = [await self._rule.first(test, recorded.values, root) for test in tests]
        if all(guards.intersection(one.refused_by) for one in alone):
            return judgement
        if start_tiebreak is not None and not await start_tiebreak(request_id):
            return None
        third_id = await self._retest_of(tests[-1], skip_unmeasured=True)
        try:
            third = await self._measured(third_id)
        except asyncio.CancelledError:
            await asyncio.shield(self._toolbox.cancel(third_id))
            raise
        with _judgeable():
            alone.append(await self._rule.first(third, recorded.values, root))
        return await self._flagged(_majority(judgement, alone, guards), recorded)

    async def remeasure(self, request_id: str) -> RecordedValue:
        first = await self._measured(request_id)
        if first.request.delta != RecipeDelta():
            raise ValueError(
                f"{request_id} carries a change: it measures the change, not {first.request.parent_commit}"
            )
        judgement = await self.compare(request_id)
        self._require_sound(request_id, judgement)
        value = RecordedValue(first.request.parent_commit, judgement.recorded_value, judgement.request_ids)
        await self._blackboard.write_remeasured(value)
        return value

    async def reading(self, request_id: str) -> Mapping[str, float]:
        test = await self._measured(request_id)
        recorded = await self._blackboard.recorded_value(test.request.parent_commit)
        root = await root_values(self._blackboard, test)
        with _judgeable():
            judgement = await self._rule.first(test, recorded.values, root)
        self._require_sound(request_id, judgement)
        return judgement.recorded_value

    def _require_sound(self, request_id: str, judgement: Judgement) -> None:
        """Raise :class:`NotMeasured` when anything but speed refused ``judgement``."""

        faults = [refusal for refusal in judgement.refused_by if refusal not in self._rule.speed_gates]
        if judgement.accuracy is AccuracyVerdict.FAILED:
            faults.append("its accuracy failed")
        if faults:
            raise NotMeasured(f"{request_id} is no value to hold later tests to: {', '.join(faults)}")

    async def _flagged(self, judgement: Judgement, recorded: RecordedValue) -> Judgement:
        """``judgement`` with the kinds of compiled-code cache its tests met in another state than the tests behind the
        parent's value (:func:`~.cache_states.with_cache_states`); a test that cannot be read back is left out."""
        candidates = await self._results(judgement.request_ids)
        return with_cache_states(judgement, candidates, await self._results(recorded.request_ids))

    async def _results(self, request_ids: Sequence[str]) -> list[TestResult]:
        found = []
        for request_id in request_ids:
            try:
                record = await self._blackboard.record(request_id)
            except (LookupError, BlackboardError):
                continue
            if record.result is not None:
                found.append(record.result)
        return found

    async def request_confirm(self, request_id: str) -> str:
        if not self._rule.confirms_ahead:
            return ""
        record = await self._blackboard.record(request_id)
        return await self._toolbox.submit_test(retest_request(record, self._rule))

    async def accuracy_passes(self, request_id: str) -> bool:
        record = await self._measured(request_id)
        with _judgeable():
            return await self._rule.accuracy_passes(record)

    async def grade_accuracy(self, request_id: str) -> AccuracyGrade:
        try:
            record = await self._measured(request_id)
            with _judgeable():
                root = None if record.request.purpose is Purpose.BASELINE else await self.root_accuracy()
                return agentx_accuracy_grade(eval_score(record.result), self._accuracy_floor, root)
        except NotMeasured as error:
            result = (await self._blackboard.record(request_id)).result
            undecided = result is None or result.validity is not Validity.CANDIDATE_FAILED
            return AccuracyGrade(False, reason=f"the accuracy test gave no score: {error}", undecided=undecided)

    async def root_accuracy(self) -> float:
        [test] = root_accuracy_tests(await self._blackboard.snapshot())
        return eval_score(test.result)

    async def speed_gates(self) -> frozenset[str]:
        return self._rule.speed_gates

    async def root_gates(self) -> frozenset[str]:
        return self._rule.root_gates

    async def _retest_of(self, first: TestRecord, *, skip_unmeasured: bool = False) -> str:
        """The retest of ``first``: the latest one asked for, or a new one when there is none. ``skip_unmeasured``
        passes over those that were withdrawn or ended without a measurement."""
        snapshot = await self._blackboard.snapshot()
        asked = [
            record
            for record in snapshot.records
            if record.request.retest_of == first.request_id
            and repeats(record, first, self._rule)
            and not (skip_unmeasured and _unmeasured(record))
        ]
        if asked:
            return max(asked, key=lambda record: record.requested_at).request_id
        return await self._toolbox.submit_test(retest_request(first, self._rule))

    async def _measured(self, request_id: str) -> TestRecord:
        record = await ended(self._blackboard, request_id)
        if record.result is None:
            raise NotMeasured(f"{request_id} was withdrawn ({record.withdrawal_reason})")
        if not _succeeded(record):
            reason = record.result.failure_reason or "no reason given"
            raise NotMeasured(f"{request_id} ended {record.result.validity.value} ({reason})")
        await self._verifier.reverify(request_id)
        return record


@contextmanager
def _judgeable() -> Iterator[None]:
    """A result without what the rule reads, or root tests scoring below the floor, over a budget or breaking the
    session's power budget, give the gate no more to judge by than a test that never measured."""
    try:
        yield
    except (UnreadableResult, BaselineAccuracyError, BaselineOverBudget, BaselinePowerError) as error:
        raise NotMeasured(str(error)) from error


def _majority(judgement: Judgement, alone: Sequence[Judgement], guards: frozenset[str]) -> Judgement:
    """``judgement`` over the tests judged ``alone``: their means, and what refused any of them, less ``guards`` when
    most of them broke none."""
    broke = sum(bool(guards.intersection(one.refused_by)) for one in alone)
    cleared = guards if 2 * broke < len(alone) else frozenset()
    seen = dict.fromkeys(reason for one in alone for reason in one.refused_by)
    shared = set.intersection(*(set(one.recorded_value) for one in alone))
    return replace(
        judgement,
        gain_pct=fmean(one.gain_pct for one in alone),
        request_ids=tuple(request_id for one in alone for request_id in one.request_ids),
        recorded_value={key: fmean(one.recorded_value[key] for one in alone) for key in sorted(shared)},
        accuracy=AccuracyVerdict.measured(all(one.accuracy is AccuracyVerdict.PASSED for one in alone)),
        refused_by=tuple(reason for reason in seen if reason not in cleared),
        cache_states_differ=(),
    )


def _succeeded(record: TestRecord) -> bool:
    return record.result is not None and record.result.validity is Validity.SUCCEEDED


def _unmeasured(record: TestRecord) -> bool:
    """Whether ``record`` is over and holds no measurement; one still waiting or running may yet measure."""
    return record.withdrawn_at is not None or (record.result is not None and not _succeeded(record))


__all__ = ["GateBlackboard", "GateService"]
