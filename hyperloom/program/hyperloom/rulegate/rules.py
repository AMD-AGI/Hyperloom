# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How a session's workload is judged, read from the blackboard's records.

The specialist runtime judges a branch's candidates with it, and the scheduler's gate the PRELUDE baseline, a merge and
a final candidate, so every test is held to the same bar, the same accuracy gate and the same confirming retest.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom.common.perf_metric import GRADED_ERROR_RATE, latency_veto_reason
from hyperloom.contracts.long_context import LONG_CONTEXT_COMPLETE, refuses
from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest, TestResult
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom.contracts.blackboard.interfaces import CommitQuery, GateRecords
from hyperloom.contracts.blackboard.records import BaselineRecord, TestRecord
from hyperloom.rulegate import agentx, inferencex
from hyperloom.rulegate.accuracy import agentx_accuracy_ok, inferencex_accuracy_ok
from hyperloom.rulegate.baseline import (
    read_inferencex_baseline,
    require_baseline_latency,
    write_agentx_baseline,
    write_inferencex_baseline,
)
from hyperloom.rulegate.power import PowerBudget
from hyperloom.rulegate.readings import (
    UnreadableResult,
    agentx_reading,
    dropped_requests,
    eval_score,
    graded_latency_ms,
    inferencex_reading,
    power_reading,
    unscored_reading,
)


#: The attachment id of a test that undoes a change its own agent found invalid, a file saying which.
RETRACTION_ID = "retraction"


class Rule(Protocol):
    """How the session's workload is judged; ``accuracy_round`` says whether its tests run the eval it reads, and
    ``speed_gates`` are the refusals that say only that a candidate is not faster than its parent, ``root_gates``
    those of them that read the candidate against the root's baseline and nothing of its parent's record;
    ``runs_consistency_checks`` whether its tests can hold their server for the long-context check.

    PRELUDE submits ``baseline_tests`` root tests, and the baseline needs ``min_baselines`` of them measured.
    ``confirms_ahead`` says whether a test is short enough to submit its confirming retest before the judgement asks
    for it. ``first`` and ``retest`` read a test against its parent's recorded values and the root's baseline values
    (:func:`root_values`), which a rule that holds nothing to the root ignores.
    """

    accuracy_round: bool
    speed_gates: frozenset[str]
    root_gates: frozenset[str]
    runs_consistency_checks: bool
    baseline_tests: int
    min_baselines: int
    confirms_ahead: bool

    async def baseline(self, store: GateRecords, root_commit: str, records: Sequence[TestRecord]) -> BaselineRecord: ...

    async def first(self, record: TestRecord, parent: Mapping[str, float], root: Mapping[str, float]) -> Judgement: ...

    async def retest(
        self, first: Judgement, record: TestRecord, parent: Mapping[str, float], root: Mapping[str, float]
    ) -> Judgement: ...

    async def accuracy_passes(self, record: TestRecord) -> bool: ...


@dataclass(frozen=True)
class InferenceXRule(Rule):
    """Throughput at the graded concurrency against the PRELUDE bar, the eval score against the baseline's, no request
    the graded rounds sent left uncompleted, long-context answers no worse than the root's beyond the check's own noise,
    and the graded rounds' power within ``power_budget``, which the root's baseline tests must keep too.

    Only an explore whose accepted request records that the eval was skipped is judged without a score; any other test
    without one is unreadable.
    """

    blackboard: CommitQuery
    concurrency: int
    power_budget: PowerBudget = PowerBudget()
    accuracy_round = True
    speed_gates = inferencex.SPEED_GATES
    root_gates = inferencex.ROOT_GATES
    runs_consistency_checks = True
    baseline_tests = inferencex.BASELINE_TESTS
    min_baselines = inferencex.MIN_BASELINES
    confirms_ahead = True

    async def baseline(self, store: GateRecords, root_commit: str, records: Sequence[TestRecord]) -> BaselineRecord:
        return await write_inferencex_baseline(store, root_commit, records, self.concurrency, self.power_budget)

    async def first(self, record: TestRecord, parent: Mapping[str, float], root: Mapping[str, float]) -> Judgement:
        baseline = await read_inferencex_baseline(self.blackboard)
        return inferencex.compare(self._candidate(record), baseline, parent, record.request_id)

    async def retest(
        self, first: Judgement, record: TestRecord, parent: Mapping[str, float], root: Mapping[str, float]
    ) -> Judgement:
        baseline = await read_inferencex_baseline(self.blackboard)
        return inferencex.confirm(first, self._candidate(record), baseline, parent, record.request_id)

    async def accuracy_passes(self, record: TestRecord) -> bool:
        baseline = await read_inferencex_baseline(self.blackboard)
        return inferencex_accuracy_ok(baseline.accuracy, eval_score(_result(record)))

    def _candidate(self, record: TestRecord) -> inferencex.InferenceXReading:
        result = _result(record)
        dropped = dropped_requests(result, self.concurrency)
        long_context = result.long_context
        long_context_dropped = long_context is not None and refuses(long_context, long_context.root)
        skipped = record.request.purpose is Purpose.EXPLORE and not ran_accuracy(record.request, self)
        read = unscored_reading if skipped else inferencex_reading
        return replace(
            read(result, self.concurrency),
            dropped=dropped,
            long_context_dropped=long_context_dropped,
            power_defect=self.power_budget.defect(power_reading(result, self.concurrency)),
        )


@dataclass(frozen=True)
class ScriptableRule(InferenceXRule):
    """The InferenceX rule over a server-less script's images per second, its image-quality gate the accuracy score (a
    failed gate scores 0). The script sends no requests and holds no server, so no consistency check applies, and it
    takes no power budget: a script's power window covers its model load and warmup, not the runs it times.

    ``latency_budget_ms`` is the session's ``--max-latency-ms``, 0 for none: a test whose mean end-to-end latency is
    over it, or missing from a round, carries the veto as a defect whatever it gains, and root tests over it fail the
    baseline.
    """

    power_budget: PowerBudget = field(default=PowerBudget(), init=False)
    latency_budget_ms: float = 0.0
    runs_consistency_checks = False

    async def baseline(self, store: GateRecords, root_commit: str, records: Sequence[TestRecord]) -> BaselineRecord:
        if self.latency_budget_ms:
            require_baseline_latency(records, root_commit, self.concurrency, self.latency_budget_ms)
        return await super().baseline(store, root_commit, records)

    def _candidate(self, record: TestRecord) -> inferencex.InferenceXReading:
        result = _result(record)
        reading = inferencex_reading(result, self.concurrency)
        veto = latency_veto_reason(graded_latency_ms(result, self.concurrency), self.latency_budget_ms)
        return replace(reading, latency_veto=veto)


@dataclass(frozen=True)
class AgentXRule(Rule):
    """The session's ``objective`` with its guards and its ``power_budget``, which the root's baseline test must keep
    too; the error rate the run reports is its accuracy.

    The bar is fixed rather than drawn from the root's spread, so one root test anchors the parent values. A test
    takes 75 to 90 minutes, too long to spend on a confirm the judgement may not need.
    """

    objective: AgentXObjective
    power_budget: PowerBudget = PowerBudget()
    accuracy_round = False
    speed_gates = agentx.SPEED_GATES
    root_gates = agentx.ROOT_GATES
    # An AgentX test holds no server for it (BenchmarkPoint.holds_accuracy_checks), so the check is not read.
    runs_consistency_checks = False
    baseline_tests = 1
    min_baselines = 1
    confirms_ahead = False

    async def baseline(self, store: GateRecords, root_commit: str, records: Sequence[TestRecord]) -> BaselineRecord:
        if len(records) != self.min_baselines:
            raise ValueError(f"an AgentX baseline is one run of the root, not {len(records)} root tests")
        return await write_agentx_baseline(store, root_commit, records[0], self.objective, self.power_budget)

    async def first(self, record: TestRecord, parent: Mapping[str, float], root: Mapping[str, float]) -> Judgement:
        """A candidate the checkpoint stopped is judged on its ruling (:func:`stopped_at_checkpoint`)."""
        ruling = _result(record).agentx_checkpoint
        if ruling is not None and ruling.stopped:
            return agentx.trailed(ruling, record.request_id, self.objective)
        against = agentx.Against(parent, root, self.power_budget)
        return agentx.compare(self._reading(record), against, record.request_id, self.objective)

    async def retest(
        self, first: Judgement, record: TestRecord, parent: Mapping[str, float], root: Mapping[str, float]
    ) -> Judgement:
        against = agentx.Against(parent, root, self.power_budget)
        return agentx.confirm(first, self._reading(record), against, record.request_id, self.objective)

    async def accuracy_passes(self, record: TestRecord) -> bool:
        return agentx_accuracy_ok(self._reading(record).get(GRADED_ERROR_RATE))

    def _reading(self, record: TestRecord) -> dict[str, float]:
        return agentx_reading(_result(record), self.objective.metric)


async def root_values(blackboard: CommitQuery, record: TestRecord) -> Mapping[str, float]:
    """The root's PRELUDE baseline values ``record`` is held to; none for a test of the root itself unchanged, which is
    the reference."""
    baseline = await blackboard.baseline()
    request = record.request
    if request.parent_commit == baseline.root_commit and request.delta == RecipeDelta():
        return {}
    return baseline.values


def ran_accuracy(request: TestRequest, rule: Rule) -> bool:
    """Whether the test ran the eval the rule reads; an InferenceX explore may skip it, recorded as ``accuracy=False``
    on its accepted request."""
    return request.accuracy == rule.accuracy_round


def retracts(record: TestRecord, rule: Rule) -> bool:
    """Whether the test undoes a change its own agent found invalid: it carries an attachment under
    :data:`RETRACTION_ID`, forced the long-context check, as an autonomous branch's import of a retraction does, and,
    under a rule whose tests can run it, it ran to the end. Only the judge of an autonomous branch reads it: a
    specialist's own request never counts."""
    request, result = record.request, record.result
    if not (_marked(request) and request.forces_long_context_check):
        return False
    if not rule.runs_consistency_checks:
        return True
    long = None if result is None else result.long_context
    return long is not None and long.status == LONG_CONTEXT_COMPLETE


def _marked(request: TestRequest) -> bool:
    return any(attachment.id == RETRACTION_ID for attachment in request.attachments)


def lands_as_retraction(record: TestRecord, judgement: Judgement, rule: Rule) -> bool:
    """Whether a retraction the rule did not find faster lands all the same: undoing a change is slower by
    construction, so only the rule's errors, guards and accuracy, and a long-context check that ran, hold it back. Under
    a rule whose tests cannot run that check (AgentX) none ran, so it is not tested. A final verdict whose every refusal is one of the
    rule's speed gates, on measurements whose accuracy passed, and a long-context check that shows no drop, which the
    AgentX rule does not read for any other test."""
    final = judgement.verdict in (Verdict.FLAT, Verdict.REGRESSED)
    passed = judgement.accuracy is AccuracyVerdict.PASSED
    long_context = _result(record).long_context
    dropped = long_context is not None and refuses(long_context, long_context.root)
    return final and passed and not dropped and set(judgement.refused_by) <= rule.speed_gates


def repeats(retest: TestRecord, first: TestRecord, rule: Rule) -> bool:
    """Only a retest of the same change and files on the same parent, with the rule's eval round, settles a gain."""
    return _candidate(retest.request) == _candidate(first.request) and ran_accuracy(retest.request, rule)


def retest_request(first: TestRecord, rule: Rule) -> TestRequest:
    """The confirming retest of ``first``: the same change and files on the same parent, off the node that measured it.
    One asked before ``first`` has a result runs on any node."""
    sandbox = first.result.sandbox if first.result is not None else None
    node = sandbox.node_name if sandbox is not None else None
    return TestRequest(
        kind=TestKind.TEST,
        purpose=Purpose.CONFIRM,
        branch_id=first.request.branch_id,
        parent_commit=first.request.parent_commit,
        delta=first.request.delta,
        retest_of=first.request_id,
        avoid_nodes=(node,) if node else (),
        accuracy=rule.accuracy_round,
        concurrency=first.request.concurrency,
        attachments=first.request.attachments,
    )


def stopped_at_checkpoint(record: TestRecord) -> bool:
    """Whether the AgentX checkpoint stopped the test: a ruling on the candidate, judged though no full measurement
    exists."""
    ruling = None if record.result is None else record.result.agentx_checkpoint
    return ruling is not None and ruling.stopped


def _candidate(request: TestRequest) -> tuple[object, ...]:
    return request.parent_commit, request.delta, request.attachments


def _result(record: TestRecord) -> TestResult:
    if record.result is None:
        raise UnreadableResult(f"{record.request_id} has no result")
    return record.result


__all__ = [
    "RETRACTION_ID",
    "AgentXRule",
    "InferenceXRule",
    "Rule",
    "ScriptableRule",
    "lands_as_retraction",
    "ran_accuracy",
    "repeats",
    "retest_request",
    "retracts",
    "root_values",
    "stopped_at_checkpoint",
]
