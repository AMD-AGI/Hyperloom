# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The baseline of the node a resumed session runs on, on the integrator's bench: the local blackboard, the git
experiment repository, the toolbox's fake and the rule gate.

The bench's first leg merges ``c1`` onto the root. The session then moves to a node where every test reads
:data:`NODE` times what it read on the first one, and ``c2``, committed on a branch of its own, is still to merge.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import pytest

from hyperloom.blackboard import LocalBlackboard
from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Role
from hyperloom.contracts.blackboard.interfaces import NotRecorded
from hyperloom.contracts.blackboard.records import RecordedValue
from hyperloom.contracts.blackboard.vocab import MergeOutcome
from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.rulegate.inferencex import BASELINE_TESTS
from hyperloom.scheduling.decisions import DecisionKind, DecisionLog
from hyperloom.scheduling.final_nodes import session_anchor
from hyperloom.scheduling.node_baseline import BASELINE_MEASURED_AGAIN, NodeBaseline, NodeBaselineFailed
from hyperloom.scheduling.tests.peer_fakes import BASELINE_VALUE, RecordingToolbox, session_gate
from hyperloom.scheduling.tests.test_integrator import (
    GAINS,
    REFUSAL,
    Bench,
    _bench,
    _committed_elsewhere,
    _instant,
    _one,
)
from hyperloom.session.clock import Clock
from hyperloom.session.requests import SessionChecks, SessionTests
from hyperloom.tests.fakes import quick_polls  # noqa: F401
from hyperloom.toolbox.resume_guard import MeasuredOn

#: What a test reads on the node the session moves to, of what it read on the first one.
NODE = 0.9
#: What the bench's curves give ``c1`` on the root, and ``c2`` on a head that holds ``c1``, on the first node.
C1, C1_AND_C2 = 1030.0, 1050.0


class OnAnotherNode(RecordingToolbox):
    """The bench's toolbox, on a node where every test reads ``reads`` times what it read on the first one."""

    def __init__(
        self,
        blackboard: LocalBlackboard,
        effect: Callable[[TestRequest], float] | None = None,
        accuracy: Mapping[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        self.reads = 1.0

        def here(request: TestRequest) -> float:
            first = 0.0 if effect is None else effect(request)
            return (1.0 + first) * self.reads - 1.0

        super().__init__(blackboard, here, accuracy, **kwargs)


def _node_baseline(bench: Bench) -> NodeBaseline:
    """The node's baseline over the bench's own toolbox, gate and repository, as a run that carries on builds it."""

    tests = SessionTests(bench.toolbox, Clock(now=bench.clock, sleep=_instant))
    checks = SessionChecks(tests, session_gate(bench.handle(Role.GATE), bench.toolbox), bench.regression)
    return NodeBaseline(checks, bench.repo, DecisionLog(bench.decisions, Clock(now=bench.clock)))


async def _moved_after_a_merge(tmp_path: Path) -> tuple[Bench, str, str]:
    """The bench after its first leg merged ``c1``, carried on by a new run on the other node: the bench, the
    integration head and ``c2``'s commit."""

    bench = await _bench(tmp_path, tags=("c1",), toolbox_type=OnAnotherNode)
    c2 = await _committed_elsewhere(bench, bench.deltas["c2"], GAINS["c2"])
    merged = await _one(bench)
    assert merged is not None and (merged.candidate, merged.outcome) == (bench.commits["c1"], MergeOutcome.MERGED)
    assert isinstance(bench.toolbox, OnAnotherNode)
    bench.toolbox.reads = NODE
    bench.integrator = bench.next_run()
    return bench, await bench.repo.head(INTEGRATION_BRANCH), c2


async def test_a_merge_on_another_node_is_judged_on_the_difference_between_the_nodes(tmp_path: Path) -> None:
    """A merge judged on another node with no baseline of that node: ``c2`` gains on the head, and its merge test,
    read here, is held to the head's value as the first node read it, so it is refused as a regression."""

    bench, head, c2 = await _moved_after_a_merge(tmp_path)

    report = await _one(bench)

    assert report is not None and (report.candidate, report.onto) == (c2, head)
    assert report.outcome is MergeOutcome.NOT_STACKABLE and report.reason.startswith("regressed")


async def test_the_root_and_the_head_measured_again_are_what_the_next_merge_is_judged_against(tmp_path: Path) -> None:
    bench, head, c2 = await _moved_after_a_merge(tmp_path)

    await _node_baseline(bench).measure(bench.root)

    observer = bench.handle(Role.OBSERVER)
    assert (await observer.baseline()).values[GRADED_OUTPUT] == pytest.approx(BASELINE_VALUE * NODE)
    assert (await observer.recorded_value(bench.root)).values[GRADED_OUTPUT] == pytest.approx(BASELINE_VALUE * NODE)
    assert len((await observer.baseline()).request_ids) == BASELINE_TESTS
    assert (await observer.recorded_value(head)).values[GRADED_OUTPUT] == pytest.approx(C1 * NODE)
    [again] = [test for test in bench.merge_tests().values() if test.parent_commit == head]
    assert (again.kind, again.branch_id, again.delta) == (TestKind.TEST, INTEGRATION_BRANCH, RecipeDelta())
    assert await bench.repo.head(INTEGRATION_BRANCH) == head, "the head is measured, not moved"

    report = await _one(bench)

    assert report is not None and (report.candidate, report.onto, report.outcome) == (c2, head, MergeOutcome.MERGED)
    assert report.gain_pct == pytest.approx((C1_AND_C2 / C1 - 1.0) * 100.0, abs=0.01)
    logged = [row for row in bench.logged() if row["reason"] == BASELINE_MEASURED_AGAIN]
    assert [(row["kind"], row["detail"]["root"], row["detail"]["head"]) for row in logged] == [
        (DecisionKind.PRELUDE.value, bench.root, head)
    ]


async def test_the_snapshot_reads_each_value_against_the_baseline_of_the_node_it_was_measured_on(
    tmp_path: Path,
) -> None:
    """What the exports read: the head at its value measured again, over this node's baseline; ``c2``, recorded on
    the first node and not measured again, over the first node's; and for a test asked for before the move, the
    head's value and the root's baseline as that test was judged against them."""

    bench, head, c2 = await _moved_after_a_merge(tmp_path)
    observer = bench.handle(Role.OBSERVER)
    on_the_first = await observer.snapshot()
    moved_at = bench.clock()

    await _node_baseline(bench).measure(bench.root)

    snapshot = await observer.snapshot()
    first, here = snapshot.baselines
    assert snapshot.value_of(head) == (await observer.recorded_value(head)).values
    assert snapshot.value_of(head)[GRADED_OUTPUT] == pytest.approx(C1 * NODE)
    assert snapshot.value_of(head, moved_at) == on_the_first.value_of(head)
    assert snapshot.value_of(c2) == on_the_first.value_of(c2), "no test measured it again"
    assert (snapshot.baseline_of(head), snapshot.baseline_of(c2), snapshot.baseline_of(bench.root)) == (
        here,
        first,
        here,
    )
    assert on_the_first.baseline_of(head) == first == on_the_first.baseline
    assert (snapshot.value_of(bench.root), snapshot.value_of(bench.root, moved_at)) == (here.values, first.values)
    assert (snapshot.baseline_of(head, moved_at), snapshot.baseline_of(bench.root, moved_at)) == (first, first)
    at_one_time = tuple(replace(record, requested_at=0.0) for record in snapshot.records)
    assert replace(snapshot, records=at_one_time).baseline_of(c2) == here, "where the tests do not tell: the latest"


async def test_final_s_anchor_carries_each_head_s_record_to_the_node_the_session_moved_to(tmp_path: Path) -> None:
    """The head's record, 1030 over the first node's 1000, is worth 927 where the root reads 900: the value the
    judgement that made it recorded, carried by the two baselines, whatever the measure made again there recorded.
    The root, the reference, has none; nor has ``c2``, whose judgement on this bench recorded no value."""

    bench, head, c2 = await _moved_after_a_merge(tmp_path)
    observer = bench.handle(Role.OBSERVER)
    made = (await observer.snapshot()).value_of(head)[GRADED_OUTPUT]
    await _node_baseline(bench).measure(bench.root)

    anchor = await session_anchor(observer, await observer.progress(), GRADED_OUTPUT)

    assert made == pytest.approx(C1) and anchor.carried[head] == pytest.approx(made * NODE)
    assert bench.root not in anchor.carried and c2 not in anchor.carried


async def test_a_session_that_merged_nothing_measures_its_root_alone(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, tags=("c1",), toolbox_type=OnAnotherNode)
    assert isinstance(bench.toolbox, OnAnotherNode)
    bench.toolbox.reads = NODE

    assert await _node_baseline(bench).rounds(bench.root, 2) == 2, "three root tests, two at once"
    await _node_baseline(bench).measure(bench.root)

    assert not bench.merge_tests()
    baseline = await bench.handle(Role.OBSERVER).baseline()
    assert baseline.values[GRADED_OUTPUT] == pytest.approx(BASELINE_VALUE * NODE)
    [row] = [row for row in bench.logged() if row["reason"] == BASELINE_MEASURED_AGAIN]
    assert "head" not in row["detail"]


async def test_a_root_test_the_toolbox_refuses_fails_the_node_s_baseline_and_leaves_the_first_one(
    tmp_path: Path,
) -> None:
    bench, head, _c2 = await _moved_after_a_merge(tmp_path)
    before = await bench.handle(Role.OBSERVER).baseline()
    bench.toolbox.reject_if(
        lambda test: RequestRejected(REFUSAL, "base_image_mismatch") if test.purpose is Purpose.BASELINE else None
    )

    with pytest.raises(NodeBaselineFailed, match="the toolbox refused a root test"):
        await _node_baseline(bench).measure(bench.root)

    observer = bench.handle(Role.OBSERVER)
    assert await observer.baseline() == before
    assert (await observer.recorded_value(head)).values[GRADED_OUTPUT] == pytest.approx(C1)


@dataclass
class Record:
    """The record of what a session's baseline was measured on, in memory: ``node`` is the node it names, ``None``
    once it is withdrawn, and ``written`` every node it named in turn. ``refused`` fails the next write of that
    name."""

    node: str | None = "node-a"
    here: str = "node-b"
    written: list[str | None] = field(default_factory=list)
    refused: str = ""

    def withdraw(self) -> None:
        self._write("withdraw", None)

    def replace(self) -> None:
        self._write("replace", self.here)

    def _write(self, write: str, node: str | None) -> None:
        if self.refused == write:
            raise PermissionError(f"baseline-environment.json: {write} refused")
        self.node = node
        self.written.append(node)


def _recording(bench: Bench, record: Record) -> NodeBaseline:
    """:func:`_node_baseline` over ``bench``, for a session that keeps ``record``."""

    tests = SessionTests(bench.toolbox, Clock(now=bench.clock, sleep=_instant))
    checks = SessionChecks(tests, session_gate(bench.handle(Role.GATE), bench.toolbox), bench.regression)
    decisions = DecisionLog(bench.decisions, Clock(now=bench.clock))
    return NodeBaseline(checks, bench.repo, decisions, cast(MeasuredOn, record))


async def test_the_record_names_no_node_while_the_baseline_is_measured_again_and_this_one_after(
    tmp_path: Path,
) -> None:
    bench, _head, _c2 = await _moved_after_a_merge(tmp_path)
    record = Record()
    during: list[str | None] = []

    def note(_test: TestRequest) -> None:
        during.append(record.node)

    bench.toolbox.reject_if(note)  # asked of every test the toolbox is given; it refuses none

    await _recording(bench, record).measure(bench.root)

    assert len(during) > BASELINE_TESTS and set(during) == {None}, "no test of it was asked for under a node's name"
    assert record.written == [None, "node-b"]


async def test_a_baseline_that_fails_on_the_head_leaves_a_record_that_names_no_node(tmp_path: Path) -> None:
    """The root is this node's by then and the head is not: neither node may take the baseline for its own."""

    bench, head, _c2 = await _moved_after_a_merge(tmp_path)
    record = Record()
    bench.toolbox.reject_if(
        lambda test: RequestRejected(REFUSAL, "base_image_mismatch") if test.purpose is Purpose.INTEGRATION else None
    )

    with pytest.raises(NodeBaselineFailed, match="the toolbox refused the test of the integration head"):
        await _recording(bench, record).measure(bench.root)

    observer = bench.handle(Role.OBSERVER)
    assert (await observer.baseline()).values[GRADED_OUTPUT] == pytest.approx(BASELINE_VALUE * NODE)
    assert (await observer.recorded_value(head)).values[GRADED_OUTPUT] == pytest.approx(C1)
    assert record.node is None and record.written == [None]


async def test_a_head_that_reads_higher_here_is_retested_and_the_time_for_that_is_counted(tmp_path: Path) -> None:
    bench, head, _c2 = await _moved_after_a_merge(tmp_path)
    assert isinstance(bench.toolbox, OnAnotherNode)
    bench.toolbox.reads = 1.03
    before = set(bench.toolbox.requests)
    node = _node_baseline(bench)

    assert await node.rounds(bench.root, BASELINE_TESTS) == 1 + 2, "the root's at once, then the head's two in turn"
    await node.measure(bench.root)

    asked = [test for rid, test in bench.toolbox.requests.items() if rid not in before]
    assert len([test for test in asked if test.parent_commit == head]) == 2
    assert len([test for test in asked if test.parent_commit == bench.root]) == BASELINE_TESTS


async def test_a_head_test_that_dropped_requests_is_no_value_and_the_head_keeps_its_own(tmp_path: Path) -> None:
    """No merge lands on such a test, so none of the later ones may be held to it either."""

    bench, head, _c2 = await _moved_after_a_merge(tmp_path)
    measure = bench.toolbox.executor.run

    async def dropping(job: Any) -> Any:
        rates = cast(dict[str, float], bench.toolbox.config.error_rates)
        rates[RecipeDelta().fingerprint()] = 4.0 if job.request.parent_commit == head else 0.0
        return await measure(job)

    bench.toolbox.executor.run = dropping  # type: ignore[method-assign]
    record = Record()

    with pytest.raises(NodeBaselineFailed, match="no value to hold later tests to: dropped_requests"):
        await _recording(bench, record).measure(bench.root)

    recorded = await bench.handle(Role.OBSERVER).recorded_value(head)
    assert recorded.values[GRADED_OUTPUT] == pytest.approx(C1)
    assert record.node is None, "the next resume measures again"


async def test_a_record_that_cannot_be_withdrawn_measures_nothing(tmp_path: Path) -> None:
    bench, _head, _c2 = await _moved_after_a_merge(tmp_path)
    before = await bench.handle(Role.OBSERVER).baseline()
    asked = len(bench.toolbox.requests)

    with pytest.raises(NodeBaselineFailed, match="where the baseline is measured cannot be recorded"):
        await _recording(bench, Record(refused="withdraw")).measure(bench.root)

    assert len(bench.toolbox.requests) == asked and await bench.handle(Role.OBSERVER).baseline() == before


async def test_a_record_that_cannot_name_this_node_leaves_the_baseline_measured_here_and_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bench, head, _c2 = await _moved_after_a_merge(tmp_path)
    record = Record(refused="replace")

    await _recording(bench, record).measure(bench.root)

    recorded = await bench.handle(Role.OBSERVER).recorded_value(head)
    assert recorded.values[GRADED_OUTPUT] == pytest.approx(C1 * NODE)
    assert record.node is None, "the next resume measures again"
    assert "the baseline is this node's and its record does not say so" in caplog.text


async def test_only_a_commit_a_judgement_made_takes_a_value_measured_again(tmp_path: Path) -> None:
    """The root's value is its baseline's, and a test that carries a change measures the change."""

    bench, head, _c2 = await _moved_after_a_merge(tmp_path)
    gate = bench.handle(Role.GATE)

    with pytest.raises(ValueError, match="is the root"):
        await gate.write_remeasured(RecordedValue(bench.root, {GRADED_OUTPUT: 1.0}, ()))
    with pytest.raises(NotRecorded):
        await gate.write_remeasured(RecordedValue("f" * 40, {GRADED_OUTPUT: 1.0}, ()))
    [merge_test] = bench.merge_tests()
    with pytest.raises(ValueError, match="carries a change"):
        await session_gate(gate, bench.toolbox).remeasure(merge_test)
    assert (await bench.handle(Role.OBSERVER).recorded_value(head)).values[GRADED_OUTPUT] == pytest.approx(C1)
