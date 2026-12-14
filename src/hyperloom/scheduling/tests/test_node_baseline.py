# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The baseline of the node a resumed session runs on, on the integrator's bench: the local blackboard, the git
experiment repository, the toolbox's fake and the rule gate.

The bench's first leg merges ``c1`` onto the root. The session then moves to a node where every test reads
:data:`NODE` times what it read on the first one, and ``c2``, committed on a branch of its own, is still to merge.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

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
    """What the resume of a session on its own cards does today on another node: ``c2`` gains on the head, and its
    merge test, read here, is held to the head's value as the first node read it."""

    bench, head, c2 = await _moved_after_a_merge(tmp_path)

    report = await _one(bench)

    assert report is not None and (report.candidate, report.onto) == (c2, head)
    assert report.outcome is MergeOutcome.NOT_STACKABLE and report.reason.startswith("regressed")


async def test_the_root_and_the_head_measured_again_are_what_the_next_merge_is_judged_against(tmp_path: Path) -> None:
    bench, head, c2 = await _moved_after_a_merge(tmp_path)

    measured = await _node_baseline(bench).measure(bench.root)

    observer = bench.handle(Role.OBSERVER)
    assert (await observer.baseline()).values[GRADED_OUTPUT] == pytest.approx(BASELINE_VALUE * NODE)
    assert (await observer.recorded_value(bench.root)).values[GRADED_OUTPUT] == pytest.approx(BASELINE_VALUE * NODE)
    assert measured.baseline == await observer.baseline() and len(measured.baseline.request_ids) == BASELINE_TESTS
    assert measured.head == await observer.recorded_value(head)
    assert measured.head is not None and measured.head.values[GRADED_OUTPUT] == pytest.approx(C1 * NODE)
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


async def test_a_session_that_merged_nothing_measures_its_root_alone(tmp_path: Path) -> None:
    bench = await _bench(tmp_path, tags=("c1",), toolbox_type=OnAnotherNode)
    assert isinstance(bench.toolbox, OnAnotherNode)
    bench.toolbox.reads = NODE

    measured = await _node_baseline(bench).measure(bench.root)

    assert measured.head is None and not bench.merge_tests()
    assert measured.baseline.values[GRADED_OUTPUT] == pytest.approx(BASELINE_VALUE * NODE)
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
