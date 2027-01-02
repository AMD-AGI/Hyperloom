# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FINAL in a session that ran on more than one node: the best single branch is the one that gained most over the
baseline of its own node, and a candidate is held to its record carried to the node FINAL runs on, whether another
node recorded its value or this one measured it again."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.common.agentx_objective import DECODE_SPEED_BELOW_ROOT
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Role
from hyperloom.contracts.blackboard.interfaces import NotRecorded
from hyperloom.contracts.blackboard.records import BaselineRecord, RecordedValue
from hyperloom.rulegate.inferencex import GAIN_BELOW_THRESHOLD
from hyperloom.scheduling.final import BELOW_REPRODUCTION_TOLERANCE, FinalSelector
from hyperloom.scheduling.final_candidates import FinalCandidate, FinalCandidates, choose_candidates
from hyperloom.scheduling.final_nodes import Anchor, session_anchor
from hyperloom.scheduling.final_steps import FinalRecords
from hyperloom.scheduling.tests.peer_fakes import MAIN_POINT
from hyperloom.scheduling.tests.test_final import METRIC, WORKLOAD, AgentXRefusingGate, Bench, _row
from hyperloom.scheduling.tests.test_final_steps import gate_waits_on_the_bench_s_clock  # noqa: F401
from hyperloom.session.requests import SessionChecks

#: The node the session began on, and the one it was carried to.
FIRST, OTHER = "node-a", "node-b"
#: What the root reads on the node the session was carried to.
BASELINE_ON_OTHER = 900.0


async def test_heads_recorded_on_two_nodes_are_ranked_by_their_gain_over_their_own_node_s_baseline(
    tmp_path: Path,
) -> None:
    """``c7`` reads 1060 on the first node, 6 % over its baseline of 1000; ``i1`` reads 1000 on the other, 11 % over
    that node's 900. By their values ``c7`` is the higher. Carried to the other node, where FINAL runs, ``c7`` is
    worth 954 and ``i1`` its 1000: ``i1`` gained more, and stands for the session's single-branch work."""

    bench = await Bench(tmp_path).build({})
    i1, c7 = bench.commits["i1"], bench.commits["c7"]
    progress = (_row("b01", i1, 1000.0), _row("b02", c7, 1060.0))
    integration = _row(INTEGRATION_BRANCH, bench.root, BASELINE_ON_OTHER)
    baseline = await bench.baseline()
    two_nodes = Anchor(baseline, {i1: OTHER, c7: FIRST, bench.root: OTHER}, {i1: 1000.0, c7: 954.0})

    by_value = await choose_candidates(progress, integration, METRIC, bench.repo, Anchor(baseline))
    by_gain = await choose_candidates(progress, integration, METRIC, bench.repo, two_nodes)

    assert by_value.best_branch == FinalCandidate("best_branch", "b02", c7, 1060.0)
    assert by_gain.best_branch == FinalCandidate("best_branch", "b01", i1, 1000.0, node=OTHER, carried=1000.0)
    assert (by_gain.integration.node, by_gain.integration.root, by_gain.integration.carried) == (OTHER, True, None)


def test_a_head_whose_record_nothing_carries_is_worth_its_recorded_value() -> None:
    """In a session of one baseline, and for a head no test tells the baseline of, the ranking is by the value as
    it is recorded."""

    baseline = BaselineRecord("root", {METRIC: 1000.0}, {}, {}, ())
    anchor = Anchor(baseline, {"c1": OTHER}, {"c1": 1100.0})

    assert (anchor.worth("c1", 990.0), anchor.worth("c2", 990.0)) == (1100.0, 990.0)
    assert Anchor(baseline).worth("c1", 990.0) == 990.0


def _selector(bench: Bench, node: str | None) -> FinalSelector:
    checks = SessionChecks(bench.tests, bench.gate, bench.regression)
    return FinalSelector(checks, WORKLOAD, FinalRecords(bench.tmp_path / "MB-final", node))


async def _cold_start_at(tmp_path: Path, value: float) -> Bench:
    """A bench whose integration head, recorded at 1040, cold-starts at ``value`` where the root reads 900."""

    curves = {frozenset({"i1"}): {MAIN_POINT: 1040.0}}
    bench = await Bench(tmp_path).build(curves)
    curves.update({frozenset({"i1"}): {MAIN_POINT: value}, frozenset(): {MAIN_POINT: BASELINE_ON_OTHER}})
    return bench


#: What the bench's integration head, recorded at 1040 over a baseline of 1000, is worth where the root reads 900.
CARRIED = 936.0


def _on_the_other_node(bench: Bench, recorded_on: str | None, carried: float | None = CARRIED) -> FinalCandidates:
    """The bench's integration head as FINAL's one candidate on :data:`OTHER`, where the root reads
    :data:`BASELINE_ON_OTHER`: its value was recorded on ``recorded_on``, and its record is worth ``carried`` here."""

    candidates = bench.candidates(both=False)
    head = replace(candidates.integration, node=recorded_on, carried=carried)
    return replace(candidates, integration=head, baseline_value=BASELINE_ON_OTHER)


@pytest.mark.parametrize(
    ("recorded_on", "cold_start", "reproduced"),
    [(FIRST, 936.0, True), (FIRST, 882.0, False), (OTHER, 936.0, True), (OTHER, 882.0, False)],
    ids=["another_node", "another_node_and_lost", "measured_again_here", "measured_again_here_and_lost"],
)
async def test_a_candidate_is_held_to_its_record_carried_to_the_node_final_runs_on(
    tmp_path: Path, recorded_on: str, cold_start: float, reproduced: bool
) -> None:
    """Recorded at 1040 where the root read 1000, the head is worth 936 where the root reads 900. A cold start of
    936 there reproduces it, 10 % below the value as it was recorded; one of 882, 2.0 % under this node's root, is
    5.8 % below what the record is worth here and does not. So it is whether the value in force was recorded on the
    other node or measured again on this one: only the speed gates that read a value of the other node differ."""

    bench = await _cold_start_at(tmp_path, cold_start)

    choice = await _selector(bench, OTHER).select(_on_the_other_node(bench, recorded_on))

    [check] = choice.checks
    assert check.reproduced is reproduced
    assert check.reproduction_pct == pytest.approx((cold_start / CARRIED - 1.0) * 100.0)
    assert check.gain_pct == pytest.approx((cold_start / BASELINE_ON_OTHER - 1.0) * 100.0)
    assert check.refused_by == (() if reproduced else (BELOW_REPRODUCTION_TOLERANCE,))
    assert check.waived == ((GAIN_BELOW_THRESHOLD,) if recorded_on == FIRST else ())
    assert choice.chosen == (check.candidate if reproduced else None)


@pytest.mark.parametrize(
    ("recorded_on", "here"),
    [(FIRST, FIRST), (None, OTHER), (FIRST, None), (FIRST, OTHER)],
    ids=["this_node", "node_not_recorded", "a_grant_s_sandboxes", "another_node"],
)
async def test_a_candidate_whose_record_nothing_carries_is_held_to_it_as_it_is_recorded(
    tmp_path: Path, recorded_on: str | None, here: str | None
) -> None:
    """A session of one baseline, and a record no test tells the baseline of: the tolerance is taken against the
    recorded value itself, as it always was. A cold start 10 % below it does not reproduce it, on whichever node."""

    bench = await _cold_start_at(tmp_path, 936.0)

    choice = await _selector(bench, here).select(_on_the_other_node(bench, recorded_on, carried=None))

    [check] = choice.checks
    assert not check.reproduced and check.reproduction_pct == pytest.approx(-10.0)
    assert check.refused_by == (BELOW_REPRODUCTION_TOLERANCE,) and choice.chosen is None


async def test_a_candidate_recorded_on_another_node_is_held_to_the_rule_s_gates_against_this_node_s_root(
    tmp_path: Path,
) -> None:
    """The decode speed is read against the root's baseline, this node's: it holds the candidate back wherever its
    record is from. The guard and the bar the same judgement refused it by read its parent's record, the other
    node's, and are not held against it."""

    bench = await Bench(tmp_path).build({})
    refusals = (DECODE_SPEED_BELOW_ROOT, "p90_regressed", "p50_gain_below_threshold")
    bench.gate = AgentXRefusingGate(bench.handle(Role.GATE), bench.toolbox, refusals)

    choice = await _selector(bench, OTHER).select(_on_the_other_node(bench, FIRST))

    [check] = choice.checks
    assert not check.reproduced and check.refused_by == (DECODE_SPEED_BELOW_ROOT,)
    assert check.waived == ("p90_regressed", "p50_gain_below_threshold")
    assert choice.chosen is None


@dataclass
class TwoNodes:
    """What a blackboard holds of a session carried from :data:`FIRST` to :data:`OTHER`: each test's node, each
    commit's recorded value with the tests it comes from, and the baselines in the order they were written. A test
    double for :func:`session_anchor`'s reads."""

    tests: dict[str, str | None]
    values: dict[str, tuple[str, ...]]
    written: list[BaselineRecord] = field(default_factory=list)

    async def baselines(self) -> tuple[BaselineRecord, ...]:
        return tuple(self.written)

    async def baseline(self) -> BaselineRecord:
        return self.written[-1]

    async def recorded_value(self, commit_id: str) -> RecordedValue:
        if commit_id not in self.values:
            raise NotRecorded(commit_id)
        return RecordedValue(commit_id, {METRIC: 1.0}, self.values[commit_id])

    async def record(self, request_id: str) -> Any:
        node = self.tests[request_id]
        sandbox = None if node is None else SimpleNamespace(node_name=node)
        return SimpleNamespace(result=SimpleNamespace(sandbox=sandbox))

    async def snapshot(self) -> Any:
        """A snapshot whose lineage knows no commit: the double holds no record to carry."""

        return SimpleNamespace(lineage=SimpleNamespace(commit=lambda _commit: None))


def _baseline(value: float, *request_ids: str) -> BaselineRecord:
    return BaselineRecord("root", {METRIC: value}, {}, {}, request_ids)


async def test_the_anchor_names_the_node_of_each_head_s_recorded_value() -> None:
    blackboard = TwoNodes(
        tests={"t1": FIRST, "t2": FIRST, "t3": FIRST, "t4": OTHER, "t5": OTHER, "t6": None, "t7": OTHER},
        values={"c1": ("t3",), "head": ("t6", "t7"), "c9": ("t6",)},
        written=[_baseline(1000.0, "t1", "t2"), _baseline(BASELINE_ON_OTHER, "t4", "t5")],
    )
    heads = {"b01": "c1", INTEGRATION_BRANCH: "head", "b02": "c9", "b03": "c0"}
    progress = tuple(_row(branch, head, 1.0) for branch, head in heads.items())

    anchor = await session_anchor(blackboard, progress, METRIC)  # type: ignore[arg-type]

    assert anchor.baseline == blackboard.written[-1]
    assert anchor.nodes == {"c1": FIRST, "head": OTHER}, "a head no test names a node for, or with no value, has none"
    assert anchor.carried == {}, "a head whose commit the lineage does not know has no record to carry"


async def test_a_session_of_one_node_reads_no_test_for_its_anchor() -> None:
    blackboard = TwoNodes(tests={}, values={}, written=[_baseline(1000.0, "t1", "t2")])

    anchor = await session_anchor(blackboard, (_row("b01", "c1", 1.0),), METRIC)  # type: ignore[arg-type]

    assert anchor == Anchor(blackboard.written[0])
