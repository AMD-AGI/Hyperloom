# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FINAL in a session that ran on more than one node: the best single branch is the one that gained most over the
baseline of its own node, and a candidate whose value another node recorded is validated here without being held to
that record."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.interfaces import NotRecorded
from hyperloom.contracts.blackboard.records import BaselineRecord, RecordedValue
from hyperloom.scheduling.final import (
    BELOW_REPRODUCTION_TOLERANCE,
    FinalCandidate,
    FinalSelector,
    choose_candidates,
)
from hyperloom.scheduling.final_nodes import Anchor, session_anchor
from hyperloom.scheduling.final_steps import FinalRecords
from hyperloom.scheduling.tests.peer_fakes import BASELINE_VALUE, MAIN_POINT
from hyperloom.scheduling.tests.test_final import METRIC, WORKLOAD, Bench, _row
from hyperloom.session.requests import SessionChecks

#: The node the session began on, and the one it was carried to.
FIRST, OTHER = "node-a", "node-b"
#: What the root reads on the node the session was carried to.
BASELINE_ON_OTHER = 900.0


def _anchor(baseline: BaselineRecord, nodes: dict[str, str]) -> Anchor:
    """The anchor of a session whose baseline is ``baseline`` on :data:`FIRST` and
    :data:`BASELINE_ON_OTHER` on :data:`OTHER`."""

    return Anchor(baseline, nodes, {FIRST: baseline.values[METRIC], OTHER: BASELINE_ON_OTHER})


async def test_heads_recorded_on_two_nodes_are_ranked_by_their_gain_over_their_own_node_s_baseline(
    tmp_path: Path,
) -> None:
    """``c7`` reads 1060 on the first node, 6 % over its baseline; ``i1`` reads 1000 on the other, 11 % over that
    node's. By their values ``c7`` is the higher; it gained less."""

    bench = await Bench(tmp_path).build({})
    i1, c7 = bench.commits["i1"], bench.commits["c7"]
    progress = (_row("b01", i1, 1000.0), _row("b02", c7, 1060.0))
    integration = _row(INTEGRATION_BRANCH, bench.root, BASELINE_ON_OTHER)
    baseline = await bench.baseline()

    by_value = await choose_candidates(progress, integration, METRIC, bench.repo, Anchor(baseline))
    by_gain = await choose_candidates(
        progress, integration, METRIC, bench.repo, _anchor(baseline, {i1: OTHER, c7: FIRST, bench.root: OTHER})
    )

    assert by_value.best_branch == FinalCandidate("best_branch", "b02", c7, 1060.0)
    assert by_gain.best_branch == FinalCandidate("best_branch", "b01", i1, 1000.0, node=OTHER)
    assert (by_gain.integration.node, by_gain.integration.root) == (OTHER, True)


def test_a_head_whose_node_is_not_known_is_read_against_the_session_s_baseline(tmp_path: Path) -> None:
    baseline = BaselineRecord("root", {METRIC: 1000.0}, {}, {}, ())
    anchor = _anchor(baseline, {"c1": OTHER})

    assert anchor.gain("c1", 990.0, METRIC) == pytest.approx(1.1)
    assert anchor.gain("c2", 990.0, METRIC) == pytest.approx(0.99)
    assert Anchor(baseline).gain("c1", 990.0, METRIC) == pytest.approx(0.99)


def _selector(bench: Bench, node: str | None) -> FinalSelector:
    checks = SessionChecks(bench.tests, bench.gate, bench.regression)
    return FinalSelector(checks, WORKLOAD, 1, FinalRecords(bench.tmp_path / "MB-final", node))


async def _cold_start_ten_percent_below_its_record(tmp_path: Path) -> Bench:
    """A bench whose integration head, recorded at 1040, cold-starts at 936."""

    curves = {frozenset({"i1"}): {MAIN_POINT: 1040.0}}
    bench = await Bench(tmp_path).build(curves)
    curves[frozenset({"i1"})] = {MAIN_POINT: 936.0}
    return bench


@pytest.mark.parametrize(
    ("recorded_on", "here", "reproduced"),
    [(FIRST, OTHER, True), (FIRST, FIRST, False), (None, OTHER, False), (FIRST, None, False)],
    ids=["another_node", "this_node", "node_not_recorded", "a_grant_s_sandboxes"],
)
async def test_a_candidate_recorded_on_another_node_is_not_held_to_that_record(
    tmp_path: Path, recorded_on: str | None, here: str | None, reproduced: bool
) -> None:
    """Its cold start here, 10 % below what the other node recorded, says how it runs here. A candidate of this
    node, or one whose node nothing names, is held to its record as it always was."""

    bench = await _cold_start_ten_percent_below_its_record(tmp_path)
    candidates = bench.candidates(both=False)
    candidates = replace(candidates, integration=replace(candidates.integration, node=recorded_on))

    choice = await _selector(bench, here).select(candidates)

    [check] = choice.checks
    assert check.reproduced is reproduced and check.reproduction_pct == pytest.approx(-10.0)
    assert check.gain_pct == pytest.approx((936.0 / BASELINE_VALUE - 1.0) * 100.0)
    if reproduced:
        assert check.refused_by == () and BELOW_REPRODUCTION_TOLERANCE in check.waived
        assert choice.chosen == check.candidate
    else:
        assert check.refused_by == (BELOW_REPRODUCTION_TOLERANCE,) and choice.chosen is None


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


def _baseline(value: float, *request_ids: str) -> BaselineRecord:
    return BaselineRecord("root", {METRIC: value}, {}, {}, request_ids)


async def test_the_anchor_names_the_node_of_each_baseline_and_of_each_head_s_recorded_value() -> None:
    blackboard = TwoNodes(
        tests={"t1": FIRST, "t2": FIRST, "t3": FIRST, "t4": OTHER, "t5": OTHER, "t6": None, "t7": OTHER},
        values={"c1": ("t3",), "head": ("t6", "t7"), "c9": ("t6",)},
        written=[_baseline(1000.0, "t1", "t2"), _baseline(BASELINE_ON_OTHER, "t4", "t5")],
    )
    heads = {"b01": "c1", INTEGRATION_BRANCH: "head", "b02": "c9", "b03": "c0"}
    progress = tuple(_row(branch, head, 1.0) for branch, head in heads.items())

    anchor = await session_anchor(blackboard, progress, METRIC)  # type: ignore[arg-type]

    assert anchor.baseline == blackboard.written[-1]
    assert anchor.by_node == {FIRST: 1000.0, OTHER: BASELINE_ON_OTHER}
    assert anchor.nodes == {"c1": FIRST, "head": OTHER}, "a head no test names a node for, or with no value, has none"


async def test_a_session_of_one_node_reads_no_test_for_its_anchor() -> None:
    blackboard = TwoNodes(tests={}, values={}, written=[_baseline(1000.0, "t1", "t2")])

    anchor = await session_anchor(blackboard, (_row("b01", "c1", 1.0),), METRIC)  # type: ignore[arg-type]

    assert anchor == Anchor(blackboard.written[0])
