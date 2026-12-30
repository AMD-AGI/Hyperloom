# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A point of the conc sweep is a node's.

Each point's row names the node its test ran on, and a later run on another node keeps of an earlier run only what it
can pair on one node.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.measurement import SandboxFacts, TestResult
from hyperloom.scheduling.conc_sweep.rows import kept_arms
from hyperloom.scheduling.tests.test_conc_sweep import (  # noqa: F401
    AGENTX,
    _layout,
    _never,
    _settings,
    _summary,
    _sweep,
    _Tests,
    inferencex_base,
)
from hyperloom.session.layout import SessionLayout

ARMS = ("baseline", "optimized")
#: The node an earlier run of a sweep ran on, and two others of the same kind.
FIRST, OTHER, THIRD = "node-a", "node-b", "node-c"


def _asked(tests: _Tests) -> list[tuple[str, tuple[int, ...]]]:
    return [(request.parent_commit, tuple(request.concurrency)) for request in tests.requests]


class _OnNode(_Tests):
    """The sweep's tests on a node: each result names it, as a test's sandbox facts do."""

    def __init__(self, node: str) -> None:
        super().__init__()
        self.node = node

    async def result(self, request: Any) -> TestResult:
        result = await super().result(request)
        return replace(result, sandbox=SandboxFacts(f"sandbox-{result.request_id}", node_name=self.node))


def _points(layout: SessionLayout) -> dict[tuple[str, int], str | None]:
    """The node each measured point of the report names."""

    summary = _summary(layout)
    return {(arm, point["conc"]): point["node"] for arm in ARMS for point in summary[arm]["points"]}


def _keep(layout: SessionLayout, keep: dict[tuple[str, int], str]) -> None:
    """Leave of the report's points those of ``keep``, each named the node it gives: what an earlier run that was
    cut, or ran on several nodes, left."""

    path = layout.reports / "conc_sweep_summary.json"
    summary = json.loads(path.read_text())
    for arm in ARMS:
        points = [point for point in summary[arm]["points"] if (arm, point["conc"]) in keep]
        summary[arm]["points"] = [{**point, "node": keep[(arm, point["conc"])]} for point in points]
    path.write_text(json.dumps(summary))


async def _swept_on(layout: SessionLayout, node: str) -> _OnNode:
    tests = _OnNode(node)
    await _sweep(layout, _settings(AGENTX, sweep_parallel=1), tests).run(_never())
    return tests


def test_a_point_names_the_node_its_test_ran_on(tmp_path: Path, inferencex_base: None):
    layout = _layout(tmp_path)

    asyncio.run(_swept_on(layout, FIRST))

    assert _points(layout) == {(arm, conc): FIRST for arm in ARMS for conc in (4, 16, 32)}


#: An earlier run on the first node that was cut: the baseline at every point, the optimized arm at 16 alone.
CUT_ON_THE_FIRST = {**{("baseline", conc): FIRST for conc in (4, 16, 32)}, ("optimized", 16): FIRST}


def test_on_the_node_of_an_earlier_run_only_what_it_left_is_measured(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    layout = _layout(tmp_path)
    asyncio.run(_swept_on(layout, FIRST))
    _keep(layout, CUT_ON_THE_FIRST)
    monkeypatch.setenv("NODE_NAME", FIRST)

    later = asyncio.run(_swept_on(layout, FIRST))

    assert _asked(later) == [("c0ffee", (4,)), ("c0ffee", (32,))]


def test_on_another_node_a_concurrency_keeps_only_a_pair_that_is_whole(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    """The earlier run measured 16 on both arms, and 4 and 32 on the baseline alone. Here the baseline's lone points
    would be paired with optimized points of this node, so both arms are measured again at 4 and 32."""

    layout = _layout(tmp_path)
    asyncio.run(_swept_on(layout, FIRST))
    _keep(layout, CUT_ON_THE_FIRST)
    monkeypatch.setenv("NODE_NAME", OTHER)

    later = asyncio.run(_swept_on(layout, OTHER))

    assert _asked(later) == [("root", (4,)), ("c0ffee", (4,)), ("root", (32,)), ("c0ffee", (32,))]
    assert _points(layout) == {
        **{(arm, 16): FIRST for arm in ARMS},
        **{(arm, conc): OTHER for arm in ARMS for conc in (4, 32)},
    }, "every pair is one node's"


def test_a_pair_with_an_arm_of_each_node_keeps_the_arm_measured_here(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    layout = _layout(tmp_path)
    asyncio.run(_swept_on(layout, FIRST))
    _keep(layout, {(arm, conc): node for arm, node in zip(ARMS, (FIRST, OTHER)) for conc in (4, 16, 32)})
    monkeypatch.setenv("NODE_NAME", OTHER)

    later = asyncio.run(_swept_on(layout, OTHER))

    assert _asked(later) == [("root", (16,)), ("root", (4,)), ("root", (32,))]
    assert set(_points(layout).values()) == {OTHER}


def test_a_session_measured_in_a_grant_s_sandboxes_keeps_every_point_wherever_it_ran(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    layout = _layout(tmp_path)
    asyncio.run(_swept_on(layout, FIRST))
    _keep(layout, {**CUT_ON_THE_FIRST, ("optimized", 16): THIRD})
    layout.runner_source.mkdir(parents=True)
    monkeypatch.setenv("NODE_NAME", OTHER)

    later = asyncio.run(_swept_on(layout, OTHER))

    assert _asked(later) == [("c0ffee", (4,)), ("c0ffee", (32,))]


@pytest.mark.parametrize(
    ("points", "kept"),
    [
        ({"baseline": OTHER, "optimized": OTHER}, {"baseline", "optimized"}),
        ({"baseline": FIRST, "optimized": FIRST}, {"baseline", "optimized"}),
        ({"baseline": FIRST}, set()),
        ({"baseline": OTHER}, {"baseline"}),
        ({"baseline": FIRST, "optimized": OTHER}, {"optimized"}),
        ({"baseline": FIRST, "optimized": THIRD}, set()),
        ({"baseline": None}, {"baseline"}),
        ({"baseline": None, "optimized": FIRST}, {"baseline"}),
    ],
    ids=["here", "whole_elsewhere", "half_elsewhere", "half_here", "one_of_each", "two_elsewhere", "unnamed", "mixed"],
)
def test_the_arms_a_run_keeps_of_one_concurrency(points: dict[str, str | None], kept: set[str]):
    rows = {arm: {"node": node} for arm, node in points.items()}

    assert kept_arms(rows, 2, OTHER) == kept


def test_a_baseline_only_sweep_keeps_its_points_of_another_node():
    """One arm is a whole concurrency: its curve pairs nothing."""

    assert kept_arms({"baseline": {"node": FIRST}}, 1, OTHER) == {"baseline"}
