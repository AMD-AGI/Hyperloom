# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A run of the conc sweep is a flow whose jobs are its tests, and a point is a node's.

The sweep's tests are started by the workflow runner, each once and in the sweep's order, and the runner's record of
the run says how each ended; a test a stop took back is a job that was cut. Each point's row names the node its test
ran on, and a later run on another node keeps of an earlier run only what it can pair on one node.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.measurement import SandboxFacts, TestResult
from hyperloom.scheduling import final
from hyperloom.scheduling.conc_sweep import flow as sweep_flow
from hyperloom.scheduling.tests.test_conc_sweep import (  # noqa: F401
    AGENTX,
    _layout,
    _never,
    _settings,
    _stopped_after_its_first_test,
    _summary,
    _sweep,
    _Tests,
    inferencex_base,
)
from hyperloom.session.layout import SessionLayout
from hyperloom.workflow import planner, steps

ARMS = ("baseline", "optimized")
#: The node an earlier run of a sweep ran on, and two others of the same kind.
FIRST, OTHER, THIRD = "node-a", "node-b", "node-c"


def _runs(layout: SessionLayout) -> list[str]:
    runs = layout.scheduling / final.SWEEP_RUNS_DIR
    return sorted(path.name for path in runs.iterdir()) if runs.is_dir() else []


def _flow(layout: SessionLayout, run: int = 1) -> steps.Flow:
    """The flow of run number ``run`` of the sweep in ``layout``, loaded as a person's ``status`` loads it."""

    spec = layout.scheduling / final.SWEEP_RUNS_DIR / f"run-{run}" / sweep_flow.SPEC_FILE
    return steps.load(spec, planner.load(sweep_flow.MODULE))


def _booked(layout: SessionLayout, run: int = 1) -> dict[str, tuple[int, dict[str, str]]]:
    """What the runner's state says of each test of a run that ended: its exit code and its points."""

    blocks, state = steps.latest_state(_flow(layout, run))
    assert blocks == 1, "the run's one block is booked"
    return {name: (how["rc"], how["points"]) for name, how in state["tests"].items()}


def _asked(tests: _Tests) -> list[tuple[str, tuple[int, ...]]]:
    return [(request.parent_commit, tuple(request.concurrency)) for request in tests.requests]


def test_a_run_s_tests_are_the_jobs_of_a_flow_whose_record_says_how_each_ended(tmp_path: Path, inferencex_base: None):
    layout, settings = _layout(tmp_path), _settings(AGENTX, sweep_parallel=1)

    asyncio.run(_sweep(layout, settings, _Tests(frozenset({"c0ffee"}))).run(_never()))

    measured, failed = (0, "succeeded"), (1, "failed")
    assert list(_booked(layout).items()) == [
        (f"{arm}-c{conc}", (code, {str(conc): status}))
        for conc in (16, 4, 32)
        for arm, (code, status) in zip(ARMS, (measured, failed))
    ]
    flow = _flow(layout)
    assert sweep_flow.render(sweep_flow.status(flow.spec, steps.latest_state(flow)[1])).splitlines()[:3] == [
        "6 of 6 tests booked",
        "  baseline-c16: exit 0 (16: succeeded)",
        "  optimized-c16: exit 1 (16: failed)",
    ]

    tests = _Tests()
    payload = asyncio.run(_sweep(layout, settings, tests).run(_never()))

    assert payload["status"] == "succeeded"
    assert _asked(tests) == [("c0ffee", (16,)), ("c0ffee", (4,)), ("c0ffee", (32,))]
    assert list(_booked(layout, run=2)) == ["optimized-c16", "optimized-c4", "optimized-c32"], "a run's own flow"
    assert {code for code, _points in _booked(layout, run=2).values()} == {0}

    asyncio.run(_sweep(layout, settings, _Tests()).run(_never()))

    assert _runs(layout) == ["run-1", "run-2"], "a run with no test left to run has no flow"


def test_an_inferencex_arm_is_one_job_whose_result_names_each_of_its_points(tmp_path: Path, inferencex_base: None):
    layout = _layout(tmp_path)

    asyncio.run(_sweep(layout, _settings(), _Tests()).run(_never()))

    every = {"4": "succeeded", "16": "succeeded", "32": "succeeded"}
    assert _booked(layout) == {"baseline-c4-16-32": (0, every), "optimized-c4-16-32": (0, every)}
    plan = steps.read(steps.pinned(_flow(layout), 0))
    assert [job["test"]["commit"] for job in plan["jobs"]] == ["root", "c0ffee"]
    assert _flow(layout).spec["nodes"] == ["slot-1", "slot-2"], "as many slots as tests run at once"


def test_a_test_a_stop_took_back_is_a_job_that_was_cut_and_the_runner_books_nothing_for_it(
    tmp_path: Path, inferencex_base: None
):
    layout = _layout(tmp_path)

    _stopped_after_its_first_test(layout)

    flow = _flow(layout)
    assert sorted(path.stem for path in (flow.workdir / "done").glob("*.json")) == ["s0-baseline-c16"]
    assert steps.latest_state(flow)[0] == 0, "a block with a job that was cut is not booked"
    cut = flow.workdir / "run" / "s0-optimized-c16"
    assert (cut / "handover-1.rc").read_text().strip() == str(steps.HANDED_OVER) and not (cut / "rc").exists()
    assert not (flow.workdir / "run" / "s0-baseline-c4" / steps.STARTED).exists(), "the tests after it never started"
    # The report is what a later run carries on from: it measures what this one left, as jobs of a flow of its own.
    later = _Tests()
    asyncio.run(_sweep(layout, _settings(AGENTX, parallel=1), later).run(_never()))
    assert _asked(later)[0] == ("c0ffee", (16,)) and len(_asked(later)) == 5
    left = [f"{arm}-c{conc}" for conc in (4, 32) for arm in ARMS]
    assert list(_booked(layout, run=2)) == ["optimized-c16", *left]


def test_a_test_that_fails_in_the_sweep_itself_is_a_job_that_failed_and_the_rest_run(
    tmp_path: Path, inferencex_base: None, caplog: pytest.LogCaptureFixture
):
    class Broken(_Tests):
        async def result(self, request: Any) -> TestResult:
            if request.parent_commit == "root" and tuple(request.concurrency) == (4,):
                raise LookupError("no such sandbox")
            return await super().result(request)

    layout = _layout(tmp_path)

    payload = asyncio.run(_sweep(layout, _settings(AGENTX, sweep_parallel=1), Broken()).run(_never()))

    measured = {arm: [point["conc"] for point in payload[arm]["points"]] for arm in ARMS}
    assert measured == {"baseline": [16, 32], "optimized": [4, 16, 32]} and payload["status"] != "succeeded"
    booked = _booked(layout)
    assert booked["baseline-c4"] == (1, {}) and booked["optimized-c4"] == (0, {"4": "succeeded"})
    assert "the test baseline-c4 failed in the sweep itself" in caplog.text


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

    assert final.kept_arms(rows, 2, OTHER) == kept


def test_a_baseline_only_sweep_keeps_its_points_of_another_node():
    """One arm is a whole concurrency: its curve pairs nothing."""

    assert final.kept_arms({"baseline": {"node": FIRST}}, 1, OTHER) == {"baseline"}
