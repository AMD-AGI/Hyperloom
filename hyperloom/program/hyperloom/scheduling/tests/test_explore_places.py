# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The explore loop's tick and a branch that waits for a node: it leaves the desk only once a node has room for it,
then starts there; a branch stopped while it waited leaves the desk without a place being asked for.

And the loop's word to the session's places when an agent could not be started in its sandbox on another node: said
before that branch is stopped, after no other stop, and never of the session's own node; the node then takes no
further branch."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.contracts.blackboard.vocab import StopCause
from hyperloom.contracts.lifecycle import SpecialistStatus
from hyperloom.scheduling.explore import Explorer
from hyperloom.scheduling.placement import HOME
from hyperloom.scheduling.roster import BranchStatus, BranchStop
from hyperloom.scheduling.tests.peer_fakes import GivenPlaces
from hyperloom.scheduling.tests.test_branches import AGENT, NODE_B, NOW, OPEN_BY, Bench, _runs_started
from hyperloom.session.tests.test_other_nodes import _places
from hyperloom.toolbox.node_cards import NodeCards

INSTALL_FAILED = "attempt 1: install `pip install agent-sdk` exited 1: Permission denied"
#: An agent the runtime gave up on before it ran: its install failed in the branch's sandbox.
UNSTARTED = SpecialistStatus(
    running=False,
    crashes=0,
    lost=0,
    gave_up=True,
    judge_failed=False,
    unready=INSTALL_FAILED,
    failed_in_sandbox=True,
)


class GivenStatuses:
    """What the runtime says of the specialists in a test: ``given`` by branch, and nothing of any other branch."""

    def __init__(self, **given: SpecialistStatus) -> None:
        self._given = given

    async def status(self, branch: str) -> SpecialistStatus | None:
        return self._given.get(branch)


def _explorer(bench: Bench, tmp_path: Path, specialists: GivenStatuses | None = None) -> Explorer:
    """An explorer over ``bench``'s roster, desk and branch control. Its judge, its integrator and its stopper are
    left out: the tick's start of the admitted branches and its keeping of the map rounds read none of them. It is
    told of the specialists by ``specialists``, by the bench's runtime without them."""

    progress = SimpleNamespace(policy=SimpleNamespace(metric="output_throughput"))
    steering = SimpleNamespace(
        judge=None,
        interval_seconds=60.0,
        progress=progress,
        widening=None,
        similarity=None,
        events=None,
        specialists=specialists or bench.runtime,
        toolbox=bench.toolbox,
        dev_leases=None,
        play=None,
        manifest=tmp_path / "manifest.json",
        workload=None,
    )
    return Explorer(bench.context(tmp_path), bench.control, None, steering, None)  # type: ignore[arg-type]


async def test_a_branch_waiting_for_a_node_stays_on_the_desk_until_a_tick_finds_it_one_and_starts_there(
    tmp_path: Path,
) -> None:
    places = GivenPlaces(None, None, NODE_B)
    bench = await Bench(tmp_path, places=places).rooted()
    explorer = _explorer(bench, tmp_path)
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)

    freed = await explorer._start_admitted(OPEN_BY)

    assert freed is False
    assert [admitted.branch for admitted in bench.desk.waiting()] == ["b01"]
    assert bench.roster.entry("b01").status is BranchStatus.ADMITTED
    assert bench.sessions.started == {}

    await explorer._start_admitted(OPEN_BY)
    await _runs_started()

    assert bench.desk.waiting() == ()
    entry = bench.roster.entry("b01")
    assert (entry.status, entry.node) == (BranchStatus.RUNNING, NODE_B)
    assert bench.sessions.nodes == {"b01": NODE_B} and bench.sessions.agents == {"b01": AGENT}
    assert places.asked == 3, "once before the branch was issued, then once a tick"


async def test_a_branch_stopped_while_it_waited_leaves_the_desk_and_no_place_is_asked_for_it(tmp_path: Path) -> None:
    places = GivenPlaces(None)
    bench = await Bench(tmp_path, places=places).rooted()
    explorer = _explorer(bench, tmp_path)
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)
    await bench.control.stop_branch("b01", BranchStop(StopCause.SESSION_END, "the session ended", NOW))

    await explorer._start_admitted(OPEN_BY)

    assert bench.desk.waiting() == ()
    assert places.asked == 1, "only the ask before the branch was issued"
    assert bench.roster.entry("b01").status is BranchStatus.STOPPED and bench.sessions.started == {}


async def test_an_agent_that_could_not_be_started_on_a_node_is_said_to_the_places_and_its_branch_stopped(
    tmp_path: Path,
) -> None:
    places = GivenPlaces(NODE_B)
    bench = await Bench(tmp_path, places=places).rooted()
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)
    await _runs_started()
    explorer = _explorer(bench, tmp_path, GivenStatuses(b01=UNSTARTED))

    stopped = await explorer._stop_given_up()

    assert stopped is True
    assert places.unstarted == [(NODE_B, f"the agent of b01 could not be started there: {INSTALL_FAILED}")]
    stop = bench.roster.entry("b01").stop
    assert stop is not None and stop.cause is StopCause.GAVE_UP
    assert stop.reason == f"its specialist could not be started: {INSTALL_FAILED}"
    assert places.ended == [("b01", NODE_B)], "the stop still ends what the branch has on the node"


@pytest.mark.parametrize(
    "state",
    [
        pytest.param(replace(UNSTARTED, failed_in_sandbox=False), id="refused-before-anything-ran-there"),
        pytest.param(replace(UNSTARTED, unready="", failed_in_sandbox=False), id="gave-up-finding-nothing"),
        pytest.param(replace(UNSTARTED, unready="", failed_in_sandbox=False, crashed_out=True), id="crashed-out"),
        pytest.param(
            replace(UNSTARTED, unready="", failed_in_sandbox=False, finished="its agent's run ended: deadline"),
            id="its-run-ended",
        ),
    ],
)
async def test_a_give_up_that_did_not_fail_in_the_sandbox_says_nothing_of_the_node(
    tmp_path: Path, state: SpecialistStatus
) -> None:
    places = GivenPlaces(NODE_B)
    bench = await Bench(tmp_path, places=places).rooted()
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)
    await _runs_started()
    explorer = _explorer(bench, tmp_path, GivenStatuses(b01=state))

    assert await explorer._stop_given_up() is True

    assert places.unstarted == [] and bench.roster.entry("b01").status is BranchStatus.STOPPED


async def test_a_stop_that_is_no_give_up_says_nothing_of_the_node(tmp_path: Path) -> None:
    """The judge's stop, the session's end and a launch that failed before the runtime tried: none tells the places."""
    places = GivenPlaces(NODE_B)
    bench = await Bench(tmp_path, places=places).rooted()
    await bench.control.open_agent_branches((AGENT, AGENT, AGENT), bench.root, OPEN_BY)
    await _runs_started()
    explorer = _explorer(bench, tmp_path, GivenStatuses())

    await explorer._stop("b01", "the judge stopped it")
    await bench.control.stop_branch("b02", BranchStop(StopCause.SESSION_END, "the session ended", NOW))
    await bench.control.void_admitted("b03", "its launch failed")

    assert [bench.roster.entry(branch).stop.cause for branch in ("b01", "b02", "b03")] == [
        StopCause.JUDGE,
        StopCause.SESSION_END,
        StopCause.START_FAILED,
    ]
    assert await explorer._stop_given_up() is False and places.unstarted == []


async def test_an_agent_that_could_not_be_started_at_home_leaves_no_node_out(tmp_path: Path) -> None:
    places = GivenPlaces(HOME)
    bench = await Bench(tmp_path, places=places).rooted()
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)
    await _runs_started()
    explorer = _explorer(bench, tmp_path, GivenStatuses(b01=UNSTARTED))

    assert await explorer._stop_given_up() is True

    assert places.unstarted == [] and bench.roster.entry("b01").node == HOME


async def test_a_node_where_an_agent_could_not_be_started_takes_no_further_branch_of_the_leg(tmp_path: Path) -> None:
    """With the account of a leg's other node, which has a card for each of two agents: the second goes home."""
    cards = NodeCards({NODE_B: (0, 1)}, 1, lambda cards: True)
    bench = await Bench(tmp_path, places=_places(tmp_path, cards)).rooted()
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)
    await _runs_started()
    assert bench.roster.entry("b01").node == NODE_B
    explorer = _explorer(bench, tmp_path, GivenStatuses(b01=UNSTARTED))

    await explorer._stop_given_up()
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)
    await _runs_started()

    assert cards.nodes() == ()
    second = bench.roster.entry("b02")
    assert (second.status, second.node) == (BranchStatus.RUNNING, HOME)
