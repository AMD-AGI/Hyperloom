# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The explore loop's tick and a branch that waits for a node: it leaves the desk only once a node has room for it,
then starts there; a branch stopped while it waited leaves the desk without a place being asked for."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from hyperloom.scheduling.explore import Explorer
from hyperloom.scheduling.roster import BranchStatus, BranchStop, StopCause
from hyperloom.scheduling.tests.peer_fakes import GivenPlaces
from hyperloom.scheduling.tests.test_branches import AGENT, NODE_B, NOW, OPEN_BY, Bench, _runs_started


def _explorer(bench: Bench, tmp_path: Path) -> Explorer:
    """An explorer over ``bench``'s roster, desk and branch control. Its judge, its integrator and its stopper are
    left out: the tick's start of the admitted branches and its keeping of the map rounds read none of them."""

    progress = SimpleNamespace(policy=SimpleNamespace(metric="output_throughput"))
    steering = SimpleNamespace(
        judge=None,
        interval_seconds=60.0,
        progress=progress,
        widening=None,
        similarity=None,
        events=None,
        specialists=bench.runtime,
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
