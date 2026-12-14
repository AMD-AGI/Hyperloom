# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Map rounds: a session of one holds nothing and opens nothing; one given more keeps the slot an agent's branch
left for the next round, opens that round's mapping branch from the integration head once every agent's branch has
ended, counts it in the roster's record, and opens none into less of EXPLORE than a round needs."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.fork import ShareRequest
from hyperloom.scheduling.branches import BatchStart
from hyperloom.scheduling.decisions import DecisionLog
from hyperloom.scheduling.explore import Explorer, ExploreWindow
from hyperloom.scheduling.forks import ForkDesk
from hyperloom.scheduling.map_rounds import ROUND_OPENED, ROUND_TOO_LATE, MapRounds
from hyperloom.scheduling.roster import (
    BranchEntry,
    BranchOrigin,
    BranchStatus,
    BranchStop,
    Roster,
    RoundSlots,
    StopCause,
)
from hyperloom.session.settings import RosterCaps
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import VirtualClock
from hyperloom.scheduling.tests.test_branches import (
    BASELINE,
    NOW,
    OPEN_BY,
    Bench,
    BrokenRuntime,
    _decisions,
    _runs_started,
)
from hyperloom.scheduling.tests.test_explore_places import _explorer
from hyperloom.specialist.dossier_pass import DossierOutcome, DossierStart
from hyperloom.specialist.map_session import MapCalls

AGENTS = ("/agents/component", "/agents/other")
TEST_SECONDS = 300.0
#: A dossier pass of ten minutes and an hour for a share: with one test, a further round needs 75 minutes.
TWO_ROUNDS = MapRounds(rounds=2, agents=AGENTS, dossier_seconds=600.0, share_seconds=3600.0)
THREE_ROUNDS = MapRounds(rounds=3, agents=AGENTS, dossier_seconds=600.0, share_seconds=3600.0)
NEEDS = 600.0 + 3600.0 + TEST_SECONDS
END = NOW + 4 * 3600.0
HEAD = "the integration head"


class DeskMaps:
    """The scheduler's side of a mapping branch in these tests: no dossier pass runs, and the split asks the fork desk
    for one share a component agent, cut where the mapping branch opened, as the session's own does."""

    def __init__(self, desk: ForkDesk, mapped: asyncio.Event | None = None) -> None:
        self._desk = desk
        self._mapped = mapped

    @property
    def calls(self) -> MapCalls:
        return MapCalls(self._start, self._split)

    async def _start(self, _source: str, _start_commit: str, _deadline: float) -> DossierStart | None:
        return None

    async def _split(
        self, branch: str, start_commit: str, map_for: tuple[str, ...], _outcome: DossierOutcome | None
    ) -> str:
        if self._mapped is not None:
            await self._mapped.wait()
        answers = [await self._desk.admit_share(ShareRequest(branch, start_commit, agent, "")) for agent in map_for]
        return ", ".join(answer.status.value for answer in answers)


async def _mapping_bench(tmp_path: Path, mapped: asyncio.Event | None = None) -> Bench:
    """A bench of three branch slots whose mapping branches hand their shares to its fork desk: at once, or once
    ``mapped`` is set, for a map that takes its time."""

    bench = await Bench(tmp_path).rooted()
    bench.sessions.map_with(DeskMaps(bench.desk, mapped).calls)
    return bench


async def _first_round(bench: Bench) -> None:
    """The first round as EXPLORE opens it: a branch for each agent, ``b01`` and ``b02``, and a specialist's beside
    them, ``b03``, which takes the roster's last slot."""

    await bench.control.open_agent_branches(AGENTS, bench.root, OPEN_BY)
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    await _runs_started()


async def _agent_ended(bench: Bench, branch: str) -> None:
    await bench.control.stop_branch(branch, BranchStop(StopCause.GAVE_UP, "its agent's run ended", NOW))


async def _tick(explorer: Explorer, rounds: MapRounds, explore_end: float = END) -> bool:
    """What the explore loop does of a tick for the branches' slots, in its order: stop the branches whose run
    ended, keep the map rounds, fill the free slots from the desk's queue, start what the desk admitted. Whether a
    round opened."""

    await explorer._stop_given_up()
    opened = await explorer._rounds.tick(rounds, explore_end, TEST_SECONDS)
    explorer._desk.fill_free_slots()
    await explorer._start_admitted(OPEN_BY)
    await _runs_started()
    return opened


def _mapping(bench: Bench) -> list[str]:
    return sorted(bench.sessions.mapping)


@pytest.mark.parametrize("count", [1, 0])
async def test_a_session_of_one_map_round_holds_nothing_and_opens_no_further_round(tmp_path: Path, count: int) -> None:
    bench = await _mapping_bench(tmp_path)
    explorer = _explorer(bench, tmp_path)
    await _first_round(bench)
    await _agent_ended(bench, "b01")
    await _agent_ended(bench, "b02")

    opened = await _tick(explorer, MapRounds(rounds=count, agents=AGENTS))

    assert opened is False and _mapping(bench) == []
    assert bench.roster.rounds == RoundSlots() and bench.roster.free_slots() == 2
    assert "map_rounds" not in json.loads((tmp_path / "MB-roster.json").read_text())
    assert [entry.branch for entry in bench.roster.entries()] == [INTEGRATION_BRANCH, "b01", "b02", "b03"]
    assert not [row for row in _decisions(tmp_path) if row["reason"] in (ROUND_OPENED, ROUND_TOO_LATE)]


async def test_several_rounds_with_no_component_agent_hold_nothing_either(tmp_path: Path) -> None:
    bench = await _mapping_bench(tmp_path)
    explorer = _explorer(bench, tmp_path)

    opened = await _tick(explorer, MapRounds(rounds=3))

    assert opened is False and bench.roster.rounds == RoundSlots() and _mapping(bench) == []


async def test_the_slot_an_agents_branch_left_is_kept_for_the_next_round_while_another_still_runs(
    tmp_path: Path,
) -> None:
    bench = await _mapping_bench(tmp_path)
    explorer = _explorer(bench, tmp_path)
    await _first_round(bench)

    assert await _tick(explorer, TWO_ROUNDS) is False
    assert bench.roster.rounds == RoundSlots(), "every agent's branch runs: nothing to keep"

    await _agent_ended(bench, "b01")
    opened = await _tick(explorer, TWO_ROUNDS)

    assert opened is False and _mapping(bench) == [], "b02 still runs"
    assert bench.roster.rounds == RoundSlots(held=1)
    assert (bench.roster.free_slots(), bench.roster.free_slots(BranchOrigin.SHARE)) == (0, 1)
    refill = BatchStart(BranchOrigin.REFILL, bench.root, OPEN_BY)
    assert await bench.control.open_branches(1, refill) == (), "the judge's branch finds no slot"
    assert bench.roster.next_branch_id() == "b04", "and took no branch id"


async def test_the_next_round_opens_from_the_integration_head_once_every_agents_branch_has_ended(
    tmp_path: Path,
) -> None:
    bench = await _mapping_bench(tmp_path)
    explorer = _explorer(bench, tmp_path)
    await _first_round(bench)
    head = await bench.repo.commit(INTEGRATION_BRANCH, bench.root, BASELINE, "the first round's merge")
    await _agent_ended(bench, "b01")
    await _agent_ended(bench, "b02")

    opened = await _tick(explorer, TWO_ROUNDS)

    assert opened is True
    assert bench.sessions.mapping == {"b04": AGENTS} and bench.sessions.started["b04"] == head
    assert bench.roster.rounds == RoundSlots(held=0, opened=1)
    assert json.loads((tmp_path / "MB-roster.json").read_text())["map_rounds"] == {"held": 0, "opened": 1}
    [row] = [row for row in _decisions(tmp_path) if row["reason"] == ROUND_OPENED]
    assert (row["kind"], row["branch"]) == ("share", "b04")
    assert row["detail"] == {"round": 2, "of": 2, "start_commit": head, "agents": list(AGENTS)}

    assert await _tick(explorer, TWO_ROUNDS) is False, "the mapping branch ended, its shares take the round's slots"
    assert await _tick(explorer, TWO_ROUNDS) is False

    shares = {entry.branch: entry for entry in bench.roster.entries() if entry.origin is BranchOrigin.SHARE}
    assert sorted(shares) == ["b05", "b06"]
    assert {entry.status for entry in shares.values()} == {BranchStatus.RUNNING}
    assert {entry.start_commit for entry in shares.values()} == {head}
    assert [bench.sessions.agents[branch] for branch in ("b05", "b06")] == list(AGENTS)
    assert bench.roster.entry("b04").stop is not None and bench.roster.entry("b03").stop is None
    assert bench.roster.rounds == RoundSlots(held=0, opened=1)

    await _agent_ended(bench, "b05")
    await _agent_ended(bench, "b06")

    assert await _tick(explorer, TWO_ROUNDS) is False, "two rounds were asked, and two have run"
    assert _mapping(bench) == ["b04"] and bench.roster.rounds == RoundSlots(held=0, opened=1)
    assert bench.roster.free_slots() == 2, "the slots go back to every branch"


async def test_while_a_rounds_mapping_branch_maps_its_shares_slots_are_held_once_and_the_judge_has_the_rest(
    tmp_path: Path,
) -> None:
    mapped = asyncio.Event()
    bench = await _mapping_bench(tmp_path, mapped)
    explorer = _explorer(bench, tmp_path)

    assert await _tick(explorer, THREE_ROUNDS) is True
    assert await _tick(explorer, THREE_ROUNDS) is False

    assert _mapping(bench) == ["b01"] and bench.roster.entry("b01").stop is None, "the map is not made yet"
    assert bench.roster.rounds == RoundSlots(held=0, opened=1) and bench.roster.held_for_shares() == 1
    assert bench.roster.free_slots() == 1, "three slots: the mapping branch's, its second share's, and one more"

    mapped.set()
    await _runs_started()
    assert await _tick(explorer, THREE_ROUNDS) is False

    shares = [entry.branch for entry in bench.roster.entries() if entry.origin is BranchOrigin.SHARE]
    assert shares == ["b02", "b03"] and bench.roster.free_slots() == 1


async def test_a_share_that_waits_for_a_slot_keeps_the_next_round_from_opening_and_a_third_round_follows_the_second(
    tmp_path: Path,
) -> None:
    bench = await _mapping_bench(tmp_path)
    explorer = _explorer(bench, tmp_path)
    await bench.control.open_branches(2, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    one_agent = MapRounds(rounds=3, agents=AGENTS[:1], dossier_seconds=600.0, share_seconds=3600.0)

    assert await _tick(explorer, one_agent) is True, "the second round's mapping branch takes the last slot"
    waiting = [(pending.branch, pending.origin) for pending in bench.desk.pending()]
    assert waiting == [("b04", BranchOrigin.SHARE)], "its share has no slot until the mapping branch ends"

    assert await _tick(explorer, one_agent) is False, "the mapping branch ended; the share that waits is the round"

    assert _mapping(bench) == ["b03"] and bench.roster.rounds == RoundSlots(held=0, opened=1)
    assert bench.roster.entry("b04").status is BranchStatus.RUNNING

    await _agent_ended(bench, "b04")
    assert await _tick(explorer, one_agent) is True

    assert _mapping(bench) == ["b03", "b05"] and bench.roster.rounds == RoundSlots(held=0, opened=2)
    numbered = [row["detail"]["round"] for row in _decisions(tmp_path) if row["reason"] == ROUND_OPENED]
    assert numbered == [2, 3]


async def test_no_further_round_opens_into_less_of_explore_than_one_needs_and_the_kept_slots_go_back(
    tmp_path: Path,
) -> None:
    bench = await _mapping_bench(tmp_path)
    explorer = _explorer(bench, tmp_path)
    await _first_round(bench)
    await _agent_ended(bench, "b01")
    assert await _tick(explorer, TWO_ROUNDS) is False and bench.roster.rounds == RoundSlots(held=1)
    await _agent_ended(bench, "b02")

    late = NOW + NEEDS - 1.0
    assert await _tick(explorer, TWO_ROUNDS, late) is False
    assert await _tick(explorer, TWO_ROUNDS, late) is False

    assert _mapping(bench) == [] and bench.roster.rounds == RoundSlots()
    assert bench.roster.free_slots() == 2
    [row] = [row for row in _decisions(tmp_path) if row["reason"] == ROUND_TOO_LATE]
    assert (row["kind"], row["branch"]) == ("share", INTEGRATION_BRANCH)
    assert row["detail"] == {"round": 2, "of": 2, "explore_left_seconds": NEEDS - 1.0, "needs_seconds": NEEDS}


async def test_a_further_round_opens_into_exactly_what_one_needs(tmp_path: Path) -> None:
    bench = await _mapping_bench(tmp_path)
    explorer = _explorer(bench, tmp_path)

    assert TWO_ROUNDS.needs_seconds(TEST_SECONDS) == NEEDS
    assert await _tick(explorer, TWO_ROUNDS, NOW + NEEDS) is True
    assert _mapping(bench) == ["b01"]


async def test_a_round_whose_mapping_branch_did_not_start_is_a_round_spent(tmp_path: Path) -> None:
    bench = await Bench(tmp_path, runtime=BrokenRuntime).rooted()
    bench.sessions.map_with(DeskMaps(bench.desk).calls)
    explorer = _explorer(bench, tmp_path)

    assert await _tick(explorer, TWO_ROUNDS) is True
    assert await _tick(explorer, TWO_ROUNDS) is False

    stop = bench.roster.entry("b01").stop
    assert stop is not None and stop.cause is StopCause.START_FAILED
    assert bench.roster.rounds == RoundSlots(held=0, opened=1)
    assert [entry.branch for entry in bench.roster.entries()] == [INTEGRATION_BRANCH, "b01"], "no second try"


async def test_the_start_of_explore_gives_back_the_slots_an_earlier_run_of_the_session_kept(tmp_path: Path) -> None:
    bench = await _mapping_bench(tmp_path)
    explorer = _explorer(bench, tmp_path)
    bench.roster.hold_round(2)
    window = ExploreWindow(bench.root, bench.root, END, END, TEST_SECONDS, math.inf, math.inf, (), ())

    await explorer._open_named(window)

    assert bench.roster.rounds == RoundSlots() and bench.roster.free_slots() == 3


class _Quiet:
    """The session's events in these tests: no card is short and nothing happened."""

    async def record_card_shortage(self) -> bool:
        return False

    async def detect(self) -> bool:
        return False


class _NotedDesk(ForkDesk):
    """The fork desk, noting in ``noted`` each time the loop fills the free slots."""

    noted: list[str]

    def fill_free_slots(self) -> None:
        self.noted.append("fill")
        super().fill_free_slots()


class _NotedControl:
    """The branch control of an explore loop in these tests: it notes in ``noted`` what the loop asks of it, and opens
    a mapping branch as an entry on the roster, holding its shares' slots and starting nothing."""

    def __init__(self, roster: Roster, noted: list[str]) -> None:
        self._roster = roster
        self._noted = noted

    async def push_quota(self) -> None:
        self._noted.append("quota")

    async def stop_overrun_repairs(self) -> tuple[str, ...]:
        return ()

    async def integration_head(self) -> str:
        return HEAD

    async def open_map_branch(
        self, map_for: tuple[str, ...], start_commit: str, _deadline: float
    ) -> tuple[BranchEntry, ...]:
        self._noted.append(f"map round for {len(map_for)} from {start_commit}")
        branch = self._roster.next_branch_id()
        entry = self._roster.open(branch, origin=BranchOrigin.AGENT, start_commit=start_commit, k=1)
        self._roster.hold(branch, len(map_for) - 1)
        return (entry,)


class _NotedSpecialists:
    """The specialist lifecycle of these tests: it notes each branch the loop asks the state of, and knows none."""

    def __init__(self, noted: list[str]) -> None:
        self._noted = noted

    async def status(self, branch: str) -> None:
        self._noted.append(f"state of {branch}")


async def _steered(tmp_path: Path, rounds: MapRounds) -> tuple[Roster, list[str]]:
    """The roster and what was noted after the explore loop ran two minutes of EXPLORE, asked for ``rounds``, over a
    roster of three slots with one specialist's branch, ``b01``; too short a time for the judge to be asked. Every
    peer of the loop is a double that does no work the virtual clock cannot see."""

    time = VirtualClock(NOW)
    noted: list[str] = []
    roster = Roster(RosterCaps(3, 2, 8), tmp_path / "MB-roster.json", time.clock)
    roster.add_integration("root", k=1)
    roster.open(roster.next_branch_id(), origin=BranchOrigin.FIRST_BATCH, start_commit="root", k=2)
    decisions = DecisionLog(tmp_path / "MB-decisions.jsonl", time.clock)
    desk = _NotedDesk(roster, decisions, time.clock)
    desk.noted = noted
    context = SimpleNamespace(
        roster=roster, desk=desk, reserved=None, blackboard=None, decisions=decisions, clock=time.clock
    )
    steering = SimpleNamespace(
        judge=None,
        interval_seconds=60.0,
        progress=SimpleNamespace(policy=SimpleNamespace(metric="output_throughput")),
        widening=None,
        similarity=None,
        events=_Quiet(),
        specialists=_NotedSpecialists(noted),
        toolbox=None,
        dev_leases=None,
        play=None,
        manifest=tmp_path / "manifest.json",
        workload=None,
    )
    explorer = Explorer(context, _NotedControl(roster, noted), None, steering, None)  # type: ignore[arg-type]
    end = NOW + 120.0
    window = ExploreWindow("root", "root", end, end, 5.0, math.inf, math.inf, (), (), rounds=rounds)
    merging: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    assert await explorer._steer(window, merging) is SessionStopReason.TIME_EXHAUSTED
    return roster, noted


async def test_the_explore_loop_keeps_the_rounds_each_tick_after_its_stops_and_before_it_fills_the_free_slots(
    tmp_path: Path,
) -> None:
    rounds = MapRounds(rounds=2, agents=AGENTS, dossier_seconds=0.0, share_seconds=30.0)

    roster, noted = await _steered(tmp_path, rounds)

    opened = f"map round for 2 from {HEAD}"
    assert noted[:4] == ["quota", "state of b01", opened, "fill"], "the first tick, in the loop's order"
    assert noted.count(opened) == 1, "the second round is the last"
    assert noted.count("fill") == 24, "a tick every five seconds of the two minutes"
    assert roster.rounds == RoundSlots(held=0, opened=1)
    mapping = roster.entry("b02")
    assert (mapping.origin, mapping.start_commit) == (BranchOrigin.AGENT, HEAD)
    assert roster.held_for_shares() == 1 and roster.free_slots() == 0


async def test_the_explore_loop_of_a_session_of_one_map_round_opens_none(tmp_path: Path) -> None:
    roster, noted = await _steered(tmp_path, MapRounds(agents=AGENTS))

    assert noted[:3] == ["quota", "state of b01", "fill"]
    assert not [note for note in noted if note.startswith("map round")]
    assert [entry.branch for entry in roster.entries()] == [INTEGRATION_BRANCH, "b01"]
    assert "map_rounds" not in json.loads((tmp_path / "MB-roster.json").read_text())
