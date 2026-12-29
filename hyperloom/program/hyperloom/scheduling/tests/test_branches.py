# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Branch control: opening records ``OPEN`` and starts specialists, stopping withdraws everything once."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest
from hyperloom.contracts.recipe import ConfigDelta, Recipe, RecipeDelta
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.contracts.fork import AdmissionStatus, RepairRequest
from hyperloom.contracts.intent import Intent, IntentLayer
from hyperloom.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom.contracts.lifecycle import HOME, BranchTask
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom.contracts.blackboard.records import LineageEvent
from hyperloom.contracts.blackboard.vocab import BranchDriver, LineageKind
from hyperloom.blackboard import LocalBlackboard
from hyperloom.blackboard.rsi.briefing import SessionBriefs
from hyperloom.repo.git_repo import GitExperimentRepo
from hyperloom.scheduling import branches
from hyperloom.scheduling.branches import BatchStart, BranchControl, BranchFocus
from hyperloom.session.clock import Clock
from hyperloom.scheduling.context import SchedulerContext
from hyperloom.session.layout import SessionLayout
from hyperloom.scheduling.decisions import DecisionLog
from hyperloom.scheduling.forks import WAITING_FOR_NODE, AdmittedBranch, ForkDesk, NamedAgent
from hyperloom.scheduling.placement import HomeOnly, Places
from hyperloom.session.processes import ProcessRegistry
from hyperloom.scheduling.roster import BranchOrigin, BranchStatus, BranchStop, Roster
from hyperloom.contracts.blackboard.vocab import StopCause
from hyperloom.session.settings import RosterCaps
from hyperloom.specialist.map_session import MapCalls
from hyperloom.scheduling.tests.peer_fakes import (
    BASE_IMAGE_DIGEST,
    SPECIALIST_POLL_SECONDS,
    DownToolbox,
    GivenPlaces,
    RecordedReservations,
    RecordedSessions,
    RecordingToolbox,
    RefusingRuntime,
    SessionStep,
    specialist_runtime,
    tagged,
)

NOW = 1_700_000_000.0
OPEN_BY = NOW + 3600.0
ASKED = "aiter::add_rmsnorm_quant_kernel (norm): fuse with the following quant step"
CLOCK = Clock(now=lambda: NOW)
BASELINE = Recipe(BASE_IMAGE_DIGEST)


class BrokenRuntime(RefusingRuntime):
    """A runtime that cannot start ``b01`` and cannot re-size any specialist; a failure double, not a placeholder."""

    async def start(self, branch: str, start_commit: str, task: BranchTask = BranchTask()) -> None:
        if branch == "b01":
            raise RuntimeError(f"no GPU left for {branch}")
        await super().start(branch, start_commit, task)

    async def set_k(self, branch: str, k: int) -> None:
        raise RuntimeError(f"{branch} did not take K {k}")


class HangingStartRuntime(RefusingRuntime):
    """A runtime whose start of ``b01`` never returns; a failure double, not a placeholder."""

    async def start(self, branch: str, start_commit: str, task: BranchTask = BranchTask()) -> None:
        if branch == "b01":
            await asyncio.Event().wait()
        await super().start(branch, start_commit, task)


class StartedThenHangingRuntime(RefusingRuntime):
    """A runtime whose start of ``b01`` brings the specialist up and then never returns; a failure double, not a
    placeholder."""

    async def start(self, branch: str, start_commit: str, task: BranchTask = BranchTask()) -> None:
        await super().start(branch, start_commit, task)
        if branch == "b01":
            await asyncio.Event().wait()


class CrowdingRuntime(RefusingRuntime):
    """A runtime during whose start of ``b01`` the fork desk admits two forks of it onto ``roster``, taking the last
    free slots; a test double for the admissions that race an opening batch, not a placeholder."""

    roster: Roster

    async def start(self, branch: str, start_commit: str, task: BranchTask = BranchTask()) -> None:
        await super().start(branch, start_commit, task)
        if branch == "b01":
            for _ in range(2):
                self.roster.open(
                    self.roster.next_branch_id(), origin=BranchOrigin.FORK, start_commit="", k=1, from_branch=branch
                )


class HangingSetKRuntime(RefusingRuntime):
    """A runtime that never returns from a new K; a failure double, not a placeholder."""

    async def set_k(self, branch: str, k: int) -> None:
        await asyncio.Event().wait()


class Bench:
    def __init__(
        self,
        tmp_path: Path,
        refusing: frozenset[str] = frozenset(),
        runtime: type[RefusingRuntime] = RefusingRuntime,
        clock: Clock = CLOCK,
        steps: Mapping[str, SessionStep] | None = None,
        places: Places | None = None,
    ) -> None:
        self.clock = clock
        self.places = places
        self.blackboard = LocalBlackboard(tmp_path / "nb", Writer(Role.SCHEDULER, "scheduler"), clock=clock.now)
        self.gate_blackboard = LocalBlackboard(tmp_path / "nb", Writer(Role.GATE, "rule-gate"), clock=clock.now)
        self.roster = Roster(RosterCaps(3, 2, 8), tmp_path / "MB-roster.json", clock)
        self.desk = ForkDesk(self.roster, DecisionLog(tmp_path / "MB-decisions.jsonl", clock), clock)
        self.reserved = RecordedReservations()
        self.repo_path = tmp_path / "repo"
        blobs = LocalBlobStore(tmp_path / "blobs")
        self.repo = GitExperimentRepo(self.repo_path, blobs)
        self.toolbox = RecordingToolbox(
            LocalBlackboard(tmp_path / "nb", Writer(Role.TOOLBOX, "toolbox"), clock=clock.now),
            repo=self.repo,
            clock=clock.now,
        )
        self.sessions = RecordedSessions(self.toolbox, self.repo, self.blackboard, steps=steps)
        self.runtime = specialist_runtime(
            tmp_path / "nb", self.toolbox, self.repo, self.sessions, blobs, now=clock.now, runtime=runtime
        )
        self.runtime.refusing = refusing
        self.root = ""
        self.control = self.controlling(self.toolbox, tmp_path)

    def context(self, tmp_path: Path) -> SchedulerContext:
        decisions = DecisionLog(tmp_path / "MB-decisions.jsonl", self.clock)
        return SchedulerContext(
            SessionLayout(tmp_path),
            self.roster,
            self.blackboard,
            decisions,
            ProcessRegistry(tmp_path / "MB-pids.jsonl", self.clock),
            self.clock,
            self.desk,
            self.reserved,
            self.places if self.places is not None else HomeOnly(),
        )

    def controlling(self, toolbox: RecordingToolbox, tmp_path: Path) -> BranchControl:
        return BranchControl(self.context(tmp_path), self.runtime, toolbox, self.repo, SessionBriefs(self.blackboard))

    async def rooted(self) -> Bench:
        self.root = await self.repo.init_root(BASELINE)
        await self.blackboard.record_lineage(LineageEvent(LineageKind.ROOT, INTEGRATION_BRANCH, commit_id=self.root))
        self.roster.add_integration(self.root, k=1)
        return self


async def _runs_started() -> None:
    """Let the runtime start the runs of the branches it was asked to start; it starts each in a task of its own."""

    await asyncio.sleep(SPECIALIST_POLL_SECONDS)


async def _relaunched(sessions: RecordedSessions, branch: str) -> None:
    while len(sessions.directions.get(branch, ())) < 2:
        await _runs_started()


async def test_the_opening_batch_is_recorded_started_and_given_quota(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()

    opened = await bench.control.open_branches(2, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    await _runs_started()

    assert [entry.branch for entry in opened] == ["b01", "b02"]
    assert bench.sessions.started == {"b01": bench.root, "b02": bench.root}
    assert bench.sessions.k == {"b01": 2, "b02": 2}
    assert [await bench.repo.head(branch) for branch in ("b01", "b02")] == [bench.root, bench.root]
    view = (await bench.blackboard.snapshot()).lineage
    assert {branch.branch: branch.start_commit for branch in view.branches}["b02"] == bench.root
    assert dict(bench.toolbox.policies[-1].branch_k) == {INTEGRATION_BRANCH: 1, "b01": 2, "b02": 2}
    assert bench.sessions.quota_at_start == {"b01": 2, "b02": 2}


async def test_a_batch_stops_at_the_first_slot_an_admission_took_and_spends_no_branch_id_on_it(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path, runtime=CrowdingRuntime).rooted()
    assert isinstance(bench.runtime, CrowdingRuntime)
    bench.runtime.roster = bench.roster

    opened = await bench.control.open_branches(3, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))

    assert [entry.branch for entry in opened] == ["b01"]
    assert [entry.branch for entry in bench.roster.entries() if entry.origin is BranchOrigin.FORK] == ["b02", "b03"]
    await bench.control.stop_branch("b02", BranchStop(StopCause.JUDGE, "flat", NOW))
    assert [
        entry.branch
        for entry in await bench.control.open_branches(1, BatchStart(BranchOrigin.REFILL, bench.root, OPEN_BY))
    ] == ["b04"]
    assert json.loads((tmp_path / "MB-roster.json").read_text())["issued_branch_ids"] == 4


async def test_a_batch_briefs_and_logs_the_judges_focus_as_written_and_names_its_op_on_the_open_lineage(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()
    briefs = SessionBriefs(bench.blackboard)
    bench.control = BranchControl(bench.context(tmp_path), bench.runtime, bench.toolbox, bench.repo, briefs)

    start = BatchStart(BranchOrigin.REFILL, await bench.control.integration_head(), OPEN_BY)
    await bench.control.open_branches(2, start, (BranchFocus(ASKED, "aiter::add_rmsnorm_quant_kernel"),))
    await _runs_started()

    assert start.start_commit == bench.root
    assert {branch: briefs.for_branch(branch).focus for branch in ("b01", "b02")} == {"b01": ASKED, "b02": ""}
    assert bench.sessions.briefs == {"b01": "", "b02": ""}
    opened = [json.loads(line) for line in (tmp_path / "MB-decisions.jsonl").read_text().splitlines()]
    assert [(row["branch"], row["detail"]["focus"]) for row in opened if row["kind"] == "open"] == [
        ("b01", ASKED),
        ("b02", ""),
    ]
    view = {branch.branch: branch.focus for branch in (await bench.blackboard.snapshot()).lineage.branches}
    assert (view["b01"], view["b02"]) == ("aiter::add_rmsnorm_quant_kernel", "")


async def test_user_branches_open_at_the_root_at_the_highest_k_on_their_directions_up_to_the_free_slots(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()
    directions = ("Fuse the MoE gate.", "Tune attention.", "Try a bigger batch.", "One too many.")

    opened = await bench.control.open_user_branches(directions, bench.root, OPEN_BY)
    await _runs_started()

    assert [(entry.branch, entry.origin, entry.k) for entry in opened] == [
        (branch, BranchOrigin.USER, 2) for branch in ("b01", "b02", "b03")
    ]
    assert bench.sessions.started == {"b01": bench.root, "b02": bench.root, "b03": bench.root}
    rows = [json.loads(line) for line in (tmp_path / "MB-decisions.jsonl").read_text().splitlines()]
    assert [(row["branch"], row["reason"], row["detail"]["direction"]) for row in rows if row["kind"] == "open"] == [
        ("b01", "user branch started", "Fuse the MoE gate."),
        ("b02", "user branch started", "Tune attention."),
        ("b03", "user branch started", "Try a bigger batch."),
    ]
    assert json.loads((tmp_path / "MB-roster.json").read_text())["issued_branch_ids"] == 3


async def test_agent_branches_open_at_the_root_at_the_highest_k_after_the_user_branches_each_on_its_agent(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()

    await bench.control.open_user_branches(("Fuse the MoE gate.",), bench.root, OPEN_BY)
    opened = await bench.control.open_agent_branches(("https://github.com/acme/agent@v1",), bench.root, OPEN_BY)
    await _runs_started()

    assert [(entry.branch, entry.origin, entry.k) for entry in opened] == [("b02", BranchOrigin.AGENT, 2)]
    assert bench.sessions.agents == {"b02": "https://github.com/acme/agent@v1"}
    assert bench.sessions.deadlines["b02"] == OPEN_BY
    assert bench.sessions.started["b02"] == bench.root
    rows = [json.loads(line) for line in (tmp_path / "MB-decisions.jsonl").read_text().splitlines()]
    assert ("b02", "agent branch started") in [(row["branch"], row["reason"]) for row in rows if row["kind"] == "open"]
    assert bench.sessions.plans == {"b02": ""}


async def test_each_agent_branch_starts_on_its_own_share_of_the_directions_in_order(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()

    agents = ("/agents/component", "/agents/other", "/agents/component")
    await bench.control.open_agent_branches(
        agents, bench.root, OPEN_BY, ("/shares/share-1.json", "", "/shares/share-2.json")
    )
    await _runs_started()

    assert bench.sessions.agents == {"b01": "/agents/component", "b02": "/agents/other", "b03": "/agents/component"}
    assert bench.sessions.plans == {"b01": "/shares/share-1.json", "b02": "", "b03": "/shares/share-2.json"}


async def test_the_blackboard_records_an_agent_branch_as_autonomous_and_a_user_branch_as_specialist(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()

    await bench.control.open_user_branches(("Fuse the MoE gate.",), bench.root, OPEN_BY)
    await bench.control.open_agent_branches(("https://github.com/acme/agent@v1",), bench.root, OPEN_BY)
    await _runs_started()

    drivers = {node.branch: node.driver for node in (await bench.blackboard.snapshot()).lineage.branches}
    assert (drivers["b01"], drivers["b02"]) == (BranchDriver.SPECIALIST, BranchDriver.AUTONOMOUS)


AGENT = "https://github.com/acme/agent@v1"
NODE_B = "node-b"


def _roster_records(tmp_path: Path) -> dict[str, dict[str, object]]:
    document = json.loads((tmp_path / "MB-roster.json").read_text())
    return {record["branch"]: record for record in document["entries"]}


def _decisions(tmp_path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in (tmp_path / "MB-decisions.jsonl").read_text().splitlines()]


async def test_a_session_on_one_node_runs_every_branch_at_home_and_its_roster_names_no_node(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()

    await bench.control.open_user_branches(("Fuse the MoE gate.",), bench.root, OPEN_BY)
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)
    await _runs_started()

    placed = [(entry.branch, entry.node, entry.status) for entry in bench.roster.entries()[1:]]
    assert placed == [("b01", HOME, BranchStatus.RUNNING), ("b02", HOME, BranchStatus.RUNNING)]
    assert bench.sessions.nodes == {"b01": HOME, "b02": HOME}
    assert all("node" not in record for record in _roster_records(tmp_path).values())
    assert all("node" not in row["detail"] for row in _decisions(tmp_path))
    assert bench.desk.waiting() == ()


async def test_an_agents_branch_runs_on_the_node_found_for_it_and_a_specialists_branch_is_never_placed(
    tmp_path: Path,
) -> None:
    places = GivenPlaces(NODE_B)
    bench = await Bench(tmp_path, places=places).rooted()

    await bench.control.open_user_branches(("Fuse the MoE gate.",), bench.root, OPEN_BY)
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    opened = await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)
    await _runs_started()

    assert places.asked == 1, "only an agent's branch holds cards of its own"
    assert [(entry.branch, entry.node, entry.status) for entry in opened] == [("b03", NODE_B, BranchStatus.RUNNING)]
    assert bench.sessions.nodes == {"b01": HOME, "b02": HOME, "b03": NODE_B}
    records = _roster_records(tmp_path)
    assert records["b03"]["node"] == NODE_B
    assert "node" not in records["b01"] and "node" not in records["b02"]
    started = [row for row in _decisions(tmp_path) if row["reason"] == "agent branch started"]
    assert [(row["branch"], row["detail"]["node"]) for row in started] == [("b03", NODE_B)]
    assert Roster(RosterCaps(3, 2, 8), tmp_path / "MB-roster.json", CLOCK).entry("b03").node == NODE_B


async def test_an_agents_branch_no_node_has_room_for_waits_admitted_on_the_desk_and_holds_its_slot(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path, places=GivenPlaces(None)).rooted()

    opened = await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY, ("/shares/share-1.json",))
    await _runs_started()

    waiting = [(entry.branch, entry.origin, entry.status, entry.k, entry.node) for entry in opened]
    assert waiting == [("b01", BranchOrigin.AGENT, BranchStatus.ADMITTED, 2, HOME)]
    assert bench.desk.waiting() == (AdmittedBranch("b01", bench.root, named=NamedAgent(AGENT, "/shares/share-1.json")),)
    assert bench.roster.free_slots() == 2, "the waiting branch holds one of the three slots"
    assert bench.sessions.started == {} and bench.sessions.nodes == {}, "nothing of it was started"
    assert all("b01" not in policy.branch_k for policy in bench.toolbox.policies), "no quota while it waits"
    assert [node.branch for node in (await bench.blackboard.snapshot()).lineage.branches] == [INTEGRATION_BRANCH]
    logged = [(row["branch"], row["kind"], row["reason"]) for row in _decisions(tmp_path)]
    assert logged == [("b01", "open", WAITING_FOR_NODE)]


async def test_a_waiting_branch_starts_on_the_node_that_got_room_however_long_it_waited(tmp_path: Path) -> None:
    times = [NOW]
    clock = Clock(now=lambda: times[0])
    bench = await Bench(tmp_path, clock=clock, places=GivenPlaces(None)).rooted()
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY, ("/shares/share-1.json",))
    (admitted,) = bench.desk.waiting()

    times[0] = NOW + 4 * branches.SPECIALIST_START_SECONDS
    bench.desk.release(admitted.branch)
    await bench.control.start_admitted(admitted, OPEN_BY, NODE_B)
    await _runs_started()

    entry = bench.roster.entry("b01")
    assert (entry.status, entry.node, entry.start_commit, entry.stop) == (
        BranchStatus.RUNNING,
        NODE_B,
        bench.root,
        None,
    )
    assert bench.sessions.agents == {"b01": AGENT} and bench.sessions.plans == {"b01": "/shares/share-1.json"}
    assert bench.sessions.nodes == {"b01": NODE_B} and bench.sessions.deadlines == {"b01": OPEN_BY}
    drivers = {node.branch: node.driver for node in (await bench.blackboard.snapshot()).lineage.branches}
    assert drivers["b01"] is BranchDriver.AUTONOMOUS
    assert _roster_records(tmp_path)["b01"]["node"] == NODE_B


async def _no_pass(_source: str, _start_commit: str, _deadline: float) -> None:
    return None


async def _no_split(_branch: str, _start_commit: str, _map_for: tuple[str, ...], _outcome: object) -> str:
    return "no share asked in this test"


@pytest.mark.parametrize("answer", [NODE_B, None], ids=["another node has room", "no node has room"])
async def test_a_mapping_branch_is_asked_no_place_and_runs_on_the_sessions_own_node(
    tmp_path: Path, answer: str | None
) -> None:
    places = GivenPlaces(answer)
    bench = await Bench(tmp_path, places=places).rooted()
    bench.sessions.map_with(MapCalls(_no_pass, _no_split, lambda: None))

    opened = await bench.control.open_map_branch(("/agents/component", "/agents/other"), bench.root, OPEN_BY)
    await _runs_started()

    assert places.asked == 0, "its pass leases cards of the session's own node, whatever a place says"
    assert [(entry.branch, entry.status, entry.node) for entry in opened] == [("b01", BranchStatus.RUNNING, HOME)]
    assert bench.sessions.mapping == {"b01": ("/agents/component", "/agents/other")}
    assert bench.sessions.nodes == {"b01": HOME} and "node" not in _roster_records(tmp_path)["b01"]
    assert bench.desk.waiting() == (), "it does not wait for a node"
    assert bench.roster.free_slots() == 1, "its own slot and the one it holds for its second share are taken"


async def test_a_waiting_branch_the_roster_has_no_slot_for_takes_no_branch_id(tmp_path: Path) -> None:
    bench = await Bench(tmp_path, places=GivenPlaces(None)).rooted()
    await bench.control.open_branches(3, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))

    opened = await bench.control.open_agent_branches((AGENT, AGENT), bench.root, OPEN_BY)

    assert opened == () and bench.desk.waiting() == ()
    assert bench.roster.next_branch_id() == "b04"


async def test_a_branch_the_roster_refuses_is_asked_no_place(tmp_path: Path) -> None:
    places = GivenPlaces(NODE_B)
    bench = await Bench(tmp_path, places=places).rooted()
    await bench.control.open_branches(2, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))

    opened = await bench.control.open_agent_branches((AGENT, AGENT), bench.root, OPEN_BY)

    assert [(entry.branch, entry.node) for entry in opened] == [("b03", NODE_B)]
    assert places.asked == 1, "the second agent's branch found the roster full: its node keeps no answer for it"


async def test_each_user_branchs_specialist_runs_on_its_own_direction_in_every_launch_and_a_judge_opened_one_on_none(
    tmp_path: Path,
) -> None:
    crashed: list[str] = []

    async def crash_once(branch: str) -> None:
        if not crashed:
            crashed.append(branch)
            raise RuntimeError(f"the specialist CLI of {branch} died")

    bench = await Bench(tmp_path, steps={"b01": crash_once}).rooted()

    await bench.control.open_user_branches(("Fuse the MoE gate.", "Tune attention."), bench.root, OPEN_BY)
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    await asyncio.wait_for(_relaunched(bench.sessions, "b01"), 5)

    directions = dict(bench.sessions.directions)
    user_first = directions.pop("b01")
    user_second = directions.pop("b02")
    assert user_first == ["Fuse the MoE gate.", "Fuse the MoE gate."]
    assert user_second == ["Tune attention."]
    assert directions == {"b03": [""]}


def _repair_of(parent_commit: str) -> RepairRequest:
    intent = Intent("b01", parent_commit, "attention", "fp8 kv cache", IntentLayer.CONFIG)
    blocked = Judgement(
        Verdict.BLOCKED, 6.0, 2.0, ("r1", "r2"), {"output_throughput": 1060.0}, accuracy=AccuracyVerdict.FAILED
    )
    return RepairRequest(intent, tagged("fp8-kv"), blocked, "per-tensor KV scales; scale per head")


async def _admit_repair(bench: Bench) -> RepairRequest:
    """Open ``b01``, then admit and start ``b02`` as a repair of a candidate of ``b01`` measured on a fix of it."""

    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    fix = await bench.repo.commit("b01", bench.root, BASELINE, "a fix")
    bench.roster.open("b02", origin=BranchOrigin.REPAIR, start_commit="", k=2, from_branch="b01")
    repair = _repair_of(fix)
    await bench.control.start_admitted(AdmittedBranch("b02", fix, repair), OPEN_BY)
    await _runs_started()
    return repair


async def test_an_admitted_repair_is_cut_and_opens_at_its_commit_with_its_k_its_quota_and_its_request(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()

    repair = await _admit_repair(bench)

    fix = repair.intent.parent_commit
    assert await bench.repo.head("b02") == fix
    assert (bench.sessions.started["b02"], bench.sessions.k["b02"]) == (fix, 2)
    assert bench.sessions.repairs == {"b02": repair}
    assert bench.sessions.quota_at_start["b02"] == 2
    view = {branch.branch: branch for branch in (await bench.blackboard.snapshot()).lineage.branches}
    assert (view["b02"].start_commit, view["b02"].origin, view["b02"].repairs, view["b02"].focus) == (
        fix,
        LineageKind.OPEN,
        "r1",
        "",
    )
    logged = json.loads((tmp_path / "MB-decisions.jsonl").read_text().splitlines()[-1])
    assert (logged["kind"], logged["branch"]) == ("repair", "b02")


async def test_an_admitted_repair_is_cut_at_its_candidates_parent_though_its_branch_committed_past_it(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    measured = await bench.repo.commit("b01", bench.root, BASELINE, "a fix")
    bench.roster.open("b02", origin=BranchOrigin.REPAIR, start_commit="", k=2, from_branch="b01")
    await bench.repo.commit("b01", measured, BASELINE, "a later fix")

    await bench.control.start_admitted(AdmittedBranch("b02", measured, _repair_of(measured)), OPEN_BY)
    await _runs_started()

    assert await bench.repo.head("b02") == measured
    assert bench.sessions.started["b02"] == measured
    assert bench.roster.entry("b02").stop is None


async def test_a_repair_branch_is_stopped_for_its_time_limit_two_hours_after_its_admission(tmp_path: Path) -> None:
    now = [NOW]
    bench = await Bench(tmp_path, clock=Clock(now=lambda: now[0])).rooted()
    await _admit_repair(bench)

    now[0] = NOW + branches.REPAIR_BRANCH_SECONDS - 1
    assert await bench.control.stop_overrun_repairs() == ()
    assert bench.roster.entry("b02").stop is None

    now[0] = NOW + branches.REPAIR_BRANCH_SECONDS
    assert await bench.control.stop_overrun_repairs() == ("b02",)
    assert await bench.control.stop_overrun_repairs() == ()

    expected = BranchStop(StopCause.REPAIR_TIME_LIMIT, "a repair branch runs at most 2 hours", now[0])
    assert bench.roster.entry("b02").stop == expected
    assert bench.roster.entry("b01").stop is None
    assert bench.sessions.stopped == ["b02"] and bench.toolbox.tool_cancels == ["b02"]
    stops = {branch.branch: branch.stop_reason for branch in (await bench.blackboard.snapshot()).lineage.branches}
    assert stops["b02"] == "repair_time_limit: a repair branch runs at most 2 hours"
    logged = json.loads((tmp_path / "MB-decisions.jsonl").read_text().splitlines()[-1])
    assert (logged["kind"], logged["branch"], logged["reason"]) == ("stop", "b02", expected.summary)


async def test_a_fork_the_gate_landed_opens_at_its_fix(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    bench.roster.open("b02", origin=BranchOrigin.FORK, start_commit="", k=2, from_branch="b01")
    await bench.repo.create_branch("b02", bench.root)
    fix = await bench.repo.commit("b02", bench.root, BASELINE, "the fix")
    split = LineageEvent(LineageKind.SPLIT, "b02", commit_id=fix, from_commit=bench.root, from_branch="b01")
    await bench.gate_blackboard.record_lineage(split)

    await bench.control.start_admitted(AdmittedBranch("b02", bench.root), OPEN_BY)
    await _runs_started()

    assert (bench.sessions.started["b02"], bench.sessions.k["b02"]) == (fix, 2)
    view = {branch.branch: branch for branch in (await bench.blackboard.snapshot()).lineage.branches}
    assert (view["b02"].origin, view["b02"].from_branch, view["b02"].focus) == (LineageKind.SPLIT, "b01", "")
    logged = json.loads((tmp_path / "MB-decisions.jsonl").read_text().splitlines()[-1])
    assert (logged["kind"], logged["branch"], logged["detail"]["from_branch"]) == ("fork", "b02", "b01")


async def test_a_fork_the_gate_did_not_land_is_stopped_as_not_started_frees_its_slot_and_is_handed_back(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()
    bench.roster.open("b01", origin=BranchOrigin.FIRST_BATCH, start_commit=bench.root, k=1)
    bench.roster.open("b02", origin=BranchOrigin.FORK, start_commit="", k=1, from_branch="b01")

    await bench.control.void_admitted("b02", "the rule gate did not land the fork")

    assert bench.roster.entry("b02").stop == BranchStop(
        StopCause.START_FAILED, "the rule gate did not land the fork", NOW
    )
    assert bench.roster.free_slots() == 2
    assert bench.reserved.voided == [("b02", "the rule gate did not land the fork")]
    await _runs_started()
    assert "b02" not in bench.sessions.started and bench.toolbox.tool_cancels == ["b02"]


async def test_stopping_a_branch_voids_the_forks_and_repairs_it_queued(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(3, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    queued = await bench.desk.admit_repair(_repair_of(bench.root))

    await bench.control.stop_branch("b01", BranchStop(StopCause.JUDGE, "flat", NOW))
    bench.desk.fill_free_slots()

    assert (queued.status, queued.branch) == (AdmissionStatus.PENDING, "b04")
    assert bench.desk.pending() == () and bench.desk.waiting() == ()
    logged = [json.loads(line) for line in (tmp_path / "MB-decisions.jsonl").read_text().splitlines()]
    [voided] = [row for row in logged if row["kind"] == "repair" and row["detail"].get("status") == "voided"]
    assert (voided["branch"], voided["reason"]) == ("b04", "voided: parent b01 stopped: flat")
    assert bench.reserved.voided == [("b04", "parent b01 stopped: flat")]


async def test_stopping_a_branch_hands_its_admitted_fork_or_repair_back_to_the_gate(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(2, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    admitted = await bench.desk.admit_repair(_repair_of(bench.root))

    await bench.control.stop_branch("b01", BranchStop(StopCause.JUDGE, "flat", NOW))

    assert (admitted.status, admitted.branch) == (AdmissionStatus.ACCEPTED, "b03")
    assert bench.roster.entry("b03").stop == BranchStop(StopCause.JUDGE, "parent b01 stopped: flat", NOW)
    assert bench.reserved.voided == [("b03", "parent b01 stopped: flat")]


async def test_a_branch_that_started_is_not_handed_back_to_the_gate_when_it_stops(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))

    await bench.control.stop_branch("b01", BranchStop(StopCause.JUDGE, "flat", NOW))

    assert bench.reserved.voided == []


async def test_a_repair_whose_specialist_does_not_start_is_handed_back_to_the_gate(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    fix = await bench.repo.commit("b01", bench.root, BASELINE, "a fix")
    toolbox = DownToolbox(
        LocalBlackboard(tmp_path / "nb", Writer(Role.TOOLBOX, "toolbox"), clock=CLOCK.now), repo=bench.repo
    )
    toolbox.down = True
    bench.control = bench.controlling(toolbox, tmp_path)
    bench.roster.open("b02", origin=BranchOrigin.REPAIR, start_commit="", k=2, from_branch="b01")

    await bench.control.start_admitted(AdmittedBranch("b02", fix, _repair_of(fix)), OPEN_BY)

    stop = bench.roster.entry("b02").stop
    assert stop is not None and stop.cause is StopCause.START_FAILED
    assert bench.reserved.voided == [("b02", "ConnectionError: toolbox service down")]


async def test_a_failing_specialist_stop_is_returned_and_still_withdraws_and_records_the_branch(tmp_path: Path) -> None:
    bench = await Bench(tmp_path, refusing=frozenset({"b01"})).rooted()
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))

    failures = await bench.control.stop_branch("b01", BranchStop(StopCause.JUDGE, "flat", NOW))

    assert [str(failure) for failure in failures] == ["the runtime refused to stop b01"]

    assert bench.toolbox.tool_cancels == ["b01"]
    assert "b01" not in bench.toolbox.policies[-1].branch_k
    stops = {branch.branch: branch.stop_reason for branch in (await bench.blackboard.snapshot()).lineage.branches}
    assert stops["b01"] == "judge: flat"
    logged = json.loads((tmp_path / "MB-decisions.jsonl").read_text().splitlines()[-1])
    assert logged["detail"]["failures"] == ["RuntimeError: the runtime refused to stop b01"]


async def test_stopping_a_branch_withdraws_it_once_and_its_admitted_fork_never_starts(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    bench.roster.open("b02", origin=BranchOrigin.FORK, start_commit="", k=1, from_branch="b01")
    stop = BranchStop(StopCause.JUDGE, "flat", NOW)

    await bench.control.stop_branch("b01", stop)
    await bench.control.stop_branch("b01", BranchStop(StopCause.SESSION_END, "time_exhausted", NOW))

    assert bench.sessions.stopped == ["b01"]
    assert bench.toolbox.tool_cancels == ["b02", "b01"]
    assert bench.roster.entry("b01").stop == stop
    assert bench.roster.entry("b02").stop == BranchStop(StopCause.JUDGE, "parent b01 stopped: flat", NOW)
    await bench.control.start_admitted(AdmittedBranch("b02", bench.root), OPEN_BY)
    await _runs_started()
    assert "b02" not in bench.sessions.started
    assert "b02" not in {branch.branch for branch in (await bench.blackboard.snapshot()).lineage.branches}
    stops = {branch.branch: branch.stop_reason for branch in (await bench.blackboard.snapshot()).lineage.branches}
    assert stops["b01"] == "judge: flat"
    assert "b01" not in bench.toolbox.policies[-1].branch_k


async def _held_tests(bench: Bench, count: int) -> list[str]:
    """``count`` explore tests of ``b01``, held by the toolbox's executor until it drains."""

    bench.toolbox.executor.gate.clear()
    return [
        await bench.toolbox.submit_test(
            TestRequest(
                TestKind.TEST,
                Purpose.EXPLORE,
                "b01",
                bench.root,
                delta=RecipeDelta(config=ConfigDelta(server_args=f"--n {n}")),
            )
        )
        for n in range(count)
    ]


async def test_a_judge_stop_leaves_the_branchs_tests_to_finish_under_its_k_and_records_their_results(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    tests = await _held_tests(bench, 3)

    await bench.control.stop_branch("b01", BranchStop(StopCause.JUDGE, "flat", NOW))

    assert bench.toolbox.cancelled == [] and bench.toolbox.tool_cancels == ["b01"]
    assert bench.toolbox.policies[-1].k_for("b01") == 2
    assert (await bench.toolbox.queue_state()).running_by_branch == {"b01": 2}
    await bench.toolbox.drain()
    assert all([(await bench.blackboard.record(test)).result is not None for test in tests])
    await bench.control.push_quota()
    assert "b01" not in bench.toolbox.policies[-1].branch_k


async def test_a_session_end_stop_withdraws_the_branchs_tests(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    tests = await _held_tests(bench, 2)

    await bench.control.stop_branch("b01", BranchStop(StopCause.SESSION_END, "time_exhausted", NOW))

    assert bench.toolbox.cancelled == ["b01"]
    assert set(bench.toolbox.withdrawn) == set(tests)
    assert "b01" not in bench.toolbox.policies[-1].branch_k


async def test_the_quota_gives_each_listed_branch_the_deadline_it_was_started_with_and_none_once_it_drops_out(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(2, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    assert dict(bench.toolbox.policies[-1].branch_deadline) == {"b01": OPEN_BY, "b02": OPEN_BY}

    await bench.control.stop_branch("b02", BranchStop(StopCause.JUDGE, "flat", NOW))

    assert dict(bench.toolbox.policies[-1].branch_deadline) == {"b01": OPEN_BY}


async def test_k_orders_skip_stopped_branches_and_clamp(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()
    await bench.control.open_branches(2, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    await _runs_started()
    await bench.control.stop_branch("b02", BranchStop(StopCause.JUDGE, "flat", NOW))

    await bench.control.apply_k({"b01": 1})

    await bench.control.apply_k({"b01": 9, "b02": 1, INTEGRATION_BRANCH: 2})

    assert bench.sessions.running == {"b01"} and bench.sessions.k == {"b01": 2, "b02": 2}
    assert bench.toolbox.policies[-1].k_for(INTEGRATION_BRANCH) == 2


async def test_a_specialist_that_does_not_start_is_withdrawn_without_a_stop_and_the_others_still_open(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path, runtime=BrokenRuntime).rooted()

    opened = await bench.control.open_branches(2, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    await bench.control.apply_k({"b02": 2})
    await _runs_started()

    assert [entry.branch for entry in opened] == ["b01", "b02"]
    assert bench.sessions.stopped == [] and bench.sessions.running == {"b02"}
    stop = bench.roster.entry("b01").stop
    assert stop is not None and (stop.cause, stop.reason) == (
        StopCause.START_FAILED,
        "RuntimeError: no GPU left for b01",
    )
    assert bench.roster.entry("b02").stop is None and bench.roster.entry("b02").k == 2
    stops = {branch.branch: branch.stop_reason for branch in (await bench.blackboard.snapshot()).lineage.branches}
    assert stops["b01"] == "start_failed: RuntimeError: no GPU left for b01" and stops["b02"] is None
    logged = [json.loads(line) for line in (tmp_path / "MB-decisions.jsonl").read_text().splitlines()]
    assert [row["detail"]["failure"] for row in logged if row["kind"] == "set_k"] == [
        "RuntimeError: b02 did not take K 2"
    ]


async def test_a_start_that_does_not_finish_in_time_is_withdrawn_and_the_others_still_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branches, "SPECIALIST_START_SECONDS", 0.2)
    bench = await Bench(tmp_path, runtime=HangingStartRuntime).rooted()

    await bench.control.open_branches(2, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    await _runs_started()

    stop = bench.roster.entry("b01").stop
    assert stop is not None and stop.cause is StopCause.START_FAILED
    assert bench.toolbox.tool_cancels == ["b01"]
    assert bench.sessions.running == {"b02"} and bench.roster.entry("b02").stop is None


async def test_a_toolbox_failing_while_a_branch_opens_fails_that_branch_alone(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()
    toolbox = DownToolbox(
        LocalBlackboard(tmp_path / "nb", Writer(Role.TOOLBOX, "toolbox"), clock=CLOCK.now), repo=bench.repo
    )
    toolbox.down = True
    bench.control = bench.controlling(toolbox, tmp_path)

    opened = await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))

    assert [entry.branch for entry in opened] == ["b01"]
    stop = bench.roster.entry("b01").stop
    assert stop is not None and (stop.cause, stop.reason) == (
        StopCause.START_FAILED,
        "ConnectionError: toolbox service down",
    )
    await _runs_started()
    assert bench.sessions.started == {}


async def test_a_specialist_that_came_up_before_its_start_timed_out_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branches, "SPECIALIST_START_SECONDS", 0.2)
    bench = await Bench(tmp_path, runtime=StartedThenHangingRuntime).rooted()

    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))

    stop = bench.roster.entry("b01").stop
    assert stop is not None and stop.cause is StopCause.START_FAILED
    assert bench.sessions.stopped == ["b01"] and bench.sessions.running == set()
    assert await bench.control.stop_unconfirmed_specialists() == ()


async def test_a_start_still_running_at_the_callers_deadline_is_withdrawn(tmp_path: Path) -> None:
    bench = await Bench(tmp_path, runtime=HangingStartRuntime).rooted()

    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, NOW + 0.2))

    stop = bench.roster.entry("b01").stop
    assert stop is not None and stop.cause is StopCause.START_FAILED and stop.reason.startswith("TimeoutError")
    assert bench.toolbox.tool_cancels == ["b01"]


async def test_a_new_k_the_specialist_never_takes_is_a_failed_step_after_its_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branches, "SPECIALIST_CALL_SECONDS", 0.2)
    bench = await Bench(tmp_path, runtime=HangingSetKRuntime).rooted()
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))

    await bench.control.apply_k({"b01": 2})

    logged = [json.loads(line) for line in (tmp_path / "MB-decisions.jsonl").read_text().splitlines()]
    assert [row["detail"]["failure"] for row in logged if row["kind"] == "set_k"] == [
        "TimeoutError: no result within 0.2 clock seconds"
    ]
    assert bench.roster.entry("b01").stop is None


async def test_a_specialist_stop_that_fails_is_asked_again_until_the_runtime_confirms_it(tmp_path: Path) -> None:
    bench = await Bench(tmp_path, refusing=frozenset({"b01"})).rooted()
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    await bench.control.stop_branch("b01", BranchStop(StopCause.JUDGE, "flat", NOW))

    assert await bench.control.stop_unconfirmed_specialists() == ("b01",)
    bench.runtime.refusing = frozenset()
    assert await bench.control.stop_unconfirmed_specialists() == ()
    assert bench.sessions.stopped == ["b01"] and bench.sessions.running == set()


async def test_the_stop_of_a_branch_on_another_node_ends_what_it_has_there_through_the_sessions_places(
    tmp_path: Path,
) -> None:
    places = GivenPlaces(NODE_B, HOME)
    bench = await Bench(tmp_path, places=places).rooted()
    await bench.control.open_agent_branches((AGENT, AGENT), bench.root, OPEN_BY)
    await bench.control.open_branches(1, BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY))
    assert [bench.roster.entry(branch).node for branch in ("b01", "b02", "b03")] == [NODE_B, HOME, HOME]

    for branch in ("b01", "b02", "b03"):
        assert await bench.control.stop_branch(branch, BranchStop(StopCause.JUDGE, "flat", NOW)) == ()

    assert places.ended == [("b01", NODE_B)], "a branch at home has nothing on another node"
    assert await bench.control.end_unconfirmed_on_nodes() == ()
    assert places.ended == [("b01", NODE_B)], "an end the node confirmed is not asked again"


async def test_an_end_the_node_did_not_confirm_is_a_failed_step_of_the_stop_and_is_asked_again_as_the_session_stops(
    tmp_path: Path,
) -> None:
    places = GivenPlaces(NODE_B)
    places.unreached = {NODE_B}
    bench = await Bench(tmp_path, places=places).rooted()
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)

    failures = await bench.control.stop_branch("b01", BranchStop(StopCause.JUDGE, "flat", NOW))

    assert [str(failure) for failure in failures] == [f"{NODE_B} was not reached"]
    stop = bench.roster.entry("b01").stop
    assert stop is not None and stop.cause is StopCause.JUDGE, "the branch is stopped all the same"
    assert bench.sessions.stopped == ["b01"], "its specialist was stopped first"
    [logged] = [row for row in _decisions(tmp_path) if row["kind"] == "stop"]
    assert logged["detail"]["failures"] == [f"RuntimeError: {NODE_B} was not reached"]

    assert await bench.control.end_unconfirmed_on_nodes() == (("b01", NODE_B),)
    places.unreached = set()
    assert await bench.control.end_unconfirmed_on_nodes() == ()
    assert places.ended == [("b01", NODE_B)] * 3, "at the stop, and once at each ask after it"
    assert await bench.control.stop_unconfirmed_specialists() == (), "the specialist's stop was confirmed long since"


async def test_a_later_run_asks_a_node_for_the_end_an_earlier_one_did_not_get_and_for_no_other(tmp_path: Path) -> None:
    """The branch is stopped on the roster before its node is asked, so a killed run leaves it looking ended."""
    places = GivenPlaces(NODE_B)
    bench = await Bench(tmp_path, places=places).rooted()
    await bench.control.open_agent_branches((AGENT, AGENT), bench.root, OPEN_BY)
    await bench.control.stop_branch("b01", BranchStop(StopCause.JUDGE, "flat", NOW))
    places.unreached = {NODE_B}
    await bench.control.stop_branch("b02", BranchStop(StopCause.JUDGE, "flat", NOW))

    roster = Roster(RosterCaps(3, 2, 8), tmp_path / "MB-roster.json", CLOCK)

    assert roster.entry("b02").stop is not None and roster.left_on_nodes() == (("b02", NODE_B),)
    bench.roster = roster
    later = bench.controlling(bench.toolbox, tmp_path)
    assert await later.end_unconfirmed_on_nodes() == (("b02", NODE_B),)
    places.unreached = set()
    assert await later.end_unconfirmed_on_nodes() == ()
    assert Roster(RosterCaps(3, 2, 8), tmp_path / "MB-roster.json", CLOCK).left_on_nodes() == ()


class _HangingPlaces(GivenPlaces):
    """Places whose end on a node does not answer while it ``hangs``; a failure double, not a placeholder."""

    hangs = True

    async def end_on_node(self, branch: str, node: str) -> None:
        self.ended.append((branch, node))
        if self.hangs:
            await asyncio.Event().wait()


async def test_the_end_on_a_node_is_asked_as_the_session_stops_when_the_stop_of_its_branch_was_cancelled(
    tmp_path: Path,
) -> None:
    """The session's deadline cancels EXPLORE in the middle of a branch's stop, and no later stop takes it up."""
    places = _HangingPlaces(NODE_B)
    bench = await Bench(tmp_path, places=places).rooted()
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)

    stopping = asyncio.create_task(bench.control.stop_branch("b01", BranchStop(StopCause.JUDGE, "flat", NOW)))
    while not places.ended:
        await asyncio.sleep(0.01)
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    places.hangs = False

    assert await bench.control.end_unconfirmed_on_nodes() == ()
    assert places.ended == [("b01", NODE_B)] * 2


async def test_an_end_on_a_node_that_never_answers_overruns_a_specialists_call_and_the_stop_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(branches, "SPECIALIST_CALL_SECONDS", 0.2)
    bench = await Bench(tmp_path, places=_HangingPlaces(NODE_B)).rooted()
    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)

    failures = await bench.control.stop_branch("b01", BranchStop(StopCause.SESSION_END, "signal", NOW))

    assert [type(failure) for failure in failures] == [asyncio.TimeoutError]
    assert bench.roster.entry("b01").stop is not None
    [logged] = [row for row in _decisions(tmp_path) if row["kind"] == "stop"]
    assert logged["detail"]["failures"] == ["TimeoutError: no result within 0.2 clock seconds"]
    assert await bench.control.end_unconfirmed_on_nodes() == (("b01", NODE_B),)


async def test_a_branch_placed_on_another_node_whose_start_failed_is_ended_there_too(tmp_path: Path) -> None:
    places = GivenPlaces(NODE_B)
    bench = await Bench(tmp_path, runtime=BrokenRuntime, places=places).rooted()

    [entry] = await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)

    assert entry.node == NODE_B and bench.roster.entry("b01").stop is not None
    assert places.ended == [("b01", NODE_B)], "nothing started there, and the node is asked all the same"
