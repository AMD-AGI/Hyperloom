# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Doubles for the peers of an explore loop, for tests of the loop's own steps on virtual time: each notes what the
loop asks of it and does no work a virtual clock cannot see. Test doubles, not placeholders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from hyperloom.scheduling.branch_jobs import BranchJobs
from hyperloom.scheduling.branches import BatchStart, BranchFocus
from hyperloom.scheduling.decisions import DecisionLog
from hyperloom.scheduling.explore import Explorer, ExploreWindow
from hyperloom.scheduling.forks import ForkDesk
from hyperloom.scheduling.judge import JudgeDecision
from hyperloom.scheduling.roster import BranchEntry, BranchOrigin, Roster
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import VirtualClock
from hyperloom.scheduling.tests.test_branches import NOW
from hyperloom.session.settings import RosterCaps

HEAD = "the integration head"


class QuietEvents:
    """The session's events: no card is short, nothing happened, and no profile runs."""

    async def record_card_shortage(self) -> bool:
        return False

    async def detect(self) -> bool:
        return False

    def note_merges(self, _reports: object) -> None:
        return None

    async def stop_profiling(self) -> None:
        return None


class NotedDesk(ForkDesk):
    """The fork desk, noting in ``noted`` each time the loop fills the free slots."""

    noted: list[str]

    def fill_free_slots(self) -> None:
        self.noted.append("fill")
        super().fill_free_slots()


class NotedControl:
    """The branch control: it notes in ``noted`` what the loop asks of it, opens a mapping branch as an entry on the
    roster, holding its shares' slots, and starts nothing. A time is noted as seconds from the tests' ``NOW``."""

    def __init__(self, roster: Roster, noted: list[str]) -> None:
        self._roster = roster
        self._noted = noted

    def record_in(self, jobs: BranchJobs) -> None:
        jobs.settle(self._roster.entries())

    async def push_quota(self) -> None:
        self._noted.append("quota")

    async def stop_overrun_repairs(self) -> tuple[str, ...]:
        return ()

    async def integration_head(self) -> str:
        return HEAD

    def bring_deadlines_forward(self, end: float) -> None:
        self._noted.append(f"deadlines forward to +{end - NOW:g}")

    async def open_user_branches(self, *_asked: object) -> tuple[BranchEntry, ...]:
        return ()

    async def open_agent_branches(self, *_asked: object) -> tuple[BranchEntry, ...]:
        return ()

    async def open_branches(
        self, count: int, start: BatchStart, _focus: tuple[BranchFocus, ...] = ()
    ) -> tuple[BranchEntry, ...]:
        self._noted.append(f"batch of {count} to start by +{start.deadline - NOW:g}")
        return ()

    async def open_map_branch(
        self, map_for: tuple[str, ...], start_commit: str, _deadline: float
    ) -> tuple[BranchEntry, ...]:
        self._noted.append(f"map round for {len(map_for)} from {start_commit}")
        branch = self._roster.next_branch_id()
        entry = self._roster.open(branch, origin=BranchOrigin.AGENT, start_commit=start_commit, k=1)
        self._roster.hold(branch, len(map_for) - 1)
        return (entry,)


class NotedSpecialists:
    """The specialist lifecycle: it notes each branch the loop asks the state of, and knows none."""

    def __init__(self, noted: list[str]) -> None:
        self._noted = noted

    async def status(self, branch: str) -> None:
        self._noted.append(f"state of {branch}")


class NotedIntegrator:
    """The integrator: it has nothing to merge, and notes a wait for a merge's confirm and its abandoning."""

    def __init__(self, noted: list[str]) -> None:
        self._noted = noted

    async def integrate_next(self, *_asked: object) -> tuple[()]:
        return ()

    async def finish_round(self) -> None:
        self._noted.append("confirm waited for")

    async def abandon(self) -> None:
        self._noted.append("integrator abandoned")


class NotedStopper:
    """The session's stops: it notes the reason exploration ended for."""

    def __init__(self, noted: list[str]) -> None:
        self._noted = noted

    async def end_exploration(self, reason: SessionStopReason) -> None:
        self._noted.append(f"exploration ended: {reason.value}")


class EmptyBlackboard:
    """A blackboard that holds no progress, no baseline and no commit."""

    async def snapshot(self) -> SimpleNamespace:
        return SimpleNamespace(progress=(), baseline=None, committed=())


class UnjudgedExplorer(Explorer):
    """An explorer whose judge is shown nothing and keeps the status quo."""

    async def _ask(self, window: ExploreWindow, *, opening: bool) -> JudgeDecision | None:
        return None


@dataclass
class DoubledLoop:
    """An explore loop over doubles: its ``explorer``, the ``roster`` it steers, what its peers ``noted`` in the order
    the loop asked, and the virtual ``time`` it runs on."""

    explorer: Explorer
    roster: Roster
    noted: list[str]
    time: VirtualClock


def doubled_loop(tmp_path: Path) -> DoubledLoop:
    """An explore loop on virtual time from ``NOW``, over a roster of three slots with the integration branch and one
    specialist's branch, ``b01``, kept in the folder ``tmp_path``, which is made. Every peer is a double of this
    module, so nothing the loop asks takes time the virtual clock cannot see."""

    tmp_path.mkdir(parents=True, exist_ok=True)
    time = VirtualClock(NOW)
    noted: list[str] = []
    roster = Roster(RosterCaps(3, 2, 8), tmp_path / "MB-roster.json", time.clock)
    roster.add_integration("root", k=1)
    roster.open(roster.next_branch_id(), origin=BranchOrigin.FIRST_BATCH, start_commit="root", k=2)
    decisions = DecisionLog(tmp_path / "MB-decisions.jsonl", time.clock)
    desk = NotedDesk(roster, decisions, time.clock)
    desk.noted = noted
    context = SimpleNamespace(
        roster=roster, desk=desk, reserved=None, blackboard=EmptyBlackboard(), decisions=decisions, clock=time.clock
    )
    steering = SimpleNamespace(
        judge=None,
        interval_seconds=60.0,
        progress=SimpleNamespace(policy=SimpleNamespace(metric="output_throughput")),
        widening=None,
        similarity=None,
        events=QuietEvents(),
        specialists=NotedSpecialists(noted),
        toolbox=None,
        dev_leases=None,
        play=None,
        manifest=tmp_path / "manifest.json",
        workload=None,
    )
    explorer = UnjudgedExplorer(
        context,  # type: ignore[arg-type]
        NotedControl(roster, noted),  # type: ignore[arg-type]
        NotedIntegrator(noted),  # type: ignore[arg-type]
        steering,  # type: ignore[arg-type]
        NotedStopper(noted),  # type: ignore[arg-type]
    )
    return DoubledLoop(explorer, roster, noted, time)
