# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Opening, re-sizing and stopping branches: the roster, the repository, the specialists, the toolbox quota and the
blackboard in step.

Opening a branch records its ``OPEN`` lineage, cuts it in the experiment repository at its start commit, starts its
specialist there and gives it its K; a branch the scheduler opens in a batch is briefed on its focus as the judge wrote
it, and its ``OPEN`` names the profile op that focus names. A user branch opens the same way where EXPLORE starts, on
the direction the user wrote for it, which its started decision records. A repair the fork desk admitted is opened
the same way at the commit its blocked candidate was measured against, however far the branch that asked for it has
committed past that commit meanwhile:
the repair lands on its own branch, and the integrator carries a commit's own change onto the integration head. A
fork is cut by the rule gate at that same commit, which lands the fix on it first and records its
``SPLIT`` lineage, so it gets no ``OPEN``: it is opened at its head once the gate has landed it, and a fork the gate
does not land is stopped as not started. A repair's specialist starts on the request it was admitted for,
and a repair branch is stopped :data:`REPAIR_BRANCH_SECONDS` after its entry into the roster. Stopping a branch
withdraws its specialist, its tool jobs, the processes the scheduler registered for it, its claims no test carries yet
(a claim a test carries ends with that test), and the forks and repairs of it that are queued, or admitted but not
started yet, as the fork desk admits nothing for a stopped branch.
Its queued and running tests run to their end under the K it had, and their results are recorded and judged, unless the
session's end stopped it, which withdraws them too; the end of EXPLORE withdraws every test a stopped branch still has
and ends its judging. Every
fork and repair voided that way, stopped before it started, or whose start failed is handed to the rule gate, which
records its candidate as only recorded unless it already landed the fork; the blackboard gets the ``STOP`` lineage of a
branch that started, the integration branch included, which only the end of the session stops. A specialist counts
as possibly running from the moment its start is asked for until the runtime confirms its stop; only a start the
runtime itself failed leaves nothing to stop. What a branch placed on another node has there is ended through the
session's places as well (:meth:`~hyperloom.scheduling.placement.Places.end_on_node`), beside the kill of what this
host's registry holds for it: an end the node did not confirm is a failed step of the stop, and the session stop
asks for it once more. A call to a specialist gets
:data:`SPECIALIST_CALL_SECONDS`; a stop or a new K that overruns them, or fails, is recorded as a failed step, the rest
of the stop still runs, and the session stop asks once more for every stop that was not confirmed. The commits a
specialist already made stay in the blackboard, so the integrator may still merge them. The roster entry is stopped
first, so an admitted branch whose parent is being stopped is never started. The toolbox gets a branch's K
before its specialist starts, so the first tests it submits already queue by it, together with the time its
exploration ends, past which the toolbox refuses a test whose native builds would not leave it time to run. A peer
failure on one branch never ends the session: a branch that does not open, its specialist's start included, within
:data:`SPECIALIST_START_SECONDS` or by the deadline its caller gives, whichever comes first, is withdrawn like a
stopped one.

A branch runs on a node (:mod:`~hyperloom.scheduling.placement`): the session's own, unless the session was given
more and the branch is an agent's, whose agent serves on cards of its own. The node is found before the branch is
issued, and goes to its roster entry and to its task. An agent's branch that no node has room for is not started to
wait inside its start: it enters the roster admitted, holds its slot on the fork desk, and is started by the explore
loop once a node has room, its time to start counted from there. A mapping branch is asked no place and runs on the
session's own node: its pass leases cards there whatever a place would say, and holds none for the branch's life.
Each of its shares is placed as it opens.

In a session that runs as a flow, the flow's record is told of the branches
(:mod:`~hyperloom.scheduling.branch_jobs`): a branch whose start is asked is a job opened, a new K is a word to it,
and its stop is its end. The record decides nothing, and a branch that never started is no job.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from hyperloom.contracts.fork import RepairRequest
from hyperloom.contracts.lifecycle import BranchTask, SpecialistLifecycle
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import LineageEvent
from hyperloom.contracts.blackboard.vocab import BranchDriver, LineageKind
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.scheduling.branch_jobs import BranchJobs
from hyperloom.scheduling.context import SchedulerContext
from hyperloom.scheduling.decisions import Decision, DecisionKind
from hyperloom.scheduling.forks import DECISION_KINDS, AdmittedBranch, NamedAgent
from hyperloom.scheduling.placement import HOME
from hyperloom.scheduling.settle import failure_text, settled
from hyperloom.scheduling.roster import (
    BranchEntry,
    BranchOrigin,
    BranchStatus,
    BranchStop,
    StopCause,
)

if TYPE_CHECKING:
    from hyperloom.blackboard.rsi.briefing import SessionBriefs
    from hyperloom.scheduling.agent_map import SharedMap
    from hyperloom.toolbox.toolbox import RealToolbox

logger = logging.getLogger(__name__)

#: Clock seconds a specialist gets to stop or to take a new K before the call counts as failed.
SPECIALIST_CALL_SECONDS = 60.0
#: Clock seconds a branch gets to open, its specialist's start included, before the branch counts as not started.
SPECIALIST_START_SECONDS = 300.0
#: Clock seconds a repair branch may hold its slot, from its entry into the roster, before it is stopped: two hours.
#: A repair that waited in the fork desk's queue counts from leaving it.
REPAIR_BRANCH_SECONDS = 2 * 3600.0
REPAIR_TIME_LIMIT_REASON = f"a repair branch runs at most {REPAIR_BRANCH_SECONDS / 3600:g} hours"
#: Clock seconds from its entry into the roster for which the judge may neither stop a repair branch nor lower its K:
#: a kernel numerics fix takes longer to show than the first few tests a new branch is scored on.
REPAIR_PROTECTED_SECONDS = 90 * 60.0


@dataclass(frozen=True)
class BatchStart:
    """Where a batch of specialist branches opens: their origin, the commit they start from, and the clock time each
    must have started by."""

    origin: BranchOrigin
    start_commit: str
    deadline: float


@dataclass(frozen=True)
class BranchFocus:
    """A branch's focus: the ``text`` it is briefed on and its started decision logs, and the profile ``op`` that text
    names, which its ``OPEN`` records; ``op`` is ``text`` when it names no profiled op."""

    text: str
    op: str


UNFOCUSED = BranchFocus("", "")


@dataclass(frozen=True)
class Launch:
    """What a branch's specialist starts on: the repair the branch was opened for, the focus the session's briefs keep
    for it unless ``None``, the direction the user wrote for a user branch, and the agent the user named for an agent's
    branch with the file of its share of the session's directions, if it has one; ``map_for`` makes an agent branch a
    mapping branch, which maps the directions those component agents split (:attr:`BranchTask.map_for`)."""

    repair: RepairRequest | None = None
    focus: BranchFocus | None = None
    direction: str = ""
    agent: str = ""
    plan: str = ""
    map_for: tuple[str, ...] = ()


def _job_of(entry: BranchEntry, start_commit: str, launch: Launch) -> dict[str, object]:
    """What the flow's record is told of a branch as its start is asked: where it comes from, who drives it, the
    commit it starts at and its K; and, when it has them, the branch that asked for it, its agent and the node
    it runs on."""

    what: dict[str, object] = {
        "origin": entry.origin.value,
        "driver": entry.origin.driver.value,
        "start_commit": start_commit,
        "k": entry.k,
    }
    more = {"from_branch": entry.from_branch, "agent": launch.agent, "node": entry.node}
    return {**what, **{key: value for key, value in more.items() if value}}


def _admitted_launch(admitted: AdmittedBranch) -> Launch:
    """What an admitted branch starts on: a share's agent and plan, the agent the user named for a branch that waited
    for a node, else the repair a repair was admitted for (none, for a fork)."""

    if admitted.share is not None:
        return Launch(agent=admitted.share.agent, plan=admitted.share.plan)
    if admitted.named is not None:
        return Launch(focus=UNFOCUSED, agent=admitted.named.agent, plan=admitted.named.plan)
    return Launch(repair=admitted.repair)


class BranchControl:
    """Every change to a branch goes through here; ``briefs`` keep the focus of each branch it opens in a batch, and
    the context's places say where an agent's branch can run (:mod:`~hyperloom.scheduling.placement`)."""

    def __init__(
        self,
        context: SchedulerContext,
        lifecycle: SpecialistLifecycle,
        toolbox: RealToolbox,
        repo: ExperimentRepo,
        briefs: SessionBriefs,
    ) -> None:
        self._places = context.places
        self._roster = context.roster
        self._blackboard = context.blackboard
        self._lifecycle = lifecycle
        self._toolbox = toolbox
        self._repo = repo
        self._briefs = briefs
        self._processes = context.processes
        self._decisions = context.decisions
        self._clock = context.clock
        self._desk = context.desk
        self._reserved = context.reserved
        self._specialists: set[str] = set()
        self._finishing: set[str] = set()
        self._deadlines: dict[str, float] = {}
        self._map: SharedMap | None = None
        self._jobs = BranchJobs()
        self._unended: dict[str, str] = {}

    def record_in(self, jobs: BranchJobs) -> None:
        """Tell ``jobs``, the flow's record of the job EXPLORE runs as, of the branches from now on. The jobs an
        earlier run of the session left open in it are ended first, each as the roster stopped its branch."""

        self._jobs = jobs
        jobs.settle(self._roster.entries())

    async def record_map(self, shared: SharedMap) -> None:
        """Keep ``shared`` on the blackboard as the session's map, whose shares the agent branches open on; each share
        names its directions' holder once a branch opens on it."""

        self._map = shared
        await self._blackboard.write_agent_map(shared.directions)

    async def integration_head(self) -> str:
        return await self._repo.head(INTEGRATION_BRANCH)

    async def open_branches(
        self, count: int, start: BatchStart, focus: tuple[BranchFocus, ...] = ()
    ) -> tuple[BranchEntry, ...]:
        """Open up to ``count`` specialist branches as ``start`` says, record ``OPEN``, start them; the
        branches opened before the roster first refuses one. The n-th branch is briefed on ``focus[n]``, on none past
        its end or where its text is ``""``.

        Forks and repairs are admitted while a branch starts, so the roster is asked again before each branch, right
        before its branch id is issued: a refused branch takes no id."""

        opened = []
        for index in range(count):
            entry = self._issue(start)
            if entry is None:
                break
            aim = focus[index] if index < len(focus) else UNFOCUSED
            opened.append(await self._open(entry, start.start_commit, start.deadline, Launch(focus=aim)))
        return tuple(opened)

    async def open_user_branches(
        self, directions: tuple[str, ...], start_commit: str, deadline: float
    ) -> tuple[BranchEntry, ...]:
        """Open one :attr:`BranchOrigin.USER` branch at ``start_commit`` for each of the user's ``directions`` as
        :meth:`open_branches` opens a batch, unfocused; the roster entries issued before the
        roster first refuses one, a branch whose specialist did not start among them, already stopped."""

        launches = tuple(Launch(focus=UNFOCUSED, direction=direction) for direction in directions)
        return await self._open_named(BranchOrigin.USER, launches, start_commit, deadline)

    async def open_agent_branches(
        self, agents: tuple[str, ...], start_commit: str, deadline: float, plans: tuple[str, ...] = ()
    ) -> tuple[BranchEntry, ...]:
        """Open one :attr:`BranchOrigin.AGENT` branch at ``start_commit`` for each agent source the user named, as
        :meth:`open_user_branches` opens the user's directions; no judge changes its K. ``plans``
        gives each agent, in order, its share of the session's directions (``""``, or none given, for no share)."""

        shares = plans + ("",) * (len(agents) - len(plans))
        launches = tuple(Launch(focus=UNFOCUSED, agent=agent, plan=plan) for agent, plan in zip(agents, shares))
        return await self._open_named(BranchOrigin.AGENT, launches, start_commit, deadline)

    async def open_map_branch(
        self, map_for: tuple[str, ...], start_commit: str, deadline: float
    ) -> tuple[BranchEntry, ...]:
        """Open one :attr:`BranchOrigin.AGENT` branch at ``start_commit`` that maps the directions the component agents
        ``map_for`` split, with the first one's dossier pass; each share then opens as a branch the fork desk admits, into
        the slots the mapping branch holds for them meanwhile. It runs on the session's own node (:meth:`_open_named`)."""

        launch = Launch(focus=UNFOCUSED, agent=map_for[0], map_for=map_for)
        opened = await self._open_named(BranchOrigin.AGENT, (launch,), start_commit, deadline)
        for entry in opened:
            if entry.stop is None:
                self._roster.hold(entry.branch, len(map_for) - 1)
        return opened

    async def _open_named(
        self, origin: BranchOrigin, launches: tuple[Launch, ...], start_commit: str, deadline: float
    ) -> tuple[BranchEntry, ...]:
        """Open one branch of ``origin`` for each of ``launches``, each on the node found for it before it is issued;
        the roster entries issued before the roster first refuses one. An agent's branch that no node has room for is
        among them admitted: it waits on the fork desk, holding its slot, and no start clock runs for it until the
        explore loop finds it a place (:meth:`start_admitted`). A mapping branch is asked no place: its pass leases
        cards of the session's own node, so it is issued there at once. The roster is asked before the place: an
        answer may be held against its node for a while, and a branch the roster refuses needs none."""

        start = BatchStart(origin, start_commit, deadline)
        opened = []
        for launch in launches:
            if self._roster.open_refusal(origin):
                break
            node = HOME if launch.map_for else await self.place(origin)
            if node is None:
                waiting = self._desk.wait_for_node(start_commit, NamedAgent(launch.agent, launch.plan))
                if waiting is None:
                    break
                opened.append(self._roster.entry(waiting.branch))
                continue
            entry = self._issue(start, node)
            if entry is None:
                break
            opened.append(await self._open(entry, start_commit, deadline, launch))
        return tuple(opened)

    async def place(self, origin: BranchOrigin) -> str | None:
        """The node a branch of ``origin`` can start on now, asked before the branch is issued or started: the
        session's own for a branch whose specialist holds no card, which is never placed elsewhere, and for an agent's
        branch what the session's places answer, ``None`` when no node has room for it. Nothing is held by asking."""

        if origin.driver is not BranchDriver.AUTONOMOUS:
            return HOME
        return await self._places.node_for_agent()

    def _issue(self, start: BatchStart, node: str = HOME) -> BranchEntry | None:
        """A new branch on the roster as ``start`` says, to run on ``node``, or ``None`` when the roster refuses one; a
        refused branch takes no id. Every branch opens at the highest K the caps allow, and the judge lowers a
        specialist's from there. An agent tests one keep at a time whatever its K; its K gives that test the queue
        turns a specialist's get. The roster is asked as the branch's origin: an agent's branch may take a slot kept
        for the next map round, no other may."""

        if self._roster.open_refusal(start.origin):
            return None
        branch = self._roster.next_branch_id()
        k = self._roster.caps.max_k_per_branch
        entry = self._roster.open(branch, origin=start.origin, start_commit=start.start_commit, k=k)
        return self._roster.placed(branch, node) if node else entry

    async def start_admitted(self, admitted: AdmittedBranch, deadline: float, node: str = HOME) -> None:
        """Open a repair, a share, a fork the rule gate has landed, or the branch of a named agent that waited for a
        node, that the fork desk admitted, and start its specialist, or its agent on ``node``, by ``deadline`` (clock
        seconds); a branch stopped meanwhile stays stopped. Its time to start counts from here, not from when it was
        admitted."""

        entry = self._roster.entry(admitted.branch)
        if entry.stop is not None:
            return
        start_commit = await settled(self._admitted_start(entry, admitted.parent_commit))
        if isinstance(start_commit, BaseException):
            await self._fail_start(entry, failure_text(start_commit))
            return
        started = self._roster.started(entry.branch, start_commit, node)
        await self._open(started, start_commit, deadline, _admitted_launch(admitted))

    async def void_admitted(self, branch: str, reason: str) -> None:
        """Void a fork the rule gate did not land, for ``reason``: it is stopped as not started, freeing its slot, and
        handed back to the gate like every admitted branch that stops."""

        await self._fail_start(self._roster.entry(branch), reason)

    async def _admitted_start(self, entry: BranchEntry, parent_commit: str) -> str:
        """The commit an admitted branch starts at: a repair's or share's parent commit, a landed fork's head."""

        return parent_commit if entry.origin.cut_by_scheduler else await self._repo.head(entry.branch)

    async def _open(self, entry: BranchEntry, start_commit: str, deadline: float, launch: Launch) -> BranchEntry:
        """Record ``OPEN`` and cut a branch the scheduler cuts, give the toolbox its K and start its specialist on
        ``launch``; a branch any of that fails for, or that is not done within :data:`SPECIALIST_START_SECONDS` or by
        ``deadline``, is stopped with the failure as the reason. The started decision records the launch's focus, when
        it has one, and a user branch's direction."""

        self._jobs.opened(entry.branch, _job_of(entry, start_commit, launch))
        seconds = min(SPECIALIST_START_SECONDS, deadline - self._clock.now())
        started = await settled(self._clock.wait_for(self._launch(entry, start_commit, deadline, launch), seconds))
        if isinstance(started, BaseException):
            logger.error("the specialist of %s did not start", entry.branch, exc_info=started)
            await self._fail_start(entry, failure_text(started))
            return entry
        detail: dict[str, object] = {"start_commit": start_commit, "k": entry.k, "from_branch": entry.from_branch}
        if launch.focus is not None:
            detail["focus"] = launch.focus.text
        if launch.direction:
            detail["direction"] = launch.direction
        if launch.map_for:
            detail["map_for"] = list(launch.map_for)
        if entry.node:
            detail["node"] = entry.node
        kind = DECISION_KINDS.get(entry.origin, DecisionKind.OPEN)
        self._decisions.record(Decision(kind, f"{entry.origin.value} branch started", entry.branch, detail))
        return entry

    async def _fail_start(self, entry: BranchEntry, reason: str) -> None:
        stop = BranchStop(StopCause.START_FAILED, reason, self._clock.now())
        for failure in await self.stop_branch(entry.branch, stop):
            logger.error("%s did not stop cleanly after its failed start", entry.branch, exc_info=failure)

    async def apply_k(self, orders: Mapping[str, int]) -> None:
        """Give each live branch its new K, clamped by the roster; stopped branches are left alone.

        A specialist that does not take its new K keeps running; its ``SET_K`` decision names the failure.
        """

        for branch, k in orders.items():
            if self._roster.entry(branch).stop is not None:
                continue
            entry = self._roster.set_k(branch, k)
            self._jobs.told(branch, {"k": entry.k})
            failure = await self._send_k(entry) if branch in self._specialists else ""
            detail = {"asked": k, "failure": failure}
            self._decisions.record(Decision(DecisionKind.SET_K, f"K {entry.k}", branch, detail))
        await self.push_quota()

    async def stop_overrun_repairs(self) -> tuple[str, ...]:
        """Stop every repair branch that entered the roster :data:`REPAIR_BRANCH_SECONDS` ago or earlier and return
        them; a step that fails is logged, as CLOSE kills what the stop left."""

        now = self._clock.now()
        stopped = []
        for entry in self._roster.entries():
            if entry.origin is not BranchOrigin.REPAIR or entry.stop is not None:
                continue
            if now - entry.opened_at < REPAIR_BRANCH_SECONDS:
                continue
            stop = BranchStop(StopCause.REPAIR_TIME_LIMIT, REPAIR_TIME_LIMIT_REASON, now)
            for failure in await self.stop_branch(entry.branch, stop):
                logger.error("the time-limit stop of %s did not finish cleanly", entry.branch, exc_info=failure)
            stopped.append(entry.branch)
        return tuple(stopped)

    async def stop_branch(self, branch: str, stop: BranchStop) -> tuple[BaseException, ...]:
        """Withdraw what of ``branch`` its stop ends and return the steps that failed; stopping it again does nothing.

        Every step runs even when an earlier one fails, so the tool jobs, processes and claims no test carries of the
        branch, and its tests when the stop does not let them finish, are always withdrawn and, once the branch is in the lineage, its
        ``STOP`` recorded; the ``STOP`` decision names each failure, and the caller decides what one means to it.
        """

        entry = self._roster.entry(branch)
        if entry.stop is not None:
            return ()
        self._roster.stop(branch, stop)
        self._jobs.ended(branch, {"cause": stop.cause.value, "reason": stop.reason})
        forks = await self._stop_admitted_forks(branch, stop)
        orphaned = f"parent {branch} stopped: {stop.reason}"
        steps = await self._settle_voided(self._desk.void_from(branch, orphaned), orphaned)
        if entry.origin.reserved_by_gate and (
            entry.status is BranchStatus.ADMITTED or stop.cause is StopCause.START_FAILED
        ):
            steps += await self._settle_voided((branch,), stop.reason)
        steps.append(await settled(self.push_quota()))
        if branch in self._specialists:
            steps.append(await self._stop_specialist(branch, finish_tests=stop.cause.lets_tests_finish))
        withdrawn = await settled(self._withdraw(branch, stop))
        steps.append(await settled(self._processes.kill_branch(branch)))
        if entry.node:
            steps.append(await self._end_on_node(branch, entry.node))
        released = await settled(self._blackboard.release_branch(branch))
        if entry.start_commit:
            event = LineageEvent(LineageKind.STOP, branch, reason=stop.summary)
            steps.append(await settled(self._blackboard.record_lineage(event)))
        raised = [outcome for outcome in (*steps, withdrawn, released) if isinstance(outcome, BaseException)]
        detail = {
            "withdrawn": 0 if isinstance(withdrawn, BaseException) else withdrawn,
            "released_claims": 0 if isinstance(released, BaseException) else len(released),
            "failures": [failure_text(error) for error in raised],
        }
        self._decisions.record(Decision(DecisionKind.STOP, stop.summary, branch, detail))
        return (*raised, *forks)

    async def _withdraw(self, branch: str, stop: BranchStop) -> int:
        """Cancel the tool jobs of ``branch``, and withdraw its tests unless ``stop`` lets them finish; how many."""

        if stop.cause.lets_tests_finish:
            return self._toolbox.cancel_tool_jobs(branch)
        return await self._toolbox.cancel_branch(branch, stop.summary)

    async def withdraw_finishing_tests(self, reason: str) -> None:
        """Withdraw every test a stopped branch was left to finish, as EXPLORE ends for ``reason``, so that none
        competes with FINAL's measurements, end the judging of those branches first, so that none asks for a retest,
        and take them out of the quota."""

        finishing = sorted(self._finishing)
        for branch, failure in zip(finishing, await asyncio.gather(*map(self._stop_specialist, finishing))):
            if failure is not None:
                logger.error("the judging of %s did not end with EXPLORE", branch, exc_info=failure)
        for entry in self._roster.entries():
            if entry.finishes_tests:
                await self._toolbox.cancel_branch(entry.branch, reason)
        await self.push_quota()

    async def void_queued(self, reason: str) -> list[BaseException]:
        """Void every fork and repair still queued, as the session stops for ``reason``, and have the gate record
        each; the records that failed."""

        settled_voids = await self._settle_voided(self._desk.void_all(reason), reason)
        return [outcome for outcome in settled_voids if isinstance(outcome, BaseException)]

    async def _settle_voided(self, branches: tuple[str, ...], reason: str) -> list[None | BaseException]:
        return [await settled(self._reserved.settle_voided(branch, reason)) for branch in branches]

    async def stop_unconfirmed_specialists(self) -> tuple[str, ...]:
        """Ask again, concurrently, for every specialist stop the runtime has not confirmed, and for the end of the
        judging a stop left on a branch's tests; returns the branches the runtime still did not confirm it for."""

        await asyncio.gather(*map(self._stop_specialist, sorted(self._specialists | self._finishing)))
        return tuple(sorted(self._specialists | self._finishing))

    async def end_unconfirmed_on_nodes(self) -> tuple[tuple[str, str], ...]:
        """Ask again, concurrently, for the end of what each branch has on another node whose end there was not
        confirmed; returns the branches it is still not confirmed for, each with its node."""

        unended = sorted(self._unended.items())
        await asyncio.gather(*(self._end_on_node(branch, node) for branch, node in unended))
        return tuple(sorted(self._unended.items()))

    def agent_unstarted(self, branch: str, why: str) -> None:
        """Tell the session's places that the agent of ``branch`` could not be started in its sandbox, for ``why``,
        when the branch was placed on another node than the session's: that node then takes no further branch
        (:meth:`~hyperloom.scheduling.placement.Places.could_not_start`). A branch at home tells them nothing: the
        session's own node is never left out."""

        node = self._roster.entry(branch).node
        if node:
            self._places.could_not_start(node, f"the agent of {branch} could not be started there: {why}")

    async def _end_on_node(self, branch: str, node: str) -> None | BaseException:
        """End what ``branch`` has on ``node``, another node than the session's, through the session's places,
        within :data:`SPECIALIST_CALL_SECONDS`: asked by the scheduler itself, whatever became of the stop of the
        branch's specialist. A branch whose end there was not confirmed is kept, to be asked again."""

        ending = self._places.end_on_node(branch, node)
        ended = await settled(self._clock.wait_for(ending, SPECIALIST_CALL_SECONDS))
        if isinstance(ended, BaseException):
            self._unended[branch] = node
        else:
            self._unended.pop(branch, None)
        return ended

    async def _stop_specialist(self, branch: str, *, finish_tests: bool = False) -> None | BaseException:
        stopping = self._lifecycle.stop(branch, finish_tests=finish_tests)
        stopped = await settled(self._clock.wait_for(stopping, SPECIALIST_CALL_SECONDS))
        if not isinstance(stopped, BaseException):
            self._specialists.discard(branch)
            if finish_tests:
                self._finishing.add(branch)
            else:
                self._finishing.discard(branch)
        return stopped

    async def _stop_admitted_forks(self, parent: str, stop: BranchStop) -> list[BaseException]:
        reason = f"parent {parent} stopped: {stop.reason}"
        failures: list[BaseException] = []
        for entry in self._roster.entries():
            orphaned = entry.from_branch == parent and entry.origin is not BranchOrigin.SHARE
            if orphaned and entry.status is BranchStatus.ADMITTED:
                failures.extend(await self.stop_branch(entry.branch, BranchStop(stop.cause, reason, stop.at)))
        return failures

    def bring_deadlines_forward(self, end: float) -> None:
        """EXPLORE now ends at ``end``: no branch's deadline lies past it. The toolbox gets them with the next quota."""

        self._deadlines = {branch: min(deadline, end) for branch, deadline in self._deadlines.items()}

    async def push_quota(self) -> None:
        await self._toolbox.set_policy(self._roster.quota_policy(await self._busy_branches(), self._deadlines))

    async def _busy_branches(self) -> frozenset[str]:
        """The branches the toolbox holds a test of: waiting for its builds, queued or running."""

        state = await self._toolbox.queue_state()
        return frozenset({*state.pending_build_by_branch, *state.queued_by_branch, *state.running_by_branch})

    async def _launch(self, entry: BranchEntry, start_commit: str, deadline: float, launch: Launch) -> None:
        """Start the specialist unbriefed, as the runtime briefs each launch itself; the text of a ``launch.focus`` is
        the one the session's briefs keep for the branch, and its op the one its ``OPEN`` names."""

        if launch.focus is not None:
            self._briefs.for_branch(entry.branch, launch.focus.text)
        if launch.plan and self._map is not None and launch.plan in self._map.shares.values():
            self._map = self._map.dealt(launch.plan, entry.branch)
            await self._blackboard.write_agent_map(self._map.directions)
        if entry.origin.cut_by_scheduler:
            reason = f"{entry.origin.value} branch" + (f" of {entry.from_branch}" if entry.from_branch else "")
            repairs = launch.repair.judgement.request_ids[0] if launch.repair is not None else ""
            opened = LineageEvent(
                LineageKind.OPEN,
                entry.branch,
                from_commit=start_commit,
                reason=reason,
                repairs=repairs,
                driver=entry.origin.driver,
                focus=launch.focus.op if launch.focus is not None else "",
            )
            await self._blackboard.record_lineage(opened)
            await self._repo.create_branch(entry.branch, start_commit)
        self._deadlines[entry.branch] = deadline
        await self.push_quota()
        self._specialists.add(entry.branch)
        task = BranchTask(
            repair=launch.repair,
            direction=launch.direction,
            agent=launch.agent,
            deadline=deadline,
            plan=launch.plan,
            map_for=launch.map_for,
            k=entry.k,
            node=entry.node,
        )
        started = await settled(self._lifecycle.start(entry.branch, start_commit, task))
        if isinstance(started, BaseException):
            self._specialists.discard(entry.branch)
            raise started

    async def _send_k(self, entry: BranchEntry) -> str:
        """Hand the specialist its K; the failure's text, or ``""``."""

        sent = await settled(
            self._clock.wait_for(self._lifecycle.set_k(entry.branch, entry.k), SPECIALIST_CALL_SECONDS)
        )
        if not isinstance(sent, BaseException):
            return ""
        logger.error("the specialist of %s did not take K %d", entry.branch, entry.k, exc_info=sent)
        return failure_text(sent)


__all__ = [
    "REPAIR_BRANCH_SECONDS",
    "REPAIR_TIME_LIMIT_REASON",
    "SPECIALIST_CALL_SECONDS",
    "SPECIALIST_START_SECONDS",
    "BatchStart",
    "BranchControl",
    "BranchFocus",
]
