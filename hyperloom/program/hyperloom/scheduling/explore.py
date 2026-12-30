# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""EXPLORE: open the opening batch, then let the judge steer the branches until the EXPLORE deadline or a soft stop.

The branches the user wrote a direction for, then those of the agents the user named, open first, from the start
commit the window names -- the root, or the Recipe KB champion PRELUDE replayed onto it -- and so does the opening
batch; the opening judge call sizes that batch into the slots those branches leave. Gains are still measured from the
root, which the window names apart.

The loop wakes every :data:`EXPLORE_TICK_SECONDS`: it hands the toolbox the quota again, which takes a stopped branch
out once the tests it was left to finish have ended, stops the repair branches that used up their time and the branches
whose specialist gave up, once no candidate of theirs waits for its confirm, in a session of several map rounds keeps
the next round's slots or opens that round (:mod:`~hyperloom.scheduling.map_rounds`), moves the forks and repairs
queued on the fork desk onto the free slots, has the rule gate land each admitted fork and starts the admitted forks and repairs, and
every :data:`JUDGE_INTERVAL_SECONDS` asks the judge and applies what it decided. A slot the judge's stops free
goes to the queued requests first and only then to the branches the judge opens. The judge is asked at once, not at its
next interval, when the scheduler itself frees a slot: a repair branch stopped at its time limit, a branch whose
specialist gave up, a fork the gate did not land, or an admitted fork or repair that failed to start; and when an event
changes what the branches are worth: a merge that moved the integration head by a large gain, the bottleneck of the
profile taken of the integration head after such a merge moving, or cards of a measurement node recorded as lost. A
branch the judge opens after the opening batch starts from the integration head, briefed on a focus; one opens while
the open areas leave no op open only on a focus the judge names. The judge reads the frontier-scored progress with each
branch's stall evidence, how similar archived sessions went, what each running branch changed on its own, the
events since its last call, how far each branch lies behind the integration head, which branches lead it while their
commits fail to merge, whether a profile of the integration head runs, the GPU hours (tests' GPU time plus card
time any lease holds) and the LLM dollars the specialists and the scheduler itself spent so far, and what is known
of each running branch's specialist (given up, stopped because its judging failed, its heartbeat lost again and
again), which explore tests each branch has queued and which native builds its tests wait for, and decides
what to stop. No judge round starts once less of EXPLORE is left than a branch needs to start, since nothing it
decided could take effect; a judge call that has not answered by the EXPLORE deadline counts as failed, and a
branch that has not opened by then is withdrawn, so neither eats into FINAL. The integrator merges in a background task
of its own, in rounds as wide as the integration branch's K. When EXPLORE ends, :meth:`Explorer.run` first ends
exploration (:meth:`~hyperloom.scheduling.stops.SessionStopper.end_exploration`): every specialist branch
stops and its tests are withdrawn, so their cards are free. Then the integrator starts no more merge tests and takes
back those still at their first reading; a merge whose first reading the rule gate already judged a gain, and whose
confirm is queued or running, gets the time of one test for that confirm to end (:func:`confirm_seconds`), else it is
named in a warning. A round with a merge whose test ended in that time still runs its regression set and lands that
merge, up to a tick short of the session's deadline or the hand-off of the leg the session runs in
(:func:`waits_end`), so FINAL reads that gain, and its merge tests
still running by then are taken back. Then that task is cancelled and
the integrator abandons its round, so the integration head the FINAL candidates are read from no longer moves and no
merge test competes with FINAL's measurements; a profile of the integration head still running is cancelled before
that, taking its test back. Under ``--max-gpu-hours`` EXPLORE also ends, at a tick, once the session's tests have used the GPU
hours FINAL's share leaves it, and under ``--max-llm-usd`` once the LLM spend recorded by the specialists, the judge
and the patch resolver reaches it: FINAL runs no specialist and asks no judge, so it gets no share of that cap. EXPLORE
ends at a tick as well once the toolbox has fewer usable cards than one test needs, and the session then skips FINAL.

A session that runs in a leg, one scheduler job of several, is told when that leg hands it over
(:attr:`ExploreWindow.hand_off`). EXPLORE then ends no later than that time, and when it is the bound EXPLORE ended at,
before the session's own end, EXPLORE ends for the leg's time: no merge is waited for, FINAL does
not run in this leg, and the session's next leg takes it up. An EXPLORE that ended sooner, for a reason of its own,
waits for a merge no later than that time either (:func:`waits_end`): the session is not cut by its leg while
EXPLORE runs, so EXPLORE itself must be over by then. A session told no hand-off time ends EXPLORE as above.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from hyperloom_common.timeutil import SECONDS_PER_HOUR
from hyperloom.contracts.lifecycle import HOME, SpecialistLifecycle, SpecialistStatus
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, ConflictingWrite
from hyperloom.contracts.blackboard.vocab import GAVE_UP_AFTER_CRASHES
from hyperloom.contracts.blackboard.records import BranchProgress, BlackboardSnapshot, OpShares, priced_usd
from hyperloom.contracts.toolbox import Toolbox
from hyperloom.blackboard.rsi.frontier import FrontierScoring, probation_event
from hyperloom.blackboard.rsi.open_areas import OpenAreas
from hyperloom.blackboard.rsi.history import judge_history
from hyperloom.blackboard.rsi.open_areas import judge_open_areas
from hyperloom.blackboard.rsi.stranded import stranded_leads
from hyperloom.scheduling.agent_map import render_map
from hyperloom.scheduling.branches import (
    SPECIALIST_START_SECONDS,
    BatchStart,
    BranchControl,
    BranchFocus,
)
from hyperloom.scheduling.build_waits import waiting_builds
from hyperloom.scheduling.context import SchedulerContext
from hyperloom.scheduling.decisions import Decision, DecisionKind
from hyperloom.scheduling.events import SessionEvents, behind_integration_pct
from hyperloom.scheduling.integrator import Integrator
from hyperloom.scheduling.judge import (
    HoldReason,
    Judge,
    JudgeDecision,
    JudgeView,
    dev_wait_holds,
    envelope_holds,
    held_branches,
    hold_decision,
    queued_intents,
)
from hyperloom.scheduling.map_rounds import MapRounds, RoundKeeper
from hyperloom.scheduling.roster import BranchEntry, BranchOrigin, BranchStop, specialist_open
from hyperloom.contracts.blackboard.vocab import StopCause
from hyperloom.session.settings import BranchKind, Workload
from hyperloom.scheduling.settle import failure_text, settled
from hyperloom.scheduling.similarity import OwnChanges
from hyperloom.scheduling.stops import SessionStopper, SessionStopReason
from hyperloom.scheduling.widening import Widening, refill_focus

if TYPE_CHECKING:
    from hyperloom.specialist.dev_sandbox import DevLeases

logger = logging.getLogger(__name__)

#: How often the loop starts admitted forks and repairs and checks the deadline; the judge runs on its own, longer interval.
EXPLORE_TICK_SECONDS = 5.0
#: How often EXPLORE asks the judge when nothing has it asked at once.
JUDGE_INTERVAL_SECONDS = 600.0
OPEN_CUT_REASON = "branch slots taken"
FORK_NOT_LANDED = "the rule gate did not land the fork"
RULES_OPEN_CUT_REASON = "the scheduling rules open no more branches now"
#: The ends of EXPLORE that leave a merge no confirm: the GPU hours EXPLORE has are used, no card is left to measure on,
#: or the time of the leg the session runs in is used up, whose next leg offers the merge again.
ENDS_WITHOUT_CONFIRM = frozenset(
    {
        SessionStopReason.GPU_HOURS_EXHAUSTED,
        SessionStopReason.NO_MEASUREMENT_CARDS,
        SessionStopReason.LEG_TIME_EXHAUSTED,
    }
)


def gave_up_reason(status: SpecialistStatus) -> str:
    """Why a branch whose specialist gave up is stopped, from what the runtime keeps: why it could not be started, why
    its agent's run ended of itself, the crashes it gave up after and how many of them lost their heartbeat when the
    runtime says it crashed out, or else the sessions that found nothing to test, whatever crashes came before them,
    quoting the specialist's last exhausted record when it wrote one.

    The counts are reported rather than the limit they crossed, which is the runtime's own to name.
    """

    if status.unready:
        return f"its specialist could not be started: {status.unready}"
    if status.finished:
        return status.finished
    if not status.crashed_out:
        why = status.exhausted or "its sessions in a row found nothing to test"
        return f"its specialist gave up: {why}"
    lost = f", {status.lost} of them with a lost heartbeat" if status.lost else ""
    return f"{GAVE_UP_AFTER_CRASHES} {status.crashes} crashes{lost}"


@dataclass(frozen=True)
class ExploreWindow:
    """The commit every gain is measured against, the commit the first branches start from, the clock times EXPLORE and the budget end at, the GPU seconds the session's tests and
    leases may use before EXPLORE ends and the dollars the session's recorded LLM calls may cost (``math.inf`` for no
    limit, for either), the directions the user wrote, one user branch each, the agents the user named, one agent branch each, and in the same
    order each agent's share of the session's directions (:func:`~.agent_plans.agent_plans`; ``""`` for none), and the
    component agents whose directions one mapping branch maps in EXPLORE before each runs its share (empty for none).

    ``root_commit`` is the session's measurement anchor and nothing moves it. ``start_commit`` is where EXPLORE opens:
    the root, or the Recipe KB champion PRELUDE replayed onto it. ``test_seconds`` is how long one test of the
    workload takes, the longest root test of the baseline. ``source_changes`` is the
    session's ``RunSettings.source_changes``, which the judge is shown (``JudgeView.source_changes``). ``rounds`` is
    how many map rounds the session's component agents run and what a further one takes
    (:mod:`~hyperloom.scheduling.map_rounds`): one, unless the session is given more. ``hand_off`` is
    the clock time EXPLORE must end at in the leg the session runs in, for the session to be handed over to its next leg
    (``math.inf`` in a session that is told none): EXPLORE ends no later (:func:`in_leg`), and when that is the
    bound it ended at, it ends for the leg's time and not for its own (:func:`clock_end`); whatever it ended for, no
    wait for a merge outlasts that time (:func:`waits_end`).
    """

    root_commit: str
    start_commit: str
    explore_end: float
    session_deadline: float
    test_seconds: float
    explore_gpu_seconds: float
    max_llm_usd: float
    user_directions: tuple[str, ...]
    agents: tuple[str, ...]
    agent_plans: tuple[str, ...] = ()
    map_for: tuple[str, ...] = ()
    source_changes: bool = True
    rounds: MapRounds = MapRounds()
    hand_off: float = math.inf


def in_leg(window: ExploreWindow) -> ExploreWindow:
    """``window`` as the leg the session runs in has it: EXPLORE ends no later than the leg's hand-off, so every
    reader of ``explore_end`` reads the end in this leg: the time the branches must have started by and their agents
    stop at, the time left the judge is shown, and what a further map round has. As it is with no hand-off time."""

    return window if window.hand_off >= window.explore_end else replace(window, explore_end=window.hand_off)


def clock_end(window: ExploreWindow) -> SessionStopReason:
    """Why EXPLORE is over once the clock reached ``window.explore_end``: the leg's time is used up when the leg's
    hand-off is the bound EXPLORE ended at, the session then being handed over and FINAL not run; else EXPLORE's own
    time is. An end that is both is the leg's: the leg ends now, whatever the session has left."""

    leg = window.hand_off <= window.explore_end
    return SessionStopReason.LEG_TIME_EXHAUSTED if leg else SessionStopReason.TIME_EXHAUSTED


@dataclass(frozen=True)
class Steering:
    """How the judge steers EXPLORE: the judge, the frontier-scored progress it reads, against
    the archived sessions that progress holds, the signals of whether a branch opened now would still pay off, what
    each running branch changed on its own, the events that have the judge asked at once, the specialist
    lifecycle, which reports each running branch's specialist, the toolbox the native builds each branch's tests wait
    for are read from, the session's dev sandboxes, whose line holds a waiting branch (``None`` when it lends none),
    and the session's workload, which the judge's view carries."""

    judge: Judge
    progress: FrontierScoring
    widening: Widening
    own_changes: OwnChanges
    events: SessionEvents
    specialists: SpecialistLifecycle
    toolbox: Toolbox
    dev_leases: DevLeases | None
    workload: Workload


def spent_gpu_seconds(progress: Iterable[BranchProgress]) -> float:
    """The GPU seconds the session used: its tests' GPU time plus the card time any lease holds outside them, read
    from the same progress. Every test of every branch that has a result counts, the integration branch's baseline on
    the root included, and a test withdrawn before its result counts none; an open lease counts up to the reading."""

    return sum(row.gpu_seconds + row.held_card_seconds for row in progress)


def waits_end(window: ExploreWindow) -> float:
    """The latest clock time a wait for a merge may end at once EXPLORE is over: the session's deadline or the
    hand-off of the leg the session runs in, whichever comes first. The session's leg does not cut it while EXPLORE
    runs, so no wait of EXPLORE's may outlast the hand-off."""

    return min(window.session_deadline, window.hand_off)


def confirm_seconds(window: ExploreWindow, ended: SessionStopReason, now: float) -> float:
    """The clock seconds a round's merge tests waiting for their confirm get once EXPLORE ``ended`` at ``now``: one test
    of the workload, or none where that test would end past :func:`waits_end` (the session's deadline or the leg's
    hand-off), or where EXPLORE ended out of GPU hours, of cards to measure on or of the leg's time.

    It bounds the merge tests only: a round with a merge whose test ended in it still runs its regression set and lands
    that merge, until one tick short of :func:`waits_end`, so FINAL still starts before the deadline."""

    fits = now + window.test_seconds <= waits_end(window)
    return window.test_seconds if fits and ended not in ENDS_WITHOUT_CONFIRM else 0.0


def integration_row(progress: tuple[BranchProgress, ...]) -> BranchProgress | None:
    return next((row for row in progress if row.branch == INTEGRATION_BRANCH), None)


class Explorer:
    """Runs EXPLORE once; the scheduler's blackboard handle gives the snapshot the judge's digest of the archived
    sessions compares with them, and its rule gate lands each fork the fork desk admits."""

    def __init__(
        self,
        context: SchedulerContext,
        branches: BranchControl,
        integrator: Integrator,
        steering: Steering,
        stopper: SessionStopper,
    ) -> None:
        self._stopper = stopper
        self._roster = context.roster
        self._branches = branches
        self._rounds = RoundKeeper(context, branches)
        self._desk = context.desk
        self._reserved = context.reserved
        self._judge = steering.judge
        self._integrator = integrator
        self._progress = steering.progress
        self._metric = steering.progress.policy.metric
        self._blackboard = context.blackboard
        self._decisions = context.decisions
        self._clock = context.clock
        self._widening = steering.widening
        self._own_changes = steering.own_changes
        self._events = steering.events
        self._specialists = steering.specialists
        self._toolbox = steering.toolbox
        self._dev_leases = steering.dev_leases
        self._workload = steering.workload
        self._scored: tuple[BranchProgress, ...] = ()
        self._areas: OpenAreas | None = None
        self._areas_profile: OpShares | None = None

    async def run(self, window: ExploreWindow) -> SessionStopReason:
        """Explore until the deadline or the judge's soft stop, then end exploration, in this order: the specialist
        branches stop and their tests are withdrawn, a merge waiting for its confirm gets :func:`confirm_seconds` on
        the cards that freed, then its regression set runs, and the integrator is stopped, all before this returns. The
        integration head's profile is taken back before that confirm is waited for: no test starts beside a running
        profile, and only the loop that has ended reads what a profile of the head finds.

        The user branches open before the opening judge call; the opening batch opens nothing more when that call
        asks for the soft stop or answers only once EXPLORE is over, and opens one branch when it fails and no
        specialist branch is open.

        A start commit PRELUDE moved off the root is profiled as the head a merge moved is, so that the refills read
        the op shares of the commit they open on rather than the root's, which PRELUDE analysed from another recipe.

        In a leg that is told its hand-off time, EXPLORE ends no later than it (:func:`in_leg`). When that is the bound
        it ended at, this returns :attr:`~SessionStopReason.LEG_TIME_EXHAUSTED`: the branches stop and their tests are
        withdrawn as at any end of EXPLORE, no merge is waited for, and the caller hands the session over rather than
        going on to FINAL. When EXPLORE ended sooner, for a reason of its own, a merge is waited for no later than the
        hand-off (:func:`waits_end`).
        """

        window = in_leg(window)
        merging: asyncio.Future[None] | None = None
        try:
            if window.start_commit != window.root_commit:
                self._events.start_profiling(window.start_commit, window.root_commit)
            reason = await self._opened(window)
            if reason is None:
                merging = asyncio.ensure_future(self._merge_forever())
                reason = await self._steer(window, merging)
            await self._stopper.end_exploration(reason)
            if merging is not None:
                await self._wait_for_confirm(window, reason)
            return reason
        finally:
            await self._stop_merging(merging)

    async def _stop_merging(self, merging: asyncio.Future[None] | None) -> None:
        try:
            if merging is not None:
                merging.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await merging
        finally:
            try:
                await self._events.stop_profiling()
            finally:
                await self._integrator.abandon()

    async def _wait_for_confirm(self, window: ExploreWindow, ended: SessionStopReason) -> None:
        seconds = confirm_seconds(window, ended, self._clock.now())
        if not seconds:
            return
        await self._events.stop_profiling()
        # Taking the profile back took clock time, and the wait ends by waits_end all the same.
        seconds = min(seconds, waits_end(window) - self._clock.now())
        try:
            await self._clock.wait_for(self._integrator.finish_round(), seconds)
        except asyncio.TimeoutError:
            if left := self._integrator.unfinished():
                logger.warning(
                    "the merge tests of %s did not end within %.0f s of the end of EXPLORE: they are withdrawn, and "
                    "FINAL reads an integration head without them",
                    ", ".join(left),
                    seconds,
                )
                if not await self._integrator.withdraw_unfinished():
                    return
            # The round is in its regression set. A tick short: a session in EXPLORE at its deadline runs no FINAL.
            latest = waits_end(window) - EXPLORE_TICK_SECONDS
            with contextlib.suppress(asyncio.TimeoutError):
                await self._clock.wait_for(self._integrator.finish_round(), latest - self._clock.now())

    async def _opened(self, window: ExploreWindow) -> SessionStopReason | None:
        """Open the named branches and the opening batch; why EXPLORE is over already, if it is."""

        await self._open_named(window)
        opening = await self._ask(window, opening=True)
        first_batch = BatchStart(BranchOrigin.FIRST_BATCH, window.start_commit, window.explore_end)
        if opening is None:
            await self._open_batch(0 if specialist_open(self._roster.entries()) else 1, first_batch)
        elif await self._apply(opening, first_batch):
            return SessionStopReason.JUDGE_STOPPED
        return clock_end(window) if self._clock.now() >= window.explore_end else None

    async def _open_named(self, window: ExploreWindow) -> None:
        self._rounds.begin()
        if self._clock.now() < window.explore_end:
            await self._branches.open_user_branches(window.user_directions, window.start_commit, window.explore_end)
            await self._branches.open_agent_branches(
                window.agents, window.start_commit, window.explore_end, window.agent_plans
            )
            if window.map_for:
                await self._branches.open_map_branch(window.map_for, window.start_commit, window.explore_end)
            await self._rounds.keep(window.rounds, window.explore_end)

    async def _steer(self, window: ExploreWindow, merging: asyncio.Future[None]) -> SessionStopReason:
        next_judge = self._clock.now() + JUDGE_INTERVAL_SECONDS
        while (now := self._clock.now()) < window.explore_end:
            if merging.done():
                merging.result()
            if (spent := await self._budget_spent(window)) is not None:
                return spent
            if await self._events.record_card_shortage():
                return SessionStopReason.NO_MEASUREMENT_CARDS
            await self._branches.push_quota()
            overrun = await self._branches.stop_overrun_repairs()
            given_up = await self._stop_given_up()
            await self._rounds.tick(window.rounds, window.explore_end)
            self._desk.fill_free_slots()
            freed = await self._start_admitted(window.explore_end) or overrun or given_up
            if await self._events.detect() or freed:
                next_judge = now
            if now >= next_judge and window.explore_end - now >= SPECIALIST_START_SECONDS:
                next_judge = now + JUDGE_INTERVAL_SECONDS
                decision = await self._ask(window, opening=False)
                if decision is not None and await self._apply(decision, await self._refill(window)):
                    return SessionStopReason.JUDGE_STOPPED
            await self._clock.sleep(min(EXPLORE_TICK_SECONDS, window.explore_end - now))
        return clock_end(window)

    async def _budget_spent(self, window: ExploreWindow) -> SessionStopReason | None:
        """The budget the session used up, if any: the GPU seconds EXPLORE has, tests' and leases' alike, then the
        session's LLM dollars.
        Reads the blackboard's own progress."""

        gpu_limited = window.explore_gpu_seconds != math.inf
        if gpu_limited and spent_gpu_seconds(await self._blackboard.progress()) >= window.explore_gpu_seconds:
            return SessionStopReason.GPU_HOURS_EXHAUSTED
        if window.max_llm_usd != math.inf and (await self._blackboard.snapshot()).llm_usd >= window.max_llm_usd:
            return SessionStopReason.LLM_BUDGET_EXHAUSTED
        return None

    async def _merge_forever(self) -> None:
        while True:
            width = self._roster.entry(INTEGRATION_BRANCH).k
            leads = stranded_leads(await self._blackboard.snapshot(), self._metric)
            reports = await self._integrator.integrate_next(width, EXPLORE_TICK_SECONDS, leads)
            self._events.note_merges(reports)
            if not reports:
                await self._clock.sleep(EXPLORE_TICK_SECONDS)

    async def _start_admitted(self, deadline: float) -> bool:
        """Land the admitted forks and start the forks and repairs the fork desk admitted; true when a fork did not land
        or a branch failed to start, freeing its slot. A place is found for each before it leaves the desk: an agent's
        branch that no node has room for stays there, admitted, and is asked for again at the next tick."""

        freed = False
        for admitted in self._desk.waiting():
            entry = self._roster.entry(admitted.branch)
            node = HOME if entry.stop is not None else await self._branches.place(entry.origin)
            if node is None:
                continue
            self._desk.release(admitted.branch)
            failure = await self._land(admitted.branch, deadline)
            if failure:
                await self._branches.void_admitted(admitted.branch, failure)
            else:
                await self._branches.start_admitted(admitted, deadline, node)
            stop = self._roster.entry(admitted.branch).stop
            freed = freed or (stop is not None and stop.cause is StopCause.START_FAILED)
        return freed

    async def _land(self, branch: str, deadline: float) -> str:
        """Have the rule gate land ``branch`` when it is a live fork; why it did not, or ``""``."""

        entry = self._roster.entry(branch)
        if entry.origin is not BranchOrigin.FORK or entry.stop is not None:
            return ""
        seconds = min(SPECIALIST_START_SECONDS, deadline - self._clock.now())
        landed = await settled(self._clock.wait_for(self._reserved.land_split(branch), seconds))
        if isinstance(landed, BaseException):
            logger.error("the fork %s was not landed", branch, exc_info=landed)
            return failure_text(landed)
        return "" if landed else FORK_NOT_LANDED

    async def _refill(self, window: ExploreWindow) -> BatchStart:
        """Where the branches a steering judge call opens start: the integration head, which no judge stop moves."""

        return BatchStart(BranchOrigin.REFILL, await self._branches.integration_head(), window.explore_end)

    async def _ask(self, window: ExploreWindow, *, opening: bool) -> JudgeDecision | None:
        now = self._clock.now()
        progress = self._scored = await self._progress.progress()
        integration = integration_row(progress)
        integration_value = dict(integration.head_value) if integration is not None else {}
        root = await self._blackboard.recorded_value(window.root_commit)
        snapshot = await self._blackboard.snapshot()
        specialists = await self._specialist_states()
        await self._record_probations(snapshot, progress)
        view = JudgeView(
            now=now,
            explore_remaining_seconds=max(window.explore_end - now, 0.0),
            session_remaining_seconds=max(window.session_deadline - now, 0.0),
            caps=self._roster.caps,
            roster=self._roster.entries(),
            progress=progress,
            integration_value=integration_value,
            roofline_ceiling=snapshot.profile.roofline_ceiling if snapshot.profile is not None else {},
            metric=self._metric,
            opening=opening,
            free_slots=self._roster.free_slots(),
            pending=self._desk.pending(),
            history=judge_history(snapshot, self._progress.history, self._metric),
            widening=await self._widening.signals(),
            own_change=await self._own_changes.of_running(snapshot.lineage),
            events=self._events.hand_over(),
            behind_integration_pct=behind_integration_pct(snapshot, progress, root.values, self._metric),
            stranded_leads=stranded_leads(snapshot, self._metric),
            profile_running=self._events.profiling,
            gpu_hours_used=spent_gpu_seconds(progress) / SECONDS_PER_HOUR,
            explore_gpu_hours=_hours_or_none(window.explore_gpu_seconds),
            specialist_llm_usd=sum(row.llm_usd for row in progress),
            max_llm_usd=None if window.max_llm_usd == math.inf else window.max_llm_usd,
            scheduler_llm_usd=priced_usd(record.usage for record in snapshot.llm_usage if not record.usage.branch),
            specialists=specialists,
            held=await self._held(specialists, progress),
            queued=queued_intents(snapshot.records, snapshot.intents),
            building=await waiting_builds(self._toolbox, snapshot.records),
            focus={node.branch: node.focus for node in snapshot.lineage.branches if node.focus},
            workload=self._workload,
            source_changes=window.source_changes,
        )
        view = self._with_open_areas(view, snapshot)
        view = replace(view, agent_map=render_map(snapshot))
        try:
            decision = await self._clock.wait_for(self._judge.decide(view), window.explore_end - now)
        except asyncio.TimeoutError:
            self._decisions.record(Decision(DecisionKind.JUDGE_FAILED, "no answer by the EXPLORE deadline"))
            return None
        if decision is None:
            self._decisions.record(Decision(DecisionKind.JUDGE_FAILED, "kept the status quo"))
        return decision

    def _with_open_areas(self, view: JudgeView, snapshot: BlackboardSnapshot) -> JudgeView:
        """``view`` with where a new branch could open in what is left of EXPLORE, kept for the round's opens."""

        left = view.explore_remaining_seconds
        self._areas = judge_open_areas(snapshot, self._progress.history, self._metric, seconds_left=left)
        self._areas_profile = snapshot.op_shares.get(self._areas.profiled)
        return replace(view, open_areas=self._areas.render())

    async def _specialist_states(self) -> dict[str, SpecialistStatus]:
        """What the specialist lifecycle reports of the specialist of every live specialist branch; a branch it does
        not run is left out."""

        states: dict[str, SpecialistStatus] = {}
        for entry in self._roster.entries():
            if entry.kind is BranchKind.SPECIALIST and entry.stop is None:
                state = await self._specialists.status(entry.branch)
                if state is not None:
                    states[entry.branch] = state
        return states

    async def _held(
        self, specialists: Mapping[str, SpecialistStatus], scored: Iterable[BranchProgress]
    ) -> dict[str, HoldReason]:
        """The held branches (:func:`held_branches`), with those the safety envelope keeps, read off the frontier
        ``scored`` rows of the round, and those in line for a dev sandbox, each where a hold before it does not come
        first."""

        snapshot = await self._blackboard.snapshot()
        now = self._clock.now()
        held = held_branches(self._roster.entries(), snapshot.progress, snapshot.records, specialists, now)
        waiting = self._dev_leases.waiting() if self._dev_leases is not None else ()
        return {**dev_wait_holds(waiting, specialists), **envelope_holds(scored, specialists), **held}

    async def _record_probations(self, snapshot: BlackboardSnapshot, scored: Iterable[BranchProgress]) -> None:
        """Record each branch the round's stall evidence holds on probation under the stop rule the scoring read, the
        blackboard keeping one a stall."""

        for row in scored:
            event = probation_event(snapshot, row)
            if event is not None:
                with contextlib.suppress(ConflictingWrite):
                    await self._blackboard.record_lineage(event)

    async def _stop_given_up(self) -> bool:
        """Stop every live branch whose specialist gave up and has no candidate waiting for its confirm: nothing of
        it is left to measure but that confirm, which the rule gate judges without the specialist. True when one
        stopped. An agent the runtime could not start in its branch's sandbox is said to the session's places first,
        so the node it was placed on takes no further branch."""

        states = await self._specialist_states()
        given_up = [(branch, state) for branch, state in states.items() if state.gave_up]
        if not given_up:
            return False
        held = await self._held(states, self._scored)
        stopped = False
        for branch, state in given_up:
            if held.get(branch) is not HoldReason.PENDING_CONFIRM:
                if state.failed_in_sandbox:
                    self._branches.agent_unstarted(branch, state.unready)
                await self._stop(branch, gave_up_reason(state), StopCause.GAVE_UP)
                stopped = True
        return stopped

    async def _apply(self, decision: JudgeDecision, start: BatchStart) -> bool:
        """Apply the stop and K orders, move the queued forks and repairs onto the slots the stops freed, then open the
        branches the judge asked for as ``start`` says into the slots left; True, and nothing moved or opened, when the
        judge asked to stop the session. The held branches are found again here, not taken from the judge's view: a
        candidate that started waiting for its confirm while the judge answered holds its branch as well."""

        held = await self._held(await self._specialist_states(), self._scored)
        decision = hold_decision(decision, held, self._roster.entries())
        self._decisions.record(
            Decision(
                DecisionKind.JUDGE,
                decision.session_stop or "applied",
                detail={
                    "open": decision.open_count,
                    "k": {order.branch: order.k for order in decision.k},
                    "stop": {order.branch: order.reason for order in decision.stop},
                    "held": {order.branch: order.reason.value for order in decision.held},
                },
            )
        )
        for order in decision.stop:
            await self._stop(order.branch, order.reason)
        if decision.k:
            await self._branches.apply_k({order.branch: order.k for order in decision.k})
        if decision.session_stop:
            return True
        self._desk.fill_free_slots()
        areas = self._areas if start.origin is BranchOrigin.REFILL else None
        focus = self._focus(decision, areas) if areas is not None else ()
        await self._open_batch(self._rules_room(decision.open_count, areas, focus), start, focus)
        return False

    def _rules_room(self, count: int, areas: OpenAreas | None, focus: tuple[BranchFocus, ...]) -> int:
        """How many of the ``count`` branches the judge asks for the scheduling rules let open, a cut recorded: no
        refill once the round's open ``areas`` found too little time left for a new branch's first commit, and while
        they leave no op open, no refill but those briefed on a ``focus`` the judge named; ``areas`` is ``None`` for the
        opening batch, which they do not cut. The forks and repairs the rule gate asks for are not the judge's opens."""

        if areas is None or count <= 0:
            return count
        room = 0 if areas.too_late else min(count, len(focus)) if areas.exhausted else count
        if room < count:
            detail = {"requested": count, "opened": room, "too_late": areas.too_late, "no_open_area": areas.exhausted}
            self._decisions.record(Decision(DecisionKind.OPEN, RULES_OPEN_CUT_REASON, detail=detail))
        return room

    def _focus(self, decision: JudgeDecision, areas: OpenAreas) -> tuple[BranchFocus, ...]:
        """The focus of each branch a refill opens after the opening batch: the profile op the judge named for it,
        else the round's open ``areas`` in turn, and only the named ones while those areas leave no op open."""

        ranked = [item.op for item in areas.ops]
        focus = refill_focus(decision.focus, decision.open_count, self._areas_profile, ranked)
        return tuple(aim for aim in focus if aim.text) if areas.exhausted else focus

    async def _open_batch(
        self, count: int, start: BatchStart, focus: tuple[BranchFocus, ...] = ()
    ) -> tuple[BranchEntry, ...]:
        """Open up to ``count`` branches as ``start`` says, briefed on ``focus``; none once its deadline has
        passed. The only place a batch is cut to the free slots: a fork or repair admitted while the batch starts can
        take the last ones, and the branches that found no slot are recorded as ``open_cut``. A start commit a large
        merge moved the head to is profiled once branches opened on it, unless its merge had it profiled."""

        if self._clock.now() >= start.deadline:
            return ()
        opened = await self._branches.open_branches(count, start, focus)
        if opened:
            self._events.branches_opened_on(start.start_commit)
        if len(opened) < count:
            detail = {"requested": count, "opened": len(opened), "open_cut": count - len(opened)}
            self._decisions.record(Decision(DecisionKind.OPEN, OPEN_CUT_REASON, detail=detail))
        return opened

    async def _stop(self, branch: str, reason: str, cause: StopCause = StopCause.JUDGE) -> None:
        """A stop the judge ordered or the scheduler made; a step that fails is logged and exploring goes on, as CLOSE
        kills what the stop left."""

        stop = BranchStop(cause, reason, self._clock.now())
        for failure in await self._branches.stop_branch(branch, stop):
            logger.error("the %s stop of %s did not finish cleanly", cause.value, branch, exc_info=failure)


def _hours_or_none(seconds: float) -> float | None:
    return None if seconds == math.inf else seconds / SECONDS_PER_HOUR


__all__ = [
    "EXPLORE_TICK_SECONDS",
    "FORK_NOT_LANDED",
    "JUDGE_INTERVAL_SECONDS",
    "OPEN_CUT_REASON",
    "RULES_OPEN_CUT_REASON",
    "ExploreWindow",
    "Explorer",
    "Steering",
    "clock_end",
    "confirm_seconds",
    "gave_up_reason",
    "in_leg",
    "integration_row",
    "spent_gpu_seconds",
    "waits_end",
]
