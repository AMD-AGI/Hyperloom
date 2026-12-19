# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's phases, as the entries of its flow (:mod:`.session_flow`).

PRELUDE, the map, EXPLORE and FINAL each run as one job of the session's flow, awaited in the session's own task.
The flow's record says which phase the session is in and how each ended; the phase itself is what it was. An entry
gives the outcome the session ends with, or ``None`` when the phase after it is to run.

A session taken up again goes on from where its flow stands (:func:`~hyperloom.scheduling.session_flow.standing`):
with the phase a stop cut, with FINAL when EXPLORE had ended, or with a round of its own when the last one was
over. PRELUDE is never run again.

:class:`SessionPhases` is the part of :class:`~hyperloom.scheduling.lifecycle.Session` that holds them. It reads
what the session built when it was made, and keeps between two phases what the later one needs of the earlier.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from collections.abc import Awaitable, Callable, Iterable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from hyperloom.blackboard.codec import encode
from hyperloom.blackboard.rsi.archive import longest_root_test_seconds
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import LineageEvent
from hyperloom.contracts.blackboard.vocab import LineageKind
from hyperloom.scheduling import agent_lines, session_flow
from hyperloom.scheduling.branch_jobs import BranchJobs
from hyperloom.scheduling.budget import explore_gpu_seconds
from hyperloom.scheduling.decisions import ALIVE_SECONDS, Decision, DecisionKind, note_alive
from hyperloom.scheduling.explore import ExploreWindow
from hyperloom.scheduling.final import FinalCandidates, FinalUnfinished, FinalWindow, session_candidates
from hyperloom.scheduling.policy import SCHEDULING_POLICY
from hyperloom.scheduling.prelude import PreludeFailed, PreludeResult
from hyperloom.scheduling.review import ReviewAwaited, ReviewRejected
from hyperloom.scheduling.roster import final_quota
from hyperloom.scheduling.session_types import SessionOutcome
from hyperloom.scheduling.stops import HANDED_OVER_REASONS, SessionStopReason
from hyperloom.specialist.model_sessions import SESSION_DIR
from hyperloom.workflow import driver, steps
from hyperloom.workflow.awaited import Awaited

if TYPE_CHECKING:
    from hyperloom.scheduling.budget import SessionBudget
    from hyperloom.workflow.steps import Flow

logger = logging.getLogger(__name__)

NO_CARDS_LEFT = "the toolbox has fewer usable cards than one test needs, so FINAL could not run"
#: What the sweep's block of a round says when its sweep was not run: the session went on with a round more.
NOT_SWEPT = "not run: the session went on with another round"
#: The PRELUDE decision of a session taken up whose component agents go on from what their branches left: the
#: branch each goes on from, the plan each opens on, and the agents opened as at the session's start.
WARM_START = "the agents go on from what their last branches left"
#: The SHARE decision of an EXPLORE that opens no branch for its component agents: each would have less than
#: ``--agent-share-minutes`` before its cutoff, so its agent would end before its first iteration.
AGENTS_TOO_LATE = "too little time left for a component agent's branch"
#: How long after its branch opens an agent first asks how much time it has: its sandbox and its own start come
#: first. The time a branch opened now would have is reckoned from then.
AGENT_START_SECONDS = 180.0
#: The option that sets the least time a component agent's branch must have.
SHARE_OPTION = "--agent-share-minutes"
_TOO_LATE = (
    "EXPLORE opens no branch for %d component agent(s): each would have %.0f min before its cutoff, under the %g"
    " one iteration of a component agent needs (%s); the judge's branches have the slots, and the next run that"
    " takes the session up asks again"
)
_MINUTE = 60.0
#: FINAL's decision in a leg whose time ends before its validation: nothing chosen, the steps left named.
FINAL_LEFT = "FINAL has steps left that would have ended past the leg's time: the next leg carries it on"


async def _not_swept(out: Path) -> int:
    """The sweep's block of a round whose sweep is not run, since the session goes on with a round more."""

    session_flow.leave_swept(out, NOT_SWEPT)
    return 0


class AgentBranches(NamedTuple):
    """The agents EXPLORE opens a branch for at once, each one's share of the directions, the component agents a
    mapping branch maps for (empty for none), and which of the session's agents each of ``agents`` is, by its
    index, when the session records it (:mod:`.agent_lines`; empty beside a mapping branch, whose shares are
    recorded as they are admitted)."""

    agents: tuple[str, ...]
    plans: tuple[str, ...]
    map_for: tuple[str, ...] = ()
    indexes: tuple[int, ...] = ()


def _without(opening: AgentBranches, held: Sequence[int]) -> AgentBranches:
    """``opening`` without its mapping branch and without the agents ``held``, named by their indexes among the
    session's agents."""

    if not opening.indexes:  # beside a mapping branch: the agents here are none of the component agents
        return opening._replace(map_for=())
    plans = opening.plans + ("",) * (len(opening.agents) - len(opening.plans))
    kept = [place for place, index in enumerate(opening.indexes) if index not in held]
    agents, shares = tuple(opening.agents[place] for place in kept), tuple(plans[place] for place in kept)
    return AgentBranches(agents, shares, (), tuple(opening.indexes[place] for place in kept))


#: A phase as its entry: the outcome the session ends with, or ``None`` when the phase after it is to run.
Entry = Callable[[], Awaitable["SessionOutcome | None"]]


class TakenUp(NamedTuple):
    """How a session is taken up again: the reason its earlier run ended for; why its EXPLORE had ended, when this
    run enters at FINAL (else ``None``); whether its baseline was measured on the node this run is on; and the
    folder of the job EXPLORE last ran as, where the branches it opened are recorded (``None`` when it never ran)."""

    ended: SessionStopReason
    explored: str | None
    here: bool
    record: Path | None = None


class SessionPhases:
    """The phases of one session. Everything an entry reads is the session's own, built when the session was made;
    ``_rooted``, ``_opening`` and ``_explored`` are what one phase leaves for the next, in this run of the session's
    process or, read back, in a later one."""

    _rooted: PreludeResult
    _opening: AgentBranches | None = None
    _explored: SessionStopReason
    #: Whether EXPLORE runs: at the end of the leg's time it ends itself, and is not cut.
    _exploring = False
    #: The folder of the flow's job that the phase in flight runs as.
    _phase_folder: Path | None = None
    #: Whether the session waits for a person's review of its agent map: that pause is not the session's time.
    _reviewing = False

    async def _phases(self, budget: SessionBudget) -> SessionOutcome:
        """The phases of a session's first run, from PRELUDE on. The flow is told here whether the session is to be
        swept once it closed, so that its record has the sweep's block."""

        flow = session_flow.open_flow(self._layout.flow, swept=self._settings.conc_sweep)
        return await self._drive(flow, budget, self._enter_prelude)

    def _taken_up(
        self, budget: SessionBudget, ended: SessionStopReason, here: bool = True
    ) -> Awaitable[SessionOutcome]:
        """The phases of a session taken up again, which ended for ``ended`` in an earlier run: they go on from
        where its flow stands, with a round of their own when the last one was over. ``here`` is whether the
        session's baseline was measured on the node this run is on.

        Where it stands is read here, before the session's deadline is watched: a run that enters at FINAL is in
        FINAL from its start, and FINAL is not cut by the deadline."""

        flow = session_flow.open_flow(self._layout.flow)
        standing = session_flow.standing(flow)
        explored = standing.explored if standing.next == session_flow.FINAL else None
        self._in_final = explored is not None
        taken = TakenUp(ended, explored, here, session_flow.explore_folder(flow))
        return self._resumed_phases(flow, budget, taken)

    async def _resumed_phases(self, flow: Flow, budget: SessionBudget, taken: TakenUp) -> SessionOutcome:
        """Take the session up, then drive its flow on. The earlier run's unfinished tests are withdrawn. Before
        EXPLORE, that run's open branches are stopped and the roster and the integration branch open again; before
        FINAL alone, the quota is FINAL's. A baseline that another node measured is measured here first, and a run
        that cannot measure it ends there, with the flow as it stood."""

        flow = await self._round_to_run(flow)
        await self._take_up(taken.ended)
        failed = await (self._reopen(taken) if taken.explored is None else self._before_final(taken))
        if failed is not None:
            return failed
        return await self._drive(flow, budget, self._landed)

    async def _round_to_run(self, flow: Flow) -> Flow:
        """``flow`` as a run that takes the session up drives it: as it stands while a round is in course, and with
        a round more once the last one was over. A sweep that round left to run is booked as not run: the session
        goes on, and the round it runs now ends with a sweep of its own."""

        standing = session_flow.standing(flow).next
        if standing == session_flow.SWEEP:
            jobs = Awaited({session_flow.SWEEP: _not_swept})
            await jobs.drive(partial(driver.more, driver.passes(flow, jobs)))
            standing = None
        return session_flow.add_round(flow) if standing is None else flow

    async def _reopen(self, taken: TakenUp) -> SessionOutcome | None:
        failed = await self._on_this_node(taken)
        if failed is not None:
            return failed
        self._rooted = await self._prelude.landed()
        self._briefs.references = await asyncio.to_thread(self._reference_leads, self._rooted.profile)
        await self._adopt_playbook()
        await self._record_versions()
        return None

    async def _on_this_node(self, taken: TakenUp) -> SessionOutcome | None:
        """The earlier run's open branches are stopped, in every record of them, the flow's among them; the
        integration branch opens again, with its quota; and a baseline that another node measured is measured on
        this one, which takes tests of the integration branch."""

        self._branches.record_in(BranchJobs(taken.record))
        await self._stopper.end_exploration(taken.ended)
        if self._roster.reopen():
            reopen = LineageEvent(LineageKind.REOPEN, INTEGRATION_BRANCH, reason=f"resumed after {taken.ended.value}")
            await self._blackboard.record_lineage(reopen)
        await self._branches.push_quota()
        return None if taken.here else await self._baseline_here()

    async def _before_final(self, taken: TakenUp) -> SessionOutcome | None:
        """FINAL alone, in a run that enters at it. FINAL reads a candidate's gain over the baseline, so a baseline
        of another node is measured here first; then the quota is FINAL's, and FINAL ends the session for the reason
        its EXPLORE ended."""

        failed = None if taken.here else await self._on_this_node(taken)
        if failed is not None:
            return failed
        await self._toolbox.set_policy(final_quota(self._settings.caps))
        self._explored = SessionStopReason(str(taken.explored))
        return None

    async def _drive(self, flow: Flow, budget: SessionBudget, prelude: Entry) -> SessionOutcome:
        """Drive the session's flow on from where it stands, each phase awaited here, in this task: a stop cancels
        the phase in flight as it always did, and a phase's error is the session's. The outcome is that of the phase
        that ended the session. The drive ends before the sweep's block, which is run once the session closed."""

        ended: list[SessionOutcome] = []
        entries = {
            session_flow.PRELUDE: prelude,
            session_flow.MAP: self._enter_map,
            session_flow.EXPLORE: partial(self._enter_explore, budget),
            session_flow.FINAL: self._enter_final,
        }
        jobs = Awaited({name: partial(self._as_job, name, entry, ended) for name, entry in entries.items()})
        # The session holds its directory by its own rules, so the flow's driver takes no lock of its own.
        before_sweep = partial(session_flow.sweep_is_next, flow)
        alive = asyncio.ensure_future(self._alive())
        try:
            code = await jobs.drive(partial(driver.more, driver.passes(flow, jobs, None, before_sweep)))
        finally:
            alive.cancel()
        if code not in (0, steps.HANDED_OVER, driver.EXIT_STOPPED) or not ended:
            raise RuntimeError(f"the session's flow ended with {code} before a phase ended the session")
        return ended[-1]

    async def _alive(self) -> None:
        """Write the session's clock beside its decision log, again and again while its flow is driven. A run that
        takes the session up after a kill reckons the time it was down from there, and not from a last decision
        that may be minutes old (:func:`~hyperloom.scheduling.decisions.downtime_until`).

        Nothing is written while the session waits for a person's review of its agent map. That pause does not count
        against the session's time, and the session gives it back to itself only when the wait ends: one killed
        while it waits is then down, by that reckoning, from the moment it asked, and the pause is not lost."""

        while True:
            if not self._reviewing:
                with contextlib.suppress(OSError):
                    await asyncio.to_thread(note_alive, self._layout.decisions, self._clock.now())
            await self._clock.sleep(ALIVE_SECONDS)

    async def _as_job(self, name: str, entry: Entry, ended: list[SessionOutcome], out: Path) -> int:
        """Run a phase as a job of the session's flow. A phase that ended the session leaves the reason in its
        folder, and its outcome in ``ended``; EXPLORE leaves why it ended, for a FINAL that a later run runs. A phase
        that the end of the leg's time ended has not ended: its job hands itself over, the drive ends there, and
        the session's next run goes on with it."""

        self._phase_folder = out
        outcome = await entry()
        if outcome is None:
            if name == session_flow.EXPLORE:
                session_flow.leave_explored(out, self._explored.value)
            return 0
        ended.append(outcome)
        if outcome.stop_reason in HANDED_OVER_REASONS:
            return steps.HANDED_OVER
        session_flow.leave_ending(out, outcome.stop_reason.value, outcome.error)
        return 0

    async def _landed(self) -> None:
        """PRELUDE in a session taken up again. It landed in an earlier run, which is what admits a session to be
        taken up, so there is nothing to run."""

    async def _enter_prelude(self) -> SessionOutcome | None:
        """PRELUDE: the toolbox started, the session rooted with its baseline, its playbook and its policy versions
        recorded. A failed PRELUDE ends the session."""

        await self._toolbox.start()
        await self._branches.push_quota()
        self._phase(session_flow.PRELUDE)
        self._decisions.record(
            Decision(DecisionKind.PRELUDE, "scheduling policy", detail={"values": dict(SCHEDULING_POLICY)})
        )
        try:
            self._rooted = await self._root_session()
        except PreludeFailed as exc:
            return SessionOutcome(SessionStopReason.PRELUDE_FAILED, None, None, str(exc))
        await self._adopt_playbook()
        await self._record_versions()
        return None

    async def _enter_map(self) -> SessionOutcome | None:
        """The map: which agents open a branch at once, and each one's share of the directions. A run asked to stop
        once its component agents' directions are mapped ends here, and so does one whose map a person rejected."""

        if self._settings.stop_after_map:
            # Its stop is the review point: the map is kept and reviewed offline, so the session does not pause.
            return await self._stop_after_map(self._rooted)
        return await self._mapped(self._rooted)

    async def _mapped(self, prelude: PreludeResult, taken_up: bool = False) -> SessionOutcome | None:
        """Settle which agents open a branch and on what. In a session ``taken_up`` whose map an earlier run made,
        the component agents go on from what their branches left when they can (:meth:`_warm_opening`), else every
        agent opens as at the session's start. A map a person rejected at its review ends the session; a review no
        person has decided, in a leg that does not wait for one, hands the session over: the phase is pending
        again, and the next leg reads the decision."""

        self._prelude = prelude
        try:
            self._opening = (await self._warm_opening() if taken_up else None) or await self._fresh_opening(prelude)
        except ReviewRejected as exc:
            logger.info("the agent map was rejected at its review: %s", exc)
            return SessionOutcome(SessionStopReason.REVIEW_REJECTED, None, None, "")
        except ReviewAwaited as exc:
            logger.warning("the session is handed over at its review: %s", exc)
            return SessionOutcome(SessionStopReason.REVIEW_AWAITED, None, None, "")
        return None

    async def _fresh_opening(self, prelude: PreludeResult) -> AgentBranches:
        """The agents' branches as the session opens them at its start, each named by the agent it is for, for the
        record EXPLORE keeps as it opens them (:meth:`_in_time`). With a mapping branch the component agents'
        branches are its shares, which are recorded as they are admitted, and the agents opened here are none of
        them."""

        opening = await self._agent_branches(prelude)
        if opening.map_for:
            return opening
        return opening._replace(indexes=tuple(range(len(opening.agents))))  # every agent, in the session's order

    async def _in_time(self, opening: AgentBranches) -> AgentBranches:
        """``opening`` as EXPLORE opens it, now that its end is known. A component agent whose branch would have
        less than ``--agent-share-minutes`` before its cutoff gets none in this run of EXPLORE, and no mapping
        branch opens, whose shares would be refused for the same reason: the agent would end before its first
        iteration and say only that its deadline came. One ``SHARE`` decision says so, the slots are the judge's,
        and the next run that takes the session up asks again. The agents that do open are recorded, each by the
        agent it is for, for that run (:mod:`.agent_lines`)."""

        floor = self._settings.agent_share_minutes
        if floor > 0 and (opening.indexes or opening.map_for):
            runway, _open_by = await self._share_time()
            minutes = runway / _MINUTE
            component = await self._component_agents() if minutes < floor else {}
            held = [index for index in opening.indexes if index in component]
            if held or (component and opening.map_for):
                held_for = held or sorted(component)
                detail = {"agents": held_for, "minutes": round(minutes, 1), "floor": floor, "option": SHARE_OPTION}
                self._decisions.record(Decision(DecisionKind.SHARE, AGENTS_TOO_LATE, INTEGRATION_BRANCH, detail))
                logger.warning(_TOO_LATE, len(held_for), minutes, floor, SHARE_OPTION)
                opening = _without(opening, held)
        await self._note_agents(opening.indexes)
        return opening

    async def _note_agents(self, opened: Iterable[int]) -> None:
        """Record that EXPLORE is about to open a branch for each agent of ``opened``: indexes into the session's
        agents, in their order."""

        before = agent_lines.agents_before(self._roster.entries())
        directory = self._layout.agent_plans / agent_lines.WARM_DIR
        await asyncio.to_thread(agent_lines.note_agents, directory, before, list(opened))

    async def _warm_opening(self) -> AgentBranches | None:
        """The agents' branches of a session taken up, when its component agents go on from what their branches
        left. The session asks its peers with each component agent's line, the branches its work went through, and
        opens each agent by the answer: on the plan it is given (the directions its last branch left open, or none
        for an agent that maps again); with no branch when its work is done; and as at the session's start when it
        has nothing to go on from. No mapping branch and no dossier pass run, and no person reviews again: the map
        was reviewed when it was made. ``None`` when the session runs no component agent, or no agent's line holds
        a run with a map: every agent then opens as at the session's start."""

        adapted = await self._component_agents()
        if not adapted or self._warm is None:
            return None
        indexes, directory = sorted(adapted), self._layout.agent_plans / agent_lines.WARM_DIR
        named = await asyncio.to_thread(agent_lines.lines, directory, self._roster.entries(), indexes)
        lines = [[self._layout.branch_dir(branch) / SESSION_DIR for branch in line] for line in named]
        warm = await self._warm(lines, directory)
        if warm is None:
            return None
        anew = [index for index, plan, after in zip(indexes, warm.plans, warm.branches) if plan is None and not after]
        start = await self._first_shares() if anew else ()
        plans = {index: plan for index, plan in zip(indexes, warm.plans) if plan is not None}
        plans.update({index: start[index] for index in anew})
        agents = self._settings.agents
        plans.update(dict.fromkeys((index for index in range(len(agents)) if index not in adapted), ""))
        opened = sorted(plans)
        detail = {"branches": list(warm.branches), "plans": list(warm.plans), "opened_as_at_the_start": anew}
        self._decisions.record(Decision(DecisionKind.PRELUDE, WARM_START, INTEGRATION_BRANCH, detail))
        shares = tuple(plans[index] for index in opened)
        return AgentBranches(tuple(agents[index] for index in opened), shares, (), tuple(opened))

    async def _enter_explore(self, budget: SessionBudget) -> SessionOutcome | None:
        """EXPLORE, up to the end the budget and the cap give it, and no later than one CLOSE grace before the
        leg's time is over. An EXPLORE that ran out of cards to measure on ends the session, and one that the leg's
        time ended hands the session over; any other leaves why it ended for FINAL."""

        if self._opening is None:  # the map is an earlier run's: the agents open again, as in every run taken up
            rejected = await self._mapped(self._rooted, taken_up=True)
            if rejected is not None:
                return rejected
        prelude, opening = self._prelude, self._opening
        budget = self._budget or budget  # a review's pause moved the deadline
        final_cap = partial(self._final_cap, prelude.longest_root_test)
        cap = await final_cap()
        now = self._clock.now()
        own_end, hand_off = budget.explore_end(now, prelude.longest_root_test, cap), self._hand_off
        hand_off -= budget.close_grace_seconds
        explore_end = self._explore_end = min(own_end, hand_off)
        opening = await self._in_time(opening)
        detail = {"explore_cap": cap} if math.isfinite(cap) else {}
        detail.update({"hand_off": hand_off} if math.isfinite(hand_off) else {})
        self._phase(session_flow.EXPLORE, explore_end=explore_end, **detail)
        window = ExploreWindow(
            prelude.root_commit,
            prelude.start_commit,
            own_end,
            budget.deadline,
            prelude.longest_root_test,
            explore_gpu_seconds(self._settings.max_gpu_hours),
            self._settings.max_llm_usd or math.inf,
            self._settings.user_directions,
            opening.agents,
            opening.plans,
            opening.map_for,
            final_cap,
            source_changes=self._settings.source_changes,
            rounds=await self._map_rounds(),
            hand_off=hand_off,
            record=self._phase_folder,
        )
        self._exploring = True
        try:
            reason = await self._explorer().run(window)
        finally:
            self._exploring = False
        if reason is SessionStopReason.NO_MEASUREMENT_CARDS:
            return SessionOutcome(reason, None, None, NO_CARDS_LEFT)
        if reason is SessionStopReason.LEG_TIME_EXHAUSTED:
            return SessionOutcome(reason, None, None, "")
        self._explored = reason
        return None

    async def _enter_final(self) -> SessionOutcome:
        """FINAL over the candidates the session has now; the session ends for the reason EXPLORE ended."""

        return await self._final(await self._final_candidates(), self._explored)

    async def _root_session(self) -> PreludeResult:
        """PRELUDE: the root commit with its baseline, the commit EXPLORE opens on and the warm-start leads every
        specialist is briefed on."""

        prelude = await self._prelude.root(self._settings.workload, self._base_image_digest)
        self._briefs.warm = prelude.warm_leads
        self._briefs.references = await asyncio.to_thread(self._reference_leads, prelude.profile)
        return prelude

    async def _final(self, candidates: FinalCandidates, reason: SessionStopReason) -> SessionOutcome:
        """FINAL over ``candidates``; the session ends for ``reason``. In a leg that is told when its time is over,
        FINAL starts no step that would end past one CLOSE grace before that time: with steps left it has chosen
        nothing, and the session is handed over for the next leg's FINAL, which keeps the steps that ended."""

        self._in_final = True
        self._phase(session_flow.FINAL, candidates=encode(candidates.each))
        try:
            final = await self._selector.select(candidates, await self._final_window())
        except FinalUnfinished as unfinished:
            logger.info("%s", unfinished)
            left = {label: list(names) for label, names in unfinished.left.items()}
            self._decisions.record(Decision(DecisionKind.FINAL, FINAL_LEFT, detail={"chosen": None, "left": left}))
            return SessionOutcome(SessionStopReason.LEG_TIME_EXHAUSTED, None, None, "")
        self._decisions.record(Decision(DecisionKind.FINAL, final.reason, detail={"chosen": encode(final.chosen)}))
        return SessionOutcome(reason, final, None, "")

    async def _final_of_a_finish(
        self, candidates: FinalCandidates, reason: SessionStopReason, ends: Callable[[SessionOutcome], SessionOutcome]
    ) -> SessionOutcome:
        """FINAL over ``candidates`` in a run that finishes the session, which ends for ``reason``; ``ends`` gives
        how that run ends from how its FINAL did, and what it gives is the outcome.

        Where the session's flow stands at FINAL, its EXPLORE over, this FINAL is that block's job. One that ran to
        its end is booked ended, whether it chose or not, whatever the reason the session keeps: the round is over
        in the flow as it is in the report, with the report's reason, so a run that takes the session up afterwards
        runs a round of its own and explores again, where it would have entered at a FINAL that had already run. A
        job a kill or a stop left started and not ended is set aside first, as a run that takes the session up sets
        it aside. One that left steps for the next leg is not booked: its job is pending still, and the next run
        enters at it. Where the flow stands earlier, the session stopped before its EXPLORE was over: nothing is
        booked, and a later run goes on with that EXPLORE."""

        if not session_flow.final_is_next(self._layout.flow):
            return ends(await self._final(candidates, reason))
        flow, ran = session_flow.open_flow(self._layout.flow), []

        async def final(out: Path) -> int:
            self._phase_folder = out
            ran.append(outcome := ends(await self._final(candidates, reason)))
            if outcome.final is None:
                return steps.HANDED_OVER
            session_flow.leave_ending(out, outcome.stop_reason.value, outcome.error)
            return 0

        jobs = Awaited({session_flow.FINAL: final})
        before_sweep = partial(session_flow.sweep_is_next, flow)
        code = await jobs.drive(partial(driver.more, driver.passes(flow, jobs, None, before_sweep)))
        if not ran:
            raise RuntimeError(f"the session's flow ended with {code} before FINAL ran")
        return ran[-1]

    async def _final_window(self) -> FinalWindow | None:
        """How long FINAL has in this leg: up to one CLOSE grace before the leg's time is over, a step priced by the
        session's longest root test. ``None``, no bound, for a session that is told no such time."""

        if math.isinf(self._hand_off) or self._budget is None:
            return None
        test_seconds = longest_root_test_seconds(await self._blackboard.snapshot()) or 0.0
        return FinalWindow(self._hand_off - self._budget.close_grace_seconds, self._clock.now, test_seconds)

    async def _final_cap(self, test_seconds: float) -> float:
        """:attr:`_explore_cap` of the FINAL the session would run now, one test taking ``test_seconds``."""

        if self._explore_cap is None:
            return math.inf
        return self._explore_cap(await self._selector.planned_work(await self._final_candidates(), test_seconds))

    async def _final_candidates(self) -> FinalCandidates:
        return await session_candidates(self._blackboard, self._repo, self._settings.workload.metric)

    def _phase(self, name: str, **detail: object) -> None:
        self._decisions.record(Decision(DecisionKind.PHASE, name, detail=detail))


__all__ = [
    "AGENTS_TOO_LATE",
    "AGENT_START_SECONDS",
    "NO_CARDS_LEFT",
    "SHARE_OPTION",
    "AgentBranches",
    "SessionPhases",
    "TakenUp",
]
