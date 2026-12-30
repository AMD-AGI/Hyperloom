# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One multi-branch session, PRELUDE -> EXPLORE -> FINAL -> CLOSE, on the peers a factory builds for it.

The phases themselves are the entries of the session's flow (:mod:`.phases`). This module wires the session, bounds
it by its deadline and its stop signals, and closes it.

PRELUDE roots the session and measures its baseline (:mod:`.prelude`); EXPLORE then runs until the longest baseline
test and one CLOSE grace are left before the deadline. EXPLORE and CLOSE score the branches with the frontier's
defaults for the session's budget and the stall evidence of the scheduling rules' stop rule. EXPLORE ends exploration itself, the specialist branches first
(:meth:`Explorer.run <hyperloom.scheduling.explore.Explorer.run>`); the FINAL candidates are read after that and FINAL validates them. With the review on, a session whose component agents are given a map pauses before their branches open until a person approves it (:mod:`.review`); the pause moves the
deadline, and EXPLORE's end, by its length. A map a mapping branch makes is reviewed in EXPLORE, while the clock runs,
and its shares open only with ``--agent-share-minutes`` left before their cutoff. A failed PRELUDE, a run asked to stop once its component agents' directions are mapped,
a map a person rejected, an EXPLORE that ran out of cards to measure on, a stop signal, the session deadline
before FINAL starts or an unhandled error skip straight to CLOSE, which always runs and kills every process the session started. FINAL waits for the validation tests it started, past the deadline and the hard
stop if need be, and moves the hard stop to no sooner than one CLOSE grace from its end. The deadline plus the CLOSE
grace bounds CLOSE itself; a stop signal brings that hard stop forward to the CLOSE grace from the signal, once, and the
unwinding of the cancelled phases and CLOSE share it. An unhandled error brings it forward the same way when CLOSE
starts, and so does a first signal that arrives during CLOSE; CLOSE is cut short if it still runs then. A session told
when its leg's time is over (:attr:`~hyperloom.scheduling.session_types.SessionHost.hand_off`) hands itself over one
CLOSE grace before it: EXPLORE ends itself then, any other phase is cut, CLOSE has the grace, and the session, which
has not ended, is taken up by its next leg (:mod:`.leg_watch`). A stop signal ends such a leg as it ends any session;
once PRELUDE recorded the baseline, its CLOSE leaves the knowledge steps to the close that ends the session, as the
CLOSE of a hand-over does. A run that only carries the signal an earlier run was stopped by (:meth:`Session.finish`)
is no such leg: it ends the session. A second signal,
whenever it arrives, cuts the unwinding and CLOSE short at once. A CLOSE cut short releases what the session holds,
closing the toolbox within its own short bound and killing every registered process, and writes the report.
A session that ended before FINAL, killed with its machine before CLOSE included, is taken up again by
:meth:`Session.finish` (FINAL and CLOSE alone) or, once PRELUDE recorded its baseline, continued by
:meth:`Session.resume` (:mod:`~hyperloom.scheduling.resumption`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
from collections.abc import Awaitable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hyperloom.common.outside_facts.rule_pack import rule_pack_identity
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.measure.runner.native.server_options import inventory_path, read_inventory
from hyperloom.contracts.fork import ShareRequest
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom.contracts.blackboard.records import ManifestFingerprint
from hyperloom.contracts.blackboard.records import SessionProfile
from hyperloom.contracts.blackboard.vocab import UsageSource
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.contracts.toolbox import WorkloadKind
from hyperloom.blackboard import LocalBlackboard
from hyperloom.blackboard.knowledge.reference_leads import (
    INFERENCEX_REFERENCE,
    ReferenceLead,
    reference_leads,
)
from hyperloom.blackboard.rsi.frontier import FrontierPolicy, FrontierScoring
from hyperloom.blackboard.rsi.archive import longest_root_test_seconds, named_archive
from hyperloom.blackboard.rsi.archive import archived_history
from hyperloom.scheduling.agent_map import SharedMap
from hyperloom.scheduling.agent_plans import (
    AGENT_SOURCES_UNREAD,
    DOSSIER_ENDED,
    DOSSIER_KEPT,
    DOSSIER_SKIPPED,
    DOSSIER_STARTED,
    GENERATED_FOR,
    GENERATED_MAP,
    MADE_BY_PASS,
    MADE_BY_SHARES,
    MAP_KEPT,
    ROOT_SHARES_READ,
    SHARES_TOO_LATE,
    agent_plans,
    round_dir,
    component_agents,
    generated_map,
    keep_map,
)
from hyperloom.scheduling.branches import BranchControl
from hyperloom.scheduling.budget import HardStop, SessionBudget, budget_seconds
from hyperloom.scheduling.checkpoint_tally import CheckpointScope
from hyperloom.scheduling.close import CloseReport, Closer
from hyperloom.scheduling.context import SchedulerContext
from hyperloom.scheduling.decisions import (
    ALIVE_SECONDS,
    Decision,
    DecisionKind,
    DecisionLog,
    downtime_until,
    note_alive,
)
from hyperloom.scheduling.events import IntegrationProfiler, SessionEvents
from hyperloom.scheduling.explore import Explorer, Steering
from hyperloom.blackboard.knowledge.breakdown import claw_session_id, leg_claw_session_id
from hyperloom.scheduling.exports import ExportSources, SessionExports
from hyperloom.scheduling.final import ConcSweep, FinalSelector, SweepPlan, sweep_tests_at_once
from hyperloom.scheduling.final_candidates import FinalCandidates
from hyperloom.scheduling.forks import ForkDesk
from hyperloom.scheduling.integrator import BundlingIntegrator, Integrator, LlmPatchResolver, MergeRecords
from hyperloom.scheduling.judge import GRACE_KEY, GRACE_TESTS, Judge, judge_prompt_version
from hyperloom.scheduling import agent_lines, session_flow
from hyperloom.scheduling.leg_watch import LegWatch
from hyperloom.scheduling.made_map import WARM_DIR, PassEnded, PassRecord
from hyperloom.scheduling.map_rounds import MapRounds
from hyperloom.scheduling.node_baseline import NodeBaseline
from hyperloom.scheduling.phases import AgentBranches, NO_CARDS_LEFT, SessionPhases
from hyperloom.scheduling.placement import HomeOnly
from hyperloom.session.launch_isolation import LaunchIsolation
from hyperloom.session.llm import recorded
from hyperloom.session.manifest import (
    CodeVersion,
    SessionManifest,
    code_version,
    read_manifest,
)
from hyperloom.session.peers import PeerFactory, Peers, PeerSetup
from hyperloom.scheduling.policy import SCHEDULING_POLICY, policy_version
from hyperloom.scheduling.prelude import (
    Prelude,
    PreludeResult,
    PreludeServices,
    WarmStartSource,
)
from hyperloom.session.reference import copy_references
from hyperloom.toolbox.quality_reference import session_quality_reference
from hyperloom.scheduling.review import (
    MADE_BY_USER,
    PENDING,
    POLL_SECONDS,
    REJECTED,
    REVIEW_APPROVED,
    REVIEW_AWAITED,
    REVIEW_PAGE,
    REVIEW_REJECTED,
    REVIEW_REQUESTED,
    REVIEW_SKIPPED,
    ReviewAwaited,
    Reviewed,
    ReviewRejected,
    asked_for,
    renew,
    request,
    standing,
    wait,
)
from hyperloom.scheduling.root_shares import RootShares, ShareSources, root_shares
from hyperloom.session.requests import SessionChecks, SessionTests
from hyperloom.scheduling.resumption import (
    ResumeDeadline,
    baseline_decided,
    baseline_is_here,
    final_baseline_is_here,
)
from hyperloom.scheduling.roster import QUOTA_POLICY_VERSION, Roster, final_quota
from hyperloom.session.settings import RunSettings
from hyperloom.scheduling.stops import (
    HANDED_OVER_REASONS,
    TOOLBOX_CLOSE_SECONDS,
    SessionStopper,
    SessionStopReason,
    StopReport,
    StopSignals,
)
from hyperloom.scheduling.session_types import (
    SessionHost,
    SessionOutcome,
    SessionServices,
)
from hyperloom.scheduling.similarity import OwnChanges
from hyperloom.scheduling.widening import Widening
from hyperloom.specialist.agent_onboarding import AttemptFailed
from hyperloom.specialist.agent_spec import ROOT_PROFILE_SOURCE
from hyperloom.specialist.component_agent import REVIEW_HOST, REVIEW_OFF, SplitFailed
from hyperloom.specialist.prompts import prompt_versions

if TYPE_CHECKING:
    from hyperloom.specialist.dossier_pass import DossierOutcome, DossierStart
    from hyperloom.specialist.map_session import MapCalls

logger = logging.getLogger(__name__)

SCHEDULER_WRITER = "scheduler"
INTEGRATOR_WRITER = "integrator"
POLICY_VERSIONS = {
    "quota": QUOTA_POLICY_VERSION,
    "scheduling": policy_version(SCHEDULING_POLICY),
}
#: The ``policy_versions`` key of the judge prompt's version (:func:`~hyperloom.scheduling.judge.judge_prompt_version`).
JUDGE_PROMPT_KEY = "judge_prompt"
#: The ``policy_versions`` key of the RSI lesson pool's digest as the specialists' recall read it, empty for no pool:
#: two sessions of one build that were shown different past lessons differ here.
LESSONS_KEY = "lessons"
#: Seconds in a minute, the unit of the agents' time options.
MINUTE = 60.0
CUT_SHORT = "CLOSE was cut short after a stop signal"
CONC_SWEEP = "conc_sweep"
#: Why FINAL over a session that ended before its baseline was recorded chose nothing.
NO_BASELINE = "no candidate: the session ended before PRELUDE recorded its baseline, so FINAL had nothing to validate"
#: Why a session that was to stop after its map kept none.
NO_AGENT_TO_MAP = "no map: no agent named is a component agent whose directions could be mapped"
NO_MAP = "no map: the dossier pass set none and none could be generated from the root's shares"


class Session(SessionPhases):
    """Wires one session's scheduler, integrator and blackboard handles onto the peers ``peer_factory`` builds."""

    _components: dict[int, Path] | None = None

    def __init__(
        self,
        settings: RunSettings,
        peer_factory: PeerFactory,
        host: SessionHost,
        services: SessionServices,
        *,
        test_points: int = 1,
    ) -> None:
        self._settings = settings
        self._test_points = test_points
        self._layout, self._processes, self._clock = host.layout, host.processes, host.clock
        self._leg = LegWatch(host.layout, host.clock, host.hand_off)
        self._stopped_in_leg = False
        self._open_records()
        desk = ForkDesk(self._roster, self._decisions, self._clock)
        self._desk = desk
        self._prelude: PreludeResult | None = None
        self._map_shares: tuple[RootShares | None] | None = None
        self._pass_cut = False
        self._explore_end = math.inf
        peers = peer_factory(self._peer_setup(desk))
        context = SchedulerContext(
            self._layout,
            self._roster,
            self._blackboard,
            self._decisions,
            self._processes,
            self._clock,
            desk,
            peers.reserved,
            peers.places or HomeOnly(),
        )
        self._toolbox = peers.toolbox
        self._dossier_pass, self._warm = peers.dossier_pass, peers.warm_start
        self._briefs = peers.briefs
        self._base_image_digest = peers.base_image_digest
        tests = SessionTests(peers.toolbox, self._clock)
        self._tests = tests
        checks = SessionChecks(tests, peers.gate, peers.regression)
        self._node_baseline = NodeBaseline(checks, peers.repo, self._decisions, peers.toolbox.measured_on)
        self._metric = settings.workload.metric
        self._budget_seconds = budget_seconds(settings.max_hours)
        self._score_with_defaults()
        self._context = context
        self._repo = peers.repo
        self._recipe_kb = services.recipe_kb
        self._lifecycle, self._dev_leases = peers.lifecycle, peers.dev_leases
        self._branches = BranchControl(context, peers.lifecycle, peers.toolbox, peers.repo, peers.briefs)
        self._stopper = SessionStopper(context, self._branches, peers.toolbox, peers.mcp)
        self._integrator = self._build_integrator(peers.repo, checks, services)
        profiler = IntegrationProfiler(
            peers.toolbox, tests, self._blackboard, self._clock, scheduled=settings.workload.scheduler_profiles
        )
        self._prelude = self._build_prelude(peers, tests, profiler, services)
        self._open_llm_roles(services)
        self._own_changes = OwnChanges(peers.repo, self._roster)
        self._events = SessionEvents(self._blackboard, self._decisions, profiler, peers.toolbox, settings.workload)
        self._selector = FinalSelector.of_session(checks, settings, self._layout, peers.toolbox.measured_on)
        self._signals = StopSignals()
        self._in_final = False
        self._agent_isolation: LaunchIsolation | None = peers.isolation
        # The budget and hard stop the session's deadline is read from, which a person's review moves by its length
        # (_extend); while the review is pending the deadline does not pass.
        self._budget: SessionBudget | None = None
        self._hard_stop: HardStop | None = None
        self._reviewing = False

    def _open_records(self) -> None:
        layout, clock = self._layout, self._clock
        self._blackboard = LocalBlackboard(layout.blackboard, Writer(Role.SCHEDULER, SCHEDULER_WRITER), clock=clock.now)
        self._roster = Roster(self._settings.caps, layout.roster, clock)
        self._decisions = DecisionLog(layout.decisions, clock)
        self._blobs = LocalBlobStore(layout.blobs)

    def _peer_setup(self, desk: ForkDesk) -> PeerSetup:
        layout, settings = self._layout, self._settings
        maps = self._map_calls() if settings.agents else None
        return PeerSetup(
            layout,
            settings.workload,
            desk,
            self._processes,
            self._blobs,
            self._reference_dirs(),
            settings.dev_leases,
            settings.agents,
            settings.reference_script,
            settings.agent_pack,
            settings.agent_launch,
            settings.agent_port,
            "" if self._roster.rounds.opened else settings.agent_dossier,  # it goes with the first round's map
            # The session's review stands in for each component agent's own; without one, nobody's does.
            REVIEW_HOST if settings.review_gate else REVIEW_OFF,
            maps,
            settings.agent_share_minutes,
            settings.inferencex_commit,
            settings.agentx_early_stop,
            test_points=self._test_points,
            pin_server_args=settings.pin_server_args,
            source_changes=settings.source_changes,
        )

    def _map_calls(self) -> MapCalls:
        from hyperloom.specialist.map_session import MapCalls

        return MapCalls(self._map_start, self._map_split, lambda: self._passes.dossier())

    def _score_with_defaults(self) -> None:
        """Score with the defaults for the session's budget, against the trees archived by every other session."""

        self._policy = FrontierPolicy.for_budget(self._metric, self._budget_seconds)
        # A session is not evidence about itself: a run over a directory whose CLOSE already archived its tree would
        # otherwise set its stall bar and history against that tree.
        self._history = tuple(tree for tree in archived_history() if tree.session_id != self._layout.session_id)

    def _build_prelude(
        self, peers: Peers, tests: SessionTests, profiler: IntegrationProfiler, services: SessionServices
    ) -> Prelude:
        """PRELUDE on the peers' repository, gate and toolbox: it opens the integration branch, replays the champion
        recipe on it and profiles the root, warm-started from the Recipe KB when the session has one."""

        warm_start = None if services.recipe_kb is None else WarmStartSource(services.recipe_kb, self._blobs)
        prelude_services = PreludeServices(
            peers.repo,
            peers.gate,
            tests,
            peers.toolbox,
            self._open_integration,
            self._integrator.replay_champion,
            profiler.profile_root,
            session_quality_reference(self._layout.toolbox, self._settings.workload),
        )
        source_changes = self._settings.source_changes
        return Prelude(self._context, prelude_services, warm_start=warm_start, source_changes=source_changes)

    def _build_integrator(self, repo: ExperimentRepo, checks: SessionChecks, services: SessionServices) -> Integrator:
        """The integrator, writing as itself to the blackboard and the merge log, with the LLM patch resolver whose
        spend the scheduler records and the option inventory the peers laid in the toolbox directory, when they
        laid one."""

        merger = LocalBlackboard(
            self._layout.blackboard, Writer(Role.INTEGRATOR, INTEGRATOR_WRITER), clock=self._clock.now
        )
        resolver = LlmPatchResolver(
            recorded(services.resolver_completion, self._blackboard, UsageSource.RESOLVER),
            repo,
            services.resolver_model,
        )
        records = MergeRecords(merger, DecisionLog(self._layout.merges, self._clock))
        integrator = BundlingIntegrator if self._settings.workload.bundles_merges else Integrator
        built = integrator(records, repo, checks, resolver, self._clock)
        laid = inventory_path(self._layout.toolbox)
        if laid is not None:
            built.options = read_inventory(laid)
        return built

    def _open_llm_roles(self, services: SessionServices) -> None:
        """The judge, recording its spend on the blackboard."""

        judge = recorded(services.judge_completion, self._blackboard, UsageSource.JUDGE)
        self._judge = Judge(judge, self._layout.judge, self._clock)

    async def run(self) -> SessionOutcome:
        """Run every phase and CLOSE; an unhandled error propagates once CLOSE has run.

        The scheduler records itself before the first phase, so the directory says the session is running from the
        start and a recovery over it is refused while it is. How the peers isolate the agents and tests
        they launch goes into the manifest and the report. The reference material the run was given is copied in before
        the manifest, so the manifest the session writes describes a directory that already holds it.
        """

        budget = SessionBudget.from_hours(self._settings.max_hours, self._clock.now())
        self._processes.record_scheduler()
        await asyncio.to_thread(copy_references, self._settings.references, self._layout.reference)
        self._write_manifest(budget, await asyncio.to_thread(code_version))
        hard_stop = HardStop(budget, self._clock, self._leg.hand_off)
        aborted = SessionOutcome(SessionStopReason.ABORTED, None, None, "")
        return await self._run_and_close(self._phases(budget), aborted, budget, hard_stop)

    async def finish(self, ended: SessionStopReason) -> SessionOutcome:
        """Run FINAL and CLOSE over the directory a session that ended for ``ended`` before FINAL left behind, and
        report as that session would have; the manifest and the blackboard that session wrote are this one's input, so
        this opens no session of its own and only its report and breakdown are written again, and the manifest,
        which names the Claw session this leg runs under (:meth:`_write_leg_manifest`). It ends for
        ``ended`` however FINAL goes: the session did not run its course, and a FINAL run after the fact does not
        make it so.

        The candidates are read before anything else happens, so a session FINAL cannot run over is refused without a
        stop or a report being written. A FINAL that runs records the scheduler next, as :meth:`run` does, so the
        directory says the session runs again while it does. A session that ended before PRELUDE recorded its baseline
        has no candidate: its unfinished tests are withdrawn and CLOSE reports :data:`NO_BASELINE` (:meth:`_no_final`).
        The budget is already spent, which is the state the normal path is in when FINAL overruns the deadline: FINAL
        is unbounded and CLOSE gets one CLOSE grace from its end. The report says how that session's agents were
        isolated, as its manifest recorded.

        FINAL reads every candidate's gain over the session's latest baseline. A session whose tests run on this
        machine's cards is therefore asked where that baseline was measured, as a resume is and as early
        (:func:`~hyperloom.scheduling.resumption.final_baseline_is_here`): on another node than this one, the node
        the session started on included once a later leg measured the baseline elsewhere, the root and the integration
        head are measured again here before FINAL (:meth:`_final_phases`).

        The session's flow is told of this FINAL where it stands at FINAL, its EXPLORE over, and in a leg that is told
        its time wherever it stands: the FINAL run here is that block's job, and one that ran to its end ends the
        round there (:meth:`_final_of_a_finish`), so a run that takes the session up afterwards explores again and
        does not run FINAL a second time over the same candidates.
        """

        landed = await asyncio.to_thread(baseline_decided, self._layout)
        candidates = await self._final_candidates() if landed else None
        here = candidates is None or await asyncio.to_thread(
            final_baseline_is_here, self._layout, self._toolbox.measured_on
        )
        if candidates is not None:
            self._processes.record_scheduler()
        manifest = read_manifest(self._layout.manifest)
        self._agent_isolation = manifest.agent_isolation
        self._write_leg_manifest(manifest)
        total = budget_seconds(self._settings.max_hours)
        budget = SessionBudget(self._clock.now() - total, total)
        self._in_final = self._final_alone = True
        hard_stop = HardStop(budget, self._clock, self._leg.hand_off)
        ending = SessionOutcome(ended, None, None, "")
        work = self._no_final(ended) if candidates is None else self._final_phases(candidates, ended, here)
        return await self._run_and_close(work, ending, budget, hard_stop)

    async def conc_sweep(self, plan: SweepPlan, deadline_unix: float | None = None) -> dict[str, Any]:
        """Sweep the closed session's root, and the commit FINAL chose where ``plan`` names one, over ``plan``'s points
        on this session's toolbox, which takes up and withdraws what an earlier run left in its log first; a stop signal
        ends the sweep, and the toolbox is released however it ends. ``deadline_unix`` is read against the session's
        clock."""

        baseline = await self._blackboard.baseline()
        longest = longest_root_test_seconds(await self._blackboard.snapshot()) or 0.0
        sweep = ConcSweep(
            plan,
            baseline.root_commit,
            self._layout,
            self._settings.workload,
            self._tests,
            sweep_tests_at_once(self._settings),
            longest,
            deadline_unix,
            now=self._clock.now,
        )
        self._signals.install()
        try:
            await self._toolbox.start()
            await self._toolbox.withdraw_all(CONC_SWEEP)
            await self._toolbox.set_policy(final_quota(self._settings.caps))
            return await sweep.run(self._signals.wait())
        finally:
            self._signals.uninstall()
            await self._stopper.release(TOOLBOX_CLOSE_SECONDS)

    async def resume(self, ended: SessionStopReason, deadline: ResumeDeadline) -> SessionOutcome:
        """Continue the session an earlier run left here, which ended for ``ended`` before FINAL, from where its flow
        stands (:mod:`.phases`): with EXPLORE, FINAL and CLOSE and no PRELUDE (:meth:`Prelude.landed`), or with FINAL
        and CLOSE when EXPLORE had ended; up to ``deadline``, which the manifest keeps: the caller
        decides whether the time the session was down is given back and ``--extend-hours`` added
        (:func:`~hyperloom.scheduling.resumption.resume_deadline`). That run's tests are withdrawn and its open branches
        stopped, the roster and the integration branch open again, and EXPLORE opens new branches on the integration
        head.

        A session whose tests run on this machine's cards is first held to what its baseline was measured on
        (:func:`~hyperloom.scheduling.resumption.baseline_is_here`), before anything is written: on another node of
        the same kind it measures its root and its integration head again before EXPLORE (:meth:`_baseline_here`).

        Raises:
            ResumeRefused: The baseline was measured in another image, on another count of cards or from another base
                launch than this run's. Nothing was written and nothing started: the session is as it was left.
        """

        here = await asyncio.to_thread(baseline_is_here, self._layout, self._toolbox.measured_on)
        budget = self._resumed_budget(ended, deadline)
        self._processes.record_scheduler()
        hard_stop = HardStop(budget, self._clock, self._leg.hand_off)
        aborted = SessionOutcome(SessionStopReason.ABORTED, None, None, "")
        return await self._run_and_close(self._taken_up(budget, ended, here), aborted, budget, hard_stop)

    def _resumed_budget(self, ended: SessionStopReason, deadline: ResumeDeadline) -> SessionBudget:
        """The session's budget up to ``deadline``, written to the manifest and recorded as a ``resume`` phase with the
        time the session was down and the seconds ``--extend-hours`` added."""

        manifest = read_manifest(self._layout.manifest)
        downtime = downtime_until(self._layout.decisions, self._clock.now())
        self._write_leg_manifest(replace(manifest, deadline=deadline.until))
        self._phase(
            "resume",
            ended=ended.value,
            downtime_seconds=downtime,
            extended_seconds=deadline.extended_seconds,
            deadline=deadline.until,
        )
        return SessionBudget(manifest.started_at, deadline.until - manifest.started_at)

    def _write_leg_manifest(self, manifest: SessionManifest) -> None:
        """Write ``manifest`` for the leg this process runs over the session, a ``run --resume`` or a ``final-only``,
        naming the Claw session that leg runs under (:func:`leg_claw_session_id`), the recorded one when it is given
        none, and the RSI archive the leg uses (:func:`named_archive`). A leg that relabels the session, a
        ``final-only`` over a closed one included, logs the old and the new id."""

        claw = leg_claw_session_id(manifest.claw_session_id, os.environ)
        if claw != manifest.claw_session_id:
            logger.info("the session's Claw session id changes from %s to %s", manifest.claw_session_id, claw)
        replace(manifest, claw_session_id=claw, rsi_archive=named_archive(os.environ)).write(self._layout.manifest)

    async def _run_and_close(
        self, work: Awaitable[SessionOutcome], ending: SessionOutcome, budget: SessionBudget, hard_stop: HardStop
    ) -> SessionOutcome:
        """Run ``work``, then CLOSE whatever became of it; ``ending`` is how the session ends when ``work`` raises
        instead of reporting an outcome of its own.

        A close an earlier run booked in the session's flow is withdrawn first: this run goes on from it, and the
        session is closed again once this run's CLOSE has written its report
        (:func:`~hyperloom.scheduling.session_flow.withdraw_closed`)."""

        self._signals.install()
        try:
            session_flow.withdraw_closed(self._layout.flow)
            ending = await self._until_stopped(work, budget, hard_stop)
        except BaseException as exc:
            ending = replace(ending, error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            try:
                ending = await self._close(ending, hard_stop)
            finally:
                self._signals.uninstall()
        return ending

    async def _until_stopped(
        self, work: Awaitable[SessionOutcome], budget: SessionBudget, hard_stop: HardStop
    ) -> SessionOutcome:
        self._budget, self._hard_stop = budget, hard_stop
        phases = asyncio.ensure_future(work)
        signal = asyncio.ensure_future(self._signals.wait())
        deadline = asyncio.ensure_future(self._past_deadline())
        leg = asyncio.ensure_future(self._leg.over(budget.close_grace_seconds))
        alive = asyncio.ensure_future(self._alive())
        try:
            await asyncio.wait({phases, signal, deadline, leg}, return_when=asyncio.FIRST_COMPLETED)
            if self._in_final:
                await asyncio.wait({phases, signal, leg}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            signal.cancel()
            deadline.cancel()
            leg.cancel()
            alive.cancel()
        if self._in_final:
            hard_stop.follow_final()
        if phases.done():
            return phases.result()
        if self._signals.received is not None:
            ending = SessionOutcome(SessionStopReason.SIGNAL, None, None, f"stopped by signal {self._signals.received}")
            hard_stop.bring_forward()
            # A later leg can take up what could be handed over: this leg's CLOSE then leaves the knowledge steps.
            self._stopped_in_leg = math.isfinite(self._leg.hand_off) and not await self._leg.nothing_to_hand_over()
        elif leg.done() and (self._in_final or not deadline.done()):
            error = await self._leg.nothing_to_hand_over() or await self._no_headway()
            ending = SessionOutcome(SessionStopReason.LEG_TIME_EXHAUSTED, None, None, error)
            hard_stop.bring_forward()
        else:
            ending = SessionOutcome(
                SessionStopReason.TIME_EXHAUSTED, None, None, "the session deadline passed before FINAL"
            )
        await self._unwind(phases, hard_stop.at)
        return ending

    async def _past_deadline(self) -> None:
        """Return once the session's deadline passes: its budget's, never while a person's review is pending, and
        later once the review moved it (:meth:`_extend`)."""

        while self._budget is not None:
            left = self._budget.remaining(self._clock.now())
            if left <= 0 and not self._reviewing:
                return
            await self._clock.sleep(left if left > 0 else POLL_SECONDS)

    async def _alive(self) -> None:
        """Write the session's clock beside its decision log, again and again while its phases run. A run that takes
        the session up after a kill reckons the time it was down from there, and not from a last decision that may
        be minutes old (:func:`~hyperloom.scheduling.decisions.downtime_until`).

        Nothing is written while the session waits for a person's review of its agent map. That pause does not count
        against the session's time, and the session gives it back to itself only when the wait ends: one killed
        while it waits is then down, by that reckoning, from the moment it asked, and the pause is not lost."""

        while True:
            if not self._reviewing:
                with contextlib.suppress(OSError):
                    await asyncio.to_thread(note_alive, self._layout.decisions, self._clock.now())
            await self._clock.sleep(ALIVE_SECONDS)

    def _extend(self, seconds: float) -> None:
        """Move the session's deadline and its hard stop ``seconds`` later: the time it paused for a person's review,
        which does not count against ``--max-hours``."""

        if self._budget is None or seconds <= 0:
            return
        self._budget = replace(self._budget, total_seconds=self._budget.total_seconds + seconds)
        if self._hard_stop is not None:
            self._hard_stop.extend(seconds)

    async def _unwind(self, phases: asyncio.Future[SessionOutcome], until: float) -> None:
        """Cancel the phases and give them until ``until`` (clock seconds), or a second signal, to unwind.

        CLOSE withdraws every test and kills every registered process, so it covers whatever they did not finish.
        """

        phases.cancel()
        timer = asyncio.ensure_future(self._clock.sleep(until - self._clock.now()))
        cut = asyncio.ensure_future(self._signals.wait_second())
        racing: set[asyncio.Future[Any]] = {phases, timer, cut}
        try:
            await asyncio.wait(racing, return_when=asyncio.FIRST_COMPLETED)
        finally:
            timer.cancel()
            cut.cancel()
        if not phases.done():
            logger.error("the cancelled phases did not unwind in time; CLOSE goes ahead without them")
        elif not phases.cancelled():
            phases.result()

    async def _record_versions(self) -> None:
        """The policy versions the session runs, once PRELUDE settled its lessons: in the manifest, and with the
        prompts' versions in the session's fingerprint on the blackboard."""

        manifest = read_manifest(self._layout.manifest)
        replace(manifest, policy_versions=self._policy_versions()).write(self._layout.manifest)
        await self._blackboard.write_manifest_fingerprint(
            ManifestFingerprint(
                activity=self._layout.session_id,
                prompt_versions=prompt_versions(),
                policy_versions=self._policy_versions(),
            )
        )

    async def _agent_branches(self, prelude: PreludeResult) -> AgentBranches:
        """The agents whose branches EXPLORE opens at once, each one's share of the directions (:mod:`agent_plans`),
        and the component agents a mapping branch maps for (:mod:`~hyperloom.specialist.map_session`).

        With the user's map, every agent opens on its share of it, after a person reviewed it when the review is on.
        Without one, two or more component agents, or one under the review, wait for a mapping branch, which EXPLORE
        opens beside the others: its map is the dossier pass's, else one generated from the root's shares, and is
        reviewed, split and handed out as share branches (:meth:`_map_split`), so no other branch waits for it. Fewer
        component agents map their own directions and open at once. A further map round starts on its mapping branch,
        whatever the first one started on (:mod:`.map_rounds`). Raises
        :class:`~hyperloom.scheduling.review.ReviewRejected` when the person rejects the user's map."""

        settings, work, further = self._settings, self._layout.agent_plans, self._roster.rounds.opened > 0
        if settings.agents and not settings.review_gate:
            self._decisions.record(Decision(DecisionKind.PRELUDE, REVIEW_SKIPPED, INTEGRATION_BRANCH, {}))
        if not settings.agents or (settings.agent_directions and not further):
            plans = await self._given_shares()
            await self._hand_map(settings.agent_directions, plans)
            return AgentBranches(settings.agents, plans)
        adapted = await self._component_agents()
        if not adapted or (len(adapted) < GENERATED_FOR and not settings.review_gate and not further):
            return AgentBranches(settings.agents, await agent_plans(settings.agents, "", work))
        others = tuple(agent for index, agent in enumerate(settings.agents) if index not in adapted)
        return AgentBranches(others, ("",) * len(others), tuple(settings.agents[index] for index in sorted(adapted)))

    async def _map_start(self, source: str, start_commit: str, deadline: float) -> DossierStart | None:
        """The dossier pass a mapping branch runs on the agent ``source`` at ``start_commit``, by ``deadline`` or
        sooner by ``--agent-dossier-minutes``, with the root's shares as its profile; ``None`` with no minutes for it,
        and while the pass an earlier run ended stands with its map still to hand out (:mod:`.made_map`)."""

        from hyperloom.specialist.dossier_pass import DossierStart

        kept = self._passes.kept()
        if kept is not None:
            detail = {"pass": kept.reason, "map": str(kept.map or ""), "dossier": str(kept.dossier or "")}
            self._decisions.record(Decision(DecisionKind.SHARE, DOSSIER_KEPT, INTEGRATION_BRANCH, detail))
            return None
        minutes = self._settings.agent_dossier_minutes
        shares = None if self._prelude is None else await self._mapped_shares(self._prelude)
        if minutes <= 0:
            self._decisions.record(
                Decision(DecisionKind.SHARE, DOSSIER_SKIPPED, INTEGRATION_BRANCH, {"minutes": minutes})
            )
            return None
        given = (None, ROOT_PROFILE_SOURCE) if shares is None else (shares.shares, shares.source)
        ends = self._clock.now() + minutes * MINUTE
        self._pass_cut = bool(deadline) and deadline < ends
        detail = {"source": source, "start_commit": start_commit, "minutes": minutes, "profile": given[1]}
        self._decisions.record(Decision(DecisionKind.SHARE, DOSSIER_STARTED, INTEGRATION_BRANCH, detail))
        return DossierStart(source, start_commit, min(ends, deadline) if deadline else ends, *given)

    async def _mapped_shares(self, prelude: PreludeResult) -> RootShares | None:
        """The root's shares a mapping branch maps and splits by, read once."""

        if self._map_shares is None:
            self._map_shares = (await self._root_shares(prelude),)
        return self._map_shares[0]

    async def _map_split(
        self, branch: str, start_commit: str, map_for: tuple[str, ...], outcome: DossierOutcome | None
    ) -> str:
        """Hand the map of the mapping branch ``branch`` out to the component agents ``map_for``: the pass's map, else
        one generated from the root's shares, reviewed by a person when the session's review is on, while the other
        branches go on; split into one share each; and asked of the fork desk as share branches cut at ``start_commit``.
        A rejected map opens none, and neither does a split too late for the shares to run one iteration of a component
        agent (:meth:`_too_late`), checked before the review and after it. What was done, for the branch log.

        How a pass ended is the session's from that moment (:meth:`_pass_made`), and the record says that its map was
        handed out once the shares are asked."""

        made = self._pass_made(branch, outcome)
        if late := await self._too_late(branch, map_for, "before the review"):
            return late
        shares = None if self._prelude is None else await self._mapped_shares(self._prelude)
        map_file = "" if made is None or made.map is None else str(made.map)
        if self._settings.review_gate:
            made_by = self._made_by(map_file)
            adapted = await self._component_agents()
            map_file = map_file or (await self._generated(adapted, shares) if adapted else "")
            dossier = None if made is None else made.dossier
            if outcome is not None and outcome.map is None and self._pass_cut:
                self._passes.note_pass(outcome)
            try:
                await self._review(Path(map_file) if map_file else None, dossier, made_by, branch=branch)
            except ReviewRejected as exc:
                return f"the map was rejected at its review ({exc}); no share branch opens"
            if late := await self._too_late(branch, map_for, "after the review"):
                return late
        work = self._round_plans
        given = () if shares is None else (shares.shares, shares.source)
        plans = await agent_plans(map_for, map_file, work, *given)
        await self._hand_map(map_file, plans)
        answers = []
        for place, (agent, plan) in enumerate(zip(map_for, plans)):
            admission = await self._desk.admit_share(ShareRequest(branch, start_commit, agent, plan))
            answers.append(f"{admission.branch or admission.reason} ({admission.status.value})")
            # whose share it is and its plan, for the run that takes the session up (agent_lines)
            agent_lines.note_share(work / WARM_DIR, admission.branch, place, plan)
        self._passes.note_split()
        split = "split" if any(plans) else "not split, each component agent maps its own"
        return f"{len(map_for)} share branches asked, the map {split}: {', '.join(answers)}"

    def _pass_made(self, branch: str, outcome: DossierOutcome | None) -> DossierOutcome | PassEnded | None:
        """What the mapping branch ``branch`` hands out: the ``outcome`` of the pass it ran, recorded as the session's
        (:mod:`.made_map`), or, when it ran none, what the pass of an earlier run left. A pass that EXPLORE's end cut
        below its allowance and that set no map made nothing to keep: it leaves no record, and the run that takes
        the session up runs it again, unless a review of the map in its place is asked for (:meth:`_map_split`)."""

        if outcome is None:
            return self._passes.kept()
        ended = {"reason": outcome.reason, "map": str(outcome.map or ""), "dossier": str(outcome.dossier or "")}
        self._decisions.record(Decision(DecisionKind.SHARE, DOSSIER_ENDED, branch, ended))
        if outcome.map is not None or not self._pass_cut:
            self._passes.note_pass(outcome)
        return outcome

    @property
    def _passes(self) -> PassRecord:
        """The record of how the last dossier pass of the map round under way ended."""

        return PassRecord(self._round_plans / WARM_DIR, self._layout.root)

    @property
    def _round_plans(self) -> Path:
        """Where the map round under way keeps the map generated for it, the shares its map was split into and the
        record of its dossier pass: each further round in a directory of its own, so its map leaves alone the one a
        person decided on before it, and is asked about for itself."""

        return round_dir(self._layout.agent_plans, self._roster.rounds.opened)

    def _made_by(self, map_file: str) -> str:
        """What made the map a review shows, ``map_file`` when a dossier pass set one. A further round is named, so one
        that has no map to show is asked about for itself too."""

        made_by, further = MADE_BY_PASS if map_file else MADE_BY_SHARES, self._roster.rounds.opened
        return f"{made_by}, map round {1 + further}" if further else made_by

    async def _given_shares(self) -> tuple[str, ...]:
        """Each agent's share of the user's map, split once a person reviewed it when the review is on. A decision an
        earlier run read stands while the map is what it was then (:meth:`_ask_review`). ``""`` for each without a
        map."""

        settings = self._settings
        if settings.agent_directions and settings.review_gate and await self._component_agents():
            dossier = Path(settings.agent_dossier) if settings.agent_dossier else None
            await self._review(Path(settings.agent_directions), dossier, MADE_BY_USER)
        return await agent_plans(settings.agents, settings.agent_directions, self._layout.agent_plans)

    async def _first_shares(self) -> tuple[str, ...]:
        """Each agent's share of the session's directions as its first run split them, for an agent that a run
        taking the session up opens as at the session's start: the directions the session was given are split
        again, reviewed first when they were edited since their review (:meth:`_given_shares`); of a map a mapping branch made, each agent gets its recorded plan (:func:`agent_lines.first_shares`)."""

        settings = self._settings
        if settings.agent_directions and not self._roster.rounds.opened:
            return await self._given_shares()
        return await asyncio.to_thread(
            agent_lines.first_shares, self._round_plans, settings.agents, await self._component_agents()
        )

    async def _hand_map(self, map_file: str, plans: tuple[str, ...]) -> None:
        """Keep the map ``plans`` were split from on the blackboard (:mod:`agent_map`), for the open areas, the briefs,
        the menu and the judge to read: ``map_file``, or the one generated from the root's shares when it is ``""``;
        none when nothing was split."""

        if any(plans):
            given = Path(map_file) if map_file else self._round_plans / GENERATED_MAP
            await self._branches.record_map(SharedMap.read(given, plans))

    async def _too_late(self, branch: str, map_for: tuple[str, ...], step: str) -> str:
        """Why the shares of ``map_for`` do not open when each would now run less than ``--agent-share-minutes``
        before its cutoff, recorded as a ``SHARE`` decision of the mapping ``branch`` at ``step``; ``""`` when they
        may open."""

        need = self._settings.agent_share_minutes
        runway, _open_by = await self._share_time()
        minutes = runway / MINUTE
        if minutes >= need:
            return ""
        detail = {"step": step, "agents": len(map_for), "minutes": round(minutes, 1), "floor": need}
        self._decisions.record(Decision(DecisionKind.SHARE, SHARES_TOO_LATE, branch, detail))
        return (
            f"no share branch opens ({step}): each would run {minutes:.0f} min before its cutoff, under the"
            f" {need:g} one iteration of a component agent needs (--agent-share-minutes)"
        )

    async def _share_time(self, start_seconds: float = 0.0) -> tuple[float, float]:
        """How long an agent's branch opened now would run before its cutoff, as its agent reckons it by the session's
        tests so far, ``start_seconds`` after the branch opens, and about when that falls under
        ``--agent-share-minutes``."""

        from hyperloom.specialist.autonomous_session import CUTOFF_SECONDS, collection_margin, run_seconds

        records, ends = (await self._blackboard.snapshot()).records, self._explore_end - start_seconds
        runway = run_seconds(ends - self._clock.now(), records, CUTOFF_SECONDS)
        margin = collection_margin(records, CUTOFF_SECONDS)
        return runway, ends - margin - self._settings.agent_share_minutes * MINUTE

    async def _generated(self, adapted: dict[int, Path], shares: RootShares | None) -> str:
        """The map the first component agent generates from the root's ``shares``, for a person to review before it is
        split; ``""`` when there are none, or the agent cannot. A map a review was asked for is left as it is: the
        person edits that file, and the decision is about it."""

        generated = self._round_plans / GENERATED_MAP
        if asked_for(self._layout.review, generated):
            return str(generated)
        given = (None, ROOT_PROFILE_SOURCE) if shares is None else (shares.shares, shares.source)
        try:
            return str(await generated_map(adapted[min(adapted)], *given, self._round_plans))
        except SplitFailed as exc:
            logger.warning("no map could be generated for the review: %s", exc)
            return ""

    async def _review(self, map_file: Path | None, dossier: Path | None, made_by: str, *, branch: str = "") -> None:
        """Wait, holding no lease, until a person decides on ``map_file`` and ``dossier`` (:mod:`.review`). Before
        EXPLORE the session pauses: each step is a ``PRELUDE`` decision, the deadline does not pass while it waits and
        moves by the time paused (:meth:`_extend`). For the mapping ``branch`` in EXPLORE, only that branch waits, each
        step a ``SHARE`` decision of it, and the deadline stays: its page shows the clock (:meth:`_share_time`). Raises
        :class:`~hyperloom.scheduling.review.ReviewRejected` on a rejection, and
        :class:`~hyperloom.scheduling.review.ReviewAwaited` before EXPLORE in a leg that is told its time, which
        does not wait for a person (:meth:`_ask_review`)."""

        directory, began = self._layout.review, self._clock.now()
        kind, holder = (DecisionKind.SHARE, branch) if branch else (DecisionKind.PRELUDE, INTEGRATION_BRANCH)
        shown = Reviewed(map_file, dossier, made_by, in_leg=not branch and math.isfinite(self._leg.hand_off))
        if branch and math.isfinite(self._explore_end):
            _runway, open_by = await self._share_time()
            timed = open_by if self._settings.agent_share_minutes > 0 else None
            shown = replace(shown, explore_end=self._explore_end, open_by=timed)
        self._ask_review(shown, branch, began)
        self._reviewing = not branch
        try:
            decided = await wait(directory, self._clock.sleep)
        finally:
            self._reviewing = False
            if not branch:
                self._extend(self._clock.now() - began)
        detail = {key: decided.get(key) for key in ("by", "note", "changed", "decided_at_iso")}
        detail["paused_seconds"] = round(self._clock.now() - began, 1)
        rejected = decided.get("status") == REJECTED
        reason = REVIEW_REJECTED if rejected else REVIEW_APPROVED
        self._decisions.record(Decision(kind, reason, holder, detail))
        if rejected:
            raise ReviewRejected(f"rejected by {decided.get('by') or 'a person'}: {decided.get('note') or ''}")

    def _ask_review(self, shown: Reviewed, branch: str, began: float) -> None:
        """Ask a person for the review of what ``shown`` names. A review an earlier run of the session asked for
        the same map and dossier is not asked for again while it stands
        (:func:`~hyperloom.scheduling.review.standing`): its decision is the one this run reads, before EXPLORE and
        for a mapping ``branch`` that hands out the map an earlier run made. A mapping branch's review that is still
        pending is asked for anew, since its page carries the clock of the run that asked
        (:func:`~hyperloom.scheduling.review.renew`). In a leg that is told its time the session does not wait before
        EXPLORE: with no decision yet, it raises :class:`~hyperloom.scheduling.review.ReviewAwaited`, and the session
        is handed over."""

        directory = self._layout.review
        kind, holder = (DecisionKind.SHARE, branch) if branch else (DecisionKind.PRELUDE, INTEGRATION_BRANCH)
        page = str(directory / REVIEW_PAGE)
        state, renewed = standing(directory, shown), None
        if branch and (state is None or state.get("status") == PENDING):
            renewed = renew(directory, self._layout.root, shown, began)
            # A person may have decided since the state was read: that decision is not asked over.
            state = renewed or standing(directory, shown)
        if state is None:
            state = renewed = request(directory, self._layout.root, shown, began)
        if renewed is not None:
            asked = {"page": page, "map": state["map"], "dossier": state["dossier"]}
            self._decisions.record(Decision(kind, REVIEW_REQUESTED, holder, asked))
        if state.get("status") != PENDING:
            return
        if shown.in_leg:
            self._decisions.record(Decision(kind, REVIEW_AWAITED, holder, {"page": page}))
            raise ReviewAwaited(f"no person has decided on the agent map yet: read {page}")
        logger.warning("waiting for a person's review of the agent map: read %s", page)

    async def _stop_after_map(self, prelude: PreludeResult) -> SessionOutcome:
        """End the session before EXPLORE once its component agents' directions are mapped, for one component agent too:
        the map of the dossier pass of the first, else one generated from the root's shares, kept with the pass's
        dossier in ``MB-agent-map`` for a person to review (:func:`keep_map`). Without either, the session ends with why
        as its error."""

        adapted = await self._component_agents()
        if not adapted:
            return SessionOutcome(SessionStopReason.MAPPED, None, None, NO_AGENT_TO_MAP)
        first = min(adapted)
        source, start_commit = self._settings.agents[first], prelude.start_commit
        shares = await self._root_shares(prelude)
        outcome = await self._dossier_map(source, start_commit, shares)
        passed = "no dossier pass ran" if outcome is None else outcome.reason
        made = {"conc": self._settings.workload.conc, "source": source, "start_commit": start_commit, "pass": passed}
        if outcome is not None and outcome.map is not None:
            kept = keep_map(self._layout.agent_map, outcome.map, outcome.dossier, {**made, "made_by": MADE_BY_PASS})
        else:
            given = (None, ROOT_PROFILE_SOURCE) if shares is None else (shares.shares, shares.source)
            try:
                generated = await generated_map(adapted[first], *given, self._layout.agent_plans)
            except SplitFailed as exc:
                return SessionOutcome(SessionStopReason.MAPPED, None, None, f"{NO_MAP}: {passed}; {exc}")
            dossier = None if outcome is None else outcome.dossier
            kept = keep_map(self._layout.agent_map, generated, dossier, {**made, "made_by": MADE_BY_SHARES})
        self._decisions.record(Decision(DecisionKind.PRELUDE, MAP_KEPT, INTEGRATION_BRANCH, {"summary": str(kept)}))
        return SessionOutcome(SessionStopReason.MAPPED, None, None, "")

    async def _root_shares(self, prelude: PreludeResult) -> RootShares | None:
        """The root's op shares, waited for, recorded as a ``PRELUDE`` decision; ``None`` when it has none."""

        sources = ShareSources(self._blackboard, self._toolbox, self._clock)
        read = await root_shares(sources, prelude.root_commit, prelude.root_profile_job)
        self._decisions.record(Decision(DecisionKind.PRELUDE, ROOT_SHARES_READ, INTEGRATION_BRANCH, read.detail))
        return read.shares

    async def _component_agents(self) -> dict[int, Path]:
        """Identify the run's component agents once for planning, admission and distribution."""

        if self._components is not None:
            return self._components
        try:
            self._components = await component_agents(self._settings.agents, self._layout.agent_plans)
        except (AttemptFailed, OSError) as exc:
            detail = {"error": str(exc)}
            self._decisions.record(Decision(DecisionKind.PRELUDE, AGENT_SOURCES_UNREAD, INTEGRATION_BRANCH, detail))
            return {}
        return self._components

    async def _map_rounds(self) -> MapRounds:
        """How many map rounds the session's component agents run, and what a further one takes: the agents it maps
        for, the time of its dossier pass and the least a share must have left. A session of one round, which is
        every session that is not given more, asks for no agent."""

        settings = self._settings
        if settings.map_rounds <= 1:
            return MapRounds()
        adapted = await self._component_agents()
        agents = tuple(settings.agents[index] for index in sorted(adapted))
        if not agents:
            logger.warning("--max-rounds opens no further map round: no agent of the session is a component agent")
        dossier, share = settings.agent_dossier_minutes * MINUTE, settings.agent_share_minutes * MINUTE
        return MapRounds(settings.map_rounds, agents, dossier, share)

    async def _dossier_map(self, source: str, start_commit: str, shares: RootShares | None) -> DossierOutcome | None:
        """How the dossier pass of the component agent ``source`` on ``start_commit``, given ``shares`` as its profile,
        ended; ``None`` when none ran (no runner, or no minutes for it). Each step is a ``PRELUDE`` decision."""

        from hyperloom.specialist.dossier_pass import DossierStart

        minutes = self._settings.agent_dossier_minutes
        if self._dossier_pass is None or minutes <= 0:
            detail = {"minutes": minutes, "runner": self._dossier_pass is not None}
            self._decisions.record(Decision(DecisionKind.PRELUDE, DOSSIER_SKIPPED, INTEGRATION_BRANCH, detail))
            return None
        given = (None, ROOT_PROFILE_SOURCE) if shares is None else (shares.shares, shares.source)
        start = DossierStart(source, start_commit, self._clock.now() + minutes * MINUTE, *given)
        detail = {"source": source, "start_commit": start_commit, "minutes": minutes, "profile": given[1]}
        self._decisions.record(Decision(DecisionKind.PRELUDE, DOSSIER_STARTED, INTEGRATION_BRANCH, detail))
        outcome = await self._dossier_pass(start)
        ended = {"reason": outcome.reason, "map": str(outcome.map or ""), "dossier": str(outcome.dossier or "")}
        self._decisions.record(Decision(DecisionKind.PRELUDE, DOSSIER_ENDED, INTEGRATION_BRANCH, ended))
        return outcome

    async def _final_phases(self, candidates: FinalCandidates, ended: SessionStopReason, here: bool) -> SessionOutcome:
        """FINAL alone over ``candidates``, inside the phases coroutine, so a failure still goes through CLOSE and
        leaves a report. The dead session's unfinished tests belong to branches that are over: they are withdrawn
        (:meth:`_take_up`), so the quota admits FINAL's validation alone.

        Unless the latest baseline is this node's (``here``), it is measured here first, under that same quota, whose
        one branch its tests are; FINAL then runs over the candidates as they stand after it, the integration head
        with the value this node recorded. A baseline that could not be measured leaves no FINAL: the run ends as the
        session ended, with the error, and the session is open to another ``final-only`` or a resume.
        """

        await self._take_up(ended)
        await self._toolbox.set_policy(final_quota(self._settings.caps))
        if not here:
            failed = await self._baseline_here()
            if failed is not None:
                return replace(failed, stop_reason=ended)
            candidates = await self._final_candidates()
        return await self._final_of_a_finish(candidates, ended)

    async def _no_final(self, ended: SessionStopReason) -> SessionOutcome:
        """No FINAL over a session that recorded no baseline: its unfinished tests, a measurement still running
        included, are withdrawn (:meth:`_take_up`), so CLOSE ends their sandboxes instead of leaving them to hold the
        cards until they time out."""

        await self._take_up(ended)
        self._decisions.record(Decision(DecisionKind.FINAL, NO_BASELINE, detail={"chosen": None}))
        return SessionOutcome(ended, None, None, NO_BASELINE)

    async def _take_up(self, ended: SessionStopReason) -> None:
        """Start the toolbox, which takes up an earlier run's unfinished tests from its log, and withdraw them."""

        await self._toolbox.start()
        await self._toolbox.withdraw_all(ended.value)

    def _policy_versions(self) -> dict[str, str]:
        learnings = self._briefs.learnings
        return {
            **POLICY_VERSIONS,
            JUDGE_PROMPT_KEY: judge_prompt_version(self._settings.workload.kind),
            GRACE_KEY: str(GRACE_TESTS),
            LESSONS_KEY: learnings.past_revision() if learnings is not None else "",
        }

    def _scoring(self) -> FrontierScoring:
        return FrontierScoring(self._blackboard, self._policy, self._history)

    def _explorer(self) -> Explorer:
        scoring = self._scoring()
        steering = Steering(
            self._judge,
            scoring,
            Widening(self._toolbox, scoring.policy),
            self._own_changes,
            self._events,
            self._lifecycle,
            self._toolbox,
            self._dev_leases,
            self._settings.workload,
        )
        return Explorer(self._context, self._branches, self._integrator, steering, self._stopper)

    def _closer(self) -> Closer:
        sources = ExportSources(
            self._blackboard,
            self._repo,
            self._blobs,
            self._briefs.warm,
            _checkpoint_scope(self._settings),
            self._stopped_in_leg,
        )
        closing = SessionExports(self._layout, sources, self._metric, self._budget_seconds, self._recipe_kb)
        return Closer(self._layout, self._stopper, closing, self._clock, self._agent_isolation)

    async def _open_integration(self, root: str) -> None:
        """Put the integration branch at ``root`` on the roster with its workload's K, which the toolbox is then given."""

        self._roster.add_integration(root, k=self._settings.workload.integration_k)
        await self._branches.push_quota()

    def _reference_dirs(self) -> dict[str, Path]:
        return {source.name: self._layout.reference / source.name for source in self._settings.references}

    def _reference_leads(self, profile: SessionProfile) -> tuple[ReferenceLead, ...]:
        """InferenceX's reference launches for ``profile``, when the run was given its checkout. Blocks."""

        source = next((item for item in self._settings.references if item.name == INFERENCEX_REFERENCE), None)
        if source is None:
            return ()
        return reference_leads(self._reference_dirs()[source.name], profile, source.revision)

    async def _close(self, ending: SessionOutcome, hard_stop: HardStop) -> SessionOutcome:
        if ending.stop_reason in (SessionStopReason.ABORTED, *HANDED_OVER_REASONS):
            hard_stop.bring_forward()  # a handed-over session closes inside the grace its leg has left
        close_by = hard_stop.at
        try:
            self._phase("close", stop_reason=ending.stop_reason.value, error=ending.error)
            closer = self._closer()
        except BaseException:  # re-raised: nothing is stopped yet, so the sandboxes and processes go first
            await self._stopper.release(TOOLBOX_CLOSE_SECONDS)
            raise
        closing = asyncio.ensure_future(closer.close(ending.stop_reason, ending.final, ending.error, close_by))
        cut = asyncio.ensure_future(self._cut(hard_stop, close_by))
        try:
            await asyncio.wait({closing, cut}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            cut.cancel()
        if not closing.done():
            closing.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await closing
            return await self._cut_short(ending, closer)
        report = closing.result()
        if not report.stop.clean:
            logger.error(
                "the session stop was not clean: processes left %s, failures %s, queue %s",
                [record.pid for record in report.stop.leftovers],
                list(report.stop.failures),
                report.stop.queue,
            )
        return replace(ending, close=report)

    async def _cut(self, hard_stop: HardStop, close_by: float) -> None:
        """Return when CLOSE has to be cut short: at a second stop signal, or once the CLOSE grace has passed from a
        first one that brings the hard stop before ``close_by``."""

        await self._signals.wait()
        until = hard_stop.bring_forward()
        if until >= close_by:
            await self._signals.wait_second()
            return
        with contextlib.suppress(asyncio.TimeoutError):
            await self._clock.wait_for(self._signals.wait_second(), until - self._clock.now())

    async def _cut_short(self, ending: SessionOutcome, closer: Closer) -> SessionOutcome:
        """CLOSE abandoned after a stop signal: release the toolbox and every registered process, and report what is
        still alive."""

        released = await self._stopper.release(TOOLBOX_CLOSE_SECONDS)
        error = "; ".join(filter(None, (ending.error, CUT_SHORT)))
        stop = StopReport(await self._processes.leftovers(), None, (CUT_SHORT, *released))
        report = CloseReport(ending.stop_reason, ending.final, None, stop, error)
        closer.write_report(report)
        logger.error("%s; the toolbox was released and every registered process killed", CUT_SHORT)
        return replace(ending, close=report, error=error)

    def _write_manifest(self, budget: SessionBudget, version: CodeVersion) -> None:
        SessionManifest(
            code_version=version,
            rule_pack=dict(rule_pack_identity()),
            session_id=self._layout.session_id,
            started_at=budget.started_at,
            deadline=budget.deadline,
            settings=self._settings,
            metric=self._settings.workload.metric,
            policy_versions=self._policy_versions(),
            agent_isolation=self._agent_isolation,
            claw_session_id=claw_session_id(os.environ),
            rsi_archive=named_archive(os.environ),
        ).write(self._layout.manifest)


def _checkpoint_scope(settings: RunSettings) -> CheckpointScope | None:
    """The AgentX checkpoint the session ran under; an InferenceX session has none."""
    workload = settings.workload
    if workload.kind is not WorkloadKind.AGENTX:
        return None
    return CheckpointScope(settings.agentx_early_stop, workload.agentx_objective)


__all__ = [
    "JUDGE_PROMPT_KEY",
    "LESSONS_KEY",
    "NO_BASELINE",
    "NO_CARDS_LEFT",
    "Session",
]
