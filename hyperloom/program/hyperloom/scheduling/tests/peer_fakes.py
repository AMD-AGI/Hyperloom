# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stand-ins for the peers a session runs on, the toolbox's own fake, and a virtual clock, for the tests.

The session's process registry holds the virtual clock while it kills (:class:`HeldRegistry`). The specialist
lifecycle is the specialist runtime itself on scripted sessions (:class:`RecordedSessions`,
:func:`specialist_runtime`). The toolbox is the toolbox module's
:class:`~hyperloom.toolbox.tests.fake.FakeToolbox`, noise-free and noting what the scheduler asked of it;
what a test measures follows from the recipe it measures (:func:`recipe_effect`). The regression set is scripted per
base commit (:class:`FakeRegressionCheck`). The
experiment repository and the rule gate are their owners' own; :func:`session_gate` is the gate's session service as
the session's peers build it.
"""

from __future__ import annotations

import asyncio
import contextlib
import heapq
import itertools
import json
import os
import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.measurement import AccuracyValue, Purpose, TestRequest, TestResult
from hyperloom.contracts.recipe import ComponentPatches, ConfigDelta, PatchRef, Recipe, RecipeDelta, apply
from hyperloom.measure.compile import BlobStore
from hyperloom.recipe_kb.models import RecipeScope
from hyperloom.recipe_kb.document import (
    CURRENT_KNOWLEDGE_SCHEMA_VERSION,
    RECORD_KIND_HYPERLOOM_RECIPE,
)
from hyperloom_common.kb_store import KBStoreError
from hyperloom.contracts.fork import (
    ForkAdmission,
    ForkAdmissionService,
    ForkRequest,
    RepairRequest,
    ShareRequest,
)
from hyperloom.contracts.gate import RegressionOutcome
from hyperloom.contracts.llm_prices import TokenCounts
from hyperloom.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom.contracts.blackboard import Role, Writer
from hyperloom.contracts.blackboard.records import LeaseEnd, LeaseStart
from hyperloom.contracts.blackboard.vocab import LeaseEndReason, LeaseKind
from hyperloom.contracts.blackboard.interfaces import SnapshotQuery
from hyperloom.contracts.repo import ExperimentRepo, RepoMerge
from hyperloom.contracts.toolbox import BranchLease, CancelOutcome, LeaseCharge, QueueState, RequestRejected
from hyperloom.repo.git_repo import RECIPE_FILE, GitExperimentRepo
from hyperloom.rulegate import baseline as rulegate_baseline
from hyperloom.rulegate import rules as rulegate_rules
from hyperloom.rulegate.gate import RuleGate
from hyperloom.rulegate.inferencex import InferenceXReading
from hyperloom.rulegate.readings import inferencex_reading
from hyperloom.rulegate.rules import InferenceXRule, Rule
from hyperloom.rulegate.service import GateBlackboard, GateService
from hyperloom.blackboard import LocalBlackboard
from hyperloom.session.clock import Clock
from hyperloom.session.local_peers import GATE_WRITER
from hyperloom.contracts.llm import CompletionReply
from hyperloom.session.processes import ProcessRegistry
from hyperloom.specialist.judging import Judging
from hyperloom.specialist.runtime import RuntimePacing, SessionFactory, SessionStart, SpecialistRuntime
from hyperloom.tests.scripted import BranchHeads, ScriptedSession, ScriptedSetup
from hyperloom.toolbox.tests.fake import FakeToolbox, FakeWiring
from hyperloom.toolbox.tests.fake_model import DEFAULT_BASELINE, FakeMeasurer, FakeToolboxConfig, NoiseModel
from hyperloom.toolbox.queue import QueuePolicy

if TYPE_CHECKING:
    from hyperloom.specialist.dossier_pass import DossierOutcome, DossierPass, DossierStart
    from hyperloom.specialist.map_session import MapCalls, MapSession

BASELINE_VALUE = DEFAULT_BASELINE[GRADED_OUTPUT]
#: The digest of the image the tests' recipes are based on.
BASE_IMAGE_DIGEST = "sha256:" + "b" * 64
TOOLBOX_DOWN = "toolbox service down"
#: The server argument a scripted change carries its tag in; :func:`recipe_effect` reads a recipe's tags from it.
TAG_FLAG = "--mb-tag-"
#: Loop turns and real seconds the virtual clock lets pass before it decides the loop is quiet and jumps.
SETTLE_YIELDS = 20
SETTLE_REAL_SECONDS = 0.0005

#: What a test's specialist does on its branch before it proposes its script.
SessionStep = Callable[[str], Awaitable[None]]


class _HoldingExecutor(ThreadPoolExecutor):
    """A default executor whose every job holds a :class:`VirtualClock` until the loop has the job's outcome.

    The loop is handed a future of its own, completed before the release is queued, so the release reaches the loop
    behind the outcome. Released when the thread ends instead, a thread descheduled between the two would leave the
    clock free while its awaiter has not resumed, and virtual time could run past a deadline in between.
    """

    def __init__(self, time: VirtualClock, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self._time = time
        self._loop = loop

    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        self._time.hold()
        handed: Future[object] = Future()
        job = super().submit(fn, *args, **kwargs)
        job.add_done_callback(lambda ended: self._hand_over(ended, handed))
        return handed

    def _hand_over(self, job: Future[object], handed: Future[object]) -> None:
        try:
            # A cancelled awaiter has cancelled ``handed``; the job's outcome is then nobody's.
            with contextlib.suppress(InvalidStateError):
                if job.cancelled():
                    handed.cancel()
                elif (error := job.exception()) is not None:
                    handed.set_exception(error)
                else:
                    handed.set_result(job.result())
        finally:
            self._loop.call_soon_threadsafe(self._time.release)


class VirtualClock:
    """Virtual time for an in-process session: it jumps to the earliest sleeper's wake time once the loop is quiet.

    The loop is quiet when a whole settle window passed with no hold, release or new sleeper. Real work the event loop
    cannot see through, a child process or a thread, holds the clock while it is in flight, so virtual time never
    runs past a deadline while that work is still going.
    """

    def __init__(self, start: float) -> None:
        self._now = start
        self._sleepers: list[tuple[float, int, asyncio.Future[None]]] = []
        self._order = itertools.count()
        self._holds = 0
        self._activity = 0
        self._driver: asyncio.Task[None] | None = None

    def now(self) -> float:
        return self._now

    async def sleep(self, seconds: float) -> None:
        loop = asyncio.get_running_loop()
        wake: asyncio.Future[None] = loop.create_future()
        heapq.heappush(self._sleepers, (self._now + max(seconds, 0.0), next(self._order), wake))
        self._activity += 1
        if self._driver is None or self._driver.done():
            self._driver = loop.create_task(self._drive())
        await wake

    def hold(self) -> None:
        self._holds += 1
        self._activity += 1

    def release(self) -> None:
        self._holds -= 1
        self._activity += 1

    @contextlib.asynccontextmanager
    async def held(self) -> AsyncIterator[None]:
        self.hold()
        try:
            yield
        finally:
            self.release()

    @property
    def clock(self) -> Clock:
        return Clock(now=self.now, sleep=self.sleep)

    def hold_threads(self) -> None:
        """Make every :func:`asyncio.to_thread` call on the running loop hold the clock while its thread works."""

        loop = asyncio.get_running_loop()
        loop.set_default_executor(_HoldingExecutor(self, loop))

    async def _drive(self) -> None:
        while self._sleepers:
            seen = self._activity
            for _ in range(SETTLE_YIELDS):
                await asyncio.sleep(0)
            if not self._holds and seen != self._activity:
                continue  # not quiet, and nothing in flight to wait for
            await asyncio.sleep(SETTLE_REAL_SECONDS)
            if not self._holds and seen == self._activity:
                self._wake_earliest()

    def _wake_earliest(self) -> None:
        while self._sleepers and self._sleepers[0][2].done():
            heapq.heappop(self._sleepers)
        if self._sleepers:
            self._now = max(self._now, self._sleepers[0][0])
        while self._sleepers and self._sleepers[0][0] <= self._now:
            wake = heapq.heappop(self._sleepers)[2]
            if not wake.done():
                wake.set_result(None)


class HeldGitRepo(GitExperimentRepo):
    """The git experiment repository on a :class:`VirtualClock`: every call holds the clock while git runs, which the
    event loop cannot see through. Not a placeholder: the repository is its owner's own."""

    def __init__(self, path: Path, blobs: BlobStore, time: VirtualClock) -> None:
        super().__init__(path, blobs)
        self.time = time
        self._branches = path.resolve() / "refs" / "heads"

    async def init_root(self, recipe: Recipe) -> str:
        async with self.time.held():
            return await super().init_root(recipe)

    async def read_recipe(self, commit: str) -> Recipe:
        async with self.time.held():
            return await super().read_recipe(commit)

    async def root(self) -> str:
        async with self.time.held():
            return await super().root()

    async def create_branch(self, branch: str, at_commit: str) -> None:
        async with self.time.held():
            await super().create_branch(branch, at_commit)

    async def head(self, branch: str) -> str:
        """The commit ``branch`` is at, read from the file git keeps it in, which git replaces whole when the branch moves.

        A session asks for its heads every few virtual seconds, so a git process for each answer is most of what its
        test takes. A branch git keeps no file of its own for is git's to answer."""

        try:
            return (self._branches / branch).read_text(encoding="ascii").strip()
        except FileNotFoundError:
            async with self.time.held():
                return await super().head(branch)

    async def commit(self, branch: str, parent: str, recipe: Recipe, message: str) -> str:
        async with self.time.held():
            return await super().commit(branch, parent, recipe, message)

    async def merge(self, candidate: str, onto: str, protected: frozenset[str] = frozenset()) -> RepoMerge:
        async with self.time.held():
            return await super().merge(candidate, onto, protected)

    async def commit_integration(self, onto: str, delta: RecipeDelta, merged_from: Sequence[str]) -> str:
        async with self.time.held():
            return await super().commit_integration(onto, delta, merged_from)

    async def rewind(self, branch: str, commit: str, parent: str) -> None:
        async with self.time.held():
            await super().rewind(branch, commit, parent)

    async def store_patch(self, component: str, text: str) -> PatchRef:
        async with self.time.held():
            return await super().store_patch(component, text)

    async def patch_text(self, commit: str, path: str) -> str:
        async with self.time.held():
            return await super().patch_text(commit, path)

    async def apply_error(self, stack: ComponentPatches, text: str) -> str | None:
        async with self.time.held():
            return await super().apply_error(stack, text)

    async def checkout(self, commit: str, destination: Path) -> None:
        async with self.time.held():
            await super().checkout(commit, destination)


#: Virtual seconds every poller of a session on a :class:`VirtualClock` waits between two reads, as in production: a
#: poll on real time is invisible to the clock, which then runs virtual time past deadlines while the poll waits.
VIRTUAL_POLL_SECONDS = 5.0


#: The score :func:`session_gate` asks of an AgentX accuracy test, InferenceX's default.
ACCURACY_FLOOR = 0.90


def session_gate(blackboard: GateBlackboard, toolbox: FakeToolbox, rule: Rule | None = None) -> GateService:
    """The rule gate's session service on ``rule``, by default the InferenceX rule at the conc ``toolbox`` measures a
    test at when its request names none, the workload's; ``blackboard`` writes as the gate."""

    (conc,) = toolbox.config.main_concurrency
    judged_on = InferenceXRule(blackboard, conc) if rule is None else rule
    return GateService(blackboard, toolbox, judged_on, toolbox, accuracy_floor=ACCURACY_FLOOR)


def measure_score(monkeypatch: pytest.MonkeyPatch, score: float) -> None:
    """Every test that evaluates from here on scores exactly ``score``."""

    def accuracy(_self: FakeMeasurer, request: TestRequest, _rng: object) -> tuple[AccuracyValue, ...]:
        return (AccuracyValue("gsm8k", "exact_match,strict-match", score),) if request.accuracy else ()

    monkeypatch.setattr(FakeMeasurer, "_accuracy", accuracy)


def measure_no_throughput(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test the rule gate reads, baseline or candidate, reports a graded throughput of 0, which the fake
    toolbox itself cannot measure."""

    def zeroed(result: TestResult, concurrency: int) -> InferenceXReading:
        rounds = tuple(
            replace(row, metrics={**row.metrics, GRADED_OUTPUT: 0.0}) if GRADED_OUTPUT in row.metrics else row
            for row in result.rounds
        )
        return inferencex_reading(replace(result, rounds=rounds), concurrency)

    monkeypatch.setattr(rulegate_baseline, "inferencex_reading", zeroed)
    monkeypatch.setattr(rulegate_rules, "inferencex_reading", zeroed)


class HeldRegistry(ProcessRegistry):
    """The session's process registry on a :class:`VirtualClock`: every kill holds the clock for the call."""

    def __init__(self, pids_file: Path, time: VirtualClock) -> None:
        super().__init__(pids_file, time.clock)
        self._time = time

    async def kill_branch(self, branch: str) -> bool:
        async with self._time.held():
            return await super().kill_branch(branch)

    async def kill_all(self) -> bool:
        async with self._time.held():
            return await super().kill_all()


#: Real seconds the specialist runtime of the tests and its scripted sessions wait between two reads of the blackboard.
SPECIALIST_POLL_SECONDS = 0.01


class RecordedSession:
    """One run of :class:`RecordedSessions`: its branch's ``step``, if any, then its scripted session."""

    def __init__(self, owner: RecordedSessions, branch: str, inner: ScriptedSession, step: SessionStep | None) -> None:
        self._owner = owner
        self._branch = branch
        self._inner = inner
        self._step = step

    async def preflight(self) -> None:
        await self._inner.preflight()

    async def release(self) -> None:
        await self._inner.release()

    async def run(self) -> None:
        if self._step is not None:
            await self._step(self._branch)
        await self._inner.run()

    async def set_k(self, k: int) -> None:
        self._owner.k[self._branch] = k
        await self._inner.set_k(k)

    async def stop(self) -> None:
        self._owner.stopped.append(self._branch)
        if self._branch in self._owner.hanging:
            await asyncio.Event().wait()
        await self._inner.stop()
        self._owner.running.discard(self._branch)


class RecordedSessions:
    """The specialist runtime's session factory in the tests: every run is a
    :class:`~hyperloom.tests.scripted.ScriptedSession` of its branch's script, after the branch's
    ``step`` when one is given; a branch without a script idles until it is stopped.

    ``started`` keeps the start commit of every branch a run started on, ``briefs`` the brief its first run started
    on, ``repairs`` the repair a repair branch's first run started on, ``directions`` the direction of each of a
    branch's runs in order, ``agents`` the agent an agent's branch runs and ``plans`` its share of the directions,
    ``nodes`` the node its task names (``""`` for the session's own),
    ``k`` its last K and ``quota_at_start`` the K the toolbox's policy gave it as its first
    run started; ``running`` holds the branches whose last run was not stopped, and ``stopped`` every stop a run was
    asked for. A run of a branch in ``hanging`` never returns from its stop, a failure double. Every scripted session
    waits ``poll_seconds`` with ``sleep`` between two reads. A mapping branch runs the specialist side's own
    :class:`~hyperloom.specialist.map_session.MapSession` on ``maps`` with ``run_pass`` as its pass, and is
    kept in ``mapping``. A test double, not a placeholder.
    """

    def __init__(
        self,
        toolbox: RecordingToolbox,
        repo: BranchHeads,
        blackboard: SnapshotQuery,
        *,
        scripts: Mapping[str, Sequence[RecipeDelta]] | None = None,
        steps: Mapping[str, SessionStep] | None = None,
        hanging: frozenset[str] = frozenset(),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        poll_seconds: float = SPECIALIST_POLL_SECONDS,
        maps: MapCalls | None = None,
        run_pass: DossierPass | None = None,
    ) -> None:
        self._toolbox = toolbox
        self.maps = maps
        self._run_pass = run_pass or _no_pass
        self._sleep = sleep
        self._poll_seconds = poll_seconds
        self._repo = repo
        self._blackboard = blackboard
        self._scripts = dict(scripts or {})
        self._steps = dict(steps or {})
        self.hanging = hanging
        self.started: dict[str, str] = {}
        self.briefs: dict[str, str] = {}
        self.repairs: dict[str, RepairRequest] = {}
        self.directions: dict[str, list[str]] = {}
        self.agents: dict[str, str] = {}
        self.plans: dict[str, str] = {}
        self.deadlines: dict[str, float] = {}
        self.k: dict[str, int] = {}
        self.quota_at_start: dict[str, int | None] = {}
        self.running: set[str] = set()
        self.stopped: list[str] = []
        self.mapping: dict[str, tuple[str, ...]] = {}
        self.nodes: dict[str, str] = {}

    def map_with(self, maps: MapCalls) -> None:
        """Give the mapping branches their calls once the sessions are built, for calls that need what is built
        after them."""

        self.maps = maps

    def __call__(self, start: SessionStart) -> RecordedSession | MapSession:
        branch = start.branch
        self.nodes.setdefault(branch, start.task.node)
        if start.task.map_for:
            assert self.maps is not None, f"{branch} is a mapping branch in a session with no maps"
            self.started.setdefault(branch, start.start_commit)
            self.mapping.setdefault(branch, start.task.map_for)
            from hyperloom.specialist.map_session import MapSession

            return MapSession(start, self.maps, self._run_pass)
        if branch not in self.started:
            policies = self._toolbox.policies
            self.quota_at_start[branch] = policies[-1].branch_k.get(branch) if policies else None
        self.started.setdefault(branch, start.start_commit)
        self.briefs.setdefault(branch, start.task.brief)
        if start.task.repair is not None:
            self.repairs.setdefault(branch, start.task.repair)
        self.directions.setdefault(branch, []).append(start.task.direction)
        if start.task.agent:
            self.agents.setdefault(branch, start.task.agent)
            self.plans.setdefault(branch, start.task.plan)
            self.deadlines.setdefault(branch, start.task.deadline)
        self.k[branch] = start.k
        self.running.add(branch)
        script = tuple(self._scripts.get(branch, ()))
        setup = ScriptedSetup(script, self._toolbox, self._repo, self._blackboard, self._poll_seconds, self._sleep)
        return RecordedSession(self, branch, ScriptedSession(start, setup), self._steps.get(branch))


class GivenPlaces:
    """The places of a session in the tests (:class:`~hyperloom.scheduling.placement.Places`): each ask is answered
    with the next of ``answers``, and every ask past them with the last; ``asked`` counts the asks. ``None`` is a
    session with no room for an agent's branch on any node. ``ended`` keeps each branch whose end on a node was
    asked, with the node; a node in ``unreached`` does not confirm it. ``unstarted`` keeps each node an agent was
    said not to start on, with why. A test double, not a placeholder."""

    def __init__(self, *answers: str | None) -> None:
        self._answers = answers
        self.asked = 0
        self.ended: list[tuple[str, str]] = []
        self.unreached: set[str] = set()
        self.unstarted: list[tuple[str, str]] = []

    async def node_for_agent(self) -> str | None:
        self.asked += 1
        return self._answers[min(self.asked, len(self._answers)) - 1]

    async def end_on_node(self, branch: str, node: str) -> None:
        self.ended.append((branch, node))
        if node in self.unreached:
            raise RuntimeError(f"{node} was not reached")

    def could_not_start(self, node: str, why: str) -> None:
        self.unstarted.append((node, why))


async def _no_pass(_start: DossierStart) -> DossierOutcome:
    from hyperloom.specialist.dossier_pass import DossierOutcome

    return DossierOutcome(None, None, "no dossier pass in this test")


class RefusingRuntime(SpecialistRuntime):
    """The specialist runtime, refusing to stop a branch while it is in ``refusing`` and leaving it running; a
    failure double, not a placeholder."""

    refusing: frozenset[str] = frozenset()

    async def stop(self, branch: str, *, finish_tests: bool = False) -> None:
        if branch in self.refusing:
            raise RuntimeError(f"the runtime refused to stop {branch}")
        await super().stop(branch, finish_tests=finish_tests)


class NoForks:
    """Branch requests no specialist of these tests makes; a test double, not a placeholder."""

    async def admit(self, request: ForkRequest) -> ForkAdmission:
        raise AssertionError("no fork is asked for here")

    async def admit_repair(self, request: RepairRequest) -> ForkAdmission:
        raise AssertionError("no repair is asked for here")

    async def admit_share(self, request: ShareRequest) -> ForkAdmission:
        raise AssertionError("no share is asked for here")


@dataclass
class RecordedReservations:
    """A :class:`~hyperloom.contracts.fork.ReservedBranches` for the tests: answers that it landed a fork
    exactly for the branches ``landed`` names, cutting nothing, and notes every ``(branch, reason)`` it is told was
    voided in ``voided``."""

    landed: frozenset[str] = frozenset()
    voided: list[tuple[str, str]] = field(default_factory=list)

    async def land_split(self, branch: str) -> bool:
        return branch in self.landed

    async def settle_voided(self, branch: str, reason: str) -> None:
        self.voided.append((branch, reason))


def specialist_runtime(
    blackboard: Path,
    toolbox: RecordingToolbox,
    repo: ExperimentRepo,
    sessions: SessionFactory,
    blobs: BlobStore,
    *,
    now: Callable[[], float],
    desk: ForkAdmissionService | None = None,
    runtime: type[RefusingRuntime] = RefusingRuntime,
    rule: Rule | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    poll_seconds: float = SPECIALIST_POLL_SECONDS,
) -> RefusingRuntime:
    """The specialist runtime of the blackboard at ``blackboard`` on the tests' toolbox, judging on ``rule``, by default
    the InferenceX rule at the conc ``toolbox`` measures at, as the session's peers build it; ``desk`` answers its
    branch requests; ``blobs`` is the session's blob store. Its judges poll every ``poll_seconds`` and its claims renew on ``sleep`` and ``now``."""

    gate_blackboard = LocalBlackboard(blackboard, Writer(Role.GATE, GATE_WRITER), clock=now)
    (conc,) = toolbox.config.main_concurrency

    def blackboard_for(branch: str) -> LocalBlackboard:
        return LocalBlackboard(blackboard, Writer(Role.SPECIALIST_RUNTIME, branch, branch), clock=now)

    gate = RuleGate(gate_blackboard, repo, desk or NoForks(), toolbox)
    rule = InferenceXRule(gate_blackboard, conc) if rule is None else rule
    judging = Judging(gate, toolbox, rule, blobs)
    pacing = RuntimePacing(poll_seconds=poll_seconds, clock=now, sleep=sleep)
    return runtime(blackboard_for, judging, sessions, pacing=pacing)


#: What a recipe measures, by the tags its server arguments carry: its primary-metric value per conc, the main
#: operating point under :data:`MAIN_POINT`; a recipe or conc not named measures :data:`BASELINE_VALUE`. The fake
#: toolbox measures one value per request, so a test over several concs measures, at each, the value of its middle conc.
Curves = Mapping[frozenset[str], Mapping[int, float]]
MAIN_POINT = 0


def tagged(*tags: str) -> RecipeDelta:
    """A change that carries ``tags`` and nothing else that matters."""

    return RecipeDelta(config=ConfigDelta(server_args=" ".join(f"{TAG_FLAG}{tag}" for tag in tags)))


def recipe_tags(recipe: Recipe) -> frozenset[str]:
    return frozenset(arg[len(TAG_FLAG) :] for arg in recipe.launch.server_args.split() if arg.startswith(TAG_FLAG))


def _committed_recipe(repo: Path, commit: str) -> Recipe:
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    shown = subprocess.run(
        ("git", f"--git-dir={repo}", "show", f"{commit}:{RECIPE_FILE}"),
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return Recipe.from_document(json.loads(shown.stdout))


def recipe_effect(repo: Path, curves: Curves) -> Callable[[TestRequest], float]:
    """The fake toolbox's effect of a test: what ``curves`` gives the tags of the recipe it measures, its parent
    commit's recipe in the git repository at ``repo`` with its change applied."""

    def effect(request: TestRequest) -> float:
        tags = recipe_tags(apply(_committed_recipe(repo, request.parent_commit), request.delta))
        concs = sorted(request.concurrency)
        conc = concs[len(concs) // 2] if concs else MAIN_POINT
        return curves.get(tags, {}).get(conc, BASELINE_VALUE) / BASELINE_VALUE - 1.0

    return effect


class RecordingToolbox(FakeToolbox):
    """The toolbox module's fake, without noise, noting every queue policy, withdrawal and close it was given.

    ``cancelled`` holds every branch whose tests and tool jobs were withdrawn, ``tool_cancels`` every branch whose tool
    jobs alone were cancelled, and ``withdrawals`` the reason of every session-wide withdrawal. ``effect`` sets what a
    test measures (see :func:`recipe_effect`); without one every test measures the baseline.
    ``accuracy`` is the accuracy score of a change by its fingerprint, and ``conc`` the workload's conc, which a test
    whose request names none is measured at. ``log`` places the submit log, which the hosted toolbox keeps in the
    session directory, so a second toolbox over that directory hands out request ids where the first one left off;
    without one it goes with the toolbox. ``repo`` is the bench's experiment repository, which acceptance reads each
    parent's recipe from as the real toolbox does, so a delta onto a head that already pins a component is accepted
    without naming its upstream again. ``clock`` is the session's clock, which the toolbox reads (see
    :class:`~hyperloom.toolbox.tests.fake.FakeWiring`).
    """

    def __init__(
        self,
        blackboard: LocalBlackboard,
        effect: Callable[[TestRequest], float] | None = None,
        accuracy: Mapping[str, float] | None = None,
        conc: int = FakeToolboxConfig.main_concurrency[0],
        log: Path | None = None,
        *,
        repo: ExperimentRepo,
        clock: Callable[[], float] | None = None,
    ):
        quiet = NoiseModel(node_bias_median=0.0, node_bias_p90=0.0, test_noise_sigma=0.0)
        config = FakeToolboxConfig(
            noise=quiet,
            effect_fn=effect,
            accuracy_scores=dict(accuracy or {}),
            main_concurrency=(conc,),
            image_digest=BASE_IMAGE_DIGEST,
        )
        super().__init__(
            config, blackboard=blackboard, wiring=FakeWiring(records=blackboard, log_path=log, repo=repo, clock=clock)
        )
        self.serving = False
        self.policies: list[QueuePolicy] = []
        self.cancelled: list[str] = []
        self.tool_cancels: list[str] = []
        self.withdrawals: list[str] = []
        self.closed = 0

    async def start(self) -> None:
        """Starts once: the fake also starts itself on its first use, which may come after the session's start."""
        if not self.serving:
            self.serving = True
            await super().start()

    async def set_policy(self, policy: QueuePolicy) -> None:
        self.policies.append(policy)
        await super().set_policy(policy)

    async def cancel_branch(self, branch_id: str, reason: str = "branch stopped") -> int:
        self.cancelled.append(branch_id)
        return await super().cancel_branch(branch_id, reason)

    def cancel_tool_jobs(self, branch_id: str) -> int:
        self.tool_cancels.append(branch_id)
        return super().cancel_tool_jobs(branch_id)

    async def withdraw_all(self, reason: str = "session stopped") -> tuple[str, ...]:
        self.withdrawals.append(reason)
        return await super().withdraw_all(reason)

    async def close(self) -> None:
        self.closed += 1
        await super().close()


#: The cards :class:`LeasingToolbox` leases, first ones first.
FREE_CARDS = (6, 7)


class LeasingToolbox(RecordingToolbox):
    """The recording toolbox with :data:`FREE_CARDS` to lease, or ``lease_refusal`` in their place. ``leased`` holds
    every lease asked for, ``released`` every lease given back, and ``beside_a_lease`` the purpose of each test
    submitted and whether a lease was held then. As the toolbox does, it records each grant and return in the
    blackboard, as the lease's charge says, timed by ``clock``, the session's. Not a placeholder: the fake is the
    toolbox owner's own, which leases nothing."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.leased: list[tuple[str, int]] = []
        self.released: list[str] = []
        self.beside_a_lease: list[tuple[Purpose, bool]] = []
        self.lease_refusal: RequestRejected | None = None

    async def lease_branch_sandbox(
        self, branch_id: str, cards: int, *, wait_sec: float | None = None, charge: LeaseCharge | None = None
    ) -> BranchLease:
        if self.lease_refusal is not None:
            raise self.lease_refusal
        self.leased.append((branch_id, cards))
        lease_id, gpu_ids = f"lease-{len(self.leased)}", FREE_CARDS[:cards]
        charge = charge or LeaseCharge(LeaseKind.DEV, branch_id)
        start = LeaseStart(
            lease_id, branch_id, charge.branch, charge.kind, len(gpu_ids), self.clock(), charge.tool, gpu_ids
        )
        await self.blackboard.record_lease_start(start)
        env = {"HIP_VISIBLE_DEVICES": ",".join(str(card) for card in range(cards))}
        return BranchLease(lease_id, branch_id, gpu_ids, Path("/lease"), env, 1)

    async def release_branch_sandbox(self, lease_id: str) -> None:
        self.released.append(lease_id)
        await self.blackboard.record_lease_end(LeaseEnd(lease_id, self.clock(), LeaseEndReason.RELEASED))

    async def submit_test(self, request: TestRequest) -> str:
        self.beside_a_lease.append((request.purpose, len(self.leased) > len(self.released)))
        return await super().submit_test(request)


class DownToolbox(RecordingToolbox):
    """A toolbox whose service fails every call while ``down``; a failure double, not a placeholder."""

    down = False

    def _serving(self) -> None:
        if self.down:
            raise ConnectionError(TOOLBOX_DOWN)

    async def submit_test(self, request: TestRequest) -> str:
        self._serving()
        return await super().submit_test(request)

    async def cancel(self, request_id: str) -> CancelOutcome:
        self._serving()
        return await super().cancel(request_id)

    async def queue_state(self) -> QueueState:
        self._serving()
        return await super().queue_state()

    async def set_policy(self, policy: QueuePolicy) -> None:
        self._serving()
        await super().set_policy(policy)

    async def cancel_branch(self, branch_id: str, reason: str = "branch stopped") -> int:
        self._serving()
        return await super().cancel_branch(branch_id, reason)

    def cancel_tool_jobs(self, branch_id: str) -> int:
        self._serving()
        return super().cancel_tool_jobs(branch_id)

    async def withdraw_all(self, reason: str = "session stopped") -> tuple[str, ...]:
        self._serving()
        return await super().withdraw_all(reason)

    async def close(self) -> None:
        self._serving()
        await super().close()


class StuckToolbox(LeasingToolbox):
    """A toolbox that never finishes closing, nor cancelling a branch in ``stuck``; a failure double, not a
    placeholder."""

    stuck: frozenset[str] = frozenset()

    async def cancel_branch(self, branch_id: str, reason: str = "branch stopped") -> int:
        if branch_id in self.stuck:
            self.cancelled.append(branch_id)
            await asyncio.Event().wait()
        return await super().cancel_branch(branch_id, reason)

    async def close(self) -> None:
        await asyncio.Event().wait()


@dataclass
class FakeRegressionCheck:
    """A :class:`~hyperloom.contracts.gate.RegressionCheck` for the tests: fails on a base commit
    ``failures`` names, with its reason, and passes on any other, having checked the number of cases ``cases`` gives
    the base commit, none by default; ``calls`` notes every ``(base_commit, candidate_delta, sources)`` it was asked
    about. Asked for every case, it answers the same of a commit, which still carries the root's defects ``carried``
    names, and notes the commit in ``every_case``; the runs it would still make on a commit take ``case_seconds``. The
    cases it holds, by their ids, are ``held``, and ``pooled`` more are to be run on the root when they are collected,
    after which it is asked for none; ``collected`` counts the times they were."""

    failures: Mapping[str, str] = field(default_factory=dict)
    cases: Mapping[str, int] = field(default_factory=dict)
    carried: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    calls: list[tuple[str, RecipeDelta, tuple[str, ...]]] = field(default_factory=list)
    every_case: list[str] = field(default_factory=list)
    case_seconds: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    held: frozenset[str] = frozenset()
    pooled: int = 0
    collected: int = 0

    async def check(
        self, base_commit: str, candidate_delta: RecipeDelta, *, sources: tuple[str, ...]
    ) -> RegressionOutcome:
        self.calls.append((base_commit, candidate_delta, sources))
        reason = self.failures.get(base_commit)
        return RegressionOutcome(reason is None, reason or "", self.cases.get(base_commit, 0))

    async def check_every_case(self, commit: str) -> RegressionOutcome:
        self.every_case.append(commit)
        reason = self.failures.get(commit)
        return RegressionOutcome(reason is None, reason or "", self.cases.get(commit, 0), self.carried.get(commit, ()))

    async def collect_cases(self) -> frozenset[str]:
        self.collected += 1
        self.pooled = 0
        return self.held

    async def collect_seconds(self, pooled_seconds: float) -> tuple[float, ...]:
        return (pooled_seconds,) * self.pooled

    async def final_case_seconds(self, commits: tuple[str, ...], pooled_seconds: float) -> tuple[float, ...]:
        cases = [seconds for commit in dict.fromkeys(commits) for seconds in self.case_seconds.get(commit, ())]
        return (*cases, *(pooled_seconds,) * (self.pooled * (2 + len(set(commits)))))


def judged(verdict: Verdict, gain_pct: float, request_id: str, value: float) -> Judgement:
    return Judgement(verdict, gain_pct, 1.0, (request_id,), {GRADED_OUTPUT: value}, accuracy=AccuracyVerdict.PASSED)


@dataclass
class ScriptedCompletion:
    """A model for the tests: raises ``error`` when it is set, else the scripted replies in order, then ``fallback``,
    each reply using ``tokens`` that cost ``cost_usd`` and stopping for ``stop_reason``.

    Not a placeholder: a test never calls a real model.
    """

    replies: list[str] = field(default_factory=list)
    fallback: str = '{"open": 0, "branches": [], "stop": [], "stop_session": null}'
    error: Exception | None = None
    calls: list[tuple[str, str]] = field(default_factory=list)
    tokens: TokenCounts = TokenCounts()
    cost_usd: float = 0.0
    stop_reason: str | None = None

    async def __call__(self, system: str, user: str) -> CompletionReply:
        self.calls.append((system, user))
        if self.error is not None:
            raise self.error
        text = self.replies.pop(0) if self.replies else self.fallback
        return CompletionReply(text, self.tokens, self.cost_usd, self.stop_reason)


@dataclass
class OneChampionKB:
    """A Recipe KB holding one champion in whatever scope it is asked for, or one that cannot be reached; it takes no
    write."""

    unreachable: bool = False
    searched: list[dict[str, Any]] = field(default_factory=list)

    def search_identities(
        self,
        *,
        scheme: str,
        match: dict[str, str],
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        if self.unreachable:
            raise KBStoreError("connection refused")
        self.searched.append({"scheme": scheme, "match": match})
        return {"items": [{"canonical_id": f"{scheme}:champion"}], "next_offset": None}

    def get_view(self, canonical_id: str, scope: RecipeScope) -> dict[str, Any] | None:
        knowledge = {
            "knowledge_schema_version": CURRENT_KNOWLEDGE_SCHEMA_VERSION,
            "record_kind": RECORD_KIND_HYPERLOOM_RECIPE,
            "validated_e2e_gain": 12.0,
            "value": {"config": {"extra_server_args": "--enable-expert-parallel"}, "patch": {}, "kernel": {}},
        }
        return {"canonical_id": canonical_id, "session_id": "earlier", "knowledge": knowledge}

    def write_if_better(
        self, canonical_id: str, session_id: str, bundle: object, profile: object, **options: object
    ) -> object:
        raise KBStoreError("this Recipe KB takes no write")


__all__ = [
    "BASE_IMAGE_DIGEST",
    "BASELINE_VALUE",
    "MAIN_POINT",
    "TAG_FLAG",
    "TOOLBOX_DOWN",
    "VIRTUAL_POLL_SECONDS",
    "Curves",
    "DownToolbox",
    "FakeRegressionCheck",
    "HeldGitRepo",
    "HeldRegistry",
    "NoForks",
    "OneChampionKB",
    "RecordedReservations",
    "RecordedSession",
    "RecordedSessions",
    "RecordingToolbox",
    "RefusingRuntime",
    "SPECIALIST_POLL_SECONDS",
    "ScriptedCompletion",
    "SessionStep",
    "StuckToolbox",
    "VirtualClock",
    "session_gate",
    "specialist_runtime",
    "judged",
    "recipe_effect",
    "recipe_tags",
    "tagged",
]
