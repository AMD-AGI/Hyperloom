# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The real peers of a session on one machine: the git experiment repository, the toolbox, the rule gate's session
service, the specialist runtime on them and the MCP service that serves the specialists their tools.

:func:`local_peers` builds them inside the session directory: the repository at ``MB-repo``, the toolbox's
sandboxes, archive, submit log and measurement points under ``MB-toolbox``, and the patch and kernel files its
environment compiler reads, like the repository, from the session's blob store at ``MB-blobs``. The MCP service listens on loopback for the whole session and hands every toolbox call to the loop the peers were built
on; its learnings tool recalls this session's learnings, past sessions' learnings from the Experience KB
``HYPERLOOM_KB_URL`` names and past sessions' lessons from the RSI lesson pool (:func:`specialist_recall`), and the
briefs recall past sessions' tests from that Experience KB too
(:func:`~hyperloom_multibranch.scheduling.experience_kb.experience_readers`). Every test is measured on a
:class:`MeasurementHost`: the :class:`ToolboxBackend` its tests run on -- this machine's cards
(:class:`LocalCards`), or the host's sandbox service for a hosted session
(:class:`~hyperloom_multibranch.scheduling.hosted_peers.HostedSandboxes`) --, the image ``HYPERLOOM_ACTIVE_IMAGE_REF``
and ``HYPERLOOM_ACTIVE_IMAGE_DIGEST`` name, which the launcher sets or a local session pins to its stack
(:mod:`~hyperloom_multibranch.scheduling.session_image`), and the InferenceX client inference_suite staged at its pin
(:class:`InferenceXCheckout`), which every round of either workload runs; the canonical
measurement is rendered with the workload's model and GPU type and that client, from the shipped baseline of an
InferenceX workload and from the AgentX benchmark the session writes for an AgentX one. The gate's session service and the
specialist runtime judge on one rule, :func:`workload_rule`; the runtime settles through a rule gate that asks the
scheduler's fork desk for branches, and the MCP service's ``request_repair`` and ``decline_repair`` conclude a blocked
candidate through the same gate, which the scheduler has land each fork it admits and record each fork and repair it
voids. A specialist declares a correctness fix with the MCP service's ``fix_case``; the runtime proves it with the repro
runner the regression set uses and has the setup's critic review it. The runtime's specialist sessions come from a
:data:`SpecialistSessions`: :func:`model_backed_sessions` runs each branch's specialist as an agent CLI in a worktree of
its own, briefed by the session's :class:`SessionBriefs`, whose warm-start leads the session binds once PRELUDE has read
them and which reads the repository for a replay's branch head. :func:`load_peers` reads the measurement host, checks
the workload's model is a directory here, that the image holds the framework package those worktrees branch off and
resolves that CLI first, and refuses when any cannot be had, so the command line fails before it creates a session
directory.

On either backend a test of an AgentX workload may run for its trace window and the boot and warmup around it
(:func:`attempt_timeout_sec`).

The toolbox, its measurement points and the agent sessions load the main flow's runtime, so they are imported inside
the functions that use them: importing this module, the command line or the session loads none of it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cache, partial
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Protocol

from hyperloom.common.benchmark_config import BENCHMARK_CONFIG_ENV
from hyperloom_common.llm.llm_config import resolve_agent_backend, resolve_forge_llm_model
from hyperloom.common.model_paths import resolve_serving_model_path
from hyperloom.frameworks.framework_registry import model_name_env, names, native_component, torch_profiled
from hyperloom.common.perf_metric import DATASET_PATH_ENV
from hyperloom.launch.agentx_benchmark import AgentXWorkload, write_agentx_benchmark
from hyperloom_common import gpu_card
from hyperloom_common.amd_smi import AmdSmiError
from hyperloom_common.gpu_card import GpuCard
from hyperloom_multibranch.contracts.llm_prices import price_of
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.blackboard.interfaces import BranchLogStore, CommitQuery
from hyperloom_multibranch.contracts.repo import ExperimentRepo
from hyperloom_multibranch.contracts.sources import NativeTree, SourceRoot
from hyperloom_multibranch.contracts.toolbox import SpecialistTokens, WorkloadKind
from hyperloom_multibranch.blackboard import BriefTriggers, LocalBlackboard
from hyperloom_multibranch.blackboard.learning_search import LEARNINGS_LOG, RetrievalLog
from hyperloom_multibranch.blackboard.rsi.briefing import SessionBriefs
from hyperloom_multibranch.blackboard.rsi.cases import CasePool, session_cases
from hyperloom_multibranch.blackboard.rsi.lesson_recall import LessonRecall
from hyperloom_multibranch.blackboard.rsi.lessons import LessonPool
from hyperloom_multibranch.blackboard.rsi.session import session_menus
from hyperloom_multibranch.blackboard.knowledge.recall import ExperienceReader
from hyperloom_multibranch.repo.git_repo import GitExperimentRepo
from hyperloom_multibranch.rulegate.gate import RuleGate
from hyperloom_multibranch.rulegate.regression import RegressionSet, ReproRunner
from hyperloom_multibranch.rulegate.rules import AgentXRule, InferenceXRule, Rule, ScriptableRule
from hyperloom_multibranch.rulegate.service import GateService
from hyperloom_multibranch.scheduling.experience_kb import experience_readers
from hyperloom_multibranch.scheduling.launch_isolation import announce_launch_isolation, launch_isolation
from hyperloom_multibranch.scheduling.peers import MeasuredSetup, PeerFactory, Peers, PeerSetup, PeersUnavailable
from hyperloom_multibranch.scheduling.peers import require_ready_cards
from hyperloom.launch.server_pins import read_server_pins
from hyperloom_multibranch.scheduling.server_pins import freeze_server_pins
from hyperloom_multibranch.scheduling.session_base import freeze_session_base, served_launch
from hyperloom_multibranch.scheduling.session_image import export_operator, require_image_names_environment
from hyperloom_multibranch.scheduling.settings import AGENT_PORT, Workload
from hyperloom_multibranch.specialist.backends import BACKENDS, AgentBackend, BackendUnavailable
from hyperloom_multibranch.specialist.fix_check import FixChecking
from hyperloom_multibranch.specialist.fix_tools import register_fix_tools
from hyperloom_multibranch.specialist.judging import Judging
from hyperloom_multibranch.specialist.runtime import RuntimePacing, SpecialistRuntime

if TYPE_CHECKING:
    from hyperloom.rounds.spec_decode_golden import GoldenLookup
    from hyperloom_multibranch.specialist.agent_onboarding import AgentSpec
    from hyperloom_multibranch.specialist.gate_client import GateClient
    from pathlib import Path

    from hyperloom.hosted.mcp_server import McpServer
    from hyperloom.rounds.workload.workload_envs import WorkloadShape
    from inference_suite.contracts import BaseLaunch
    from hyperloom.measure.compile import ComponentLayout
    from hyperloom.measure.hosted_spec import SpecContext
    from hyperloom.measure.pins import ActiveImage
    from hyperloom.measure.points import CanonicalMeasurement
    from hyperloom.launch.session_base import FrozenBase, ServerBase
    from hyperloom_multibranch.specialist.agent_session import AgentCommand
    from hyperloom_multibranch.specialist.agent_sessions import AgentSandboxes
    from hyperloom_multibranch.specialist.dev_sandbox import DevLeases, SandboxFor
    from hyperloom_multibranch.specialist.model_sessions import ModelSessions
    from hyperloom_multibranch.specialist.tools import WorktreeFor
    from hyperloom_multibranch.toolbox.mcp_tools import SpecialistToolOptions
    from hyperloom_multibranch.toolbox.option_reviews import OptionReviews
    from hyperloom_multibranch.toolbox.toolbox import AcceptanceSetup, RealToolbox

logger = logging.getLogger(__name__)

TOOLBOX_WRITER = "toolbox"
GATE_WRITER = "rule-gate"
BRIEFS_READER = "briefs"
CANONICAL_DIR = "canonical"
#: The file :func:`hyperloom.measure.points.default_canonical` renders the canonical configuration to, in the
#: directory it is given; that module exports no name for it.
RENDERED_CANONICAL = "canonical.yaml"
POINTS_DIR = "points"
#: The AgentX benchmark of an AgentX session, under ``MB-toolbox``.
BENCHMARK_FILE = "benchmark.yaml"
#: A claim's lease on the specialist tools: the runtime renews it every 10 minutes.
CLAIM_TTL_SECONDS = 1800.0
_RUNTIME_PACING = RuntimePacing(claim_ttl_seconds=CLAIM_TTL_SECONDS)
#: Where a machine's render nodes are, one ``renderD*`` for every card a process there can open.
RENDER_NODE_DIR = "/dev/dri"
#: The switch the main flow and the measurement renderer read an AgentX workload from
#: (``hyperloom.common.perf_metric.agentx_enabled``).
AGENTX_ENV = "HYPERLOOM_AGENTX"
#: What an AgentX test spends outside its trace window: the server's boot, which takes minutes for a large model at
#: low tensor parallelism, the replay client's cold-cache warmup before the window opens, and the drain after it. An
#: hour leaves room for both at their slowest; a hung server ends on the toolbox's boot and silence limits.
AGENTX_OUTSIDE_TRACE_SEC = 3600
#: What a test spends besides its server's boot and an AgentX trace window, when the run gives the boot a budget of its
#: own (``Workload.boot_budget_sec``): an InferenceX test's warmup, measured rounds and accuracy evaluation, an AgentX
#: replay's cold-cache warmup and drain. It is what the default boot share leaves of an InferenceX test's default
#: timeout, so a boot budget of 1800 s or less keeps the default attempt timeouts.
OUTSIDE_BOOT_SEC = 1800


@dataclass(frozen=True)
class SessionWiring:
    """What a session's specialist sessions are built on: the peer setup, the repository the branches use, the
    tokens that grant a branch's specialist the MCP service's tools (a grant names the service's URL, so it is issued
    when a specialist starts), each branch's log, the session's briefs, its dev sandboxes, ``None`` when it lends
    none, the canonical configuration the toolbox rendered, which the gate's benchmark client is read from, the
    native trees the branches edit (:func:`native_trees`), the sandboxes autonomous agents run in, and
    ``measurement``, the canonical measurement every test's point is rendered from, on the session's frozen base."""

    setup: PeerSetup
    repo: ExperimentRepo
    tokens: SpecialistTokens
    blackboards: Callable[[str], BranchLogStore]
    briefs: SessionBriefs
    toolbox: RealToolbox
    dev_leases: DevLeases | None
    canonical: Path
    native: Mapping[str, NativeTree]
    agent_sandboxes: AgentSandboxes
    measurement: CanonicalMeasurement

    @property
    def base(self) -> ServerBase:
        """The server half of the session's frozen base launch, which every test starts from; empty for a canonical
        measurement on no base."""

        return served_base(self.measurement)


#: Builds the specialist runtime's session factory, and the worktree of each branch the worktree tools serve, on a
#: session's wiring.
SpecialistSessions = Callable[[SessionWiring], "ModelSessions"]


@dataclass(frozen=True)
class BranchSandboxes:
    """Where a session's dev sandboxes and autonomous agents run: ``dev``, the sandbox of each dev lease, which takes
    ``dev_cards`` unless the specialist asks for others, and ``agents``."""

    dev: SandboxFor
    dev_cards: int
    agents: AgentSandboxes


def branch_sandboxes(backend: ToolboxBackend, setup: PeerSetup, worktrees: WorktreeFor) -> BranchSandboxes:
    """This machine's sandboxes when ``backend`` measures on its cards; else the ``dev`` sandboxes of the hosted
    backend's leases, which have the session's TP cards and see the session directory at the path it has here."""

    from hyperloom_multibranch.specialist.agent_sessions import LocalAgentSandboxes, RemoteAgentSandboxes
    from hyperloom_multibranch.specialist.dev_sandbox import hosted_dev_sandboxes, local_dev_sandboxes

    if backend.on_this_machine:
        return BranchSandboxes(local_dev_sandboxes(worktrees, setup.processes), 1, LocalAgentSandboxes(setup.processes))
    dev = hosted_dev_sandboxes(worktrees, setup.layout.branch_dir)
    return BranchSandboxes(dev, setup.workload.tp, RemoteAgentSandboxes())


@dataclass(frozen=True)
class InferenceXCheckout:
    """The InferenceX client every measurement point names: the commit inference_suite pins it at and the root it is
    staged under, the same for either workload."""

    commit: str
    path: str


class ToolboxBackend(Protocol):
    """Where a session's tests run: it builds the session's toolbox on the blackboard handle, the acceptance setup and
    the instruction sheet's context that every backend shares, and describes the card its tests run on;
    ``on_this_machine`` says whether they run on this machine's cards."""

    on_this_machine: ClassVar[bool]

    def toolbox(
        self, setup: MeasuredSetup, blackboard: LocalBlackboard, acceptance: AcceptanceSetup, spec: SpecContext
    ) -> RealToolbox: ...

    def card(self) -> GpuCard:
        """The card every test runs on; raises :class:`PeersUnavailable` when it cannot be described."""
        ...


@dataclass(frozen=True)
class LocalCards:
    """Tests run in local sandboxes on these cards of this machine, their sandboxes, archive and submit log under
    ``MB-toolbox``. The runners read the inference_suite staging from this host's runner cache, where it is published
    before the toolbox is built; one already published is verified and kept. ``tests_end_by`` is when every test must
    have ended, Unix seconds, in a hosted run measured on these cards (the grant's
    :attr:`~hyperloom_multibranch.scheduling.hosted_run.GrantEnd.tests_end_by`), ``None`` without a grant end."""

    cards: tuple[int, ...]
    tests_end_by: float | None = None
    on_this_machine: ClassVar[bool] = True

    def toolbox(
        self, setup: MeasuredSetup, blackboard: LocalBlackboard, acceptance: AcceptanceSetup, spec: SpecContext
    ) -> RealToolbox:
        from hyperloom.measure.framework.base import image_configs
        from hyperloom.measure.runner import suite_publish
        from hyperloom_multibranch.toolbox.local_hosted import (
            LocalOptions,
            LocalSession,
            OperatorReadRefused,
            build_local_toolbox,
            runner_cache_dir,
        )

        try:
            suite_publish.publish_own_inference_suite(runner_cache_dir(os.environ))
        except suite_publish.SuitePublishError as exc:
            raise PeersUnavailable(f"the inference_suite staging the runners read cannot be published: {exc}") from exc
        layout, operator = setup.layout, setup.workload.operator
        session = LocalSession(layout.toolbox, layout.session_id, self.cards, setup.workload.tp)
        # The tests read private copies of the tables of the aiter this machine's servers import (a vLLM image's
        # site-packages, not an SGLang image's workspace), or a keep that adds rows to a default table is refused.
        # The runners and the agents' leases start from the launch environment, which names the workload's model only
        # when the launching shell did: the model is the workload's, as the renderer serves it.
        options = LocalOptions(
            runner_envs={"MODEL_PATH": workload_environment(setup.workload)["MODEL_PATH"]},
            timeout_sec=attempt_timeout_sec(setup.workload) * setup.test_points,
            boot_budget_sec=setup.workload.boot_budget_sec,
            framework_configs=str(image_configs()),
            tests_end_by=self.tests_end_by,
            operator_reads=None if operator is None else operator.host_reads(),
            operator_checkout=None if operator is None else operator.framework_path,
        )
        try:
            return build_local_toolbox(session, blackboard, acceptance, spec, options=options)
        except OperatorReadRefused as exc:
            raise PeersUnavailable(f"a confined test cannot read a path of the operator's script: {exc}") from exc

    def card(self) -> GpuCard:
        """The card ``amd-smi`` describes for :attr:`cards`; raises :class:`PeersUnavailable` when it describes none or
        more than one kind."""
        try:
            machine = gpu_card.read_cards()
            return gpu_card.one_kind(machine[index] for index in self.cards)
        except (AmdSmiError, ValueError) as exc:
            raise PeersUnavailable(f"the session's cards {list(self.cards)} cannot be described: {exc}") from exc


@dataclass(frozen=True)
class MeasurementHost:
    """What the toolbox measures on: the backend its tests run on, the image they run in (its digest is also the
    base image every recipe must carry, the root recipe's first) and the staged InferenceX client."""

    backend: ToolboxBackend
    image: ActiveImage
    inferencex: InferenceXCheckout


def workload_environment(workload: Workload) -> Mapping[str, str]:
    """The workload as the process environment carries it to the main flow's config renderer, which the toolbox
    renders the canonical measurement and every test's points with, and to the kernel tuning the toolbox runs, which
    takes its backend from ``KERNEL_OPT_BACKEND_ORDER``; ``hyperloom optimize`` exports the same, the model resolved to
    the directory a server loads it from, and ``GPU_TYPE`` the board. An InferenceX workload carries the prompt dataset
    it names; an AgentX one carries :data:`AGENTX_ENV` instead; a scriptable one of the script its framework ships the
    model's registry name. The shape the points run at reaches the renderer as :func:`workload_shape`."""

    shape = workload.inferencex
    if workload.scriptable is not None:
        name_env = model_name_env(workload.framework)
        workload_specific = {} if name_env is None else {name_env: workload.scriptable.model_name}
    elif shape is None:
        workload_specific = {AGENTX_ENV: "1"}
    else:
        workload_specific = {DATASET_PATH_ENV: shape.dataset} if shape.dataset else {}
    return {
        "FRAMEWORK": workload.framework,
        "MODEL_PATH": resolve_serving_model_path(workload.model),
        **workload_specific,
        "GPU_TYPE": workload.gpu_type,
        "KERNEL_OPT_BACKEND_ORDER": workload.kernel_optimizer.value,
    }


def workload_shape(workload: Workload) -> WorkloadShape:
    """The topology, concurrency and precision every point of ``workload`` is rendered at, and for an InferenceX
    workload its sequence lengths and the context it was settled at."""

    from hyperloom.rounds.workload.workload_envs import WorkloadShape

    request = workload.inferencex
    lengths = {} if request is None else {"isl": request.isl, "osl": request.osl}
    context = {} if request is None or request.max_model_len is None else {"max_model_len": request.max_model_len}
    return WorkloadShape(
        tp=workload.tp,
        ep=workload.ep,
        conc=workload.conc,
        precision=workload.precision,
        benchmark_mode=workload.benchmark_mode,
        **lengths,
        **context,
    )


def attempt_timeout_sec(workload: Workload) -> int:
    """How long one attempt of a test of ``workload`` may run on either backend: the toolbox's default for an
    InferenceX workload, and for an AgentX one its trace window (:attr:`Workload.trace_window_sec`) plus
    what the test spends outside it (:data:`AGENTX_OUTSIDE_TRACE_SEC`). A boot budget (``Workload.boot_budget_sec``)
    only lengthens it: an attempt then runs for its trace window, if any, what it spends besides its boot
    (:data:`OUTSIDE_BOOT_SEC`) and that budget when that is longer, and for the default otherwise."""

    from hyperloom_multibranch.toolbox.hosted_executor import DEFAULT_TEST_TIMEOUT_SEC

    trace = workload.trace_window_sec if workload.agentx else 0
    default = trace + AGENTX_OUTSIDE_TRACE_SEC if workload.agentx else DEFAULT_TEST_TIMEOUT_SEC
    if workload.boot_budget_sec is None:
        return default
    return max(default, trace + OUTSIDE_BOOT_SEC + workload.boot_budget_sec)


def _export_workload(workload: Workload, toolbox_dir: Path, image: ActiveImage) -> None:
    """Export :func:`workload_environment` into this process, and remove a ``DATASET_PATH`` the workload does not name:
    a leg resumed in another shell sends what the first leg sent. For an AgentX workload, also write the AgentX benchmark
    ``hyperloom optimize`` generates for it to :data:`BENCHMARK_FILE` in ``toolbox_dir`` and name it in
    ``HYPERLOOM_BENCHMARK_CONFIG``: the canonical measurement is rendered from it. The benchmark serves at the
    workload's EP and names ``image``, the image the session runs on, as its image, and none when that is a stack's
    identity, which no registry serves. It pins the model's directory
    when the model is one, which the command line names by its resolved path. A workload of the operator's own script
    names what that script runs (:func:`~hyperloom_multibranch.scheduling.session_image.export_operator`) first."""

    if workload.operator is not None:
        export_operator(workload.operator, workload.framework, toolbox_dir)
    exported = workload_environment(workload)
    os.environ.update(exported)
    if DATASET_PATH_ENV not in exported:
        os.environ.pop(DATASET_PATH_ENV, None)
    if not workload.agentx:
        return
    from hyperloom.measure.pins import ImageSource

    path = toolbox_dir / BENCHMARK_FILE
    benchmark = AgentXWorkload(
        framework=workload.framework,
        model=workload.model,
        precision=workload.precision,
        tp=workload.tp,
        ep=workload.ep,
        conc=workload.conc,
        model_path=workload.model,
        docker_image=image.ref if image.source is ImageSource.DECLARED else None,
        duration_sec=workload.agentx_duration_sec,
    )
    write_agentx_benchmark(path, benchmark)
    os.environ[BENCHMARK_CONFIG_ENV] = str(path.resolve())


def workload_rule(workload: Workload, blackboard: CommitQuery) -> Rule:
    """The rule a session of ``workload`` is judged on: InferenceX throughput at the workload's conc against the
    PRELUDE bar ``blackboard`` holds, or the AgentX objective with its guards; either within its power budget."""

    if workload.agentx:
        return AgentXRule(workload.agentx_objective, workload.power_budget)
    if workload.scriptable is not None:
        return ScriptableRule(blackboard, workload.conc, workload.latency_budget_ms)
    return InferenceXRule(blackboard, workload.conc, workload.power_budget)


def _canonical(out_dir: Path, workload: Workload, host: MeasurementHost, frozen: BaseLaunch) -> CanonicalMeasurement:
    """The canonical measurement every point of the session is rendered from. The renderer takes the model and the
    runner type only as arguments, so a point never falls back to the shipped YAML's model, and the server half of the
    session's ``frozen`` base too, at each point's level: this process is no Hyperloom session, so an AgentX point is
    seeded with no base it would find. No recipe may set what the workload pins for every point
    (``Workload.pinned_envs``). Raises :class:`PeersUnavailable` when it cannot be rendered."""

    from hyperloom.measure.points import PointError, default_canonical

    try:
        canonical = default_canonical(
            out_dir,
            primary_concurrency=workload.conc,
            model_path=resolve_serving_model_path(workload.model),
            gpu_type=workload.gpu_type,
            inferencex_path=host.inferencex.path,
            frozen_base=frozen,
            shape=workload_shape(workload),
        )
    except PointError as exc:
        raise PeersUnavailable(f"the canonical measurement cannot be taken: {exc}") from exc
    return replace(canonical, pinned_envs=workload.pinned_envs)


def specialist_recall(reports: Path, learnings: ExperienceReader | None = None) -> LessonRecall:
    """The specialists' learnings recall: this session's learnings, then past sessions' learnings ``learnings`` reads
    from the Experience KB and past sessions' lessons from the RSI lesson pool beside the environment's archive, each
    retrieval logged in ``reports``."""

    return LessonRecall(learnings, pool=LessonPool.from_env(), log=RetrievalLog(reports / LEARNINGS_LOG))


class MeasuredSession(NamedTuple):
    """The measuring half of a session's peers: its frozen base, native trees, repository, canonical measurement and
    toolbox, not started."""

    frozen: FrozenBase
    native: Mapping[str, NativeTree]
    repo: GitExperimentRepo
    canonical: CanonicalMeasurement
    toolbox: RealToolbox


def served_base(measurement: CanonicalMeasurement) -> ServerBase:
    """The server half of the frozen base launch ``measurement`` was taken on; empty for one taken on no base."""
    from hyperloom.launch.session_base import ServerBase, server_base

    frozen = measurement.frozen_base
    return ServerBase() if frozen is None else server_base(frozen)


def measured_session(host: MeasurementHost, setup: MeasuredSetup) -> MeasuredSession:
    """What a session on ``host`` measures with. Exports the workload and the card its tests run on into this process
    and freezes the base launch every test runs on in ``MB-toolbox`` unless it froze one. Raises
    :class:`PeersUnavailable` when the card cannot be described, no base frozen or the canonical measurement not taken."""
    layout, workload = setup.layout, setup.workload
    _export_workload(workload, layout.toolbox, host.image)
    card = _publish_session_card(host.backend, workload)
    frozen = freeze_session_base(layout.toolbox, workload, setup.reference_script, setup.inferencex_commit)
    freeze_server_pins(layout.toolbox, frozen.launch, setup.pin_server_args)
    require_image_names_environment(host.image, frozen.launch)
    native = native_trees(os.environ)
    repo = GitExperimentRepo(layout.repo, setup.blobs, native=native)
    canonical = _canonical(layout.toolbox / CANONICAL_DIR, workload, host, frozen.launch)
    return MeasuredSession(frozen, native, repo, canonical, _toolbox(host, setup, repo, canonical, card))


def local_peers(host: MeasurementHost, sessions: SpecialistSessions, setup: PeerSetup) -> Peers:
    """The session's peers on this machine, on what it measures with (:func:`measured_session`, which raises
    :class:`PeersUnavailable`), whose frozen base its component agents are served unless given a launch file.

    Called on the event loop the session runs on. The toolbox is built, not started: the session starts it, and its
    close releases the backend and the sandboxes. The MCP service is started; the session stop stops it. How the
    specialists, sandboxes and tests it launches are isolated is said once here, at WARNING when some are not
    (:func:`~hyperloom_multibranch.scheduling.launch_isolation.announce_launch_isolation`).
    """

    from hyperloom.hosted.mcp_server import McpServer, McpServerConfig
    from hyperloom_multibranch.toolbox.mcp_tools import McpSpecialistTokens, SpecialistToolOptions
    from hyperloom_multibranch.specialist.blocked import BlockedCandidates, register_blocked_tools
    from hyperloom_multibranch.specialist.tools import register_worktree_tools

    layout, workload = setup.layout, setup.workload
    frozen, native, repo, canonical, toolbox = measured_session(host, setup)
    setup = replace(setup, agent_launch=served_launch(frozen, setup.agent_launch))
    reviews = _option_reviews(frozen.launch, toolbox, layout.toolbox)
    served = SpecialistToolOptions(
        option_reviews=reviews, native_server=native_component(workload.framework) is not None, workload=workload.kind
    )
    gate_blackboard = LocalBlackboard(layout.blackboard, Writer(Role.GATE, GATE_WRITER))
    rule = workload_rule(workload, gate_blackboard)

    @cache
    def runtime_blackboard(branch: str) -> LocalBlackboard:
        """The branch's one handle for the session: a handle is a writer of its own, and every inbox cursor holds one
        sequence number per writer, so a handle per MCP call made ``poll_inbox`` answer 91,000 characters after 12 h."""
        return LocalBlackboard(
            layout.blackboard, Writer(Role.SPECIALIST_RUNTIME, branch, branch), briefs=BriefTriggers()
        )

    mcp = McpServer(McpServerConfig(), campaign=layout.session_id)
    briefs = _specialist_briefs(setup, repo)
    _serve_specialist_tools(mcp, toolbox, runtime_blackboard, briefs, served)
    sandboxes = branch_sandboxes(host.backend, setup, lambda branch: built.worktrees(branch))
    isolation = launch_isolation(local=host.backend.on_this_machine)
    announce_launch_isolation(isolation)
    leases = _lend_dev_sandboxes(mcp, setup, toolbox, runtime_blackboard, sandboxes)
    tokens = McpSpecialistTokens(mcp)
    rendered = layout.toolbox / CANONICAL_DIR / RENDERED_CANONICAL
    wiring = SessionWiring(
        setup, repo, tokens, runtime_blackboard, briefs, toolbox, leases, rendered, native, sandboxes.agents, canonical
    )
    built = sessions(wiring)
    register_worktree_tools(mcp, repo=repo, worktrees=built.worktrees)
    gate = RuleGate(gate_blackboard, repo, setup.desk, toolbox)
    register_blocked_tools(mcp, blocked=BlockedCandidates(gate_blackboard, gate), home=asyncio.get_running_loop())
    register_fix_tools(mcp, attachments=toolbox)
    runner = ReproRunner(toolbox, gate_blackboard, toolbox)
    fixes = FixChecking(runner, setup.critic, setup.blobs, _specialist_role(workload))
    judging = Judging(gate, toolbox, rule, setup.blobs, fixes)
    runtime = SpecialistRuntime(runtime_blackboard, judging, built.factory, pacing=_RUNTIME_PACING)
    mcp.start()
    gate_service = GateService(gate_blackboard, toolbox, rule, toolbox)
    regression = RegressionSet(gate_blackboard, runner, repo, pool=session_cases(host.image.digest, gate_blackboard))
    return Peers(
        runtime,
        toolbox,
        repo,
        gate_service,
        mcp,
        briefs,
        host.image.digest,
        gate,
        regression,
        isolation,
        built.dossier_pass,
        leases,
    )


def _option_reviews(base: BaseLaunch, toolbox: RealToolbox, directory: Path) -> OptionReviews | None:
    """The branches' reviews of the options of the base server build ``toolbox``'s tests run, which ``directory``,
    where the session froze ``base``, keeps from its first leg on
    (:func:`~hyperloom.measure.runner.native.session_options.record_session_options`); ``None``, and nothing kept, for
    a toolbox that lays no base build. The build is asked in this process's environment under what ``toolbox`` runs it
    with, its executables first on ``PATH`` as in a runner. Raises :class:`PeersUnavailable` when it cannot list its
    options."""

    from hyperloom.measure.farm import prepend_base_bins
    from hyperloom.measure.runner.native.session_options import record_session_options, session_options
    from hyperloom_multibranch.toolbox.option_reviews import OptionReviews
    from inference_suite import FrameworkProbeError

    if not toolbox.base_probe_env:
        return None
    env = {**os.environ, **toolbox.base_probe_env}
    prepend_base_bins(env)
    try:
        record_session_options(directory, base.framework, env)
    except FrameworkProbeError as exc:
        raise PeersUnavailable(f"the session's server cannot list its options: {exc}") from exc
    kept = session_options(directory)
    if kept is None:
        return None
    inventory = kept.inventory
    logger.info(
        "%s lists %d options, %d of them not set by the base launch",
        inventory.program,
        len(inventory.options),
        len(inventory.unset),
    )
    return OptionReviews(directory, inventory)


def _publish_session_card(backend: ToolboxBackend, workload: Workload) -> GpuCard:
    """Publish the card ``backend``'s tests run on as the session's and return it; warns when its own label is not the
    workload's GPU type, which stays the session's."""

    card = backend.card()
    gpu_card.publish_session_card(card)
    named = gpu_card.board_label(card.name)
    if named and named != workload.gpu_type:
        logger.warning(
            "the GPU type is given as %r, but the cards are %r (%s); recipes and KB rows are looked up under %r",
            workload.gpu_type,
            named,
            card.describe(),
            workload.gpu_type,
        )
    return card


def _toolbox(
    host: MeasurementHost, setup: MeasuredSetup, repo: ExperimentRepo, canonical: CanonicalMeasurement, card: GpuCard
) -> RealToolbox:
    """The session's toolbox on ``host``'s backend, every test's points rendered from ``canonical``, the session's
    canonical measurement, and compiled from the session's blob store; every instruction sheet names ``card``. A plain
    explore runs no accuracy evaluation: the rule gate judges it on throughput, and the confirm that follows a
    candidate runs the evaluation."""

    from hyperloom.measure.compile import EnvironmentCompiler
    from hyperloom.measure.hosted_spec import SpecContext
    from hyperloom_multibranch.toolbox.agentx_checkpoint import CheckpointReferences
    from hyperloom_multibranch.toolbox.planner import HostedPlanner
    from hyperloom_multibranch.toolbox.quality_reference import session_quality_reference
    from hyperloom_multibranch.toolbox.toolbox import AcceptanceSetup

    layout, workload, image = setup.layout, setup.workload, host.image
    compiler = EnvironmentCompiler(setup.blobs, image.digest)
    spec = SpecContext(
        image_ref=image.ref,
        image_digest=image.digest,
        gpu_type=workload.gpu_type,
        blobs=setup.blobs,
        blob_root=str(setup.blobs.root),
        card=card,
        operator_scripts=host.backend.on_this_machine,
        declared=workload.declared,
    )
    quality = session_quality_reference(layout.toolbox, workload)
    planner = HostedPlanner(compiler, canonical, layout.toolbox / POINTS_DIR, quality)
    blackboard = LocalBlackboard(layout.blackboard, Writer(Role.TOOLBOX, TOOLBOX_WRITER))
    checkpoint = None
    if workload.kind is WorkloadKind.AGENTX:
        checkpoint = CheckpointReferences(setup.agentx_early_stop, workload.agentx_objective, blackboard)
    acceptance = AcceptanceSetup(
        repo,
        planner,
        image.digest,
        workload_kind=workload.kind,
        explore_accuracy=False,
        checkpoint=checkpoint,
        golden=_golden_lookup(layout.toolbox, workload),
    )
    return host.backend.toolbox(setup, blackboard, acceptance, spec)


def _golden_lookup(toolbox_dir: Path, workload: Workload) -> GoldenLookup | None:
    """How acceptance reads the golden acceptance of a draft a candidate turns on: from the staged InferenceX, for the
    model of the base launch frozen in ``toolbox_dir``; ``None`` for an AgentX workload and for one that sends a
    prompt dataset, whose prompts are real."""

    from hyperloom.orchestrator.state.golden_lookup import session_golden_lookup

    if workload.inferencex is None or workload.inferencex.dataset:
        return None
    return session_golden_lookup(toolbox_dir, workload.framework)


def _specialist_briefs(setup: PeerSetup, repo: GitExperimentRepo) -> SessionBriefs:
    """The briefs the session's specialists are given, read as an observer of the blackboard, with their learnings
    recall (:func:`specialist_recall`) and past sessions' tests from the environment's Experience KB."""

    readers = experience_readers(setup.workload.kind)
    learnings = specialist_recall(setup.layout.reports, readers.learnings)
    return SessionBriefs(
        LocalBlackboard(setup.layout.blackboard, Writer(Role.OBSERVER, BRIEFS_READER)),
        experiences=readers.tests,
        metric=setup.workload.metric,
        learnings=learnings,
        repo=repo,
        stack_slot=repo.stack_kernel_slot,
        menus=session_menus(setup.workload.metric, setup.layout.reports),
        cases=CasePool.from_env(),
    )


def _serve_specialist_tools(
    mcp: McpServer,
    toolbox: RealToolbox,
    blackboards: Callable[[str], LocalBlackboard],
    briefs: SessionBriefs,
    served: SpecialistToolOptions,
) -> None:
    """Register the specialists' toolbox and blackboard tools on ``mcp``, calling the toolbox on the session's loop and
    briefing each branch from ``briefs``; ``served`` holds the session's option reviews, when it laid any, and whether
    it builds its server, whose baseline tests every branch then reads."""

    from hyperloom_multibranch.toolbox.mcp_tools import register_specialist_tools

    options = replace(
        served,
        claim_ttl_seconds=CLAIM_TTL_SECONDS,
        toolbox_loop=asyncio.get_running_loop(),
        learnings=briefs.learnings,
        briefing_for=briefs.for_branch,
        analysis=toolbox,
    )
    register_specialist_tools(mcp, toolbox=toolbox, blackboards=blackboards, options=options)


def _lend_dev_sandboxes(
    mcp: McpServer,
    setup: PeerSetup,
    toolbox: RealToolbox,
    blackboards: Callable[[str], LocalBlackboard],
    sandboxes: BranchSandboxes,
) -> DevLeases | None:
    """The session's dev sandboxes on ``toolbox``'s cards, their tools registered on ``mcp`` for the session's loop;
    ``None``, and no tools, when ``setup`` lends none. The branch's worktree ``sandboxes`` import is read only when a
    lease is granted, after the MCP service starts, so it may be of a session built after this call."""

    if setup.dev_leases < 1:
        return None
    from hyperloom_multibranch.specialist.dev_sandbox import DevLeases, DevLimits, register_dev_sandbox_tools

    limits = DevLimits(cap=setup.dev_leases, cards=sandboxes.dev_cards)
    leases = DevLeases(toolbox, sandboxes.dev, blackboards, limits=limits)
    register_dev_sandbox_tools(mcp, leases=leases, home=asyncio.get_running_loop())
    return leases


def render_nodes() -> int:
    """How many render nodes, ``renderD*`` in :data:`RENDER_NODE_DIR`, this machine holds: one for every card a
    process here can open, so a container a device plugin gave some of a node's cards holds theirs alone."""

    from pathlib import Path

    try:
        return sum(1 for node in Path(RENDER_NODE_DIR).iterdir() if node.name.startswith("renderD"))
    except OSError:
        return 0


def machine_cards() -> tuple[int, ...]:
    """The cards of this machine the session may use: the absolute ids its visible-device masks leave it
    (:func:`~hyperloom_common.visible_devices.effective_devices`), or, when none is set, as many as ``rocm-smi`` shows from card 0; none when neither shows any. Raises
    :class:`PeersUnavailable` when ``rocm-smi`` shows more cards than this machine holds render nodes
    (:func:`render_nodes`): in a container given some of a node's cards it shows them all, and a test leased one it
    was not given could not open it.

    The ids are absolute because every sandbox's ``ROCR_VISIBLE_DEVICES`` is set to its leased cards in place of the
    mask this process runs under; a mask of device UUIDs names no id, so it leaves no card. The main flow resolves its
    whole-machine pool by the same rule (``hyperloom.orchestrator.bus.gpu_pool``), which the scheduler does not load.
    """

    from hyperloom_common.visible_devices import detect_gpu_count, effective_devices, parse_device_list

    devices = effective_devices(os.environ)
    if devices is not None:
        return tuple(parse_device_list(devices))
    shown, nodes = detect_gpu_count(), render_nodes()
    if shown > nodes:
        raise PeersUnavailable(
            f"rocm-smi shows {shown} cards, more than the {nodes} this machine can open (its render nodes,"
            f" {RENDER_NODE_DIR}/renderD*): name the cards it was given in ROCR_VISIBLE_DEVICES"
        )
    return tuple(range(shown))


def measurement_host(env: Mapping[str, str], backend: ToolboxBackend) -> MeasurementHost:
    """``backend``, the image ``env`` names and the staged InferenceX client (:func:`staged_client`); raises
    :class:`PeersUnavailable` when the image cannot be pinned, an unnamed image included, or the client is not
    staged."""

    from hyperloom.measure.pins import ImagePinError, active_image

    try:
        image = active_image(env)
    except ImagePinError as exc:
        raise PeersUnavailable(f"the measurement image cannot be pinned: {exc}") from exc
    return MeasurementHost(backend, image, staged_client())


def staged_client() -> InferenceXCheckout:
    """The InferenceX client inference_suite staged in this application's tool cache at its pin, which every round of
    either workload runs; raises :class:`PeersUnavailable` when the cache holds no staging that verifies."""

    from hyperloom.rounds.suite.rounds import staged_tool_cache
    from inference_suite import INFERENCEX_CLIENT_COMMIT, inferencex_root, verified_manifest_sha256

    tool_cache = staged_tool_cache()
    if verified_manifest_sha256(tool_cache) is None:
        raise PeersUnavailable(
            f"no inference_suite staging that verifies is in {tool_cache}: "
            f"run python -m inference_suite stage --tool-cache {tool_cache}"
        )
    return InferenceXCheckout(INFERENCEX_CLIENT_COMMIT, str(inferencex_root(tool_cache)))


def machine_parallel_tests(tp: int) -> int:
    """How many tests of ``tp`` cards the local toolbox runs at once on this machine's cards; raises ``ValueError``
    when a test of ``tp`` cards does not fit on them, or its cards cannot be told (:func:`machine_cards`)."""

    from hyperloom_multibranch.toolbox.local_hosted import max_parallel_tests

    try:
        cards = machine_cards()
    except PeersUnavailable as exc:
        raise ValueError(str(exc)) from exc
    return max_parallel_tests(len(cards), tp)


def specialist_model(env: Mapping[str, str]) -> str:
    """The model every specialist of a session runs on: the one ``env`` names for the backend its specialists run
    (:func:`specialist_command`); raises ValueError as that does."""

    return resolve_forge_llm_model(resolve_agent_backend(env), env=env)


def specialist_command(env: Mapping[str, str]) -> AgentCommand:
    """The agent CLI every specialist of a session runs, on :func:`specialist_model`: that of the backend
    ``INFERENCE_OPTIMIZER_AGENT_BACKEND`` names in ``env``, as it names the main flow's, else of the one ``env`` is
    credentialed for, as that backend finds it
    (:meth:`~hyperloom_multibranch.specialist.backends.base.AgentBackend.executable`). The DeepSeek Harness runs only
    when named. Raises :class:`PeersUnavailable` when that CLI is not installed, or the harness has no gateway, and
    ValueError when the variable names no backend, or the harness without its SDK installed. A model the price sheet
    does not list records its tokens only, which the command line accepts only without a dollar cap, and says so
    here."""

    from hyperloom_multibranch.specialist.agent_session import AgentCommand

    backend = resolve_agent_backend(env)
    try:
        executable = BACKENDS[backend].executable(env)
    except BackendUnavailable as exc:
        raise PeersUnavailable(str(exc)) from exc
    model = specialist_model(env)
    if price_of(model) is None:
        logger.warning("the specialists run on %s, which the price sheet does not list: they record tokens only", model)
    return AgentCommand(backend, executable, model)


def require_framework_package(framework: str) -> None:
    """Check that this host holds the source the specialists' worktrees of ``framework`` branch off, its installed
    package or the checkout it is built from, and the build store (``HYPERLOOM_BUILD_STORE``) a checkout is built
    into; raises :class:`PeersUnavailable` when ``framework`` has no package layout, its source cannot be a base or
    its checkout cannot be built."""

    from hyperloom.common.outside_facts.component_layout import CHECKOUT_BASE
    from hyperloom.measure.jit.native.config import BUILD_STORE_ENV

    layout = _framework_source(framework)
    if layout.spec.source_base == CHECKOUT_BASE and not os.environ.get(BUILD_STORE_ENV, "").strip():
        raise PeersUnavailable(
            f"{framework} is built from its checkout and this host has no build store ({BUILD_STORE_ENV}): source the"
            " build.env that hyperloom_multibranch.toolbox.build_setup writes"
        )


def _specialist_role(workload: Workload) -> str:
    """The workload as the specialists' role prompt names it."""

    shape = workload.inferencex
    requests = (
        f"AgentX trace replay graded on {workload.agentx_objective.title} ({workload.metric})"
        if shape is None
        else f"ISL {shape.isl}, OSL {shape.osl}"
    )
    if workload.operator is not None:
        requests = f"the operator's own server-less script graded on its reported throughput ({workload.metric})"
    elif workload.scriptable is not None:
        requests = f"a server-less script graded on images per second ({workload.metric}) and image quality"
    return (
        f"{workload.model_basename} on {workload.framework}, {workload.precision}, TP {workload.tp}, "
        f"{requests}, concurrency {workload.conc}, {workload.gpu_type}"
    )


#: The TTL a specialist caches its prompt at on an InferenceX workload, where it waits for a test in the same
#: conversation past the CLI's default of 5 minutes and would write the whole conversation to the cache again.
INFERENCEX_PROMPT_CACHE_TTL = "1h"


def specialist_env(workload: Workload, backend: AgentBackend) -> dict[str, str]:
    """The environment a branch's specialist runs ``backend``'s CLI with: the main flow's allowlisted one, which
    carries the prompt-cache TTL an operator sets, with the operator's variables only that CLI reads
    (``backend.operator_env``) and with :data:`INFERENCEX_PROMPT_CACHE_TTL` for each TTL the CLI reads
    (``backend.prompt_cache_ttl_env``) and the environment lacks on an InferenceX workload; on an AgentX one, whose
    test outlasts even an hour's cache, the CLI keeps its own default."""

    from hyperloom.orchestrator.specialists.agent_runner import build_specialist_env

    env = dict(build_specialist_env())
    for name in backend.operator_env:
        if os.environ.get(name, "").strip():
            env[name] = os.environ[name]
    if not workload.agentx:
        for name in backend.prompt_cache_ttl_env:
            env.setdefault(name, INFERENCEX_PROMPT_CACHE_TTL)
    return env


def model_backed_sessions(command: AgentCommand) -> SpecialistSessions:
    """Sessions that run ``command`` for every branch's specialist, in a worktree of the workload's framework, and
    each branch's third-party agent in a sandbox leased from the session's toolbox (``wiring.agent_sandboxes``), given
    the gate's benchmark client of the session's canonical configuration; a session that runs no agent reads no
    canonical.

    The CLI runs on :func:`specialist_env`, the main flow's allowlisted specialist environment with an InferenceX
    workload's prompt-cache TTL, through a local AI work socket whose resource log is under ``MB-logs``; its worktrees branch off one source base at ``MB-source``, and each launch rebuilds the
    branch's brief at the head it starts from.
    """

    def build(wiring: SessionWiring) -> ModelSessions:
        from hyperloom_multibranch.specialist.agent_session import AgentSetup, local_runner
        from hyperloom_multibranch.specialist.agent_sessions import AgentSessions, with_agents
        from hyperloom_multibranch.specialist.component_agent import served_on
        from hyperloom_multibranch.specialist.model_sessions import model_sessions
        from hyperloom_multibranch.specialist.prompts import RoleServer, RoleWorkload, role_prompt
        from hyperloom_multibranch.specialist.worktree import SourceBase, with_optional_aiter

        layout, workload = wiring.setup.layout, wiring.setup.workload
        profiled = torch_profiled(workload.framework)
        objective = workload.agentx_objective if workload.agentx else None
        named, own = _specialist_role(workload), workload.operator is not None
        agent = AgentSetup(
            command=command,
            role=role_prompt(
                RoleWorkload(named, workload.kind, objective, workload.latency_budget_ms, own, workload.power_budget),
                references=wiring.setup.references,
                server=RoleServer(
                    wiring.base, (workload.framework,), layout.toolbox, profiled, read_server_pins(layout.toolbox)
                ),
                dev_leases=wiring.dev_leases.limits.cap if wiring.dev_leases else 0,
                native=wiring.native,
            ),
            env=specialist_env(workload, command.cli),
            runner=local_runner(layout.logs),
            tokens=wiring.tokens,
            processes=wiring.setup.processes,
            repo=wiring.repo,
            briefs=wiring.briefs.text,
            dev_leases=wiring.dev_leases,
            readable=specialist_readable(wiring.setup.references, workload, wiring.base, layout.root),
            lease_area=_lease_area(wiring),
            profiled=profiled,
        )
        open_sessions = partial(
            model_sessions,
            agent,
            base=SourceBase(layout.source, native=wiring.native),
            branch_dir=layout.branch_dir,
            blackboard_for=wiring.blackboards,
        )
        native = tuple(component for component in wiring.native if component != workload.framework)
        sessions = with_optional_aiter(
            lambda components: open_sessions(components=components), layout.source, workload.framework, native
        )
        setup = wiring.setup
        agents = AgentSessions(
            _agent_spec(workload, setup.agent_pack, setup.agent_launch, setup.agent_port, setup.agent_review),
            command,
            agent.env,
            wiring.toolbox,
            wiring.repo,
            wiring.agent_sandboxes,
            partial(served_on, wiring.measurement),
            client=_gate_client(wiring) if wiring.setup.agents else None,
            dossier=wiring.setup.agent_dossier or None,
            maps=wiring.setup.agent_maps,
            least_run_seconds=wiring.setup.agent_share_minutes * 60.0,
        )
        return with_agents(sessions, agents, branch_dir=layout.branch_dir, blackboard_for=wiring.blackboards)

    return build


def _gate_client(wiring: SessionWiring) -> GateClient:
    """The gate's client of the session's rendered canonical configuration, an AgentX replay bounded as one attempt of
    a test is; raises :class:`PeersUnavailable` when the session's base or staged tools cannot run one."""

    from hyperloom.rounds.suite.rounds import SuiteRoundRefused
    from hyperloom_multibranch.specialist.gate_client import read_gate_client

    try:
        return read_gate_client(
            wiring.canonical, wiring.setup.layout.toolbox, attempt_timeout_sec(wiring.setup.workload)
        )
    except SuiteRoundRefused as exc:
        raise PeersUnavailable(f"the gate's client cannot be given to the session's agents: {exc}") from exc


def specialist_readable(
    references: Mapping[str, Path], workload: Workload, base: ServerBase, session: Path
) -> tuple[Path, ...]:
    """What every specialist of the session at ``session`` reads besides its own trees: the reference directories the
    session copied in, the directory its workload's model is served from when that is one here, what the
    session's ``base`` launch names of its models for a server built from its checkout
    (:func:`~hyperloom.orchestrator.specialists.model_dirs.launch_model_reads`), and the option inventory the session
    laid in its toolbox directory, that file alone."""

    from pathlib import Path

    from hyperloom.measure.runner.native.server_options import inventory_path
    from hyperloom.orchestrator.specialists.model_dirs import launch_model_reads
    from hyperloom_multibranch.scheduling.layout import SessionLayout

    model = resolve_serving_model_path(workload.model)
    served = (Path(os.path.abspath(model)),) if model and os.path.isdir(model) else ()
    models = launch_model_reads(workload.framework, model, base.args, session)
    options = inventory_path(SessionLayout(session).toolbox)
    return (*references.values(), *served, *models, *(() if options is None else (options,)))


def _lease_area(wiring: SessionWiring) -> Callable[[str], Path] | None:
    """Where the roots of a branch's dev leases are made, for its specialist to read: its holder's area of this
    machine's leases, or its directory's ``dev`` on the shared storage a hosted lease's sandbox roots in; ``None``
    when the session lends none."""

    from hyperloom_common.shared_storage import make_shared_dirs
    from hyperloom_multibranch.specialist.dev_sandbox import DEV_DIR
    from hyperloom_multibranch.toolbox.local_hosted import LocalHostedToolbox

    if wiring.dev_leases is None:
        return None
    toolbox = wiring.toolbox
    if isinstance(toolbox, LocalHostedToolbox):
        return toolbox.leases.holder_area
    branch_dir = wiring.setup.layout.branch_dir
    return lambda branch: make_shared_dirs(branch_dir(branch) / DEV_DIR)


def native_trees(environ: Mapping[str, str]) -> dict[str, NativeTree]:
    """The tree each native component's build compiles, in the build sources' checkout of the commit the image
    installs, by component; none on a host that builds no native code (``HYPERLOOM_BUILD_STORE`` unset).

    The toolbox refuses to start on a host whose checkouts are not in place, so they are read as they are. A recipe
    that builds from the repository root (vLLM's) has no tree to lay out beside the framework's and is left out, and a
    component built from the checkout the session pins (llama.cpp) has none either: the source base lays out that
    checkout as the component's own source.
    """

    from pathlib import Path

    from hyperloom.measure.jit.native.config import BUILD_STORE_ENV
    from hyperloom.measure.runner.native.recipes import native_recipes
    from hyperloom_multibranch.toolbox.build_preflight import image_upstreams
    from hyperloom_multibranch.toolbox.native_builds import BUILD_IMAGE_ROOT_ENV, BUILD_SOURCES_ENV

    if not environ.get(BUILD_STORE_ENV, "").strip():
        return {}
    sources, recipes = Path(environ[BUILD_SOURCES_ENV]), native_recipes()
    trees = {}
    for upstream in image_upstreams(Path(environ[BUILD_IMAGE_ROOT_ENV])):
        checkout, source_dir = sources / upstream.component / upstream.ref, recipes[upstream.component].source_dir
        if not source_dir:
            logger.warning(
                "%s builds from its repository root, so its native sources are not laid out", upstream.component
            )
            continue
        origin = subprocess.run(
            ["git", "-C", str(upstream.checkout or checkout), "remote", "get-url", "origin"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        trees[upstream.component] = NativeTree(SourceRoot(source_dir, checkout / source_dir), origin, upstream.ref)
    return trees


def _agent_spec(
    workload: Workload, pack: str = "", launch: str = "", port: int = AGENT_PORT, review: str = ""
) -> AgentSpec:
    """What every agent of a session of ``workload`` is asked to optimize, a component agent on ``pack`` when one is
    named, served the launch in the file ``launch`` with the root's added when one is given, its own review gate
    handed over as ``review`` says; the root's launch, the workspace, the cards and a port block from ``port`` on are
    each branch's own. Its workload names an InferenceX one's request shape and an AgentX one's trace window
    (``duration_s``)."""

    from hyperloom_multibranch.specialist.agent_onboarding import AgentSpec

    shape = workload.inferencex
    requests = {"kind": workload.kind.value, "conc": workload.conc}
    if shape is not None:
        requests.update(isl=shape.isl, osl=shape.osl)
    if workload.agentx:
        requests.update(duration_s=workload.trace_window_sec)
    return AgentSpec(
        model=resolve_serving_model_path(workload.model),
        framework=workload.framework,
        tp=workload.tp,
        precision=workload.precision,
        gpu_type=workload.gpu_type,
        workload=requests,
        metric=workload.metric,
        server_args="",
        envs={},
        workspace="",
        cards=(),
        seconds=0.0,
        port=port,
        ep=workload.ep,
        pack=pack or None,
        launch=launch or None,
        review=review,
    )


def load_peers(workload: Workload, *, tests_end_by: float | None = None) -> PeerFactory:
    """The factory of the real peers of a session of ``workload`` whose tests run on this machine's cards, ending by
    ``tests_end_by`` (:class:`LocalCards`); raises :class:`PeersUnavailable` when this machine cannot run them.

    It creates nothing, so the command line calls it before the session directory exists.
    """

    require_local_model(workload)
    require_ready_cards(workload, cards := machine_cards())
    return peers_on(measurement_host(os.environ, LocalCards(cards, tests_end_by)), workload)


def require_local_model(workload: Workload) -> None:
    """Check that ``workload``'s model resolves to a directory on this machine (:func:`resolve_serving_model_path`);
    raises :class:`PeersUnavailable` naming where it was looked for otherwise. A local test's server runs with its
    sandbox directory as its home, so a hub id finds none of this host's Hugging Face cache and is fetched from the
    hub."""

    served = resolve_serving_model_path(workload.model)
    if not os.path.isdir(served):
        base = os.environ.get("HL_MODEL_BASE", "")
        raise PeersUnavailable(
            f"the model {workload.model} is no directory on this machine (HL_MODEL_BASE={base!r}, nor in the "
            "Hugging Face cache): pass --model the checkpoint's directory, or set HL_MODEL_BASE to the directory "
            "holding it under its repository name"
        )


def served_frameworks() -> tuple[str, ...]:
    """The frameworks whose source the specialists' worktrees branch off this host holds
    (:func:`require_framework_package`), in the framework registry's order."""

    served = []
    for framework in names():
        try:
            _framework_source(framework)
        except PeersUnavailable:
            continue
        served.append(framework)
    return tuple(served)


def _framework_source(framework: str) -> ComponentLayout:
    """The layout of ``framework``'s package, whose source this host holds; raises :class:`PeersUnavailable` when it
    has none, or its source cannot be a base."""

    from hyperloom.measure.compile import COMPONENT_LAYOUTS, UnsupportedComponentError, locate_source

    layout = COMPONENT_LAYOUTS.get(framework)
    if layout is None:
        raise PeersUnavailable(
            f"the framework {framework} has no package layout the specialists' worktrees can use; --framework names the"
            " one this host serves"
        )
    try:
        locate_source(layout)
    except UnsupportedComponentError as exc:
        raise PeersUnavailable(
            f"the {framework} source the specialists change cannot be laid out: {exc}; --framework names the one this"
            " host serves"
        ) from exc
    return layout


def peers_on(host: MeasurementHost, workload: Workload) -> PeerFactory:
    """The factory of the real peers of a session of ``workload`` measured on ``host``; raises
    :class:`PeersUnavailable` when the image lacks the framework's package or the agent CLI is not installed. Creates
    nothing: a session of the operator's own checkout runs on the snapshot of it the command line takes."""

    if workload.operator is None:
        require_framework_package(workload.framework)
    command = specialist_command(os.environ)
    return partial(local_peers, host, model_backed_sessions(command))


__all__ = [
    "AGENTX_ENV",
    "CLAIM_TTL_SECONDS",
    "GATE_WRITER",
    "INFERENCEX_PROMPT_CACHE_TTL",
    "InferenceXCheckout",
    "LocalCards",
    "MeasurementHost",
    "RENDER_NODE_DIR",
    "SessionWiring",
    "MeasuredSession",
    "SpecialistSessions",
    "ToolboxBackend",
    "load_peers",
    "require_local_model",
    "local_peers",
    "machine_cards",
    "machine_parallel_tests",
    "measured_session",
    "served_base",
    "measurement_host",
    "model_backed_sessions",
    "peers_on",
    "render_nodes",
    "require_framework_package",
    "served_frameworks",
    "specialist_command",
    "specialist_env",
    "specialist_model",
    "specialist_recall",
    "workload_environment",
    "workload_shape",
    "workload_rule",
]
