# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The real peers of a training session: the experiment repository, the training toolbox, the training rule's gate
service, the specialist runtime and the MCP service that serves the specialists their tools.

They are :func:`~.local_peers.local_peers`' peers with what a training session measures in place of a server's: no
base launch is frozen and no canonical measurement rendered (a test runs the session's bench script from the framework
checkout, :mod:`hyperloom_multibranch.training`); the root recipe is that checkout at its ``HEAD``
(:func:`~.prelude_reader.launched_root` reads it from ``FRAMEWORK_REPO_PATH``), and the specialists' worktrees are laid
out from it as the framework's tree layout. Tests run on a node rgpu holds on the workload's cluster, so the agents run
on this machine, where the LLM API is, and only the tests use GPUs; with no cluster named they run on this machine's
cards.
"""

from __future__ import annotations

import asyncio
import os
import secrets
import shutil
import subprocess
from collections.abc import Callable, Mapping
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hyperloom_multibranch.blackboard import BriefTriggers, LocalBlackboard
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from hyperloom_multibranch.repo.git_repo import GitExperimentRepo
from hyperloom_multibranch.rulegate.gate import RuleGate
from hyperloom_multibranch.rulegate.regression import RegressionSet, ReproRunner
from hyperloom_multibranch.rulegate.rules import TrainingRule
from hyperloom_multibranch.rulegate.service import GateService
from hyperloom_multibranch.scheduling.launch_isolation import announce_launch_isolation, launch_isolation
from hyperloom_multibranch.scheduling.experience_kb import experience_readers
from hyperloom_multibranch.scheduling.local_peers import (
    BRIEFS_READER,
    CLAIM_TTL_SECONDS,
    GATE_WRITER,
    TOOLBOX_WRITER,
    _serve_specialist_tools,
    specialist_command,
    specialist_env,
    specialist_recall,
)
from hyperloom_multibranch.scheduling.peers import PeerFactory, Peers, PeerSetup, PeersUnavailable
from hyperloom_multibranch.scheduling.prelude_reader import MB_FRAMEWORK_REPO_ENV, MB_FRAMEWORK_VERSION_ENV
from hyperloom_multibranch.scheduling.settings import TrainingShape, Workload
from hyperloom_multibranch.specialist.fix_check import FixChecking
from hyperloom_multibranch.specialist.judging import Judging
from hyperloom_multibranch.specialist.runtime import RuntimePacing, SpecialistRuntime

if TYPE_CHECKING:
    from hyperloom.measure.pins import ActiveImage
    from hyperloom_multibranch.blackboard.rsi.briefing import SessionBriefs
    from hyperloom_multibranch.contracts.toolbox import SpecialistTokens
    from hyperloom_multibranch.specialist.agent_session import AgentCommand
    from hyperloom_multibranch.specialist.model_sessions import ModelSessions
    from hyperloom_multibranch.training.planner import TrainingPlanner
    from hyperloom_multibranch.training.transport import Transport

#: How long rgpu keeps the session's node with nothing running before it gives it back: the session's own gaps
#: between tests are shorter, so this only releases a node a session that died left behind.
RGPU_IDLE = "60m"
#: The file in the toolbox directory that names the rgpu session the training tests run on.
RGPU_SESSION_RECORD = "rgpu_session"


def _transport(shape: TrainingShape, toolbox_dir: Path, session_id: str) -> Transport:
    from hyperloom_multibranch.training.transport import LocalTransport, RgpuSessionPlan, RgpuTransport

    if not shape.rgpu_cluster:
        return LocalTransport(toolbox_dir / "runs")
    plan = RgpuSessionPlan(
        shape.rgpu_cluster, shape.rgpu_hours, RGPU_IDLE, toolbox_dir / RGPU_SESSION_RECORD, shape.rgpu_account
    )
    return RgpuTransport(plan, owner=f"hyperloom-{session_id}")


def _checkout_head(checkout: Path) -> str:
    done = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


def _training_sessions(
    command: AgentCommand,
    setup: PeerSetup,
    repo: GitExperimentRepo,
    tokens: SpecialistTokens,
    blackboards: Callable[[str], LocalBlackboard],
    briefs: SessionBriefs,
) -> ModelSessions:
    """The specialists' sessions: ``command`` in a worktree of the framework's tree for each branch, under the training
    role."""

    from hyperloom.orchestrator.specialists.agent_runner import Liveness, LocalAgentRunner
    from hyperloom_multibranch.specialist.agent_session import SPECIALIST_LOST_AFTER_S, AgentSetup
    from hyperloom_multibranch.specialist.model_sessions import model_sessions
    from hyperloom_multibranch.specialist.worktree import SourceBase
    from hyperloom_multibranch.training.backends import training_backend
    from hyperloom_multibranch.training.executor import TrainingSetup
    from hyperloom_multibranch.training.specialists import readable, training_role

    layout, workload = setup.layout, setup.workload
    backend = training_backend(workload.framework)
    checkout = Path(workload.training.checkout)
    outputs = TrainingSetup(checkout, workload.training.bench_script, workload.gpu_type, workload.tp, layout.toolbox)
    agent = AgentSetup(
        command=command,
        role=training_role(backend, _specialist_role(workload), workload.gpu_type, checkout, layout.root),
        env=specialist_env(workload),
        runner=LocalAgentRunner(session_dir=layout.logs, liveness=Liveness(lost_after_seconds=SPECIALIST_LOST_AFTER_S)),
        tokens=tokens,
        processes=setup.processes,
        repo=repo,
        briefs=briefs.text,
        readable=readable(checkout, outputs.output_dir("").parent, setup.references),
        profiled=False,
    )
    return model_sessions(
        agent,
        base=SourceBase(layout.source),
        components=(workload.framework,),
        branch_dir=layout.branch_dir,
        blackboard_for=blackboards,
    )


def _training_briefs(setup: PeerSetup, repo: GitExperimentRepo) -> SessionBriefs:
    """The briefs the session's specialists are given: :func:`~.local_peers.local_peers`' briefs without the direction
    menus and correctness cases, whose families (speculative decoding, weight quantization, a server's fast paths)
    are an inference session's."""

    from hyperloom_multibranch.blackboard.rsi.briefing import SessionBriefs

    readers = experience_readers(setup.workload.kind)
    return SessionBriefs(
        LocalBlackboard(setup.layout.blackboard, Writer(Role.OBSERVER, BRIEFS_READER)),
        experiences=readers.tests,
        metric=setup.workload.metric,
        learnings=specialist_recall(setup.layout.reports, readers.learnings),
        repo=repo,
        stack_slot=repo.stack_kernel_slot,
    )


def _specialist_role(workload: Workload) -> str:
    from hyperloom_multibranch.training.backends import training_backend

    return (
        f"{workload.model_basename} {workload.precision} pretraining on Primus with "
        f"{training_backend(workload.framework).name}, one node of {workload.tp} {workload.gpu_type} GPUs, graded on "
        "tokens/s/GPU"
    )


def _candidate_planner(repo: GitExperimentRepo, planner: TrainingPlanner):
    """How the kernel check plans the candidate a specialist names by its parent commit and delta document."""

    from hyperloom.contracts.measurement import MeasurementError, Purpose, TestKind, TestRequest
    from hyperloom.contracts.recipe import RecipeDelta, RecipeError

    async def plan(parent_commit: str, delta: Mapping[str, Any]):
        try:
            change = RecipeDelta.from_document(delta)
        except (MeasurementError, ValueError, TypeError) as error:
            raise RecipeError(f"the delta is not a recipe delta: {error}") from error
        request = TestRequest(
            kind=TestKind.TEST,
            purpose=Purpose.EXPLORE,
            branch_id="kernel-check",
            parent_commit=parent_commit,
            delta=change,
        )
        return planner.plan(request, await repo.read_recipe(parent_commit))

    return plan


def training_peers(command: AgentCommand, image: ActiveImage, setup: PeerSetup) -> Peers:
    """The session's peers; exports the framework checkout as ``FRAMEWORK_REPO_PATH`` (the root recipe and the
    specialists' source base read it) and the checkout's commit as the framework version it records. Called on the
    event loop the session runs on; the toolbox is built, not started (its start readies the node), and the MCP
    service is started."""

    from hyperloom.hosted.mcp_server import McpServer, McpServerConfig
    from hyperloom_multibranch.specialist.blocked import BlockedCandidates, register_blocked_tools
    from hyperloom_multibranch.specialist.tools import register_worktree_tools
    from hyperloom_multibranch.toolbox.mcp_tools import McpSpecialistTokens, SpecialistToolOptions
    from hyperloom_multibranch.toolbox.toolbox import AcceptanceSetup
    from hyperloom_multibranch.toolbox.leased_toolbox import session_tools
    from hyperloom_multibranch.training.executor import TrainingExecutor, TrainingSetup
    from hyperloom_multibranch.training.gemm_tune import GemmTuneTool
    from hyperloom_multibranch.training.gpu_run import GpuRunTool
    from hyperloom_multibranch.training.idle_runs import IdleRuns
    from hyperloom_multibranch.training.kernel_check import KernelCheckTool
    from hyperloom_multibranch.training.backends import training_backend
    from hyperloom_multibranch.training.planner import TrainingPlanner
    from hyperloom_multibranch.training.slots import NodeSlots
    from hyperloom_multibranch.training.toolbox import build_training_toolbox

    layout, workload = setup.layout, setup.workload
    backend = training_backend(workload.framework)
    shape = workload.training
    checkout = Path(shape.checkout)
    os.environ[MB_FRAMEWORK_REPO_ENV] = str(checkout)
    os.environ[MB_FRAMEWORK_VERSION_ENV] = _checkout_head(checkout)
    repo = GitExperimentRepo(layout.repo, setup.blobs, native={})
    training_setup = TrainingSetup(checkout, shape.bench_script, workload.gpu_type, workload.tp, layout.toolbox)
    transport = _transport(shape, layout.toolbox, layout.session_id)
    executor = TrainingExecutor(training_setup, transport, setup.blobs)
    planner = TrainingPlanner(setup.blobs, backend)
    acceptance = AcceptanceSetup(
        repo, planner, image.digest, workload_kind=WorkloadKind.TRAINING, explore_accuracy=False
    )
    toolbox_blackboard = LocalBlackboard(layout.blackboard, Writer(Role.TOOLBOX, TOOLBOX_WRITER))
    slots = NodeSlots(workload.tp)
    runs = IdleRuns(slots, transport, training_setup, setup.blobs)
    plan_candidate = _candidate_planner(repo, planner)
    idle_tools = (
        KernelCheckTool(plan_candidate, runs),
        GpuRunTool(plan_candidate, runs),
        *((GemmTuneTool(plan_candidate, runs),) if backend.gemm_tuning else ()),
    )
    toolbox = build_training_toolbox(
        executor,
        toolbox_blackboard,
        acceptance,
        layout.toolbox,
        layout.session_id,
        tools=session_tools(idle_tools, toolbox_blackboard, layout.toolbox),
        slots=slots,
    )
    gate_blackboard = LocalBlackboard(layout.blackboard, Writer(Role.GATE, GATE_WRITER))
    rule = TrainingRule(gate_blackboard)

    @cache
    def runtime_blackboard(branch: str) -> LocalBlackboard:
        return LocalBlackboard(
            layout.blackboard, Writer(Role.SPECIALIST_RUNTIME, branch, branch), briefs=BriefTriggers()
        )

    mcp = McpServer(McpServerConfig(host_token=secrets.token_hex(32)), campaign=layout.session_id)
    briefs = _training_briefs(setup, repo)
    _serve_specialist_tools(mcp, toolbox, runtime_blackboard, briefs, SpecialistToolOptions())
    isolation = launch_isolation(local=False)
    announce_launch_isolation(isolation)
    tokens = McpSpecialistTokens(mcp)
    built = _training_sessions(command, setup, repo, tokens, runtime_blackboard, briefs)
    register_worktree_tools(mcp, repo=repo, worktrees=built.worktrees)
    gate = RuleGate(gate_blackboard, repo, setup.desk, toolbox)
    register_blocked_tools(mcp, blocked=BlockedCandidates(gate_blackboard, gate), home=asyncio.get_running_loop())
    runner = ReproRunner(toolbox, gate_blackboard, toolbox)
    fixes = FixChecking(runner, setup.critic, setup.blobs, _specialist_role(workload))
    judging = Judging(gate, toolbox, rule, setup.blobs, fixes)
    runtime = SpecialistRuntime(
        runtime_blackboard,
        judging,
        built.factory,
        pacing=RuntimePacing(claim_ttl_seconds=CLAIM_TTL_SECONDS),
        directions=backend.directions,
    )
    mcp.start()
    gate_service = GateService(gate_blackboard, toolbox, rule, toolbox)
    regression = RegressionSet(gate_blackboard, runner, repo)
    return Peers(runtime, toolbox, repo, gate_service, mcp, briefs, image.digest, gate, regression, isolation)


def require_training_checkout(workload: Workload) -> None:
    """Check that a training backend runs ``workload``'s framework and that its checkout is a git checkout holding its
    bench script and every section of the framework's tree layout; raises :class:`PeersUnavailable` naming what is
    missing."""

    from hyperloom.common.outside_facts.component_layout import TREE_BASE
    from hyperloom.measure.compile import COMPONENT_LAYOUTS, UnsupportedComponentError, locate_checkout
    from hyperloom_multibranch.training.backends import training_backend

    shape = workload.training
    checkout = Path(shape.checkout)
    try:
        training_backend(workload.framework)
    except ValueError as exc:
        raise PeersUnavailable(str(exc)) from exc
    layout = COMPONENT_LAYOUTS.get(workload.framework)
    if layout is None or layout.spec.source_base != TREE_BASE:
        raise PeersUnavailable(f"the framework {workload.framework} has no tree layout a training session can run")
    if not _checkout_head(checkout):
        raise PeersUnavailable(f"{checkout} is not a git checkout with a commit to root the session on")
    if not (checkout / shape.bench_script).is_file():
        raise PeersUnavailable(f"the bench script {shape.bench_script} is not in {checkout}")
    try:
        locate_checkout(layout, {**os.environ, MB_FRAMEWORK_REPO_ENV: str(checkout)})
    except UnsupportedComponentError as exc:
        raise PeersUnavailable(str(exc)) from exc


def load_training_peers(workload: Workload) -> PeerFactory:
    """The factory of the real peers of a training session of ``workload``; raises :class:`PeersUnavailable` when its
    checkout, the image ``HYPERLOOM_ACTIVE_IMAGE_REF`` and ``HYPERLOOM_ACTIVE_IMAGE_DIGEST`` name, the rgpu command
    line its cluster needs or the agent CLI is missing. Creates nothing."""

    from hyperloom.measure.pins import ImagePinError, active_image

    require_training_checkout(workload)
    try:
        image = active_image(os.environ)
    except ImagePinError as exc:
        raise PeersUnavailable(f"the training image cannot be pinned: {exc}") from exc
    if workload.training.rgpu_cluster and shutil.which("rgpu") is None:
        raise PeersUnavailable("the tests run through rgpu, which is not on PATH")
    return partial(training_peers, specialist_command(os.environ), image)


__all__ = ["RGPU_IDLE", "load_training_peers", "require_training_checkout", "training_peers"]
