# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The autonomous branches of a session: what each one's run is built from.

Every agent's branch gets ports of its own: the branch first built takes the first port block, the next the following
one, and a branch keeps its block for the session, a restart included. Its sandbox runs on the cards its preflight
leases from the toolbox: on this host (:class:`LocalAgentSandboxes`), in the lease's directory with the lease's
environment on top of the session's, in bubblewrap where it can sandbox an agent here, or, on the hosted backend, in
the leased ``dev`` sandbox (:class:`RemoteAgentSandboxes`), rooted in the branch's session directory. Its onboarding
model is the specialists' CLI (:mod:`agent_onboard`) with its spend recorded in the branch's blackboard, where the
agent's own spend goes too, read from the transcripts of the Claude CLI's directory the sandbox gives the agent
(:mod:`agent_spend`). Given the gate's benchmark client (:mod:`gate_client`), each agent's spec names it aimed at the
branch's first port.

The dossier pass (:mod:`dossier_pass`) runs on the same: in EXPLORE as the run of a mapping branch (:mod:`map_session`),
in the branch's place on its port block, its lease charged to it; in a session that stops after its map, with a port
block, a worktree and a directory beside the branches', under :data:`~.dossier_pass.DOSSIER_HOLDER`. The dossier it
writes is given to every agent branch built after it, which copies it into its checkout; a run given a reviewed map and
its dossier runs no pass, and gives every branch that dossier.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from hyperloom.rounds.suite.rounds import staged_tool_cache
from hyperloom.specialist.launch.launch_env import worktree_git_dirs
from hyperloom.sandbox.socket import Sandbox, SandboxGone
from hyperloom.sandbox.launch_line import LaunchLineSandbox
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.contracts.blackboard.vocab import LeaseKind
from hyperloom.contracts.toolbox import BranchLease, LeaseCharge
from hyperloom.specialist.agent_onboard import cli_onboard
from hyperloom.specialist.agent_onboarding import AgentSandbox, OnboardingSetup
from hyperloom.specialist.agent_spec import AgentSpec
from hyperloom.common.isolation.agent_isolation import BwrapIsolation
from hyperloom.specialist.agent_sandbox import (
    HOME_DIR,
    FrameworkProtection,
    LocalAgentSandbox,
    SandboxIsolation,
    SandboxPaths,
    framework_protection,
    sandbox_isolation,
)
from hyperloom.specialist.agent_session import AgentCommand, BranchPlace, Processes, SessionBlackboard
from hyperloom.specialist.agent_spend import AgentSpend
from hyperloom.specialist.autonomous_session import AGENT_DIR, AutonomousSession, AutonomousSetup
from hyperloom.specialist.component_agent import Served
from hyperloom.specialist.dossier_pass import (
    DOSSIER_HOLDER,
    DossierOutcome,
    DossierSetup,
    DossierStart,
    run_dossier_pass,
)
from hyperloom.specialist.backends.claude import CONFIG_ENV, STATE_DIRNAME
from hyperloom.specialist.gate_client import GateClient
from hyperloom.specialist.map_session import MapCalls, MapSession
from hyperloom.specialist.model_sessions import ModelSessions, branch_place
from hyperloom.specialist.remote_sandbox import (
    RemoteAgentSandbox,
    claude_config_dir,
    forwarded_env,
)
from hyperloom.specialist.runtime import Session, SessionStart
from hyperloom.specialist.warm_start import NO_PLAN, WarmStart, note_line, warm_start
from hyperloom.specialist.worktree import WorktreeError
from hyperloom.toolbox.hosted_leases import HostedBranchLease
from hyperloom.toolbox.node_leases import NodeBranchLease

if TYPE_CHECKING:
    from hyperloom.toolbox.toolbox import RealToolbox

#: Ports a branch's agent may give its servers, from its spec's ``port`` on.
PORTS_PER_AGENT = 10
#: Where, in a branch's agent directory, the gate's client writes the results of the agent's measurements.
BENCH_DIR = "mb-bench"
#: Where, in a branch's session directory, the root of its agent's hosted sandbox is.
SANDBOX_DIR = "sandbox"


class AgentSandboxes(Protocol):
    """The sandboxes a session's agents run in."""

    def sandbox(self, branch: str, place: BranchPlace, source: Path, lease: BranchLease) -> AgentSandbox:
        """The sandbox of ``lease`` for the agent of ``branch`` in ``place``, importing ``source`` first."""

    def claude_config(self, place: BranchPlace) -> Path:
        """Where the Claude CLI of the agent in ``place`` keeps its transcripts."""


@dataclass(frozen=True)
class LocalAgentSandboxes:
    """Sandboxes on this host, every process joining ``processes``. Where bubblewrap can sandbox an agent here (asked
    once, at the first sandbox, of ``choose``), each runs in one with the lease's root, the branch's agent directory,
    its worktree and that worktree's repository (:func:`~hyperloom.specialist.launch.launch_env.worktree_git_dirs`,
    where the agent commits) writable, the staged tools its gate client runs read-only, and a home of its own in the
    branch's directory, where its Claude CLI keeps its transcripts, the same place a hosted sandbox's are. Else each
    runs as before, with the image's installed frameworks protected (``frameworks``, default
    :func:`~hyperloom.specialist.agent_sandbox.framework_protection`). Where an agent's Claude CLI keeps
    its transcripts is the latest sandbox's of its place to say, as a sandbox bubblewrap cannot bind runs unconfined.

    Raises:
        IsolationRefused: In a hosted run, where bubblewrap cannot sandbox an agent.
    """

    processes: Processes
    frameworks: FrameworkProtection | None = None
    choose: Callable[[], SandboxIsolation] = sandbox_isolation
    _made: dict[Path, LocalAgentSandbox] = field(default_factory=dict, init=False, compare=False, repr=False)

    @cached_property
    def isolation(self) -> SandboxIsolation:
        """How every sandbox of this session runs its commands."""
        return self.choose()

    def sandbox(self, branch: str, place: BranchPlace, source: Path, lease: BranchLease) -> AgentSandbox:
        base_env = {**os.environ, **lease.env}
        if not isinstance(self.isolation, BwrapIsolation):
            frameworks = self.frameworks if self.frameworks is not None else framework_protection()
            made = LocalAgentSandbox(
                lease.gpu_ids, (source,), lease.root, self.processes, branch, base_env, frameworks=frameworks
            )
        else:
            git = worktree_git_dirs(place.worktree.admin)
            paths = SandboxPaths(
                writable=(place.workspace, place.worktree.path, *git[:1]),
                readable=(*place.worktree.linked, *git[1:], staged_tool_cache()),
                home=place.workspace / SANDBOX_DIR / HOME_DIR,
            )
            made = LocalAgentSandbox(
                lease.gpu_ids,
                (source,),
                lease.root,
                self.processes,
                branch,
                base_env,
                isolation=self.isolation,
                paths=paths,
                forwarded=forwarded_env(os.environ),
                lease_env=lease.env,
            )
        self._made[place.workspace] = made
        return made

    def claude_config(self, place: BranchPlace) -> Path:
        made = self._made.get(place.workspace)
        isolation = self.isolation if made is None else made.isolation
        if isinstance(isolation, BwrapIsolation):
            return claude_config_dir(place.workspace / SANDBOX_DIR)
        return Path(os.environ.get(CONFIG_ENV) or Path.home() / STATE_DIRNAME)


@dataclass
class RemoteAgentSandboxes:
    """The leased ``dev`` sandboxes of the hosted backend. A run after a crash finds its lease's sandbox here by the
    lease's id, as the lease file it reads it from holds no handle; a lease this process did not grant has none here,
    and its sandbox counts as ended."""

    _handles: dict[str, Sandbox] = field(default_factory=dict, init=False)

    def sandbox(self, branch: str, place: BranchPlace, source: Path, lease: BranchLease) -> AgentSandbox:
        """Raises :class:`~hyperloom.sandbox.socket.SandboxGone` when no sandbox of ``lease`` is known."""

        if isinstance(lease, HostedBranchLease):
            self._handles[lease.lease_id] = lease.sandbox
        handle = self._handles.get(lease.lease_id)
        if handle is None:
            raise SandboxGone(f"the sandbox of lease {lease.lease_id} is not this process's")
        root = place.workspace / SANDBOX_DIR
        return RemoteAgentSandbox(handle, root, (source,), len(lease.gpu_ids), forwarded_env(os.environ))

    def claude_config(self, place: BranchPlace) -> Path:
        return claude_config_dir(place.workspace / SANDBOX_DIR)


@dataclass
class NodeAgentSandboxes:
    """The sandboxes of a session that was given other nodes. A branch whose lease holds another node's cards
    (:class:`~hyperloom.toolbox.node_leases.NodeBranchLease`) runs in that node's container, which ``lines`` says how
    to enter (:class:`~hyperloom.sandbox.launch_line.LaunchLineSandbox`), rooted in the branch's session directory,
    which the node sees at the same path, and pinned to the lease's cards. Every other branch runs as ``home`` runs it.

    The branches placed on one node share its handle (:meth:`handle`), so a node no call reaches for long is gone
    for all of them, and ``on_gone`` is told so once, with the node and why. A handle holds nothing but the node's
    name and its line: a run after a crash, which reads its lease from the lease file, is given its sandbox again,
    as a lease this process did not grant is not refused here. ``client_env`` holds, for a node whose file names
    some, the variables that node's line gives its own client
    (:attr:`~hyperloom.sandbox.launch_line.LaunchLineSandbox.client_env`)."""

    home: AgentSandboxes
    lines: Mapping[str, tuple[str, ...]]
    on_gone: Callable[[str, str], None] | None = None
    client_env: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    _handles: dict[str, LaunchLineSandbox] = field(default_factory=dict, init=False)
    _placed: dict[Path, str] = field(default_factory=dict, init=False)

    def sandbox(self, branch: str, place: BranchPlace, source: Path, lease: BranchLease) -> AgentSandbox:
        """Raises :class:`~hyperloom.sandbox.SandboxGone` when ``lease`` names a node this leg was not given."""

        if not isinstance(lease, NodeBranchLease):
            self._placed.pop(place.workspace, None)
            return self.home.sandbox(branch, place, source, lease)
        handle = self.handle(lease.node)
        self._placed[place.workspace] = lease.node
        return RemoteAgentSandbox(
            handle,
            place.workspace / SANDBOX_DIR,
            (source,),
            len(lease.gpu_ids),
            forwarded_env(os.environ),
            node_cards=lease.gpu_ids,
        )

    def handle(self, node: str) -> LaunchLineSandbox:
        """The one handle on ``node``'s container, made at its first use.

        Raises:
            SandboxGone: When this leg was not given ``node``.
        """

        if node not in self.lines:
            raise SandboxGone(f"{node} is no node this session was given")
        if node not in self._handles:
            kept = tuple(self.client_env.get(node, ()))
            self._handles[node] = LaunchLineSandbox(
                node, tuple(self.lines[node]), on_gone=self.on_gone, client_env=kept
            )
        return self._handles[node]

    def claude_config(self, place: BranchPlace) -> Path:
        """Where the latest sandbox of ``place`` keeps its agent's transcripts: in the branch's session directory for
        one on another node, else where ``home`` says."""

        if place.workspace in self._placed:
            return claude_config_dir(place.workspace / SANDBOX_DIR)
        return self.home.claude_config(place)


@dataclass
class AgentSessions:
    """What a session's agents run on: ``spec``, the workload every agent is asked to optimize (the cards, the port, the
    start commit's arguments and the workspace are each branch's own); the onboarding ``command`` and its ``env``; the
    ``toolbox`` the sandboxes are leased from and imports go to, and the ``repo`` they are read against; the
    ``sandboxes`` the agents run in, ``None`` when the session runs no agent; and ``client``, the gate's benchmark
    client, ``None`` when the session has none to
    give. ``dossier`` is the dossier every agent branch is given: the one the run was given with its reviewed map, or
    the one the session's dossier pass wrote, once it has. ``maps`` is the scheduler's side of a mapping branch,
    ``None`` in a session that opens none. ``least_run_seconds`` is the least an agent must have left to run for its
    branch to wait for cards its lease was refused (``AutonomousSetup.least_run_seconds``). ``served`` is what a test
    starts its server with for a recipe's launch, which an agent's servers start with for its start commit's."""

    spec: AgentSpec
    command: AgentCommand
    env: Mapping[str, str]
    toolbox: RealToolbox
    repo: ExperimentRepo
    sandboxes: AgentSandboxes | None
    served: Served
    client: GateClient | None = None
    dossier: str | None = None
    maps: MapCalls | None = None
    least_run_seconds: float = 0.0
    _taken: dict[str, int] = field(default_factory=dict, init=False)
    #: What goes with each plan of a warm start (:meth:`warm`), by the plan's path: the branch gone on from, and its
    #: dossier, ``None`` when it held none.
    _warm: dict[str, tuple[str, str | None]] = field(default_factory=dict, init=False)

    def session(self, start: SessionStart, place: BranchPlace) -> AutonomousSession | MapSession:
        """The run of the agent of ``start``'s branch, in ``place``, with the branch's share of the session's
        directions when it has one, and the session's dossier when its dossier pass wrote one, or, for a branch opened
        on a warm start's plan, the dossier of the branch it goes on from; for a mapping branch, the run of its
        dossier pass."""

        branch, component = start.branch, self.spec.framework
        if start.task.map_for:
            if self.maps is None:
                raise ValueError(f"{branch} is a mapping branch, and the session has no maps to hand out")
            return MapSession(start, self.maps, partial(self._mapped, branch, place))
        dossier = self.dossier
        if start.task.plan in self._warm:
            after, kept = self._warm[start.task.plan]
            note_line(place.workspace, after, start.task.plan)
            dossier = kept or dossier
        spec = replace(self._placed(branch, place), plan=start.task.plan or None, dossier=dossier)
        onboard = cli_onboard(self.command, self.env, branch, place.blackboard)
        sandboxes = self._agent_sandboxes(branch)
        sandbox = self._sandbox(branch, place)

        def onboarding(agent_sandbox: AgentSandbox) -> OnboardingSetup:
            return OnboardingSetup(agent_sandbox, onboard)

        def spend(roots: tuple[Path, ...], ledger: Path) -> AgentSpend:
            config = sandboxes.claude_config(place)
            return AgentSpend(config, roots, ledger, branch, self.command.model, place.blackboard)

        setup = AutonomousSetup(
            onboarding,
            sandbox,
            spec,
            self.toolbox,
            self.repo,
            component,
            spend,
            self.served,
            least_run_seconds=self.least_run_seconds,
        )
        return AutonomousSession(start, setup, place)

    async def dossier_pass(self, start: DossierStart, place: Callable[[], BranchPlace]) -> DossierOutcome:
        """Run the session's dossier pass of ``start`` in the place ``place`` makes when it starts, and keep the
        dossier it wrote for the branches built after it."""

        try:
            here = place()
        except (WorktreeError, OSError) as error:
            return DossierOutcome(None, None, f"its worktree could not be made: {error}")
        spec, sandbox = self._placed(DOSSIER_HOLDER, here), self._sandbox(DOSSIER_HOLDER, here)
        setup = DossierSetup(
            spec, self.repo, self.toolbox, sandbox, here.worktree, here.workspace / AGENT_DIR, self.served
        )
        outcome = await run_dossier_pass(start, setup)
        if outcome.dossier is not None:
            self.dossier = str(outcome.dossier)
        return outcome

    def warmed(self, start: WarmStart) -> None:
        """Keep what goes with each plan of ``start``, what a session taken up again gives its component agents
        (:func:`~.warm_start.warm_start`), for the branch that is opened on it: the branch it goes on from, which
        that branch's session directory then says (:func:`~.warm_start.went_on_from`), and that branch's dossier in
        place of the session's, so an agent goes on with what its own branch knew; one whose branch held no dossier is
        given the session's. An agent that opens with no plan has no plan to keep its dossier by: the one its branch
        wrote becomes the session's when the session has none, so mapping again starts from it."""

        for plan, dossier, after in zip(start.plans, start.dossiers, start.branches):
            if plan:
                self._warm[plan] = (after, None if dossier is None else str(dossier))
            elif plan == NO_PLAN and dossier is not None and self.dossier is None:
                self.dossier = str(dossier)

    async def _mapped(self, branch: str, place: BranchPlace, start: DossierStart) -> DossierOutcome:
        """The dossier pass of the mapping branch ``branch`` in its ``place``, its lease charged to the branch; the
        dossier it wrote is kept for the share branches."""

        spec, sandbox = self._placed(branch, place), self._sandbox(branch, place)
        charge = LeaseCharge(LeaseKind.AUTONOMOUS, branch)
        agent_dir = place.workspace / AGENT_DIR
        setup = DossierSetup(
            spec, self.repo, self.toolbox, sandbox, place.worktree, agent_dir, self.served, holder=branch, charge=charge
        )
        outcome = await run_dossier_pass(start, setup)
        if outcome.dossier is not None:
            self.dossier = str(outcome.dossier)
        return outcome

    def _placed(self, holder: str, place: BranchPlace) -> AgentSpec:
        """The session's spec with ``holder``'s port block, which it keeps for the session, and the gate's client
        aimed at its first port, staged in ``place``, with how long one measurement by it may take and where its result
        holds the session's metric."""

        index = self._taken.setdefault(holder, len(self._taken))
        port = self.spec.port + index * PORTS_PER_AGENT
        if self.client is None:
            return replace(self.spec, port=port)
        reading = self.client.reading(self.spec.metric)
        return replace(
            self.spec,
            port=port,
            client=self.client.stage(port, place.workspace / AGENT_DIR / BENCH_DIR),
            client_seconds=self.client.seconds,
            metric_file=reading.file,
            metric_field=reading.field,
        )

    def _sandbox(self, holder: str, place: BranchPlace) -> Callable[[BranchLease], AgentSandbox]:
        """The sandbox of a lease for ``holder`` in ``place``, the framework's source in its worktree imported first."""

        sandboxes = self._agent_sandboxes(holder)
        source = place.worktree.source_dir(self.spec.framework)

        def sandbox(lease: BranchLease) -> AgentSandbox:
            return sandboxes.sandbox(holder, place, source, lease)

        return sandbox

    def _agent_sandboxes(self, holder: str) -> AgentSandboxes:
        if self.sandboxes is None:
            raise ValueError(f"{holder} runs an agent, and the session has no sandboxes to run one in")
        return self.sandboxes


def with_agents(
    sessions: ModelSessions,
    agents: AgentSessions,
    *,
    branch_dir: Callable[[str], Path],
    blackboard_for: Callable[[str], SessionBlackboard],
) -> ModelSessions:
    """``sessions``, with a branch whose task names a third-party agent running that agent on ``agents``, in the
    branch's place that ``branch_dir`` and ``blackboard_for`` give, as ``sessions`` places its specialists."""

    def factory(start: SessionStart) -> Session:
        if not start.task.agent:
            return sessions.factory(start)
        return agents.session(start, placed(start.branch))

    def placed(holder: str) -> BranchPlace:
        return branch_place(sessions.worktrees(holder), blackboard_for(holder), branch_dir(holder))

    async def dossier_pass(start: DossierStart) -> DossierOutcome:
        return await agents.dossier_pass(start, partial(placed, DOSSIER_HOLDER))

    async def warm(lines: Sequence[Sequence[Path]], out: Path) -> WarmStart | None:
        start = await warm_start(lines, out)
        if start is not None:
            agents.warmed(start)
        return start

    return ModelSessions(factory, sessions.worktrees, dossier_pass, warm)


__all__ = [
    "PORTS_PER_AGENT",
    "AgentSandboxes",
    "AgentSessions",
    "LocalAgentSandboxes",
    "RemoteAgentSandboxes",
    "with_agents",
]
