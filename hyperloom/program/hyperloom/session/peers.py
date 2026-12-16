# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The peers a session runs on and what they are built on.

A :data:`PeerFactory` builds the specialist lifecycle, the toolbox, the experiment repository, the rule gate's
session service, the session's MCP service and its briefs on a :class:`PeerSetup`: the session directory, the workload the session optimizes, the scheduler's
answer to the rule gate's branch requests, the session's process registry, its blob store, the critic that
reviews a declared correctness fix and the reference material the run was given. The specialist runtime builds its own rule gates on the branch requests; the
session gate judges the tests the scheduler submits itself.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from hyperloom.common.gpu_power_settings import gpu_power_sampling_unavailable
from hyperloom.common.outside_facts import ROCR_VISIBLE_DEVICES_ENV
from hyperloom.measure.compile import BlobStore
from hyperloom_common.amd_smi import NPM_ENABLED
from hyperloom.contracts.fork import ForkAdmissionService, ReservedBranches
from hyperloom.contracts.gate import RegressionCheck, SessionGate
from hyperloom.contracts.lifecycle import SpecialistLifecycle
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.blackboard.rsi.briefing import SessionBriefs
from hyperloom.rulegate.critic import FixReviewer
from hyperloom.session.layout import SessionLayout
from hyperloom.session.processes import ProcessRegistry
from hyperloom.common.agentx_early_stop import EarlyStopMode
from hyperloom.session.settings import AGENT_PORT, SHARE_MINUTES, Workload

if TYPE_CHECKING:
    from hyperloom.hosted.mcp_server import McpServer
    from hyperloom.session.launch_isolation import LaunchIsolation
    from hyperloom.specialist.dev_sandbox import DevLeases
    from hyperloom.specialist.dossier_pass import DossierPass
    from hyperloom.specialist.map_session import MapCalls
    from hyperloom.specialist.warm_start import WarmStartCall
    from hyperloom.session.other_nodes import NodePlaces
    from hyperloom.toolbox.toolbox import RealToolbox


@dataclass(frozen=True)
class Peers:
    """``repo`` holds nothing until PRELUDE roots it with ``init_root``; ``gate`` writes the baseline PRELUDE measures.

    ``mcp`` serves the specialist tools; the session stop stops it. ``briefs`` brief every specialist; they are built
    before PRELUDE has read the warm-start leads, which the session binds to them once it has. ``base_image_digest``
    is the image the toolbox measures on, which every recipe must carry: PRELUDE roots the session on it.
    ``reserved`` is the rule gate that asks for the forks and repairs: it lands each fork the fork desk admits before
    the scheduler starts it, and records each fork and repair the scheduler voids. ``regression`` runs the
    regression set the integrator asks for before a merge and FINAL for every candidate. ``isolation`` is how the
    specialists, agent and dev sandboxes and tests these peers launch are isolated, which the session's manifest and
    report record. ``dossier_pass`` runs the dossier pass of a session that stops after its map; a session that
    runs no agent has none. ``dev_leases`` are the session's dev sandboxes, ``None`` when it lends none. ``places``
    answers where the next agent's branch can start, and ends what a branch has on a node, in a leg that was given
    other nodes
    (:mod:`~hyperloom.session.other_nodes`); ``None`` for a leg on one node, whose branches all start at home.
    ``warm_start`` says what a session taken up again gives its component agents, from what the agent branches of
    its earlier legs left (:mod:`~hyperloom.specialist.warm_start`); a session that runs no agent has none.
    """

    lifecycle: SpecialistLifecycle
    toolbox: RealToolbox
    repo: ExperimentRepo
    gate: SessionGate
    mcp: McpServer
    briefs: SessionBriefs
    base_image_digest: str
    reserved: ReservedBranches
    regression: RegressionCheck
    isolation: LaunchIsolation
    dossier_pass: DossierPass | None = None
    dev_leases: DevLeases | None = None
    places: NodePlaces | None = None
    warm_start: WarmStartCall | None = None


@dataclass(frozen=True)
class PeerSetup:
    """What one session's peers are built on.

    ``workload`` is the measurement surface: the toolbox measures every test and sweep of the session on it, so a
    test request carries no operating point of its own. ``desk`` is what the specialist runtime builds its rule gates
    on. ``processes`` is the session's process registry: the session stop kills what is registered there even when a
    peer's own stop hangs, and reports what outlives that kill; the specialist runtime registers every process the AI
    work socket starts for it with ``processes.adopt``. The toolbox's sandboxes are its own: the session stop releases
    them by closing the toolbox. ``blobs`` holds the patch and kernel files the recipes name; the toolbox's
    environment compiler reads them from it. ``critic`` decides whether the defect a proven correctness fix removes is
    reachable under the workload. ``references`` names each directory of reference material the run was given, already
    copied into the session, for the specialist role to send the specialists to. ``dev_leases`` is how many dev
    sandboxes the session lends its specialists at once, from the toolbox's cards; 0 lends none. ``agents`` are the
    third-party agents the user named, each run on an autonomous branch of its own, ``reference_script`` the operator's
    launch file the session freezes as its base (``""`` for none), ``agent_pack`` the pack a component agent
    among them runs (``""`` for the adapter's default), ``agent_launch`` the file of the launch its recipe's
    adds to (``""`` for the session's frozen base), ``agent_port`` the first port of their port blocks,
    ``agent_dossier`` the dossier the run gives every agent branch with its reviewed map (``""`` for none), and
    ``agent_review`` how a component agent's review gate is handed over (``AgentSpec.review``: the host reviews, nobody
    does, or ``""`` for neither), ``agent_maps`` the scheduler's side of a mapping branch, ``None`` without agents, and
    ``agent_share_minutes`` the least an agent must have left to run for its branch to wait for cards its lease was
    refused. ``inferencex_commit`` is the commit a fresh session's base launch reads InferenceX at (``""`` for the
    head of its ``main``). ``agentx_early_stop`` is the session's AgentX checkpoint mode (``RunSettings``).
    ``test_points`` is how many points one test measures one after the other; one attempt of a test may run that many
    times as long. ``pin_server_args`` names the server flags every test holds at the base launch's value
    (:func:`~hyperloom.session.base.freeze_server_pins`). ``source_changes`` is the session's
    ``RunSettings.source_changes``, which its toolbox's acceptance is built on.
    """

    layout: SessionLayout
    workload: Workload
    desk: ForkAdmissionService
    processes: ProcessRegistry
    blobs: BlobStore
    critic: FixReviewer
    references: Mapping[str, Path]
    dev_leases: int
    agents: tuple[str, ...]
    reference_script: str = ""
    agent_pack: str = ""
    agent_launch: str = ""
    agent_port: int = AGENT_PORT
    agent_dossier: str = ""
    agent_review: str = ""
    agent_maps: MapCalls | None = None
    agent_share_minutes: float = SHARE_MINUTES
    inferencex_commit: str = ""
    agentx_early_stop: EarlyStopMode = EarlyStopMode.SHADOW
    test_points: int = 1
    pin_server_args: tuple[str, ...] = ()
    source_changes: bool = True


class MeasuredSetup(Protocol):
    """What the measuring half of a session's peers is built on, the fields a :class:`PeerSetup` names so: of a
    session, or of a command that measures and opens no branch."""

    @property
    def layout(self) -> SessionLayout:
        """The session directory."""

    @property
    def workload(self) -> Workload:
        """The measurement surface every test is measured on."""

    @property
    def blobs(self) -> BlobStore:
        """Holds the patch and kernel files the recipes name."""

    @property
    def dev_leases(self) -> int:
        """How many dev sandboxes the session lends at once."""

    @property
    def agents(self) -> tuple[str, ...]:
        """The third-party agents the session runs."""

    @property
    def reference_script(self) -> str:
        """The operator's launch file the session freezes as its base, ``""`` for none."""

    @property
    def inferencex_commit(self) -> str:
        """The commit the base launch reads InferenceX at, ``""`` for the head of its ``main``."""

    @property
    def agentx_early_stop(self) -> EarlyStopMode:
        """The session's AgentX checkpoint mode."""

    @property
    def test_points(self) -> int:
        """How many points one test measures one after the other."""

    @property
    def pin_server_args(self) -> tuple[str, ...]:
        """The names of the server flags every test holds at the base launch's value, empty for none."""

    @property
    def source_changes(self) -> bool:
        """Whether a test may carry source changes, or launch configuration only."""


PeerFactory = Callable[[PeerSetup], Peers]


class PeersUnavailable(RuntimeError):
    """A peer a session needs cannot be built on this machine; the message says what is missing."""


def require_declared_settings(workload: Workload, cards: tuple[int, ...]) -> None:
    """Hold this machine's ``cards`` to the GPU settings ``workload`` declares, as the runner of each test holds the
    test's (:func:`~hyperloom.measure.runner.hardware.check_settings`), so that a session whose every test would be
    refused starts none; raises :class:`PeersUnavailable` naming what differs. A test that holds fewer cards than the
    session shares a node whose power management is enabled, though the session holds every card of it."""

    from hyperloom.measure.runner.hardware import check_settings

    declared = workload.declared
    check = check_settings(declared, {ROCR_VISIBLE_DEVICES_ENV: ",".join(map(str, cards))})
    problems, read = list(check.problems), check.settings
    whole_node = read is not None and read.npm == NPM_ENABLED and not read.shared_npm_node
    if whole_node and workload.tp < len(cards) and not declared.allow_shared_npm_node:
        problems.append(
            f"node power management is enabled and a test holds {workload.tp} of the session's {len(cards)} cards, "
            "which share the node's power budget: pass --allow-shared-npm-node to measure on part of the node"
        )
    if problems:
        raise PeersUnavailable(
            "this machine's GPUs are not at the settings the session declares (--gpu-power-cap-w, --gpu-perf-level, "
            "--gpu-sclk-max-mhz, --compute-partition-mode, --node-power-management, --node-power-limit-w), which a "
            f"session asserts and sets only as --apply-gpu-power-settings permits: {'; '.join(problems)}"
        )


def require_power_sampling(workload: Workload) -> None:
    """Refuse a session whose ``workload`` sets a power budget on a machine that cannot sample GPU power
    (:func:`~hyperloom.common.gpu_power_settings.gpu_power_sampling_unavailable`): no test could be shown to keep the
    budget, so the root's baseline tests would break it and the session end in PRELUDE. Raises
    :class:`PeersUnavailable` saying why; a session with no budget is asked nothing."""

    reason = gpu_power_sampling_unavailable() if workload.power_budget else ""
    if reason:
        raise PeersUnavailable(
            "the session sets a power budget (--max-power-w, --max-per-gpu-power-w) and this machine cannot sample "
            f"GPU power, so no test could be shown to keep it: {reason}"
        )


def require_ready_cards(workload: Workload, cards: tuple[int, ...]) -> None:
    """What a session of ``workload`` measured on this machine checks of its ``cards`` before it starts, so that it
    creates nothing it could not measure on; raises :class:`PeersUnavailable` naming what is not ready."""

    require_declared_settings(workload, cards)
    require_power_sampling(workload)


__all__ = [
    "MeasuredSetup",
    "PeerFactory",
    "PeerSetup",
    "Peers",
    "PeersUnavailable",
    "require_declared_settings",
    "require_power_sampling",
    "require_ready_cards",
]
