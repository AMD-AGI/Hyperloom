# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's dossier pass: a component agent run once to map the directions the agent branches split.

With two or more component agents and no map given, the session runs the first such source once as its dossier pass
(:data:`~hyperloom.specialist.component_agent.DOSSIER_PASS`, ``component.stop_at: "map"``), which its
adapter makes ready:
- **where:** on a worktree at the commit the branches open on, with that commit's launch, on the cards of one lease;
- **with what:** the root's shares as its ``component.profile``, until its deadline;
- **what it leaves:** the dossier and its map, then exit 0 with ``mapped``. The map is what the session splits
  (:mod:`~hyperloom.scheduling.agent_plans`), and the dossier is copied into each branch's checkout.

In EXPLORE a mapping branch (:mod:`map_session`) holds the pass, and its lease is charged to that branch; a session that
stops after its map runs it before EXPLORE, held by no branch and charged to the integration branch. It writes nothing to the blackboard. Whatever ends it, its process and its sandbox are stopped and its cards are given back. A pass that sets no map says
why (:class:`DossierOutcome`), and the session falls back to the generic map.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom.sandbox.socket import SandboxUnavailable
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import OpShares
from hyperloom.contracts.blackboard.vocab import LeaseKind
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.contracts.toolbox import BranchLease, LeaseCharge, RequestRejected
from hyperloom.specialist.agent_onboarding import (
    START_SECONDS,
    AgentSandbox,
    ModelRefused,
    OnboardingSetup,
    ReadyAgent,
    make_ready,
    tail,
)
from hyperloom.specialist.agent_spec import ROOT_PROFILE_SOURCE, AgentSpec
from hyperloom.specialist.component_agent import (
    DOSSIER_PASS,
    EXIT_REFUSED,
    MAPPED,
    Served,
    agent_of,
    exit_reason,
    mapped,
    refused_reasons,
    started_on,
)
from hyperloom.specialist.runtime import PreflightFailed
from hyperloom.specialist.tools import sync_to_commit
from hyperloom.specialist.worktree import BranchWorktree, WorktreeError, source_unkept

if TYPE_CHECKING:
    from hyperloom.toolbox.toolbox import RealToolbox

log = logging.getLogger(__name__)

#: The holder of the pass's lease, and the name of its worktree and directory beside the branches': it is no branch.
DOSSIER_HOLDER = "dossier"
#: The pass's card time is the integration branch's.
DOSSIER_CHARGE = LeaseCharge(LeaseKind.AUTONOMOUS, INTEGRATION_BRANCH)
POLL_SECONDS = 10.0
#: How long past its deadline the pass has to write its exit and end of itself before it is killed: the agent ends
#: by its deadline on its own.
EXIT_GRACE_SECONDS = 120.0


@dataclass(frozen=True)
class DossierStart:
    """``source``, the agent to run; ``start_commit``, the commit the branches open on; ``deadline``, the clock time the
    pass ends by; ``shares``, the root's shares for its profile (``None`` without), which came from
    ``shares_source``."""

    source: str
    start_commit: str
    deadline: float
    shares: OpShares | None = None
    shares_source: str = ROOT_PROFILE_SOURCE


@dataclass(frozen=True)
class DossierOutcome:
    """How the pass ended: ``map``, the directions it set, and ``dossier``, the dossier it wrote, each ``None`` without;
    ``reason``, :data:`~hyperloom.specialist.component_agent.MAPPED` when it set its map, followed by how the pass ended
    when its map had not started by then, else why it set none."""

    map: Path | None
    dossier: Path | None
    reason: str


DossierPass = Callable[[DossierStart], Awaitable[DossierOutcome]]


@dataclass(frozen=True)
class DossierSetup:
    """What the pass runs on: ``spec``, the session's agent spec with the pass's port and client; ``repo`` and
    ``toolbox``; ``sandbox``, the sandbox of a lease; ``worktree``, the pass's own; ``agent_dir``, where its agent
    is fetched; and ``served``, what a test starts its server with for a recipe's launch. ``holder`` holds its lease,
    charged as ``charge`` says."""

    spec: AgentSpec
    repo: ExperimentRepo
    toolbox: RealToolbox
    sandbox: Callable[[BranchLease], AgentSandbox]
    worktree: BranchWorktree
    agent_dir: Path
    served: Served
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    holder: str = DOSSIER_HOLDER
    charge: LeaseCharge = DOSSIER_CHARGE


async def _adapter_only(_checkout: Path, _prompt: str) -> str:
    raise ModelRefused("the dossier pass runs an agent an installed adapter recognises, and none recognises this one")


async def run_dossier_pass(start: DossierStart, setup: DossierSetup) -> DossierOutcome:
    """Run the dossier pass of ``start`` on ``setup``, and say how it ended; never raises for the pass's own failures."""

    worktree = setup.worktree
    try:
        await sync_to_commit(setup.repo, start.start_commit, worktree)
        recipe = await setup.repo.read_recipe(start.start_commit)
        unkept = await asyncio.to_thread(source_unkept, setup.spec.framework, recipe)
    except (WorktreeError, OSError) as error:
        return DossierOutcome(None, None, f"its worktree could not be laid out: {error}")
    seconds = start.deadline - setup.clock()
    if seconds <= 0:
        return DossierOutcome(None, None, "no time was left before its deadline")
    spec = replace(
        await asyncio.to_thread(started_on, setup.spec, recipe.launch, setup.served),
        workspace=str(worktree.path),
        seconds=seconds,
        deadline=start.deadline,
        root=worktree.commit(),
        root_shares=start.shares,
        root_shares_source=start.shares_source,
        plan=None,
        source_unkept=unkept,
    )
    try:
        lease = await setup.toolbox.lease_branch_sandbox(
            setup.holder, spec.tp, charge=setup.charge, lifetime_sec=seconds + EXIT_GRACE_SECONDS
        )
    except (RequestRejected, SandboxUnavailable) as error:
        return DossierOutcome(None, None, f"no cards were leased for it: {error}")
    ready: ReadyAgent | None = None
    sandbox: AgentSandbox | None = None
    try:
        sandbox = setup.sandbox(lease)
        onboarding = OnboardingSetup(
            sandbox,
            _adapter_only,
            run=DOSSIER_PASS,
            start_seconds=START_SECONDS,
            poll_seconds=POLL_SECONDS,
            sleep=setup.sleep,
        )
        try:
            ready = await make_ready(start.source, replace(spec, cards=lease.gpu_ids), setup.agent_dir, onboarding)
        except PreflightFailed as failed:
            return DossierOutcome(None, None, f"it did not start: {'; '.join(failed.reasons)}")
        return await _ended(ready, start, setup)
    finally:
        try:
            # Always: the agent's top process may have exited with a server it started still on the cards.
            if ready is not None:
                await ready.process.kill()
            if sandbox is not None:
                await sandbox.stop()
        except SandboxUnavailable as error:
            log.warning("the dossier pass of %s could not be killed: %s", setup.holder, error)
        finally:
            await asyncio.shield(setup.toolbox.release_branch_sandbox(lease.lease_id))


async def _ended(ready: ReadyAgent, start: DossierStart, setup: DossierSetup) -> DossierOutcome:
    """Wait for the pass to end, until a little past its deadline, and read how it did. A pass that set its map and
    ended, or was stopped, before the step of its run that starts the map has made its map: the agent says where it
    is (``set_map``)."""

    process, checkout = ready.process, ready.source_dir
    while process.returncode is None and setup.clock() < start.deadline + EXIT_GRACE_SECONDS:
        await setup.sleep(POLL_SECONDS)
    session = checkout / DOSSIER_PASS.session_dir
    agent = agent_of(checkout)
    dossier = agent.pass_dossier(checkout, session)
    if process.returncode == 0 and mapped(session):
        return DossierOutcome(session / agent.map_file, dossier, MAPPED)
    try:
        waiting = agent.set_map(session) if agent.set_map is not None and process.returncode in (None, 0) else None
    except OSError as error:
        return DossierOutcome(None, dossier, f"the map it set could not be kept: {error}")
    if waiting is not None:
        how = "was stopped at its deadline" if process.returncode is None else "ended"
        log.info("the dossier pass of %s %s before the map it set had started: it is %s", setup.holder, how, waiting)
        return DossierOutcome(waiting, dossier, f"{MAPPED}: the map it set had not started when it {how}")
    if process.returncode is None:
        return DossierOutcome(None, dossier, "it set no map by its deadline and was stopped")
    if process.returncode == EXIT_REFUSED:
        why = refused_reasons(checkout / ready.manifest.snapshots_refused) or tail(await process.output())
        return DossierOutcome(None, None, f"it refused its config: {why}")
    if process.returncode == 0:
        said = exit_reason(checkout / ready.manifest.snapshots_exit)
        return DossierOutcome(None, dossier, f"it ended without a map: {said}")
    return DossierOutcome(None, dossier, f"it exited {process.returncode}: {tail(await process.output())}")


__all__ = [
    "DOSSIER_CHARGE",
    "DOSSIER_HOLDER",
    "DossierOutcome",
    "DossierPass",
    "DossierSetup",
    "DossierStart",
    "run_dossier_pass",
]
