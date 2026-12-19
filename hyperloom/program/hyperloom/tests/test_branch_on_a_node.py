# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An agent's branch placed on another node, whole, on stand-ins: the session's account of the node's cards answers
its place, its lease takes that node's cards and none of the home pool's, its agent runs in the node's container,
entered by a launch line that here runs on this host, pinned to those cards; its keep is imported and sent to the
home's toolbox to be measured; and its stop ends the agent there and gives the cards back. What a branch left on its
node when its session is gone is ended by the place the scheduler asks; and a stop while the node cannot be reached
is no stop: the agent runs on, so its cards stay out of the account and the node takes no further branch.

The account, the leases, the node's sandboxes, the places and the launch line are the session's own; the agent is
the tests' stand-in, and the toolbox takes a test without measuring it."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest

from hyperloom.blackboard import LocalBlackboard
from hyperloom.contracts.blackboard import Role, Writer
from hyperloom.contracts.lifecycle import BranchTask
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.contracts.toolbox import BranchLease, LeaseCharge
from hyperloom.sandbox.launch_line import NodeUnreached, held_on_node
from hyperloom.session.other_nodes import NodePlaces
from hyperloom.specialist import autonomous_session
from hyperloom.specialist.agent_onboarding import AgentSandbox, OnboardingSetup
from hyperloom.specialist.agent_session import BranchPlace
from hyperloom.specialist.agent_sessions import NodeAgentSandboxes
from hyperloom.specialist.agent_spec import AgentSpec
from hyperloom.specialist.agent_spend import AgentSpend
from hyperloom.specialist.agent_watch import marked_pids
from hyperloom.specialist.autonomous_session import WATCH_FILE, AutonomousSession, AutonomousSetup
from hyperloom.specialist.component_agent import ResolvedLaunch
from hyperloom.specialist.remote_sandbox import forwarded_env
from hyperloom.specialist.runtime import SessionStart
from hyperloom.specialist.tests.test_specialist_autonomous_session import (
    Agent,
    _agent_repo,
    _given,
    _manifest,
    _on_base,
)
from hyperloom.specialist.tests.test_specialist_runtime import BRANCH as SUPERVISED
from hyperloom.specialist.tests.test_specialist_runtime import _Session as RuntimeRig
from hyperloom.specialist.tests.test_specialist_runtime import _any_notice
from hyperloom.specialist.tests.test_specialist_runtime import _until as _until_true
from hyperloom.tests.agent_rig import BRANCH, ROOT, LocalSandbox, Toolbox, _until
from hyperloom.tests.branch_rig import branch_rig
from hyperloom.toolbox.node_cards import NodeCards
from hyperloom.toolbox.node_leases import NodeBranchLease, NodeLeases, lease_of

NODE = "node-b"
NODE_CARDS = (4, 5)
#: The stand-in agent keeps one change and then works on for a minute: it is still running when its branch stops.
AGENT = Agent(keeps=(256,), tail=60.0)


@pytest.fixture(autouse=True)
def fast_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """The session's waits, short enough for a test to see an agent through."""

    waits = {"POLL_SECONDS": 0.05, "SETTLE_SECONDS": 0.3, "CUTOFF_SECONDS": 0.5, "LEASE_POLL_SECONDS": 0.05}
    for name, seconds in waits.items():
        monkeypatch.setattr(autonomous_session, name, seconds)


@pytest.fixture(autouse=True)
def no_credential_here(monkeypatch: pytest.MonkeyPatch) -> None:
    """Of what an agent's commands would be given, this process holds nothing a node holds itself: no credential by
    its name, and no address with a password in it, as a proxy's may be. The node of these tests is entered with
    nothing of this host's environment, so one held here would be one the node lacks, whatever machine runs the
    tests."""

    for name, value in forwarded_env(os.environ).items():
        if held_on_node(name, value):
            monkeypatch.delenv(name)


class _NoHome:
    """The home node's sandboxes, which a branch placed on another node never asks."""

    def sandbox(self, branch: str, place: BranchPlace, source: Path, lease: BranchLease) -> AgentSandbox:
        raise AssertionError(f"{branch} was placed on another node, and asked the home node for its sandbox")

    def claude_config(self, place: BranchPlace) -> Path:
        raise AssertionError("the transcripts of a branch on another node are in its own sandbox's folder")


class NodeToolbox(Toolbox):
    """The tests' toolbox, whose lease for a branch placed on another node is the session's own lease of that node's
    cards (``leases``); a test is taken and written to the blackboard, as the tests' toolbox takes one."""

    def __init__(self, blackboard: LocalBlackboard, leases: NodeLeases) -> None:
        super().__init__(blackboard)
        self._node_leases = leases

    async def lease_placed_sandbox(
        self, branch_id: str, node: str, cards: int, *, charge: LeaseCharge, lifetime_sec: float | None = None
    ) -> BranchLease:
        if not node:
            return await super().lease_placed_sandbox(branch_id, node, cards, charge=charge, lifetime_sec=lifetime_sec)
        self.placed.append((branch_id, node))
        return await self._node_leases.lease(branch_id, node, cards, charge=charge)

    async def release_branch_sandbox(self, lease_id: str) -> None:
        self._node_leases.release(lease_id)
        await super().release_branch_sandbox(lease_id)


@dataclass
class Placed:
    """A session of the stand-in agent on :data:`BRANCH`, placed by ``account``: its ``toolbox``, the experiment
    repository, the folder of the branch's session, the ``places`` the scheduler asks, and ``unreachable``, a file
    whose presence makes the node's launch line fail as a node that does not answer."""

    session: AutonomousSession
    account: NodeCards
    toolbox: NodeToolbox
    repo: ExperimentRepo
    folder: Path
    places: NodePlaces
    unreachable: Path

    @property
    def sandbox_root(self) -> str:
        return str(self.folder / "sandbox")

    def lease(self) -> BranchLease:
        return lease_of(json.loads((self.folder / autonomous_session.LEASE_FILE).read_text()))


async def _placed(tmp_path: Path) -> Placed:
    """The stand-in agent's branch, opened at the root and placed where the session's account of :data:`NODE`'s cards
    says: on that node, whose container the launch line enters on this host under the node's name."""

    rig = await branch_rig(tmp_path, ROOT, BRANCH)
    worktree = rig.base.worktree(BRANCH, tmp_path / BRANCH / "agent-workspace")
    folder = tmp_path / BRANCH / "session"
    account = NodeCards({NODE: NODE_CARDS}, 1, lambda _cards: True)
    blackboard = LocalBlackboard(tmp_path / "blackboard", Writer(Role.TOOLBOX, "toolbox"))
    toolbox = NodeToolbox(blackboard, NodeLeases(account, tmp_path / "leases", lambda: 8))
    unreachable = tmp_path / "the-node-does-not-answer"
    sandboxes = NodeAgentSandboxes(_NoHome(), {NODE: _launch_line(tmp_path, unreachable)})
    places = NodePlaces(account, sandboxes.handle, lambda branch: tmp_path / branch / "session" / "sandbox")
    place = BranchPlace(worktree, rig.blackboard, folder)
    usage = LocalSandbox(tmp_path / "logs").usage

    async def onboard(checkout: Path, prompt: str) -> str:
        return _manifest(str(worktree.path), _given(AGENT, prompt), str(folder / WATCH_FILE))

    def onboarding(sandbox: AgentSandbox) -> OnboardingSetup:
        return OnboardingSetup(sandbox, onboard, start_seconds=5.0, poll_seconds=0.05)

    def sandbox_for(lease: BranchLease) -> AgentSandbox:
        return sandboxes.sandbox(BRANCH, place, worktree.path, lease)

    def spend_of(roots: tuple[Path, ...], ledger: Path) -> AgentSpend:
        return AgentSpend(sandboxes.claude_config(place), roots, ledger, BRANCH, "claude-sonnet-5-5", usage)

    spec = AgentSpec("/models/m", "vllm", 1, "fp8", "mi355x", {}, "output_throughput", "", {}, "", (), 60.0, 31100)
    served = partial(_on_base, ResolvedLaunch())
    setup = AutonomousSetup(onboarding, sandbox_for, spec, toolbox, rig.repo, "vllm", spend_of, served)
    node = await account.node_for_agent()
    assert node == NODE, "another node comes before the home node"
    task = BranchTask(agent=str(_agent_repo(tmp_path)), deadline=time.time() + 24 * 3600.0, node=node)
    session = AutonomousSession(SessionStart(BRANCH, rig.root, 1, task), setup, place)
    return Placed(session, account, toolbox, rig.repo, folder, places, unreachable)


def _launch_line(tmp_path: Path, unreachable: Path) -> tuple[str, ...]:
    """The line that enters :data:`NODE`'s container: a script that runs its command on this host, with nothing of
    this process's environment but the path and under the node's name, and that fails as a line that reaches no node
    while the file ``unreachable`` exists."""

    script = tmp_path / "enter-node-b"
    script.write_text(
        "#!/bin/bash\n"
        f'if [ -e {shlex.quote(str(unreachable))} ]; then echo "{NODE} does not answer" >&2; exit 255; fi\n'
        f'exec env -i "PATH=$PATH" NODE_NAME={NODE} "$@"\n'
    )
    script.chmod(0o755)
    return (str(script),)


def _environment(pid: int) -> dict[str, str]:
    """The environment the process ``pid`` was started with."""

    pairs = Path(f"/proc/{pid}/environ").read_bytes().decode(errors="replace").split("\0")
    return dict(pair.split("=", 1) for pair in pairs if "=" in pair)


async def test_a_branch_placed_on_another_node_runs_there_has_its_keep_measured_at_home_and_is_ended_by_its_stop(
    tmp_path: Path,
) -> None:
    placed = await _placed(tmp_path)

    await placed.session.preflight()

    assert placed.toolbox.placed == [(BRANCH, NODE)]
    assert placed.toolbox.leases == [], "the lease took no card of the home pool"
    assert placed.account.free(NODE) == (5,), "it took one card of the node's"
    held = placed.lease()
    assert isinstance(held, NodeBranchLease) and (held.node, held.gpu_ids) == (NODE, (4,))

    running = asyncio.create_task(placed.session.run())
    try:
        await _until(lambda: placed.toolbox.requests, "the import of the agent's keep")
        there = [_environment(pid) for pid in marked_pids(placed.sandbox_root)]
        assert there, "the agent runs on, having kept its change"
        assert {env.get("NODE_NAME") for env in there} == {NODE}, "started by the node's launch line"
        assert {env.get("ROCR_VISIBLE_DEVICES") for env in there} == {"4"}, "pinned to the lease's card"
        [request] = placed.toolbox.requests
        assert (request.branch_id, request.parent_commit) == (BRANCH, await placed.repo.head(BRANCH))
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await placed.session.stop()
        await placed.session.release()

    assert marked_pids(placed.sandbox_root) == [], "the stop ended the agent on its node, through its sandbox"
    assert placed.account.free(NODE) == NODE_CARDS, "and the lease's card is the node's again"
    assert placed.toolbox.released == [held.lease_id]


async def test_the_place_ends_what_a_branch_left_on_its_node_when_no_session_of_it_is_there_to_stop(
    tmp_path: Path,
) -> None:
    placed = await _placed(tmp_path)
    await placed.session.preflight()
    assert marked_pids(placed.sandbox_root), "the agent runs on its node, and nothing supervises it"

    await placed.places.end_on_node(BRANCH, NODE)

    assert marked_pids(placed.sandbox_root) == []
    await placed.places.end_on_node(BRANCH, NODE)
    assert NODE in placed.account.nodes(), "an end the node confirmed leaves the node in the account"
    assert placed.account.free(NODE) == (5,), "the card is the lease's until the lease is released"
    await placed.session.release()
    assert placed.account.free(NODE) == NODE_CARDS


async def test_a_stop_while_the_node_cannot_be_reached_is_no_stop_and_its_cards_stay_out_of_the_account(
    tmp_path: Path,
) -> None:
    placed = await _placed(tmp_path)
    await placed.session.preflight()
    placed.unreachable.touch()

    with pytest.raises(NodeUnreached):
        await placed.session.stop()
    with pytest.raises(NodeUnreached):
        await placed.places.end_on_node(BRANCH, NODE)

    assert marked_pids(placed.sandbox_root), "nothing reached the agent: it runs on"
    assert placed.account.free(NODE) == (5,), "the lease was not released, so its card is not given to another branch"
    assert NODE not in placed.account.nodes(), "and the node takes no further branch"
    assert await placed.account.node_for_agent() == "", "the next agent's branch is placed at home"

    placed.unreachable.unlink()
    await placed.places.end_on_node(BRANCH, NODE)

    assert marked_pids(placed.sandbox_root) == [], "the node answers again, and the place ends what was left"
    assert NODE not in placed.account.nodes(), "a node left out stays out for the leg"


class _CrashesOnItsNode:
    """The placed session under the runtime's supervisor, its run made to crash: it is made ready on its node, its
    run crashes once the node's launch line has stopped answering, and its stop and its release are its own."""

    def __init__(self, placed: Placed) -> None:
        self._placed = placed

    async def preflight(self) -> None:
        await self._placed.session.preflight()

    async def run(self) -> None:
        self._placed.unreachable.touch()
        raise RuntimeError("the agent CLI exited 1")

    async def set_k(self, k: int) -> None:
        return None

    async def stop(self) -> None:
        await self._placed.session.stop()

    async def release(self) -> None:
        await self._placed.session.release()


async def test_a_specialist_that_crashes_on_a_node_whose_launch_line_stopped_answering_is_given_up_and_keeps_its_card(
    tmp_path: Path,
) -> None:
    """The stop the supervisor asks after a crash is no stop there either. The crash is counted and noted all the
    same and the specialist given up, which is what has the scheduler stop the branch; that stop asks the session
    again, and the lease is given back only once the node answered and the agent was ended."""

    placed = await _placed(tmp_path / "node")
    rig = RuntimeRig(tmp_path / "runtime")
    await rig.open()
    runtime = rig.runtime(lambda start: _CrashesOnItsNode(placed))
    try:
        await runtime.start(SUPERVISED, await rig.repo.head(SUPERVISED))
        await _until_true(lambda: _any_notice(rig, "not restarted"), "the runtime to give the specialist up")

        status = await runtime.status(SUPERVISED)
        assert status is not None
        assert (status.running, status.crashes, status.gave_up, status.crashed_out) == (False, 1, True, True)
        [given_up] = [notice for notice in await rig.notices() if "not restarted" in notice]
        assert f"{NODE} was not reached" in given_up
        with pytest.raises(NodeUnreached):
            await runtime.stop(SUPERVISED)
        assert marked_pids(placed.sandbox_root), "nothing reached the agent: it runs on"
        assert placed.account.free(NODE) == (5,), "so its card is not given to another branch"
    finally:
        placed.unreachable.unlink(missing_ok=True)
        await runtime.stop(SUPERVISED)
        await rig.toolbox.close()

    assert marked_pids(placed.sandbox_root) == [], "the node answers again, and the branch's stop ends the agent"
    assert placed.account.free(NODE) == NODE_CARDS, "and gives its card back"
