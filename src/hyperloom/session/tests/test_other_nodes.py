# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A leg's other nodes: read from the file its environment names, each proved once, and the ones that pass joined to
the toolbox. The toolbox is the real local one of the toolbox's lease tests; a node's proof is stood in for."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.common.gpu_power_settings import DeclaredPowerSettings
from hyperloom.contracts.blackboard.vocab import LeaseKind
from hyperloom.contracts.toolbox import LeaseCharge
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.session import other_nodes
from hyperloom.session.nodes import NODES_ENV
from hyperloom.sandbox.launch_line import LaunchLineSandbox, NodeUnreached
from hyperloom.sandbox.socket import SandboxGone
from hyperloom.session.other_nodes import (
    NODES_DIR,
    NODES_RECORD,
    LegSession,
    NodePlaces,
    join_other_nodes,
    sweep_then_prove,
)
from hyperloom.specialist.agent_watch import marked_pids
from hyperloom.specialist.remote_sandbox import RemoteAgentSandbox
from hyperloom.toolbox.node_check import NodeRequest
from hyperloom.scheduling.placement import HomeOnly
from hyperloom.session.peers import PeersUnavailable
from hyperloom.tests.test_skeleton import _stage
from hyperloom.toolbox.node_cards import NodeCards
from hyperloom.toolbox.tests import test_branch_leases
from hyperloom.toolbox.tests.test_branch_leases import Make

#: The real local toolbox of ``test_branch_leases``, which these tests take as a fixture.
local = test_branch_leases.local
DIGEST = "sha256:" + "a" * 64
DECLARED = DeclaredHardware(DeclaredPowerSettings(power_cap_w=600.0))
WORKLOAD = SimpleNamespace(framework="vllm", tp=1, declared=DECLARED)


def _environ(tmp_path: Path, *nodes: dict) -> dict[str, str]:
    path = tmp_path / "nodes.json"
    path.write_text(json.dumps({"nodes": list(nodes)}))
    return {NODES_ENV: str(path)}


def _node(name: str, *cards: int) -> dict:
    return {"name": name, "cards": list(cards), "launch": ["ssh", name, "enter"]}


class _Proofs:
    """Stands in for a node's proof: ``problems`` by node, none for one it does not name; what each was asked is kept."""

    def __init__(self, **problems: list[str]) -> None:
        self.problems = {name.replace("_", "-"): found for name, found in problems.items()}
        self.asked: dict[str, tuple] = {}

    def __call__(self, sandbox, request, image_digest) -> list[str]:
        self.asked[request.node] = (sandbox.launch, request, image_digest)
        return self.problems.get(request.node, [])


def _join(environ, tmp_path: Path, box, prove=None):
    directory = tmp_path / "session-0"
    session = LegSession(directory, directory / "toolbox", WORKLOAD, DIGEST)
    return join_other_nodes(session, box, environ=environ, prove=prove or _Proofs())


async def test_a_leg_given_no_other_node_runs_as_before(local: Make, tmp_path: Path) -> None:
    box = await local(cards=2)

    assert _join({}, tmp_path, box) is None
    assert box.node_cards is None and box.node_leases is None


async def test_the_nodes_that_pass_their_proof_join_the_toolbox_s_account_of_cards(local: Make, tmp_path: Path) -> None:
    box = await local(cards=2)
    proofs = _Proofs()

    joined = _join(_environ(tmp_path, _node("node-b", 4, 5), _node("node-c", 0)), tmp_path, box, proofs)

    assert joined is not None and joined.places is box.node_cards
    assert dict(joined.lines) == {"node-b": ("ssh", "node-b", "enter"), "node-c": ("ssh", "node-c", "enter")}
    assert [await joined.places.node_for_agent() for _ in range(4)] == ["node-b", "node-b", "node-c", ""]
    lease = await box.lease_placed_sandbox("agent", "node-b", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))
    assert (lease.node, lease.gpu_ids) == ("node-b", (4,))


async def test_each_node_is_asked_once_for_its_own_cards_against_the_session_s_image_and_settings(
    local: Make, tmp_path: Path
) -> None:
    box = await local(cards=2)
    proofs = _Proofs()

    _join(_environ(tmp_path, _node("node-b", 4, 5)), tmp_path, box, proofs)

    launch, request, digest = proofs.asked["node-b"]
    session = tmp_path / "session-0"
    assert (launch, digest) == (("ssh", "node-b", "enter"), DIGEST)
    assert (request.node, request.cards, request.framework) == ("node-b", (4, 5), "vllm")
    assert (request.directory, request.declared) == (str(session), DECLARED)
    assert request.probe == str(session / "toolbox" / NODES_DIR / "node-b.probe")


async def test_a_node_with_a_problem_is_left_out_and_the_record_says_why(local: Make, tmp_path: Path) -> None:
    box = await local(cards=2)
    proofs = _Proofs(node_b=["its card 4 is held by process 77", "its image is another"])

    joined = _join(_environ(tmp_path, _node("node-b", 4, 5), _node("node-c", 0)), tmp_path, box, proofs)

    assert joined is not None and joined.places.nodes() == ("node-c",) and set(joined.lines) == {"node-c"}
    record = json.loads((tmp_path / "session-0" / "toolbox" / NODES_DIR / NODES_RECORD).read_text())
    assert record["nodes"] == [
        {"name": "node-b", "cards": [4, 5], "problems": ["its card 4 is held by process 77", "its image is another"]},
        {"name": "node-c", "cards": [0], "problems": []},
    ]
    assert record["home"]


async def test_a_leg_whose_other_nodes_all_fail_runs_every_branch_at_home(local: Make, tmp_path: Path) -> None:
    box = await local(cards=2)

    joined = _join(_environ(tmp_path, _node("node-b", 4)), tmp_path, box, _Proofs(node_b=["it was not reached"]))

    assert joined is None and box.node_cards is None


async def test_a_file_that_cannot_be_read_as_the_legs_nodes_refuses_the_session(local: Make, tmp_path: Path) -> None:
    box = await local(cards=2)

    with pytest.raises(PeersUnavailable, match=f"other nodes cannot be read: {NODES_ENV}: .*absent.json"):
        _join({NODES_ENV: str(tmp_path / "absent.json")}, tmp_path, box)


async def test_a_session_another_account_can_reach_is_refused_before_any_node_is_asked(
    local: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A node executes the scripts the session writes below its directory."""
    box = await local(cards=2)
    proofs = _Proofs()
    monkeypatch.setattr(other_nodes, "private_to", lambda directory, uid: False)

    with pytest.raises(PeersUnavailable, match="no other account can reach"):
        _join(_environ(tmp_path, _node("node-b", 4)), tmp_path, box, proofs)

    assert proofs.asked == {} and box.node_cards is None


def test_other_nodes_are_for_a_session_whose_tests_run_on_this_machine_s_cards(tmp_path: Path) -> None:
    with pytest.raises(PeersUnavailable, match="machine's cards; this session's tests run elsewhere"):
        _join(_environ(tmp_path, _node("node-b", 4)), tmp_path, object())


async def test_a_session_hands_its_leg_s_places_to_the_scheduler_and_the_home_node_alone_without_them(
    tmp_path: Path,
) -> None:
    """The scheduler asks its context where an agent's branch can start; a leg on one node answers the home node."""
    alone, given = _stage(tmp_path / "alone"), _stage(tmp_path / "given")
    places = NodeCards({"node-b": (0,)}, 1, lambda cards: True)
    made = given.factory
    given.factory = lambda setup: replace(made(setup), places=places)  # type: ignore[method-assign]

    assert isinstance(alone._session()._context.places, HomeOnly)
    assert given._session()._context.places is places


#: A node's launch line on this host, and one that reaches no node.
NODE_LINE = ("env", "-i", f"PATH={os.environ['PATH']}")
NO_NODE = ("bash", "-c", "echo 'no route to host' >&2; exit 255", "line")


async def _branch_on_node(tmp_path: Path, branch: str = "a1") -> tuple[NodeCards, RemoteAgentSandbox]:
    """An account of one other node, and the sandbox of ``branch`` there with a process of its agent running."""
    remote = RemoteAgentSandbox(
        LaunchLineSandbox("node-b", NODE_LINE),
        tmp_path / branch / "session" / "sandbox",
        (),
        cards=1,
        node_cards=(0,),
        grace_seconds=1.0,
        poll_seconds=0.05,
        probe_seconds=0.0,
    )
    await remote.start("setsid sleep 300 & wait", tmp_path, {})
    return NodeCards({"node-b": (0,)}, 1, lambda cards: False), remote


def _places(tmp_path: Path, cards: NodeCards, line: tuple[str, ...] = NODE_LINE) -> NodePlaces:
    handle = LaunchLineSandbox("node-b", line)
    return NodePlaces(cards, lambda node: handle, lambda branch: tmp_path / branch / "session" / "sandbox")


async def test_the_scheduler_ends_what_a_branch_has_on_a_node_by_the_branch_s_id_alone(tmp_path: Path) -> None:
    """It asks by itself, beside the session's own stop: also for a branch whose session is gone."""
    cards, remote = await _branch_on_node(tmp_path)
    places = _places(tmp_path, cards)
    assert marked_pids(str(remote.root)) != []

    await places.end_on_node("a1", "node-b")
    await places.end_on_node("a1", "node-b")
    await places.end_on_node("a9", "node-b")

    assert marked_pids(str(remote.root)) == [] and cards.nodes() == ("node-b",)
    assert await places.node_for_agent() == "node-b"


async def test_a_node_where_a_branch_could_not_be_ended_is_left_out_and_the_scheduler_is_told(tmp_path: Path) -> None:
    cards, remote = await _branch_on_node(tmp_path)

    with pytest.raises(NodeUnreached, match="not known to have ended"):
        await _places(tmp_path, cards, NO_NODE).end_on_node("a1", "node-b")

    assert cards.nodes() == () and await _places(tmp_path, cards).node_for_agent() is None
    assert marked_pids(str(remote.root)) != []
    await _places(tmp_path, cards).end_on_node("a1", "node-b")
    assert marked_pids(str(remote.root)) == []


async def test_a_branch_on_a_node_this_leg_was_not_given_is_not_known_to_have_ended(tmp_path: Path) -> None:
    cards, remote = await _branch_on_node(tmp_path)

    def no_handle(node: str) -> LaunchLineSandbox:
        raise SandboxGone(f"{node} is no node this session was given")

    places = NodePlaces(cards, no_handle, lambda branch: tmp_path / branch / "session" / "sandbox")
    with pytest.raises(NodeUnreached, match="a1 ran there is not known to have ended: node-z is no node"):
        await places.end_on_node("a1", "node-z")

    assert cards.nodes() == ("node-b",)
    await remote.stop()


def test_a_node_that_is_not_reached_for_its_sweep_fails_its_proof_with_why(tmp_path: Path) -> None:
    request = NodeRequest("node-b", (0,), "vllm", str(tmp_path), str(tmp_path / "probe"))

    found = sweep_then_prove(LaunchLineSandbox("node-b", NO_NODE), request, DIGEST)

    assert len(found) == 1 and found[0].startswith("it was not reached: node-b was not reached")
