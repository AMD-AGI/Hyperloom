# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A leg's other nodes: read from the file its environment names, each proved once, and the ones that pass joined to
the toolbox. The toolbox is the real local one of the toolbox's lease tests; a node's proof is stood in for."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.common.gpu_power_settings import DeclaredPowerSettings
from hyperloom.contracts.blackboard.vocab import LeaseKind
from hyperloom.contracts.lifecycle import HOME
from hyperloom.contracts.toolbox import LeaseCharge
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.session import other_nodes
from hyperloom.session.local_peers import leg_session
from hyperloom.session.nodes import NODES_ENV
from hyperloom.sandbox.launch_line import LaunchLineSandbox, NodeUnreached
from hyperloom.sandbox.socket import SandboxGone
from hyperloom.session.node_places import END_GRACE_SECONDS, NodePlaces
from hyperloom.session.other_nodes import (
    NODES_DIR,
    NODES_RECORD,
    LegSession,
    agents_on_nodes,
    bench_reads,
    branch_needs,
    join_other_nodes,
    sweep_then_prove,
)
from hyperloom.specialist.agent_watch import marked_pids
from hyperloom.scheduling.branches import SPECIALIST_CALL_SECONDS
from hyperloom.specialist.node_processes import CALL_SECONDS
from hyperloom.specialist.remote_sandbox import NODE_KILL_TRIES, RemoteAgentSandbox
from hyperloom.toolbox.node_check import OTHER_NAME, NodeRequest
from hyperloom.scheduling.placement import HomeOnly
from hyperloom.session.peers import PeersUnavailable
from hyperloom.tests.test_skeleton import SETTINGS, _stage
from hyperloom.toolbox.node_cards import NodeCards
from hyperloom.toolbox.tests import test_branch_leases
from hyperloom.toolbox.tests.test_branch_leases import Make
from hyperloom_common.gpu_card import SESSION_CARD_ENV, GpuCard

#: The real local toolbox of ``test_branch_leases``, which these tests take as a fixture.
local = test_branch_leases.local
DIGEST = "sha256:" + "a" * 64
DECLARED = DeclaredHardware(DeclaredPowerSettings(power_cap_w=600.0))
CARD = GpuCard("AMD Instinct MI300X", "74a1", "gfx942", 304, 196608, 5300.0, 2100)
WORKLOAD = SimpleNamespace(framework="vllm", tp=1, declared=DECLARED, model="org/model")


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


def _joined(session: LegSession, box, environ, prove=None):
    """The join of ``session`` in a process whose environment is ``environ``, each node's proof stood in for."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "environ", dict(environ))
        patch.setattr(other_nodes, "sweep_then_prove", prove or _Proofs())
        return join_other_nodes(session, box)


def _join(environ, tmp_path: Path, box, prove=None):
    directory = tmp_path / "session-0"
    return _joined(LegSession(directory, directory / "toolbox", WORKLOAD, DIGEST), box, environ, prove)


async def test_a_leg_given_no_other_node_runs_as_before(local: Make, tmp_path: Path) -> None:
    box = await local(cards=2)

    assert _join({}, tmp_path, box) is None
    assert box.node_leases is None


async def test_the_nodes_that_pass_their_proof_join_the_toolbox_s_account_of_cards(local: Make, tmp_path: Path) -> None:
    box = await local(cards=2)
    proofs = _Proofs()

    joined = _join(_environ(tmp_path, _node("node-b", 4, 5), _node("node-c", 0)), tmp_path, box, proofs)

    assert joined is not None and joined.places is box.node_leases.account
    assert dict(joined.lines) == {"node-b": ("ssh", "node-b", "enter"), "node-c": ("ssh", "node-c", "enter")}
    assert [await joined.places.node_for_agent() for _ in range(4)] == ["node-b", "node-b", "node-c", ""]
    lease = await box.lease_placed_sandbox("agent", "node-b", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))
    assert (lease.node, lease.gpu_ids) == ("node-b", (4,))


async def test_each_node_is_asked_once_for_its_own_cards_against_the_session_s_image_and_settings(
    local: Make, tmp_path: Path
) -> None:
    box = await local(cards=2)
    proofs = _Proofs()

    card = {SESSION_CARD_ENV: json.dumps(asdict(CARD))}
    _join({**_environ(tmp_path, _node("node-b", 4, 5)), **card}, tmp_path, box, proofs)

    launch, request, digest = proofs.asked["node-b"]
    session = tmp_path / "session-0"
    assert (launch, digest) == (("ssh", "node-b", "enter"), DIGEST)
    assert (request.node, request.cards, request.framework) == ("node-b", (4, 5), "vllm")
    assert (request.directory, request.declared, request.kind) == (str(session), DECLARED, CARD)
    assert request.probe == str(session / "toolbox" / NODES_DIR / "node-b.probe")


async def test_a_node_with_a_problem_is_left_out_and_the_record_says_why(local: Make, tmp_path: Path) -> None:
    box = await local(cards=2)
    proofs = _Proofs(node_b=["its card 4 is held by process 77", "its image is another"])

    joined = _join(_environ(tmp_path, _node("node-b", 4, 5), _node("node-c", 0)), tmp_path, box, proofs)

    assert joined is not None and joined.places.nodes() == ("node-c",)
    assert set(joined.lines) == {"node-b", "node-c"}, "what an earlier leg left on the first can still be ended"
    record = json.loads((tmp_path / "session-0" / "toolbox" / NODES_DIR / NODES_RECORD).read_text())
    assert record["nodes"] == [
        {"name": "node-b", "cards": [4, 5], "problems": ["its card 4 is held by process 77", "its image is another"]},
        {"name": "node-c", "cards": [0], "problems": []},
    ]
    assert record["home"]


async def test_a_node_with_fewer_cards_than_an_agent_s_lease_is_left_out_with_both_numbers(
    local: Make, tmp_path: Path
) -> None:
    """It is asked all the same: an earlier leg may have left a branch there."""
    box = await local(cards=4)
    proofs = _Proofs()
    directory = tmp_path / "session-0"
    workload = SimpleNamespace(**{**vars(WORKLOAD), "tp": 4})
    environ = _environ(tmp_path, _node("node-b", 0, 1), _node("node-c", 0, 1, 2, 3))

    joined = _joined(LegSession(directory, directory / "toolbox", workload, DIGEST), box, environ, proofs)

    assert joined is not None and joined.places.nodes() == ("node-c",)
    assert set(proofs.asked) == set(joined.lines) == {"node-b", "node-c"}
    record = json.loads((directory / "toolbox" / NODES_DIR / NODES_RECORD).read_text())
    assert record["nodes"][0]["problems"] == ["it was given 2 card(s) and an agent's lease takes 4"]


async def test_a_leg_whose_other_nodes_all_fail_runs_every_branch_at_home(local: Make, tmp_path: Path) -> None:
    box = await local(cards=2)

    joined = _join(_environ(tmp_path, _node("node-b", 4)), tmp_path, box, _Proofs(node_b=["it was not reached"]))

    assert joined is not None and joined.places.nodes() == () and box.node_leases is None
    assert [await joined.places.node_for_agent() for _ in range(3)] == [HOME] * 3


async def test_what_an_earlier_leg_left_is_ended_on_a_node_that_takes_no_branch_and_any_other_end_says_why_not(
    local: Make, tmp_path: Path
) -> None:
    """A node that runs another image now, one that is not reached, one whose line enters another machine, and one
    the leg was not given: only of the first is it known that nothing is left."""
    lines = {"node-b": NODE_LINE, "node-c": NO_NODE, "node-d": NODE_LINE}
    given = [{**_node(name, 0), "launch": list(line)} for name, line in lines.items()]
    proofs = _Proofs(node_b=["its image is another"], node_c=["it was not reached"], node_d=[f"{OTHER_NAME} node-z"])
    _, remote = await _branch_on_node(tmp_path)
    session = LegSession(tmp_path / "session-0", tmp_path / "session-0" / "toolbox", WORKLOAD, DIGEST)
    box = await local(cards=2)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(NODES_ENV, _environ(tmp_path, *given)[NODES_ENV])
        patch.setattr(other_nodes, "sweep_then_prove", proofs)
        _, places = agents_on_nodes(session, box, SimpleNamespace(), lambda branch: tmp_path / branch)

    await places.end_on_node("a1", "node-b")

    assert marked_pids(str(remote.root)) == []
    with pytest.raises(NodeUnreached, match="no route to host"):
        await places.end_on_node("a1", "node-c")
    for absent in ("node-d", "node-z"):
        with pytest.raises(NodeUnreached, match=f"given no line that enters {absent}"):
            await places.end_on_node("a1", absent)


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

    assert proofs.asked == {} and box.node_leases is None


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


async def test_a_session_on_one_node_starts_its_agent_and_its_specialists_at_home_and_no_record_names_a_node(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.settings = replace(SETTINGS, agents=("/agents/component",))

    await stage.run()

    roster = json.loads(stage.layout.roster.read_text())["entries"]
    assert {"agent", "first_batch"} <= {entry["origin"] for entry in roster}, "an agent's branch and specialists'"
    assert set(stage.sessions.nodes.values()) == {HOME}
    decisions = [json.loads(line) for line in stage.layout.decisions.read_text().splitlines()]
    assert not any("node" in row for row in (*roster, *(row["detail"] for row in decisions)))
    assert '"node"' not in stage.layout.judge.read_text(), "the judge is shown none"
    for record in (stage.layout.manifest, stage.layout.report):
        assert "nodes" not in json.loads(record.read_text())["agent_isolation"]
    assert not (stage.layout.toolbox / NODES_DIR).exists()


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


def test_the_scheduler_waits_long_enough_for_a_node_that_answers_no_call_to_be_left_out() -> None:
    """Cut before that, the end would be asked of a node that is still in the account and takes the next branch."""
    assert NODE_KILL_TRIES * (END_GRACE_SECONDS + CALL_SECONDS) < SPECIALIST_CALL_SECONDS


async def test_a_branch_on_a_node_this_leg_was_not_given_is_not_known_to_have_ended(tmp_path: Path) -> None:
    cards, remote = await _branch_on_node(tmp_path)

    def no_handle(node: str) -> LaunchLineSandbox:
        raise SandboxGone(f"this session was given no line that enters {node}")

    places = NodePlaces(cards, no_handle, lambda branch: tmp_path / branch / "session" / "sandbox")
    with pytest.raises(
        NodeUnreached,
        match="a1 ran there is not known to have ended: this session was given no line that enters node-z",
    ):
        await places.end_on_node("a1", "node-z")

    assert cards.nodes() == ("node-b",)
    await remote.stop()


async def test_a_node_where_an_agent_could_not_be_started_takes_no_further_branch_and_home_still_does(
    tmp_path: Path,
) -> None:
    cards = NodeCards({"node-b": (0,)}, 1, lambda cards: True)
    places = _places(tmp_path, cards)
    assert await places.node_for_agent() == "node-b"

    places.could_not_start("node-z", "no node of this leg")
    assert cards.nodes() == ("node-b",)

    places.could_not_start("node-b", "the agent of a1 could not be started there: its install exited 1")

    assert cards.nodes() == ()
    placed = [await places.node_for_agent() for _ in range(2)]
    assert placed == ["", ""], "home, the session's own node, is never left out"


def test_a_node_that_is_not_reached_for_its_sweep_fails_its_proof_with_why(tmp_path: Path) -> None:
    request = NodeRequest("node-b", (0,), "vllm", str(tmp_path), str(tmp_path / "probe"))

    found = sweep_then_prove(LaunchLineSandbox("node-b", NO_NODE), request, DIGEST)

    assert len(found) == 1 and found[0].startswith("it was not reached: ") and "no route to host" in found[0]


async def test_each_node_is_asked_for_what_a_branch_reads_and_holds_there_a_credential_by_its_name_alone(
    local: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A branch's commands are given the session's credentials by name, and read the model and the bench's tools on
    the node: a node that lacks one is found at the leg's start, not by a branch that is then withdrawn for good."""
    box = await local(cards=2)
    proofs = _Proofs()
    model, tools = tmp_path / "model", tmp_path / "tools"
    model.mkdir()
    tools.mkdir()
    bench = (("the staged tools the gate's client runs from", str(tools)), ("its prompts", str(tmp_path / "absent")))
    directory = tmp_path / "session-0"
    workload = SimpleNamespace(**{**vars(WORKLOAD), "model": str(model)})
    session = LegSession(directory, directory / "toolbox", workload, DIGEST, lambda: bench)
    gateway = {"ANTHROPIC_API_KEY": "a-value", "ANTHROPIC_BASE_URL": "https://gateway", "OPENAI_API_KEY": ""}
    gateway["OPENAI_BASE_URL"] = "https://team:a-password@other-gateway"
    gateway["HF_TOKEN"] = "a-lent-value"
    programs = tmp_path / "venv" / "bin"
    programs.mkdir(parents=True)
    for name in ("python3", "claude"):
        (programs / name).write_text("#!/bin/sh\n")
        (programs / name).chmod(0o755)
    gateway["PATH"] = str(programs)

    _joined(session, box, {**_environ(tmp_path, _node("node-b", 4)), **gateway}, proofs)

    request = proofs.asked["node-b"][1]
    assert request.reads == (("the model", str(model)), bench[0]), "what is not there at home is asked of no node"
    runs = (("the session's python3", str(programs / "python3")), ("the agent's CLI", str(programs / "claude")))
    assert request.runs == runs, "the programs an agent's commands run by name, where this machine's PATH finds them"
    held = ("ANTHROPIC_API_KEY", "HF_TOKEN", "OPENAI_BASE_URL")
    assert request.credentials == held, "also a URL with a password, and what a measured server is lent"
    assert not any(value in request.to_json() for value in ("a-value", "a-password", "a-lent-value"))
    record = (directory / "toolbox" / NODES_DIR / NODES_RECORD).read_text()
    assert json.loads(record)["asked"] == {
        "reads": [list(read) for read in request.reads],
        "runs": [list(run) for run in runs],
        "credentials": list(held),
    }
    assert json.loads(record)["not_asked"] == [list(bench[1])], "and the record says which, and that it was not asked"
    assert not any(value in record for value in ("a-value", "a-password", "a-lent-value"))


def test_a_model_that_is_no_path_here_is_asked_of_no_node_and_a_leg_without_nodes_reads_no_bench(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never() -> tuple:
        raise AssertionError("a leg that is given no other node does not read the gate's client for them")

    directory = tmp_path / "session-0"
    named = LegSession(directory, directory / "toolbox", WORKLOAD, DIGEST)
    absent = replace(named, workload=SimpleNamespace(model=str(tmp_path / "no-such-model")))

    assert branch_needs(named, {}) == other_nodes.BranchNeeds()
    assert branch_needs(absent, {}) == other_nodes.BranchNeeds(absent=(("the model", absent.workload.model),))
    assert _joined(replace(named, reads=never), object(), {}) is None


def test_what_the_bench_reads_is_what_the_gate_s_client_says_and_nothing_for_one_that_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said = (("the staged tools the gate's client runs from", "/cache/infx"),)
    asked = []

    def read(canonical: Path, toolbox_dir: Path, timeout_sec: float) -> SimpleNamespace:
        asked.append((canonical, toolbox_dir, timeout_sec))
        return SimpleNamespace(reads=lambda: said)

    def refused(*_: object) -> SimpleNamespace:
        raise other_nodes.SuiteRoundRefused("config_invalid", "the session froze no base launch to run on")

    monkeypatch.setattr(other_nodes, "read_gate_client", read)
    assert bench_reads(tmp_path / "canonical.yaml", tmp_path, 7200.0) == said
    assert asked == [(tmp_path / "canonical.yaml", tmp_path, 7200.0)]
    monkeypatch.setattr(other_nodes, "read_gate_client", refused)
    assert bench_reads(tmp_path / "canonical.yaml", tmp_path, 7200.0) == ()


async def test_a_session_asks_its_nodes_for_what_its_gate_s_client_reads_only_when_it_has_agents(
    local: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session's own wiring of its leg: the proof it uses unless told, the reads of the client its agents are
    given, the agents' sandboxes over the home's, and what the scheduler is handed."""
    proofs = _Proofs()
    tools = tmp_path / "tools"
    tools.mkdir()
    said = (("the staged tools the gate's client runs from", str(tools)),)
    read: list[tuple[str, Path, float]] = []

    def client(canonical: Path, toolbox_dir: Path, timeout_sec: float) -> SimpleNamespace:
        read.append((canonical.name, toolbox_dir, timeout_sec))
        return SimpleNamespace(reads=lambda: said)

    monkeypatch.setattr(other_nodes, "read_gate_client", client)
    monkeypatch.setattr(other_nodes, "sweep_then_prove", proofs)
    monkeypatch.setenv(NODES_ENV, _environ(tmp_path, _node("node-b", 4))[NODES_ENV])
    workload = SimpleNamespace(**vars(WORKLOAD), agentx=False, boot_budget_sec=None)
    host = SimpleNamespace(image=SimpleNamespace(digest=DIGEST))
    home = SimpleNamespace()

    def joined(directory: Path, agents: tuple[str, ...], box: object) -> tuple:
        toolbox_dir = directory / "toolbox"
        layout = SimpleNamespace(root=directory, toolbox=toolbox_dir, branch_dir=lambda branch: directory / branch)
        setup = SimpleNamespace(layout=layout, workload=workload, agents=agents)
        sandboxes, places = agents_on_nodes(leg_session(host, setup), box, home, layout.branch_dir)
        return sandboxes, places, proofs.asked.pop("node-b")[1]

    sandboxes, places, request = joined(tmp_path / "session-0", ("engine",), await local(cards=2))
    _, _, alone = joined(tmp_path / "session-1", (), await local(cards=2))

    assert request.reads == said and alone.reads == ()
    assert read == [("canonical.yaml", tmp_path / "session-0" / "toolbox", read[0][2])] and read[0][2] > 0
    assert sandboxes.home is home
    assert await places.node_for_agent() == "node-b"
    assert places.root_of("b03") == tmp_path / "session-0" / "b03" / "session" / "sandbox"


async def test_a_node_s_line_is_given_the_variables_its_file_names_for_its_client_at_its_proof_and_after(
    local: Make, tmp_path: Path
) -> None:
    """The proof runs the same line a branch's commands then run by: its client keeps what the file names, and
    nothing a node holds itself where the file names none."""
    box = await local(cards=2)
    kept: dict[str, tuple[str, ...]] = {}

    def prove(sandbox, request, image_digest) -> list[str]:
        kept[request.node] = sandbox.client_env
        return []

    named = {**_node("node-b", 4), "client_env": ["AWS_PROFILE"]}
    joined = _join(_environ(tmp_path, named, _node("node-c", 0)), tmp_path, box, prove)

    assert kept == {"node-b": ("AWS_PROFILE",), "node-c": ()}
    assert joined is not None and dict(joined.client_env) == {"node-b": ("AWS_PROFILE",)}
