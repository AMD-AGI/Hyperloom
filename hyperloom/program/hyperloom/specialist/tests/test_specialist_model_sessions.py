# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import asyncio
import os
import shlex
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.common.isolation.agent_isolation import BwrapIsolation
from hyperloom.measure.compile import PackageBase
from hyperloom.sandbox.socket import SandboxGone
from hyperloom.common.isolation.bwrap import BwrapProbe, Scratch
from hyperloom.contracts.toolbox import BranchLease
from hyperloom.specialist import agent_sessions
from hyperloom.specialist.agent_sandbox import UNCONFINED
from hyperloom.specialist.agent_spec import AgentSpec
from hyperloom.specialist.component_agent import MAPPED
from hyperloom.specialist.dossier_pass import DossierOutcome, DossierSetup, DossierStart
from hyperloom.specialist.agent_sessions import (
    AgentSessions,
    LocalAgentSandboxes,
    NodeAgentSandboxes,
    with_agents,
)
from hyperloom.specialist.autonomous_session import AutonomousSession
from hyperloom.specialist.gate_client import read_gate_client
from hyperloom.specialist.map_session import MapCalls
from hyperloom.specialist.agent_session import AgentCommand, AgentSession, AgentSetup, BranchPlace
from hyperloom.specialist.model_sessions import ModelSessions, model_sessions
from hyperloom.specialist.prompts import RoleWorkload, role_prompt
from hyperloom.contracts.lifecycle import BranchTask
from hyperloom.specialist.runtime import SessionStart
from hyperloom.specialist.warm_start import WarmStart
from hyperloom.specialist import worktree as worktree_module
from hyperloom.specialist.worktree import BranchWorktree, SourceBase
from hyperloom.toolbox.node_leases import NodeBranchLease


@dataclass
class _Worktree:
    """A branch's worktree as a sandbox's factory reads it."""

    path: Path
    source_dir = BranchWorktree.source_dir


def test_a_branch_s_sessions_and_its_worktree_tools_share_one_worktree_on_one_source_base(tmp_path, monkeypatch):
    package = tmp_path / "site-packages" / "vllm"
    package.mkdir(parents=True)
    (package / "config.py").write_bytes(b"max_num_seqs = 128\n")
    installed = PackageBase("vllm", package, None, None)
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: installed)
    role = role_prompt(RoleWorkload("qwen3-8b on vllm, TP 1, concurrency 64"))
    command = AgentCommand("claude", "claude", model="claude-opus-5-5")
    setup = AgentSetup(command, role, {}, object(), object(), object(), object())

    def built() -> ModelSessions:
        return model_sessions(
            setup,
            base=SourceBase(tmp_path / "MB-source"),
            components=("vllm",),
            branch_dir=lambda branch: tmp_path / "MB-branches" / branch,
            blackboard_for=lambda branch: object(),
        )

    sessions = built()

    assert isinstance(sessions.factory(SessionStart("s1", "c0", 2, BranchTask("leads"))), AgentSession)
    worktree = sessions.worktrees("s1")
    assert worktree.path == tmp_path / "MB-branches" / "s1" / "worktree"
    assert (worktree.path / "vllm" / "config.py").read_bytes() == b"max_num_seqs = 128\n"
    assert built().worktrees("s1").path == worktree.path


def _agent_sessions() -> AgentSessions:
    spec = AgentSpec("/models/m", "vllm", 1, "bf16", "mi355x", {}, "output_throughput", "", {}, "", (), 3600.0, 31100)
    command = AgentCommand("claude", "claude", model="claude-opus-5-5")
    return AgentSessions(
        spec, command, {}, object(), object(), LocalAgentSandboxes(object(), choose=lambda: UNCONFINED), object()
    )


def test_an_agent_branch_waits_for_cards_while_it_would_still_run_the_session_s_least(tmp_path):
    agents = replace(_agent_sessions(), least_run_seconds=3780.0)
    place = BranchPlace(_Worktree(tmp_path / "worktree"), object(), tmp_path / "session")

    session = agents.session(SessionStart("a1", "c0", 1, BranchTask(agent="/agents/component")), place)

    assert session._setup.least_run_seconds == 3780.0


def test_a_session_that_runs_no_agent_has_no_sandboxes_and_refuses_an_agent_branch_by_name(tmp_path):
    agents = replace(_agent_sessions(), sandboxes=None)
    place = BranchPlace(_Worktree(tmp_path / "worktree"), object(), tmp_path / "session")

    with pytest.raises(ValueError, match="a1 runs an agent, and the session has no sandboxes"):
        agents.session(SessionStart("a1", "c0", 1, BranchTask(agent="/agents/component")), place)


def test_a_branch_whose_task_names_an_agent_runs_it_on_ports_of_its_own_in_the_sandbox_it_leases(tmp_path, monkeypatch):
    package = tmp_path / "site-packages" / "vllm"
    package.mkdir(parents=True)
    (package / "config.py").write_bytes(b"max_num_seqs = 128\n")
    installed = PackageBase("vllm", package, None, None)
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: installed)
    setup = AgentSetup(AgentCommand("claude", "claude"), "role", {}, object(), object(), object(), object())
    base = SourceBase(tmp_path / "MB-source")

    def branch_dir(branch: str) -> Path:
        return tmp_path / "MB-branches" / branch

    def blackboard_for(branch: str) -> object:
        return object()

    sessions = model_sessions(
        setup, base=base, components=("vllm",), branch_dir=branch_dir, blackboard_for=blackboard_for
    )
    built = with_agents(sessions, _agent_sessions(), branch_dir=branch_dir, blackboard_for=blackboard_for)
    first, second, third = (
        built.factory(SessionStart(branch, "c0", 1, BranchTask(agent="https://example.com/agent.git")))
        for branch in ("a1", "a2", "a3")
    )
    again = built.factory(SessionStart("a1", "c0", 1, BranchTask(agent="https://example.com/agent.git")))

    assert all(isinstance(session, AutonomousSession) for session in (first, second, third))
    specs = [session._setup.spec for session in (first, second, third, again)]
    assert [spec.port for spec in specs] == [31100, 31110, 31120, 31100]
    lease = BranchLease("lease-1", "a1", (6,), tmp_path / "lease-1", {"SGLANG_USE_AITER": "1"}, 1)
    sandbox = first._setup.sandbox(lease)
    assert (sandbox.cards, sandbox.root) == ((6,), lease.root)
    host_tmp = tmp_path / "host-tmp"  # the sandbox's own temporary directory is made below the host's
    host_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(host_tmp))
    assert sandbox.env({})["SGLANG_USE_AITER"] == "1"
    assert isinstance(built.factory(SessionStart("s1", "c0", 1, BranchTask("leads"))), AgentSession)
    with pytest.raises(ValueError, match="no specialist stands for"):
        sessions.factory(SessionStart("a1", "c0", 1, BranchTask(agent="https://example.com/agent.git")))


#: The canonical measurement as the toolbox renders it, the fields the gate's client is run with.
CANONICAL = """\
benchmark:
  framework: sglang
  model: /models/Qwen3-Next-80B-A3B-Instruct-FP8
  envs:
    TP: 2
    CONC: '64'
    ISL: 1024
    OSL: 1024
    RANDOM_RANGE_RATIO: 1
    NUM_PROMPTS: 320
    NUM_WARMUPS: 8
    RUN_EVAL: 'true'
    BENCH_TRUST_REMOTE_CODE: '1'
  benchmark_script: sglang_mi355x.sh
  inferencex_path: /cache/InferenceX
"""


def test_each_agent_s_spec_carries_its_branch_s_share_of_the_directions(tmp_path):
    agents = _agent_sessions()
    place = BranchPlace(_Worktree(tmp_path / "worktree"), object(), tmp_path / "session")
    tasks = (BranchTask(agent="/agents/component", plan="/shares/share-1.json"), BranchTask(agent="/agents/component"))

    specs = [
        agents.session(SessionStart(branch, "c0", 1, task), place)._setup.spec
        for branch, task in zip(("a1", "a2"), tasks)
    ]

    assert [spec.plan for spec in specs] == ["/shares/share-1.json", None]


async def test_the_dossier_pass_runs_on_a_port_block_of_its_own_and_its_dossier_reaches_later_branches(
    tmp_path, monkeypatch
):
    agents = _agent_sessions()
    place = BranchPlace(_Worktree(tmp_path / "worktree"), object(), tmp_path / "session")
    ran: list[DossierSetup] = []

    async def run(start: DossierStart, setup: DossierSetup) -> DossierOutcome:
        ran.append(setup)
        return DossierOutcome(tmp_path / "directions.json", tmp_path / "docs" / "dossier" / "qwen3-8b", MAPPED)

    monkeypatch.setattr(agent_sessions, "run_dossier_pass", run)
    outcome = await agents.dossier_pass(DossierStart("/agents/component", "c0", 1.0), lambda: place)
    spec = agents.session(SessionStart("a1", "c0", 1, BranchTask(agent="/agents/component")), place)._setup.spec

    assert outcome.reason == MAPPED
    [setup] = ran
    assert (setup.spec.port, setup.agent_dir) == (31100, tmp_path / "session" / "agent")
    assert (spec.port, spec.dossier) == (31110, str(tmp_path / "docs" / "dossier" / "qwen3-8b"))


def _worktree(tmp_path):
    """What stands for a branch's worktree: its path, and the directory a framework's package is imported from."""
    return SimpleNamespace(path=tmp_path / "worktree", source_dir=lambda _component: tmp_path / "worktree")


async def test_a_branch_opened_on_a_warm_start_s_plan_is_given_the_dossier_that_goes_with_that_plan(
    tmp_path, monkeypatch
):
    agents = replace(_agent_sessions(), dossier="/reviewed/dossier/qwen3-8b")
    plans = (str(tmp_path / "warm" / "b01" / "share-1.json"), None, str(tmp_path / "warm" / "b03" / "share-1.json"))
    left = WarmStart(plans, (tmp_path / "b01" / "dossier" / "qwen3-8b", None, None), ("b01", "b02", "b03"))
    answers = [None, left]
    asked: list[tuple] = []

    def place(branch: str) -> BranchPlace:
        return BranchPlace(_worktree(tmp_path), object(), tmp_path / branch / "session")

    async def ask(lines, out):
        asked.append((lines, out))
        return answers.pop(0)

    monkeypatch.setattr(agent_sessions, "warm_start", ask)
    built = with_agents(
        ModelSessions(lambda start: None, lambda branch: None), agents, branch_dir=Path, blackboard_for=lambda _: None
    )
    assert built.warm_start is not None
    given = [[tmp_path / "b01" / "session"], [tmp_path / "b02" / "session"], [tmp_path / "b03" / "session"]]

    assert await built.warm_start(given, tmp_path / "warm") is None  # nothing was ever mapped
    assert await built.warm_start(given, tmp_path / "warm") == left
    opened = (("a1", plans[0]), ("a3", plans[2]), ("a4", "/shares/share-1.json"), ("a5", ""))
    dossiers = [
        agents.session(
            SessionStart(branch, "c0", 1, BranchTask(agent="/agents/component", plan=plan)), place(branch)
        )._setup.spec.dossier
        for branch, plan in opened
    ]

    assert asked == [(given, tmp_path / "warm")] * 2
    # Its own branch's dossier with the first plan; the session's with a plan whose branch held none, and with any
    # plan that is no warm start's.
    assert dossiers == [str(tmp_path / "b01" / "dossier" / "qwen3-8b"), *["/reviewed/dossier/qwen3-8b"] * 3]
    # Building a branch's run leaves no note of the branch it goes on from: the session keeps each agent's line itself.
    assert not [branch for branch, _ in opened if list((tmp_path / branch).rglob("agent-line.json"))]


def test_an_agent_that_opens_again_with_no_plan_starts_from_the_dossier_its_branch_wrote(tmp_path):
    written = tmp_path / "b01" / "dossier" / "qwen3-8b"
    place = BranchPlace(_worktree(tmp_path), object(), tmp_path / "a1" / "session")
    without, given = _agent_sessions(), replace(_agent_sessions(), dossier="/reviewed/dossier/qwen3-8b")

    for agents in (without, given):
        agents.warmed(WarmStart(("",), (written,), ("b01",)))
    specs = [
        agents.session(SessionStart("a1", "c0", 1, BranchTask(agent="/agents/component")), place)._setup.spec
        for agents in (without, given)
    ]

    # The session's own dossier stays where it has one; the branch opens with no plan either way.
    assert [spec.dossier for spec in specs] == [str(written), "/reviewed/dossier/qwen3-8b"]
    assert [spec.plan for spec in specs] == [None, None]


def test_an_agent_branch_of_a_run_that_ran_no_pass_is_given_the_dossier_an_earlier_run_s_pass_wrote(tmp_path):
    written: list[Path] = []
    maps = MapCalls(None, None, lambda: written[-1] if written else None)
    agents = replace(_agent_sessions(), maps=maps)
    place = BranchPlace(_Worktree(tmp_path / "worktree"), object(), tmp_path / "session")
    task = BranchTask(agent="/agents/component", plan="/shares/share-1.json")

    def dossier_of(branch: str) -> str | None:
        return agents.session(SessionStart(branch, "c0", 1, task), place)._setup.spec.dossier

    assert dossier_of("a1") is None
    written.append(tmp_path / "docs" / "dossier" / "qwen3-8b")
    assert dossier_of("a2") == str(written[-1])


async def test_the_shares_of_a_mapping_branch_are_given_the_dossier_that_goes_with_its_map_alone(tmp_path, monkeypatch):
    """Not the one the user gave with another map, nor one of an earlier pass; a pass of an earlier run is asked of the
    session's record, as when its map was reviewed between two runs."""
    recorded: list[Path] = []
    maps = MapCalls(None, None, lambda: recorded[-1] if recorded else None)
    agents = replace(_agent_sessions(), maps=maps, dossier="/given/dossier/qwen3-8b")
    place = BranchPlace(_worktree(tmp_path), object(), tmp_path / "session")
    wrote = tmp_path / "dossier"

    async def run(_start: DossierStart, _setup: DossierSetup) -> DossierOutcome:
        return DossierOutcome(tmp_path / "m.json", wrote, MAPPED)

    monkeypatch.setattr(agent_sessions, "run_dossier_pass", run)

    def share(branch: str) -> str | None:
        task = BranchTask(agent="/agents/component", plan="/shares/share-1.json")
        return agents.session(SessionStart(branch, "c0", 1, task), place)._setup.spec.dossier

    def mapping(branch: str) -> None:
        agents.session(SessionStart(branch, "c0", 1, BranchTask(map_for=("/agents/component",))), place)

    assert share("a1") == "/given/dossier/qwen3-8b"
    mapping("m1")
    await agents._mapped("m1", place, DossierStart("/agents/component", "c0", 1.0))
    assert share("a2") == str(wrote)
    mapping("m2")
    assert share("a3") is None, "its pass wrote none, or it ran none"
    recorded.append(tmp_path / "kept")
    mapping("m3")
    assert share("a4") == str(recorded[-1])


@pytest.mark.parametrize("beside", ["/warm/b02/left.json", ""], ids=["goes on", "maps again"])
def test_an_agent_opened_anew_at_a_take_up_is_given_the_dossier_the_session_s_pass_wrote(tmp_path, beside):
    of_the_pass, own = tmp_path / "pass" / "qwen3-8b", tmp_path / "b02" / "dossier" / "qwen3-8b"
    agents = replace(_agent_sessions(), maps=MapCalls(None, None, lambda: of_the_pass))
    place = BranchPlace(_worktree(tmp_path), object(), tmp_path / "session")

    # The first agent's share never started, so it opens on that share again, beside an agent with a branch behind it.
    agents.warmed(WarmStart((None, beside), (None, own), ("", "b02")))

    anew, other = (
        agents.session(SessionStart(branch, "c0", 1, BranchTask(agent="/agents/component", plan=plan)), place)
        for branch, plan in (("a1", "/shares/share-1.json"), ("a2", beside))
    )
    assert anew._setup.spec.dossier == str(of_the_pass)
    assert other._setup.spec.dossier == str(own if beside else of_the_pass)


def test_a_run_given_a_reviewed_dossier_gives_it_to_every_agent_branch(tmp_path):
    agents = replace(_agent_sessions(), dossier="/reviewed/dossier/qwen3-8b")
    place = BranchPlace(_Worktree(tmp_path / "worktree"), object(), tmp_path / "session")

    specs = [
        agents.session(SessionStart(branch, "c0", 1, BranchTask(agent="/agents/component")), place)._setup.spec
        for branch in ("a1", "a2")
    ]

    assert [spec.dossier for spec in specs] == ["/reviewed/dossier/qwen3-8b"] * 2


def _flags(argv: list[str]) -> dict[str | None, object]:
    """One pass of the gate's client: its interpreter and module under ``None``, then each flag's value (``True`` for a
    switch); the ``NAME=value`` environment prefix is left out."""

    argv = [token for token in argv if "=" not in token or token.startswith("-")]
    flags: dict[str | None, object] = {None: argv[:3]}
    rest = argv[3:]
    for index, token in enumerate(rest):
        if token.startswith("--"):
            following = rest[index + 1] if index + 1 < len(rest) else "--"
            flags[token] = True if following.startswith("--") else following
    return flags


def test_each_agent_is_given_the_client_the_gate_measures_with_on_its_own_port(tmp_path):
    canonical = tmp_path / "canonical.yaml"
    canonical.write_text(CANONICAL, encoding="utf-8")
    agents = replace(_agent_sessions(), client=read_gate_client(canonical, tmp_path, 0))
    places = [
        BranchPlace(_Worktree(tmp_path / branch / "worktree"), object(), tmp_path / branch / "session")
        for branch in ("a1", "a2")
    ]

    first, second = (
        agents.session(SessionStart(branch, "c0", 1, BranchTask(agent="agent")), place)
        for branch, place in zip(("a1", "a2"), places)
    )

    warmup, measured = (_flags(shlex.split(part)) for part in second._setup.spec.client.split(" && "))
    assert measured[None] == ["python3", "-m", "infx.bench_serving.benchmark_serving"]
    assert {key: measured[key] for key in ("--model", "--backend", "--base-url", "--dataset-name")} == {
        "--model": "/models/Qwen3-Next-80B-A3B-Instruct-FP8",
        "--backend": "vllm",
        "--base-url": "http://0.0.0.0:31110",
        "--dataset-name": "random",
    }
    assert [measured[key] for key in ("--random-input-len", "--random-output-len", "--max-concurrency")] == [
        "1024", "1024", "64",
    ]  # fmt: skip
    assert (measured["--num-prompts"], warmup["--num-prompts"]) == ("320", "8")
    assert float(measured["--random-range-ratio"]) == 1
    assert "--ignore-eos" in measured and "--trust-remote-code" in measured
    assert "http://0.0.0.0:31100" in first._setup.spec.client
    assert (first._setup.spec.metric_file, first._setup.spec.metric_field) == (
        "inferencex_result.json",
        "output_throughput",
    )


def test_each_agentx_agent_is_given_the_gate_s_replay_on_its_own_port_bounded_as_the_gate_s_round(
    tmp_path, monkeypatch
):
    from hyperloom.rounds.suite.rounds import TOOL_CACHE_ENV
    from hyperloom.specialist.tests.test_specialist_gate_client import _agentx_session
    from inference_suite.cli import read_config

    monkeypatch.setenv(TOOL_CACHE_ENV, str(tmp_path / "tools"))
    canonical, _ = _agentx_session(tmp_path, tmp_path / "tools")
    agents = _agent_sessions()
    agents = replace(
        agents,
        spec=replace(agents.spec, metric="total_token_throughput"),
        client=read_gate_client(canonical, canonical.parent.parent, 4800),
    )
    places = [
        BranchPlace(_Worktree(tmp_path / branch / "worktree"), object(), tmp_path / branch / "session")
        for branch in ("a1", "a2")
    ]

    specs = [
        agents.session(SessionStart(branch, "c0", 1, BranchTask(agent="agent")), place)._setup.spec
        for branch, place in zip(("a1", "a2"), places)
    ]

    for spec in specs:
        words = shlex.split(spec.client)
        config = read_config(Path(words[words.index("--config") + 1]), tmp_path / "out")
        assert (config.server.port, spec.client_seconds) == (spec.port, 4800)
        assert (spec.metric_file, spec.metric_field) == ("report.json", "agentx.throughput.total_tokens_per_second")
    assert [spec.port for spec in specs] == [31100, 31110]


class _Home:
    """The sandboxes of the home node, as far as a session with other nodes asks them."""

    def __init__(self, config: Path) -> None:
        self.config, self.made = config, []

    def sandbox(self, branch, place, source, lease):
        self.made.append((branch, lease.lease_id))
        return "a sandbox at home"

    def claude_config(self, place):
        return self.config


def test_a_branch_placed_on_another_node_runs_in_that_nodes_container_pinned_to_its_lease_s_cards(tmp_path):
    home = _Home(tmp_path / "home-claude")
    sandboxes = NodeAgentSandboxes(home, {"node-b": ("ssh", "node-b", "enter")})
    one, other = (BranchPlace(SimpleNamespace(), object(), tmp_path / name / "session") for name in ("a1", "a2"))
    lease = NodeBranchLease("lease-1", "a1", (4, 6), tmp_path / "lease", {}, 8, node="node-b")

    first = sandboxes.sandbox("a1", one, tmp_path / "src", lease)
    second = sandboxes.sandbox(
        "a2", other, tmp_path / "src", NodeBranchLease("l2", "a2", (5,), tmp_path, {}, 8, "node-b")
    )

    assert (first.sandbox.node, first.sandbox.launch) == ("node-b", ("ssh", "node-b", "enter"))
    assert first.sandbox is second.sandbox, "the branches of one node share its handle"
    assert (first.root, first.cards, first.node_cards) == (one.workspace / "sandbox", 2, (4, 6))
    assert first.python_path == (tmp_path / "src",) and first.tmp != second.tmp
    assert sandboxes.claude_config(one) == one.workspace / "sandbox" / "home" / ".claude"
    assert home.made == []


def test_a_branch_at_home_in_a_session_with_other_nodes_runs_as_the_home_node_runs_it(tmp_path):
    home = _Home(tmp_path / "home-claude")
    sandboxes = NodeAgentSandboxes(home, {"node-b": ("enter",)})
    place = BranchPlace(SimpleNamespace(), object(), tmp_path / "a1" / "session")

    made = sandboxes.sandbox("a1", place, tmp_path / "src", BranchLease("lease-1", "a1", (0,), tmp_path, {}, 7))

    assert made == "a sandbox at home" and home.made == [("a1", "lease-1")]
    assert sandboxes.claude_config(place) == tmp_path / "home-claude"


def test_a_lease_read_back_after_a_crash_finds_its_node_s_sandbox_and_one_of_a_node_not_given_is_gone(tmp_path):
    """The handle is the node's name and its line, which the leg has again; nothing of it was this process's alone."""
    sandboxes = NodeAgentSandboxes(_Home(tmp_path), {"node-b": ("enter",)})
    place = BranchPlace(SimpleNamespace(), object(), tmp_path / "a1" / "session")

    again = sandboxes.sandbox(
        "a1", place, tmp_path / "src", NodeBranchLease("l1", "a1", (3,), tmp_path, {}, 8, "node-b")
    )

    assert again.sandbox.sandbox_id == "node:node-b" and again.node_cards == (3,)
    with pytest.raises(SandboxGone, match="given no line that enters node-c"):
        sandboxes.sandbox("a1", place, tmp_path / "src", NodeBranchLease("l2", "a1", (0,), tmp_path, {}, 8, "node-c"))


def test_where_bubblewrap_sandboxes_an_agent_its_sandbox_writes_its_branch_s_trees_and_keeps_its_own_claude_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INFERENCE_SUITE_TOOL_CACHE", str(tmp_path / "tools"))
    asked: list[object] = []
    isolation = BwrapIsolation(BwrapProbe("/usr/bin/bwrap", (0, 13, 1), ()))

    def choose() -> BwrapIsolation:
        asked.append(isolation)
        return isolation

    git_dir, objects = tmp_path / "base" / ".git", tmp_path / "objects"
    worktree = SimpleNamespace(
        path=tmp_path / "worktree", linked=(tmp_path / "base" / "3rdparty",), admin=git_dir / "worktrees" / "w"
    )
    for path in (worktree.path, *worktree.linked, worktree.admin, git_dir / "objects" / "info", objects):
        path.mkdir(parents=True)
    (git_dir / "objects" / "info" / "alternates").write_text(f"{objects}\n")
    (tmp_path / "branch" / "session").mkdir(parents=True)
    place = BranchPlace(worktree, object(), tmp_path / "branch" / "session")
    sandboxes = LocalAgentSandboxes(object(), choose=choose)
    lease = BranchLease("lease-1", "a1", (6,), tmp_path / "lease-1", {"ROCPROFILER_QUEUE_INTERPOSITION": "0"}, 1)

    sandbox = sandboxes.sandbox("a1", place, worktree.path / "python", lease)
    try:
        home = place.workspace / "sandbox" / "home"
        env = sandbox.env({})
        assert sandbox.isolation is isolation and sandbox.paths.home == home
        assert sandbox.paths.writable == (place.workspace, worktree.path, git_dir), "the agent commits in its worktree"
        assert sandbox.paths.readable == (*worktree.linked, objects, tmp_path / "tools")
        assert sandboxes.claude_config(place) == home / ".claude" == Path(env["CLAUDE_CONFIG_DIR"])
        assert env["ROCPROFILER_QUEUE_INTERPOSITION"] == "0", "the agent's commands start from its lease's environment"
    finally:
        asyncio.run(sandbox.stop())
    assert len(asked) == 1, "the session asks once how its sandboxes run"
    unconfined = LocalAgentSandboxes(object(), choose=lambda: UNCONFINED)
    assert unconfined.claude_config(place) != home / ".claude"


def test_a_bubblewrapped_agent_reads_the_staged_tools_its_gate_client_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = tmp_path / "inference-suite-tools"
    tools.mkdir()
    monkeypatch.setenv("INFERENCE_SUITE_TOOL_CACHE", str(tools))
    isolation = BwrapIsolation(BwrapProbe("/usr/bin/bwrap", (0, 13, 1), ()))
    worktree = SimpleNamespace(path=tmp_path / "worktree", linked=(), admin=None)
    worktree.path.mkdir()
    place = BranchPlace(worktree, object(), tmp_path / "branch" / "session")
    lease = BranchLease("lease-1", "a1", (6,), tmp_path / "lease-1", {}, 1)

    sandbox = LocalAgentSandboxes(object(), choose=lambda: isolation).sandbox("a1", place, worktree.path, lease)
    try:
        policy = sandbox._policy(
            dict(os.environ), sandbox.paths.home, Scratch(str(tmp_path / "tmp"), str(tmp_path / "shm"))
        )
        assert str(tools) in policy.read_only and str(tools) not in policy.writable
    finally:
        asyncio.run(sandbox.stop())


def test_an_agent_whose_sandbox_falls_back_to_unconfined_has_its_spend_read_from_the_app_s_claude_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Below /tmp, bubblewrap before 0.12 cannot bind the branch's trees: the sandbox runs unconfined, and so does its
    # Claude CLI, which keeps its transcripts where the app's does.
    claude = Path(tempfile.mkdtemp(prefix="hl-claude-", dir="/var/tmp"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude))
    isolation = BwrapIsolation(BwrapProbe("/usr/bin/bwrap", (0, 9, 0), ()))
    with tempfile.TemporaryDirectory(dir="/tmp") as below_tmp:
        area = Path(below_tmp)
        worktree = SimpleNamespace(path=area / "worktree", linked=(), admin=None)
        worktree.path.mkdir()
        place = BranchPlace(worktree, object(), area / "branch" / "session")
        sandboxes = LocalAgentSandboxes(object(), choose=lambda: isolation)
        lease = BranchLease("lease-1", "a1", (6,), area / "lease-1", {}, 1)

        sandbox = sandboxes.sandbox("a1", place, worktree.path, lease)
        try:
            assert not isinstance(sandbox.isolation, BwrapIsolation), "the sandbox fell back to unconfined"
            assert sandboxes.claude_config(place) == claude
        finally:
            asyncio.run(sandbox.stop())
            claude.rmdir()


def test_the_branches_of_a_node_share_one_handle_which_says_when_the_node_is_gone(tmp_path):
    told: list[str] = []
    sandboxes = NodeAgentSandboxes(_Home(tmp_path), {"node-b": ("enter",)}, on_gone=lambda node, why: told.append(node))

    handle = sandboxes.handle("node-b")
    handle.on_gone("node-b", "no call reached it")

    assert handle is sandboxes.handle("node-b") and told == ["node-b"]
    with pytest.raises(SandboxGone, match="given no line that enters node-z"):
        sandboxes.handle("node-z")


def test_a_node_s_handle_gives_its_line_s_client_the_variables_named_for_that_node_and_no_other(tmp_path):
    lines = {"node-b": ("ssh", "node-b", "enter"), "node-c": ("ssh", "node-c", "enter")}
    sandboxes = NodeAgentSandboxes(_Home(tmp_path), lines, client_env={"node-b": ("AWS_PROFILE",)})

    assert sandboxes.handle("node-b").client_env == ("AWS_PROFILE",)
    assert sandboxes.handle("node-c").client_env == ()
