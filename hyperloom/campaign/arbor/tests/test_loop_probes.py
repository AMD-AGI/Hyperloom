# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The loop's probes of the served port, the bench command's env values, and a pack's code graphs.

- The port is asked from here, as it always was; and inside the container when nothing listens here at all.
- A bench env value keeps its double quotes unless they cannot hold it.
- A pack's ``graphs:`` are updated with ``graphify update`` where the tool is installed, and what an update writes
  is never part of a change.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor.execute import workspace
from arbor.execute.workspace import HOST
from arbor.pack.loader import load_pack
from arbor.policy import claude_loop

REPO = Path(__file__).resolve().parents[2]
URL = "http://localhost:8006/health"


def _answers(monkeypatch, codes: list[int]) -> list[list[str]]:
    """``subprocess.run`` answering with ``codes`` in turn; the commands it was given."""
    calls: list[list[str]] = []

    def run(argv, **kw):
        assert kw.get("timeout"), "every probe is bounded"
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, codes.pop(0), stdout="200", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_a_port_that_answers_here_is_asked_here_alone(monkeypatch):
    calls = _answers(monkeypatch, [0])
    assert claude_loop._curl({"docker_container": "c"}, ["-sf", URL], 5).returncode == 0
    assert calls == [["curl", "-sf", URL]]


def test_a_port_nothing_listens_on_here_is_asked_inside_the_container(monkeypatch):
    """A server on a network of the container's own, or on another node behind a remote docker daemon."""
    calls = _answers(monkeypatch, [claude_loop.CURL_NO_CONNECT, 0])
    assert claude_loop._wait_healthy({"docker_container": "c", "port": 8006, "framework": "vllm"}, timeout=5) is True
    assert calls == [["curl", "-sf", URL], ["docker", "exec", "c", "curl", "-sf", URL]]


@pytest.mark.parametrize(
    "container, code",
    [
        ("c", 22),  # the server answered with an error: an answer
        ("c", 28),  # the server took the connection and did not answer in time: the wait is not doubled
        (HOST, 7),  # no container to ask inside
        ("", 7),
    ],
)
def test_any_other_answer_here_is_final(monkeypatch, container, code):
    calls = _answers(monkeypatch, [code])
    assert claude_loop._curl({"docker_container": container}, ["-sf", URL], 5).returncode == code
    assert len(calls) == 1


def test_the_server_prompt_says_how_to_reach_a_server_that_answers_only_inside_its_container():
    assert claude_loop._or_inside("c", 8006) == f" || docker exec c curl -sf {URL} >/dev/null"
    assert claude_loop._or_inside(HOST, 8006) == "" and claude_loop._or_inside("", 8006) == ""
    assert "put `docker exec c` in front of each `curl`" in claude_loop._server_ready_steps({}, 8006, "c")
    assert "docker exec" not in claude_loop._server_ready_steps({}, 8006, HOST)
    assert claude_loop._server_ready_steps({}, 8006) == claude_loop._server_ready_steps({}, 8006, HOST)


@pytest.mark.parametrize(
    "value, word",
    [
        ("8006", '"8006"'),
        ("a b", '"a b"'),
        (5, '"5"'),
        ("", '""'),
        ('{"name": "hicache"}', shlex.quote('{"name": "hicache"}')),
        ("$HOME", "'$HOME'"),
        ("a`b", "'a`b'"),
        ("a\\b", shlex.quote("a\\b")),
    ],
)
def test_a_bench_env_value_keeps_its_double_quotes_unless_they_cannot_hold_it(value, word):
    assert claude_loop._dq(value) == word
    assert shlex.split(f"K={word}") == [f"K={value}"], "the shell reads the value back as it is"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "graphify-out").mkdir(parents=True)
    (repo / "a.py").write_text("x = 1\n")
    for args in (
        ("init", "-q"),
        ("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "start"),
    ):
        _git(repo, *args)
    return repo


def _tool(tmp_path: Path, monkeypatch, code: int = 0) -> Path:
    """A ``graphify`` on PATH that records where it ran and with what; the record."""
    log = tmp_path / "graphify.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "graphify").write_text(f'#!/bin/sh\necho "$PWD $*" >> {shlex.quote(str(log))}\nexit {code}\n')
    (bin_dir / "graphify").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    return log


def test_a_pack_s_graphs_are_updated_in_their_repositories(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    log = _tool(tmp_path, monkeypatch)
    graphs = {"repo": str(repo / "graphify-out" / "graph.json"), "none": ""}
    assert workspace.update_graphs(HOST, graphs) == ["repo"]
    assert log.read_text().split() == [str(repo), "update", ".", "--force"]


def test_the_updates_of_a_call_share_one_time(tmp_path, monkeypatch):
    """Two graphs do not get the bound twice: the second finds the time spent and is passed over."""
    repo = _repo(tmp_path)
    log = _tool(tmp_path, monkeypatch)
    graphs = {"a": str(repo / "graphify-out" / "graph.json"), "b": str(repo / "graphify-out" / "graph.json")}
    assert workspace.graphs_bound(graphs) == workspace.GRAPH_UPDATE_S + 3 * workspace.GRAPH_CALL_S
    monkeypatch.setattr(workspace, "GRAPH_UPDATE_S", 0)
    assert workspace.update_graphs(HOST, graphs) == [] and not log.exists()


def test_a_failed_update_and_a_missing_tool_cost_nothing(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    graphs = {"repo": str(repo / "graphify-out" / "graph.json")}
    _tool(tmp_path, monkeypatch, code=3)
    assert workspace.update_graphs(HOST, graphs) == [], "an update that fails is passed over"
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert workspace.update_graphs(HOST, graphs) == [], "no graphify here: nothing is run"
    assert workspace.update_graphs(HOST, {}) == [] and workspace.update_graphs(HOST, None) == []


def test_the_loop_updates_graphs_only_for_a_pack_that_has_them(monkeypatch):
    seen: list = []
    monkeypatch.setattr(workspace, "update_graphs", lambda container, graphs: seen.append((container, graphs)))
    claude_loop._update_graphs(SimpleNamespace(pack=SimpleNamespace(graphs=None)), HOST, "before")
    claude_loop._update_graphs(SimpleNamespace(pack=SimpleNamespace()), HOST, "before")
    assert seen == [], "a pack without graphs runs nothing"
    claude_loop._update_graphs(SimpleNamespace(pack=SimpleNamespace(graphs={"a": "/g"})), HOST, "before")
    assert seen == [(HOST, {"a": "/g"})]
    marks: list = []
    monkeypatch.setattr(claude_loop.component, "phase", lambda name, cap=None, **_kw: marks.append((name, cap)))
    claude_loop._update_graphs(SimpleNamespace(pack=SimpleNamespace(graphs={"a": "/g"})), HOST, "before")
    assert marks == [("agent", workspace.graphs_bound({"a": "/g"}) + claude_loop.GRAPHS_MARGIN_S)], (
        "the heartbeat's phase is the agent's, with the updates' bound: no name of its own"
    )

    def broken(container, graphs):
        raise RuntimeError("the tool broke")

    monkeypatch.setattr(workspace, "update_graphs", broken)
    claude_loop._update_graphs(SimpleNamespace(pack=SimpleNamespace(graphs={"a": "/g"})), HOST, "before")


def test_what_an_update_writes_is_never_part_of_a_change(tmp_path):
    repo = _repo(tmp_path)
    workspace.ensure_git_excludes(HOST, str(repo))
    (repo / "graphify-out" / "graph.json").write_text("{}")
    assert workspace.has_changes(HOST, str(repo)) is True, "a.py is new"
    _git(repo, "add", "-A")
    assert _git(repo, "status", "--porcelain").split() == ["A", "a.py"], "the graph's directory is not staged"


def test_the_graphify_pack_names_its_graphs_and_loads_the_skill():
    pack = load_pack(REPO / "packs" / "agentx-graphify")
    assert set(pack.graphs) == {"sglang", "aiter"} and all(p.endswith("graph.json") for p in pack.graphs.values())
    assert load_pack(REPO / "packs" / "agentx").graphs is None
