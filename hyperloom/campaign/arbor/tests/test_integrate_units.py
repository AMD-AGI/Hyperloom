# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The integrate component's pieces that whole iterations reach only stubbed: a reverted change sent back to the
revisit queue (arbor/execute/kept.py ``note_reverted``, ``_note_live``, ``restore``'s refusals), the code graphs
updated around a turn (arbor/execute/workspace.py ``update_graphs``), the commit a workspace is measured from
(``base_commit``) and its re-seeded config, the editable trees' record (arbor/execute/trees.py ``rebased``,
``_container_id``, ``node_id``) and the image reader (arbor/execute/packages.py ``image_sums``). Real git on
``@host`` repositories; docker and graphify are stand-ins."""

from __future__ import annotations

import json
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor.execute import kept, packages, trees, workspace
from arbor.execute.workspace import HOST
from arbor.tests.test_kept import _git, _identity  # noqa: F401 - _identity: the fixture


def _world(tmp_path):
    """A workspace with a base commit and two iterations' commits; its session."""
    ws = tmp_path / "ws"
    ws.mkdir()
    _git(ws, "init", "-q")
    (ws / "serve.py").write_text("base\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "base")
    shas = {}
    for n, text in ((1, "fused\n"), (2, "fused, tiled\n")):
        (ws / "serve.py").write_text(text)
        _git(ws, "commit", "-qam", f"iter-{n}: change {n}")
        shas[n] = _git(ws, "rev-parse", "HEAD")
    session = tmp_path / "session"
    session.mkdir()
    return {"docker_container": HOST, "workspace_root": str(ws)}, ws, session, shas


# ── a reverted change back in the revisit queue ──────────────────────────────────────────────────────────────────


def test_a_reverted_change_is_noted_by_its_commit_with_its_patch(tmp_path):
    config, ws, session, shas = _world(tmp_path)
    (ws / "other.py").write_text("x\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "iter-12: a later iteration whose number starts with 1")
    entry = kept.note_reverted(
        HOST,
        config,
        session,
        {"iteration": 1, "change": "fused norm", "claim_class": "A"},
        "the node failed its control",
    )
    assert entry == {
        "iteration": 1,
        "change": "fused norm",
        "intent": "A",
        "reason": "the node failed its control",
        "workspace": shas[1],
        "trees": {},
        "revisit": None,
        "reverted": True,
        "patches": {str(ws): "revisit/0001/0.patch"},
    }
    patch = (session / "revisit" / "0001" / "0.patch").read_text()
    assert "-base" in patch and "+fused" in patch and "tiled" not in patch, "iteration 1's own change"
    assert json.loads((session / kept.INVALIDS).read_text()) == [entry]


def test_a_change_noted_already_or_without_a_commit_is_not_noted(tmp_path):
    config, ws, session, shas = _world(tmp_path)
    assert kept.note_reverted(HOST, config, session, {"iteration": 2}, "w")["intent"] == "B"
    assert kept.note_reverted(HOST, config, session, {"iteration": 2}, "again") is None
    assert kept.note_reverted(HOST, config, session, {"iteration": 9}, "no such commit") is None
    assert kept.note_reverted(HOST, config, session, {"iteration": "2"}, "not a number") is None
    assert len(json.loads((session / kept.INVALIDS).read_text())) == 1


def test_a_change_in_an_editable_tree_alone_is_noted_by_that_tree_s_commit(tmp_path, capsys):
    config, ws, session, shas = _world(tmp_path)
    (session / "iter_5").mkdir()
    gone = str(tmp_path / "not-a-repo")
    (session / "iter_5" / trees.ITER_FILE).write_text(json.dumps({gone: "a" * 40}))
    entry = kept.note_reverted(
        HOST, {"docker_container": HOST, "workspace_root": ""}, session, {"iteration": 5, "change": "tile"}, "w"
    )
    assert (entry["workspace"], entry["trees"], entry["patches"]) == (None, {gone: "a" * 40}, {})
    assert "iteration 5's change in " + gone + " is noted by its commit only" in capsys.readouterr().out


def test_an_unmeasured_iteration_the_walk_finds_live_is_noted_once(tmp_path):
    config, ws, session, shas = _world(tmp_path)
    (session / "session.json").write_text(
        json.dumps(
            {
                "lessons": [
                    {"iteration": 1, "decision": "KEEP"},
                    {
                        "iteration": 2,
                        "decision": "INVALID",
                        "change": "tiles",
                        "claim_class": "A",
                        "reason": "no bench",
                    },
                ]
            }
        )
    )
    live = {str(ws): [(1, shas[1], "iter-1: change 1"), (2, shas[2], "iter-2: change 2")]}
    assert kept._note_live(config, session, live) == [2]
    (entry,) = json.loads((session / kept.INVALIDS).read_text())
    assert (
        entry["iteration"],
        entry["change"],
        entry["intent"],
        entry["reason"],
        entry["workspace"],
        entry["trees"],
    ) == (2, "tiles", "A", "no bench", shas[2], {})
    assert kept._note_live(config, session, live) == [], "noted already"


def test_a_restore_with_no_kept_point_or_a_gone_commit_moves_nothing(tmp_path, capsys):
    config, ws, session, shas = _world(tmp_path)
    head = _git(ws, "rev-parse", "HEAD")
    assert kept.restore(HOST, config, session, 3, "REVERT") == []
    (session / kept.FILE).write_text(json.dumps({"workspace": "b" * 40, "iteration": 1, "container": HOST}))
    assert kept.restore(HOST, config, session, 3, "REVERT") == []
    assert f"kept tree: {'b' * 12} is not a commit of {ws}; left as it is" in capsys.readouterr().out
    assert _git(ws, "rev-parse", "HEAD") == head


# ── the code graphs ──────────────────────────────────────────────────────────────────────────────────────────────


def _graphify(monkeypatch, answers: dict):
    """run_in by the command: answers[first word, or "rev-parse"] is an exit code, a (code, output) pair or an error."""
    asked = []

    def run_in(container, argv, workdir=None, **kw):
        asked.append((argv, workdir, kw.get("timeout")))
        key = "rev-parse" if argv[:2] == ["git", "rev-parse"] else argv[0]
        a = answers[key](workdir) if callable(answers[key]) else answers[key]
        if isinstance(a, BaseException):
            raise a
        code, out = a if isinstance(a, tuple) else (a, "")
        return SimpleNamespace(returncode=code, stdout=out, stderr="boom" if code else "")

    monkeypatch.setattr(workspace, "run_in", run_in)
    return asked


def test_no_graph_and_no_graphify_update_nothing(monkeypatch, capsys):
    asked = _graphify(monkeypatch, {"which": 1})
    assert workspace.update_graphs(HOST, {}) == [] and workspace.update_graphs(HOST, {"g": ""}) == [] and asked == []
    assert workspace.update_graphs(HOST, {"g": "/r/x/graph.json"}) == []
    assert "graphify is not installed where the workspace is" in capsys.readouterr().err
    _graphify(monkeypatch, {"which": OSError("no docker")})
    assert workspace.update_graphs(HOST, {"g": "/r/x/graph.json"}) == []


def test_each_graph_is_updated_in_its_repository_and_a_failure_is_passed_over(monkeypatch, capsys):
    tops = {"/r/one/graphify-out": (0, "/r/one\n"), "/r/two/out": (128, "")}
    asked = _graphify(
        monkeypatch, {"which": 0, "rev-parse": lambda wd: tops[wd], "graphify": lambda wd: 0 if wd == "/r/one" else 2}
    )
    got = workspace.update_graphs(HOST, {"one": "/r/one/graphify-out/graph.json", "two": "/r/two/out/graph.json"})
    assert got == ["one"]
    updates = [(argv, wd) for argv, wd, _t in asked if argv[0] == "graphify"]
    assert updates == [
        (["graphify", "update", ".", "--force"], "/r/one"),
        (["graphify", "update", ".", "--force"], "/r/two/out"),
    ], "the toplevel, else the graph's dir"
    assert all(t <= workspace.GRAPH_UPDATE_S for argv, _wd, t in asked if argv[0] == "graphify")
    err = capsys.readouterr().err
    assert "graphify update one: OK" in err and "graphify update two: exit 2 boom" in err


@pytest.mark.parametrize(
    "error,says",
    [
        (subprocess.TimeoutExpired("graphify", 1), "not done in its time (600 s)"),
        (OSError("no such file"), "no such file"),
    ],
)
def test_an_update_that_times_out_or_cannot_run_is_passed_over(monkeypatch, capsys, error, says):
    _graphify(monkeypatch, {"which": 0, "rev-parse": (0, "/r\n"), "graphify": error})
    assert workspace.update_graphs(HOST, {"g": "/r/graph.json"}) == []
    assert f"graphify update g: {says}" in capsys.readouterr().err


def test_an_update_starts_only_while_the_updates_time_is_left(monkeypatch, capsys):
    now = [1000.0]
    monkeypatch.setattr(workspace.time, "time", lambda: now[0])

    def slow(wd):
        now[0] += workspace.GRAPH_UPDATE_S  # the first update takes all the time there is
        return 0

    _graphify(monkeypatch, {"which": 0, "rev-parse": (0, "/r\n"), "graphify": slow})
    assert workspace.update_graphs(HOST, {"a": "/r/a.json", "b": "/r/b.json"}) == ["a"]
    assert "graphify update b: not started, the updates' time (600 s) is spent" in capsys.readouterr().err
    assert workspace.graphs_bound({"a": 1, "b": 2}) == workspace.GRAPH_UPDATE_S + 3 * workspace.GRAPH_CALL_S


# ── the workspace's base and its config ──────────────────────────────────────────────────────────────────────────


def test_the_base_is_the_first_commit_unless_a_host_names_its_root(tmp_path):
    config, ws, session, shas = _world(tmp_path)
    first = _git(ws, "rev-list", "--max-parents=0", "HEAD")
    assert workspace.base_commit(HOST, str(ws)) == first
    assert workspace.base_commit(HOST, str(ws), {"mode": "component", "component": {}}) == first
    named = {"mode": "component", "component": {"root": shas[1][:10]}}
    assert workspace.base_commit(HOST, str(ws), named) == shas[1]
    assert workspace.base_commit(HOST, str(ws), {"mode": "standalone", "component": {"root": shas[1]}}) == first
    with pytest.raises(RuntimeError, match=f"component.root {'c' * 40} is not a commit of {ws}"):
        workspace.base_commit(HOST, str(ws), {"mode": "component", "component": {"root": "c" * 40}})


def test_a_missing_or_empty_config_is_seeded_again_and_a_filled_one_is_left(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    assert workspace.ensure_workspace_config(HOST, str(ws), {"TP": "8"}, "--fast") is True
    assert json.loads((ws / "arbor" / "config.json").read_text()) == {
        "server_env": {"TP": "8"},
        "server_flags": "--fast",
    }
    assert workspace.ensure_workspace_config(HOST, str(ws), {"TP": "4"}, "") is False
    (ws / "arbor" / "config.json").write_text("{}")
    assert workspace.ensure_workspace_config(HOST, str(ws), {"TP": "4"}, "") is True
    (ws / "arbor" / "config.json").write_text(json.dumps({"server_flags": "--x"}))
    assert workspace.ensure_workspace_config(HOST, str(ws), {"TP": "2"}, "") is False


# ── the editable trees' record and the node ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "record,said",
    [
        (None, None),
        ("not json", None),
        ({"container": "c2"}, None),  # an older record
        ({"container": "c1", trees.STARTED_IN: "c1"}, False),
        ({"container": "c2", trees.STARTED_IN: "c1"}, True),
        (["c1"], None),
    ],
)
def test_the_trees_baselines_are_rebased_when_another_container_took_them(tmp_path, record, said):
    if record is not None:
        (tmp_path / trees.FILE).write_text(record if isinstance(record, str) else json.dumps(record))
    assert trees.rebased(tmp_path) is said


def test_a_container_is_known_by_its_id_and_the_host_by_its_name(monkeypatch):
    answers = iter([SimpleNamespace(stdout="sha256:abc\n"), SimpleNamespace(stdout=""), OSError("no docker")])

    def run(cmd, **kw):
        a = next(answers)
        if isinstance(a, BaseException):
            raise a
        assert cmd[:3] == ["docker", "inspect", "--format"]
        return a

    monkeypatch.setattr(subprocess, "run", run)
    assert trees._container_id(HOST) == HOST
    assert trees._container_id("box") == "sha256:abc"
    assert trees._container_id("box") == "box", "no id: its name"
    assert trees.node_id("box") == f"{socket.gethostname()}/box"


# ── the image reader ─────────────────────────────────────────────────────────────────────────────────────────────


def test_the_image_s_files_are_read_from_a_throwaway_container_of_it(monkeypatch):
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        if cmd[:2] == ["docker", "inspect"]:
            return SimpleNamespace(stdout="sha256:img\n", returncode=0)
        if "/bad" in cmd[-1]:
            return SimpleNamespace(stdout="", stderr="no such directory", returncode=1)
        return SimpleNamespace(stdout="d1  ./a.py\nd2  ./pkg/b.py\nnot a sum line\n", stderr="", returncode=0)

    monkeypatch.setattr(packages.subprocess, "run", run)
    read = packages.image_sums("box")
    assert read.image == "sha256:img"
    assert read("/opt/pkg dir") == {"./a.py": "d1", "./pkg/b.py": "d2"}
    assert seen[1][:6] == ["docker", "run", "--rm", "--entrypoint", "bash", "sha256:img"]
    assert seen[1][-1].startswith("cd '/opt/pkg dir' && ")
    with pytest.raises(RuntimeError, match="could not list the image's /bad: no such directory"):
        read("/bad")


def test_the_session_s_trees_record_is_read_where_the_iteration_left_it(tmp_path):
    assert trees.committed(tmp_path / "iter_1") == {}
    (tmp_path / "iter_1").mkdir()
    (tmp_path / "iter_1" / trees.ITER_FILE).write_text(json.dumps({"/t": "d" * 40}))
    assert trees.committed(Path(tmp_path / "iter_1")) == {"/t": "d" * 40}
