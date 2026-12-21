# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The kept tree: a REVERT or a NOT MEASURED iteration goes back to the tree the campaign last kept."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess

import pytest

from arbor.execute import kept, trees, workspace
from arbor.execute.workspace import HOST, recover_orphaned_commit
from arbor.policy import claude_loop

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]


@pytest.fixture(autouse=True)
def _identity(monkeypatch):
    for k, v in (("GIT_AUTHOR_NAME", "t"), ("GIT_AUTHOR_EMAIL", "t@t"),
                 ("GIT_COMMITTER_NAME", "t"), ("GIT_COMMITTER_EMAIL", "t@t")):
        monkeypatch.setenv(k, v)


def _git(tree, *args):
    return subprocess.run([*GIT, "-C", str(tree), *args], check=True, capture_output=True, text=True).stdout.strip()


def _session_and_config(tmp_path, ws, aiter=False):
    """A session for the workspace ``ws`` and the config that names both: (config, session). With ``aiter`` an
    editable AITER tree stands beside the workspace, and the trees are ensured."""
    session = tmp_path / "sessions" / "s"
    session.mkdir(parents=True)
    config = {"docker_container": HOST, "workspace_root": str(ws), "session_root": str(session)}
    if aiter:
        tree = tmp_path / "aiter"
        (tree / "configs").mkdir(parents=True)
        (tree / "configs" / "moe.csv").write_text("cu_num,token\n")
        config["editable_packages"] = [{"name": "vllm", "path": str(ws)}, {"name": "aiter", "path": str(tree)}]
        trees.ensure(HOST, config, session)
    return config, session


def _world(tmp_path, aiter=False):
    ws = tmp_path / "vllm"
    ws.mkdir()
    _git(ws, "init", "-q")
    (ws / "serve.py").write_text("base\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "base")
    config, session = _session_and_config(tmp_path, ws, aiter)
    return config, ws, session


def _iteration(ws, n, change, files):
    for name, text in files.items():
        if text is None:
            (ws / name).unlink()
        else:
            (ws / name).write_text(text)
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "--allow-empty", "-m", f"iter-{n}: {change}")
    return _git(ws, "rev-parse", "HEAD")


def _files(ws):
    return {p.name: p.read_text() for p in sorted(ws.iterdir()) if p.is_file()}


def test_an_invalid_change_leaves_the_tree_and_is_noted_for_a_revisit(tmp_path):
    """An INVALID iteration's change stayed in, unmeasured, under every later change."""
    config, ws, session = _world(tmp_path)
    assert kept.ensure(HOST, config, session)["verdict"] == "start"
    _iteration(ws, 1, "fused norm", {"norm.py": "fused\n"})
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})
    assert kept.load(session)["iteration"] == 1
    sha = _iteration(ws, 2, "fp8 o-proj", {"oproj.py": "fp8\n"})
    line = kept.after_pass(HOST, config, session, 2, {"decision": "INVALID", "change": "fp8 o-proj",
                                                      "claim_class": "B", "reason": "bench never ran"})
    assert "noted for a revisit" in line and "restored the kept tree" in line
    assert _files(ws) == {"norm.py": "fused\n", "serve.py": "base\n"}
    assert _git(ws, "log", "-1", "--format=%s") == "Restore the kept tree of iter-1 after iteration 2 (not measured)"
    [entry] = json.loads((session / kept.INVALIDS).read_text())
    assert entry == {"iteration": 2, "change": "fp8 o-proj", "intent": "B", "reason": "bench never ran",
                     "workspace": sha, "trees": {}, "revisit": None,
                     "patches": {str(ws): "revisit/0002/0.patch"}}
    assert "+fp8" in (session / "revisit/0002/0.patch").read_text(), "the change itself, kept in the session"
    # The orphan walk stops at the restore: it is not an iteration's commit.
    assert recover_orphaned_commit(HOST, str(ws), 2) is False
    # A REVERT later reverts its own commit and finds the tree already kept.
    _iteration(ws, 3, "bigger tile", {"tile.py": "256\n"})
    claude_loop._safe_revert(HOST, str(ws), config)
    assert kept.after_pass(HOST, config, session, 3, {"decision": "REVERT"}) == ""
    assert _files(ws) == {"norm.py": "fused\n", "serve.py": "base\n"}


def test_a_revert_takes_out_what_its_own_revert_left(tmp_path):
    """An empty re-measure marker's REVERT left an earlier change in; a control that removed one put it back when it
    was reverted."""
    config, ws, session = _world(tmp_path)
    kept.ensure(HOST, config, session)
    _iteration(ws, 1, "fp8 o-proj", {"oproj.py": "fp8\n"})        # booked INVALID before this fix: left in
    _iteration(ws, 2, "re-measure", {})                             # an empty marker, REVERTed
    claude_loop._safe_revert(HOST, str(ws), config)
    assert "oproj.py" in _files(ws)                                 # git alone keeps the leftover
    kept.after_pass(HOST, config, session, 2, {"decision": "REVERT"})
    assert _files(ws) == {"serve.py": "base\n"}
    _iteration(ws, 3, "fp8 o-proj again", {"oproj.py": "fp8\n"})
    _iteration(ws, 4, "control without it", {"oproj.py": None})
    claude_loop._safe_revert(HOST, str(ws), config)
    assert "oproj.py" in _files(ws)                                 # the control's revert put it back
    kept.after_pass(HOST, config, session, 4, {"decision": "REVERT"})
    assert _files(ws) == {"serve.py": "base\n"}


def test_a_keep_a_probe_and_a_retraction_move_the_kept_point(tmp_path):
    config, ws, session = _world(tmp_path)
    kept.ensure(HOST, config, session)
    _iteration(ws, 1, "probe", {"probe.py": "p\n"})
    kept.after_pass(HOST, config, session, 1, {"decision": "PROBE"})
    assert kept.load(session)["workspace"] == _git(ws, "rev-parse", "HEAD")
    _iteration(ws, 2, "a", {"a.py": "a\n"})
    kept.after_pass(HOST, config, session, 2, {"decision": "KEEP"})
    _git(ws, "revert", "--no-edit", "HEAD")                         # a retraction takes iteration 2 back
    kept.after_pass(HOST, config, session, 3, {"decision": "REVERT", "retracted": [{"iteration": 2}]})
    doc = kept.load(session)
    assert doc["workspace"] == _git(ws, "rev-parse", "HEAD") and doc["verdict"] == "revert"
    assert "a.py" not in _files(ws)


def test_a_commit_between_passes_is_kept_from_the_next_pass(tmp_path):
    """The master's integration commits its workers' KEEPs outside any iteration; a later REVERT keeps them."""
    config, ws, session = _world(tmp_path)
    kept.ensure(HOST, config, session)
    assert kept.refresh(HOST, config, session, 1) is None              # nothing moved
    (ws / "m_attn.py").write_text("worker's\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "arbor integrate: m-attn")
    doc = kept.refresh(HOST, config, session, 3)
    assert doc["label"] == "iteration 3's start" and doc["workspace"] == _git(ws, "rev-parse", "HEAD")
    _iteration(ws, 3, "x", {"x.py": "x\n"})
    kept.after_pass(HOST, config, session, 3, {"decision": "INVALID"})
    assert _files(ws) == {"m_attn.py": "worker's\n", "serve.py": "base\n"}
    assert _git(ws, "log", "-1", "--format=%s") == \
        "Restore the kept tree of iteration 3's start after iteration 3 (not measured)"
    shutil.rmtree(session)
    session.mkdir()
    assert kept.refresh(HOST, config, session, 4) is None              # an older session: no record, none made


def test_a_change_in_an_editable_tree_goes_too(tmp_path):
    """An INVALID's AITER table: committed with the iteration (noted), or left uncommitted (cleaned)."""
    config, ws, session = _world(tmp_path, aiter=True)
    aiter = tmp_path / "aiter"
    kept.ensure(HOST, config, session)
    assert list(kept.load(session)["trees"]) == [str(aiter)]
    (aiter / "configs" / "tuned.csv").write_text("256,1\n")
    iter_dir = session / "iter_1"
    iter_dir.mkdir()
    _iteration(ws, 1, "tuned table", {})
    done = trees.commit(HOST, [str(aiter)], "iter-1: tuned table", iter_dir)
    kept.after_pass(HOST, config, session, 1, {"decision": "INVALID", "change": "tuned table"})
    assert not (aiter / "configs" / "tuned.csv").exists()
    assert json.loads((session / kept.INVALIDS).read_text())[0]["trees"] == done
    (aiter / "configs" / "left.csv").write_text("1\n")              # a turn that never reached its commit
    assert kept.after_pass(HOST, config, session, 2, {"decision": "INVALID"}) == ""
    assert not (aiter / "configs" / "left.csv").exists()
    assert len(json.loads((session / kept.INVALIDS).read_text())) == 1   # nothing committed: nothing to revisit


def test_a_start_commits_what_a_launcher_restored_and_a_resume_keeps_its_point(tmp_path):
    config, ws, session = _world(tmp_path)
    (ws / "landed.py").write_text("restored\n")                     # a launcher's restore, uncommitted
    doc = kept.ensure(HOST, config, session)
    assert _git(ws, "log", "-1", "--format=%s") == kept.START and doc["workspace"] == _git(ws, "rev-parse", "HEAD")
    _iteration(ws, 1, "x", {"x.py": "x\n"})
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})
    assert kept.ensure(HOST, config, session)["iteration"] == 1     # the same container: the record stands
    _iteration(ws, 2, "y", {"y.py": "y\n"})
    kept.after_pass(HOST, config, session, 2, {"decision": "INVALID"})
    assert _files(ws) == {"landed.py": "restored\n", "serve.py": "base\n", "x.py": "x\n"}


def test_under_a_host_a_dirty_start_records_nothing(tmp_path):
    config, ws, session = _world(tmp_path)
    config.update(mode="component", component={"root": _git(ws, "rev-parse", "HEAD")})
    (ws / "host.py").write_text("the host's\n")
    assert kept.ensure(HOST, config, session) is None and kept.load(session) is None
    assert kept.after_pass(HOST, config, session, 1, {"decision": "REVERT"}) == ""
    assert (ws / "host.py").exists()


def _moved_to_a_new_container(tmp_path, config, session):
    """The session as another container left it: its kept record names that container, and its ``landed.patch`` is
    the kept tree's. Returns a fresh workspace made from the same base, as a new container's is."""
    workspace.save_landed_patch(HOST, config["workspace_root"], session / "landed.patch", config)
    doc = json.loads((session / kept.FILE).read_text())
    doc["container"] = "the container before"
    (session / kept.FILE).write_text(json.dumps(doc))
    fresh = tmp_path / "fresh" / "vllm"
    fresh.mkdir(parents=True)
    _git(fresh, "init", "-q")
    (fresh / "serve.py").write_text("base\n")
    _git(fresh, "add", "-A")
    _git(fresh, "commit", "-qm", "base")
    return {**config, "workspace_root": str(fresh)}, fresh


def _kept_session(tmp_path):
    config, ws, session = _world(tmp_path)
    kept.ensure(HOST, config, session)
    _iteration(ws, 1, "fused norm", {"norm.py": "fused\n"})
    kept.after_pass(HOST, config, session, 1, {"decision": "KEEP"})
    return config, ws, session


def test_a_start_in_another_container_on_a_tree_nobody_restored_is_refused_and_records_nothing(tmp_path):
    """It was taken as the kept tree: the session's best then stood above what was served."""
    config, ws, session = _kept_session(tmp_path)
    before = (session / kept.FILE).read_text()
    assert kept.foreign(HOST, config, session) is None, "in the container the record names, the harness's own rules"
    new, fresh = _moved_to_a_new_container(tmp_path, config, session)
    before = (session / kept.FILE).read_text()
    why = kept.foreign(HOST, new, session)
    assert "does not hold the tree this session kept" in why and "landed.patch" in why and "arbor restore" in why
    with pytest.raises(kept.Foreign):
        kept.ensure(HOST, new, session)
    assert (session / kept.FILE).read_text() == before, "the record still names the tree that was kept"


def test_a_start_in_another_container_on_the_restored_tree_goes_on_committed_or_not(tmp_path):
    config, ws, session = _kept_session(tmp_path)
    new, fresh = _moved_to_a_new_container(tmp_path, config, session)
    subprocess.run([*GIT, "-C", str(fresh), "apply", str(session / "landed.patch")], check=True)   # a launcher's
    assert workspace.has_changes(HOST, str(fresh)), "restored, and not committed yet"
    doc = kept.ensure(HOST, new, session)
    assert doc["verdict"] == "start" and doc["container"] == HOST
    assert _git(fresh, "log", "-1", "--format=%s") == kept.START and _files(fresh)["norm.py"] == "fused\n"
    assert kept.foreign(HOST, new, session) is None


def test_the_latest_checkpoint_s_tree_is_the_kept_tree_too(tmp_path):
    """What ``arbor restore`` lays down: a PROBE after the last KEEP is in the checkpoint and not in landed.patch."""
    config, ws, session = _kept_session(tmp_path)
    new, fresh = _moved_to_a_new_container(tmp_path, config, session)
    (fresh / "norm.py").write_text("fused\n")
    (fresh / "probe.py").write_text("p\n")
    _git(fresh, "add", "-A")
    _git(fresh, "commit", "-qm", "arbor restore: checkpoint 0002")
    assert "landed.patch" in kept.foreign(HOST, new, session), "not the last KEEP's tree"
    workspace.save_landed_patch(HOST, str(fresh), tmp_path / "tree.patch", new)
    sha = hashlib.sha256((tmp_path / "tree.patch").read_bytes()).hexdigest()
    (session / "checkpoints").mkdir()
    (session / "checkpoints" / "0002.json").write_text(json.dumps({"tree": {"files": {"tree.patch": sha}}}))
    (session / "checkpoints" / "LATEST").write_text("0002\n")
    assert kept.foreign(HOST, new, session) is None and kept.ensure(HOST, new, session)["verdict"] == "start"


def test_a_host_s_tree_and_a_session_with_nothing_to_compare_start_as_before(tmp_path):
    config, ws, session = _kept_session(tmp_path)
    new, fresh = _moved_to_a_new_container(tmp_path, config, session)
    hosted = {**new, "mode": "component", "component": {"host": "h", "seconds": 60}}
    assert kept.foreign(HOST, hosted, session) is None, "under a host the tree is the host's"
    (session / "landed.patch").unlink()
    assert kept.foreign(HOST, new, session) is None and kept.ensure(HOST, new, session)["verdict"] == "start"


def test_arbor_check_says_what_a_start_would_refuse(tmp_path):
    from arbor.cli import check
    from arbor.tests.test_component_mode import _world as _standalone

    cfg, _root, session, _ws = _standalone(tmp_path, mode=None, component=None)
    session.mkdir(parents=True)
    (session / kept.FILE).write_text(json.dumps({"workspace": "0" * 40, "trees": {}, "iteration": 3,
                                                 "verdict": "KEEP", "container": "the container before"}))
    (session / "landed.patch").write_text("diff --git a/norm.py b/norm.py\n")
    assert any("does not hold the tree this session kept" in r for r in check.check(cfg)["refused"])
    (session / "landed.patch").write_bytes(b"")          # the kept tree is the base, which this workspace is
    assert not any("does not hold the tree" in r for r in check.check(cfg)["refused"])
