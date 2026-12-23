# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One worker's addition merged onto the master's tree (arbor/launcher/integrate.py ``merge``), on an ``@host`` workspace: a
patch that applies and flags that agree are committed; a patch that does not apply, or flags that clash, are refused
with what clashed, and the master's tree is left exactly as it was, clean. test_integrate.py runs the whole
integration with its A/B; a merge that refused without putting the tree back, or merged a flag clash, still passed it
(a mutation probe)."""

from __future__ import annotations

import json
import subprocess

import pytest

from arbor.launcher import integrate
from arbor.execute import workspace as ws
from arbor.execute.workspace import HOST

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]


@pytest.fixture(autouse=True)
def _identity(monkeypatch):
    for k, v in (
        ("GIT_AUTHOR_NAME", "t"),
        ("GIT_AUTHOR_EMAIL", "t@t"),
        ("GIT_COMMITTER_NAME", "t"),
        ("GIT_COMMITTER_EMAIL", "t@t"),
    ):
        monkeypatch.setenv(k, v)


def _git(repo, *args) -> str:
    return subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _repo(tmp_path):
    repo = tmp_path / "ws"
    (repo / "arbor").mkdir(parents=True)
    (repo / "serve.py").write_text("x = 1\n")
    (repo / "arbor" / "config.json").write_text(json.dumps({"server_flags": "--a 1", "server_env": {}}))
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return repo


def _addition(tmp_path, repo, edit: str, flags: str = "--a 1") -> dict:
    """What a worker kept: its patch against the base, and its config, made on a copy of the base."""
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "serve.py").write_text(edit)
    patch = subprocess.run([*GIT, "-C", str(repo), "diff", "--binary", "HEAD"], check=True, capture_output=True).stdout
    _git(repo, "checkout", "--", ".")
    path = tmp_path / "addition.patch"
    path.write_bytes(patch)
    return {
        "patch": str(path),
        "base": base,
        "base_config": {"server_flags": "--a 1", "server_env": {}},
        "config": {"server_flags": flags, "server_env": {}},
    }


def _state(repo) -> tuple[str, str]:
    return _git(repo, "rev-parse", "HEAD"), _git(repo, "status", "--porcelain")


def test_an_addition_that_applies_is_committed(tmp_path):
    repo = _repo(tmp_path)
    add = _addition(tmp_path, repo, "x = 2\n", flags="--a 1 --b 2")
    sha = integrate.merge(HOST, str(repo), add, "arbor integrate: w1")
    assert isinstance(sha, str) and _git(repo, "rev-parse", "HEAD").startswith(sha[:7])
    assert (repo / "serve.py").read_text() == "x = 2\n"
    assert "--b 2" in ws.read_workspace_config(HOST, str(repo))["server_flags"], "the worker's new flag is merged"


def test_a_patch_that_does_not_apply_leaves_the_master_s_tree_as_it_was(tmp_path):
    repo = _repo(tmp_path)
    add = _addition(tmp_path, repo, "x = 2\n")
    (repo / "serve.py").write_text("x = 3\n")  # the master moved the same line since
    _git(repo, "commit", "-qam", "arbor integrate: another worker's")
    before = _state(repo)
    got = integrate.merge(HOST, str(repo), add, "arbor integrate: w1")
    assert isinstance(got, dict) and got["paths"] == ["serve.py"]
    assert _state(repo) == before, "HEAD as it was, nothing staged, nothing left in the tree"
    assert (repo / "serve.py").read_text() == "x = 3\n"


def test_flags_that_clash_are_refused_and_nothing_is_committed(tmp_path):
    repo = _repo(tmp_path)
    add = _addition(tmp_path, repo, "x = 2\n", flags="--a 2")  # the worker set --a 2
    ws.write_workspace_config(HOST, str(repo), {}, "--a 3")  # the master set --a 3 since
    _git(repo, "commit", "-qam", "arbor integrate: another worker's")
    before = _state(repo)
    got = integrate.merge(HOST, str(repo), add, "arbor integrate: w1")
    assert isinstance(got, dict) and got["keys"] and "clash" in got["detail"]
    assert _state(repo) == before
