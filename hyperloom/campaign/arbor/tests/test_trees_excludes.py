# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An editable tree's JIT outputs stay out of its commits wherever the tree sits in its repository."""

from __future__ import annotations

import subprocess

import pytest

from arbor import profile_gate
from arbor.execute import kept, trees
from arbor.execute.workspace import HOST


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def test_a_jit_cache_under_a_package_directory_is_not_a_change(tmp_path):
    repo = tmp_path / "aiter"
    pkg = repo / "aiter"
    (pkg / "jit" / "flydsl_cache" / "launch_0b34").mkdir(parents=True)
    (pkg / "jit" / "build" / "op").mkdir(parents=True)
    (pkg / "ops.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    trees._excludes(HOST, str(pkg))
    (pkg / "jit" / "flydsl_cache" / "launch_0b34" / "k.pkl").write_bytes(b"\0")
    (pkg / "jit" / "build" / "op" / "k.o").write_bytes(b"\0")
    assert _git(pkg, "status", "--porcelain", "--untracked-files=all", ".") == ""
    (pkg / "ops.py").write_text("x = 2\n")
    assert "ops.py" in _git(pkg, "status", "--porcelain", ".")


def _cache(pkg, name):
    """What a server start leaves in a checkout of AITER: a compiled kernel with its lock, and a build directory."""
    (pkg / "jit" / "flydsl_cache" / name).mkdir(parents=True)
    (pkg / "jit" / "flydsl_cache" / name / "k.pkl").write_bytes(b"\0")
    (pkg / "jit" / "flydsl_cache" / name / "k.lock").write_bytes(b"")
    (pkg / "jit" / "build" / name).mkdir(parents=True)
    (pkg / "jit" / "build" / name / "module.cpp").write_text("// generated\n")


@pytest.mark.parametrize("under", ["aiter", "python/aiter"])
def test_a_server_run_s_cache_under_a_package_directory_moves_no_head_and_the_profile_still_counts(tmp_path, under):
    """The package one level under its repository's root, as a checkout installed with ``pip install -e`` is
    (/sgl-workspace/aiter/aiter in /sgl-workspace/aiter). The patterns were read from the repository's root, where
    ``jit/flydsl_cache/`` named no directory: the start's baseline commit took the cache the image ships, and the
    first server start after it left new cache files that read as the tree's change. An iteration that changed
    nothing then committed them, beside an empty commit of the workspace, the kept point moved to those commits, and
    a profile captured before them was "of another tree": the set map waited for a profile until the run stopped.

    Held at one level and at two (``python/aiter``, as some checkouts keep their package): a pattern that reaches one
    level only passes the first. And the patterns hide the two cache directories alone: a new file beside the cache,
    or under a directory of a near name, is the tree's change."""
    git = ("-c", "user.name=t", "-c", "user.email=t@t")
    ws, repo = tmp_path / "sglang", tmp_path / "aiter"
    pkg, session = repo / under, tmp_path / "sessions" / "s"
    for d in (ws, pkg, session):
        d.mkdir(parents=True)
    (ws / "serve.py").write_text("x = 1\n")
    (pkg / "ops.py").write_text("x = 1\n")
    for r in (ws, repo):
        _git(r, "init", "-q")
        _git(r, *git, "add", "-A")
        _git(r, *git, "commit", "-qm", "upstream")
    _cache(pkg, "shipped_by_the_image")
    config = {
        "docker_container": HOST,
        "workspace_root": str(ws),
        "session_root": str(session),
        "editable_packages": [{"name": "aiter", "path": str(pkg)}],
    }

    def served():
        """What a profile's stamp and the gate compare: the launch, and the kept point's heads (commit ids)."""
        doc = kept.record(HOST, config, session)
        return {
            "launch": profile_gate.launch_hash(config),
            "scope": {},
            "heads": {"workspace": doc["workspace"], "trees": doc["trees"]},
        }

    # A start: the baseline holds the package's sources and no cache file.
    assert list(trees.ensure(HOST, config, session)) == [str(pkg)]
    tracked = _git(repo, "ls-files").splitlines()
    assert f"{under}/ops.py" in tracked and not [f for f in tracked if "/jit/" in f], tracked
    profile = served()  # a profile captured now, of the tree the start left

    # A server run, and no edit: no tree reads as changed, so the iteration commits nothing and no head moves.
    _cache(pkg, "launch_0b34")
    assert trees.changed(HOST, config) == []
    assert profile_gate.difference(profile, served()) is None, "the profile is still of what is served"

    # Nothing beside the two cache directories is hidden: each of these new files reads as the tree's change.
    near = ("jit/new_pass.py", "jit/builder/gen.py", "jit/build.py", "build/helper.py", "flydsl_cache/notes.txt")
    for name in near:
        (pkg / name).parent.mkdir(parents=True, exist_ok=True)
        (pkg / name).write_text("x = 1\n")
    shown = {line[3:] for line in _git(repo, "status", "--porcelain", "--untracked-files=all").splitlines()}
    assert shown == {f"{under}/{name}" for name in near}
    for name in near:
        (pkg / name).unlink()
    assert trees.changed(HOST, config) == []

    # An edit is still the tree's change, its commit holds the edit alone, and then the profile is of another tree.
    (pkg / "ops.py").write_text("x = 2\n")
    assert trees.changed(HOST, config) == [str(pkg)]
    trees.commit(HOST, [str(pkg)], "iter-2: an edit")
    assert _git(repo, "show", "--name-only", "--format=", "HEAD").split() == [f"{under}/ops.py"]
    assert profile_gate.difference(profile, served()) == ("other", "another tree")
