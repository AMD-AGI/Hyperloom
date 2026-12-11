# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Callers that reach for git directly must survive a foreign-owned checkout."""

from __future__ import annotations

import subprocess

import pytest

_COMMITTED = "committed base\n"
_DIRTY = "dirty worktree\n"

_PATCH = """--- a/kern.py
+++ b/kern.py
@@ -1 +1 @@
-committed base
+patched
"""


def _init_repo(path):
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.email=t@t.local",
            "-c",
            "user.name=t",
            "commit",
            "-q",
            "-m",
            "base",
        ],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def foreign_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "kern.py").write_text(_COMMITTED, encoding="utf-8")
    _init_repo(repo)
    subprocess.run(["git", "-C", str(repo), "tag", "v0.1.0"], check=True, capture_output=True)
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    return repo


# Verbs git refuses on a foreign-owned checkout, measured rather than assumed.
_BLOCKED_VERBS = ("rev-parse", "status", "tag", "show", "clean", "ls-files", "checkout", "reset")

_GUARDED_MODULES = (
    "orchestrator/actions/executors/_kernel_agent_tool.py",
    "build_runtime/targeted_build.py",
)


@pytest.mark.parametrize("relpath", _GUARDED_MODULES)
def test_no_unguarded_git_call_for_a_blocked_verb(relpath):
    """These modules build argv themselves instead of using rounds/git.py."""
    from pathlib import Path

    import hyperloom

    source = (Path(hyperloom.__file__).parent / relpath).read_text(encoding="utf-8")

    offenders = [
        line.strip()
        for line in source.splitlines()
        if '"git"' in line and "safe_directory_args" not in line and any(f'"{verb}"' in line for verb in _BLOCKED_VERBS)
    ]

    assert not offenders, f"{relpath} calls git unguarded: {offenders}"
