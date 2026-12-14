# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tool-side git callers must survive a foreign-owned checkout."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hyperloom.agents.framework import isolation

_IDENT = ("-c", "user.email=t@t.local", "-c", "user.name=t")


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True, capture_output=True)
    (path / "kern.py").write_text("committed base\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(path), *_IDENT, "commit", "-q", "-m", "base"],
        check=True,
        capture_output=True,
    )
    return path


@pytest.fixture
def foreign_repo(tmp_path, monkeypatch):
    """A real repo, turned foreign only after setup so init/commit can run."""
    repo = _init_repo(tmp_path / "repo")
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    return repo


# isolation: its own _run_git, located by cwd rather than -C
def test_isolation_run_git_locates_the_repo_from_cwd(foreign_repo):
    """``_run_git`` raises on a non-zero exit, so a refusal aborts provisioning."""
    isolation._run_git(["git", "status", "--porcelain"], cwd=foreign_repo, timeout_sec=60)
