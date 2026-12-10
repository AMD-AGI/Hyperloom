# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A checkout on real git: a commit of exactly the kept files."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from hyperloom.orchestrator.delivery.checkout import (
    Checkout,
    KeptCommit,
    checkout_of,
    commit_paths,
    realized_diff,
)

_ENV = {
    **{key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}
MESSAGE = "hyperloom KEEP t-1 (+2.50%)"


def _git(cwd: Path, *args: str, check: bool = True) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, env=_ENV, capture_output=True, text=True, check=check)
    return done.stdout


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())
    return path


def _init(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    for name, text in files.items():
        _write(root / name, text)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _init(
        tmp_path / "framework",
        {"pkg/mod.py": "value = 1\n", "pkg/gone.py": "gone\n", "other.py": "other\n", ".gitignore": "*.so\nbuild/\n"},
    )


def _checkout(tree: Path) -> Checkout:
    found = checkout_of(tree)
    assert found is not None
    return found


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").strip()


def _committed_files(repo: Path, commit: str = "HEAD") -> list[str]:
    return _git(repo, "diff-tree", "-r", "--no-commit-id", "--name-only", commit).split()


# -- the commit of the kept files ------------------------------------------------------------------------------------


def _candidate(repo: Path) -> list[str]:
    """Edit a tracked file, create one, remove one; the paths as the checkout names them."""
    _write(repo / "pkg/mod.py", "value = 2\n")
    _write(repo / "pkg/new.py", "new\n")
    (repo / "pkg/gone.py").unlink()
    return ["pkg/mod.py", "pkg/new.py", "pkg/gone.py"]


def test_the_commit_holds_exactly_the_kept_files_on_a_branch(repo: Path) -> None:
    base = _head(repo)
    files = _candidate(repo)

    kept = commit_paths(_checkout(repo), files, MESSAGE)

    assert kept == KeptCommit(_head(repo))
    assert _git(repo, "rev-parse", "HEAD^").strip() == base
    assert _git(repo, "symbolic-ref", "HEAD").strip() == "refs/heads/main"
    assert sorted(_committed_files(repo)) == sorted(files)
    assert _git(repo, "show", "HEAD:pkg/mod.py") == "value = 2\n"
    assert _git(repo, "log", "-1", "--format=%an <%ae>|%s") == f"Hyperloom <hyperloom@local>|{MESSAGE}\n"
    assert _git(repo, "status", "--porcelain") == ""


def test_no_hook_runs_and_a_signing_program_is_not_started(repo: Path) -> None:
    for name in ("pre-commit", "commit-msg", "post-commit", "reference-transaction"):
        hook = _write(repo / ".git" / "hooks" / name, f"#!/bin/sh\ntouch {repo}/hook-ran\nexit 1\n")
        hook.chmod(0o755)
    _git(repo, "config", "commit.gpgSign", "true")
    _git(repo, "config", "gpg.program", str(_write(repo / ".git" / "sign", "#!/bin/sh\nexit 1\n")))

    kept = commit_paths(_checkout(repo), _candidate(repo), MESSAGE)

    assert kept.commit == _head(repo)
    assert not (repo / "hook-ran").exists()


def test_an_executable_file_is_committed_executable(repo: Path) -> None:
    _write(repo / "run.sh", "#!/bin/sh\n").chmod(0o755)

    commit_paths(_checkout(repo), ["run.sh"], MESSAGE)

    assert _git(repo, "ls-tree", "HEAD", "run.sh").split()[0] == "100755"


def test_a_head_that_moved_underneath_refuses_and_leaves_head_and_index_as_found(repo: Path) -> None:
    stale = _checkout(repo)
    _write(repo / "other.py", "someone else\n")
    _git(repo, "commit", "-qam", "moved")
    moved = _head(repo)
    files = _candidate(repo)
    index_before = _git(repo, "ls-files", "-s")

    with pytest.raises(OSError, match="update-ref"):
        commit_paths(stale, files, MESSAGE)

    assert _head(repo) == moved
    assert _git(repo, "ls-files", "-s") == index_before
    assert (repo / "pkg/mod.py").read_text() == "value = 2\n"


# -- the realized diff -----------------------------------------------------------------------------------------------


def test_the_realized_diff_is_the_commit_as_a_p1_patch_that_applies_to_its_parent(repo: Path, tmp_path: Path) -> None:
    _git(repo, "config", "diff.noprefix", "true")
    _write(repo / "pkg/crlf.py", "a = 1\r\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "crlf")
    twin = tmp_path / "twin"
    _git(tmp_path, "clone", "-q", str(repo), str(twin))
    files = [*_candidate(repo), "pkg/crlf.py", "pkg/blob.bin"]
    _write(repo / "pkg/crlf.py", "a = 2\r\n")
    (repo / "pkg/blob.bin").write_bytes(b"\x00\x01\xff")
    checkout = _checkout(repo)
    kept = commit_paths(checkout, files, MESSAGE)
    dest = tmp_path / "out" / "realized.patch"

    assert realized_diff(checkout, kept.commit, dest) is True

    assert b"--- a/pkg/mod.py\n+++ b/pkg/mod.py\n" in dest.read_bytes()
    _git(twin, "apply", str(dest))
    for name in ("pkg/mod.py", "pkg/new.py", "pkg/crlf.py", "pkg/blob.bin"):
        assert (twin / name).read_bytes() == (repo / name).read_bytes()
    assert not (twin / "pkg/gone.py").exists()
