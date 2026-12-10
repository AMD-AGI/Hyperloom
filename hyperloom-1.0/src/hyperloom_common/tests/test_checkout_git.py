# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``git_safety.checkout_git`` and ``scratch_git``: git in a checkout an operator named, and outside any repository.

A plant that plain git does not run would prove nothing, so each program is shown to run under plain git as well.
"""

from __future__ import annotations

import errno
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from hyperloom_common.git_safety import GitUnavailable, checkout_git, scratch_git


def _plain_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", GIT_TERMINAL_PROMPT="0")
    return env


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], env=_plain_env(), check=True, capture_output=True, text=True)
    return done.stdout.strip()


@pytest.fixture
def checkout(tmp_path) -> Path:
    """A repository with one commit, whose ``.git`` is its own directory."""
    top = tmp_path / "checkout"
    top.mkdir()
    _git(top, "init", "-q")
    _git(top, "config", "user.email", "t@t.local")
    _git(top, "config", "user.name", "t")
    (top / "mod.py").write_text("old = 1\n", encoding="utf-8")
    _git(top, "add", "-A")
    _git(top, "commit", "-qm", "base")
    return top


def test_the_caller_s_environment_names_another_index_but_no_other_repository(tmp_path, checkout, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    index = tmp_path / "scratch-index"

    read = checkout_git(checkout, "read-tree", "HEAD", env={"GIT_INDEX_FILE": str(index)})
    listed = checkout_git(checkout, "ls-files", env={"GIT_INDEX_FILE": str(index)})

    assert read.returncode == 0, read.stderr
    assert listed.stdout.split() == ["mod.py"] and index.exists()
    assert checkout_git(checkout, "rev-parse", "HEAD").returncode == 0


def _planted(checkout: Path) -> Path:
    """A commit hook and a clean filter, each leaving ``ran`` beside the checkout; the file the filter would read."""
    canary = checkout.parent / "ran"
    program = checkout.parent / "program"
    program.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(canary))}\nexec cat\n", encoding="utf-8")
    program.chmod(0o755)
    hook = checkout / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(canary))}\n", encoding="utf-8")
    hook.chmod(0o755)
    _git(checkout, "config", "filter.planted.clean", str(program))
    (checkout / ".gitattributes").write_text("*.py filter=planted\n", encoding="utf-8")
    (checkout / "mod.py").write_text("new = 2\n", encoding="utf-8")
    return canary


def test_no_hook_and_no_filter_of_the_checkout_runs(checkout):
    canary = _planted(checkout)

    added = checkout_git(checkout, "add", "mod.py")
    committed = checkout_git(checkout, "commit", "-qm", "kept")

    assert (added.returncode, committed.returncode) == (0, 0), added.stderr + committed.stderr
    assert not canary.exists()
    assert _git(checkout, "log", "-1", "--format=%s") == "kept"

    (checkout / "mod.py").write_text("new = 3\n", encoding="utf-8")
    _git(checkout, "add", "mod.py")
    assert canary.exists(), "plain git runs the filter, so the plant is live"
    canary.unlink()
    _git(checkout, "commit", "-qm", "plain")
    assert canary.exists(), "plain git runs the hook, so the plant is live"


def test_git_that_does_not_finish_in_time_gave_no_answer(tmp_path, checkout, monkeypatch):
    """A ``git`` first on the path that sleeps: the timeout is the runner's, whatever git is doing."""
    slow = tmp_path / "bin"
    slow.mkdir()
    (slow / "git").write_text("#!/bin/sh\nexec sleep 30\n", encoding="utf-8")
    (slow / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{slow}{os.pathsep}{os.environ['PATH']}")

    with pytest.raises(GitUnavailable, match=r"timed out after 0\.2 s") as late:
        checkout_git(checkout, "status", timeout=0.2)
    with pytest.raises(GitUnavailable, match=r"timed out after 0\.2 s"):
        scratch_git(tmp_path, "apply", "--check", "nothing", timeout=0.2)

    assert late.value.errno == errno.ETIMEDOUT and late.value.filename == str(checkout)
    assert isinstance(late.value, OSError)


@pytest.mark.skipif(os.geteuid() != 0, reason="a checkout of another owner needs root to chown")
def test_a_checkout_another_account_owns_is_believed_as_the_operator_named_it(checkout):
    for here, directories, files in os.walk(checkout):
        for name in (".", *directories, *files):
            os.chown(os.path.join(here, name), 65534, 65534, follow_symlinks=False)

    done = checkout_git(checkout, "status", "--porcelain")

    assert (done.returncode, done.stdout) == (0, ""), done.stderr


def test_scratch_git_finds_no_repository_above_the_directory_and_reads_no_config(tmp_path, checkout, monkeypatch):
    inside = checkout / "scratch"
    inside.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("[apply]\n\twhitespace = error\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_DIR", str(checkout / ".git"))
    (inside / "f.txt").write_text("a\n", encoding="utf-8")
    patch = inside.parent.parent / "trailing.patch"
    patch.write_text("--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-a\n+b \n", encoding="utf-8")

    found = scratch_git(inside, "rev-parse", "--git-dir")
    applied = scratch_git(inside, "apply", "--whitespace=nowarn", str(patch))

    assert found.returncode != 0 and "not a git repository" in found.stderr
    assert applied.returncode == 0, applied.stderr
    assert (inside / "f.txt").read_text(encoding="utf-8") == "b \n"
    assert _git(checkout, "status", "--porcelain") == "?? scratch/"
