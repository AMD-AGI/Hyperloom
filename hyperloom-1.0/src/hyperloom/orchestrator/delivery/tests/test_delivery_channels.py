# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Harvest, revert and replay all agree about which tree kind they are talking to."""

from __future__ import annotations

import subprocess
from pathlib import Path

from hyperloom.orchestrator.delivery import ledger
from hyperloom.orchestrator.delivery.change import Undone, Written, open_window, reopen_window
from hyperloom.orchestrator.delivery.deliverable import declared_targets
from hyperloom_common.git_safety import recorded_admin_dir
from hyperloom.orchestrator.specialists import subprocess_harvest


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


def test_the_harvest_excludes_the_specialists_own_scratch_copies() -> None:
    pathspec = subprocess_harvest._harvest_pathspec(())
    assert pathspec[0] == "."
    assert ":(exclude)patches" in pathspec
    assert ":(exclude)artifacts" in pathspec


def test_declared_targets_scope_the_harvest_pathspec() -> None:
    assert subprocess_harvest._harvest_pathspec(["pkg/mod.py"]) == ["pkg/mod.py"]


def test_the_round_declaration_scopes_the_harvest() -> None:
    assert declared_targets({"deliverable": {"tree_id": "t", "targets": ["pkg/wide.py"]}}) == ("pkg/wide.py",)
    assert declared_targets({"targets": ["pkg/a.py", " pkg/a.py ", "", "pkg/b.py"]}) == ("pkg/a.py", "pkg/b.py")
    assert declared_targets({"deliverable": {}, "targets": ["pkg/flat.py"]}) == ()
    assert declared_targets({}) == ()
    assert declared_targets(None) == ()


def test_an_uncommitted_worktree_edit_is_still_harvested(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    worktree = tmp_path / "wt"  # a linked worktree, as the dispatcher makes it
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "mod.py").write_text("base\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    _git(repo, "worktree", "add", "-q", "-b", "sp", str(worktree))
    base = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    # The specialist edits and adds, and commits neither.
    (worktree / "pkg" / "mod.py").write_text("changed\n", encoding="utf-8")
    (worktree / "pkg" / "added.py").write_text("new\n", encoding="utf-8")
    # ... and leaves whole-file copies aside while comparing revisions.
    (worktree / "patches").mkdir()
    (worktree / "patches" / "copy_of_mod.py").write_text("base\n", encoding="utf-8")

    diff = subprocess_harvest._harvest_worktree_diff(worktree, admin=recorded_admin_dir(repo, worktree), base=base)
    assert "pkg/mod.py" in diff
    assert "pkg/added.py" in diff
    assert "copy_of_mod.py" not in diff


def test_a_change_to_a_tree_without_a_repository_is_on_disk_before_the_tree_is_written(tmp_path: Path) -> None:
    root = tmp_path / "wheel"
    root.mkdir()
    target = root / "mod.py"
    target.write_text("one\n", encoding="utf-8")
    pre_image = ledger.file_digest(target)
    session = tmp_path / "session"
    window = open_window(session, "test", "wheel")

    landed = window.land(root, "--- a/mod.py\n+++ b/mod.py\n@@ -1 +1 @@\n-one\n+two\n", "edit")

    assert isinstance(landed, Written)
    assert target.read_text(encoding="utf-8") == "two\n"
    # The record is on disk, not only in the window the caller happens to hold.
    (recorded,) = ledger.load_writes(window.directory)
    assert recorded.target == target
    assert recorded.pre.sha256 == pre_image
    assert (window.directory / recorded.pre_copy).read_text(encoding="utf-8") == "one\n"

    # A process that never held the window still restores the tree.
    undone = reopen_window(session, window.id).undo()
    assert isinstance(undone, Undone) and undone.restored == (str(target),)
    assert target.read_text(encoding="utf-8") == "one\n"
