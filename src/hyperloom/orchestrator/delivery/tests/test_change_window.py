# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A change window on real trees: what it writes, what a KEEP commits, and that an undo -- by the process that opened
the window or, after a kill at any point, by one that did not -- leaves the tree, the index and HEAD as found."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from hyperloom.orchestrator.delivery import change, checkout, ledger
from hyperloom.orchestrator.delivery.change import (
    INSTALLED,
    LANDED_FUZZY,
    LANDED_STRICT,
    Committed,
    Phase,
    Present,
    Undone,
    Unsettled,
    Written,
    open_window,
    open_windows,
    reopen_window,
)
from hyperloom.orchestrator.delivery.checkout import checkout_of
from hyperloom.orchestrator.tests._git_trees import Kill as _Kill
from hyperloom.orchestrator.tests._git_trees import fill, tree_files as _files, tree_state as _state
from hyperloom.orchestrator.tests._git_trees import git as _git
from hyperloom_common.patch_apply import Change, Refusal, Refused, compute_change

_FILES = {
    "mod.py": "one\ntwo\nthree\nfour\nfive\n",
    "pkg/keep.py": "KEEP = 1\n",
    "pkg/old/gone.py": "GONE = 1\n",
    "run.sh": "#!/bin/sh\n",
}

#: Edits a tracked file, creates a file in a new directory and one an ignore rule names, removes a file.
_CANDIDATE = """diff --git a/mod.py b/mod.py
--- a/mod.py
+++ b/mod.py
@@ -1,5 +1,5 @@
 one
-two
+TWO
 three
 four
 five
diff --git a/new/sub/made.py b/new/sub/made.py
new file mode 100644
--- /dev/null
+++ b/new/sub/made.py
@@ -0,0 +1 @@
+MADE = 1
diff --git a/pkg/built.so b/pkg/built.so
new file mode 100644
--- /dev/null
+++ b/pkg/built.so
@@ -0,0 +1 @@
+built
diff --git a/pkg/old/gone.py b/pkg/old/gone.py
deleted file mode 100644
--- a/pkg/old/gone.py
+++ /dev/null
@@ -1 +0,0 @@
-GONE = 1
"""

_SECOND = """diff --git a/mod.py b/mod.py
--- a/mod.py
+++ b/mod.py
@@ -2,4 +2,4 @@
 TWO
 three
-four
+FOUR
 five
"""

_BUILT_ONLY = """diff --git a/pkg/built.so b/pkg/built.so
new file mode 100644
--- /dev/null
+++ b/pkg/built.so
@@ -0,0 +1 @@
+built
"""

_MODE_ONLY = """diff --git a/run.sh b/run.sh
old mode 100644
new mode 100755
"""

#: The candidate's edit of ``mod.py`` with one context line that is not the tree's.
_DRIFTED = _CANDIDATE.split("diff --git a/new/")[0].replace(" four\n", " for\n")


def _fill(root: Path, files: dict[str, str] = _FILES) -> Path:
    return fill(root, files)


def _checkout(root: Path) -> Path:
    """A checkout holding the operator's own untracked and ignored files and an edit staged on a file no candidate
    names."""
    _fill(root, {**_FILES, ".gitignore": "*.so\n"})
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    _fill(root, {"notes.md": "mine\n", "pkg/mine.so": "mine\n", "pkg/keep.py": "KEEP = 2\n"})
    _git(root, "add", "pkg/keep.py")
    return root


def _linked_worktree(root: Path) -> Path:
    """A worktree of a bare repository, as a campaign over an installed package is given."""
    seed = _checkout(root.with_name("seed"))
    bare = root.with_name("snapshot.git")
    _git(seed, "clone", "-q", "--bare", str(seed), str(bare))
    _git(bare, "worktree", "add", "-q", "-B", "campaign", str(root), "main")
    return root


def _enclosed(root: Path) -> Path:
    """A tree no repository tracks, inside one that holds other files."""
    outer = root.parent
    _fill(outer, {"outer.py": "OUTER = 1\n", ".gitignore": f"/{root.name}/\n"})
    _git(outer, "init", "-q", "-b", "main")
    _git(outer, "add", "-A")
    _git(outer, "commit", "-qm", "outer")
    return _fill(root)


def _without_a_commit(root: Path) -> Path:
    """A repository nothing was ever committed to: no checkout, so a plain tree."""
    _fill(root)
    _git(root, "init", "-q", "-b", "main")
    return root


_TREES = {
    "checkout": _checkout,
    "linked_worktree": _linked_worktree,
    "plain": _fill,
    "enclosed": _enclosed,
    "without_a_commit": _without_a_commit,
}


@pytest.fixture(params=list(_TREES))
def tree(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    root = tmp_path / request.param / "tree"
    root.mkdir(parents=True)
    return _TREES[request.param](root)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    return _checkout(root)


@pytest.fixture
def session(tmp_path: Path) -> Path:
    return tmp_path / "session"


def _resume(session: Path) -> list[Undone | Unsettled]:
    """What a process that opened none of the session's windows does with those still owed."""
    return [reopen_window(session, record.id).undo() for record in open_windows(session)]


def _counted(real, kill_at: int):
    """``real``, dying on its ``kill_at``-th call."""
    calls = 0

    def seam(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == kill_at:
            raise _Kill
        return real(*args, **kwargs)

    return seam


# what a window writes


def test_a_landed_patch_is_in_the_tree_and_an_undo_leaves_the_tree_as_found(tree: Path, session: Path) -> None:
    outer_before = _state(tree.parent)
    window = open_window(session, "test", "candidate")

    landed = window.land(tree, _CANDIDATE, "candidate")

    assert isinstance(landed, Written) and landed.how == LANDED_STRICT
    assert (tree / "mod.py").read_text() == "one\nTWO\nthree\nfour\nfive\n"
    assert (tree / "new/sub/made.py").read_text() == "MADE = 1\n"
    assert (tree / "pkg/built.so").read_text() == "built\n"
    assert not (tree / "pkg/old").exists()
    assert {file.path: file.op for file in window.written(tree)} == {
        "mod.py": "modify",
        "new/sub/made.py": "create",
        "pkg/built.so": "create",
        "pkg/old/gone.py": "delete",
    }
    assert [record.id for record in open_windows(session)] == [window.id]

    undone = window.undo()

    assert isinstance(undone, Undone) and len(undone.restored) == 4 and undone.replaced == ()
    assert _state(tree.parent) == outer_before
    assert open_windows(session) == ()
    assert reopen_window(session, window.id).record.phase is Phase.RESTORED


def test_the_first_image_of_a_file_written_twice_is_the_one_restored(repo: Path, session: Path) -> None:
    before = _state(repo)
    window = open_window(session, "test", "twice")
    window.land(repo, _CANDIDATE, "first")
    window.land(repo, _SECOND, "second")

    (written,) = [file for file in window.written() if file.path == "mod.py"]
    assert (repo / "mod.py").read_text() == "one\nTWO\nthree\nFOUR\nfive\n"
    assert written.pre.sha256 == hashlib.sha256(_FILES["mod.py"].encode()).hexdigest()
    assert written.post.sha256 == hashlib.sha256(b"one\nTWO\nthree\nFOUR\nfive\n").hexdigest()

    assert isinstance(window.undo(), Undone)
    assert _state(repo) == before


def test_a_patch_at_a_package_root_lands_at_the_level_that_reaches_it(tmp_path: Path, session: Path) -> None:
    package = _fill(tmp_path / "dist-packages" / "pkg", {"mod.py": _FILES["mod.py"]})
    before = _state(package)
    patch = (
        _CANDIDATE.split("diff --git a/new/")[0].replace("a/mod.py", "a/pkg/mod.py").replace("b/mod.py", "b/pkg/mod.py")
    )
    window = open_window(session, "test", "wheel")

    landed = window.land(package, patch, "upstream")

    assert isinstance(landed, Written) and [file.level for file in landed.files] == [2]
    assert (package / "mod.py").read_text().splitlines()[1] == "TWO"
    assert _resume(session) == [Undone((str(package / "mod.py"),), (), ())]
    assert _state(package) == before


def test_a_patch_the_tree_holds_writes_nothing(tree: Path, session: Path) -> None:
    window = open_window(session, "test", "present")
    window.land(tree, _CANDIDATE, "candidate")
    held = _state(tree.parent)

    assert window.land(tree, _CANDIDATE, "again") == Present()
    assert _state(tree.parent) == held
    assert len(window.written()) == 4


def test_a_drifted_patch_is_refused_on_a_checkout_and_lands_with_fuzz_on_a_tree_without_one(
    tree: Path, session: Path
) -> None:
    before = _state(tree.parent)
    window = open_window(session, "test", "drift")

    landed = window.land(tree, _DRIFTED, "drifted")

    if checkout_of(tree) is not None:
        assert isinstance(landed, Refused) and landed.reason is Refusal.DOES_NOT_APPLY
        assert _state(tree.parent) == before
        assert window.written() == ()
    else:
        assert isinstance(landed, Written) and landed.how == LANDED_FUZZY
        assert (tree / "mod.py").read_text().splitlines()[1] == "TWO"
        assert isinstance(window.undo(), Undone)
        assert _state(tree.parent) == before


def test_a_patch_no_reading_applies_is_refused_with_what_both_tools_said(tmp_path: Path, session: Path) -> None:
    plain = _fill(tmp_path / "plain")
    before = _state(plain)

    refused = open_window(session, "test", "refused").land(plain, _DRIFTED.replace("-two", "-zwei"), "wrong")

    assert isinstance(refused, Refused) and refused.reason is Refusal.DOES_NOT_APPLY
    assert "git apply:" in refused.detail and "patch:" in refused.detail
    assert _state(plain) == before


def test_a_patch_that_names_a_path_outside_the_tree_is_refused_as_such(tmp_path: Path, session: Path) -> None:
    plain = _fill(tmp_path / "plain")

    refused = open_window(session, "test", "escape").land(plain, _SECOND.replace("b/mod.py", "b/../mod.py"), "out")

    assert isinstance(refused, Refused) and refused.reason is Refusal.ESCAPES_TREE


def test_a_file_that_changed_since_the_change_was_computed_stops_the_batch_before_any_write(
    repo: Path, session: Path, tmp_path: Path
) -> None:
    computed = compute_change(repo, _CANDIDATE, tmp_path / "scratch")
    assert isinstance(computed, Change)
    (repo / "mod.py").write_text("someone else\n", encoding="utf-8")
    before = _state(repo)
    window = open_window(session, "test", "raced")

    with pytest.raises(OSError, match="changed while"):
        window.place(repo, computed, LANDED_STRICT, _CANDIDATE, "raced")

    assert _state(repo) == before
    assert window.written() == () and ledger.load_writes(window.directory) == []


def test_a_change_that_cannot_be_recorded_is_not_written(repo: Path, session: Path, monkeypatch) -> None:
    before = _state(repo)
    window = open_window(session, "test", "unrecorded")
    window.land(repo, _SECOND.replace("TWO", "two"), "recorded")
    recorded = ledger.load_writes(window.directory)

    def _full(_directory):
        raise OSError("No space left on device")

    monkeypatch.setattr(ledger, "fsync_directory", _full)
    with pytest.raises(OSError, match="No space left"):
        window.land(repo, _MODE_ONLY, "unrecorded")
    monkeypatch.undo()

    assert not os.access(repo / "run.sh", os.X_OK)
    assert ledger.load_writes(window.directory) == recorded
    assert isinstance(window.undo(), Undone)
    assert _state(repo) == before


def test_a_mode_only_change_is_written_and_restored(repo: Path, session: Path) -> None:
    before = _state(repo)
    window = open_window(session, "test", "mode")

    landed = window.land(repo, _MODE_ONLY, "mode")

    assert isinstance(landed, Written)
    assert os.access(repo / "run.sh", os.X_OK)
    (written,) = landed.files
    assert written.pre.sha256 == written.post.sha256 and written.pre.mode != written.post.mode
    assert _resume(session) == [Undone((str(repo / "run.sh"),), (), ())]
    assert _state(repo) == before


def test_a_restored_file_has_the_modification_time_it_had(repo: Path, session: Path) -> None:
    os.utime(repo / "mod.py", (1_600_000_000, 1_600_000_000))
    window = open_window(session, "test", "mtime")
    window.land(repo, _CANDIDATE, "candidate")
    assert (repo / "mod.py").stat().st_mtime != 1_600_000_000

    window.undo()

    assert (repo / "mod.py").stat().st_mtime == 1_600_000_000


# whole files


def test_an_installed_file_is_restored_whatever_was_written_over_it_since(
    repo: Path, session: Path, tmp_path: Path
) -> None:
    jit = _fill(tmp_path / "aiter" / "jit", {"module_a.so": "stock\n"})
    built = _fill(tmp_path / "artifacts", {"module_a.so": "candidate\n", "module_b.so": "candidate\n"})
    before = _state(jit)
    window = open_window(session, "test", "artifacts")

    for name in ("module_a.so", "module_b.so"):
        installed = window.install(built / name, jit / name, jit)
        assert isinstance(installed, Written) and installed.how == INSTALLED
    assert (jit / "module_a.so").read_text() == "candidate\n"
    # A server boot parks the module and builds another in its place.
    (jit / "module_a.so").write_text("rebuilt under the candidate\n", encoding="utf-8")

    undone = window.undo()

    assert isinstance(undone, Undone) and len(undone.restored) == 2
    assert _state(jit) == before


def test_installing_what_is_there_already_writes_nothing(session: Path, tmp_path: Path) -> None:
    root = _fill(tmp_path / "root", {"a.so": "same\n"})
    source = _fill(tmp_path / "artifacts", {"a.so": "same\n"})
    window = open_window(session, "test", "same")

    assert window.install(source / "a.so", root / "a.so", root) == Written((), INSTALLED)
    assert window.written() == ()


def test_a_file_beyond_a_symbolic_link_is_not_installed(session: Path, tmp_path: Path) -> None:
    elsewhere = _fill(tmp_path / "elsewhere", {"a.so": "theirs\n"})
    root = tmp_path / "root"
    root.mkdir()
    (root / "linked").symlink_to(elsewhere)
    source = _fill(tmp_path / "artifacts", {"a.so": "candidate\n"})

    with pytest.raises(OSError, match="symbolic link"):
        open_window(session, "test", "link").install(source / "a.so", root / "linked" / "a.so", root)

    assert (elsewhere / "a.so").read_text() == "theirs\n"


# a KEEP


def test_a_commit_holds_exactly_the_files_the_window_wrote(repo: Path, session: Path) -> None:
    head = _git(repo, "rev-parse", "HEAD").strip()
    window = open_window(session, "test", "keep")
    window.land(repo, _CANDIDATE, "candidate")

    committed = window.commit(checkout_of(repo), "hyperloom: keep")
    window.accept()

    assert isinstance(committed, Committed) and committed.left_out == ("pkg/built.so",)
    assert _git(repo, "rev-parse", "HEAD").strip() == committed.commit
    assert _git(repo, "rev-parse", "HEAD^").strip() == head
    assert sorted(_git(repo, "show", "--name-status", "--format=", "HEAD").split()) == sorted(
        ["M", "mod.py", "A", "new/sub/made.py", "D", "pkg/old/gone.py"]
    )
    # The operator's staged edit stays staged, and the files of theirs git does not track stay where they are.
    assert _git(repo, "status", "--porcelain", "--ignored").splitlines() == [
        "M  pkg/keep.py",
        "?? notes.md",
        "!! pkg/built.so",
        "!! pkg/mine.so",
    ]
    assert open_windows(session) == ()
    assert reopen_window(session, window.id).record.phase is Phase.ACCEPTED


def test_a_window_whose_files_head_holds_already_makes_no_commit(repo: Path, session: Path) -> None:
    head = _git(repo, "rev-parse", "HEAD").strip()
    window = open_window(session, "test", "ignored")
    window.land(repo, _BUILT_ONLY, "ignored only")

    assert window.commit(checkout_of(repo), "hyperloom: keep") == Committed("", ("pkg/built.so",))
    assert _git(repo, "rev-parse", "HEAD").strip() == head
    assert window.record.phase is Phase.OPEN


def test_a_commit_taken_back_leaves_head_the_index_and_the_tree_as_found(repo: Path, session: Path) -> None:
    before = _state(repo)
    window = open_window(session, "test", "keep")
    window.land(repo, _CANDIDATE, "candidate")
    window.commit(checkout_of(repo), "hyperloom: keep")

    assert isinstance(window.undo(), Undone)
    assert _state(repo) == before


def test_a_head_that_names_another_commit_leaves_the_window_owed(repo: Path, session: Path) -> None:
    window = open_window(session, "test", "keep")
    window.land(repo, _CANDIDATE, "candidate")
    window.commit(checkout_of(repo), "hyperloom: keep")
    _git(repo, "commit", "-qm", "someone else's", "--allow-empty")
    held = _state(repo)

    unsettled = window.undo()

    assert isinstance(unsettled, Unsettled) and unsettled.paths == (str(repo),)
    assert "neither" in unsettled.errors[0]
    assert _state(repo) == held
    assert [record.phase for record in open_windows(session)] == [Phase.COMMITTING]


# a kill, then the resume


def _kill_before_the_first_write(monkeypatch) -> None:
    real = change.record_writes

    def recorded_then_dies(directory: Path, writes) -> None:
        real(directory, writes)
        raise _Kill

    monkeypatch.setattr(change, "record_writes", recorded_then_dies)


def _kill_once_the_removals_are_done(monkeypatch) -> None:
    monkeypatch.setattr(change, "place_file", _counted(change.place_file, 1))


def _kill_between_two_writes(monkeypatch) -> None:
    monkeypatch.setattr(change, "place_file", _counted(change.place_file, 2))


def _kill_with_a_file_half_placed(monkeypatch) -> None:
    monkeypatch.setattr(ledger.os, "replace", _counted(os.replace, 1))


def _kill_before_the_ledger_is_checkpointed(monkeypatch) -> None:
    monkeypatch.setattr(change, "record_writes", _counted(change.record_writes, 1))


@pytest.mark.parametrize(
    "seam",
    [
        _kill_before_the_ledger_is_checkpointed,
        _kill_before_the_first_write,
        _kill_once_the_removals_are_done,
        _kill_between_two_writes,
        _kill_with_a_file_half_placed,
    ],
)
def test_a_kill_while_landing_is_undone_by_the_resume(tree: Path, session: Path, monkeypatch, seam) -> None:
    before = _state(tree.parent)
    window = open_window(session, "test", "killed")
    seam(monkeypatch)
    with pytest.raises(_Kill):
        window.land(tree, _CANDIDATE, "candidate")
    monkeypatch.undo()

    (undone,) = _resume(session)

    assert isinstance(undone, Undone) and undone.replaced == ()
    assert _state(tree.parent) == before
    assert open_windows(session) == ()


def test_a_tree_killed_before_its_first_write_is_untouched_not_replaced(repo: Path, session: Path, monkeypatch) -> None:
    window = open_window(session, "test", "killed")
    _kill_before_the_first_write(monkeypatch)
    with pytest.raises(_Kill):
        window.land(repo, _CANDIDATE, "candidate")
    monkeypatch.undo()

    assert _resume(session) == [Undone((), (str(repo),), ())]


def test_a_window_killed_before_anything_was_recorded_owes_nothing(repo: Path, session: Path) -> None:
    before = _state(repo)
    open_window(session, "test", "empty")

    assert _resume(session) == [Undone()]
    assert _state(repo) == before and open_windows(session) == ()


def _kill_before_head_moves(monkeypatch) -> None:
    monkeypatch.setattr(change, "advance_head", _counted(change.advance_head, 1))


def _kill_before_the_index_is_refreshed(monkeypatch) -> None:
    real = checkout._stage

    def _stage(found, files, env=None):
        if env is None:
            raise _Kill
        real(found, files, env)

    monkeypatch.setattr(checkout, "_stage", _stage)


def _kill_before_the_commit_is_recorded(monkeypatch) -> None:
    monkeypatch.setattr(change.ChangeWindow, "_persist", _counted(change.ChangeWindow._persist, 1))


def _kill_after_the_commit(_monkeypatch) -> None:
    return None


@pytest.mark.parametrize(
    "seam",
    [
        _kill_before_the_commit_is_recorded,
        _kill_before_head_moves,
        _kill_before_the_index_is_refreshed,
        _kill_after_the_commit,
    ],
)
@pytest.mark.parametrize("kind", ["checkout", "linked_worktree"])
def test_a_kill_while_committing_is_undone_by_the_resume(
    tmp_path: Path, session: Path, monkeypatch, seam, kind
) -> None:
    root = tmp_path / kind / "tree"
    root.mkdir(parents=True)
    tree = _TREES[kind](root)
    before = _state(tree)
    window = open_window(session, "test", "killed")
    window.land(tree, _CANDIDATE, "candidate")
    seam(monkeypatch)
    if seam is not _kill_after_the_commit:
        with pytest.raises(_Kill):
            window.commit(checkout_of(tree), "hyperloom: keep")
    else:
        window.commit(checkout_of(tree), "hyperloom: keep")
    monkeypatch.undo()

    (undone,) = _resume(session)

    assert isinstance(undone, Undone) and len(undone.restored) == 4
    assert _state(tree) == before
    assert open_windows(session) == ()


def test_a_kill_part_of_the_way_through_an_undo_is_finished_by_the_resume(
    tree: Path, session: Path, monkeypatch
) -> None:
    before = _state(tree.parent)
    window = open_window(session, "test", "killed")
    window.land(tree, _CANDIDATE, "candidate")
    monkeypatch.setattr(change, "restore_file", _counted(change.restore_file, 3))
    with pytest.raises(_Kill):
        window.undo()
    monkeypatch.undo()

    (undone,) = _resume(session)

    assert isinstance(undone, Undone) and len(undone.restored) == 2
    assert _state(tree.parent) == before


@pytest.mark.parametrize("resumed", [False, True], ids=["by its own process", "by the resume"])
def test_a_file_written_through_two_roots_goes_back_to_its_first_image(
    session: Path, tmp_path: Path, resumed: bool
) -> None:
    tree = _fill(tmp_path / "tree", {**_FILES, "cfg/t.json": "stock\n"})
    built = _fill(tmp_path / "artifacts", {"t.json": "tuned\n", "made.py": "REBUILT = 1\n"})
    before = _state(tree)
    window = open_window(session, "test", "two roots")
    window.land(tree, _CANDIDATE, "candidate")
    # An artifact root inside the tree: one file the patch created, one the tree always held.
    window.install(built / "made.py", tree / "new/sub/made.py", tree / "new")
    window.install(built / "t.json", tree / "cfg/t.json", tree / "cfg")

    undone = _resume(session)[0] if resumed else window.undo()

    assert isinstance(undone, Undone) and undone.replaced == ()
    assert _state(tree) == before


def test_an_accepted_window_is_not_reopened_by_the_resume(repo: Path, session: Path) -> None:
    window = open_window(session, "test", "kept")
    window.land(repo, _CANDIDATE, "candidate")
    window.commit(checkout_of(repo), "hyperloom: keep")
    window.accept()
    kept = _state(repo)

    assert _resume(session) == []
    assert _state(repo) == kept


# a tree that is not the one the window wrote


def _killed_window_over_a_tree_and_an_artifact_root(session: Path, tree: Path, jit: Path, built: Path) -> None:
    window = open_window(session, "test", "replaced")
    window.land(tree, _CANDIDATE, "candidate")
    window.install(built / "module_a.so", jit / "module_a.so", jit)


def test_a_replaced_tree_is_left_alone_and_the_artifacts_beside_it_are_restored(session: Path, tmp_path: Path) -> None:
    tree = _fill(tmp_path / "container" / "tree")
    jit = _fill(tmp_path / "aiter" / "jit", {"module_a.so": "stock\n"})
    built = _fill(tmp_path / "artifacts", {"module_a.so": "candidate\n"})
    _killed_window_over_a_tree_and_an_artifact_root(session, tree, jit, built)
    # The container was recreated: the tree is a newer version of the framework, without the candidate.
    shutil.rmtree(tree)
    _fill(tree, {**_FILES, "mod.py": "one\ntwo\nthree\nfour\nfive\nsix\n"})
    recreated = _state(tree)

    (undone,) = _resume(session)

    assert undone == Undone((str(jit / "module_a.so"),), (), (str(tree),))
    assert _state(tree) == recreated
    assert (jit / "module_a.so").read_text() == "stock\n"
    assert open_windows(session) == ()


def test_a_tree_that_still_holds_the_patch_is_restored_though_a_file_of_it_was_rewritten(
    session: Path, tmp_path: Path
) -> None:
    tree = _fill(tmp_path / "tree")
    before = _state(tree)
    window = open_window(session, "test", "rewritten")
    window.land(tree, _CANDIDATE, "candidate")
    (tree / "new/sub/made.py").write_text("MADE = 1\nINSTRUMENTED = True\n", encoding="utf-8")

    (undone,) = _resume(session)

    assert isinstance(undone, Undone) and undone.replaced == () and len(undone.restored) == 4
    assert _state(tree) == before


def test_a_tree_whose_every_file_was_rewritten_is_restored_while_its_patch_still_reverses(
    session: Path, tmp_path: Path
) -> None:
    tree = _fill(tmp_path / "tree", {"mod.py": _FILES["mod.py"]})
    window = open_window(session, "test", "appended")
    window.land(tree, _CANDIDATE.split("diff --git a/new/")[0], "candidate")
    with (tree / "mod.py").open("a", encoding="utf-8") as fh:
        fh.write("six\nseven\neight\nnine\n")

    assert _resume(session) == [Undone((str(tree / "mod.py"),), (), ())]
    assert (tree / "mod.py").read_text() == _FILES["mod.py"]


def test_a_resume_killed_while_judging_a_replaced_tree_is_finished_by_the_next(
    session: Path, tmp_path: Path, monkeypatch
) -> None:
    tree = _fill(tmp_path / "tree")
    open_window(session, "test", "replaced").land(tree, _CANDIDATE, "candidate")
    shutil.rmtree(tree)
    _fill(tree, {**_FILES, "mod.py": "another version\n"})
    replacement = _state(tree)

    def dies_computing(_tree: Path, _text: str, scratch: Path) -> bool:
        (scratch / "p1" / "pre").mkdir(parents=True)
        raise _Kill

    monkeypatch.setattr(change, "already_applied", dies_computing)
    with pytest.raises(_Kill):
        _resume(session)
    monkeypatch.undo()

    assert _resume(session) == [Undone((), (), (str(tree),))]
    assert _state(tree) == replacement
    assert open_windows(session) == ()


def test_a_replaced_tree_that_cannot_be_judged_leaves_the_window_owed(session: Path, tmp_path: Path) -> None:
    tree = _fill(tmp_path / "tree")
    window = open_window(session, "test", "unjudged")
    window.land(tree, _CANDIDATE, "candidate")
    shutil.rmtree(tree)
    _fill(tree, {**_FILES, "mod.py": "another version\n"})
    replacement = _state(tree)
    (window.directory / "patches" / "0000.patch").unlink()

    (owed,) = _resume(session)

    assert isinstance(owed, Unsettled) and owed.paths == (str(tree),)
    assert _state(tree) == replacement
    assert [record.id for record in open_windows(session)] == [window.id]


# what cannot be settled


def test_a_window_whose_record_cannot_be_written_does_not_exist(repo: Path, session: Path, monkeypatch) -> None:
    def _read_only(*_args, **_kwargs):
        raise OSError("Read-only file system")

    monkeypatch.setattr(change, "atomic_write_json", _read_only)

    with pytest.raises(OSError, match="Read-only"):
        open_window(session, "test", "unwritable")
    monkeypatch.undo()

    assert open_windows(session) == ()


def test_a_file_that_cannot_be_restored_leaves_the_window_owed_and_a_later_undo_finishes(
    repo: Path, session: Path
) -> None:
    before = _state(repo)
    window = open_window(session, "test", "owed")
    window.land(repo, _CANDIDATE, "candidate")
    copy = window.directory / "pre" / "0000"
    aside = copy.with_name("aside")
    copy.rename(aside)

    unsettled = window.undo()

    assert isinstance(unsettled, Unsettled) and unsettled.paths == (str(repo / "mod.py"),)
    assert [record.id for record in open_windows(session)] == [window.id]
    # Everything else is already back.
    assert not (repo / "new").exists() and (repo / "pkg/old/gone.py").exists()

    aside.rename(copy)
    assert isinstance(_resume(session)[0], Undone)
    assert _state(repo) == before


@pytest.mark.parametrize("path", ["mod.py", "new/sub/made.py"], ids=["rewritten", "created"])
def test_a_symbolic_link_put_where_the_window_wrote_is_not_followed_by_the_undo(
    repo: Path, session: Path, tmp_path: Path, path: str
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text("DO NOT TOUCH\n", encoding="utf-8")
    window = open_window(session, "test", "linked")
    window.land(repo, _CANDIDATE, "candidate")
    (repo / path).unlink()
    (repo / path).symlink_to(elsewhere)

    unsettled = window.undo()

    assert isinstance(unsettled, Unsettled) and unsettled.paths == (str(repo / path),)
    assert elsewhere.read_text(encoding="utf-8") == "DO NOT TOUCH\n"
    assert (repo / path).is_symlink()


def test_a_record_that_cannot_be_made_durable_leaves_the_undo_owed(repo: Path, session: Path, monkeypatch) -> None:
    window = open_window(session, "test", "owed")
    window.land(repo, _CANDIDATE, "candidate")

    def _read_only(*_args, **_kwargs):
        raise OSError("Read-only file system")

    monkeypatch.setattr(change, "atomic_write_json", _read_only)
    unsettled = window.undo()
    monkeypatch.undo()

    assert isinstance(unsettled, Unsettled) and "Read-only" in unsettled.errors[0]
    assert [record.id for record in open_windows(session)] == [window.id]


@pytest.mark.parametrize(
    "record",
    ["{", json.dumps({"version": 1, "phase": "ready"}), json.dumps({"version": 3, "id": "x", "phase": "applied"})],
    ids=["not json", "another version", "another shape"],
)
def test_a_record_this_build_did_not_write_is_not_read_as_one(session: Path, repo: Path, record: str) -> None:
    window = open_window(session, "test", "foreign")
    (window.directory / "record.json").write_text(record, encoding="utf-8")

    with pytest.raises(ValueError):
        reopen_window(session, window.id)
    with pytest.raises(ValueError):
        open_windows(session)


def test_a_ledger_changed_after_its_checkpoint_is_not_restored_from(repo: Path, session: Path) -> None:
    window = open_window(session, "test", "tampered")
    window.land(repo, _CANDIDATE, "candidate")
    path = window.directory / ledger.WINDOW_LEDGER
    path.write_text(path.read_text(encoding="utf-8").replace("mod.py", "run.sh", 1), encoding="utf-8")

    with pytest.raises(ValueError, match="truncated or changed"):
        reopen_window(session, window.id)


def test_a_directory_the_opening_was_cut_short_in_is_no_window(session: Path) -> None:
    (session / "runtime" / "change_windows" / "test-cut-short-0000").mkdir(parents=True)

    assert open_windows(session) == ()


# uncommitted work set aside


def _dirty_checkout(root: Path) -> Path:
    """A checkout whose operator left a staged edit, an unstaged edit above the candidate's, a deletion, untracked
    files (one in a directory of its own), an ignored file and a repository nested in the tree."""
    root.mkdir(parents=True, exist_ok=True)
    _fill(root, {**_FILES, ".gitignore": "*.so\n"})
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    _fill(
        root,
        {
            "pkg/keep.py": "KEEP = 2\n",
            "mod.py": "zero\n" + _FILES["mod.py"] + "six\n",
            "notes.md": "mine\n",
            "drafts/idea.py": "IDEA = 1\n",
            "pkg/mine.so": "mine\n",
            "vendored/lib.py": "LIB = 1\n",
        },
    )
    _git(root, "add", "pkg/keep.py")
    (root / "run.sh").unlink()
    _git(root / "vendored", "init", "-q", "-b", "main")
    return root


#: Changes ``mod.py`` where the operator of :func:`_dirty_checkout` did not, and creates an ignored file.
_OVERLAPPING = _CANDIDATE.split("diff --git a/new/")[0] + _BUILT_ONLY


def test_work_set_aside_leaves_the_tree_a_stash_would_and_the_index_alone(tmp_path: Path, session: Path) -> None:
    repo = _dirty_checkout(tmp_path / "repo")
    before = _state(repo)
    index = _git(repo, "ls-files", "-s")
    stashed = tmp_path / "stashed"
    shutil.copytree(repo, stashed, symlinks=True)
    _git(stashed, "stash", "push", "-q", "-u")
    window = open_window(session, "test", "aside")

    aside = window.set_aside_uncommitted(checkout_of(repo))

    assert sorted(file.path for file in aside.files) == [
        "drafts/idea.py",
        "mod.py",
        "notes.md",
        "pkg/keep.py",
        "run.sh",
    ]
    assert _files(repo) == _files(stashed)
    assert _git(repo, "ls-files", "-s") == index
    assert window.written() == ()

    assert isinstance(window.undo(), Undone)
    assert _state(repo) == before


def test_what_is_excluded_and_a_symbolic_link_are_not_set_aside(tmp_path: Path, session: Path) -> None:
    repo = _dirty_checkout(tmp_path / "repo")
    inside = repo / "session"
    _fill(inside, {"state.json": "{}\n"})
    (repo / "data").symlink_to(tmp_path)
    before = _state(repo)
    window = open_window(session, "test", "aside")

    aside = window.set_aside_uncommitted(checkout_of(repo), exclude=(inside,))

    assert not {"session/state.json", "data"} & {file.path for file in aside.files}
    assert (inside / "state.json").is_file() and (repo / "data").is_symlink()
    assert isinstance(window.undo(), Undone)
    assert _state(repo) == before


@pytest.mark.parametrize("seam", ["record_writes", "place_file"])
@pytest.mark.parametrize("kill_at", [1, 2])
def test_a_kill_while_setting_aside_is_undone_by_the_resume(
    tmp_path: Path, session: Path, monkeypatch, seam, kill_at
) -> None:
    repo = _dirty_checkout(tmp_path / "repo")
    before = _state(repo)
    window = open_window(session, "test", "killed")
    monkeypatch.setattr(change, seam, _counted(getattr(change, seam), kill_at))
    try:
        window.set_aside_uncommitted(checkout_of(repo))
        window.land(repo, _OVERLAPPING, "candidate")
    except _Kill:
        pass
    else:
        pytest.fail("the seam was not reached")
    monkeypatch.undo()

    assert all(isinstance(outcome, Undone) for outcome in _resume(session))
    assert _state(repo) == before
    assert open_windows(session) == ()


def test_a_kept_change_is_committed_without_the_work_set_aside_which_then_goes_back_on_top(
    tmp_path: Path, session: Path
) -> None:
    repo = _dirty_checkout(tmp_path / "repo")
    before = _state(repo)
    head = _git(repo, "rev-parse", "HEAD").strip()
    window = open_window(session, "test", "kept")
    window.set_aside_uncommitted(checkout_of(repo))
    window.land(repo, _OVERLAPPING, "candidate")
    assert (repo / "mod.py").read_text(encoding="utf-8") == _FILES["mod.py"].replace("two", "TWO")

    committed = window.commit(checkout_of(repo), "hyperloom: keep")
    window.accept()

    assert committed.left_out == ("pkg/built.so",)
    assert _git(repo, "rev-parse", "HEAD^").strip() == head
    assert _git(repo, "show", "--name-only", "--format=", "HEAD").split() == ["mod.py"]
    assert _git(repo, "show", "HEAD:mod.py") == _FILES["mod.py"].replace("two", "TWO")
    assert (repo / "mod.py").read_text(encoding="utf-8") == "zero\none\nTWO\nthree\nfour\nfive\nsix\n"
    kept = _state(repo)
    for name in ("pkg/keep.py", "notes.md", "drafts/idea.py", "pkg/mine.so", "vendored/lib.py"):
        assert kept[name] == before[name]
    assert "run.sh" not in kept
    assert _git(repo, "status", "--porcelain=v1").splitlines() == [
        " M mod.py",
        "M  pkg/keep.py",
        " D run.sh",
        "?? drafts/",
        "?? notes.md",
        "?? vendored/",
    ]
    assert window.record.phase is Phase.ACCEPTED
    assert _resume(session) == []


def test_a_kept_commit_taken_back_leaves_what_was_staged_for_its_files_staged(tmp_path: Path, session: Path) -> None:
    repo = _dirty_checkout(tmp_path / "repo")
    _git(repo, "add", "mod.py")
    before = _state(repo)
    window = open_window(session, "test", "staged")
    window.set_aside_uncommitted(checkout_of(repo))
    window.land(repo, _OVERLAPPING, "candidate")
    window.commit(checkout_of(repo), "hyperloom: keep")
    assert _state(repo)["git"][2] != before["git"][2]

    (undone,) = _resume(session)

    assert isinstance(undone, Undone)
    assert _state(repo) == before


def test_work_that_does_not_merge_with_the_kept_change_leaves_the_window_owed(tmp_path: Path, session: Path) -> None:
    repo = _dirty_checkout(tmp_path / "repo")
    (repo / "mod.py").write_text(_FILES["mod.py"].replace("two", "2"), encoding="utf-8")
    before = _state(repo)
    window = open_window(session, "test", "conflict")
    window.set_aside_uncommitted(checkout_of(repo))
    window.land(repo, _OVERLAPPING, "candidate")
    window.commit(checkout_of(repo), "hyperloom: keep")

    with pytest.raises(OSError, match="does not merge with the kept change") as refused:
        window.accept()

    kept_copy = next(
        window.directory / write.pre_copy for write in ledger.load_writes(window.directory) if write.path == "mod.py"
    )
    assert str(repo / "mod.py") in str(refused.value) and str(kept_copy) in str(refused.value)
    assert kept_copy.read_text(encoding="utf-8") == _FILES["mod.py"].replace("two", "2")
    assert "<<<<<<<" not in (repo / "mod.py").read_text(encoding="utf-8")
    assert [record.id for record in open_windows(session)] == [window.id]

    assert all(isinstance(outcome, Undone) for outcome in _resume(session))
    assert _state(repo) == before


def test_a_kill_while_giving_work_back_is_undone_by_the_resume(tmp_path: Path, session: Path, monkeypatch) -> None:
    repo = _dirty_checkout(tmp_path / "repo")
    before = _state(repo)
    window = open_window(session, "test", "killed")
    window.set_aside_uncommitted(checkout_of(repo))
    window.land(repo, _OVERLAPPING, "candidate")
    window.commit(checkout_of(repo), "hyperloom: keep")
    monkeypatch.setattr(change, "restore_file", _counted(change.restore_file, 3))
    with pytest.raises(_Kill):
        window.accept()
    monkeypatch.undo()

    assert all(isinstance(outcome, Undone) for outcome in _resume(session))
    assert _state(repo) == before


#: Changes the file the operator of :func:`_dirty_checkout` staged an edit of, as a patch for ``pkg`` names it.
_KEEP_BELOW = """diff --git a/keep.py b/keep.py
--- a/keep.py
+++ b/keep.py
@@ -1 +1 @@
-KEEP = 1
+KEEP = 3
"""


def _directory_replaced_by_a_file(root: Path) -> Path:
    """A checkout whose operator replaced a tracked directory by a file and left both uncommitted."""
    _dirty_checkout(root)
    shutil.rmtree(root / "pkg" / "old")
    (root / "pkg" / "old").write_text("a file now\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("patch", [_OVERLAPPING, _OVERLAPPING.replace("pkg/built.so", "pkg/old/built.so")])
def test_a_directory_the_operator_replaced_by_a_file_is_set_aside_and_comes_back(
    tmp_path: Path, session: Path, patch: str
) -> None:
    repo = _directory_replaced_by_a_file(tmp_path / "repo")
    before = _state(repo)
    stashed = tmp_path / "stashed"
    shutil.copytree(repo, stashed, symlinks=True)
    _git(stashed, "stash", "push", "-q", "-u")
    window = open_window(session, "test", "swap")

    window.set_aside_uncommitted(checkout_of(repo))

    assert _files(repo) == _files(stashed)
    window.land(repo, patch, "candidate")
    assert isinstance(window.undo(), Undone)
    assert _state(repo) == before


def test_a_keep_gives_back_the_file_the_operator_put_where_a_directory_was(tmp_path: Path, session: Path) -> None:
    repo = _directory_replaced_by_a_file(tmp_path / "repo")
    before = _state(repo)
    window = open_window(session, "test", "swap kept")
    window.set_aside_uncommitted(checkout_of(repo))
    window.land(repo, _OVERLAPPING, "candidate")

    window.commit(checkout_of(repo), "hyperloom: keep")
    window.accept()

    kept = _state(repo)
    assert kept["pkg/old"] == before["pkg/old"] and "pkg/old/gone.py" not in kept
    assert _git(repo, "show", "--name-only", "--format=", "HEAD").split() == ["mod.py"]


@pytest.mark.parametrize("resumed", [False, True], ids=["by its own process", "by the resume"])
def test_work_set_aside_at_the_top_survives_a_change_to_the_same_file_landed_below_it(
    tmp_path: Path, session: Path, resumed: bool
) -> None:
    repo = _dirty_checkout(tmp_path / "repo")
    before = _state(repo)
    window = open_window(session, "test", "below")
    window.set_aside_uncommitted(checkout_of(repo))
    window.land(repo / "pkg", _KEEP_BELOW, "candidate")
    assert (repo / "pkg" / "keep.py").read_text(encoding="utf-8") == "KEEP = 3\n"

    undone = _resume(session)[0] if resumed else window.undo()

    assert isinstance(undone, Undone) and undone.replaced == () and undone.kept_aside == ()
    assert _state(repo) == before


@pytest.mark.parametrize("below", ["", "pkg"], ids=["at the top", "below the top"])
@pytest.mark.parametrize("kill_at", range(2, 7))
def test_an_undo_cut_short_among_work_set_aside_is_finished_by_the_resume(
    tmp_path: Path, session: Path, monkeypatch, below: str, kill_at: int
) -> None:
    repo = _dirty_checkout(tmp_path / "repo")
    before = _state(repo)
    window = open_window(session, "test", "killed")
    window.set_aside_uncommitted(checkout_of(repo))
    window.land(repo / below, _KEEP_BELOW if below else _OVERLAPPING, "candidate")
    monkeypatch.setattr(change, "restore_file", _counted(change.restore_file, kill_at))
    with pytest.raises(_Kill):
        window.undo()
    monkeypatch.undo()

    (undone,) = _resume(session)

    assert isinstance(undone, Undone) and undone.replaced == () and undone.kept_aside == ()
    assert _state(repo) == before


@pytest.mark.parametrize("below", ["", "pkg"], ids=["at the top", "below the top"])
def test_work_set_aside_in_a_tree_that_was_replaced_stays_in_the_window(tmp_path: Path, session: Path, below) -> None:
    repo = _dirty_checkout(tmp_path / "repo")
    patch = _CANDIDATE.split("diff --git a/new/")[0] if not below else _BUILT_ONLY.replace("pkg/built.so", "made.py")
    patch = patch + ("" if below else _BUILT_ONLY)
    window = open_window(session, "test", "replaced")
    window.set_aside_uncommitted(checkout_of(repo))
    window.land(repo / below, patch, "candidate")
    pristine = tmp_path / "pristine"
    _git(tmp_path, "clone", "-q", str(repo), str(pristine))
    shutil.rmtree(repo)
    pristine.rename(repo)
    if below:
        (repo / "pkg" / "made.py").write_text("another build made this\n", encoding="utf-8")
    else:
        (repo / "mod.py").write_text("another version\n", encoding="utf-8")
    replacement = _state(repo)

    (undone,) = _resume(session)

    assert isinstance(undone, Undone) and undone.replaced == (str(repo / below).rstrip("/"),)
    assert sorted(Path(path).name for path in undone.kept_aside) == [
        "idea.py",
        "keep.py",
        "mod.py",
        "notes.md",
        "run.sh",
    ]
    assert _state(repo) == replacement
    kept = {write.path: window.directory / write.pre_copy for write in ledger.load_writes(window.directory)}
    assert kept["notes.md"].read_text(encoding="utf-8") == "mine\n"


def test_a_file_found_holding_what_the_change_needs_is_committed_with_it_and_left_by_an_undo(
    repo: Path, session: Path
) -> None:
    (repo / "mod.py").write_text("one\nTWO\nthree\nfour\nfive\n", encoding="utf-8")
    found = _state(repo)
    window = open_window(session, "test", "found")
    assert isinstance(window.land(repo, _CANDIDATE.split("diff --git a/new/")[0], "candidate"), Present)

    claimed = window.claim(repo, ["mod.py"], "candidate")

    assert [(write.path, write.landing, write.pre == write.post) for write in claimed.files] == [
        ("mod.py", change.FOUND, True)
    ]
    assert _state(repo) == found
    assert [write.path for write in window.written(repo)] == ["mod.py"]
    kept = window.commit(checkout_of(repo), "KEEP found")
    assert _git(repo, "show", "--format=", "--name-only", kept.commit).split() == ["mod.py"]

    (undone,) = _resume(session)

    assert isinstance(undone, Undone) and undone.restored == () and undone.replaced == ()
    assert _state(repo) == found


def test_a_file_the_window_only_found_is_no_evidence_that_the_tree_is_the_one_it_wrote(
    session: Path, tmp_path: Path
) -> None:
    tree = _fill(tmp_path / "tree")
    window = open_window(session, "test", "found")
    window.claim(tree, ["pkg/keep.py"], "held")
    window.land(tree, _CANDIDATE, "candidate")
    shutil.rmtree(tree)
    _fill(tree)
    (tree / "mod.py").write_text("another version\n", encoding="utf-8")
    replacement = _files(tree)

    (undone,) = _resume(session)

    assert isinstance(undone, Undone) and undone.replaced == (str(tree),)
    assert _files(tree) == replacement
