# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A change window on real trees: what it writes, what a KEEP commits, and that an undo -- by the process that opened
the window or, after a kill at any point, by one that did not -- leaves the tree, the index and HEAD as found."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from hyperloom.orchestrator.delivery import ledger
from hyperloom.orchestrator.delivery.change import (
    INSTALLED,
    LANDED_STRICT,
    Committed,
    Phase,
    Undone,
    Unsettled,
    Written,
    open_window,
    open_windows,
    reopen_window,
)
from hyperloom.orchestrator.delivery.checkout import checkout_of
from hyperloom.orchestrator.tests._git_trees import fill, tree_state as _state
from hyperloom.orchestrator.tests._git_trees import git as _git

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


def test_a_window_whose_files_head_holds_already_makes_no_commit(repo: Path, session: Path) -> None:
    head = _git(repo, "rev-parse", "HEAD").strip()
    window = open_window(session, "test", "ignored")
    window.land(repo, _BUILT_ONLY, "ignored only")

    assert window.commit(checkout_of(repo), "hyperloom: keep") == Committed("", ("pkg/built.so",))
    assert _git(repo, "rev-parse", "HEAD").strip() == head
    assert window.record.phase is Phase.OPEN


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
