# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom_common.patch_apply``: what a patch would change, computed on copies with real git and GNU ``patch``.

Every case reads a tree and asserts the tree is as it was; the change is read from its two images in scratch.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from hyperloom_common.git_safety import GitUnavailable
from hyperloom_common.patch_apply import (
    STRIP_LEVELS,
    Change,
    Refusal,
    Refused,
    already_applied,
    compute_change,
    compute_fuzzy,
    named_files,
    stage_named_files,
)

_BODY = "".join(f"line {n}\n" for n in range(1, 31))
_EDIT = """\
diff --git a/pkg/mod.py b/pkg/mod.py
index 1111111..2222222 100644
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -13,7 +13,7 @@
 line 13
 line 14
 line 15
-line 16
+line sixteen
 line 17
 line 18
 line 19
"""
_EDITED = _BODY.replace("line 16\n", "line sixteen\n")


def _state(root: Path) -> dict[str, tuple[str, int, int]]:
    """Every entry below ``root``: what it holds, its mode and its modification time."""
    entries = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            held = os.readlink(path)
        elif stat.S_ISDIR(info.st_mode):
            held = "/"
        else:
            held = hashlib.sha256(path.read_bytes()).hexdigest()
        entries[path.relative_to(root).as_posix()] = (held, info.st_mode, info.st_mtime_ns)
    return entries


@pytest.fixture
def tree(tmp_path) -> Path:
    """A plain tree, ``pkg/mod.py`` of thirty lines, beside the scratch directory the cases use."""
    root = tmp_path / "tree"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text(_BODY, encoding="utf-8")
    return root


@pytest.fixture
def scratch(tmp_path) -> Path:
    return tmp_path / "scratch"


def _images(change: Change | Refused) -> dict[str, tuple[str | None, str | None]]:
    assert isinstance(change, Change), change
    return {
        item.path: (
            None if item.pre is None else item.pre.read_text(encoding="utf-8"),
            None if item.post is None else item.post.read_text(encoding="utf-8"),
        )
        for item in change.files
    }


def test_an_exact_patch_gives_both_images_of_the_file_it_changes_and_writes_nothing_but_scratch(
    tmp_path, tree, scratch
):
    before = _state(tree)

    change = compute_change(tree, _EDIT, scratch)

    assert isinstance(change, Change) and change.level == 1
    assert _images(change) == {"pkg/mod.py": (_BODY, _EDITED)}
    assert all(scratch in item.pre.parents and scratch in item.post.parents for item in change.files)
    assert _state(tree) == before
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["scratch", "tree"]


def test_a_patch_whose_lines_moved_applies_where_they_are_now(tree, scratch):
    (tree / "pkg" / "mod.py").write_text("added above\n" * 4 + _BODY, encoding="utf-8")

    assert _images(compute_change(tree, _EDIT, scratch)) == {
        "pkg/mod.py": ("added above\n" * 4 + _BODY, "added above\n" * 4 + _EDITED)
    }


def test_one_changed_context_line_is_refused_strictly_and_lands_by_gnu_patch(tree, scratch):
    drifted = _BODY.replace("line 13\n", "line thirteen\n")
    (tree / "pkg" / "mod.py").write_text(drifted, encoding="utf-8")
    before = _state(tree)

    refused = compute_change(tree, _EDIT, scratch / "strict")
    landed = compute_fuzzy(tree, _EDIT, scratch / "fuzzy")

    assert isinstance(refused, Refused) and refused.reason is Refusal.DOES_NOT_APPLY
    assert refused.tried_levels == STRIP_LEVELS
    assert refused.detail.startswith("-p1: error: patch failed: pkg/mod.py:13")
    assert [line.split(":")[0] for line in refused.detail.splitlines() if line.startswith("-p")] == [
        f"-p{level}" for level in STRIP_LEVELS
    ]
    assert isinstance(landed, Change) and landed.level == 1
    assert _images(landed) == {"pkg/mod.py": (drifted, drifted.replace("line 16\n", "line sixteen\n"))}
    assert _state(tree) == before


def test_a_changed_line_the_patch_removes_is_refused_by_both(tree, scratch):
    (tree / "pkg" / "mod.py").write_text(_BODY.replace("line 16\n", "line 16 moved on\n"), encoding="utf-8")

    for compute in (compute_change, compute_fuzzy):
        refused = compute(tree, _EDIT, scratch / compute.__name__)
        assert isinstance(refused, Refused) and refused.reason is Refusal.DOES_NOT_APPLY
    assert not list(tree.rglob("*.rej")) and not list(tree.rglob("*.orig"))


def test_the_first_level_of_the_sweep_that_applies_is_the_patch_s(tree, scratch):
    """``a/pkg/mod.py`` is a file of this tree too; level 1 comes before level 0."""
    (tree / "a" / "pkg").mkdir(parents=True)
    (tree / "a" / "pkg" / "mod.py").write_text(_BODY, encoding="utf-8")
    assert STRIP_LEVELS == (1, 0, 2, 3, 4, 5, 6, 7, 8)

    first = compute_change(tree, _EDIT, scratch / "both")
    (tree / "pkg" / "mod.py").unlink()
    second = compute_change(tree, _EDIT.replace("b/pkg", "a/pkg"), scratch / "prefixed-only")

    assert isinstance(first, Change) and (first.level, [item.path for item in first.files]) == (1, ["pkg/mod.py"])
    assert isinstance(second, Change) and (second.level, [item.path for item in second.files]) == (0, ["a/pkg/mod.py"])


def test_an_upstream_patch_lands_in_an_installed_package_root_two_levels_down(tmp_path, scratch):
    """A wheel's root is the package directory, so a repository-relative path carries the package name above it."""
    root = tmp_path / "dist-packages" / "pkg"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "mod.py").write_text(_BODY, encoding="utf-8")

    change = compute_change(root, _EDIT.replace("pkg/mod.py", "pkg/sub/mod.py"), scratch)

    assert isinstance(change, Change) and change.level == 2
    assert _images(change) == {"sub/mod.py": (_BODY, _EDITED)}


def test_a_rename_removes_the_old_path_and_creates_the_new_one(tree, scratch):
    rename = """\
diff --git a/pkg/mod.py b/pkg/moved.py
similarity index 96%
rename from pkg/mod.py
rename to pkg/moved.py
--- a/pkg/mod.py
+++ b/pkg/moved.py
@@ -14,5 +14,5 @@
 line 14
 line 15
-line 16
+line sixteen
 line 17
 line 18
"""

    assert _images(compute_change(tree, rename, scratch)) == {
        "pkg/mod.py": (_BODY, None),
        "pkg/moved.py": (None, _EDITED),
    }


def test_a_deletion_leaves_no_new_image(tree, scratch):
    (tree / "pkg" / "gone.py").write_text("x = 1\n", encoding="utf-8")
    deletion = "--- a/pkg/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n"

    change = compute_change(tree, deletion, scratch)

    assert _images(change) == {"pkg/gone.py": ("x = 1\n", None)}
    assert (tree / "pkg" / "gone.py").exists()


@pytest.mark.parametrize(
    ("had", "old", "new", "has"),
    [(0o640, "100644", "100755", 0o750), (0o755, "100755", "100644", 0o644), (0o700, "100755", "100644", 0o600)],
)
def test_a_patch_of_the_mode_alone_changes_only_who_may_execute(tree, scratch, had, old, new, has):
    (tree / "pkg" / "mod.py").chmod(had)
    mode_only = f"diff --git a/pkg/mod.py b/pkg/mod.py\nold mode {old}\nnew mode {new}\n"

    change = compute_change(tree, mode_only, scratch)

    assert isinstance(change, Change) and [item.path for item in change.files] == ["pkg/mod.py"]
    assert stat.S_IMODE(change.files[0].post.stat().st_mode) == has
    assert change.files[0].post.read_bytes() == change.files[0].pre.read_bytes()
    assert stat.S_IMODE((tree / "pkg" / "mod.py").stat().st_mode) == had


@pytest.mark.parametrize("compute", [compute_change, compute_fuzzy])
def test_a_rewritten_file_keeps_its_permissions(tree, scratch, compute):
    (tree / "pkg" / "mod.py").chmod(0o600)

    change = compute(tree, _EDIT, scratch)

    assert isinstance(change, Change)
    assert stat.S_IMODE(change.files[0].post.stat().st_mode) == 0o600


def test_an_empty_new_file_and_an_executable_one_are_created(tree, scratch):
    creations = """\
diff --git a/pkg/empty.py b/pkg/empty.py
new file mode 100644
index 0000000..e69de29
diff --git a/tools/run.sh b/tools/run.sh
new file mode 100755
index 0000000..3333333
--- /dev/null
+++ b/tools/run.sh
@@ -0,0 +1,2 @@
+#!/bin/sh
+exit 0
"""

    change = compute_change(tree, creations, scratch)

    assert _images(change) == {"pkg/empty.py": (None, ""), "tools/run.sh": (None, "#!/bin/sh\nexit 0\n")}
    by_path = {item.path: item.post for item in change.files}
    assert by_path["tools/run.sh"].stat().st_mode & stat.S_IXUSR
    assert not by_path["pkg/empty.py"].stat().st_mode & stat.S_IXUSR
    assert not (tree / "tools").exists()


def test_text_before_the_first_file_header_is_skipped(tree, scratch):
    mailed = (
        "From 0123456789abcdef Mon Sep 17 00:00:00 2001\n"
        "Subject: [PATCH] rename line sixteen\n\n"
        "Target: pkg/mod.py, see ../notes and /abs/olute for why.\n---\n pkg/mod.py | 2 +-\n\n"
    ) + _EDIT

    for compute in (compute_change, compute_fuzzy):
        assert _images(compute(tree, mailed, scratch / compute.__name__)) == {"pkg/mod.py": (_BODY, _EDITED)}


def test_a_patch_without_its_final_newline_applies(tree, scratch):
    assert _images(compute_change(tree, _EDIT.rstrip("\n"), scratch)) == {"pkg/mod.py": (_BODY, _EDITED)}


def test_a_file_without_a_final_newline_gets_one_only_where_the_patch_says(tree, scratch):
    (tree / "pkg" / "tail.py").write_text("a = 1\nb = 2", encoding="utf-8")
    patch = (
        "--- a/pkg/tail.py\n+++ b/pkg/tail.py\n@@ -1,2 +1,2 @@\n-a = 1\n+a = 3\n b = 2\n\\ No newline at end of file\n"
    )

    assert _images(compute_change(tree, patch, scratch)) == {"pkg/tail.py": ("a = 1\nb = 2", "a = 3\nb = 2")}


@pytest.mark.parametrize(
    ("header", "reason"),
    [
        ("--- a/pkg/mod.py\n+++ b/../outside.py\n", Refusal.ESCAPES_TREE),
        ("--- a/pkg/mod.py\n+++ /etc/outside.py\n", Refusal.ESCAPES_TREE),
        ("--- a/pkg/../../outside.py\n+++ b/pkg/../../outside.py\n", Refusal.ESCAPES_TREE),
        ("--- /dev/null\n+++ b/.git/hooks/post-commit\n", Refusal.UNSUPPORTED),
        ("--- /dev/null\n+++ b/pkg/.GIT/config\n", Refusal.UNSUPPORTED),
    ],
)
@pytest.mark.parametrize("compute", [compute_change, compute_fuzzy])
def test_a_path_out_of_the_tree_or_into_a_repository_s_directory_is_the_patch_s_refusal(
    tmp_path, tree, scratch, compute, header, reason
):
    patch = header + "@@ -1,1 +1,1 @@\n-line 1\n+line one\n"

    refused = compute(tree, patch, scratch)

    assert isinstance(refused, Refused) and refused.reason is reason and refused.tried_levels == ()
    assert not already_applied(tree, patch, tmp_path / "present")
    assert not scratch.exists(), "nothing was staged for a patch no level makes safe"


@pytest.mark.parametrize(
    "entry",
    [
        "diff --git a/pkg/link.py b/pkg/link.py\nnew file mode 120000\nindex 0000000..4444444\n"
        "--- /dev/null\n+++ b/pkg/link.py\n@@ -0,0 +1 @@\n+/etc/passwd\n\\ No newline at end of file\n",
        "diff --git a/vendored b/vendored\nnew file mode 160000\nindex 0000000..5555555\n"
        "--- /dev/null\n+++ b/vendored\n@@ -0,0 +1 @@\n+Subproject commit 5555555555555555555555555555555555555555\n",
        "diff --git a/pkg/mod.py b/pkg/mod.py\nold mode 100644\nnew mode 120000\n",
    ],
    ids=["new-symlink", "gitlink", "file-to-symlink"],
)
def test_a_patch_that_makes_a_symbolic_link_or_a_nested_repository_is_refused(tree, scratch, entry):
    for compute in (compute_change, compute_fuzzy):
        refused = compute(tree, entry, scratch)
        assert isinstance(refused, Refused) and refused.reason is Refusal.UNSUPPORTED


@pytest.mark.parametrize("compute", [compute_change, compute_fuzzy])
def test_a_file_that_is_or_lies_beyond_a_symbolic_link_is_not_patched(tmp_path, tree, scratch, compute):
    outside = tmp_path / "outside"
    outside.mkdir()
    shutil.copy(tree / "pkg" / "mod.py", outside / "mod.py")
    (tree / "pkg" / "mod.py").unlink()
    (tree / "pkg" / "mod.py").symlink_to(outside / "mod.py")
    (tree / "linked").symlink_to(outside)

    through_file = compute(tree, _EDIT, scratch / "file")
    through_directory = compute(tree, _EDIT.replace("pkg/mod.py", "linked/mod.py"), scratch / "directory")

    for refused, said in (
        (through_file, "-p1: pkg/mod.py: a symbolic link"),
        (through_directory, "-p1: linked/mod.py: linked is a symbolic link"),
    ):
        assert isinstance(refused, Refused) and refused.reason is Refusal.DOES_NOT_APPLY
        assert said in refused.detail
    assert (outside / "mod.py").read_text(encoding="utf-8") == _BODY


@pytest.mark.parametrize("compute", [compute_change, compute_fuzzy])
def test_a_creation_never_replaces_a_file_that_is_there(tree, scratch, compute):
    """The level at which the new path is a file of the tree is refused; the sweep goes on to one where it is not."""
    creation = "--- /dev/null\n+++ b/pkg/mod.py\n@@ -0,0 +1 @@\n+replaced = True\n"

    change = compute(tree, creation, scratch)

    assert isinstance(change, Change) and change.level == 0
    assert [(item.path, item.pre) for item in change.files] == [("b/pkg/mod.py", None)]


def test_a_patch_that_names_no_file_is_unreadable(tree, scratch):
    for text in ("", "   \n", "just prose, no diff\n"):
        refused = compute_change(tree, text, scratch)
        assert isinstance(refused, Refused) and refused.reason is Refusal.UNREADABLE
        assert not already_applied(tree, text, scratch)


def test_an_enclosing_repository_decides_nothing_and_is_not_touched(tmp_path, tree, scratch):
    """Git run in a directory of a repository that does not track it reads a ``diff --git`` path from the repository's
    top, finds it outside the directory and skips it without a word; scratch lies inside that repository too."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"GIT_CONFIG_GLOBAL": "/dev/null"}

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", str(tmp_path), *args], env=env, capture_output=True, text=True, check=False)

    git("init", "-q")
    (tmp_path / "tracked.txt").write_text("tracked\n", encoding="utf-8")
    git("add", "tracked.txt")
    in_repository = subprocess.run(
        ["git", "apply"], cwd=tree, input=_EDIT, env=env, capture_output=True, text=True, check=False
    )
    assert in_repository.returncode == 0 and (tree / "pkg" / "mod.py").read_text(encoding="utf-8") == _BODY
    status, index = git("status", "--porcelain", "--ignored").stdout, (tmp_path / ".git" / "index").read_bytes()

    change = compute_change(tree, _EDIT, scratch)

    assert _images(change) == {"pkg/mod.py": (_BODY, _EDITED)}
    assert already_applied(change.files[0].post.parents[1], _EDIT, tmp_path / "present")
    shutil.rmtree(scratch)
    shutil.rmtree(tmp_path / "present")
    assert git("status", "--porcelain", "--ignored").stdout == status
    assert (tmp_path / ".git" / "index").read_bytes() == index


def test_a_relative_scratch_directory_is_this_process_s(tmp_path, tree, monkeypatch):
    monkeypatch.chdir(tmp_path)

    change = compute_change(Path("tree"), _EDIT, Path("scratch"))

    assert _images(change) == {"pkg/mod.py": (_BODY, _EDITED)}
    assert change.files[0].post.is_absolute()


def test_git_that_cannot_be_started_is_not_a_refusal_of_the_patch(tmp_path, tree, scratch, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "no-programs"))

    with pytest.raises(GitUnavailable, match="could not be started"):
        compute_change(tree, _EDIT, scratch / "change")
    with pytest.raises(GitUnavailable, match="could not be started"):
        already_applied(tree, _EDIT, scratch / "present")
    with pytest.raises(FileNotFoundError):
        compute_fuzzy(tree, _EDIT, scratch / "fuzzy")


class TestAlreadyApplied:
    def test_a_tree_that_holds_the_patch_reverses_at_any_offset_and_one_that_does_not_does_not(self, tree, scratch):
        target = tree / "pkg" / "mod.py"
        assert not already_applied(tree, _EDIT, scratch / "before")

        target.write_text(_EDITED, encoding="utf-8")
        before = _state(tree)
        assert already_applied(tree, _EDIT, scratch / "exact")
        refused = compute_change(tree, _EDIT, scratch / "again")
        assert isinstance(refused, Refused) and refused.reason is Refusal.DOES_NOT_APPLY

        target.write_text("added above\n" * 5 + _EDITED, encoding="utf-8")
        assert already_applied(tree, _EDIT, scratch / "offset")

        target.write_text(_EDITED.replace("line 17\n", "line seventeen\n"), encoding="utf-8")
        assert not already_applied(tree, _EDIT, scratch / "drifted")
        target.write_text(_EDITED, encoding="utf-8")
        os.utime(target, ns=(before["pkg/mod.py"][2],) * 2)
        assert _state(tree) == before

    def test_the_part_of_a_larger_patch_that_is_in_the_tree_is_present(self, tree, scratch):
        """A patch and one that contains it are both authored; applying the larger makes the smaller a no-op."""
        larger = _EDIT + "@@ -24,3 +24,3 @@\n line 24\n-line 25\n+line twenty-five\n line 26\n"
        change = compute_change(tree, larger, scratch / "larger")
        assert isinstance(change, Change)
        shutil.copy(change.files[0].post, tree / "pkg" / "mod.py")

        assert already_applied(tree, _EDIT, scratch / "part")
        assert already_applied(tree, larger, scratch / "whole")

    def test_a_patch_in_a_package_root_is_found_at_the_level_it_was_applied(self, tmp_path, scratch):
        root = tmp_path / "dist-packages" / "pkg"
        (root / "sub").mkdir(parents=True)
        (root / "sub" / "mod.py").write_text(_EDITED, encoding="utf-8")

        assert already_applied(root, _EDIT.replace("pkg/mod.py", "pkg/sub/mod.py"), scratch)

    def test_a_deletion_carried_out_is_present_and_one_not_yet_is_not(self, tree, scratch):
        deletion = "--- a/pkg/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n"
        assert already_applied(tree, deletion, scratch / "gone")

        (tree / "pkg" / "gone.py").write_text("x = 1\n", encoding="utf-8")

        assert not already_applied(tree, deletion, scratch / "still-there")

    def test_a_file_created_with_other_content_is_not_the_patch_s(self, tree, scratch):
        creation = "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1 @@\n+made = True\n"
        assert not already_applied(tree, creation, scratch / "absent")

        (tree / "pkg" / "new.py").write_text("made = False\n", encoding="utf-8")
        assert not already_applied(tree, creation, scratch / "other")

        (tree / "pkg" / "new.py").write_text("made = True\n", encoding="utf-8")
        assert already_applied(tree, creation, scratch / "same")

    def test_a_file_of_the_same_name_elsewhere_does_not_stand_for_a_deleted_one(self, tree, scratch):
        """Stripped to its bare name the deleted path matches an unrelated file; the reverse then only creates."""
        (tree / "mod.py").write_text("unrelated\n", encoding="utf-8")
        deletion = "--- a/src/deep/pkg/gone/mod.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n"

        assert already_applied(tree, deletion, scratch)


class TestFuzzy:
    def test_a_placeholder_index_line_does_not_make_an_edit_a_creation(self, tree, scratch):
        """GNU ``patch`` reads an all-zero old blob as "this file is new" and will not touch the one that is there."""
        authored = _EDIT.replace("index 1111111..2222222 100644", "index 0000000..2222222 100644")
        with_line = subprocess.run(
            ["patch", "-p1", "--dry-run"], cwd=tree, input=authored, capture_output=True, text=True, check=False
        )
        assert with_line.returncode != 0, "GNU patch took the placeholder line, so the case proves nothing"

        assert _images(compute_fuzzy(tree, authored, scratch)) == {"pkg/mod.py": (_BODY, _EDITED)}

    def test_a_real_creation_keeps_its_index_line(self, tree, scratch):
        creation = (
            "diff --git a/pkg/new.py b/pkg/new.py\nnew file mode 100644\nindex 0000000..3333333\n"
            "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1 @@\n+made = True\n"
        )

        assert _images(compute_fuzzy(tree, creation, scratch)) == {"pkg/new.py": (None, "made = True\n")}

    def test_a_patch_the_tree_holds_is_not_applied_a_second_time(self, tree, scratch):
        """Insertions repeat cleanly under fuzz; ``patch`` asks whether to reverse instead, and nobody answers."""
        insertion = "--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -15,2 +15,3 @@\n line 15\n+inserted\n line 16\n"
        (tree / "pkg" / "mod.py").write_text(_BODY.replace("line 15\n", "line 15\ninserted\n"), encoding="utf-8")

        refused = compute_fuzzy(tree, insertion, scratch)

        assert isinstance(refused, Refused) and refused.reason is Refusal.DOES_NOT_APPLY
        assert "previously applied" in refused.detail

    def test_rejects_and_backups_never_count_as_the_change(self, tree, scratch):
        two_hunks = _EDIT + "@@ -24,3 +24,3 @@\n line 24\n-line 250\n+line twenty-five\n line 26\n"

        refused = compute_fuzzy(tree, two_hunks, scratch)

        assert isinstance(refused, Refused) and refused.reason is Refusal.DOES_NOT_APPLY
        assert (tree / "pkg" / "mod.py").read_text(encoding="utf-8") == _BODY
        assert sorted(path.name for path in tree.rglob("*")) == ["mod.py", "pkg"]

    def test_a_refusal_quotes_the_hunks_that_were_rejected(self, tree, scratch):
        two_hunks = _EDIT + "@@ -24,3 +24,3 @@\n line 24\n-line 250\n+line twenty-five\n line 26\n"

        refused = compute_fuzzy(tree, two_hunks, scratch)

        assert isinstance(refused, Refused)
        level_one = refused.detail.split("-p1: ")[1].split("-p2: ")[0]
        assert "rejected hunks:" in level_one and "+line twenty-five" in level_one
        assert "+line sixteen" not in level_one.split("rejected hunks:")[1]


def test_staging_copies_the_files_a_patch_names_at_one_level_and_nothing_else(tree, scratch):
    (tree / "pkg" / "other.py").write_text("other\n", encoding="utf-8")
    before = _state(tree)

    assert stage_named_files(tree, _EDIT, 1, scratch / "one") is None
    assert stage_named_files(tree, _EDIT, 2, scratch / "two") is None

    assert _state(tree) == before
    assert [path.relative_to(scratch).as_posix() for path in sorted(scratch.rglob("*.py"))] == ["one/pkg/mod.py"]
    assert (scratch / "one" / "pkg" / "mod.py").read_text(encoding="utf-8") == _BODY
    assert (scratch / "two").is_dir()


def test_staging_refuses_a_link_at_its_level_and_a_patch_no_level_makes_safe(tmp_path, tree, scratch):
    outside = tmp_path / "outside.py"
    outside.write_text(_BODY, encoding="utf-8")
    (tree / "pkg" / "mod.py").unlink()
    (tree / "pkg" / "mod.py").symlink_to(outside)

    at_level = stage_named_files(tree, _EDIT, 1, scratch / "one")
    escaping = stage_named_files(tree, _EDIT.replace("b/pkg/mod.py", "b/../mod.py"), 1, scratch / "two")

    assert isinstance(at_level, Refused)
    assert (at_level.reason, at_level.tried_levels) == (Refusal.DOES_NOT_APPLY, (1,))
    assert "symbolic link" in at_level.detail
    assert isinstance(escaping, Refused) and escaping.reason is Refusal.ESCAPES_TREE
    assert not (scratch / "two").exists()


def test_the_files_a_patch_names_are_those_at_the_first_level_that_reaches_one(tmp_path: Path) -> None:
    package = tmp_path / "dist-packages" / "pkg"
    (package / "sub").mkdir(parents=True)
    (package / "sub" / "mod.py").write_text("one\n", encoding="utf-8")
    patch = (
        "diff --git a/pkg/sub/mod.py b/pkg/sub/mod.py\n--- a/pkg/sub/mod.py\n+++ b/pkg/sub/mod.py\n@@ -1 +1 @@\n-one\n+two\n"
        "diff --git a/pkg/sub/new.py b/pkg/sub/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/pkg/sub/new.py\n"
        "@@ -0,0 +1 @@\n+new\n"
    )

    assert named_files(package.parent, patch) == ("pkg/sub/mod.py",)
    assert named_files(package, patch) == ("sub/mod.py",)
    assert named_files(tmp_path / "elsewhere", patch) == ()
    assert named_files(package, patch.replace("b/pkg/sub/mod.py", "b/../mod.py")) == ()
