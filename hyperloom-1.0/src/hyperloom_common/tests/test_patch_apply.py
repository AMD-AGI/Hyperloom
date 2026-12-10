# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom_common.patch_apply``: what a patch would change, computed on copies with real git and GNU ``patch``."""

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


@pytest.mark.parametrize("compute", [compute_change, compute_fuzzy])
def test_a_rewritten_file_keeps_its_permissions(tree, scratch, compute):
    (tree / "pkg" / "mod.py").chmod(0o600)

    change = compute(tree, _EDIT, scratch)

    assert isinstance(change, Change)
    assert stat.S_IMODE(change.files[0].post.stat().st_mode) == 0o600


def test_text_before_the_first_file_header_is_skipped(tree, scratch):
    mailed = (
        "From 0123456789abcdef Mon Sep 17 00:00:00 2001\n"
        "Subject: [PATCH] rename line sixteen\n\n"
        "Target: pkg/mod.py, see ../notes and /abs/olute for why.\n---\n pkg/mod.py | 2 +-\n\n"
    ) + _EDIT

    for compute in (compute_change, compute_fuzzy):
        assert _images(compute(tree, mailed, scratch / compute.__name__)) == {"pkg/mod.py": (_BODY, _EDITED)}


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
