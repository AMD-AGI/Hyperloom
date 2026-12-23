# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for ``hyperloom_common.unified_diff``."""

from __future__ import annotations

from hyperloom_common.unified_diff import strip_diff_path, touched_paths


def test_touched_paths_with_and_without_git_header() -> None:
    patch = (
        "diff --git a/src/foo.py b/src/foo.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/src/foo.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def added():\n"
        "+    return 1\n"
        " context line\n"
        "-removed line\n"
    )
    assert touched_paths(patch) == ["src/foo.py"]
    assert touched_paths("--- a/x.py\n+++ b/x.py\n@@\n+line\n") == ["x.py"]
    assert touched_paths("random preamble\nnothing here\n") == []


def test_a_deletion_is_touched_by_its_old_path() -> None:
    patch = (
        "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\n--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
    )
    assert touched_paths(patch) == ["gone.py"]


def test_sections_without_a_header_pair_are_named_by_their_git_header() -> None:
    patch = (
        "diff --git a/lib.so b/lib.so\n"
        "index 111..222 100644\n"
        "Binary files a/lib.so and b/lib.so differ\n"
        "diff --git a/old.py b/new.py\n"
        "similarity index 100%\n"
        "rename from old.py\n"
        "rename to new.py\n"
        "diff --git a/run.sh b/run.sh\n"
        "old mode 100644\n"
        "new mode 100755\n"
    )
    assert touched_paths(patch) == ["lib.so", "new.py", "run.sh"]


def test_a_rename_with_a_hunk_is_touched_by_its_new_path() -> None:
    patch = "diff --git a/old.py b/new.py\n--- a/old.py\n+++ b/new.py\n@@ -1 +1 @@\n-a\n+b\n"
    assert touched_paths(patch) == ["new.py"]


def test_touched_paths_dedups_in_diff_order() -> None:
    diff = "diff --git a/x.py b/x.py\ndiff --git a/y.c b/y.c\ndiff --git a/x.py b/x.py\n"
    assert touched_paths(diff) == ["x.py", "y.c"]
    assert touched_paths("") == []


def test_strip_diff_path_variants() -> None:
    assert strip_diff_path("a/src/foo.py\t2024") == "src/foo.py"
    assert strip_diff_path(" b/src/foo.py \t2024-01-01 00:00") == "src/foo.py"
    assert strip_diff_path("/dev/null") == "/dev/null"
    assert strip_diff_path("plain/path.py") == "plain/path.py"
