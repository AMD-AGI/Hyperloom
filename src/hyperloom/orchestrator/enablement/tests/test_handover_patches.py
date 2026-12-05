# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kept patches sorted into per-component stacks relative to each upstream repository."""

from __future__ import annotations

import pytest

from hyperloom.orchestrator.enablement.handover.patches import NamedPatch, sort_patches


def _section(path: str, new_path: str | None = None) -> str:
    new_path = new_path or path
    return (
        f"diff --git a/{path} b/{new_path}\n"
        "index 1111111..2222222 100644\n"
        f"--- a/{path}\n"
        f"+++ b/{new_path}\n"
        "@@ -1 +1 @@\n"
        "-old = 'a/srt/keep.py'\n"
        "+new = 'b/srt/keep.py'\n"
    )


def _sorted(text: str, package_dir: str = ""):
    return sort_patches([NamedPatch("fix.patch", text)], package_dir)


@pytest.mark.parametrize(
    ("path", "package_dir", "component", "upstream"),
    [
        ("python/sglang/srt/server_args.py", "", "sglang", "python/sglang/srt/server_args.py"),
        ("sglang/srt/server_args.py", "dist-packages", "sglang", "python/sglang/srt/server_args.py"),
        ("srt/server_args.py", "sglang", "sglang", "python/sglang/srt/server_args.py"),
        ("vllm/model_executor/models/registry.py", "dist-packages", "vllm", "vllm/model_executor/models/registry.py"),
        ("model_executor/models/registry.py", "vllm", "vllm", "vllm/model_executor/models/registry.py"),
        ("aiter/ops/attention.py", "", "aiter", "aiter/ops/attention.py"),
    ],
)
def test_a_path_is_renamed_to_its_upstream_from_any_base(path, package_dir, component, upstream):
    found = _sorted(_section(path), package_dir)

    assert found.unsorted == ()
    assert list(found.stacks) == [component]
    assert found.stacks[component][0].text == _section(upstream)


def test_a_hunk_line_that_reads_like_a_path_header_is_left_alone():
    hunk = "@@ -1,2 +1,2 @@\n--- a/srt/x.py\n+++ b/srt/x.py\n"

    found = _sorted(_section("srt/x.py") + hunk, "sglang")

    assert found.stacks["sglang"][0].text == _section("python/sglang/srt/x.py") + hunk


def test_a_new_file_and_a_rename_keep_their_git_headers():
    created = "diff --git a/srt/new.py b/srt/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/srt/new.py\n@@ -0,0 +1 @@\n+x\n"
    renamed = "diff --git a/srt/a.py b/srt/b.py\nsimilarity index 100%\nrename from srt/a.py\nrename to srt/b.py\n"

    text = _sorted(created + renamed, "sglang").stacks["sglang"][0].text

    assert "--- /dev/null\n+++ b/python/sglang/srt/new.py\n" in text
    assert "rename from python/sglang/srt/a.py\nrename to python/sglang/srt/b.py\n" in text


def test_files_of_the_specialist_workspace_are_left_out_of_a_component_patch():
    text = (
        "From 1234 Mon Sep 17 00:00:00 2001\nSubject: fix\n\n"
        + _section("specialist_done.json")
        + _section("python/sglang/srt/a.py")
        + _section("scratch/test_repro.py")
    )

    found = _sorted(text)

    assert found.unsorted == ()
    assert found.stacks["sglang"][0].text == _section("python/sglang/srt/a.py")


@pytest.mark.parametrize(
    "text",
    [
        _section("docs/index.md"),
        _section("python/sglang/srt/a.py") + _section("vllm/engine.py"),
        _section("vllm/_C.so"),
        "diff --git a/python/sglang/logo.png b/python/sglang/logo.png\nGIT binary patch\nliteral 0\n",
        _section("../outside/python/sglang/a.py"),
        "not a patch\n",
    ],
    ids=["outside-every-layout", "two-components", "compiled-file", "binary", "escapes-the-tree", "no-diff"],
)
def test_a_patch_no_single_component_holds_is_not_sorted(text):
    found = _sorted(text)

    assert found.stacks == {}
    assert found.unsorted == ("fix.patch",)


BINARY = "diff --git a/{0} b/{0}\nindex 1111111..2222222 100644\nGIT binary patch\nliteral 0\n"


@pytest.mark.parametrize(
    ("carried", "section"),
    [
        ("python/sglang/srt/a.py", BINARY.format("python/sglang/srt/logo.png")),
        ("vllm/a.py", _section("vllm/_C.so")),
        ("python/sglang/srt/a.py", _section("python/sglang/srt/b.py", "scripts/b.py")),
        ("python/sglang/srt/a.py", _section("python/sglang/srt/b.py", "vllm/b.py")),
        ("python/sglang/srt/a.py", "diff --git a/python/sglang/srt/b c.py b/python/sglang/srt/b c.py\n"),
    ],
    ids=["binary", "compiled-file", "renamed-out-of-the-layout", "renamed-into-another-component", "unread-header"],
)
def test_a_patch_with_a_change_to_its_component_it_cannot_carry_is_not_sorted(carried, section):
    found = _sorted(_section(carried) + section)

    assert found.stacks == {}
    assert found.unsorted == ("fix.patch",)


def test_a_binary_file_of_the_specialist_workspace_is_left_out_like_any_other():
    found = _sorted(_section("python/sglang/srt/a.py") + BINARY.format("scratch/plot.png"))

    assert found.unsorted == ()
    assert found.stacks["sglang"][0].text == _section("python/sglang/srt/a.py")


def test_each_component_keeps_its_patches_in_the_order_they_were_applied():
    patches = [
        NamedPatch("0001.patch", _section("python/sglang/srt/a.py")),
        NamedPatch("0002.patch", _section("aiter/ops/b.py")),
        NamedPatch("0003.patch", _section("docs/index.md")),
        NamedPatch("0004.patch", _section("python/sglang/srt/c.py")),
    ]

    found = sort_patches(patches)

    assert [patch.name for patch in found.stacks["sglang"]] == ["0001.patch", "0004.patch"]
    assert [patch.name for patch in found.stacks["aiter"]] == ["0002.patch"]
    assert found.unsorted == ("0003.patch",)
