# SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for resolving the ref a targeted build names."""

from __future__ import annotations

from hyperloom.build_runtime.build_actions import resolve_build_ref


def test_resolve_github_pr_url():
    repo, ref, pr_url = resolve_build_ref(
        "https://github.com/ROCm/aiter/pull/42",
        "https://github.com/ROCm/aiter",
    )
    assert repo == "https://github.com/ROCm/aiter"
    assert ref == "PR:42"
    assert pr_url == "https://github.com/ROCm/aiter/pull/42"


def test_resolve_github_pr_url_ignores_default_repo():
    repo, ref, _ = resolve_build_ref(
        "https://github.com/sgl-project/sglang/pull/7",
        "https://github.com/ROCm/aiter",
    )
    assert repo == "https://github.com/sgl-project/sglang"
    assert ref == "PR:7"


def test_resolve_bare_pr_ref_uses_default_repo():
    repo, ref, pr_url = resolve_build_ref("PR:123", "https://github.com/ROCm/aiter")
    assert repo == "https://github.com/ROCm/aiter"
    assert ref == "PR:123"
    assert pr_url == ""


def test_resolve_plain_tag():
    repo, ref, pr_url = resolve_build_ref("v0.4.0", "https://github.com/ROCm/aiter")
    assert repo == "https://github.com/ROCm/aiter"
    assert ref == "v0.4.0"
    assert pr_url == ""


def test_resolve_non_pr_url_skipped():
    repo, ref, pr_url = resolve_build_ref("https://example.com/foo", "https://github.com/ROCm/aiter")
    assert repo == ""
    assert ref == ""
    assert pr_url == ""


def test_resolve_empty_candidate_skipped():
    assert resolve_build_ref("", "https://github.com/ROCm/aiter") == ("", "", "")


# An issue is a discussion thread, not a branch.


def test_resolve_bare_issue_ref_falls_back_to_autoselect():
    repo, ref, pr_url = resolve_build_ref("issue:41292", "https://github.com/ROCm/aiter")
    assert repo == "https://github.com/ROCm/aiter"
    assert ref == "", "an issue number is not a checkoutable git ref"
    assert pr_url == ""


def test_resolve_plural_issues_ref_also_handled():
    _repo, ref, _pr = resolve_build_ref("issues:41292", "https://github.com/ROCm/aiter")
    assert ref == ""


def test_resolve_github_issue_url_keeps_repo_and_provenance():
    url = "https://github.com/vllm-project/vllm/issues/41292"
    repo, ref, pr_url = resolve_build_ref(url, "https://github.com/ROCm/aiter")
    assert repo == "https://github.com/vllm-project/vllm"
    assert ref == ""
    assert pr_url == url, "the citation is kept for the audit trail"


def test_resolve_pr_still_wins_over_issue_shapes():
    """A PR remains checkoutable; the issue branch must not shadow it."""
    _repo, ref, _pr = resolve_build_ref(
        "https://github.com/vllm-project/vllm/pull/33291",
        "https://github.com/ROCm/aiter",
    )
    assert ref == "PR:33291"
