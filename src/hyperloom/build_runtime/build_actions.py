# SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Typed data model for targeted (compiled-component) builds."""

from __future__ import annotations

import re as _re
from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class TargetedBuildAction:
    """One compiled-component build the enablement loop may run."""

    framework: str
    component: str
    capability: str
    reason: str = ""
    repo_url: str = ""
    ref: str = ""
    gpu_arch: str = ""
    attempt_root: str = ""
    source_pr_url: str = ""


@dataclass(frozen=True)
class BuildResult:
    """Outcome of one :class:`TargetedBuildAction`."""

    ok: bool
    attempt_root: str = ""
    build_probes: tuple[str, ...] = ()
    installed_versions: Mapping[str, str] = field(default_factory=dict)
    build_log_path: str = ""
    error: str = ""
    failure_class: str = "ok"
    failure_summary: str = ""


_GITHUB_PR_RE = _re.compile(r"https?://github\.com/([^/]+/[^/]+)/pull/(\d+)", _re.IGNORECASE)
_PR_REF_RE = _re.compile(r"^PR:(\d+)$")
# An issue is a discussion thread, not a branch: GitHub publishes ``refs/pull/{n}/head`` for pull requests but nothing
# checkoutable for issues.
_GITHUB_ISSUE_RE = _re.compile(r"https?://github\.com/([^/]+/[^/]+)/issues/(\d+)", _re.IGNORECASE)
_ISSUE_REF_RE = _re.compile(r"^issues?:(\d+)$", _re.IGNORECASE)


def resolve_build_ref(candidate: str, default_repo_url: str) -> tuple[str, str, str]:
    """Resolve the ref or PR URL a build names to ``(repo_url, ref, source_pr_url)``."""
    s = candidate.strip()
    if not s:
        return ("", "", "")

    m = _GITHUB_PR_RE.match(s)
    if m:
        slug, number = m.group(1), m.group(2)
        repo_url = f"https://github.com/{slug}"
        return (repo_url, f"PR:{number}", s)

    if _PR_REF_RE.match(s):
        number = s.split(":", 1)[1]
        return (default_repo_url, f"PR:{number}", "")

    m = _GITHUB_ISSUE_RE.match(s)
    if m:
        slug = m.group(1)
        return (f"https://github.com/{slug}", "", s)

    if _ISSUE_REF_RE.match(s):
        return (default_repo_url, "", "")

    if "://" in s or s.startswith("git@"):
        return ("", "", "")

    return (default_repo_url, s, "")


__all__ = [
    "BuildResult",
    "TargetedBuildAction",
    "resolve_build_ref",
]
