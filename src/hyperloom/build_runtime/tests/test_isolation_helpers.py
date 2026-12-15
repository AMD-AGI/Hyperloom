# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The targeted build's isolation helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest


def test_framework_isolation_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.build_runtime import isolation

    repo_url = "https://github.com/sgl-project/sglang.git"
    assert isolation._repo_cache_dir(repo_url, tmp_path).name == "https---github-com-sgl-project-sglang-git"
    assert isolation.checkout_ref("PR:42") == "refs/pull/42/head"
    assert isolation.checkout_ref("main") == "main"

    usage = SimpleNamespace(free=2 * 1024**3)
    monkeypatch.setattr(isolation.shutil, "disk_usage", lambda _p: usage)
    monkeypatch.setattr(isolation, "DISK_MIN_GB", 1.0)
    isolation.disk_preflight(tmp_path / "ok", n_candidates=1, per_candidate_gb=0.5)
    with pytest.raises(isolation.DiskPreflightError, match="insufficient disk"):
        isolation.disk_preflight(tmp_path / "bad", n_candidates=3, per_candidate_gb=1.0)

    git_calls: list[tuple[list[str], Path | None]] = []
    monkeypatch.setattr(isolation, "_run_git", lambda args, cwd=None, timeout_sec=1800: git_calls.append((args, cwd)))
    repo_dir = isolation.prepare_repo_cache(repo_url, tmp_path)
    assert git_calls[-1][0][:3] == ["git", "clone", "--mirror"]
    repo_dir.mkdir(parents=True, exist_ok=True)
    assert isolation.prepare_repo_cache(repo_url, tmp_path) == repo_dir
    assert git_calls[-1][0] == ["git", "fetch", "--all", "--tags", "--prune"]

    isolation._fetch_ref(repo_dir, "main")
    assert git_calls[-1][0] == ["git", "fetch", "--all", "--tags", "--prune"]
    isolation._fetch_ref(repo_dir, "PR:42")
    assert "refs/pull/42/head:refs/pull/42/head" in git_calls[-1][0]


def test_a_ref_s_workspace_is_named_by_its_slug() -> None:
    from hyperloom.build_runtime import isolation

    assert isolation._slug("feature/Foo@1") == "feature-foo-1"
    assert isolation._slug("PR:123") == "pr-123"
    assert isolation._slug("release/v0.8.x") == "release-v0.8.x"
    assert isolation._slug("!!!") == "candidate"
