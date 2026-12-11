# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the ``framework_rewrite_specialist`` domain and its dispatch."""

from __future__ import annotations

from typing import Any


DOMAIN_KEY = "framework_rewrite_specialist"


# catalogue


# prompt


# phase routing


class _State:
    """Minimal SharedState stand-in for the domain router."""

    def __init__(self, framework: str, evidence: str = "", status: str = "") -> None:
        self.framework = framework
        self.last_framework_rewrite_evidence = evidence
        self.last_framework_rewrite_evidence_status = status


# dispatch payload


class _Tasks:
    """Record ``create_or_return_existing`` calls."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []

    async def create_or_return_existing(self, spec):
        """Record the dispatch and return a fresh-task sentinel."""
        self.created.append(vars(spec))
        from types import SimpleNamespace

        return SimpleNamespace(task_id=f"t-{len(self.created)}", state="queued"), False


class _GpuLanesStub:
    def framework_authoring_lanes_ttl(self, _params, *, base_ttl_sec: int) -> tuple[list[str], int]:
        return [], base_ttl_sec


class _SpecialistDispatchStub:
    async def warm_specialist_params(self, _params) -> None:
        return None


# scriptable source-root registration


def test_publishing_never_overrides_an_operator_value(monkeypatch, tmp_path):
    """An explicitly exported checkout wins; Hyperloom only fills a gap."""
    from hyperloom.rounds.workload.framework_runtime import (
        _publish_scriptable_repo_root,
    )

    monkeypatch.setenv("CUSTOM_REPO_PATH", "/operator/checkout")
    monkeypatch.delenv("CUSTOM_DIR", raising=False)
    _publish_scriptable_repo_root("custom", str(tmp_path / "cache" / "my-framework"))

    import os

    assert os.environ["CUSTOM_REPO_PATH"] == "/operator/checkout"
    # The unset alias is still filled, so the two agree.
    assert os.environ["CUSTOM_DIR"].endswith("my-framework")


def test_publishing_ignores_blank_input(monkeypatch):
    """A blank path would make the allowlist claim a root that does not exist."""
    from hyperloom.rounds.workload.framework_runtime import (
        _publish_scriptable_repo_root,
    )

    import os

    monkeypatch.delenv("CUSTOM_REPO_PATH", raising=False)
    _publish_scriptable_repo_root("custom", "   ")
    _publish_scriptable_repo_root("", "/some/path")
    assert "CUSTOM_REPO_PATH" not in os.environ
