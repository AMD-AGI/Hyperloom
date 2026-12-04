# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Starting or resuming a campaign: what a resume restores or refuses, the warm start it adopts, and the best it reconciles."""

from __future__ import annotations

from kernelforge.tests.workflows.forge_loop.iteration._iteration_loop import lane_agents

import asyncio
from dataclasses import replace

import pytest

from kernelforge.workflows.forge_loop.iteration.runner import IterationLoop
from kernelforge.tests.workflows.forge_loop.iteration._iteration_loop import (
    _make_loop,
    _no_change_agent,
    _unused_supervisor,
)


def test_a_rejected_fresh_run_persists_no_pr_references(tmp_path, monkeypatch):
    """Deferred PR writes must not survive an invocation the guard rejects."""
    first, workspace = _make_loop(tmp_path, monkeypatch)
    asyncio.run(first.run(lane_agents(_no_change_agent, supervisor_fn=_unused_supervisor)))

    def tree() -> dict:
        """Every workspace file, git included, so nothing can slip through."""
        return {
            str(path.relative_to(workspace)): path.read_bytes()
            for path in sorted(workspace.rglob("*"))
            if path.is_file()
        }

    before = tree()
    duplicate_fresh = IterationLoop(
        replace(
            first.ic,
            pr_kb_snapshot={"entries": {"ROCm/aiter#1@sha:1": {}}},
            pr_kb_event={"position": "A", "reason": "ok"},
        ),
        first.tracker,
        config=object(),
    )
    with pytest.raises(ValueError, match="--resume"):
        asyncio.run(duplicate_fresh.run(lane_agents(_no_change_agent, supervisor_fn=_unused_supervisor)))

    assert tree() == before
    assert not (workspace / "forge_experiments" / "pr_refs").exists()
