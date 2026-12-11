# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""KnowledgePlane facade tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.orchestrator.knowledge.knowledge_plane import KnowledgePlane
from hyperloom.orchestrator.phases.machine import Transition


def test_plane_disabled_pr_returns_empty_mcp_url():
    plane = KnowledgePlane.from_clients(pr_monitor_mcp_url="http://pr.test/mcp/")
    assert plane.pr_monitor_enabled is False
    assert plane.specialist_mcp_url() == ""
    assert KnowledgePlane().pr_monitor_enabled is False


def test_plane_enabled_pr_returns_mcp_url():
    plane = KnowledgePlane.from_clients(
        pr_monitor_enabled=True,
        pr_monitor_mcp_url="http://pr.test/mcp/",
    )
    assert plane.pr_monitor_enabled is True
    assert plane.specialist_mcp_url() == "http://pr.test/mcp/"


@pytest.mark.asyncio
async def test_on_enter_the_optimisation_phase_runs_without_plane(tmp_path: Path):
    """plane=None must not raise."""
    from hyperloom.orchestrator.loop.coordinator import Coordinator

    coord = Coordinator.__new__(Coordinator)
    coord.knowledge_plane = None
    coord.shared_state = _make_bare_shared_state()
    coord.session_dir = tmp_path
    await coord.phase_framework.on_enter_framework(
        Transition(from_phase="PRELUDE", to_phase="FRAMEWORK", reason="test", evidence={})
    )


def _make_bare_shared_state():
    from dataclasses import dataclass

    from hyperloom.orchestrator.state.shared_state import SharedState

    @dataclass
    class _SS(SharedState):
        save_count: int = 0

        def save(self, _session_dir):
            self.save_count += 1

    return _SS()
