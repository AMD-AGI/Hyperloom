# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The Coordinator warms a specialist task's params from the knowledge plane."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.orchestrator.state.shared_state import SharedState


class _FakeKnowledgePlane:
    """Minimal KnowledgePlane double with both planes enabled."""

    pr_monitor_enabled = True
    recipe_kb_enabled = True

    def specialist_mcp_url(self) -> str:
        return ""


# 3. SpecialistDispatchCollaborator.warm_specialist_params populates task params
@pytest.mark.asyncio
async def test_warm_specialist_params_fills_pr_monitor_available(tmp_path: Path):
    """Warmup populates pr_monitor_available and warm-start fields."""
    from hyperloom.orchestrator.loop.coordinator import Coordinator

    coord = Coordinator.__new__(Coordinator)
    coord.session_dir = tmp_path
    coord.knowledge_plane = _FakeKnowledgePlane()

    state = SharedState(
        gpu_type="MI300X",
        warm_start_recipe={"backend": "sglang", "tp": 8},
        warm_start_pitfalls=["avoid --max-num-seqs 1024 on MoE"],
    )
    coord.shared_state = state

    params: dict = {"domain": "serving_specialist"}
    await coord.specialist_dispatch.warm_specialist_params(params)

    assert params["pr_monitor_available"] is True
    assert params["warm_start_recipe"]["backend"] == "sglang"
    assert "avoid --max-num-seqs 1024 on MoE" in params["warm_start_pitfalls"]
    assert params["gpu_type"] == "MI300X"


@pytest.mark.asyncio
async def test_warm_specialist_params_graceful_when_plane_is_none(tmp_path: Path):
    """``--degraded-kb`` (knowledge_plane=None) sets pr_monitor_available=False."""
    from hyperloom.orchestrator.loop.coordinator import Coordinator

    coord = Coordinator.__new__(Coordinator)
    coord.session_dir = tmp_path
    coord.knowledge_plane = None

    coord.shared_state = SharedState()

    params: dict = {"domain": "serving_specialist"}
    await coord.specialist_dispatch.warm_specialist_params(params)
    assert params["pr_monitor_available"] is False


# 5. CLI argparse surface — flags are wired
