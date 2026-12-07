# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A PD roofline hands GEAK every node's trace and the trace the digest read; any other profile drops an earlier one."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from hyperloom.orchestrator.actions.executors import roofline as rf
from hyperloom.orchestrator.loop.sub_agent_runner import RunnerContext
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.task_registry import Task

_NODE_TRACES = {"decode": ["/t/decode/1-TP-0.trace.json.gz"], "prefill": ["/t/prefill/1-TP-0.trace.json.gz"]}


async def _roofline(tmp_path: Path, role_node_traces: dict[str, list[str]]) -> tuple[list[tuple], list[bool]]:
    main = role_node_traces["decode"][0]
    profile_result = {
        "status": "succeeded",
        "main_trace_path": main,
        "trace_dir": "/t",
        "role_traces": {role: paths[0] for role, paths in role_node_traces.items()},
        "role_node_traces": role_node_traces,
        "workspace": "/tmp/workspace",
    }

    async def fake_profile(ctx: Any) -> dict[str, Any]:
        return profile_result

    async def fake_ta(payload: dict[str, Any], *, session_dir: Path) -> dict[str, Any]:
        return {"status": "ok", "steady_state_trace": str(payload["trace_input"]), "hot_kernels": []}

    state = SharedState()
    state.baseline_tput = 100.0
    task = Task(
        task_id="t-pd",
        kind="roofline",
        state="running",
        params={"base_extra_args": ""},
        idempotency_key="roofline:pd",
        requires_lanes=["profile_lane"],
    )
    staged: list[tuple] = []
    dropped: list[bool] = []
    with (
        patch("hyperloom.orchestrator.actions.executors.profile.profile_executor", new=fake_profile),
        patch("hyperloom.orchestrator.actions.executors.trace_analyze.trace_analyze_handler", new=fake_ta),
        patch.object(rf, "stage_geak_profile", new=lambda *args: staged.append(args)),
        patch.object(rf, "drop_geak_profile", new=lambda: dropped.append(True)),
    ):
        await rf.RooflineExecutor(shared_state=state)(
            RunnerContext(task=task, lease=None, extra={"session_dir": str(tmp_path)})
        )
    return staged, dropped


@pytest.mark.asyncio
async def test_a_pd_profile_hands_geak_every_node_trace_and_the_trace_the_digest_read(tmp_path: Path) -> None:
    staged, dropped = await _roofline(tmp_path, _NODE_TRACES)

    assert staged == [(_NODE_TRACES, _NODE_TRACES["decode"][0], tmp_path / rf.GEAK_PROFILE_TRACE_DIR / "t-pd")]
    assert dropped == []


@pytest.mark.asyncio
async def test_a_single_node_profile_drops_the_profile_an_earlier_roofline_handed_geak(tmp_path: Path) -> None:
    staged, dropped = await _roofline(tmp_path, {"decode": _NODE_TRACES["decode"]})

    assert staged == [] and dropped == [True]
