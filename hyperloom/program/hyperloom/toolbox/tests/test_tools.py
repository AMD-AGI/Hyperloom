# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from hyperloom.contracts.toolbox import RequestRejected, UnknownTestRequest
from hyperloom.toolbox.tests.helpers import build, settle
from hyperloom.toolbox.tools.base import JobStatus, ToolJobs, ToolOutput, ToolRequest
from hyperloom.toolbox.tools.upstream_pr import UpstreamPrSearch
from hyperloom.toolbox.tools.trace import trace_tool


class Slow:
    name = "slow"

    def __init__(self) -> None:
        self.gate = asyncio.Event()

    async def run(self, request: ToolRequest, workdir: Path) -> ToolOutput:
        await self.gate.wait()
        return ToolOutput(result={"n": 1}, summary="done")


def _with_tools(tmp_path: Path, tool: Slow | None = None):
    made: list[ToolJobs] = []

    def make(blackboard):
        made.append(
            ToolJobs([tool] if tool else [trace_tool(), UpstreamPrSearch()], blackboard, tmp_path / "tool-results")
        )
        return made[0]

    return build(tmp_path, tools=make), made[0]


async def test_a_tool_result_reaches_the_inbox_and_takes_no_slot_of_k(tmp_path: Path) -> None:
    tool = Slow()
    rig, jobs = _with_tools(tmp_path, tool)
    job = rig.toolbox.submit_tool(ToolRequest("slow", "b1"))
    assert rig.toolbox.tool_status(job) is JobStatus.RUNNING
    assert (await rig.toolbox.queue_state()).running == 0
    assert rig.toolbox.tool_result(job) == {}
    tool.gate.set()
    assert await jobs.wait(job) is JobStatus.SUCCEEDED
    assert rig.toolbox.tool_result(job) == {"n": 1}


async def test_a_stopped_branch_has_its_running_tool_jobs_cancelled(tmp_path: Path) -> None:
    tool = Slow()
    rig, jobs = _with_tools(tmp_path, tool)
    job = rig.toolbox.submit_tool(ToolRequest("slow", "b1"))
    await settle()
    assert await rig.toolbox.cancel_branch("b1") == 1
    assert await jobs.wait(job) is JobStatus.CANCELLED


async def test_every_registered_tool_is_served_and_a_toolbox_without_tools_refuses(tmp_path: Path) -> None:
    rig, jobs = _with_tools(tmp_path)
    assert {"trace", "upstream_pr_search"} <= set(jobs.tool_names)
    with pytest.raises(RequestRejected, match="no asynchronous tools"):
        build(tmp_path / "other").toolbox.submit_tool(ToolRequest("trace", "b1"))
    with pytest.raises(UnknownTestRequest):
        build(tmp_path / "third").toolbox.tool_result("job-1")
