# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Each tool runs its handler's own implementation, and what that returns reaches the inbox."""

from pathlib import Path

import pytest

from hyperloom.toolbox.tools import trace
from hyperloom.toolbox.tools.base import InvalidRequest, JobStatus, ToolJobs, ToolRequest
from hyperloom.toolbox.tools.trace import trace_tool
from hyperloom.toolbox.tools.tests.sinks import RecordingSink


def test_trace_needs_a_trace() -> None:
    with pytest.raises(InvalidRequest, match="trace needs trace_input"):
        trace_tool().validate(ToolRequest("trace", "s1", {}))


async def test_a_handler_tool_gets_its_payload_and_the_job_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[dict, Path]] = []

    async def handler(payload: dict, *, session_dir: Path) -> dict:
        seen.append((payload, session_dir))
        return {"status": "completed", "hot_kernels": ["gemm"]}

    monkeypatch.setattr(trace, "trace_handler", handler)
    sink = RecordingSink()
    runner = ToolJobs([trace_tool()], sink, tmp_path, push_delay_seconds=0)
    job_id = runner.submit(ToolRequest("trace", "s3", {"trace_input": "/t"}), job_id="j9")
    assert await runner.wait(job_id) is JobStatus.SUCCEEDED
    assert [p for p, _ in seen] == [{"trace_input": "/t"}]
    assert seen[0][1] != tmp_path / "j9"  # run on local scratch, not the (possibly shared) job directory
    assert sink.pointers[0].summary == "succeeded: trace digested"
