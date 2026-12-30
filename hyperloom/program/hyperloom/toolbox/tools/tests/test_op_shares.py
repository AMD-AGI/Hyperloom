# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``trace`` pointer carries the profiled commit's per-op shares; no other tool's does."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.blackboard.records import MAX_OP_SHARES
from hyperloom.toolbox.tools import trace
from hyperloom.toolbox.tools.base import JobStatus, ToolJobs, ToolOutput, ToolRequest
from hyperloom.toolbox.tools.trace import trace_tool
from hyperloom.toolbox.tools.op_shares import KERNEL_SHARES_KEY
from hyperloom.toolbox.tools.tests.sinks import RecordingSink


def _report(tmp_path: Path, shares: dict[str, float]) -> dict[str, str]:
    """What a digest names: its report and the kernel table beside it."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = "".join(f"{name},{share}\n" for name, share in shares.items())
    (tmp_path / "kernel_shares.csv").write_text(f"name,Percentage (%)\n{rows}", encoding="utf-8")
    report = tmp_path / "digest.md"
    report.write_text("# report\n", encoding="utf-8")
    return {"digest_md_path": str(report), KERNEL_SHARES_KEY: str(tmp_path / "kernel_shares.csv")}


async def _trace_pointer(tmp_path: Path, result: dict, params: dict) -> Any:
    """The pointer of a ``trace`` job whose digest is ``result``."""

    async def handler(payload: dict, *, session_dir: Path) -> dict:
        return result

    sink = RecordingSink()
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(trace, "trace_handler", handler)
        jobs = ToolJobs([trace_tool()], sink, tmp_path / "jobs", push_delay_seconds=0)
        job = jobs.submit(ToolRequest("trace", "b1", {"trace_input": "/t", **params}), job_id="j1")
        assert await jobs.wait(job) is JobStatus.SUCCEEDED
    return sink.pointers[0]


_IDS = {"commit_id": "c9", "profile_request_id": "req-4"}


async def test_trace_pointer_carries_the_shares_the_commit_and_the_profile_request(tmp_path: Path) -> None:
    report = _report(tmp_path, {"aiter::gemm": 40.0, "rccl::all_reduce": 12.5, "silu": 3.25})
    pointer = await _trace_pointer(tmp_path, {"status": "completed", **report}, _IDS)
    assert dict(pointer.op_shares) == {"aiter::gemm": 40.0, "rccl::all_reduce": 12.5, "silu": 3.25}
    assert (pointer.commit_id, pointer.profile_request_id) == ("c9", "req-4")


async def test_more_than_fifty_ops_keep_the_fifty_largest(tmp_path: Path) -> None:
    ops = {f"op{n:02d}": float(n) for n in range(1, 61)}
    report = _report(tmp_path, dict(reversed(ops.items())))
    pointer = await _trace_pointer(tmp_path, {"status": "completed", **report}, _IDS)
    kept = {f"op{n:02d}" for n in range(11, 61)}
    assert len(pointer.op_shares) == MAX_OP_SHARES
    assert set(pointer.op_shares) == kept
    assert "op10" not in pointer.op_shares and pointer.op_shares["op60"] == 60.0


async def test_no_table_leaves_the_shares_empty_and_the_job_fine(tmp_path: Path) -> None:
    missing = tmp_path / "nowhere" / "digest.md"
    for result in ({"status": "completed"}, {"status": "completed", "digest_md_path": str(missing)}):
        pointer = await _trace_pointer(tmp_path / str(len(result)), result, _IDS)
        assert pointer.op_shares == {} and pointer.commit_id == ""


async def test_an_unknown_commit_leaves_the_shares_empty_instead_of_failing(tmp_path: Path) -> None:
    report = _report(tmp_path, {"silu": 5.0})
    result = {"status": "completed", **report}
    pointer = await _trace_pointer(tmp_path, result, {"profile_request_id": "req-4"})
    assert pointer.op_shares == {} and pointer.commit_id == "" and pointer.profile_request_id == ""


async def test_a_trace_that_did_not_come_from_a_profile_test_has_no_request_id(tmp_path: Path) -> None:
    report = _report(tmp_path, {"silu": 5.0})
    result = {"status": "completed", **report}
    pointer = await _trace_pointer(tmp_path, result, {"commit_id": "c9"})
    assert pointer.op_shares == {"silu": 5.0} and pointer.profile_request_id == ""


async def test_another_tool_keeps_the_pointer_defaults_even_beside_a_table(tmp_path: Path) -> None:
    report = _report(tmp_path, {"silu": 5.0})

    class Other:
        name = "other"

        async def run(self, request: ToolRequest, workdir: Path) -> ToolOutput:
            return ToolOutput(result={"status": "ok", "hot_kernels": ["silu"], **report}, summary="done")

    tool = Other()
    sink = RecordingSink()
    jobs = ToolJobs([tool], sink, tmp_path / "jobs", push_delay_seconds=0)
    job = jobs.submit(ToolRequest("other", "b1", {"trace_input": "/t", **_IDS}))
    assert await jobs.wait(job) is JobStatus.SUCCEEDED
    pointer = sink.pointers[0]
    assert (pointer.commit_id, pointer.profile_request_id, dict(pointer.op_shares)) == ("", "", {})


async def test_trace_runs_on_local_disk_and_copies_back_only_what_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Path] = {}

    async def handler(payload: dict, *, session_dir: Path) -> dict:
        seen["dir"] = session_dir
        out = session_dir / "run"
        out.mkdir()
        (out / "merged.trace_iteration_0:4.json.gz").write_text("x", encoding="utf-8")
        report = _report(out, {"gemm": 60.0})
        return {"status": "ok", **report, "split": str(out / "merged.trace_iteration_0:4.json.gz")}

    monkeypatch.setattr(trace, "trace_handler", handler)
    sink = RecordingSink()
    jobs = ToolJobs([trace_tool()], sink, tmp_path / "jobs", push_delay_seconds=0)
    job = jobs.submit(ToolRequest("trace", "b1", {"trace_input": "/t", "commit_id": "c9"}), job_id="j1")
    assert await jobs.wait(job) is JobStatus.SUCCEEDED
    workdir = tmp_path / "jobs" / "j1"
    assert not seen["dir"].is_relative_to(tmp_path)
    assert not seen["dir"].exists()
    assert (workdir / "run" / "digest.md").is_file() and (workdir / "run" / "kernel_shares.csv").is_file()
    assert not [p for p in workdir.rglob("*") if ":" in p.name]
    pointer = sink.pointers[0]
    assert pointer.op_shares == {"gemm": 60.0}
