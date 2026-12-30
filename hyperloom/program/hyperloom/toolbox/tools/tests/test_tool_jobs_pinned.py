# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the tool runner leaves on disk and pushes, word for word: a job's ``result.json`` for each way a job ends, the
pointer of each, the shared-job ledger at each step of a shared job, and the text of each refusal. A later leg of a
run, maybe a later release's reader of the session directory, reads these files."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.blackboard.records import ToolResultPointer
from hyperloom.toolbox.tools.base import (
    RESULT_FILE,
    InvalidRequest,
    JobStatus,
    ToolFailure,
    ToolJobs,
    ToolOutput,
    ToolRequest,
    UnknownTool,
)
from hyperloom.toolbox.tools.shared_jobs import SHARED_JOBS_FILE
from hyperloom.toolbox.tools.tests.sinks import RecordingSink, ScriptedTool

RESULTS = "results"
LONG_SUMMARY = "line one\n  line two " + "x" * 500


def jobs(tmp_path: Path, tool: ScriptedTool, sink: RecordingSink) -> ToolJobs:
    return ToolJobs([tool], sink, tmp_path / RESULTS, push_delay_seconds=0)


def request(branch: str = "s1") -> ToolRequest:
    return ToolRequest("scripted", branch, {"x": 1})


def _result_file(tmp_path: Path, job_id: str) -> Path:
    return tmp_path / RESULTS / job_id / RESULT_FILE


async def test_the_result_file_and_the_pointer_of_a_job_that_succeeded(tmp_path: Path) -> None:
    sink = RecordingSink()
    runner = jobs(tmp_path, ScriptedTool(), sink)

    runner.submit(request(), job_id="j1")
    await runner.wait("j1")

    assert _result_file(tmp_path, "j1").read_text(encoding="utf-8") == (
        "{\n"
        '  "branch": "s1",\n'
        '  "error": null,\n'
        '  "job_id": "j1",\n'
        '  "result": {\n'
        '    "n": 1\n'
        "  },\n"
        '  "status": "succeeded",\n'
        '  "summary": "done",\n'
        '  "tool": "scripted"\n'
        "}"
    )
    assert sink.pointers == [ToolResultPointer("s1", "j1", str(_result_file(tmp_path, "j1")), "succeeded: done")]


@pytest.mark.parametrize(
    ("tool", "status", "summary", "result", "error"),
    [
        (
            ScriptedTool(output=ToolOutput({"trace_dir": None}, "no trace", ok=False)),
            "failed",
            "no trace",
            {"trace_dir": None},
            None,
        ),
        (ScriptedTool(raises=ToolFailure("no GPU free")), "failed", "no GPU free", None, "no GPU free"),
        (ScriptedTool(raises=ToolFailure()), "failed", "the tool failed", None, "the tool failed"),
        (ScriptedTool(raises=KeyError("boom")), "failed", "KeyError: 'boom'", None, "KeyError: 'boom'"),
    ],
    ids=["its-own-verdict", "a-tool-failure", "a-tool-failure-without-words", "a-crash"],
)
async def test_the_result_file_and_the_pointer_of_a_job_that_failed(
    tmp_path: Path, tool: ScriptedTool, status: str, summary: str, result: Any, error: str | None
) -> None:
    sink = RecordingSink()
    runner = jobs(tmp_path, tool, sink)

    runner.submit(request(), job_id="j1")
    await runner.wait("j1")

    assert json.loads(_result_file(tmp_path, "j1").read_text(encoding="utf-8")) == {
        "job_id": "j1",
        "tool": "scripted",
        "branch": "s1",
        "status": status,
        "summary": summary,
        "result": result,
        "error": error,
    }
    assert sink.pointers == [ToolResultPointer("s1", "j1", str(_result_file(tmp_path, "j1")), f"{status}: {summary}")]
    assert runner.result("j1") == (result or {})


@pytest.mark.parametrize(("started", "error"), [(False, None), (True, "cancelled")], ids=["before-start", "running"])
async def test_the_result_file_and_the_pointer_of_a_cancelled_job(
    tmp_path: Path, started: bool, error: str | None
) -> None:
    sink, tool = RecordingSink(), ScriptedTool()
    tool.block = asyncio.Event()
    runner = jobs(tmp_path, tool, sink)

    runner.submit(request(), job_id="j1")
    if started:
        await tool.started.wait()
    runner.cancel("j1")
    await runner.wait("j1")

    record = json.loads(_result_file(tmp_path, "j1").read_text(encoding="utf-8"))
    assert (record["status"], record["summary"], record["result"], record["error"]) == (
        "cancelled",
        "cancelled before it finished",
        None,
        error,
    )
    assert [pointer.summary for pointer in sink.pointers] == ["cancelled: cancelled before it finished"]


async def test_a_pointer_s_summary_is_one_line_of_four_hundred_characters_and_the_file_keeps_it_whole(
    tmp_path: Path,
) -> None:
    sink = RecordingSink()
    runner = jobs(tmp_path, ScriptedTool(output=ToolOutput({}, LONG_SUMMARY)), sink)

    runner.submit(request(), job_id="j1")
    await runner.wait("j1")

    (pointer,) = sink.pointers
    assert pointer.summary == ("succeeded: line one line two " + "x" * 500)[:397] + "..."
    assert json.loads(_result_file(tmp_path, "j1").read_text(encoding="utf-8"))["summary"] == LONG_SUMMARY


async def test_a_pointer_names_the_commit_and_the_profile_test_only_with_op_shares(tmp_path: Path) -> None:
    ids = {"commit_id": "c9", "profile_request_id": "p1"}
    sink = RecordingSink()
    shared = jobs(tmp_path, ScriptedTool(output=ToolOutput({}, "done", op_shares={"gemm": 60.0}, **ids)), sink)
    bare = jobs(tmp_path, ScriptedTool(output=ToolOutput({}, "done", **ids)), sink)

    await shared.wait(shared.submit(request(), job_id="with-shares"))
    await bare.wait(bare.submit(request(), job_id="without"))

    with_shares, without = sink.pointers
    assert (with_shares.commit_id, with_shares.profile_request_id, with_shares.op_shares) == (
        "c9",
        "p1",
        {"gemm": 60.0},
    )
    assert (without.commit_id, without.profile_request_id, without.op_shares) == ("", "", {})


async def test_the_ledger_names_the_job_of_a_key_while_it_runs_and_keeps_the_pointer_of_one_that_succeeded(
    tmp_path: Path,
) -> None:
    sink = RecordingSink()
    tool = ScriptedTool(output=ToolOutput({}, "done", commit_id="c9", profile_request_id="p1", op_shares={"mm": 9.5}))
    tool.block = asyncio.Event()
    runner = jobs(tmp_path, tool, sink)
    ledger = tmp_path / RESULTS / SHARED_JOBS_FILE

    job = await runner.share(request(), "scripted:p1")
    running = ledger.read_text(encoding="utf-8")
    tool.block.set()
    await runner.wait(job)

    assert running == (
        "{\n"
        '  "keys": {\n'
        '    "scripted:p1": {\n'
        f'      "job_id": "{job}",\n'
        '      "pointer": null,\n'
        '      "status": "running",\n'
        '      "tool": "scripted"\n'
        "    }\n"
        "  },\n"
        '  "schema": 1\n'
        "}"
    )
    assert ledger.read_text(encoding="utf-8") == (
        "{\n"
        '  "keys": {\n'
        '    "scripted:p1": {\n'
        f'      "job_id": "{job}",\n'
        '      "pointer": {\n'
        '        "branch": "s1",\n'
        '        "commit_id": "c9",\n'
        f'        "job_id": "{job}",\n'
        f'        "location": "{_result_file(tmp_path, job)}",\n'
        '        "op_shares": {\n'
        '          "mm": 9.5\n'
        "        },\n"
        '        "profile_request_id": "p1",\n'
        '        "summary": "succeeded: done"\n'
        "      },\n"
        '      "status": "succeeded",\n'
        '      "tool": "scripted"\n'
        "    }\n"
        "  },\n"
        '  "schema": 1\n'
        "}"
    )
    assert job.startswith("scripted-") and len(job) == len("scripted-") + 12


async def test_the_ledger_keeps_no_pointer_of_a_job_that_failed(tmp_path: Path) -> None:
    runner = jobs(tmp_path, ScriptedTool(raises=ToolFailure("no trace")), RecordingSink())

    job = await runner.share(request(), "scripted:p1")
    await runner.wait(job)

    ledger = json.loads((tmp_path / RESULTS / SHARED_JOBS_FILE).read_text(encoding="utf-8"))
    assert ledger == {
        "schema": 1,
        "keys": {"scripted:p1": {"job_id": job, "tool": "scripted", "status": "failed", "pointer": None}},
    }


async def test_a_branch_that_asks_twice_gets_one_pointer_and_one_that_never_asked_cancels_nothing_by_leaving(
    tmp_path: Path,
) -> None:
    sink, tool = RecordingSink(), ScriptedTool()
    tool.block = asyncio.Event()
    runner = jobs(tmp_path, tool, sink)
    job = runner.submit(request("a"))
    await tool.started.wait()

    await runner.join(job, "a")
    left = runner.leave(job, "z")
    still = runner.status(job)
    tool.block.set()
    await runner.wait(job)
    await runner.join(job, "a")

    assert (left, still) == (False, JobStatus.RUNNING)
    assert [pointer.branch for pointer in sink.pointers] == ["a"]


async def test_a_branch_that_asked_twice_and_leaves_is_the_last_to_leave(tmp_path: Path) -> None:
    sink, tool = RecordingSink(), ScriptedTool()
    tool.block = asyncio.Event()
    runner = jobs(tmp_path, tool, sink)
    job = runner.submit(request("a"))
    await tool.started.wait()
    await runner.join(job, "a")

    cancelled = runner.leave(job, "a")

    assert cancelled and await runner.wait(job) is JobStatus.CANCELLED
    assert sink.pointers == [], "no branch is left to send the result to"


async def test_a_branch_whose_push_the_inbox_did_not_take_is_pushed_to_again_when_another_branch_joins(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sink = RecordingSink(refuse=1)
    runner = ToolJobs([ScriptedTool()], sink, tmp_path / RESULTS, push_attempts=1, push_delay_seconds=0)

    with caplog.at_level(logging.WARNING):
        job = runner.submit(request("a"))
        ended = await runner.wait(job)
    undelivered = list(sink.pointers)
    await runner.join(job, "b")

    assert ended is JobStatus.SUCCEEDED and undelivered == []
    assert [(record.levelname, record.getMessage()) for record in caplog.records] == [
        ("WARNING", f"pushing the result of job {job} failed (attempt 1)"),
        ("ERROR", f"job {job} ended but its result could not be pushed"),
    ]
    assert [pointer.branch for pointer in sink.pointers] == ["a", "b"]


async def test_the_job_a_restarted_runner_adopted_is_over_and_its_own_result_is_not_in_memory(tmp_path: Path) -> None:
    before = jobs(tmp_path, ScriptedTool(), RecordingSink())
    job = await before.share(request("a"), "key")
    await before.wait(job)
    sink, tool = RecordingSink(), ScriptedTool()
    after = jobs(tmp_path, tool, sink)

    shared = await after.share(request("b"), "key")

    assert shared == job and tool.seen == []
    assert await after.wait(job) is JobStatus.SUCCEEDED and after.status(job) is JobStatus.SUCCEEDED
    assert after.result(job) == {} and after.document(job, "b")["result"] == {"n": 1}
    assert [(pointer.branch, pointer.job_id, pointer.summary) for pointer in sink.pointers] == [
        ("b", job, "succeeded: done")
    ]
    assert after.cancel(job) is False


def test_a_job_whose_loop_ends_under_it_leaves_no_result_and_pushes_nothing(tmp_path: Path) -> None:
    sink = RecordingSink()

    async def leg() -> str:
        tool = ScriptedTool()
        tool.block = asyncio.Event()
        job = jobs(tmp_path, tool, sink).submit(request())
        await tool.started.wait()
        return job

    job = asyncio.run(leg())

    assert (tmp_path / RESULTS / job).is_dir() and not _result_file(tmp_path, job).exists()
    assert sink.pointers == []


async def test_each_refusal_of_the_runner_says_these_words(tmp_path: Path) -> None:
    tools = [ScriptedTool("zeta"), ScriptedTool("alpha")]
    runner = ToolJobs(tools, RecordingSink(), tmp_path / RESULTS, push_delay_seconds=0)
    job = runner.submit(ToolRequest("alpha", "s1"), job_id="j1")
    await runner.wait(job)

    assert runner.tool_names == ("alpha", "zeta")
    with pytest.raises(UnknownTool) as unknown:
        runner.submit(ToolRequest("nope", "s1"))
    assert str(unknown.value) == "no tool named 'nope'; known: alpha, zeta"
    with pytest.raises(InvalidRequest) as no_branch:
        runner.submit(ToolRequest("alpha", ""))
    assert str(no_branch.value) == "a tool request names the branch that gets the result"
    with pytest.raises(InvalidRequest) as not_a_name:
        runner.submit(ToolRequest("alpha", "s1"), job_id="a/b")
    assert str(not_a_name.value) == "job id 'a/b' is not a plain file name"
    with pytest.raises(InvalidRequest) as taken:
        runner.submit(ToolRequest("alpha", "s1"), job_id="j1")
    assert str(taken.value) == "job id 'j1' is already in use"
    with pytest.raises(LookupError) as no_job:
        runner.status("j2")
    assert no_job.value.args == ("no job 'j2'",)
    with pytest.raises(LookupError) as no_record:
        runner.document("j2", "s1")
    assert no_record.value.args == ("no job 'j2'",)
    with pytest.raises(PermissionError) as foreign:
        runner.document("j1", "s3")
    assert str(foreign.value) == "job 'j1' is not one of branch 's3'"
    await runner.close()
    with pytest.raises(InvalidRequest) as closed:
        runner.submit(ToolRequest("alpha", "s1"))
    assert str(closed.value) == "the tool runner is closed"
