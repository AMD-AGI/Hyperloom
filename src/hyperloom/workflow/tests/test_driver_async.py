# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The built-in driver as a coroutine (``driver.arun``), on flows of fixed steps with the toy job.

``arun`` shares its drive with ``run``, whose tests hold what a drive does. These hold what the coroutine adds: it
ends as ``run`` ends, the loop's other tasks run while it waits for jobs, a job may be a task of the loop, and a
cancelled driver leaves the run as a killed one does.

No test here reads a clock: a job that must still run waits for a file, which the test writes when it is time.
"""

from __future__ import annotations

import asyncio
import json
import shlex
from pathlib import Path

import pytest

from hyperloom.workflow import driver, fixed, steps

JOB = "hyperloom.workflow.tests.toy_job"
POLL = 0.02
#: The most a test waits for what must happen, in seconds: far above what it takes, and no part of what is held.
PATIENCE = 60.0


def _flow(tmp_path: Path, listed: list[dict], **over) -> steps.Flow:
    """The flow of a spec of fixed steps for the toy job, written under ``tmp_path``."""
    log = str(tmp_path / "calls.log")
    spec = {
        "workdir": "run",
        "nodes": ["here"],
        "launch": "{command}",
        "job": JOB,
        "steps": [{**step, "config": {"log": log, **step.get("config", {})}} for step in listed],
        **over,
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(spec))
    return steps.load(path, fixed)


def _say(name: str, **config) -> dict:
    return {"id": name, "kind": "say", "config": {"say": f"{name} said", **config}}


def _wait(name: str, until: Path) -> dict:
    return {"id": name, "kind": "wait", "config": {"until": str(until)}}


def _calls(tmp_path: Path) -> list[str]:
    f = tmp_path / "calls.log"
    return [line.split()[0] for line in f.read_text().splitlines()] if f.is_file() else []


def _booked(flow: steps.Flow) -> dict:
    return {name: how["rc"] for name, how in steps.latest_state(flow)[1]["steps"].items()}


async def _there(path: Path) -> None:
    """Wait, on the loop, until ``path`` exists."""

    async def poll() -> None:
        while not path.exists():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), PATIENCE)


def _ready(flow: steps.Flow, k: int) -> Path:
    """The file the toy job's ``wait`` leaves in its folder once it runs, for step number ``k``."""
    return fixed.job_dir(flow.spec, fixed.plan_block(flow.spec, {}, k)[0]) / "ready"


async def test_the_coroutine_ends_a_workflow_as_run_does(tmp_path):
    listed = [_say("a"), _say("b", code=3), {**_say("c"), "needs": "b"}, {"id": "h", "kind": "hand", "config": {}}]
    again = {"handover": "again"}  # the step that hands itself over is launched again in the same run
    by_run, by_arun = _flow(tmp_path / "run", listed, **again), _flow(tmp_path / "arun", listed, **again)
    assert driver.run(by_run, POLL) == 0
    assert await driver.arun(by_arun, POLL) == 0
    assert _booked(by_arun) == _booked(by_run) == {"a": 0, "b": 3, "c": 3, "h": 0}
    assert _calls(tmp_path / "arun") == _calls(tmp_path / "run") == ["s0-a", "s1-b", "s3-h", "s3-h"]
    assert await driver.arun(by_arun, POLL) == 0 and len(_calls(tmp_path / "arun")) == 4  # nothing is left to do


async def test_the_loop_s_other_tasks_run_while_the_driver_waits_for_a_job(tmp_path):
    until = tmp_path / "go-on"
    flow = _flow(tmp_path, [_wait("w", until), _say("b")])
    turns = 0

    async def another_task() -> None:
        # The job ends only once this task has had its turns: a driver that kept the loop would wait for ever.
        nonlocal turns
        await _there(_ready(flow, 0))
        for _ in range(50):
            turns += 1
            await asyncio.sleep(0)
        until.write_text("")

    other = asyncio.create_task(another_task())
    assert await asyncio.wait_for(driver.arun(flow, POLL), PATIENCE) == 0
    await other
    assert turns == 50 and _booked(flow) == {"w": 0, "b": 0}


class _Task:
    """The handle of a job that runs as a task of the loop: its launch is over when the task is."""

    pid = None

    def __init__(self, task: asyncio.Task) -> None:
        self.task = task

    def poll(self) -> int | None:
        return 0 if self.task.done() else None


async def test_a_job_may_run_as_a_task_of_the_loop_and_is_booked_when_it_has_ended(tmp_path):
    flow = _flow(tmp_path, [_say("a", code=4), _say("b")])
    started: list[str] = []

    def as_a_task(spec: dict, node: str, command: str) -> _Task:
        words = shlex.split(command)
        argv = words[words.index(fixed.MODULE) + 1 :][:6]
        out = Path(argv[-1])

        async def job() -> None:
            started.append(out.name)
            await asyncio.sleep(0)  # it gives the loop back, as work that awaits does
            (out / "rc").write_text(f"{fixed.main(argv)}\n")

        return _Task(asyncio.get_running_loop().create_task(job()))

    assert await asyncio.wait_for(driver.arun(flow, 0.001, spawn_fn=as_a_task), PATIENCE) == 0
    assert started == ["s0-a", "s1-b"] and _booked(flow) == {"a": 4, "b": 0}


async def test_a_cancelled_driver_frees_the_workdir_and_one_started_again_books_what_ran(tmp_path):
    until = tmp_path / "go-on"
    flow = _flow(tmp_path, [_wait("w", until), _say("b")])
    first = asyncio.create_task(driver.arun(flow, POLL))
    await _there(_ready(flow, 0))
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert _calls(tmp_path) == ["s0-w"] and not _booked(flow)  # the job goes on, and nothing is booked
    until.write_text("")
    assert await asyncio.wait_for(driver.arun(flow, POLL), PATIENCE) == 0  # not refused: the workdir was free
    assert _calls(tmp_path) == ["s0-w", "s1-b"] and _booked(flow) == {"w": 0, "b": 0}  # w was not launched again


async def test_a_second_driver_on_one_workdir_is_refused_in_one_loop_too(tmp_path, capsys):
    until = tmp_path / "go-on"
    flow = _flow(tmp_path, [_wait("w", until)])
    first = asyncio.create_task(driver.arun(flow, POLL))
    await _there(_ready(flow, 0))
    assert await driver.arun(flow, POLL) == driver.EXIT_HELD
    assert "another driver holds" in capsys.readouterr().err
    assert driver.run(flow, POLL) == driver.EXIT_HELD  # and the plain driver is refused as well
    until.write_text("")
    assert await asyncio.wait_for(first, PATIENCE) == 0 and _calls(tmp_path) == ["s0-w"]


async def test_the_coroutine_stops_where_run_does(tmp_path):
    flow = _flow(tmp_path, [_say("a"), _say("b"), {"id": "h", "kind": "hand", "config": {}}], handover="stop")
    assert await driver.arun(flow, POLL, stop=lambda: bool(_calls(tmp_path))) == driver.EXIT_STOPPED
    assert _booked(flow) == {"a": 0}  # asked before each block: the first ran, and was booked
    assert await driver.arun(flow, POLL) == steps.HANDED_OVER  # the spec ends a driver where a job hands over
    assert _booked(flow) == {"a": 0, "b": 0}
    assert await driver.arun(flow, POLL) == 0 and _booked(flow) == {"a": 0, "b": 0, "h": 0}


async def test_the_coroutine_makes_the_passes_it_was_given_and_is_carried_on(tmp_path):
    until = tmp_path / "go-on"
    flow = _flow(tmp_path, [_wait("w", until), _say("b")])
    assert await driver.arun(flow, POLL, max_loops=2) == driver.EXIT_PASSES
    until.write_text("")
    assert await asyncio.wait_for(driver.arun(flow, POLL), PATIENCE) == 0
    assert _calls(tmp_path) == ["s0-w", "s1-b"]
