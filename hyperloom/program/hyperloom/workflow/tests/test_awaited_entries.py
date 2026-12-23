# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Jobs the caller awaits itself (``hyperloom/workflow/awaited.py``), on a flow of the stand-in planner whose jobs'
commands name an entry: each runs once, in the caller's own task and in the plan's order, and one that raised or was
cancelled has not ended, so the next driver awaits it again."""

from __future__ import annotations

import asyncio
import functools
import json
import types
from pathlib import Path

import pytest

from hyperloom.workflow import awaited, driver, planner, steps
from hyperloom.workflow.tests import standin

WORK = "work"


def _flow(tmp_path: Path) -> steps.Flow:
    """One block of two jobs, on one node."""
    module = types.ModuleType("standin_awaited")
    for name in planner.REQUIRED:
        setattr(module, name, getattr(standin, name))
    module.command_of = lambda spec, state, job: awaited.command(job["kind"], standin.job_dir(spec, job))
    path = tmp_path / "flow.json"
    path.write_text(json.dumps({"nodes": ["here"], "flow": [{"id": "a", "block": "work", "points": ["p1", "p2"]}]}))
    return steps.load(path, module)


def _folders(flow: steps.Flow) -> list[Path]:
    return [standin.job_dir(flow.spec, job) for job in steps.plan_of(flow, 0)["jobs"]]


async def _drive(flow: steps.Flow, entry: awaited.Entry) -> int:
    jobs = awaited.Awaited({WORK: entry})
    return await jobs.drive(functools.partial(driver.more, driver.passes(flow, jobs)))


async def test_each_job_is_awaited_once_in_the_caller_s_own_task_and_its_folder_says_how_it_ended(tmp_path):
    flow, ran = _flow(tmp_path), []

    async def entry(out: Path) -> int:
        ran.append((out, asyncio.current_task()))
        await asyncio.sleep(0)
        return 3 if len(ran) == 1 else 0

    assert await _drive(flow, entry) == 0

    here = asyncio.current_task()
    assert ran == [(out, here) for out in _folders(flow)]
    assert [(out / awaited.RC).read_text() for out in _folders(flow)] == ["3\n", "0\n"]
    assert [job["state"] for job in steps.latest_state(flow)[1]["jobs"]] == ["failed", "ended"]


@pytest.mark.parametrize("cut", [KeyError("what the entry could not find"), asyncio.CancelledError()])
async def test_an_entry_that_raised_or_was_cancelled_has_not_ended_and_the_next_driver_awaits_it_again(tmp_path, cut):
    flow, ran = _flow(tmp_path), []

    async def entry(out: Path) -> None:
        ran.append(out)
        if len(ran) == 1:
            raise cut

    with pytest.raises(type(cut)):
        await _drive(flow, entry)
    first, second = _folders(flow)
    assert (first / steps.STARTED).is_file() and not (first / awaited.RC).exists()
    assert (first / awaited.ERROR).is_file() == isinstance(cut, Exception), "an error is kept, a stop is no error"

    assert await _drive(flow, entry) == 0

    assert ran == [first, first, second] and not (first / awaited.ERROR).exists()
    assert steps.latest_state(flow)[1]["jobs"][0]["cut"] == 1


def test_a_command_that_names_no_entry_is_refused(tmp_path):
    jobs = awaited.Awaited({WORK: lambda out: asyncio.sleep(0)})
    with pytest.raises(ValueError, match="no job to await"):
        jobs({}, "here", awaited.command("rest", tmp_path))
