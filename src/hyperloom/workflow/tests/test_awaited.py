# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Jobs the caller awaits itself (``hyperloom/workflow/awaited.py``), on flows of fixed steps.

The planner is the one of fixed steps with one function changed: a step's command names a job to await. The tests
hold that each job runs in the caller's own task, once, in the flow's order; that its folder gets what a launch
line leaves; that an entry that raises or is cancelled has not ended and is awaited again by the next driver; and
that one that hands itself over is awaited again by the same one.
"""

from __future__ import annotations

import asyncio
import functools
import json
import types
from pathlib import Path

import pytest

from hyperloom.workflow import awaited, driver, fixed, planner, steps


def _planner() -> types.ModuleType:
    """The planner of fixed steps, whose jobs the caller awaits."""
    module = types.ModuleType("fixed_steps_awaited")
    for name in (*planner.REQUIRED, "ENDED", "FAILED"):
        setattr(module, name, getattr(fixed, name))
    module.command_of = lambda spec, state, job: awaited.command(job["kind"], fixed.job_dir(spec, job))
    return module


def _flow(tmp_path: Path, kinds: list[str], **over) -> steps.Flow:
    spec = {
        "workdir": "run",
        "nodes": ["here"],
        "job": "none.is.imported",
        "steps": [{"id": kind, "kind": kind, "config": {}} for kind in kinds],
        **over,
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(spec))
    return steps.load(path, _planner())


async def _drive(flow: steps.Flow, jobs: awaited.Awaited) -> int:
    with driver.driving(flow, jobs) as more:
        return await jobs.drive(more)


def _booked(flow: steps.Flow) -> dict:
    return steps.latest_state(flow)[1]["steps"]


def _folder(flow: steps.Flow, k: int) -> Path:
    return fixed.job_dir(flow.spec, fixed.plan_block(flow.spec, {}, k)[0])


class _Entries:
    """Entries that note each run: the kind, and the task it ran in."""

    def __init__(self) -> None:
        self.ran: list[str] = []
        self.tasks: set[asyncio.Task | None] = set()

    async def _enter(self, kind: str, out: Path) -> None:
        self.ran.append(kind)
        self.tasks.add(asyncio.current_task())
        await asyncio.sleep(0)

    async def well(self, kind: str, out: Path) -> int:
        await self._enter(kind, out)
        (out / "result.json").write_text(json.dumps({"status": f"{kind} is done"}))
        return 0

    async def badly(self, kind: str, out: Path) -> int:
        await self._enter(kind, out)
        return 3

    async def raising(self, kind: str, out: Path) -> int:
        await self._enter(kind, out)
        raise KeyError("what the entry could not find")

    async def for_ever(self, kind: str, out: Path) -> int:
        await self._enter(kind, out)
        await asyncio.Event().wait()
        return 0

    async def handing_over_once(self, kind: str, out: Path) -> int:
        await self._enter(kind, out)
        return 75 if self.ran.count(kind) == 1 else 0


def _jobs(**entries) -> awaited.Awaited:
    """An ``Awaited`` whose entry of each kind is the given one, told its kind."""
    return awaited.Awaited({kind: functools.partial(entry, kind) for kind, entry in entries.items()})


async def test_the_jobs_run_in_the_caller_s_own_task_in_order_each_once_and_their_folders_say_how_they_ended(tmp_path):
    flow, entries = _flow(tmp_path, ["a", "b", "c"]), _Entries()
    assert await _drive(flow, _jobs(a=entries.well, b=entries.badly, c=entries.well)) == 0
    assert entries.ran == ["a", "b", "c"] and entries.tasks == {asyncio.current_task()}
    booked = _booked(flow)
    assert [booked[kind]["rc"] for kind in "abc"] == [0, 3, 0] and booked["a"]["status"] == "a is done"
    assert (_folder(flow, 1) / "rc").read_text() == "3\n"
    record = steps.read(_folder(flow, 0) / steps.STARTED)
    assert record["command"] == awaited.command("a", _folder(flow, 0)) and "pid" not in record
    assert record["awaited"] is True  # the launch record says the job ran in its driver's own process
    assert await _drive(flow, _jobs(a=entries.raising, b=entries.raising, c=entries.raising)) == 0  # nothing is left
    assert entries.ran == ["a", "b", "c"]


async def test_an_entry_that_raises_has_not_ended_its_error_goes_on_and_the_next_driver_awaits_it_again(tmp_path):
    flow, entries = _flow(tmp_path, ["a", "b"]), _Entries()
    with pytest.raises(KeyError, match="what the entry could not find"):
        await _drive(flow, _jobs(a=entries.raising, b=entries.well))
    assert entries.ran == ["a"]  # the drive was over with it
    out = _folder(flow, 0)
    assert not (out / "rc").exists() and (out / steps.STARTED).is_file()
    assert "KeyError" in (out / awaited.ERROR).read_text() and "raising" in (out / awaited.ERROR).read_text()
    # The workdir is free again. The next driver finds the job cut, awaits it again and books it as it ends now.
    assert await _drive(flow, _jobs(a=entries.badly, b=entries.well)) == 0
    assert entries.ran == ["a", "a", "b"] and [_booked(flow)[kind]["rc"] for kind in "ab"] == [3, 0]
    assert not (out / awaited.ERROR).exists() and (out / "cut-1.json").is_file()
    assert steps.read(steps.done_file(flow, "s0-a"))["cut"] == 1  # the job's record keeps that it was cut once


async def test_an_entry_that_is_cancelled_has_not_ended_and_leaves_no_code(tmp_path):
    flow, entries = _flow(tmp_path, ["a", "b"]), _Entries()
    caller = asyncio.create_task(_drive(flow, _jobs(a=entries.for_ever, b=entries.well)))
    while not entries.ran:
        await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    out = _folder(flow, 0)
    assert (out / steps.STARTED).is_file() and not (out / "rc").exists() and not (out / awaited.ERROR).exists()
    assert not _booked(flow) and entries.ran == ["a"]
    # The next driver awaits it again, at once: it does not wait for a job that ended with the driver before it.
    assert await _drive(flow, _jobs(a=entries.well, b=entries.well)) == 0
    assert entries.ran == ["a", "a", "b"] and [_booked(flow)[kind]["rc"] for kind in "ab"] == [0, 0]
    assert (out / "cut-1.json").is_file() and steps.read(out / steps.STARTED)["awaited"] is True


async def test_an_entry_that_hands_itself_over_is_awaited_again_or_ends_the_drive_when_the_spec_says_so(tmp_path):
    flow, entries = _flow(tmp_path / "again", ["a", "b"], handover="again"), _Entries()
    assert await _drive(flow, _jobs(a=entries.handing_over_once, b=entries.well)) == 0
    assert entries.ran == ["a", "a", "b"] and _booked(flow)["a"]["rc"] == 0

    stops, entries = _flow(tmp_path / "stop", ["a", "b"], handover="stop"), _Entries()
    jobs = _jobs(a=entries.handing_over_once, b=entries.well)
    assert await _drive(stops, jobs) == steps.HANDED_OVER
    assert entries.ran == ["a"] and not _booked(stops)
    assert await _drive(stops, jobs) == 0  # the next drive awaits it again, and it goes on
    assert entries.ran == ["a", "a", "b"] and [_booked(stops)[kind]["rc"] for kind in "ab"] == [0, 0]


async def test_a_caller_that_holds_the_workdir_itself_drives_the_passes_without_the_driver_s_lock(tmp_path):
    flow, entries = _flow(tmp_path, ["a", "b"]), _Entries()
    jobs = _jobs(a=entries.well, b=entries.well)
    with driver.driving(flow):  # the driver's lock is held: a driver of the usual kind is refused
        assert driver.run(flow, 0.01) == driver.EXIT_HELD
        assert await jobs.drive(functools.partial(driver.more, driver.passes(flow, jobs))) == 0
    assert entries.ran == ["a", "b"] and [_booked(flow)[kind]["rc"] for kind in "ab"] == [0, 0]


def test_a_command_that_names_no_job_to_await_is_refused(tmp_path):
    jobs = _jobs(a=_Entries().well)
    for command in (awaited.command("b", tmp_path), "bash -c true", f"other a {tmp_path}"):
        with pytest.raises(ValueError, match="no job to await"):
            jobs({}, "here", command)
    assert jobs({}, "here", awaited.command("a", tmp_path)).poll() is None
