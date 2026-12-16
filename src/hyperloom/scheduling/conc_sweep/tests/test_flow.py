# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A list of tests run as a flow (``conc_sweep.flow``): the runner starts them in their order, as many at once as the
flow has slots, each a task of the caller's loop; a test that was cut ends the run and is not booked; and a drive that
is cancelled leaves no task behind.

No test here reads a clock: a test that must still run waits for an event, which the test sets when it is time.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from hyperloom.scheduling.conc_sweep import flow as sweep_flow
from hyperloom.scheduling.conc_sweep.flow import SweepTest, new_flow, run_tests
from hyperloom.workflow import planner, steps
from hyperloom.workflow.tests.shared_record import not_the_groups, on_shared_storage

#: The most a test waits for what must happen, in seconds: far above what it takes, and no part of what is held.
PATIENCE = 60.0
ARMS = (("baseline", "r"), ("optimized", "c"))
TESTS = [SweepTest(arm, commit, (conc,)) for conc in (16, 4, 32) for arm, commit in ARMS]


def _measured(test: SweepTest) -> dict[str, Any]:
    return {"rc": 0, "points": {str(conc): "succeeded" for conc in test.concs}}


def _state(flow: steps.Flow) -> dict[str, Any]:
    booked, state = steps.latest_state(flow)
    assert booked == 1
    return state


def test_the_module_is_a_planner_of_the_workflow_runner():
    assert planner.load(sweep_flow.MODULE) is sweep_flow


def test_the_runner_reads_the_bound_of_a_test_from_the_planner_by_its_name(tmp_path: Path):
    """No line of the module uses ``JOB_HOURS``: the runner asks its planner for it by that name. Without it a test
    would have the runner's own bound of a job, which a sweep's test may outlast."""

    flow = new_flow(tmp_path / "runs", TESTS[:1], 1)

    assert flow.constant("JOB_HOURS")[sweep_flow.TEST] == sweep_flow.JOB_HOURS[sweep_flow.TEST]
    assert sweep_flow.JOB_HOURS[sweep_flow.TEST] > steps.DEFAULT_JOB_HOURS
    assert "JOB_HOURS" in sweep_flow.__all__


async def test_the_tests_start_in_their_order_as_many_at_once_as_the_flow_has_slots(tmp_path: Path):
    flow = new_flow(tmp_path / "runs", TESTS, 2)
    started: list[str] = []
    running = peak = 0

    async def run_test(test: SweepTest) -> Mapping[str, Any]:
        nonlocal running, peak
        started.append(test.name)
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0)
        running -= 1
        return _measured(test)

    assert await asyncio.wait_for(run_tests(flow, run_test), PATIENCE) == 0

    assert started == [test.name for test in TESTS] and peak == 2
    assert list(_state(flow)["tests"]) == started
    assert {job["ran_on"] for job in _state(flow)["jobs"]} == {"slot-1", "slot-2"}


async def test_the_next_test_is_started_in_the_turn_of_the_loop_the_one_before_it_ended_in(tmp_path: Path):
    """A slot is handed straight on: whatever the loop has ready as a test ends, a stop of the sweep among it, finds
    the next test started. A drive that woke for the end a turn later would start it after that, or not at all."""

    flow = new_flow(tmp_path / "runs", TESTS[:2], 1)
    second = flow.workdir / "run" / f"s0-{TESTS[1].name}" / steps.STARTED
    started_by_the_next_turn: list[bool] = []

    async def run_test(test: SweepTest) -> Mapping[str, Any]:
        if test == TESTS[0]:  # made ready before this test ends, so it runs first thing in the loop's next turn
            asyncio.get_running_loop().call_soon(lambda: started_by_the_next_turn.append(second.is_file()))
        return _measured(test)

    assert await asyncio.wait_for(run_tests(flow, run_test), PATIENCE) == 0

    assert started_by_the_next_turn == [True]


async def test_a_test_that_was_cut_ends_the_run_and_nothing_starts_after_it(tmp_path: Path):
    flow = new_flow(tmp_path / "runs", TESTS, 1)
    started: list[str] = []

    async def run_test(test: SweepTest) -> Mapping[str, Any] | None:
        started.append(test.name)
        return _measured(test) if len(started) == 1 else None

    assert await asyncio.wait_for(run_tests(flow, run_test), PATIENCE) == steps.HANDED_OVER

    assert started == ["baseline-c16", "optimized-c16"]
    assert [path.stem for path in (flow.workdir / "done").glob("*.json")] == ["s0-baseline-c16"]
    assert steps.latest_state(flow)[0] == 0


async def test_a_cancelled_drive_takes_its_tests_with_it_and_each_is_left_as_cut(tmp_path: Path):
    flow = new_flow(tmp_path / "runs", TESTS, 2)
    running = asyncio.Event()
    never = asyncio.Event()
    cancelled: list[str] = []

    async def run_test(test: SweepTest) -> Mapping[str, Any]:
        running.set()
        try:
            await never.wait()
        except asyncio.CancelledError:
            cancelled.append(test.name)
            raise
        return _measured(test)

    drive = asyncio.ensure_future(run_tests(flow, run_test))
    await asyncio.wait_for(running.wait(), PATIENCE)
    await asyncio.sleep(0)  # the second slot's test starts too
    drive.cancel()
    with pytest.raises(asyncio.CancelledError):
        await drive

    assert sorted(cancelled) == ["baseline-c16", "optimized-c16"]
    for name in cancelled:
        assert (flow.workdir / "run" / f"s0-{name}" / "rc").read_text().strip() == str(steps.HANDED_OVER)
    assert not [task for task in asyncio.all_tasks() if task is not asyncio.current_task()], "no task is left"


async def test_a_test_whose_process_died_with_it_is_started_again_by_the_next_drive_on_its_run(tmp_path: Path):
    """A test's launch record says the driver awaits it. So a job that left no ``rc``, as one whose process was
    killed leaves none, is pending again when a driver next starts on the run: no launch is waited for, and nothing
    is booked as lost."""

    flow = new_flow(tmp_path / "runs", TESTS[:1], 1)
    job = flow.workdir / "run" / f"s0-{TESTS[0].name}"
    running = asyncio.Event()
    records: list[Mapping[str, Any]] = []

    async def killed(test: SweepTest) -> Mapping[str, Any]:
        records.append(steps.read(job / steps.STARTED))
        running.set()
        await asyncio.Event().wait()
        return _measured(test)

    drive = asyncio.ensure_future(run_tests(flow, killed))
    await asyncio.wait_for(running.wait(), PATIENCE)
    drive.cancel()
    with pytest.raises(asyncio.CancelledError):
        await drive
    (job / "rc").unlink()  # a cancelled task leaves the rc of a cut job; a killed process leaves none

    assert records[0]["awaited"] is True
    assert await asyncio.wait_for(run_tests(flow, _async(_measured)), PATIENCE) == 0
    assert list(_state(flow)["tests"]) == [TESTS[0].name]
    assert steps.tries(flow, {"id": f"s0-{TESTS[0].name}"}).get("cut") == 1


async def test_each_run_has_a_folder_of_its_own_beside_the_earlier_ones(tmp_path: Path):
    first = new_flow(tmp_path / "runs", TESTS[:1], 1)
    second = new_flow(tmp_path / "runs", TESTS[1:2], 1)

    assert (first.workdir.parent.name, second.workdir.parent.name) == ("run-1", "run-2")
    assert await run_tests(second, _async(_measured)) == 0
    assert list(_state(second)["tests"]) == ["optimized-c16"]
    assert steps.load(second.workdir.parent / sweep_flow.SPEC_FILE, sweep_flow).spec == second.spec


async def test_on_shared_storage_a_run_s_record_is_the_group_s_whatever_the_umask(tmp_path: Path):
    """The session's next leg may be another account of its group, and it takes the sweep up in the runs' folder:
    the run's own folder, its spec and what the tests left are the group's to write."""
    with on_shared_storage(tmp_path) as shared:
        flow = new_flow(shared / "runs", TESTS[:2], 1)

        assert await asyncio.wait_for(run_tests(flow, _async(_measured)), PATIENCE) == 0

        assert (flow.workdir.parent / sweep_flow.SPEC_FILE).is_file() and list(flow.workdir.rglob("test.json"))
        assert not_the_groups(shared / "runs") == []


def _async(measure):
    async def run_test(test: SweepTest) -> Mapping[str, Any]:
        return measure(test)

    return run_test
