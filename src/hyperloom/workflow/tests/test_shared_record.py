# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A flow's record on shared storage is the group's, whatever the umask.

A flow is carried on by whoever runs its command next, and on shared storage that may be another account of the
group than the one that began it: a later leg of a session, or a hosted run its host starts again. That account
takes the driver's lock and the nodes' lock, books into the folders the first one made and replaces its records.
These tests write a record as a plain account does (umask 022) below a directory set up to be shared, and read
the modes: every file is the group's to write and every folder ``2775``, the ones a launched job makes itself
too. Anywhere else a record is what the umask leaves of ``664`` and ``775``: as it was under any umask that takes
the others' write bit, the tests' own among them.
"""

from __future__ import annotations

import json
import stat
import types
from pathlib import Path

import pytest

from hyperloom.workflow import __main__ as runner
from hyperloom.workflow import awaited, driver, fixed, planner, steps
from hyperloom.workflow.tests.shared_record import (
    not_a_plain_create_s,
    not_the_groups,
    on_shared_storage,
    on_storage_of_its_own,
)

JOB = "hyperloom.workflow.tests.toy_job"
POLL = 0.02


def _awaited_steps() -> types.ModuleType:
    """The planner of fixed steps, whose jobs the caller awaits."""
    module = types.ModuleType("fixed_steps_awaited")
    for name in (*planner.REQUIRED, "ENDED", "FAILED"):
        setattr(module, name, getattr(fixed, name))
    module.command_of = lambda spec, state, job: awaited.command(job["kind"], fixed.job_dir(spec, job))
    return module


def _spec(directory: Path, listed: list[dict], **over) -> Path:
    """A flow file of fixed steps for the toy job, in ``directory``; the flow's folder is ``flow`` beside it."""
    log = str(directory / "calls.log")
    spec = {
        "workdir": "flow",
        "nodes": ["here"],
        "job": JOB,
        "steps": [{**step, "config": {"log": log, **step.get("config", {})}} for step in listed],
        **over,
    }
    path = directory / "flow.json"
    path.write_text(json.dumps(spec))
    return path


def _step(name: str, **config) -> dict:
    return {"id": name, "kind": name, "config": config}


async def _await_each(flow: steps.Flow, fails: str = "") -> int:
    async def entry(kind: str, out: Path) -> int:
        if kind == fails:
            raise RuntimeError(f"{kind} was cut")
        return 0

    kinds = [step["kind"] for step in flow.spec["steps"]]
    jobs = awaited.Awaited({kind: (lambda out, kind=kind: entry(kind, out)) for kind in kinds})
    with driver.driving(flow, jobs) as more:
        return await jobs.drive(more)


async def test_the_record_of_jobs_the_caller_awaits_is_the_group_s_with_its_locks_and_a_failed_job_s_error(tmp_path):
    with on_shared_storage(tmp_path) as shared:
        flow = steps.load(_spec(shared, [_step("first"), _step("second")]), _awaited_steps())
        try:
            await _await_each(flow, fails="second")
        except RuntimeError:
            pass

        assert (steps.nodes_dir(flow) / steps.POOL_LOCK).is_file() and steps.lock_file(flow).is_file()
        assert (fixed.job_dir(flow.spec, fixed.plan_block(flow.spec, {}, 1)[0]) / awaited.ERROR).is_file()
        assert not_the_groups(flow.workdir) == []


@pytest.mark.parametrize("launch", ["{command}", "umask 077; {command}"], ids=["here", "under-a-umask-of-its-own"])
def test_what_a_launched_job_makes_in_its_folder_is_the_group_s_too(tmp_path, launch):
    """Also where the launch line starts the step under a umask of its own, as an account on another machine has
    one: the step's script sets the umask of a child that writes shared storage. The script itself is executed,
    so it alone is not the group's to write: the group reads it, and the next account replaces it whole."""
    with on_shared_storage(tmp_path) as shared:
        said = {"id": "a", "kind": "say", "config": {"say": "a said"}}
        flow = steps.load(_spec(shared, [said], launch=launch), fixed)

        assert driver.run(flow, POLL) == 0

        folder = fixed.job_dir(flow.spec, fixed.plan_block(flow.spec, {}, 0)[0])
        assert {"rc", "result.json", steps.JOB_LOG} <= {path.name for path in folder.iterdir()}
        assert stat.S_IMODE((folder / "step.sh").stat().st_mode) == 0o644
        assert not_the_groups(flow.workdir) == []


def test_a_round_s_go_ahead_is_the_group_s_in_a_flow_that_has_not_run_yet(tmp_path):
    with on_shared_storage(tmp_path) as shared:
        spec = _spec(shared, [_step("first")])

        assert runner.main(["go", str(spec), "--planner", fixed.MODULE, "1", "someone:", "go", "on"]) == 0

        assert (shared / "flow" / "go" / "round1").read_text().endswith("someone: go on\n")
        assert not_the_groups(shared / "flow") == []


async def test_outside_shared_storage_a_record_is_what_the_umask_leaves_it_as_a_plain_create_s_is(tmp_path):
    """Nothing is opened to the group there, and nothing is closed either: a step that a launch line runs as
    another account reads its config as it could before."""
    with on_storage_of_its_own(tmp_path) as own:
        flow = steps.load(_spec(own, [_step("first"), _step("second")]), _awaited_steps())

        assert await _await_each(flow) == 0
        assert (steps.nodes_dir(flow) / steps.POOL_LOCK).is_file()
        assert (fixed.job_dir(flow.spec, fixed.plan_block(flow.spec, {}, 0)[0]) / "config.json").is_file()
        assert not_a_plain_create_s(flow.workdir) == []
