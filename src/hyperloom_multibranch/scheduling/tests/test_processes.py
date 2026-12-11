# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's processes, adopted: recorded in ``MB-pids.jsonl`` and killed with everything they started.

The file is also read back, by a recovery over the session directory: it says which of the session's processes, the
scheduler itself included, are still running in this environment.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from hyperloom.common.owner_scope import local_owner_scope
from hyperloom_common.proctree import descendants, running
from hyperloom_multibranch.scheduling import processes
from hyperloom_multibranch.scheduling.clock import Clock
from hyperloom_multibranch.scheduling.processes import (
    SCHEDULER_BRANCH,
    UNREGISTERED_BRANCH,
    ProcessRecord,
    ProcessRegistry,
    SchedulerState,
    SchedulerStatus,
    adopting_orphans,
    live_processes,
    newest_scheduler,
)

SPAWNED_AT = 1_700_000_000.0
#: An ownership scope of a pod that is gone: another boot, so none of its pids is a process of this environment.
ANOTHER_POD = "0" * 32 + ":1:1"
CHILD_WITH_GRANDCHILD = ("sh", "-c", "sleep 60 & sleep 60")
ORPHANING = ("sh", "-c", "sleep 60 & exit 0")
LONG_SLEEP = ("sleep", "60")
#: A root that, on SIGTERM, starts a server leading a session of its own and exits: the server is orphaned at once.
LEAKS_ON_TERM = """
import pathlib, signal, subprocess, sys, time
out = pathlib.Path(sys.argv[1])
def leak(*_):
    server = subprocess.Popen(['sleep', '60'], start_new_session=True)
    out.with_suffix('.pid').write_text(str(server.pid))
    sys.exit(0)
signal.signal(signal.SIGTERM, leak)
out.write_text('ready')
time.sleep(60)
"""


@pytest.fixture
def registry(tmp_path: Path) -> ProcessRegistry:
    return ProcessRegistry(tmp_path / "MB-pids.jsonl", Clock(now=lambda: SPAWNED_AT))


def _adopted(registry: ProcessRegistry, argv: tuple[str, ...], branch: str) -> subprocess.Popen[bytes]:
    """``argv`` started in a session of its own, as the AI work socket starts a process, and adopted for ``branch``."""

    started = subprocess.Popen(argv, start_new_session=True)
    registry.adopt(started.pid, branch=branch, argv=argv)
    return started


async def _wait_for_descendants(pid: int, count: int) -> list[int]:
    deadline = time.monotonic() + 5.0
    while True:
        found = [child for child, _ in descendants(pid)]
        if len(found) >= count or time.monotonic() > deadline:
            return found
        await asyncio.sleep(0.05)


async def test_kill_branch_kills_its_grandchildren_and_spares_other_branches(
    registry: ProcessRegistry, tmp_path: Path
) -> None:
    doomed = _adopted(registry, CHILD_WITH_GRANDCHILD, "b01")
    spared = _adopted(registry, LONG_SLEEP, "b02")
    grandchildren = await _wait_for_descendants(doomed.pid, 2)
    assert grandchildren

    assert await registry.kill_branch("b01")

    assert not any(running(pid) for pid in (doomed.pid, *grandchildren))
    assert [record.branch for record in await registry.leftovers()] == ["b02"]
    assert await registry.kill_all()
    assert not running(spared.pid)
    assert await registry.leftovers() == ()


async def test_a_member_orphaned_by_its_root_is_still_a_leftover_and_killed(
    registry: ProcessRegistry, tmp_path: Path
) -> None:
    root = _adopted(registry, ORPHANING, "b01")
    root.wait()

    assert [record.pid for record in await registry.leftovers()] == [root.pid]
    assert await registry.kill_all()
    assert await registry.leftovers() == ()


async def _of_branch(registry: ProcessRegistry, branch: str) -> list[int]:
    """The leftovers of ``branch``: another test's sandbox watch may still be this process's unregistered child."""

    return [record.pid for record in await registry.leftovers() if record.branch == branch]


async def test_a_forgotten_process_whose_group_ended_is_never_taken_for_a_group_that_reused_its_id(
    registry: ProcessRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    ended = _adopted(registry, ("true",), "b01")
    ended.wait()
    registry.forget(ended.pid)
    # A later process now leads a group with the same id.
    monkeypatch.setattr(processes, "group_members", lambda pgid: [(pgid, 1, "S")] if pgid == ended.pid else [])
    signalled: list[int] = []
    monkeypatch.setattr(processes, "collect_tree", lambda roots: signalled.extend(roots) or [])
    monkeypatch.setattr(processes, "kill_tree", lambda tree: True)

    assert await _of_branch(registry, "b01") == []
    assert await registry.kill_branch("b01")
    assert signalled == []


async def test_forgetting_a_process_whose_group_still_runs_keeps_it_for_the_kills(registry: ProcessRegistry) -> None:
    root = _adopted(registry, ORPHANING, "b01")
    root.wait()
    registry.forget(root.pid)

    assert await _of_branch(registry, "b01") == [root.pid]
    assert await registry.kill_branch("b01")
    assert await _of_branch(registry, "b01") == []


async def test_kill_with_nothing_registered_or_alive_succeeds(registry: ProcessRegistry, tmp_path: Path) -> None:
    assert await registry.kill_all()
    _adopted(registry, ("true",), "b01").wait()
    assert await registry.kill_branch("b01")
    assert await registry.leftovers() == ()


async def test_an_adopted_process_is_recorded_and_killed_with_its_branch(
    registry: ProcessRegistry, tmp_path: Path
) -> None:
    agent = subprocess.Popen(CHILD_WITH_GRANDCHILD, start_new_session=True)
    try:
        grandchildren = await _wait_for_descendants(agent.pid, 2)
        record = registry.adopt(agent.pid, branch="b01", argv=CHILD_WITH_GRANDCHILD)

        row = json.loads((tmp_path / "MB-pids.jsonl").read_text(encoding="utf-8").strip())
        assert row["pid"] == row["pgid"] == record.pid == agent.pid and row["branch"] == "b01"
        assert [leftover.pid for leftover in await registry.leftovers()] == [agent.pid]
        assert await registry.kill_branch("b01")
        assert not any(running(pid) for pid in (agent.pid, *grandchildren))
        assert await registry.leftovers() == ()
    finally:
        agent.kill()
        agent.wait()


@pytest.mark.parametrize("kill", ["kill_branch", "kill_all"])
async def test_a_process_adopted_while_a_kill_scans_proc_stays_registered(
    registry: ProcessRegistry, monkeypatch: pytest.MonkeyPatch, kill: str
) -> None:
    scanning, adopted = threading.Event(), threading.Event()
    scan = processes._alive

    def slow_scan(registered: tuple[ProcessRecord, ...]) -> tuple[ProcessRecord, ...]:
        scanning.set()
        assert adopted.wait(timeout=5.0)
        return scan(registered)

    _adopted(registry, LONG_SLEEP, "b01")
    monkeypatch.setattr(processes, "_alive", slow_scan)
    killing = asyncio.create_task(registry.kill_branch("b01") if kill == "kill_branch" else registry.kill_all())
    assert await asyncio.to_thread(scanning.wait, 5.0)
    sibling = _adopted(registry, LONG_SLEEP, "b02")
    try:
        adopted.set()
        assert await killing
        monkeypatch.setattr(processes, "_alive", scan)

        assert [(r.pid, r.branch) for r in await registry.leftovers()] == [(sibling.pid, "b02")]
        assert await registry.kill_branch("b02")
        assert not running(sibling.pid)
    finally:
        sibling.kill()
        sibling.wait()


async def test_a_process_that_leads_no_group_of_its_own_is_not_adopted(registry: ProcessRegistry) -> None:
    shared = subprocess.Popen(LONG_SLEEP)
    try:
        with pytest.raises(ValueError, match="does not lead its own process group"):
            registry.adopt(shared.pid, branch="b01", argv=LONG_SLEEP)
    finally:
        shared.kill()
        shared.wait()
    with pytest.raises(ValueError, match="is not running"):
        registry.adopt(shared.pid, branch="b01", argv=LONG_SLEEP)
    assert await registry.leftovers() == ()


async def _read_when_written(path: Path) -> str:
    deadline = time.monotonic() + 5.0
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} was never written"
        await asyncio.sleep(0.05)
    return path.read_text(encoding="utf-8")


async def test_a_server_the_root_orphans_on_its_way_out_is_a_leftover_until_the_session_kill(
    registry: ProcessRegistry, tmp_path: Path
) -> None:
    ready = tmp_path / "root"
    with adopting_orphans():
        root = _adopted(registry, (sys.executable, "-c", LEAKS_ON_TERM, str(ready)), "b01")
        await _read_when_written(ready)

        root.terminate()
        assert root.wait(timeout=5.0) == 0
        server = int(await _read_when_written(ready.with_suffix(".pid")))
        assert await registry.kill_branch("b01")

        [leftover] = await registry.leftovers()
        assert (leftover.pid, leftover.pgid, leftover.branch) == (server, server, UNREGISTERED_BRANCH)
        assert leftover.argv == ("sleep", "60")
        assert await registry.kill_all()
        assert not running(server)
        assert await registry.leftovers() == ()


async def test_the_scheduler_records_itself_and_is_no_process_of_a_branch(
    registry: ProcessRegistry, tmp_path: Path
) -> None:
    registry.record_scheduler()
    _adopted(registry, LONG_SLEEP, "b01")

    scheduler, branch = (json.loads(line) for line in (tmp_path / "MB-pids.jsonl").read_text().splitlines())
    assert (scheduler["pid"], scheduler["pgid"]) == (os.getpid(), os.getpgid(0))
    assert (scheduler["branch"], scheduler["started_at"]) == (SCHEDULER_BRANCH, SPAWNED_AT)
    assert scheduler["argv"] == sys.argv and branch["branch"] == "b01"
    # It is not one of the session's processes: the kills and the leftovers are about what the session started.
    assert await registry.kill_all() and running(os.getpid())
    assert await registry.leftovers() == ()


async def test_only_the_recorded_processes_of_this_environment_that_run_are_live(tmp_path: Path) -> None:
    pids = tmp_path / "MB-pids.jsonl"
    assert live_processes(pids) == ()

    # The wall clock, because a record is answered by what /proc says about the start of the pid it names.
    registry = ProcessRegistry(pids, Clock())
    registry.record_scheduler()
    alive = _adopted(registry, LONG_SLEEP, "b01")
    _adopted(registry, ("true",), "b02").wait()

    assert [record.pid for record in live_processes(pids)] == [os.getpid(), alive.pid]

    # The pod a killed session ran in is gone, so its pids name no process here, whatever runs under them now.
    foreign = [{**json.loads(line), "owner_scope": ANOTHER_POD} for line in pids.read_text().splitlines()]
    pids.write_text("".join(f"{json.dumps(row)}\n" for row in foreign), encoding="utf-8")

    assert live_processes(pids) == ()
    assert await registry.kill_all()


def _written(pids: Path, *lines: str) -> Path:
    pids.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return pids


def _live_record() -> ProcessRecord:
    """This test process as a running session recorded it: it started before the record was written."""

    return ProcessRecord(os.getpid(), os.getpgid(0), time.time(), SCHEDULER_BRANCH, ("mb",), local_owner_scope())


def test_the_line_a_kill_cut_short_hides_none_of_the_records_before_it(tmp_path: Path) -> None:
    record = _live_record()
    pids = _written(tmp_path / "MB-pids.jsonl", json.dumps(asdict(record)), "{ truncated by the kill")

    assert live_processes(pids) == (record,)


def test_a_line_that_is_no_process_record_is_a_damaged_file(tmp_path: Path) -> None:
    pids = _written(tmp_path / "MB-pids.jsonl", json.dumps({"pid": 1, "pgid": 1}))

    with pytest.raises(ValueError, match="no process record"):
        live_processes(pids)


def test_nothing_is_read_as_gone_where_the_scope_here_is_unobservable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A /proc that hides the boot or the namespace tells this environment from none, so no pid can be dismissed."""

    pids = _written(tmp_path / "MB-pids.jsonl", json.dumps(asdict(_live_record())))
    monkeypatch.setattr(processes, "local_owner_scope", lambda: "")

    with pytest.raises(ValueError, match="unobservable"):
        live_processes(pids)


def test_a_recorded_pid_another_process_reuses_runs_nothing_of_the_session(tmp_path: Path) -> None:
    long_gone = ProcessRecord(os.getpid(), os.getpgid(0), SPAWNED_AT, "b01", ("mb",), local_owner_scope())
    pids = _written(tmp_path / "MB-pids.jsonl", json.dumps(asdict(long_gone)))

    assert live_processes(pids) == ()


def test_the_newest_scheduler_by_its_start_says_whether_the_session_still_runs(tmp_path: Path) -> None:
    """Each leg of a run records its own scheduler; the file's order is not the legs' order."""

    pids = tmp_path / "MB-pids.jsonl"
    assert newest_scheduler(pids) is None
    first_leg = ProcessRecord(os.getpid(), os.getpgid(0), SPAWNED_AT, SCHEDULER_BRANCH, ("mb",), local_owner_scope())
    branch = ProcessRecord(os.getpid(), os.getpgid(0), time.time() + 60, "b01", ("mb",), local_owner_scope())
    _written(pids, json.dumps(asdict(branch)))
    assert newest_scheduler(pids) is None

    _written(pids, json.dumps(asdict(first_leg)), json.dumps(asdict(branch)))
    assert newest_scheduler(pids) == SchedulerStatus(SPAWNED_AT, SchedulerState.ENDED)

    second_leg = _live_record()
    _written(pids, json.dumps(asdict(second_leg)), json.dumps(asdict(first_leg)), json.dumps(asdict(branch)))
    assert newest_scheduler(pids) == SchedulerStatus(second_leg.started_at, SchedulerState.RUNNING)


def test_a_scheduler_that_cannot_be_answered_from_here_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pids = tmp_path / "MB-pids.jsonl"
    foreign = {**asdict(_live_record()), "owner_scope": ANOTHER_POD}
    _written(pids, json.dumps(foreign))
    assert newest_scheduler(pids) == SchedulerStatus(foreign["started_at"], SchedulerState.OTHER_ENVIRONMENT)

    _written(pids, json.dumps({"pid": 1, "pgid": 1}))
    assert newest_scheduler(pids) == SchedulerStatus(None, SchedulerState.DAMAGED_PID_FILE)

    record = _live_record()
    _written(pids, json.dumps(asdict(record)))
    monkeypatch.setattr(processes, "local_owner_scope", lambda: "")
    assert newest_scheduler(pids) == SchedulerStatus(record.started_at, SchedulerState.UNOBSERVABLE_SCOPE)
