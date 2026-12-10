# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The reap loop and the tree kill: when a CLI counts as silent or past its deadline, and what an unconfirmed kill
or a cancel does."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from hyperloom.common.deadline import CancelScope, use_cancel_scope
from hyperloom.common.deadline import Deadline
from hyperloom.orchestrator.specialists import reap as reap_module
from hyperloom.orchestrator.specialists.reap import (
    ExecutionCleanupUnconfirmed,
    ReapKillUnconfirmed,
    ReapPolicy,
    kill_tree_of,
    reap,
)
from hyperloom.orchestrator.specialists.reap_watch import ReapWatch


class _FakeProc:
    """Minimal stand-in for ``subprocess.Popen`` for reaper unit tests."""

    def __init__(self) -> None:
        self.pid = os.getpid()
        self.returncode: int | None = None
        self.alive = True

    def poll(self) -> int | None:
        if self.alive:
            return None
        self.returncode = 0
        return 0


async def test_reap_loop_process_log_activity_prevents_stale_kill(
    tmp_path: Path,
):
    """A specialist that streams to process.log but never self-writes heartbeat.json must NOT be reaped as stale."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    process_log = workspace / "process.log"
    process_log.write_text("start\n", encoding="utf-8")

    policy = ReapPolicy(poll_interval_seconds=0.2, quiet_window_seconds=1.0)
    proc = _FakeProc()

    async def _keep_streaming() -> None:
        # Touch process.log past the stale threshold, then exit cleanly.
        for i in range(15):  # ~3s, 3x the stale threshold
            process_log.write_text(f"line {i}\n", encoding="utf-8")
            await asyncio.sleep(0.2)
        proc.alive = False

    writer = asyncio.create_task(_keep_streaming())
    outcome = await reap(
        proc,
        ReapWatch(workspace=workspace, done_files=()),
        policy,
        deadline=Deadline.after(60.0),
        started=time.monotonic(),
    )
    _ = await writer

    assert outcome["stale_heartbeat"] is False, outcome
    assert outcome["timed_out"] is False, outcome
    assert outcome["exit_code"] == 0


async def test_reap_loop_kills_when_no_activity_at_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """With neither heartbeat.json nor process.log activity, the reaper still reaps a silent/hung subprocess as stale."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    # No process.log, no heartbeat.json — total silence.

    policy = ReapPolicy(poll_interval_seconds=0.2, quiet_window_seconds=0.5)
    proc = _FakeProc()  # stays alive; only staleness can stop it

    # Stub the tree kill so the reaper never signals a real process group.
    killed = {"v": False}

    def _fake_kill(p: Any) -> None:
        killed["v"] = True
        p.alive = False

    monkeypatch.setattr(reap_module, "kill_tree_of", _fake_kill)

    outcome = await reap(
        proc,
        ReapWatch(workspace=workspace, done_files=()),
        policy,
        deadline=Deadline.after(60.0),
        started=time.monotonic(),
    )
    assert outcome["stale_heartbeat"] is True, outcome
    assert killed["v"] is True


def _silent_log(workspace: Path, *, age_sec: float) -> Path:
    """A ``process.log`` whose last write was ``age_sec`` ago."""
    workspace.mkdir()
    log = workspace / "process.log"
    log.write_text("event\n", encoding="utf-8")
    then = time.time() - age_sec
    os.utime(log, (then, then))
    return log


def _cli(code: str) -> subprocess.Popen:
    """An agent CLI stand-in in its own session, as the dispatcher launches one."""
    return subprocess.Popen([sys.executable, "-c", code], start_new_session=True)


def _end(proc: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)


async def _reap(proc: subprocess.Popen, workspace: Path, *, deadline_sec: float) -> dict[str, Any]:
    return await reap(
        proc,
        ReapWatch(workspace=workspace, done_files=()),
        ReapPolicy(poll_interval_seconds=0.1, quiet_window_seconds=1.0),
        deadline=Deadline.after(deadline_sec),
        started=time.monotonic(),
    )


async def test_reap_loop_keeps_a_cli_waiting_on_a_tool_it_started_after_its_last_output(tmp_path: Path):
    """A long tool call leaves process.log silent; the tool the CLI started after that output keeps it alive."""
    workspace = tmp_path / "ws"
    _silent_log(workspace, age_sec=60.0)
    proc = _cli("import subprocess; subprocess.run(['sleep', '30'])")
    try:
        outcome = await _reap(proc, workspace, deadline_sec=3.0)
    finally:
        _end(proc)
    assert (outcome["stale_heartbeat"], outcome["timed_out"]) == (False, True)


async def test_reap_loop_reaps_a_silent_cli_whose_children_predate_its_last_output(tmp_path: Path):
    """A child older than the CLI's last output is not a tool call in flight, so silence still reaps the CLI."""
    from hyperloom_common.proctree import descendants

    workspace = tmp_path / "ws"
    proc = _cli("import subprocess; subprocess.run(['sleep', '30'])")
    try:
        deadline = time.monotonic() + 5.0
        while not descendants(proc.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(1.0)
        _silent_log(workspace, age_sec=0.0)
        outcome = await _reap(proc, workspace, deadline_sec=10.0)
    finally:
        _end(proc)
    assert (outcome["stale_heartbeat"], outcome["timed_out"]) == (True, False)


async def test_reap_loop_reaps_a_hung_cli_while_something_refreshes_heartbeat_json(tmp_path: Path):
    """heartbeat.json is writable by the agent, so a loop refreshing it does not keep a hung CLI alive."""
    workspace = tmp_path / "ws"
    _silent_log(workspace, age_sec=60.0)
    heartbeat = workspace / "heartbeat.json"
    proc = _cli("import time; time.sleep(30)")

    async def _refresh() -> None:
        while True:
            heartbeat.write_text('{"status": "running"}\n', encoding="utf-8")
            await asyncio.sleep(0.1)

    writer = asyncio.create_task(_refresh())
    try:
        outcome = await _reap(proc, workspace, deadline_sec=3.0)
    finally:
        writer.cancel()
        await asyncio.gather(writer, return_exceptions=True)
        _end(proc)
    assert (outcome["stale_heartbeat"], outcome["timed_out"]) == (True, False)


def test_kill_exited_root_cannot_confirm_descendants(monkeypatch):
    proc = Mock(pid=4242)
    proc.poll.return_value = 0
    collect = Mock()
    monkeypatch.setattr(reap_module, "collect_tree", collect)
    with pytest.raises(ExecutionCleanupUnconfirmed, match="exited root"):
        kill_tree_of(proc)
    collect.assert_not_called()


@pytest.mark.parametrize("confirmed_dead", [True, False])
def test_kill_reuses_tree_cleanup_confirmation(monkeypatch, confirmed_dead):
    from hyperloom_common.proctree import Tree

    proc = Mock(pid=4242)
    proc.poll.return_value = None
    monkeypatch.setattr(
        reap_module, "collect_tree", Mock(return_value=Tree(((4242, 1), (4243, 2)), (4242,), frozenset({4242})))
    )
    monkeypatch.setattr(reap_module, "kill_tree", Mock(return_value=confirmed_dead))
    if confirmed_dead:
        assert kill_tree_of(proc) is True
    else:
        with pytest.raises(ExecutionCleanupUnconfirmed, match="tree cleanup unconfirmed"):
            kill_tree_of(proc)


@pytest.mark.parametrize("failure", [OSError("procfs unreadable"), subprocess.TimeoutExpired("specialist", 1)])
def test_kill_does_not_confirm_failed_collection_or_wait(monkeypatch, failure):
    from hyperloom_common.proctree import Tree

    proc = Mock(pid=4242)
    proc.poll.return_value = None
    if isinstance(failure, OSError):
        collect = Mock(side_effect=failure)
    else:
        collect = Mock(return_value=Tree(((4242, 1),), (4242,), frozenset({4242})))
        proc.wait.side_effect = failure
    monkeypatch.setattr(reap_module, "collect_tree", collect)
    monkeypatch.setattr(reap_module, "kill_tree", Mock(return_value=True))
    with pytest.raises(ExecutionCleanupUnconfirmed, match="tree cleanup failed"):
        kill_tree_of(proc)


def test_kill_missing_process_identity_cannot_confirm_tree(monkeypatch):
    from hyperloom_common.proctree import Tree

    proc = Mock(pid=4242)
    proc.poll.return_value = None
    monkeypatch.setattr(reap_module, "collect_tree", Mock(return_value=Tree((), (), frozenset({4242}))))
    kill = Mock()
    monkeypatch.setattr(reap_module, "kill_tree", kill)
    with pytest.raises(ExecutionCleanupUnconfirmed, match="tree cleanup unconfirmed"):
        kill_tree_of(proc)
    kill.assert_not_called()


@pytest.mark.parametrize("ending", ["deadline", "silence"])
async def test_reap_loop_kill_left_unconfirmed_raises_the_kills_error_carrying_the_decision(
    monkeypatch, tmp_path, ending
):
    """A caller of the base class sees the kill's own message and group; the loop's decision rides on the raise."""

    def doubt(proc):
        raise ExecutionCleanupUnconfirmed(f"specialist pid={proc.pid}: tree cleanup unconfirmed", tree_pgid=proc.pid)

    monkeypatch.setattr(reap_module, "kill_tree_of", doubt)
    monkeypatch.setattr(reap_module, "cli_alive", lambda *args, **kwargs: ending == "deadline")
    policy = ReapPolicy(poll_interval_seconds=0.01, quiet_window_seconds=0.0 if ending == "silence" else 300.0)
    proc = Mock(pid=4242, returncode=None)
    proc.poll.return_value = None
    with pytest.raises(ExecutionCleanupUnconfirmed, match=r"^specialist pid=4242: tree cleanup unconfirmed$") as caught:
        await reap(
            proc,
            ReapWatch(workspace=tmp_path, done_files=()),
            policy,
            deadline=Deadline.after(0.0 if ending == "deadline" else 600.0),
            started=time.monotonic(),
        )
    assert isinstance(caught.value, ReapKillUnconfirmed)
    assert caught.value.tree_pgid == 4242
    outcome = caught.value.outcome
    assert (outcome["timed_out"], outcome["stale_heartbeat"]) == (ending == "deadline", ending == "silence")
    assert ("at its deadline" if ending == "deadline" else "heartbeat stale") in outcome["error"]


class _NeverExits:
    pid = -1
    returncode = None

    def poll(self):
        return None


@pytest.mark.parametrize("done_file", [False, True])
async def test_a_cancel_is_noticed_within_the_stop_gate_poll_not_the_reap_poll(tmp_path, done_file):
    # The dispatcher's cancel grace budgets one STOP_GATE_POLL_SECONDS for noticing, so neither the reap poll nor the
    # done-file grace may hold a cancelled specialist longer than that before its teardown starts.
    from hyperloom_common.proctree import STOP_GATE_POLL_SECONDS

    done = tmp_path / "done.json"
    if done_file:
        done.write_text("{}", encoding="utf-8")
    # Without a done-file the loop sits in its reap poll; with one it sits in the done-file grace.
    poll = 0.01 if done_file else 30.0
    policy = ReapPolicy(poll_interval_seconds=poll, quiet_window_seconds=900.0)
    scope = CancelScope()
    watch = ReapWatch(workspace=tmp_path, done_files=(done,))
    with use_cancel_scope(scope):
        reaping = asyncio.create_task(reap(_NeverExits(), watch, policy, deadline=None, started=time.monotonic()))
        await asyncio.sleep(0.2)
        cancelled_at = time.monotonic()
        scope.cancel(reason="coordinator_stop")
        with pytest.raises(CancelledError):
            await asyncio.wait_for(reaping, timeout=5.0)
    assert time.monotonic() - cancelled_at <= STOP_GATE_POLL_SECONDS + 0.25
