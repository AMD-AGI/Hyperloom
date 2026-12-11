# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Coverage for specialist_subprocess process teardown on a cancel: a cancelled specialist never starts, or is stopped
before its result is harvested."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from concurrent.futures import CancelledError
from unittest.mock import Mock

import pytest

from hyperloom.common.deadline import CancelScope, use_cancel_scope
from hyperloom.agent_runtime.reap import ExecutionCleanupUnconfirmed

from hyperloom.orchestrator.specialists import subprocess_ as ss
from hyperloom.orchestrator.specialists.subprocess_types import SpecialistSpawn


@pytest.mark.asyncio
async def test_pre_cancelled_specialist_never_starts(monkeypatch, tmp_path):
    scope = CancelScope()
    scope.cancel(reason="session_stopped")
    local_spawn = Mock(side_effect=AssertionError("cancelled specialist must not spawn"))
    dispatcher = ss.SpecialistSubprocessDispatcher(ss.SpecialistSubprocessConfig(agent_backend="claude"))
    monkeypatch.setattr(dispatcher, "_build_claude_cmd", lambda **kw: ["unused"])
    monkeypatch.setattr(ss.subprocess, "Popen", local_spawn)
    with use_cancel_scope(scope), pytest.raises(CancelledError, match="session_stopped"):
        await dispatcher.run(
            SpecialistSpawn(
                task_id="cancelled-specialist",
                workspace=tmp_path,
                worktree=None,
                worktree_base=None,
                system_prompt="system",
                user_prompt="user",
            )
        )
    local_spawn.assert_not_called()
    assert not scope.has_listeners


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["running", "done_grace"])
@pytest.mark.parametrize("confirmed_dead", [True, False])
@pytest.mark.parametrize("cancel_kind", ["scope", "direct"])
async def test_specialist_scope_cancel_stops_before_harvest(monkeypatch, tmp_path, phase, confirmed_dead, cancel_kind):
    scope = CancelScope()
    dispatcher = ss.SpecialistSubprocessDispatcher(
        ss.SpecialistSubprocessConfig(agent_backend="claude", poll_interval_seconds=0.01)
    )
    run = None
    entered = asyncio.Event()
    kill = Mock()
    harvest = Mock(side_effect=AssertionError("cancelled specialist must not harvest results"))
    monkeypatch.setattr(ss, "collect_patches", harvest)
    monkeypatch.setattr(dispatcher, "_build_claude_cmd", lambda **kw: ["unused"])
    child = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.readline()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    def spawn(*args, **kwargs):
        entered.set()
        return child

    def kill_child(proc):
        kill(proc)
        if confirmed_dead:
            proc.terminate()
            proc.wait(timeout=3)
        return confirmed_dead

    monkeypatch.setattr(ss.subprocess, "Popen", spawn)
    monkeypatch.setattr(ss, "kill_tree_of", kill_child)
    if phase == "done_grace":
        (tmp_path / "specialist_done.json").write_text('{"summary": "not accepted"}', encoding="utf-8")
    try:
        with use_cancel_scope(scope):
            run = asyncio.create_task(
                dispatcher.run(
                    SpecialistSpawn(
                        task_id="running-specialist",
                        workspace=tmp_path,
                        worktree=None,
                        worktree_base=None,
                        system_prompt="system",
                        user_prompt="user",
                    )
                )
            )
        await asyncio.wait_for(entered.wait(), 3)
        await asyncio.sleep(0.03)
        assert scope.has_listeners
        if cancel_kind == "scope":
            scope.cancel(reason="session_stopped")
        else:
            run.cancel()
        cancelled_error = CancelledError if cancel_kind == "scope" else asyncio.CancelledError
        expected = cancelled_error if confirmed_dead else ExecutionCleanupUnconfirmed
        with pytest.raises(expected):
            await asyncio.wait_for(asyncio.shield(run), 3)
        kill.assert_called_once_with(child)
        assert (child.poll() is not None) is confirmed_dead
        harvest.assert_not_called()
        assert not scope.has_listeners
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=3)
        child.stdin.close()
        if run is not None:
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
