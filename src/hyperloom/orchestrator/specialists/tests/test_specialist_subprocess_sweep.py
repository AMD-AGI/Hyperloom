# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The subprocess dispatcher's sweep after a specialist ends: what its launch detached is ended, and a sweep that never
returns does not keep the specialist's result from being collected."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

import pytest

from hyperloom.common.agent_isolation import AccountIsolation
from hyperloom.agent_runtime import launch_env
from hyperloom.agent_runtime.launch_env import PreparedLaunch
from hyperloom.orchestrator.specialists import subprocess_ as ss
from hyperloom.orchestrator.specialists.subprocess_ import SpecialistSubprocessDispatcher
from hyperloom.orchestrator.specialists.subprocess_types import SpecialistSpawn


class _SameUidRunAs:
    """A demoted launch whose account is the test's own uid, so no privilege is needed to run it."""

    user = "specialist"
    uid = os.getuid()

    def command(self, cmd):
        return list(cmd)

    def popen_kwargs(self):
        return {}


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="procfs is Linux-only")
@pytest.mark.parametrize("demoted", [False, True], ids=["app_user", "demoted"])
async def test_natural_exit_reaps_detached_descendant(monkeypatch, tmp_path, demoted):
    """A heartbeat loop detached before the CLI exits does not outlive the specialist; another run's loop does."""
    import os
    import signal
    import time
    from hyperloom_common.proctree import running

    pid_path = tmp_path / "heartbeat.pid"
    child_code = (
        "import pathlib, subprocess, sys\n"
        f"pathlib.Path({str(pid_path)!r}).write_text(subprocess.run("
        "['sh','-c','setsid nohup \"$0\" -c \"$1\" </dev/null >/dev/null 2>&1 & echo $!',"
        "sys.executable,'import time; time.sleep(300)'],"
        "capture_output=True,text=True,check=True).stdout.strip())\n"
    )
    real_popen = ss.subprocess.Popen

    def spawn(cmd, *args, **kwargs):
        if cmd != ["unused"]:
            return real_popen(cmd, *args, **kwargs)
        child = real_popen(
            [sys.executable, "-c", child_code],
            env=kwargs["env"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        child.wait(timeout=5)
        return child

    monkeypatch.setattr(ss.subprocess, "Popen", spawn)
    if demoted:
        monkeypatch.setattr(ss, "resolve_launch_isolation", lambda: AccountIsolation(_SameUidRunAs()))
        monkeypatch.setattr(launch_env, "_demote", lambda *args: {})
        # The app's uid cannot read a demoted child's environ.
        monkeypatch.setattr(launch_env, "marked_pids", lambda key, value: [])
    dispatcher = SpecialistSubprocessDispatcher(
        ss.SpecialistSubprocessConfig(agent_backend="claude", poll_interval_seconds=0.05)
    )
    monkeypatch.setattr(dispatcher, "_build_claude_cmd", lambda **kw: ["unused"])
    monkeypatch.setattr(ss, "collect_patches", lambda *args, **kwargs: ([], {}))
    bystander = real_popen(
        [sys.executable, "-c", "import time; time.sleep(300)"],
        env={**os.environ, "HYPERLOOM_REAP_MARK": "another-run"},
        start_new_session=True,
    )
    heartbeat_pid = 0
    try:
        result = await dispatcher.run(
            SpecialistSpawn(
                task_id="detached-heartbeat",
                workspace=tmp_path,
                worktree=None,
                worktree_base=None,
                system_prompt="system",
                user_prompt="user",
            )
        )
        deadline = time.monotonic() + 5
        while not pid_path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        heartbeat_pid = int(pid_path.read_text())
        assert result.exit_code == 0
        assert running(heartbeat_pid) is False
        assert running(bystander.pid) is True
    finally:
        if heartbeat_pid and running(heartbeat_pid):
            os.kill(heartbeat_pid, signal.SIGKILL)
        bystander.kill()
        bystander.wait(timeout=5)


@pytest.mark.asyncio
async def test_a_sweep_that_never_returns_does_not_hold_back_the_done_file(monkeypatch, tmp_path, caplog):
    """The specialist wrote its done file and exited; a straggler sweep stuck in the kernel must not keep it unbooked."""
    import threading

    done = {"intent_type": "specialist_done", "payload": {"summary": "finished", "proposal_set": []}}
    child_code = (
        f"import pathlib; pathlib.Path({str(tmp_path / 'specialist_done.json')!r}).write_text({json.dumps(done)!r})"
    )
    real_popen = ss.subprocess.Popen

    def spawn(cmd, *args, **kwargs):
        return real_popen([sys.executable, "-c", child_code], stdout=subprocess.DEVNULL, start_new_session=True)

    stuck = threading.Event()
    monkeypatch.setattr(ss.subprocess, "Popen", spawn)
    monkeypatch.setattr(PreparedLaunch, "reap_marked", lambda self, mark: stuck.wait(30))
    monkeypatch.setattr(launch_env, "STRAGGLER_SWEEP_BOUND_SEC", 0.2)
    dispatcher = SpecialistSubprocessDispatcher(
        ss.SpecialistSubprocessConfig(agent_backend="claude", poll_interval_seconds=0.05)
    )
    monkeypatch.setattr(dispatcher, "_build_claude_cmd", lambda **kw: ["unused"])
    monkeypatch.setattr(ss, "collect_patches", lambda *args, **kwargs: ([], {}))
    try:
        with caplog.at_level("WARNING", logger=launch_env.log.name):
            result = await asyncio.wait_for(
                dispatcher.run(
                    SpecialistSpawn(
                        task_id="stuck-sweep",
                        workspace=tmp_path,
                        worktree=None,
                        worktree_base=None,
                        system_prompt="system",
                        user_prompt="user",
                    )
                ),
                10,
            )
    finally:
        stuck.set()
    assert result.done_payload["summary"] == "finished"
    assert result.exit_code == 0
    assert "stuck-sweep: the sweep for processes its launch left behind outlasted" in caplog.text
