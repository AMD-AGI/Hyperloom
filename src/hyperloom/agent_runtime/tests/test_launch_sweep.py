# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The sweep after a launch ends: what carries the launch's reap mark is ended, another run's is not, and a sweep that
never returns is given up on."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from hyperloom_common.proctree import REAP_MARK_ENV, running
from hyperloom.common.isolation.agent_isolation import AccountIsolation, NoIsolation
from hyperloom.agent_runtime import launch_env
from hyperloom.agent_runtime.launch_env import LaunchPlace, PreparedLaunch, compose_launch_env, prepare_launch


class _SameUidRunAs:
    """A demoted launch whose account is the test's own uid, so no privilege is needed to run it."""

    user = "specialist"
    uid = os.getuid()

    def command(self, cmd):
        return list(cmd)

    def popen_kwargs(self):
        return {}


@pytest.mark.skipif(sys.platform == "win32", reason="procfs is Linux-only")
@pytest.mark.skipif(os.getuid() == 0, reason="pid 1 has to belong to another uid")
def test_demoted_reap_signals_only_pids_the_specialist_account_owns(monkeypatch):
    """The account can write into the scan's stdout, so a pid it prints is believed only if that account owns it."""
    from hyperloom_common.proctree import Tree

    own = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    roots: list[list[int]] = []
    monkeypatch.setattr(launch_env, "LIST_MARKED_SCRIPT", f"echo 1; echo {own.pid}")
    monkeypatch.setattr(launch_env, "collect_tree", lambda pids: roots.append(list(pids)) or Tree((), (), frozenset()))
    monkeypatch.setattr(launch_env, "kill_tree", lambda tree: True)
    try:
        PreparedLaunch(AccountIsolation(_SameUidRunAs())).reap_marked("mark")
    finally:
        own.kill()
        own.wait(timeout=5)
    assert roots == [[own.pid]]


@pytest.mark.skipif(sys.platform == "win32", reason="procfs is Linux-only")
@pytest.mark.parametrize("demoted", [False, True], ids=["app_user", "demoted"])
async def test_the_sweep_after_a_natural_exit_ends_what_the_cli_detached_and_spares_another_runs(
    monkeypatch, tmp_path, demoted
):
    """A heartbeat loop detached before the CLI exits does not outlive the launch's sweep; another run's loop does."""
    pid_path = tmp_path / "heartbeat.pid"
    child_code = (
        "import pathlib, subprocess, sys\n"
        f"pathlib.Path({str(pid_path)!r}).write_text(subprocess.run("
        "['sh','-c','setsid nohup \"$0\" -c \"$1\" </dev/null >/dev/null 2>&1 & echo $!',"
        "sys.executable,'import time; time.sleep(300)'],"
        "capture_output=True,text=True,check=True).stdout.strip())\n"
    )
    if demoted:
        isolation = AccountIsolation(_SameUidRunAs())
        monkeypatch.setattr(launch_env, "_demote", lambda *args: {})
        # The app's uid cannot read a demoted child's environ.
        monkeypatch.setattr(launch_env, "marked_pids", lambda key, value: [])
    else:
        isolation = launch_env.resolve_launch_isolation()
    env, mark = compose_launch_env("detached-heartbeat")
    cmd = [sys.executable, "-c", child_code]
    prepared = prepare_launch(isolation, LaunchPlace(tmp_path), cmd, env)
    spawn = prepared.local(cmd, env)
    bystander = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(300)"],
        env={**os.environ, REAP_MARK_ENV: "another-run"},
        start_new_session=True,
    )
    heartbeat_pid = 0
    try:
        cli = subprocess.Popen(
            spawn.argv,
            env=spawn.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            **spawn.kwargs,
        )
        assert cli.wait(timeout=5) == 0
        heartbeat_pid = int(pid_path.read_text())
        assert running(heartbeat_pid) is True
        await prepared.sweep_marked(mark, task_id="detached-heartbeat")
        assert running(heartbeat_pid) is False
        assert running(bystander.pid) is True
    finally:
        prepared.release()
        if heartbeat_pid and running(heartbeat_pid):
            os.kill(heartbeat_pid, signal.SIGKILL)
        bystander.kill()
        bystander.wait(timeout=5)


async def test_a_sweep_that_never_returns_is_given_up_on_within_its_bound(monkeypatch, caplog):
    """A straggler sweep stuck in the kernel is left behind after its bound, so whoever awaits it goes on."""
    stuck = threading.Event()
    monkeypatch.setattr(PreparedLaunch, "reap_marked", lambda self, mark: stuck.wait(30))
    monkeypatch.setattr(launch_env, "STRAGGLER_SWEEP_BOUND_SEC", 0.2)
    started = time.monotonic()
    try:
        with caplog.at_level("WARNING", logger=launch_env.log.name):
            await asyncio.wait_for(
                PreparedLaunch(NoIsolation(("why",))).sweep_marked("mark", task_id="stuck-sweep"), 10
            )
    finally:
        stuck.set()
    assert time.monotonic() - started < 5
    assert "stuck-sweep: the sweep for processes its launch left behind outlasted" in caplog.text
