"""The workspace reaper, run against real processes."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

from kernelforge.utils import process_reaping
from kernelforge.agent_backends.claude import _reap_session_processes, _reap_workspace_processes
from kernelforge.utils.process_reaping import (
    SessionMark,
    _read_proc,
    install_child_subreaper,
    processes_under,
)

pytestmark = pytest.mark.skipif(
    not os.path.isdir("/proc"),
    reason="the reaper reads process working directories from /proc",
)

# Announced after Popen has already chdir'd the child, so a child that reports itself ready is one whose /proc cwd is
# the directory under test.
_READY = "import sys; sys.stdout.write('ready\\n'); sys.stdout.flush(); "
_SLEEPS = _READY + "import time; time.sleep(120)"
_IGNORES_SIGTERM = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); " + _SLEEPS
# The same, with a status worth reading back: what an owner loses if something else collects its child first is the
# exit code, not the death.
_EXITS_WITH_7 = _READY + "raise SystemExit(7)"


def _starts_a_child_in(directory: Path, *, then_exits: bool = False) -> str:
    """A script that starts a sleeper in ``directory`` and announces its pid."""
    tail = "" if then_exits else "import time; time.sleep(120)\n"
    return (
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        + repr(_SLEEPS)
        + "], cwd="
        + repr(str(directory))
        + ", start_new_session="
        + repr(then_exits)
        + ")\n"
        "sys.stdout.write('ready %d\\n' % child.pid)\n"
        "sys.stdout.flush()\n" + tail
    )


def _holds_open(path: Path) -> str:
    """A script that keeps a file descriptor open on ``path``."""
    return (
        "import sys\n"
        "handle = open(" + repr(str(path)) + ")\n"
        "sys.stdout.write('ready\\n')\n"
        "sys.stdout.flush()\n"
        "import time; time.sleep(120)\n"
    )


def _disown(monkeypatch) -> None:
    """Make this process look like it started nothing."""
    monkeypatch.setattr(process_reaping, "_children_by_parent", lambda _: {})
    monkeypatch.setattr(process_reaping, "_owner_pid", None)


@pytest.fixture
def spawn():
    """Start children that are killed on the way out, assertion or not."""
    children: list[subprocess.Popen] = []
    strays: list[int] = []

    def _spawn(cwd: Path, script: str = _SLEEPS, *, own_group: bool = True, mark: SessionMark | None = None):
        child = subprocess.Popen(
            [sys.executable, "-c", script],
            cwd=str(cwd),
            start_new_session=own_group,
            stdout=subprocess.PIPE,
            text=True,
            # What an agent CLI started under ``mark`` hands down to everything it starts.
            env={**os.environ, **(mark.environment if mark is not None else {})},
        )
        children.append(child)
        line = child.stdout.readline()
        if not line.startswith("ready"):
            raise AssertionError(f"child in {cwd} exited before it was ready")
        # A script that starts a process of its own announces that pid too, so the teardown can reach a grandchild
        # nothing here holds a handle to.
        child.announced = [int(part) for part in line.split()[1:]]
        strays.extend(child.announced)
        return child

    yield _spawn

    for pid in strays:
        with suppress(OSError):
            os.kill(pid, signal.SIGKILL)
    for child in children:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)
        child.stdout.close()


async def _wait_gone(pid: int) -> None:
    """Block until ``pid`` has stopped running."""
    deadline = time.monotonic() + 10
    while True:
        entry = _read_proc(pid)
        if entry is None or entry.state == "Z":
            return
        if time.monotonic() > deadline:
            raise AssertionError(f"pid {pid} is still running")
        await asyncio.sleep(0.02)


async def _wait_collected(pid: int) -> None:
    """Block until ``pid`` has left the process table altogether."""
    deadline = time.monotonic() + 10
    while True:
        entry = _read_proc(pid)
        if entry is None:
            return
        if time.monotonic() > deadline:
            raise AssertionError(f"pid {pid} is still listed, in state {entry.state}")
        await asyncio.sleep(0.02)


async def _wait_zombie(pid: int) -> None:
    """Block until ``pid`` is a zombie, so a reap pass has something to decide."""
    deadline = time.monotonic() + 10
    while True:
        entry = _read_proc(pid)
        if entry is not None and entry.state == "Z":
            return
        if time.monotonic() > deadline:
            raise AssertionError(f"pid {pid} never became a zombie")
        await asyncio.sleep(0.01)


async def test_a_process_of_ours_that_moved_out_of_the_workspace_is_reaped(tmp_path, spawn):
    """cwd is the scope, not the ownership -- and a process can leave the scope."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    parent = spawn(workspace, _starts_a_child_in(elsewhere))
    moved = parent.announced[0]
    # Its cwd says it has nothing to do with the workspace; its parent says otherwise, and the parent is the one that
    # started it there.
    assert os.path.realpath(f"/proc/{moved}/cwd") == str(elsewhere.resolve())
    assert moved in process_reaping._survey(os.path.realpath(workspace)).owned

    report = await _reap_workspace_processes(str(workspace))

    assert moved in report.reaped
    await _wait_gone(moved)


async def test_a_process_that_is_not_ours_is_reported_and_left_running(tmp_path, spawn, monkeypatch):
    """The reviewed bug, at the level it was actually wrong."""
    _disown(monkeypatch)
    bystander = spawn(tmp_path)

    report = await _reap_workspace_processes(str(tmp_path))

    assert bystander.poll() is None
    assert report.foreign == (bystander.pid,)
    assert report.reaped == ()
    # Present but idle is not a reason to refuse a measurement; it holds no device, so the loop is told about it and
    # carries on.
    assert report.contended is False


async def test_a_process_holding_a_device_makes_the_directory_contended(tmp_path, spawn, monkeypatch):
    """What separates \"something is here\" from \"do not measure\"."""
    device = tmp_path / "fake-device"
    device.write_text("")
    monkeypatch.setattr(process_reaping, "_DEVICE_PREFIXES", (str(device),))
    _disown(monkeypatch)
    holder = spawn(tmp_path, _holds_open(device))

    report = await _reap_workspace_processes(str(tmp_path))

    assert holder.poll() is None
    assert report.holding_device == (holder.pid,)
    assert report.contended is True
    assert str(holder.pid) in report.describe()


async def test_a_process_that_survives_sigkill_makes_the_directory_contended(tmp_path, spawn, monkeypatch):
    """SIGKILL cannot be declined, but it can be un-completable."""
    # Signalling is what is suppressed, not the process: the state under test is "asked to die, still here", which no
    # portable child can be made to reach on demand.
    monkeypatch.setattr(process_reaping, "_signal", lambda *_: None)
    monkeypatch.setattr(process_reaping, "_TERM_GRACE_SEC", 0.05)
    monkeypatch.setattr(process_reaping, "_KILL_CONFIRM_SEC", 0.05)
    survivor = spawn(tmp_path)

    report = await _reap_workspace_processes(str(tmp_path))

    assert survivor.poll() is None
    assert report.unkillable == (survivor.pid,)
    assert report.reaped == ()
    assert report.contended is True


async def test_a_process_that_appears_during_the_grace_window_is_asked_first(
    monkeypatch,
):
    """A shell being torn down starts its last command on the way out."""
    scans = [{11: 100}, {11: 100, 22: 200}, {22: 200}, {}]
    sent: list[tuple[int, signal.Signals]] = []
    monkeypatch.setattr(
        process_reaping,
        "_signal",
        lambda pid, _start, sig: sent.append((pid, sig)),
    )

    reaped, unkillable = await process_reaping._escalate(lambda: scans.pop(0))

    assert sent == [(11, signal.SIGTERM), (22, signal.SIGTERM)]
    assert reaped == (11, 22)
    assert unkillable == ()


def test_installing_the_reaper_tags_the_children_it_will_have(monkeypatch):
    """The tag is the half of ownership that works without the kernel's help."""
    monkeypatch.setenv(process_reaping._OWNER_ENV, "stale-value")
    monkeypatch.setattr(process_reaping, "_owner_pid", None)

    install_child_subreaper()
    tag = os.environ[process_reaping._OWNER_ENV]

    assert tag.startswith(f"{os.getpid()}:")
    # The start time is in the tag because pids are recycled: a later process reusing this pid must not inherit this
    # campaign's children.
    assert tag != f"{os.getpid()}:0"
    assert process_reaping._current_owner_tag() == tag
    # Re-arming per call would be wasted syscalls on every session.
    assert install_child_subreaper() is install_child_subreaper()


async def test_an_inherited_orphan_is_collected_rather_than_left_a_zombie(tmp_path, spawn):
    """The other half of asking for ``PR_SET_CHILD_SUBREAPER``."""
    if not install_child_subreaper():
        pytest.skip("this kernel does not support PR_SET_CHILD_SUBREAPER")
    parent = spawn(tmp_path, _starts_a_child_in(tmp_path, then_exits=True))
    orphan = parent.announced[0]
    assert parent.wait(timeout=10) == 0
    await _wait_gone(parent.pid)
    # Nothing forked it here; the kernel handed it over when its own parent exited, which is the only reason it is
    # this process's problem.
    reparented = _read_proc(orphan)
    assert reparented is not None
    assert reparented.ppid == os.getpid()

    os.kill(orphan, signal.SIGKILL)

    await _wait_collected(orphan)


def _exits_with_7() -> None:
    """A ``multiprocessing`` body whose only job is to have a status to lose."""
    raise SystemExit(7)


def test_a_child_forked_outside_subprocess_is_recorded_too():
    """``multiprocessing`` calls ``os.fork()`` and waits on the pid itself."""
    install_child_subreaper()
    child = multiprocessing.get_context("fork").Process(target=_exits_with_7)
    child.start()
    try:
        assert child.pid in process_reaping._spawned_children
    finally:
        child.join(10)

    assert child.exitcode == 7


def test_a_child_spawned_outside_subprocess_is_recorded_too():
    """``multiprocessing``'s spawn context never constructs a ``Popen``."""
    install_child_subreaper()
    child = multiprocessing.get_context("spawn").Process(target=_exits_with_7)
    child.start()
    try:
        assert child.pid in process_reaping._spawned_children
    finally:
        child.join(30)

    assert child.exitcode == 7


async def test_a_child_that_predates_the_flag_is_not_taken_for_an_orphan(tmp_path, spawn):
    """Nothing was reparented here before the flag was armed."""
    install_child_subreaper()
    child = spawn(tmp_path, _EXITS_WITH_7)
    # Undo what the constructor recorded, so this is the state the reaper would be in had the child been started
    # before the flag was armed.
    with process_reaping._reaper_lock:
        process_reaping._spawned_children.pop(child.pid, None)
        process_reaping._adopt_existing_children()
    await _wait_zombie(child.pid)

    assert process_reaping._reap_inherited_orphans() == ()

    assert child.wait(timeout=10) == 7


def test_a_missing_proc_answers_empty_rather_than_raising(tmp_path, monkeypatch):
    """Reaping is best-effort on a host that cannot report process cwds."""
    real_isdir = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda path: False if path == "/proc" else real_isdir(path))

    assert processes_under(str(tmp_path)) == set()
    report = asyncio.run(_reap_workspace_processes(str(tmp_path)))
    assert report.contended is False


# ── what one session started, wherever it went ────────────────────────────────


async def test_a_session_process_that_ignores_sigterm_is_killed(tmp_path, spawn):
    mark = SessionMark()
    stubborn = spawn(tmp_path, _IGNORES_SIGTERM, mark=mark)

    report = await _reap_session_processes(mark, str(tmp_path))

    assert stubborn.wait(timeout=10) == -signal.SIGKILL
    assert report.unkillable == ()


async def test_a_session_that_left_nothing_behind_reports_nothing(tmp_path, spawn):
    bystander = spawn(tmp_path)

    report = await _reap_session_processes(SessionMark(), str(tmp_path))

    assert report.reaped == ()
    assert report.contended is False
    assert bystander.poll() is None
