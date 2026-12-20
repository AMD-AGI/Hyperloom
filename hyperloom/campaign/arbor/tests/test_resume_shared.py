# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A run continued after a stop it never saw (a kill, a crash, a lost node), possibly under another account of the
host's group: the iteration that was in flight booked NOT MEASURED, the umask the group's, and the session lock
taken through a read-only descriptor when the lock file is another account's (arbor/master.py, arbor/checkpoints.py).
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import checkpoints, component, lifecycle, master
from arbor.execute.workspace import HOST
from arbor.state import CampaignState


def _session(tmp_path: Path, rows=(1, 2), started: int | None = 3, claim: dict | None = None,
             config: dict | None = None):
    """A session whose rows are ``rows``, whose journal's last ``iteration_start`` is ``started``, and whose
    ``iter_<started>/claim.json`` is ``claim``: (campaign, session, state_path)."""
    session = tmp_path / "session"
    session.mkdir()
    state = CampaignState(iteration=max(rows, default=0), metric_name="tok_s")
    for n in rows:
        state.lessons.append({"iteration": n, "decision": "REVERT", "change": f"c{n}", "ts": float(n)})
    state_path = session / "session.json"
    state.save(state_path)
    if started is not None:
        (session / lifecycle.JOURNAL).write_text(json.dumps(
            {"kind": "event", "name": "iteration_start", "iteration": started, "at": "2026-11-10T08:00:00Z"}) + "\n")
    if claim is not None:
        (session / f"iter_{started}").mkdir()
        (session / f"iter_{started}" / component.CLAIM_FILE).write_text(json.dumps(claim) + "\n")
    return SimpleNamespace(config=config or {}), session, state_path


def _rows(state_path: Path) -> list[dict]:
    return CampaignState.load(state_path).lessons


def test_an_iteration_killed_after_its_commit_is_booked_not_measured_at_the_next_start(tmp_path: Path) -> None:
    campaign, session, state_path = _session(
        tmp_path, claim={"iteration": 3, "claim_class": "WIN", "change": "fuse the norm", "workspace": "abc"})

    assert master._book_unfinished(campaign, session, state_path) == 3

    row = _rows(state_path)[-1]
    assert (row["iteration"], row["change"], row["intent"]) == (3, "fuse the norm", "WIN"), row
    assert row.get("verdict", row.get("decision")) in ("NOT_MEASURED", "INVALID")
    assert "no SIGTERM" in row["reason"] and CampaignState.load(state_path).iteration == 3
    assert master._book_unfinished(campaign, session, state_path) is None, "booked once"
    assert len(_rows(state_path)) == 3


@pytest.mark.parametrize("rows,started", [
    ((1, 2, 3), 3),       # its verdict was given (a SIGTERM books it too): nothing to book
    ((1, 2), None),       # no iteration started
    ((1, 2), 2),          # the last one started has its row
])
def test_nothing_is_booked_when_the_iteration_in_flight_has_its_row(tmp_path: Path, rows, started) -> None:
    campaign, session, state_path = _session(tmp_path, rows=rows, started=started,
                                             claim={"change": "x"} if started else None)
    assert master._book_unfinished(campaign, session, state_path) is None
    assert len(_rows(state_path)) == len(rows)


def test_an_iteration_stopped_before_its_commit_runs_again_under_its_number(tmp_path: Path) -> None:
    """No claim and no ``iter-3:`` commit: the agent was still working, so nothing was changed to measure."""
    ws = tmp_path / "ws"
    ws.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"],
                 ["commit", "-q", "--allow-empty", "-m", "iter-2: an older change"]):
        subprocess.run(["git", *args], cwd=ws, check=True)
    campaign, session, state_path = _session(tmp_path, config={"docker_container": HOST, "workspace_root": str(ws)})
    assert master._book_unfinished(campaign, session, state_path) is None
    assert len(_rows(state_path)) == 2


def test_a_commit_without_its_claim_is_booked_from_the_workspace_s_log(tmp_path: Path) -> None:
    """Killed between the commit and its claim: the commit's subject names the change."""
    ws = tmp_path / "ws"
    ws.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"],
                 ["commit", "-q", "--allow-empty", "-m", "iter-3: tile 64 for decode"]):
        subprocess.run(["git", *args], cwd=ws, check=True)
    campaign, session, state_path = _session(tmp_path, config={"docker_container": HOST, "workspace_root": str(ws)})
    assert master._book_unfinished(campaign, session, state_path) == 3
    assert (_rows(state_path)[-1]["change"], _rows(state_path)[-1]["intent"]) == ("tile 64 for decode", "WIN")


def test_an_unreadable_workspace_books_nothing(tmp_path: Path) -> None:
    campaign, session, state_path = _session(tmp_path, config={"docker_container": HOST,
                                                               "workspace_root": str(tmp_path / "gone")})
    assert master._book_unfinished(campaign, session, state_path) is None


# ── a group's shared storage ─────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def umask():
    old = os.umask(0o022)
    yield
    os.umask(old)


def _current_umask() -> int:
    old = os.umask(0)
    os.umask(old)
    return old


def test_a_setgid_group_writable_session_directory_makes_the_umask_the_group_s(tmp_path: Path, umask) -> None:
    session = tmp_path / "session"
    session.mkdir()
    os.chmod(session, 0o2775)
    if not os.stat(session).st_mode & stat.S_ISGID:
        pytest.skip("this filesystem drops setgid on directories")
    assert master._group_umask(session) is True
    assert _current_umask() == 0o002
    assert master._group_umask(session) is False, "already the group's"
    assert _current_umask() == 0o002


@pytest.mark.parametrize("mode", [0o775, 0o2755])
def test_any_other_session_directory_leaves_the_umask(tmp_path: Path, umask, mode) -> None:
    session = tmp_path / "session"
    session.mkdir()
    os.chmod(session, mode)
    assert master._group_umask(session) is False and _current_umask() == 0o022
    assert master._group_umask(tmp_path / "not yet") is False and _current_umask() == 0o022


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root opens any file read-write")
def test_a_lock_file_another_account_wrote_is_still_held(tmp_path: Path) -> None:
    """Read-only to us (another account's, 644): the shared hold is taken through a read-only descriptor, and an
    exclusive one (checkpoint create, restore, fork) is refused while it is held, as it is for our own file."""
    session = tmp_path / "session"
    session.mkdir()
    lock = session / checkpoints.LOCK
    lock.write_text("other-host 1 driver\n")
    os.chmod(lock, 0o444)
    held: dict = {}
    try:
        checkpoints.hold_session(session, held)
        assert len(held.get("session_lock", [])) == 1, "held, read-only"
        with pytest.raises(checkpoints.Refused, match="a driver is running"):
            with checkpoints.exclusive(session, "checkpoint create"):
                pass
    finally:
        for fd in held.get("session_lock", []):
            os.close(fd)
    with checkpoints.exclusive(session, "checkpoint create"):
        pass


# ── one driver per session ───────────────────────────────────────────────────────────────────────────────────────────

def test_a_second_driver_on_a_session_waits_then_is_refused(tmp_path: Path, monkeypatch) -> None:
    """A host that restarts a driver whose old process still runs, or two launches of one config: the second waits
    a little for the first to end, then is told who holds the session (and exits 73, below)."""
    import socket

    session = tmp_path / "session"
    first: dict = {}
    assert checkpoints.hold_session(session, first) is None
    try:
        holder = checkpoints.hold_session(session, {}, wait_s=0.3)
        assert holder == f"{socket.gethostname()} {os.getpid()} driver", holder
    finally:
        checkpoints.release_session(first)
    second: dict = {}
    assert checkpoints.hold_session(session, second, wait_s=0) is None, "free once the first has let go"
    checkpoints.release_session(second)
    assert second == {}


def test_arbor_run_on_a_session_another_driver_holds_exits_73(tmp_path: Path, monkeypatch, capsys) -> None:
    from arbor import driver
    from arbor.tests.test_component_mode import _fake_iterations, _world

    ran: list = []
    _fake_iterations(monkeypatch, ran)
    monkeypatch.setattr(checkpoints.lock, "HOLD_WAIT_S", 0.2)   # its reader is hold_session, in that part
    cfg, _root, session, _ws = _world(tmp_path)
    other: dict = {}
    assert checkpoints.hold_session(session, other) is None
    try:
        code = driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "1"])
        assert code == component.EXIT_LEASE_HELD, "the mode's own name for it (73); the cluster hand-over's is the same"
        assert ran == [] and "Another driver holds this session" in capsys.readouterr().err
        assert not (session / "session.json").exists(), "refused before it wrote the session"
    finally:
        checkpoints.release_session(other)
    assert driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "1"]) == 0 and ran == [1]
    assert driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "2"]) == 0 and ran == [1, 2], \
        "a driver lets the lock go when it ends, so the next run in this process takes it"
