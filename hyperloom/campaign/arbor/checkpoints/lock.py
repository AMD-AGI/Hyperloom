# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints: one driver a session.

A part of ``arbor.checkpoints``, which gives every name here back; import from there.
"""

from __future__ import annotations

import contextlib
import os
import socket
import sys
import time
from pathlib import Path

from arbor.checkpoints.layout import LOCK, Refused, _REPLACE


def _flock(fd: int, exclusive: bool, wait: bool) -> bool:
    try:
        import fcntl
    except ImportError:  # not a POSIX host: no lock, as before locks existed
        return True
    flags = (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | (0 if wait else fcntl.LOCK_NB)
    try:
        fcntl.flock(fd, flags)
        return True
    except BlockingIOError:
        return False
    except OSError as exc:  # a filesystem without locks: say so, and go on unlocked
        print(f"[arbor] session lock not taken ({exc}); going on without it", file=sys.stderr, flush=True)
        return True


def _open_lock(path: Path) -> int:
    """The session lock's file: read-write, created 0664 less the umask; read-only when it is another account's and
    not group-writable. A host may resume a run under another account of the group, and flock takes a read-only
    descriptor as well: refusing the open left the run unlocked (a shared hold) or crashed it (an exclusive one)."""
    try:
        return os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    except PermissionError:
        return os.open(path, os.O_RDONLY)


#: How long a driver waits for a session another driver holds before it exits 73 (``lease_held``): the other may be
#: ending (a rolling chunk's predecessor that has handed over, a host's restart of a driver it stopped).
HOLD_WAIT_S = 60.0
HOLD_POLL_S = 2.0


def _holder(path: Path) -> str:
    """Who holds the lock, as its holder wrote it (``host pid driver``); ``?`` when unknown."""
    try:
        return path.read_text(errors=_REPLACE).strip().splitlines()[-1]
    except (OSError, IndexError):
        return "?"


def hold_session(session_dir, held: dict | None = None, wait_s: float | None = None) -> str | None:
    """The session lock, exclusive, for the driver's life (kept open in ``held``): one driver per session, so two
    never write one session at once (a host that restarts a driver whose old process still runs, two launches of one
    config). None when it is held, or cannot be taken here (no file, a filesystem without locks: as before locks).
    When another driver still holds it after ``wait_s`` (``HOLD_WAIT_S``), who holds it: the driver then exits 73."""
    if not session_dir:
        return None
    path = Path(session_dir) / LOCK
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = _open_lock(path)
    except OSError as exc:
        print(f"[arbor] session lock not taken ({exc})", file=sys.stderr, flush=True)
        return None
    deadline = time.monotonic() + (HOLD_WAIT_S if wait_s is None else wait_s)
    said = False
    while not _flock(fd, exclusive=True, wait=False):
        if time.monotonic() >= deadline:
            os.close(fd)
            return _holder(path)
        if not said:
            print(
                f"[arbor] Another driver holds the session ({_holder(path)}): waiting up to "
                f"{(HOLD_WAIT_S if wait_s is None else wait_s):.0f} s for it to end",
                file=sys.stderr,
                flush=True,
            )
            said = True
        time.sleep(HOLD_POLL_S)
    if held is not None:
        held.setdefault("session_lock", []).append(fd)
    with contextlib.suppress(OSError):
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{socket.gethostname()} {os.getpid()} driver\n".encode())
    return None


def release_session(held: dict) -> None:
    """The driver's session lock, let go (``driver.main``'s end; a process's exit does the same)."""
    for fd in held.pop("session_lock", []):
        with contextlib.suppress(OSError):
            os.close(fd)


def driver_holding(session_dir) -> str | None:
    """Who holds the session lock now, as the holder wrote it (``host pid driver``; ``?`` when unknown), or None when
    nobody does: tested without waiting, and let go at once (``arbor status``, ``arbor check``)."""
    path = Path(session_dir) / LOCK
    if not path.is_file():
        return None
    try:
        fd = _open_lock(path)
    except OSError:
        return None
    try:
        return None if _flock(fd, exclusive=True, wait=False) else _holder(path)
    finally:
        os.close(fd)  # closing lets go of a lock this test took


@contextlib.contextmanager
def exclusive(session_dir, what: str):
    """The session lock, exclusive, for ``what``; Refused while a driver holds it."""
    path = Path(session_dir) / LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = _open_lock(path)
    try:
        if not _flock(fd, exclusive=True, wait=False):
            raise Refused(f"{what}: a driver is running on {session_dir} ({_holder(path)}); pause or stop it first")
        yield
    finally:
        os.close(fd)
