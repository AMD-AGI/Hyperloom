# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The lock of a session that runs in legs, by the leg's name.

A run over a session's directory holds the session's lock file while it works, so that a second run over the same
directory is refused. The lock is a file made exclusively, with the pid of the run that holds it. It is not a lock
the kernel keeps: a session's directory is on shared storage, and two legs of a session run on two nodes. So a leg
that was killed leaves its lock behind, and nothing on another node can tell whether the pid it names still runs.
Without a name, such a lock would refuse every later leg until a person deleted it.

A leg therefore has a name (:data:`LEG_ENV`), which what starts the legs chooses (a scheduler's job id, for one), and
writes it into the lock it holds. The next leg is told the name of the leg before it (:data:`LEG_BEFORE_ENV`):

- **A lock that names the leg before this one** is that leg's leftover. What starts the legs starts one only once
  the one before it has ended, so this leg takes the lock over (:func:`take_over`). Of two runs told the same name
  one does, and the other is refused by the lock of the first.
- **A leg killed before the lock is its own** leaves the one that names the leg before it. The next leg is told the
  killed leg's name and not that one, so it is refused, and a person deletes the lock.
- **Any other lock is refused, as before:** one that names another leg, and one that names none (a run that is no
  leg). Someone has to say that run is gone, by deleting the lock.
- **A leg that ends by itself leaves no lock,** a leg that hands the session over included. It removes the lock it
  made and no other (:func:`let_go`): one that was thought to have ended finds another leg's lock there.
- **A session's first leg holds the lock too,** for as long as it runs. A session that is not run in legs is as it
  was: its first run holds no lock.
- **Every lock the command takes is such a lock:** the one an ``enablement`` holds on its ``--out`` directory is
  made the same way, so a job of a chain that runs an enablement again takes over what the job before it left.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path

#: The environment variable that names the leg this process runs in.
LEG_ENV = "HYPERLOOM_LEG"
#: The environment variable that tells a leg the name of the leg before it, whose leftover lock it takes over.
LEG_BEFORE_ENV = "HYPERLOOM_LEG_BEFORE"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_UTF8 = "utf-8"


def _name(environ: Mapping[str, str], variable: str) -> str:
    given = environ.get(variable, "").strip()
    if given and not _NAME.fullmatch(given):
        raise ValueError(f"{variable}={given!r} is no leg's name: letters, digits, dots, dashes and underscores")
    return given


def leg(environ: Mapping[str, str]) -> str:
    """The name of the leg this process runs in, as ``environ`` gives it; ``""`` for a run that is no leg. Raises
    ValueError for a name that is not letters, digits, dots, dashes and underscores."""
    return _name(environ, LEG_ENV)


def leg_before(environ: Mapping[str, str]) -> str:
    """The name of the leg before this one, as ``environ`` gives it; ``""`` when it gives none. Raises as
    :func:`leg`."""
    return _name(environ, LEG_BEFORE_ENV)


def lock_text(environ: Mapping[str, str]) -> str:
    """What a run writes into the lock it holds: its pid, and on a line of its own the name of its leg, when it has
    one."""
    name = leg(environ)
    return f"{os.getpid()}\n" + (f"{name}\n" if name else "")


def _read(lock: Path) -> tuple[str, int]:
    """The name of the leg whose run wrote ``lock``, and when it did (the file's own time, in nanoseconds), both of
    the one file that is there now; ``""`` for a run that is no leg, and for a lock that cannot be read."""
    try:
        with lock.open(encoding=_UTF8) as file:
            lines, written = file.read().splitlines(), os.fstat(file.fileno()).st_mtime_ns
    except OSError:
        return "", 0
    return (lines[1].strip() if len(lines) > 1 else ""), written


def holder(lock: Path) -> str:
    """The name of the leg whose run wrote ``lock``; ``""`` for a run that is no leg, and for a lock that cannot be
    read."""
    return _read(lock)[0]


def left_by_the_leg_before(lock: Path, environ: Mapping[str, str]) -> bool:
    """Whether ``lock`` names the leg ``environ`` says is the one before this: that leg's leftover, which this leg
    may take over."""
    before = leg_before(environ)
    return bool(before) and holder(lock) == before


def take_over(lock: Path, environ: Mapping[str, str]) -> bool:
    """Set aside the lock the leg before this one left, under a name that says whose it was; whether this run did.

    The name also says when the leftover was written, so every run that read the same leftover asks for the same one,
    and a file made exclusively under it gives it to one of them; the leftover then replaces that file. A run that asks
    after another has it leaves the lock alone: by then it may be the other's own. No hard link is made: a kernel may
    refuse one to another account's file, and accounts of one group take turns over a session. A run killed between
    the two steps leaves the lock where it was, and no later run
    takes it over, not even one told the same name: to take it from a run that may only be slow would let that run
    remove the next one's lock. A person deletes it, as the refusal says."""
    before, (name, written) = leg_before(environ), _read(lock)
    if not before or name != before:
        return False
    aside = lock.with_name(f"{lock.name}.left-by-{before}.{written}")
    try:
        os.close(os.open(aside, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        os.replace(lock, aside)
    except (FileExistsError, FileNotFoundError):  # another run has it, or its holder removed it as it ended
        return False
    return True


def let_go(lock: Path, own: os.stat_result) -> None:
    """Remove ``lock`` at the end of the run that made it, while it is still that run's (``own``, the file it made)."""
    try:
        there = lock.stat()
    except FileNotFoundError:
        return
    if os.path.samestat(own, there):
        lock.unlink(missing_ok=True)


__all__ = [
    "LEG_BEFORE_ENV",
    "LEG_ENV",
    "holder",
    "left_by_the_leg_before",
    "leg",
    "leg_before",
    "let_go",
    "lock_text",
    "take_over",
]
