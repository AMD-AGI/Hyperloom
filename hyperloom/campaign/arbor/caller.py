# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Who ran an Arbor command, as far as its own process can tell: the invocation record's ``caller``.

People run Arbor themselves, through their own coding agents, from a scheduler's job and under a host, and a record
of how a command was asked for (arbor/cli/payload.py) said nothing of who asked. ``who`` says what the process can
see without asking anyone: the login name, the machine, the directory, whether a terminal is attached, a coding
agent or a scheduler's job the environment names, and the names of the processes above it.

Names only. A process above is given by its command's name, never its arguments, and nothing here is an environment
variable's value except a job's id and what the caller chose to say of itself (``ARBOR_CALLER``): an agent's command
line and an environment can hold a key, and the record is copied to where campaigns are shared.

Read ``caller`` with its neighbours, not alone. No terminal is not an agent: a job and a host have none either.
Under a host the processes above are the host's; in a job, the scheduler's.
"""

from __future__ import annotations

import os
import sys

#: A coding agent's shell, by the variables it sets: the agent's name, and the variables any of which says so.
AGENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("claude-code", ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")),
    ("cursor", ("CURSOR_AGENT", "CURSOR_TRACE_ID")),
)
#: A scheduler's job, by the variable that holds its id.
JOBS: tuple[str, ...] = ("SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID")
#: What a caller says of itself, for the record: an agent's own name for its session, a script's name. Free text, cut.
NAMED_ENV, NAMED_MAX = "ARBOR_CALLER", 200
#: How many processes above are named: of a longer chain, the nearest and the topmost, with ``CUT`` between.
PARENTS, NEAREST, CUT = 8, 5, "..."
#: How far up a chain is walked at all.
WALK = 64

#: The record's keys (the contract's ``caller``).
FIELDS: dict[str, str] = {
    "user": "the login name of the user id the command ran as, from the system's account database, not from the "
            "environment; null where the system has none for it. Where there is no such database (not POSIX), the "
            "environment's",
    "host": "the machine's name, as the command's process sees it (a container's, inside one)",
    "cwd": "the directory the command was run in",
    "tty": "whether the command's input is a terminal: a person's shell has one; an agent's shell, a job and a host "
           "have none",
    "agent": "the coding agent whose shell it is (`claude-code`, `cursor`), from the variables it sets; null when "
             "none is seen, which is not proof that none ran it: `parents` names what did",
    "job": "the scheduler's job id, or null",
    "parents": "the names of the processes above the command, nearest first: a shell, then what ran the shell (a "
               "terminal, an agent's CLI, a job's script, a host). At most eight names: of a longer chain the five "
               "nearest and the three topmost, with `...` between, so both what typed the command and what the "
               "session hangs from are there. Each is the name the kernel holds for the process (15 characters, and "
               "a process can set its own): Arbor reads no argument; null where the system does not say (no /proc)",
    "named": f"what the caller says of itself, the environment's `{NAMED_ENV}`, cut at {NAMED_MAX} characters: free "
             "text, never checked; null when unset",
}


def agent(environ=None) -> str | None:
    env = os.environ if environ is None else environ
    return next((name for name, names in AGENTS if any(env.get(n) for n in names)), None)


def job(environ=None) -> str | None:
    env = os.environ if environ is None else environ
    return next((str(env[n]) for n in JOBS if env.get(n)), None)


def tty() -> bool:
    try:
        return bool(sys.stdin.isatty())
    except (AttributeError, ValueError):
        return False


def parents(pid: int | None = None, limit: int = PARENTS, proc: str = "/proc") -> list[str] | None:
    """The names of the processes above ``pid`` (this process), nearest first; None where ``/proc`` does not say.
    Each is the kernel's name for the command (``comm``): no path and no argument. A chain longer than ``limit``
    keeps its nearest and its topmost names, with ``CUT`` between."""
    names = _chain(pid, proc)
    if names is None or len(names) <= limit:
        return names
    near = min(NEAREST, limit - 1)
    return [*names[:near], CUT, *names[len(names) - (limit - near):]]


def _chain(pid: int | None, proc: str) -> list[str] | None:
    names: list[str] = []
    try:
        at = os.getppid() if pid is None else pid
        while at > 0 and len(names) < WALK:
            with open(f"{proc}/{at}/comm", encoding="utf-8", errors="replace") as fh:
                names.append(fh.read().strip())
            with open(f"{proc}/{at}/stat", encoding="utf-8", errors="replace") as fh:
                stat = fh.read()
            # The command's name is in brackets and may hold spaces and brackets: the fields follow the last one.
            at = int(stat[stat.rindex(")") + 2:].split()[1])
    except (OSError, ValueError, IndexError):
        return names or None
    return names


def _user() -> str | None:
    """The account's name for the user id, not the environment's word for it (``LOGNAME=x`` would be believed)."""
    try:
        import pwd
    except ImportError:                         # not POSIX: there the environment is what says
        try:
            import getpass
            return getpass.getuser()
        except (ImportError, KeyError, OSError):    # no name in the environment and no password database
            return None
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except (KeyError, OSError):                 # a container whose uid has no name
        return None


def who(environ=None) -> dict:
    """Who ran this command (``FIELDS``). Never raises: a key the process cannot learn is null."""
    env = os.environ if environ is None else environ
    try:
        import socket
        host = socket.gethostname()
    except OSError:
        host = None
    try:
        cwd = os.getcwd()
    except OSError:
        cwd = None
    named = str(env.get(NAMED_ENV) or "").strip()[:NAMED_MAX] or None
    return {"user": _user(), "host": host, "cwd": cwd, "tty": tty(), "agent": agent(env), "job": job(env),
            "parents": parents(), "named": named}
