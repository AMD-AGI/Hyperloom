# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What an agent turn starts, the turn ends.

Each agent turn's CLI runs with ``ARBOR_TURN=<tag>`` in its environment, and every process it starts inherits it: a
``torchrun`` eval sent to the background, a profiled server, a bench client. When the turn ends, Arbor stops every
process of its own user that still carries the tag. The server turn is the one exception: the server it starts is
meant to outlive it, and is stopped with the server (``end_kept``, from ``claude_loop._stop_server``). The bench turn
stops all it started but Arbor's own server, which its agent may have restarted after a crash (``SPARES_SERVER``),
and the detached bench, which the harness waits for and stops itself.

Never SIGKILL: SGLang holds KFD memory until its Python process exits cleanly, and a killed server leaves the card
full (``preflight.stop_server``). SIGTERM goes first to the tree's roots, whose servers take their workers down, then
to whatever is left; what survives both is reported, and the free-memory check catches it.

Why: under a host, full-model evals and profiled runs outlived their turns and held most of every leased card's
memory. Every later server start failed for lack of memory, for hours.

A process that clears its environment, or another user's process, is not found here: the free-memory check before
each server start (``claude_loop._lease_held``) is the second line. Linux only; elsewhere nothing is found.
"""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

TURN_ENV = "ARBOR_TURN"
#: The seconds a process has to exit after SIGTERM, unless the caller says.
GRACE_S = 30.0
#: The turns whose processes outlive them on purpose: the server turn's server.
KEPT = ("server",)
#: The container a standalone campaign's turns reach through ``docker exec`` (set by the loop), or None. The tag does
#: not follow a process into it: ``docker exec`` starts it from the daemon, with the container's environment. So the
#: container's processes are listed when such a turn starts, and what is new when it ends is stopped there.
CONTAINER: str | None = None
#: The turns that leave Arbor's own server running when they end, though they stop everything else they started: the
#: bench turn, whose agent restarts a server that crashed under load. Stopped with the turn, it left the checks after the
#: bench (correctness, short prompts, a KEEP's) with no server, and the iteration was booked "correctness failed".
#: The detached bench is left too (BENCH_PID_FILE, BENCH_PATTERN): the harness stops it once it has waited for it, so a
#: replay never loads the next server. Anything else the bench turn started is stopped.
SPARES_SERVER = ("bench",)
#: Arbor's own server, as the loop sets it for the iteration: in component mode the PID file whose process group it is
#: (SERVER_GROUP_FILE), and standalone the framework's process pattern inside the container (SERVER_PATTERN, as
#: ``frameworks`` gives it, ``[v]llm serve``).
SERVER_GROUP_FILE: Path | None = None
SERVER_PATTERN: str | None = None
#: The detached bench, as the loop sets it: on this host the PID file whose process group it is (BENCH_PID_FILE,
#: iter_N/bench.pid, set for the bench turn alone), and standalone its command inside the container (BENCH_PATTERN,
#: ``bash <bench script>``, brackets as ``server_tree`` takes them). The bench turn's sweeps leave both running, with
#: all descended from them: the harness waits for a bench that outlives its turn, and stops it itself
#: (claude_loop._stop_detached_bench).
BENCH_PID_FILE: Path | None = None
BENCH_PATTERN: str | None = None


def new_tag(label: str) -> str:
    """A tag no other turn shares: this process, the turn's label, the time."""
    return f"{os.getpid()}-{label}-{time.time_ns()}"


def leftovers(tag: str, proc: Path = Path("/proc"), *, prefix: bool = False) -> list[int]:
    """The processes of this user, other than this one, whose environment carries ``ARBOR_TURN=<tag>``; with
    ``prefix``, any tag that starts with ``tag``."""
    want = f"{TURN_ENV}={tag}".encode()
    uid, me, found = os.getuid(), os.getpid(), []
    try:
        entries = list(proc.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            if entry.stat().st_uid != uid:
                continue
            env = (entry / "environ").read_bytes().split(b"\0")
            if any(e.startswith(want) for e in env) if prefix else want in env:
                found.append(int(entry.name))
        except OSError:
            continue
    return sorted(found)


def stop(pids: list[int], grace: float = GRACE_S) -> tuple[list[int], list[int]]:
    """SIGTERM ``pids``: the roots (whose parent is not among them) first, the rest after up to ``grace`` seconds.
    Never SIGKILL (the module's docstring). The pids that were alive to stop, and those still running after a second
    ``grace``."""
    group = set(pids)
    roots = [pid for pid in pids if _parent(pid) not in group]
    signalled = _term(roots)
    _wait(signalled, grace)
    rest = [pid for pid in pids if pid not in roots and _running(pid)]
    signalled += _term(rest)
    _wait(signalled, grace)
    return sorted(signalled), [pid for pid in sorted(signalled) if _running(pid)]


def _term(pids: list[int]) -> list[int]:
    sent = []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
            sent.append(pid)
        except (ProcessLookupError, PermissionError):
            continue
    return sent


def _wait(pids: list[int], grace: float) -> None:
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and any(_running(pid) for pid in pids):
        time.sleep(0.2)


def _parent(pid: int) -> int | None:
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def _running(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def end_turn(tag: str, label: str, grace: float = GRACE_S) -> tuple[list[int], list[int]]:
    """Stop what the turn ``tag`` left running, unless it is a kept turn: the pids stopped, and those still running."""
    if label in KEPT:
        return [], []
    pids = leftovers(tag)
    if label in SPARES_SERVER:
        group = server_group()
        bench = server_group(BENCH_PID_FILE) if BENCH_PID_FILE else None
        spared = set(bench_pids(bench)) if bench is not None else set()
        pids = [pid for pid in pids if (group is None or _pgid(pid) != group) and pid not in spared]
    return stop(pids, grace) if pids else ([], [])


def server_group(pid_file: Path | None = None) -> int | None:
    """The process group of Arbor's own server, by its PID file (component mode's launch writes the PID of the process
    that leads the group), when it runs; else None."""
    pid_file = pid_file or SERVER_GROUP_FILE
    if pid_file is None:
        return None
    try:
        pid = int(Path(pid_file).read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    group = _pgid(pid)
    return group if group == pid else None


def _pgid(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except (ProcessLookupError, PermissionError, OSError):
        return None


def bench_pids(leader: int, proc: Path = Path("/proc")) -> list[int]:
    """The detached bench led by ``leader``: the processes of this user, other than this one, in its process group
    (what a ``killpg`` reaches) and every one descended from them. A bench that runs its client under ``timeout`` or
    ``setsid`` puts it in a group of its own: by the group alone, the bench turn's sweep stopped that client, and
    the harness's stop did not reach it."""
    uid, me, parents = os.getuid(), os.getpid(), {}
    try:
        entries = list(proc.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            if entry.stat().st_uid == uid:
                parents[int(entry.name)] = _parent(int(entry.name))
        except OSError:
            continue
    tree = {pid for pid in parents if pid == leader or _pgid(pid) == leader}
    grew = True
    while grew:
        more = {pid for pid, ppid in parents.items() if ppid in tree and pid not in tree}
        tree |= more
        grew = bool(more)
    return sorted(tree)


def end_kept(label: str = "server", grace: float = GRACE_S) -> tuple[list[int], list[int]]:
    """Stop what this Arbor's ``label`` turns left running on purpose (the server turn's servers, a server it started
    by hand): with the server, so that a card still held after a stop is another process's. The pids stopped, and
    those still running."""
    pids = leftovers(f"{os.getpid()}-{label}-", prefix=True)
    return stop(pids, grace) if pids else ([], [])


# ── Inside the container (standalone): what a turn's `docker exec` started ──────────────────────────────────────

# pid, parent, state, start time (five fields), command: the start time tells a new process from a reused pid, and a
# zombie (state Z) is already gone. One process's start time can differ by a second between two listings (_listed).
_PS = ["ps", "-eo", "pid=,ppid=,stat=,lstart=,args="]
#: The fields of a ``_PS`` line before its command.
_PS_FIELDS = 8
_KILL, _TERM = "kill", "-TERM"


def _docker(container: str, argv: list[str], timeout: int = 60):
    import subprocess
    try:
        return subprocess.run(["docker", "exec", container, *argv], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None


def container_procs(container: str) -> dict[tuple[int, str], tuple[int, str]] | None:
    """``{(pid, start): (parent, command)}`` of every process in ``container``, or None when it cannot be read."""
    r = _docker(container, _PS)
    if r is None or r.returncode != 0:
        return None
    out = {}
    for line in r.stdout.splitlines():
        parts = line.split(None, _PS_FIELDS)
        if len(parts) < _PS_FIELDS or not parts[0].isdigit() or not parts[1].isdigit() or parts[2].startswith("Z"):
            continue
        out[(int(parts[0]), " ".join(parts[3:_PS_FIELDS]))] = (
            int(parts[1]), parts[_PS_FIELDS] if len(parts) > _PS_FIELDS else "")
    return out


def _started(start: str) -> int | None:
    """A listing's start time as seconds, or None when it does not read as ``Sat Nov  8 01:00:00 2026``."""
    import calendar
    try:
        return calendar.timegm(time.strptime(start, "%a %b %d %H:%M:%S %Y"))
    except ValueError:
        return None


def _listed(key: tuple[int, str], keys) -> bool:
    """Whether the process ``key`` (pid, start) is among ``keys``: the same pid, started within a second. procps
    before 4 works a start time out from the clock and the uptime, each read anew and rounded down, so one process
    can read a second apart in two listings; by the string alone it was then a new process, and the server that
    predates the turn was the turn's to stop. A pid is not reused within a second."""
    if key in keys:
        return True
    pid, at = key[0], _started(key[1])
    if at is None:
        return False
    return any(then is not None and abs(then - at) <= 1 for then in (_started(s) for p, s in keys if p == pid))


def _new(before: dict, now: dict) -> dict[int, tuple[int, str]]:
    """The processes in ``now`` that were not in ``before``, but for the listing itself: ``{pid: (parent, command)}``."""
    return {pid: (ppid, cmd) for (pid, start), (ppid, cmd) in now.items()
            if not _listed((pid, start), before) and not cmd.startswith(" ".join(_PS))}


def server_tree(new: dict[int, tuple[int, str]], pattern: str | None) -> set[int]:
    """Among ``new`` (``{pid: (parent, command)}``), the server's processes: those whose command matches ``pattern``
    (``[v]llm serve``, brackets as ``pgrep`` takes them) and every one descended from them."""
    if not pattern:
        return set()
    import re
    needle = re.sub(r"\[(.)\]", r"\1", pattern)
    tree = {pid for pid, (_, cmd) in new.items() if needle in cmd}
    grew = True
    while grew:
        more = {pid for pid, (ppid, _) in new.items() if ppid in tree and pid not in tree}
        tree |= more
        grew = bool(more)
    return tree


def end_container_turn(before: dict | None, container: str | None, label: str,
                       grace: float = GRACE_S) -> tuple[list[int], list[int]]:
    """Stop, inside ``container``, what started there during the turn whose start listing is ``before``: SIGTERM to the
    roots (whose parent is not new too) first, then to the rest after up to ``grace`` seconds; never SIGKILL. The
    container's pids stopped, and those still running. Nothing for a kept turn, or one that could not be listed. A turn
    in SPARES_SERVER leaves the server it started (``server_tree``) and the detached bench (BENCH_PATTERN) running."""
    if before is None or not container or label in KEPT:
        return [], []
    pattern = SERVER_PATTERN if label in SPARES_SERVER else None
    bench = BENCH_PATTERN if label in SPARES_SERVER else None

    def to_stop(listing: dict) -> dict[int, tuple[int, str]]:
        new = _new(before, listing)
        spared = server_tree(new, pattern) | server_tree(new, bench)
        return {pid: v for pid, v in new.items() if pid not in spared}

    now = container_procs(container)
    if now is None:
        return [], []
    new = to_stop(now)
    if not new:
        return [], []
    roots = sorted(p for p, (ppid, _) in new.items() if ppid not in new)
    rest = sorted(p for p in new if p not in roots)
    _docker(container, [_KILL, _TERM, *map(str, roots)])
    deadline = time.time() + grace
    while time.time() < deadline:
        left = container_procs(container)
        if left is None or not to_stop(left):
            break
        time.sleep(1)
    left = container_procs(container) or {}
    alive = sorted(to_stop(left))
    if alive:
        _docker(container, [_KILL, _TERM, *map(str, alive)])
        time.sleep(min(grace, 5))
        alive = sorted(to_stop(container_procs(container) or {}))
    return roots + rest, alive


def stop_container_tree(container: str | None, pattern: str | None,
                        grace: float = GRACE_S) -> tuple[list[int], list[int]]:
    """Stop, inside ``container``, every process whose command matches ``pattern`` and all descended from them,
    whenever they started: SIGTERM to the roots, then to the rest once the roots are gone (or after ``grace``
    seconds); never SIGKILL. The container's pids stopped, and those still running. The tree is read before the
    first signal: a ``bash <script>`` dies at SIGTERM and leaves its client to the container's init, where no
    pattern finds it. Nothing without a container, a pattern, or a listing."""
    if not container or not pattern:
        return [], []
    listing = container_procs(container)
    if listing is None:
        return [], []
    procs = {pid: v for (pid, _), v in listing.items() if not v[1].startswith(" ".join(_PS))}
    tree = server_tree(procs, pattern)
    if not tree:
        return [], []
    snap = {key for key in listing if key[0] in tree}          # (pid, start): a reused pid is not the bench

    def left() -> list[int]:
        return sorted(pid for (pid, start) in (container_procs(container) or {}) if _listed((pid, start), snap))

    roots = sorted(p for p in tree if procs[p][0] not in tree)
    _docker(container, [_KILL, _TERM, *map(str, roots)])
    deadline = time.time() + grace
    while time.time() < deadline and set(roots) & set(left()):
        time.sleep(1)
    rest = left()
    if rest:
        _docker(container, [_KILL, _TERM, *map(str, rest)])
        deadline = time.time() + grace
        while time.time() < deadline and left():
            time.sleep(1)
    return sorted(tree), left()
