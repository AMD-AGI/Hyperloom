# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's processes: the ones a peer started and handed over, each leading a session of its own, recorded in
``MB-pids.jsonl``.

``proctree.collect_tree`` never signals the caller's own process group, so a child that shares it cannot be killed
cleanly; every registered process therefore leads a new session, and a terminal's Ctrl-C no longer reaches it, which
is why the scheduler forwards a stop explicitly. Tree kills block, so they run in a worker thread to keep the event loop and its
signal handlers responsive.

A child that exits orphans whatever it started; a descendant leading a session of its own then leaves both the child's
tree and its group. Inside :func:`adopting_orphans` such orphans are reparented to the scheduler instead of to init, so
every process the session started, registered or not, is a child of the scheduler or a descendant of one: the session
kill reaches them and the leftovers name them.

The file outlives the session, killed sessions included, so :func:`live_processes` reads it back to say whether
anything of a session is still running: the emergency ``final-only`` recovery may not race a session that still runs.
A run therefore records the scheduler itself as well, on :data:`SCHEDULER_BRANCH`, because a scheduler that died
before handing a process over and one that has not been handed one yet leave the same records.
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

from hyperloom_common.jsonio import read_jsonl
from hyperloom_common.shared_storage import open_shared_append
from hyperloom.common.owner_scope import local_owner_scope, process_started_at, same_environment
from hyperloom_common.proctree import collect_tree, descendants, group_members, kill_tree, proc_identity, running
from hyperloom.blackboard.codec import decode
from hyperloom.session.clock import Clock

logger = logging.getLogger(__name__)

_ZOMBIE_STATE = "Z"
#: ``prctl`` option from ``<linux/prctl.h>``.
_PR_SET_CHILD_SUBREAPER = 36
#: How long after a process started its record may have been written, for a pid to still be the one recorded.
_RECORDING_SECONDS = 1.0
#: The branch of a leftover no registered process accounts for.
UNREGISTERED_BRANCH = ""
#: The branch of the scheduler's own record, which runs no branch and is registered for neither kill nor leftover.
SCHEDULER_BRANCH = "scheduler"


@contextmanager
def adopting_orphans() -> Iterator[None]:
    """Make this process the child subreaper of everything it starts, for the duration (Linux).

    An orphaned descendant is reparented to this process rather than to init. Nothing reaps an adopted orphan here in
    general: it stays a zombie until this process exits. A zombie holds only its pid, and ``running`` skips it, so the
    kills and the leftovers are unaffected. Reaping them all is not safe: an in-process caller, such as the AI work
    socket, starts a child in a session of its own and registers it only after the launch, and until then nothing
    tells that child from an orphan, so a reap would take the exit status its ``poll`` needs. A local sandbox's reap is
    the exception: it waits only the processes it found below the launchers it killed or by the sandbox's tag, by pid
    and start time (``proctree.reap_exited_children``), so the processes of every test it ran do not stay behind as
    zombies.
    """

    _set_child_subreaper(1)
    try:
        yield
    finally:
        _set_child_subreaper(0)


def _set_child_subreaper(on: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, on, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


@dataclass(frozen=True)
class ProcessRecord:
    """One line of ``MB-pids.jsonl``; ``pgid`` equals ``pid`` because the process leads its own session.

    A leftover no registered process accounts for is described the same way, on :data:`UNREGISTERED_BRANCH`, with its
    own group and the time it started. The scheduler's own record, on :data:`SCHEDULER_BRANCH`, names the group it
    runs in, which it does not lead.
    """

    pid: int
    pgid: int
    started_at: float
    branch: str
    argv: tuple[str, ...]
    owner_scope: str


class ProcessRegistry:
    """Adopts, records and kills the session's processes, by branch or all at once."""

    def __init__(self, pids_file: Path, clock: Clock) -> None:
        self._pids_file = pids_file
        self._clock = clock
        self._registered: list[ProcessRecord] = []

    def adopt(self, pid: int, *, branch: str, argv: Sequence[str]) -> ProcessRecord:
        """Take over ``pid``, which a peer started for ``branch`` as the leader of a session of its own, so the kills
        of ``branch`` and of the session reach its process group; raises ``ValueError`` when it is not running or
        leads no group.

        The AI work socket starts the agent CLI that way; the specialist runtime adopts every process it has it start.
        The adopted process is never reaped here, so its group, not its pid, says whether it still runs.
        """

        try:
            leads_group = os.getpgid(pid) == pid
        except ProcessLookupError as exc:
            raise ValueError(f"process {pid} of {branch} is not running") from exc
        if not leads_group:
            raise ValueError(f"process {pid} of {branch} does not lead its own process group")
        return self._register(pid, branch, argv)

    def forget(self, pid: int) -> None:
        """Drop the record of ``pid``, which the peer that started it collected, once nothing of its group runs, so a
        later group reusing the id is never mistaken for it; a group a member of which still runs stays registered
        for the kills. Blocks on ``/proc``."""

        self._registered = [r for r in self._registered if r.pid != pid or _live_roots(r)]

    def record_scheduler(self) -> None:
        """Record this process in ``MB-pids.jsonl``, so the file says whether the session still runs even before it
        was handed a process.

        It is not registered: the kills and the leftovers are about what the session started, and the scheduler ends
        the session itself.
        """

        self._write(
            ProcessRecord(
                pid=os.getpid(),
                pgid=os.getpgid(0),
                started_at=self._clock.now(),
                branch=SCHEDULER_BRANCH,
                argv=tuple(sys.argv),
                owner_scope=local_owner_scope(),
            )
        )

    def _register(self, pid: int, branch: str, argv: Sequence[str]) -> ProcessRecord:
        record = ProcessRecord(
            pid=pid,
            pgid=pid,
            started_at=self._clock.now(),
            branch=branch,
            argv=tuple(argv),
            owner_scope=local_owner_scope(),
        )
        self._write(record)
        self._registered.append(record)
        return record

    def _write(self, record: ProcessRecord) -> None:
        # 664: final-only of the run's next leg, maybe another account of the group, appends to it.
        with os.fdopen(open_shared_append(self._pids_file), "a", encoding="utf-8") as pids:
            pids.write(json.dumps(asdict(record)) + "\n")

    async def kill_branch(self, branch: str) -> bool:
        """Kill every tree registered for ``branch``; True when nothing of them is left."""

        return await self._kill([r for r in self._registered if r.branch == branch])

    async def kill_all(self) -> bool:
        """Kill every registered tree and every unregistered child's; True when nothing of them is left."""

        children = await asyncio.to_thread(_unregistered_children, tuple(self._registered))
        return await self._kill(self._registered, children)

    async def leftovers(self) -> tuple[ProcessRecord, ...]:
        """The records whose root or any member of their process group is still running, then one per unregistered
        child still running."""

        registered = tuple(self._registered)
        alive = await asyncio.to_thread(_alive, registered)
        return (*alive, *await asyncio.to_thread(_unregistered_records, registered))

    async def _kill(self, registered: Sequence[ProcessRecord], extra: Sequence[int] = ()) -> bool:
        gone = await asyncio.to_thread(_kill_trees, tuple(registered), tuple(extra))
        scanned = tuple(self._registered)
        # A process adopted while the scan runs is not in it and must stay registered.
        dead = set(scanned) - set(await asyncio.to_thread(_alive, scanned))
        self._registered = [r for r in self._registered if r not in dead]
        return gone


def live_processes(pids_file: Path) -> tuple[ProcessRecord, ...]:
    """The processes ``pids_file`` records that are still running here; raises ``ValueError`` when the file holds a
    line that is no record, or when this environment cannot be told from the one that wrote it.

    A record of another ownership scope names no process of this environment: the container its session ran in is
    gone, and its pids are either absent here or someone else's by now. Every other record is answered by its own
    process, so a session that still runs is never taken for one that ended. Where no record can be answered at all,
    because the scope here is unobservable, the refusal is the only answer that does not race a live session.
    """

    local = local_owner_scope()
    if not local:
        raise ValueError(f"the execution scope here is unobservable, so {pids_file} cannot say what of it still runs")
    records = _recorded(pids_file)
    return tuple(r for r in records if not _another_environment(r.owner_scope, local) and _still_runs(r))


class SchedulerState(str, Enum):
    """What can be said of a recorded scheduler from here: it runs, it ended, or nothing, and why not."""

    RUNNING = "running"
    ENDED = "ended"
    OTHER_ENVIRONMENT = "unknown: other environment"
    UNOBSERVABLE_SCOPE = "unknown: unobservable scope"
    DAMAGED_PID_FILE = "unknown: damaged pid file"


@dataclass(frozen=True)
class SchedulerStatus:
    """The newest scheduler a session recorded: when it started, and its state. ``started_at`` is ``None`` only for a
    damaged file, where the newest record cannot be told."""

    started_at: float | None
    state: SchedulerState


def newest_scheduler(pids_file: Path) -> SchedulerStatus | None:
    """The state of the scheduler ``pids_file`` recorded last by ``started_at``; ``None`` when it records none. A
    ``run`` leg and a ``run --resume`` leg record theirs, and a ``final-only`` leg once it runs FINAL; a ``final-only``
    leg that runs no FINAL and a ``conc-sweep`` leg record none.

    The rules of :func:`live_processes` answer it, but where that function refuses, this one says why it cannot tell:
    the file holds a line that is no record, or the scope here is unobservable. A record of another ownership scope is
    not called ended, since its process may run in an environment this one cannot see.
    """

    if not pids_file.is_file():
        return None
    try:
        records = _recorded(pids_file)
    except ValueError:
        return SchedulerStatus(None, SchedulerState.DAMAGED_PID_FILE)
    schedulers = [r for r in records if r.branch == SCHEDULER_BRANCH]
    if not schedulers:
        return None
    newest = max(schedulers, key=lambda r: r.started_at)
    local = local_owner_scope()
    if not local:
        state = SchedulerState.UNOBSERVABLE_SCOPE
    elif _another_environment(newest.owner_scope, local):
        state = SchedulerState.OTHER_ENVIRONMENT
    else:
        state = SchedulerState.RUNNING if _still_runs(newest) else SchedulerState.ENDED
    return SchedulerStatus(newest.started_at, state)


def _recorded(pids_file: Path) -> tuple[ProcessRecord, ...]:
    """Every record ``pids_file`` holds. The line a kill cut short is skipped, since a torn write ends the file and
    the records before it still say what runs; a line that is no record at all is a damaged file and raises."""

    rows = read_jsonl(
        pids_file, on_error=lambda exc: logger.warning("skipping what cannot be read from %s: %s", pids_file, exc)
    )
    try:
        return tuple(decode(ProcessRecord, row) for row in rows)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{pids_file} holds a line that is no process record: {exc}") from exc


def _another_environment(recorded: str, local: str) -> bool:
    """Whether ``recorded`` names an environment that is not this one. A record that names no scope at all was
    written where ownership was unobservable, and its own process says whether it runs."""

    return bool(recorded) and not same_environment(recorded, local)


def _still_runs(record: ProcessRecord) -> bool:
    """Whether the recorded process itself still runs. A pid whose process started after the record was written is a
    reused one and runs nothing of the session; a process whose start cannot be read counts as running."""

    if not running(record.pid):
        return False
    started = process_started_at(record.pid)
    return started is None or started.timestamp() <= record.started_at + _RECORDING_SECONDS


def _alive(registered: tuple[ProcessRecord, ...]) -> tuple[ProcessRecord, ...]:
    return tuple(r for r in registered if _live_roots(r))


def _kill_trees(registered: tuple[ProcessRecord, ...], extra: Sequence[int]) -> bool:
    """Kill every live tree of ``registered`` and of ``extra``; True when nothing of them is left. Blocks on ``/proc``
    and signals."""

    roots = [*(pid for r in registered for pid in _live_roots(r)), *extra]
    return kill_tree(collect_tree(roots)) if roots else True


def _unregistered_children(registered: tuple[ProcessRecord, ...]) -> tuple[int, ...]:
    """This process's running children outside its own group and every registered group. Blocks on ``/proc``.

    The scheduler's own group holds only what it runs inline, such as git; a registered group is reached through its
    record.
    """

    me = os.getpid()
    known = {os.getpgid(0), *(r.pgid for r in registered)}
    children = []
    for pid, _ in descendants(me):
        identity = proc_identity(pid)
        if identity is None or identity[0] != me or not running(pid):
            continue
        try:
            if os.getpgid(pid) not in known:
                children.append(pid)
        except ProcessLookupError:
            continue
    return tuple(sorted(children))


def _unregistered_records(registered: tuple[ProcessRecord, ...]) -> tuple[ProcessRecord, ...]:
    records = []
    for pid in _unregistered_children(registered):
        started = process_started_at(pid)
        try:
            pgid = os.getpgid(pid)
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[:-1]
        except OSError:
            continue
        if started is not None:
            argv_text = tuple(arg.decode(errors="replace") for arg in argv)
            records.append(
                ProcessRecord(pid, pgid, started.timestamp(), UNREGISTERED_BRANCH, argv_text, local_owner_scope())
            )
    return tuple(records)


def _live_roots(record: ProcessRecord) -> tuple[int, ...]:
    """Every running member of the registered group, its root among them while it runs.

    A member orphaned by its root's exit is no longer the root's descendant, but stays in the group. The root leads
    its group, so it is among the members while it runs. A kill forgets a record whose group is empty, so a later
    group reusing the id is never mistaken for it.
    """

    return tuple(sorted(pid for pid, _, state in group_members(record.pgid) if state != _ZOMBIE_STATE))


__all__ = [
    "SCHEDULER_BRANCH",
    "UNREGISTERED_BRANCH",
    "ProcessRecord",
    "ProcessRegistry",
    "SchedulerState",
    "SchedulerStatus",
    "adopting_orphans",
    "live_processes",
    "newest_scheduler",
]
