# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Jobs the caller runs itself: awaited in its own process, in place of a launch line.

A launch line starts a job somewhere else, and the runner reads the job's folder. Some work cannot leave the
process that drives it, because it uses what that process holds. ``Awaited`` is a ``spawn_fn`` for such jobs. A
launch only notes the job. The caller then awaits what was noted, in its own task, and the job's folder gets what a
launch line leaves there: the job's ``rc`` once it has ended.

    jobs = Awaited({"prepare": prepare, "measure": measure})          # an entry for each kind of job
    with driver.driving(flow, jobs) as more:
        code = await jobs.drive(more)

- **An entry** is a coroutine function. It takes the job's folder, may leave a ``result.json`` there, and returns
  the job's exit code (``None`` is 0).
- **The planner's command** for such a job is ``command(kind, folder)``: a line that names the two. No shell runs
  it.
- **The jobs run one at a time, in the caller's task,** in the order the passes launched them. So an entry that is
  cancelled, or that raises, is cancelled or raises in the caller as if the caller had awaited it directly.
- **An entry that is cancelled, or that raises,** has not ended, and leaves no ``rc``. One that raised leaves
  the error with its traceback in its folder (``error.txt``) where that can be written; the error then goes on to
  the caller, and the drive is over.
- **A job that has not ended is pending again** when a driver next starts on the flow: it is awaited again
  (``steps.cut``). An entry that means to fail returns an exit code that is not 0.
- **An entry that returns 75** handed itself over, as any job may: the runner launches it again, or ends the
  drive there when the spec says so (``handover: stop``).

A caller that holds the workdir by a rule of its own takes no lock of the driver's: it drives
``functools.partial(driver.more, driver.passes(flow, jobs))``.
"""

from __future__ import annotations

import asyncio
import logging
import shlex
import traceback
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

from hyperloom.workflow import steps

logger = logging.getLogger(__name__)

#: The first word of the command of a job the caller awaits.
WORD = "awaited"
#: Where a failed entry's error is left, with its traceback, in the job's folder.
ERROR = "error.txt"
RC = "rc"

Entry = Callable[[Path], Awaitable["int | None"]]


def command(kind: str, out: Path) -> str:
    """The command of a job the caller awaits: the word that says so, the job's kind and its folder."""
    return " ".join(shlex.quote(word) for word in (WORD, kind, str(out)))


def _leave_rc(out: Path, code: int) -> None:
    steps.write_text(out / RC, f"{code}\n")


class _Noted:
    """The handle of a noted job: its launch is over once its ``rc`` is there."""

    pid = None

    def __init__(self, out: Path) -> None:
        self._rc = out / RC

    def poll(self) -> int | None:
        return 0 if self._rc.is_file() else None


class Awaited:
    """A ``spawn_fn`` for jobs the caller awaits itself, by their kind, and the loop that awaits them (``drive``)."""

    #: Its jobs run in the driver's own process: the launch record says so from the first, and a job cut with its
    #: driver is pending again for the next one.
    awaited = True

    def __init__(self, entries: Mapping[str, Entry], poll: float = steps.POLL_S) -> None:
        self._entries = dict(entries)
        self._poll = poll
        self._noted: list[tuple[str, Path]] = []

    def __call__(self, spec: dict, node: str, command: str) -> _Noted:
        """Note the job a pass launches. ``drive`` awaits it once the pass is over."""
        words = shlex.split(command)
        if len(words) != 3 or words[0] != WORD or words[1] not in self._entries:
            kinds = ", ".join(sorted(self._entries))
            raise ValueError(f"no job to await: {command!r} is no command of one of the kinds {kinds}")
        out = Path(words[2])
        self._noted.append((words[1], out))
        return _Noted(out)

    async def drive(self, more: Callable[[], int | None]) -> int:
        """Bring a drive to its end: after each pass (``more()``), the jobs it launched are awaited here, one after
        the other, and then the next pass is made. The drive's exit code (``driver.run``).

        A pass that launched nothing of this caller's left another job running, or a job pending again: the next
        pass is made ``poll`` seconds later."""
        while (code := more()) is None:
            if not self._noted:
                await asyncio.sleep(self._poll)
            while self._noted:
                await self._run(*self._noted.pop(0))
        return code

    async def _run(self, kind: str, out: Path) -> None:
        steps.make_dirs(out)
        (out / ERROR).unlink(missing_ok=True)  # of an earlier run of this job, which this run replaces
        try:
            code = int(await self._entries[kind](out) or 0)
        except Exception:
            told = traceback.format_exc()
            try:
                steps.write_text(out / ERROR, told)
            except OSError:  # the entry's own error is the one that goes on
                logger.warning("the error of the job in %s could not be kept there", out, exc_info=True)
            raise
        _leave_rc(out, code)


__all__ = ["ERROR", "RC", "WORD", "Awaited", "Entry", "command"]
