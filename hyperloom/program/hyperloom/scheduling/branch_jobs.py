# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A branch as a job of the job EXPLORE runs as: what the scheduler tells the flow's record of its branches.

A session is a flow, and EXPLORE is one job of it (:mod:`~hyperloom.scheduling.session_flow`). Its branches come and
go while that job runs. The roster says which branches there are, and everything about a branch is decided as it
always was; the flow's record is told what was decided, and nothing more (:mod:`hyperloom.workflow.subjobs`): a
branch whose start is asked is a job opened, a new K is a word to it, and its stop is its end. The integrator is a
job beside them for as long as EXPLORE merges, one a run of EXPLORE.

:class:`BranchJobs` keeps that record in the folder of the job EXPLORE runs as, and tells nobody in a session with
no flow under it. A branch that never started is no job: the roster alone knows it. A record that cannot be written
is logged and never fails a branch: the roster, the decision log and the blackboard say what happened either way.

The folder outlives a run of the session. A session taken up again finds the jobs an earlier run left open, and
ends each in the record as the roster stopped its branch (:meth:`BranchJobs.settle`), so that no branch reads as
open in two runs.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from hyperloom.scheduling.roster import BranchEntry
from hyperloom.workflow import subjobs

logger = logging.getLogger(__name__)

#: The name of an integrator's job, before the number of its run of EXPLORE.
INTEGRATOR = "integrator-"
#: How a job ends that a run of the session left open, and that no branch of the roster stands for.
LEFT_OPEN = "left open by an earlier run of the session"


class BranchJobs:
    """The jobs EXPLORE opens, recorded under ``record``, the folder of the job EXPLORE runs as; ``None`` records
    nothing."""

    def __init__(self, record: Path | None = None) -> None:
        self._record = record
        self._integrator = ""

    def opened(self, name: str, what: Mapping[str, object]) -> None:
        """The job ``name`` opened, and ``what`` it is."""

        record = self._record
        if record is not None:
            self._write(name, lambda: subjobs.open_job(record, name, dict(what)))

    def told(self, name: str, word: Mapping[str, object]) -> None:
        """A ``word`` to the job ``name``; nothing for a job the record does not have open."""

        job = self._open(name)
        if job is not None:
            self._write(name, lambda: subjobs.tell(job, dict(word)))

    def ended(self, name: str, how: Mapping[str, object]) -> None:
        """``how`` the job ``name`` ended; nothing for a job the record does not have open, which is every branch
        that never started."""

        job = self._open(name)
        if job is not None:
            self._write(name, lambda: subjobs.end_job(job, dict(how)))

    def integrator_opened(self) -> None:
        """The integrator of this run of EXPLORE started merging: a job of its own, numbered by the run."""

        if self._record is not None:
            earlier = sum(1 for name in self._names() if name.startswith(INTEGRATOR))
            self._integrator = f"{INTEGRATOR}{earlier + 1}"
            self.opened(self._integrator, {"kind": "integrator"})

    def integrator_ended(self, reason: str) -> None:
        """This run's integrator stopped merging, EXPLORE having ended for ``reason``; nothing when it never
        started."""

        if self._integrator:
            self.ended(self._integrator, {"reason": reason})
            self._integrator = ""

    def settle(self, entries: Iterable[BranchEntry]) -> None:
        """End every job the record has open that an earlier run of the session left so: a branch of ``entries``
        that is stopped ends as the roster stopped it, and a job no branch stands for, an integrator's, as left
        open. A branch still live stays open."""

        roster = {entry.branch: entry for entry in entries}
        for name in self._names():
            entry = roster.get(name)
            if entry is None:
                self.ended(name, {"reason": LEFT_OPEN})
            elif entry.stop is not None:
                self.ended(name, {"cause": entry.stop.cause.value, "reason": entry.stop.reason, "found": LEFT_OPEN})

    def _names(self) -> list[str]:
        """The jobs the record has, in the order they opened; none without a record, or with one that cannot be
        read."""

        if self._record is None:
            return []
        try:
            return subjobs.jobs_of(self._record)
        except (OSError, ValueError) as error:
            logger.error("the flow's record of the branches in %s was not read: %s", self._record, error)
            return []

    def _open(self, name: str) -> Path | None:
        """The folder of the job ``name`` when the record has it open: opened, by this run or an earlier one, and
        not ended."""

        if self._record is None:
            return None
        job = subjobs.folder_of(self._record, name)
        return job if (job / subjobs.OPENED).is_file() and not (job / subjobs.ENDED).is_file() else None

    def _write(self, name: str, call: Callable[[], object]) -> None:
        try:
            call()
        except (OSError, ValueError) as error:
            logger.error("the flow's record of %s was not written: %s", name, error)


__all__ = ["INTEGRATOR", "LEFT_OPEN", "BranchJobs"]
