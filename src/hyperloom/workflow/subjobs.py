# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The jobs a job opens as it runs: a record, and nothing else.

A block's plan names its jobs when the block is planned, and a driver starts those. Some jobs are a loop of the
caller's own, whose work comes and goes while the job runs: what opens a piece of it, what that piece is told and
when it ends are decided in the loop, by a plan of its own. Such a job keeps a record of them in its own folder, so
that the flow's record says what the job had under it and how each ended:

    <job folder>/jobs/<name>/opened.json    what was opened, and when          (``open_job``)
    <job folder>/jobs/<name>/words.jsonl    each word it was told, in order    (``tell``)
    <job folder>/jobs/<name>/ended.json     how it ended, and when             (``end_job``)

``read_job`` gives one of them back, and ``jobs_of`` the names of all a job opened, by the time each was opened.

- **Nothing here starts, waits for or decides anything.** The plan, the pin and the booking of the block are as
  they are without these jobs: the job that opened them is the block's one job, and ends when its loop does.
- **A job is opened once and ended once.** A name that was opened is refused a second opening, also after it
  ended; a second end is refused; and a job is told nothing before it is opened or after it ended.
- **The folder outlives the run.** A job that is entered again after it was cut has the same folder, so what an
  earlier run opened is there to be read, and to be ended by the run that finds it open.
"""

from __future__ import annotations

import json
from pathlib import Path

from hyperloom.workflow import steps

#: The folder, in a job's own, of the jobs it opened.
JOBS = "jobs"
OPENED, WORDS, ENDED = "opened.json", "words.jsonl", "ended.json"
_NAME, _WHEN = "name", "opened"


class Refused(ValueError):
    """A call the record does not take: a second opening or a second end, or a word or an end for a job that is not
    open."""


def _stamped(own: dict, given: dict) -> dict:
    """``given`` under the record's ``own`` keys, which a caller's keys of the same name do not replace."""
    return {**own, **{key: value for key, value in given.items() if key not in own}}


def folder_of(parent: Path, name: str) -> Path:
    """The folder of the job ``name`` that the job in ``parent`` opened, or would open. A name is one part of a
    path."""
    if not name or name in (".", "..") or Path(name).name != name:
        raise Refused(f"{name!r} names no job: a job's name is one part of a path")
    return Path(parent) / JOBS / name


def open_job(parent: Path, name: str, what: dict) -> Path:
    """Record that the job in ``parent`` opened the job ``name``, and ``what`` it is. The opened job's folder."""
    job = folder_of(parent, name)
    if (job / OPENED).is_file():
        raise Refused(f"the job {name} was opened already: a job is opened once ({job})")
    steps.write(job / OPENED, _stamped({_NAME: name, _WHEN: steps.now()}, what))
    return job


def _open(job: Path, to: str) -> None:
    """Refuse ``to`` for a job that is not open: one never opened, or one that has ended."""
    if not (job / OPENED).is_file():
        raise Refused(f"no job was opened in {job}: nothing to {to}")
    if (job / ENDED).is_file():
        raise Refused(f"the job in {job} has ended: nothing to {to}")


def tell(job: Path, word: dict) -> None:
    """Record a word the opened job in ``job`` was told, after those it was told before."""
    _open(job, "tell")
    with open(job / WORDS, "a", encoding=steps.UTF8) as words:
        words.write(json.dumps(_stamped({"at": steps.now()}, word)) + "\n")


def end_job(job: Path, how: dict) -> None:
    """Record ``how`` the opened job in ``job`` ended. It ends once."""
    _open(job, "end")
    steps.write(job / ENDED, _stamped({"ended": steps.now()}, how))


def read_job(job: Path) -> dict:
    """The record of the job in ``job``: what was ``opened``, the ``words`` it was told in their order, and how it
    ``ended``, ``None`` while it is open."""
    if not (job / OPENED).is_file():
        raise Refused(f"no job was opened in {job}: nothing to read")
    words = job / WORDS
    told = [json.loads(line) for line in words.read_text(encoding=steps.UTF8).splitlines()] if words.is_file() else []
    ended = job / ENDED
    return {"opened": steps.read(job / OPENED), "words": told, "ended": steps.read(ended) if ended.is_file() else None}


def jobs_of(parent: Path) -> list[str]:
    """The names of the jobs the job in ``parent`` opened, by the time each was opened; those of one second by
    name."""
    folder = Path(parent) / JOBS
    if not folder.is_dir():
        return []
    opened = [steps.read(job / OPENED) for job in folder.iterdir() if (job / OPENED).is_file()]
    return [doc[_NAME] for doc in sorted(opened, key=lambda doc: (doc[_WHEN], doc[_NAME]))]


__all__ = [
    "ENDED",
    "JOBS",
    "OPENED",
    "WORDS",
    "Refused",
    "end_job",
    "folder_of",
    "jobs_of",
    "open_job",
    "read_job",
    "tell",
]
