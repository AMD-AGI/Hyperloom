# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What FINAL keeps of a validation it has begun: a record for each step that ended.

FINAL validates a candidate in three steps (its reproduction, its sweep, every case of the regression set), and
chooses once every step of every candidate has ended. A FINAL that is cut before it chooses, by a stop or by the end
of the job it runs in, has measured for nothing unless what ended is kept. :class:`FinalRecords` keeps it: each step
that ended leaves its result in the session's FINAL directory, and the FINAL that carries on reads it in place of
running the step again.

**An attempt** is one FINAL from its first step to its choice, in a directory of its own
(``checks/<state>-<n>``). A record is read only within the attempt that wrote it:

- **over the same session.** ``state`` names every branch's head and how many commits it holds. A FINAL after more
  EXPLORE has other candidates, and a regression set with the cases the new commits registered: it is another
  attempt.
- **before the choice.** An attempt ends when FINAL has chosen (:meth:`FinalRecords.end`), whatever it chose. A FINAL
  run again over a session whose FINAL chose nothing measures again, as it always did: that is what running it
  again is for.

Within an attempt a step's record is read when it still says what the step would measure now:

- **on this node.** A session whose tests run on this machine's cards ranks its candidates on one node's
  measurements, so a reproduction or a sweep recorded on another node is run again here. A regression verdict is
  kept wherever it ran: a case reproduces or it does not. A session measured in a grant's sandboxes gives no node,
  and keeps every record.
- **held to the same value.** A reproduction is judged against its commit's recorded value; where that value has
  been measured again since, the reproduction is too.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

from hyperloom.blackboard.codec import decode, encode
from hyperloom.common.session_files import shared_options
from hyperloom.contracts.blackboard.records import BranchProgress
from hyperloom_common.io import atomic_write_json

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: The steps of a candidate's validation, each a file ``<step>.json`` in the candidate's directory of the attempt.
REPRODUCTION, SWEEP, REGRESSION = "reproduction", "sweep", "regression"
#: In the session's FINAL directory: the attempts.
CHECKS_DIR = "checks"
#: In an attempt's directory once FINAL has chosen: what it chose. Its steps' records are read no more.
CHOSEN_FILE = "chosen.json"
UTF8 = "utf-8"


@dataclass(frozen=True)
class Step(Generic[T]):
    """One step of a candidate's validation: its ``name``, the ``kind`` of result it leaves, and whether that result
    is the same wherever it ran (``any_node``) or the node's it was measured on."""

    name: str
    kind: type[T]
    any_node: bool = False


@dataclass(frozen=True)
class FinalWindow:
    """How long FINAL has: ``until`` is when a step must have ended, in the seconds of the session's clock, which
    ``now`` reads; ``test_seconds`` is one test of the workload at its primary conc, which prices a step."""

    until: float
    now: Callable[[], float]
    test_seconds: float

    def fits(self, seconds: float) -> bool:
        """Whether a step that takes ``seconds`` and starts now ends in time."""
        return self.now() + seconds <= self.until


class FinalUnfinished(Exception):
    """FINAL did not finish its validation: ``left`` names, by candidate, the steps that would have ended past the
    window and were not started. What ended is kept, and the FINAL that carries on runs what is left."""

    def __init__(self, left: Mapping[str, tuple[str, ...]]) -> None:
        steps = "; ".join(f"{label}: {', '.join(names)}" for label, names in left.items())
        super().__init__(f"FINAL is not finished: these steps would have ended past the hand-off ({steps})")
        self.left = dict(left)


def raise_left(label: str, steps: Mapping[str, asyncio.Future[Any]]) -> None:
    """Raise :class:`FinalUnfinished` when a step of the candidate ``label`` was not started: its future ended with
    no result, where a step that ran ends with one, an error, or a cancel."""

    left = tuple(
        name
        for name, step in steps.items()
        if step.done() and not step.cancelled() and step.exception() is None and step.result() is None
    )
    if left:
        raise FinalUnfinished({label: left})


def session_state(progress: Sequence[BranchProgress]) -> str:
    """A name for what the session holds: every branch's head and its count of commits. Two FINALs over the same
    state have the same candidates and the same regression set."""

    rows = sorted((row.branch, row.head_commit, row.commits) for row in progress)
    return hashlib.sha256(json.dumps(rows).encode(UTF8)).hexdigest()[:12]


class FinalRecords:
    """The records of FINAL's steps in ``directory``, the session's FINAL directory, for a FINAL measured on
    ``node``; ``None`` for a session measured in a grant's sandboxes, whose tests run where the grant puts them."""

    def __init__(self, directory: Path, node: str | None = None) -> None:
        self._checks = directory / CHECKS_DIR
        self._node = node
        self._attempt: Path | None = None

    @property
    def node(self) -> str | None:
        """The node this FINAL is measured on; ``None`` where its tests run wherever a grant puts them."""
        return self._node

    def begin(self, state: str) -> Path:
        """Take up the attempt an earlier FINAL began over ``state`` and did not end, or begin a new one; its
        directory. Blocks."""

        made = sorted(self._attempts(state))
        if made and not (made[-1][1] / CHOSEN_FILE).is_file():
            self._attempt = made[-1][1]
            logger.info("FINAL carries on the validation an earlier run began (%s)", self._attempt)
        else:
            self._attempt = self._checks / f"{state}-{(made[-1][0] if made else 0) + 1}"
        return self._attempt

    def _attempts(self, state: str) -> list[tuple[int, Path]]:
        found = []
        for path in self._checks.glob(f"{state}-*"):
            number = path.name[len(state) + 1 :]
            if path.is_dir() and number.isdigit():
                found.append((int(number), path))
        return found

    def read(self, step: Step[T], commit: str, held_to: float | None = None) -> T | None:
        """The result ``step`` of ``commit`` left in this attempt; ``None`` when it left none, the record cannot be
        read, it was measured on another node (for a step whose result is a node's) or held to another value than
        ``held_to``. Blocks."""

        path = self._path(commit, step.name)
        if path is None or not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding=UTF8))
            here = step.any_node or self._node is None or record["node"] == self._node
            if record["held_to"] != held_to or not here:
                return None
            return decode(step.kind, record["result"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("FINAL runs the %s of %s again: its record cannot be read (%s)", step.name, commit, exc)
            return None

    def write(self, step: Step[T], commit: str, result: T, held_to: float | None = None) -> None:
        """Keep ``result`` as what ``step`` of ``commit`` left in this attempt. Blocks."""

        path = self._path(commit, step.name)
        if path is None:
            return
        record = {"commit": commit, "step": step.name, "node": self._node, "held_to": held_to}
        _write(path, {**record, "result": encode(result)})

    def end(self, chosen: str | None) -> None:
        """FINAL has chosen ``chosen``, or nothing: the attempt is over, and a later FINAL begins another. Blocks."""

        if self._attempt is not None:
            _write(self._attempt / CHOSEN_FILE, {"chosen": chosen})
            self._attempt = None

    def _path(self, commit: str, step: str) -> Path | None:
        return None if self._attempt is None else self._attempt / commit / f"{step}.json"


def _write(path: Path, document: Mapping[str, Any]) -> None:
    """Write a record whole, as a file of the session's: a later leg, maybe another account of the group, reads it
    and writes beside it."""

    atomic_write_json(path, document, options=shared_options(document))


__all__ = [
    "CHECKS_DIR",
    "CHOSEN_FILE",
    "REGRESSION",
    "REPRODUCTION",
    "SWEEP",
    "FinalRecords",
    "FinalUnfinished",
    "FinalWindow",
    "Step",
    "raise_left",
    "session_state",
]
