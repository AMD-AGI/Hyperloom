# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What FINAL keeps of a validation it has begun: a record for each step that ended, and for a reproduction whose first
two cold starts disagreed.

FINAL validates a candidate in steps (its reproduction, its sweep, every case of the regression set, its accuracy test),
and chooses once every step of every candidate has ended. A FINAL that is cut before it chooses, by a stop or by the end
of the job it runs in, has measured for nothing unless what ended is kept. :class:`FinalRecords` keeps it: each step
that ended leaves its result in the session's FINAL directory, and the FINAL that carries on reads it in place of
running the step again. A reproduction that needs a third cold start leaves the request id of its first one before
the third is asked for (:data:`TIEBREAK`), and the FINAL that carries on runs the third alone.

**An attempt** is one FINAL from its first step to its choice, in a directory of its own
(``checks/<state>-<n>``). A record is read only within the attempt that wrote it:

- **over the same session.** ``state`` names every branch's head and how many commits it holds. A FINAL after more
  EXPLORE has other candidates: it is another attempt.
- **before the choice.** An attempt ends when FINAL has chosen (:meth:`FinalRecords.end`), whatever it chose. A FINAL
  run again over a session whose FINAL chose nothing measures again, as it always did: that is what running it
  again is for.

Within an attempt a step's record is read when it still says what the step would measure now:

- **on this node.** FINAL ranks its candidates on one node's measurements, so a reproduction or a sweep recorded on
  another node is run again here, and so are the first two cold starts of a reproduction that needs a third. A
  regression verdict is kept wherever it ran, as a case reproduces or it does not, and so is an accuracy score.
- **held to the same value.** A reproduction is judged against its commit's recorded value; where that value has
  been measured again since, the reproduction is too.
- **over the same cases.** A regression verdict says nothing of a case it did not run. The FINAL that carries on can
  hold one more with no commit made, a case of another session's that runs clean on the root; then every case runs
  again.

Only an answer about the candidate is kept as a step's result. A sweep the infrastructure failed, a regression set
that failed on cases without a verdict alone and a cold start of the root that measured nothing say nothing of it
(:attr:`Step.undecided`): the FINAL that carries on runs them again.

**A window** (:class:`FinalWindow`) is the time a FINAL has in the leg it runs in. A step that would end past it is
not started: the next leg's FINAL carries the attempt on and runs it. A FINAL without one starts every step.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, NamedTuple, TypeVar

from hyperloom.blackboard.codec import decode, encode
from hyperloom.common.session_files import shared_options
from hyperloom.contracts.blackboard.records import BranchProgress
from hyperloom.contracts.gate import TIEBREAK_TESTS
from hyperloom_common.io import atomic_write_json

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: The steps of a candidate's validation, each a file ``<step>.json`` in the candidate's directory of the attempt.
REPRODUCTION, SWEEP, REGRESSION, ACCURACY = "reproduction", "sweep", "regression", "accuracy"
#: What a step's result was judged against: a commit's recorded value, or the ids of the regression set's cases.
HeldTo = float | frozenset[str] | None
#: In the session's FINAL directory: the attempts.
CHECKS_DIR = "checks"
#: In an attempt's directory once FINAL has chosen: what it chose. Its steps' records are read no more.
CHOSEN_FILE = "chosen.json"
UTF8 = "utf-8"


@dataclass(frozen=True)
class Step(Generic[T]):
    """One step of a candidate's validation: its ``name``, the ``kind`` of result it leaves, whether that result is
    the same wherever it ran (``any_node``) or the node's it was measured on, and what tells a result that is
    ``undecided``, no answer about the candidate; ``None`` for a step whose every result is one."""

    name: str
    kind: type[T]
    any_node: bool = False
    undecided: Callable[[T], bool] | None = None


#: Kept beside the steps for a reproduction whose first two cold starts disagreed: the request id of the first.
TIEBREAK = Step("reproduction-tiebreak", str)


class StepTime(NamedTuple):
    """How long a step takes: ``tests``, the seconds of all its tests, and ``chain``, those of the longest run of them
    that go one after the other however many tests run at once."""

    tests: float
    chain: float

    @classmethod
    def in_turn(cls, tests: int, test_seconds: float) -> StepTime:
        """The time of ``tests`` tests of ``test_seconds`` each that go one after the other."""

        return cls(tests * test_seconds, tests * test_seconds)


@dataclass
class FinalWindow:
    """How long a FINAL has in its leg: ``until`` is when a step must have ended, in the seconds of the session's
    clock, which ``now`` reads. ``test_seconds`` is how long one test of the workload at its primary conc takes,
    which prices a step, but an accuracy test by the ``accuracy_seconds`` the root's took, and ``tests_at_once`` how
    many tests run side by side. ``left`` names steps with tests that did not fit, by candidate, with how long what is
    left of each takes, and ``progressed`` is whether a step that ran tests, or the first two cold starts of a
    reproduction that needs a third, ended and was kept: then the next FINAL has less to do. What an earlier leg had measured on another node is in ``again`` instead, with how long it takes,
    and what this node had kept is in ``read_back``: a next leg on a node of its own measures both once more.
    ``unsettled`` is whether the next leg measures the baseline again on this node too, and with it what is held to
    it: a step any leg had ended before is then in ``again``.

    The candidates' steps share the toolbox's queue, so a step is held to when every step started would have ended
    with it, whatever order the queue takes their tests in."""

    until: float
    now: Callable[[], float]
    test_seconds: float
    tests_at_once: int = 1
    accuracy_seconds: float = 0.0
    left: dict[str, dict[str, StepTime]] = field(default_factory=dict)
    progressed: bool = False
    unsettled: bool = False
    again: list[StepTime] = field(default_factory=list)
    read_back: list[StepTime] = field(default_factory=list)
    _started: dict[tuple[str, str], StepTime] = field(default_factory=dict)
    _opened: float = field(init=False)

    def __post_init__(self) -> None:
        self._opened = self.now()

    def price(self, step: str) -> float:
        """How long one test of ``step`` takes."""

        return self.accuracy_seconds if step == ACCURACY else self.test_seconds

    def starts(self, label: str, step: str, takes: StepTime) -> bool:
        """Whether ``step`` of the candidate ``label``, which ``takes`` that long, may start now; it then counts as
        started until it has :meth:`ended`. One that would end past the window may not, and is noted as left; one with no
        test to run always may."""

        if not takes.tests or self.now() + self._seconds((*self._started.values(), takes)) <= self.until:
            self._started[label, step] = takes
            return True
        logger.info("FINAL: the %s of %s would end past the hand-off: not started", step, label)
        self.left.setdefault(label, {})[step] = takes
        return False

    def ended(self, label: str, step: str) -> None:
        """``step`` of ``label`` has no test left in the queue."""

        self._started.pop((label, step), None)

    def starts_tiebreak(self, label: str, new: bool) -> bool:
        """The first two cold starts of ``label`` ended and disagree: whether the third may start now. ``new`` is
        whether they were kept and no earlier leg had them, which is progress; one that is left has only the third to
        run on this node, and all of them on another."""

        self.ended(label, REPRODUCTION)
        self.progressed = self.progressed or new
        if self.starts(label, REPRODUCTION, StepTime.in_turn(1, self.test_seconds)):
            return True
        if not new:
            self.again.append(StepTime.in_turn(TIEBREAK_TESTS - 1, self.test_seconds))
        return False

    @property
    def running(self) -> bool:
        """Whether a step that was started has not ended."""

        return bool(self._started)

    def longest_left(self) -> tuple[str, float, float] | None:
        """The step left that takes longest, by its name and its candidate's, how long it takes alone, and by how much
        the window, from its start, is too short for that; ``None`` when none was left."""

        alone = [
            (self._seconds([takes]), f"the {step} of {label}")
            for label, steps in self.left.items()
            for step, takes in steps.items()
        ]
        if not alone:
            return None
        seconds, name = max(alone)
        return name, seconds, self._opened + seconds - self.until

    def on_another_node(self) -> tuple[float, float]:
        """How long the steps measured again, those read back and those not ended take together, which a leg on another
        node runs, and by how much the window, from its start, is too short for that."""

        left = (takes for steps in self.left.values() for takes in steps.values())
        seconds = self._seconds([*self.again, *self.read_back, *self._started.values(), *left])
        return seconds, self._opened + seconds - self.until

    def _seconds(self, steps: Sequence[StepTime]) -> float:
        """The longest ``steps`` take together: the queue leaves no slot free while a test waits, so all slots are
        busy but while the last chain runs out."""

        slots = self.tests_at_once
        tests, chain = sum(step.tests for step in steps), max(step.chain for step in steps)
        return (tests + (slots - 1) * chain) / slots


class FinalUnfinished(Exception):
    """FINAL could not fit every test in its window. ``left`` names the incomplete steps by candidate; completed
    steps, and the first two cold starts of a reproduction that needs a third, are kept for the FINAL that carries on.
    """

    def __init__(self, left: Mapping[str, Iterable[str]]) -> None:
        steps = "; ".join(f"{label}: {', '.join(names)}" for label, names in left.items())
        super().__init__(f"FINAL is not finished: these steps would have ended past the hand-off ({steps})")
        self.left = {label: tuple(names) for label, names in left.items()}


def session_state(progress: Sequence[BranchProgress]) -> str:
    """A name for what the session has committed: every branch's head and its count of commits. The regression set is
    no part of it: a case of another session's joins the set with no commit."""

    rows = sorted((row.branch, row.head_commit, row.commits) for row in progress)
    return hashlib.sha256(json.dumps(rows).encode(UTF8)).hexdigest()[:12]


class FinalRecords:
    """The records of FINAL's steps in ``directory``, the session's FINAL directory, for a FINAL measured on
    ``node``; ``None`` where the session's toolbox does not say where its tests run."""

    def __init__(self, directory: Path, node: str | None) -> None:
        self._checks = directory / CHECKS_DIR
        self._node = node
        self._attempt: Path | None = None

    @property
    def node(self) -> str | None:
        """The node this FINAL is measured on; ``None`` where the session's toolbox does not say."""
        return self._node

    def begin(self, state: str) -> None:
        """Take up the attempt an earlier FINAL began over ``state`` and did not end, or begin a new one. Blocks."""

        made = sorted(self._attempts(state))
        if made and not (made[-1][1] / CHOSEN_FILE).is_file():
            self._attempt = made[-1][1]
            logger.info("FINAL carries on the validation an earlier run began (%s)", self._attempt)
        else:
            self._attempt = self._checks / f"{state}-{(made[-1][0] if made else 0) + 1}"

    def _attempts(self, state: str) -> list[tuple[int, Path]]:
        found = []
        for path in self._checks.glob(f"{state}-*"):
            number = path.name[len(state) + 1 :]
            if path.is_dir() and number.isdigit():
                found.append((int(number), path))
        return found

    def read(self, step: Step[T], commit: str, held_to: HeldTo = None) -> T | None:
        """The result ``step`` of ``commit`` left in this attempt; ``None`` when it left none, the record cannot be
        read, it was measured on another node (for a step whose result is a node's) or held to anything but
        ``held_to``. Blocks."""

        path = self._path(commit, step.name)
        if path is None or not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding=UTF8))
            here = step.any_node or record["node"] == self._node
            if record["held_to"] != encode(held_to) or not here:
                return None
            return decode(step.kind, record["result"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("FINAL runs the %s of %s again: its record cannot be read (%s)", step.name, commit, exc)
            return None

    def repeats(self, step: Step[Any], commit: str, window: FinalWindow | None) -> bool:
        """Whether a run of ``step`` of ``commit`` in ``window`` repeats one that the next leg may have to repeat too:
        this attempt has a result of it, another node's, or any node's in an ``unsettled`` window. Blocks."""

        path = self._path(commit, step.name)
        if window is None or step.any_node or path is None or not path.is_file():
            return False
        try:
            return window.unsettled or json.loads(path.read_text(encoding=UTF8))["node"] != self._node
        except (OSError, ValueError, KeyError, TypeError):
            return False  # :meth:`read` said why

    def write(self, step: Step[T], commit: str, result: T, held_to: HeldTo = None) -> bool:
        """Keep ``result`` as what ``step`` of ``commit`` left in this attempt, unless it is undecided; whether it is
        kept. Blocks."""

        path = self._path(commit, step.name)
        if path is None or (step.undecided is not None and step.undecided(result)):
            return False
        record = {"commit": commit, "step": step.name, "node": self._node, "held_to": encode(held_to)}
        return _write(path, {**record, "result": encode(result)})

    def keep_tiebreak(self, commit: str, first: str, held_to: HeldTo, window: FinalWindow | None) -> bool:
        """Keep ``first``, the request id of the cold start of ``commit`` that its retest disagreed with; whether it is
        kept and is none a leg before ``window`` had measured. Blocks."""

        earlier = [self.repeats(step, commit, window) for step in (Step(REPRODUCTION, object), TIEBREAK)]
        return self.write(TIEBREAK, commit, first, held_to) and not any(earlier)

    def end(self, chosen: str | None) -> None:
        """FINAL has chosen ``chosen``, or nothing: the attempt is over, and a later FINAL begins another. Blocks."""

        if self._attempt is not None:
            _write(self._attempt / CHOSEN_FILE, {"chosen": chosen})
            self._attempt = None

    def _path(self, commit: str, step: str) -> Path | None:
        return None if self._attempt is None else self._attempt / commit / f"{step}.json"


def _write(path: Path, document: Mapping[str, Any]) -> bool:
    """Write a record whole, as a file of the session's: a later leg, maybe another account of the group, reads it
    and writes beside it; whether it was written. One that cannot be is said at WARNING and left out: FINAL has the
    result."""

    try:
        atomic_write_json(path, document, options=shared_options(document))
    except OSError as exc:
        logger.warning("FINAL goes on without the record %s: it cannot be written (%s)", path, exc)
        return False
    return True


__all__ = [
    "ACCURACY",
    "CHECKS_DIR",
    "CHOSEN_FILE",
    "REGRESSION",
    "REPRODUCTION",
    "SWEEP",
    "TIEBREAK",
    "FinalRecords",
    "FinalUnfinished",
    "FinalWindow",
    "HeldTo",
    "Step",
    "StepTime",
    "session_state",
]
