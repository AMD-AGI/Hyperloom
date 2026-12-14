# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The accuracy check of a session: what the campaign kept, scored against what it began with.

A campaign is graded on speed, and its own checks do not always score the model's text: an AgentX campaign's launch
simulates the acceptance of a draft, and the engine checks each of its changes with a smoke. This check scores the
session after its campaign. It changes nothing and makes two accuracy readings (``reading.accuracy_reading``): the
launch the campaign began with on the tree it began on, then the launch it kept on the tree it kept. Each is a
round of the bench with no load and the eval alone (GSM8K), on a server of its own, with every acceptance simulation
taken out of the launch.

- **The verdict** is Hyperloom 1.x's rule: the kept launch passes when its score is at most ``TOLERANCE`` below
  the baseline's. Two scores compare only when the suite defined both evals alike; else there is no verdict.
- **What it leaves:** ``<session>/reports/accuracy.json``, written again after each round: the two scores, the
  tolerance, the verdict, and each round's folder and how long it took.
- **Skipped** when there is nothing to compare, with the sweep's reasons: the campaign kept no change
  (``no_optimization``), or the tree it kept is not here (``kept_tree_not_here``). A campaign that kept no
  change still has the launch it began with scored, as 1.x scores every session's baseline: the report holds
  that score and no verdict. In another container than the campaign's the tree is laid in first, as for a
  sweep.
- **A check that was cut is carried on:** a round that scored is not run again, as long as its arm is what it was
  and the limit is the same.
- **One reader of a session at a time:** the check holds the sweep's lock, so a sweep and a check do not serve at
  once.
- **A stop.** SIGINT or SIGTERM cancels the check between its two rounds. A signal sent to the whole process
  group stops the round in flight too: its arm stays pending, for the same run carried on, or a later check,
  to score. With a hand-off time in the environment
  (``jobs.py``), a round that would not end before it is not started, and the check ends as handed over: the same
  call in the next job runs what is missing. A round is taken to last as long as the one before it.
- **A check is steps,** and what one leaves for the next is in the report: ``begin`` (which arms can be read
  here, a skip, the report begun with the rounds an earlier check left), ``arm_round`` (one arm's round) and
  ``end`` (the verdict). ``steps`` lists them in their order. ``accuracy`` runs them in one process; each is
  also a call of its own, for a caller that runs every step as a job (``hyperloom/workflow``).
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused
from hyperloom.frontdoor import reading as readings
from hyperloom.frontdoor import sweep as sweeps

REPORT = "accuracy.json"
SCHEMA = "hyperloom.accuracy/1"
TASK = "gsm8k"
#: How far below the baseline's score the kept launch's may be: Hyperloom 1.x's allowed deviation.
TOLERANCE = 0.05
IN_PROGRESS, PASSED, DROPPED, NOT_SCORED, SKIPPED, CANCELLED = (
    "in_progress", "passed", "dropped", "not_scored", "skipped", "cancelled",
)  # fmt: skip
#: The statuses a check may end on that say all it can: both scores and a verdict, or why there is nothing to score.
SETTLED = (PASSED, DROPPED, SKIPPED)
PENDING, OK = "pending", "ok"
BASELINE, OPTIMIZED, ARMS = sweeps.BASELINE, sweeps.OPTIMIZED, sweeps.ARMS
LAUNCH = {BASELINE: readings.START, OPTIMIZED: readings.KEPT}
DONE, NOT_SETTLED, REFUSED, HELD, HANDED_OVER = (
    sweeps.DONE, sweeps.NOT_SETTLED, sweeps.REFUSED, sweeps.HELD, sweeps.HANDED_OVER,
)  # fmt: skip


@dataclass(frozen=True)
class Accuracy:
    """How a check ended. ``status`` is the report's; ``document`` is the report as written."""

    exit_code: int
    status: str = ""
    #: The report's file; ``None`` when the check was refused before it wrote one.
    report: Path | None = None
    document: dict[str, Any] = field(default_factory=dict)
    refused: tuple[str, ...] = ()
    #: The check was cut before a round it was to run, and that round is not scored: a stop that came before the
    #: round or stopped it, or the job's hand-off time. A caller that runs each step as a job runs that step
    #: again when the run is carried on.
    unread: bool = False

    @property
    def passed(self) -> bool | None:
        """The verdict; ``None`` when there is none."""
        return self.document.get("passed")


def verdict(baseline: float | None, optimized: float | None, tolerance: float = TOLERANCE) -> bool | None:
    """Whether a score of ``optimized`` passes against ``baseline``, by Hyperloom 1.x's rule: its drop is at most
    ``tolerance``. A baseline that scored nothing gates nothing. ``None`` when either score is missing."""
    if baseline is None or optimized is None:
        return None
    # To nine places: 0.88 less 0.83 is a hair over 0.05 in binary, and a drop of the tolerance itself passes.
    return baseline <= 0 or round(baseline - optimized, 9) <= tolerance


def _say(line: str) -> None:
    print(f"[hyperloom] accuracy: {line}", flush=True)


def _json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def _write(reports: Path, document: Mapping[str, Any]) -> None:
    """The report, whole or not at all."""
    reports.mkdir(parents=True, exist_ok=True)
    scratch = reports / f"{REPORT}.{os.getpid()}.tmp"
    scratch.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    os.replace(scratch, reports / REPORT)


def _side(arm: str, of: Mapping[str, Any], got: readings.Reading | None) -> dict[str, Any]:
    """One arm of the report: what it is of, and what its round scored; ``pending`` before its round."""
    side: dict[str, Any] = {
        "launch": LAUNCH[arm], "tree": None, "status": PENDING, "accuracy": None, "metric": None,
        "definition_digest": None, "run_dir": None, "of": dict(of), "seconds": None,
    }  # fmt: skip
    if got is None:
        return side
    figures = got.figures
    side.update(
        tree=got.of.get("tree"),
        status=OK
        if got.measured
        else (
            "refused: " + "; ".join(got.refused) if got.refused else readings.brief(figures.get("status")) or "failed"
        ),
        accuracy=got.accuracy,
        metric=figures.get("metric") if got.measured else None,
        definition_digest=figures.get("definition_digest") if got.measured else None,
        run_dir=str(got.run_dir) if got.run_dir is not None else None,
    )
    return side


def _settle(document: dict[str, Any]) -> None:
    """The verdict of a check whose rounds have run, into ``document``: its status, and why when it has no verdict."""
    base, kept = document[BASELINE], document[OPTIMIZED]
    not_ok = [f"the {arm} round: {document[arm]['status']}" for arm in ARMS if document[arm]["status"] != OK]
    if not_ok:
        document.update(status=NOT_SCORED, reason="; ".join(not_ok))
    elif base["definition_digest"] != kept["definition_digest"] or base["metric"] != kept["metric"]:
        document.update(
            status=NOT_SCORED, reason="the two rounds' evals were not defined alike, so their scores do not compare"
        )
    else:
        passed = verdict(base["accuracy"], kept["accuracy"], document["tolerance"])
        document.update(
            status=PASSED if passed else DROPPED, passed=passed, metric=kept["metric"],
            drop=round(base["accuracy"] - kept["accuracy"], 6),
        )  # fmt: skip


def _limit(limit: object) -> None:
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise Refused(f"an accuracy check's limit is a whole number of 1 or more, or none, not {limit!r}")


def steps(session_dir: Path | str, limit: int | None = None) -> list[tuple]:
    """The steps of a check of this session, in the order they run: ``("begin",)``, a ``("round", arm)`` for each
    arm, ``("end",)``. Raises ``Refused`` for what is no session, and for a limit that is none."""
    _limit(limit)
    readings.records(Path(session_dir))
    return [("begin",), *(("round", arm) for arm in ARMS), ("end",)]


def _locked(session_dir: Path, run: Callable[[], Accuracy]) -> Accuracy:
    """``run`` while this process holds the session's lock, which is the sweep's. Never raises for what ``run``
    refuses."""
    reports = session_dir / sweeps.REPORTS
    reports.mkdir(parents=True, exist_ok=True)
    with open(reports / sweeps.LOCK, "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            line = f"a sweep or another check holds {session_dir} (the lock is {reports / sweeps.LOCK})"
            return Accuracy(exit_code=HELD, refused=(line,))
        try:
            return run()
        except Refused as refused:
            return Accuracy(exit_code=REFUSED, refused=tuple(refused.lines))


def _records(
    session_dir: Path, environ: Mapping[str, str], limit: object = None
) -> tuple[dict[str, Any], float | None] | Accuracy:
    """The session's records and this job's hand-off time; the refusal, for what cannot be checked at all."""
    try:
        _limit(limit)
        return readings.records(session_dir), sweeps.hand_off(environ, time.time())
    except Refused as refused:
        return Accuracy(exit_code=REFUSED, refused=tuple(refused.lines))


def accuracy(
    session_dir: Path | str,
    *,
    limit: int | None = None,
    environ: Mapping[str, str] | None = None,
    read: Callable[..., readings.Reading] | None = None,
) -> Accuracy:
    """Score the launch the session's campaign began with and the one it kept, and leave the verdict. Never raises
    for a check that was refused.

    ``limit`` is the number of the task's questions each round scores; ``None`` scores them all. ``read`` stands
    for ``reading.accuracy_reading`` when given: it is called with ``launch``, ``limit`` and ``environ``.

    Every step of the check runs in this process, in the order ``steps`` gives them.
    """
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    found = _records(session_dir, environ, limit)
    if isinstance(found, Accuracy):
        return found
    held, until = found
    read = read or readings.accuracy_reading
    return _locked(session_dir, lambda: _checked(session_dir, held, limit, until, environ, read))


def begin(session_dir: Path | str, *, limit: int | None = None, environ: Mapping[str, str] | None = None) -> Accuracy:
    """A check's first step: which arms can be read here, and the report begun with the rounds an earlier check
    of the same arms left. ``status`` is ``in_progress``, or ``skipped`` for a check that has nothing to score, and
    then its other steps do nothing. Never raises for a refused check."""
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    found = _records(session_dir, environ, limit)
    if isinstance(found, Accuracy):
        return found
    return _locked(session_dir, lambda: _begun(session_dir, found[0], limit, environ))


def arm_round(
    session_dir: Path | str,
    arm: str,
    *,
    environ: Mapping[str, str] | None = None,
    cancelled: Callable[[], str] | None = None,
) -> Accuracy:
    """One round of a check that ``begin`` began: the arm's launch scored, and its side of the report.

    ``exit_code`` is 0 when the check goes on: the round ran (scored or not), the report held its score already,
    or there is nothing to score. It is 75 for a round that would not end before the job's hand-off time, and 1
    when ``cancelled`` named a reason (a signal's name) before the round or while it ran: the check is then cut.
    """
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    found = _records(session_dir, environ)
    if isinstance(found, Accuracy):
        return found
    return _locked(
        session_dir,
        lambda: _scored_arm(
            session_dir, arm, environ=environ, read=readings.accuracy_reading, until=found[1],
            cancelled=cancelled or (lambda: ""),
        ),
    )  # fmt: skip


def end(session_dir: Path | str, *, environ: Mapping[str, str] | None = None) -> Accuracy:
    """A check's last step: the verdict from the scores the report holds. What ``accuracy`` returns."""
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    found = _records(session_dir, environ)
    if isinstance(found, Accuracy):
        return found
    return _locked(session_dir, lambda: _ended(session_dir))


def step(
    session_dir: Path | str,
    which: Sequence[Any],
    *,
    limit: int | None = None,
    environ: Mapping[str, str] | None = None,
    cancelled: Callable[[], str] | None = None,
) -> Accuracy:
    """One step of a check, as ``steps`` names it: ``("begin",)`` with the check's ``limit``, ``("round", arm)``
    with ``cancelled``, or ``("end",)``. For a caller that runs each step as a job."""
    which = list(which)
    if which == ["begin"]:
        return begin(session_dir, limit=limit, environ=environ)
    if len(which) == 2 and which[0] == "round":
        return arm_round(session_dir, str(which[1]), environ=environ, cancelled=cancelled)
    if which == ["end"]:
        return end(session_dir, environ=environ)
    return Accuracy(exit_code=REFUSED, refused=(f"{which!r} is no step of an accuracy check",))


def _begun(session_dir: Path, held: Mapping[str, Any], limit: int | None, environ: Mapping[str, str]) -> Accuracy:
    reports = session_dir / sweeps.REPORTS
    # What a sweep that was killed left held: the arms are read off the served tree as it stands.
    sweeps.release_held(session_dir, environ)
    arms, why_not, detail = sweeps.arms_here(session_dir, held, environ, _say)
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "session_id": held["manifest"].get("session_id") or session_dir.name,
        "status": IN_PROGRESS,
        "passed": None,
        "task": TASK,
        "metric": None,
        "limit": limit,
        "tolerance": TOLERANCE,
        "drop": None,
        "reason": "",
        "skip_reason": None,
        **{arm: _side(arm, arms[arm], None) for arm in ARMS},
    }
    # A campaign that kept nothing has nothing to compare, and the launch it began with is scored all the same.
    alone = why_not == "no_optimization"
    if why_not and not alone:
        document.update(status=SKIPPED, skip_reason=why_not, reason="; ".join(detail))
        _write(reports, document)
        _say(f"skipped ({why_not})" + (f": {document['reason']}" if detail else ""))
        return Accuracy(exit_code=DONE, status=SKIPPED, report=reports / REPORT, document=document)
    if alone:
        document[OPTIMIZED]["status"] = SKIPPED

    earlier = _json(reports / REPORT)
    if earlier.get("schema") == SCHEMA and earlier.get("limit") == limit:
        for arm in ARMS:  # a round that scored, of an arm that is what it was, is not run again
            was = earlier.get(arm) if isinstance(earlier.get(arm), dict) else {}
            if was.get("status") == OK and was.get("of") == arms[arm] and not (alone and arm == OPTIMIZED):
                document[arm] = {**_side(arm, arms[arm], None), **was}
    pending = [arm for arm in ARMS if document[arm]["status"] == PENDING]
    _say(f"{len(pending)} round(s) to run; the tolerance is {TOLERANCE}")
    _write(reports, document)
    return Accuracy(exit_code=DONE, status=IN_PROGRESS, report=reports / REPORT, document=document)


def _begun_report(session_dir: Path) -> dict[str, Any]:
    """The report of a check that was begun and is not settled; refuses where there is none."""
    document = _json(session_dir / sweeps.REPORTS / REPORT)
    alone = isinstance(document.get(OPTIMIZED), dict) and document[OPTIMIZED].get("status") == SKIPPED
    # A check that was skipped at its first step is settled there. One of a campaign that kept nothing is
    # skipped at its end: until then it is in progress, with nothing to score on its second arm.
    begun = document.get("status") in (IN_PROGRESS, CANCELLED) or (document.get("status") == SKIPPED and not alone)
    if document.get("schema") != SCHEMA or not begun:
        raise Refused(
            f"the accuracy check of {session_dir} is not begun: its first step leaves the report the others go on from"
        )
    return document


def _closed(session_dir: Path, document: dict[str, Any], code: int | None = None, unread: bool = False) -> Accuracy:
    """The report as a check leaves it when it stops: written and said."""
    reports = session_dir / sweeps.REPORTS
    _write(reports, document)
    said = f"{document['status']}"
    if document["passed"] is not None:
        said += f": {document[BASELINE]['accuracy']} to {document[OPTIMIZED]['accuracy']}, a drop of {document['drop']}"
    _say(said + (f" ({document['reason']})" if document["reason"] else "") + f"; {reports / REPORT}")
    if code is None:
        code = DONE if document["status"] in SETTLED else NOT_SETTLED
    return Accuracy(
        exit_code=code, status=document["status"], report=reports / REPORT, document=document, unread=unread
    )


def _scored_arm(
    session_dir: Path,
    arm: str,
    *,
    environ: Mapping[str, str],
    read: Callable[..., readings.Reading],
    until: float | None,
    cancelled: Callable[[], str],
) -> Accuracy:
    reports = session_dir / sweeps.REPORTS
    if arm not in ARMS:
        raise Refused(f"an accuracy check's arms are {' and '.join(ARMS)}, not {arm!r}")
    document = _begun_report(session_dir)
    here = Accuracy(exit_code=DONE, status=document["status"], report=reports / REPORT, document=document)
    if document["status"] == SKIPPED or document[arm]["status"] in (OK, SKIPPED):
        return here  # nothing to score, or scored already: by an earlier check, or before a cut
    why = cancelled()
    if why:
        document.update(status=CANCELLED, reason=why)
        return _closed(session_dir, document, NOT_SETTLED, unread=True)
    # A round is taken to last as long as the one before it.
    each = max((float(document[a].get("seconds") or 0.0) for a in ARMS), default=0.0)
    if until is not None and time.time() + each > until:
        document.update(status=CANCELLED, reason="the job's hand-off time")
        return _closed(session_dir, document, HANDED_OVER, unread=True)
    started = time.time()
    got = read(session_dir, launch=LAUNCH[arm], limit=document["limit"], environ=environ)
    why = cancelled()
    if why and not got.measured:
        # The signal went to the round too, and stopped it: the arm is not scored, and stays pending.
        _say(f"{arm}: its round was stopped ({why}); the arm is not scored")
        document.update(status=CANCELLED, reason=why)
        return _closed(session_dir, document, NOT_SETTLED, unread=True)
    document[arm] = {**_side(arm, document[arm]["of"], got), "seconds": round(time.time() - started, 1)}
    document.update(status=IN_PROGRESS, reason="")
    _write(reports, document)
    _say(f"{arm}: {document[arm]['status']}" + (f", {document[arm]['accuracy']}" if got.measured else ""))
    if why:  # the round scored before the stop was seen: its score stays, and the check is cut after it
        document.update(status=CANCELLED, reason=why)
        return _closed(session_dir, document, NOT_SETTLED)
    return Accuracy(exit_code=DONE, status=IN_PROGRESS, report=reports / REPORT, document=document)


def _ended(session_dir: Path) -> Accuracy:
    document = _begun_report(session_dir)
    if document["status"] == SKIPPED:
        return Accuracy(exit_code=DONE, status=SKIPPED, report=session_dir / sweeps.REPORTS / REPORT, document=document)
    alone = document[OPTIMIZED]["status"] == SKIPPED
    document["reason"] = ""
    if alone and document[BASELINE]["status"] == OK:
        document.update(
            status=SKIPPED, skip_reason="no_optimization", metric=document[BASELINE]["metric"],
            reason="the campaign kept no change: the launch it began with is scored, and there is nothing to compare it with",
        )  # fmt: skip
    elif alone:
        document.update(status=NOT_SCORED, reason=f"the {BASELINE} round: {document[BASELINE]['status']}")
    else:
        _settle(document)
    return _closed(session_dir, document)


def _checked(
    session_dir: Path,
    held: Mapping[str, Any],
    limit: int | None,
    until: float | None,
    environ: Mapping[str, str],
    read: Callable[..., readings.Reading],
) -> Accuracy:
    """Every step of a check in this process, in their order."""
    got = _begun(session_dir, held, limit, environ)
    if got.status == SKIPPED:
        return got
    cancel: list[str] = []

    def on_signal(number, _frame):
        cancel.append(signal.Signals(number).name)

    before = {}
    try:
        before = {number: signal.signal(number, on_signal) for number in (signal.SIGINT, signal.SIGTERM)}
    except ValueError:  # not the main thread: the caller owns the signals
        pass
    try:
        for arm in ARMS:
            got = _scored_arm(
                session_dir, arm, environ=environ, read=read, until=until,
                cancelled=lambda: cancel[0] if cancel else "",
            )  # fmt: skip
            if got.exit_code != DONE:  # cut: cancelled, or handed over
                return got
        return _ended(session_dir)
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="hyperloom-accuracy", description="Score what a session's campaign kept against what it began with."
    )
    parser.add_argument("session_dir", type=Path, help="The session of a campaign that has ended")
    parser.add_argument("--limit", type=int, default=None, help="How many of the task's questions each round scores")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    got = accuracy(args.session_dir, limit=args.limit)
    for line in got.refused:
        print(line, file=sys.stderr)
    return got.exit_code


if __name__ == "__main__":
    sys.exit(main())
