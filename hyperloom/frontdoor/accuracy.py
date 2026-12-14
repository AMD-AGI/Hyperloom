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
  tolerance, the verdict, and each round's folder.
- **Skipped** when there is nothing to compare, with the sweep's reasons: the campaign kept no change
  (``no_optimization``), or the tree it kept is not here (``kept_tree_not_here``). A campaign that kept no
  change still has the launch it began with scored, as 1.x scores every session's baseline: the report holds
  that score and no verdict. In another container than the campaign's the tree is laid in first, as for a
  sweep.
- **A check that was cut is carried on:** a round that scored is not run again, as long as its arm is what it was
  and the limit is the same.
- **One reader of a session at a time:** the check holds the sweep's lock, so a sweep and a check do not serve at
  once.
- **A stop.** SIGINT or SIGTERM cancels the check between its two rounds. With a hand-off time in the environment
  (``jobs.py``), a round that would not end before it is not started, and the check ends as handed over: the same
  call in the next job runs what is missing.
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
        "definition_digest": None, "run_dir": None, "of": dict(of),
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
    """
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    read = read or readings.accuracy_reading
    reports = session_dir / sweeps.REPORTS
    try:
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
            raise Refused(f"an accuracy check's limit is a whole number of 1 or more, or none, not {limit!r}")
        held = readings.records(session_dir)
        until = sweeps.hand_off(environ, time.time())
    except Refused as refused:
        return Accuracy(exit_code=REFUSED, refused=tuple(refused.lines))
    reports.mkdir(parents=True, exist_ok=True)
    with open(reports / sweeps.LOCK, "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            line = f"a sweep or another check holds {session_dir} (the lock is {reports / sweeps.LOCK})"
            return Accuracy(exit_code=HELD, refused=(line,))
        try:
            return _checked(session_dir, held, limit, until, environ, read)
        except Refused as refused:
            return Accuracy(exit_code=REFUSED, refused=tuple(refused.lines))


def _checked(
    session_dir: Path,
    held: Mapping[str, Any],
    limit: int | None,
    until: float | None,
    environ: Mapping[str, str],
    read: Callable[..., readings.Reading],
) -> Accuracy:
    reports = session_dir / sweeps.REPORTS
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
                document[arm] = was
    pending = [arm for arm in ((BASELINE,) if alone else ARMS) if document[arm]["status"] != OK]
    longest, cancel, handed_over = 0.0, [], False

    def stop(number, _frame):
        cancel.append(signal.Signals(number).name)

    before = {}
    try:
        before = {number: signal.signal(number, stop) for number in (signal.SIGINT, signal.SIGTERM)}
    except ValueError:  # not the main thread: the caller owns the signals
        pass
    try:
        _say(f"{len(pending)} round(s) to run; the tolerance is {TOLERANCE}")
        _write(reports, document)
        for arm in pending:
            if cancel:
                break
            if until is not None and time.time() + longest > until:
                handed_over = True
                break
            started = time.time()
            got = read(session_dir, launch=LAUNCH[arm], limit=limit, environ=environ)
            longest = max(longest, time.time() - started)
            document[arm] = _side(arm, arms[arm], got)
            _write(reports, document)
            _say(f"{arm}: {document[arm]['status']}" + (f", {document[arm]['accuracy']}" if got.measured else ""))
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
    if cancel or handed_over:
        document.update(status=CANCELLED, reason=cancel[0] if cancel else "the job's hand-off time")
    elif alone and document[BASELINE]["status"] == OK:
        document.update(
            status=SKIPPED, skip_reason=why_not, metric=document[BASELINE]["metric"],
            reason="the campaign kept no change: the launch it began with is scored, and there is nothing to compare it with",
        )  # fmt: skip
    elif alone:
        document.update(status=NOT_SCORED, reason=f"the {BASELINE} round: {document[BASELINE]['status']}")
    else:
        _settle(document)
    _write(reports, document)
    said = f"{document['status']}"
    if document["passed"] is not None:
        said += f": {document[BASELINE]['accuracy']} to {document[OPTIMIZED]['accuracy']}, a drop of {document['drop']}"
    _say(said + (f" ({document['reason']})" if document["reason"] else "") + f"; {reports / REPORT}")
    code = HANDED_OVER if handed_over and not cancel else DONE if document["status"] in SETTLED else NOT_SETTLED
    return Accuracy(exit_code=code, status=document["status"], report=reports / REPORT, document=document)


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
