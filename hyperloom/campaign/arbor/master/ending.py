# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Master: how a master ends: the end's event, a hand-off, a hand-over, finish.

A part of ``arbor.master``, which gives every name here back; import from there.
"""

from __future__ import annotations

from arbor import component, lifecycle, rawline, roles
from arbor.state import CampaignState

from arbor.master.clock import _now, _record_spent
from arbor.master.session import Session


#: The exit record's fields the ``end`` event carries.
END_FIELDS = tuple(lifecycle.EVENT_FIELDS["end"])


def end_event(s: Session, rec: dict, budget_s: float | None = None) -> None:
    """``end``, after the exit record ``rec`` (arbor.host 2.3): one for every start that fired ``session_start``, with
    the record's reason, detail, code, outcome and resumable. Its outcome says whether the campaign ended (finished,
    broken, needs_person) or this command handed over, paused or can be resumed; a trigger skill on ``end`` runs at
    the campaign's end only (arbor/triggers.py). ``budget_s``: the seconds a blocking skill may take (the time left by
    default; 0 after a SIGTERM)."""
    try:
        iteration = CampaignState.load(s.state_path).iteration
    except (OSError, ValueError):
        iteration = None
    try:
        s.fire(
            "end",
            iteration,
            budget_s=budget_s,
            **{k: rec.get(k, "") if k == "detail" else rec.get(k) for k in END_FIELDS},
        )
    except Exception as exc:  # noqa: BLE001 - the record is written: an event is a notice, never a crash
        # The run's last step, which a stop signal reaches too: one unbuffered line on standard error and no logger
        # or print (arbor/rawline.py). The line is the one it was, with where the error came from.
        rawline.write(
            f"WARNING: the end event was not fired ({exc}); {component.EXIT_RECORD} says how the run ended",
            exc_info=exc,
            err=True,
        )


def _guard(s: Session):
    """The run's guard (``component.guard_of``): a host's ``Run``, a ``Standalone``, or None (a test's bare session)."""
    return getattr(s, "comp", None) or component.guard_of(getattr(s, "held", None) or {})


def _ended(s: Session, reason: str, detail: str = "", budget_s: float | None = None) -> int:
    """A command's end: the exit record in both modes, then ``end``, through the run's guard: under a host our server
    stopped first, and in both modes the heartbeat and the SIGTERM handler kept until ``end`` has fired, so a SIGTERM
    then leaves the record standing. The record's code."""
    # A standalone run's spent time, at its end too: written only at each pass's start, the last pass was
    # missing from it, and a resume (or a launcher that takes the session over) was given that time again.
    if not getattr(s, "comp", None) and getattr(s, "start_time", None):
        _record_spent(s.session_dir, _now(s) - s.start_time)
    guard = _guard(s)
    if guard is not None:
        return guard.finish(reason, detail, then=lambda rec: end_event(s, rec, budget_s))
    rec = component.exit_record(s.session_dir, reason, component.Ended(detail=detail, hosted=False))
    end_event(s, rec, budget_s)
    return rec["code"]


def _early_end(guard, session_dir, reason: str, detail: str) -> int:
    """A run that ends before its session starts (the review gate, a skill conflict): the exit record in both modes,
    and no ``end``, since ``session_start`` has not fired; the record's code."""
    if guard is not None:
        return guard.finish(reason, detail)
    return component.exit_record(session_dir, reason, component.Ended(detail=detail, hosted=False))["code"]


def handed_off(s: Session, rc: int) -> int:
    """A rolling chunk hands the session to its successor job (``Step("return")``): the exit record, ``handed_off``,
    then ``end`` with no time for a blocking skill, since the successor waits a minute for the session lock; ``rc``,
    the hand-off's exit code. Rolling is standalone only."""
    _ended(s, "handed_off", "the rolling chunk hands the session to its successor job", budget_s=0)
    return rc


def hand_over(s: Session, outcome: str, path, reason: str | None = None, detail: str = "") -> int:
    """A side's command ends (``arbor master``, ``arbor worker``): ``role_exit.json`` says how and names the record it
    wrote; so does the exit record, in both modes (``ordered`` or ``reported``, or the run's own reason when the run
    ended), and then ``end``, whose outcome says the command handed over unless the run ended. A paused worker exits
    76, as ``arbor run`` does, so a caller that runs the commands in turn stops (``--split processes``)."""
    side = lifecycle.MASTER if outcome == roles.ORDERED else lifecycle.WORKER
    detail = detail or (
        f"{roles.ORDER_FILE} for a worker" if outcome == roles.ORDERED else f"{roles.REPORT_FILE} for the master"
    )
    roles.write_exit(s.session_dir, roles.RoleExit(side, outcome, path, reason, detail))
    print(f"[arbor] {side.capitalize()}: {outcome}" + (f" ({reason})" if reason else "") + f": {path}")
    return _ended(s, reason or outcome, detail)


def finish(s: Session) -> int:
    """The campaign's end: the exit record, in both modes, then the ``end`` event; the exit code.

    Every exit says why (decision 1): `done` for STOP, max iterations and an interrupt; `aborted` for ABORTED.md, a
    harness that stopped measuring, with its message as the detail; `unreachable` (exit 3 under a host, so the host
    resumes the run) when that harness was a model that could not be reached; the gate's reason when time ran out;
    `mapped` when a dossier pass has set its map; `paused` (exit 76) for ``arbor pause``."""
    s.map_set()
    rc = _ended(s, s.exit_reason, s.exit_detail)
    if s.exit_reason == "paused":
        print(f"[arbor] Paused ({s.exit_detail}); exit {rc}.")
        return rc
    print("[arbor] Done.")
    return rc
