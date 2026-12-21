# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: the exit record's fields.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from arbor.interface import EXIT_SCHEMA

from arbor.component_parts.names import EXIT_RECORD, _ABORTED, _SESSION_FILE
from arbor.component_parts.config import _raw_log, _read_json, iso
from arbor.component_parts.deadline import deadline_of, handoff_of
from arbor.component_parts.aborted import aborted_cause, another_node_may_serve, clearable
from arbor.component_parts.keeps import keep_count


# ── the exit record and the heartbeat ──────────────────────────────────────────

def _say(msg: str) -> None:
    print(f"[arbor] {msg}", flush=True)


def _book_decisions(session) -> None:
    """The catch-all for the session's decisions (arbor/records/decisions.py): a verdict row saved by a path that no pass
    follows (a master's integration, a command's last row) has its lines written at the command's end. It never
    raises."""
    from arbor.records import decisions
    decisions.book_saved(session)


@dataclass(frozen=True)
class Ended:
    """What ``exit_record`` is told beyond the reason, and how the record is written.

    ``iteration``: the run's, else the session's. ``deadline``: the host's, else the session's own under a host.
    ``detail``: a line of words for the record. ``now``: the record's time, for a test. ``say``: what says the
    record's line (a host's run's ``log``, a standalone run's ``_say``). ``hosted``: a run under a host, which
    writes ``component_exit.json`` too. ``book``: false in a signal's handler, which books nothing."""
    iteration: int | None = None
    deadline: float | None = None
    detail: str = ""
    now: float | None = None
    say: object = None
    hosted: bool = True
    book: bool = True


def _exit_fields(session: Path, reason: str, ended: Ended, map_now: dict | None) -> dict:
    """The fields every exit record has: the exit table's for ``reason``, the iteration, the KEEPs, the map's
    counts (``map_now``, read by the caller), the deadline and the time; then its detail and the host's hand-off
    time, where there is one."""
    from arbor import interface
    end = interface.end_of(reason)
    raw = _read_json(session / _SESSION_FILE) or {}
    lessons = raw.get("lessons") if isinstance(raw.get("lessons"), list) else []
    hosted, deadline = ended.hosted, ended.deadline
    rec = {"schema": EXIT_SCHEMA,
           "reason": reason,
           "code": end["code"] if hosted else end["standalone_code"],
           "outcome": end["outcome"],
           "resumable": end["resumable"],
           "iteration": ended.iteration if ended.iteration is not None else raw.get("iteration", 0),
           "keeps": keep_count(lessons),
           "map": map_now,
           # A standalone run has no host deadline, whatever a host's run left in the session before it took the
           # session over (component.json): its time is its budget.
           "deadline": iso(deadline if deadline is not None else (deadline_of(session) if hosted else None)),
           "ts": iso(time.time() if ended.now is None else ended.now)}
    if ended.detail:
        rec["detail"] = ended.detail
    # The host's hand-off time for this start, in the deadline's form: which of the two times a host compares.
    handoff = handoff_of(session) if hosted else None
    if handoff is not None:
        rec["handoff"] = iso(handoff)
    return rec


def _aborted_fields(session: Path, reason: str) -> dict:
    """What a run that ABORTED.md ended adds to its exit record: its cause and whose it is, that another node may
    serve, and whether the session can be cleared."""
    out = {}
    ended_by = aborted_cause(session) if reason in (_ABORTED, "unreachable") else None
    if ended_by:
        out["cause"], out["by"] = ended_by
    if reason == _ABORTED and another_node_may_serve(session):
        out["another_node"] = True
    if reason == _ABORTED:
        out["clearable"] = clearable(session)[0]
    return out


def _waiting_fields(session: Path) -> dict:
    """What the session still holds for whoever takes it on: a dealt round not taken in, and the changes that wait
    for a measurement. Neither read may fail an exit record."""
    out = {}
    try:        # a dealt round the master has not finished taking in, for the launcher of the next start
        from arbor.launcher import intake
        round_waits = intake.pending(session)
        if round_waits:
            out["intake"] = round_waits
    except Exception as exc:  # noqa: BLE001 - an exit record must not fail on it
        # No logger here or below: SIGTERM's handler writes this record too, so these run inside a signal's handler.
        _raw_log("a round's intake could not be read for an exit record", exc_info=exc)
    try:        # the changes that still wait for a measurement, for whoever takes the session on
        from arbor.directions import revisit
        waiting = revisit.left(session)
        if waiting:
            out["revisit"] = waiting
    except Exception as exc:  # noqa: BLE001 - an exit record must not fail on the queue
        _raw_log("the changes that wait for a measurement could not be read for an exit record", exc_info=exc)
    return out


_UNLOGGED = ("schema", "code", "outcome", "resumable", "arbor")


def read_exit(session_dir) -> dict | None:
    """The exit record of the session's last run (``exit.json``); None when it wrote none (a crash, a refusal, a
    second driver's 73) or the record cannot be read."""
    return _read_json(Path(session_dir) / EXIT_RECORD)
