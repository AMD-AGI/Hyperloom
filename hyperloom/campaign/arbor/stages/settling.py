# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stages: one declaration refused, read and booked, and the settlement of a lane.

A part of ``arbor.stages``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from arbor import directions
from arbor.directions import CLOSED, OPEN

from arbor.stages.layout import (
    KINDS,
    Kind,
    MTIME_SLACK_S,
    _BELOW_FLOOR,
    _DONE,
    _FAIL,
    _KILLED,
    _LESSONS_ATTR,
    _Lane,
    _PASS,
    _RANK,
    _STOP,
    _WIN,
)
from arbor.stages.plan import _intent, _num, load, plan_items, save
from arbor.stages.judging import (
    _booked,
    _forge_is_the_adapter,
    _measured_text,
    _own,
    _reference_since,
    _stop_reading,
    forge_driver_flags,
    forge_turn_measure,
    judge,
    under_bar,
    under_bar_band,
)
from arbor.stages.forged import (
    _faster_in_every_case,
    _forge_skipped,
    _forged,
    _held_in_situ,
    _no_forge_task,
    _reference_off,
    builds,
)

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.stages")


def _out_of_turn(doc: dict, spec: dict, entry: dict, row: dict) -> list[str]:
    """What refuses a declaration for its place and its intent: it comes after items that are not done, or its
    iteration declared a more lenient intent than its stage takes. A stop is refused for neither."""
    it, result, kind = entry["iteration"], entry["result"], KINDS[spec["stage"]]
    why = []
    status = {d["id"]: d.get("status") for d in doc.get("directions") or []}
    waits = [a for a in spec["after"] if status.get(a) != _DONE]
    if waits and result != _STOP:
        why.append(f"it comes after {', '.join(waits)}, not done")
    have = _intent(row)
    if result != _STOP and _RANK.get(have, 0) < _RANK[kind.intent]:  # a stop is a kill: any intent
        why.append(f"{kind.name} is declared by {kind.intent} or stricter; iteration {it} declared {have}")
    return why


def _artifacts_refused(root, entry: dict, row: dict, pinned: str | None, since: float | None) -> tuple[list[str], list]:
    """What refuses the artifacts a declaration cites: one that does not exist, one written before its iteration
    started, and, for a reference stage that reads an earlier one's trace, citing none of its own. With it, the
    artifacts of an earlier reference turn that are accepted (``since``). ``pinned`` is held to no date."""
    it, ev, why = entry["iteration"], entry.get("evidence") or {}, []
    started = row.get("started")
    older, own = [], 0
    for a in ev.get("artifacts") or []:
        p = directions.artifact_path(root, a)
        if not p.exists():
            why.append(f"artifact {a} does not exist")
        elif (
            a != pinned
            and isinstance(started, (int, float))
            and not _own(root, it, p)
            and p.stat().st_mtime < started - MTIME_SLACK_S
        ):
            if since is not None and p.stat().st_mtime >= since - MTIME_SLACK_S:
                older.append(a)
            else:
                why.append(f"artifact {a} was written before iteration {it} started")
        elif a != pinned:
            own += 1
    if older and not own:
        why.append(
            f"every artifact it cites was written before iteration {it} started: a reference stage that "
            f"reads an earlier one's trace cites its own reading of it too"
        )
    return why, older


def _ledger_missing(root, ev: dict) -> list[str]:
    """The ledger ids a declaration cites that the session's ledger does not have, as one refusal; none when it
    has them all, or none is cited."""
    if not ev.get("ledger"):
        return []
    from arbor.knowledge import ledger

    known = {f.id for f in ledger.load(ledger.ledger_path(root))}
    missing = [x for x in ev["ledger"] if x not in known]
    return ["not in the session's ledger: " + ", ".join(missing)] if missing else []


def _lookups_owed(lane: _Lane, spec: dict, entry: dict) -> list[str]:
    """What a lane that owes lookups refuses in a declaration that cites none (arbor/knowledge/owed.py)."""
    root, doc, st = lane.root, lane.doc, lane.st
    from arbor.knowledge import owed

    due = owed.trigger(st, entry["item"], builds(st, spec["stage"]), doc.get("round_started") or 0)
    return owed.missing(root, entry, *due) if due else []


def _refusal(lane: _Lane, spec: dict, entry: dict, row: dict | None, forged: dict) -> tuple[list[str], list]:
    """Why a declaration cannot be judged at all (it is not an attempt), and the artifacts it cites that are an
    earlier reference turn's; ([], []) when it can and cites none. A lane that owes lookups refuses a declaration
    that does not cite one, unless the item is forged: its design is the forge's. ``forged``: what the forge
    left of the item, whose pinned report among the evidence may be older than the iteration that cites it (its
    sha256 says it is the one the forge left). For a reference stage an older artifact is still a reading of the
    same tree from ``_reference_since`` on, and the declaration must still cite one artifact of its own iteration."""
    since = _reference_since(lane.doc, lane.st, spec, getattr(lane.state, _LESSONS_ATTR, None))
    it, result = entry["iteration"], entry["result"]
    if row is None:
        return [f"iteration {it} has no verdict in session.json"], []
    kind = KINDS[spec["stage"]]
    why = _out_of_turn(lane.doc, spec, entry, row)
    ev = entry.get("evidence") or {}
    if result in (_PASS, _STOP) and not kind.booked and not (ev.get("artifacts") or ev.get("ledger")):
        why.append("a pass or a stop cites its evidence (artifacts, ledger ids)")
    stale, older = _artifacts_refused(lane.root, entry, row, (forged.get("forge") or {}).get("report"), since)
    why += stale
    why += _ledger_missing(lane.root, ev)
    if not forged:
        why += _lookups_owed(lane, spec, entry)
    return why, older


def _reading(spec: dict, kind: Kind, entry: dict, row: dict | None, served: bool = True) -> tuple[str, list[str]]:
    """The harness's result for a declaration it can judge: pass, fail, stop or refused, and why."""
    declared, measured, iid = entry["result"], entry.get("measured") or {}, entry["item"]
    fires, reading = _stop_reading(spec.get("stop"), measured)
    if fires:
        return _STOP, [f"the stop rule fires: {reading}"] + ([f"declared {declared}"] if declared != _STOP else [])
    if declared == _STOP:
        if (spec.get("stop") or {}).get("measure"):
            return "refused", [f"the stop rule does not fire: {reading}" if fires is False else reading]
        return _STOP, []
    if kind.booked:
        if _booked(row, iid):
            return _PASS, []
        return _FAIL, [
            f"no booked KEEP citing {iid}: iteration {entry['iteration']} was "
            f"{_intent(row)} {(row or {}).get('decision')}"
        ]
    result, why = judge(spec, kind, measured, row, served)
    if declared == _FAIL:
        return _FAIL, why or ["declared fail"]
    if result == _FAIL:
        why.append("declared pass; the harness records a fail")
    return result, why


def _close(doc: dict, st: dict, iid: str, close: directions.Close, iteration: int) -> None:
    directions.close_item(doc, iid, close, iteration)
    st["items"].setdefault(iid, {"attempts": []})["status"] = close.status


@dataclass(frozen=True)
class _Booking:
    """An attempt as it is booked: the lane's map and its stage records, the plan's items, the item's id and its
    record, the attempt, and the evidence its close cites."""

    doc: dict
    st: dict
    items: dict
    iid: str
    rec: dict
    attempt: dict
    evidence: dict


def _booked_pass(b: _Booking) -> list[dict]:
    """A pass closes the item done, with what was measured."""
    doc, st, iid, attempt, evidence = b.doc, b.st, b.iid, b.attempt, b.evidence
    spec, it = b.items[iid], attempt["iteration"]
    ev = {"iteration": it, "id": iid}
    text = f"{spec['stage']} passed at iteration {it}"
    if _measured_text(attempt["measured"]):
        text += f": {_measured_text(attempt['measured'])}"
    _close(doc, st, iid, directions.Close(_DONE, text, evidence), it)
    return [{**ev, "ok": True, "status": _DONE}]


def _booked_fail(b: _Booking) -> list[dict]:
    """A fail is counted; the last one the plan allows closes the item: below the floor when every attempt was a
    faster kernel under the bar, killed otherwise."""
    doc, st, items, iid, rec, attempt = b.doc, b.st, b.items, b.iid, b.rec, b.attempt
    spec, it, why = items[iid], attempt["iteration"], attempt["why"]
    ev = {"iteration": it, "id": iid}
    fails = [a["iteration"] for a in rec["attempts"] if a["harness"] == _FAIL]
    limit = spec.get("attempts")
    out = [
        {
            **ev,
            "ok": attempt["declared"] != _PASS,
            (
                "error" if attempt["declared"] == "pass" else "note"
            ): f"{iid}: a fail ({len(fails)}{f' of {limit}' if limit else ''}): {'; '.join(why)}",
        }
    ]
    if limit and len(fails) >= limit:
        under = under_bar(rec["attempts"]) if KINDS[spec["stage"]].booked else None
        if under:
            # Every attempt was served, correct, and read above the kept tree's: the kernel is faster, by less
            # than the campaign's bar. That is a measured ceiling under the gate, not a kernel that failed.
            said = ", ".join(f"{u:+.2f} %" for u in under)
            _close(
                doc,
                st,
                iid,
                directions.Close(
                    _BELOW_FLOOR,
                    f"{spec['stage']} read above the kept tree and under the bar in each of its {limit} "
                    f"attempts (iterations {', '.join(map(str, fails))}: {said}): faster, and too little to "
                    f"keep alone",
                    {
                        "iterations": fails,
                        "under_bar": under,
                        **({} if (band := under_bar_band(rec["attempts"])) is None else {"band_pct": band}),
                    },
                ),
                it,
            )
            out.append({**ev, "ok": True, "status": _BELOW_FLOOR})
        else:
            _close(
                doc,
                st,
                iid,
                directions.Close(
                    _KILLED,
                    f"{spec['stage']} failed {len(fails)} of {limit} attempts "
                    f"(iterations {', '.join(map(str, fails))}): {'; '.join(why)}",
                    {"iterations": fails},
                ),
                it,
            )
            out.append({**ev, "ok": True, "status": _KILLED})
    return out


def _booked_stop(b: _Booking) -> list[dict]:
    """A stop closes the item as its stop rule says, or below the floor after readings under the bar; a stop of
    the plan closes every later open item with it."""
    doc, st, items, iid, rec, attempt = b.doc, b.st, b.items, b.iid, b.rec, b.attempt
    spec, it, why = items[iid], attempt["iteration"], attempt["why"]
    ev = {"iteration": it, "id": iid}
    evidence = b.evidence
    status = (spec.get("stop") or {}).get("status", _KILLED)
    text = f"{spec['stage']} stopped at iteration {it}" + (f": {'; '.join(why)}" if why else "")
    under = under_bar(rec["attempts"]) if KINDS[spec["stage"]].booked else None
    if under:
        # Stopped after it was served: every attempt before the stop read above the kept tree's and under the
        # bar. A turn that sees a reading too far under the bar for another to reach it rightly spends no
        # second attempt, and its stop closed the item ``killed``: a kernel that is correct, in the tree behind
        # its switch and faster ended with the kernels that lost. It closes as it would after its last attempt.
        served = [a["iteration"] for a in rec["attempts"] if a["harness"] == _FAIL]
        said = ", ".join(f"{u:+.2f} %" for u in under)
        status = _BELOW_FLOOR
        text = (
            f"{spec['stage']} stopped at iteration {it}, after it read above the kept tree and under the "
            f"bar (iteration{'s' if len(served) > 1 else ''} {', '.join(map(str, served))}: {said}): "
            f"faster, and too little to keep alone" + (f". {'; '.join(why)}" if why else "")
        )
        # ``iterations`` are the served attempts, one a reading, as after a last attempt (the bundle's entry
        # keeps them side by side); the stop's own iteration is ``stopped``.
        evidence = {
            **evidence,
            "iterations": served,
            "under_bar": under,
            "stopped": it,
            **({} if (band := under_bar_band(rec["attempts"])) is None else {"band_pct": band}),
        }
    _close(doc, st, iid, directions.Close(status, text, evidence), it)
    out = [{**ev, "ok": True, "status": status}]
    if spec.get("stops_plan"):
        open_ = {d["id"] for d in doc.get("directions") or [] if d.get("status") == OPEN}
        for later, s in sorted(items.items(), key=lambda kv: kv[1]["index"]):
            if s["index"] > spec["index"] and later in open_:
                _close(
                    doc,
                    st,
                    later,
                    directions.Close(
                        _KILLED, f"the plan stopped at {iid} (iteration {it})", {"cascade": iid, "iteration": it}
                    ),
                    it,
                )
                st["items"][later].setdefault("attempts", [])
                out.append({"iteration": it, "id": later, "ok": True, "status": _KILLED})
    return out


def _record(doc: dict, st: dict, items: dict, iid: str, attempt: dict) -> list[dict]:
    """Book one attempt and what it decides for the item (and, for a stop of the plan, the rest)."""
    spec = items[iid]
    rec = st["items"].setdefault(iid, {"stage": spec["stage"], "status": OPEN, "attempts": []})
    rec["attempts"].append(attempt)
    it, h, why = attempt["iteration"], attempt["harness"], attempt["why"]
    evidence = {"iterations": [it], **(attempt.get("evidence") or {})}
    ev = {"iteration": it, "id": iid}
    booking = _Booking(doc, st, items, iid, rec, attempt, evidence)
    if h == _PASS:
        return _booked_pass(booking)
    if h == _FAIL:
        return _booked_fail(booking)
    if h == _STOP:
        return _booked_stop(booking)
    return [{**ev, "ok": False, "error": f"{iid}: STAGE {attempt['declared']} not judged ({h}): {'; '.join(why)}"}]


def _attempt(entry: dict, row: dict | None, harness: str, why: list[str]) -> dict:
    out = {
        "iteration": entry["iteration"],
        "declared": entry["result"],
        "harness": harness,
        "intent": _intent(row),
        "verdict": (row or {}).get("verdict") or (row or {}).get("decision"),
        "measured": entry.get("measured") or {},
        "evidence": entry.get("evidence") or {},
        "ts": time.time(),
        "why": why,
    }
    under = (row or {}).get("under_bar")
    if harness == _FAIL and isinstance(under, dict):
        # Faster, and under the bar: what a fail of a booked stage may be (``under_bar``). Taken here, whichever way
        # the attempt is booked: read off the campaign's rows, or declared by a STAGE line that names the item. Only
        # the first was covered, and a turn that wrote the line had its kernel killed.
        out["under_bar"] = under
    return out


def _unsettled(doc: dict, items: dict, entry: dict) -> list[dict] | None:
    """The refusal of a declaration for something that is no open item of the lane; None when it is one."""
    iid = entry["item"]
    cur = next((d for d in doc.get("directions") or [] if d["id"] == iid), None)
    if iid not in items or cur is None:
        return [
            {"iteration": entry["iteration"], "id": iid, "ok": False, "error": f"{iid} is not an item of this lane"}
        ]
    if cur.get("status") in CLOSED:
        return [
            {
                "iteration": entry["iteration"],
                "id": iid,
                "ok": False,
                "error": f"{iid} is already {cur['status']}: nothing reopens inside a run",
            }
        ]
    return None


def _forged_entry(lane: _Lane, spec: dict, entry: dict, row: dict | None) -> tuple[dict, dict, str | None]:
    """The declaration as it is judged, what a forge left of the item, and why the forge's report cannot be used."""
    root, campaign, state, iid = lane.root, lane.campaign, lane.state, entry["item"]
    # A forged item (arbor/forge.py) is judged by the forge's own report, pinned when the forge ended, never by the
    # numbers its turn declared. Its design is the forge's, so it owes no lookup of the lane's.
    # A turn whose forge was skipped did the stage itself (claude_loop ``_forge_step``): its declaration is judged by
    # its own numbers, as in a lane without a forge, whatever an earlier forge of the item pinned. A fork holds
    # such a pin from before its checkpoint, beside a forge directory no forge starts from (``forge_carried``).
    entry, forged, broken = (entry, {}, None) if _forge_skipped(state, row, iid, entry) else _forged(root, entry)
    own = forge_turn_measure(spec) if forged and not broken and _forge_is_the_adapter(campaign) else None
    declared = (forged.get("forge") or {}).get("declared") or {}
    if own and _num(declared.get(own)):  # a number no report holds is the turn's, as an unforged stage's is
        entry = {**entry, "measured": {**entry["measured"], own: declared[own]}}
        forged = {**forged, "forge": {**forged["forge"], "from_turn": [own]}}
    return entry, forged, broken


def _forge_words(why: list[str], judged: dict, entry: dict) -> list[str]:
    """What failed, with the words for a flag or a measure that a forge's report lacks: the task driver printed no
    line for the flag, or the measure is the turn's own to declare."""
    have, m = entry.get("measured") or {}, forge_turn_measure(judged)
    # With a kernel kept (``correct`` said), a required flag the report lacks is one the driver never printed.
    unread = {f: f"{f} is not true" for f in forge_driver_flags(judged) if f not in have and "correct" in have}
    return [
        f"{w}: the task driver printed no `check: {w.split(' is not true')[0]} True|False` line for the "
        "kernel the forge kept, or did not end with status 0; S1's driver prints one for each flag the gate "
        "requires beyond `correct`, `negative_control_fired` and `improved` (the kernels skill's forge.md)"
        if w in unread.values()
        else f"{w}: no forge's report holds it, so it is the turn's own: declare it on the STAGE line, "
        "measured on the served tree"
        if m and w == f"measured has no number for {m}"
        else w
        for w in why
    ]


@dataclass(frozen=True)
class _Read:
    """A declaration as the harness read it: its result, what failed, what the attempt notes, the spec it was
    judged by, and what a forge left of the item."""

    harness: str
    why: list
    stale: dict
    judged: dict
    forged: dict


def _reread(lane: _Lane, spec: dict, entry: dict, row: dict | None, read: _Read) -> tuple[str, list, dict]:
    """The reading once a forge's report and the reference's in-situ reading are heard: a forged design under the
    plan's bar that is faster in every case goes on, a turn's fail over a report that passes is said as that, and
    a reference stage whose driver does not time what the server runs fails. (the result, what failed, the notes)."""
    served = lane.served
    harness, why, stale, judged, forged = read.harness, read.why, read.stale, read.judged, read.forged
    kind = KINDS[spec["stage"]]
    if harness == _FAIL and forged and entry["result"] == _PASS:
        # A forged design under the plan's bar that is correct and faster in every case goes on: the bar is the
        # plan's estimate of what pays, and the A/B at S5 measures it. A turn that declared fail stays a fail.
        under = _faster_in_every_case(spec, kind, entry, row, served)
        if under:
            harness, why, stale = _PASS, [], {**stale, **under}
    if (
        harness == _FAIL
        and forged
        and entry["result"] == _FAIL
        and judge(judged, kind, entry.get("measured") or {}, row, served)[0] == _PASS
    ):
        # The turn failed a stage whose pinned report passes its gate. Its word stands: the report times the
        # reference stage's kernel, and the turn may have measured the served tree. The attempt says which it was,
        # so a reader does not look for the fault in the report.
        why = [
            "the turn declared fail; the forge's pinned report passes the gate (what the turn measured is in "
            "forge.declared)"
        ]
        stale = {**stale, "report_passed": True}
    off = _reference_off(lane, spec, entry) if harness == _PASS else None
    if off:
        harness, why = _FAIL, [*why, off]
    return harness, why, stale


def _settle_one(lane: _Lane, entry: dict, row: dict | None) -> list[dict]:
    doc, st, items, served, campaign = lane.doc, lane.st, lane.items, lane.served, lane.campaign
    unsettled = _unsettled(doc, items, entry)
    if unsettled is not None:
        return unsettled
    iid = entry["item"]
    spec, kind = items[iid], KINDS[items[iid]["stage"]]
    entry, forged, broken = _forged_entry(lane, spec, entry, row)
    why, older = ([broken], []) if broken else _refusal(lane, spec, entry, row, forged)
    if older:  # the attempt says which of its artifacts are an earlier reference turn's
        forged = {**forged, "shared": older}
    if not why:
        # With a forge for S2 and S3, a reference stage passes only with a task the forge can start from: passed
        # without one, every forge of the rewrite fails in seconds, two iterations later.
        unstartable = _no_forge_task(lane, spec, entry)
        why = [unstartable] if unstartable else why
    if why:
        return _record(doc, st, items, iid, {**_attempt(entry, row, "refused", why), **forged})
    if row.get("decision") == "INVALID" or row.get("verdict") == "NOT_MEASURED":
        return _record(
            doc,
            st,
            items,
            iid,
            _attempt(entry, row, "not_measured", [f"iteration {entry['iteration']} was not measured"]),
        )
    # With a forge, a reference stage's measure is held to the server of this session and not to the plan's
    # figure, which is from an earlier profile: stale, it let a wrong reference through in one lane and failed a
    # right one in the next.
    judged, stale = _held_in_situ(lane, spec, entry)
    harness, why = _reading(judged, kind, entry, row, served)
    if forged and _forge_is_the_adapter(campaign):
        why = _forge_words(why, judged, entry)
    harness, why, stale = _reread(lane, spec, entry, row, _Read(harness, why, stale, judged, forged))
    return _record(doc, st, items, iid, {**_attempt(entry, row, harness, why), **forged, **stale})


def _row_attempt(iid: str, row: dict | None) -> dict | None:
    """A booked stage's attempt as one of the campaign's rows says it: a measured WIN whose DONE line cites the
    item is a pass when it was booked, and a fail otherwise. None for any other row."""
    if not isinstance(row, dict) or not isinstance(row.get("iteration"), int):
        return None
    if _intent(row) != _WIN or row.get("decision") == "INVALID":
        return None
    if not directions.cited(directions._row_text(row), [iid])[0]:
        return None
    entry = {"item": iid, "result": _PASS, "iteration": row["iteration"], "measured": {}, "evidence": {}}
    booked = _booked(row, iid)
    attempt = _attempt(
        entry,
        row,
        _PASS if booked else _FAIL,
        []
        if booked
        else [
            f"iteration {row['iteration']}: {row.get('decision')}"
            + (f" ({row['reason']})" if row.get("reason") else "")
        ],
    )
    attempt["declared"] = None  # read off the verdict, not declared
    return attempt


def _served_before_stop(doc: dict, st: dict, items: dict, entry: dict, row: dict | None) -> tuple[list, bool] | None:
    """For a stop of a booked stage declared in the turn that served it: that turn's own row, booked as the
    attempt it is before the stop is judged. The events, and whether the row closed the item. None when there is
    no such row to book.

    A declaration is judged before the rows are read. So a stop in the serving turn saw none of that turn's
    reading: after a first reading above the kept tree's and under the bar it killed the kernel, and after an
    earlier such reading and a regression in its own turn it kept a kernel whose last reading was a loss. The
    program's line for a booked stage names `stop` as the way to give the stage up, so a turn may well serve and
    stop at once."""
    iid = entry.get("item")
    if iid not in items or entry.get("result") != _STOP or not KINDS[items[iid]["stage"]].booked:
        return None
    cur = next((d for d in doc.get("directions") or [] if d["id"] == iid), None)
    if cur is None or cur.get("status") in CLOSED:
        return None
    seen = {a["iteration"] for a in (st["items"].get(iid) or {}).get("attempts") or []}
    attempt = None if entry["iteration"] in seen else _row_attempt(iid, row)
    if attempt is None:
        return None
    events = _record(doc, st, items, iid, attempt)
    cur = next((d for d in doc.get("directions") or [] if d["id"] == iid), None)
    return events, bool(cur is None or cur.get("status") in CLOSED)


def _rows_unread(lessons, start: int, seen: set) -> list[dict]:
    """The campaign's rows from iteration ``start`` on that no attempt has read (``seen``), one an iteration, the
    last one said for it, in the iterations' order; a row that only annotates is left out."""
    return sorted(
        {
            x["iteration"]: x
            for x in lessons or []
            if isinstance(x.get("iteration"), int)
            and x["iteration"] >= start
            and x["iteration"] not in seen
            and str(x.get("decision") or "") not in directions.ANNOTATIONS
        }.values(),
        key=lambda x: x["iteration"],
    )


def _settle_booked(doc: dict, st: dict, items: dict, lessons) -> list[dict]:
    """S5 and AB close from the campaign's own verdicts: WIN rows whose DONE line cites the item."""
    events = []
    start = doc.get("round_started") or 0
    status = {d["id"]: d.get("status") for d in doc.get("directions") or []}
    for iid, spec in sorted(items.items(), key=lambda kv: kv[1]["index"]):
        if not KINDS[spec["stage"]].booked or status.get(iid) != OPEN:
            continue
        if any(status.get(a) != _DONE for a in spec["after"]):
            continue
        seen = {a["iteration"] for a in (st["items"].get(iid) or {}).get("attempts") or []}
        rows = _rows_unread(lessons, start, seen)
        for row in rows:
            attempt = _row_attempt(iid, row)
            if attempt is None:
                continue
            events += _record(doc, st, items, iid, attempt)
            status = {d["id"]: d.get("status") for d in doc.get("directions") or []}
            if status.get(iid) != OPEN:
                break
    return events


def settle(root, doc: dict, state, served: bool = True, campaign=None) -> list[dict]:
    """Judge what earlier iterations declared, now that they have verdicts; return map events. Never raises.

    ``served``: the campaign serves a model. A document workload's S4 has no switch to serve on. ``campaign``: for
    what its policy asks of a stage (a forge for S2 and S3 holds the reference stage to leaving the forge's task)."""
    root = Path(root)
    try:
        st = load(root)
        if st is None:
            return []
        try:
            items = plan_items(root, doc)
        except ValueError as exc:
            return [{"iteration": state.iteration, "ok": False, "error": str(exc)}]
        events, waiting = [], []
        for entry in sorted(st.get("pending") or [], key=lambda e: e["iteration"]):
            row = directions.verdict_row(state.lessons, entry["iteration"])
            if row is None and entry["iteration"] > state.iteration:
                waiting.append(entry)
                continue
            first = _served_before_stop(doc, st, items, entry, row)
            if first is not None:
                events += first[0]
                if first[1]:
                    continue  # the turn's own row closed the stage (a booked KEEP, a last attempt): no stop
            events += _settle_one(_Lane(root, doc, st, items, campaign, state, served), entry, row)
        st["pending"] = waiting
        events += _settle_booked(doc, st, items, state.lessons)
        save(root, st)
        return events
    except Exception as exc:  # judging a stage must not stop an iteration
        _logger.debug("the stages were not settled", exc_info=True)
        return [{"iteration": getattr(state, "iteration", 0), "ok": False, "error": f"stages not settled: {exc}"}]
