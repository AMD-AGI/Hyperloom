# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Directions: a lane's side of the map: evidence, a closed item, the lane's lines and its advance.

A part of ``arbor.directions``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from arbor.directions.layout import (
    ANNOTATIONS,
    CLOSED,
    Close,
    LANE_FILE,
    LANE_KEYS,
    LANE_STOP_PREFIX,
    OPEN,
    Parsed,
    _CEILING,
    _EVIDENCE,
    _INCREMENT,
    _KEEP,
    _KIND,
    _PHASE_CLOSED,
    _RANK,
    _STOP,
    _STOP_FILE,
    _TITLE,
    _WHY,
    _WORKED_FLAG_KNOB,
)
from arbor.directions.lines import cited
from arbor.directions.mapfile import _HAND_BACK, exhausted, knob, save
from arbor.directions.booking import _counts, reconcile


# ── a lane's map ──────────────────────────────────────────────────────────────


def verdict_row(lessons, iteration: int) -> dict | None:
    """The gate's row for ``iteration`` (the last one, annotations aside), or None."""
    rows = [
        x for x in lessons or [] if x.get("iteration") == iteration and str(x.get("decision") or "") not in ANNOTATIONS
    ]
    return rows[-1] if rows else None


def _row_text(lesson: dict) -> str:
    return " ".join([str(lesson.get("change") or "")] + [str(f) for f in (lesson.get("findings") or [])])


def artifact_path(root, a: str) -> Path:
    """An artifact the agent cites: absolute, or relative to the session."""
    return Path(a) if os.path.isabs(a) else Path(root) / a


def check_evidence(root, lessons, close: dict, upto: int, need_keep: bool = False) -> list[str]:
    """What is wrong with the evidence of ``close``, a close as it was parsed (its ``id`` and its ``evidence``);
    [] when it holds.

    Cited iterations are at most ``upto`` and have a verdict; ledger ids are in
    the session's ledger; artifacts exist. ``need_keep``: one cited iteration is
    a KEEP whose DONE line or findings cite the item.
    """
    item_id, ev = close["id"], close["evidence"]
    why = []
    rows = {it: verdict_row(lessons, it) for it in ev.get("iterations") or []}
    for it, row in rows.items():
        if it > upto:
            why.append(f"iteration {it} is after this one ({upto})")
        elif row is None:
            why.append(f"iteration {it} has no verdict in session.json")
    if ev.get("ledger"):
        from arbor.knowledge import ledger

        known = {f.id for f in ledger.load(ledger.ledger_path(root))}
        missing = [x for x in ev["ledger"] if x not in known]
        if missing:
            why.append("not in the session's ledger: " + ", ".join(missing))
    for a in ev.get("artifacts") or []:
        if not artifact_path(root, a).exists():
            why.append(f"artifact {a} does not exist")
    if need_keep and not any(
        row and row.get("decision") == _KEEP and cited(_row_text(row), [item_id])[0] for row in rows.values()
    ):
        why.append(f"done needs a KEEP among the cited iterations whose DONE line cites {item_id}")
    return why


def close_item(doc: dict, did: str, close: Close, iteration: int) -> None:
    for d in doc.get("directions") or []:
        if d["id"] == did:
            d.update(status=close.status, why=close.why[:400], evidence=close.evidence, closed_at=iteration)


def _propose_line(doc: dict, e: dict, iteration: int) -> dict:
    """A lane's DIRECTION line for an id that is no item of the lane: a proposal for the next round's map, when the
    line gives its kind and title. The event."""
    if not ("kind" in e and e.get("title")):
        return {
            "iteration": iteration,
            "ok": False,
            "id": e["id"],
            "error": f"{e['id']} is not an item of this lane (to propose a direction "
            "for the next round, give kind and title)",
        }
    props = [x for x in doc.get("proposals") or [] if x.get("id") != e["id"]]
    props.append(
        {
            **{k: e[k] for k in ("id", _KIND, _TITLE, _RANK, _CEILING, _WHY) + LANE_KEYS if k in e},
            "iteration": iteration,
        }
    )
    doc["proposals"] = props[-20:]
    return {"iteration": iteration, "ok": True, "id": e["id"], "note": "proposed for the next round's map"}


def _lane_status_line(doc: dict, cur: dict, e: dict, iteration: int) -> dict | None:
    """A lane's DIRECTION line that states a status for an item of the lane: a close waits for its iteration's
    verdict. The event; None for a line that asks nothing (an item that is not closed, said open)."""
    if e["status"] == OPEN:
        if cur.get("status") in CLOSED:
            return {
                "iteration": iteration,
                "ok": False,
                "id": e["id"],
                "error": f"nothing reopens inside a run: {e['id']} is {cur['status']}; "
                "propose it for the next round instead",
            }
        return None
    err = (
        "already closed"
        if cur.get("status") in CLOSED
        else "a stage item closes with STAGE:, which the harness gates"
        if cur.get("stage")
        else 'a lane closes on evidence: add "evidence": {"iterations": [N], "ledger": [...], "artifacts": [...]}'
        if not e.get("evidence")
        else None
    )
    if err:
        return {"iteration": iteration, "ok": False, "id": e["id"], "error": f"{e['id']}: {err}"}
    doc["pending_closes"] = (doc.get("pending_closes") or []) + [
        {
            "id": e["id"],
            "status": e["status"],
            "why": e.get("why", ""),
            "evidence": e["evidence"],
            "iteration": iteration,
        }
    ]
    return {
        "iteration": iteration,
        "ok": True,
        "id": e["id"],
        "note": f"{e['status']}, checked once iteration {iteration} has its verdict",
    }


def _lane_lines(doc: dict, p: Parsed, iteration: int) -> list[dict]:
    """A lane's agent lines: closes wait for their iteration's verdict, additions are proposals. The events."""
    events = []
    if p.new_map is not None:
        events.append(
            {
                "iteration": iteration,
                "ok": False,
                "error": "DIRECTIONS: a lane's map is the coordinator's; close its items (STAGE:, "
                "DIRECTION:) and propose new directions with DIRECTION (kind and title)",
            }
        )
    by_id = {d["id"]: d for d in doc["directions"]}
    for e in p.closes:
        cur = by_id.get(e["id"])
        if cur is None:
            events.append(_propose_line(doc, e, iteration))
        elif "status" in e:
            event = _lane_status_line(doc, cur, e, iteration)
            if event:
                events.append(event)
    return events


def _settle_closes(root: Path, doc: dict, state) -> list[dict]:
    """The lane's waiting DIRECTION closes, checked against session.json and the ledger."""
    events, waiting = [], []
    by_id = {d["id"]: d for d in doc["directions"]}
    for c in doc.get("pending_closes") or []:
        it, cur = c["iteration"], by_id.get(c["id"])
        if verdict_row(state.lessons, it) is None and it > state.iteration:
            waiting.append(c)
            continue
        why = (
            ["already closed"]
            if cur is None or cur.get("status") in CLOSED
            else check_evidence(
                root, state.lessons, c, it, need_keep=c["status"] == "done" and cur.get("kind") == _INCREMENT
            )
        )
        if why:
            events.append(
                {"iteration": it, "ok": False, "id": c["id"], "error": f"{c['id']} not closed: " + "; ".join(why)}
            )
            continue
        close_item(doc, c["id"], Close(c["status"], c["why"], c["evidence"]), it)
        events.append({"iteration": it, "ok": True, "id": c["id"], "status": c["status"]})
    doc["pending_closes"] = waiting
    return events


def _advance_lane(campaign, state, root: Path, doc: dict) -> str | None:
    """A lane before an iteration: settle what the last one declared; close the lane when all is settled."""
    if doc.get("phase") == _PHASE_CLOSED:
        # Nothing reopens inside a run: a closed lane stays closed, whoever removed STOP.
        if not (root / _STOP_FILE).exists():
            (root / _STOP_FILE).write_text(f"{LANE_STOP_PREFIX} {(doc.get('stop') or {}).get('reason', 'closed')}\n")
        return _STOP
    from arbor import stages

    served = (getattr(campaign.pack, "workload", None) or {}).get("kind") != "document"
    events = _settle_closes(root, doc, state) + stages.settle(root, doc, state, served, campaign)
    if events:
        doc["events"] = ((doc.get("events") or []) + events)[-30:]
        for ev in events:
            what = ev.get("note") or ev.get("status") or ev.get("error")
            print(f"[arbor] lane: {'OK' if ev.get('ok') else 'REJECTED'} {ev.get('id', '')} {what}", file=sys.stderr)
    reconcile(doc, state.lessons, knob(_WORKED_FLAG_KNOB, campaign, state))
    if exhausted(doc):
        if _HAND_BACK[0]:
            save(root, doc)
            return "hand_back"
        return _lane_close(state, root, doc)
    save(root, doc)
    return None


def _lane_close(state, root: Path, doc: dict) -> str:
    """Every item has its verdict: LANE_CLOSED.json, then a STOP the driver obeys."""
    items = doc["directions"]
    counts = _counts(items)
    lane = doc.get("lane") or {}
    began = doc.get("round_started_ts")
    now = time.time()
    record = {
        "lane": lane,
        "iteration": state.iteration,
        "ts": now,
        "started": doc.get("round_started"),
        "wall_s": round(now - began, 1) if began else None,
        "iteration_wall_s": doc.get("round_wall_s"),
        "counts": counts,
        "keeps": sorted({k for d in items for k in d.get("keeps") or []}),
        "items": [
            {k: d.get(k) for k in ("id", "stage", "status", _WHY, _EVIDENCE, "closed_at", "worked", "keeps", "wall_s")}
            for d in items
        ],
        "proposals": doc.get("proposals") or [],
    }
    (root / LANE_FILE).write_text(json.dumps(record, indent=1) + "\n")
    reason = (
        f"every item of {lane.get('direction') or 'the lane'} has its verdict ("
        + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sorted(counts.items()))
        + ")"
    )
    doc.update(phase=_PHASE_CLOSED, stop={"reason": reason, "iteration": state.iteration, "ts": now})
    save(root, doc)
    (root / _STOP_FILE).write_text(f"{LANE_STOP_PREFIX} {reason}\n")
    state.apply_map_round(doc.get("map_round", 1), "lane-closed", reason)
    print(f"[arbor] lane: STOP -- {reason} (see {root / LANE_FILE})", file=sys.stderr)
    return _STOP
