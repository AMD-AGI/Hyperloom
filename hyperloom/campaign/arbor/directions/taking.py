# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Directions: the agent's output taken into the map.

A part of ``arbor.directions``, which gives every name here back; import from there.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from arbor.directions.layout import (
    CLOSED,
    LANE_KEYS,
    OPEN,
    Parsed,
    Run,
    _ACTIVE,
    _BELOW_FLOOR,
    _BOOTSTRAP,
    _EVIDENCE,
    _FRESH,
    _INCREMENT,
    _PLAN_STATUS,
    _REWRITE,
    _REWRITE_ROUND,
    _STOP,
    _UNMAPPED,
    _UPDATING,
)
from arbor.directions.lines import parse_agent_lines
from arbor.directions.mapfile import first_seen, is_lane, knob, load, save
from arbor.directions.turning import _no_increment
from arbor.directions.laning import _lane_lines


# ── the harness's two calls ───────────────────────────────────────────────────


@dataclass(frozen=True)
class _Lines:
    """What the DIRECTION lines of one iteration are applied to: the map, its directions by id, the iteration,
    the most a round may add, and the sub-floor's check of a close, which answers why not or nothing (None when
    the sub-floor is off)."""

    doc: dict
    by_id: dict
    iteration: int
    cap: int
    why_not: object


def _take_map(doc: dict, p: Parsed, iteration: int) -> dict:
    """A DIRECTIONS list from the agent: the pending map while the map is being written or updated, refused inside
    a round. The event."""
    phase = doc["phase"]
    if phase in (_BOOTSTRAP, _UPDATING, _UNMAPPED, _FRESH):
        doc["pending"] = {"directions": p.new_map, "source": p.source, "iteration": iteration, "from": phase}
        return {
            "iteration": iteration,
            "ok": True,
            "note": f"a map of {len(p.new_map)} directions; it starts next iteration",
        }
    return {
        "iteration": iteration,
        "ok": False,
        "error": "DIRECTIONS is taken only while the map is being written or updated; "
        "inside a round, close or add directions one at a time with DIRECTION:",
    }


def _add_line(lines: _Lines, e: dict) -> dict:
    """A DIRECTION line for an id that is not on the map: the direction added, when the line gives its kind and
    title, the round may still add one, what it depends on is on the map and the sub-floor lets it. The event."""
    doc, by_id, iteration, cap = lines.doc, lines.by_id, lines.iteration, lines.cap
    if not ("kind" in e and e.get("title")):
        return {
            "iteration": iteration,
            "ok": False,
            "id": e["id"],
            "error": f"{e['id']} is not on round {doc['map_round']}'s map (to add it, give kind and title)",
        }
    if doc.get("added_this_round", 0) >= cap:
        return {
            "iteration": iteration,
            "ok": False,
            "id": e["id"],
            "error": f"at most {cap} directions are added inside a round",
        }
    unknown = [x for x in e.get("depends_on") or [] if x not in by_id]
    if unknown:
        return {
            "iteration": iteration,
            "ok": False,
            "id": e["id"],
            "error": f"{e['id']} depends on {', '.join(unknown)}, not on the map",
        }
    why_not = lines.why_not and lines.why_not(e)
    if why_not:
        return {"iteration": iteration, "ok": False, "id": e["id"], "error": why_not}
    cur = {
        "id": e["id"],
        "kind": e["kind"],
        "title": e["title"],
        "rank": e.get("rank"),
        "ceiling": e.get("ceiling", ""),
        "status": e.get("status", OPEN),
        "why": e.get("why", ""),
        "added_at": iteration,
        "closed_at": iteration if e.get("status") in CLOSED else None,
        **first_seen(e["id"], iteration, doc["map_round"], doc.get("history")),
        "worked": [],
        "keeps": [],
        "flagged": False,
    }
    cur.update({k: e[k] for k in LANE_KEYS + (_EVIDENCE,) if k in e})
    doc["directions"].append(cur)
    by_id[cur["id"]] = cur
    doc["added_this_round"] = doc.get("added_this_round", 0) + 1
    return {"iteration": iteration, "ok": True, "id": cur["id"], "status": cur["status"], "note": "added to the map"}


def _rank_line(lines: _Lines, cur: dict, e: dict) -> dict:
    """A DIRECTION line that says whether an open direction is ranked on a profile: ranked again with its measured
    ceiling, or marked unmeasured. The event."""
    iteration = lines.iteration
    if e["measured"] and not e.get("ceiling"):
        return {
            "iteration": iteration,
            "ok": False,
            "id": e["id"],
            "error": f"{e['id']}: a direction ranked on a profile gives its measured ceiling",
        }
    if e["measured"]:
        cur.update(measured=True, ceiling=e["ceiling"], measured_at=iteration)
        if isinstance(e.get("rank"), int):
            cur["rank"] = e["rank"]
        return {
            "iteration": iteration,
            "ok": True,
            "id": e["id"],
            "note": f"ranked again on a profile: ceiling {cur['ceiling']}"
            + (f", rank {cur['rank']}" if cur.get("rank") is not None else ""),
        }
    cur["measured"] = False
    return {"iteration": iteration, "ok": True, "id": e["id"], "note": "marked unmeasured"}


def _close_line(lines: _Lines, cur: dict, e: dict) -> dict:
    """A DIRECTION line that states a status for a direction of the map: closed or reopened, unless the plan status
    or the sub-floor refuses it. The event."""
    doc, iteration = lines.doc, lines.iteration
    if e["status"] == _PLAN_STATUS and cur.get("kind") != _REWRITE:
        return {"iteration": iteration, "ok": False, "id": e["id"], "error": "plan closes a rewrite, not an increment"}
    if e["status"] == _PLAN_STATUS and cur["id"] == doc.get("rewrite"):
        return {
            "iteration": iteration,
            "ok": False,
            "id": e["id"],
            "error": "this round carries out that plan: close it done, killed or below_floor",
        }
    why_not = lines.why_not and lines.why_not(e)
    if why_not:
        return {"iteration": iteration, "ok": False, "id": e["id"], "error": why_not}
    cur["status"] = e["status"]
    cur["why"] = e.get("why", "") if e["status"] in CLOSED else cur.get("why", "")
    cur["closed_at"] = iteration if e["status"] in CLOSED else None
    if e["status"] in CLOSED and e.get("evidence"):
        cur["evidence"] = e["evidence"]
    return {"iteration": iteration, "ok": True, "id": e["id"], "status": e["status"]}


def _change_line(lines: _Lines, cur: dict, e: dict) -> list[dict]:
    """A DIRECTION line for a direction of the map: ranked again on a profile, closed or reopened, or both; the
    events, in that order. A rank that is refused leaves the status as it is."""
    out = []
    if e.get("measured") is not None and cur.get("status") == OPEN and e.get("status", OPEN) == OPEN:
        out.append(_rank_line(lines, cur, e))
        if not out[-1]["ok"]:
            return out
    if "status" in e:
        out.append(_close_line(lines, cur, e))
    return out


def _mark_kills(closes: list[dict], scope: dict | None) -> None:
    """A kill holds at the iteration's image and operating point (``scope``): its why carries where."""
    from arbor.measure.scope import describe

    where = describe(scope)
    for e in closes:
        if e.get("status") == "killed" and where:
            e["why"] = f"{e.get('why', '')} [killed at {where}]".strip()


def apply_output(run: Run, output: str, iteration: int, scope: dict | None = None) -> list[dict]:
    """Apply the agent's DIRECTIONS / DIRECTION lines to the map of ``run`` (its campaign and state may be None);
    return what happened.

    ``scope`` is the iteration's image and operating point (arbor/measure/scope.py):
    a kill holds there, so its ``why`` carries it.
    """
    campaign, state, root = run.campaign, run.state, run.root
    doc, err = load(root)
    if doc is None:
        return [{"iteration": iteration, "ok": False, "error": err}] if err else []
    p = parse_agent_lines(output)
    _mark_kills(p.closes, scope)
    events = [{"iteration": iteration, "ok": False, "error": e} for e in p.errors]
    if is_lane(doc):
        from arbor import stages

        events += _lane_lines(doc, p, iteration)
        events += stages.capture(Path(root), output, iteration)
        doc["events"] = ((doc.get("events") or []) + events)[-30:]
        doc["last_events"] = iteration
        save(root, doc)
        return events
    phase = doc["phase"]
    if p.new_map is not None:
        events.append(_take_map(doc, p, iteration))
    by_id = {d["id"]: d for d in doc["directions"]}
    cap = knob("map_round_additions", campaign, state)
    from arbor.directions import subfloor

    sub_on = campaign is not None and subfloor.enabled(campaign, state)
    mem, sub, _ = subfloor.parse(output) if sub_on else ({}, {}, [])
    check = partial(subfloor.check_close, mem=mem, sub=sub, campaign=campaign, state=state) if sub_on else None
    lines = _Lines(doc, by_id, iteration, cap, check)
    below: list[str] = []
    for e in p.closes:
        if phase != _ACTIVE:
            events.append(
                {
                    "iteration": iteration,
                    "ok": False,
                    "id": e["id"],
                    "error": "DIRECTION lines apply inside a map round; this iteration writes the map",
                }
            )
            continue
        cur = by_id.get(e["id"])
        new = [_add_line(lines, e)] if cur is None else _change_line(lines, cur, e)
        events += new
        if new and new[-1]["ok"] and new[-1].get("status") == _BELOW_FLOOR:
            below.append(new[-1]["id"])
    if sub_on:
        events += subfloor.record(subfloor.Where(root, campaign, state), output, iteration, closed=below)
    # Saved every iteration, so "rejected last iteration" never shows an older one's.
    doc["events"] = ((doc.get("events") or []) + events)[-30:]
    doc["last_events"] = iteration
    save(root, doc)
    return events


def _set_entry(doc: dict, pend: dict, e: dict, replaced: dict) -> dict:
    """The direction the set map's entry ``e`` becomes when the map starts: where it was first seen, its own fields,
    and what the kernel lane has judged for a rewrite of the same id on the map this one replaces."""
    # Where it was first seen: what a handed-in map's entry carries (``hand_in`` empties the map), the map this
    # one replaces, the history a fresh start kept; else here, in the round that starts. ``map_round`` is the
    # round of the replaced map only, so it is given only for an id that map holds.
    on_map = any(x.get("id") == e["id"] for x in doc["directions"])
    first = first_seen(
        e["id"],
        pend.get("iteration"),
        doc["map_round"] + 1,
        [e] if "first_added_at" in e or "first_round" in e else None,
        doc["directions"],
        doc.get("history"),
        known_round=doc["map_round"] if on_map else None,
    )
    d = {
        "id": e["id"],
        "kind": e["kind"],
        "title": e.get("title", ""),
        "rank": e.get("rank"),
        "ceiling": e.get("ceiling", ""),
        "status": e.get("status", OPEN),
        "why": e.get("why", ""),
        "added_at": pend.get("iteration"),
        **first,
        "worked": [],
        "keeps": [],
        "flagged": False,
    }
    d.update({k: e[k] for k in LANE_KEYS + (_EVIDENCE,) if k in e})
    d["closed_at"] = pend.get("iteration") if d["status"] in CLOSED else None
    # What the kernel lane has judged for a rewrite (arbor/stretch/ ``lane_state``) is the harness's record,
    # not the map's text: a map that replaces this one keeps it for a rewrite of the same id, whatever plan the
    # new entry names. The next stretch then starts from it, and an item the new plan states as it was keeps
    # its verdict. Dropped here, every update sent a started rewrite back to its first stage.
    kept = (replaced.get(e["id"]) or {}).get("lane_state")
    if kept and d["kind"] == _REWRITE:
        d["lane_state"] = kept
    return d


def _start_set(campaign, state, root, doc: dict, nxt: int) -> str:
    """The set map (``pending``) becomes the active one, its round starting at iteration ``nxt``; what follows: "" (the
    round), "stop", "fresh" or "rewrite" (``_no_increment``)."""
    pend = doc["pending"]
    doc["pending"] = None
    replaced = {x.get("id"): x for x in doc["directions"]}
    dirs = []
    for e in pend["directions"]:
        dirs.append(_set_entry(doc, pend, e, replaced))
    from arbor import profile_gate

    if profile_gate.started_without_profile(doc):
        for d in dirs:
            if d["status"] == OPEN:
                d["measured"] = False
    doc["rerank"] = None
    doc["map_round"] += 1
    now = time.time()
    doc.update(
        directions=dirs,
        round_started=nxt,
        phase=_ACTIVE,
        phase_iters=0,
        added_this_round=0,
        round_started_ts=now,
        phase_started_ts=now,
        round_wall_s=0.0,
    )
    n_inc = sum(1 for d in dirs if d["kind"] == _INCREMENT and d["status"] == OPEN)
    n_rw = sum(1 for d in dirs if d["kind"] == _REWRITE and d["status"] == OPEN)
    doc["map_from"], doc["rewrite"], doc["hand_edit"] = pend.get("from"), None, None
    then = ""
    if pend.get("from") in (_UPDATING, _FRESH) and n_inc == 0:
        then = _no_increment(Run(campaign, state, root), doc, pend["from"], nxt)
        if then == _STOP:
            return then
    if then != _FRESH:
        state.apply_map_round(
            doc["map_round"],
            "start",
            f"map round {doc['map_round']}: {len(dirs)} directions ({n_inc} open increments, "
            f"{n_rw} open rewrites) from the {pend.get('from')} map"
            + (f" ({pend['source']})" if pend.get("source") else "")
            + (f"; the round carries out the rewrite {doc['rewrite']}" if then == _REWRITE_ROUND else "")
            + "; streak counters reset",
        )
    return then
