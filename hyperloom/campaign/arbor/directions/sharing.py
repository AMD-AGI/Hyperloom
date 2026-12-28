# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Directions: a map split into shares, handed in and seeded.

A part of ``arbor.directions``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from arbor.directions.layout import (
    CLOSED,
    LANE_KEYS,
    LENGTHS,
    OPEN,
    _ACTIVE,
    _CEILING,
    _EVIDENCE,
    _HEAD,
    _KERNEL_PLAN_LANE,
    _KIND,
    _LANE,
    _LANE_SCOPE,
    _PLAN,
    _RANK,
    _TITLE,
    _UNMAPPED,
    _UNRANKED,
    _UPSTREAM_KEY,
    _WHY,
)
from arbor.directions.lines import _entry, _status, lane_of, parse_agent_lines, topo_order, unmeasured
from arbor.directions.mapfile import first_seen, is_lane, load, new_doc, save


def length_note(dirs: list[dict], want: str) -> str:
    """A NOTE when the map's open directions fall outside the length ``want`` asks; ``""`` when they fit."""
    low, high = LENGTHS[want]
    n = sum(1 for d in dirs if d.get("status") == OPEN)
    if low <= n <= high:
        return ""
    side = "fewer" if n < low else "more"
    return f"NOTE: {n} open directions, {side} than {want} asks ({low} to {high}). " + (
        "Look again for what parts 7 and 9 support, by the directions skill's rules; if they support no "
        "more, say so in part 11, with what is missing."
        if n < low
        else "Keep the best-ranked; set the rest aside with the reason, or ask for a longer map."
    )


def _check_lanes(dirs: list[dict], dossier: Path) -> int:
    """Each direction's lane, its plan checked against the dossier, and the order; the failures."""
    from arbor import stages

    bad = 0
    for d in dirs:
        line = f"  {d['id']}: {lane_of(d)} lane, {d.get('status', OPEN)}"
        if d.get("depends_on"):
            line += f", after {', '.join(d['depends_on'])}"
        if d.get("nodes"):
            line += f", {d['nodes']} node(s)"
        if d.get("plan"):
            path = Path(d["plan"]) if os.path.isabs(d["plan"]) else dossier / d["plan"]
            if not path.is_file():
                line, bad = line + f"; plan {d['plan']}: MISSING", bad + 1
            else:
                items, errs = stages.parse_items(path.read_text(errors="replace"))
                if errs:
                    line, bad = line + f"; plan {d['plan']}: " + "; ".join(errs[:3]), bad + 1
                else:
                    line += f"; plan {d['plan']}: {len(items)} items"
        elif lane_of(d) == _KERNEL_PLAN_LANE and d.get("status") == OPEN:
            line += "; no plan yet"
        print(line)
    print("Order: " + " -> ".join(topo_order(dirs)))
    return bad


# ── a host's shares: one map, several Arbors ──────────────────────────────────

# What a share keeps of a direction: what component.plan reads; status and closing fields go.
SHARE_KEYS = (
    "id",
    _KIND,
    _TITLE,
    _WHY,
    _RANK,
    _CEILING,
    _LANE,
    _PLAN,
    "depends_on",
    "nodes",
    _UPSTREAM_KEY,
    "ops",
    "tier",
    "measured",
)


def split(dirs: list[dict], shares: int) -> list[list[dict]]:
    """A map's open directions in ``shares`` disjoint shares, one ``component.plan`` each.

    A host that runs several Arbors from one set of directions gives each a share. Directions joined by ``depends_on``
    stay in one share: a dependency missing from a map counts as met (``deps_met``), so
    split apart, one Arbor would start what another has not finished. A dependency on a
    closed direction is dropped, being met. The groups are dealt in rank order, each to
    the share with the fewest directions so far (ties to the first), so every share starts
    with high-ranked work; within a share the map's order is kept. ValueError when there
    are fewer groups than shares. A group whose directions are all unmeasured is dealt after the measured ones.
    """
    if shares < 1:
        raise ValueError(f"shares must be at least 1, not {shares}")
    live = [d for d in dirs if d.get("status", OPEN) == OPEN]
    ids = {d["id"] for d in live}
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for d in live:
        for x in d.get("depends_on") or []:
            if x in ids:
                parent[find(x)] = find(d["id"])
    groups: dict[str, list[dict]] = {}
    for d in live:
        groups.setdefault(find(d["id"]), []).append(d)
    pos = {d["id"]: k for k, d in enumerate(live)}

    def rank(d):
        return d["rank"] if isinstance(d.get("rank"), int) else _UNRANKED

    # A group no direction of which was ranked on measured evidence goes after the measured ones.
    order = sorted(
        groups.values(),
        key=lambda g: (all(unmeasured(d) for d in g), min(rank(d) for d in g), min(pos[d["id"]] for d in g)),
    )
    if len(order) < shares:
        raise ValueError(
            f"{len(live)} open directions in {len(order)} independent group(s) "
            f"cannot fill {shares} shares: each share needs a group of its own"
        )
    out: list[list[dict]] = [[] for _ in range(shares)]
    for g in order:
        out[min(range(shares), key=lambda k: (len(out[k]), k))].extend(g)
    return [[_share_entry(d, ids) for d in sorted(s, key=lambda d: pos[d["id"]])] for s in out]


def hand_in(root, source: str, iteration: int = 0) -> bool:
    """A campaign's map handed to a session as a file (``arbor fork --directions``) becomes a set map: it starts at
    the first pass that finds a profile of what is served, as a map an agent sets does (arbor/profile_gate.py), and
    until then the session has no active map. True when it was made to wait. A lane, a map with no open direction and
    one that is not active are left as they are; so is every map while the suite has the gate off."""
    from arbor import profile_gate

    if not profile_gate.ENFORCE:
        return False
    doc, err = load(root)
    if err or not doc or is_lane(doc) or doc.get("phase") != _ACTIVE:
        return False
    dirs = doc.get("directions") or []
    if not any(x.get("status", OPEN) == OPEN for x in dirs):
        return False
    keep = (
        "id",
        _KIND,
        _TITLE,
        _RANK,
        _CEILING,
        "status",
        _WHY,
        _EVIDENCE,
        "first_added_at",
        "first_round",
    ) + LANE_KEYS
    # The map is emptied below, so each entry takes where it was first seen with it; one written before those keys
    # existed counts from this map, as it would through an update round.
    known = doc.get("map_round")
    doc["pending"] = {
        "directions": [
            {
                **{k: x[k] for k in keep if k in x},
                **first_seen(x["id"], x.get("added_at"), known, [x], known_round=known),
            }
            for x in dirs
        ],
        "source": source,
        "iteration": iteration,
        "from": "handed-in",
    }
    doc.update(directions=[], phase=_UNMAPPED, phase_iters=0, phase_started_ts=time.time())
    doc.pop("profile_gate", None)
    doc.pop("rerank", None)
    save(root, doc)
    return True


def seed_lane(root, entries: list[dict], lane: dict) -> dict:
    """A session's map as a lane of ``entries`` (open directions in a DIRECTIONS line's form), active at once: a host's
    plan (``component.plan``) or a worker's share of a map (a work order, arbor/roles.py). ``lane`` says whose. The
    gate is the map's maker's, and the lane records who that is (``profile_gate.lane_note``)."""
    from arbor import profile_gate

    now = time.time()
    doc = new_doc()
    doc.update(
        scope=_LANE_SCOPE,
        phase=_ACTIVE,
        map_round=1,
        round_started=1,
        round_started_ts=now,
        phase_started_ts=now,
        lane={
            "run": None,
            "round": 1,
            "lane": None,
            "direction": f"{len(entries)} directions",
            "kind": None,
            "plan": None,
            "plan_sha256": None,
            "source": None,
            **lane,
        },
        directions=[
            {
                **e,
                "status": OPEN,
                "why": e.get("why", ""),
                "added_at": 1,
                "closed_at": None,
                **first_seen(e["id"], 1, 1),
                "worked": [],
                "keeps": [],
                "flagged": False,
            }
            for e in entries
        ],
        profile_gate=profile_gate.lane_note(str(lane.get("kind") or "")),
    )
    save(root, doc)
    return doc


def _share_entry(d: dict, live: set) -> dict:
    e = {k: d[k] for k in SHARE_KEYS if d.get(k) not in (None, "", [])}
    deps = [x for x in d.get("depends_on") or [] if x in live]
    if deps:
        e["depends_on"] = deps
    else:
        e.pop("depends_on", None)
    return e


def load_map(path) -> tuple[list[dict], list[str]]:
    """The directions in a file, and what is wrong with them: a session's directions.json,
    a JSON list or ``{"directions": [...]}``, or a DIRECTIONS line or list in text (a
    dossier's part 11). Closed entries of a JSON map are kept as closed, unchecked.
    """
    text = sys.stdin.read() if str(path) == "-" else Path(path).read_text()
    try:
        raw = json.loads(text)
    except ValueError:
        raw = None
    if raw is None:
        if not _HEAD.search(text):
            text = "DIRECTIONS: " + text
        p = parse_agent_lines(text)
        if p.new_map is None:
            return [], p.errors or [f"{path}: no DIRECTIONS list"]
        return p.new_map, p.errors
    items = raw.get("directions") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return [], [f'{path}: neither a list of directions nor {{"directions": [...]}}']
    out, errors, seen = [], [], set()
    for i, item in enumerate(items):
        status = _status(item.get("status", OPEN)) if isinstance(item, dict) else None
        if status in CLOSED:
            out.append({"id": str(item.get("id", "")), "status": status})
            continue
        e, err = _entry(item, listed=True)
        if err:
            errors.append(f"[{i}]: {err}")
        elif e["id"] in seen:
            errors.append(f"[{i}]: {e['id']} appears twice")
        else:
            seen.add(e["id"])
            out.append(e)
    return out, errors
