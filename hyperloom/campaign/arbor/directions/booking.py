# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Directions: a round's tier, what it spent and kept, and the map set against the ledger.

A part of ``arbor.directions``, which gives every name here back; import from there.
"""

from __future__ import annotations

from arbor.directions.layout import ANNOTATIONS, KNOBS, OPEN, _BOOTSTRAP, _FRESH, _KEEP, _UPDATING
from arbor.directions.lines import cited
from arbor.directions.mapfile import is_lane, knob


def _worked_by(lesson: dict, wall: float, by_id: dict, stray: dict) -> None:
    """Book one iteration's row to the directions its change and findings cite: the iteration worked each, with
    its wall time, and kept it when the row is a KEEP. A cited id that is no direction of the map is counted in
    ``stray``."""
    it, dec = lesson.get("iteration"), str(lesson.get("decision") or "")
    text = " ".join([str(lesson.get("change") or "")] + [str(f) for f in (lesson.get("findings") or [])])
    hits, off = cited(text, list(by_id))
    for did in hits:
        d = by_id[did]
        if it not in d["worked"]:
            d["worked"].append(it)
            d["wall_s"] = round(d["wall_s"] + wall, 1)
        if dec == _KEEP and it not in d["keeps"]:
            d["keeps"].append(it)
    for tok in off:
        stray[tok] = stray.get(tok, 0) + 1


def reconcile(doc: dict, lessons: list[dict], flag_at: int = KNOBS["map_worked_flag"]) -> dict:
    """Which iterations of this round worked each direction, its KEEPs and its wall time. Pure.

    An iteration that worked two directions counts its wall time to both.
    """
    dirs = doc.get("directions") or []
    by_id = {d["id"]: d for d in dirs}
    for d in dirs:
        d["worked"], d["keeps"], d["wall_s"] = [], [], 0.0
    stray: dict[str, int] = {}
    start = doc.get("round_started")
    round_wall = 0.0
    if start is not None and dirs:
        for lesson in lessons or []:
            it, dec = lesson.get("iteration"), str(lesson.get("decision") or "")
            if not isinstance(it, int) or it < start or dec in ANNOTATIONS:
                continue
            wall = lesson.get("wall_s") if isinstance(lesson.get("wall_s"), (int, float)) else 0.0
            round_wall += wall
            if dec == "INVALID":
                continue
            _worked_by(lesson, wall, by_id, stray)
    for d in dirs:
        d["flagged"] = d.get("status") == OPEN and len(d["worked"]) >= flag_at
    doc["unmapped_ids"] = sorted(stray, key=lambda t: -stray[t])[:10]
    doc["round_wall_s"] = round(round_wall, 1)
    return doc


def spent(doc: dict, flag_at: int = KNOBS["map_worked_flag"]) -> list[str]:
    """The open directions worked ``flag_at`` times since their last KEEP, by ``reconcile``'s counts."""
    out = []
    for d in doc.get("directions") or []:
        last = max(d.get("keeps") or [0])
        if d.get("status") == OPEN and sum(1 for it in d.get("worked") or [] if it > last) >= flag_at:
            out.append(d["id"])
    return out


def _round_keeps(lessons, start) -> int:
    """The round's KEEPs. Not a retraction's row: it takes a KEEP back, and is booked a KEEP only for a host's count."""
    return sum(
        1
        for lesson in lessons or []
        if lesson.get("decision") == _KEEP
        and isinstance(lesson.get("iteration"), int)
        and start is not None
        and lesson["iteration"] >= start
        and not lesson.get("retracts")
    )


def _round_evidence(lessons, start) -> int:
    """The round's iterations that judged a candidate (a KEEP, a finding kept, a REVERT): what a round without a KEEP
    is a round of. A NOT MEASURED iteration, a note and a retraction's row say nothing about the map's directions."""
    return sum(
        1
        for lesson in lessons or []
        if lesson.get("decision") in (_KEEP, "PROBE", "REVERT")
        and isinstance(lesson.get("iteration"), int)
        and start is not None
        and lesson["iteration"] >= start
        and not lesson.get("retracts")
        and lesson.get("verdict") != "NO_CANDIDATE"
        and lesson.get("cause") != "inconclusive"
    )


def _counts(dirs) -> dict:
    out: dict[str, int] = {}
    for d in dirs:
        out[d.get("status", OPEN)] = out.get(d.get("status", OPEN), 0) + 1
    return out


def waives_learn_cap(doc: dict | None, campaign=None, state=None) -> bool:
    """The update round, and the first map's writing, are LEARNs past the usual cap.

    In a lane: while its next item is a measuring stage (S1-S3; ``arbor.stages``).
    """
    if not doc:
        return False
    if is_lane(doc):
        from arbor import stages

        return stages.waives_learn_cap(doc)
    if doc.get("phase") in (_UPDATING, _FRESH):
        return True
    return doc.get("phase") == _BOOTSTRAP and doc.get("phase_iters", 0) <= knob("map_bootstrap_waiver", campaign, state)
