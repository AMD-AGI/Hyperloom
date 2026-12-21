# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Directions: the map's file read and written, the policy's knobs, and the campaign's map as it stands.

A part of ``arbor.directions``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

from arbor.directions.layout import (
    CLOSED,
    FILE,
    HARNESS_COPY,
    KNOBS,
    OPEN,
    VERSION,
    _ACTIVE,
    _BOOTSTRAP,
    _CONFIG_ATTR,
    _HOUR_MIN,
    _LANE_SCOPE,
    _MINUTE_S,
    _SESSION_ROOT_ATTR,
)

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.directions")


# ── the file ──────────────────────────────────────────────────────────────────


def map_path(root) -> Path:
    return Path(root) / FILE


def new_doc() -> dict:
    return {
        "version": VERSION,
        "map_round": 0,
        "phase": _BOOTSTRAP,
        "phase_iters": 0,
        "round_started": None,
        "added_this_round": 0,
        "pending": None,
        "directions": [],
        "rounds": [],
        "events": [],
        "unmapped_ids": [],
        "stop": None,
        # Wall clocks: the round's and the phase's start (epoch seconds), and the
        # iterations' own wall time in this round (each gate row's wall_s).
        "round_started_ts": None,
        "phase_started_ts": time.time(),
        "round_wall_s": 0.0,
        # "lane": one direction's plan, run as a lane of its own (the module's docstring), with
        # its run, round and plan in "lane"; what its agent adds goes to "proposals",
        # and its DIRECTION closes wait in "pending_closes" for their iteration's verdict.
        "scope": "campaign",
        "lane": None,
        "proposals": [],
        "pending_closes": [],
    }


def is_lane(doc: dict | None) -> bool:
    return bool(doc) and doc.get("scope") == _LANE_SCOPE


#: ``arbor run --exit-at-handover`` (arbor/driver.py), while a worker's stretch runs: a lane whose directions are all
#: closed goes back to the host that dealt it (the worker's report, ``reported``), so it can deal the branch its next
#: share, instead of closing (``LANE_CLOSED.json`` and a STOP). At the master's turn it closes as before.
_HAND_BACK = [False]


class lane_hands_back:
    """``with directions.lane_hands_back(): ...``: a worked-out lane is handed back, not closed, inside the block."""

    def __enter__(self):
        self._old, _HAND_BACK[0] = _HAND_BACK[0], True
        return self

    def __exit__(self, *exc):
        _HAND_BACK[0] = self._old
        return False


def hands_back(doc: dict | None) -> bool:
    """True when ``doc`` is a lane worked out while a stretch hands it back (``lane_hands_back``)."""
    return _HAND_BACK[0] and is_lane(doc) and doc.get("phase") == _ACTIVE and exhausted(doc)


def first_seen(did: str, at, round_no, *earlier, known_round=None) -> dict:
    """``first_added_at`` and ``first_round`` of the direction ``did``, entered at iteration ``at`` of map round
    ``round_no``: where the campaign first had it. Each map round builds its directions anew, so ``added_at`` is this
    round's; these two are carried by id from ``earlier``, lists of directions in the order they are asked (the map a
    new one replaces, then the history a fresh start kept). A direction none of them holds is new: its own ``at`` and
    ``round_no``. One held by an entry written before these keys existed counts from that entry, the earliest the file
    still knows: its ``added_at``, and ``known_round``, the round of the map that holds it. The history does not say
    which round an entry is from, so there ``known_round`` is not given and ``first_round`` is None: not known. An
    entry predates the keys when it has neither; one that has them keeps its own, and a None there (a null in the
    file) is "not known", which stays so: nothing is derived for it later. Every writer sets both; of an entry with
    one only (a hand edit) the other reads as not known. In a worker's own session a dealt direction reads as first
    seen at the lane's start: the master's map holds its true first."""
    for dirs in earlier:
        for x in dirs or []:
            if isinstance(x, dict) and x.get("id") == did:
                if "first_added_at" not in x and "first_round" not in x:
                    return {"first_added_at": x.get("added_at"), "first_round": known_round}
                return {"first_added_at": x.get("first_added_at"), "first_round": x.get("first_round")}
    return {"first_added_at": at, "first_round": round_no}


def deal_into_lane(root, doc: dict, entries: list[dict], at: int) -> list[str]:
    """``entries`` (a host's plan) that the lane does not hold yet, added open from iteration ``at``: a host that deals
    its map share by share relaunches a branch with its next share. The ids added."""
    have = {d.get("id") for d in doc.get("directions") or []}
    new = [e for e in entries if e.get("id") not in have]
    for e in new:
        doc["directions"].append(
            {
                **e,
                "status": OPEN,
                "why": e.get("why", ""),
                "added_at": at,
                "closed_at": None,
                **first_seen(e["id"], at, doc.get("map_round")),
                "worked": [],
                "keeps": [],
                "flagged": False,
            }
        )
    if new:
        lane = doc.get("lane") or {}
        lane["direction"] = f"{len(doc['directions'])} directions"
        doc["lane"] = lane
        save(root, doc)
    return [e["id"] for e in new]


def dur(seconds) -> str:
    """3h05m, 42m, 50s; an empty string when unknown."""
    if not isinstance(seconds, (int, float)) or seconds <= 0:
        return ""
    s = int(seconds)
    if s < _MINUTE_S:
        return f"{s}s"
    h, m = divmod(s // _MINUTE_S, _HOUR_MIN)
    return f"{h}h{m:02d}m" if h else f"{m}m"


def load(root) -> tuple[dict | None, str | None]:
    """(the map, None); (None, None) when there is none; (None, why) when it cannot be read.

    Only the harness writes the map (``save``, which keeps its own copy beside it). A file
    that differs from that copy was edited by hand: a campaign's agent wrote its own map
    into it after its DIRECTIONS list was rejected, then worked from it while the harness
    waited for the list, and the fresh start ran out. The copy is
    put back, and the map says so (``hand_edit``) until the next map is accepted.
    """
    p = map_path(root)
    if not p.is_file():
        return None, None
    try:
        text = p.read_text()
        doc = json.loads(text)
    except (OSError, ValueError) as exc:
        return None, f"{p} unreadable: {exc}"
    if not isinstance(doc, dict) or not isinstance(doc.get("directions"), list):
        return None, f"{p} is not a map"
    copy = p.with_name(HARNESS_COPY)
    try:
        mine = copy.read_text() if copy.is_file() else None
        kept = json.loads(mine) if mine is not None and mine != text else None
    except (OSError, ValueError):
        kept = None
    if isinstance(kept, dict) and isinstance(kept.get("directions"), list):
        print(f"[arbor] map: {p} was edited outside the harness -- its own copy is put back", file=sys.stderr)
        kept["hand_edit"] = {"ts": time.time(), "after_iteration": kept.get("last_events")}
        save(root, kept)
        doc = kept
    base = new_doc()
    base.update(doc)
    return base, None


def save(root, doc: dict) -> None:
    p = map_path(root)
    text = json.dumps(doc, indent=1) + "\n"
    for target in (p.with_name(HARNESS_COPY), p):
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, target)


def policy_value(name: str, campaign=None, state=None, cast=int, default=None):
    """A policy knob: the live config's policy, then the pack's, then the session's, then ``default``. A value
    ``cast`` cannot read is skipped."""
    for src in (
        (getattr(campaign, _CONFIG_ATTR, None) or {}).get("policy"),
        getattr(getattr(campaign, "pack", None), "policy", None),
        getattr(state, "policy", None),
    ):
        v = src.get(name) if isinstance(src, dict) else getattr(src, name, None)
        if v is not None:
            try:
                return cast(v)
            except (TypeError, ValueError):
                pass
    return default


def knob(name: str, campaign=None, state=None) -> int:
    """A map knob: the live config's policy, then the pack's, then the session's, then the default."""
    return policy_value(name, campaign, state, int, KNOBS[name])


def enabled(campaign, state=None) -> bool:
    """Map rounds run for a campaign that maps, outside document workloads: its agent has the dossier skill, or its
    pack loads a skill that runs in one of the map's chapters (arbor/lifecycle/__init__.py). A skill any chapter's agent may
    use does not make a campaign map."""
    try:
        from arbor import lifecycle
        from arbor.pack.loader import agent_skills

        pack = campaign.pack
        plan = lifecycle.declared(campaign)
        if plan is not None:
            if not any(plan.runs(c) for c in lifecycle.MAP_CHAPTERS):
                return False
        elif "dossier-v1" not in (agent_skills(pack) or []):
            return False
        if (getattr(campaign.pack, "workload", None) or {}).get("kind") == "document":
            return False
        return knob("map_rounds", campaign, state) > 0
    except Exception:  # a broken pack is not this module's to report
        _logger.debug("whether the campaign has a map was not read from its pack", exc_info=True)
        return False


def current(campaign, state=None) -> dict | None:
    """The session's map when map rounds are on and it reads, or a lane's map; None otherwise."""
    root = getattr(campaign, _SESSION_ROOT_ATTR, None)
    if not root:
        return None
    doc, _ = load(root)
    if is_lane(doc):
        return doc  # seeded on purpose: on whatever the pack's skills and workload
    return doc if enabled(campaign, state) else None


# ── the state of the map ──────────────────────────────────────────────────────


def exhausted(doc: dict) -> bool:
    dirs = doc.get("directions") or []
    return bool(dirs) and all(d.get("status") in CLOSED for d in dirs)
