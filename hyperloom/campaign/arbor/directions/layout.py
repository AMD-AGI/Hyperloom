# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Directions: the map's literals, its length and upstream texts, and what a step travels with.

A part of ``arbor.directions``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path


# The entry's name, as before the module was a package: a part's own would be another logger.
_logger = logging.getLogger("arbor.directions")

#: A direction's two kinds (KINDS).
_INCREMENT = "increment"
_REWRITE = "rewrite"
#: Three of the lanes (LANES).
_INCREMENT_LANE = "increment"
_KERNEL_PLAN_LANE = "kernel-plan"
#: One word for two things: the upstream lane, and the key of that lane's record in a direction.
_UPSTREAM = "upstream"
_UPSTREAM_LANE = _UPSTREAM
_UPSTREAM_KEY = _UPSTREAM
#: A direction's fields, as the tuples of keys below name them.
_KIND = "kind"
_TITLE = "title"
_WHY = "why"
_EVIDENCE = "evidence"
_RANK = "rank"
_CEILING = "ceiling"
_LANE = "lane"
_PLAN = "plan"
#: Two of the statuses a direction closes with (CLOSED).
_PLAN_STATUS = "plan"
_BELOW_FLOOR = "below_floor"
#: The rank a direction without one sorts by.
_UNRANKED = 999
#: The map's phases.
_BOOTSTRAP = "bootstrap"
_UNMAPPED = "unmapped"
_ACTIVE = "active"
_UPDATING = "updating"
_FRESH = "fresh"
_VERIFYING = "verifying"
_PHASE_CLOSED = "closed"
#: The scope of a map that is one lane's.
_LANE_SCOPE = "lane"
#: What an update round with no open increment turns into.
_REWRITE_ROUND = "rewrite"
#: What ended a round: its map, with every direction closed, or a reached target.
_BY_MAP = "map"
_BY_TARGET = "target"
#: What a pass of the map comes to when the campaign stops.
_STOP = "stop"
#: The kind of a stop for a round that produced no valid map.
_NO_MAP = "no_map"
#: The file in the session that stops a campaign.
_STOP_FILE = "STOP"
#: The decision of a kept iteration's row.
_KEEP = "KEEP"
#: Attributes of a campaign, read where it may be absent.
_CONFIG_ATTR = "config"
_SESSION_ROOT_ATTR = "session_root"
#: The knob for how many worked iterations flag a direction.
_WORKED_FLAG_KNOB = "map_worked_flag"
#: Eight: two knobs' defaults and a length's bound are each eight and mean different things.
_EIGHT = 8
#: Seconds in a minute, and minutes in an hour.
_MINUTE_S = 60
_HOUR_MIN = 60

FILE = "directions.json"
HARNESS_COPY = ".directions.harness.json"  # save()'s own copy: a FILE that differs was edited by hand
STOP_FILE = "MAP_STOP.md"
STOP_PREFIX = "map-stop:"  # never "chunk-timer": a cluster launcher's chunk library deletes those
LANE_FILE = "LANE_CLOSED.json"
LANE_STOP_PREFIX = "lane-closed:"
VERSION = 2

KINDS = (_INCREMENT, _REWRITE)
LANES = (_INCREMENT_LANE, _KERNEL_PLAN_LANE, "architectural", _UPSTREAM_LANE)
#: What a round's record (``rounds[]``) keeps of each of its directions, beside its id, status and wall time.
ROUND_KEYS = (_KIND, _TITLE, _WHY, _EVIDENCE, "added_at", "closed_at")
# The v2 fields, and the tier, kept wherever a direction is copied.
LANE_KEYS = (_LANE, _PLAN, "depends_on", "nodes", _UPSTREAM_KEY, "reopens", "ops", "tier", "measured")
#: The tier a direction works at, as the ladder names them (arbor/state.py's DEFAULT_LEVELS): ``config`` a flag or an
#: environment variable, ``framework`` the served tree's source, ``kernel`` a kernel or its tuning tables, ``feature``
#: what the stack lacks. A map round starts at its top-ranked open direction's tier (``start_tier``).
TIERS = ("config", "framework", "kernel", "feature")
#: A direction's ``ops``: the op names it targets, as the host's profile names them (the keys of ``shares`` in
#: ``component.profile``), so a host matches its op shares to directions exactly.
MAX_OPS = 40
OPEN = "open"
CLOSED = ("done", "killed", _BELOW_FLOOR, _PLAN_STATUS)
STATUSES = (OPEN,) + CLOSED
ANNOTATIONS = {"BASELINE", "ESCALATE", "NOTE", "REBASELINE", "MAP_ROUND", "ROUND_END", "ROUND_AB"}

ID_RE = re.compile(r"^m-[a-z0-9]+(?:[-_.][a-z0-9]+)*$")
CITE_RE = re.compile(r"(?<![A-Za-z0-9_.-])m-[a-z0-9]+(?:[-_.][a-z0-9]+)*", re.I)
_HEAD = re.compile(r"(?im)^[ \t>*_`#-]*(DIRECTIONS?)[*_`]*[ \t]*:[*_`]*")
_JSON_START = re.compile(r"[\s`]*(?:json\b)?[\s`]*", re.I)

# The knobs, with their defaults (overridable in the pack's or the config's
# `policy`, and persisted in session.json's policy by arbor/state.py).
KNOBS = {
    "map_rounds": 1,  # 0 turns map rounds off
    "map_worked_flag": 4,  # an open direction worked this often is flagged
    "map_update_max_iters": _EIGHT,  # an update round that yields no map by then stops
    "map_fresh_max_iters": 10,  # likewise a fresh start, which reads the code again whole
    "map_bootstrap_waiver": 2,  # LEARN-cap waiver for writing the first map
    "map_round_additions": 3,  # directions the agent may add inside a round
    "map_profile_wait_iters": _EIGHT,  # a set map that has waited this many passes for a profile stops the campaign
}

#: How many open directions a dossier's map aims at, by the config's ``directions_length``. Long is the default,
#: because generated maps ran too short against a hand-written roadmap.
LENGTHS = {"short": (4, 6), "medium": (_EIGHT, 12), "long": (15, 25)}
DEFAULT_LENGTH = "long"


def length(campaign=None) -> str:
    """The map's length: the config's ``directions_length`` (``short``, ``medium`` or ``long``), else ``long``. A
    value that is none of the three reads as the default, and ``length_text`` says so."""
    value = (getattr(campaign, _CONFIG_ATTR, None) or {}).get("directions_length")
    name = str(value).strip().lower() if value is not None else ""
    return name if name in LENGTHS else DEFAULT_LENGTH


def length_text(campaign=None) -> str:
    """The map's length, as the program and a run skill's brief state it."""
    name = length(campaign)
    low, high = LENGTHS[name]
    value = (getattr(campaign, _CONFIG_ATTR, None) or {}).get("directions_length")
    odd = (
        f" The config's `{value}` is not one of them, so {name} applies."
        if value is not None and str(value).strip().lower() != name
        else ""
    )
    others = "; ".join(f"{k} {a} to {b}" for k, (a, b) in LENGTHS.items() if k != name)
    return (
        f"**Map length: {name}, {low} to {high} open directions** (the config's `directions_length`; "
        f"{others}).{odd} Directions set aside (below the floor, killed, done) are listed as well and do not "
        "count. The dossier's directions part says how to reach the length without padding: fewer, with "
        "what is missing named, beats a filler direction."
    )


#: Where a pack ships the spec of the upstream look (dossier:directions) and survey (upstream-survey).
UPSTREAM_SPEC = "knowledge/upstream-search.yaml"


def upstream_spec(campaign=None) -> Path | None:
    """The pack's upstream search spec, its own or the base's it extends; None when it ships none. Without one there
    is no upstream look: the search sends the directions' op and kernel terms to GitHub under the operator's login,
    so a pack opts in for a model whose names may be searched."""
    find = getattr(getattr(campaign, "pack", None), "find", None)
    return find(UPSTREAM_SPEC) if callable(find) else None


def upstream_text(campaign=None) -> str:
    """What a map chapter's brief says of the upstream look; ``""`` when the pack ships no spec, so it is off."""
    spec = upstream_spec(campaign)
    return (
        f"**The upstream look is on:** the pack's spec is `{spec}`, the `--spec` of the directions part's "
        '"Then look upstream".'
        if spec
        else ""
    )


def _lane_text(campaign=None) -> str:
    """What the map's chapters are told of a kernel lane (arbor/stretch/ ``lane_text``), after the map's length;
    ``""`` when no lane runs."""
    from arbor import stretch

    said = stretch.lane_text(campaign)
    return " " + said if said else ""


# ── parsing what the agent wrote ──────────────────────────────────────────────


@dataclass
class Parsed:
    closes: list[dict] = field(default_factory=list)  # DIRECTION entries, in order
    new_map: list[dict] | None = None  # the last valid DIRECTIONS list
    source: str = ""
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Close:
    """How a direction is closed: its status, why, and the evidence it cites."""

    status: str
    why: str
    evidence: dict


@dataclass(frozen=True)
class Run:
    """The run a map is kept for: the campaign, its state, and the session's folder."""

    campaign: object
    state: object
    root: object
