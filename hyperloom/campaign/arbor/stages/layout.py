# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stages: the lane's literals, the kinds of a plan's items, and what a settlement travels with.

A part of ``arbor.stages``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path


# The entry's name, as before the module was a package: a part's own would be another logger.
_logger = logging.getLogger("arbor.stages")

#: An item's results, as the harness and an agent's declaration say them (RESULTS).
_PASS = "pass"
_FAIL = "fail"
_STOP = "stop"
#: The verdict of a served switch's check.
_SWITCH_PASSED = "pass"
#: Statuses a plan's item or a direction closes with.
_KILLED = "killed"
_BELOW_FLOOR = "below_floor"
_DONE = "done"
#: Two of the lanes (directions.LANES).
_KERNEL_PLAN = "kernel-plan"
_UPSTREAM = "upstream"
#: A direction's kind, and the lane of the same word.
_INCREMENT = "increment"
_INCREMENT_LANE = "increment"
#: Intents a stage's iteration books under.
_LEARN = "LEARN"
_FIX = "FIX"
_WIN = "WIN"
#: The decision of a kept iteration's row.
_KEEP = "KEEP"
#: The keys of an item's gate and stop rules.
_REFERENCE = "reference"
_TOLERANCE_PCT = "tolerance_pct"
_MIN = "min"
_MAX = "max"
_BELOW = "below"
_ABOVE = "above"
#: A ratio as a percentage.
_PERCENT = 100
#: The policy's word for a forge that starts by itself.
_FORGE_AUTO = "auto"
#: The lane's state when a search of the knowledge packages is owed.
_LOOKUPS_OWED = "owed"
#: What a line shows for an attempt that declared nothing.
_UNDECLARED = "verdict"
#: Attributes of a campaign and of a state, read where either may be absent.
_CONFIG_ATTR = "config"
_LESSONS_ATTR = "lessons"
_SESSION_ROOT_ATTR = "session_root"
#: How a plan's bytes are decoded, and what stands in where they are not UTF-8.
_UTF8 = "utf-8"
_REPLACE = "replace"

FILE = "stages.json"
PLAN_COPY = "lane_plan.md"
VERSION = 1
RESULTS = (_PASS, _FAIL, _STOP)
STOP_STATUSES = (_KILLED, _BELOW_FLOOR)
# An artifact outside its iteration's directory and older than the iteration's
# start is stale. The slack covers the start's rounding (0.1 s in session.json)
# and the clocks of a container's node and the NFS server that stamps the file.
MTIME_SLACK_S = 2.0

ITEM_RE = re.compile(r"^[a-z0-9]+(?:[-_.][a-z0-9]+)*$")
# Upper case only: "Items:" and "Stage:" are ordinary words in a plan and a DONE line.
_ITEMS_HEAD = re.compile(r"(?m)^[ \t>*_`#-]*ITEMS[*_`]*[ \t]*:[*_`]*")
_STAGE_HEAD = re.compile(r"(?m)^[ \t>*_`#-]*STAGE[*_`]*[ \t]*:[*_`]*")

# Intents from the most lenient to the strictest (arbor/measure/intents.py): a
# stage is declared by its own intent or a stricter one.
_RANK = {"LEARN": 0, "FIX-CORRECTNESS": 1, "FIX-STABILITY": 1, "FIX": 2, "WIN": 3}


@dataclass(frozen=True)
class Kind:
    """One stage kind, the complete rule for it, as arbor/measure/intents.py keeps intents.

    ``intent``  the most lenient intent that may declare it.
    ``keep``    the declaring iteration's verdict must be KEEP.
    ``booked``  closed by the harness from a booked KEEP whose DONE line cites the item.
    ``flags``   flags every pass sets true, whatever the plan's gate says.
    ``points``  a pass reports a table (``measured.points``) of at least this many points.
    ``upstream``  a pass names the commit it ports (``measured.upstream_commit``).
    ``learn``   a measuring stage: the LEARN cap is waived while it is the next item.
    ``switched``  the harness served the KEEP's switches on and every check passed
                (arbor/measure/switches.py; the row's ``switches``).
    ``lookup``  the stage builds a design: in a lane that owes lookups, its first declaration cites a search of the
                knowledge packages (arbor/knowledge/owed.py).
    """

    name: str
    title: str
    lane: str
    intent: str
    done_when: str
    keep: bool = False
    booked: bool = False
    flags: tuple[str, ...] = ()
    points: int = 0
    upstream: bool = False
    learn: bool = False
    switched: bool = False
    lookup: bool = False


REGISTRY: tuple[Kind, ...] = (
    Kind(
        "S1",
        "Reference",
        _KERNEL_PLAN,
        _LEARN,
        "the region's time now, at the served shapes, within the plan's tolerance of the in-situ profile",
        learn=True,
    ),
    Kind(
        "S2",
        "Correct",
        _KERNEL_PLAN,
        _LEARN,
        "the new kernel matches the replaced path over the served shapes and edges, with a negative control that fires",
        flags=("negative_control_fired",),
        learn=True,
        lookup=True,
    ),
    Kind(
        "S3",
        "Fast",
        _KERNEL_PLAN,
        _LEARN,
        "graph-captured time at the served shapes takes the plan's share of the gap",
        learn=True,
    ),
    Kind(
        "S4",
        "In tree",
        _KERNEL_PLAN,
        _FIX,
        "behind a switch that defaults off, declared with SWITCH: the iteration KEEPs, and the "
        "harness, serving it on, finds dispatch on every rank, zero JIT in serving and the "
        "accuracy gate passed",
        keep=True,
        switched=True,
    ),
    Kind(
        "S5",
        "A/B",
        _KERNEL_PLAN,
        _WIN,
        "the campaign's own gate: a booked KEEP whose DONE line cites the item",
        booked=True,
    ),
    Kind(
        "ARM",
        "Arm",
        "architectural",
        _LEARN,
        "one layout measured at every point of the plan's table",
        points=2,
        learn=True,
    ),
    Kind(
        "FRONTIER",
        "Frontier",
        "architectural",
        _FIX,
        "the layout that dominates the table lands, and the iteration KEEPs",
        keep=True,
    ),
    Kind(
        "PORT",
        "Port",
        _UPSTREAM,
        _FIX,
        "the upstream change is in the tree with its commit named, and the iteration KEEPs",
        keep=True,
        upstream=True,
        lookup=True,
    ),
    Kind(
        "CORRECT",
        "Correct",
        _UPSTREAM,
        _LEARN,
        "the port matches the path it replaces, with a negative control that fires",
        flags=("negative_control_fired",),
        learn=True,
    ),
    Kind(
        "AB",
        "A/B",
        _UPSTREAM,
        _WIN,
        "the campaign's own gate: a booked KEEP whose DONE line cites the item",
        booked=True,
    ),
)
KINDS: dict[str, Kind] = {k.name: k for k in REGISTRY}


@dataclass(frozen=True)
class _Lane:
    """Where a declaration is settled: the session's folder, the lane's map and its stage records, the plan's
    items, the campaign and its state, and whether the campaign serves a model."""

    root: Path
    doc: dict
    st: dict
    items: dict
    campaign: object = None
    state: object = None
    served: bool = True


#: The stages a kernel lane's forge does (arbor/forge.py), and the one whose turn is told where it left the kernel.
FORGED_STAGES, WIRED_STAGE = ("S2", "S3"), "S4"
#: In stages.json: the lane's S2 and S3 are a forge's (``"auto"``), written when the lane starts.
FORGE_KEY = "forge"
#: With a forge, the cases a reference stage's driver times at least, the suffix of the key it declares its in-situ
#: reading under, and the tolerance between the two when the gate states none.
FORGE_CASES, IN_SITU, IN_SITU_TOLERANCE_PCT = 2, "_in_situ", 10
#: How many forges of one item may leave nothing to judge before the agent does that stage itself.
FORGE_TRIES = 2


#: In a forge's report: each case's speedup, as flat keys with the case's name after the dot. ``_total`` is
#: against the reference stage's kernel, on an attempt that started from an earlier attempt's kernel.
CASE_SPEEDUP, CASE_SPEEDUP_TOTAL = "case_speedup.", "case_speedup_total."
