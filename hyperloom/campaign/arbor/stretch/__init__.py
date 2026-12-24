# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A kernel stretch: a campaign carries out a planned rewrite's stages itself, a few iterations at a time.

A campaign writes kernel plans (a rewrite closed ``plan``), and the staged lane that carries one out (arbor/stages/)
ran only in a session a person seeded from a plan. A rewrite opened only when an update map and then a fresh start
both found no increment, which a fresh start nearly always does: plans were priced again at every update and never
started.

With the policy knob ``kernel_lane: turns`` the campaign takes turns. After every ``kernel_lane_every`` iterations
on its increments it gives ``kernel_lane_iterations`` to the top planned rewrite that is ready (its plan is in the
dossier and its ``ITEMS`` block parses): a stretch. A rewrite with a design past S3 keeps its stretch until its
items are judged (``past_s3``). A rewrite the lane has started goes before one it has not, the
one with the fewest items left first (``_ready``): a map's update ranks the rewrites again, and a rewrite one stage
from its verdict, its kernel in the tree behind a switch, otherwise waits behind every plan ranked above it.

With a forge for S2 and S3 (arbor/forge.py, ``kernel_forge: auto``) and two ready rewrites or more that are not past
S3, the lane takes them as a group (``_next``): a round gives each member one turn, a stretch of one iteration, the
next member's due at once, and the increments run between rounds. A forge is hours on one card, and a campaign has
several: the round's first forged turn forges every member whose next item is a forged stage in one wave, a card each
(``wave_peers``), and each later turn reads its pinned result. The turns that are not a forge's go first in a round,
so a member a stage behind passes its reference stage before the wave forms and is forged with the others. Past S3 a
rewrite takes the lane alone, as without a forge.

**With a forge, a rewrite the lane has started is not paced while it gets on** (``keeps_lane``). Its next round,
and its stretch once the forge's stages are behind it, are due at once. Paced, a forged rewrite waited
``kernel_lane_every`` iterations three times: before its wave, before the read of what the forge left, and before
its tree stage. A forge is hours on the campaign's cards, and its kernel is worth nothing until it is read and
served. The increments wait meanwhile, and with them the round end and the map's update, where new plans come from.
So it has a bound: a rewrite whose last ``IDLE_TURNS`` lane iterations closed no item is paced again, by the
cadence, until one closes (a turn that declared no stage, a pass that was refused, a forge whose kernel failed its
gate: each can repeat, and unbounded took every iteration of a run). So is a rewrite whose stage went back to the
agent (the forge gave it up), as without a forge. A rewrite's first turn was never the cadence's: it is due in
the round its plan was written.

A session holds one map, and everything a lane does hangs on that map's scope being ``lane`` (how an item closes,
where the plan is, the LEARN waiver, the stage gates). So a stretch swaps the session's map:

- **At its start** (``begin``) the campaign's map is parked inside a lane map (``parked``), and the lane map becomes
  ``directions.json``: the rewrite's items as ``stages.seed`` writes them, the plan pinned by its sha256, and
  ``stages.json`` beside it. A later stretch of the same rewrite starts from what the one before left: an item whose
  entry in the plan is unchanged keeps its verdict and its attempts. That holds across a map's update too: the
  update may write the rewrite a new plan file, and the map that replaces the old one keeps what the lane judged
  (``directions._start_set``). An update only adds: an item a stretch has judged (done, or killed) keeps its
  verdict whatever the new plan writes into its entry, and what the update adds after it is open.
- **What it owes:** the ``kernels`` and ``hardware`` skills in its first turn (their own metadata, arbor/lifecycle/owed.py),
  and knowledge lookups where the campaign's turns have the search (``owes_lookups``). With a forge the lookup
  before a design is the reference stage's: what it finds goes into the task the forge reads (``stages.builds``).
- **While it runs** nothing is new: the lane's close rule, the stage gates and the lane's section of the prompt run
  as they do in a lane's session.
- **At its end** (``step``) the parked map comes back, and the rewrite takes what the lane settled: ``done`` when
  every item is judged and a booked stage kept, ``killed`` when a stage killed the plan, else it stays ``plan`` with
  what the stretch left (``lane_state``) for the next one. A stretch hands back; it writes no ``LANE_CLOSED.json`` and
  no STOP.

One file holds both maps, so a checkpoint, a fork or a kill in the middle of a stretch has both, and a start finds a
stretch in progress by ``parked`` alone. The tree, the bar and the kept point are the session's, not the map's: a
stage's KEEP is a KEEP of the campaign.

What a stretch does not move: the campaign's pace counters and its tier are saved at its start and put back at its
end (a booked KEEP still resets what a booked KEEP resets); the unmeasured streak is not saved, since three NOT
MEASURED iterations in a row say the harness cannot measure, stretch or not. A revisit armed for the next iteration
ends the stretch first, so it runs on the campaign's map.

A new map that leaves no open increment while a rewrite is ready starts a stretch with no iteration limit, and
what the map would have done then (a fresh start after an update, the rewrite round after a fresh start) is owed
(``owe``): it happens when no ready rewrite is left (``settle_owed``).
"""

from __future__ import annotations

# The library names the module bound that the entry's own code does not use, bound as before:
# every name the module had, it still has, and a test reaches a library through it.
import hashlib as hashlib
import logging as logging
import sys as sys
import time as time
from dataclasses import dataclass as dataclass
from dataclasses import replace as replace
from pathlib import Path as Path
from arbor import directions as directions
from arbor.directions import OPEN as OPEN

# Every name of every part, given back by an import: `arbor.stretch.<name>` is the part's own object.
from arbor.stretch.modes import (
    _logger as _logger,
    _KERNEL_LANE as _KERNEL_LANE,
    _BY_CONFIG as _BY_CONFIG,
    _BY_PACK as _BY_PACK,
    _ACTIVE as _ACTIVE,
    _PLAN_STATUS as _PLAN_STATUS,
    _DONE as _DONE,
    _BELOW_FLOOR as _BELOW_FLOOR,
    _KEEP as _KEEP,
    _SESSION_FILE as _SESSION_FILE,
    _CONFIG_ATTR as _CONFIG_ATTR,
    _LESSONS_ATTR as _LESSONS_ATTR,
    _READS_ATTR as _READS_ATTR,
    _MINUTE_S as _MINUTE_S,
    KNOB as KNOB,
    ITERATIONS as ITERATIONS,
    EVERY as EVERY,
    OFF as OFF,
    TURNS as TURNS,
    MODES as MODES,
    DEFAULTS as DEFAULTS,
    RECORD as RECORD,
    COUNTERS as COUNTERS,
    KEEP_RESETS as KEEP_RESETS,
    LANE_KIND as LANE_KIND,
    FOUND_DIR as FOUND_DIR,
    _DEALS as _DEALS,
    Run as Run,
    _Ended as _Ended,
    _Asked as _Asked,
    dealing as dealing,
    _said as _said,
    config_mode as config_mode,
    pack_mode as pack_mode,
    mode as mode,
    pack_off as pack_off,
    count as count,
    refusal as refusal,
    GROUP as GROUP,
    GROUP_STAGES as GROUP_STAGES,
    _forge_mode as _forge_mode,
    UNTIL_JUDGED as UNTIL_JUDGED,
    AT_ONCE as AT_ONCE,
    PACED as PACED,
    IDLE_TURNS as IDLE_TURNS,
)
from arbor.stretch.queue import (
    says as says,
    lane_text as lane_text,
    running as running,
    campaign_map as campaign_map,
    _dossier as _dossier,
    plan_file as plan_file,
    _judged as _judged,
    _left as _left,
    owes_lookups as owes_lookups,
    forge_on as forge_on,
    group_size as group_size,
    view as view,
    turn_item as turn_item,
    _ready as _ready,
    ready as ready,
    ready_items as ready_items,
    plan as plan,
    past_s3 as past_s3,
    _closed_count as _closed_count,
    has_bar as has_bar,
    found_path as found_path,
)
from arbor.stretch.group import (
    _grouped as _grouped,
    _members as _members,
    _next as _next,
    forge_waits as forge_waits,
    next_forge as next_forge,
    _forge_reads as _forge_reads,
    _peer_item as _peer_item,
    _peer_card as _peer_card,
    wave_peers as wave_peers,
    keeps_lane as keeps_lane,
    _due as _due,
)
from arbor.stretch.run import (
    takes_over as takes_over,
    begin as begin,
    _lane_items as _lane_items,
    _parked as _parked,
    _stage_records as _stage_records,
    _start as _start,
    _why_over as _why_over,
    step as step,
    _files_lost as _files_lost,
    _settled as _settled,
    _judged_whole as _judged_whole,
    _join_bundle as _join_bundle,
    _kept_in_tree as _kept_in_tree,
    _switches_at as _switches_at,
    _ships as _ships,
    second_sample as second_sample,
    _write_found as _write_found,
    _kept_between as _kept_between,
    _close_rewrite as _close_rewrite,
    _record_end as _record_end,
    _pace_back as _pace_back,
    _end as _end,
    owe as owe,
    settle_owed as settle_owed,
    summary as summary,
    describe as describe,
)
