# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stretch: group.

A part of ``arbor.stretch``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import time
from arbor import directions

from arbor.stretch.modes import (
    EVERY,
    GROUP,
    GROUP_STAGES,
    IDLE_TURNS,
    ITERATIONS,
    RECORD,
    Run,
    TURNS,
    _ACTIVE,
    _CONFIG_ATTR,
    _DONE,
    _LESSONS_ATTR,
    _MINUTE_S,
    _READS_ATTR,
    count,
    mode,
)
from arbor.stretch.queue import _ready, forge_on, group_size, has_bar, past_s3, turn_item, view

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.stretch")


def _grouped(state, rewrite: dict, items: list[dict], root=None) -> bool:
    """Whether a rewrite takes its turns in a group: its next item is a stage before the tree, and, for one a forge
    does, the forge still does it (``stages.forge_does``; ``root``: the session, for a fork's carried forge
    directory). A rewrite whose stage went back to the agent designs a kernel: it takes a
    stretch of its own, as without a forge. So does one past S3, which keeps the lane until it is judged."""
    from arbor import stages

    item = turn_item(rewrite, items)
    if item is None or item["stage"] not in GROUP_STAGES:
        return False
    return item["stage"] not in stages.FORGED_STAGES or stages.forge_does(state, root, item["id"], view(rewrite, items))


def _members(run: Run, doc: dict, found: list, nxt: int) -> list[tuple[dict, list[dict]]]:
    """The group's rewrites, with their items, in the group's order. A rewrite leaves it when it is no longer
    ``_grouped`` (judged, killed, past S3, or its stage is the agent's). With fewer than two left the group ends,
    and a new one is formed from the ready rewrites, up to ``group_size``, when there are two. [] with none: a
    single rewrite takes the lane as it always did. The record on the campaign's map is kept as it stands."""
    campaign, state, root = run.campaign, run.state, run.root
    by_id = {d["id"]: (d, items) for d, items in found}
    record = dict(doc.get(RECORD) or {})
    grp = dict(record.get(GROUP) or {})
    ids = [i for i in grp.get("rewrites") or [] if i in by_id and _grouped(state, *by_id[i], root)]
    if len(ids) < 2:
        ids = [d["id"] for d, items in found if _grouped(state, d, items, root)][: group_size(campaign, state)]
        if len(ids) < 2:
            if GROUP in record:
                del record[GROUP]
                doc[RECORD] = record
            return []
        grp = {"rewrites": ids, "formed": nxt, "turned": []}
    else:
        grp.update(rewrites=ids, turned=[i for i in grp.get("turned") or [] if i in ids])
    record[GROUP] = grp
    doc[RECORD] = record
    return [by_id[i] for i in ids]


def _next(campaign, state, root, doc: dict, nxt: int) -> tuple[dict | None, bool, int | None, bool]:
    """The rewrite the next stretch is on, whether it starts now, its iteration limit (None: none), and whether
    it is a group's turn.

    Without a forge, and with a single rewrite: the first ready one, due as ``_due`` says. With a forge and two
    ready rewrites or more before S3, they form a group that takes those stages together, a round at a time: each
    member one turn, a stretch of one iteration, the next member's due at once. So a round's first forged stage is
    one wave for every member whose next item is a forged stage (``wave_peers``), and each later turn reads its
    pinned result. In a round the turns that are not a forge's go first, so a member a stage behind has passed its
    reference stage when the wave forms. A round opens when a member's stretch is due (``_due``): the group's
    first in the round the plans were written, and each later one at once while a member gets on (``keeps_lane``),
    so the wave follows the reference stages and its read follows the wave. When no member has closed an item in
    its last ``IDLE_TURNS`` turns the round waits the cadence, and the increments run. A
    started rewrite outside the group (past S3, or with a stage that is the agent's) goes first, as it always did."""
    found = _ready(campaign, root, doc)
    if not found:
        return None, False, None, False
    first, first_items = found[0]
    members = _members(Run(campaign, state, root), doc, found, nxt) if forge_on(campaign, state) else []
    inside = {d["id"] for d, _items in members}
    if not members or (first["id"] not in inside and first.get("lane_state")):
        return (first, *_due(campaign, state, doc, first, first_items), False)
    grp = doc[RECORD][GROUP]
    waiting = [d for d, _items in members if d["id"] not in grp["turned"]]
    opening = not grp["turned"] or not waiting
    if not waiting:
        grp["turned"], waiting = [], [d for d, _items in members]
    # The turns that are not a forge's go first: a reference stage's turn is minutes and a forge is hours. A member
    # that is a stage behind has then passed its reference stage when the round's first forged turn forms the
    # wave, which takes it along (``wave_peers``). In the group's order otherwise.
    from arbor import stages

    items_of = {d["id"]: items for d, items in members}
    waiting.sort(key=lambda d: (turn_item(d, items_of[d["id"]]) or {}).get("stage") in stages.FORGED_STAGES)
    rewrite = waiting[0]
    owed = bool((doc.get(RECORD) or {}).get("owed"))
    # A round opens when any member's stretch is due: one that closes nothing must not hold the others back, and
    # when none gets on the round waits the cadence.
    due = True if owed or not opening else any(_due(campaign, state, doc, d, items_of[d["id"]])[0] for d in waiting)
    return rewrite, due, 1, True


def forge_waits(run: Run, doc: dict, rewrite: dict | None = None, lane: dict | None = None) -> str | None:
    """Why the lane's next turn waits for the next job, or None. It is a forge (a forged stage's item with nothing
    pinned to read, which the forge still does), a forge does not fit before the host's time bound by the estimate
    of its kind, an ordinary iteration does, and the campaign's map has an increment open. Started all the same, the
    job would end with hours unused, at every wave: Arbor starts no iteration whose estimate ends after the bound.
    ``rewrite``: the one a stretch would start on; ``lane``: a stretch in progress. ``doc``: the campaign's map."""
    from arbor import component, stages

    campaign, state, root = run.campaign, run.state, run.root
    try:
        if not forge_on(campaign, state) or directions.exhausted(doc):
            return None
        if lane is not None:
            item = stages.next_item(lane)
            attempts = None
            entries = lane.get("directions")
        else:
            found = {d["id"]: items for d, items in _ready(campaign, root, doc)}
            item = turn_item(rewrite, found[rewrite["id"]])
            attempts = (item or {}).get("attempts")
            entries = view(rewrite, found[rewrite["id"]])
        # A stage the agent does itself is a turn, not a forge: one the forge gave up, and, in a fork, one whose
        # forge directory was carried from the parent. Taken for a forge, it waited for a job long enough for one.
        if (
            not item
            or item.get("stage") not in stages.FORGED_STAGES
            or not stages.forge_does(state, root, item["id"], entries)
        ):
            return None
        if stages.forge_pinned(root, item["id"], attempts):
            return None
        from arbor import forge

        reads = getattr(forge, _READS_ATTR, None)
        if reads and reads(getattr(campaign, _CONFIG_ATTR, None) or {}, root, item):
            return None
        bound, name = component.bound_of(root)
        if bound is None:
            return None
        left = bound - time.time() - component.DEADLINE_MARGIN_S
        a_forge = component.estimate(
            getattr(state, _LESSONS_ATTR, []), component.FORGE_KIND, getattr(campaign, _CONFIG_ATTR, None)
        )[0]
        a_turn = component.estimate(getattr(state, _LESSONS_ATTR, []), component.ITERATION_KIND)[0]
        if a_turn <= left < a_forge:
            return (
                f"{item['id']} is a forge of about {a_forge / _MINUTE_S:.0f} min, and {left / _MINUTE_S:.0f} min are left "
                f"before the {'hand-off time' if name == component.HANDOFF else 'deadline'}: it waits for the "
                f"next job, and the increments run"
            )
    except Exception:  # a rule that cannot be read holds nothing back
        _logger.debug("the rule that holds a forge for the next job was not read", exc_info=True)
        return None
    return None


def next_forge(campaign, state, root, doc: dict, nxt: int) -> dict | None:
    """On the campaign's own map: the forged stage's item a forge would run for, were a stretch to start at
    iteration ``nxt`` (``begin``'s own conditions), or None. For the check that the next iteration fits
    (``component.next_kind``): a stretch starts with its iteration, after that check, so the map still shows the
    campaign's increments when it asks. None when no stretch is due, when the forge waits for the next job
    (``forge_waits``: the increments run), and when the turn only reads a result. Changes nothing: ``doc`` is
    copied. Never raises."""
    import copy

    from arbor import stages

    try:
        if (
            mode(campaign, state) != TURNS
            or not doc
            or doc.get("phase") != _ACTIVE
            or directions.is_lane(doc)
            or not forge_on(campaign, state)
            or not has_bar(state)
        ):
            return None
        from arbor.directions import revisit

        if revisit.armed(root, nxt):
            return None
        doc = copy.deepcopy(doc)
        rewrite, due, _limit, _turn = _next(campaign, state, root, doc, nxt)
        if rewrite is None or not due or forge_waits(Run(campaign, state, root), doc, rewrite=rewrite):
            return None
        found = {d["id"]: items for d, items in _ready(campaign, root, doc)}
        item = turn_item(rewrite, found[rewrite["id"]])
        if (
            not item
            or item["stage"] not in stages.FORGED_STAGES
            or not stages.forge_does(state, root, item["id"], view(rewrite, found[rewrite["id"]]))
        ):
            return None
        if stages.forge_pinned(root, item["id"], item.get("attempts")):
            return None
        from arbor import forge

        reads = getattr(forge, _READS_ATTR, None)
        if reads and reads(getattr(campaign, _CONFIG_ATTR, None) or {}, root, item):
            return None
        return item
    except Exception:  # an estimate's kind is not worth a crash
        _logger.debug("the next item's forge was not told for an estimate", exc_info=True)
        return None


def _forge_reads():
    """The forge's own test of whether a call would only read its rewrite's earlier result (arbor/forge.py
    ``reads``); None where no forge is there."""
    try:
        from arbor import forge

        return getattr(forge, _READS_ATTR, None)
    except ImportError:
        return None


def _peer_item(state, root, entries: list[dict], grp: dict, rid: str) -> dict | None:
    """The next item of the group's other rewrite ``rid``, when the wave may forge it ahead: a forged stage's, which
    the forge still does, and not one whose own forged turn ran in this round (it is among the group's ``turned``).
    None otherwise."""
    from arbor import stages

    item = stages.next_item({"directions": entries})
    # Not one whose stage is the agent's: the forge gave it up, or a fork carried its forge directory from the
    # parent, where no forge starts.
    if not item or item["stage"] not in stages.FORGED_STAGES or not stages.forge_does(state, root, item["id"], entries):
        return None
    if rid in (grp.get("turned") or []) and (
        item["stage"] != stages.FORGED_STAGES[0] or stages.forge_tried(state, item["id"])
    ):
        return None  # its turn in this round was a forge's own: it is not forged twice in a round
    return item


def _peer_card(item: dict, entries: list[dict], task) -> dict:
    """What a forge is given of a peer's item: the item with its plan's gate and its ``forge_task``."""
    from arbor import stages

    spec = item["spec"]
    # With the rewrite's first SNR bar, as its own turn's forge is given it (arbor/stages/ ``rewrite_snr_db``).
    carried = stages.rewrite_snr_db([e.get("spec") for e in entries if isinstance(e.get("spec"), dict)])
    return {
        "id": item["id"],
        "stage": item["stage"],
        "after": item["after"],
        "title": spec.get("title"),
        **{k: spec[k] for k in ("gate", "stop", "attempts") if spec.get(k) is not None},
        **({} if carried is None else {"rewrite_snr_db": carried}),
        "forge_task": task,
    }


def wave_peers(campaign, state, root, lane: dict, config: dict | None = None) -> list[dict]:
    """For a group's turn at a forged stage: the items the same wave forges ahead, one for each of the group's
    other rewrites whose next item is a forged stage's with nothing pinned to read. A member whose turn in this
    round is still to come is one; so is a member that has had its turn, when that turn was its reference stage's:
    its next item is the first forged stage and no forge has been run for it. It passed minutes ago, and left out
    it would forge alone a round later, for a forge's hours. A member whose own forged turn ran in this round is
    not taken again. One whose call would only read its rewrite's earlier result (arbor/forge.py ``reads``) is
    left to its own turn: it needs no card ahead of time. Each is what a forge is given: the item with its plan's
    gate and its ``forge_task``. [] outside a group's turn."""
    from arbor import stages

    will_read = _forge_reads()
    config = config if config is not None else (getattr(campaign, _CONFIG_ATTR, None) or {})
    parked = (lane or {}).get("parked") or {}
    if not parked.get("turn"):
        return []
    doc = parked.get("map") or {}
    grp = (doc.get(RECORD) or {}).get(GROUP) or {}
    by_id = {d["id"]: (d, items) for d, items in _ready(campaign, root, doc)}
    out = []
    for rid in grp.get("rewrites") or []:
        if rid == parked.get("rewrite") or rid not in by_id:
            continue
        entries = view(*by_id[rid])
        item = _peer_item(state, root, entries, grp, rid)
        if item is None:
            continue
        task = stages.forge_task(entries, root)
        if task is None or stages.forge_pinned(root, item["id"], item["attempts"]):
            continue
        if will_read and will_read(config, root, item):
            continue
        out.append(_peer_card(item, entries, task))
    return out


def keeps_lane(campaign, state, rewrite: dict, items: list[dict] | None) -> bool:
    """With a forge on, whether a rewrite the lane has started is due at once, whatever ``kernel_lane_every`` says.

    Paced, a forged rewrite waited the cadence three times: before its wave, before the read of what the forge left,
    and before its tree stage: three cadences of increments between a reference stage and a kernel in the tree, two
    of them with the forged kernel finished and unread. A forge is hours on the campaign's cards, and what it left is
    worth nothing until it is read and served, so its rewrite goes on at once: the reference stages to the wave, the
    wave to its read, the read to the tree. The increments wait meanwhile, and the round end and the map's update
    with them.

    Only while it gets on. A rewrite whose last ``IDLE_TURNS`` lane iterations closed no item (``lane_state.idle``,
    counted at each stretch's end) is paced by the cadence until one closes. An item stays open when a turn declares
    no stage, when its pass is refused, and when it fails with no ``attempts`` on the item, and each of those can
    repeat: with no bound, a started rewrite that closed nothing took every iteration of the run.

    The cadence also paces a rewrite whose stage went back to the agent (the forge gave it up, ``_grouped``): that
    one designs a kernel over many turns, as without a forge. A rewrite's first turn is not the cadence's
    (``_due``): it is due in the round its plan was written."""
    from arbor import stages

    state_of = rewrite.get("lane_state") or {}
    if not state_of or not forge_on(campaign, state):
        return False
    if int(state_of.get("idle") or 0) >= IDLE_TURNS:
        return False
    entries = list((state_of.get("directions") or {}).values())
    if past_s3(entries):
        return True
    if items is None:
        return False
    if _grouped(state, rewrite, items, getattr(campaign, "session_root", None)):
        return True
    # A plan with no S3 (a forged S2, then the tree stage or the A/B): what the forge left is as unread and
    # unserved there, and the stage after it is no more the agent's to design.
    item = turn_item(rewrite, items)
    return (
        item is not None
        and item["stage"] not in GROUP_STAGES
        and any(
            isinstance(e, dict) and e.get("stage") in stages.FORGED_STAGES and e.get("status") == _DONE for e in entries
        )
    )


def _due(campaign, state, doc: dict, rewrite: dict, items: list[dict] | None = None) -> tuple[bool, int | None]:
    """Whether a stretch on ``rewrite`` starts now, and its iteration limit (None: none). ``items``: its plan's,
    for the forge's rule (``keeps_lane``)."""
    record = doc.get(RECORD) or {}
    if record.get("owed"):
        return True, None
    limit = count(ITERATIONS, campaign, state)
    if past_s3(((rewrite.get("lane_state") or {}).get("directions") or {}).values()):
        limit = None  # past S3: until its items are judged
    if not rewrite.get("lane_state"):
        return True, limit  # the round the plan was written in: its first item is its census
    if keeps_lane(campaign, state, rewrite, items):
        return True, limit  # a forge's rewrite, once started, is not paced
    last = record.get("last_end")
    since = state.iteration - int(last) if isinstance(last, int) else count(EVERY, campaign, state)
    return since >= count(EVERY, campaign, state), limit
