# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stretch: queue.

A part of ``arbor.stretch``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
from pathlib import Path
from arbor import directions
from arbor.directions import OPEN

from arbor.stretch.modes import (
    AT_ONCE,
    EVERY,
    FOUND_DIR,
    IDLE_TURNS,
    ITERATIONS,
    KNOB,
    OFF,
    PACED,
    TURNS,
    UNTIL_JUDGED,
    _BY_CONFIG,
    _BY_PACK,
    _CONFIG_ATTR,
    _DONE,
    _MINUTE_S,
    _PLAN_STATUS,
    _SESSION_FILE,
    _forge_mode,
    config_mode,
    count,
    mode,
    pack_off,
)

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.stretch")


def says(campaign, root=None, deals: bool | None = None) -> tuple[str, str | None]:
    """The lane's verdict for this run in one line, for a start's log, and a warning when the session's map holds
    planned rewrites that no lane will start (None with none, or with no session or map yet).

    A campaign whose plans never started read, in its first minutes, exactly like one whose lane was about to
    take them: a start said something only where a pack's lane did not apply. Campaigns were run with the lane
    off and their dossiers went on writing plans, which nothing in the log called dead weight."""
    off = pack_off(campaign, deals)
    if not off and mode(campaign) == TURNS:
        forge = _forge_mode(campaign)
        return (
            f"kernel lane: on, asked for by the {_BY_CONFIG if config_mode(campaign) == TURNS else _BY_PACK} "
            f"(`{KNOB}: {TURNS}`): after every {count(EVERY, campaign)} iterations on increments, up to "
            f"{count(ITERATIONS, campaign)} go to a ready rewrite; past S3 a stretch runs until its items are "
            f"judged"
            + (
                ""
                if forge == OFF
                else f"; a forge does its S2 and S3 (`kernel_forge: {forge}`), and "
                f"a rewrite it has started keeps the lane while it gets on: its rounds follow at "
                f"once, until {IDLE_TURNS} of its turns in a row close no item"
            )
        ), None
    turn_on = f'`"policy": {{"{KNOB}": "{TURNS}"}}` in the config'
    if off:
        line = off
    elif config_mode(campaign) == OFF:
        line = f"kernel lane: off, as the config's policy says (`{KNOB}: {OFF}`)"
    else:
        line = f"kernel lane: off: neither the config's policy nor the pack asks for one ({turn_on} turns it on)"
    warning = None
    if root is not None:
        try:
            doc = directions.load(root)[0]
            ready = ready_items(campaign, root, doc) if doc else None
        except Exception:  # a start's line is not held back by a map that does not read
            _logger.debug("the map was not read for the lane's line at a start", exc_info=True)
            ready = None
        if ready and ready["plans"]:
            warning = (
                f"the map holds {ready['plans']} planned rewrite(s) with {ready['items']} staged item(s), "
                f"and no kernel lane runs: nothing starts them in this run. {turn_on} starts them, where "
                f"the campaign owns its KEEPs and its master does not deal its map"
            )
    return line, warning


def lane_text(campaign, state=None) -> str:
    """What the map's chapters are told when a kernel lane will carry kernel plans out: ``""`` with the knob off.
    Said beside the map's length (``directions.length_text``), in the program and in a run skill's brief.

    Left to a brief that names only the map's length, a campaign writes its kernel plans as a side product: a few,
    re-priced at every update, never extended, with small levers opened as directions of their own inside a plan's
    region. A lane needs staged work ahead of it."""
    if mode(campaign, state) != TURNS:
        return ""
    each, every = count(ITERATIONS, campaign, state), count(EVERY, campaign, state)
    return (
        f"**A kernel lane runs in this campaign** (`{KNOB}: {TURNS}`): after every {every} iterations on "
        f"increments, up to {each} go to a planned rewrite, each judged by its plan's own stage gates and not "
        "by the campaign's bar; a rewrite with a design past S3 keeps the lane until its items are judged. "
        "Plan for it:\n"
        f"  - **Keep staged work ready:** at least {2 * each} items not yet judged, across at least two rewrites "
        "whose kernel plan is written and whose `## Items` block parses (`python3 -m arbor.stages check "
        "<plan>`), so that a plan stopped at its first stage does not leave the lane idle. If the evidence "
        "supports fewer, say which region is missing a plan and why.\n"
        "  - **Price each candidate region against its floor** in the measured parts (its launches and time a "
        "step, its bytes against the measured stream rate), so a plan's S1 starts from a number.\n"
        "  - **A small lever inside a ready plan's region is an item of that plan,** not an increment of its "
        "own: an increment there is measured against the campaign's bar alone and takes the region from "
        "the plan.\n"
        f"  - **At an update, read what the lane found** (`<session>/{FOUND_DIR}/<rewrite id>.json`, written at "
        "every stretch's end: the rewrite's status and why, and each item's stage, verdict, evidence and "
        "attempts): re-price from them, extend a plan that passed a stage, and write the next plan when one "
        "was killed."
        + (
            f"\n  - **A forge writes the kernels here** (`kernel_forge: auto`), and the lane takes up to "
            f"{group_size(campaign, state)} ready rewrites together through their first three stages, one forge "
            "a card. So several rewrites, each with a reference stage the lane can run, go further than one "
            "deep plan: a rewrite planned alone is forged alone. Once the lane has started a rewrite it goes on "
            f"with it at once while its items close: the increments, the round end and this update wait while a "
            f"forged rewrite is on its way to the tree. The {every} iterations pace a rewrite whose stage went "
            f"back to the agent, and one whose last {IDLE_TURNS} turns closed no item."
            if forge_on(campaign, state)
            else ""
        )
    )


def running(doc: dict | None) -> bool:
    """Whether ``doc`` is a stretch's lane map: a lane with the campaign's map parked in it."""
    return directions.is_lane(doc) and isinstance(doc.get("parked"), dict)


def campaign_map(doc: dict | None) -> dict | None:
    """The campaign's own map: ``doc`` itself, or the one parked in it while a stretch runs."""
    return doc["parked"]["map"] if running(doc) else doc


def _dossier(campaign, root) -> Path:
    from arbor import chapters

    arbor_root = Path(__file__).resolve().parent.parent.parent
    return Path(chapters.places(campaign, root, arbor_root)["dossier"])


def plan_file(campaign, root, direction: dict) -> Path | None:
    """The plan a direction names, in the dossier; None when it names none."""
    plan = str(direction.get("plan") or "").strip()
    if not plan:
        return None
    return Path(plan) if Path(plan).is_absolute() else _dossier(campaign, root) / plan


def _judged(before: dict, iid: str) -> bool:
    """Whether a stretch before settled the item ``iid`` (done, or killed). A judged item stands as it was judged,
    whatever a round's update has since written into its entry: an update only adds. It adds an item after a
    judged one where what that one measured no longer holds; changing the judged one has no effect."""
    return ((before.get("directions") or {}).get(iid) or {}).get("status", OPEN) != OPEN and iid in (
        before.get("specs") or {}
    )


def _left(rewrite: dict, items: list[dict]) -> int:
    """How many of the plan's items no stretch has judged yet."""
    before = rewrite.get("lane_state") or {}
    return sum(1 for it in items if not _judged(before, f"{rewrite['id']}.{it['id']}"))


def owes_lookups(campaign, state=None) -> bool:
    """Whether a stretch's lane owes knowledge lookups (arbor/knowledge/owed.py): a search cited before a design
    is built, and after a stage has failed twice. The config's ``knowledge.lookups`` decides where it says
    (``"owed"``, or ``"off"``); else the lane owes them where the campaign's turns have the search
    (``knowledge:search`` among the iterate chapter's skills), unless the run turns owed skills off
    (``"skills_owed": false``). Left to itself an agent in a lane does not search: a campaign with the search
    loaded ran its lane's stages without one call."""
    from arbor.lifecycle import owed as skills_owed
    from arbor.knowledge import owed

    config = getattr(campaign, _CONFIG_ATTR, None) or {}
    said = str((config.get("knowledge") or {}).get(owed.KEY) or "").strip().lower()
    if said:
        return said == owed.OWED
    if skills_owed.off(config):
        return False
    try:
        from arbor import lifecycle
        from arbor.lifecycle import makeup

        return makeup.SEARCH in (lifecycle.turn_skills(campaign, state)[1] or [])
    except Exception:  # a lane without owed lookups runs as it always did
        _logger.debug("whether the lane's turns owe lookups was not read", exc_info=True)
        return False


def forge_on(campaign, state=None) -> bool:
    """Whether the lane's S2 and S3 are a forge's (arbor/forge.py, the policy's ``kernel_forge``)."""
    try:
        from arbor import forge

        return bool(forge.wanted(campaign, state))
    except Exception:  # without the forge the lane runs as it always did
        _logger.debug("whether the lane's stages are a forge's was not read", exc_info=True)
        return False


def group_size(campaign, state=None) -> int:
    """How many rewrites a group holds at most: one a card (a wave forges one a card), and no more than a
    stretch's iterations, since a round gives each a turn."""
    from arbor import component

    cards = len(component.gpu_list((getattr(campaign, _CONFIG_ATTR, None) or {}).get("gpu_ids")) or [])
    return max(1, min(cards or 1, count(ITERATIONS, campaign, state)))


def view(rewrite: dict, items: list[dict]) -> list[dict]:
    """A rewrite's items as its lane would hold them at a stretch's start: each with its id, stage and ``after``,
    the verdict and evidence the stretches before left (``_start``'s rule: an update only adds), and its ``spec``."""
    did, before = rewrite["id"], rewrite.get("lane_state") or {}
    out = []
    for it in items:
        iid = f"{did}.{it['id']}"
        if _judged(before, iid):
            it = before["specs"][iid]
        left = ((before.get("directions") or {}).get(iid) or {}) if (before.get("specs") or {}).get(iid) == it else {}
        out.append(
            {
                "id": iid,
                "stage": it["stage"],
                "after": [f"{did}.{a}" for a in it["after"]],
                "status": left.get("status", OPEN),
                "evidence": left.get("evidence"),
                "closed_at": left.get("closed_at"),
                "spec": it,
                "attempts": (((before.get("stages") or {}).get(iid) or {}).get("attempts") or []) if left else [],
            }
        )
    return out


def turn_item(rewrite: dict, items: list[dict]) -> dict | None:
    """The item a rewrite's next turn is on (``stages.next_item`` over ``view``)."""
    from arbor import stages

    return stages.next_item({"directions": view(rewrite, items)})


def _ready(campaign, root, doc: dict) -> list[tuple[dict, list[dict]]]:
    """Every planned rewrite a stretch can carry out, with its plan's items: the ones a stretch has already worked
    on first, the fewest items left first, then the rest; by rank within each."""
    from arbor import stages

    planned = [d for d in doc.get("directions") or [] if d.get("kind") == "rewrite" and d.get("status") == _PLAN_STATUS]
    planned.sort(key=lambda d: d["rank"] if isinstance(d.get("rank"), int) else 999)
    out = []
    for d in planned:
        path = plan_file(campaign, root, d)
        try:
            if path is None or not path.is_file():
                continue
            items, errs = stages.parse_items(path.read_text(errors="replace"))
        except OSError:
            continue
        if items and not errs:
            out.append((d, items))
    # Stable, so rank orders the rewrites that are level: every one not started, and started ones with as much left.
    out.sort(key=lambda found: (0, _left(*found)) if found[0].get("lane_state") else (1, 0))
    return out


def ready(campaign, root, doc: dict) -> dict | None:
    """The planned rewrite the next stretch carries out: kind ``rewrite``, closed ``plan``, its plan in the dossier
    with an ``ITEMS`` block that parses. One a stretch has started before one not started, the fewest items left
    first; else by rank, as a rewrite round picks one. None when there is none."""
    found = _ready(campaign, root, doc)
    return found[0][0] if found else None


def ready_items(campaign, root, doc: dict | None) -> dict:
    """How much staged work the lane has ready on the campaign's map: ``{"plans": n, "items": open items across
    them, "wanted": two stretches' worth}``. An item a stretch already judged, whose entry in the plan is as it was,
    is not open. For a map's brief and its check: a lane with less than ``wanted`` runs dry within two turns."""
    doc = campaign_map(doc) or {}
    found = _ready(campaign, root, doc)
    left = sum(_left(rewrite, items) for rewrite, items in found)
    return {"plans": len(found), "items": left, "wanted": 2 * count(ITERATIONS, campaign)}


def plan(campaign, root=None, deals: bool | None = None) -> dict | None:
    """The lane as a campaign's plan states it before a start (``bounds.kernel_lane``): None with the knob off;
    else its share (``iterations`` of the lane after every ``every`` on increments, for a rewrite that has not
    passed S3; ``past_s3`` says what holds after: ``until_judged``), whether a forge does its S2 and S3
    (``forge``: ``off`` or ``auto``; with one, ``group``, how many rewrites take those stages together, and
    ``wave_minutes``, a forge's bound, during which the group's cards are the forge's, and
    ``forge_iteration_minutes``, the estimate of an iteration that carries a forge, for this config and what the
    session has measured: ``component.estimate`` of the forge's kind), who asked for it
    (``asked_by``: the ``config`` or the ``pack``), and ``ready``, the staged work on the session's map now
    (``ready_items``), None when the session has no map yet; and ``started``, what holds for a rewrite the lane
    has started: ``at_once`` with a forge (its next round, and its stretch once the forge's stages are behind it,
    do not wait ``every`` iterations while its items close, ``keeps_lane``), ``paced`` without one, where
    ``every`` paces every stretch that is not in progress. A pack's
    lane that does not apply to this run
    (``pack_off``) is said too, as ``{"mode": "off", "asked_by": "pack", "why": ...}``: the pack asked, and a
    reader of the plan sees why nothing will run."""
    why = pack_off(campaign, deals)
    if why or mode(campaign) != TURNS:
        return {"mode": OFF, "asked_by": _BY_PACK, "why": why} if why else None
    doc = directions.load(root)[0] if root else None
    out = {
        "mode": TURNS,
        "asked_by": _BY_CONFIG if config_mode(campaign) == TURNS else _BY_PACK,
        "iterations": count(ITERATIONS, campaign),
        "every": count(EVERY, campaign),
        "past_s3": UNTIL_JUDGED,
        "forge": _forge_mode(campaign),
        "ready": ready_items(campaign, root, doc) if doc else None,
    }
    out["started"] = PACED if out["forge"] == OFF else AT_ONCE
    if out["forge"] != OFF:
        # With a forge the cards leave the campaign for a wave: a reader of the plan sees how many rewrites a group
        # takes together, and how long a wave may be.
        from arbor import component, forge

        config = getattr(campaign, _CONFIG_ATTR, None) or {}
        try:
            from arbor.state import CampaignState

            rows = CampaignState.load(Path(root) / _SESSION_FILE).lessons if root else []
        except (OSError, ValueError):
            rows = []  # a session that has not started has measured nothing
        out.update(
            group=group_size(campaign),
            wave_minutes=forge.settings(config)["minutes"],
            forge_iteration_minutes=round(component.estimate(rows, component.FORGE_KIND, config)[0] / _MINUTE_S, 1),
        )
    return out


def past_s3(entries) -> bool:
    """Whether a rewrite has a design past its third stage: an S3 item of its lane is done. ``entries``: the lane's
    directions, a stretch's own or the ones a rewrite's record keeps.

    Such a rewrite's stretch has no limit: it runs until its items are judged. A kernel that is correct and fast
    alone has two stages left, the port behind a switch and the campaign's own A/B, and they are the ones that say
    whether it pays. Stopped after four iterations and resumed eight later, no rewrite of a long run reached its
    verdict; the ones that ran on did, in a stretch. Before S3 the limit stands: a design that may not work does not
    hold the campaign's increments back."""
    return any(isinstance(e, dict) and e.get("stage") == "S3" and e.get("status") == _DONE for e in entries or ())


def _closed_count(entries) -> int:
    """How many of a lane's items have their verdict: done, killed, under the floor."""
    return sum(1 for e in entries or () if isinstance(e, dict) and e.get("status") not in (None, OPEN))


def has_bar(state) -> bool:
    """Whether the session has a bar for a stretch's kept tree to be held to: a root's baseline, or a first measured
    iteration. With none, the gate keeps whatever is measured first as the baseline (arbor/measure/gate.py), with
    nothing to compare it to. A stretch that reached its tree stage then had its kernel kept, and its A/B item
    passed, without the kernel ever having been measured against the tree it replaced. That happens where the
    root was not measured: one process with no map set before the run, or a root that did not serve."""
    return getattr(state, "best_metric", None) is not None


def found_path(root, did: str) -> Path:
    """Where what the lane found for the rewrite ``did`` is kept between stretches."""
    return Path(root) / FOUND_DIR / f"{did}.json"
