# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stretch: run.

A part of ``arbor.stretch``, which gives every name here back; import from there.
"""

from __future__ import annotations

import hashlib
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path
from arbor import directions
from arbor.directions import OPEN

from arbor.stretch.modes import (
    COUNTERS,
    GROUP,
    KEEP_RESETS,
    LANE_KIND,
    RECORD,
    Run,
    TURNS,
    _ACTIVE,
    _Asked,
    _BELOW_FLOOR,
    _DONE,
    _Ended,
    _KEEP,
    _LESSONS_ATTR,
    _PLAN_STATUS,
    _SESSION_FILE,
    mode,
)
from arbor.stretch.queue import (
    _closed_count,
    _judged,
    _ready,
    campaign_map,
    forge_on,
    found_path,
    has_bar,
    owes_lookups,
    past_s3,
    plan_file,
    ready,
    running,
)
from arbor.stretch.group import _next, forge_waits

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.stretch")


def takes_over(campaign, state, root, doc: dict) -> bool:
    """For a new map with no open increment: whether the kernel lane carries a ready rewrite out before any fresh
    start (``directions._no_increment``). Not while the session has no bar (``has_bar``): no stretch would start,
    and the map's own step must not wait for one."""
    return (
        mode(campaign, state) == TURNS
        and not directions.is_lane(doc)
        and has_bar(state)
        and ready(campaign, root, doc) is not None
    )


def begin(campaign, state, root, doc: dict, nxt: int) -> bool:
    """Start a stretch at iteration ``nxt`` when one is due on the campaign's active map ``doc``; True when the
    session's map is now the stretch's lane. Never raises: a stretch that cannot start leaves the map as it is."""
    try:
        if mode(campaign, state) != TURNS or doc.get("phase") != _ACTIVE:
            return False
        # A stretch parks a campaign's own map. A map that is itself a lane has none to park: a dealt worker's is
        # its order's lane (it is a process of its own, which the master's ``dealing`` never reaches), and so is a
        # lane's own session. Its config says the lane is off (arbor/slots/); this holds without it.
        if directions.is_lane(doc):
            return False
        from arbor.directions import revisit

        if revisit.armed(root, nxt):
            return False  # the revisit's iteration runs on the campaign's map
        if not has_bar(state):
            # The lane's verdicts are against the kept tree's bar, and this session has none yet.
            if _ready(campaign, root, doc):
                print(
                    "[arbor] kernel lane: no stretch starts: the session has no bar yet (its root was not "
                    "measured), and a kernel kept now would be kept as the baseline, against nothing. The "
                    "campaign's first measured iteration sets the bar",
                    file=sys.stderr,
                )
            return False
        rewrite, due, limit, turn = _next(campaign, state, root, doc, nxt)
        if rewrite is None or not due:
            return False
        waits = forge_waits(Run(campaign, state, root), doc, rewrite=rewrite)
        if waits:
            print(f"[arbor] kernel lane: no stretch starts: {waits}", file=sys.stderr)
            return False
        if turn:
            doc[RECORD][GROUP]["turned"].append(rewrite["id"])
        _start(Run(campaign, state, Path(root)), doc, _Asked(rewrite, nxt, limit, turn))
        return True
    except Exception as exc:  # the campaign goes on with its increments
        _logger.debug("a stretch could not start", exc_info=True)
        print(
            f"[arbor] kernel lane: a stretch could not start ({exc}); the campaign goes on as it was", file=sys.stderr
        )
        return False


def _lane_items(rewrite: dict, items: list[dict], nxt: int, round_no: int) -> tuple[list, dict, dict]:
    """The lane's entries, stage records and specs for the plan's ``items``, for a stretch that starts at
    iteration ``nxt``: an item a stretch has judged stands as it was judged, and one whose entry in the plan is as
    it was keeps what the stretches before settled and tried."""
    from arbor import stages

    did = rewrite["id"]
    before = rewrite.get("lane_state") or {}
    lane_dirs, records, specs = [], {}, {}
    for it in items:
        iid = f"{did}.{it['id']}"
        # An update only adds: an item a stretch has judged stands as it was judged, entry and verdict, whatever
        # the new plan writes into it.
        if _judged(before, iid) and before["specs"][iid] != it:
            print(
                f"[arbor] kernel lane: the plan's entry for {iid} has changed since it was judged "
                f"({before['directions'][iid].get('status')}); it stands as it was judged (an update only adds)",
                file=sys.stderr,
            )
            it = before["specs"][iid]
        specs[iid] = it
        entry = {
            "id": iid,
            "kind": "rewrite",
            "title": it["title"] or f"{it['stage']} {stages.KINDS[it['stage']].title}",
            "stage": it["stage"],
            "after": [f"{did}.{a}" for a in it["after"]],
            "tier": rewrite.get("tier") or "kernel",
            "status": OPEN,
            "why": "",
            "added_at": nxt,
            "closed_at": None,
            **directions.first_seen(iid, nxt, round_no, list((before.get("directions") or {}).values())),
            "worked": [],
            "keeps": [],
            "flagged": False,
        }
        record = {"stage": it["stage"], "status": OPEN, "attempts": []}
        # An item whose entry in the plan is as it was keeps what the stretches before settled and tried.
        if (before.get("specs") or {}).get(iid) == it:
            entry.update(
                {
                    k: v
                    for k, v in ((before.get("directions") or {}).get(iid) or {}).items()
                    if k in ("status", "why", "evidence", "closed_at", "worked", "keeps", "wall_s", "flagged")
                }
            )
            record = (before.get("stages") or {}).get(iid) or record
        lane_dirs.append(entry)
        records[iid] = record
    return lane_dirs, records, specs


def _parked(state, asked: _Asked, held: dict) -> dict:
    """What a stretch parks while it runs, in the order the map holds it: the campaign's map, the rewrite and the
    stretch asked for, the campaign's pace (``held``: the map, the counters, the plan's specs and the time, which
    the caller read) and its tier."""
    return {
        "map": held["map"],
        "rewrite": asked.rewrite["id"],
        "started": asked.nxt,
        "limit": asked.limit,
        "turn": asked.turn,
        "counters": held["counters"],
        "tier": getattr(state, "tier", None),
        "tier_key": getattr(state, "map_tier_key", ""),
        "specs": held["specs"],
        "ts": held["ts"],
    }


def _stage_records(run: Run, pinned: dict, records: dict) -> dict:
    """The stage records a stretch starts with: the plan as the lane pinned it (``pinned``: the lane's own note of
    it), each item's record, and what the lane owes."""
    from arbor import stages
    from arbor.knowledge import owed as lookups

    return {
        "version": stages.VERSION,
        "plan": {"path": stages.PLAN_COPY, "sha256": pinned["plan_sha256"], "source": pinned["source"]},
        "items": records,
        "pending": [],
        **({lookups.KEY: lookups.OWED} if owes_lookups(run.campaign, run.state) else {}),
        **({stages.FORGE_KEY: "auto"} if forge_on(run.campaign, run.state) else {}),
    }


def _start(run: Run, doc: dict, asked: _Asked) -> None:
    from arbor import profile_gate, stages

    campaign, state, root = run.campaign, run.state, run.root
    rewrite, nxt, limit, turn = asked.rewrite, asked.nxt, asked.limit, asked.turn
    did = rewrite["id"]
    data = plan_file(campaign, root, rewrite).read_bytes()
    items, errs = stages.parse_items(data.decode("utf-8", errors="replace"))
    if errs or not items:
        raise ValueError(f"{rewrite.get('plan')}: " + "; ".join(errs or ["no items"]))
    sha = hashlib.sha256(data).hexdigest()
    round_no = int(doc.get("map_round") or 1)
    lane_dirs, records, specs = _lane_items(rewrite, items, nxt, round_no)
    now = time.time()
    counters = {name: getattr(state, name, 0) for name in COUNTERS}
    lane = directions.new_doc()
    parked = {"map": doc, "counters": counters, "specs": specs, "ts": now}
    lane.update(
        scope="lane",
        phase=_ACTIVE,
        map_round=round_no,
        round_started=nxt,
        round_started_ts=now,
        phase_started_ts=now,
        lane={
            "run": None,
            "round": round_no,
            "lane": did,
            "direction": did,
            "kind": LANE_KIND,
            "plan": stages.PLAN_COPY,
            "plan_sha256": sha,
            "source": str(plan_file(campaign, root, rewrite)),
        },
        directions=lane_dirs,
        parked=_parked(state, asked, parked),
    )
    lane["profile_gate"] = profile_gate.lane_note("seeded")
    # The plan and the stage records first, the map last: the swap is the map's one atomic write, and a kill before
    # it leaves the campaign's map in place with two files nothing reads.
    (root / stages.PLAN_COPY).write_bytes(data)
    stages.save(root, _stage_records(run, lane["lane"], records))
    directions.save(root, lane)
    left = sum(1 for d in lane_dirs if d["status"] == OPEN)
    said = (
        "its turn of the group's round"
        if turn
        else f"up to {limit} iterations"
        if limit
        else "until its items are judged"
    )
    state.apply_map_round(
        round_no,
        "kernel-lane",
        f"the kernel lane takes {did} from iteration {nxt}, {said}: {left} of {len(lane_dirs)} items open",
    )
    state.save(root / _SESSION_FILE)
    print(
        f"[arbor] kernel lane: a stretch on {did} starts at iteration {nxt} ({said}; {left} of {len(lane_dirs)} "
        f"items open); the campaign's map is parked"
        + ("; the lane owes knowledge lookups" if owes_lookups(campaign, state) else ""),
        file=sys.stderr,
    )


def _why_over(state, root: Path, lane: dict, result: str | None) -> str | None:
    """Why the stretch ends before the next iteration, or None when it goes on."""
    parked = lane["parked"]
    if result == "hand_back" or directions.exhausted(lane):
        return "every item has its verdict"
    ran = state.iteration - int(parked["started"]) + 1
    if parked.get("turn") and ran >= 1:
        return "its turn of the group's round is run"
    if parked.get("limit") and ran >= parked["limit"]:
        if not past_s3(lane.get("directions")):
            return f"its {parked['limit']} iterations are run"
        if ran == parked["limit"]:
            print(
                f"[arbor] kernel lane: the rewrite is past S3, so the stretch goes on past its "
                f"{parked['limit']} iterations, until its items are judged",
                file=sys.stderr,
            )
    from arbor.directions import revisit

    if revisit.armed(root, state.iteration + 1):
        return "a revisit is armed for the next iteration, which runs on the campaign's map"
    return None


def step(campaign, state, root, lane: dict) -> dict | None:
    """Before an iteration while a stretch runs: settle what the last one declared, as a lane does, and end the
    stretch when it is over. The campaign's map when the stretch ended (it is the session's map again, and the caller
    moves it on); None when the next iteration is the stretch's."""
    root = Path(root)
    lost = _files_lost(campaign, root, lane)
    if lost:
        return _end(Run(campaign, state, root), lane, lost)
    with directions.lane_hands_back():
        result = directions._advance_lane(campaign, state, root, lane)
    why = _why_over(state, root, lane, result)
    if why is None:
        waits = forge_waits(Run(campaign, state, root), lane["parked"]["map"], lane=lane)
        if waits is None:
            return None
        # A stretch whose first turn has not run gives it back: the turn is due again as it was.
        unrun = state.iteration < int(lane["parked"]["started"])
        return _end(Run(campaign, state, root), lane, f"its next turn waits: {waits}", unrun=unrun)
    return _end(Run(campaign, state, root), lane, why)


def _files_lost(campaign, root: Path, lane: dict) -> str | None:
    """A stretch's two files beside its map, checked before it goes on: the pinned plan and the stage records. They
    are written before the swap and removed after it, so they are there unless the session was put back to a point
    inside a stretch (a checkpoint keeps the map, and the plan's copy went when that stretch ended). The plan is
    pinned again from the dossier when its file there is still the one the lane pinned; else, and without stage
    records, the stretch ends: its items' verdicts are in the lane's map, and the next stretch starts from them.
    Why the stretch cannot go on, or None."""
    from arbor import stages

    want = (lane.get("lane") or {}).get("plan_sha256")
    copy = root / stages.PLAN_COPY
    try:
        have = hashlib.sha256(copy.read_bytes()).hexdigest() if copy.is_file() else None
    except OSError:
        have = None
    if have != want:
        source = Path(str((lane.get("lane") or {}).get("source") or ""))
        try:
            data = source.read_bytes() if source.is_file() else None
        except OSError:
            data = None
        if data is None or hashlib.sha256(data).hexdigest() != want:
            return "its pinned plan is gone, and the dossier's plan is no longer the one it pinned"
        copy.write_bytes(data)
        print(
            f"[arbor] kernel lane: the stretch's pinned plan was not in the session; pinned again from {source}",
            file=sys.stderr,
        )
    try:
        if stages.load(root) is None:
            return "its stage records are gone"
    except Exception:  # what cannot be read is said as its own reason
        _logger.debug("the stretch's stage records were not read", exc_info=True)
        return "its stage records cannot be read"
    return None


def _settled(lane: dict) -> tuple[str, str]:
    """The rewrite's status and why, from the lane's items."""
    from arbor import stages

    items = lane.get("directions") or []
    open_ = [d for d in items if d.get("status") == OPEN]
    done = [d for d in items if d.get("status") == _DONE]
    if open_:
        nxt = stages.next_item(lane) or open_[0]
        return _PLAN_STATUS, f"{len(done)} of {len(items)} items done; the next is {nxt['id']} ({nxt.get('stage')})"
    return _judged_whole(items, done)


def _judged_whole(items: list, done: list) -> tuple[str, str]:
    """The status and why of a rewrite whose items are all judged: done, read under the bar, or killed."""
    from arbor import stages

    booked = [d for d in done if stages.KINDS[d["stage"]].booked]
    killed = next((d for d in items if d.get("status") not in (_DONE, OPEN)), None)
    if booked or killed is None:
        return _DONE, f"every item judged ({len(done)} of {len(items)} done)" + (
            f"; kept at {', '.join(d['id'] for d in booked)}" if booked else ""
        )
    # Any item, not the first that is not done: a plan may hold two designs, and one killed before the other's
    # booked stage read under the bar must not decide by its place in the plan.
    under = next(
        (d for d in items if d.get("status") == _BELOW_FLOOR and (d.get("evidence") or {}).get("under_bar")), None
    )
    if under is not None:
        # Its booked stage served a faster kernel under the campaign's bar (arbor/stages/ ``under_bar``): the
        # rewrite's measured ceiling is under the gate. Not killed: it is kept for the sub-floor bundle.
        return _BELOW_FLOOR, (
            f"{under['id']} ({under.get('stage')}) read under the bar: {str(under.get('why') or '')[:300]}"
        )
    return "killed", (
        f"{killed['id']} ({killed.get('stage')}) was {killed.get('status')}: {str(killed.get('why') or '')[:300]}"
    )


def _join_bundle(run: Run, lane: dict, did: str, ended: int) -> str:
    """A rewrite that closed ``below_floor`` on its booked stage joins the campaign's sub-floor bundle
    (arbor/directions/subfloor.py), where the campaign keeps one (``subfloor_bundle_pct``): the mean of its served readings
    above the kept tree's, and what ships, its kernel in the tree behind the switch its tree stage kept. A mean
    inside the noise band the readings were taken against stays out: it is not a gain the campaign measured, and
    a bundle that adds it up would be due on noise. So does one whose rows named no band. What happened, for the
    rewrite's ``why``. Never raises."""
    campaign, state, root = run.campaign, run.state, run.root
    try:
        from arbor.directions import subfloor

        item = next((d for d in lane.get("directions") or [] if (d.get("evidence") or {}).get("under_bar")), None)
        if item is None:
            return ""
        if subfloor.bundle_pct(campaign, state) <= 0:
            return "the campaign keeps no sub-floor bundle, so it ends here"
        readings = [float(x) for x in item["evidence"]["under_bar"]]
        speed = round(sum(readings) / len(readings), 3)
        band = item["evidence"].get("band_pct")
        if not isinstance(band, (int, float)) or isinstance(band, bool):
            # Could not compare is not compared and passed: only a reading shown to be outside the noise joins.
            return (
                f"its readings named no noise band, so its mean, {speed:+.2f} %, is not shown to be outside "
                f"one and it stays out of the sub-floor bundle"
            )
        if speed <= band:
            return (
                f"its mean reading, {speed:+.2f} %, is inside the {band:g} % noise band, so it stays out of the "
                f"sub-floor bundle: not a gain the campaign measured"
            )
        iterations = [i for i in (item["evidence"].get("iterations") or []) if isinstance(i, int)]
        ships = _ships(state, lane, did, item, iterations)
        basis = (
            f"served {len(readings)} time(s) by the kernel lane ({item['id']}): "
            + ", ".join(f"{r:+.2f} %" for r in readings)
            + ("; one sample" if len(readings) == 1 else "")
        )
        measured = subfloor.Measured(
            did, speed, ships, basis=basis, iterations=iterations, readings=readings, band_pct=float(band)
        )
        if not subfloor.join(root, campaign, state, measured, ended):
            return f"{did} is in the sub-floor bundle already"
        return f"{did} joined the sub-floor bundle at {speed:+.2f} % ({ships})"
    except Exception as exc:  # the stretch ends either way; the map says below_floor
        _logger.debug("a rewrite could not join the sub-floor bundle", exc_info=True)
        print(f"[arbor] kernel lane: {did} could not join the sub-floor bundle ({exc})", file=sys.stderr)
        return f"it could not be filed in the sub-floor bundle ({str(exc)[:200]})"


def _kept_in_tree(lane: dict) -> list[int]:
    """The iterations at which the lane's tree stage kept the rewrite's kernel, in order."""
    tree = [d for d in lane.get("directions") or [] if d.get("status") == _DONE and d.get("stage") == "S4"]
    return sorted({i for d in tree for i in ((d.get("evidence") or {}).get("iterations") or [])})


def _switches_at(state, iteration: int) -> list[str]:
    """The names of the switches the row of ``iteration`` kept, in order; none when its row names none."""
    row = next(
        (
            r
            for r in reversed(getattr(state, _LESSONS_ATTR, None) or [])
            if isinstance(r, dict) and r.get("iteration") == iteration and isinstance(r.get("switches"), dict)
        ),
        None,
    )
    return sorted(((row or {}).get("switches") or {}).get("switches") or {})


def _ships(state, lane: dict, did: str, item: dict, iterations: list[int]) -> str:
    """What a bundle would serve of the rewrite: its kernel in the tree behind the switch its tree stage kept,
    named when the stage's row names it; for a plan with no tree stage, the booked stage's own change, which the
    gate took out again."""
    kept = _kept_in_tree(lane)
    if not kept:
        at = ", ".join(map(str, iterations)) or "its attempts"
        return (
            f"the change of {item['id']}, reverted at iteration {at}: no tree stage kept its kernel, so it is "
            f"applied again to be served"
        )
    names = _switches_at(state, kept[-1])
    switch = (" " + ", ".join(f"`{n}`" for n in names)) if names else ""
    return (
        f"the kernel of {did}, in the tree behind its switch{switch} since iteration {kept[-1]}: serve it "
        f"with the switch on"
    )


def second_sample(root, of: int, outcome: dict) -> str | None:
    """A revisit closed iteration ``of`` (arbor/directions/revisit.py ``close``): where that iteration was one of the served
    readings a rewrite joined the sub-floor bundle on, its entry follows the second sample. What was done, or None
    when it concerns no entry. Never raises.

    A reading close under the bar is ``inconclusive`` as well as ``under_bar``: the gate books its REVERT and
    queues the change for a second sample. The lane's booked stage counts that REVERT at once, so a rewrite can
    join the bundle on a sample the gate says settles nothing. When the second sample comes:

    - **it KEEPs:** the change is in the kept tree. The entry closes ``kept`` (it is no longer the bundle's to
      serve, and no longer counts toward the bundle being due), and the rewrite is ``done`` on the campaign's map.
    - **it REVERTs:** the two samples' mean replaces that iteration's reading, and the entry's figure is the mean
      of its readings again. Inside the noise band, or not above the kept tree's, the entry closes ``out``."""
    try:
        import json

        from arbor.directions import subfloor

        root = Path(root)
        at = outcome.get("iteration")
        state = json.loads((root / _SESSION_FILE).read_text())
        row = next(
            (
                r
                for r in reversed(state.get("lessons") or [])
                if isinstance(r, dict) and r.get("iteration") == at and r.get("decision") in (_KEEP, "REVERT")
            ),
            None,
        )
        if row is None:
            return None  # the second sample was not measured: the entry stands as it is
        kept = row.get("decision") == _KEEP
        mean = (row.get("samples") or {}).get("mean_delta_pct")
        did, said = subfloor.second_sample(root, of, kept, mean, at)
        if did is None:
            return None
        if kept:
            doc, _ = directions.load(root)
            rewrite = next(
                (
                    d
                    for d in (campaign_map(doc) if doc else {}).get("directions") or []
                    if d.get("id") == did and d.get("status") == _BELOW_FLOOR
                ),
                None,
            )
            if rewrite is not None:
                rewrite.update(
                    status=_DONE,
                    closed_at=at,
                    why=f"kept at its second sample (iteration {at}, the revisit of iteration {of}): "
                    f"{str(rewrite.get('why') or '')[:300]}",
                )
                directions.save(root, doc)
        print(f"[arbor] kernel lane: {said}", file=sys.stderr)
        return said
    except Exception as exc:  # bookkeeping after a verdict: the verdict stands
        _logger.debug("a second sample was not carried to the sub-floor bundle", exc_info=True)
        print(
            f"[arbor] kernel lane: iteration {of}'s second sample was not carried to the sub-floor bundle ({exc})",
            file=sys.stderr,
        )
        return None


def _write_found(root: Path, did: str, lane_state: dict, end: _Ended) -> None:
    """What the lane has found for a rewrite so far, as a file of the session: each item's stage, verdict, why,
    evidence and attempts. ``stages.json`` is the stretch's own and goes with it; this stays, for the map's update
    to read and for a person. Never raises."""
    import json

    try:
        items = [
            {
                "id": iid,
                "stage": d.get("stage"),
                "status": d.get("status"),
                "why": d.get("why", ""),
                "evidence": d.get("evidence"),
                "closed_at": d.get("closed_at"),
                "attempts": ((lane_state.get("stages") or {}).get(iid) or {}).get("attempts") or [],
            }
            for iid, d in (lane_state.get("directions") or {}).items()
        ]
        path = found_path(root, did)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".tmp")
        part.write_text(
            json.dumps(
                {
                    "rewrite": did,
                    "status": end.status,
                    "why": end.said,
                    "plan_sha256": lane_state.get("plan_sha256"),
                    "stretches": lane_state.get("stretches"),
                    "last_stretch": {"from": end.started, "to": end.ended},
                    "items": items,
                },
                indent=1,
            )
            + "\n"
        )
        part.replace(path)
    except Exception as exc:  # the map holds the same
        _logger.debug("what the lane found was not written", exc_info=True)
        print(f"[arbor] kernel lane: what the lane found for {did} could not be written ({exc})", file=sys.stderr)


def _kept_between(state, started: int, ended: int) -> list[int]:
    """The iterations from ``started`` to ``ended`` whose row booked a KEEP, in order."""
    rows = [
        row
        for row in state.lessons or []
        if isinstance(row, dict) and isinstance(row.get("iteration"), int) and started <= row["iteration"] <= ended
    ]
    return sorted({row["iteration"] for row in rows if str(row.get("decision") or "").upper() == _KEEP})


def _close_rewrite(run: Run, lane: dict, rewrite: dict, end: _Ended) -> str:
    """At a stretch's end the rewrite on the campaign's map takes what the lane found: its ``lane_state``, its
    KEEPs, its status once every item is judged (one that read under the bar joins the sub-floor bundle), and the
    file of what was found. The rewrite's why, with what the bundle said."""
    from arbor import stages

    parked, did, said = lane["parked"], lane["parked"]["rewrite"], end.said
    try:
        st = stages.load(run.root) or {}
    except Exception:  # the items' verdicts are in the lane map either way
        _logger.debug("the stage records were not read at a stretch's end", exc_info=True)
        st = {}
    before = rewrite.get("lane_state") or {}
    # The lane's iterations in a row that closed no item of this rewrite (``keeps_lane``'s bound): a stretch
    # that closed one starts the count again, one that ran and closed none adds its iterations.
    closed = _closed_count(lane.get("directions")) > _closed_count((before.get("directions") or {}).values())
    idle = 0 if closed else int(before.get("idle") or 0) + (0 if end.unrun else max(1, end.ended - end.started + 1))
    rewrite["lane_state"] = {
        "plan_sha256": (lane.get("lane") or {}).get("plan_sha256"),
        "specs": parked.get("specs") or {},
        "directions": {d["id"]: d for d in lane.get("directions") or []},
        "stages": st.get("items") or {},
        "stretches": int(before.get("stretches") or 0) + (0 if end.unrun else 1),
        "idle": idle,
    }
    rewrite["keeps"] = sorted({*(rewrite.get("keeps") or []), *end.kept})
    if end.status == _BELOW_FLOOR:
        joined = _join_bundle(run, lane, did, end.ended)
        said += f"; {joined}" if joined else ""
    if end.status != _PLAN_STATUS:
        rewrite.update(status=end.status, why=said, closed_at=end.ended)
    _write_found(run.root, did, rewrite["lane_state"], replace(end, said=said))
    return said


def _record_end(doc: dict, did: str, ended: int, unrun: bool) -> None:
    """The lane's record on the campaign's map after a stretch: its last end and its count; after one of which no
    iteration ran, the group's member has its turn still to come."""
    record = dict(doc.get(RECORD) or {})
    if unrun:
        turned = (record.get(GROUP) or {}).get("turned") or []
        if did in turned:
            turned.remove(did)
    else:
        record.update(last_end=ended, count=int(record.get("count") or 0) + 1)
    doc[RECORD] = record


def _pace_back(state, parked: dict, kept: list[int]) -> None:
    """The campaign's pace is its own: a stretch's LEARNs book nothing and must not push it toward a tier change or
    a map stop. A booked KEEP resets what a booked KEEP resets."""
    for name, value in (parked.get("counters") or {}).items():
        setattr(state, name, 0 if kept and name in KEEP_RESETS else value)
    if parked.get("tier") is not None:
        state.tier = parked["tier"]
    state.map_tier_key = parked.get("tier_key") or ""


def _end(run: Run, lane: dict, why: str, unrun: bool = False) -> dict:
    """End the stretch and put the campaign's map back. ``unrun``: no iteration of it ran (its forge waits for the
    next job), so it is no stretch of the lane's count, the lane is due as it was, and a group's member has its turn
    still to come."""
    from arbor import stages

    state, root = run.state, run.root
    parked = lane["parked"]
    doc, did = parked["map"], parked["rewrite"]
    rewrite = next((d for d in doc.get("directions") or [] if d.get("id") == did), None)
    status, said = _settled(lane)
    started, ended = int(parked["started"]), state.iteration
    kept = _kept_between(state, started, ended)
    if rewrite is not None:
        said = _close_rewrite(run, lane, rewrite, _Ended(status, said, started, ended, tuple(kept), unrun))
    _record_end(doc, did, ended, unrun)
    events = [
        {
            "iteration": ended,
            "ok": True,
            "id": did,
            "status": status,
            "note": f"the kernel lane's stretch ended ({why}): {said}",
        }
    ]
    doc["events"] = ((doc.get("events") or []) + events)[-30:]
    _pace_back(state, parked, kept)
    # Three writes, in an order a kill between any two leaves right. The pace and the tier first: killed after it,
    # the map is still the stretch's, and the next start ends the stretch again and puts the same values back. Then
    # the map, whose write is the swap. Then the round's note: killed before it, only the note is missing. The lane's
    # two files go last: nothing reads them without a lane map.
    state.save(root / _SESSION_FILE)
    directions.save(root, doc)
    state.apply_map_round(
        int(doc.get("map_round") or 1),
        "kernel-lane",
        f"the kernel lane's stretch on {did} ended after iterations {started} to {ended} ({why}): {said}",
    )
    state.save(root / _SESSION_FILE)
    for name in (stages.FILE, stages.PLAN_COPY):
        (root / name).unlink(missing_ok=True)
    print(
        f"[arbor] kernel lane: the stretch on {did} ended ({why}): {said}; the campaign's map is back", file=sys.stderr
    )
    return doc


def owe(doc: dict, source: str) -> None:
    """Note on the campaign's map what its no-increment step would have done (``directions._no_increment``'s
    ``source``), while the lane carries a ready rewrite out first."""
    record = dict(doc.get(RECORD) or {})
    record["owed"] = source
    doc[RECORD] = record


def settle_owed(campaign, state, root, doc: dict, nxt: int) -> str | None:
    """What a map with no open increment owed, done now that no planned rewrite is ready: ``fresh``, ``rewrite``
    or ``stop`` as ``directions._no_increment`` says; None when nothing is owed, a direction is open, or a rewrite
    is still ready (its stretch waits for a revisit, say)."""
    record = doc.get(RECORD) or {}
    if not record.get("owed") or doc.get("phase") != _ACTIVE or not directions.exhausted(doc):
        return None
    if mode(campaign, state) == TURNS and ready(campaign, root, doc) is not None:
        return None
    source = record.pop("owed")
    doc[RECORD] = record
    return directions._no_increment(Run(campaign, state, root), doc, source, nxt)


def summary(doc: dict | None) -> str:
    """One line for a log or a status: the stretch in progress, or ""."""
    if not running(doc):
        return ""
    parked = doc["parked"]
    left = sum(1 for d in doc.get("directions") or [] if d.get("status") == OPEN)
    return (
        f"a kernel stretch on {parked.get('rewrite')} since iteration {parked.get('started')}"
        + (f", up to {parked['limit']} iterations" if parked.get("limit") else "")
        + f"; {left} items open"
    )


def describe(doc: dict | None) -> dict:
    """For a record: ``{}`` or the stretch in progress as data."""
    if not running(doc):
        return {}
    parked = doc["parked"]
    return {"rewrite": parked.get("rewrite"), "started": parked.get("started"), "limit": parked.get("limit")}
