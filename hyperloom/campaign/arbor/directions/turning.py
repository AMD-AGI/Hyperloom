# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Directions: what a start turns on: a held map, a round's end, the next rewrite, the stop.

A part of ``arbor.directions``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from arbor.directions.layout import (
    OPEN,
    ROUND_KEYS,
    Run,
    STOP_FILE,
    STOP_PREFIX,
    _ACTIVE,
    _BOOTSTRAP,
    _BY_MAP,
    _BY_TARGET,
    _FRESH,
    _NO_MAP,
    _PLAN_STATUS,
    _REWRITE,
    _REWRITE_ROUND,
    _STOP,
    _STOP_FILE,
    _UNMAPPED,
    _UNRANKED,
    _UPDATING,
    _VERIFYING,
)
from arbor.directions.mapfile import dur, enabled, exhausted, first_seen, is_lane, knob, load, save
from arbor.directions.booking import _counts, _round_evidence, _round_keeps

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.directions")


def _held(doc: dict) -> str | None:
    """Why the set map is waiting for a profile, as the gate last said it (shortened); None when no set map waits."""
    held = (doc.get("profile_gate") or {}).get("held") if doc.get("pending") else None
    return str(held)[:600] if held else None


def _held_too_long(campaign, state, doc: dict) -> str | None:
    """The stop's reason once a set map has waited ``map_profile_wait_iters`` passes for a profile of what is
    served: a campaign that never profiles stops for a person, and does not run on without its map. The pass count
    is the gate's (``profile_gate.hold``); a resumed campaign counts from zero."""
    held = _held(doc)
    if not held:
        return None
    limit = knob("map_profile_wait_iters", campaign, state)
    if int((doc.get("profile_gate") or {}).get("passes") or 0) <= limit:
        return None
    return (
        f"the set map waited {limit} iterations for a profile of what is served, and none counts. {held} Or "
        "opt out with `profile_before_map: false` and its reason"
    )


def _rerank_due(campaign, state, root, doc: dict) -> None:
    """Directions ranked without measured evidence are ranked again once a profile of the served config arrives
    inside the round (``profile_gate.arrived``): asked for once per profile, in the map's section, until no open
    direction is unmeasured."""
    if doc.get("phase") != _ACTIVE:
        return
    it = int(getattr(state, "iteration", 0) or 0)
    ids = [d["id"] for d in doc.get("directions") or [] if d.get("status") == OPEN and d.get("measured") is False]
    asked = doc.get("rerank") or {}
    if not ids:
        if asked and not asked.get("done_at"):
            doc["rerank"] = dict(asked, done_at=it)
        return
    from arbor import profile_gate

    name = profile_gate.arrived(campaign, state, root, doc)
    if name and asked.get("profile") != name:
        doc["rerank"] = {"profile": name, "since": it}
        note = f"profile {name} arrived: {len(ids)} unmeasured directions to rank again"
        doc["events"] = ((doc.get("events") or []) + [{"iteration": it, "ok": True, "note": note}])[-30:]
        print(f"[arbor] map: {note}", file=sys.stderr)


#: What a step of ``advance`` gives when the pass goes on to the next step.
_ON = object()


def _resume_stopped(doc: dict, state) -> None:
    """A map that was stopped, now that the operator removed the STOP: the phase it resumes, its count from zero."""
    # The driver exits on STOP, so reaching here means the operator removed it.
    # A map stopped for having nothing open resumes with a fresh start (an older
    # driver stopped straight after the update round).
    # One stopped for writing no map in time resumes that phase, its count from
    # zero, whatever the file holds (a fresh start after a hand edit, for one).
    stop = doc.get("stop") or {}
    reason = str(stop.get("reason") or "")
    empty = stop.get("kind") == "empty" or "no open increment" in reason
    no_map = stop.get("kind") == _NO_MAP or "produced no valid map" in reason
    doc["stop"] = None
    has_open = any(d.get("status") == OPEN for d in doc["directions"])
    if no_map:
        doc["phase"] = stop.get("phase") or (_FRESH if "fresh start" in reason else _UPDATING)
    else:
        doc["phase"] = _ACTIVE if has_open else (_FRESH if empty else _UPDATING)
    doc["phase_iters"] = 0
    doc["phase_started_ts"] = time.time()
    if (doc.get("profile_gate") or {}).get("held"):
        doc["profile_gate"]["passes"] = 0
    if doc["phase"] == _FRESH and not doc.get("history"):
        doc["history"] = [dict(x) for x in doc["directions"]]
    state.apply_map_round(doc["map_round"], "resumed", f"the operator removed the map STOP; {doc['phase']}")


def _after_verify(run: Run, doc: dict):
    """A map whose round end's A/B is awaited: "round_end" while one is pending; else the update round begins."""
    if doc["phase"] != _VERIFYING:
        return _ON
    state, root = run.state, run.root
    # A round end's A/B (arbor/launcher/rounds.py) runs before any iteration; the driver
    # runs it while one is pending. Without one (it was confirmed, or the
    # operator cleared it), the update round begins.
    from arbor.launcher import rounds

    if rounds.pending(root):
        save(root, doc)
        return "round_end"
    doc.update(phase=_UPDATING, phase_iters=0, phase_started_ts=time.time())
    state.apply_map_round(doc["map_round"], "verified", "no round-end A/B pending; the dossier update round begins")
    return _ON


def _lane_turn(run: Run, doc: dict, nxt: int):
    """The kernel lane's turn inside a round: None when a stretch begins, "stop" when what the lane owed stops the
    campaign."""
    if doc["phase"] != _ACTIVE:
        return _ON
    campaign, state, root = run.campaign, run.state, run.root
    # The kernel lane's turn (arbor/stretch/): a stretch on a ready planned rewrite, when one is due. With
    # none left, what a map with no open increment owed while the lane had work (a fresh start, or the
    # rewrite round after one) happens now.
    from arbor import stretch

    if stretch.begin(campaign, state, root, doc, nxt):
        return None
    if stretch.settle_owed(campaign, state, root, doc, nxt) == _STOP:
        return _STOP
    return _ON


def _round_over(run: Run, doc: dict, nxt: int):
    """A round whose every direction is closed: "revisit" while one is armed, a stop, "round_end" when the round's
    A/B runs first; else the update round begins."""
    if not (doc["phase"] == _ACTIVE and exhausted(doc)):
        return _ON
    campaign, state, root = run.campaign, run.state, run.root
    # A revisit the master armed (arbor/directions/revisit.py) runs first: the round closes after it.
    from arbor.directions import revisit

    if revisit.hold(root, nxt):
        save(root, doc)
        return "revisit"
    keeps, ran, stop = _close_round(doc, state)
    if stop:
        return _stop(state, root, doc, stop)
    from arbor.launcher import rounds

    if rounds.hook(campaign):
        # Unified with the target: an explored map ends the
        # round like a reached target does, with a same-node A/B first.
        doc.update(phase=_VERIFYING, phase_iters=0, phase_started_ts=time.time())
        save(root, doc)
        state.apply_map_round(
            doc["map_round"],
            "exhausted",
            f"map round {doc['map_round']} closed every direction ({keeps} KEEPs over "
            f"{ran} iterations); the round-end A/B runs, then the dossier update round",
        )
        rounds.request(
            root,
            state,
            _BY_MAP,
            f"map round {doc['map_round']} closed every direction ({keeps} KEEPs over {ran} iterations)",
            map_round=doc["map_round"],
        )
        return "round_end"
    doc.update(phase=_UPDATING, phase_iters=0, phase_started_ts=time.time())
    state.apply_map_round(
        doc["map_round"],
        "exhausted",
        f"map round {doc['map_round']} closed every direction ({keeps} KEEPs over "
        f"{ran} iterations); the dossier update round begins",
    )
    return _ON


def _map_writing(run: Run, doc: dict):
    """A pass while the map is being written: counted, and a stop once an update round or a fresh start has run out
    of iterations with no map."""
    campaign, state, root = run.campaign, run.state, run.root
    if doc["phase"] in (_UPDATING, _FRESH):
        doc["phase_iters"] += 1
        limit = knob("map_update_max_iters" if doc["phase"] == _UPDATING else "map_fresh_max_iters", campaign, state)
        if doc["phase_iters"] > limit:
            what = "update round" if doc["phase"] == _UPDATING else "fresh start"
            doc["stop_phase"] = doc["phase"]
            held = _held(doc)
            return _stop(
                state,
                root,
                doc,
                f"the {what} set a map that waited for a profile until its {limit} iterations ran out: {held}"
                if held
                else f"the {what} produced no valid map in {limit} iterations",
                kind=_NO_MAP,
            )
    elif doc["phase"] in (_BOOTSTRAP, _UNMAPPED):
        doc["phase_iters"] += 1
        if doc["phase"] == _BOOTSTRAP and doc["phase_iters"] > 2 * knob("map_bootstrap_waiver", campaign, state):
            doc["phase"] = _UNMAPPED
    return _ON


def _close_round(doc: dict, state, ended_by: str = _BY_MAP) -> tuple[int, int, str | None]:
    """Record the round that just ended: (its KEEPs, its iterations, a stop reason or None)."""
    start = doc.get("round_started")
    keeps = _round_keeps(state.lessons, start)
    ran = max(0, state.iteration - start + 1) if start is not None else 0
    began = doc.get("round_started_ts")
    judged = _round_evidence(state.lessons, start)
    doc["rounds"].append(
        {
            "round": doc["map_round"],
            "started": start,
            "ended": state.iteration,
            "iterations": ran,
            "judged": judged,
            "keeps": keeps,
            "closed": _counts(doc["directions"]),
            "ended_by": ended_by,
            "wall_s": round(time.time() - began, 1) if began else None,
            "iteration_wall_s": doc.get("round_wall_s"),
            # Each direction as the round left it: a later round's map starts them anew, so this is
            # where the roadmap keeps when it came, why, and how it ended in this round.
            "directions": [
                {
                    "id": x["id"],
                    "status": x.get("status"),
                    "wall_s": x.get("wall_s"),
                    **{k: x.get(k) for k in ROUND_KEYS},
                }
                for x in doc["directions"]
            ],
        }
    )
    # Two rounds in a row without a KEEP stop the campaign. A round counts only when it judged something: one whose
    # every iteration was not measured (a node that did not serve, a harness that broke) is no round of the map's.
    # A record from before ``judged`` counts by its iterations, as it did.
    counted = [r for r in doc["rounds"] if r.get("judged", r.get("iterations", 0)) > 0][-2:]
    if len(counted) == 2 and all(r["keeps"] == 0 for r in counted):
        return keeps, ran, (f"map rounds {counted[0]['round']} and {counted[1]['round']} both ended without a KEEP")
    return keeps, ran, None


def after_round_end(campaign, state, root, trigger: str) -> str | None:
    """After a confirmed round-end A/B (arbor/launcher/rounds.py): the dossier update round begins.

    An explored map was left ``verifying``; a reached target ends the active round here,
    open directions and all, recorded as ended by the target. "stop" when that round
    was the second in a row without a KEEP. Never raises.
    """
    try:
        doc, err = load(root)
        if doc is None or err or is_lane(doc) or not enabled(campaign, state):
            return None
        if doc["phase"] == _VERIFYING:
            doc.update(phase=_UPDATING, phase_iters=0, phase_started_ts=time.time())
            state.apply_map_round(
                doc["map_round"],
                "verified",
                f"the round-end A/B confirmed map round {doc['map_round']}'s gain; the dossier update round begins",
            )
        elif doc["phase"] == _ACTIVE and trigger == _BY_TARGET:
            n_open = sum(1 for d in doc["directions"] if d.get("status") == OPEN)
            keeps, ran, stop = _close_round(doc, state, ended_by=_BY_TARGET)
            if stop:
                return _stop(state, root, doc, stop)
            doc.update(phase=_UPDATING, phase_iters=0, phase_started_ts=time.time())
            state.apply_map_round(
                doc["map_round"],
                _BY_TARGET,
                f"map round {doc['map_round']} ended at the target ({keeps} KEEPs over {ran} iterations, "
                f"{n_open} direction(s) still open) and the A/B confirmed it; the dossier update round "
                "begins and may carry open directions onto the next map",
            )
        else:
            return None
        save(root, doc)
        return None
    except Exception as exc:  # the map must never stop the campaign by accident
        _logger.debug("the map could not move on after the round end", exc_info=True)
        print(f"[arbor] map: could not move on after the round end ({exc})", file=sys.stderr)
        return None


def _next_rewrite(doc: dict) -> dict | None:
    """The top rewrite not yet taken: one with a kernel plan first, then by rank.

    From the map, else from the history a fresh start kept (a fresh map may leave a
    planned rewrite out); one from the history is put back on the map.
    """
    taken = set(doc.get("rewrites_taken") or [])

    def best(dirs):
        c = [
            x
            for x in dirs
            if x.get("kind") == _REWRITE and x.get("status") in (OPEN, _PLAN_STATUS) and x.get("id") not in taken
        ]
        return min(
            c,
            key=lambda x: (x.get("status") != _PLAN_STATUS, x["rank"] if isinstance(x.get("rank"), int) else _UNRANKED),
            default=None,
        )

    rw = best(doc.get("directions") or [])
    if rw is None:
        old = best(doc.get("history") or [])
        if old is not None:
            rw = {
                **old,
                "worked": [],
                "keeps": [],
                "wall_s": 0.0,
                "flagged": False,
                "added_at": None,
                **first_seen(old["id"], None, doc["map_round"], [old]),
            }
            doc["directions"].append(rw)
    return rw


def _no_increment(run: Run, doc: dict, source: str, nxt: int) -> str:
    """A new map with no open increment: "fresh", "rewrite" or "stop".

    A campaign that stopped on such a map should have started like a new campaign
    instead; then, if that finds no increment either, the top planned rewrite.
    From an update round: a fresh start, the map just written kept as history. From a
    fresh start: the top planned rewrite opened as the round's work. Stop when none is left.
    """
    campaign, state, root = run.campaign, run.state, run.root
    k, now = doc["map_round"], time.time()
    from arbor import stretch

    if stretch.takes_over(campaign, state, root, doc):
        # The kernel lane is on and a planned rewrite is ready: a ready plan is something left. The lane carries it
        # out, without an iteration limit, and what this map would have done now is owed until no plan is ready.
        stretch.owe(doc, source)
        state.apply_map_round(
            k,
            "kernel-lane",
            f"round {k}'s new map has no open increment and a planned rewrite "
            f"is ready: the kernel lane carries it out before "
            f"{'a fresh start' if source == _UPDATING else 'any rewrite round'}",
        )
        return ""
    if source == _UPDATING:
        doc["history"] = [dict(x) for x in doc["directions"]]
        doc.update(phase=_FRESH, phase_iters=0, phase_started_ts=now)
        state.apply_map_round(
            k,
            _FRESH,
            f"round {k}'s new map has no open increment: a fresh start, "
            "the code read again whole and a new profile, the old map kept as history",
        )
        return _FRESH
    rw = _next_rewrite(doc)
    if rw is None:
        return _stop(
            state,
            root,
            doc,
            f"round {k}'s map has no open increment after a fresh start, and no planned rewrite is left",
            kind="empty",
        )
    rw["taken"] = {"iteration": nxt, "why_before": rw.get("why", "")}
    rw.update(status=OPEN, closed_at=None, why="")
    doc["rewrite"] = rw["id"]
    doc["rewrites_taken"] = (doc.get("rewrites_taken") or []) + [rw["id"]]
    doc.update(phase=_ACTIVE, phase_iters=0, round_started=nxt, round_started_ts=now, phase_started_ts=now)
    state.apply_map_round(
        k,
        _REWRITE_ROUND,
        f"round {k}'s map has no open increment after a fresh start: "
        f"the round carries out the rewrite {rw['id']} ({rw.get('title', '')})",
    )
    return _REWRITE_ROUND


def _stop(state, root, doc: dict, reason: str, kind: str | None = None) -> str:
    root = Path(root)
    doc.update(
        phase="stopped",
        stop={
            "reason": reason,
            "iteration": state.iteration,
            "ts": time.time(),
            "kind": kind,
            "phase": doc.pop("stop_phase", None),
        },
    )
    save(root, doc)
    rounds = (
        "\n".join(
            f"| {r['round']} | {r.get('started')}–{r.get('ended')} | {r.get('iterations')} | "
            f"{dur(r.get('wall_s')) or '–'} | {r.get('keeps')} | "
            f"{', '.join(f'{v} {k}' for k, v in sorted(r.get('closed', {}).items()))} |"
            for r in doc["rounds"]
        )
        or "| – | | | | | |"
    )
    rewrites = (
        "\n".join(
            f"- `{d['id']}` ({d.get('status')}): {d.get('title', '')}" + (f" — {d['why']}" if d.get("why") else "")
            for d in doc["directions"]
            if d.get("kind") == _REWRITE
        )
        or "- none"
    )
    (root / STOP_FILE).write_text(
        f"# The map stopped the campaign\n\n**Why:** {reason}.\n\n"
        f"Stopped before iteration {state.iteration + 1}, in map round {doc['map_round']}.\n\n"
        f"## Rounds\n\n| Round | Iterations | Count | Wall time | KEEPs | Directions closed |\n"
        f"|---|---|---|---|---|---|\n{rounds}\n\n"
        f"## Rewrites on the map\n\n{rewrites}\n\n"
        f"## To resume\n\nDecide what the campaign does next (a rewrite campaign, a new pack, or more of "
        f"this map), then remove `STOP` and, in a rolling chain, `chain/CHAIN_STOP`, and launch it again. "
        f"The first iteration after that resumes the map: an open direction continues the round, a map "
        f"stopped for having nothing open starts afresh, and otherwise a dossier update round writes a "
        f"new map.\n"
    )
    (root / _STOP_FILE).write_text(f"{STOP_PREFIX} {reason}\n")
    state.apply_map_round(doc["map_round"], _STOP, reason)
    print(f"[arbor] map: STOP -- {reason} (see {root / STOP_FILE})", file=sys.stderr)
    return _STOP
