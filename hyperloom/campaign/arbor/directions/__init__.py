# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The campaign's map: its dossier's directions, which are explored, and map rounds.

A campaign works from its dossier's part 11, a ranked list of directions, each
with a map ID (``m-<component>``). Until now nothing tracked which of them had
been explored: the ID was free text in DONE lines and ledger ids, and once the
map ran out the campaign explored aimlessly until the drought notices fired.
Once every direction is explored, the campaign should not explore aimlessly,
but run the dossier and profile again and then continue "like new", with a
checklist on the dashboard.

How it works:

- The map lives in ``<session>/directions.json``. Only the harness writes it
  (state an agent writes by hand can crash every later wake); an
  older driver, which drops unknown ``session.json`` keys, leaves it alone.
- The agent states the map with one ``DIRECTIONS: [...]`` line, and settles a
  direction with ``DIRECTION: {"id": ..., "status": ..., "why": ...}``. A
  direction is explored when the agent closes it: done, killed, below_floor, or
  plan (a rewrite whose kernel plan is written; rewrites are the operator's).
- The harness marks a direction worked by every iteration whose DONE line or
  findings cite its ID, and flags one worked often but never closed.
- A round's map builds its directions anew, so a direction's ``added_at`` is the
  iteration that set this round's map. ``first_added_at`` and ``first_round``
  say where it was first seen, carried by id from the map a new one replaces
  and from the history a fresh start kept (``first_seen``); an id that neither
  holds counts as new. Each round's record (``rounds[]``) keeps its directions
  as the round left them: kind, title, why, evidence, when added and closed.
- When every direction of a round is closed, the next iterations are the
  dossier skill's update round (re-profile, lessons, re-ranked directions) as
  LEARNs with the LEARN cap waived. Its new map starts round K+1 in the same
  session, with the streak counters reset: the campaign continues like new.
- With a round-end A/B hook (arbor/launcher/rounds.py) a closed map
  ends the round the way a reached target does: the map waits ``verifying``
  while the driver runs a same-node A/B of the campaign's base against its
  current tree, and the update round begins once the A/B confirms the gain. A
  target reached with directions still open ends the round there too
  (``after_round_end``); the update round may carry them onto the next map.
- A new map from an update round with no open increment does not stop the campaign
  (a campaign that stopped there should have started like a new campaign
  instead). A fresh start follows (``fresh``): a new dossier from the code read
  again whole and a new profile, the old map history. If that map has no open
  increment either, the harness takes the top planned rewrite as the next round's
  work (``rewrite``). It stops for the operator (``STOP``, ``MAP_STOP.md``) when no
  rewrite is left, or when two rounds in a row end without a KEEP.

``advance`` runs at the start of every iteration (``arbor.cli.iterate.cmd_begin``),
``apply_output`` after the agent (``arbor.policy.claude_loop.run_iteration``),
``render`` inside the program (``arbor.pack.render``).

Version 2 adds what whoever deals the map
needs to run each direction as a lane, all optional, so a v1 map and v1 lines
read as before: ``lane`` (increment, kernel-plan, architectural or upstream;
by default increment for an increment and kernel-plan for a rewrite),
``plan`` (the kernel plan, relative to the dossier), ``depends_on`` (map IDs
on the same list, no cycles; a closed dependency counts as met), ``nodes``,
``upstream`` ({repo, pr, commit, image}, which an upstream lane needs),
``reopens`` ({round, why}: a direction an earlier round closed, back on
evidence), and ``evidence`` on a close.

``measured`` (optional): false on a direction ranked without measured evidence,
which the map shows as unmeasured; every open direction of a map that started
without a profile carries it (arbor/profile_gate.py). When a profile of the
served config arrives inside the round, the map asks for those directions to be
ranked again: ``DIRECTION: {"id": ..., "measured": true, "ceiling": ...,
"rank": ...}`` gives one its measured ceiling and rank.

A lane's map (``"scope": "lane"``) is one direction's plan, its items
``<direction>.<item>``, written by ``arbor.stages seed`` or the coordinator:
it is on whatever the pack's skills, has no bootstrap or update round, takes
no DIRECTIONS list, reopens nothing, sends a direction the agent adds to
``proposals``, and closes an item only on evidence the harness has checked
(stage items through ``arbor.stages``). When every item is closed it writes
``LANE_CLOSED.json`` and a STOP the driver obeys.

    python3 -m arbor.directions check [file] [--dossier DIR] [--length short|medium|long]
        validate a DIRECTIONS line or list (stdin by default); with --dossier,
        also each lane's plan (it exists, its ITEMS parse) and the order the
        dependencies allow; with --length, a NOTE when its open directions are
        fewer or more than that length asks (the exit code does not change)
    python3 -m arbor.directions split MAP --shares N [--out DIR]
        a host's several Arbors from one map: its open directions in N disjoint
        shares, each a component.plan (DIR/share-K.json, or JSON on stdout);
        directions joined by depends_on stay in one share. MAP is a session's
        directions.json, a JSON list or {"directions": [...]}, or a DIRECTIONS
        line or list (a dossier's part 11)
    python3 -m arbor.directions generate --profile PROFILE --out MAP [--min-share PCT]
        a map without a dossier pass: the host's root profile's op families, ranked
        by share, framed by a serving roadmap (arbor/directions/mapgen.py); exit 1 when
        the profile cannot be used
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# The library names the module bound that the entry's own code does not use, bound as before:
# every name the module had, it still has, and a test reaches a library through it.
import os as os
import re as re
import time as time
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from functools import partial as partial

# Every name of every part, given back by an import: `arbor.directions.<name>` is the part's own object.
from arbor.directions.layout import (
    _INCREMENT as _INCREMENT,
    _REWRITE as _REWRITE,
    _INCREMENT_LANE as _INCREMENT_LANE,
    _KERNEL_PLAN_LANE as _KERNEL_PLAN_LANE,
    _UPSTREAM as _UPSTREAM,
    _UPSTREAM_LANE as _UPSTREAM_LANE,
    _UPSTREAM_KEY as _UPSTREAM_KEY,
    _KIND as _KIND,
    _TITLE as _TITLE,
    _WHY as _WHY,
    _EVIDENCE as _EVIDENCE,
    _RANK as _RANK,
    _CEILING as _CEILING,
    _LANE as _LANE,
    _PLAN as _PLAN,
    _PLAN_STATUS as _PLAN_STATUS,
    _BELOW_FLOOR as _BELOW_FLOOR,
    _UNRANKED as _UNRANKED,
    _BOOTSTRAP as _BOOTSTRAP,
    _UNMAPPED as _UNMAPPED,
    _ACTIVE as _ACTIVE,
    _UPDATING as _UPDATING,
    _FRESH as _FRESH,
    _VERIFYING as _VERIFYING,
    _PHASE_CLOSED as _PHASE_CLOSED,
    _LANE_SCOPE as _LANE_SCOPE,
    _REWRITE_ROUND as _REWRITE_ROUND,
    _BY_MAP as _BY_MAP,
    _BY_TARGET as _BY_TARGET,
    _STOP as _STOP,
    _NO_MAP as _NO_MAP,
    _STOP_FILE as _STOP_FILE,
    _KEEP as _KEEP,
    _CONFIG_ATTR as _CONFIG_ATTR,
    _SESSION_ROOT_ATTR as _SESSION_ROOT_ATTR,
    _WORKED_FLAG_KNOB as _WORKED_FLAG_KNOB,
    _EIGHT as _EIGHT,
    _MINUTE_S as _MINUTE_S,
    _HOUR_MIN as _HOUR_MIN,
    FILE as FILE,
    HARNESS_COPY as HARNESS_COPY,
    STOP_FILE as STOP_FILE,
    STOP_PREFIX as STOP_PREFIX,
    LANE_FILE as LANE_FILE,
    LANE_STOP_PREFIX as LANE_STOP_PREFIX,
    VERSION as VERSION,
    KINDS as KINDS,
    LANES as LANES,
    ROUND_KEYS as ROUND_KEYS,
    LANE_KEYS as LANE_KEYS,
    TIERS as TIERS,
    MAX_OPS as MAX_OPS,
    OPEN as OPEN,
    CLOSED as CLOSED,
    STATUSES as STATUSES,
    ANNOTATIONS as ANNOTATIONS,
    ID_RE as ID_RE,
    CITE_RE as CITE_RE,
    _HEAD as _HEAD,
    _JSON_START as _JSON_START,
    KNOBS as KNOBS,
    LENGTHS as LENGTHS,
    DEFAULT_LENGTH as DEFAULT_LENGTH,
    length as length,
    length_text as length_text,
    UPSTREAM_SPEC as UPSTREAM_SPEC,
    upstream_spec as upstream_spec,
    upstream_text as upstream_text,
    _lane_text as _lane_text,
    Parsed as Parsed,
    Close as Close,
    Run as Run,
)
from arbor.directions.lines import (
    _status as _status,
    unmeasured as unmeasured,
    _measured as _measured,
    _entry as _entry,
    _named as _named,
    _stated as _stated,
    _ranked as _ranked,
    _lane_fields as _lane_fields,
    _lane_plan as _lane_plan,
    _depends_on as _depends_on,
    _ops as _ops,
    _nodes as _nodes,
    _upstream as _upstream,
    _reopens as _reopens,
    _cited as _cited,
    _evidence as _evidence,
    lane_of as lane_of,
    _cycle as _cycle,
    _graph_errors as _graph_errors,
    topo_order as topo_order,
    deps_met as deps_met,
    parse_agent_lines as parse_agent_lines,
    cited as cited,
)
from arbor.directions.mapfile import (
    map_path as map_path,
    new_doc as new_doc,
    is_lane as is_lane,
    _HAND_BACK as _HAND_BACK,
    lane_hands_back as lane_hands_back,
    hands_back as hands_back,
    first_seen as first_seen,
    deal_into_lane as deal_into_lane,
    dur as dur,
    load as load,
    save as save,
    policy_value as policy_value,
    knob as knob,
    enabled as enabled,
    current as current,
    exhausted as exhausted,
)
from arbor.directions.booking import (
    _worked_by as _worked_by,
    reconcile as reconcile,
    spent as spent,
    _round_keeps as _round_keeps,
    _round_evidence as _round_evidence,
    _counts as _counts,
    waives_learn_cap as waives_learn_cap,
)
from arbor.directions.taking import (
    _Lines as _Lines,
    _take_map as _take_map,
    _add_line as _add_line,
    _rank_line as _rank_line,
    _close_line as _close_line,
    _change_line as _change_line,
    _mark_kills as _mark_kills,
    apply_output as apply_output,
    _set_entry as _set_entry,
    _start_set as _start_set,
)
from arbor.directions.turning import (
    _held as _held,
    _held_too_long as _held_too_long,
    _rerank_due as _rerank_due,
    _ON as _ON,
    _resume_stopped as _resume_stopped,
    _after_verify as _after_verify,
    _lane_turn as _lane_turn,
    _round_over as _round_over,
    _map_writing as _map_writing,
    _close_round as _close_round,
    after_round_end as after_round_end,
    _next_rewrite as _next_rewrite,
    _no_increment as _no_increment,
    _stop as _stop,
)
from arbor.directions.laning import (
    verdict_row as verdict_row,
    _row_text as _row_text,
    artifact_path as artifact_path,
    check_evidence as check_evidence,
    close_item as close_item,
    _propose_line as _propose_line,
    _lane_status_line as _lane_status_line,
    _lane_lines as _lane_lines,
    _settle_closes as _settle_closes,
    _advance_lane as _advance_lane,
    _lane_close as _lane_close,
)
from arbor.directions.texts import (
    _CLOSE_SYNTAX as _CLOSE_SYNTAX,
    _LIST_SYNTAX as _LIST_SYNTAX,
    _line as _line,
    _record_syntax as _record_syntax,
    _unmeasured_lines as _unmeasured_lines,
    survey as survey,
    _Shown as _Shown,
    _rejected_text as _rejected_text,
    _upstream_text as _upstream_text,
    _waits_text as _waits_text,
    _missing_text as _missing_text,
    _updating_text as _updating_text,
    _fresh_text as _fresh_text,
    _rules_lines as _rules_lines,
    _rewrite_lines as _rewrite_lines,
    _flag_lines as _flag_lines,
    _active_text as _active_text,
    render as render,
    waiver_block as waiver_block,
)
from arbor.directions.sharing import (
    length_note as length_note,
    _check_lanes as _check_lanes,
    SHARE_KEYS as SHARE_KEYS,
    split as split,
    hand_in as hand_in,
    seed_lane as seed_lane,
    _share_entry as _share_entry,
    load_map as load_map,
)

# The module's logger, made here by its name: the same one each part that logs makes.
_logger = logging.getLogger("arbor.directions")


def start_tier(campaign, state, levels=None) -> str | None:
    """At a map round's start (the first map, each new round, a rewrite round, a seeded lane), the campaign starts at
    the tier its top-ranked open direction works at: ``state.apply_map_tier``, up or down the ladder. The tier applied,
    or None.

    Once per round (``state.map_tier_key``), so a resume does not set it again and a direction ranked first later in
    the round does not move it. Without a map, or when the top direction names no tier (or one the pack's ladder
    lacks), the tier stays where it is. Before this, every campaign started at config, whatever its map ranked first:
    a map led by a kernel's tables still spent its first iterations on flags.
    """
    doc = current(campaign, state)
    if not doc or doc.get("phase") != _ACTIVE or not doc.get("map_round"):
        return None
    key = f"{doc.get('map_round')}@{doc.get('round_started_ts')}"
    if getattr(state, "map_tier_key", "") == key:
        return None
    state.map_tier_key = key
    live = [d for d in doc.get("directions") or [] if d.get("status") == OPEN]
    if not live:
        return None
    pos = {d["id"]: k for k, d in enumerate(live)}
    top = next((d for d in live if d["id"] == doc.get("rewrite")), None) or min(
        live, key=lambda d: (d["rank"] if isinstance(d.get("rank"), int) else _UNRANKED, pos[d["id"]])
    )
    tier = top.get("tier")
    if not tier:
        return None
    ladder = list(levels or TIERS)
    if tier not in ladder:
        print(
            f"[arbor] map: {top['id']}'s tier {tier!r} is not on this pack's ladder ({', '.join(ladder)}); the "
            f"tier stays {state.tier}",
            file=sys.stderr,
        )
        return None
    state.apply_map_tier(tier, top["id"], key)
    return tier


def _profile_held(campaign, state, root, doc: dict) -> str | None:
    """Why the set map waits for a profile of the served config (arbor/profile_gate.py), or None when it may start.
    A hold is said once per pass, as a map event."""
    from arbor import profile_gate

    held = profile_gate.hold(campaign, state, root, doc)
    if held:
        it = int(getattr(state, "iteration", 0) or 0)
        doc["events"] = ((doc.get("events") or []) + [{"iteration": it, "ok": False, "error": held}])[-30:]
        print(f"[arbor] map: {held}", file=sys.stderr)
    return held


def activate(campaign, state) -> bool:
    """Start a set map now, as the next pass's start would: a master that deals its map to workers in sessions
    of their own starts it itself, since no pass runs in its session while they work. True when the map is then active
    with a direction open; ``state`` is the caller's to save. Never raises."""
    try:
        root = campaign.session_root
        doc, err = load(root)
        if err or not doc or is_lane(doc):
            return False
        if (
            doc.get("pending")
            and _profile_held(campaign, state, root, doc) is None
            and _start_set(campaign, state, root, doc, state.iteration + 1) == _STOP
        ):
            return False
        reconcile(doc, state.lessons, knob(_WORKED_FLAG_KNOB, campaign, state))
        save(root, doc)
        return doc.get("phase") == _ACTIVE and not exhausted(doc)
    except Exception as exc:  # the master's next pass moves the map as it always has
        _logger.debug("the set map could not be started", exc_info=True)
        print(f"[arbor] map: could not start the set map ({exc}) -- left to the next pass", file=sys.stderr)
        return False


def advance(campaign, state, root) -> str | None:
    """Move the map on before an iteration. "stop" when the campaign stops for the operator; "round_end" when the
    round's A/B runs first; "revisit" when every direction is closed and the iteration is a revisit (arbor/directions/revisit.py).

    Never raises: a map that cannot be read or moved is reported and skipped,
    and the campaign goes on as it did before map rounds.
    """
    try:
        doc, err = load(root)
        if is_lane(doc):
            from arbor import stretch

            if not stretch.running(doc):
                return _advance_lane(campaign, state, Path(root), doc)
            # A kernel stretch (arbor/stretch/): the lane is the campaign's own for a few iterations. It settles
            # as a lane does; when it is over the campaign's map is the session's again and moves on below.
            doc = stretch.step(campaign, state, root, doc)
            if doc is None:
                return None
        if not enabled(campaign, state):
            return None
        if err:
            print(f"[arbor] map: {err} -- left as it is, no map this iteration", file=sys.stderr)
            return None
        doc = doc or new_doc()
        flag_at = knob(_WORKED_FLAG_KNOB, campaign, state)
        nxt = state.iteration + 1

        if doc["phase"] == "stopped":
            _resume_stopped(doc, state)

        if (
            doc.get("pending")
            and _profile_held(campaign, state, root, doc) is None
            and _start_set(campaign, state, root, doc, nxt) == _STOP
        ):
            return _STOP

        reconcile(doc, state.lessons, flag_at)
        _rerank_due(campaign, state, root, doc)

        waited = _held_too_long(campaign, state, doc)
        if waited:
            doc["stop_phase"] = doc["phase"]
            return _stop(state, root, doc, waited, kind=_NO_MAP)

        run = Run(campaign, state, root)
        then = _after_verify(run, doc)
        if then is _ON:
            then = _lane_turn(run, doc, nxt)
        if then is _ON:
            then = _round_over(run, doc, nxt)
        if then is _ON:
            then = _map_writing(run, doc)
        if then is not _ON:
            return then
        save(root, doc)
        return None
    except Exception as exc:  # the map must never stop an iteration by accident
        _logger.debug("the map could not advance", exc_info=True)
        print(f"[arbor] map: could not advance ({exc}) -- skipped this iteration", file=sys.stderr)
        return None


# ── the command line ──────────────────────────────────────────────────────────


def _taken(argv: list[str], flag: str) -> tuple[bool, str | None]:
    """``flag`` and the value after it, taken out of ``argv``: whether the flag was given, and its value. The
    value is None when nothing follows the flag, and ``argv`` is then left as it was."""
    if flag not in argv:
        return False, None
    i = argv.index(flag)
    if i + 1 >= len(argv):
        return True, None
    value = argv[i + 1]
    del argv[i : i + 2]
    return True, value


def _check_said(p: Parsed, want: str | None, dossier: Path | None) -> int:
    """What ``check`` says of the lines it read, and its exit code: 1 when a line is rejected, a lane fails or
    nothing was read."""
    for e in p.errors:
        print(f"REJECTED {e}")
    bad = 0
    if p.new_map is not None:
        kinds = ", ".join(f"{sum(1 for d in p.new_map if d['kind'] == k)} {k}s" for k in KINDS)
        print(
            f"OK: a map of {len(p.new_map)} directions ({kinds}); "
            f"{sum(1 for d in p.new_map if d['status'] == OPEN)} open"
        )
        if want is not None:
            note = length_note(p.new_map, want)
            if note:
                print(note)
        if dossier is not None:
            bad = _check_lanes(p.new_map, dossier)
    for e in p.closes:
        print(f"OK: DIRECTION {e['id']} -> {e.get('status', 'added')}")
    return 1 if bad or p.errors or (p.new_map is None and not p.closes) else 0


def _check_main(argv: list[str]) -> int:
    """``check``: a list read as the harness reads it and said back, with its length and its lanes when asked."""
    given, value = _taken(argv, "--dossier")
    if given and value is None:
        print("--dossier needs the dossier's directory")
        return 2
    dossier = Path(value) if given else None
    given, want = _taken(argv, "--length")
    if given and want not in LENGTHS:
        print(f"--length takes one of {', '.join(LENGTHS)}")
        return 2
    text = Path(argv[1]).read_text() if len(argv) > 1 and argv[1] != "-" else sys.stdin.read()
    if not _HEAD.search(text):
        text = "DIRECTIONS: " + text
    return _check_said(parse_agent_lines(text), want, dossier)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # generate and split take their parameters as a payload too (arbor/cli/payload.py): action, then its keys.
    if any(a == "--payload" or a.startswith("--payload=") for a in argv):
        from arbor.cli import payload

        expanded = payload.run_expanded(["directions", *argv], "python3 -m arbor.directions")
        if isinstance(expanded, int):
            return expanded
        argv = expanded[1:]
    if argv and argv[0] == "split":
        return _split_main(argv[1:])
    if argv and argv[0] == "generate":
        from arbor.directions import mapgen

        return mapgen.main(argv[1:])
    if not argv or argv[0] != "check":
        print(__doc__[__doc__.index("    python3 -m arbor.directions") :].rstrip())
        return 2
    return _check_main(argv)


def split_parser():
    """``python3 -m arbor.directions split``'s parser, built without parsing (arbor/cli/payload.py)."""
    import argparse

    ap = argparse.ArgumentParser(
        prog="python3 -m arbor.directions split",
        description="One map's open directions in N disjoint shares, one component.plan each.",
    )
    ap.add_argument("map", help="directions.json, a JSON list, or a DIRECTIONS line or list ('-': stdin)")
    ap.add_argument("--shares", type=int, required=True, help="how many Arbors")
    ap.add_argument("--out", help="write DIR/share-K.json; without it, JSON on stdout")
    return ap


def _split_main(argv: list[str]) -> int:
    from arbor import component

    args = split_parser().parse_args(argv)
    dirs, errors = load_map(args.map)
    for e in errors:
        print(f"REJECTED {e}", file=sys.stderr)
    if errors or not dirs:
        print(f"{args.map}: no map to split", file=sys.stderr)
        return 1
    try:
        shares = split(dirs, args.shares)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    for k, share in enumerate(shares, 1):  # each must be a plan Arbor accepts
        bad = component.plan_entries({"component": {"plan": share}})[1]
        if bad:
            print(f"share {k}: " + "; ".join(bad), file=sys.stderr)
            return 1
    closed = sum(1 for d in dirs if d.get("status", OPEN) != OPEN)
    if not args.out:
        print(json.dumps({"shares": [{"directions": s} for s in shares]}, indent=1))
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, share in enumerate(shares, 1):
        (out / f"share-{k}.json").write_text(json.dumps({"directions": share}, indent=1) + "\n")
        print(f"share-{k}.json: {len(share)} directions ({', '.join(d['id'] for d in share)})")
    if closed:
        print(f"({closed} closed directions left out)")
    return 0
