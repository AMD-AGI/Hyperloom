# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A kernel plan's items, stage by stage: the agent declares, the harness gates.

A rewrite's plan (the dossier skill's ``kernel-plan.md``) is a chain of stages
per design, each with its own gate, because the campaign's A/B gate can judge
nothing before the last one. Until now a plan's stage records lived in the
agent's prose: one lane wrote addendum after addendum, and its plan's own stage
table stopped at S1. Here the plan carries its items in a block the harness reads:

    ## Items

    ITEMS: [{"id": "s1", "stage": "S1", "gate": {...}, "stop": {...}, "stops_plan": true},
            {"id": "c.s2", "stage": "S2", "after": ["s1"], "gate": {...}}, ...]

and the agent declares a stage's result on one line:

    STAGE: {"item": "<direction>.<item>", "result": "pass|fail|stop",
            "measured": {...}, "evidence": {"artifacts": [...], "ledger": [...]}}

Recording takes two steps. ``capture`` keeps the declaration; it runs with the
map's lines (``arbor.directions.apply_output``, after the agent). ``settle``
judges it at the next ``arbor.directions.advance``, once the iteration has its
verdict in session.json:

- the item is open, and the items it comes after are done (a stop may come
  earlier: an item can be killed unbuilt);
- the iteration's intent fits the stage (LEARN for S1-S3, FIX or stricter for
  S4, WIN for S5; a stop, which kills the item, may come from any);
- every artifact exists and is the iteration's own: a file under the
  iteration's directory (``iter_N/``, empty when the iteration starts),
  whatever its date, or one elsewhere written since the iteration started;
  and every ledger id is in the session's ledger;
- the numbers clear the plan's gate: a pass they do not clear is recorded as a
  fail, with why; S4 needs the iteration to KEEP and the harness's check of
  its switches, served on, to pass (arbor/measure/switches.py); S5 closes only from a booked
  KEEP whose DONE line cites the item, and ``attempts`` REVERTs kill it, unless every one of them read above the
  kept tree's and under the bar (the row's ``under_bar``): that closes it ``below_floor``, a kernel that is faster
  and too small to keep alone, which the stretch's end files in the campaign's sub-floor bundle when its mean
  reading is outside the noise band (arbor/stretch/);
- a stop from a ``stops_plan`` item kills every later item.

A lane seeded with ``--lookups owed`` also owes a search of the knowledge packages before a design is built and
after a stage has failed twice (arbor/knowledge/owed.py): the declaration cites it in ``evidence.knowledge``, and one
that does not is refused.

Every attempt lands in ``<session>/stages.json``; the item's verdict lands in
the lane's map (``arbor.directions``), which closes the lane when every item
has one. The 1 % gate never judges S1-S4: they run as LEARN (S4 as FIX), and
while the next item is S1-S3 the LEARN cap is waived (``waives_learn_cap``).

    python3 -m arbor.stages check <plan.md>
        validate a plan's ITEMS block, and print its items in an order they allow
    python3 -m arbor.stages seed --config <cfg> --direction m-x --plan <plan.md> [--session DIR] [--lookups owed]
        make a campaign one lane: its session gets the lane's map and a pinned copy of the plan
    python3 -m arbor.stages show --session DIR
        the lane's items, their attempts, and what waits to be judged
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from arbor import directions

# The library names the module bound that the entry's own code does not use, bound as before:
# every name the module had, it still has, and a test reaches a library through it.
import hashlib as hashlib
import json as json
import logging as logging
import math as math
import os as os
import re as re
import time as time
from dataclasses import dataclass as dataclass
from arbor.directions import CLOSED as CLOSED
from arbor.directions import OPEN as OPEN

# Every name of every part, given back by an import: `arbor.stages.<name>` is the part's own object.
from arbor.stages.layout import (
    _logger as _logger,
    _PASS as _PASS,
    _FAIL as _FAIL,
    _STOP as _STOP,
    _SWITCH_PASSED as _SWITCH_PASSED,
    _KILLED as _KILLED,
    _BELOW_FLOOR as _BELOW_FLOOR,
    _DONE as _DONE,
    _KERNEL_PLAN as _KERNEL_PLAN,
    _UPSTREAM as _UPSTREAM,
    _INCREMENT as _INCREMENT,
    _INCREMENT_LANE as _INCREMENT_LANE,
    _LEARN as _LEARN,
    _FIX as _FIX,
    _WIN as _WIN,
    _KEEP as _KEEP,
    _REFERENCE as _REFERENCE,
    _TOLERANCE_PCT as _TOLERANCE_PCT,
    _MIN as _MIN,
    _MAX as _MAX,
    _BELOW as _BELOW,
    _ABOVE as _ABOVE,
    _PERCENT as _PERCENT,
    _FORGE_AUTO as _FORGE_AUTO,
    _LOOKUPS_OWED as _LOOKUPS_OWED,
    _UNDECLARED as _UNDECLARED,
    _CONFIG_ATTR as _CONFIG_ATTR,
    _LESSONS_ATTR as _LESSONS_ATTR,
    _SESSION_ROOT_ATTR as _SESSION_ROOT_ATTR,
    _UTF8 as _UTF8,
    _REPLACE as _REPLACE,
    FILE as FILE,
    PLAN_COPY as PLAN_COPY,
    VERSION as VERSION,
    RESULTS as RESULTS,
    STOP_STATUSES as STOP_STATUSES,
    MTIME_SLACK_S as MTIME_SLACK_S,
    ITEM_RE as ITEM_RE,
    _ITEMS_HEAD as _ITEMS_HEAD,
    _STAGE_HEAD as _STAGE_HEAD,
    _RANK as _RANK,
    Kind as Kind,
    REGISTRY as REGISTRY,
    KINDS as KINDS,
    _Lane as _Lane,
    FORGED_STAGES as FORGED_STAGES,
    WIRED_STAGE as WIRED_STAGE,
    FORGE_KEY as FORGE_KEY,
    FORGE_CASES as FORGE_CASES,
    IN_SITU as IN_SITU,
    IN_SITU_TOLERANCE_PCT as IN_SITU_TOLERANCE_PCT,
    FORGE_TRIES as FORGE_TRIES,
    CASE_SPEEDUP as CASE_SPEEDUP,
    CASE_SPEEDUP_TOTAL as CASE_SPEEDUP_TOTAL,
)
from arbor.stages.plan import (
    _num as _num,
    _blocks as _blocks,
    _rule as _rule,
    _gate_and_stop as _gate_and_stop,
    _item as _item,
    validate_items as validate_items,
    parse_items as parse_items,
    _declaration as _declaration,
    parse_stage_lines as parse_stage_lines,
    load as load,
    save as save,
    plan_items as plan_items,
    rewrite_snr_db as rewrite_snr_db,
    capture as capture,
    _intent as _intent,
    next_item as next_item,
    waives_learn_cap as waives_learn_cap,
)
from arbor.stages.judging import (
    _measured_text as _measured_text,
    forge_driver_flags as forge_driver_flags,
    forge_turn_measure as forge_turn_measure,
    _forge_is_the_adapter as _forge_is_the_adapter,
    _flags_missed as _flags_missed,
    _measure_missed as _measure_missed,
    _switch_missed as _switch_missed,
    judge as judge,
    _stop_reading as _stop_reading,
    _booked as _booked,
    _references_passed as _references_passed,
    _reference_since as _reference_since,
    _own as _own,
    under_bar as under_bar,
    under_bar_band as under_bar_band,
)
from arbor.stages.settling import (
    _out_of_turn as _out_of_turn,
    _artifacts_refused as _artifacts_refused,
    _ledger_missing as _ledger_missing,
    _lookups_owed as _lookups_owed,
    _refusal as _refusal,
    _reading as _reading,
    _close as _close,
    _Booking as _Booking,
    _booked_pass as _booked_pass,
    _booked_fail as _booked_fail,
    _booked_stop as _booked_stop,
    _record as _record,
    _attempt as _attempt,
    _unsettled as _unsettled,
    _forged_entry as _forged_entry,
    _forge_words as _forge_words,
    _Read as _Read,
    _reread as _reread,
    _settle_one as _settle_one,
    _row_attempt as _row_attempt,
    _served_before_stop as _served_before_stop,
    _rows_unread as _rows_unread,
    _settle_booked as _settle_booked,
    settle as settle,
)
from arbor.stages.forged import (
    builds as builds,
    forge_lane as forge_lane,
    forge_item as forge_item,
    forge_does as forge_does,
    forge_carried as forge_carried,
    _forge_runs_here as _forge_runs_here,
    forge_reference_text as forge_reference_text,
    _in_situ_text as _in_situ_text,
    _no_forge_task as _no_forge_task,
    in_situ_key as in_situ_key,
    _held_in_situ as _held_in_situ,
    case_speedups as case_speedups,
    _faster_in_every_case as _faster_in_every_case,
    _reference_off as _reference_off,
    forge_tried as forge_tried,
    forge_gave_up as forge_gave_up,
    forge_task as forge_task,
    forged_pass as forged_pass,
    forge_pinned as forge_pinned,
    _forge_skipped as _forge_skipped,
    _forged as _forged,
)
from arbor.stages.texts import (
    STAGE_SYNTAX as STAGE_SYNTAX,
    _gate_bits as _gate_bits,
    gate_text as gate_text,
    _rejected_lines as _rejected_lines,
    _host_plan_words as _host_plan_words,
    _host_plan_line as _host_plan_line,
    render_host_plan as render_host_plan,
    DIRECTION_LANES as DIRECTION_LANES,
    _Section as _Section,
    _plan_read as _plan_read,
    _lane_opening as _lane_opening,
    _ready as _ready,
    _ready_item_lines as _ready_item_lines,
    _blocked_lines as _blocked_lines,
    _declare_lines as _declare_lines,
    _item_line as _item_line,
    _lane_closing_lines as _lane_closing_lines,
    render as render,
)
from arbor.stages.commands import (
    Seeding as Seeding,
    _seed_checked as _seed_checked,
    _seed_start as _seed_start,
    _seed_map as _seed_map,
    _seed_records as _seed_records,
    seed as seed,
    _order as _order,
    _group as _group,
    _found_records as _found_records,
    _found_lines as _found_lines,
    _parked as _parked,
    _attempt_notes as _attempt_notes,
    _shown_item_lines as _shown_item_lines,
    _shown_parked_lines as _shown_parked_lines,
    show as show,
)


def _parser() -> argparse.ArgumentParser:
    """The module's command line: ``check``, ``seed`` and ``show``."""
    ap = argparse.ArgumentParser(
        prog="python3 -m arbor.stages", description="A kernel plan's items and their stage gates."
    )
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("check", help="validate a plan's ITEMS block")
    p.add_argument("plan")
    p = sub.add_parser("seed", help="make a campaign's session one lane, from a plan")
    p.add_argument("--config", required=True)
    p.add_argument("--direction", required=True, help="the map ID the plan belongs to (m-<component>)")
    p.add_argument("--plan", required=True)
    p.add_argument("--session", help="the session directory (default: the config's session_root)")
    p.add_argument("--kind", default=_KERNEL_PLAN, choices=directions.LANES)
    p.add_argument("--run", help="the parallel run this lane belongs to")
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--lane", help="the lane's ID in its run (default: the direction)")
    p.add_argument("--force", action="store_true", help="replace the session's map")
    p.add_argument(
        "--lookups",
        choices=[_LOOKUPS_OWED],
        help="the lane owes a search of the knowledge packages before a design is built and after a stage fails twice",
    )
    p = sub.add_parser("show", help="a lane's items and attempts")
    p.add_argument("--session", required=True)
    return ap


def _check(plan) -> int:
    """``check``: a plan's ITEMS block, validated and listed with what a forge reads of it; 1 when it has an
    error."""
    items, errs = parse_items(Path(plan).read_text(errors=_REPLACE))
    for e in errs:
        print(f"REJECTED {e}")
    for it in items:
        print(f"  {it['id']:<10} {it['stage']:<9} after {', '.join(it['after']) or '-':<12} {gate_text(it)}")
    for it in items:
        for f in forge_driver_flags(it):
            print(
                f"NOTE {it['id']}: under a forge (kernel_forge auto), `{f}` is read from the task driver on "
                f"the kept kernel: S1's driver.py prints `check: {f} True` or `False` (the kernels skill's "
                "forge.md)"
            )
        m = forge_turn_measure(it)
        if m:
            print(
                f"NOTE {it['id']}: under a forge (kernel_forge auto), `{m}` is in no forge's report: the "
                "stage's turn measures it on the served tree and declares it"
            )
    if items:
        print(f"OK: {len(items)} items; order: {' -> '.join(_order(items))}")
    return 1 if errs else 0


def main(argv: list[str] | None = None) -> int:
    ap = _parser()
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return _check(a.plan)
    if a.cmd == "seed":
        try:
            root = seed(
                a.config,
                a.direction,
                a.plan,
                a.session,
                Seeding(a.kind, a.run, a.round, a.lane, a.force, a.lookups == _LOOKUPS_OWED),
            )
        except (OSError, ValueError) as exc:
            print(f"seed: {exc}", file=sys.stderr)
            return 1
        print(show(root))
        return 0
    if a.cmd == "show":
        print(show(a.session))
        return 0
    ap.print_help()
    return 2
