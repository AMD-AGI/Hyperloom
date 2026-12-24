# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stages: the gate's text, a handed-in map's section and the lane's section of a program.

A part of ``arbor.stages``, which gives every name here back; import from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from arbor.directions import CLOSED, OPEN

from arbor.stages.layout import (
    KINDS,
    Kind,
    PLAN_COPY,
    _DONE,
    _INCREMENT,
    _KERNEL_PLAN,
    _SESSION_ROOT_ATTR,
    _UNDECLARED,
)
from arbor.stages.plan import load, plan_items
from arbor.stages.judging import _forge_is_the_adapter, forge_driver_flags
from arbor.stages.forged import builds, forge_reference_text


# ── the prompt ────────────────────────────────────────────────────────────────

STAGE_SYNTAX = (
    'STAGE: {"item": "<item ID>", "result": "pass|fail|stop", '
    '"measured": {"<the gate\'s measure>": 0.0, "<flag>": true}, '
    '"evidence": {"artifacts": ["iter_N/<file>"], "ledger": ["<ledger id>"]}}'
)


def _gate_bits(spec: dict, kind: Kind) -> list[str]:
    """What an item's gate asks, a phrase each: its measure, its flags, and what its kind asks of the iteration."""
    g, bits = spec.get("gate") or {}, []
    m = g.get("measure")
    if "reference" in g:
        bits.append(f"`{m}` within {g.get('tolerance_pct', 0)} % of {g['reference']}")
    if "min" in g:
        bits.append(f"`{m}` ≥ {g['min']}")
    if "max" in g:
        bits.append(f"`{m}` ≤ {g['max']}")
    flags = list(g.get("require") or []) + [f for f in kind.flags if f not in (g.get("require") or [])]
    if flags:
        bits.append(", ".join(f"`{f}`" for f in flags) + " true")
    if kind.points:
        bits.append(f"`points`, a table of at least {kind.points}")
    if kind.upstream:
        bits.append("`upstream_commit` named")
    if kind.keep:
        bits.append(f"declared {kind.intent} or stricter, and the iteration KEEPs")
    elif kind.booked:
        bits.append("a booked KEEP: `INTENT: WIN`, and a DONE line that cites the item")
    else:
        bits.append(f"declared {kind.intent} or stricter")
    return bits


def gate_text(spec: dict) -> str:
    """An item's gate in words, as the program shows it."""
    kind = KINDS[spec["stage"]]
    s = "; ".join(_gate_bits(spec, kind))
    stop = spec.get("stop")
    if stop:
        when = (
            f"`{stop['measure']}` {'<' if 'below' in stop else '>'} {stop.get('below', stop.get('above'))}"
            if stop.get("measure")
            else "declared"
        )
        s += f". Stop when {when}: {stop['status'].replace('_', ' ')}"
        if spec.get("stops_plan"):
            s += ", and the plan stops"
    if spec.get("attempts"):
        s += f". {spec['attempts']} failed attempt(s) kill it"
    if kind.booked:
        # What a served kernel under the bar comes to, and how a turn gives the stage up after one such reading: a
        # turn closed the item in a LEARN, which the map refused, then stopped it, and the kernel was killed.
        s += (
            ". A kernel served above the kept tree and under the bar is not killed: it closes below the floor "
            "and is kept for the sub-floor bundle. If such a reading is too far under the bar for another "
            "attempt to reach it, declare `stop` with a STAGE line: it closes the same way"
        )
    return s


def _rejected_lines(doc: dict) -> list[str]:
    """What the last iteration's lines were refused for, as a section's last block; nothing when none was."""
    rejected = [
        e for e in (doc.get("events") or []) if not e.get("ok") and e.get("iteration") == doc.get("last_events")
    ]
    if not rejected:
        return []
    return [
        "\n**Rejected last iteration** (fix and emit again):\n"
        + "\n".join(f"- {e.get('error')}" for e in rejected[-6:])
    ]


def _host_plan_words(lane: dict) -> tuple[str, str, str, str]:
    """The words of a map that was handed in, by who gave it: the section's title, the giver, how the directions
    were given, and what comes when every one is closed."""
    if lane.get("kind") == "work-order":
        return (
            "The work order",
            "master",
            f"Your master (order `{lane.get('run')}`) gave this worker these directions, and other workers",
            "this worker reports to its master. There is no plan file: these directions are the whole order.",
        )
    return (
        "The host's plan",
        "host",
        f"Your host (`{lane.get('run', 'host')}`) gave this campaign these directions, and other campaigns",
        "the campaign stops.",
    )


def _host_plan_line(d: dict) -> str:
    """One direction of a map that was handed in, as its section lists it."""
    line = (
        f"- [{'x' if d.get('status') in CLOSED else ' '}] `{d['id']}` ({d.get('kind', _INCREMENT)}) "
        f"**{str(d.get('status', OPEN)).upper()}** — {d.get('title', '')}"
    )
    if d.get("ceiling"):
        line += f" (ceiling {d['ceiling']})"
    if d.get("status") in CLOSED and d.get("why"):
        line += f". Why: {d['why']}"
    elif d.get("why"):
        line += f". {d['why']}"
    return line


def render_host_plan(doc: dict) -> str:
    """A campaign's share of directions it did not map: its host's (``component.plan``), or its master's (a work
    order, arbor/roles.py, whose lane has no plan file)."""
    title, giver, given, then = _host_plan_words(doc.get("lane") or {})
    dirs = doc.get("directions") or []
    n_closed = sum(1 for d in dirs if d.get("status") in CLOSED)
    lines = [
        f"## {title} — {n_closed} of {len(dirs)} directions closed\n",
        given + " work the rest of its map. Work these and nothing else: no dossier map of your own (a DIRECTIONS "
        "line is refused); the dossier serves these directions. Lead your DONE line with the direction's ID. Close "
        'one with `DIRECTION: {"id": …, "status": "done|killed|below_floor", "why": …, "evidence": '
        '{"iterations": [N], "ledger": […]}}`: the harness checks the evidence once that iteration has its '
        "verdict, and a done increment needs a KEEP whose DONE line cites it. Nothing reopens. A direction worth "
        f"working that is not here: propose it with DIRECTION (`kind` and `title`); it goes to the {giver}, not "
        f"onto this map. When every direction is closed, {then}\n",
        "**Directions:**",
    ]
    ranked = sorted(dirs, key=lambda d: (d.get("rank") is None, d.get("rank") or 0))
    lines += [_host_plan_line(d) for d in ranked]
    if doc.get("proposals"):
        lines.append(f"\nProposed to the {giver}: " + ", ".join(f"`{p['id']}`" for p in doc["proposals"]))
    lines += _rejected_lines(doc)
    return "\n".join(lines) + "\n"


#: Lanes of directions handed to the campaign, with no plan file: a host's share, a master's work order.
DIRECTION_LANES = ("host-plan", "work-order")


@dataclass(frozen=True)
class _Section:
    """What the lane's section is written from: the lane's map, the plan's items, its stage records, and the
    campaign with its state."""

    doc: dict
    items: dict
    st: dict
    state: object = None
    campaign: object = None


def _plan_read(root, doc: dict) -> tuple[dict, str]:
    """The plan's items for the lane's section, and why they cannot be read: "" when they can, and for a campaign
    with no session folder, which has none."""
    try:
        return (plan_items(root, doc) if root else {}), ""
    except ValueError as exc:
        return {}, str(exc)


def _lane_opening(lane: dict, n_closed: int, total: int) -> list[str]:
    """The section's heading, and what the lane is: its run and round, its pinned plan, and how an item is
    credited."""
    where = (
        f"lane `{lane.get('lane')}` of run `{lane['run']}`, round {lane.get('round')}"
        if lane.get("run")
        else "a single-node campaign seeded with one plan"
    )
    return [
        f"## The lane — `{lane.get('direction', '?')}`: {n_closed} of {total} items closed\n",
        f"This campaign is {where}. It works one {lane.get('kind') or _KERNEL_PLAN} plan and nothing else: "
        f"`{lane.get('plan') or PLAN_COPY}` in the session (pinned, sha256 {str(lane.get('plan_sha256'))[:12]}; "
        f"from `{lane.get('source', '?')}`). Each item has its own gate, which the harness applies; the "
        "campaign's A/B gate judges only the A/B items. Lead your DONE line with the item ID you worked: the "
        "harness credits the item from it.\n",
    ]


def _ready(dirs: list, status: dict) -> list:
    """The open items whose earlier items are all done."""
    return [d for d in dirs if d.get("status") == OPEN and all(status.get(a) == _DONE for a in d.get("after") or [])]


def _ready_item_lines(d: dict, sec: _Section) -> list[str]:
    """A ready item as the section shows it: its line with its gate, the lookup the lane owes before it, and for a
    reference stage what a forge asks of it."""
    doc, items, st, state, campaign = sec.doc, sec.items, sec.st, sec.state, sec.campaign
    lines = []
    spec = items.get(d["id"])
    lines.append(
        f"- `{d['id']}` {d.get('stage')} {KINDS[d['stage']].title if d.get('stage') in KINDS else ''}"
        f" — {d.get('title', '')}" + (f". Gate: {gate_text(spec)}." if spec else "")
    )
    from arbor.knowledge import owed

    due = owed.trigger(st, d["id"], builds(st, str(d.get("stage") or "")), doc.get("round_started") or 0)
    if due:
        lines.append(f"  {owed.owes_text(*due)}")
    checks = sorted(
        {f for it in items.values() for f in forge_driver_flags(it)} if _forge_is_the_adapter(campaign) else ()
    )
    told = forge_reference_text(campaign, state, doc, checks) if d.get("stage") == "S1" else ""
    if told:
        lines.append(f"  {told}")
    return lines


def _blocked_lines(dirs: list, status: dict) -> list[str]:
    """The open items that come after an item closed without passing, which nothing kills for the agent."""
    blocked = [
        d
        for d in dirs
        if d.get("status") == OPEN
        and any(status.get(a) in CLOSED and status.get(a) != _DONE for a in d.get("after") or [])
    ]
    if not blocked:
        return []
    return [
        "\n**Blocked for good** (an item each comes after closed without passing): "
        + ", ".join(f"`{d['id']}`" for d in blocked)
        + ". Nothing kills them for you: close each "
        "with a STAGE `stop` and its evidence once you know why its design cannot go on."
    ]


def _declare_lines() -> list[str]:
    """How a stage's result is declared and judged and how the lane closes, the same for every lane, and the
    heading of the items' list."""
    return [
        "\nDeclare a stage's result on its own line, with the numbers its gate reads and the evidence:\n",
        f"    {STAGE_SYNTAX}\n",
        (
            "The harness judges it at the start of the next iteration, after this one's verdict: the item must be "
            "ready (a `stop` may kill it unbuilt), the iteration's INTENT must fit the stage, every artifact must "
            "be this iteration's own: a file in its directory `iter_N/` whatever its date, or one written since "
            "the iteration started (paths relative to the session, or absolute), every ledger id must "
            "be in the ledger, and the numbers must clear the gate. A pass they do not clear is booked as a fail, "
            "with why. A/B items close from a booked KEEP whose DONE line cites them; no STAGE line is needed. "
            'An item without a stage closes with `DIRECTION: {"id": …, "status": …, "why": …, '
            '"evidence": {"iterations": [N], …}}`. Nothing reopens. A direction this plan lacks: propose it '
            "with DIRECTION (`kind` and `title`); it goes to the next round's map. Never write `stages.json` or "
            "`directions.json`. When every item has its verdict, the lane closes and the campaign stops.\n"
        ),
        "**Items:**",
    ]


def _item_line(d: dict, rec: dict) -> str:
    """One item of the lane as the section lists it, with its last attempt."""
    tries = rec.get("attempts") or []
    bits = [d.get("stage") or "item"]
    if d.get("after"):
        bits.append(f"after {', '.join(d['after'])}")
    line = (
        f"- [{'x' if d.get('status') in CLOSED else ' '}] `{d['id']}` ({'; '.join(bits)}) "
        f"**{str(d.get('status', OPEN)).upper()}** — {d.get('title', '')}"
    )
    if tries:
        last = tries[-1]
        line += (
            f" (attempts {len(tries)}; last: iteration {last['iteration']}, "
            f"{last.get('declared') or _UNDECLARED} → {last['harness']})"
        )
    if d.get("status") in CLOSED and d.get("why"):
        line += f". Why: {d['why']}"
    return line


def _lane_closing_lines(doc: dict, st: dict) -> list[str]:
    """The section's last blocks: the declarations that wait to be judged, what was proposed for the next round,
    and what the last iteration's lines were refused for."""
    lines = []
    waiting = st.get("pending") or []
    if waiting:
        lines.append(
            "\nWaiting to be judged: "
            + ", ".join(f"`{p['item']}` {p['result']} (iteration {p['iteration']})" for p in waiting)
        )
    if doc.get("proposals"):
        lines.append("\nProposed for the next round: " + ", ".join(f"`{p['id']}`" for p in doc["proposals"]))
    return lines + _rejected_lines(doc)


def render(doc: dict, state=None, campaign=None) -> str:
    """The lane's section of the program: its items, the ready ones with their gates, and STAGE."""
    lane = doc.get("lane") or {}
    if lane.get("kind") in DIRECTION_LANES:
        return render_host_plan(doc)
    dirs = doc.get("directions") or []
    root = getattr(campaign, _SESSION_ROOT_ATTR, None)
    n_closed = sum(1 for d in dirs if d.get("status") in CLOSED)
    items, plan_err = _plan_read(root, doc)
    st = (load(root) if root else None) or {"items": {}, "pending": []}
    status = {d["id"]: d.get("status") for d in dirs}
    lines = _lane_opening(lane, n_closed, len(dirs))
    if plan_err:
        lines.append(f"**The plan cannot be read:** {plan_err}. Stop and say so in your DONE line.\n")
    ready = _ready(dirs, status)
    if ready:
        lines.append("**Ready now:**")
        sec = _Section(doc, items, st, state, campaign)
        for d in ready:
            lines += _ready_item_lines(d, sec)
    lines += _blocked_lines(dirs, status)
    lines += _declare_lines()
    lines += [_item_line(d, st["items"].get(d["id"]) or {}) for d in dirs]
    lines += _lane_closing_lines(doc, st)
    return "\n".join(lines)
