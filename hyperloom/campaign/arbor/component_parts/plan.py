# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: the host's plan and a master's deal.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import json
from pathlib import Path

from arbor.component_parts.names import _HOST
from arbor.component_parts.config import block, is_component


# ── the host's plan: this campaign's share of the directions ──────────────────

def plan_entries(config) -> tuple[list[dict], list[str]]:
    """``component.plan``: the directions this campaign works, and what is wrong with them.

    A host running several Arbors from one set of directions gives each its share. The plan
    is a list of directions in the
    form a DIRECTIONS line takes (``{"id": "m-<component>", "kind": "increment"|"rewrite",
    "title": ..., "why"?, "rank"?, "ceiling"?}``), or ``{"directions": [...]}``, or the path
    of a JSON file holding either. Every entry is open; ids are unique.
    """
    from arbor import directions
    raw = block(config).get("plan")
    if raw is None:
        return [], []
    if isinstance(raw, str):
        try:
            raw = json.loads(Path(raw).read_text())
        except (OSError, ValueError) as exc:
            return [], [f"component.plan: {raw} cannot be read: {exc}"]
    items = raw.get("directions") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        return [], ['component.plan must be a non-empty list of directions, {"directions": [...]}, '
                    "or the path of a JSON file holding either"]
    out, errors, seen = [], [], set()
    for i, item in enumerate(items):
        e, err = directions._entry(item, listed=True)
        if err:
            errors.append(f"component.plan[{i}]: {err}")
        elif e["status"] != directions.OPEN:
            errors.append(f"component.plan[{i}]: {e['id']} is {e['status']}: a plan gives open directions")
        elif e["id"] in seen:
            errors.append(f"component.plan[{i}]: {e['id']} appears twice")
        else:
            seen.add(e["id"])
            out.append(e)
    return (out, errors) if not errors else ([], errors)


def seed_plan(config, session_dir) -> str | None:
    """The session's map from ``component.plan``, once: a lane of the host's directions.

    A lane's map (arbor/directions.py) is the shape: on whatever the pack's skills, no
    bootstrap or update round, no DIRECTIONS restatement, a direction the agent adds goes to
    ``proposals`` (for the host), each closes on checked evidence (a done increment needs a
    KEEP that cites it), and when all are closed the campaign stops (``done``). A session that
    already has a map keeps it: a resume works the plan it started with. Returns what was done,
    for the log; None without a plan.
    """
    from arbor import directions
    if not is_component(config):
        return None
    entries, errors = plan_entries(config)
    if errors or not entries:
        return None
    session = Path(session_dir)
    session.mkdir(parents=True, exist_ok=True)
    doc, _ = directions.load(session)
    if doc is not None:
        return f"the host's plan: kept the map this session already has ({len(doc.get('directions') or [])} directions)"
    host = block(config).get("host") or _HOST
    directions.seed_lane(session, entries, {"run": host, "lane": host, "kind": "host-plan",
                                            "source": "component.plan"})
    return (f"the host's plan: this campaign works {len(entries)} directions "
            f"({', '.join(e['id'] for e in entries)}) and nothing else")


def deal_plan(config, session_dir, at: int) -> str | None:
    """``arbor run --exit-at-handover``: the directions of ``component.plan`` the session's lane does not hold yet,
    added open from iteration ``at``. A host that deals its map share by share relaunches the branch with its next
    share as the plan; without the flag a resume keeps the plan it started with (``seed_plan``). What was done, for
    the log; None when nothing was added."""
    from arbor import directions
    if not is_component(config):
        return None
    entries, errors = plan_entries(config)
    if errors or not entries:
        return None
    doc, _ = directions.load(session_dir)
    if not directions.is_lane(doc) or doc.get("phase") != "active":
        return None
    added = directions.deal_into_lane(Path(session_dir), doc, entries, at)
    return f"the host's plan: {len(added)} directions dealt to this session ({', '.join(added)})" if added else None
