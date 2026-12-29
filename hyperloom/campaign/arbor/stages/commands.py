# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stages: a lane seeded and a session shown.

A part of ``arbor.stages``, which gives every name here back; import from there.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from arbor import directions
from arbor.directions import OPEN

from arbor.stages.layout import (
    FILE,
    FORGE_KEY,
    KINDS,
    PLAN_COPY,
    VERSION,
    _FORGE_AUTO,
    _INCREMENT,
    _INCREMENT_LANE,
    _KERNEL_PLAN,
    _LOOKUPS_OWED,
    _REPLACE,
    _UNDECLARED,
    _UTF8,
)
from arbor.stages.plan import load, parse_items, save


# ── seed: one plan as one campaign ────────────────────────────────────────────


@dataclass(frozen=True)
class Seeding:
    """How a lane is seeded: its kind, the run it belongs to with the round and its ID there, whether a map the
    session has is replaced, and whether the lane owes knowledge lookups."""

    kind: str = _KERNEL_PLAN
    run: str | None = None
    round_no: int = 1
    lane_id: str | None = None
    force: bool = False
    lookups: bool = False


def _seed_checked(cfg: dict, direction: str, session, kind: str) -> tuple[Path, str]:
    """The session's folder and the direction's ID for a lane to seed. A config that names no session, an ID
    that is no map ID and a kind that is no lane's are refused, in that order."""
    root = Path(session or cfg.get("session_root") or "")
    if not str(session or cfg.get("session_root") or ""):
        raise ValueError("the config names no session_root: give --session")
    did = direction.strip().lower()
    if not directions.ID_RE.match(did):
        raise ValueError(f"{direction!r} is not a map ID (m-<component>)")
    if kind not in directions.LANES:
        raise ValueError(f"kind {kind!r} is not one of {', '.join(directions.LANES)}")
    return root, did


def _seed_start(root: Path) -> int:
    """The iteration a seeded lane starts at: the one after the session's last, 1 in a session that has run
    none."""
    start = 1
    if (root / "session.json").is_file():
        from arbor.state import CampaignState

        start = CampaignState.load(root / "session.json").iteration + 1
    return start


def _seed_map(did: str, items: list, how: Seeding, pinned: dict, start: int) -> dict:
    """The lane's map as it is seeded: the plan's items as its directions, each open, and the lane's own record
    with the plan as it is pinned (``pinned``: its copy's name, its sha256 and where it came from)."""
    kind, run, round_no, lane_id = how.kind, how.run, how.round_no, how.lane_id
    sha, source = pinned["sha256"], pinned["source"]
    now = time.time()
    item_kind = _INCREMENT if kind == _INCREMENT_LANE else "rewrite"
    doc = directions.new_doc()
    doc.update(
        scope="lane",
        phase="active",
        map_round=round_no,
        round_started=start,
        round_started_ts=now,
        phase_started_ts=now,
        lane={
            "run": run,
            "round": round_no,
            "lane": lane_id or did,
            "direction": did,
            "kind": kind,
            "plan": PLAN_COPY,
            "plan_sha256": sha,
            "source": source,
        },
        directions=[
            {
                "id": f"{did}.{it['id']}",
                "kind": item_kind,
                "title": it["title"] or f"{it['stage']} {KINDS[it['stage']].title}",
                "stage": it["stage"],
                "after": [f"{did}.{a}" for a in it["after"]],
                "status": OPEN,
                "why": "",
                "added_at": start,
                "closed_at": None,
                **directions.first_seen(f"{did}.{it['id']}", start, round_no),
                "worked": [],
                "keeps": [],
                "flagged": False,
            }
            for it in items
        ],
    )
    from arbor import profile_gate

    doc["profile_gate"] = profile_gate.lane_note("parallel" if run else "seeded")
    return doc


def _seed_records(did: str, items: list, pinned: dict, cfg: dict, lookups: bool) -> dict:
    """The lane's stage records as they are seeded: every item open with no attempt; that the lane owes lookups,
    when it was seeded so or the config says so; and that its S2 and S3 are a forge's, when the config's policy
    says so."""
    from arbor.knowledge import owed

    return {
        "version": VERSION,
        "plan": pinned,
        "items": {f"{did}.{it['id']}": {"stage": it["stage"], "status": OPEN, "attempts": []} for it in items},
        "pending": [],
        **({owed.KEY: owed.OWED} if lookups or owed.wanted(cfg) else {}),
        # A session seeded as one lane reads the config's own policy: a pack's default is not known here.
        **(
            {FORGE_KEY: _FORGE_AUTO}
            if str((cfg.get("policy") or {}).get("kernel_forge") or "").strip().lower() == _FORGE_AUTO
            else {}
        ),
    }


def seed(config, direction: str, plan, session=None, how: Seeding | None = None) -> Path:
    """Make a campaign's session one lane: the lane's map, ``stages.json`` and a pinned copy of the plan. ``how``:
    the lane's kind and its place in a run, whether a map that is there is replaced, and whether the lane owes
    knowledge lookups (arbor/knowledge/owed.py), which the config's ``knowledge.lookups: "owed"`` makes it too."""
    how = how or Seeding()
    cfg = json.loads(Path(config).read_text())
    root, did = _seed_checked(cfg, direction, session, how.kind)
    data = Path(plan).read_bytes()
    items, errs = parse_items(data.decode(_UTF8, errors=_REPLACE))
    if errs:
        raise ValueError(f"{plan}: " + "; ".join(errs))
    root.mkdir(parents=True, exist_ok=True)
    if (root / directions.FILE).exists() and not how.force:
        raise FileExistsError(f"{root / directions.FILE} exists: this session has a map (--force replaces it)")
    for stale in (directions.LANE_FILE, FILE):
        (root / stale).unlink(missing_ok=True)
    (root / PLAN_COPY).write_bytes(data)
    pinned = {"path": PLAN_COPY, "sha256": hashlib.sha256(data).hexdigest(), "source": str(plan)}
    doc = _seed_map(did, items, how, pinned, _seed_start(root))
    directions.save(root, doc)
    save(root, _seed_records(did, items, pinned, cfg, how.lookups))
    return root


# ── the command line ──────────────────────────────────────────────────────────


def _order(items: list[dict]) -> list[str]:
    return directions.topo_order([{"id": it["id"], "depends_on": it["after"]} for it in items])


def _group(campaign_map) -> str | None:
    """The lane's group, as the campaign's map records it (arbor/stretch/, with a forge): the rewrites that take
    their stages up to S3 together, in turn order, and which of them had their turn in the round that runs. None
    without one. A map a person has edited may hold anything: what does not read as a group gives nothing."""
    from arbor import stretch

    record = campaign_map.get(stretch.RECORD) if isinstance(campaign_map, dict) else None
    grp = record.get(stretch.GROUP) if isinstance(record, dict) else None
    ids = grp.get("rewrites") if isinstance(grp, dict) else None
    if not isinstance(ids, list) or not ids:
        return None
    turned = [i for i in grp.get("turned") or [] if i in ids] if isinstance(grp.get("turned"), list) else []
    waiting = [i for i in ids if i not in turned]
    return (
        f"the lane's group, formed at iteration {grp.get('formed')}: {', '.join(map(str, ids))}. In the round "
        f"that runs, "
        + (f"{', '.join(map(str, turned))} had their turn" if turned else "none has had its turn yet")
        + (f"; still to come: {', '.join(map(str, waiting))}" if waiting and turned else "")
    )


def _found_records(folder: Path):
    """The records of what the lane found, one a file of ``folder``, in the files' order. A file that cannot be
    read, or holds no object, is passed over."""
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            rec = json.loads(path.read_text(encoding=_UTF8))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        yield rec


def _found_lines(rec: dict) -> list[str]:
    """What the lane found for one rewrite: its line, its items, and each item's attempts."""
    out = []
    # A file a person has edited may hold anything: what is not an object is passed over, as the file itself is.
    last = rec.get("last_stretch") if isinstance(rec.get("last_stretch"), dict) else {}
    out.append(
        f"rewrite {rec.get('rewrite')} ({rec.get('status')}): {rec.get('stretches')} stretch(es), the "
        f"last over iterations {last.get('from')} to {last.get('to')}: {rec.get('why')}"
    )
    items = rec.get("items") if isinstance(rec.get("items"), list) else []
    for item in (x for x in items if isinstance(x, dict)):
        out.append(
            f"  {str(item.get('id')):<40} {str(item.get('stage') or ''):<9} "
            f"{str(item.get('status') or OPEN):<12} {str(item.get('why') or '')[:160]}".rstrip()
        )
        attempts = item.get("attempts") if isinstance(item.get("attempts"), list) else []
        for a in (x for x in attempts if isinstance(x, dict)):
            why = a.get("why") if isinstance(a.get("why"), list) else []
            out.append(
                f"      it {a.get('iteration')}: {a.get('declared') or _UNDECLARED} -> {a.get('harness')}"
                + (f" ({'; '.join(map(str, why))})" if why else "")
            )
    return out


def _parked(root) -> str | None:
    """A lane that takes turns with its campaign (arbor/stretch/), between two stretches: the campaign's map is
    back, and the stretch's own files went with it. What the lane has found for each rewrite stays in
    ``<session>/kernel_lane/``, and is shown from there, with the lane's group when the map has one; None when
    there is nothing."""
    from arbor import stretch

    folder = Path(root) / stretch.FOUND_DIR
    group = _group(directions.load(root)[0])
    out = [group] if group else []
    for rec in _found_records(folder):
        out += _found_lines(rec)
    if not out or out == [group]:
        return (
            None
            if not group
            else "\n".join(
                [
                    "a kernel lane that takes turns, between its stretches: the campaign's map is back. It has found "
                    "nothing yet.",
                    group,
                ]
            )
        )
    return "\n".join(
        [
            f"a kernel lane that takes turns, between its stretches: the campaign's map is back. What it "
            f"has found so far ({folder}):",
            *out,
        ]
    )


def _attempt_notes(a: dict) -> str:
    """What an attempt notes beside its result, for ``show``: a stage that passed under the plan's bar, one held
    to its in-situ reading against a stale plan figure, one that read an earlier reference turn's artifacts."""
    said = []
    bar, ref = a.get("plan_bar"), a.get("plan_reference")
    if isinstance(bar, dict):
        said.append(
            f"passed under the plan's bar: {bar.get('measure')} {bar.get('value')} < {bar.get('min')}, "
            f"correct and faster in each of {bar.get('cases')} cases (the least {bar.get('slowest')}x); "
            f"the A/B decides"
        )
    if isinstance(ref, dict):
        said.append(
            f"held to its in-situ reading: the plan's reference {ref.get('reference')} is {ref.get('off_pct')} % off"
        )
    if a.get("shared"):
        said.append(f"read an earlier reference turn's {', '.join(map(str, a['shared']))}")
    return "".join(f" [{s}]" for s in said)


def _shown_item_lines(d: dict, st: dict) -> list[str]:
    """An item's line for ``show``, and a line for each of its attempts."""
    out = [
        f"  {d['id']:<40} {str(d.get('stage') or ''):<9} {d.get('status', OPEN):<12} {directions.dur(d.get('wall_s'))}"
    ]
    for a in (st["items"].get(d["id"]) or {}).get("attempts") or []:
        out.append(
            f"      it {a['iteration']}: {a.get('declared') or _UNDECLARED} -> {a['harness']}"
            + (f" ({'; '.join(a.get('why') or [])})" if a.get("why") else "")
            + _attempt_notes(a)
        )
    return out


def _shown_parked_lines(doc: dict) -> list[str]:
    """For a stretch of a campaign's lane, whose map is parked in this one: whose turn the stretch is, and the
    lane's group. With a forge the lane takes a group of rewrites through their first stages in turns, and this
    stretch may be one rewrite's turn. Nothing for a lane that parks no map."""
    parked = doc.get("parked") if isinstance(doc.get("parked"), dict) else None
    if not parked:
        return []
    out = []
    group = _group(parked.get("map"))
    if parked.get("turn"):
        out.append(
            f"  this stretch is {parked.get('rewrite')}'s turn in its group: it ends when the stage "
            f"item of this round is judged"
        )
    if group:
        out.append(f"  {group}")
    return out


def show(root) -> str:
    doc, err = directions.load(root)
    if err or not directions.is_lane(doc):
        return err or _parked(root) or f"{root}: no lane here (no directions.json with scope lane)"
    st = load(root) or {"items": {}, "pending": []}
    lane = doc.get("lane") or {}
    out = [
        f"lane {lane.get('lane')} ({lane.get('kind')}): {lane.get('direction')}, plan {lane.get('source')}, "
        f"phase {doc.get('phase')}" + (", knowledge lookups owed" if st.get("lookups") == _LOOKUPS_OWED else "")
    ]
    for d in doc.get("directions") or []:
        out += _shown_item_lines(d, st)
    for p in st.get("pending") or []:
        out.append(f"  waiting: {p['item']} {p['result']} (iteration {p['iteration']})")
    out += _shown_parked_lines(doc)
    if (Path(root) / directions.LANE_FILE).is_file():
        out.append(f"  closed: {Path(root) / directions.LANE_FILE}")
    return "\n".join(out)
