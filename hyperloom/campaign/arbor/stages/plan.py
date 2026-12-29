# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stages: a plan's items and stage declarations as they are read, and the records' file.

A part of ``arbor.stages``, which gives every name here back; import from there.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from arbor import directions
from arbor.directions import OPEN

from arbor.stages.layout import (
    FILE,
    ITEM_RE,
    KINDS,
    PLAN_COPY,
    RESULTS,
    STOP_STATUSES,
    _ABOVE,
    _BELOW,
    _DONE,
    _ITEMS_HEAD,
    _KILLED,
    _MAX,
    _MIN,
    _REFERENCE,
    _REPLACE,
    _STAGE_HEAD,
    _TOLERANCE_PCT,
    _UTF8,
)

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.stages")


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ── the plan's ITEMS block ────────────────────────────────────────────────────


def _blocks(text: str) -> list[tuple[object, str | None]]:
    """Every ``ITEMS: [...]`` block in ``text``: (its JSON value, None) or (None, why it does not parse)."""
    out = []
    dec = json.JSONDecoder()
    for m in _ITEMS_HEAD.finditer(text or ""):
        rest = text[m.end() :]
        start = directions._JSON_START.match(rest).end()
        if start >= len(rest) or rest[start] != "[":
            continue  # "ITEMS:" in prose
        try:
            out.append((dec.raw_decode(rest[start:])[0], None))
        except ValueError as exc:
            out.append((None, f"ITEMS: not valid JSON ({exc})"))
    return out


def _rule(raw, what: str, keys: tuple[str, ...], iid: str) -> tuple[dict | None, str | None]:
    """A gate or a stop rule, checked for its keys and types."""
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        return None, f"{iid}: {what} is a JSON object"
    extra = sorted(set(raw) - set(keys))
    if extra:
        return None, f"{iid}: {what} has {', '.join(extra)}; it takes {', '.join(keys)}"
    for k in (_REFERENCE, _TOLERANCE_PCT, _MIN, _MAX, _BELOW, _ABOVE):
        if k in raw and not _num(raw[k]):
            return None, f"{iid}: {what}.{k} is a number"
    numeric = [k for k in (_REFERENCE, _MIN, _MAX, _BELOW, _ABOVE) if k in raw]
    if numeric and not str(raw.get("measure") or "").strip():
        return None, f"{iid}: {what} names the measure its {numeric[0]} applies to"
    if "tolerance_pct" in raw and "reference" not in raw:
        return None, f"{iid}: {what}.tolerance_pct needs a reference"
    if "require" in raw and (
        not isinstance(raw["require"], list) or not all(isinstance(x, str) and x.strip() for x in raw["require"])
    ):
        return None, f"{iid}: {what}.require is a list of flag names"
    return dict(raw), None


def _gate_and_stop(raw: dict, iid: str, stage: str) -> tuple[dict | None, dict | None, str | None]:
    """An item's gate and its stop rule, checked: (the gate, the stop rule, None), or (None, None, why not)."""
    gate, err = _rule(raw.get("gate"), "gate", ("measure", _REFERENCE, _TOLERANCE_PCT, _MIN, _MAX, "require"), iid)
    if err:
        return None, None, err
    if gate and KINDS[stage].booked:
        return None, None, f"{iid}: {stage} is judged by the campaign's own gate; it carries none of its own"
    stop, err = _rule(raw.get("stop"), "stop", ("measure", _BELOW, _ABOVE, "status"), iid)
    if err:
        return None, None, err
    if stop is not None:
        if stop.get("measure") and ("below" in stop) == ("above" in stop):
            return None, None, f"{iid}: stop takes one of below or above"
        stop["status"] = str(stop.get("status") or _KILLED).strip().lower()
        if stop["status"] not in STOP_STATUSES:
            return None, None, f"{iid}: stop.status is one of {', '.join(STOP_STATUSES)}"
    return gate, stop, None


def _item(raw) -> tuple[dict | None, str | None]:
    if not isinstance(raw, dict):
        return None, "not a JSON object"
    iid = str(raw.get("id", "")).strip().lower()
    if not ITEM_RE.match(iid):
        return None, f"id {raw.get('id')!r} is not an item ID (s1, c.s2, …)"
    stage = str(raw.get("stage", "")).strip().upper()
    if stage not in KINDS:
        return None, f"{iid}: stage {raw.get('stage')!r} is not one of {', '.join(KINDS)}"
    after = raw.get("after") or []
    after = [str(a).strip().lower() for a in (after if isinstance(after, list) else [after])]
    if iid in after:
        return None, f"{iid}: comes after itself"
    gate, stop, err = _gate_and_stop(raw, iid, stage)
    if err:
        return None, err
    attempts = raw.get("attempts")
    if attempts is not None and (isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1):
        return None, f"{iid}: attempts is a whole number of at least 1"
    if not isinstance(raw.get("stops_plan", False), bool):
        return None, f"{iid}: stops_plan is true or false"
    return {
        "id": iid,
        "stage": stage,
        "title": str(raw.get("title") or "").strip()[:160],
        "after": after,
        "gate": gate or {},
        "stop": stop,
        "stops_plan": bool(raw.get("stops_plan")),
        "attempts": attempts,
    }, None


def validate_items(raw) -> tuple[list[dict], list[str]]:
    """A plan's items, or every reason they are refused (a block is taken whole or not at all)."""
    if not isinstance(raw, list) or not raw:
        return [], ["ITEMS: expected a non-empty list of items"]
    items, errs, seen = [], [], set()
    for i, r in enumerate(raw):
        it, err = _item(r)
        if err:
            errs.append(f"ITEMS[{i}]: {err}")
        elif it["id"] in seen:
            errs.append(f"ITEMS[{i}]: {it['id']} appears twice")
        else:
            seen.add(it["id"])
            items.append(it)
    if not errs:
        errs = [
            f"{it['id']} comes after {a}, which is not an item" for it in items for a in it["after"] if a not in seen
        ]
    if not errs:
        cyc = directions._cycle([{"id": it["id"], "depends_on": it["after"]} for it in items])
        if cyc:
            errs = [f"an after cycle: {' -> '.join(cyc)}"]
    return ([], errs[:8]) if errs else (items, [])


def parse_items(text: str) -> tuple[list[dict], list[str]]:
    """The plan's one ITEMS block, validated: (items, []) or ([], why not)."""
    blocks = _blocks(text)
    if not blocks:
        return [], ["no ITEMS block (the plan's ## Items section)"]
    if len(blocks) > 1:
        return [], [f"{len(blocks)} ITEMS blocks; a plan carries one"]
    raw, err = blocks[0]
    return ([], [err]) if err else validate_items(raw)


# ── the agent's STAGE lines ───────────────────────────────────────────────────


def _declaration(raw) -> tuple[dict | None, str | None]:
    if not isinstance(raw, dict):
        return None, "not a JSON object"
    iid = str(raw.get("item", "")).strip().strip("`").lower()
    if not directions.ID_RE.match(iid):
        return None, f"item {raw.get('item')!r} is not a lane item ID (<direction>.<item>)"
    result = str(raw.get("result", "")).strip().lower()
    if result not in RESULTS:
        return None, f"{iid}: result {raw.get('result')!r} is not pass, fail or stop"
    measured = raw.get("measured") or {}
    if not isinstance(measured, dict):
        return None, f"{iid}: measured is a JSON object of the numbers and flags the gate reads"
    if len(json.dumps(measured, default=str)) > 4000:
        return None, f"{iid}: measured is over 4000 characters; put the table in an artifact"
    ev = raw.get("evidence") or {}
    if not isinstance(ev, dict):
        return None, f'{iid}: evidence is {{"artifacts": [...], "ledger": [...]}}'
    evidence = {}
    for k in ("artifacts", "ledger", "knowledge"):
        v = ev.get(k)
        if v is not None:
            v = [str(x).strip()[:300] for x in (v if isinstance(v, list) else [v]) if str(x).strip()]
            if v:
                evidence[k] = v[:20]
    return {"item": iid, "result": result, "measured": measured, "evidence": evidence}, None


def parse_stage_lines(output: str) -> tuple[list[dict], list[str]]:
    """``STAGE: {...}`` lines, as ``arbor.directions.parse_agent_lines`` reads DIRECTION."""
    out, errs = [], []
    dec = json.JSONDecoder()
    text = output or ""
    for m in _STAGE_HEAD.finditer(text):
        rest = text[m.end() :]
        start = directions._JSON_START.match(rest).end()
        if start >= len(rest) or rest[start] != "{":
            errs.append("STAGE: no JSON object after the colon")
            continue
        try:
            raw, _ = dec.raw_decode(rest[start:])
        except ValueError as exc:
            errs.append(f"STAGE: not valid JSON ({exc})")
            continue
        e, err = _declaration(raw)
        (out.append(e) if e else errs.append(f"STAGE: {err}"))
    return out, errs


# ── the file ──────────────────────────────────────────────────────────────────


def load(root) -> dict | None:
    p = Path(root) / FILE
    if not p.is_file():
        return None
    try:
        st = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return st if isinstance(st, dict) and isinstance(st.get("items"), dict) else None


def save(root, st: dict) -> None:
    p = Path(root) / FILE
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(st, indent=1, default=str) + "\n")
    os.replace(tmp, p)


def plan_items(root, doc: dict) -> dict[str, dict]:
    """The pinned plan's items by lane ID, each with its place in the plan. ValueError when it cannot be trusted."""
    lane = doc.get("lane") or {}
    name = lane.get("plan") or PLAN_COPY
    path = Path(name) if os.path.isabs(name) else Path(root) / name
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"the lane's plan cannot be read: {exc}") from exc
    sha = hashlib.sha256(data).hexdigest()
    pinned = lane.get("plan_sha256") or ""
    if sha != pinned:
        raise ValueError(
            f"the lane's plan {path.name} changed since it was pinned (sha256 {sha[:12]}, "
            f"pinned {pinned[:12]}): nothing is judged until the lane is seeded again"
        )
    items, errs = parse_items(data.decode(_UTF8, errors=_REPLACE))
    if errs:
        raise ValueError(f"the lane's plan has no valid ITEMS: {'; '.join(errs[:3])}")
    pre = f"{lane.get('direction')}."
    return {pre + it["id"]: {**it, "after": [pre + a for a in it["after"]], "index": k} for k, it in enumerate(items)}


def rewrite_snr_db(specs) -> float | None:
    """The first SNR bar a rewrite's plan sets: the ``min`` of the first item, in plan order, whose gate measures
    ``snr_db``. None when the plan sets none, or sets something that is no bar (not a finite number above 0).

    ``specs``: the plan's items (``plan_items``' dict, or a list of an item's ``spec``). It is handed to a forge
    with its item, so that a later forged stage is held to the bar the plan set for the first one: read from the
    pinned plan, never from a file of the forge's workspace."""
    items = list(specs.values()) if isinstance(specs, dict) else list(specs or [])
    if items and all(isinstance(s, dict) and isinstance(s.get("index"), int) for s in items):
        items.sort(key=lambda s: s["index"])
    for spec in items:
        gate = (spec or {}).get("gate") or {}
        low = gate.get("min")
        if gate.get("measure") == "snr_db":
            if isinstance(low, bool) or not isinstance(low, (int, float)):
                return None
            low = float(low)
            return low if math.isfinite(low) and low > 0 else None
    return None


# ── capture: after the agent ──────────────────────────────────────────────────


def capture(root, output: str, iteration: int) -> list[dict]:
    """Keep this iteration's STAGE lines for ``settle``; return what happened, as map events. Never raises."""
    try:
        st = load(root)
        decls, errs = parse_stage_lines(output)
        if st is None:
            return (
                [
                    {
                        "iteration": iteration,
                        "ok": False,
                        "error": "STAGE: this lane has no stage items (no stages.json); close items with DIRECTION",
                    }
                ]
                if decls or errs
                else []
            )
        events = [{"iteration": iteration, "ok": False, "error": e} for e in errs]
        last: dict[str, dict] = {}  # one declaration per item per iteration: the last
        for d in decls:
            if d["item"] in st["items"]:
                last[d["item"]] = d
            else:
                events.append(
                    {
                        "iteration": iteration,
                        "ok": False,
                        "id": d["item"],
                        "error": f"{d['item']} is not an item of this lane",
                    }
                )
        if last:
            now = time.time()
            st["pending"] = (st.get("pending") or []) + [
                {**d, "iteration": iteration, "ts": now} for d in last.values()
            ]
            save(root, st)
        events += [
            {
                "iteration": iteration,
                "ok": True,
                "id": d["item"],
                "note": f"STAGE {d['result']}, judged once iteration {iteration} has its verdict",
            }
            for d in last.values()
        ]
        return events
    except Exception as exc:  # a stage record must not cost the iteration
        _logger.debug("the turn's STAGE lines were not recorded", exc_info=True)
        return [{"iteration": iteration, "ok": False, "error": f"STAGE lines not recorded: {exc}"}]


# ── settle: at the next advance ───────────────────────────────────────────────


def _intent(row: dict | None) -> str:
    if not row:
        return ""
    from arbor.measure.intents import resolve

    return resolve(row.get("intent") or row.get("claim_class")).name


def next_item(doc: dict | None) -> dict | None:
    """The first open item, in plan order, whose ``after`` items are done; else the first open one."""
    dirs = (doc or {}).get("directions") or []
    status = {d["id"]: d.get("status") for d in dirs}
    open_ = [d for d in dirs if d.get("status") == OPEN]
    ready = [d for d in open_ if all(status.get(a) == _DONE for a in d.get("after") or [])]
    return (ready or open_ or [None])[0]


def waives_learn_cap(doc: dict | None) -> bool:
    """True while the lane's next item is a measuring stage (S1-S3 and their kin)."""
    d = next_item(doc)
    kind = KINDS.get(str((d or {}).get("stage") or ""))
    return bool(kind and kind.learn)
