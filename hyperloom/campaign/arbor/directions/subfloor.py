# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Sub-floor ideas, priced with their memory, kept and served together.

A probe that finds an idea too small for the bar closes its direction ``below_floor``, and the
idea used to end there. Several such ideas can add up to more than the bar, and an idea that frees
GPU memory is worth more than its speed: the memory goes to the KV cache.

Two rules, each a pack or config ``policy`` knob, off by default:

- ``count_memory: 1``. A direction closed ``killed`` or ``below_floor`` needs a ``MEMORY:`` line
  for it in the same output: the GPU memory per GPU it frees (positive) or costs (negative),
  and how that was found. Memory is priced at ``mem_gain_pct_per_gib`` (% of throughput per GiB
  freed per GPU; the campaign measures it from a memory KEEP), and a below_floor close whose
  speed plus memory clears the bar is refused: it is a candidate, not a closure.
- ``subfloor_bundle_pct: X`` (> 0). A ``below_floor`` close needs a ``SUBFLOOR:`` line for it
  (its speed ceiling and what would ship). Its entry joins ``<session>/subfloor.json``; once the
  open entries' estimates sum to X %, the bundle is due: the prompt says so, a PROBE is held to
  the bar as a change, and the iteration that serves the bundle names the ids it carries with
  ``SUBFLOOR_SERVED: [...]``. An entry it leaves out stays open, and the bundle is not due again
  until another idea joins it.

Agent lines::

    MEMORY: {"id": "m-x", "mib_per_gpu": 256, "basis": "a buffer replicated on every rank, sharded"}
    SUBFLOOR: {"id": "m-x", "speed_pct": 0.3, "ships": "the patch that shards it"}
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

#: Decimal places an estimate in percent is rounded to.
_PCT_DECIMALS = 4
#: An entry's status until it ships or is dropped.
_OPEN = "open"

FILE = "subfloor.json"
_HEAD = re.compile(r"(?m)^[ \t>*_`#-]*(MEMORY|SUBFLOOR)[*_`]*[ \t]*:[*_`]*")
_JSON_START = re.compile(r"[\s`]*(?:json\b)?[\s`]*", re.I)
_CLOSING = ("killed", "below_floor")


def _policy(name: str, campaign=None, state=None, default: float = 0.0) -> float:
    from arbor import directions

    return directions.policy_value(name, campaign, state, float, default)


def counts_memory(campaign, state=None) -> bool:
    return _policy("count_memory", campaign, state) > 0


def bundle_pct(campaign, state=None) -> float:
    return _policy("subfloor_bundle_pct", campaign, state)


def enabled(campaign, state=None) -> bool:
    return counts_memory(campaign, state) or bundle_pct(campaign, state) > 0


def floor_pct(campaign) -> float:
    """The bar a KEEP clears, in %: the objective's threshold_rel, the gate's own (a host's bar is written into it),
    with the gate's default."""
    try:
        rel = float(campaign.pack.objective.get("measurement", {}).get("threshold_rel", 1.01))
    except (AttributeError, TypeError, ValueError):
        rel = 1.01
    return round((rel - 1) * 100, _PCT_DECIMALS)


def mem_pct(mib: float, campaign, state=None) -> float:
    return round(mib / 1024 * _policy("mem_gain_pct_per_gib", campaign, state), _PCT_DECIMALS)


def parse(output: str) -> tuple[dict, dict, list[str]]:
    """The output's MEMORY and SUBFLOOR lines by id, and the errors."""
    mem, sub, errors = {}, {}, []
    dec = json.JSONDecoder()
    text = output or ""
    for m in _HEAD.finditer(text):
        word = m.group(1).upper()
        rest = text[m.end() :]
        start = _JSON_START.match(rest).end()
        try:
            raw, _ = dec.raw_decode(rest[start:])
        except ValueError as exc:
            errors.append(f"{word}: not valid JSON ({exc})")
            continue
        did = str(raw.get("id") or "").strip().strip("`").lower() if isinstance(raw, dict) else ""
        if not did:
            errors.append(f"{word}: names no id")
            continue
        try:
            if word == "MEMORY":
                if not str(raw.get("basis") or "").strip():
                    errors.append(f"MEMORY {did}: says how the memory was found (basis)")
                    continue
                mem[did] = {"mib_per_gpu": _finite(raw["mib_per_gpu"]), "basis": str(raw["basis"])[:300]}
            else:
                if not str(raw.get("ships") or "").strip():
                    errors.append(f"SUBFLOOR {did}: says what would ship (ships)")
                    continue
                sub[did] = {"speed_pct": _finite(raw["speed_pct"]), "ships": str(raw["ships"])[:300]}
        except (KeyError, TypeError, ValueError):
            need = "mib_per_gpu" if word == "MEMORY" else "speed_pct"
            errors.append(f"{word} {did}: {need} must be a number")
    return mem, sub, errors


def _finite(v) -> float:
    """A number the bundle can sum and ``subfloor.json`` can hold: not a bool, NaN or an infinity."""
    if isinstance(v, bool):
        raise TypeError(v)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError(v)
    return x


def load(root) -> dict:
    p = Path(root) / FILE
    try:
        doc = json.loads(p.read_text())
        if isinstance(doc, dict) and isinstance(doc.get("entries"), list):
            return doc
    except (OSError, ValueError):  # no file, or one that does not read: no entries
        pass
    return {"entries": []}


def save(root, doc: dict) -> None:
    p = Path(root) / FILE
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2))
    tmp.replace(p)


def open_entries(root) -> list[dict]:
    return [e for e in load(root)["entries"] if e.get("status") == _OPEN]


def total(root) -> float:
    return round(sum(e.get("estimate_pct", 0.0) for e in open_entries(root)), _PCT_DECIMALS)


def due(root, campaign, state=None) -> bool:
    """The open estimates reach the knob, and an idea joined since the last served line: an entry that change left
    out does not hold the bundle due by itself."""
    pct = bundle_pct(campaign, state)
    doc = load(root)
    entries = [e for e in doc["entries"] if e.get("status") == _OPEN]
    last = doc.get("served_at")
    fresh = last is None or any(e.get("iteration", 0) >= last for e in entries)
    return pct > 0 and bool(entries) and fresh and total(root) >= pct


def check_close(e: dict, mem: dict, sub: dict, campaign, state=None) -> str | None:
    """Why a DIRECTION close may not stand, or None. ``e`` is the parsed close."""
    status, did = e.get("status"), e.get("id")
    if status not in _CLOSING:
        return None
    m = mem.get(did)
    if counts_memory(campaign, state) and m is None:
        return (
            f"{did}: a {status} close needs a MEMORY line for it: the GPU memory per GPU the idea "
            f"frees or costs, and how it was found. Memory freed goes to the KV cache"
        )
    if status != "below_floor":
        return None
    est = (sub[did]["speed_pct"] if did in sub else 0.0) + (mem_pct(m["mib_per_gpu"], campaign, state) if m else 0.0)
    floor = floor_pct(campaign)
    if counts_memory(campaign, state) and est >= floor:
        return (
            f"{did}: speed plus memory comes to {est:.2f} %, at or above the {floor:.2f} % bar: "
            f"it is a candidate, not below the floor. Serve it"
        )
    if bundle_pct(campaign, state) > 0 and did not in sub:
        return (
            f"{did}: a below_floor close needs a SUBFLOOR line for it (speed_pct, and what ships), "
            f"so the idea joins the bundle instead of ending here"
        )
    return None


@dataclass(frozen=True)
class Where:
    """Where a campaign keeps its sub-floor bundle and whose policy the bundle reads: ``root``, the session's
    directory; the campaign; and its state, None where the caller has none."""

    root: str | Path
    campaign: object
    state: object = None


def record(where: Where, output: str, iteration: int, closed: list[str] = ()) -> list[dict]:
    """File the SUBFLOOR entries of directions this output closed below the floor; return events."""
    root, campaign, state = where.root, where.campaign, where.state
    if not enabled(campaign, state):
        return []
    mem, sub, errors = parse(output)
    events = [{"iteration": iteration, "ok": False, "error": e} for e in errors]
    if bundle_pct(campaign, state) <= 0:
        return events
    doc = load(root)
    have = {e["id"] for e in doc["entries"] if e.get("status") == _OPEN}
    for did in closed:
        if did not in sub or did in have:
            continue
        m = mem.get(did, {"mib_per_gpu": 0.0, "basis": ""})
        mp = mem_pct(m["mib_per_gpu"], campaign, state)
        doc["entries"].append(
            {
                "id": did,
                "status": _OPEN,
                "iteration": iteration,
                "ts": time.time(),
                "speed_pct": sub[did]["speed_pct"],
                "mib_per_gpu": m["mib_per_gpu"],
                "mem_pct": mp,
                "estimate_pct": round(sub[did]["speed_pct"] + mp, _PCT_DECIMALS),
                "ships": sub[did]["ships"],
                "basis": m["basis"],
            }
        )
        events.append({"iteration": iteration, "ok": True, "id": did, "note": "joined the sub-floor bundle"})
    save(root, doc)
    return events


@dataclass(frozen=True)
class Measured:
    """What the harness measured of a direction, for ``join``: the direction's id; ``speed_pct``, its served
    reading above the kept tree's (the caller files only a reading outside the noise band); what ships with it;
    ``basis``, the words it is filed with; ``iterations`` and ``readings``, the served attempts ``speed_pct`` is
    the mean of; and ``band_pct``, the noise band they were taken against. The last three are kept so that a
    second sample of one attempt can correct the figure (``second_sample``)."""

    did: str
    speed_pct: float
    ships: str
    basis: str = ""
    iterations: list[int] | None = None
    readings: list[float] | None = None
    band_pct: float | None = None


def join(root, campaign, state, measured: Measured, iteration: int) -> bool:
    """File an entry the harness measured (``Measured``), not one an agent's ``SUBFLOOR`` line estimated: a
    kernel lane's rewrite whose booked stage served a faster kernel under the bar (arbor/stretch/). True when
    it joined; False where the campaign keeps no bundle, or the id is in it."""
    did, speed_pct, ships, basis = measured.did, measured.speed_pct, measured.ships, measured.basis
    iterations, readings, band_pct = measured.iterations, measured.readings, measured.band_pct
    if bundle_pct(campaign, state) <= 0:
        return False
    doc = load(root)
    if any(e.get("id") == did and e.get("status") == _OPEN for e in doc["entries"]):
        return False
    doc["entries"].append(
        {
            "id": did,
            "status": _OPEN,
            "iteration": iteration,
            "ts": time.time(),
            "speed_pct": round(float(speed_pct), _PCT_DECIMALS),
            "mib_per_gpu": 0.0,
            "mem_pct": 0.0,
            "estimate_pct": round(float(speed_pct), _PCT_DECIMALS),
            "ships": ships,
            "basis": basis,
            "measured": True,
            **(
                {
                    "iterations": [int(i) for i in iterations],
                    "readings": [round(float(r), _PCT_DECIMALS) for r in readings],
                }
                if iterations and readings and len(iterations) == len(readings)
                else {}
            ),
            **({} if band_pct is None else {"band_pct": float(band_pct)}),
        }
    )
    save(root, doc)
    return True


def second_sample(root, of: int, kept: bool, mean_pct, iteration: int) -> tuple[str | None, str | None]:
    """The open measured entry that iteration ``of`` is a reading of, after that iteration's second sample
    (``iteration``): its id and what was done, or (None, None) when there is none.

    ``kept``: the second sample kept the change. It is in the kept tree then, so the entry closes ``kept``: served
    again in a bundle it would be counted twice. Otherwise ``mean_pct``, the two samples' mean, replaces that
    iteration's reading: the entry's figure is the mean of its readings again, and it closes ``out`` when that is
    inside the noise band or a reading is not above the kept tree's. With no mean to take, the entry stands."""
    doc = load(root)
    for e in doc["entries"]:
        marks = e.get("iterations") or []
        if e.get("status") != _OPEN or not e.get("measured") or of not in marks:
            continue
        if kept:
            e.update(
                status="kept",
                kept_at=iteration,
                why=f"iteration {of}'s second sample (iteration {iteration}) kept the change: it is in the "
                f"kept tree, and not the bundle's to serve",
            )
        elif isinstance(mean_pct, (int, float)) and not isinstance(mean_pct, bool):
            readings = list(e.get("readings") or [])
            readings[marks.index(of)] = round(float(mean_pct), _PCT_DECIMALS)
            speed = round(sum(readings) / len(readings), _PCT_DECIMALS)
            band = e.get("band_pct")
            e.update(
                readings=readings,
                speed_pct=speed,
                estimate_pct=round(speed + (e.get("mem_pct") or 0.0), _PCT_DECIMALS),
                basis=f"{e.get('basis') or ''}; iteration {of} with its second sample: {mean_pct:+.2f} %",
            )
            if not all(r > 0 for r in readings):
                e.update(
                    status="out",
                    why=f"with iteration {of}'s second sample its reading is {mean_pct:+.2f} %: "
                    f"not above the kept tree's",
                )
            elif not isinstance(band, (int, float)) or speed <= band:
                e.update(
                    status="out",
                    why=f"with iteration {of}'s second sample its mean reading is "
                    f"{speed:+.2f} %, inside the noise band: not a gain the campaign "
                    f"measured",
                )
        else:
            return None, None
        save(root, doc)
        said = f"{e['id']} in the sub-floor bundle is {e['status']}" + (
            f": {e['why']}" if e.get("why") else f" at {e['speed_pct']:+.2f} % with iteration {of}'s second sample"
        )
        return e["id"], said
    return None, None


_SERVED = re.compile(r"(?im)^[ \t>*_`#-]*SUBFLOOR_SERVED[*_`]*[ \t]*:[*_`]*[\s`]*(\[[^\]]*\])")


def served_ids(output: str) -> list[str] | None:
    """The ids a ``SUBFLOOR_SERVED: [...]`` line names, the last such line winning; None with no such line."""
    ids = None
    for m in _SERVED.finditer(output or ""):
        try:
            raw = json.loads(m.group(1))
        except ValueError:
            continue
        ids = [str(x).strip().strip("`").lower() for x in raw if str(x).strip()] if isinstance(raw, list) else []
    return ids


def mark_served(root, output: str, iteration: int) -> list[str]:
    """The open entries a served change names: served together, whatever its verdict. A served line over open
    entries is the bundle's turn, so the ones it leaves out wait for the next idea to join."""
    named = served_ids(output)
    if named is None:
        return []
    doc = load(root)
    if not any(e.get("status") == _OPEN for e in doc["entries"]):
        return []
    served = []
    for e in doc["entries"]:
        if e.get("status") == _OPEN and e["id"] in named:
            e.update(status="served", served_at=iteration)
            served.append(e["id"])
    doc["served_at"] = iteration
    save(root, doc)
    return served


def block(root, campaign, state=None) -> str:
    """The prompt's notice: the rules, the open bundle and whether it is due; "" when off."""
    if not enabled(campaign, state):
        return ""
    lines = ["## SUB-FLOOR IDEAS AND MEMORY", ""]
    if counts_memory(campaign, state):
        per = _policy("mem_gain_pct_per_gib", campaign, state)
        lines.append(
            f"- Every direction you close `killed` or `below_floor` needs a `MEMORY:` line for it: "
            f'`MEMORY: {{"id": "m-x", "mib_per_gpu": N, "basis": "how found"}}` (memory '
            f"freed per GPU, negative if it costs). Freed memory goes to the KV cache and is priced at "
            f"{per:g} % per GiB per GPU. A below_floor idea whose speed plus memory clears the "
            f"{floor_pct(campaign):g} % bar is a candidate: serve it."
        )
    pct = bundle_pct(campaign, state)
    if pct > 0:
        lines.append(
            f'- A `below_floor` close needs a `SUBFLOOR:` line: `SUBFLOOR: {{"id": "m-x", '
            f'"speed_pct": 0.3, "ships": "the patch or knob"}}`. Ideas join one bundle; at '
            f"{pct:g} % of open estimates it is served together as one change."
        )
        entries = open_entries(campaign.session_root)
        if entries:
            lines += [
                "",
                f"Open bundle: {total(campaign.session_root):.2f} % of {pct:g} %",
                "",
                "| id | from it | speed % | MiB/GPU | est % | ships |",
                "|---|---|---|---|---|---|",
            ]
            # A measured entry is the harness's reading of a kernel the lane served: the same kernel filed again
            # under another id, by an estimate, would be added up twice.
            lines += [
                f"| {e['id']} | {e['iteration']} | {e['speed_pct']:g}{' (measured)' if e.get('measured') else ''}"
                f" | {e['mib_per_gpu']:g} | {e['estimate_pct']:g} | {e['ships']} |"
                for e in entries
            ]
            if any(e.get("measured") for e in entries):
                lines += [
                    "",
                    (
                        "An entry marked measured is a kernel the lane served, read by the harness. Do not "
                        "file the same kernel again under another id: it would be counted twice."
                    ),
                ]
        if due(campaign.session_root, campaign, state):
            lines += [
                "",
                (
                    "**BUNDLE DUE.** This iteration serves the open entries together as one class-B "
                    'change, and names the ones it carries with `SUBFLOOR_SERVED: ["m-x", ...]` (leave '
                    "one out only with the reason). A PROBE is held to the bar as a change."
                ),
            ]
    return "\n".join(lines) + "\n"
