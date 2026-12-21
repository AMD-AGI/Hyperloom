# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The bar from the spread a campaign measures on its own node.

A pack's bar is a fixed ratio (``threshold_rel``, 1.01 by default) with a fixed noise band, whatever the node shows.
On a quiet node that reverts real gains under the bar; on a noisy one it books noise as wins. A pack or a config may
ask for a measured bar instead::

    measurement:
      bar: {from: spread, screens: 3, factor: 3, min_pct: 0.3}

(the config's top-level ``bar`` wins over the pack's; ``false`` there turns the pack's off; ``true`` takes the
defaults).

- **The screens.** The root baseline (arbor/master/ ``_root_baseline``) is measured ``screens`` times, each on a
  server of its own. That is how the gate measures a candidate, so the spread between screens is the gate's own
  noise; replays on one held server read tighter, and a bar set from them books noise as wins.
- **The baseline** is the mean of the screens.
- **The bar** is ``factor`` times the noise band, and the band is the spread, ``(max - min) / mean`` of the screens,
  never under ``min_pct / factor``. So the bar is never under ``min_pct``, and it goes up on a noisy node as it goes
  down on a quiet one.
- **The record** is ``<session>/noise.json`` (``arbor.noise/1``). ``apply`` writes its bar and band into the pack's
  objective at every load (arbor/pack/loader.py), so the program, the gate, a round end's A/B and a resumed run agree.
- **A host's bar wins** (a structured objective's ``bar_pct``, arbor/objective.py): the band is still the measured one.
- **The guards are read beside it** (``guards``). A band guard holds one reading against one at a fixed ``band_pct``
  and is not read again, so a band under the root's own spread on that metric reverts changes that do nothing. The
  record's ``guards`` holds each band guard's readings over the screens and whether its band is under their spread,
  and the start says so for each that is. Nothing is changed for the guard: its band is the pack's or the host's.
  Without a measured bar the root's replays on one server are read the same way, when there are two or more; they
  read tighter than screens, so a band under their spread is under the screens' too.

A screen that does not serve or measure is measured once more; when that fails too, the bar is not measured, the
pack's stands, and the start says so.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

#: Decimal places a reading, a mean and a threshold are rounded to.
_READING_DECIMALS = 6
#: Decimal places a spread, a band and a bar in percent are rounded to.
_PCT_DECIMALS = 4

FILE = "noise.json"
SCHEMA = "arbor.noise/1"
KEY = "bar"
FROM_SPREAD = "spread"
DEFAULTS: dict = {"from": FROM_SPREAD, "screens": 3, "factor": 3.0, "min_pct": 0.3}
MAX_SCREENS = 8


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _wrong_fields(where: str, out: dict) -> list[str]:
    """What is wrong with a bar's four fields, each said with what it must be; ``where`` names the bar."""
    why = []
    if out["from"] != FROM_SPREAD:
        why.append(f"{where}: from is `{FROM_SPREAD}`, not {out['from']!r}")
    if (
        isinstance(out["screens"], bool)
        or not isinstance(out["screens"], int)
        or not 2 <= out["screens"] <= MAX_SCREENS
    ):
        why.append(f"{where}: screens is a whole number from 2 to {MAX_SCREENS}, not {out['screens']!r}")
    if not _number(out["factor"]) or out["factor"] <= 0:
        why.append(f"{where}: factor is a number above 0, not {out['factor']!r}")
    if not _number(out["min_pct"]) or out["min_pct"] < 0:
        why.append(f"{where}: min_pct is a number, 0 or more, not {out['min_pct']!r}")
    return why


def spec(measurement: dict | None, config: dict | None) -> tuple[dict | None, list[str]]:
    """The measured bar a campaign asks for (the config's ``bar``, else the pack's ``measurement.bar``), with the
    defaults filled in; None when it asks for none. And what is wrong with what it says."""
    config, measurement = config or {}, measurement or {}
    where = "the config's bar" if KEY in config else "measurement.bar"
    raw = config[KEY] if KEY in config else measurement.get(KEY)
    if raw is None or raw is False:
        return None, []
    if raw is True:
        return dict(DEFAULTS), []
    if not isinstance(raw, dict):
        return None, [f"{where} is an object ({{from: spread, screens, factor, min_pct}}), true or false"]
    why = []
    extra = sorted(set(raw) - set(DEFAULTS))
    if extra:
        why.append(f"{where}: unknown keys {', '.join(extra)}")
    out = {**DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS}}
    why += _wrong_fields(where, out)
    return (None, why) if why else (out, [])


def _parts(campaign) -> tuple[dict, dict]:
    objective = getattr(getattr(campaign, "pack", None), "objective", None) or {}
    return objective.get("measurement") or {}, getattr(campaign, "config", None) or {}


def asked(campaign) -> dict | None:
    """The measured bar the campaign asks for, or None (also when what it says is wrong: ``errors`` refuses that)."""
    return spec(*_parts(campaign))[0]


def errors(campaign) -> list[str]:
    """What is wrong with the campaign's measured bar, for a start to refuse."""
    return spec(*_parts(campaign))[1]


def reduce(values: list[float], asked_for: dict, metric: str = "") -> dict:
    """The record from the screens' readings: their mean, their spread, the band and the bar."""
    mean = sum(values) / len(values)
    spread = spread_pct(values)
    band = max(spread, asked_for["min_pct"] / asked_for["factor"])
    return {
        "schema": SCHEMA,
        "metric": metric,
        "screens": [round(float(v), _READING_DECIMALS) for v in values],
        "mean": round(mean, _READING_DECIMALS),
        "spread_pct": round(spread, _PCT_DECIMALS),
        "noise_band_pct": round(band, _PCT_DECIMALS),
        "bar_pct": round(asked_for["factor"] * band, _PCT_DECIMALS),
        "factor": asked_for["factor"],
        "min_pct": asked_for["min_pct"],
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def spread_pct(values: list[float]) -> float:
    """The spread of several readings of one tree, as the bar's own: ``(max - min) / mean``, in percent."""
    mean = sum(values) / len(values)
    return 100.0 * (max(values) - min(values)) / abs(mean) if mean else 0.0


def guards(measurement: dict | None, readings: dict[str, list[float]]) -> dict[str, dict]:
    """Each band guard against the root's own readings of its metric: ``{metric: {readings, spread_pct, band_pct,
    under}}``. ``under``: the guard's band is narrower than the spread, so two readings of one tree can differ by more
    than the guard allows, and a change that does nothing can break it. A guard holds one reading of the candidate
    against one of the kept tree (arbor/measure/guards.py) and is not read again.

    A cap (``max_pct``) is absolute and has no band; a metric read fewer than twice has no spread. Neither is here."""
    out: dict[str, dict] = {}
    for g in (measurement or {}).get("guards") or []:
        metric, band = g.get("metric"), g.get("band_pct")
        values = [float(v) for v in readings.get(metric) or [] if _number(v)]
        if not metric or not _number(band) or len(values) < 2 or metric in out:
            continue
        spread = spread_pct(values)
        out[metric] = {
            "readings": [round(v, _READING_DECIMALS) for v in values],
            "spread_pct": round(spread, _PCT_DECIMALS),
            "band_pct": float(band),
            "under": float(band) < spread,
        }
    return out


def guards_said(doc: dict[str, dict], screens: bool, matched: list[str] | tuple = ()) -> list[str]:
    """A line for each guard whose band is under the spread of the root's readings. ``screens``: the readings are
    screens, each on a server of its own, as the gate reads a candidate; else replays on one server, which read
    tighter, so the spread is a lower bound. ``matched``: the metrics the gate judges on the requests both runs
    completed (arbor/measure/matched.py), which reads tighter than the raw readings here."""
    of = "screens" if screens else "replays on one server"
    return [
        f"guard `{metric}` holds a change within {g['band_pct']:g} %, and the root's own {len(g['readings'])} "
        f"{of} differ by {g['spread_pct']:.2f} % on it: a change that does nothing can break this guard by chance"
        + ("" if screens else " (servers of their own differ by more)")
        + (
            " (the gate judges it on the requests both runs completed, which reads tighter than these raw readings)"
            if metric in matched
            else ""
        )
        + ". Its `band_pct` is the pack's or the host's to set"
        for metric, g in doc.items()
        if g.get("under")
    ]


def path(session_dir) -> Path:
    return Path(session_dir) / FILE


def write(session_dir, doc: dict) -> Path:
    part = Path(session_dir) / f".{FILE}.tmp"
    part.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    os.replace(part, path(session_dir))
    return path(session_dir)


def load(session_dir) -> dict | None:
    """The session's measured noise; None without one, or with one this Arbor cannot read."""
    try:
        doc = json.loads(path(session_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return None
    if not all(_number(doc.get(k)) for k in ("bar_pct", "noise_band_pct", "spread_pct")):
        return None
    return doc


def _host_bar(objective: dict) -> bool:
    """Whether a host gave the bar itself (a structured objective's ``bar_pct``)."""
    was = (objective.get("opt_objective") or {}).get("asked")
    return isinstance(was, dict) and was.get("bar_pct") is not None


def apply(objective: dict, config: dict | None, session_dir=None) -> dict | None:
    """Write the session's measured bar and band into ``objective`` (the pack's, in place); the record applied, or
    None: no measured bar asked, none measured yet, or one measured on another metric. A host's bar stays."""
    config = config or {}
    meas = objective.setdefault("measurement", {})
    wanted, _ = spec(meas, config)
    root = session_dir or config.get("session_root")
    if not wanted or not root:
        return None
    doc = load(root)
    if doc is None or (doc.get("metric") and doc["metric"] != objective.get("metric", doc["metric"])):
        return None
    meas["noise_band_pct"] = doc["noise_band_pct"]
    if not _host_bar(objective):
        meas["threshold_rel"] = round(1 + doc["bar_pct"] / 100.0, _READING_DECIMALS)
    return doc


def describe(campaign, session_dir=None) -> dict | None:
    """What the plan and the makeup say of the bar: what is asked, and what the session measured (None until then);
    None when the campaign asks for no measured bar."""
    wanted = asked(campaign)
    if not wanted:
        return None
    root = session_dir or (getattr(campaign, "config", None) or {}).get("session_root")
    doc = load(root) if root else None
    measured = {k: doc[k] for k in ("spread_pct", "noise_band_pct", "bar_pct", "mean")} if doc else None
    if doc:
        # Against the guards as the campaign states them now: a band raised since the screens is no longer under.
        recorded = doc.get("guards") if isinstance(doc.get("guards"), dict) else {}
        now = guards(
            _parts(campaign)[0], {m: g.get("readings") or [] for m, g in recorded.items() if isinstance(g, dict)}
        )
        under = {m: {"band_pct": g["band_pct"], "spread_pct": g["spread_pct"]} for m, g in now.items() if g["under"]}
        if under:
            measured["guards_under"] = under
    return {
        "from": wanted["from"],
        "screens": wanted["screens"],
        "factor": wanted["factor"],
        "min_pct": wanted["min_pct"],
        "measured": measured,
    }
