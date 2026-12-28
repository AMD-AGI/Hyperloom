# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Stages: a stage's reading against its gate.

A part of ``arbor.stages``, which gives every name here back; import from there.
"""

from __future__ import annotations

from pathlib import Path
from arbor import directions

from arbor.stages.layout import (
    FORGED_STAGES,
    Kind,
    _CONFIG_ATTR,
    _FAIL,
    _KEEP,
    _MAX,
    _MIN,
    _PASS,
    _PERCENT,
    _REFERENCE,
    _SWITCH_PASSED,
    _WIN,
)
from arbor.stages.plan import _intent, _num


def _measured_text(measured: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in list(measured.items())[:6] if _num(v) or isinstance(v, bool))


def forge_driver_flags(spec: dict) -> list[str]:
    """The flags a forged stage's gate requires beyond the KernelForge adapter's own (``correct``,
    ``negative_control_fired``, ``improved``): the adapter reads each from the task driver run on the kept kernel,
    which prints ``check: <name> True|False`` for it (the kernels skill's forge.md). Empty for a stage no forge does."""
    if spec.get("stage") not in FORGED_STAGES:
        return []
    from arbor import forge_adapters

    flags = forge_adapters.facts().FLAGS
    return [f for f in (spec.get("gate") or {}).get("require") or [] if f not in flags]


def forge_turn_measure(spec: dict) -> str | None:
    """A forged stage's gate measure that no report of the adapter holds (``gap_share``): the turn's own number,
    measured on the served tree and declared on its STAGE line. None when the report holds it, or no forge does it."""
    if spec.get("stage") not in FORGED_STAGES:
        return None
    from arbor import forge_adapters

    fills = forge_adapters.facts().fills
    gate = spec.get("gate") or {}
    m = gate.get("measure")
    return m if m and any(k in gate for k in (_REFERENCE, _MIN, _MAX)) and not fills(m) else None


def _forge_is_the_adapter(campaign) -> bool:
    """Whether the campaign's forge reports through Arbor's KernelForge adapter (its command names ``{adapter}``, as
    the default does), whose flags and measures the two above know. A command of its own may fill others."""
    block = (getattr(campaign, _CONFIG_ATTR, None) or {}).get("forge") or {}
    command = block.get("command") if isinstance(block, dict) else None
    return not command or "{adapter}" in str(command)


def _flags_missed(gate: dict, kind: Kind, measured: dict) -> list[str]:
    """The flags a stage's gate and its kind ask for that ``measured`` does not give as true."""
    flags = list(gate.get("require") or []) + [f for f in kind.flags if f not in (gate.get("require") or [])]
    return [f"{f} is not true" for f in flags if measured.get(f) is not True]


def _measure_missed(gate: dict, measured: dict) -> list[str]:
    """Where the gate's measure, as ``measured`` gives it, is outside what the gate asks; or that it is no number."""
    why = []
    m = gate.get("measure")
    if m and any(k in gate for k in (_REFERENCE, _MIN, _MAX)):
        v = measured.get(m)
        if not _num(v):
            why.append(f"measured has no number for {m}")
        else:
            if "reference" in gate:
                ref, tol = gate["reference"], gate.get("tolerance_pct", 0)
                dev = abs(v - ref) / abs(ref) * _PERCENT if ref else (0.0 if v == ref else float("inf"))
                if dev > tol:
                    why.append(f"{m} {v} is {dev:.1f} % from the reference {ref} (tolerance {tol} %)")
            if "min" in gate and v < gate["min"]:
                why.append(f"{m} {v} < {gate['min']}")
            if "max" in gate and v > gate["max"]:
                why.append(f"{m} {v} > {gate['max']}")
    return why


def _switch_missed(kind: Kind, row: dict | None) -> list[str]:
    """Why the harness's check of a kept switch, served on, does not pass the stage; nothing when it does."""
    sw = (row or {}).get("switches") or {}
    if sw.get("verdict") == _SWITCH_PASSED:
        return []
    return [
        f"{kind.name} needs the harness to serve the switch on and pass: "
        + (
            "no SWITCH: line was declared"
            if not sw
            else f"its check was {sw.get('verdict')} ({'; '.join(sw.get('reasons') or [])})"
        )
    ]


def judge(spec: dict, kind: Kind, measured: dict, row: dict | None, served: bool = True) -> tuple[str, list[str]]:
    """The harness's own reading of a stage that is not a stop: ("pass" | "fail", what failed)."""
    gate = spec.get("gate") or {}
    why = _flags_missed(gate, kind, measured) + _measure_missed(gate, measured)
    if kind.points:
        pts = measured.get("points")
        if not isinstance(pts, list) or len(pts) < kind.points:
            why.append(f"measured.points is a table of at least {kind.points} points")
    if kind.upstream and not str(measured.get("upstream_commit") or "").strip():
        why.append("measured.upstream_commit names the commit ported")
    if kind.keep and (row or {}).get("decision") != _KEEP:
        why.append(f"{kind.name} needs the iteration to KEEP; it was {(row or {}).get('decision')}")
    if kind.switched and served and (row or {}).get("decision") == _KEEP:
        why += _switch_missed(kind, row)
    return (_FAIL if why else _PASS), why


def _stop_reading(stop: dict | None, measured: dict) -> tuple[bool | None, str]:
    """(does the stop rule fire, the reading): None when the rule has no measure or none was reported."""
    m = (stop or {}).get("measure")
    if not m:
        return None, ""
    v = measured.get(m)
    if not _num(v):
        return None, f"the stop rule reads {m}, and measured has none"
    if "below" in stop:
        return v < stop["below"], f"{m} {v} {'<' if v < stop['below'] else '≥'} {stop['below']}"
    return v > stop["above"], f"{m} {v} {'>' if v > stop['above'] else '≤'} {stop['above']}"


def _booked(row: dict | None, iid: str) -> bool:
    return (
        bool(row)
        and row.get("decision") == _KEEP
        and row.get("booked") is True
        and _intent(row) == _WIN
        and bool(directions.cited(directions._row_text(row), [iid])[0])
    )


def _references_passed(doc: dict, st: dict | None) -> set:
    """The iterations in which a reference stage of this session passed: the lane's own, and those of the lanes
    parked on the campaign's map."""
    records = dict((st or {}).get("items") or {})
    for d in ((doc.get("parked") or {}).get("map") or {}).get("directions") or []:
        records.update(((d.get("lane_state") or {}).get("stages")) or {})
    return {
        a.get("iteration")
        for rec in records.values()
        if isinstance(rec, dict) and rec.get("stage") == "S1"
        for a in rec.get("attempts") or []
        if isinstance(a, dict) and a.get("harness") == _PASS
    }


def _reference_since(doc: dict, st: dict | None, spec: dict, lessons) -> float | None:
    """For a reference stage: the time from which an artifact older than the declaring iteration is still a reading
    of the tree the stage measures, or None. A reference stage of this session passed in an iteration that started
    then, and nothing was kept since: the served tree is the one that turn traced. So the members of a group, whose
    reference turns are minutes apart, may read one served trace, each with its own query."""
    if spec.get("stage") != "S1":
        return None
    passed = _references_passed(doc, st)
    rows = [r for r in lessons or [] if isinstance(r, dict) and isinstance(r.get("iteration"), int)]
    kept = max((r["iteration"] for r in rows if str(r.get("decision") or "").upper() == _KEEP), default=0)
    starts = [
        r["started"] for r in rows if r["iteration"] in passed and r["iteration"] > kept and _num(r.get("started"))
    ]
    return min(starts) if starts else None


def _own(root, it: int, p: Path) -> bool:
    """True when the artifact ``p`` is in iteration ``it``'s own directory, ``<session>/iter_N/``. The harness
    starts an iteration with that directory empty (what an earlier attempt of the number left is moved aside first),
    so whatever it holds was put there since: the iteration's, whatever its date. A copy that keeps its source's
    date (``cp -p``, an archive unpacked) is as new there as one that does not, and a date said otherwise. Links are
    followed: a link there to a file elsewhere is the file elsewhere, held to its date, and so is every file cited
    through ``iter_N`` when that name is itself a link to another directory."""
    try:
        return p.resolve().is_relative_to(Path(root).resolve() / f"iter_{it}")
    except (OSError, RuntimeError):  # a path that cannot be resolved (a loop of links) is held to its date
        return False


def under_bar(attempts: list[dict]) -> list[float] | None:
    """For a booked stage whose attempts are used up: each failed attempt's reading above the kept tree's, in %,
    when every one of them was a claim the metric rule alone reverted on such a reading (the row's ``under_bar``,
    arbor/measure/gate.py); None when any was not (a regression, a wrong answer, a guard), or there is none."""
    fails = [a for a in attempts or [] if a.get("harness") == _FAIL]
    readings = [(a.get("under_bar") or {}).get("delta_pct") for a in fails]
    if not fails or not all(_num(x) and x > 0 for x in readings):
        return None
    return [float(x) for x in readings]


def under_bar_band(attempts: list[dict]) -> float | None:
    """The noise band those readings were taken against, in %: the widest of the failed attempts' rows, or None
    when no row said one. A mean reading inside it is not a gain the campaign measured, and neither is one with
    no band to compare it with (arbor/stretch/)."""
    bands = [(a.get("under_bar") or {}).get("band_pct") for a in attempts or [] if a.get("harness") == _FAIL]
    bands = [float(b) for b in bands if _num(b) and b >= 0]
    return max(bands) if bands else None
