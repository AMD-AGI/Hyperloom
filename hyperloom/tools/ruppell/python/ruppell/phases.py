# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Client phases: named windows of a client's own clock (realtime seconds), which the census, `ruppell check` and
birdeye place steps in.

A phase is one interval, ``(start, end)``, or several, ``[(start, end), ...]``: replays measured one after another
on one server, for one. Time between a phase's intervals is not the phase. The census's time-weighted running count
holds a step's count until the next step begins or the step's interval ends, so a phase that spanned three replays
and the idle time between them read 0.38 of the client's in-flight count, where
the same replays as one phase of three intervals read what each replay reads.

On the command line, ``--phase NAME=START:END`` given twice with one NAME is one phase of two intervals.

Phases may overlap: a client file can name each replay and, as one more phase, all of them (tests/sgl/bench_phases.py
does). A step then counts in every phase that holds it (``all_at``); its census line names one, the last.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

Interval = Tuple[float, float]


def intervals(phases: Optional[dict]) -> Dict[str, List[Interval]]:
    """Each phase as its list of intervals, whether given as one ``(start, end)`` or as a list of them."""
    out: Dict[str, List[Interval]] = {}
    for name, v in (phases or {}).items():
        v = list(v)
        ivs = v if v and isinstance(v[0], (list, tuple)) else [v]
        out[name] = [(float(lo), float(hi)) for lo, hi in ivs]
    return out


def at(iv: Dict[str, List[Interval]], sec: float, last: bool = False) -> Tuple[Optional[str], Optional[float]]:
    """The phase whose interval holds ``sec``, and that interval's end: ``(name, end)``, or ``(None, None)``. Where
    phases overlap, the first in order, or the last with ``last`` (the census places its lines by the last, as it
    always has)."""
    hit: Tuple[Optional[str], Optional[float]] = (None, None)
    for name, ivs in iv.items():
        for lo, hi in ivs:
            if lo <= sec < hi:
                if not last:
                    return name, hi
                hit = (name, hi)
    return hit


def all_at(iv: Dict[str, List[Interval]], sec: float) -> List[Tuple[str, float]]:
    """Every phase whose interval holds ``sec``, each with that interval's end, in the phases' order."""
    return [(name, hi) for name, ivs in iv.items() for lo, hi in ivs if lo <= sec < hi]


def end_in(iv: Dict[str, List[Interval]], name: str, sec: float) -> Optional[float]:
    """The end of ``name``'s interval that holds ``sec`` (None: none does)."""
    return next((hi for lo, hi in iv.get(name, []) if lo <= sec < hi), None)


def parse(specs: Optional[Iterable[str]]) -> Optional[Dict[str, object]]:
    """``NAME=START:END`` specs as phases: a NAME given once is ``(start, end)``, as before; given again, its intervals
    in the order given."""
    out: Dict[str, List[Interval]] = {}
    for spec in specs or []:
        name, _, rng = spec.partition("=")
        lo, _, hi = rng.partition(":")
        out.setdefault(name, []).append((float(lo), float(hi)))
    return {k: (v[0] if len(v) == 1 else v) for k, v in out.items()} or None
