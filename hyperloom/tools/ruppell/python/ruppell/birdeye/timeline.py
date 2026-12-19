# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The GPU timeline: each rank's window, the time its kernel records were off, and the timeline inside the
steps, with the steps' groups."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ruppell.birdeye.activities import Ctx, Source, _rank_name
from ruppell.birdeye.intervals import (
    N_CLASS_SETS,
    TIMELINE_TYPES,
    timeline_from_unions,
    timeline_rows,
    union_sql,
    unions,
)
from ruppell.birdeye.tables import Sheet, sheet


def engine_steps(s: Source) -> np.ndarray:
    """Which of the source's steps are engine steps: phase "engine", or every step when no step has a
    phase. The others (a ruppell run's named steps: load_model, profile_run, capture_model, warmup) are
    startup."""
    if not any("phase" in f for f in s.step_fields):
        return np.ones(len(s.steps["step"]), bool)
    return np.array([str(f.get("phase", "engine")) == "engine" for f in s.step_fields], bool)


def unrecorded(s: Source) -> Dict[str, np.ndarray]:
    """The intervals each rank's kernel records were off, on a run recorded with detail sampling
    (RUPPELL_DETAIL=K/N): {"rank", "lo", "hi"} in ns, empty for a run traced in full.

    The adapters switch kernel records at a step's begin. So the records are off from the host begin of the
    first step of a stretch of untraced steps to the host begin of the traced step after it (Source.all_steps
    has every step's host begin, on the clock of the rank's GPU times). A stretch with no traced step after
    it needs no interval: the rank's records end before it. One whose ends recorded no host time is left
    out, so its idle time stays in the window: the timeline then overstates idle, and never understates it."""
    ev = s.all_steps
    out = {"rank": [], "lo": [], "hi": []}
    if s.info.get("detail_sampled") and ev and len(ev["step"]):
        for r in np.unique(ev["rank"]).tolist():
            m = np.nonzero(ev["rank"] == r)[0]
            m = m[np.argsort(ev["step"][m], kind="stable")]
            traced, begin = ev["traced"][m], ev["host_begin"][m]
            first = np.nonzero(~traced & np.concatenate([[True], traced[:-1]]))[0]  # each stretch's first step
            on = np.nonzero(traced)[0]
            nxt = np.searchsorted(on, first)  # the traced step after it
            ok = nxt < len(on)
            lo, hi = begin[first[ok]], begin[on[nxt[ok]]]
            good = (lo >= 0) & (hi > lo)
            out["rank"] += [r] * int(good.sum())
            out["lo"] += lo[good].tolist()
            out["hi"] += hi[good].tolist()
    return {k: np.array(v, np.int64) for k, v in out.items()}


def unrecorded_idle(ctx: Ctx) -> Dict[int, int]:
    """Per rank, the time nothing ran on the GPU while its kernel records were off (unrecorded), inside the
    rank's window: what a sampled run's timeline must not count as idle. An activity that reaches into such
    an interval (a kernel in flight when the records went off) keeps its time."""
    s = ctx.s
    key = ("unrecorded_idle", ctx.comm_mode)
    if key not in s.memo:
        off = unrecorded(s)
        out: Dict[int, int] = {}
        if len(off["rank"]):
            s.register("_off", off)
            # each interval inside its rank's window, and the activities' union inside it
            s.con.execute("""
                CREATE OR REPLACE TEMP TABLE _offw AS
                SELECT o.rank, greatest(o.lo, w.lo) AS lo, least(o.hi, w.hi) AS hi
                FROM _off o JOIN (SELECT rank, min(s) AS lo, max(e) AS hi FROM a GROUP BY rank) w ON w.rank = o.rank
                WHERE least(o.hi, w.hi) > greatest(o.lo, w.lo)""")
            s.con.execute("""
                CREATE OR REPLACE TEMP VIEW _offx AS
                SELECT o.rank, o.lo, o.hi, greatest(x.s, o.lo) AS s, least(x.e, o.hi) AS e
                FROM _offw o JOIN a x ON x.rank = o.rank AND x.s < o.hi AND x.e > o.lo""")
            busy = {(int(r), int(lo)): int(u) for r, lo, _, u in s.q(union_sql("_offx", "rank, lo, hi"))}
            for r, lo, hi in s.q("SELECT rank, lo, hi FROM _offw"):
                out[int(r)] = out.get(int(r), 0) + int(hi - lo) - busy.get((int(r), int(lo)), 0)
        s.memo[key] = out
    return dict(s.memo[key])


def rank_timelines(ctx: Ctx) -> Dict[int, Dict[str, int]]:
    """Each rank's GPU timeline over its window: the last activity's end less the first's start. On a run
    recorded with detail sampling the window leaves out the idle time while kernel records were off
    (unrecorded_idle): nothing was recorded then, so it is not idle time, and not time the classes share."""
    s = ctx.s
    key = ("rank_timelines", ctx.comm_mode)
    if key not in s.memo:
        span = {int(r): int(hi - lo) for r, lo, hi in s.q("SELECT rank, min(s), max(e) FROM a GROUP BY rank")}
        u: Dict[int, Dict[int, int]] = {}
        for r in span:  # one rank at a time: memory is a rank's, not the run's
            s.con.execute(f"CREATE OR REPLACE TEMP VIEW _ar AS SELECT rank, s, e, cls FROM a WHERE rank = {r}")
            u.update(unions(s, "_ar", "rank", base=ctx.base))
        off = unrecorded_idle(ctx)
        s.memo[key] = {r: timeline_from_unions(u.get(r, {}), span[r] - off.get(r, 0)) for r in span}
    return {r: dict(tl) for r, tl in s.memo[key].items()}


def gpu_timeline(ctx: Ctx, tls: Dict[int, Dict[str, int]]) -> Sheet:
    s = ctx.s
    rows, per = [], []
    for ri in range(len(s.ranks)):
        if ri not in tls:
            continue
        per.append(tls[ri])
        rows += timeline_rows(tls[ri], [_rank_name(s, ri)])
    if len(per) > 1:
        mean = {k: sum(p[k] for p in per) / len(per) for k in TIMELINE_TYPES}
        rows += timeline_rows(mean, ["mean"])
    off = unrecorded_idle(ctx)
    note = None
    if off:
        note = (
            "a run recorded with detail sampling: total_time and idle_time leave out the idle time while kernel "
            "records were off (" + ", ".join(f"{_rank_name(s, r)} {off[r] / 1e6:.3f} ms" for r in sorted(off)) + ")"
        )
    return sheet("gpu_timeline", rows, note)


def steps_timeline(ctx: Ctx, ri: int, which: np.ndarray) -> Optional[dict]:
    """The timeline inside one rank's steps selected by ``which`` (a mask over Source.steps): each step's
    activities clipped to its GPU period, the periods summed, as gpu_timeline_by_step_kind takes a kind's.
    {"steps", and the timeline's times in ns}; None when the rank has no such step."""
    s = ctx.s
    st = s.steps
    sel = np.nonzero((st["rank"] == ri) & which)[0]
    if not len(sel):
        return None
    us = step_unions(ctx)[sel].sum(axis=0)
    period = st["end"][sel] - st["start"][sel]
    return {
        "steps": int(len(sel)),
        **timeline_from_unions({c: int(us[c]) for c in range(N_CLASS_SETS)}, int(period.sum())),
    }


def step_groups(s: Source, phase_of_step: Optional[List[Optional[str]]]) -> Tuple[np.ndarray, List[str]]:
    """Per step, its group label index: the step kind, or "phase / kind"."""
    labels: List[str] = []
    lab = {}
    out = np.zeros(len(s.steps["step"]), np.int64)
    for i, k in enumerate(s.steps["kind"].tolist()):
        name = s.step_kinds[k] if k >= 0 else "step"
        if phase_of_step is not None:
            name = f"{phase_of_step[i] or '(no phase)'} / {name}"
        j = lab.get(name)
        if j is None:
            j = lab[name] = len(labels)
            labels.append(name)
        out[i] = j
    return out, labels


def _register_steps(ctx: Ctx):
    """The steps as ``_st`` (si: the row in Source.steps; a rank's step id maps to its first
    row), and the view ``ka``: each activity in a step, clipped to the step's GPU period."""
    s = ctx.s
    st = s.steps
    ns = len(st["step"])
    first: Dict[tuple, int] = {}
    for i, k in enumerate(zip(st["rank"].tolist(), st["step"].tolist())):
        first.setdefault(k, i)
    si = np.array(sorted(first.values()), np.int64)
    s.register(
        "_st",
        {
            "si": si,
            "rank": st["rank"][si].astype(np.int64),
            "step": st["step"][si].astype(np.int64),
            "s0": st["start"][si].astype(np.int64),
            "s1": st["end"][si].astype(np.int64),
        },
    )
    s.con.execute("""
        CREATE OR REPLACE TEMP VIEW ka AS
        SELECT st.si, a.rank, a.kind, a.launch, a.cls, a.d, greatest(a.s, st.s0) AS s, least(a.e, st.s1) AS e
        FROM a JOIN _st st ON st.rank = a.rank AND st.step = a.step WHERE a.step >= 0""")
    return ns


def step_unions(ctx: Ctx) -> np.ndarray:
    """Per step (its row in Source.steps), the union length of each class set of its activities
    clipped to its GPU period: the timeline inside steps, and the steps table's busy time."""
    if ctx.step_u is None:
        s = ctx.s
        key = ("step_unions", ctx.comm_mode)
        if key not in s.memo:
            s.memo[key] = _step_unions_of(ctx)
        ctx.step_u = s.memo[key]
    return ctx.step_u


def _step_unions_of(ctx: Ctx) -> np.ndarray:
    """step_unions' array, made: the unions of a rank's steps, a rank at a time."""
    s = ctx.s
    u = np.zeros((len(s.steps["step"]), N_CLASS_SETS), np.int64)
    for r in sorted(set(s.steps["rank"].tolist())):  # one rank at a time
        s.con.execute(f"CREATE OR REPLACE TEMP VIEW _kr AS SELECT si, s, e, cls FROM ka WHERE rank = {r}")
        for si, by in unions(s, "_kr", "si", base=ctx.base).items():
            for c, v in by.items():
                u[si, c] = v
    u.setflags(write=False)
    return u


def gpu_timeline_by_step_kind(ctx: Ctx, sgroup: np.ndarray, glabels: List[str]) -> Optional[Sheet]:
    """The timeline inside steps, summed by step kind: each step's kernels clipped to its GPU
    period (begin marker to end marker), each step's unions summed, total = the periods' sum."""
    s = ctx.s
    st = s.steps
    ns = len(st["step"])
    if not ns:
        return None
    u = step_unions(ctx)
    period = st["end"] - st["start"]
    rows = []
    for ri in range(len(s.ranks)):
        for gi, label in enumerate(glabels):
            ssel = np.nonzero((st["rank"] == ri) & (sgroup == gi))[0]
            if not len(ssel):
                continue
            us = u[ssel].sum(axis=0)
            tl = timeline_from_unions({c: int(us[c]) for c in range(N_CLASS_SETS)}, int(period[ssel].sum()))
            rows += timeline_rows(tl, [_rank_name(s, ri), label, len(ssel)])
    return sheet("gpu_timeline_by_step_kind", rows)


def phase_of(s: Source, times: np.ndarray, ranks: np.ndarray, phases: Dict[str, object]) -> List[Optional[str]]:
    """Phase name per time (ns, the source's base): realtime seconds through a ruppell process's
    clock pairs, else seconds from the first activity of the source. A phase is one interval or
    several (`ruppell.phases`)."""
    from ruppell import phases as client_phases

    iv = client_phases.intervals(phases)
    out: List[Optional[str]] = []
    t0 = s.info.get("t0_ns", 0)
    for x, r in zip(times.tolist(), ranks.tolist()):
        off = s.ranks[r].get("clock_offset_ns")
        sec = (x - off) / 1e9 if off is not None else (x - t0) / 1e9
        out.append(client_phases.at(iv, sec)[0])
    return out
