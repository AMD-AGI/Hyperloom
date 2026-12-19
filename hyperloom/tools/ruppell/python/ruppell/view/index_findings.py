# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The page's findings: rules over steps and ranks, run once when the index is built."""

from __future__ import annotations

import ast
import dataclasses
import logging
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from ruppell.engine import short_name
from ruppell.db.rules import THRESHOLDS as RULE, own_batches, short_kind, skew_kind, small_gemms, wait_kind
from ruppell.view.index_base import (
    CATEGORIES,
    HOST_BLOCK_NS,
    IDLE_NS,
    NS_PER_MS,
    NS_PER_S,
    NS_PER_US,
    SCHEDULER,
    SCHED_SHARE,
    SEVERITY,
    SHORT_NS,
    SKEW,
    SMALL_M,
    WAIT_NS,
)
from ruppell.view.index_columns import _ProcIndex

log = logging.getLogger(__name__)

INFO = "info"
KIND = "kind"
STEP = "step"
SMALL_GEMM = "small_gemm"
#: a share as a percent
PCT = 100


def _q(xs, q):
    return float(np.quantile(np.asarray(xs, float), q)) if len(xs) else None


@dataclasses.dataclass
class _EngineKernels:
    """One rank's kernels in its engine steps, for the rules over them: the steps a counter serialized, the
    step after each, and the step markers are left out."""

    pi: _ProcIndex
    kind_names: list  # the kinds of engine step, sorted
    ix: np.ndarray  # the kernels, as places among the process's
    kk: np.ndarray  # each one's kind of step, as a place in ``kind_names``
    dur: np.ndarray  # its duration
    names: list  # the process's kernel names, by their number
    short_names: list  # and their short forms


def _engine_kernels(pi: _ProcIndex) -> Optional[_EngineKernels]:
    """The rank's kernels in its engine steps; None for a rank with no engine step, or no kernel at all."""
    c = pi.cols
    kinds = {
        r["step"]: r["kind"]
        for r in pi.step_rows
        if r["phase"] == "engine" and not r["counted"] and not r.get("untimed")
    }
    if not kinds or not len(c["k_start"]):
        return None
    kind_names = sorted({k or "?" for k in kinds.values()})
    sids = np.array(sorted(kinds), np.int64)
    kidx = np.array([kind_names.index(kinds[s] or "?") for s in sids.tolist()], np.int64)
    st = c["k_step"]
    pos = np.clip(np.searchsorted(sids, st), 0, len(sids) - 1)
    sel = (sids[pos] == st) & (c["k_cat"] != CATEGORIES.index("marker"))
    ix = np.nonzero(sel)[0]
    kk = kidx[pos[ix]]
    dur = (c["k_end"][ix] - c["k_start"][ix]).astype(np.int64)
    names = [pi.knames[x] for x in pi.kid_list]
    short_names = [short_name(n) for n in names]
    return _EngineKernels(pi, kind_names, ix, kk, dur, names, short_names)


def _short_in_kind(k: _EngineKernels, j: int, all_ns: int):
    """One kind of step's short kernels: the kind's row, and its short kernels by name where the rule fires
    (none where it does not). None for a kind with no kernel time."""
    c, ix, kk, dur, short_names = k.pi.cols, k.ix, k.kk, k.dur, k.short_names
    kn = k.kind_names[j]
    m = kk == j
    tot, n_all = int(dur[m].sum()), int(m.sum())
    sh = m & (dur < SHORT_NS)
    if not tot:
        return None
    cs, tsh, of_rank = int(sh.sum()) / n_all, int(dur[sh].sum()) / tot, tot / all_ns
    hit = short_kind(cs, tsh, of_rank)
    row = {
        "kind": kn,
        "kernels": n_all,
        "short": int(sh.sum()),
        "count_share": cs,
        "time_share": tsh,
        "of_rank": of_rank,
        "fired": hit,
    }
    occ = []
    if not hit:
        return row, occ
    u, inv = np.unique(c["k_name"][ix][sh], return_inverse=True)
    inv = inv.reshape(-1)
    cnt, tt = np.bincount(inv), np.bincount(inv, weights=dur[sh])
    for n_, a_, b_ in zip(u.tolist(), cnt.tolist(), tt.tolist()):
        occ.append(
            {
                "kind": kn,
                "kernel": short_names[n_],
                "count": int(a_),
                "ns": int(b_),
                "mean_ns": b_ / a_,
                "share": b_ / tot,
            }
        )
    return row, occ


def _short_kernels(k: _EngineKernels) -> Optional[dict]:
    """The finding of short kernels, by the rule's definition (ruppell.db.rules.short_kernels), a kind of step
    at a time: the kinds where kernels under SHORT_NS are the rule's share of the kernels and of their time.
    The places are those kinds' short kernels, by name."""
    occ, kinds_out = [], []
    all_ns = int(k.dur.sum())
    for j in range(len(k.kind_names)):
        got = _short_in_kind(k, j, all_ns)
        if got is not None:
            kinds_out.append(got[0])
            occ += got[1]
    if not occ:
        return None
    shares = {r["kind"]: r["time_share"] for r in kinds_out if r["fired"]}
    label = k.pi.p.label
    occ.sort(key=lambda o: -o["ns"])
    wk = max(shares, key=shares.get)
    return {
        "id": "short_kernels",
        "severity": INFO,
        "title": "Short kernels hold much of a step",
        "impact": f"{PCT * shares[wk]:.0f}% of {wk} kernel time on {label}",
        "impact_ns": sum(o["ns"] for o in occ),
        "count": len(occ),
        "summary": f"Kernels under {SHORT_NS // 1000} µs: "
        + ", ".join(
            f"{k['kind']} {PCT * k['count_share']:.0f}% of the kernels and "
            f"{PCT * k['time_share']:.0f}% of the kernel time"
            + (
                ""
                if k["fired"]
                else " (not listed: under the rule's shares, or too small a part of the rank's kernel time)"
            )
            for k in sorted(kinds_out, key=lambda k: k["kind"])
        )
        + ".",
        "kinds": kinds_out,
        "why": "A kernel this short spends much of its time starting and draining; many in a row add a "
        "fixed cost per step that graph replay does not remove.",
        "advice": "Look for fusion candidates among the most frequent ones (norms, elementwise, small reductions); "
        "birdeye's short_kernels_summary in Stats lists them per op.",
        "columns": [KIND, "kernel", "count", "total_ms", "mean_us", "share"],
        "occurrences": occ[:500],
    }


def _by_module(k: _EngineKernels, m: np.ndarray, cls: dict) -> Dict[str, list]:
    """The kernels of one kind of step (``m``) by module class: for each class, its kernels by name with their
    count and their time."""
    c, ix, dur = k.pi.cols, k.ix, k.dur
    sc = c["k_scope"][ix][m]
    agg: Dict[tuple, list] = {}
    u, inv = np.unique(np.stack([sc, c["k_name"][ix][m].astype(np.int64)]), axis=1, return_inverse=True)
    inv = inv.reshape(-1)
    cnt, tt = np.bincount(inv), np.bincount(inv, weights=dur[m])
    for (s_, n_), a_, b_ in zip(u.T.tolist(), cnt.tolist(), tt.tolist()):
        r = agg.setdefault((cls.get(s_, "unattributed"), n_), [0, 0.0])
        r[0] += a_
        r[1] += b_
    by_cls: Dict[str, list] = defaultdict(list)
    for (k_, n_), (a_, b_) in agg.items():
        by_cls[k_].append((n_, a_, b_))
    return by_cls


def _slow_schedulers(k: _EngineKernels, kn: str, k_: str, rows: list) -> List[dict]:
    """The scheduling kernels of one module class (``k_``) in one kind of step (``kn``) that run longer per call
    than the class's main kernel, and are worth SCHED_SHARE of its time."""
    names, short_names = k.names, k.short_names
    occ = []
    work = [r for r in rows if not SCHEDULER.search(names[r[0]])]
    if not work:
        return occ
    w = max(work, key=lambda r: r[2])
    for n_, a_, b_ in rows:
        if not SCHEDULER.search(names[n_]) or not a_ or not w[1]:
            continue
        if b_ / a_ > w[2] / w[1] and b_ >= SCHED_SHARE * w[2]:
            occ.append(
                {
                    "kind": kn,
                    "module": k_,
                    "scheduler": short_names[n_],
                    "sched_ns": b_ / a_,
                    "work": short_names[w[0]],
                    "work_ns": w[2] / w[1],
                    "ratio": (b_ / a_) / (w[2] / w[1]),
                    "ns": int(b_),
                    "count": int(a_),
                    "work_count": int(w[1]),
                }
            )
    return occ


def _scheduling(k: _EngineKernels) -> Optional[dict]:
    """The finding of scheduling kernels slower per call than the work they schedule, within one module class
    and one kind of step (prefill's attention kernel is not decode's); the preparation must be worth at least
    SCHED_SHARE of the main kernel's time (a metadata kernel can run once for several calls of it)."""
    p = k.pi.p
    cls = {sid: (v[2].get("op") or v[1]) for sid, v in p.defs.items() if v[0] == "scope"}
    occ = []
    for j, kn in enumerate(k.kind_names):
        m = k.kk == j
        if not m.any():
            continue
        for k_, rows in _by_module(k, m, cls).items():
            occ += _slow_schedulers(k, kn, k_, rows)
    if not occ:
        return None
    occ.sort(key=lambda o: -o["ns"])
    o0 = occ[0]
    return {
        "id": "scheduling",
        "severity": INFO,
        "title": "Scheduling costs more than the work",
        "impact": f"{o0['scheduler'][:40]} {o0['sched_ns'] / NS_PER_US:.0f} µs vs {o0['work_ns'] / NS_PER_US:.0f} µs",
        "impact_ns": sum(o["ns"] for o in occ),
        "count": len(occ),
        "summary": "A kernel that prepares work for its module (metadata, a plan, a schedule, index lists) "
        "runs longer per call than the module's main kernel.",
        "why": "Preparing the work is overhead; when it outlasts the work, the module's time is mostly "
        "the preparation, and shrinking the main kernel changes little.",
        "advice": "Check whether the preparation can be computed once per step (or per batch shape) and "
        "reused across layers, or overlapped on a side stream.",
        "columns": [KIND, "module", "scheduler", "sched_us", "work", "work_us", "ratio", "sched_ms"],
        "occurrences": occ,
    }


def _kernel_rules(pi: _ProcIndex, counted: set):
    """Rules over one rank's kernels in its engine steps (counter steps and the step after each left out): short kernels,
    and scheduling kernels that take longer than the work they schedule. Returns (findings, rules not run
    with why). Small GEMMs are the report's rule (`_small_gemm_finding`)."""
    k = _engine_kernels(pi)
    if k is None:
        return [], [{"id": r, "why": "no engine steps"} for r in ("short_kernels", "scheduling")]
    return [f for f in (_short_kernels(k), _scheduling(k)) if f is not None], []


@dataclasses.dataclass(frozen=True)
class _Across:
    """What the cross-rank pass found of the collectives' waits, for the findings."""

    worst: Dict[int, dict]  # per step, its collective with the largest wait and the rank it waited for
    strag: dict  # per process, how often it arrived last, the wait that caused and the wait it spent
    coll: Optional[Dict[int, Tuple[int, int]]] = None  # per matched step, its collectives' time and wait
    merge: Optional[dict] = None  # the engine's checks across the processes


@dataclasses.dataclass(frozen=True)
class _Scope:
    """The ranks and the steps the findings are over."""

    procs: List[_ProcIndex]
    label: Dict[str, str]  # each process's label
    kind: Dict[int, str]  # each step's kind
    counted: set  # the steps a counter serialized, and the step after each
    skip: set  # those and the named steps: no rule is over them


def _scope(procs: List[_ProcIndex], table: List[dict]) -> _Scope:
    """The ranks' labels, the steps' kinds, and the steps no rule is over."""
    label = {pi.name: pi.p.label for pi in procs}
    kind = {r["step"]: r["kind"] for r in table}
    counted = {r["step"] for pi in procs for r in pi.step_rows if r.get("counted") or r.get("untimed")}
    # the rules are about serving: named steps (load_model, capture_model, warmup) are left out, as are counter steps
    # and the step after each, which the report's tables and rules leave out too
    skip = counted | {r["step"] for r in table if r.get("phase") not in ("engine", None)}
    return _Scope(procs, label, kind, counted, skip)


def _host_block(s: _Scope, worst: Dict[int, dict]) -> Optional[dict]:
    """The finding of a host blocked in a step: its long API calls, each with the wait it caused."""
    procs, label, skip = s.procs, s.label, s.skip
    occ = []
    for pi in procs:
        for r in pi.step_rows:
            if r["step"] in skip:
                continue
            for b in r["host_blocks"]:
                others = worst.get(r["step"])
                occ.append(
                    {
                        "proc": pi.name,
                        "rank": label[pi.name],
                        "step": r["step"],
                        "kind": r["kind"],
                        "at_ns": b["at_ns"],
                        "ns": int(b["ms"] * NS_PER_MS),
                        "what": b["op"],
                        "i": b["i"],
                        # the wait it caused: the step's longest wait, when this rank was the one waited for
                        "others_wait_ns": others["wait_ns"] if others and others["last"] == pi.name else 0,
                    }
                )
    if not occ:
        return None
    occ.sort(key=lambda o: -o["ns"])
    per = Counter({label[pi.name]: 0 for pi in procs})
    per.update(o["rank"] for o in occ)
    calls = Counter(o["what"] for o in occ)
    return {
        "id": "host_block",
        "severity": "critical",
        "title": "Host blocked in a step",
        "impact": f"{min(per.values())}–{max(per.values())} per rank · up to {occ[0]['ns'] / NS_PER_MS:,.0f} ms",
        "impact_ns": sum(o["ns"] for o in occ),
        "count": len(occ),
        "summary": f"API calls of {HOST_BLOCK_NS // NS_PER_MS} ms or more inside an engine step: "
        + ", ".join(f"{k} ×{v}" for k, v in calls.most_common(3))
        + ".",
        "why": "A call that holds the host stops the step from launching work, and the other ranks wait "
        "for this one in the next collective.",
        "advice": "If the call is a module load, a kernel shape is used for the "
        "first time while serving: extend warmup to the shapes of mixed and prefill batches.",
        "columns": ["rank", STEP, KIND, "at_ms", "ms", "call", "others_wait_ms"],
        "occurrences": occ,
    }


def _wait_kinds(s: _Scope, coll: Optional[Dict[int, Tuple[int, int]]]) -> List[dict]:
    """The rule's judgment of the collectives' wait (ruppell.db.rules.collective_wait), a kind of engine step at
    a time: the wait's share of the kind's matched collectives' time."""
    kind, skip = s.kind, s.skip
    by_kind: Dict[str, list] = {}
    for s_, (d, w) in (coll or {}).items():
        if s_ not in skip:
            e = by_kind.setdefault(kind.get(s_) or "?", [0, 0, 0])
            e[0], e[1], e[2] = e[0] + d, e[1] + w, e[2] + 1
    matched = sum(e[0] for e in by_kind.values())
    return [
        {
            "kind": k,
            "steps": n,
            "aligned_ns": d,
            "wait_ns": w,
            "share": w / d if d else 0.0,
            "of_aligned": d / matched if matched else 0.0,
            "fired": wait_kind(w / d if d else 0.0, d / matched if matched else 0.0),
        }
        for k, (d, w, n) in sorted(by_kind.items())
    ]


def _comm_wait(s: _Scope, across: _Across) -> Optional[dict]:
    """The finding of waiting in collectives. It is there when a kind of step fires the rule's test, with or
    without a place: a wait made of many short ones has no collective at WAIT_NS."""
    label, kind, skip = s.label, s.kind, s.skip
    worst, strag = across.worst, across.strag
    occ = []
    for s_, w in sorted(worst.items(), key=lambda kv: -kv[1]["wait_ns"]):
        if s_ in skip:
            continue
        occ.append(
            {
                "step": s_,
                "kind": kind.get(s_),
                "ns": w["wait_ns"],
                "ordinal": w["ordinal"],
                "last": label.get(w["last"], w["last"]),
                "proc": w["last"],
            }
        )
    kinds_out = _wait_kinds(s, across.coll)
    if not (occ or any(k["fired"] for k in kinds_out)):
        return None
    spent = {label[n]: v["spent_ns"] for n, v in strag.items()}
    worst_rank = max(spent, key=spent.get)
    return {
        "id": "comm_wait",
        "severity": "serious",
        "title": "Waiting in collectives",
        "impact": f"{spent[worst_rank] / NS_PER_S:,.2f} s on {worst_rank}",
        "impact_ns": spent[worst_rank],
        "count": len(occ),
        "kinds": kinds_out,
        "summary": f"Steps where a collective ran {WAIT_NS // NS_PER_MS} ms or more longer than on the "
        f"fastest rank, the one the others waited for."
        + (
            ""
            if not kinds_out
            else " Of the matched collectives' time, waiting is "
            + ", ".join(f"{PCT * k['share']:.0f}% in {k['kind']} steps" for k in kinds_out)
            + "."
        ),
        "why": "A collective finishes when its last rank arrives; the time before that is wait, not transfer.",
        "advice": "Open the step in Ranks to see what held the last rank: a host block, GPU idle, or more work.",
        "columns": [STEP, KIND, "wait_ms", "collective", "last"],
        "occurrences": occ,
    }


def _gpu_idle(s: _Scope) -> Optional[dict]:
    """The finding of a GPU idle inside steps: each gap, with where the host was."""
    procs, label, kind, skip = s.procs, s.label, s.kind, s.skip
    occ = []
    for pi in procs:
        for g in pi.idle_gaps():
            if g["step"] in skip:
                continue
            occ.append(
                {
                    "proc": pi.name,
                    "rank": label[pi.name],
                    "step": g["step"],
                    "kind": kind.get(g["step"]),
                    "start": g["start"],
                    "ns": g["ns"],
                    "api_ns": g["api_ns"],
                    "host": "in runtime calls"
                    if g["api_ns"] > 0.5 * g["ns"]
                    else "outside the runtime (no call)"
                    if g["api_ns"] < 0.05 * g["ns"]
                    else "partly in runtime calls",
                }
            )
    if not occ:
        return None
    occ.sort(key=lambda o: -o["ns"])
    tot = defaultdict(int)
    for o in occ:
        tot[o["rank"]] += o["ns"]
    wr = max(tot, key=tot.get)
    return {
        "id": "gpu_idle",
        "severity": "serious",
        "title": "GPU idle inside steps",
        "impact": f"{tot[wr] / NS_PER_S:,.2f} s on {wr}",
        "impact_ns": tot[wr],
        "count": len(occ),
        "summary": f"Gaps of {IDLE_NS // NS_PER_MS} ms or more with no kernel on a compute stream, inside a step.",
        "why": "Inside a step the GPU should be busy; a gap is the host not launching work, either "
        "blocked in a runtime call or outside the runtime (Python, the scheduler).",
        "advice": "A gap outside the runtime needs the CPU op tree (RUPPELL_CPU_OPS=1) to be named.",
        "columns": ["rank", STEP, KIND, "ms", "host"],
        "occurrences": occ,
    }


def _skew_kinds(every: List[dict]) -> List[dict]:
    """The rule's judgment of the ranks' skew (ruppell.db.rules.rank_skew), a kind of step at a time: how many
    of the kind's steps are over the skew, and the kind's share of the engine steps' work."""
    by_kind = {}
    for r in every:
        e = by_kind.setdefault(r["kind"] or "?", [0, 0, 0])
        e[0], e[1], e[2] = e[0] + 1, e[1] + (r["skew"] >= SKEW), e[2] + sum(r["work_ns"].values())
    engine_ns = sum(e[2] for e in by_kind.values())
    return [
        {
            "kind": k,
            "steps": n,
            "over": over,
            "share": over / n,
            "of_engine": ns / engine_ns if engine_ns else 0.0,
            "fired": skew_kind(over / n, ns / engine_ns if engine_ns else 0.0),
        }
        for k, (n, over, ns) in sorted(by_kind.items())
    ]


def _rank_skew(s: _Scope, table: List[dict], merge: Optional[dict]):
    """The finding of ranks that disagree on a step, by the rule's definition (ruppell.db.rules.rank_skew), and
    why the rule was not run (None when it was). The kernel time is without the collectives (one that waits is
    longer on the rank that waits: "Waiting in collectives" lists those), over the steps every rank has; not
    judged where a step is not the same work on every rank."""
    procs, skip = s.procs, s.skip
    skew_not_run = own_batches(merge) if len(procs) > 1 else "one rank: nothing to compare"
    every = [r for r in table if len(r["work_ns"]) == len(procs) and r["step"] not in skip] if not skew_not_run else []
    occ = [
        {
            "step": r["step"],
            "kind": r["kind"],
            "skew": r["skew"],
            "min_ms": min(r["work_ns"].values()) / NS_PER_MS,
            "max_ms": max(r["work_ns"].values()) / NS_PER_MS,
        }
        for r in every
        if r["skew"] >= SKEW
    ]
    sk = [r["skew"] for r in every]
    skew_kinds = _skew_kinds(every)
    if not (occ or any(k["fired"] for k in skew_kinds)):
        return None, skew_not_run
    occ.sort(key=lambda o: -o["skew"])
    return {
        "id": "rank_skew",
        "severity": "warning",
        "title": "Ranks disagree on a step",
        "impact": f"spread p50 {PCT * _q(sk, 0.5):.1f}% · p99 {PCT * _q(sk, 0.99):.0f}%",
        "impact_ns": 0,
        "count": len(occ),
        "kinds": skew_kinds,
        "summary": f"Steps whose kernel time, collectives left out, differs across ranks by {SKEW:.0%} of "
        f"the mean or more: " + ", ".join(f"{k['over']} of {k['steps']} {k['kind']} steps" for k in skew_kinds) + ".",
        "why": "Ranks of one tensor-parallel group run the same program; once the collectives are left "
        "out, a spread means one rank ran more, or slower, kernels.",
        "advice": "Compare the ranks of the worst steps in Ranks. A wait inside collectives is not in "
        "this figure: see Waiting in collectives.",
        "columns": [STEP, KIND, "skew", "min_ms", "max_ms"],
        "occurrences": occ,
    }, skew_not_run


def _findings(procs: List[_ProcIndex], table: List[dict], across: _Across):
    """Rules over steps and ranks, run once at index time: each
    names its cost and lists every occurrence; the UI opens an occurrence's step. Counter steps
    (gray-parrot serialized their kernels) are left out of every rule. Returns (findings, rules
    that could not run, with why)."""
    s = _scope(procs, table)
    out = [f for f in (_host_block(s, across.worst), _comm_wait(s, across), _gpu_idle(s)) if f is not None]
    skew, skew_not_run = _rank_skew(s, table, across.merge)
    if skew is not None:
        out.append(skew)
    # rules over one rank's kernels: the first rank's (ranks of one group run the same program)
    more, not_run = _kernel_rules(procs[0], s.counted)
    out += more
    if skew_not_run and len(procs) > 1:
        not_run.append({"id": "rank_skew", "title": "Ranks disagree on a step", "why": skew_not_run})
    out.sort(key=lambda f: SEVERITY.index(f["severity"]))
    return out, not_run


def _small_gemm_occurrences(rows: List[dict]) -> List[dict]:
    """The small GEMMs' finding's occurrences from the rule's rows: an op's calls by shape, those that took
    the most time first."""
    occ = []
    for r in sorted(rows, key=lambda r: -r["ns"]):
        try:
            types = ast.literal_eval(r["dtype"])
        except (ValueError, SyntaxError):
            types = ()
        occ.append(
            {
                "op": r["op"],
                "shape": (f"{r['B']}×" if r["B"] > 1 else "") + f"{r['M']}×{r['N']}×{r['K']}",
                "dtype": str(types[1] if len(types) > 1 and types[1] else "").replace("c10::", ""),
                "count": r["count"],
                "ns": r["ns"],
                "mean_ns": r["mean_ns"],
                "gbps": r["tb_s"] * 1000.0 if r["tb_s"] else None,
            }
        )
    return occ


def _small_gemm_finding(run_dir: str, pi: "_ProcIndex", from_db: bool):
    """The page's finding of small GEMMs: the rule `small_gemm`'s rows for the first rank
    (ruppell.db.rules.small_gemms: birdeye's GEMM sheet, an op's calls by shape), so the page and the report
    say the same counts and rates. From the run database; an index built without it does not run the finding.
    Returns (finding or None, the "not run" entry or None)."""
    title = "Small GEMMs"
    if not from_db:
        return None, {
            "id": SMALL_GEMM,
            "title": title,
            "why": "needs the run database (DuckDB): this index was built without it",
        }
    try:
        from ruppell.birdeye import source
        from ruppell.birdeye.analyses import Ctx

        s = source(run_dir)
        try:
            ri = next((i for i, r in enumerate(s.ranks) if r.get("process") == pi.name), 0)
            rows, total, why = small_gemms(Ctx(s), ri)
        finally:
            s.con.close()
    except Exception as e:  # the timeline does not need this finding
        log.debug("the small GEMMs' finding could not be made", exc_info=True)
        return None, {"id": SMALL_GEMM, "title": title, "why": f"{type(e).__name__}: {e}"}
    if rows is None:
        return None, {"id": SMALL_GEMM, "title": title, "why": why}
    if not rows:
        return None, None
    occ = _small_gemm_occurrences(rows)
    small = sum(o["ns"] for o in occ)
    share = small / total if total else 0.0
    return {
        "id": SMALL_GEMM,
        "severity": INFO,
        "title": title,
        "impact": f"{small / NS_PER_S:,.2f} s in GEMMs of M ≤ {SMALL_M} on {pi.p.label}, {PCT * share:.1f}% of its kernel time, collectives left out",
        "impact_ns": small,
        "count": len(occ),
        "share": share,
        "fired": share >= RULE["small_gemm_time"],
        "summary": f"GEMMs with at most {SMALL_M} rows (M ≤ {SMALL_M}): decode-sized batches. An op's calls, by shape "
        f"(the report's GEMM table).",
        "why": "With so few rows a GEMM does little arithmetic per weight it reads, so it is bound by "
        "memory bandwidth; its tile shape matters less than how fast it streams the weights.",
        "advice": "Compare each one's rate with the GPU's memory bandwidth; batching more rows "
        "per step, or a GEMV-style kernel, is the lever.",
        "columns": ["op", "shape", "dtype", "count", "mean_us", "weight_gbps", "total_ms"],
        "occurrences": occ,
    }, None


def _run_findings(run_dir: str, procs: List[_ProcIndex], table: List[dict], across: _Across, from_db: bool):
    """Every finding of the page, in order of severity, and the rules that were not run, with why: the rules
    over steps and ranks, and the report's rule of small GEMMs (the first rank's)."""
    findings, not_run = _findings(procs, table, across)
    gemms, gemms_not_run = _small_gemm_finding(run_dir, procs[0], from_db)
    if gemms:
        findings.append(gemms)
        findings.sort(key=lambda f: SEVERITY.index(f["severity"]))
    if gemms_not_run:
        not_run.append(gemms_not_run)
    return findings, not_run
