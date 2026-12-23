# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The census: per step and per process, where the GPU time went.

For every step of every process (engine steps and named startup steps):
- the step's GPU interval (period) and busy time (union of its kernels' and copies'
  intervals), kept apart;
- summed kernel time, total and by op, and the unattributed share;
- the step's schema fields;
- the client phase it falls in, when phases are given (realtime seconds),
  aligned through the process's clock pairs; a phase is one interval or
  several (`ruppell.phases`), and the time between its intervals is not in it;
- side-stream kernels running outside their step.

Output: `census.jsonl` (one line per process and step) and
`census_scopes.npz` + `census_scopes.json` (GPU time per step and scope, in
columns: tens of thousands of steps times hundreds of scopes do not belong
in JSON).

In two parts: ``part`` is one process's sums, from its analysis, and holds nothing of
the client; ``assemble`` places the parts' steps in the client's phases and writes the
run's files. The run database's workers compute the parts and keep them (ruppell.db), and
``compute`` assembles a run directory's from there: no process's analysis is held here.
"""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from ruppell import formats
from ruppell import phases as client_phases
from ruppell.engine import Analysis

# The ns in a second: a step's times are in ns, a client's phases in realtime seconds.
NS_PER_S = 1e9
# The kind of a step that decodes and nothing else, as its ``kind`` field has it (ruppell/schemas/serving.json).
DECODE = "decode"


def _offset(a: Analysis) -> Optional[float]:
    c = a.proc.clock
    if not c:
        return None
    diffs = sorted(((x[0] + x[1]) / 2.0) - x[2] for x in c)  # sdk ns - realtime ns
    return diffs[len(diffs) // 2]


def in_repeated_block(name: str) -> bool:
    """A scope inside a repeated block, a layer: a module path with an index segment
    (model.layers.3.mlp, drafter.layers.0; a profile folds the indices to *)."""
    return any(p.isdigit() or p == "*" for p in str(name).split("."))


def _busy(starts: np.ndarray, ends: np.ndarray, group: np.ndarray, ngroups: int) -> np.ndarray:
    """Union of [start, end) intervals per group. Inputs sorted by (group, start)."""
    if not len(starts):
        return np.zeros(ngroups, dtype=np.int64)
    span = int(ends.max() - starts.min()) + 1
    base = starts.min()
    off = group.astype(np.int64) * span
    s = (starts - base).astype(np.int64) + off
    e = (ends - base).astype(np.int64) + off
    runmax = np.maximum.accumulate(e)
    prev = np.empty_like(runmax)
    prev[0] = s[0]
    prev[1:] = runmax[:-1]
    first = np.ones(len(s), dtype=bool)
    first[1:] = group[1:] != group[:-1]
    prev[first] = s[first]
    covered = np.clip(e - np.maximum(s, prev), 0, None)
    return np.bincount(group, weights=covered, minlength=ngroups).astype(np.int64)


def _phase_sums() -> List[float]:
    """One client phase's sums. 0: running requests x time, 1: time; 2: traced engine steps; 3 to 7: the traced
    decode steps' count, kernel time, attributed time, time on a module, time on a layer; 8: requests held x
    time, over the steps that recorded them, 9: such steps, 10: every weighted step; 11: time in prefill steps."""
    return [0] * 12


def held_requests(fields: dict) -> Optional[int]:
    """The requests in flight on the step's scheduler: its own, those it runs outside the step, and those
    in its queue. None when the step did not record the last two (ruppell/schemas/serving.json)."""
    if "queued_requests" not in fields or "paused_requests" not in fields:
        return None
    return fields.get("running_requests", 0) + fields["queued_requests"] + fields["paused_requests"]


@dataclasses.dataclass(frozen=True)
class _Timed:
    """A process's timed steps and the kernels in them. Of the steps: their ids in the analysis's order
    (``ids``), the order that sorts the ids (``id_order``) and how many there are (``n``). Of the kernels, a
    value each: where its record is (``wi``), its step as an index into the steps (``sidx``) and its time in
    ns (``dur``)."""

    ids: np.ndarray
    id_order: np.ndarray
    n: int
    wi: np.ndarray
    sidx: np.ndarray
    dur: np.ndarray


def _timed(a: Analysis, steps: List[dict]) -> _Timed:
    """A process's timed steps (``steps``) and the kernels in them, each with its step and its time."""
    d = a.proc.d
    work = (~a.is_marker) & (a.step >= 0) & ~a.untimed
    wi = np.nonzero(work)[0]
    # step id -> index into steps, vectorized (tens of millions of kernels)
    ids = np.array([s["step"] for s in steps], dtype=np.int64)
    id_order = np.argsort(ids)
    sidx = id_order[np.searchsorted(ids[id_order], a.step[wi].astype(np.int64))] if len(wi) else np.zeros(0, np.int64)
    dur = (d["end"][wi] - d["start"][wi]).astype(np.int64)
    n = len(steps)
    return _Timed(ids, id_order, n, wi, sidx, dur)


def _kernel_sums(a: Analysis, t: _Timed) -> Dict[str, np.ndarray]:
    """Per timed step, by the census line's key: its kernels' time, the part of that on a scope, and how many
    of its side-stream kernels ran outside it."""
    wi, sidx, dur, n = t.wi, t.sidx, t.dur, t.n
    kernel_ns = np.bincount(sidx, weights=dur, minlength=n).astype(np.int64)
    attributed = a.scope[wi] > 0
    attr_ns = np.bincount(sidx[attributed], weights=dur[attributed], minlength=n).astype(np.int64)
    outside = np.bincount(sidx[a.outside_owner[wi]], minlength=n)
    return {"kernel_ns": kernel_ns, "attributed_ns": attr_ns, "side_stream_kernels_outside_step": outside}


def _copy_sums(a: Analysis, t: _Timed) -> Dict[str, np.ndarray]:
    """Per timed step, by the census line's key: its memory copies and sets (their time, bytes and count), and
    its busy time."""
    p, d = a.proc, a.proc.d
    ids, id_order, n, wi, sidx = t.ids, t.id_order, t.n, t.wi, t.sidx
    # memory copies and sets in a step (copies.bin): their own time, bytes and count;
    # busy is the union of kernels and copies
    c = p.copies
    ci = np.nonzero((a.copy_step >= 0) & ~a.copy_untimed)[0] if len(c) else np.zeros(0, np.int64)
    csidx = id_order[np.searchsorted(ids[id_order], a.copy_step[ci])] if len(ci) else np.zeros(0, np.int64)
    copy_ns = np.bincount(csidx, weights=(c["end"][ci] - c["start"][ci]).astype(np.float64), minlength=n).astype(
        np.int64
    )
    copy_bytes = np.bincount(csidx, weights=c["bytes"][ci].astype(np.float64), minlength=n).astype(np.int64)
    copy_n = np.bincount(csidx, minlength=n)
    bs = np.concatenate([d["start"][wi], c["start"][ci]])
    be = np.concatenate([d["end"][wi], c["end"][ci]])
    bg = np.concatenate([sidx, csidx]).astype(np.int64)
    o = np.lexsort((bs, bg))
    busy = _busy(bs[o], be[o], bg[o], n)
    return {"busy_ns": busy, "copy_ns": copy_ns, "copy_bytes": copy_bytes, "copies": copy_n}


@dataclasses.dataclass(frozen=True)
class _ByScope:
    """A process's kernel time by step and scope. In columns, a row for each pair that occurs: the step as an
    index into the timed steps (``k_step``), the scope's id (``k_scope``; 0 or less for no scope) and the time
    in ns (``ns``). ``width`` is what a step's index is multiplied by in a pair's key. Of the scopes that
    occur: each one's op by its id (``ops``), and its name, op and shape by its id as text (``table``)."""

    k_step: np.ndarray
    k_scope: np.ndarray
    ns: np.ndarray
    width: int
    ops: Dict[int, str]
    table: Dict[str, dict]


def _by_scope(a: Analysis, t: _Timed) -> _ByScope:
    """A process's kernel time summed by step and scope, and the scopes that occur among its kernels."""
    wi, sidx, dur = t.wi, t.sidx, t.dur
    # by scope and op
    scopes = a.scope[wi]
    ops: Dict[int, str] = {}
    table = {}
    for sc in np.unique(scopes).tolist():
        if sc <= 0:
            continue
        info = a.scope_info(sc) or {"name": str(sc)}
        ops[sc] = str(info.get("op", ""))
        table[str(sc)] = {"name": info["name"], "op": info.get("op"), "shape": info.get("shape")}
    key = sidx * (int(scopes.max()) + 2 if len(scopes) else 1) + (scopes + 1)
    uk, inv = np.unique(key, return_inverse=True)
    ns = np.bincount(inv, weights=dur).astype(np.int64)
    width = int(scopes.max()) + 2 if len(scopes) else 1
    k_step = uk // width
    k_scope = uk % width - 1
    return _ByScope(k_step, k_scope, ns, width, ops, table)


def _by_op(by: _ByScope) -> Dict[int, Dict[str, int]]:
    """Kernel time by op, per timed step (by its index among them): a scope's time on its op, and the time on
    no scope as unattributed."""
    k_step, k_scope, ns, ops = by.k_step, by.k_scope, by.ns, by.ops
    by_op_step: Dict[int, Dict[str, int]] = {}
    for st_i, sc, v in zip(k_step.tolist(), k_scope.tolist(), ns.tolist()):
        op = ops.get(sc, "unattributed") if sc > 0 else "unattributed"
        dct = by_op_step.setdefault(st_i, {})
        dct[op] = dct.get(op, 0) + v
    return by_op_step


def _layer_ns(by: _ByScope, n: int) -> np.ndarray:
    """Per timed step (``n`` of them), its kernel time on a scope inside a repeated block."""
    k_step, k_scope, ns = by.k_step, by.k_scope, by.ns
    width, ops, table = by.width, by.ops, by.table
    # how finely the time is attributed: on a scope inside a repeated block (a module path
    # with an index, model.layers.3.mlp), per step
    in_block = np.zeros(width + 1, dtype=bool)
    for sc in ops:
        in_block[sc + 1] = in_repeated_block(table[str(sc)]["name"])
    return np.bincount(k_step, weights=np.where(in_block[k_scope + 1], ns, 0), minlength=n).astype(np.int64)


def _load(a: Analysis) -> List[tuple]:
    """Every engine step a process recorded, traced or not, by host begin time: its part's ``load``, whose
    tuple ``part`` describes."""
    p = a.proc
    # The running count is weighted over every engine step, from the fields and host begin time each step records
    # whether its kernels were (detail sampling) or not; census lines exist for traced steps only, and a sampled step's
    # count held across the steps between samples is not the load (it once overstated the client's count).
    # A step's own count is the requests of its batch. Where a prefill batch runs alone, the requests
    # already decoding wait for it and the rest wait in the queue: the load a client counts is the requests
    # the scheduler holds, which an adapter records where it can (held_requests). The time in prefill steps
    # is kept beside it, for a run whose steps carry their own count only.
    traced = {s["step"] for s in a.step_list}
    return sorted(
        (
            p.step_cpu[s][0],
            s,
            f.get("running_requests", 0),
            held_requests(f),
            f.get("kind") == "prefill",
            p.step_cpu[s][1],
            f.get("kind"),
            s in traced,
            f.get("rows"),
            s in a.untimed_step_ids,
        )
        for s, f in p.step_fields.items()
        if f.get("phase") == "engine" and s in p.step_cpu and p.step_cpu[s][0] is not None
    )


def _step_lines(steps: List[dict], sums: Dict[str, np.ndarray], by_op_step: Dict[int, Dict[str, int]]) -> List[dict]:
    """A census line per timed step, in the analysis's order, without its process and client phase: from the
    sums per step (``sums``, by the line's key) and the kernel time by op."""
    busy, kernel_ns, attr_ns = sums["busy_ns"], sums["kernel_ns"], sums["attributed_ns"]
    copy_ns, copy_bytes, copy_n = sums["copy_ns"], sums["copy_bytes"], sums["copies"]
    layer_ns, outside = sums["layer_ns"], sums["side_stream_kernels_outside_step"]
    return [
        {
            "step": s["step"],
            "start_ns": s["start"],
            "period_ns": s["end"] - s["start"],
            "busy_ns": int(busy[n_i]),
            "kernel_ns": int(kernel_ns[n_i]),
            "attributed_ns": int(attr_ns[n_i]),
            "copy_ns": int(copy_ns[n_i]),
            "copy_bytes": int(copy_bytes[n_i]),
            "copies": int(copy_n[n_i]),
            "by_op_ns": by_op_step.get(n_i, {}),
            "layer_ns": int(layer_ns[n_i]),
            "side_stream_kernels_outside_step": int(outside[n_i]),
            "fields": s["fields"],
        }
        for n_i, s in enumerate(steps)
    ]


def part(a: Analysis) -> Optional[dict]:
    """One process's census, from its analysis: everything that does not depend on the client's phases. None
    for a process with no step, no kernel record, or counter steps only.

    Plain values and int64 arrays, so that a worker can hand it back and a database can keep it:
    - ``label``, ``records_complete``, ``counter_steps_left_out``, and ``offset`` (the process's clock minus
      realtime, ns; None without a clock pair);
    - ``steps``: a census line per timed step, in the analysis's order, without its process and client phase;
    - ``scopes``: GPU time per step and scope, in columns (``step``, ``scope``, ``gpu_ns``), and
      ``scope_table``, each scope's name, op and shape by its id as text;
    - ``load``: every engine step the process recorded, traced or not, by host begin time:
      (begin, step, running requests, requests held or None, whether a prefill step, host end or None, its
      kind, whether its kernels were recorded, its rows, whether it is a counter step or the step after
      one)."""
    p, d = a.proc, a.proc.d
    if not a.step_list or not len(d):
        return None
    # counter steps (gray-parrot) are not timing: their kernels were serialized by counting
    steps = [s for s in a.step_list if s["step"] not in a.untimed_step_ids]
    if not steps:
        return None
    t = _timed(a, steps)
    sums = {**_kernel_sums(a, t), **_copy_sums(a, t)}
    by = _by_scope(a, t)
    by_op_step = _by_op(by)
    sums["layer_ns"] = _layer_ns(by, t.n)
    load = _load(a)
    ids, k_step, k_scope, ns, table = t.ids, by.k_step, by.k_scope, by.ns, by.table
    return {
        "label": p.label,
        "records_complete": p.records_complete,
        "counter_steps_left_out": len(a.untimed_step_ids),
        "offset": _offset(a),
        "steps": _step_lines(steps, sums, by_op_step),
        "scopes": {
            "step": ids[k_step] if len(k_step) else np.zeros(0, np.int64),
            "scope": k_scope.astype(np.int64),
            "gpu_ns": ns,
        },
        "scope_table": table,
        "load": load,
    }


def run_facts(reports: List[dict], merge: dict) -> dict:
    """What the census takes of the run beside its processes' parts: the cross-rank merge, and what the
    limitations read of every process's side of the report (validate.report.part): the first process's
    meta.json, whether any process has a CPU op tree, whether every one recorded copies."""
    return {
        "merge": merge,
        "meta": reports[0]["meta"] if reports else None,
        "cpu_ops": any(r["cpu_ops"] for r in reports),
        "copies": all(r["copies_recorded"] for r in reports),
    }


# A part's ``load`` tuple: its first five values are what the load by phase reads; the rest came later
# (the run database's schema 8), and a part made before them is narrower.
LOAD_WIDTH = 10


def step_coverage(part: dict) -> Dict[str, dict]:
    """How much of what a process ran its traced steps are, by step kind, from its part's ``load``: over the
    engine steps with both host times (a counter step and the one after it left out), the kind's ``steps``,
    their time on the host (``host_ns``, begin to end as the adapter marks them), the steps whose kernels
    were recorded (``traced``), those of them a kernel ran in (``with_kernels``), the traced steps' host time
    (``traced_host_ns``), and the rows the kind's steps ran (``rows``; None where no step recorded any). What
    birdeye's `step_coverage` table has per rank. Empty for a part made before ``load`` held these values."""
    with_k = {s["step"] for s in part["steps"] if s["kernel_ns"] > 0}
    out: Dict[str, dict] = {}
    for x in part["load"]:
        if len(x) < LOAD_WIDTH:
            return {}
        t, step, end, kind, traced, rows, untimed = x[0], x[1], x[5], x[6], x[7], x[8], x[9]
        if untimed or end is None or end <= t:
            continue
        c = out.setdefault(
            str(kind or "step"),
            {"steps": 0, "host_ns": 0, "traced": 0, "with_kernels": 0, "traced_host_ns": 0, "rows": None},
        )
        c["steps"] += 1
        c["host_ns"] += end - t
        if traced:
            c["traced"] += 1
            c["traced_host_ns"] += end - t
            c["with_kernels"] += step in with_k
        if isinstance(rows, (int, float)) and not isinstance(rows, bool):
            c["rows"] = (c["rows"] or 0) + rows
    return out


def _median_of(v: List[int]) -> dict:
    return {"steps": len(v), "median_ns": float(np.median(v)) if v else None}


def _by_request(v: List[int], w: List[float]) -> Optional[float]:
    """The median of ``v`` with each value counted ``w`` times (a step's requests): the lowest value at which
    half of the weight is reached. None without weight."""
    total = float(sum(w))
    if not v or total <= 0:
        return None
    acc = 0.0
    for x, n in sorted(zip(v, w)):
        acc += n
        if acc >= total / 2.0:
            return float(x)
    return float(max(v))


def decode_periods(part: dict, iv, off) -> Dict[str, dict]:
    """Per client phase, the decode steps that begin in it and their period on the host (begin to end, as the
    adapter marks them): ``steps`` and ``median_ns`` over every one, the same over the ``traced`` ones and
    over the ``untraced`` ones, and ``more_rows_than_requests``, how many ran more rows than requests (a step
    of speculative decoding is not one token a request). The traced ones beside the untraced ones are what
    tracing costs a step in the phase. Empty without phases or a clock offset, and for a part made before
    ``load`` held these values."""
    if not iv or off is None:
        return {}
    by: Dict[str, dict] = {}
    for x in part["load"]:
        if len(x) < LOAD_WIDTH:
            return {}
        t, r, end, kind, traced, rows, untimed = x[0], x[2], x[5], x[6], x[7], x[8], x[9]
        if kind != DECODE or untimed or end is None or end <= t:
            continue
        for ph, _hi in client_phases.all_at(iv, (t - off) / NS_PER_S):
            b = by.setdefault(ph, {"all": [], "traced": [], "untraced": [], "more": 0})
            b["all"].append(end - t)
            b["traced" if traced else "untraced"].append(end - t)
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (rows, r)) and rows > r:
                b["more"] += 1

    return {
        ph: {
            **_median_of(b["all"]),
            "traced": _median_of(b["traced"]),
            "untraced": _median_of(b["untraced"]),
            "more_rows_than_requests": b["more"],
        }
        for ph, b in by.items()
    }


def token_cadence(part: dict, iv, off) -> Dict[str, dict]:
    """Per client phase, the token cadence of the steps that decode (kind decode or mixed) and begin in it:
    the time from a step's begin on the host to the next engine step's begin. That, not a step's own period,
    is what a client measures from a token to the next: an adapter's step may end before the scheduler's
    turn, the detokenizer and the reply are done (vLLM's does; SGLang's runs to the next step's begin).

    ``steps`` and ``median_ns`` over every such step, and ``by_request_median_ns``, the median with each step
    counted once per request it ran: a step of 24 requests is 24 tokens, and a client's median is over tokens.
    Where the batch changes inside a phase the two differ (there are more steps a second while few requests
    run, and more tokens while many do), and the one by request is the client's. The same three over the
    ``traced`` and the ``untraced`` steps; ``decode_steps`` and, of those, ``more_rows_than_requests``
    (speculative decoding: such a step is not one token a request). A counter step, the one after it, and a
    step before either are left out. Empty without phases or a clock offset, and for a part made before
    ``load`` held these values."""
    if not iv or off is None:
        return {}
    load = part["load"]
    by: Dict[str, dict] = {}
    for x, nxt in zip(load, load[1:]):
        if len(x) < LOAD_WIDTH:
            return {}
        t, r, kind, traced, rows, untimed = x[0], x[2], x[6], x[7], x[8], x[9]
        if kind not in (DECODE, "mixed") or untimed or nxt[9] or nxt[0] <= t:
            continue
        # a step's weight: the requests it ran (one where the adapter records no count)
        n = float(r) if isinstance(r, (int, float)) and not isinstance(r, bool) and r > 0 else 1.0
        for ph, _hi in client_phases.all_at(iv, (t - off) / NS_PER_S):
            b = by.setdefault(
                ph,
                {
                    "all": [],
                    "traced": [],
                    "untraced": [],
                    "w_all": [],
                    "w_traced": [],
                    "w_untraced": [],
                    "decode": 0,
                    "more": 0,
                },
            )
            which = "traced" if traced else "untraced"
            b["all"].append(nxt[0] - t)
            b["w_all"].append(n)
            b[which].append(nxt[0] - t)
            b["w_" + which].append(n)
            if kind == DECODE:
                b["decode"] += 1
                if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (rows, r)) and rows > r:
                    b["more"] += 1

    def of(b: dict, which: str) -> dict:
        return {**_median_of(b[which]), "by_request_median_ns": _by_request(b[which], b["w_" + which])}

    return {
        ph: {
            **of(b, "all"),
            "traced": of(b, "traced"),
            "untraced": of(b, "untraced"),
            "decode_steps": b["decode"],
            "more_rows_than_requests": b["more"],
        }
        for ph, b in by.items()
    }


def running_over(load: List[tuple], first: Optional[int] = None, last: Optional[int] = None) -> Optional[dict]:
    """The requests in flight over the engine steps ``first`` to ``last`` (step ids, ends included; every step
    without them), time-weighted as the census's load by client phase is: a step's count holds from its begin
    on the host until the next engine step begins. ``load``: a part's, in the order of the steps' begins.

    ``running`` (the count the scheduler ran in the step), ``held`` (the requests it held, where every one of
    the steps recorded it; None otherwise), ``steps`` and ``seconds``. None when no step of the range has a
    step after it."""
    r_sum = held_sum = w_sum = 0.0
    n = n_held = 0
    for x, nxt in zip(load, load[1:]):
        t, step, r, held = x[0], x[1], x[2], x[3]
        if (first is not None and step < first) or (last is not None and step > last):
            continue
        w = nxt[0] - t
        if w <= 0 or not isinstance(r, (int, float)) or isinstance(r, bool):
            continue
        r_sum += r * w
        w_sum += w
        n += 1
        if held is not None:
            held_sum += held * w
            n_held += 1
    if not n or w_sum <= 0:
        return None
    return {
        "running": r_sum / w_sum,
        "held": held_sum / w_sum if n_held == n else None,
        "steps": n,
        "seconds": w_sum / NS_PER_S,
    }


def _lines(pt: dict, iv) -> List[dict]:
    """A process's lines of the census, a step each, from its part: each step with its process and the client
    phase it is placed in (``iv``: the phases' intervals; None without them or without a clock offset)."""
    label, off = pt["label"], pt["offset"]
    own: List[dict] = []
    for s in pt["steps"]:
        phase = None
        if iv and off is not None:
            phase = client_phases.at(iv, (s["start_ns"] - off) / NS_PER_S, last=True)[0]
        own.append(
            {
                "process": label,
                "step": s["step"],
                "start_ns": s["start_ns"],
                "period_ns": s["period_ns"],
                "busy_ns": s["busy_ns"],
                "kernel_ns": s["kernel_ns"],
                "attributed_ns": s["attributed_ns"],
                "copy_ns": s["copy_ns"],
                "copy_bytes": s["copy_bytes"],
                "copies": s["copies"],
                "by_op_ns": s["by_op_ns"],
                "layer_ns": s["layer_ns"],
                "side_stream_kernels_outside_step": s["side_stream_kernels_outside_step"],
                "client_phase": phase,
                "fields": s["fields"],
            }
        )
    return own


def _load_by_phase(pt: dict, iv) -> Dict[str, List[int]]:
    """A process's load by client phase, from every engine step its part's ``load`` has: a phase's sums
    (``_phase_sums``) by its name. Empty without phases or a clock offset, and for a part with no load."""
    off = pt["offset"]
    # Time-weighted like the workload census, within each
    # client phase only: a step's running count holds until the next step
    # begins or the phase ends. Over a whole run it would not mean much:
    # a count would hold across the idle time between phases. Nor across the gaps
    # between a phase's intervals: a step's count holds to its interval's end.
    by_phase: Dict[str, List[int]] = {}
    placed = bool(iv) and off is not None
    every = pt["load"]
    # A step counts in every phase that holds it: a client file may name each replay and, as one more
    # phase, all of them. (The load went to the first such phase and the steps to the last, so a phase
    # given beside another over the same time had its steps or its load, never both.)
    if every and placed:
        for (t, _, r, held, prefill, *_), nxt in zip(every, every[1:]):
            t_next = nxt[0]
            for ph, hi in client_phases.all_at(iv, (t - off) / NS_PER_S):
                w = min(t_next, hi * NS_PER_S + off) - t
                acc = by_phase.setdefault(ph, _phase_sums())
                acc[0] += r * w
                acc[1] += w
                acc[10] += 1
                if held is not None:
                    acc[8] += held * w
                    acc[9] += 1
                if prefill:
                    acc[11] += w
    return by_phase


def _steps_by_phase(pt: dict, iv, eng: List[dict], by_phase: Dict[str, List[int]]) -> Dict[str, List[int]]:
    """Adds a process's traced engine steps (``eng``: their lines) to the sums of every client phase that
    holds them (``by_phase``): the steps, the decode steps' coverage and, for a part with no ``load``, the
    load. Returns the decode steps' ids by phase."""
    off, every = pt["offset"], pt["load"]
    decode_steps: Dict[str, List[int]] = {}
    for x, nxt in zip(eng, eng[1:]):
        if not x["client_phase"]:
            continue
        for ph, hi in client_phases.all_at(iv, (x["start_ns"] - off) / NS_PER_S):
            acc = by_phase.setdefault(ph, _phase_sums())
            if not every:
                w = min(nxt["start_ns"], hi * NS_PER_S + off) - x["start_ns"]
                r = x["fields"].get("running_requests", 0)
                acc[0] += r * w
                acc[1] += w
            acc[2] += 1
            # coverage: decode steps' GPU time attributed to any scope,
            # and to a model or drafter module (a (layer, op) key; the runner's
            # own work is attributed but not to a layer)
            if x["fields"].get("kind") == DECODE:
                acc[3] += 1
                acc[4] += x["kernel_ns"]
                acc[5] += x["attributed_ns"]
                acc[6] += x["attributed_ns"] - x["by_op_ns"].get("runner", 0)
                # granularity: on a module inside a repeated block (a layer). A compiled
                # region whose modules run no hooks puts its time on the scope around it
                acc[7] += x["layer_ns"]
                decode_steps.setdefault(ph, []).append(x["step"])
    return decode_steps


def _top_scopes(pt: dict, decode_steps: Dict[str, List[int]]) -> Dict[str, Tuple[str, int]]:
    """By client phase, the module path with the most GPU time over the phase's decode steps
    (``decode_steps``: their ids by phase), and that time. No entry for a phase with no such time."""
    k_id, k_scope, ns = pt["scopes"]["step"], pt["scopes"]["scope"], pt["scopes"]["gpu_ns"]
    # by module path (a path is several scope ids, one per input shape), for the largest scope of
    # each phase's decode steps: the paths in the order of their first scope id
    names: Dict[str, int] = {}
    idx_of = {int(sc): names.setdefault(info["name"], len(names)) for sc, info in pt["scope_table"].items()}
    # each row's path, through the scope ids that occur (a few hundred), not a Python value a row
    uniq, inv = np.unique(k_scope, return_inverse=True)
    k_name = (
        np.array([idx_of.get(sc, -1) for sc in uniq.tolist()], dtype=np.int64)[inv]
        if len(k_scope)
        else np.zeros(0, np.int64)
    )
    by_name = list(names)
    top: Dict[str, Tuple[str, int]] = {}
    for ph, sl in decode_steps.items():
        m = np.isin(k_id, sl) & (k_name >= 0)
        t = np.bincount(k_name[m], weights=ns[m], minlength=len(names)) if m.any() else np.zeros(0)
        if len(t) and t.max() > 0:
            j = int(t.argmax())
            top[ph] = (by_name[j], int(t[j]))
    return top


def _by_client_phase(
    by_phase: Dict[str, List[int]], top: Dict[str, Tuple[str, int]], periods: Dict[str, dict], cadence: Dict[str, dict]
) -> Dict[str, dict]:
    """A process's entry in the summary by client phase, from the phases' sums (``_phase_sums``), their top
    scopes, and the decode steps' periods on the host and the token cadence by phase."""
    return {
        k: {
            "engine_steps": v[2],
            "seconds": v[1] / NS_PER_S,
            "mean_running_requests_time_weighted": v[0] / v[1] if v[1] else None,
            # over the same steps and time, when every one of them recorded it
            "mean_requests_held_time_weighted": v[8] / v[1] if v[1] and v[9] and v[9] == v[10] else None,
            "prefill_seconds": v[11] / NS_PER_S,
            "decode_steps": v[3],
            "decode_kernel_ns": v[4],
            "decode_attributed_share": v[5] / v[4] if v[4] else None,
            "decode_module_share": v[6] / v[4] if v[4] else None,
            "decode_layer_share": v[7] / v[4] if v[4] else None,
            "decode_top_scope": top[k][0] if k in top else None,
            "decode_top_scope_share": top[k][1] / v[4] if k in top and v[4] else None,
            # every decode step of the phase and its period on the host, traced or not
            "decode_host_period": periods.get(k),
            # each decoding step's begin to the next step's: the client's token cadence
            "token_cadence": cadence.get(k),
        }
        for k, v in by_phase.items()
    }


def _process(pt: dict, iv) -> Tuple[List[dict], dict]:
    """A process's lines of the census, a step each, and its entry in the summary, from its part: each step
    placed in the client's phases (``iv``: their intervals), and the load by phase."""
    off = pt["offset"]
    own = _lines(pt, iv)
    eng = [ln for ln in own if ln["fields"].get("phase") == "engine"]
    by_phase = _load_by_phase(pt, iv)
    decode_steps = _steps_by_phase(pt, iv, eng, by_phase)
    top = _top_scopes(pt, decode_steps)
    periods = decode_periods(pt, iv, off)
    cadence = token_cadence(pt, iv, off)
    entry = {
        "steps": len(pt["steps"]),
        "counter_steps_left_out": pt["counter_steps_left_out"],
        "engine_steps": len(eng),
        "records_complete": pt["records_complete"],
        "kernel_ns": sum(s["kernel_ns"] for s in pt["steps"]),
        "attributed_ns": sum(s["attributed_ns"] for s in pt["steps"]),
        "engine_busy_over_period": (sum(x["busy_ns"] for x in eng) / sum(x["period_ns"] for x in eng)) if eng else None,
        "mean_running_requests_per_step": (sum(x["fields"].get("running_requests", 0) for x in eng) / len(eng))
        if eng
        else None,
        "by_client_phase": _by_client_phase(by_phase, top, periods, cadence),
        # by step kind, how much of what the process ran its traced steps are
        "step_coverage": step_coverage(pt),
    }
    return own, entry


def process_summary(pt: dict) -> dict:
    """A process's entry in the summary of a census with no client phases, from its part alone: its steps,
    its engine steps, whether its records are complete, its GPU time and how much of it is attributed, and
    how much of what it ran its traced steps are, by step kind. What the check's criteria read of a census
    when the client gave no phase; the run database keeps it with the part, so a check need not read the
    part's steps."""
    return _process(pt, client_phases.intervals(None))[1]


def summarise(entries: Dict[str, dict], run: dict, lines: int) -> Dict:
    """The census summary from its processes' entries (``_process``; by label, in the processes' order), the
    run's facts (``run_facts``) and the number of lines."""
    from ruppell.limits import for_run

    summary = {
        formats.KEY: formats.of("census_summary.json"),
        "files": {n: formats.of(n) for n in ("census.jsonl", "census_scopes.npz")},
        "processes": dict(entries),
    }
    summary["lines"] = lines
    summary["merge"] = run["merge"]
    # processes with engine steps whose records stop at a periodic flush: their
    # last steps are missing, and ranks then disagree on their engine steps
    summary["incomplete_processes"] = [
        k for k, v in summary["processes"].items() if v["engine_steps"] and not v["records_complete"]
    ]
    summary["limitations"] = for_run(
        run["meta"], cpu_ops=run["cpu_ops"], incomplete=bool(summary["incomplete_processes"]), copies=run["copies"]
    )
    return summary


def assemble(parts: List[Optional[dict]], run: dict, phases: Optional[Dict[str, object]], out_dir: str) -> Dict:
    """The run's census from its processes' parts (``part``; None entries are skipped) and the run's facts
    (``run_facts``): each step placed in the client's phases, the load by phase, and the files written to
    ``out_dir``. Returns the summary."""
    iv = client_phases.intervals(phases)
    lines: List[dict] = []
    # The rows by step and scope of every process, for census_scopes.npz: as many as the steps times the
    # scopes (240 M on a run of eight ranks and 576,000 steps). Filled into arrays made once: as Python
    # lists they were the command's memory, 40 GB of it on that run.
    present = [pt for pt in parts if pt is not None]
    rows = sum(len(pt["scopes"]["step"]) for pt in present)
    width = max([len(pt["label"]) for pt in present if len(pt["scopes"]["step"])] + [1])
    col_proc = np.empty(rows, dtype=f"<U{width}") if rows else np.array([])
    col_step, col_scope, col_ns = (np.empty(rows, dtype=np.int64) for _ in range(3))
    at = 0
    scope_table: Dict[str, Dict[str, dict]] = {}
    entries: Dict[str, dict] = {}
    for pt in present:
        label = pt["label"]
        scope_table[label] = pt["scope_table"]
        k_id, k_scope, ns = pt["scopes"]["step"], pt["scopes"]["scope"], pt["scopes"]["gpu_ns"]
        if len(k_id):
            col_proc[at : at + len(k_id)] = label
            col_step[at : at + len(k_id)], col_scope[at : at + len(k_id)], col_ns[at : at + len(k_id)] = (
                k_id,
                k_scope,
                ns,
            )
            at += len(k_id)
        own, entries[label] = _process(pt, iv)
        lines += own
    summary = summarise(entries, run, len(lines))
    with open(os.path.join(out_dir, "census.jsonl"), "w") as f:
        for ln in lines:
            f.write(json.dumps(ln, separators=(",", ":")) + "\n")
    np.savez_compressed(
        os.path.join(out_dir, "census_scopes.npz"), process=col_proc, step=col_step, scope=col_scope, gpu_ns=col_ns
    )
    with open(os.path.join(out_dir, "census_scopes.json"), "w") as f:
        json.dump(scope_table, f)
    with open(os.path.join(out_dir, "census_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def compute(
    run_dir: str,
    phases: Optional[Dict[str, object]] = None,
    out_dir: Optional[str] = None,
    jobs: Optional[int] = None,
    db: Optional[str] = None,
) -> Dict:
    """A run's census, from the parts its database keeps (ruppell.db.run_parts: built first when it is not
    current, with ``jobs`` workers, at ``db``). ``phases``: name -> ``(start, end)`` or a list of them,
    realtime seconds (`ruppell.phases`)."""
    from ruppell.db import run_parts

    reports, parts, merge = run_parts(run_dir, jobs=jobs, db=db)
    return assemble(parts, run_facts(reports, merge), phases, out_dir or run_dir)
