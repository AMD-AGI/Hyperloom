# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The viewer's server, tables for a selection (server.py): /api/analysis (kernel time by category, module,
scope, op or kernel, per process) and /api/stats (birdeye's tables)."""

from __future__ import annotations

import os
import time
from typing import Dict, NamedTuple

import numpy as np


def _selected(p, steps: set, t0: int, t1: int) -> tuple:
    """The kernels of a process in a selection (its steps, and a range where t1 is after t0), and the time of
    each one in it."""
    c = p.cols
    s, e = np.asarray(c["k_start"]), np.asarray(c["k_end"])
    if steps:
        # a step's kernels from the per-step order: binary searches, not a scan of every kernel
        parts = [p.step_kernels(x) for x in sorted(steps)]
        ix = np.sort(np.concatenate(parts)) if parts else np.zeros(0, np.int64)
    else:
        ix = np.arange(len(s))
    if t1 > t0:
        ix = ix[(s[ix] < t1) & (e[ix] > t0)]
    if t1 > t0:
        # a range counts only the part of each kernel inside it
        dur = (np.minimum(e[ix], t1) - np.maximum(s[ix], t0)).astype(np.int64)
    else:
        dur = (e[ix] - s[ix]).astype(np.int64)
    return ix, dur


def _keys(p, group: str, ix) -> tuple:
    """Under a grouping, the key of each selected kernel, and what a key is called."""
    c = p.cols
    if group == "category":
        keys = np.asarray(c["k_cat"])[ix].astype(np.int64)

        def label(k):
            return p.meta["categories"][k]
    elif group == "module":
        keys = np.asarray(c["k_scope"])[ix]
        sc = p.meta["scopes"]

        def label(k):
            return (sc.get(str(k)) or {}).get("op") or "unattributed"
    elif group == "scope":
        keys = np.asarray(c["k_scope"])[ix]
        sc = p.meta["scopes"]

        def label(k):
            return (sc.get(str(k)) or {}).get("name") or "unattributed"
    elif group == "op":
        oi = np.asarray(c["k_op"])[ix]
        oid = np.asarray(c["o_id"]) if "o_id" in c and len(c["o_id"]) else np.zeros(1, np.int64)
        keys = np.where(oi >= 0, oid[np.clip(oi, 0, max(len(oid) - 1, 0))], -1)
        sigs = p.meta["op_sigs"]

        def label(k):
            return (sigs.get(str(k)) or {}).get("name", "no op") if k >= 0 else "no op"
    else:
        keys = np.asarray(c["k_name"])[ix].astype(np.int64)

        def label(k):
            return p.kshort[k]

    return keys, label


def _grouped(keys, label, dur, wait) -> dict:
    """The selected kernels by what their key is called: the time, the count, the longest, the wait."""
    rows: Dict[str, list] = {}
    if len(keys):
        u, inv = np.unique(keys, return_inverse=True)
        inv = inv.reshape(-1)
        tot = np.bincount(inv, weights=dur)
        cnt = np.bincount(inv)
        mx = np.zeros(len(u), np.int64)
        np.maximum.at(mx, inv, dur)
        wt = np.bincount(inv, weights=wait)
        for k, a, b, m_, w_ in zip(u.tolist(), tot.tolist(), cnt.tolist(), mx.tolist(), wt.tolist()):
            lab = label(int(k))
            r = rows.setdefault(lab, [0, 0, 0, 0])
            r[0] += a
            r[1] += b
            r[2] = max(r[2], m_)
            r[3] += w_
    return rows


def _table(rows: dict, total: float) -> list:
    """A grouping's rows for the wire, the one with the most time first. ``total``: the selection's time."""
    return sorted(
        (
            {
                "key": k,
                "ns": int(v[0]),
                "count": int(v[1]),
                "mean_ns": v[0] / v[1] if v[1] else 0,
                "max_ns": int(v[2]),
                "wait_ns": int(v[3]),
                "share": v[0] / total if total else 0,
            }
            for k, v in rows.items()
        ),
        key=lambda r: -r["ns"],
    )


def _not_there(res: dict, missing: list) -> str:
    """Why tables asked for by name are not among a result's, and which are."""
    why = "; ".join(f"{k}: {res['skipped'][k]}" if k in res["skipped"] else f"{k}: no such table" for k in missing)
    return f"not in this selection ({why}); its tables: {', '.join(res['sheets'])}"


class Selection(NamedTuple):
    """What a request selects of birdeye's table: the ranks by their place in it, the steps, and the range
    in ns from the run's origin (none where t1r is not after t0r)."""

    ri: list
    steps: list
    t0r: int
    t1r: int


class Tables:
    """Tables over a selection of a run's kernels: a time range, steps, processes. Reads the run's ``procs``,
    ``T0``, ``index`` and ``dir``, and keeps birdeye's table in ``_bk`` behind ``_bk_lock``."""

    def analysis(self, req: dict) -> dict:
        group = req.get("group", "category")
        steps = {int(s) for s in req.get("steps") or []}
        t0, t1 = int(req.get("t0") or 0) + self.T0, int(req.get("t1") or 0) + self.T0
        procs = req.get("procs") or list(self.procs)
        out = {"group": group, "processes": {}}
        for pn in procs:
            p = self.procs[pn]
            c = p.cols
            ix, dur = _selected(p, steps, t0, t1)
            wait = np.asarray(c["k_wait"])[ix] if "k_wait" in c else np.zeros(len(ix), np.int64)
            # where in a collective its wait falls is not recorded: inside a range, at most the clipped time
            wait = np.minimum(wait, dur)
            keys, label = _keys(p, group, ix)
            rows = _grouped(keys, label, dur, wait)
            total = float(dur.sum()) if len(dur) else 0.0
            out["processes"][pn] = {
                "label": p.meta["label"],
                "kernels": int(len(ix)),
                "kernel_ns": int(total),
                "rows": _table(rows, total),
            }
        return out

    def _birdeye(self):
        """birdeye's table of the run's kernels, read on first use."""
        from ruppell.birdeye.readers import load_kernels

        with self._bk_lock:
            if self._bk is None:
                self._bk = load_kernels(os.path.join(self.dir, "birdeye"))
        return self._bk

    def _selection(self, t, req: dict) -> Selection:
        """What a request selects, read from its fields."""
        t0r, t1r = int(req.get("t0") or 0), int(req.get("t1") or 0)
        steps = [int(s) for s in req.get("steps") or []]
        procs = req.get("procs") or list(self.procs)
        ri = [i for i, r in enumerate(t.ranks) if r.get("process") in procs]
        return Selection(ri, steps, t0r, t1r)

    def _masks(self, t, sel: Selection) -> tuple:
        """A selection as two masks: over the table's kernels, and over its traced steps."""
        ri, steps, t0r, t1r = sel
        rk = np.asarray(t.c["rank"])
        mask = np.isin(rk, ri)
        smask = np.isin(t.steps["rank"], ri)
        if steps:
            mask &= np.isin(np.asarray(t.c["step"]), steps)
            smask &= np.isin(t.steps["step"], steps)
        if t1r > t0r:
            a, b = t0r + self.T0, t1r + self.T0
            mask &= (np.asarray(t.c["start"]) < b) & (np.asarray(t.c["end"]) > a)
            smask &= (t.steps["start"] < b) & (t.steps["end"] > a)
        return mask, smask

    def _steps_mask(self, t, sel: Selection, smask):
        """A selection as a mask over every recorded step, the untraced ones with the traced."""
        from ruppell.birdeye.readers import step_keys

        ri, steps, t0r, t1r = sel
        # every recorded step in the selection, for the tables weighted by step kind: a traced step when it
        # is selected above; an untraced one (a sampled run's) by its rank, its id, and its host times, which
        # are on the clock of the GPU times. One that recorded no host time is in a selection without a range.
        ev = t.all_steps
        every, traced = step_keys(ev, t.steps)
        amask = ev["traced"] & np.isin(every, traced[smask])
        other = ~ev["traced"] & np.isin(ev["rank"], ri)
        if steps:
            other &= np.isin(ev["step"], steps)
        if t1r > t0r:
            a, b = t0r + self.T0, t1r + self.T0
            end = np.where(ev["host_end"] >= 0, ev["host_end"], ev["host_begin"])
            other &= (ev["host_begin"] >= 0) & (ev["host_begin"] < b) & (end > a)
        return amask | other

    def stats(self, req: dict) -> dict:
        """birdeye's tables (docs/birdeye.md) over a selection: a time range (t0, t1, relative),
        steps, and the processes to include; ``rank``: the process whose per-rank tables are shown;
        ``sheets``: only these tables, by name (one that the selection has not is an error, with the
        reason where birdeye gave one, and the names there are)."""
        if not self.index.get("stats"):
            return {
                "error": "this run was indexed without birdeye's table (ruppell index without --no-stats builds it)"
                + (f": {self.index['stats_error']}" if self.index.get("stats_error") else "")
            }
        from ruppell.birdeye.analyses import analyze

        t = self._birdeye()
        sel = self._selection(t, req)
        mask, smask = self._masks(t, sel)
        n = int(mask.sum())
        if not n:
            return {"error": "no kernels in the selection", "rows": 0}
        tt = time.time()
        sub = t.select(mask, smask, self._steps_mask(t, sel, smask))
        _, _, t0r, t1r = sel
        if t1r > t0r:
            sub.c["start"] = np.maximum(sub.c["start"], t0r + self.T0)
            sub.c["end"] = np.minimum(sub.c["end"], t1r + self.T0)
        rank = req.get("rank")
        try:
            res = analyze(sub, rank=rank if rank is None else int(rank), short_us=float(req.get("short_us") or 10.0))
        except RuntimeError as e:  # birdeye's tables run on DuckDB: the analysis extra (duckdb, pyarrow)
            return {"error": str(e), "rows": n}
        top = int(req.get("top") or 200)
        want = [str(k) for k in req.get("sheets") or []]
        missing = [k for k in want if k not in res["sheets"]]
        if missing:
            return {"error": _not_there(res, missing), "rows": n}
        sheets = {
            k: {"columns": s.columns, "rows": s.rows[:top], "n": len(s.rows), "note": s.note}
            for k, s in res["sheets"].items()
            if not want or k in want
        }
        return {
            "rows": n,
            "sheets": sheets,
            "skipped": res["skipped"],
            "summary": res["summary"],
            "seconds": round(time.time() - tt, 2),
        }
