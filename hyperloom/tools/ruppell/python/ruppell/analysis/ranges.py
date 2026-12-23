# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The ranges and the collective calls recorded around the kernels."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

import numpy as np
from ruppell.analysis.records import RANGE_KIND, RANGE_PUSH


def _innermost(t0: np.ndarray, t1: np.ndarray, pts: np.ndarray):
    """Intervals [t0, t1] on one thread and points in time on it: the innermost interval
    open at each point, and each interval's enclosing interval, as positions (-1: none). A
    sweep in time: at equal times an interval starts before a point, a point comes before
    an interval ends, and a longer interval starts first."""
    ni, nk = len(t0), len(pts)
    t = np.concatenate([t0, pts, t1])
    typ = np.concatenate([np.zeros(ni, np.int8), np.ones(nk, np.int8), np.full(ni, 2, np.int8)])
    ref = np.concatenate([np.arange(ni), np.arange(nk), np.arange(ni)])
    tie = np.concatenate([-(t1 - t0).astype(np.int64), np.zeros(nk + ni, np.int64)])
    owner = np.full(nk, -1, np.int64)
    parent = np.full(ni, -1, np.int64)
    stack: List[int] = []
    for j in np.lexsort((tie, typ, t)).tolist():
        kind, x = int(typ[j]), int(ref[j])
        if kind == 0:
            parent[x] = stack[-1] if stack else -1
            stack.append(x)
        elif kind == 1:
            if stack:
                owner[x] = stack[-1]
        elif stack and stack[-1] == x:
            stack.pop()
        elif x in stack:
            stack.remove(x)
    return owner, parent


class Ranges:
    """The part of the analysis that reads the ranges and the collective calls recorded around the kernels.

    Its methods are ``ruppell.engine.Analysis``'s own: ``self`` is the analysis, and the arrays they read are the
    ones its ``__init__`` and its other parts make.
    """

    # NVTX and ROCTX ranges
    def _ranges(self):
        """Each kernel's NVTX (ROCTX) range: the innermost push range open on its launching
        thread at its launch point, as for the CPU op tree, so a replayed kernel's is the
        range open when its graph was captured. ``nvtx``: index into proc.ranges, -1 when
        none. ``range_parent``: each push range's enclosing push range on its thread (any
        domain), -1 at the top. ruppell's own scopes are not replaced: a range sits outside
        the scope (``scope``) a kernel already has. Start/end ranges and marks attribute no
        kernel."""
        p, d = self.proc, self.proc.d
        r = p.ranges
        self.nvtx = np.full(len(d), -1, dtype=np.int64)
        self.range_parent = np.full(len(r), -1, dtype=np.int64)
        if not len(r):
            return
        push = np.nonzero(r["kind"] == RANGE_PUSH)[0]
        want = np.nonzero(self.launch_ts > 0)[0]
        for tid in np.unique(r["thread_id"][push]).tolist():
            oi = push[r["thread_id"][push] == tid]
            ki = want[self.launch_tid[want] == tid]
            owner, parent = _innermost(r["t0"][oi], r["t1"][oi], self.launch_ts[ki])
            self.range_parent[oi] = np.where(parent >= 0, oi[np.maximum(parent, 0)], -1)
            hit = owner >= 0
            self.nvtx[ki[hit]] = oi[owner[hit]]

    def _calls(self):
        """Collective calls recorded as ranges (proc.calls):
        a kernel launched inside one, on its thread at its launch point (eager, or when its graph
        was captured), gets the innermost one's kind in ``coll`` where no pushed id gave it a
        call. A run that recorded both (RUPPELL_COLLECTIVE_MARK=both) says how they agree, in
        ``_calls_check``: kernels with a call both ways, the same call or another, and with one
        way only."""
        p, d = self.proc, self.proc.d
        c = p.calls
        self._calls_check: Optional[dict] = None
        if not len(c) or not len(d):
            return
        by_range = np.zeros(len(d), np.int64)
        want = np.nonzero(self.launch_ts > 0)[0]
        for tid in np.unique(c["thread_id"]).tolist():
            ci = np.nonzero(c["thread_id"] == tid)[0]
            ki = want[self.launch_tid[want] == tid]
            owner, _ = _innermost(
                c["t0"][ci].astype(np.int64), c["t1"][ci].astype(np.int64), self.launch_ts[ki].astype(np.int64)
            )
            hit = owner >= 0
            by_range[ki[hit]] = c["name"][ci[owner[hit]]].astype(np.int64)
        pushed, ranged = self.coll > 0, by_range > 0
        self._calls_check = {
            "calls": int(len(c)),
            "kernels_in_a_call": int(ranged.sum()),
            "agree": int((pushed & ranged & (self.coll == by_range)).sum()),
            "differ": int((pushed & ranged & (self.coll != by_range)).sum()),
            "pushed_only": int((pushed & ~ranged).sum()),
            "range_only": int((ranged & ~pushed).sum()),
        }
        self.coll = np.where(pushed, self.coll, by_range)

    def range_label(self, i: int) -> Optional[str]:
        """Range ``i`` of proc.ranges by name: its text, prefixed by its domain unless that is
        NVTX's unnamed one or ROCTX's."""
        if i < 0:
            return None
        dom, text = self.proc.range_names.get(int(self.proc.ranges["name"][i]), ("?", "?"))
        return text if dom in ("default", "roctx") else f"{dom}:{text}"

    def range_path(self, i: int) -> List[str]:
        """The push ranges around range ``i``, outermost first, ending with ``i``."""
        out: List[str] = []
        while i >= 0 and len(out) < 64:
            out.append(self.range_label(i))
            i = int(self.range_parent[i])
        return out[::-1]

    def _ranges_report(self, work: np.ndarray) -> Optional[dict]:
        """What the ranges cover. Per range name: instances, the kernels launched inside them
        (nested ranges included) and their GPU time,
        and for kernels launched eagerly inside a range, its projection on the GPU (first
        kernel's start to last kernel's end, summed over instances). Replayed kernels are
        counted apart: their range is the one open at capture."""
        p, d = self.proc, self.proc.d
        if not p.ranges_recorded:
            return None
        r = p.ranges
        dur = (d["end"] - d["start"]).astype(np.int64) if len(d) else np.zeros(0, np.int64)
        has = (self.nvtx >= 0) & work
        replayed = getattr(self, "is_replayed", np.zeros(len(d), bool))
        nr = len(r)
        acc, proj = self._range_totals(has, dur, replayed)
        rows = self._range_rows(acc, proj)
        t_work = int(dur[work].sum()) if len(d) else 0
        t_in = int(dur[has].sum()) if len(d) else 0
        return {
            "source": (p.meta.get("nvtx") or {}).get("source"),
            "meta": p.meta.get("nvtx"),
            "records": int(nr),
            "by_kind": {
                RANGE_KIND.get(int(k), str(int(k))): int(v) for k, v in zip(*np.unique(r["kind"], return_counts=True))
            },
            "by_domain": dict(Counter(p.range_names.get(int(x), ("?",))[0] for x in r["name"].tolist())),
            "kernels_in_a_range": {
                "count": int(has.sum()),
                "gpu_time_ns": t_in,
                "share_of_work_gpu_time": (t_in / t_work) if t_work else None,
                "eager": int((has & ~replayed).sum()),
                "replayed": int((has & replayed).sum()),
            },
            "kernels_with_a_range_and_no_scope": int((has & (self.scope <= 0)).sum()),
            "by_name": rows[:100],
        }

    def _range_totals(self, has: np.ndarray, dur: np.ndarray, replayed: np.ndarray):
        """For each range record: the kernels launched inside it and their GPU time, the eager ones (``kernels``,
        ``gpu``) and the replayed (``rkernels``, ``rgpu``), a kernel counting in every range that encloses it;
        and the eager kernels' projection on the GPU, the first one's start to the last one's end."""
        d = self.proc.d
        nr = len(self.proc.ranges)
        acc = {k: np.zeros(nr, np.int64) for k in ("kernels", "gpu", "rkernels", "rgpu")}
        first = np.full(nr, np.iinfo(np.int64).max, np.int64)
        last = np.zeros(nr, np.int64)
        idx = np.nonzero(has)[0]
        cur = self.nvtx[idx].copy()
        for _ in range(64):  # up the enclosing ranges: a kernel counts in each
            live = cur >= 0
            if not live.any():
                break
            k, c = idx[live], cur[live]
            rep = replayed[k]
            np.add.at(acc["kernels"], c[~rep], 1)
            np.add.at(acc["gpu"], c[~rep], dur[k[~rep]])
            np.add.at(acc["rkernels"], c[rep], 1)
            np.add.at(acc["rgpu"], c[rep], dur[k[rep]])
            np.minimum.at(first, c[~rep], d["start"][k[~rep]].astype(np.int64))
            np.maximum.at(last, c[~rep], d["end"][k[~rep]].astype(np.int64))
            cur[live] = self.range_parent[c]
        proj = np.where(acc["kernels"] > 0, last - first, 0)
        return acc, proj

    def _range_rows(self, acc: dict, proj: np.ndarray) -> List[dict]:
        """The report's rows, one a range name, from the records' totals (``_range_totals``): the names with
        the most GPU time first."""
        p = self.proc
        r = p.ranges
        nr = len(r)
        by: Dict[int, dict] = {}
        for i in range(nr):
            nid = int(r["name"][i])
            e = by.setdefault(
                nid,
                {
                    "instances": 0,
                    "instances_with_kernels": 0,
                    "kernels": 0,
                    "gpu_time_ns": 0,
                    "projected_ns": 0,
                    "replayed_kernels": 0,
                    "replayed_gpu_time_ns": 0,
                    "kind": RANGE_KIND.get(int(r["kind"][i]), str(int(r["kind"][i]))),
                },
            )
            e["instances"] += 1
            e["instances_with_kernels"] += int(acc["kernels"][i] > 0 or acc["rkernels"][i] > 0)
            e["kernels"] += int(acc["kernels"][i])
            e["gpu_time_ns"] += int(acc["gpu"][i])
            e["projected_ns"] += int(proj[i])
            e["replayed_kernels"] += int(acc["rkernels"][i])
            e["replayed_gpu_time_ns"] += int(acc["rgpu"][i])
        rows = []
        for nid, e in by.items():
            dom, text = p.range_names.get(nid, ("?", "?"))
            rows.append({"domain": dom, "name": text, **e})
        rows.sort(key=lambda e: -(e["gpu_time_ns"] + e["replayed_gpu_time_ns"]))
        return rows

    # collective calls
    def coll_info(self, cid: int) -> Optional[dict]:
        """A collective call by id: its operation and attributes (backend, dtype, numel, bytes,
        world, rank), without its parent scope."""
        v = self.proc.defs.get(int(cid))
        if not v or v[0] != "collective":
            return None
        return {"id": int(cid), "op": v[1], **{k: x for k, x in v[2].items() if k != "parent"}}

    def _collectives_report(self, work: np.ndarray) -> Optional[dict]:
        """What the adapter's collective calls cover: the collective kernels (by name) with a
        call, eager and replayed, and per call kind (operation, backend, dtype, elements, group
        size) its kernels, their GPU time and the bytes each call moves. Kernels inside a call
        that are not collective kernels (copies into a buffer, a layout change after a gather)
        are counted apart. None when the run has no collective definition."""
        d = self.proc.d
        if not len(self._coll_keys) or not len(d):
            return None
        from ruppell.limits import is_collective

        dur = (d["end"] - d["start"]).astype(np.int64)
        coll_kids = [k for k in np.unique(d["kernel_id"]).tolist() if is_collective(self.kernel_name.get(int(k), ""))]
        is_c = np.isin(d["kernel_id"], np.array(coll_kids, dtype=np.uint64)) & work
        rep = getattr(self, "is_replayed", np.zeros(len(d), bool))
        has = self.coll > 0
        # one pass: each kernel with a call to its call kind
        sel = np.nonzero(has & work)[0]
        ucid, inv = np.unique(self.coll[sel], return_inverse=True)
        kinds: Dict[tuple, int] = {}
        rows: List[dict] = []
        kidx = np.zeros(len(ucid), np.int64)
        for j, cid in enumerate(ucid.tolist()):
            ci = self.coll_info(cid) or {}
            key = (ci.get("op"), ci.get("backend"), ci.get("dtype"), ci.get("numel"), ci.get("world"))
            if key not in kinds:
                kinds[key] = len(rows)
                rows.append(
                    {
                        "op": key[0],
                        "backend": key[1],
                        "dtype": key[2],
                        "numel": key[3],
                        "world": key[4],
                        "bytes": ci.get("bytes"),
                    }
                )
            kidx[j] = kinds[key]
        g = kidx[inv]
        c_, r_, du = is_c[sel], rep[sel], dur[sel]
        nk = len(rows)
        counts = {
            "collective_kernels": np.bincount(g[c_], minlength=nk),
            "replayed": np.bincount(g[c_ & r_], minlength=nk),
            "gpu_time_ns": np.bincount(g[c_], weights=du[c_], minlength=nk),
            "other_kernels": np.bincount(g[~c_], minlength=nk),
        }
        for i, r in enumerate(rows):
            r.update({k: int(v[i]) for k, v in counts.items()})
        out = sorted(rows, key=lambda r: -r["gpu_time_ns"])
        t_c = int(dur[is_c].sum())
        return {
            "calls_defined": int(self._coll_defined),
            "by_range": getattr(self, "_calls_check", None),
            "collective_kernels": int(is_c.sum()),
            "with_a_call": int((is_c & has).sum()),
            "share_with_a_call": float((is_c & has).sum() / is_c.sum()) if is_c.any() else None,
            "share_of_time_with_a_call": float(dur[is_c & has].sum() / t_c) if t_c else None,
            "eager": {"kernels": int((is_c & ~rep).sum()), "with_a_call": int((is_c & ~rep & has).sum())},
            "replayed": {"kernels": int((is_c & rep).sum()), "with_a_call": int((is_c & rep & has).sum())},
            "without_a_call": [
                {"kernel": n_, "count": c_}
                for n_, c_ in Counter(
                    self.kernel_name.get(int(k), "?") for k in d["kernel_id"][is_c & ~has].tolist()
                ).most_common(10)
            ],
            "by_call": out[:100],
        }
