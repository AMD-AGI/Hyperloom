# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Eager kernels' scopes, and every kernel's step."""

from __future__ import annotations

from typing import List

import numpy as np
from ruppell.analysis.records import HOW_EAGER, MARKER_BIT


class Steps:
    """The part of the analysis that gives the eager kernels their scope and places every kernel in a step.

    Its methods are ``ruppell.engine.Analysis``'s own: ``self`` is the analysis, and the arrays they read are the
    ones its ``__init__`` and its other parts make.
    """

    # eager
    def _eager(self):
        d = self.proc.d
        if not len(d):
            return
        replayed = getattr(self, "is_replayed", np.zeros(len(d), bool))
        cand = (~replayed) & (~self.is_marker)
        sc, co = self._ext_to_scope(d["ext"])
        ok = cand & (sc > 0)
        self.scope[ok] = sc[ok]
        self.coll[cand] = co[cand]
        self.how[ok] = HOW_EAGER

    # steps
    def _steps(self):
        p, d = self.proc, self.proc.d
        self.step_list: List[dict] = []
        if not len(d):
            return
        self._marker_steps()
        plan = getattr(p, "plan", None)
        # the steps the kernels are placed among, in the order of their starts, each with its host window
        if plan is not None:
            # a slice: every step of the process, not the slice's own, so that each kernel gets the step, and
            # the rule, that the whole process's analysis gives it. The plan knows the steps' windows on the
            # GPU, and the slice reads their host times whole. A kernel that so lands in a step of another
            # slice is the caller's to refuse (ruppell.db.sliced.outside_its_slice).
            st, en, sid, queue = plan.step_start, plan.step_end, plan.step_ids, plan.step_queue
            host = [tuple(p.step_cpu.get(s) or (None, None)) for s in sid.tolist()]
        else:
            st = np.array([s["start"] for s in self.step_list], dtype=np.uint64)
            en = np.array([s["end"] for s in self.step_list], dtype=np.uint64)
            sid = np.array([s["step"] for s in self.step_list], dtype=np.int64)
            queue = np.array([s["queue"] for s in self.step_list], dtype=np.uint64)
            host = [(s["cpu_begin"], s["cpu_end"]) for s in self.step_list]
        if not len(sid):
            return
        work = ~self.is_marker
        have_cpu = all(None not in h for h in host)
        self.cpu_rule = have_cpu
        self._among = (st, en, sid, host)
        start = self._starts_in_order()
        k = np.searchsorted(st, start, side="right") - 1  # the last step to begin before the kernel
        # a step's own queue is the one its begin marker ran on. Any other runs beside the step's markers, also
        # one that carried another step's (start-up's, on the queue HIP later gives the copies of the results)
        own = d["queue_id"] == queue[np.clip(k, 0, None)]
        gpu_placed = work & (own | (not have_cpu))
        self._place_by_gpu_time(gpu_placed, start, k)

        # CPU ownership for the other queues
        side = work & ~gpu_placed
        self._side = side
        if side.any():
            self._place_by_host_window(side)

    def _starts_in_order(self) -> np.ndarray:
        """Each dispatch's start, none before that of the one ahead of it on its queue. A queue runs its dispatches
        in order, and their times can say otherwise: ROCr turns the GPU's clock into the host's by a pair of
        readings it renews 16 times a second, which moves the times by up to a few microseconds."""
        d = self.proc.d
        start = d["start"].copy()
        for q in self.compute_queues:
            i = np.nonzero(d["queue_id"] == q)[0]
            i = i[np.argsort(d["dispatch_id"][i], kind="stable")]
            start[i] = np.maximum.accumulate(start[i])
        return start

    def _marker_steps(self):
        """The steps the markers make: ``step_list``, by their starts, and the queues the markers ran on."""
        p, d = self.proc, self.proc.d
        m = np.nonzero(self.is_marker)[0]
        code = d["ext"][m]
        coded = (code & MARKER_BIT) != 0
        self.markers_without_code = int((~coded).sum())
        m, code = m[coded], code[coded]
        stepid = ((code & ~MARKER_BIT) >> np.uint64(2)).astype(np.int64)
        kind = (code & np.uint64(3)).astype(np.int64)
        begins, ends = {}, {}
        for i, s, k in zip(m.tolist(), stepid.tolist(), kind.tolist()):
            (begins if k == 1 else ends)[s] = i
        self.compute_queues = sorted({int(q) for q in d["queue_id"][m]})
        plan = getattr(p, "plan", None)
        if plan is not None:
            # a slice of the process (ruppell.slices): the queues that carry markers are the process's
            self.compute_queues = list(plan.compute_queues)
        unpaired = 0
        for s in sorted(set(begins) | set(ends)):
            b, e = begins.get(s), ends.get(s)
            if b is None or e is None:
                unpaired += 1
                continue
            cpu = p.step_cpu.get(s, [None, None])
            self.step_list.append(
                {
                    "step": s,
                    "queue": int(d["queue_id"][b]),
                    "start": int(d["start"][b]),
                    "end": int(d["end"][e]),
                    "cpu_begin": cpu[0],
                    "cpu_end": cpu[1],
                    "fields": dict(p.step_fields.get(s, {})),
                }
            )
        self.unpaired_markers = unpaired
        self.step_list.sort(key=lambda s: s["start"])

    def _place_by_gpu_time(self, gpu_placed: np.ndarray, start: np.ndarray, k: np.ndarray):
        """The kernels placed by their time on the GPU (``gpu_placed``), each in the step it runs inside. ``start``:
        their starts (_starts_in_order); ``k``: the last step to begin before each."""
        d = self.proc.d
        st, en, sid, _host = self._among
        # GPU time: kernel inside [begin marker start, end marker end]; check the
        # step that starts last before it and the one before that (markers of
        # consecutive steps can overlap by a few hundred ns)
        inside = np.zeros(len(d), dtype=np.int8)
        chosen = np.full(len(d), -1, dtype=np.int64)
        for back in (0, 1):
            kk = k - back
            ok = kk >= 0
            kc = np.clip(kk, 0, None)
            hit = ok & (start >= st[kc]) & (d["end"] <= en[kc])
            chosen = np.where(hit & (chosen < 0), kc, chosen)
            inside += hit.astype(np.int8)
        kc = np.clip(k, 0, None)
        straddle = (k >= 0) & (inside == 0) & (start < en[kc])
        self.step[gpu_placed & (chosen >= 0)] = sid[chosen[gpu_placed & (chosen >= 0)]]
        self.step[gpu_placed & straddle] = sid[kc[gpu_placed & straddle]]
        self.step_rule[gpu_placed & ((chosen >= 0) | straddle)] = 1
        self._inside = inside
        self._straddle = straddle
        self._gpu_placed = gpu_placed

    def _place_by_host_window(self, side: np.ndarray):
        """The kernels of the other queues (``side``), each in the step whose host window launched it."""
        p, d = self.proc, self.proc.d
        st, en, sid, host = self._among
        a = p.api
        if len(a):
            ao = np.argsort(a["corr"])
            ac = a["corr"][ao]
            astart = a["start"][ao]
            pos = np.clip(np.searchsorted(ac, d["corr"][side]), 0, len(ac) - 1)
            found = ac[pos] == d["corr"][side]
            launch_ts = np.where(found, astart[pos], 0).astype(np.uint64)
        else:
            found = np.zeros(int(side.sum()), bool)
            launch_ts = np.zeros(int(side.sum()), np.uint64)
        cb = np.array([h[0] for h in host], dtype=np.uint64)
        ce = np.array([h[1] for h in host], dtype=np.uint64)
        co = np.argsort(cb)
        cbs, ces, sids, sts, ens = cb[co], ce[co], sid[co], st[co], en[co]
        j = np.searchsorted(cbs, launch_ts, side="right") - 1
        jc = np.clip(j, 0, None)
        owned = found & (j >= 0) & (launch_ts <= ces[jc])
        sidx = np.nonzero(side)[0]
        self.step[sidx[owned]] = sids[jc[owned]]
        self.step_rule[sidx[owned]] = 2
        out = owned & ((d["start"][side] < sts[jc]) | (d["end"][side] > ens[jc]))
        self.outside_owner[sidx[out]] = True
