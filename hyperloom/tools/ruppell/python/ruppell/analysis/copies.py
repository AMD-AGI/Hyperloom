# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Memory copies and sets: their scope and their step."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional

import numpy as np
from ruppell.analysis.records import HOW_EAGER, HOW_GRAPH_NOSCOPE, HOW_NAMES, HOW_NONE, _by_corr, copy_name


class Copies:
    """The part of the analysis that gives the memory copies and sets their scope and their step.

    Its methods are ``ruppell.engine.Analysis``'s own: ``self`` is the analysis, and the arrays they read are the
    ones its ``__init__`` and its other parts make.
    """

    # Copies and sets: the records of copies.bin.
    def _copies(self):
        """Memory copies and sets, attributed by the kernels' rules.
        - Scope: an eagerly issued one takes the scope pushed on its thread
          (external correlation). One issued by a graph launch stays
          unscoped (graph:no-scope): the SDK names no node.
        - Step: by GPU time on the compute streams, where the markers run;
          otherwise by the CPU window of the call that issued it, as
          side-stream kernels are. ROCm's DMA copies have no stream, so they
          take the CPU rule."""
        p, c = self.proc, self.proc.copies
        n = len(c)
        self.copy_scope = np.zeros(n, dtype=np.int64)
        self.copy_how = np.zeros(n, dtype=np.int8)
        self.copy_step = np.full(n, -1, dtype=np.int64)
        self.copy_step_rule = np.zeros(n, dtype=np.int8)  # 1 gpu time, 2 cpu owner
        self.copy_names = [copy_name(p.platform, k, dr) for k, dr in zip(c["kind"].tolist(), c["direction"].tolist())]
        if not n:
            return
        # a copy made inside a collective call keeps the scope the call was made from
        sc, _ = self._ext_to_scope(c["ext"])
        ok = sc > 0
        self.copy_scope[ok] = sc[ok]
        self.copy_how[ok] = HOW_EAGER
        launches = getattr(self, "launch_corr", np.zeros(0, np.uint64))
        if len(launches):
            from_launch = (self.copy_how == HOW_NONE) & np.isin(c["corr"], launches)
            self.copy_how[from_launch] = HOW_GRAPH_NOSCOPE

        among = getattr(self, "_among", None)  # the steps the kernels were placed among (_steps)
        if among is None:
            return
        st, en, sid, host = among
        have_cpu = getattr(self, "cpu_rule", False)
        on_compute = np.zeros(n, bool)
        gpu = on_compute | (not have_cpu)
        k = np.searchsorted(st, c["start"], side="right") - 1
        kc = np.clip(k, 0, None)
        hit = gpu & (k >= 0) & (c["start"] < en[kc])
        self.copy_step[hit] = sid[kc[hit]]
        self.copy_step_rule[hit] = 1
        side = ~gpu
        if side.any() and len(p.api):
            launch_ts = _by_corr(c["corr"][side], p.api["corr"], p.api["start"])
            cb = np.array([h[0] for h in host], dtype=np.uint64)
            ce = np.array([h[1] for h in host], dtype=np.uint64)
            co = np.argsort(cb)
            cbs, ces, sids = cb[co], ce[co], sid[co]
            j = np.searchsorted(cbs, launch_ts, side="right") - 1
            jc = np.clip(j, 0, None)
            owned = (launch_ts > 0) & (j >= 0) & (launch_ts <= ces[jc])
            sidx = np.nonzero(side)[0]
            self.copy_step[sidx[owned]] = sids[jc[owned]]
            self.copy_step_rule[sidx[owned]] = 2

    def _copies_report(self) -> Optional[dict]:
        p, c = self.proc, self.proc.copies
        if not p.copies_recorded:
            return None
        # copies in a counter step are counted, not timed
        dur = np.where(self.copy_untimed, 0, (c["end"] - c["start"]).astype(np.int64))
        by = defaultdict(lambda: [0, 0, 0])
        for nm, b, t in zip(self.copy_names, c["bytes"].tolist(), dur.tolist()):
            e = by[nm]
            e[0], e[1], e[2] = e[0] + 1, e[1] + int(b), e[2] + int(t)
        t_total = int(dur.sum())
        return {
            "count": int(len(c)),
            "gpu_time_ns": t_total,
            "attributed_share": (int(dur[self.copy_scope > 0].sum()) / t_total) if t_total else None,
            "attributed_by": dict(Counter(HOW_NAMES[int(h)] for h in self.copy_how)),
            "in_a_step": int((self.copy_step >= 0).sum()),
            "step_rule": {
                "gpu time": int((self.copy_step_rule == 1).sum()),
                "cpu owner": int((self.copy_step_rule == 2).sum()),
            },
            "by_name": {k: {"count": v[0], "bytes": v[1], "gpu_time_ns": v[2]} for k, v in sorted(by.items())},
        }
