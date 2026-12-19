# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the parts of the viewer's server share (server.py): JSON for numpy's values, the two categories
the timeline singles out, and one process of the bundle `ruppell index` wrote, its columns memory-mapped.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from ruppell.view.index import CATEGORIES, WAIT_NS

WAIT_FLAG_NS = WAIT_NS  # a collective that waited this long is flagged
MEMORY = CATEGORIES.index("memcpy")
COMM = CATEGORIES.index("comm")
# The kinds of track the tiles and the events tell apart: a track's "kind" in the index.
GPU, HOST, COPIES, RANGES = "gpu", "host", "copies", "ranges"


def _plain(o):
    """JSON for numpy scalars and the odd object in birdeye's sheets."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class Proc:
    def __init__(self, d: str):
        self.dir = d
        with open(os.path.join(d, "meta.json")) as f:
            self.meta = json.load(f)
        self.cols: Dict[str, np.ndarray] = {}
        for fn in os.listdir(d):
            if fn.endswith(".npy"):
                self.cols[fn[:-4]] = np.load(os.path.join(d, fn), mmap_mode="r")
        self.kname = [k["name"] for k in self.meta["kernels"]]
        self.kshort = [k["short"] for k in self.meta["kernels"]]
        self.kid = {n: i for i, n in enumerate(self.kname)}
        self._by_step = None
        self._corr = None

    def col(self, name):
        return self.cols.get(name, np.zeros(0))

    def step_kernels(self, step: int) -> np.ndarray:
        """Indices of a step's kernels; the order by step is built on first use."""
        if self._by_step is None:
            ks = np.asarray(self.cols["k_step"])
            order = np.argsort(ks, kind="stable")
            self._by_step = (order, ks[order])
        order, sorted_steps = self._by_step
        lo, hi = np.searchsorted(sorted_steps, [step, step + 1])
        return order[lo:hi]

    def api_by_corr(self, corr: int) -> int:
        """The API call with this correlation id (-1: none); the corr order is built on first use."""
        ac = self.cols.get("a_corr")
        if ac is None or not len(ac):
            return -1
        if self._corr is None:
            a = np.asarray(ac)
            o = np.argsort(a, kind="stable")
            self._corr = (o, a[o])
        o, sc = self._corr
        j = int(np.searchsorted(sc, corr))
        return int(o[j]) if j < len(sc) and int(sc[j]) == corr else -1

    def range_path(self, i: int) -> List[str]:
        names, par = self.meta.get("range_names", {}), self.cols.get("r_parent")
        out = []
        while i >= 0 and len(out) < 32:
            out.append(names.get(str(int(self.cols["r_name"][i])), "?"))
            i = int(par[i]) if par is not None else -1
        return out[::-1]
