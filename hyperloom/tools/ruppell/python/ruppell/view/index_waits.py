# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The collectives' waits across ranks: how much longer a collective ran than on the fastest rank."""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np

from ruppell.engine import short_name
from ruppell.view.index_base import CATEGORIES, WAIT_NS
from ruppell.view.index_columns import _ProcIndex


@dataclasses.dataclass
class _Colls:
    """One process's collectives in its steps, in the order of (step, start)."""

    comm: np.ndarray  # the collectives, as places among the process's kernels
    step: np.ndarray  # each one's step
    ordinal: np.ndarray  # its place among its step's collectives
    dur: np.ndarray  # its duration
    counts: Dict[int, int]  # each step's number of collectives
    order: Optional[Dict[int, bytes]]  # each step's collectives by name, in order (None: the names are not read)


def _colls_of(pi: _ProcIndex, names_seen: Dict[str, int]) -> _Colls:
    """A process's collectives. ``names_seen`` numbers the collectives' names over every process, in the order
    they are first met."""
    c = pi.cols
    comm = np.nonzero((c["k_cat"] == CATEGORIES.index("comm")) & (c["k_step"] >= 0))[0]
    comm = comm[np.lexsort((c["k_start"][comm], c["k_step"][comm]))]
    st = c["k_step"][comm]
    first = np.r_[True, st[1:] != st[:-1]] if len(st) else np.zeros(0, bool)
    grp = np.cumsum(first) - 1
    start_of = np.nonzero(first)[0]
    ordinal = np.arange(len(comm)) - (start_of[grp] if len(comm) else 0)
    dur = (c["k_end"][comm] - c["k_start"][comm]).astype(np.int64)
    u, n = np.unique(st, return_counts=True)
    counts = dict(zip(u.tolist(), n.tolist()))
    order = None
    # the step's collectives by name, in order: the ranks of a step that is matched ran the same ones
    if "k_name" in c and len(comm):
        code = np.array(
            [names_seen.setdefault(short_name(pi.knames[k]), len(names_seen)) for k in pi.kid_list], np.int64
        )
        seq = code[np.asarray(c["k_name"])[comm]]
        cut = np.nonzero(first)[0]
        order = {int(s_): part.tobytes() for s_, part in zip(st[cut].tolist(), np.split(seq, cut[1:]))}
    return _Colls(comm, st, ordinal, dur, counts, order)


class _Matched:
    """The ranks' collectives side by side: the fastest duration per (step, ordinal) over the ranks, and which
    rank ran it, on integer keys. A step goes into the key by its number among the steps with collectives, not
    by its id: a start-up step's id starts at 2**40, and id * ORD then leaves 64 bits and lands on an engine
    step's key."""

    ORD = 1 << 24

    def __init__(self, names: List[str], colls: Dict[str, _Colls], all_steps: set, refused: dict):
        self.names = names
        self.bad = np.array(sorted(refused), np.int64)
        self.ids = np.array(sorted(all_steps), np.int64)
        keyed = colls
        self.keys = (
            np.concatenate([self.key(r.step, r.ordinal) for r in keyed.values()]) if keyed else np.zeros(0, np.int64)
        )
        self.durs = np.concatenate([r.dur for r in keyed.values()]) if keyed else np.zeros(0, np.int64)
        self.who = (
            np.concatenate([np.full(len(keyed[n].comm), i, np.int64) for i, n in enumerate(names)])
            if keyed
            else np.zeros(0, np.int64)
        )
        self.uk, inv = np.unique(self.keys, return_inverse=True)
        self.inv = inv.reshape(-1)
        self.best = np.full(len(self.uk), np.iinfo(np.int64).max, np.int64)
        np.minimum.at(self.best, self.inv, self.durs)

    def key(self, st, ordn):
        return np.searchsorted(self.ids, st).astype(np.int64) * self.ORD + ordn

    def waits(self, r: _Colls, kernels: int) -> np.ndarray:
        """One process's waits, a value a kernel (``kernels`` of them): a collective's duration minus the fastest
        rank's; 0 for the other kernels, for a rank alone and in a refused step."""
        w = np.zeros(kernels, np.int64)
        if len(self.names) > 1 and len(r.comm):
            mins = self.best[np.searchsorted(self.uk, self.key(r.step, r.ordinal))]
            wc = r.dur - mins
            wc[np.isin(r.step, self.bad)] = 0
            w[r.comm] = wc
        return w

    def stragglers(self):
        """For each rank, how often it arrived last at a collective that kept another waiting WAIT_NS or more,
        the wait that caused and the wait it spent itself; and for each step, its collective with the largest
        wait and the rank it waited for."""
        names, ORD = self.names, self.ORD
        strag = {n: {"last": 0, "caused_ns": 0, "spent_ns": 0} for n in names}
        worst: Dict[int, dict] = {}
        if len(names) <= 1 or not len(self.keys):
            return strag, worst
        keys, durs, who, uk = self.keys, self.durs, self.who, self.uk
        inv, best, ids, bad = self.inv, self.best, self.ids, self.bad
        wait = durs - best[inv]
        ok = ~np.isin(ids[keys // ORD], bad)
        caused = np.bincount(inv, weights=np.where(ok, wait, 0), minlength=len(uk)).astype(np.int64)
        maxw = np.zeros(len(uk), np.int64)
        np.maximum.at(maxw, inv, np.where(ok, wait, 0))
        # the last to arrive: the rank whose copy was fastest (ties: the first rank)
        o = np.lexsort((who, durs, inv))
        first = np.r_[True, inv[o][1:] != inv[o][:-1]]
        last = np.full(len(uk), -1, np.int64)
        last[inv[o][first]] = who[o][first]
        for i, n in enumerate(names):
            strag[n]["spent_ns"] = int(np.where(ok & (who == i), wait, 0).sum())
            sel = (last == i) & (maxw >= WAIT_NS)
            strag[n]["last"] = int(sel.sum())
            strag[n]["caused_ns"] = int(caused[sel].sum())
        for j in np.nonzero(maxw >= WAIT_NS)[0].tolist():
            s_ = int(ids[uk[j] // ORD])
            if s_ not in worst or maxw[j] > worst[s_]["wait_ns"]:
                worst[s_] = {"wait_ns": int(maxw[j]), "ordinal": int(uk[j] % ORD), "last": names[int(last[j])]}
        return strag, worst


def _comm_waits(procs: List[_ProcIndex]):
    """For each process, every kernel's wait: a collective's duration minus the
    same collective's duration on the fastest rank (matched by its order among
    the step's collectives); 0 for other kernels. The fastest rank is the last
    to arrive: the others waited for it.

    Matching by order holds only when every rank ran the same collectives in
    the step, by name and in order (birdeye's alignment, which the rule
    `collective_wait` reads). A step where the counts or the names differ, or
    that some rank lacks, gets no wait at all and is returned in `refused`
    with the counts.

    Also returns, per process, how often it arrived last at a collective that
    kept another rank waiting WAIT_NS or more, the wait that caused, and per step
    the collective with the largest wait and who it waited for."""
    names_seen: Dict[str, int] = {}
    colls = {pi.name: _colls_of(pi, names_seen) for pi in procs}
    counts = {pn: r.counts for pn, r in colls.items()}
    order = {pn: r.order for pn, r in colls.items() if r.order is not None}
    all_steps = set().union(*[set(c) for c in counts.values()])
    refused = {}
    for s_ in sorted(all_steps):
        per = {pn: counts[pn].get(s_, 0) for pn in counts}
        if len(set(per.values())) > 1 or len({o.get(s_) for o in order.values()}) > 1:
            refused[s_] = per
    matched = _Matched([pi.name for pi in procs], colls, all_steps, refused)
    out = {pi.name: matched.waits(colls[pi.name], len(pi.cols["k_start"])) for pi in procs}
    strag, worst = matched.stragglers()
    return out, refused, strag, worst


def coll_by_step(procs: List["_ProcIndex"], waits: Dict[str, np.ndarray], refused) -> Dict[int, Tuple[int, int]]:
    """Per matched step, over every rank: its collectives' time and their wait (`_comm_waits`), in ns. A
    refused step is not in it."""
    out: Dict[int, list] = {}
    for pi in procs:
        c = pi.cols
        comm = np.nonzero((c["k_cat"] == CATEGORIES.index("comm")) & (c["k_step"] >= 0))[0]
        if not len(comm):
            continue
        st = np.asarray(c["k_step"])[comm]
        dur = (np.asarray(c["k_end"])[comm] - np.asarray(c["k_start"])[comm]).astype(np.int64)
        u, inv = np.unique(st, return_inverse=True)
        inv = inv.reshape(-1)
        d = np.bincount(inv, weights=dur).astype(np.int64)
        w = np.bincount(inv, weights=np.asarray(waits[pi.name])[comm]).astype(np.int64)
        for s_, a_, b_ in zip(u.tolist(), d.tolist(), w.tolist()):
            if s_ not in refused:
                e = out.setdefault(int(s_), [0, 0])
                e[0], e[1] = e[0] + a_, e[1] + b_
    return {k: (v[0], v[1]) for k, v in out.items()}
