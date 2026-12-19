# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The viewer's server, a track's events as rows and one step on every rank (server.py): /api/events and
/api/rankstep."""

from __future__ import annotations

import dataclasses

import numpy as np

from ruppell.view import native
from ruppell.view.index import HOST_BLOCK_NS, IDLE_NS
from ruppell.view.server_base import COMM, COPIES, GPU, HOST, RANGES, WAIT_FLAG_NS
from ruppell.view.server_tiles import Tiles


@dataclasses.dataclass(frozen=True)
class EventsAsked:
    """What events() may be asked beside the track and the range: its keywords, each with the default it had.
    ``q``: a part of a name, which the events are held to; ``sort``: ``start`` or ``dur``; ``limit``: the most
    rows."""

    q: str = ""
    sort: str = "start"
    limit: int = 500


def _names(p, kind: str) -> tuple:
    """Where a track of ``kind`` keeps its events' names: the list an id counts into, where the ids are places
    in a list, and the column that holds the id."""
    m = p.meta
    if kind == GPU:
        names, ncol = p.kshort, "k_name"
    elif kind == HOST:
        names, ncol = None, "a_op"
    elif kind == COPIES:
        names, ncol = m["copy_names"], "c_name"
    elif kind == RANGES:
        names, ncol = None, "r_name"
    else:
        names, ncol = None, "o_id"
    return names, ncol


def _matching(p, kind: str, names, ql: str) -> list:
    """The ids of the names of a track of ``kind`` that hold ``ql`` (in lower case)."""
    m = p.meta
    if kind == GPU:
        ok = [i for i, (n, sh) in enumerate(zip(p.kname, p.kshort)) if ql in n.lower() or ql in sh.lower()]
    elif kind == HOST:
        ok = [int(k) for k, v in m["api_ops"].items() if ql in v.lower()]
    elif kind == COPIES:
        ok = [i for i, n in enumerate(names) if ql in n.lower()]
    elif kind == RANGES:
        ok = [int(k) for k, v in m["range_names"].items() if ql in v.lower()]
    else:
        ok = [int(k) for k, v in m["op_sigs"].items() if ql in str(v.get("name", "")).lower()] + [
            int(k) for k, v in m["scopes"].items() if ql in str(v.get("name", "")).lower()
        ]
    return ok


def _shown(ix, dur, sort: str, limit: int) -> tuple:
    """The events to show, at most ``limit``, and their durations: the longest first when sorted by duration,
    else the first ones."""
    total = len(ix)
    if sort == "dur" and total > limit:
        keep = np.argpartition(-dur, limit)[:limit]
        ix, dur = ix[keep], dur[keep]
    if sort == "dur":
        o = np.argsort(-dur, kind="stable")
        ix, dur = ix[o], dur[o]
    ix, dur = ix[:limit], dur[:limit]
    return ix, dur


def _fill(r: dict, p, kind: str, names) -> None:
    """Into a row ``r``, what an event of a track of ``kind`` shows beside its start and its duration."""
    m, c, i = p.meta, p.cols, r["i"]
    if kind == GPU:
        sc = int(c["k_scope"][i])
        r.update(
            name=p.kshort[int(c["k_name"][i])],
            step=int(c["k_step"][i]),
            module=(m["scopes"].get(str(sc)) or {}).get("name") if sc > 0 else None,
            wait=int(c["k_wait"][i]) if "k_wait" in c else 0,
        )
    elif kind == HOST:
        r.update(name=m["api_ops"].get(str(int(c["a_op"][i])), str(int(c["a_op"][i]))), corr=int(c["a_corr"][i]))
    elif kind == COPIES:
        r.update(name=names[int(c["c_name"][i])], bytes=int(c["c_bytes"][i]), step=int(c["c_step"][i]))
    elif kind == RANGES:
        r.update(name=m["range_names"].get(str(int(c["r_name"][i])), "?"), depth=int(c["r_depth"][i]))
    else:
        oid, ok_ = str(int(c["o_id"][i])), int(c["o_kind"][i])
        r.update(
            name=(m["op_sigs"].get(oid) or {}).get("name") if ok_ == 1 else (m["scopes"].get(oid) or {}).get("name"),
            depth=int(c["o_depth"][i]),
        )


def _rank_colls(p, r: dict, step: int, s0: int) -> None:
    """Into ``r``: the collectives of the step that waited, in ns from the rank's step start ``s0``."""
    ks = p.step_kernels(step)
    if "k_wait" in p.cols and len(ks):
        kc = np.asarray(p.cols["k_cat"])[ks]
        comm = ks[kc == COMM]
        comm = comm[np.argsort(np.asarray(p.cols["k_start"])[comm], kind="stable")]
        w = np.asarray(p.cols["k_wait"])[comm]
        for o in np.nonzero(w >= WAIT_FLAG_NS)[0].tolist():
            j = int(comm[o])
            r["colls"].append(
                {
                    "ordinal": o,
                    "i": j,
                    "at": int(p.cols["k_start"][j]) - s0,
                    "ns": int(p.cols["k_end"][j] - p.cols["k_start"][j]),
                    "wait": int(w[o]),
                }
            )


class Events(Tiles):
    """A track's events in a range, and a step across the ranks: both from the tiles' ``_span``. Reads the
    run's ``procs``, ``T0`` and ``step_row``."""

    def events(self, pname: str, t: int, t0: int, t1: int, **asked) -> dict:
        """One track's events in [t0, t1) (relative), filtered by a name substring, as rows."""
        q, sort, limit = dataclasses.astuple(EventsAsked(**asked))
        p = self.procs[pname]
        c = p.cols
        t0, t1 = t0 + self.T0, t1 + self.T0
        tr, s, e, cat, base, lo, hi = self._span(pname, t, t0, t1)
        ix = np.arange(lo, hi) + base
        if len(ix):
            ix = ix[np.asarray(e[lo:hi]) > t0]
        kind = tr["kind"]
        names, ncol = _names(p, kind)
        ql = q.strip().lower()
        if ql and len(ix):
            ok = _matching(p, kind, names, ql)
            ix = ix[np.isin(np.asarray(c[ncol])[ix], np.array(ok, np.int64))]
        total = int(len(ix))
        st = {GPU: "k_start", HOST: "a_start", COPIES: "c_start", RANGES: "r_start"}.get(kind, "o_start")
        en = st.replace("start", "end")
        dur = np.asarray(c[en])[ix].astype(np.int64) - np.asarray(c[st])[ix].astype(np.int64)
        ix, dur = _shown(ix, dur, sort, limit)
        starts = (np.asarray(c[st])[ix].astype(np.int64) - self.T0).tolist()
        rows = []
        for j, i in enumerate(ix.tolist()):
            r = {"i": i, "start": starts[j], "dur": int(dur[j])}
            _fill(r, p, kind, names)
            rows.append(r)
        k = {GPU: "k", HOST: "a", COPIES: "c", RANGES: "r"}.get(kind, "o")
        return {"kind": kind, "label": tr["label"], "total": total, "rows": rows, "k": k}

    def _rank_busy(self, pn: str, r: dict, s0: int, s1: int, px: int) -> None:
        """Into ``r``: the compute stream's busy share and its top category in each of ``px`` buckets of the
        rank's step, [s0, s1)."""
        p = self.procs[pn]
        comp = [ti for ti, t in enumerate(p.meta["tracks"]) if t["kind"] == GPU and t.get("compute")]
        if comp:
            tr, s, e, cat, base, lo, hi = self._span(pn, comp[0], s0, s1)
            ss, ee, cc = np.asarray(s[lo:hi]), np.asarray(e[lo:hi]), np.asarray(cat[lo:hi])
            md = max(s0 - int(ss[0]), 0) if len(ss) else 0
            busy, count, top, _ = native.bucketize(native.Slices(ss, ee, cc, md), s0, s1, px)
            width = (s1 - s0) / px
            r["busy"] = np.minimum(np.round(busy / width * 100), 100).astype(np.int64).tolist()
            r["top"] = top.tolist()

    def _rank_idle(self, pn: str, r: dict, s0: int, s1: int) -> None:
        """Into ``r``: the gaps of the rank's step, [s0, s1), with nothing on the GPU."""
        p = self.procs[pn]
        # idle: nothing on the GPU at all (any stream, any copy), as the gpu_idle finding counts it
        ss_, ee_ = [], []
        for ti, t in enumerate(p.meta["tracks"]):
            if t["kind"] in (GPU, COPIES):
                _, s, e, _, _, lo, hi = self._span(pn, ti, s0, s1)
                ss_.append(np.asarray(s[lo:hi]).astype(np.int64))
                ee_.append(np.asarray(e[lo:hi]).astype(np.int64))
        if ss_:
            s_all, e_all = np.concatenate(ss_), np.concatenate(ee_)
            o = np.argsort(s_all, kind="stable")
            s_all, e_all = np.r_[s_all[o], s1], np.maximum.accumulate(np.r_[s0, e_all[o]])
            gap = s_all - e_all
            for k in np.nonzero(gap >= IDLE_NS)[0].tolist():
                r["idle"].append({"at": int(e_all[k]) - s0, "ns": int(gap[k])})

    def _rank_blocks(self, pn: str, r: dict, s0: int, s1: int) -> None:
        """Into ``r``: the API calls of the rank's step, [s0, s1), that held the host."""
        p = self.procs[pn]
        for ti, t in enumerate(p.meta["tracks"]):
            if t["kind"] != HOST:
                continue
            tr, s, e, cat, base, lo, hi = self._span(pn, ti, s0, s1)
            d = np.asarray(e[lo:hi]).astype(np.int64) - np.asarray(s[lo:hi]).astype(np.int64)
            for k in np.nonzero(d >= HOST_BLOCK_NS)[0].tolist():
                j = base + lo + k
                r["blocks"].append(
                    {
                        "at": int(p.cols["a_start"][j]) - s0,
                        "ns": int(d[k]),
                        "op": p.meta["api_ops"].get(str(int(p.cols["a_op"][j])), "?"),
                    }
                )

    def rankstep(self, step: int, px: int = 600) -> dict:
        """One step on every rank, aligned at each rank's begin marker: the compute stream's busy
        share per bucket, host blocks, idle gaps and the collectives that waited, in ns from the
        rank's step start."""
        row = self.step_row.get(step)
        if row is None:
            raise KeyError(f"step {step}")
        out = {"step": step, "kind": row["kind"], "period_ns": row["period_ns"], "last": row.get("last"), "ranks": []}
        longest = 0
        for pn, p in self.procs.items():
            st = next((s for s in p.meta["steps"] if s["step"] == step), None)
            if st is None:
                continue
            s0, s1 = st["start"] + self.T0, st["end"] + self.T0
            longest = max(longest, s1 - s0)
            r = {
                "p": pn,
                "label": p.meta["label"],
                "start": st["start"],
                "len": s1 - s0,
                "busy": [],
                "top": [],
                "blocks": [],
                "idle": [],
                "colls": [],
            }
            self._rank_busy(pn, r, s0, s1, px)
            self._rank_idle(pn, r, s0, s1)
            self._rank_blocks(pn, r, s0, s1)
            _rank_colls(p, r, step, s0)
            out["ranks"].append(r)
        out["longest"] = longest
        return out
