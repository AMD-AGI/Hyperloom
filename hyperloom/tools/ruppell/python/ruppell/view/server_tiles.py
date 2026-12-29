# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The viewer's server, a track for a time range (server.py): /api/tile, the raw slices when they are few
enough, else per-pixel buckets (native.bucketize), and a counter's samples as a series.
"""

from __future__ import annotations

import numpy as np

from ruppell.view import native
from ruppell.view.server_base import COPIES, GPU, HOST, MEMORY, RANGES, WAIT_FLAG_NS, Proc

RAW_PER_PX = 2.0  # raw slices when a track has at most this many per pixel in range
RAW_MAX = 20000


def _series_values(values: np.ndarray, there: np.ndarray) -> list:
    """A series' values for the wire, a bucket each: to four decimals, null where the bucket has no sample."""
    return [round(float(x), 4) if k else None for x, k in zip(values.tolist(), there.tolist())]


def _raw(c: dict, span: tuple, t0: int) -> dict:
    """A track's slices in a range, each as it is, its times from ``t0``. ``c``: the process's columns;
    ``span``: what Tiles._span gives (the track, its starts, ends and categories, its base, the bounds)."""
    tr, s, e, _, base, lo, hi = span
    kind = tr["kind"]
    ee = np.asarray(e[lo:hi])
    keep = ee > t0
    ix = np.nonzero(keep)[0] + lo
    g = ix + base
    out = {
        "mode": "raw",
        "s": (np.asarray(s[ix]).astype(np.int64) - t0).tolist(),
        "e": (np.asarray(e[ix]).astype(np.int64) - t0).tolist(),
        "i": g.tolist(),
    }
    if kind == GPU:
        out["c"] = np.asarray(c["k_cat"][g]).tolist()
        out["n"] = np.asarray(c["k_name"][g]).tolist()
        out["m"] = np.asarray(c["k_scope"][g]).tolist()
        out["h"] = np.asarray(c["k_how"][g]).tolist()
        w = np.asarray(c["k_wait"][g]) if "k_wait" in c else np.zeros(len(g))
        out["w"] = (w >= WAIT_FLAG_NS).astype(int).tolist()
        out["wn"] = np.where(w >= WAIT_FLAG_NS, w, 0).astype(np.int64).tolist()
    elif kind == HOST:
        out["n"] = np.asarray(c["a_op"][g]).tolist()
        out["c"] = [0] * len(g)
    elif kind == COPIES:
        out["n"] = np.asarray(c["c_name"][g]).tolist()
        out["c"] = [MEMORY] * len(g)
        out["b"] = np.asarray(c["c_bytes"][g]).astype(np.int64).tolist()
    elif kind == RANGES:
        out["n"] = np.asarray(c["r_name"][g]).tolist()
        out["c"] = np.asarray(c["r_kind"][g]).tolist()
        out["d"] = np.asarray(c["r_depth"][g]).tolist()
    else:
        out["n"] = np.asarray(c["o_id"][g]).tolist()
        out["c"] = np.asarray(c["o_kind"][g]).tolist()
        out["d"] = np.asarray(c["o_depth"][g]).tolist()
    return out


def _lod(c: dict, span: tuple, t0: int, t1: int, px: int) -> dict:
    """A track in [t0, t1) as ``px`` buckets: each one's busy share and its category with the most time, and
    the longest slices drawn whole. ``c`` and ``span``: as _raw takes them."""
    tr, s, e, cat, base, lo, hi = span
    kind = tr["kind"]
    # bucketize from the first overlapping slice on (max_dur makes the scan start there)
    ss, ee, cc = np.asarray(s[lo:hi]), np.asarray(e[lo:hi]), np.asarray(cat[lo:hi])
    md = max(t0 - int(ss[0]), 0) if len(ss) else 0
    busy, count, top, longest = native.bucketize(native.Slices(ss, ee, cc, md), t0, t1, px)
    width = (t1 - t0) / px
    # each bucket's longest slice, kept only when it spans two buckets or more: the UI
    # draws it whole, narrower ones are already in the busy bars (most of a tile otherwise)
    L = longest[longest >= 0] + lo
    uniq = np.unique(L)
    su, eu = np.asarray(s[uniq]).astype(np.int64), np.asarray(e[uniq]).astype(np.int64)
    wide = (eu - su) >= 2 * width
    uniq, su, eu = uniq[wide], su[wide], eu[wide]
    g = uniq + base
    ls = {"i": g.tolist(), "s": (su - t0).tolist(), "d": (eu - su).tolist()}
    if kind == GPU:
        ls["n"] = np.asarray(c["k_name"][g]).tolist()
        ls["c"] = np.asarray(c["k_cat"][g]).tolist()
        ls["m"] = np.asarray(c["k_scope"][g]).tolist()
        w = np.asarray(c["k_wait"][g]) if "k_wait" in c else np.zeros(len(g))
        ls["wn"] = np.where(w >= WAIT_FLAG_NS, w, 0).astype(np.int64).tolist()
    elif kind == HOST:
        ls["n"] = np.asarray(c["a_op"][g]).tolist()
    elif kind in (RANGES, COPIES):
        ls["n"] = np.asarray(c["r_name" if kind == RANGES else "c_name"][g]).tolist()
    # busy as a percent of the bucket; a bucket with any slice shows at least 1
    pct = np.minimum(np.round(busy / width * 100), 100).astype(np.int64)
    pct[(count > 0) & (pct == 0)] = 1
    return {"mode": "lod", "busy": pct.tolist(), "top": top.tolist(), "long": ls, "native": native.native()}


class Tiles:
    """A run's tracks for a time range. Reads the run's ``procs`` and ``T0``, and keeps each track's
    running maximum of its ends in ``endmax``."""

    def _track(self, p: Proc, t: int):
        tr = p.meta["tracks"][t]
        lo, hi = tr["lo"], tr["hi"]
        kind, c = tr["kind"], p.cols
        if kind == GPU:
            return tr, c["k_start"][lo:hi], c["k_end"][lo:hi], c["k_cat"][lo:hi], lo
        if kind == HOST:
            return tr, c["a_start"][lo:hi], c["a_end"][lo:hi], np.zeros(hi - lo, np.uint8), lo
        if kind == COPIES:
            return tr, c["c_start"][lo:hi], c["c_end"][lo:hi], np.full(hi - lo, MEMORY, np.uint8), lo
        if kind == RANGES:
            return tr, c["r_start"][lo:hi], c["r_end"][lo:hi], c["r_kind"][lo:hi], lo
        if kind == "counter":
            return tr, c["d_t0"][lo:hi], c["d_t1"][lo:hi], np.zeros(hi - lo, np.uint8), lo
        return tr, c["o_start"][lo:hi], c["o_end"][lo:hi], c["o_kind"][lo:hi], lo

    def series(self, p: Proc, tr: dict, t0: int, t1: int, px: int) -> dict:
        """A counter row (gray-parrot's device samples) for [t0, t1) (absolute): per pixel bucket,
        the samples' mean (a percentage or a plain value) or their rate (bytes over the samples'
        time, as GB/s), and the bucket's largest sample on the same scale; null where none."""
        c = p.cols
        lo, hi = tr["lo"], tr["hi"]
        s = np.asarray(c["d_t0"][lo:hi]).astype(np.int64)
        e = np.asarray(c["d_t1"][lo:hi]).astype(np.int64)
        v = np.asarray(c["d_val"][lo:hi])
        a, b = int(np.searchsorted(s, t0 - max(int(tr.get("max_dur", 0)), 1))), int(np.searchsorted(s, t1))
        s, e, v = s[a:b], e[a:b], v[a:b]
        rate = tr.get("scale") == "rate"
        width = (t1 - t0) / px
        if len(s) and width < float(np.median(e - s)):
            # zoomed in past the sampling interval: each bucket takes the sample covering its centre
            centre = t0 + (np.arange(px) + 0.5) * width
            j = np.searchsorted(s, centre, "right") - 1
            jc = np.clip(j, 0, None)
            ok = (j >= 0) & (centre < e[jc])
            each = v / np.maximum(e - s, 1) if rate else v
            out_v = _series_values(each[jc], ok)
            return {
                "mode": "series",
                "v": out_v,
                "mx": out_v,
                "unit": tr.get("unit"),
                "scale": tr.get("scale"),
                "samples": int(((e > t0) & (s < t1)).sum()),
            }
        mid = (s + e) // 2
        keep = (mid >= t0) & (mid < t1)
        s, e, v, mid = s[keep], e[keep], v[keep], mid[keep]
        bk = ((mid - t0) * px // max(t1 - t0, 1)).astype(np.int64)
        n = np.bincount(bk, minlength=px)[:px]
        if rate:
            dt = np.maximum(e - s, 1).astype(np.float64)
            val = np.bincount(bk, weights=v, minlength=px)[:px] / np.maximum(
                np.bincount(bk, weights=dt, minlength=px)[:px], 1
            )
            each = v / dt
        else:
            val = np.bincount(bk, weights=v, minlength=px)[:px] / np.maximum(n, 1)
            each = v
        mx = np.full(px, -np.inf)
        if len(bk):
            np.maximum.at(mx, bk, each)
        out_v = _series_values(val, n)
        out_m = _series_values(mx, n)
        return {
            "mode": "series",
            "v": out_v,
            "mx": out_m,
            "unit": tr.get("unit"),
            "scale": tr.get("scale"),
            "samples": int(len(v)),
        }

    def _first(self, pname: str, t: int, e: np.ndarray, t0: int) -> int:
        """The first slice that can reach past t0: a binary search on the running
        maximum of the track's ends (cached per track), so one long slice does not
        drag every slice before it into a window."""
        key = (pname, t)
        em = self.endmax.get(key)
        if em is None:
            em = np.maximum.accumulate(np.asarray(e)) if len(e) else np.zeros(0, np.uint64)
            self.endmax[key] = em
        return int(np.searchsorted(em, t0, "right"))

    def _span(self, pname: str, t: int, t0: int, t1: int):
        """A track's slices overlapping [t0, t1) (absolute ns): (track, starts, ends, cats, base, lo, hi)."""
        p = self.procs[pname]
        tr, s, e, cat, base = self._track(p, t)
        lo = self._first(pname, t, e, t0)
        hi = max(int(np.searchsorted(s, t1, "left")), lo)
        return tr, s, e, cat, base, lo, hi

    def tile(self, pname: str, t: int, t0: int, t1: int, px: int) -> dict:
        """t0, t1 relative to the run; slices come back relative to t0."""
        t0, t1 = t0 + self.T0, t1 + self.T0
        p = self.procs[pname]
        if p.meta["tracks"][t]["kind"] == "counter":
            return self.series(p, p.meta["tracks"][t], t0, t1, px)
        span = self._span(pname, t, t0, t1)
        *_, lo, hi = span
        n = hi - lo
        if n <= max(px * RAW_PER_PX, 64) and n <= RAW_MAX:
            return _raw(p.cols, span, t0)
        return _lod(p.cols, span, t0, t1, px)
