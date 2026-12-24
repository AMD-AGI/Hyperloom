# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The timeline's hot path: runtime/src/view_tiles.cpp through ctypes, and its
numpy twin (the reference in tests, and the fallback without a compiler).

`bucketize(Slices(starts, ends, cats, max_dur), t0, t1, nb)` returns, per bucket of
[t0, t1): busy ns, slice count, the category with the most time, and the
index of the longest slice (-1 for none).
"""

from __future__ import annotations

import ctypes
import os
from typing import NamedTuple, Optional, Tuple

import numpy as np

NCAT = 16
_lib: Optional[ctypes.CDLL] = None
_tried = False


def _load() -> Optional[ctypes.CDLL]:
    global _lib, _tried
    if _tried:
        return _lib
    _tried = True
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [
        os.environ.get("RUPPELL_VIEW_LIB", ""),
        os.path.join(os.environ.get("RUPPELL_BUILD", ""), "libruppell_view.so"),
        os.path.join(here, "..", "..", "..", "runtime", "build", "libruppell_view.so"),
    ]
    for c in cands:
        if c and os.path.exists(c):
            lib = ctypes.CDLL(os.path.abspath(c))
            p = np.ctypeslib.ndpointer
            lib.rv_bucketize.restype = ctypes.c_int64
            lib.rv_bucketize.argtypes = [
                p(np.uint64, flags="C"),
                p(np.uint64, flags="C"),
                p(np.uint8, flags="C"),
                ctypes.c_int64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int32,
                p(np.float64, flags="C"),
                p(np.uint32, flags="C"),
                p(np.uint8, flags="C"),
                p(np.int64, flags="C"),
            ]
            _lib = lib
            break
    return _lib


def native() -> bool:
    return _load() is not None


Buckets = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class Slices(NamedTuple):
    """A track's slices, in the order of their starts: the starts and the ends (ns), the categories, and
    ``max_dur``, how far before a range's start a slice that reaches into it can begin."""

    starts: np.ndarray
    ends: np.ndarray
    cats: np.ndarray
    max_dur: int


def bucketize(slices: Slices, t0: int, t1: int, nb: int, force_numpy: bool = False) -> Buckets:
    starts, ends, cats, max_dur = slices
    busy = np.zeros(nb, np.float64)
    count = np.zeros(nb, np.uint32)
    top = np.zeros(nb, np.uint8)
    longest = np.full(nb, -1, np.int64)
    lib = None if force_numpy else _load()
    if lib is not None and len(starts):
        lib.rv_bucketize(
            np.ascontiguousarray(starts, np.uint64),
            np.ascontiguousarray(ends, np.uint64),
            np.ascontiguousarray(cats, np.uint8),
            len(starts),
            int(max_dur),
            int(t0),
            int(t1),
            int(nb),
            busy,
            count,
            top,
            longest,
        )
        return busy, count, top, longest
    return _bucketize_np(slices, t0, t1, nb)


def _bucketize_np(slices: Slices, t0, t1, nb) -> Buckets:
    starts, ends, cats, max_dur = slices
    busy = np.zeros(nb, np.float64)
    count = np.zeros(nb, np.uint32)
    longest = np.full(nb, -1, np.int64)
    longest_dur = np.zeros(nb, np.uint64)
    catns = np.zeros((nb, NCAT), np.float64)
    width = (t1 - t0) / nb
    lo = np.searchsorted(starts, max(t0 - max_dur, 0) if t0 > max_dur else 0, side="left")
    hi = np.searchsorted(starts, t1, side="left")
    for i in range(lo, hi):
        s, e = int(starts[i]), int(ends[i])
        if e <= t0:
            continue
        cs, ce = float(max(s, t0) - t0), float(min(e, t1) - t0)  # relative, as the C++
        b0 = min(max(int(cs / width), 0), nb - 1)
        b1 = min(max(int((ce - 1) / width), 0), nb - 1)
        for b in range(b0, b1 + 1):
            bs, be = b * width, b * width + width
            ov = min(ce, be) - max(cs, bs)
            if ov > 0:
                busy[b] += ov
                catns[b, int(cats[i]) % NCAT] += ov
            count[b] += 1
            if e - s > longest_dur[b]:
                longest_dur[b] = e - s
                longest[b] = i
    return busy, count, catns.argmax(1).astype(np.uint8), longest
