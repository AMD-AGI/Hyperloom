# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Interval arithmetic in SQL: the union length of each class of activity, exact in integer ns, and the GPU
timeline the unions make."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from ruppell.birdeye.activities import COMM, COMP, MEMCPY, Parts, Source, UNION_ALL, UNION_CC, _need

TIMELINE_TYPES = [
    "computation_time",
    "exposed_comm_time",
    "exposed_memcpy_time",
    "busy_time",
    "idle_time",
    "total_time",
    "total_comm_time",
    "total_memcpy_time",
]


def union_sql(rel: str, keys: str) -> str:
    """The union length of the intervals [s, e) of relation ``rel`` per group of ``keys``: each
    interval's part past the running end of those before it (ordered by start, then end),
    summed. One window pass, exact in integer ns; for many small groups (op invocations)."""
    return (
        f"SELECT {keys}, sum(greatest(e - greatest(s, coalesce(pe, s)), 0))::BIGINT AS u FROM ("
        f"SELECT {keys}, s, e, max(e) OVER (PARTITION BY {keys} ORDER BY s, e "
        f"ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS pe FROM {rel}) GROUP BY {keys}"
    )


ALL_SET = ((UNION_ALL, "TRUE"),)
BUCKET_NS = 1_000_000  # the time buckets unions are folded in
NEG = -9223372036854775807
ZERO = "0::BIGINT"  # SQL's 64-bit zero: where a set's running end and its union length begin


def _fold_sql(sets) -> str:
    """One ordered pass over a list of intervals (s, e, class c) that keeps, per class set, the
    running end of its intervals so far and its union length: each interval adds its part past
    its set's running end."""
    acc = ", ".join(f"'m{j}': {{m}}, 't{j}': {{t}}" for j in range(len(sets)))
    elem = "{'s': v.s, 'e': v.e, 'c': v.c, " + acc.format(m=ZERO, t=ZERO) + "}"
    init = "{'s': 0::BIGINT, 'e': 0::BIGINT, 'c': 0::INTEGER, " + acc.format(m=f"{NEG}::BIGINT", t=ZERO) + "}"
    step = ", ".join(
        f"'m{j}': CASE WHEN {cond} THEN greatest(acc.m{j}, v.e) ELSE acc.m{j} END, "
        f"'t{j}': acc.t{j} + CASE WHEN {cond} THEN greatest(v.e - greatest(v.s, acc.m{j}), 0) ELSE 0 END"
        for j, (_, cond) in enumerate(sets)
    )
    return (
        f"list_reduce(list_transform(l, lambda v: {elem}), lambda acc, v: "
        f"{{'s': 0::BIGINT, 'e': 0::BIGINT, 'c': 0::INTEGER, {step}}}, {init})"
    )


def unions(s: "Source", rel: str, key: str, sets=None, base: int = 0) -> Dict[int, Dict[int, int]]:
    """Per group of ``key`` over ``rel`` (key, s, e, cls; times >= ``base``): the union length of
    each class set (``sets``, CLASS_SETS by default), exact in integer ns. Time is cut into
    BUCKET_NS buckets, an interval crossing a bucket's edge is split there, and each bucket's
    intervals are folded once in order of start (_fold_sql); a group's union is the sum over its
    buckets. Small ordered folds instead of window aggregates: about 4x faster on a whole run."""
    sets = sets or CLASS_SETS
    cond = [(c, cd.replace("cls", "v.c")) for c, cd in sets]
    B = BUCKET_NS
    tot = ", ".join(f"coalesce(sum(r.t{j}), 0)::BIGINT" for j in range(len(sets)))
    out: Dict[int, Dict[int, int]] = {}
    for row in s.q(f"""
            WITH p AS (SELECT {key} AS k, cls::INTEGER AS c, s, e, (s - {base}) // {B} AS b0,
                              (e - 1 - {base}) // {B} AS b1 FROM {rel} WHERE e > s),
                 q AS (SELECT k, c, s, e, b0 AS b FROM p WHERE b1 = b0
                       UNION ALL
                       SELECT k, c, greatest(s, {base} + b * {B}), least(e, {base} + (b + 1) * {B}), b
                       FROM (SELECT k, c, s, e, unnest(range(b0, b1 + 1)) AS b FROM p WHERE b1 > b0)),
                 g AS (SELECT k, list({{'s': s, 'e': e, 'c': c}} ORDER BY s, e) AS l FROM q GROUP BY k, b)
            SELECT k, {tot} FROM (SELECT k, {_fold_sql(cond)} AS r FROM g) GROUP BY k"""):
        out[int(row[0])] = {c: int(v) for (c, _), v in zip(sets, row[1:])}
    return out


def _mem(**cols):
    duckdb, pa = _need()
    con = duckdb.connect()
    con.register("x", pa.table(cols))
    return Source(con, {}, Parts())


def union_ns(s, e, g=None) -> Dict[int, int]:
    """The union length of [s, e) per group ``g`` (all one group without it), through unions."""
    s = np.asarray(s, np.int64)
    src = _mem(
        g=np.zeros(len(s), np.int64) if g is None else np.asarray(g, np.int64),
        s=s,
        e=np.asarray(e, np.int64),
        cls=np.zeros(len(s), np.int32),
    )
    base = int(s.min()) if len(s) else 0
    return {k: v[UNION_ALL] for k, v in sorted(unions(src, "x", "g", ALL_SET, base).items())}


def timeline_from_unions(u: Dict[int, int], total: int) -> Dict[str, int]:
    """TraceLens's GPU timeline (ns) from the union lengths of the class sets, keyed COMP, COMM,
    MEMCPY, UNION_CC (comp ∪ comm) and UNION_ALL (everything)."""
    comp, comm, mem = u.get(COMP, 0), u.get(COMM, 0), u.get(MEMCPY, 0)
    cc, busy = u.get(UNION_CC, 0), u.get(UNION_ALL, 0)
    return {
        "computation_time": comp,
        "exposed_comm_time": cc - comp,
        "exposed_memcpy_time": busy - cc,
        "busy_time": busy,
        "idle_time": total - busy,
        "total_time": total,
        "total_comm_time": comm,
        "total_memcpy_time": mem,
    }


def timeline_ns(s, e, cls) -> Dict[str, int]:
    """The GPU timeline of intervals with classes COMP, COMM, MEMCPY (for tests and one-offs)."""
    s, e, cls = np.asarray(s, np.int64), np.asarray(e, np.int64), np.asarray(cls, np.int32)
    if not len(s):
        return dict.fromkeys(TIMELINE_TYPES, 0)
    src = _mem(g=np.zeros(len(s), np.int64), s=s, e=e, cls=cls)
    u = unions(src, "x", "g", base=int(s.min())).get(0, {})
    return timeline_from_unions(u, int(e.max() - s.min()))


def timeline_rows(m: Dict[str, float], lead: list) -> List[list]:
    tot = m["total_time"]
    return [lead + [k, m[k] / 1e6, (m[k] / tot * 100.0) if tot else None] for k in TIMELINE_TYPES]


CLASS_SETS = (
    (COMP, f"cls = {COMP}"),
    (COMM, f"cls = {COMM}"),
    (MEMCPY, f"cls = {MEMCPY}"),
    (UNION_CC, f"cls IN ({COMP}, {COMM})"),
    (UNION_ALL, "TRUE"),
)
N_CLASS_SETS = len(CLASS_SETS)  # the three classes and the two unions: a step's unions are an array of them
