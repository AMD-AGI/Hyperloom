# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One rank's tables by kernel, by op invocation and by kernel category."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ruppell.birdeye.activities import AS_PERCENT, COMM, Ctx, NS_PER_US, UNION_ALL
from ruppell.birdeye.intervals import ALL_SET, union_sql, unions
from ruppell.birdeye.readers import KIND_KERNEL
from ruppell.birdeye.tables import Sheet, sheet


def kernel_summary(ctx: Ctx, ri: int, total_ns: int) -> Sheet:
    s = ctx.s
    g = s.q(f"""SELECT pcat, code, name_id, stream, sum(d)::BIGINT AS t, count(*), min(d), max(d)
                FROM a WHERE rank = {ri} AND kind = {KIND_KERNEL}
                GROUP BY pcat, code, name_id, stream ORDER BY t DESC, pcat, code, name_id, stream""")
    if not g:
        return sheet("kernel_summary", [])
    tot_k = sum(x[4] for x in g) / NS_PER_US
    rows = []
    for pcat, code, nm, stream, t, c, mn, mx in g:
        s_ = t / NS_PER_US
        rows.append(
            [
                ctx.categories[int(pcat)],
                ctx.pnames[int(code)],
                s.names[int(nm)],
                int(stream),
                s_,
                int(c),
                s_ / c,
                mn / NS_PER_US,
                mx / NS_PER_US,
                (s_ / tot_k * AS_PERCENT) if tot_k else None,
                (s_ / (total_ns / NS_PER_US) * AS_PERCENT) if total_ns else None,
            ]
        )
    return sheet("kernel_summary", rows)


def instances(ctx: Ctx, ri: int, ops: Optional[Sequence[int]] = None) -> int:
    """Op invocations of rank ``ri`` as the table ``_inst`` (collectives excluded, as TraceLens's
    kernel launchers exclude NCCL kernels): per invocation its direct kernel time (busy: the
    union of its kernels, ns) and its longest kernel's parent op code, category, op and
    signature (the first in row order among equals). Returns how many.

    ``ops`` (op ids): only the invocations that have a kernel under one of these ops, each with every one
    of its kernels, so its row is the one the whole table has. For a reader that wants a few ops' calls
    (the rules' small GEMMs, a rank at a time) without the table of every call."""
    s = ctx.s
    only = ""
    if ops is not None:
        ids = ", ".join(str(int(o)) for o in ops) or "-2"  # no such op: no invocation
        only = f" AND inst IN (SELECT DISTINCT inst FROM a WHERE rank = {ri} AND cls <> {COMM} AND op_id IN ({ids}))"
    # most invocations are one kernel (every graph-replayed kernel without the CPU op tree): their
    # kernel is their longest; a window picks it in the rest
    s.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _inst AS
        WITH x AS MATERIALIZED (SELECT inst, seq, s, e, d, code, pcat, op_id, sig_id FROM a
                                WHERE rank = {ri} AND cls <> {COMM}{only}),
             n AS (SELECT inst, count(*) AS k FROM x GROUP BY inst),
             u AS ({union_sql("x", "inst")}),
             r AS (SELECT inst, code, pcat, op_id, sig_id FROM (
                       SELECT x.*, row_number() OVER (PARTITION BY x.inst ORDER BY x.d DESC, x.seq) AS rn
                       FROM x JOIN n USING (inst) WHERE n.k > 1) WHERE rn = 1
                   UNION ALL
                   SELECT x.inst, x.code, x.pcat, x.op_id, x.sig_id FROM x JOIN n USING (inst) WHERE n.k = 1)
        SELECT r.*, u.u AS busy FROM r JOIN u USING (inst)""")
    return int(s.q("SELECT count(*) FROM _inst")[0][0])


def ops_summary(ctx: Ctx, n_inst: int) -> Tuple[Sheet, Sheet]:
    s = ctx.s
    if not n_inst:
        return sheet("ops_summary", []), sheet("ops_summary_by_category", [])
    by: Dict[str, list] = {}  # by name (an op could be named like a placeholder)
    for code, busy, n, cats in s.q(
        "SELECT code, sum(busy)::BIGINT, count(*), list(DISTINCT pcat) FROM _inst GROUP BY code ORDER BY code"
    ):
        x = by.setdefault(ctx.pnames[int(code)], [0.0, 0, set()])
        x[0] += busy / NS_PER_US
        x[1] += int(n)
        x[2] |= {ctx.categories[int(k)] for k in cats}
    total = sum(x[0] for x in by.values())
    rows = []
    for name, (ts, n, cs_) in sorted(by.items(), key=lambda kv: -kv[1][0]):
        rows.append([name, ts, ts / NS_PER_US, n, sorted(cs_), ts / total * AS_PERCENT if total else None, None])
    acc = 0.0
    for r in rows:
        acc += r[5] or 0.0
        r[6] = acc
    cs = np.zeros(len(ctx.categories), np.float64)
    cc = np.zeros(len(ctx.categories), np.int64)
    for pc, busy, n in s.q("SELECT pcat, sum(busy)::BIGINT, count(*) FROM _inst GROUP BY pcat"):
        cs[int(pc)] = busy / 1e6
        cc[int(pc)] = n
    rows2 = []
    tot2 = float(cs.sum())
    for g in np.argsort(-cs, kind="stable").tolist():
        if cc[g]:
            rows2.append(
                [ctx.categories[g], int(cc[g]), float(cs[g]), float(cs[g]) / tot2 * AS_PERCENT if tot2 else None, None]
            )
    acc = 0.0
    for r in rows2:
        acc += r[3] or 0.0
        r[4] = acc
    return sheet("ops_summary", rows), sheet("ops_summary_by_category", rows2)


def category_summary(ctx: Ctx, ri: int, total_ns: int) -> Sheet:
    """birdeye's own: GPU time by kernel category (the name map), every activity, collectives
    and copies included. The table that compares across vendors."""
    s = ctx.s
    agg = s.q(f"SELECT cat, count(*), sum(d)::BIGINT FROM a WHERE rank = {ri} GROUP BY cat")
    if not agg:
        return sheet("category_summary", [])
    s.con.execute(f"CREATE OR REPLACE TEMP VIEW _cs AS SELECT cat, 0 AS cls, s, e FROM a WHERE rank = {ri}")
    busy = {c: by[UNION_ALL] for c, by in unions(s, "_cs", "cat", ALL_SET, base=ctx.base).items()}
    sm = np.zeros(len(ctx.categories), np.float64)
    cn = np.zeros(len(ctx.categories), np.int64)
    for c, n, t in agg:
        sm[int(c)] = t / NS_PER_US
        cn[int(c)] = n
    tot = float(sm.sum())
    rows = [
        [
            ctx.categories[j],
            int(cn[j]),
            float(sm[j]),
            busy.get(j, 0) / NS_PER_US,
            float(sm[j]) / tot * AS_PERCENT if tot else None,
            float(sm[j]) / (total_ns / NS_PER_US) * AS_PERCENT if total_ns else None,
        ]
        for j in np.argsort(-sm, kind="stable").tolist()
        if cn[j]
    ]
    return sheet("category_summary", rows)


def short_kernels(ctx: Ctx, ri: int, total_ns: int, short_us: float, bins: int = 100) -> Tuple[Sheet, Sheet]:
    s = ctx.s
    hist = sheet("short_kernel_histogram", [])
    short = f"rank = {ri} AND kind = {KIND_KERNEL} AND d::DOUBLE / 1000::DOUBLE < ?::DOUBLE"
    dist = s.qn(f"SELECT d, count(*) AS n FROM a WHERE {short} GROUP BY d ORDER BY d", [float(short_us)])
    if not len(dist["d"]):
        return hist, sheet("short_kernels_summary", [])
    # the distinct durations, weighted by how often each ran: np.histogram's bins and counts
    counts, edges = np.histogram(
        np.asarray(dist["d"]).astype(np.float64) / NS_PER_US, bins=bins, weights=np.asarray(dist["n"]).astype(np.int64)
    )
    hist.rows = [[float(a), float(b), int(c)] for a, b, c in zip(edges[:-1], edges[1:], counts)]
    rows = []
    for code, nm, t, c in s.q(
        f"SELECT code, name_id, sum(d)::BIGINT AS t, count(*) FROM a WHERE {short} "
        f"GROUP BY code, name_id ORDER BY t DESC, code, name_id",
        [float(short_us)],
    ):
        s_ = t / NS_PER_US
        rows.append(
            [
                ctx.pnames[int(code)],
                s.names[int(nm)],
                s_,
                int(c),
                s_ / c,
                s_ / (total_ns / NS_PER_US) * AS_PERCENT if total_ns else None,
            ]
        )
    return hist, sheet("short_kernels_summary", rows)
