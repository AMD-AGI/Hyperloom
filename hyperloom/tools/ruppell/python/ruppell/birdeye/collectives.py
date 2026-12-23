# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The collective tables: each launch aligned across the ranks, by kernel and by call kind."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ruppell.birdeye.activities import AS_PERCENT, COMM, Ctx, NS_PER_US
from ruppell.birdeye.readers import LAUNCH_GRAPH
from ruppell.birdeye.tables import Sheet, sheet


def align_collectives(ctx: Ctx) -> int:
    """The collective kernels as ``_c`` (pos: the launch's place among its rank's step's
    collectives, by start), and each launch aligned across ranks as ``_al``: same step, same
    position, the same sequence of collective names on every rank. Per aligned row: transfer
    (the launch's shortest duration across ranks), wait (its duration less that) and skew (the
    latest start minus the earliest); the first rank's row stands for the launch. Returns the
    number of ranks."""
    s = ctx.s
    nr = len(s.ranks)
    if s.memo.get(("aligned",)) == ctx.comm_mode:  # _c and _al stand, built for this classifier
        return nr
    s.register("_sn", {"name_id": np.arange(len(s.names), dtype=np.int32), "short": np.array(s.short(), dtype=object)})
    s.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _c AS
        SELECT seq, rank, step, s, e, d, name_id, coll_id, launch,
               row_number() OVER (PARTITION BY rank, step ORDER BY s, seq) AS pos
        FROM a WHERE cls = {COMM}""")
    s.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _al AS
        WITH q AS (SELECT c.rank, c.step, string_agg(n.short, chr(1) ORDER BY c.pos) AS sq
                   FROM _c c JOIN _sn n ON n.name_id = c.name_id GROUP BY c.rank, c.step),
             ok AS (SELECT step FROM q GROUP BY step HAVING count(*) = {nr} AND count(DISTINCT sq) = 1)
        SELECT c.seq, c.rank, c.coll_id, min(c.d) OVER w AS transfer, c.d - min(c.d) OVER w AS wait,
               max(c.s) OVER w - min(c.s) OVER w AS skew
        FROM _c c JOIN ok USING (step) WHERE {nr} >= 2
        WINDOW w AS (PARTITION BY c.step, c.pos)""")
    s.memo[("aligned",)] = ctx.comm_mode
    return nr


def coll_analysis(ctx: Ctx, nr: int) -> Optional[Sheet]:
    """Per collective kernel: launches and time over every rank; with several ranks, each launch
    aligned across ranks (align_collectives) and split into transfer (its shortest duration
    across ranks) and waiting (the rest, per rank: untrusted when traced, limitation
    collective-wait); start skew across ranks when they share a clock."""
    s = ctx.s
    g = s.q("""
        SELECT n.short, count(DISTINCT c.rank), count(*), sum(c.d)::BIGINT AS t, min(c.d), max(c.d),
               count(al.seq) AS aligned_rows, count(al.seq) FILTER (WHERE al.rank = 0),
               coalesce(sum(al.transfer) FILTER (WHERE al.rank = 0), 0)::BIGINT, coalesce(sum(al.wait), 0)::BIGINT,
               coalesce(sum(al.skew) FILTER (WHERE al.rank = 0), 0)::BIGINT, max(al.skew) FILTER (WHERE al.rank = 0)
        FROM _c c JOIN _sn n ON n.name_id = c.name_id LEFT JOIN _al al ON al.seq = c.seq
        GROUP BY n.short ORDER BY t DESC, min(c.seq)""")
    if not g:
        return None
    same_clock = bool(s.info.get("same_clock")) and not any("several hosts" in n for n in s.info.get("notes", []))
    rows = []
    for nm, nranks, n, t, mn, mx, arows, aligned, tr, wt, sk, skmax in g:
        row = [nm, int(nranks), int(n), t / NS_PER_US, t / n / NS_PER_US, mn / NS_PER_US, mx / NS_PER_US]
        if arows:
            wait_mean = wt / nr / NS_PER_US
            row += [
                int(aligned),
                tr / NS_PER_US,
                wait_mean,
                wait_mean / (tr / NS_PER_US + wait_mean) * AS_PERCENT if (tr or wt) else None,
            ]
            row += [sk / aligned / NS_PER_US, skmax / NS_PER_US] if same_clock else [None, None]
        else:
            row += [0 if nr > 1 else None, None, None, None, None, None]
        rows.append(row)
    note = None
    if nr > 1 and not same_clock:
        note = "start skew not computed: the ranks do not share a time base"
    return sheet("coll_analysis", rows, note)


def _bus(op: Optional[str], nbytes: float, n: int) -> Tuple[float, float]:
    """nccl-tests' conventions: the size a collective is measured by, and its bus-bandwidth
    factor, given the bytes of the call's input on one rank and the group size. All-reduce: the
    buffer, 2(n-1)/n. All-gather: the gathered output (the input times n), (n-1)/n.
    Reduce-scatter and all-to-all: the input, (n-1)/n. Broadcast, send and recv: the buffer, 1."""
    if n < 2:
        return nbytes, 1.0
    if op == "all_reduce":
        return nbytes, 2 * (n - 1) / n
    if op == "all_gather":
        return nbytes * n, (n - 1) / n
    if op in ("reduce_scatter", "all_to_all", "all_to_all_dispatch", "all_to_all_combine"):
        return nbytes, (n - 1) / n
    return nbytes, 1.0


def coll_by_op(ctx: Ctx, nr: int) -> Optional[Sheet]:
    """Per collective call kind (an adapter's records: operation, backend, dtype,
    elements, bytes, group size), over every rank: its collective kernels, how many were replayed
    from graphs, and with several ranks the transfer estimate (align_collectives) and the
    algorithmic and bus bandwidth it gives (nccl-tests' conventions, _bus). None when no
    collective kernel carries a call."""
    s = ctx.s
    g = s.q(f"""
        SELECT c.coll_id, count(DISTINCT c.rank), count(*), count(*) FILTER (WHERE c.launch = {LAUNCH_GRAPH}),
               sum(c.d)::BIGINT AS t, count(al.seq) FILTER (WHERE al.rank = 0),
               coalesce(sum(al.transfer) FILTER (WHERE al.rank = 0), 0)::BIGINT, count(al.seq),
               coalesce(sum(al.wait), 0)::BIGINT
        FROM _c c LEFT JOIN _al al ON al.seq = c.seq WHERE c.coll_id >= 0
        GROUP BY c.coll_id ORDER BY t DESC, c.coll_id""")
    if not g:
        return None
    rows = []
    for cid, nranks, n, ngraph, t, nfr, tsum, nw, wsum in g:
        c = s.colls[int(cid)]
        world = c.get("world") if isinstance(c.get("world"), int) and c.get("world") > 0 else nr
        tmean = tsum / nfr if nfr else None
        nbytes = c.get("bytes")
        algbw = busbw = None
        if tmean and isinstance(nbytes, (int, float)) and nbytes > 0:
            size, factor = _bus(c.get("op"), float(nbytes), int(world))
            algbw = size / tmean  # bytes per ns = GB/s
            busbw = algbw * factor
        tsum_f = float(tsum) if nfr else 0.0
        wmean = float(wsum) / nr if nw else 0.0
        rows.append(
            [
                c.get("op"),
                c.get("backend"),
                c.get("dtype"),
                c.get("numel"),
                nbytes,
                world,
                int(nranks),
                int(n),
                int(ngraph),
                float(t) / NS_PER_US,
                float(t) / n / NS_PER_US,
                int(nfr),
                tmean / NS_PER_US if tmean is not None else None,
                algbw,
                busbw,
                wmean / (tsum_f + wmean) * 100 if nfr and (tsum_f or wmean) else None,
                c.get("algo"),
                c.get("proto"),
                c.get("channels"),
            ]
        )
    note = (
        "bandwidth from the transfer estimate: each aligned launch's shortest duration across ranks "
        "(nccl-tests' size and bus factor per operation)"
        if nr > 1
        else "one rank: no transfer estimate, so no bandwidth"
    )
    return sheet("coll_by_op", rows, note)
