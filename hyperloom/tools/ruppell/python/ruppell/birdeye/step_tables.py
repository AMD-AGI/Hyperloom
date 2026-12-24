# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The tables of steps: their periods on the GPU and on the host, how much of the run the tables hold, and
one rank's time by step kind."""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np

from ruppell.birdeye.activities import AS_PERCENT, Ctx, NS_PER_MS, NS_PER_US, Source, UNION_ALL, _rank_name
from ruppell.birdeye.readers import KIND_KERNEL, LAUNCH_EAGER, LAUNCH_GRAPH, step_keys
from ruppell.birdeye.tables import Sheet, sheet
from ruppell.birdeye.timeline import phase_of, step_unions
from ruppell.classify import module, pass_of

NO_MODULE = "(no module)"  # module_by_step_kind's row for kernels under no scope


def steps_sheet(
    ctx: Ctx, sgroup: np.ndarray, glabels: List[str], recorded: Optional[np.ndarray] = None
) -> Optional[Sheet]:
    """ruppell's own: per rank and step kind, the steps' GPU periods (begin
    marker to end marker), busy time inside the period, kernels and kernel time per step,
    graph and eager launches. Its steps are the traced ones; ``steps recorded`` is how many the run
    recorded of the kind (``recorded``: recorded_by_group's counts), more on a sampled run. The last two
    columns are the medians of the busy time and of the kernel time: a few long steps move a mean."""
    s = ctx.s
    st = s.steps
    ns = len(st["step"])
    if not ns:
        return None
    busy_of = step_unions(ctx)[:, UNION_ALL]
    kcount, ktime = np.zeros(ns, np.float64), np.zeros(ns, np.float64)
    graph, eager = np.zeros(ns, np.float64), np.zeros(ns, np.float64)
    for si, kc, kt, gr, ea in s.q(f"""
            SELECT si, count(*) FILTER (WHERE kind = {KIND_KERNEL}),
                   coalesce(sum(d) FILTER (WHERE kind = {KIND_KERNEL}), 0)::BIGINT,
                   count(*) FILTER (WHERE kind = {KIND_KERNEL} AND launch = {LAUNCH_GRAPH}),
                   count(*) FILTER (WHERE kind = {KIND_KERNEL} AND launch = {LAUNCH_EAGER})
            FROM ka GROUP BY si"""):
        kcount[int(si)], ktime[int(si)], graph[int(si)], eager[int(si)] = kc, kt, gr, ea
    period = (st["end"] - st["start"]).astype(np.float64)
    rows = []
    for ri in range(len(s.ranks)):
        for gi, label in enumerate(glabels):
            sel = np.nonzero((st["rank"] == ri) & (sgroup == gi))[0]
            if not len(sel):
                continue
            p = period[sel] / NS_PER_US
            rows.append(
                [
                    _rank_name(s, ri),
                    label,
                    len(sel),
                    int((kcount[sel] > 0).sum()),
                    float(p.mean()),
                    float(np.median(p)),
                    float(np.percentile(p, 90)),
                    float(busy_of[sel].mean() / NS_PER_US),
                    float(busy_of[sel].sum() / period[sel].sum()) if period[sel].sum() else None,
                    float(kcount[sel].mean()),
                    float(ktime[sel].mean() / NS_PER_US),
                    float(graph[sel].mean()),
                    float(eager[sel].mean()),
                    max(int(recorded[ri, gi]) if recorded is not None else 0, len(sel)),
                    float(np.median(busy_of[sel]) / NS_PER_US),
                    float(np.median(ktime[sel]) / NS_PER_US),
                ]
            )
    return sheet("steps", rows)


def _recorded_steps(s: Source) -> Tuple[Optional[str], Optional[str]]:
    """Every engine step the run recorded, traced or not, as a FROM and WHERE on the run database's
    `all_steps` (schema 5): (sql, None), or (None, why there is none). The steps with both host times; a
    counter step is left out (it stops the device to read it, and is not what a step takes); a step range or a
    time window cuts them as it cuts the tables."""
    if (
        not s.info.get("database")
        or not s.q(
            "SELECT count(*) FROM information_schema.tables WHERE table_catalog = 'd' AND table_name = 'all_steps'"
        )[0][0]
    ):
        return None, "the source has no record of its untraced steps (a ruppell run's database has: all_steps)"
    cut = s.info.get("steps_cut")
    win = f" AND step BETWEEN {int(cut[0])} AND {int(cut[1])}" if cut else ""
    return (
        "FROM d.all_steps WHERE phase = 'engine' AND host_begin_ns IS NOT NULL AND host_end_ns > host_begin_ns "
        f"AND json_extract(fields, '$.counters') IS NULL{win}"
    ), None


def traced_cost(rows: List[list], min_steps: int = 3, kernels: Optional[Dict[str, float]] = None) -> Dict[str, dict]:
    """What tracing costs a step, from step_periods' rows of one rank: per step kind, a traced step's host
    period over an untraced one's at the same number of requests (the medians' ratio), then the median of
    those ratios over the batch sizes that have ``min_steps`` or more of each. {kind: {"ratio", "batches",
    "steps_traced", "steps_untraced", "extra_us_per_step"}}; a kind with no such batch size is left out.

    ``extra_us_per_step`` is the same in time: the traced median less the untraced one, then the median over
    those batch sizes. With ``kernels`` (the kernels a traced step of each kind runs, on average), a kind also
    has ``kernels_per_step`` and, where a traced step takes longer, ``extra_us_per_kernel``: that time spread
    over the step's kernels. It is the run's own figure for what a traced kernel costs the host, whatever
    part of it is the profiler's callback, the tool's record or a flush."""
    by: Dict[tuple, Dict[str, tuple]] = {}
    for _rank, kind, req, traced, n, _mean, med, _p90 in rows:
        by.setdefault((kind, req), {})[traced] = (int(n), float(med))
    out: Dict[str, dict] = {}
    ratios: Dict[str, List[float]] = {}
    extra: Dict[str, List[float]] = {}
    for (kind, _req), both in by.items():
        t, u = both.get("yes"), both.get("no")
        if t and u and t[0] >= min_steps and u[0] >= min_steps and u[1] > 0:
            ratios.setdefault(kind, []).append(t[1] / u[1])
            extra.setdefault(kind, []).append(t[1] - u[1])
            o = out.setdefault(kind, {"steps_traced": 0, "steps_untraced": 0})
            o["steps_traced"] += t[0]
            o["steps_untraced"] += u[0]
    for kind, rs in ratios.items():
        more = float(np.median(extra[kind]))
        out[kind].update(ratio=float(np.median(rs)), batches=len(rs), extra_us_per_step=more)
        n = (kernels or {}).get(kind)
        if n:
            out[kind]["kernels_per_step"] = float(n)
            if more > 0:
                out[kind]["extra_us_per_kernel"] = more / float(n)
    return out


def step_periods(ctx: Ctx) -> Tuple[Optional[Sheet], Optional[str]]:
    """ruppell's own: every engine step the run recorded, traced or not, by rank, step kind and the requests
    the step ran: how many, and their period on the host (the step's begin to its end, as the adapter marks
    them), mean, median and p90. The traced steps are beside the untraced ones, so what tracing costs a step
    is read inside one run (traced_cost), with no second run.

    From the run database's `all_steps` (schema 5): a source without it has no step but the traced ones.
    Counter steps are left out: they stop the device to read it, and are not what a step takes."""
    s = ctx.s
    src, why = _recorded_steps(s)
    if src is None:
        return None, why
    g = s.q(f"""
        SELECT rank, kind, coalesce(TRY_CAST(json_extract(fields, '$.running_requests') AS INTEGER), -1) AS req,
               traced, count(*), avg(host_end_ns - host_begin_ns), median(host_end_ns - host_begin_ns),
               quantile_cont(host_end_ns - host_begin_ns, 0.9)
        {src}
        GROUP BY ALL ORDER BY rank, kind, req, traced DESC""")
    if not g:
        return None, "the source recorded no engine step with its host times"
    rows = [
        [
            _rank_name(s, int(r)),
            kind,
            int(req) if req >= 0 else None,
            "yes" if tr else "no",
            int(n),
            float(mean) / NS_PER_US,
            float(med) / NS_PER_US,
            float(p90) / NS_PER_US,
        ]
        for r, kind, req, tr, n, mean, med, p90 in g
    ]
    note = (
        "the host period is a step's begin to its end on the host, as the adapter marks them; requests: the "
        "step's running requests, empty where the adapter records none; counter steps are left out"
    )
    return sheet("step_periods", rows, note), None


def step_coverage(ctx: Ctx) -> Tuple[Optional[Sheet], Optional[str]]:
    """ruppell's own: how much of the run the tables hold. Per rank and step kind, over every engine step the
    run recorded (_recorded_steps): its steps and their share of the rank's, the host's time in them and its
    share, the steps that were traced and those with a kernel in the tables, the traced steps' part of the
    kind's host time, and the load a step ran (running requests, rows, context per request), over every step
    beside over the traced ones.

    A kind that is much of the host's time and has few traced steps, or none, is a hole in every other table:
    they rank what was traced. The load columns say whether the traced steps are the run's average step."""
    s = ctx.s
    src, why = _recorded_steps(s)
    if src is None:
        return None, why
    g = s.q(f"""
        WITH e AS (SELECT rank, kind, step, traced, (host_end_ns - host_begin_ns)::DOUBLE AS p,
                          TRY_CAST(json_extract(fields, '$.running_requests') AS DOUBLE) AS req,
                          TRY_CAST(json_extract(fields, '$.rows') AS DOUBLE) AS n_rows,
                          list_avg(TRY_CAST(json_extract(fields, '$.context_lengths') AS DOUBLE[])) AS context
                   {src}),
             k AS (SELECT DISTINCT rank, step FROM a WHERE kind = {KIND_KERNEL} AND step >= 0)
        SELECT e.rank, e.kind, count(*), sum(p), count(*) FILTER (WHERE traced), count(k.step),
               coalesce(sum(p) FILTER (WHERE traced), 0), avg(req), avg(req) FILTER (WHERE traced), avg(n_rows),
               avg(n_rows) FILTER (WHERE traced), avg(context), avg(context) FILTER (WHERE traced)
        FROM e LEFT JOIN k ON k.rank = e.rank AND k.step = e.step
        GROUP BY e.rank, e.kind ORDER BY e.rank, sum(p) DESC, e.kind""")
    if not g:
        return None, "the source recorded no engine step with its host times"
    tot_n: Dict[int, int] = {}
    tot_p: Dict[int, float] = {}
    for r, _kind, n, p, *_ in g:
        tot_n[r] = tot_n.get(r, 0) + int(n)
        tot_p[r] = tot_p.get(r, 0.0) + float(p)

    def num(x):
        return None if x is None else float(x)

    rows = [
        [
            _rank_name(s, int(r)),
            kind,
            int(n),
            n / tot_n[r] * AS_PERCENT,
            float(p) / NS_PER_MS,
            float(p) / tot_p[r] * AS_PERCENT if tot_p[r] else None,
            int(nt),
            int(nk),
            float(pt) / NS_PER_MS,
            float(pt) / float(p) * AS_PERCENT if p else None,
            num(req),
            num(req_t),
            num(n_rows),
            num(n_rows_t),
            num(context),
            num(context_t),
        ]
        for r, kind, n, p, nt, nk, pt, req, req_t, n_rows, n_rows_t, context, context_t in g
    ]
    note = (
        "over every engine step the run recorded, counter steps left out; host time: the steps' begin to end on "
        "the host, summed; requests, rows and context (tokens behind a request, averaged over the step's "
        "requests) are a step's, as the adapter records them, empty where it records none; (traced): over the "
        "kind's traced steps only"
    )
    return sheet("step_coverage", rows, note), None


def recorded_by_group(
    s: Source, sgroup: np.ndarray, glabels: List[str], phases: Optional[Dict[str, object]] = None
) -> Tuple[np.ndarray, Dict[int, Dict[str, int]]]:
    """Every recorded step (Source.all_steps), counted by rank and step group (step_groups' labels): what a
    kind's sampled time is weighted to. Returns (counts[rank, group], {rank: {label: steps}} for the groups
    that have recorded steps and none in the tables: a kind the run never traced).

    A step that is in the tables (Source.steps) is in its group there. Any other is in the group of its
    kind: a step the run did not trace, and a traced one the tables leave out (a counter step and the step
    after it). With ``phases`` its phase is the one its host begin time falls in."""
    st, ev = s.steps, s.all_steps
    rec = np.zeros((len(s.ranks), len(glabels)), np.int64)
    never: Dict[int, Dict[str, int]] = {}
    if not ev or not len(ev["step"]):
        return rec, never

    tk, ak = step_keys(st, ev)
    order = np.argsort(tk, kind="stable")
    tks = tk[order]
    pos = np.clip(np.searchsorted(tks, ak), 0, max(len(tks) - 1, 0))
    hit = (tks[pos] == ak) if len(tks) else np.zeros(len(ak), bool)
    group = np.full(len(ak), -1, np.int64)
    group[hit] = sgroup[order][pos[hit]]
    rest = np.nonzero(~hit)[0]
    if len(rest):
        names = [s.step_kinds[k] if k >= 0 else "step" for k in ev["kind"][rest].tolist()]
        if phases is not None:
            begin = ev["host_begin"][rest]
            ph = phase_of(s, begin, ev["rank"][rest], phases)
            names = [f"{(p if b >= 0 else None) or '(no phase)'} / {n}" for p, b, n in zip(ph, begin.tolist(), names)]
        index = {label: i for i, label in enumerate(glabels)}
        for i, r, name in zip(rest.tolist(), ev["rank"][rest].tolist(), names):
            g = index.get(name)
            if g is None:
                by = never.setdefault(int(r), {})
                by[name] = by.get(name, 0) + 1
            else:
                group[i] = g
    ok = group >= 0
    np.add.at(rec, (ev["rank"][ok].astype(np.int64), group[ok]), 1)
    return rec, never


@dataclasses.dataclass(frozen=True)
class StepGroups:
    """The steps' groups, as the tables by step kind take them: each step's group (``of``: step_groups', an
    index into ``labels``), and every recorded step counted by rank and group, with the kinds a rank recorded
    and never traced (``recorded``, ``never``: recorded_by_group's)."""

    of: np.ndarray
    labels: List[str]
    recorded: Optional[np.ndarray] = None
    never: Optional[Dict[int, Dict[str, int]]] = None


def _scope_modules(s: Source) -> List[Tuple[str, str]]:
    """Each scope's module and pass, as the table ``_sm`` (scope_id, mod: an index into the pairs returned, -1
    for a scope under no module). A kernel with no scope is under no module."""
    mods: List[Tuple[str, str]] = []
    place: Dict[Tuple[str, str], int] = {}
    sm = np.full(len(s.scopes), -1, np.int32)
    for i, sc in enumerate(s.scopes):
        m = module(sc)
        if m is not None:
            key = (m, pass_of(sc))
            if key not in place:
                place[key] = len(mods)
                mods.append(key)
            sm[i] = place[key]
    s.register("_sm", {"scope_id": np.arange(len(s.scopes), dtype=np.int32), "mod": sm})
    return mods


def by_step_kind(ctx: Ctx, ri: int, groups: StepGroups) -> Optional[Tuple[Sheet, Sheet, Sheet, Sheet]]:
    """ruppell's own: one rank's time in steps, by step kind and kernel category, by step kind and kernel, by
    step kind and module (classify.module: the scope's path with the layers' numbers folded; the backward
    pass apart), and by step kind and op (the parent op of kernel_summary), each weighted to every step of
    the kind. The table by kernel says, last, the op most of the kernel's time in the kind runs under. The four group the same activities, so a kind's weighted time is the same in each. A run recorded with RUPPELL_DETAIL=K/N holds activities for its
    traced steps only, so a plain sum is a sum over the sample, and a kind sampled at another rate
    (RUPPELL_DETAIL_KINDS) is over- or under-counted beside the others. Per kind: its activities' time over
    its traced steps (the sample: the steps of ``Source.steps``, whether or not a kernel ran in them) is the
    time per step, and that times the steps the run recorded of the kind (``recorded``: recorded_by_group's
    counts) is the weighted time. On a run traced in full every recorded step is traced and the weight is 1.
    A kind the run recorded and never traced (``never``: label to steps) has no time to weigh: the note
    names it. Activities outside every step (startup, between steps) are not in these tables.

    ``groups``: the steps' groups (StepGroups). ``recorded`` above is its ``recorded``, and ``never`` its
    ``never`` for this rank."""
    s = ctx.s
    st = s.steps
    if not len(st["step"]):
        return None
    sgroup, glabels, recorded = groups.of, groups.labels, groups.recorded
    never = (groups.never or {}).get(ri)
    s.register("_sg", {"si": np.arange(len(sgroup), dtype=np.int64), "g": sgroup.astype(np.int64)})
    joins = "FROM a JOIN _st st ON st.rank = a.rank AND st.step = a.step JOIN _sg sg ON sg.si = st.si"
    where = f"WHERE a.rank = {ri} AND a.step >= 0"
    src = f"{joins} {where}"
    with_k = {
        int(g): int(n)
        for g, n in s.q(f"SELECT sg.g, count(DISTINCT st.si) {src} AND a.kind = {KIND_KERNEL} GROUP BY sg.g")
    }
    traced = {gi: int(((st["rank"] == ri) & (sgroup == gi)).sum()) for gi in range(len(glabels))}
    # a table without the recorded steps (made by hand, an older database) knows of its traced steps only
    steps = {gi: max(int(recorded[ri, gi]) if recorded is not None else 0, traced[gi]) for gi in range(len(glabels))}

    s.register(
        "_tg",
        {
            "g": np.arange(len(glabels), dtype=np.int64),
            "t": np.array([traced[gi] for gi in range(len(glabels))], np.int64),
        },
    )

    def agg(keys: List[str], join: str = "") -> list:
        """(group, key..., count, ns, median ns): the activities by step kind and ``keys``. Summed per step
        first, so a row's time in a step is one number; the median is of those over the kind's traced
        steps, a step the row did not run in counted as 0 (the m steps it ran in are the sorted list l, after
        t - m zeros)."""
        k = ", ".join(f"{e} AS k{i}" for i, e in enumerate(keys))
        ks = ", ".join(f"k{i}" for i in range(len(keys)))
        return s.q(f"""
            WITH per AS (SELECT sg.g AS g, st.si AS si, {k}, count(*) AS n, sum(a.d)::BIGINT AS ns
                         {joins} {join} {where} GROUP BY ALL),
                 x AS (SELECT g, {ks}, sum(n)::BIGINT AS n, sum(ns)::BIGINT AS ns, count(*) AS m,
                              list(ns ORDER BY ns) AS l
                       FROM per GROUP BY ALL)
            SELECT x.g, {ks}, x.n, x.ns,
                   (CASE WHEN (tg.t - 1) // 2 < tg.t - x.m THEN 0 ELSE x.l[(tg.t - 1) // 2 - (tg.t - x.m) + 1] END
                    + CASE WHEN tg.t // 2 < tg.t - x.m THEN 0 ELSE x.l[tg.t // 2 - (tg.t - x.m) + 1] END) / 2.0
            FROM x JOIN _tg tg ON tg.g = x.g""")

    def rows_of(agg, lead, tail=None):
        # agg: (group, key..., count, ns, median ns); ``tail(group, key)``: a row's cells after the shared ones
        out, tot_kind, tot = [], {}, 0.0
        for g, *key, n, ns, med in agg:
            g = int(g)
            if not traced.get(g):
                continue
            out.append((g, key, int(n), float(ns), float(ns) * steps[g] / traced[g], float(med)))
        # a fixed order, whatever order the database returned the groups in: rows of equal weight keep their
        # place between runs, and the totals are summed in that order, so their last digits do too
        out.sort(key=lambda r: (-r[4], glabels[r[0]], [int(x) for x in r[1]]))
        for g, _, _, _, w, _ in out:
            tot_kind[g] = tot_kind.get(g, 0.0) + w
            tot += w
        return [
            [glabels[g]]
            + lead(key)
            + [
                steps[g],
                traced[g],
                with_k.get(g, 0),
                n / traced[g],
                ns / traced[g] / NS_PER_US,
                w / NS_PER_MS,
                w / tot_kind[g] * AS_PERCENT if tot_kind[g] else None,
                w / tot * AS_PERCENT if tot else None,
                med / NS_PER_US,
            ]
            + (tail(g, key) if tail else [])
            for g, key, n, ns, w, med in out
        ]

    cat = rows_of(agg(["a.cat"]), lambda key: [ctx.categories[int(key[0])]])
    # the op most of a kernel's time in the kind runs under, as op_by_step_kind names ops (the smallest code
    # where two hold the same time, so the choice is the same between runs)
    most = {
        (int(g), int(n_), int(c_)): ctx.pnames[int(code)]
        for g, n_, c_, code in s.q(f"""
        SELECT g, name_id, cat, code FROM (
            SELECT sg.g AS g, a.name_id AS name_id, a.cat AS cat, a.code AS code,
                   row_number() OVER (PARTITION BY sg.g, a.name_id, a.cat ORDER BY sum(a.d) DESC, a.code) AS r
            {joins} {where} GROUP BY sg.g, a.name_id, a.cat, a.code) WHERE r = 1""")
    }
    ker = rows_of(
        agg(["a.name_id", "a.cat"]),
        lambda key: [ctx.categories[int(key[1])], s.names[int(key[0])]],
        tail=lambda g, key: [most.get((g, int(key[0]), int(key[1])), "")],
    )
    mods = _scope_modules(s)
    mod = rows_of(
        agg(["coalesce(sm.mod, -1)"], "LEFT JOIN _sm sm ON sm.scope_id = a.scope_id"),
        lambda key: list(mods[int(key[0])]) if int(key[0]) >= 0 else [NO_MODULE, "forward"],
    )
    op = rows_of(agg(["a.code"]), lambda key: [ctx.pnames[int(key[0])]])
    note = (
        "time weighted to every step of the kind: its time per traced step, times the steps the run recorded "
        "of the kind; the median is of the row's time in a step, over the kind's traced steps, a step it did not "
        "run in counted as 0"
    )
    if never:
        note += "; recorded and never traced, so not in this table: " + ", ".join(
            f"{k} ({n:,} step{'' if n == 1 else 's'})" for k, n in sorted(never.items())
        )
    return (
        sheet("category_by_step_kind", cat, note),
        sheet("kernel_by_step_kind", ker, note),
        sheet("module_by_step_kind", mod, note),
        sheet("op_by_step_kind", op, note),
    )
