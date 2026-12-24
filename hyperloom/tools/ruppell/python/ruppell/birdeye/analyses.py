# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The tables, in SQL over a source's activities (DuckDB).

Sheet names and column names are TraceLens's (`generate_perf_report_pytorch`,
e34b294) where the meaning is the same; docs/birdeye.md says how each is
computed and where it differs. Every time is GPU time from the source's
records; nothing is modelled.

Every row-level computation runs in SQL, exactly, in integer ns: groupings,
interval unions, op invocations, the alignment of collectives across ranks,
steps. Python turns the small aggregates into rows. So a whole run's tables
come straight from its database (``birdeye RUN``), and an in-memory table
(``analyze(Kernels)``) goes through the same SQL.

Interval arithmetic: a class of activity (computation, communication, memcpy,
everything) is the union of its intervals. Exposed communication is
communication minus computation, |comp ∪ comm| - |comp|; exposed memcpy is
memcpy minus computation and communication, |all| - |comp ∪ comm|; busy is
|all|; total is the last end minus the first start; idle is total minus busy.
So computation + exposed comm + exposed memcpy + idle = total, exactly.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from ruppell.birdeye.activities import (
    ACT_COLS,
    COMM,
    COMP,
    Ctx,
    KCOL,
    LEGACY_MEMCPY,
    MEMCPY,
    Parts,
    Source,
    TRACELENS_COMM,
    UNION_ALL,
    UNION_CC,
    _rank_name,
)
from ruppell.birdeye.collectives import align_collectives, coll_analysis, coll_by_op
from ruppell.birdeye.gemm import DTYPE_BYTES, GEMM_OPS, _operand_types, gemm, gemm_shape
from ruppell.birdeye.intervals import (
    ALL_SET,
    BUCKET_NS,
    CLASS_SETS,
    NEG,
    TIMELINE_TYPES,
    timeline_from_unions,
    timeline_ns,
    timeline_rows,
    union_ns,
    union_sql,
    unions,
)
from ruppell.birdeye.kernel_tables import category_summary, instances, kernel_summary, ops_summary, short_kernels
from ruppell.birdeye.readers import KIND_KERNEL, Kernels
from ruppell.birdeye.step_tables import (
    NO_MODULE,
    StepGroups,
    by_step_kind,
    recorded_by_group,
    step_coverage,
    step_periods,
    steps_sheet,
    traced_cost,
)
from ruppell.birdeye.tables import ORDER as SHEET_ORDER, RANK_SHEETS, Sheet, ordered, sheet
from ruppell.birdeye.timeline import (
    _register_steps,
    engine_steps,
    gpu_timeline,
    gpu_timeline_by_step_kind,
    phase_of,
    rank_timelines,
    step_groups,
    step_unions,
    steps_timeline,
    unrecorded,
    unrecorded_idle,
)
from ruppell.refusal import Refusal

ALL_RANKS = "all"  # --rank's word for every rank
NO_STEPS = "the source has no steps"  # why a table by step is skipped

__all__ = [
    "ACT_COLS",
    "ALL_SET",
    "BUCKET_NS",
    "CLASS_SETS",
    "COMM",
    "COMP",
    "Ctx",
    "DTYPE_BYTES",
    "GEMM_OPS",
    "KCOL",
    "LEGACY_MEMCPY",
    "MEMCPY",
    "NEG",
    "NO_MODULE",
    "Parts",
    "RANK_SHEETS",
    "SHEET_ORDER",
    "Source",
    "StepGroups",
    "TIMELINE_TYPES",
    "TRACELENS_COMM",
    "UNION_ALL",
    "UNION_CC",
    "_operand_types",
    "_register_steps",
    "align_collectives",
    "analyze",
    "analyze_source",
    "by_rank",
    "by_step_kind",
    "category_summary",
    "coll_analysis",
    "coll_by_op",
    "dumps",
    "engine_steps",
    "gemm",
    "gemm_shape",
    "gpu_timeline",
    "gpu_timeline_by_step_kind",
    "instances",
    "kernel_summary",
    "ops_summary",
    "parse_ranks",
    "phase_of",
    "pick_rank",
    "pick_ranks",
    "rank_sheets",
    "rank_timelines",
    "recorded_by_group",
    "short_kernels",
    "step_coverage",
    "step_groups",
    "step_periods",
    "step_unions",
    "steps_sheet",
    "steps_timeline",
    "timeline_from_unions",
    "timeline_ns",
    "timeline_rows",
    "traced_cost",
    "union_ns",
    "union_sql",
    "unions",
    "unrecorded",
    "unrecorded_idle",
]


def pick_rank(s: Source, rank: Optional[int]) -> int:
    present = sorted(int(r) for (r,) in s.q("SELECT DISTINCT rank FROM activities"))
    if not present:
        raise Refusal("no kernels")
    if rank is None:
        known = [i for i in present if s.ranks[i].get("rank") is not None]
        return min(known, key=lambda i: s.ranks[i]["rank"]) if known else present[0]
    for i in present:
        if s.ranks[i].get("rank") == rank:
            return i
    if 0 <= rank < len(s.ranks) and rank in present:
        return rank
    raise Refusal(f"no rank {rank}: ranks are {[s.ranks[i]['label'] for i in present]}")


def parse_ranks(spec) -> Optional[object]:
    """``--rank``: None (the lowest rank), a rank number, ``all``, or a list of numbers and ranges (``0,1``,
    ``0-4``, ``1-3,4-6``). Returns None, "all", or the rank numbers in the order given, each once."""
    if spec is None:
        return None
    if isinstance(spec, int):
        return [int(spec)]
    text = str(spec).strip().lower()
    if text == ALL_RANKS:
        return ALL_RANKS
    out: List[int] = []
    for part in text.split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
        if not m or (m.group(2) is not None and int(m.group(2)) < int(m.group(1))):
            raise Refusal(f"--rank {spec}: a rank, a list or ranges of ranks (0  0,1  0-4  1-3,4-6), or all")
        lo = int(m.group(1))
        out += [r for r in range(lo, int(m.group(2) or lo) + 1) if r not in out]
    return out


def _rank_number(s: Source, i: int) -> int:
    """A rank's number: the one its process declared, else its index in the source."""
    n = s.ranks[i].get("rank")
    return int(n) if n is not None else int(i)


def pick_ranks(s: Source, spec) -> List[int]:
    """The rank indices ``--rank`` names (parse_ranks), the first being the rank of the report's own tables."""
    want = parse_ranks(spec)
    if want is None:
        return [pick_rank(s, None)]
    if want == ALL_RANKS:
        present = sorted(int(r) for (r,) in s.q("SELECT DISTINCT rank FROM activities"))
        if not present:
            raise Refusal("no kernels")
        return sorted(present, key=lambda i: _rank_number(s, i))
    return [pick_rank(s, r) for r in want]


def analyze(
    t: Kernels,
    rank: Optional[int] = None,
    short_us: float = 10.0,
    comm: str = "ruppell",
    phases: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, object]:
    """Every table of an in-memory table (through the same SQL as a database's)."""
    return analyze_source(Source.of(t), rank=rank, short_us=short_us, comm=comm, phases=phases)


def by_rank(ctx: Ctx) -> Optional[Tuple[Sheet, Sheet]]:
    """ruppell's own: every rank's time side by side, by kernel category and by kernel, with how far apart the
    ranks are. One row per category (or kernel): the mean over the ranks, the lowest and the highest rank's time
    and which ranks those are, the spread ((highest - lowest) / mean), the lowest and highest count, and a column
    of time per rank. A rank without the kernel counts as 0. Every activity is counted (collectives and copies
    included), as in category_summary. None for a source of one rank."""
    s = ctx.s
    present = sorted((int(r) for (r,) in s.q("SELECT DISTINCT rank FROM a")), key=lambda i: _rank_number(s, i))
    if len(present) < 2:
        return None
    pos = {r: j for j, r in enumerate(present)}
    labels = [_rank_name(s, i) for i in present]

    def rows_of(agg, lead):
        acc: Dict[tuple, Tuple[np.ndarray, np.ndarray]] = {}
        for r, *key, n, ns in agg:
            t, c = acc.setdefault(
                tuple(int(x) for x in key), (np.zeros(len(present), np.float64), np.zeros(len(present), np.int64))
            )
            t[pos[int(r)]], c[pos[int(r)]] = float(ns) / 1e6, int(n)
        out = []
        for key, (t, c) in acc.items():
            mean, hi, lo = float(t.mean()), int(t.argmax()), int(t.argmin())
            head = lead(key)
            out.append(
                (
                    -mean,
                    head,
                    head
                    + [
                        int((c > 0).sum()),
                        mean,
                        float(t[lo]),
                        float(t[hi]),
                        float(t[hi] - t[lo]) / mean * 100 if mean else None,
                        labels[hi] if t[hi] > t[lo] else None,  # ranks that agree: no
                        labels[lo] if t[hi] > t[lo] else None,  # highest or lowest
                        int(c.min()),
                        int(c.max()),
                    ]
                    + [float(x) for x in t],
                )
            )
        out.sort(key=lambda x: (x[0], x[1]))
        return [r for _, _, r in out]

    per = [f"{label} (ms)" for label in labels]
    note = (
        "each rank's summed activity time; spread = (highest - lowest) / mean. Ranks record the same steps, so "
        "on a sampled run the sums compare, as sums over the sample"
    )
    cat = rows_of(
        s.q("SELECT rank, cat, count(*), sum(d)::BIGINT FROM a GROUP BY rank, cat"),
        lambda key: [ctx.categories[key[0]]],
    )
    ker = rows_of(
        s.q("SELECT rank, name_id, cat, count(*), sum(d)::BIGINT FROM a GROUP BY rank, name_id, cat"),
        lambda key: [ctx.categories[key[1]], s.names[key[0]]],
    )
    return sheet("category_by_rank", cat, note, more=per), sheet("kernel_by_rank", ker, note, more=per)


def rank_sheets(
    ctx: Ctx, ri: int, total_ns: int, groups: StepGroups, short_us: float
) -> Tuple[Dict[str, Sheet], Dict[str, str], dict]:
    """One rank's own sheets (RANK_SHEETS), the ones skipped and why, and its summary. ``groups``: the steps'
    groups, with recorded_by_group's counts of every recorded step by rank and group."""
    sheets, skipped = _rank_tables(ctx, ri, total_ns, groups, short_us)
    summary = _rank_counts(ctx, ri, total_ns, short_us)
    _add_recorded(summary, ctx.s, ri, groups.never)
    _add_step_timelines(summary, ctx, ri, groups)
    summary["unrecorded_idle_ns"] = int(unrecorded_idle(ctx).get(ri, 0))
    _add_without_op(summary, ctx.s, ri)
    return sheets, skipped, summary


def _rank_tables(ctx: Ctx, ri: int, total_ns: int, groups: StepGroups, short_us: float):
    """One rank's own sheets, and the ones skipped with why."""
    s = ctx.s
    sheets: Dict[str, Sheet] = {}
    skipped: Dict[str, str] = {}
    sheets["kernel_summary"] = kernel_summary(ctx, ri, total_ns)
    sheets["category_summary"] = category_summary(ctx, ri, total_ns)
    has_ops = bool(s.q(f"SELECT count(*) FROM a WHERE rank = {ri} AND op_id >= 0")[0][0])
    n_inst = instances(ctx, ri)
    if has_ops:
        sheets["ops_summary"], sheets["ops_summary_by_category"] = ops_summary(ctx, n_inst)
    else:
        skipped["ops_summary"] = skipped["ops_summary_by_category"] = (
            "no op attribution in this source (kernels only): see category_summary"
        )
    hist, short = short_kernels(ctx, ri, total_ns, short_us)
    sheets["short_kernel_histogram"], sheets["short_kernels_summary"] = hist, short
    g, why = gemm(ctx, n_inst)
    if g is not None:
        sheets["GEMM"] = g
    else:
        skipped["GEMM"] = why
    bk = by_step_kind(ctx, ri, groups)
    if bk is not None:
        (
            sheets["category_by_step_kind"],
            sheets["kernel_by_step_kind"],
            sheets["module_by_step_kind"],
            sheets["op_by_step_kind"],
        ) = bk
    else:
        for name in ("category_by_step_kind", "kernel_by_step_kind", "module_by_step_kind", "op_by_step_kind"):
            skipped[name] = NO_STEPS
    return sheets, skipped


def _rank_counts(ctx: Ctx, ri: int, total_ns: int, short_us: float) -> dict:
    """One rank's summary, its counts and times: the kernels and the activities, those with an op and with a
    scope, the unlinked, those outside every step, the short kernels."""
    s = ctx.s
    (kn, an, kt, at, wo, wot, ws, wst, ul, outs, sk, skt) = s.q(
        f"""
        SELECT count(*) FILTER (WHERE kind = {KIND_KERNEL}), count(*),
               coalesce(sum(d) FILTER (WHERE kind = {KIND_KERNEL}), 0)::BIGINT, coalesce(sum(d), 0)::BIGINT,
               count(*) FILTER (WHERE op_id >= 0), coalesce(sum(d) FILTER (WHERE op_id >= 0), 0)::BIGINT,
               count(*) FILTER (WHERE scope_id >= 0), coalesce(sum(d) FILTER (WHERE scope_id >= 0), 0)::BIGINT,
               count(*) FILTER (WHERE NOT linked), count(*) FILTER (WHERE step < 0),
               count(*) FILTER (WHERE kind = {KIND_KERNEL} AND d < ?::DOUBLE * 1000),
               coalesce(sum(d) FILTER (WHERE kind = {KIND_KERNEL} AND d < ?::DOUBLE * 1000), 0)::BIGINT
        FROM a WHERE rank = {ri}""",
        [float(short_us), float(short_us)],
    )[0]
    return {
        "rank_index": ri,
        "rank": s.ranks[ri]["label"],
        "ranks": [r["label"] for r in s.ranks],
        "comm": ctx.comm_mode,
        "short_us": short_us,
        "kernels": int(kn),
        "activities": int(an),
        "kernel_time_ns": int(kt),
        "activity_time_ns": int(at),
        "total_time_ns": int(total_ns),
        "with_op": int(wo),
        "with_op_time_ns": int(wot),
        "with_scope": int(ws),
        "with_scope_time_ns": int(wst),
        "unlinked": int(ul),
        "outside_steps": int(outs),
        "steps": int((s.steps["rank"] == ri).sum()),
        "short_kernels": int(sk),
        "short_kernel_time_ns": int(skt),
    }


def _add_recorded(summary: dict, s: Source, ri: int, never: Optional[Dict[int, Dict[str, int]]]) -> None:
    """To a rank's summary: every step the rank recorded, and those the tables have (the traced ones, less any
    left out of timing). Whether kernel records were switched off and on is the record's own fact, not a
    reading of these counts."""
    ev = s.all_steps
    if ev and len(ev["step"]):
        mine = ev["rank"] == ri
        summary["steps_recorded"] = int(mine.sum())
        summary["steps_traced"] = int((mine & ev["traced"]).sum())
        summary["engine_steps_recorded"] = int((mine & ev["engine"]).sum())
        summary["engine_steps_traced"] = int((mine & ev["engine"] & ev["traced"]).sum())
    summary["detail_sampled"] = bool(s.info.get("detail_sampled"))
    if (never or {}).get(ri):
        summary["step_kinds_never_traced"] = dict(sorted(never[ri].items()))


def _add_step_timelines(summary: dict, ctx: Ctx, ri: int, groups: StepGroups) -> None:
    """To a rank's summary: the timeline inside the rank's engine steps, and inside its startup steps (a ruppell
    run's named ones). It is what a report leads with, so that startup, and on a sampled run the time nothing
    was recorded, are not read as serving."""
    s = ctx.s
    sgroup, glabels = groups.of, groups.labels
    if len(s.steps["step"]):
        eng = engine_steps(s)
        mine = s.steps["rank"] == ri
        for name, mask in (("engine", eng), ("startup", ~eng)):
            tl = steps_timeline(ctx, ri, mask)
            if tl is not None:
                summary[f"{name}_steps_timeline"] = tl
        summary["engine_step_kinds"] = [
            label for gi, label in enumerate(glabels) if (mine & eng & (sgroup == gi)).any()
        ]
        # the startup steps by their phase, in the order they ran: a warmup step has a kind of its own
        # (decode, prefill), which is not what it is named for
        order = np.nonzero(mine & ~eng)[0]
        order = order[np.argsort(s.steps["start"][order], kind="stable")]
        names: List[str] = []
        for i in order.tolist():
            n = str(s.step_fields[i].get("phase") or s.step_kinds[s.steps["kind"][i]])
            if n not in names:
                names.append(n)
        if names:
            summary["startup_step_names"] = names


def _add_without_op(summary: dict, s: Source, ri: int) -> None:
    """To a rank's summary: the kernels that ran under no op, the fifteen with the most time."""
    un = s.q(
        f"SELECT name_id, count(*), sum(d)::BIGINT AS t FROM a WHERE rank = {ri} AND op_id < 0 "
        "GROUP BY name_id ORDER BY t DESC, name_id LIMIT 15"
    )
    if un:
        short_names = s.short()
        summary["without_op_by_kernel"] = [
            {"kernel": short_names[int(nm)], "count": int(c), "time_ns": int(t)} for nm, c, t in un
        ]


def analyze_source(
    s: Source,
    rank=None,
    short_us: float = 10.0,
    comm: str = "ruppell",
    phases: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, object]:
    """Every table. gpu_timeline, steps, the collective tables and the tables by rank cover every rank. The
    per-rank sheets (RANK_SHEETS: TraceLens reads one rank at a time, and the tables by step kind) are for the
    chosen rank: the lowest, or ``rank`` (parse_ranks: a number, a list, ranges, or ``all``). With several ranks
    the first is the report's, and "by_rank" holds each one's own sheets, for a folder each."""
    ctx = Ctx(s, comm=comm)
    ris = pick_ranks(s, rank)
    ri = ris[0]
    cross: Dict[str, Sheet] = {}
    skipped: Dict[str, str] = {}
    tls = rank_timelines(ctx)
    cross["gpu_timeline"] = gpu_timeline(ctx, tls)
    _register_steps(ctx)
    groups = _group_steps(ctx, phases, cross, skipped)
    per = {r: rank_sheets(ctx, r, tls[r]["total_time"], groups, short_us) for r in ris}
    _collective_sheets(ctx, cross, skipped)
    st, sp = _step_sheets(ctx, groups, cross, skipped)
    _by_rank_sheets(ctx, cross, skipped)
    mine, mine_skipped, summary = per[ri]
    if sp is not None:
        # what tracing costs a step on each rank written, measured inside the run
        for r in ris:
            # the kernels a traced step of each kind runs on the rank, from the steps table
            kernels = (
                {
                    x[st.col("step kind")]: x[st.col("kernels per step_mean")]
                    for x in st.rows
                    if x[st.col("rank")] == _rank_name(s, r)
                }
                if st is not None
                else {}
            )
            cost = traced_cost([x for x in sp.rows if x[0] == _rank_name(s, r)], kernels=kernels)
            if cost:
                per[r][2]["traced_step_cost"] = cost
    both = {**cross, **mine}
    sheets = ordered(both)
    skipped.update(mine_skipped)
    out: Dict[str, object] = {"sheets": sheets, "skipped": skipped, "summary": summary}
    if len(ris) > 1:
        summary["ranks_written"] = [s.ranks[r]["label"] for r in ris]
        out["by_rank"] = _ranks_written(s, ris, per)
    return out


def _group_steps(ctx: Ctx, phases: Optional[dict], cross: Dict[str, Sheet], skipped: Dict[str, str]) -> StepGroups:
    """The steps' groups (by kind, or by phase and kind), with the timeline inside the steps by group as its
    sheet in ``cross`` (or why there is none in ``skipped``) and every recorded step counted by group."""
    s = ctx.s
    pstep = phase_of(s, s.steps["start"], s.steps["rank"], phases) if phases else None
    sgroup, glabels = step_groups(s, pstep)
    tl_steps = gpu_timeline_by_step_kind(ctx, sgroup, glabels)
    if tl_steps is not None:
        cross["gpu_timeline_by_step_kind"] = tl_steps
    else:
        skipped["gpu_timeline_by_step_kind"] = NO_STEPS
    recorded, never = recorded_by_group(s, sgroup, glabels, phases)
    return StepGroups(sgroup, glabels, recorded, never)


def _collective_sheets(ctx: Ctx, cross: Dict[str, Sheet], skipped: Dict[str, str]) -> None:
    """The two collective tables into ``cross``, or why there is none into ``skipped``."""
    nr = align_collectives(ctx)
    cs = coll_analysis(ctx, nr)
    if cs is not None:
        cross["coll_analysis"] = cs
    else:
        skipped["coll_analysis"] = "no collective kernels"
    cb = coll_by_op(ctx, nr)
    if cb is not None:
        cross["coll_by_op"] = cb
    else:
        skipped["coll_by_op"] = "no collective kernel carries a call (an adapter's collective records)"


def _step_sheets(ctx: Ctx, groups: StepGroups, cross: Dict[str, Sheet], skipped: Dict[str, str]):
    """The steps' three tables into ``cross``, or why there is none into ``skipped``. Returns the steps table
    and the step periods' (None for one there is not): what tracing costs a step is read from the two."""
    st = steps_sheet(ctx, groups.of, groups.labels, groups.recorded)
    if st is not None:
        cross["steps"] = st
    else:
        skipped["steps"] = NO_STEPS
    sp, why = step_periods(ctx)
    if sp is not None:
        cross["step_periods"] = sp
    else:
        skipped["step_periods"] = why
    sc, why = step_coverage(ctx)
    if sc is not None:
        cross["step_coverage"] = sc
    else:
        skipped["step_coverage"] = why
    return st, sp


def _by_rank_sheets(ctx: Ctx, cross: Dict[str, Sheet], skipped: Dict[str, str]) -> None:
    """The two tables by rank into ``cross``, or why there is none into ``skipped``."""
    br = by_rank(ctx)
    if br is not None:
        cross["category_by_rank"], cross["kernel_by_rank"] = br
    else:
        skipped["category_by_rank"] = skipped["kernel_by_rank"] = "the source has one rank"


def _ranks_written(s: Source, ris: List[int], per: dict) -> List[dict]:
    """Each rank written, with its own sheets, for a folder each."""
    return [
        {
            "rank_index": r,
            "rank": s.ranks[r]["label"],
            "dir": f"rank_{_rank_number(s, r)}",
            "sheets": per[r][0],
            "skipped": per[r][1],
            "summary": per[r][2],
        }
        for r in ris
    ]


def dumps(res: Dict[str, object]) -> str:
    """A result as JSON (tests and the equality harness)."""
    return json.dumps(
        {
            "sheets": {k: {"columns": v.columns, "rows": v.rows, "note": v.note} for k, v in res["sheets"].items()},
            "skipped": res["skipped"],
            "summary": res["summary"],
        },
        default=str,
    )
