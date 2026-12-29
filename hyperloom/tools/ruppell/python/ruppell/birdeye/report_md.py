# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The opening of birdeye's report, in sentences: where the numbers come from, what the tables cover, what
stands out, and the files written. The tables themselves are ``report_tables``."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

from ruppell.birdeye.report_text import Doc, _f, _md_table, _pct, _recs, _trunc
from ruppell.birdeye.tables import Sheet

KILO = 1000
PERCENT = 100
NAME_WIDTH = 80
NS_PER_MS = 1000000.0


def _provenance(info: dict, analysis_commit: Optional[str]) -> List[list]:
    fmt = info.get("format")
    rows = [
        ["Source", f"`{info.get('source')}`"],
        ["Format", "JSON trace (`--format kineto`)" if fmt == "kineto" else f"`--format {fmt}`"],
        ["Profiler", info.get("profiler")],
    ]
    b = info.get("build")
    if b:
        rows.append(
            [
                "Recorded by",
                f"ruppell `{b.get('commit')}`, tool library sha256 `{b.get('tool_library_sha256')}`, "
                f"marker library sha256 `{b.get('marker_library_sha256')}` ({b.get('platform')}, "
                f"mode {b.get('mode')})",
            ]
        )
        if info.get("builds_differ"):
            rows.append(["", "**processes were recorded by different builds** (see birdeye.json)"])
    elif info.get("format") == "ruppell":
        rows.append(["Recorded by", "**unknown: no run.json** (the commit and library digest cannot be named)"])
    for f in info.get("files") or []:
        rows.append(["File", f"`{f['path']}`, {f['bytes']:,} bytes, sha256 `{f['sha256']}`..."])
    rows.append(["Analysed by", f"ruppell birdeye at `{analysis_commit or 'unknown commit'}`"])
    c = info.get("classes")
    if c:
        rows.append(
            [
                "Categories",
                f"ruppell's rules, after {c['rules']} of the host's own (`{c.get('file')}`, digest "
                f"`{c.get('digest')}`)",
            ]
        )
    if info.get("window"):
        rows.append(["Window in the source", f"{info['window']}"])
    return rows


# What the report says of a sampled run's coverage (step_coverage): a step kind that is HOLE_PCT percent or
# more of the host's time in engine steps and has fewer than HOLE_STEPS steps with kernels is a hole; traced
# steps whose mean load is more than LOAD_OFF from the kind's over every step are not its average step.
HOLE_PCT, HOLE_STEPS, LOAD_OFF = 5.0, 3, 0.10


def _coverage(cov: List[dict], rank: str) -> List[str]:
    """What the report says of how much of the run ``rank``'s traced steps are (``cov``: step_coverage's
    records): nothing for a run that traced every step; else what the traced steps cover kind by kind, a
    line in bold for each hole, and a line for a kind whose traced steps did not run the kind's average load.
    A kind whose steps ran no row (the engine idling between requests) has no kernel to trace: it is in
    the first line, and is no hole."""
    mine = [r for r in cov if r["rank"] == rank]
    if not any(r["steps traced"] < r["steps"] for r in mine):
        return []
    out = [
        f"What the traced steps cover on {rank}, by the host's time in engine steps: "
        + "; ".join(
            f"{r['step kind']} is {_pct(r['Percent of host time (%)'])} of the time, "
            f"{r['steps traced']:,} of its {r['steps']:,} step{'' if r['steps'] == 1 else 's'} traced"
            for r in mine
        )
        + " (`step_coverage.csv`)."
    ]
    for r in mine:
        out += _kind_coverage(r, rank)
    return out


def _kind_coverage(r: dict, rank: str) -> List[str]:
    """What the report says of one step kind's coverage on ``rank`` (``r``: its step_coverage record): a line in
    bold for a hole, a line for traced steps that did not run the kind's average load, or nothing. A kind whose
    steps ran no row has no kernel to trace, and is no hole."""
    if r["rows_mean"] == 0:
        return []
    if (r["Percent of host time (%)"] or 0) >= HOLE_PCT and r["steps with kernels"] < HOLE_STEPS:
        n = r["steps with kernels"]
        has = "none has" if not n else f"only {n} {'has' if n == 1 else 'have'}"
        return [
            f"**{r['step kind']} steps are {_pct(r['Percent of host time (%)'])} of {rank}'s time in engine "
            f"steps, and of its {r['steps']:,} step{'' if r['steps'] == 1 else 's'}, {has} kernels in the "
            f"tables**: "
            + ("the tables hold nothing of it." if not n else "what the tables say of it rests on that few.")
            + " Detail windows skip prefill, mixed and empty steps by default (`RUPPELL_DETAIL_SKIP`): they "
            "carry first tokens. `RUPPELL_DETAIL_KINDS` traces a kind at a rate of its own, at a cost to "
            "first-token latency."
        ]
    for what in ("rows", "requests"):
        every, traced = r[f"{what}_mean"], r[f"{what}_mean (traced)"]
        if every and traced is not None and r["steps with kernels"] >= HOLE_STEPS:
            if abs(traced / every - 1) > LOAD_OFF:
                return [
                    f"The traced {r['step kind']} steps are not the run's average {r['step kind']} step: "
                    f"{traced:.1f} {what} a step, against {every:.1f} over every one."
                ]
            return []
    return []


# A kind whose mean kernel time in a step is more than MEAN_OVER times its median: a few long steps carry it.
MEAN_OVER = 1.25


def _long_steps(steps: List[dict], rank: str, kinds: Optional[List[str]] = None) -> List[str]:
    """What the report says of the kinds, on ``rank``, whose mean kernel time in a step is well over its
    median (``steps``: the steps sheet's records): one line naming them, or none. ``kinds``: the engine
    steps' kinds, where the run has startup steps too: a model load or a warmup is not a kind of serving, and
    its few steps are not alike."""
    parts = [
        f"{r['step kind']} {_f(r['kernel time (µs) per step_mean'] / KILO, 1)} ms against a median of "
        f"{_f(r['kernel time (µs) per step_median'] / KILO, 1)} ms over {r['steps']:,} steps"
        for r in steps
        if r["rank"] == rank
        and r["kernel time (µs) per step_median"]
        and (kinds is None or r["step kind"] in kinds)
        and r["kernel time (µs) per step_mean"] > MEAN_OVER * r["kernel time (µs) per step_median"]
    ]
    if not parts:
        return []
    return [
        f"A few long steps carry the mean kernel time in a step on {rank}: "
        + "; ".join(parts)
        + ". The tables by step kind weigh by the mean; their `_median` column is what a step of the kind takes."
    ]


def _traced_cost(cost: Optional[dict], rank: str) -> List[str]:
    """What the report says tracing costs a step on ``rank`` (``cost``: the summary's traced_step_cost, read
    inside the run from its traced steps beside its untraced ones): one line, or none. Per step kind the
    ratio, then the same in time, and that time spread over the kernels a traced step runs."""
    if not cost:
        return []
    parts = [
        f"a traced {kind} step takes {c['ratio']:.2f} times an untraced one's time on the host "
        f"({c['steps_traced']:,} traced and {c['steps_untraced']:,} untraced steps at {c['batches']} "
        f"batch size{'' if c['batches'] == 1 else 's'})"
        + (f", {_f(c['extra_us_per_step'] / KILO, 2)} ms more a step" if c.get("extra_us_per_step") is not None else "")
        + (
            f", {_f(c['extra_us_per_kernel'], 2)} µs for each of the {c['kernels_per_step']:,.0f} kernels a traced "
            f"step runs"
            if c.get("extra_us_per_kernel") is not None
            else ""
        )
        for kind, c in sorted(cost.items())
    ]
    return [
        f"What tracing costs a step on {rank}, at the same number of requests: "
        + "; ".join(parts)
        + " (`step_periods.csv`)."
    ]


def _stands_out(res: dict, sheets: Dict[str, Sheet], short_us: float) -> List[str]:
    """The numbered lines under "What stands out": what a reader should see before any table."""
    s = res["summary"]
    rank = s["rank"]
    tl = {r["type"]: r for r in _recs(sheets["gpu_timeline"]) if r["rank"] == rank}
    out: List[str] = []
    if tl:
        out += _out_window(s, tl)
    out += _out_kernels(s, sheets, short_us, tl)
    out += _out_ops(s, sheets)
    out += _out_steps(s, sheets)
    out += _out_collectives(res, sheets)
    return out


def _out_window(s: dict, tl: Dict[str, dict]) -> List[str]:
    """The window's idle time, startup apart from the engine steps, and what collectives take of the window."""
    out: List[str] = []
    rank = s["rank"]
    eng, start = s.get("engine_steps_timeline"), s.get("startup_steps_timeline")
    off = s.get("unrecorded_idle_ns") or 0
    window = (
        f"GPU idle {_pct(tl['idle_time']['percent'])} of the window ({_f(tl['idle_time']['time ms'])} ms "
        f"of {_f(tl['total_time']['time ms'])} ms), {rank}"
    )
    if off and eng and eng["total_time"]:
        # a sampled run: its engine steps are what it sampled. The window is startup and the stretches
        # the records were on, so it comes second, with what it leaves out
        out.append(
            f"GPU idle {_pct(eng['idle_time'] / eng['total_time'] * PERCENT)} inside {rank}'s {eng['steps']:,} "
            f"traced engine steps ({_f(eng['idle_time'] / NS_PER_MS)} ms of {_f(eng['total_time'] / NS_PER_MS)} ms)."
        )
        out.append(
            f"{window}: startup and the stretches kernel records were on. The {_f(off / NS_PER_MS)} ms nothing "
            f"ran while the records were off is not in it."
        )
    else:
        out.append(window + ".")
    if start and start["total_time"]:
        kinds = s.get("startup_step_names") or []
        out.append(
            f"Startup, apart from the engine steps: {start['steps']:,} named steps on {rank} "
            f"({', '.join(kinds[:6])}{', ...' if len(kinds) > 6 else ''}) take "
            f"{_f(start['total_time'] / NS_PER_MS)} ms, the GPU busy {_pct(start['busy_time'] / start['total_time'] * PERCENT)} "
            f"of it."
        )
    if tl["total_comm_time"]["time ms"]:
        hidden = 1 - tl["exposed_comm_time"]["time ms"] / tl["total_comm_time"]["time ms"]
        out.append(
            f"Collectives take {_f(tl['total_comm_time']['time ms'])} ms; {_pct(hidden * PERCENT)} of it runs under "
            f"computation, so {_pct(tl['exposed_comm_time']['percent'], 2)} of the window is exposed communication."
        )
    else:
        out.append("No collective kernels on this rank (by kernel name).")
    return out


def _out_kernels(s: dict, sheets: Dict[str, Sheet], short_us: float, tl: Dict[str, dict]) -> List[str]:
    """The largest kernel category and kernel, the share of short kernels, and whether kernels overlap."""
    out: List[str] = []
    cat = sheets.get("category_summary")
    if cat and cat.rows:
        c = _recs(cat, 1)[0]
        out.append(
            f"Largest kernel category: {c['category']}, {_pct(c['Percent of kernels time (%)'])} of kernel time "
            f"({_f(c['Kernel duration (µs)_sum'] / KILO)} ms, {c['Count']:,} activities)."
        )
    ks = sheets.get("kernel_summary")
    if ks and ks.rows:
        by: Dict[str, list] = {}
        name_i, cat_i = ks.col("Kernel name"), ks.col("Parent op category")
        sum_i, count_i = ks.col("Kernel duration (µs)_sum"), ks.col("Kernel duration (µs)_count")
        for r in ks.rows:
            x = by.setdefault(r[name_i], [0.0, 0, r[cat_i]])
            x[0] += r[sum_i]
            x[1] += r[count_i]
        name, (t, n, c) = max(by.items(), key=lambda kv: kv[1][0])
        tot = sum(v[0] for v in by.values())
        from ruppell.engine import short_name

        out.append(
            f"Largest kernel: `{_trunc(short_name(name), NAME_WIDTH)}` ({c}), {_pct(t / tot * PERCENT)} of kernel time, "
            f"{n:,} launches."
        )
    if s["kernels"]:
        out.append(
            f"{_pct(s['short_kernels'] / s['kernels'] * PERCENT, 0)} of kernels run under {short_us:g} µs; "
            f"they take {_pct(s['short_kernel_time_ns'] / s['kernel_time_ns'] * PERCENT if s['kernel_time_ns'] else 0)} "
            f"of kernel time."
        )
    if tl and tl["busy_time"]["time ms"]:
        ratio = s["kernel_time_ns"] / NS_PER_MS / tl["busy_time"]["time ms"]
        if ratio > 1.05:
            out.append(
                f"Kernels overlap: kernel time is {ratio:.2f}x busy time (several streams at once), so "
                f"shares of kernel time are not shares of wall time."
            )
    return out


def _out_ops(s: dict, sheets: Dict[str, Sheet]) -> List[str]:
    """The top op, and how much GPU time has no op."""
    out: List[str] = []
    ops = sheets.get("ops_summary")
    if ops and ops.rows:
        r = _recs(ops, 1)[0]
        out.append(
            f"Top op: `{_trunc(r['name'], NAME_WIDTH)}`, {_pct(r['Percentage (%)'])} of direct kernel time "
            f"({r['Count']:,} invocations)."
        )
    if s["activity_time_ns"]:
        no_op = 1 - s["with_op_time_ns"] / s["activity_time_ns"]
        if no_op > 0.01 and s.get("without_op_by_kernel"):
            k = s["without_op_by_kernel"][0]
            out.append(
                f"{_pct(no_op * PERCENT)} of GPU time has no op; the largest such kernel is `{_trunc(k['kernel'], 60)}`."
            )
    return out


def _out_steps(s: dict, sheets: Dict[str, Sheet]) -> List[str]:
    """The least busy step kind, kinds a few long steps carry, what tracing costs a step, and what the traced steps cover."""
    out: List[str] = []
    rank = s["rank"]
    start = s.get("startup_steps_timeline")
    st = sheets.get("steps")
    if st and st.rows:
        # of the engine steps' kinds: a startup step (a model load, a graph capture) is not a kind of serving
        kinds = s.get("engine_step_kinds")
        mine = [
            r
            for r in _recs(st)
            if r["rank"] == rank
            and r["busy/period"] is not None
            and r["steps with kernels"]
            and (kinds is None or r["step kind"] in kinds)
        ]
        if mine:
            lo = min(mine, key=lambda r: r["busy/period"])
            out.append(
                f"Least busy {'engine ' if start else ''}step kind on {rank}: {lo['step kind']}, GPU busy "
                f"{_pct(lo['busy/period'] * PERCENT)} of its period (median period {_f(lo['period (µs)_median'], 1)} µs "
                f"over {lo['steps']:,} steps)."
            )
    if st and st.rows:
        out += _long_steps(_recs(st), rank, s.get("engine_step_kinds"))
    out += _traced_cost(s.get("traced_step_cost"), rank)
    cov = sheets.get("step_coverage")
    if cov and cov.rows:
        out += _coverage(_recs(cov), rank)
    return out


def _out_collectives(res: dict, sheets: Dict[str, Sheet]) -> List[str]:
    """Transfer against waiting in collectives, where the report has more than one rank."""
    out: List[str] = []
    co = sheets.get("coll_analysis")
    if co and co.rows and len(res["summary"]["ranks"]) > 1:
        tr = sum(r[co.col("Transfer (µs)_sum")] or 0 for r in co.rows)
        wt = sum(r[co.col("Wait (µs)_sum_mean_rank")] or 0 for r in co.rows)
        if tr or wt:
            out.append(
                f"Collectives across ranks: transfer {_f(tr / KILO)} ms, waiting {_f(wt / KILO)} ms per rank on "
                f"average ({_pct(wt / (tr + wt) * PERCENT)} waiting; collective-wait: untrusted when traced)."
            )
    return out


def _traced_sentence(s: dict) -> str:
    """How many of the rank's recorded steps the tables hold kernels for, when that is not all of them: a
    run recorded with detail sampling (the record says so), or one with steps left out for another reason."""
    rec, tr = s.get("steps_recorded"), s.get("steps_traced")
    if rec is None or tr is None or (rec == tr and not s.get("detail_sampled")):
        return ""
    if s.get("detail_sampled"):
        return (
            f" **The run was recorded with detail sampling**: kernels were recorded for {tr:,} of the {rec:,} "
            f"steps {s['rank']} ran ({s.get('engine_steps_traced', 0):,} of its "
            f"{s.get('engine_steps_recorded', 0):,} engine steps). Every table but the ones by step kind sums "
            f"those traced steps, not the run."
        )
    return (
        f" Kernels were recorded for {tr:,} of the {rec:,} steps {s['rank']} ran: a step whose two markers were "
        f"not both recorded has none."
    )


def _scope_sentence(cut: dict) -> str:
    """The report's header line for a report cut to a scope (``--scope``; birdeye.scope_cut)."""
    names = (
        "the activities under no scope"
        if cut["none"]
        else (f"the activities under {cut['scopes']:,} of the source's {cut['of']:,} scopes")
    )
    what = f"everything but {names}" if cut["negated"] else names
    return (
        f"**Cut to a scope** (`--scope {cut['pattern']}`): {what}. Every table but `step_periods` and "
        f"`step_coverage` holds those activities only, so idle time, busy shares and percentages are of that part, "
        f"not of the run. The steps are all there, and the rules are not run."
    )


def md_head(doc: Doc) -> List[str]:
    """The title, the run's check, where the numbers come from, and what the report covers."""
    from ruppell.birdeye.report import duckdb_row, duckdb_version

    info, res, opts, s = doc.info, doc.res, doc.opts, doc.summary
    analysis_commit = doc.analysis_commit
    src = os.path.basename(str(info.get("source", "")).rstrip("/\\")) or str(info.get("source"))
    L = [f"# birdeye: {src}", ""]
    if res.get("check"):
        # the run's check, of the whole run whatever this report is cut to: one line, which begins the same
        # way in every report
        from ruppell.validate.run_check import carried_line

        L += [carried_line(res["check"]), ""]
    L += _md_table(["", ""], _provenance(info, analysis_commit) + [duckdb_row(duckdb_version())])
    L += [
        "",
        f"Ranks: {', '.join(s['ranks'])}. Per-rank tables (kernels, ops, categories, short kernels, GEMM) are "
        f"for **{s['rank']}**; the timeline, steps, collectives and the tables by rank cover every rank."
        + (
            " Each asked rank's own tables: " + ", ".join(f"`{b['dir']}/` ({b['rank']})" for b in res["by_rank"]) + "."
            if res.get("by_rank")
            else ""
        ),
        f"Steps: {opts.get('steps') or 'every step in the source'}"
        + (
            f", the {info['time_window']['steps_in_window']} steps that start in the window {opts['window']} "
            f"({info['time_window']['from_first_step_s'][0]:g} to {info['time_window']['from_first_step_s'][1]:g} s after the "
            f"first engine step)"
            if info.get("time_window")
            else ""
        )
        + (f"; phases {opts['phases']}" if opts.get("phases") else "")
        + (f" ({info['steps_from']})" if info.get("steps_from") else "")
        + "."
        + _traced_sentence(s),
        "Collectives: "
        + (
            "TraceLens's names (nccl, rccl, cross_device_reduce)"
            if s["comm"] == "tracelens"
            else "ruppell's classifier (`ruppell.limits.COLLECTIVE`)"
        )
        + ".",
        "",
    ]
    if info.get("scope_cut"):
        L[-1:-1] = [_scope_sentence(info["scope_cut"])]
    return L


def md_coverage(doc: Doc) -> List[str]:
    """How much of the rank's GPU activity the tables account for, the source's notes, and the limitations that hold."""
    from ruppell.birdeye.report import limitations

    info, res, s = doc.info, doc.res, doc.summary
    L: List[str] = []
    L += ["## Coverage", ""]
    kt = s["kernel_time_ns"]
    allt = max(1, s["activity_time_ns"])
    L.append(
        f"- {s['kernels']:,} kernels on {s['rank']} ({s['activities']:,} GPU activities with copies and fills), "
        f"{kt / NS_PER_MS:.3f} ms of kernel time over a {s['total_time_ns'] / NS_PER_MS:.3f} ms window."
    )
    L.append(
        f"- With an op: {s['with_op']:,} activities, {_pct(s['with_op_time_ns'] / allt * PERCENT)} of GPU time"
        + (f"; with a ruppell scope: {_pct(s['with_scope_time_ns'] / allt * PERCENT)}" if s["with_scope"] else "")
        + "."
    )
    L.append(
        f"- Unlinked (no launching call in the source): {s['unlinked']:,}. Outside every step: {s['outside_steps']:,}"
        f" of {s['activities']:,}; steps on this rank: {s['steps']:,}."
    )
    for c in info.get("coverage") or []:
        bits = []
        for k in (
            "attributed_share",
            "dropped_records",
            "records_complete",
            "graph_replays_refused",
            "kernels_outside_any_step",
            "every_kernel_in_exactly_one_step",
            "unlinked_kernels",
            "kernels_with_an_op",
            "cpu_ops_gpu_time_share",
        ):
            if c.get(k) is not None:
                v = c[k]
                bits.append(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}")
        if bits:
            L.append(f"- As recorded, {c.get('process')}: " + ", ".join(bits) + ".")
    if s.get("without_op_by_kernel"):
        L += ["", "Activities without an op, by kernel (this rank):", ""]
        L += _md_table(
            ["kernel", "count", "ms"],
            [
                [f"`{_trunc(x['kernel'], NAME_WIDTH)}`", f"{x['count']:,}", _f(x["time_ns"] / NS_PER_MS)]
                for x in s["without_op_by_kernel"][:10]
            ],
            {1, 2},
        )
    for n in info.get("notes") or []:
        L.append(f"- Note: {n}")
    lim = limitations(info, res)
    if lim:
        L += ["", "Limitations that hold for these numbers (`ruppell.limits`):", ""]
        L += [f"- **{x['id']}** ({x['applies_to']}): {x['text']}" for x in lim]
    return L


def md_stands_out(doc: Doc) -> List[str]:
    """What stands out, numbered, and the rules that fired."""
    res, sheets, opts = doc.res, doc.sheets, doc.opts
    L: List[str] = []
    L += ["", "## What stands out", ""]
    L += [f"{i}. {x}" for i, x in enumerate(_stands_out(res, sheets, float(opts.get("short_us", 10))), 1)]
    if res.get("rules"):
        from ruppell.db.rules import markdown as rules_md

        fired = res["rules"]["fired"]
        L += [
            "",
            "## Rules",
            "",
            f"{len(fired)} of {len(res['rules']['rules'])} rules fired (`python -m ruppell rules`; "
            f"ruppell/db/rules.py says what each checks); `rules.json` has every finding.",
            "",
        ]
        L += rules_md(res["rules"])
    return L


def md_files(doc: Doc) -> List[str]:
    """The files the report was written with, and the tables that were not computed."""
    res, sheets = doc.res, doc.sheets
    L: List[str] = []
    skipped = dict(res["skipped"].items())
    L += ["", "## Files", ""]
    L += [f"- `{k}.csv`" for k in sheets] + ["- `birdeye.json`: provenance, coverage, skipped tables and why"]
    L += [f"- `{b['dir']}/`: {b['rank']}'s own tables ({', '.join(b['sheets'])})" for b in res.get("by_rank") or []]
    if skipped:
        L += [f"- not written: `{k}.csv` ({v})" for k, v in skipped.items()]
    return L
