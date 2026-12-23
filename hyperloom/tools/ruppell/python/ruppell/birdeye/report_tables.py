# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The tables of birdeye's report, a section a function, in the order the report has them."""

from __future__ import annotations

from typing import Dict, List, Optional

from ruppell.birdeye.report_text import Doc, Num, _f, _md_table, _pct, _recs, _trunc
from ruppell.birdeye.tables import Sheet

COUNT = "count"
KILO = 1000
MEAN_US = "mean µs"
STEP_KIND = "step kind"
CATEGORY = "category"
STEPS = "steps"
US_PER_STEP = "µs per step"
WEIGHTED_MS = "weighted ms"
PCT_OF_THE_KIND = "% of the kind"
PCT_OF_WEIGHTED_TIME = "% of weighted time"
KERNEL = "kernel"
NAME_WIDTH = 70
OP_WIDTH = 40


def md_timeline(doc: Doc) -> List[str]:
    """The GPU timeline, a column a rank."""
    sheets, s = doc.sheets, doc.summary
    L: List[str] = []
    tl = _recs(sheets["gpu_timeline"])
    ranks = []
    for r in tl:
        if r["rank"] not in ranks:
            ranks.append(r["rank"])
    L += [
        "",
        "## GPU timeline (`gpu_timeline.csv`)",
        "",
        "ms, and percent of the window (last end minus first start), per rank"
        + (
            ". This run was recorded with detail sampling, so the window leaves out the idle time while kernel "
            f"records were off ({_f((s.get('unrecorded_idle_ns') or 0) / 1e6)} ms on {s['rank']}): it is startup and "
            "the stretches the records were on"
            if s.get("unrecorded_idle_ns")
            else ""
        )
        + ":",
        "",
    ]
    val = {(r["rank"], r["type"]): r for r in tl}
    types = [r["type"] for r in tl if r["rank"] == ranks[0]] if ranks else []
    L += _md_table(
        ["type"] + ranks,
        [[ty] + [f"{_f(val[(rk, ty)]['time ms'])} ({_pct(val[(rk, ty)]['percent'])})" for rk in ranks] for ty in types],
        set(range(1, len(ranks) + 1)),
    )
    return L


def md_timeline_by_kind(doc: Doc) -> List[str]:
    """The timeline inside steps, by step kind, on the report's rank."""
    sheets, s = doc.sheets, doc.summary
    L: List[str] = []
    tk = sheets.get("gpu_timeline_by_step_kind")
    if tk and tk.rows:
        L += [
            "",
            "Inside steps, by step kind (each step's activities clipped to its GPU period; "
            "`gpu_timeline_by_step_kind.csv`), " + s["rank"] + ":",
            "",
        ]
        g: Dict[str, dict] = {}
        for r in _recs(tk):
            if r["rank"] == s["rank"]:
                g.setdefault(r["step kind"], {"steps": r["steps"]})[r["type"]] = (r["time ms"], r["percent"])
        L += _md_table(
            [
                STEP_KIND,
                Num(STEPS),
                Num("total ms"),
                Num("computation"),
                Num("exposed comm"),
                Num("exposed memcpy"),
                Num("idle"),
            ],
            [
                [
                    k,
                    f"{v['steps']:,}",
                    _f(v["total_time"][0]),
                    _pct(v["computation_time"][1]),
                    _pct(v["exposed_comm_time"][1], 2),
                    _pct(v["exposed_memcpy_time"][1], 2),
                    _pct(v["idle_time"][1]),
                ]
                for k, v in g.items()
            ],
        )
    return L


def md_categories(doc: Doc) -> List[str]:
    """Kernel categories on the report's rank."""
    sheets, s = doc.sheets, doc.summary
    L: List[str] = []
    cat = sheets.get("category_summary")
    if cat:
        L += [
            "",
            "## Kernel categories (`category_summary.csv`)",
            "",
            "By kernel name (`ruppell/classify.py`), every activity on " + s["rank"] + ":",
            "",
        ]
        L += _md_table(
            [CATEGORY, Num(COUNT), Num("kernel ms"), Num("busy ms"), Num("% of kernel time"), Num("% of window")],
            [
                [
                    r["category"],
                    f"{r['Count']:,}",
                    _f(r["Kernel duration (µs)_sum"] / KILO),
                    _f(r["busy (µs)"] / KILO),
                    _pct(r["Percent of kernels time (%)"]),
                    _pct(r["Percent of total time (%)"]),
                ]
                for r in _recs(cat)
            ],
        )
    return L


def md_kernels(doc: Doc) -> List[str]:
    """The top kernels."""
    sheets, top = doc.sheets, doc.top
    L: List[str] = []
    ks = sheets.get("kernel_summary")
    if ks:
        L += ["", f"## Top kernels (`kernel_summary.csv`, {len(ks.rows):,} rows)", ""]
        from ruppell.engine import short_name

        L += _md_table(
            [CATEGORY, "parent op", KERNEL, Num("stream"), Num("ms"), Num(COUNT), Num(MEAN_US), Num("% kernel time")],
            [
                [
                    r["Parent op category"],
                    f"`{_trunc(r['Parent cpu_op'], OP_WIDTH)}`",
                    f"`{_trunc(short_name(r['Kernel name']), NAME_WIDTH)}`",
                    r["Kernel stream"],
                    _f(r["Kernel duration (µs)_sum"] / KILO),
                    f"{r['Kernel duration (µs)_count']:,}",
                    _f(r["Kernel duration (µs)_mean"], 2),
                    _pct(r["Percent of kernels time (%)"]),
                ]
                for r in _recs(ks, top)
            ],
        )
    return L


def md_ops(doc: Doc) -> List[str]:
    """Ops and op categories by direct kernel time."""
    sheets, res, top = doc.sheets, doc.res, doc.top
    L: List[str] = []
    for name, title in (("ops_summary", "Ops"), ("ops_summary_by_category", "Op categories")):
        sh = sheets.get(name)
        L += ["", f"## {title} (`{name}.csv`)", ""]
        if sh is None:
            L.append(f"Not computed: {res['skipped'].get(name)}.")
            continue
        if name == "ops_summary":
            L += [
                (
                    "Direct kernel time: per op invocation, the union of its kernels' intervals (collectives excluded, "
                    "as TraceLens does); summed per op."
                ),
                "",
            ]
            L += _md_table(
                ["op", Num("ms"), Num("invocations"), "categories", Num("%"), Num("cumulative %")],
                [
                    [
                        f"`{_trunc(r['name'], NAME_WIDTH)}`",
                        _f(r["total_direct_kernel_time_ms"]),
                        f"{r['Count']:,}",
                        ", ".join(r["Categories"]),
                        _pct(r["Percentage (%)"]),
                        _pct(r["Cumulative Percentage (%)"]),
                    ]
                    for r in _recs(sh, top)
                ],
            )
        else:
            L += _md_table(
                ["op category", Num("invocations"), Num("ms"), Num("%"), Num("cumulative %")],
                [
                    [
                        r["op category"],
                        f"{r['Count']:,}",
                        _f(r["total_direct_kernel_time_ms"]),
                        _pct(r["Percentage (%)"]),
                        _pct(r["Cumulative Percentage (%)"]),
                    ]
                    for r in _recs(sh)
                ],
            )
    return L


def md_collectives(doc: Doc) -> List[str]:
    """Collectives over every rank: transfer and waiting."""
    sheets, res, top = doc.sheets, doc.res, doc.top
    L: List[str] = []
    co = sheets.get("coll_analysis")
    L += ["", "## Collectives (`coll_analysis.csv`)", ""]
    if co is None:
        L.append(f"Not computed: {res['skipped'].get('coll_analysis')}.")
    else:
        L += [
            "Every rank. Transfer: each aligned launch's shortest duration across ranks; waiting: the rest, mean "
            "per rank (untrusted when traced: collective-wait)." + (f" {co.note}." if co.note else ""),
            "",
        ]
        L += _md_table(
            [
                "collective",
                Num("ranks"),
                Num("launches"),
                Num("ms"),
                Num(MEAN_US),
                Num("aligned"),
                Num("transfer ms"),
                Num("wait ms / rank"),
                Num("wait %"),
                Num("skew µs mean"),
                Num("skew µs max"),
            ],
            [
                [
                    f"`{_trunc(r['Collective'], 60)}`",
                    r["Ranks"],
                    f"{r['Count']:,}",
                    _f(r["Duration (µs)_sum"] / KILO),
                    _f(r["Duration (µs)_mean"], 2),
                    r["Aligned launches"] if r["Aligned launches"] is not None else "",
                    _f(r["Transfer (µs)_sum"] / KILO if r["Transfer (µs)_sum"] is not None else None),
                    _f(r["Wait (µs)_sum_mean_rank"] / KILO if r["Wait (µs)_sum_mean_rank"] is not None else None),
                    _pct(r["Wait (%)"]),
                    _f(r["Start skew (µs)_mean"], 2),
                    _f(r["Start skew (µs)_max"], 2),
                ]
                for r in _recs(co, top)
            ],
        )
    return L


def md_coll_by_op(doc: Doc) -> List[str]:
    """The collective calls an adapter recorded, by call."""
    sheets, top = doc.sheets, doc.top
    L: List[str] = []
    cb = sheets.get("coll_by_op")
    if cb is not None:
        L += [
            "",
            "### By call (`coll_by_op.csv`)",
            "",
            "The collective calls an adapter recorded: operation, backend, size and group, over "
            "every rank; bandwidth with nccl-tests' conventions" + (f" ({cb.note})" if cb.note else "") + ".",
            "",
        ]
        L += _md_table(
            [
                "operation",
                "backend",
                "dtype",
                Num("bytes"),
                Num("group"),
                Num("launches"),
                Num("replayed"),
                Num("ms"),
                Num("transfer µs"),
                Num("algbw GB/s"),
                Num("busbw GB/s"),
                Num("wait %"),
                "NCCL",
            ],
            [
                [
                    r["Operation"],
                    r["Backend"],
                    r["Dtype"],
                    f"{r['Bytes']:,}" if isinstance(r["Bytes"], (int, float)) else r["Bytes"],
                    r["Group size"],
                    f"{r['Count']:,}",
                    f"{r['Graph-replayed']:,}",
                    _f(r["Duration (µs)_sum"] / KILO),
                    _f(r["Transfer (µs)_mean"], 2),
                    _f(r["Algorithmic bandwidth (GB/s)"], 1),
                    _f(r["Bus bandwidth (GB/s)"], 1),
                    _pct(r["Wait (%)"]),
                    f"{r['NCCL algorithm']}/{r['NCCL protocol']}, {r['NCCL channels']} ch"
                    if r["NCCL algorithm"]
                    else "",
                ]
                for r in _recs(cb, top)
            ],
        )
    return L


def md_short_kernels(doc: Doc) -> List[str]:
    """Short kernels: how many, their time, and the largest."""
    sheets, opts, s, top = doc.sheets, doc.opts, doc.summary, doc.top
    L: List[str] = []
    sk = sheets.get("short_kernels_summary")
    L += [
        "",
        f"## Short kernels (under {float(opts.get('short_us', 10)):g} µs; `short_kernels_summary.csv`, "
        "`short_kernel_histogram.csv`)",
        "",
    ]
    if sk is None or not sk.rows:
        L.append("None.")
    else:
        tot_n = sum(r[sk.col("Short Kernel count")] for r in sk.rows)
        tot_t = sum(r[sk.col("Short Kernel duration (µs) sum")] for r in sk.rows)
        L += [
            f"{tot_n:,} short kernels, {_f(tot_t / KILO)} ms, {_pct(tot_t / max(1e-9, s['kernel_time_ns'] / KILO) * 100)} "
            "of kernel time. Largest:",
            "",
        ]
        from ruppell.engine import short_name

        L += _md_table(
            ["parent op", KERNEL, Num(COUNT), Num("ms"), Num(MEAN_US), Num("% of window")],
            [
                [
                    f"`{_trunc(r['Parent cpu_op'], OP_WIDTH)}`",
                    f"`{_trunc(short_name(r['Kernel name']), NAME_WIDTH)}`",
                    f"{r['Short Kernel count']:,}",
                    _f(r["Short Kernel duration (µs) sum"] / KILO),
                    _f(r["Short Kernel duration (µs) mean"], 2),
                    _pct(r["Short Kernel duration (µs) percent of total time"], 2),
                ]
                for r in _recs(sk, min(top, 15))
            ],
        )
    return L


def md_steps(doc: Doc) -> List[str]:
    """Steps by rank and kind: period, busy time and kernels a step."""
    sheets, res = doc.sheets, doc.res
    L: List[str] = []
    st = sheets.get("steps")
    L += ["", "## Steps (`steps.csv`)", ""]
    if st is None:
        L.append(f"Not computed: {res['skipped'].get('steps')}.")
    else:
        L += [
            (
                "Period: begin marker to end marker on the GPU; busy: the union of the step's activities inside it. "
                "Steps: the traced ones, which the other columns are of; recorded: every step the run ran of the kind."
            ),
            "",
        ]
        L += _md_table(
            [
                "rank",
                STEP_KIND,
                Num(STEPS),
                Num("recorded"),
                Num("period µs mean"),
                Num("median"),
                Num("p90"),
                Num("busy µs mean"),
                Num("busy/period"),
                Num("kernels/step"),
                Num("kernel µs/step"),
                Num("graph"),
                Num("eager"),
            ],
            [
                [
                    r["rank"],
                    r["step kind"],
                    f"{r['steps']:,}",
                    f"{r['steps recorded']:,}",
                    _f(r["period (µs)_mean"], 1),
                    _f(r["period (µs)_median"], 1),
                    _f(r["period (µs)_p90"], 1),
                    _f(r["busy (µs)_mean"], 1),
                    _pct(r["busy/period"] * 100 if r["busy/period"] is not None else None),
                    _f(r["kernels per step_mean"], 1),
                    _f(r["kernel time (µs) per step_mean"], 1),
                    _f(r["graph kernels per step_mean"], 1),
                    _f(r["eager kernels per step_mean"], 1),
                ]
                for r in _recs(st)
            ],
        )
    return L


def md_by_step_kind(doc: Doc) -> List[str]:
    """Time in steps weighted to every step of each kind: by category, by kernel and by module."""
    sheets = doc.sheets
    ck, kk = sheets.get("category_by_step_kind"), sheets.get("kernel_by_step_kind")
    if not (ck and ck.rows):
        return []
    return _kind_intro(doc, ck) + _kind_categories(doc, ck) + _kind_kernels(doc, kk) + _kind_modules(doc)


def _kind_intro(doc: Doc, ck: Sheet) -> List[str]:
    """What the weight is, and the kinds recorded and never traced."""
    s = doc.summary
    L: List[str] = []
    weighted = any(r[ck.col("steps traced")] < r[ck.col("steps")] for r in ck.rows)
    if s.get("detail_sampled"):
        why = (
            "This run was recorded with detail sampling, and holds kernels for part of its steps, so **rank "
            "from these**, not from the plain sums above."
        )
    elif weighted:
        why = (
            "Some of this run's steps have no kernels in these tables (steps left out of timing, or steps "
            "whose markers were not both recorded), so a kind's weight is above 1 where it has such steps."
        )
    else:
        why = "Every step this run recorded is traced, so the weight is 1."
    L += [
        "",
        (
            "## By step kind, weighted (`category_by_step_kind.csv`, `kernel_by_step_kind.csv`, "
            "`module_by_step_kind.csv`, `op_by_step_kind.csv`)"
        ),
        "",
        f"Time in steps on {s['rank']}, weighted to every step of each kind: a kind's time per traced step, "
        f"times the steps the run recorded of it. {why}",
        "",
    ]
    never = s.get("step_kinds_never_traced")
    if never:
        L += [
            "Recorded and never traced, so without a row: "
            + ", ".join(f"{k} ({n:,} step{'' if n == 1 else 's'})" for k, n in never.items())
            + ".",
            "",
        ]
    return L


def _kind_categories(doc: Doc, ck: Sheet) -> List[str]:
    """The categories of each step kind."""
    top = doc.top
    L: List[str] = []
    L += _md_table(
        [
            STEP_KIND,
            CATEGORY,
            Num(STEPS),
            Num("traced"),
            Num(US_PER_STEP),
            Num(WEIGHTED_MS),
            Num(PCT_OF_THE_KIND),
            Num(PCT_OF_WEIGHTED_TIME),
        ],
        [
            [
                r["step kind"],
                r["category"],
                f"{r['steps']:,}",
                f"{r['steps traced']:,}",
                _f(r["Kernel duration (µs) per step"], 1),
                _f(r["weighted time (ms)"], 1),
                _pct(r["Percent of the step kind (%)"]),
                _pct(r["Percent of weighted time (%)"]),
            ]
            for r in _recs(ck, top)
        ],
    )
    return L


def _kind_kernels(doc: Doc, kk: Optional[Sheet]) -> List[str]:
    """The kernels of each step kind."""
    from ruppell.engine import short_name

    if not (kk and kk.rows):
        return []
    top = doc.top
    L: List[str] = []
    L += ["", f"The kernels ({len(kk.rows):,} rows):", ""]
    L += _md_table(
        [
            STEP_KIND,
            CATEGORY,
            KERNEL,
            Num("per step"),
            Num(US_PER_STEP),
            Num(WEIGHTED_MS),
            Num(PCT_OF_THE_KIND),
            Num(PCT_OF_WEIGHTED_TIME),
        ],
        [
            [
                r["step kind"],
                r["category"],
                f"`{_trunc(short_name(r['name']), NAME_WIDTH)}`",
                _f(r["Count per step"], 1),
                _f(r["Kernel duration (µs) per step"], 1),
                _f(r["weighted time (ms)"], 1),
                _pct(r["Percent of the step kind (%)"]),
                _pct(r["Percent of weighted time (%)"]),
            ]
            for r in _recs(kk, top)
        ],
    )
    return L


def _kind_modules(doc: Doc) -> List[str]:
    """The modules of each step kind, their layers' numbers folded."""
    sheets, top = doc.sheets, doc.top
    mk = sheets.get("module_by_step_kind")
    if not (mk and mk.rows):
        return []
    L: List[str] = []
    # the pass is shown only where a run has a backward one
    both = any(r[mk.col("pass")] != "forward" for r in mk.rows)
    L += [
        "",
        f"The modules, their layers' numbers folded ({len(mk.rows):,} rows; by op: `op_by_step_kind.csv`):",
        "",
    ]
    L += _md_table(
        [STEP_KIND, "module"]
        + (["pass"] if both else [])
        + [Num("per step"), Num(US_PER_STEP), Num(WEIGHTED_MS), Num(PCT_OF_THE_KIND), Num(PCT_OF_WEIGHTED_TIME)],
        [
            [r["step kind"], f"`{_trunc(r['module'], NAME_WIDTH)}`"]
            + ([r["pass"]] if both else [])
            + [
                _f(r["Count per step"], 1),
                _f(r["Kernel duration (µs) per step"], 1),
                _f(r["weighted time (ms)"], 1),
                _pct(r["Percent of the step kind (%)"]),
                _pct(r["Percent of weighted time (%)"]),
            ]
            for r in _recs(mk, top)
        ],
    )
    return L


#: The columns of a table that sets the ranks side by side: the mean, the two ends and their spread, and the
#: ranks the ends are.
RANK_SPREAD = (Num("mean ms"), Num("lowest ms"), Num("highest ms"), Num("spread"), "highest", "lowest")


def md_across_ranks(doc: Doc) -> List[str]:
    """Every rank's time side by side, by category and by kernel."""
    sheets, top = doc.sheets, doc.top
    L: List[str] = []
    cr, kr = sheets.get("category_by_rank"), sheets.get("kernel_by_rank")
    if cr and cr.rows:
        from ruppell.engine import short_name

        L += [
            "",
            "## Across ranks (`category_by_rank.csv`, `kernel_by_rank.csv`)",
            "",
            (
                "Every rank's time side by side: where one rank differs from the others. Spread is the highest rank's "
                "time less the lowest's, over the mean. The CSVs have a column of time per rank."
            ),
            "",
        ]
        L += _md_table(
            [CATEGORY, *RANK_SPREAD],
            [
                [
                    r["category"],
                    _f(r["mean (ms)"]),
                    _f(r["lowest (ms)"]),
                    _f(r["highest (ms)"]),
                    _pct(r["spread (%)"]),
                    r["highest rank"] or "",
                    r["lowest rank"] or "",
                ]
                for r in _recs(cr, top)
            ],
        )
        if kr and kr.rows:
            apart = sorted(_recs(kr), key=lambda r: -(r["highest (ms)"] - r["lowest (ms)"]))[: min(top, 15)]
            L += [
                "",
                f"The kernels the ranks are furthest apart on, by highest less lowest ({len(apart)} of "
                f"{len(kr.rows):,}):",
                "",
            ]
            L += _md_table(
                [CATEGORY, KERNEL, *RANK_SPREAD],
                [
                    [
                        r["category"],
                        f"`{_trunc(short_name(r['name']), NAME_WIDTH)}`",
                        _f(r["mean (ms)"]),
                        _f(r["lowest (ms)"]),
                        _f(r["highest (ms)"]),
                        _pct(r["spread (%)"]),
                        r["highest rank"] or "",
                        r["lowest rank"] or "",
                    ]
                    for r in apart
                ],
            )
    return L


def md_gemm(doc: Doc) -> List[str]:
    """GEMMs by shape: FLOPs, bytes and time."""
    sheets, res, top = doc.sheets, doc.res, doc.top
    L: List[str] = []
    gm = sheets.get("GEMM")
    L += ["", "## GEMM (`GEMM.csv`)", ""]
    if gm is None:
        L.append(f"Not computed: {res['skipped'].get('GEMM')}.")
    else:
        L += [
            (
                "FLOPs = 2·B·M·N·K; bytes = (M·K + K·N + M·N)·B at the operands' element sizes; times are each "
                "invocation's direct kernel time."
            ),
            "",
        ]
        L += _md_table(
            [
                "op",
                Num("B"),
                Num("M"),
                Num("N"),
                Num("K"),
                "dtypes",
                Num("GFLOP"),
                Num("TFLOP/s mean"),
                Num("TB/s mean"),
                Num("µs mean"),
                Num(COUNT),
            ],
            [
                [
                    r["name"],
                    r["param: B"],
                    r["param: M"],
                    r["param: N"],
                    r["param: K"],
                    r["param: dtype_A_B"],
                    _f(r["GFLOPS_first"], 4),
                    _f(r["TFLOPS/s_mean"], 2),
                    _f(r["TB/s_mean"], 3),
                    _f(r["Kernel Time (µs)_mean"], 2),
                    f"{r['name_count']:,}",
                ]
                for r in _recs(gm, top)
            ],
        )
    return L


def md_device_activity(doc: Doc) -> List[str]:
    """The device's readings over the report's steps."""
    sheets, top = doc.sheets, doc.top
    L: List[str] = []
    da = sheets.get("device_activity")
    if da is not None:
        L += [
            "",
            "## Device activity (`device_activity.csv`)",
            "",
            (
                "gray-parrot's device readings over the report's steps (`RUPPELL_DEVICE_COUNTERS`): each metric over them and per "
                "step kind, a step's readings those inside its span (its kernels', else its markers', else its CPU window); on ROCm "
                "percentages of the interval's clocks and GB/s (formulas in `ruppell/gray_parrot/derived.py`, ACTIVITY). "
                "Counter steps read whole (`RUPPELL_COUNTER_SCOPE=step`) are rows of their own."
            ),
            "",
        ]
        L += _md_table(
            da.columns,
            [[_f(x, 2) if isinstance(x, float) else ("" if x is None else x) for x in r] for r in da.rows[:top]],
            set(range(2, len(da.columns))),
        )
    return L


def md_counters(doc: Doc) -> List[str]:
    """Hardware counters by kernel, grid and op."""
    sheets, top = doc.sheets, doc.top
    L: List[str] = []
    cn = sheets.get("counters")
    if cn is not None:
        from ruppell.gray_parrot.table import COLUMNS

        ix = {c: i for i, c in enumerate(COLUMNS)}
        L += [
            "",
            f"## Hardware counters (`counters.csv`, {len(cn.rows):,} rows)",
            "",
            (
                "Per kernel, grid and aten op, measured in counter steps (gray-parrot; formulas in "
                "`ruppell/gray_parrot/derived.py`). The model is the GEMM sheet's; time is the median over timing "
                "steps; % peak needs `--arch`."
            ),
            "",
        ]
        L += _md_table(
            [
                KERNEL,
                "op",
                "inputs",
                Num("FLOPs"),
                Num("model"),
                Num("ratio"),
                Num("HBM bytes"),
                Num("model"),
                Num("ratio"),
                Num("µs"),
                Num("TFLOP/s"),
                Num("% peak"),
                "bound",
            ],
            [
                [
                    _trunc(r[ix["kernel"]], 50),
                    r[ix["op"]],
                    _trunc(r[ix["inputs"]], OP_WIDTH),
                    _f(r[ix["flops"]]),
                    _f(r[ix["flops_model"]]),
                    _f(r[ix["flops_ratio"]], 4),
                    _f(
                        (r[ix["hbm_read_bytes"]] or 0) + (r[ix["hbm_write_bytes"]] or 0)
                        if r[ix["hbm_read_bytes"]] is not None
                        else None
                    ),
                    _f(r[ix["bytes_model"]]),
                    _f(r[ix["hbm_bytes_ratio"]]),
                    _f(r[ix["time_us"]], 2),
                    _f(r[ix["tflops"]], 2),
                    _f(r[ix["pct_peak_flops"]], 1),
                    r[ix["bound"]] or "",
                ]
                for r in cn.rows[:top]
            ],
        )
    return L


#: The sections, in the report's order.
TABLES = (
    md_timeline,
    md_timeline_by_kind,
    md_categories,
    md_kernels,
    md_ops,
    md_collectives,
    md_coll_by_op,
    md_short_kernels,
    md_steps,
    md_by_step_kind,
    md_across_ranks,
    md_gemm,
    md_device_activity,
    md_counters,
)


def tables(doc: Doc) -> List[str]:
    """Every table section of the report, in order."""
    L: List[str] = []
    for section in TABLES:
        L += section(doc)
    return L
