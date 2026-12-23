# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Several birdeye reports side by side, the first as the baseline.

    python -m ruppell birdeye-compare OUT_DIR SRC_OR_DIR... [--tags a,b,...]

Each argument is a birdeye output directory (it has `birdeye.json`) or a
source, which is reported first into `OUT_DIR/<tag>/`. Tables are merged on
their keys, an outer join, like TraceLens's `compare_perf_reports_pytorch`:

| table | keys | values |
| --- | --- | --- |
| gpu_timeline | rank, type | time ms, percent |
| category_summary | category | Count, Kernel duration (µs)_sum, busy (µs), Percent of kernels time (%) |
| ops_summary_by_category | op category | Count, total_direct_kernel_time_ms, Percentage (%) |
| ops_summary | name | Count, total_direct_kernel_time_ms, Percentage (%) |
| kernel_summary | Kernel name (summed over ops and streams) | Kernel duration (µs)_sum, _count |
| steps | rank, step kind | steps, period (µs)_mean, _median, busy (µs)_mean, busy/period, kernels per step_mean |
| coll_analysis | Collective | Count, Duration (µs)_sum, Transfer (µs)_sum, Wait (µs)_sum_mean_rank |

Columns are `tag::column`, and for every report after the first
`tag::column__diff` (minus the baseline) and `tag::column__pct` (percent
change). Kernel names do not match across vendors or library versions; the
category, timeline and step tables are the ones that compare across them.
Output: `compare_<table>.csv` per table, `COMPARE.md`, and `compare.duckdb`.

The merge is SQL: each report's table goes into
`compare.duckdb` as `report_<table>` (tag, j, rn: its row, then its columns
as its CSV has them, as text), and each merge is one query over it, kept as
`compare_<table>`; so a question the CSVs do not answer is a query over the
reports, e.g. kernels per category and report:
`duckdb OUT/compare.duckdb -c 'SELECT tag, "Parent op category", count(*) FROM report_kernel_summary GROUP BY ALL'`.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from ruppell.birdeye.report import read_csv, write_csv
from ruppell.birdeye.report_text import _md_table, _trunc
from ruppell.birdeye.tables import TABLES as DECLARED, Sheet
from ruppell.refusal import Refusal

# the two tables the comparison treats in a way of their own, by name
GPU_TIMELINE = "gpu_timeline"
KERNEL_SUMMARY = "kernel_summary"

#: The tables set side by side, in the order the comparison shows them. What each is matched by, the values
#: shown and the column its rows are ranked by are the table's own declaration (ruppell/birdeye/tables.py).
COMPARED = (
    GPU_TIMELINE,
    "category_summary",
    "ops_summary_by_category",
    "ops_summary",
    KERNEL_SUMMARY,
    "steps",
    "coll_analysis",
)
TABLES: List[Tuple[str, List[str], List[str]]] = [
    (n, list(DECLARED[n].compare.keys), list(DECLARED[n].compare.values)) for n in COMPARED
]
RANK_BY = {n: DECLARED[n].compare.rank_by for n in COMPARED}


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _report_table(name: str) -> str:
    """The quoted name of the table that holds every report's table ``name`` (``report_<name>``)."""
    return _q("report_" + name)


def _reports(con, pa, name: str, keys: List[str], reports: tuple) -> List[int]:
    """Each report's table ``name`` into ``report_<name>`` (tag, j: its place, rn: its row, then its
    columns as text, as its CSV has them); which reports have it, with every key column. ``reports``:
    their folders and their tags."""
    dirs, tags = reports
    present, parts = [], []
    for j, d in enumerate(dirs):
        p = os.path.join(d, f"{name}.csv")
        if not os.path.exists(p):
            continue
        sh = read_csv(p)
        if not all(k in sh.columns for k in keys):
            continue
        present.append(j)
        cols = {
            "tag": pa.array([tags[j]] * len(sh.rows), pa.string()),
            "j": pa.array([j] * len(sh.rows), pa.int64()),
            "rn": pa.array(range(len(sh.rows)), pa.int64()),
        }
        for i, c in enumerate(sh.columns):
            if c not in cols:  # the first column of a name, as the reader takes it
                cols[c] = pa.array([r[i] for r in sh.rows], pa.string())
        t = f"_r{j}"
        con.register(t, pa.table(cols))
        parts.append(f"SELECT * FROM {t}")
    if parts:
        con.execute(f"CREATE OR REPLACE TABLE {_report_table(name)} AS " + " UNION ALL BY NAME ".join(parts))
    for j in present:
        con.unregister(f"_r{j}")
    return present


def _merged(con, name: str, keys: List[str], vals: List[str], tags: List[str]) -> Sheet:
    """The table ``name`` of every report that has it (``report_<name>``), merged on ``keys``: a row a key, each
    report's ``vals`` beside the baseline's, with the difference and the percent of it. Kept as
    ``compare_<name>``."""
    have = {r[0] for r in con.execute(f"DESCRIBE {_report_table(name)}").fetchall()}
    kq = [_q(k) for k in keys]
    vn = [f"v{i}" for i in range(len(vals))]
    num = [f"TRY_CAST({_q(v)} AS DOUBLE) AS {n}" if v in have else f"NULL::DOUBLE AS {n}" for v, n in zip(vals, vn)]
    if name == KERNEL_SUMMARY:
        agg = [
            f"list_reduce(list({n} ORDER BY rn) FILTER (WHERE {n} IS NOT NULL), lambda acc, w: acc + w) AS {n}"
            for n in vn
        ]
    else:
        agg = [f"arg_max({n}, rn) FILTER (WHERE {n} IS NOT NULL) AS {n}" for n in vn]
    sel = [f"ks.{k} AS {k}" for k in kq]
    cols = list(keys)
    joins = []
    for j, tag in enumerate(tags):
        a = f"a{j}"
        joins.append(f"LEFT JOIN agg {a} ON {a}.j = {j} AND " + " AND ".join(f"{a}.{k} = ks.{k}" for k in kq))
        for v, n in zip(vals, vn):
            sel.append(f"{a}.{n} AS {_q(tag + '::' + v)}")
            cols.append(f"{tag}::{v}")
            if j:
                sel += [
                    f"{a}.{n} - a0.{n} AS {_q(tag + '::' + v + '__diff')}",
                    f"CASE WHEN a0.{n} <> 0 THEN ({a}.{n} / a0.{n} - 1) * 100 END AS {_q(tag + '::' + v + '__pct')}",
                ]
                cols += [f"{tag}::{v}__diff", f"{tag}::{v}__pct"]
    q = f"""
        WITH x AS (SELECT j, rn, {", ".join(kq)}, {", ".join(num)} FROM {_report_table(name)}),
        agg AS (SELECT j, {", ".join(kq)}, min(rn) AS rn, {", ".join(agg)} FROM x GROUP BY j, {", ".join(kq)}),
        ks AS (SELECT {", ".join(kq)}, min(j) AS j0, arg_min(rn, j) AS rn0 FROM agg GROUP BY {", ".join(kq)})
        SELECT {", ".join(sel)} FROM ks {" ".join(joins)} ORDER BY ks.j0, ks.rn0"""
    rows = [list(r) for r in con.execute(q).fetchall()]
    con.execute(f"CREATE OR REPLACE TABLE {_q('compare_' + name)} AS {q}")
    return Sheet(f"compare_{name}", cols, rows)


def merge(dirs: List[str], tags: List[str], con=None) -> Dict[str, Sheet]:
    """The tables of ``dirs`` merged on their keys, in SQL (``con``, a DuckDB connection, keeps every
    report's table as ``report_<name>`` and the merge as ``compare_<name>``). A key's rows in one
    report: kernel_summary's add up in their order, the others' last value counts. Keys come in the
    order they first appear, report by report."""
    from ruppell.db.builder import need

    if len(set(tags)) != len(tags):
        raise Refusal(f"tags repeat: {tags}")
    duckdb, pa = need()
    con = con if con is not None else duckdb.connect()
    out: Dict[str, Sheet] = {}
    for name, keys, vals in TABLES:
        present = _reports(con, pa, name, keys, (dirs, tags))
        if not present:
            continue
        out[name] = _merged(con, name, keys, vals, tags)
    return out


def _cells(r: list, name: str, keys: List[str], cols: List[str], shown: tuple) -> List[str]:
    """A row's cells: its keys (the last a name, cut and in code, in the tables of names), each report's value,
    and each report's percent against the baseline. ``shown``: the columns of the values and of the percents."""
    heads, diffs = shown
    cells = [
        f"`{_trunc(x, 60)}`"
        if j == len(keys) - 1 and name in (KERNEL_SUMMARY, "ops_summary", "coll_analysis")
        else str(x)
        for j, x in enumerate(r[: len(keys)])
    ]
    for h in heads:
        x = r[cols.index(h)]
        cells.append("" if x is None else f"{x:.3f}")
    for dcol in diffs:
        x = r[cols.index(dcol)]
        cells.append("" if x is None else f"{x:+.1f}%")
    return cells


def _section(sh: Sheet, name: str, keys: List[str], tags: List[str], top: int) -> List[str]:
    """A compared table's section: its largest rows by the column the table is ranked by, each report's value
    and its percent against the baseline."""
    L: List[str] = []
    v = RANK_BY[name]
    cols = sh.columns
    heads = [c for c in cols if c.endswith(f"::{v}")]
    diffs = [c for c in cols if c.endswith(f"::{v}__pct")]
    L += [f"## {name} (`compare_{name}.csv`), by {v}", ""]
    idx = [cols.index(h) for h in heads]

    def size(r):
        return max(abs(r[i]) for i in idx if r[i] is not None) if any(r[i] is not None for i in idx) else 0

    rows = sorted(sh.rows, key=lambda r: -size(r)) if name != GPU_TIMELINE else sh.rows
    if name == GPU_TIMELINE:
        rows = [r for r in rows if r[0] == "mean"] or rows
    show = []
    for r in rows[:top]:
        show.append(_cells(r, name, keys, cols, (heads, diffs)))
    L += _md_table(
        keys + [h.split("::")[0] for h in heads] + [d.split("::")[0] + " vs " + tags[0] for d in diffs],
        show,
        set(range(len(keys), len(keys) + len(heads) + len(diffs))),
    )
    L.append("")
    return L


def markdown(sheets: Dict[str, Sheet], tags: List[str], dirs: List[str], top: int = 20) -> str:
    L = ["# birdeye compare", "", f"Baseline: **{tags[0]}**. Reports:", ""]
    L += [f"- **{t}**: `{d}`" for t, d in zip(tags, dirs)]
    L += [
        "",
        (
            "Kernel names do not match across vendors or library versions; the timeline, category and step "
            "tables compare across them."
        ),
        "",
    ]
    for name, keys, vals in TABLES:
        sh = sheets.get(name)
        if sh is None:
            continue
        L += _section(sh, name, keys, tags, top)
    return "\n".join(L)


def compare(out_dir: str, inputs: List[str], tags: Optional[List[str]] = None, **run_kw) -> dict:
    from ruppell.birdeye import run

    if len(inputs) < 2:
        raise Refusal("birdeye-compare needs at least two reports or sources")
    if tags is None:
        tags = []
        for p in inputs:
            t = os.path.basename(p.rstrip("/\\")) or p
            t = t.replace("::", "_")
            while t in tags:
                t += "_"
            tags.append(t)
    if len(tags) != len(inputs):
        raise Refusal(f"{len(tags)} tags for {len(inputs)} inputs")
    if len(set(tags)) != len(tags):
        raise Refusal(f"tags repeat: {tags}")
    from ruppell.db.builder import need

    duckdb, _ = need()
    os.makedirs(out_dir, exist_ok=True)
    dirs = []
    for p, tag in zip(inputs, tags):
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "birdeye.json")):
            dirs.append(p)
        else:
            d = os.path.join(out_dir, tag)
            run(p, out=d, **run_kw)
            dirs.append(d)
    dbp = os.path.join(out_dir, "compare.duckdb")
    for x in (dbp, dbp + ".wal"):
        if os.path.exists(x):
            os.remove(x)
    con = duckdb.connect(dbp)
    try:
        sheets = merge(dirs, tags, con=con)
    finally:
        con.close()
    files = [dbp]
    for name, sh in sheets.items():
        path = os.path.join(out_dir, f"compare_{name}.csv")
        write_csv(path, sh)
        files.append(path)
    with open(os.path.join(out_dir, "COMPARE.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(markdown(sheets, tags, dirs))
    files.append(os.path.join(out_dir, "COMPARE.md"))
    return {"out": out_dir, "tags": tags, "reports": dirs, "files": files}
