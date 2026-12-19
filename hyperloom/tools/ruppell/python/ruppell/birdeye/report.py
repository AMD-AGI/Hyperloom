# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""birdeye's outputs: one CSV per table (`OUT/<sheet>.csv`, TraceLens's file
names), `OUT/birdeye.json` (provenance, coverage, what was skipped and why),
and `OUT/REPORT.md`, the readable report."""

from __future__ import annotations

import csv
import json
import os
from typing import List, Optional

from ruppell import formats
from ruppell.birdeye import report_md, report_tables
from ruppell.birdeye.report_md import (
    HOLE_PCT as HOLE_PCT,
    HOLE_STEPS as HOLE_STEPS,
    LOAD_OFF as LOAD_OFF,
    MEAN_OVER as MEAN_OVER,
    _coverage as _coverage,
    _long_steps as _long_steps,
    _provenance as _provenance,
    _scope_sentence as _scope_sentence,
    _stands_out as _stands_out,
    _traced_cost as _traced_cost,
    _traced_sentence as _traced_sentence,
)
from ruppell.birdeye.report_text import (
    Doc,
    _f as _f,
    _md_table as _md_table,
    _pct as _pct,
    _recs as _recs,
    _trunc as _trunc,
)
from ruppell.birdeye.tables import Sheet
from ruppell.limits import LIMITS

#: the encoding of every file written here, and read back
UTF_8 = "utf-8"
#: the file of provenance and coverage in the output directory, which is also the name of its format
BIRDEYE_JSON = "birdeye.json"


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (list, tuple, set)):
        return str(sorted(v) if isinstance(v, set) else list(v))
    return v


def write_csv(path: str, sheet: Sheet) -> None:
    with open(path, "w", newline="", encoding=UTF_8) as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(sheet.columns)
        for r in sheet.rows:
            w.writerow([_cell(x) for x in r])


def read_csv(path: str) -> Sheet:
    with open(path, newline="", encoding=UTF_8) as f:
        r = csv.reader(f)
        cols = next(r, [])
        rows = [list(x) for x in r]
    return Sheet(os.path.splitext(os.path.basename(path))[0], cols, rows)


def limitations(info: dict, res: dict) -> List[dict]:
    """The source's own limitations (ruppell runs and exports carry theirs)
    and those birdeye's tables add."""
    out = list(info.get("limitations") or [])
    have = {x["id"] for x in out}
    add = ["comm-by-name", "categories-by-name"]
    if "GEMM" in res["skipped"] and "shapes" in str(res["skipped"]["GEMM"]):
        add.append("gemm-needs-shapes")
    if info.get("copies_recorded") is False:
        add.append("memcpy-unrecorded")
    if info.get("counter_steps_left_out"):
        add.append("counter-steps")
    for i in add:
        if i not in have and i in LIMITS:
            out.append({"id": i, **LIMITS[i]})
    return out


def duckdb_version() -> str:
    try:
        import duckdb

        return str(duckdb.__version__)
    except ImportError:  # the tables were computed, so it is there; a report built another way has none
        return "unknown"


def duckdb_row(version: str) -> list:
    """The report's line on the DuckDB that computed it: its version and, for one older than 2.0, the warning the
    database commands print on stderr. A script that redirects stderr hides that one; the report cannot."""
    from ruppell.db.builder import old_duckdb_warning

    warn = old_duckdb_warning(version)
    return ["Computed with", f"DuckDB {version}" + (f". **{warn}**" if warn else "")]


def markdown(info: dict, res: dict, opts: dict, analysis_commit: Optional[str]) -> str:
    """The readable report: its opening in sentences (``report_md``), its tables (``report_tables``), and the
    files written."""
    doc = Doc(info, res, opts, analysis_commit)
    L = report_md.md_head(doc) + report_md.md_coverage(doc) + report_md.md_stands_out(doc)
    L += report_tables.tables(doc)
    L += report_md.md_files(doc)
    return "\n".join(L) + "\n"


def _old_duckdb(version: str) -> Optional[str]:
    from ruppell.db.builder import old_duckdb_warning

    return old_duckdb_warning(version)


def write(out_dir: str, info: dict, res: dict, opts: dict, analysis_commit: Optional[str]) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, sheet in res["sheets"].items():
        p = os.path.join(out_dir, f"{name}.csv")
        write_csv(p, sheet)
        paths.append(p)
    # several ranks asked for (--rank all, 0-3): each one's own tables in a folder of its own
    for b in res.get("by_rank") or []:
        os.makedirs(os.path.join(out_dir, b["dir"]), exist_ok=True)
        for name, sheet in b["sheets"].items():
            p = os.path.join(out_dir, b["dir"], f"{name}.csv")
            write_csv(p, sheet)
            paths.append(p)
    meta = {
        formats.KEY: formats.of(BIRDEYE_JSON),
        "source": info.get("source"),
        "format": info.get("format"),
        "profiler": info.get("profiler"),
        "build": info.get("build"),
        "files": info.get("files"),
        "analysis_commit": analysis_commit,
        "duckdb": duckdb_version(),
        "warnings": [w for w in [_old_duckdb(duckdb_version())] if w],
        "options": opts,
        "window": info.get("time_window"),
        "scope": info.get("scope_cut"),
        "summary": res["summary"],
        "skipped": res["skipped"],
        "coverage": info.get("coverage"),
        "notes": info.get("notes"),
        "steps_from": info.get("steps_from"),
        "limitations": limitations(info, res),
        "merge": info.get("merge"),
        "notes_per_sheet": {k: v.note for k, v in res["sheets"].items() if v.note},
    }
    if res.get("by_rank"):
        meta["by_rank"] = [
            {"rank": b["rank"], "dir": b["dir"], "summary": b["summary"], "skipped": b["skipped"]}
            for b in res["by_rank"]
        ]
    if res.get("check"):
        meta["check"] = res["check"]  # the run's check (validate.run_check.carried); absent when not asked
    with open(os.path.join(out_dir, BIRDEYE_JSON), "w", encoding=UTF_8) as f:
        json.dump(meta, f, indent=1, default=str)
    if res.get("rules"):
        with open(os.path.join(out_dir, "rules.json"), "w", encoding=UTF_8) as f:
            json.dump(res["rules"], f, indent=1, default=str)
        paths.append(os.path.join(out_dir, "rules.json"))
    with open(os.path.join(out_dir, "REPORT.md"), "w", encoding=UTF_8, newline="\n") as f:
        f.write(markdown(info, res, opts, analysis_commit))
    return paths + [os.path.join(out_dir, BIRDEYE_JSON), os.path.join(out_dir, "REPORT.md")]
