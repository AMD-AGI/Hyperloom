# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One process of a ruppell run, for the run's database (ruppell.db.builder): the engine's analysis, the
process's rows as a Parquet part with part-local name ids, its side of the run's report and its census part,
and its other records (API calls, CPU ops, ranges, counters) beside the part.

The build runs ``ruppell_worker`` for each process, in a spawned process of its own when there are several
(``--jobs``): memory is a rank's, not the run's. ruppell.db.sliced does the same a slice of the process at a
time, with the pieces here.
"""

from __future__ import annotations

import json
import os
import time
from typing import List, Optional

import numpy as np

from ruppell.db.builder import (
    COUNTER_TABLES,
    EXTRA_COLS,
    PART_ROWS,
    PART_TABLES,
    SIDE_CHUNK,
    SIDE_TABLES,
    _peak_rss_mb,
    jdefault,
    jdump,
    need,
)

ZSTD = "zstd"
PARQUET = ".parquet"


def _part_table(p: dict, pa, extra: Optional[dict] = None, seq0: int = 0):
    """A part's rows (Builder.rows_of's columns), or a block of them that starts at row ``seq0``, as an
    Arrow table in the part file's schema."""
    n = p["n"]
    extra = extra or {}
    return pa.table(
        {
            "seq": np.arange(seq0, seq0 + n, dtype=np.int64),
            "rank": np.zeros(n, np.int32),
            "device": p["device"],
            "stream": p["stream"],
            "name": p["name"],
            "start": p["start"],
            "end": p["end"],
            "kind": p["kind"],
            "step": p["step"],
            "scope": p["scope"],
            "op": p["op"],
            "sig": p["sig"],
            "inst": p["inst"],
            "launch": p["launch"],
            "linked": p["linked"],
            "coll": p["coll"],
            **{
                k: np.asarray(extra[k]).astype(dt, copy=False) if k in extra else np.full(n, -1, dt)
                for k, dt in EXTRA_COLS.items()
            },
        }
    )


def _write_side(rec: np.ndarray, cols, path: str, pa) -> int:
    """A record array as a Parquet file of ``cols``, written in chunks so a large one (a rank's API
    calls) is never copied whole. Returns the rows written."""
    import pyarrow.parquet as pq

    n = len(rec)
    schema = pa.schema([(c, pa.from_numpy_dtype(np.dtype(dt))) for c, _, dt in cols])
    with pq.ParquetWriter(path, schema, compression=ZSTD) as w:
        for i in range(0, max(n, 1), SIDE_CHUNK):
            ch = rec[i : i + SIDE_CHUNK]
            w.write_table(pa.table({c: np.ascontiguousarray(ch[f]).astype(dt) for c, f, dt in cols}, schema=schema))
    return n


def graph_rows(graphs: List[dict]) -> List[tuple]:
    """The analysis's graphs as rows of the graphs table: index, key, whether it joined, and its fields that
    are single values, as JSON with the keys in order (so the text does not depend on which was set first)."""

    def scalars(g: dict) -> dict:
        return {k: v for k, v in g.items() if isinstance(v, (str, int, float, bool, type(None)))}

    return [
        (
            i,
            None if g.get("key") is None else str(g.get("key")),
            bool(g.get("joined")),
            json.dumps(scalars(g), default=jdefault, sort_keys=True),
        )
        for i, g in enumerate(graphs)
    ]


def write_counter_sides(proc_dir: str, part_path: str, pa) -> dict:
    """A process's counter records (COUNTER_TABLES), from its files to Parquet beside its part, a block at a
    time through a memory map: {table: (path, rows)}. A process recorded without counters has no such file,
    and its tables are empty."""
    from ruppell.engine import COUNTER_DT, DEVICE_COUNTER_DT

    dts = {"counters.bin": COUNTER_DT, "device_counters.bin": DEVICE_COUNTER_DT}
    out = {}
    for t, (name, cols) in COUNTER_TABLES.items():
        f, dt = os.path.join(proc_dir, name), dts[name]
        n = os.path.getsize(f) // dt.itemsize if os.path.exists(f) else 0
        rec = np.memmap(f, dtype=dt, mode="r", shape=(n,)) if n else np.zeros(0, dt)
        path = part_path.replace(PARQUET, f"-{t}.parquet")
        out[t] = (path, _write_side(rec, cols, path, pa))
    return out


def counter_dicts(proc) -> dict:
    """A process's counters by name (counters.tsv: a line per group and counter, with its set, kind, source,
    reduce and unit; the header and a partial line left out), and what its meta.json says of the counters
    (the arch, the device service's group and agents, the scope), as it is."""
    from ruppell.engine import _tsv

    names = [
        (int(x[0]), int(x[1]), x[2], x[3], x[4], x[5], x[6], x[7])
        for x in _tsv(os.path.join(proc.path, "counters.tsv"))
        if len(x) >= 8 and x[0].isdigit()
    ]
    meta = (proc.meta or {}).get("counters")
    return {"counter_names": names, "counter_meta": [(jdump(meta),)] if isinstance(meta, dict) else []}


def _side_dicts(a) -> dict:
    """A process's small name tables: API operation names, CPU op signatures, range names, the
    analysis's graphs, the clock pairs, and its counters' names and settings."""
    p = a.proc
    return {
        **counter_dicts(p),
        "api_ops": sorted(p.api_ops.items()),
        "cpu_op_sigs": [
            (int(k), str(v.get("name", "")), jdump(v.get("dims")), jdump(v.get("types")), jdump(v))
            for k, v in sorted(p.op_sigs.items())
        ],
        "range_names": [(int(k), str(dm), str(tx)) for k, (dm, tx) in sorted(p.range_names.items())],
        "graphs": graph_rows(getattr(a, "graphs", [])),
        "clock": [tuple(int(x) for x in c[:4]) for c in p.clock],
    }


def _census_tables(cp: dict, pa) -> dict:
    """A census part's rows as the columns of its three tables (PART_TABLES): the steps, each step's time by
    scope, and the load at each engine step."""
    steps, sc, load = cp["steps"], cp["scopes"], cp["load"]
    i64 = pa.int64()
    return {
        "census_steps": {
            "seq": np.arange(len(steps), dtype=np.int64),
            **{
                k: pa.array([s[k] for s in steps], i64)
                for k in (
                    "step",
                    "start_ns",
                    "period_ns",
                    "busy_ns",
                    "kernel_ns",
                    "attributed_ns",
                    "copy_ns",
                    "copy_bytes",
                    "copies",
                    "layer_ns",
                )
            },
            "outside": pa.array([s["side_stream_kernels_outside_step"] for s in steps], i64),
            "by_op_ns": pa.array([json.dumps(s["by_op_ns"]) for s in steps], pa.string()),
            "fields": pa.array([json.dumps(s["fields"]) for s in steps], pa.string()),
        },
        "census_scopes": {
            "seq": np.arange(len(sc["step"]), dtype=np.int64),
            "step": sc["step"],
            "scope": sc["scope"],
            "gpu_ns": sc["gpu_ns"],
        },
        "census_load": {
            "seq": np.arange(len(load), dtype=np.int64),
            "host_begin_ns": pa.array([x[0] for x in load], i64),
            "step": pa.array([x[1] for x in load], i64),
            "running": pa.array([json.dumps(x[2]) for x in load], pa.string()),
            "held": pa.array([x[3] for x in load], i64),
            "prefill": pa.array([bool(x[4]) for x in load], pa.bool_()),
            "host_end_ns": pa.array([x[5] for x in load], i64),
            "kind": pa.array([json.dumps(x[6]) for x in load], pa.string()),
            "traced": pa.array([bool(x[7]) for x in load], pa.bool_()),
            "step_rows": pa.array([json.dumps(x[8]) for x in load], pa.string()),
            "untimed": pa.array([bool(x[9]) for x in load], pa.bool_()),
        },
    }


def write_parts(a, part_path: str, pa, pq) -> dict:
    """One process's side of the run's report and its census part (validate.report.part, census.part), which
    `ruppell check` and `ruppell census` assemble a run from. The report's side and the census part's own
    values go back as JSON, with the process's entry in the census summary (census.process_summary); the census
    part's rows go to three Parquet files beside the process's part (PART_TABLES), in the part's order: they
    are as many as the process's steps times its scopes.

    Every value is written as the in-memory part holds it: a step's fields, its time by op, and a step's
    running count, kind and rows as JSON text, whatever a run recorded there."""
    from ruppell import census
    from ruppell.validate import report as run_report

    out = {"report": json.dumps(run_report.part(a)), "census": None, "files": {}}
    cp = census.part(a)
    if cp is None:
        return out
    # ... and the process's entry in the summary of a census with no client phases, which is all a check reads
    # of the census when the client gave no phase: kept here, a check need not read the part's rows
    out["census"] = json.dumps(
        {
            **{k: cp[k] for k in ("label", "records_complete", "counter_steps_left_out", "offset", "scope_table")},
            "summary": census.process_summary(cp),
        }
    )
    tables = _census_tables(cp, pa)
    for t, cols in tables.items():
        path = part_path.replace(PARQUET, f"-{t}.parquet")
        pq.write_table(pa.table({c: cols[c] for c in PART_TABLES[t]}), path, compression=ZSTD)
        out["files"][t] = (path, len(cols["seq"]))
    return out


def _write_rows(a, part_path: str, out: dict, pa, pq) -> None:
    """The process's rows to its part file, and into ``out`` what the build needs of the part: the lists, the
    steps, the rows' count and the coverage."""
    from ruppell.birdeye.readers import Builder, RuppellPart

    # The part, a block of rows at a time: its columns held whole were the worker's peak memory (30 GB
    # on a rank of 52 M dispatches whose analysis peaked at 14). The whole-rank work is done once
    # (RuppellPart: the lists, each row's index into them, the op invocations); each block's other
    # columns are gathered, written and dropped.
    part = RuppellPart(a)
    out["coverage"] = part.coverage
    lists, maps = Builder.lists_of(**part.lists())
    block = max(1, int(os.environ.get("RUPPELL_DB_PART_ROWS", PART_ROWS)))
    writer = None
    try:
        for i0 in range(0, max(part.n, 1), block):
            i1 = min(part.n, i0 + block)
            cols, extra = part.rows(i0, i1)
            table = _part_table({"n": i1 - i0, **Builder.rows_of(i1 - i0, maps, **cols)}, pa, extra, seq0=i0)
            del cols, extra
            if writer is None:
                writer = pq.ParquetWriter(part_path, table.schema, compression=ZSTD)
            writer.write_table(table)
            del table
    finally:
        if writer is not None:
            writer.close()
    out["part"] = {
        "rank": part.rank,
        "n": part.n,
        "lists": lists,
        "steps": part.steps,
        "all_steps": part.all_steps(),
        "inst_max": int(part.inst.max()) if part.n else -1,
        "path": part_path,
    }


def _write_sides(a, proc_dir: str, part_path: str, out: dict, pa) -> None:
    """The process's other records (API calls, CPU ops, ranges, counters) to files beside its part, and its
    small name tables, into ``out``."""
    t1 = time.time()
    out["side"] = {
        t: (
            part_path.replace(PARQUET, f"-{t}.parquet"),
            _write_side(getattr(a.proc, attr), cols, part_path.replace(PARQUET, f"-{t}.parquet"), pa),
        )
        for t, (attr, cols) in SIDE_TABLES.items()
    }
    out["side"].update(write_counter_sides(proc_dir, part_path, pa))
    out["side_dicts"] = _side_dicts(a)
    out["side_s"] = round(time.time() - t1, 2)


def ruppell_worker(
    proc_dir: str, part_path: str, view: Optional[str] = None, slice_dispatches: Optional[int] = None
) -> dict:
    """One process of a ruppell run: the engine's analysis, birdeye's part and the columns the
    database adds, and the process's other records (API calls, CPU ops, ranges), written to Parquet.
    With ``view`` (the viewer's bundle directory), first the process's part of the viewer's index,
    from the same analysis (ruppell.view.index.index_proc). With ``slice_dispatches``, the process is
    analysed in slices of about that many dispatches (ruppell.db.sliced.worker): the same result, at a
    slice's memory."""
    if slice_dispatches and not view:
        from ruppell.db.sliced import worker

        out = worker(proc_dir, part_path, slice_dispatches)
        if out is not None:
            return out
    from ruppell.birdeye.readers import ruppell_facts
    from ruppell.engine import Analysis, Proc

    _, pa = need()
    import pyarrow.parquet as pq

    t0 = time.time()
    a = Analysis(Proc(proc_dir))
    out = {
        "facts": ruppell_facts(a),
        "part": None,
        "coverage": None,
        "analysis_s": round(time.time() - t0, 2),
        "proc": _proc_row(a),
        "markers": _proc_markers(a),
    }
    # the process's side of the run's report and its census part, before the part's own columns are built:
    # both are computed from the analysis alone, and their working arrays are dropped here
    t1 = time.time()
    out["parts"] = write_parts(a, part_path, pa, pq)
    out["parts_s"] = round(time.time() - t1, 2)
    if view:
        from ruppell.view.index import index_proc

        t1 = time.time()
        out["view"] = index_proc(a, view, log=lambda *_: None)
        out["view_s"] = round(time.time() - t1, 2)
    if out["facts"]["has_work"]:
        _write_rows(a, part_path, out, pa, pq)
        _write_sides(a, proc_dir, part_path, out, pa)
    out["worker_s"] = round(time.time() - t0, 2)
    out["peak_rss_mb"] = _peak_rss_mb()  # the worker process's peak so far (a reused worker: its largest part)
    return out


def _proc_row(a) -> dict:
    """A process's row of procs: what the witness needs of it (ruppell.validate.witness_sql)."""
    p = a.proc
    return {
        "process": p.name,
        "label": p.label,
        "pid": p.meta.get("pid"),
        "platform": p.platform,
        "dispatches": int(len(p.d)),
        "copies_recorded": bool(p.copies_recorded),
        "detail_toggles": int(p.meta.get("detail_toggles") or 0),
    }


def _proc_markers(a) -> dict:
    """A process's step-marker dispatches (readers.MARKER_COLS and the name): its place among the
    dispatch records, times, ids, queue, and the marker code its ext field carries."""
    from ruppell.birdeye.readers import MARKER_COLS

    d = a.proc.d
    i = np.nonzero(a.is_marker)[0] if len(d) else np.zeros(0, np.int64)
    ext = d["ext"][i].astype(np.uint64)
    flag = np.uint64(1 << 63)
    out = {
        "seq": i.astype(np.int64),
        "start": d["start"][i].astype(np.int64),
        "end": d["end"][i].astype(np.int64),
        "dispatch_id": d["dispatch_id"][i].astype(np.int64),
        "kernel_id": d["kernel_id"][i].astype(np.int64),
        "corr": d["corr"][i].astype(np.int64),
        "queue": d["queue_id"][i].astype(np.int64),
        "code": np.where((ext & flag) != 0, (ext & ~flag).astype(np.int64), -1).astype(np.int64),
    }
    assert set(out) == set(MARKER_COLS)
    out["name"] = np.array([a.kernel_name.get(int(k), f"kernel_{int(k)}") for k in d["kernel_id"][i].tolist()], object)
    return out
