# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""rocprofv3's outputs as a kernel table: its database (rocpd) and its kernel-trace CSV."""

from __future__ import annotations

import csv
import dataclasses
import glob
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np

from ruppell.birdeye.kernels import KIND_KERNEL, KIND_MEMCPY, Kernels, LAUNCH_EAGER, LAUNCH_GRAPH, LAUNCH_UNKNOWN
from ruppell.birdeye.parts import Builder, _Intern, _assign_steps, _seq_markers, file_digest, kernel_symbol, launch_ids
from ruppell.engine import MARKER_KERNEL
from ruppell.refusal import Refusal


def rocpd_files(src: str) -> List[str]:
    """rocprofv3's databases (``--output-format rocpd``: ``<pid>_results.db``) at ``src``."""
    if os.path.isdir(src):
        return [p for p in sorted(glob.glob(os.path.join(src, "**", "*.db"), recursive=True)) if _is_rocpd(p)]
    return [src]


def _is_rocpd(path: str) -> bool:
    import sqlite3

    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
        finally:
            con.close()
    except sqlite3.Error:
        return False
    return "kernels" in names and any(n.startswith("rocpd_") for n in names)


def _marker_steps_of(mk: List[dict], start: np.ndarray, info: dict, pid):
    """The steps that ruppell's step markers make (``mk``: a process's marker rows), numbered in time order,
    and each row's step id from its start (-1: in no step). None where the markers do not alternate, which a
    note in ``info`` then says of the process."""
    from ruppell.validate.witness import _marker_steps

    steps: List[dict] = []
    step = np.full(len(start), -1, np.int64)
    if mk:
        sp = _marker_steps([w["name"] for w in mk], [w["start"] for w in mk], [w["end"] for w in mk])
        if sp is None:
            info["notes"].append(f"pid {pid}: step markers do not alternate begin, end; no steps")
        else:
            steps = [{"step": i, "start": s, "end": e, "fields": {}} for i, (s, e) in enumerate(sp)]
            step = _assign_steps(start, [(s["start"], s["end"], s["step"]) for s in steps])
            info["steps_from"] = "ruppell step marker kernels (numbered in time order)"
    return steps, step


@dataclasses.dataclass
class _Rocpd:
    """What rocprofv3's databases hold for the table: each process's kernels and copies, the correlation ids
    of its API regions, the schema versions met, and whether every database says which graph launch ran a
    kernel (rocpd does from schema 3.0.5 on, #6498)."""

    by_proc: Dict[tuple, List[dict]]
    api_corr: Dict[tuple, set]
    versions: set
    graph_ids: bool = True


def _or_null(column: str, columns: set) -> str:
    """A column by its name where the table has it, else SQL's NULL (an older schema lacks some)."""
    return column if column in columns else "NULL"


def _rocpd_kernels(con, found: _Rocpd) -> None:
    """A database's kernels, to their processes' rows."""
    by_proc = found.by_proc
    kcols = {r[1] for r in con.execute("PRAGMA table_info(kernels)")}
    found.graph_ids &= "graph_exec_id" in kcols
    gx = "graph_exec_id" if "graph_exec_id" in kcols else "0"
    for g, pid, name, agent, queue, stream, s, e, gexec, disp, corr, kid in con.execute(
        f"SELECT {_or_null('guid', kcols)}, pid, name, agent_abs_index, queue_id, stream_id, "
        f'start, "end", {gx}, '
        f"dispatch_id, corr_id, {_or_null('kernel_id', kcols)} FROM kernels"
    ):
        by_proc[(g, pid)].append(
            {
                "name": kernel_symbol(name or ""),
                "start": s,
                "end": e,
                "agent": agent,
                "stream": stream if stream is not None else queue,
                "graph": bool(gexec),
                "corr": corr,
                "kind": KIND_KERNEL,
                "dispatch_id": disp,
                "kernel_id": kid,
                "queue": queue,
            }
        )


def _rocpd_copies(con, by_proc: Dict[tuple, List[dict]]) -> None:
    """A database's memory copies, to their processes' rows."""
    ccols = {r[1] for r in con.execute("PRAGMA table_info(memory_copies)")}
    cx = "graph_exec_id" if "graph_exec_id" in ccols else "0"
    for g, pid, name, s, e, agent, stream, queue, gexec, corr, size in con.execute(
        f'SELECT {_or_null("guid", ccols)}, pid, name, start, "end", '
        "dst_agent_abs_index, stream_id, queue_id, "
        f"{cx}, corr_id, {_or_null('size', ccols)} FROM memory_copies"
    ):
        by_proc[(g, pid)].append(
            {
                "name": name or "MEMORY_COPY",
                "start": s,
                "end": e,
                "agent": agent,
                "stream": stream if stream is not None else queue,
                "graph": bool(gexec),
                "corr": corr,
                "kind": KIND_MEMCPY,
                "bytes": size,
            }
        )


def _rocpd_database(f: str, found: _Rocpd) -> None:
    """One database: its kernels, its copies and the correlation ids of its API regions."""
    import sqlite3

    versions, api_corr = found.versions, found.api_corr
    con = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
    try:
        have = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
        if "rocpd_metadata" in have:
            versions |= {v for (v,) in con.execute("SELECT value FROM rocpd_metadata WHERE tag = 'schema_version'")}
        _rocpd_kernels(con, found)
        if "memory_copies" in have:
            _rocpd_copies(con, found.by_proc)
        if "regions" in have:
            for g, pid, corr in con.execute(
                "SELECT guid, pid, corr_id FROM regions WHERE corr_id IS NOT NULL AND category LIKE '%API%'"
            ):
                api_corr[(g, pid)].add(corr)
    finally:
        con.close()


def _rocpd_part(b: Builder, key: tuple, found: _Rocpd) -> None:
    """One process (its guid and pid) as a part of the table, with its coverage entry."""
    info = b.info
    rows = sorted(found.by_proc[key], key=lambda w: (w["start"], w["end"]))
    mk = [w for w in rows if MARKER_KERNEL in w["name"]]
    k = [w for w in rows if MARKER_KERNEL not in w["name"]]
    names_i = _Intern()
    name_idx = np.array([names_i(w["name"]) for w in k], np.int64)
    start = np.array([w["start"] for w in k], np.int64)
    n = len(k)
    steps, step = _marker_steps_of(mk, start, info, key[1])
    graph = np.array([w["graph"] for w in k], bool)
    ac = found.api_corr.get(key, set())
    linked = np.array([w["corr"] in ac for w in k], bool)
    launch = np.where(
        graph, LAUNCH_GRAPH, LAUNCH_EAGER if info["launches_recorded"] and found.graph_ids else LAUNCH_UNKNOWN
    )
    b.add(
        {"rank": None, "process": f"pid {key[1]}", "pid": key[1], "guid": key[0]},
        n,
        names=names_i.items,
        name_idx=name_idx,
        start=start,
        end=np.array([w["end"] for w in k], np.int64),
        device=np.array([w.get("agent") or 0 for w in k], np.int64),
        stream=np.array([w.get("stream") or 0 for w in k], np.int64),
        kind=np.array([w["kind"] for w in k], np.int8),
        step=step,
        launch=launch.astype(np.int8),
        linked=linked,
        steps=steps,
        extra=launch_ids(k),
        markers=_seq_markers(rows),
    )
    info["coverage"].append(
        {
            "process": f"pid {key[1]}",
            "kernels": int(sum(1 for w in k if w["kind"] == 0)),
            "graph_launched": int(graph.sum()),
            "linked": int(linked.sum()),
        }
    )


def read_rocpd(src: str) -> Kernels:
    """rocprofv3's database (rocpd, its default output since ROCm 7.0), through rocpd's own views
    (``kernels``, ``memory_copies``, ``regions``), which hold across its schema versions. One rank
    per process (guid and pid), numbered in order; steps from ruppell's step markers; a kernel is
    linked when its correlation id is among its process's API regions, and graph-launched when
    rocprofv3 gave it a graph exec id."""
    files = rocpd_files(src)
    if not files:
        raise Refusal(f"{src}: no rocpd database (*.db with rocpd's views)")
    info = {
        "format": "rocpd",
        "source": os.path.abspath(src),
        "profiler": "rocprofv3 (rocpd)",
        "files": [file_digest(p) for p in files],
        "same_clock": True,
        "coverage": [],
        "notes": [],
        "op_tree": False,
        "launches_recorded": False,
    }
    found = _Rocpd(defaultdict(list), defaultdict(set), set())
    for f in files:
        _rocpd_database(f, found)
    versions = found.versions
    info["rocpd_schema"] = sorted(versions)
    info["launches_recorded"] = bool(found.api_corr)
    if not found.graph_ids:
        info["notes"].append(
            f"rocpd {', '.join(sorted(versions)) or '?'} has no graph exec ids (schema 3.0.5 on): "
            "a graph-replayed kernel cannot be told from an eager one, so launches are 'unknown'"
        )
    b = Builder(info)
    for key in sorted(found.by_proc, key=lambda k: (str(k[0]), k[1] or 0)):
        _rocpd_part(b, key, found)
    info["notes"].append(
        "rocpd says which call launched a kernel only through API regions (traced with "
        "--hip-trace or --runtime-trace), and which graph launch through its graph exec id; "
        "it has no ops"
    )
    return b.build()


def _rocprof_copies(mf: str, fp, by_pid: Dict[int, List[dict]]) -> None:
    """The memory copies of one trace file beside a kernel trace, to their processes' rows (``fp``: the pid
    the kernel file names, for a copy that names none)."""
    from ruppell.validate.witness import _agent

    with open(mf, newline="") as fh:
        for row in csv.DictReader(fh):
            if not row.get("Start_Timestamp"):
                continue
            nb = (row.get("Bytes") or row.get("Size") or "").strip()
            by_pid[int(row["Pid"]) if row.get("Pid") else fp].append(
                {
                    "name": "MEMORY_COPY_" + (row.get("Direction") or row.get("Kind") or "").upper(),
                    "start": int(row["Start_Timestamp"]),
                    "end": int(row["End_Timestamp"]),
                    "agent": _agent(row.get("Destination_Agent_Id")),  # a number, or "Agent 2" (ROCm 7.2)
                    "queue": None,
                    "stream": int(row["Stream_Id"], 0) if row.get("Stream_Id") else None,
                    "memcpy": True,
                    "corr": int(row["Correlation_Id"], 0) if row.get("Correlation_Id") else None,
                    "bytes": int(nb) if nb.isdigit() else None,
                }
            )


def _rocprof_rows(files: List[str], info: dict) -> Dict[int, List[dict]]:
    """Each process's rows of the kernel traces, with the memory copies rocprofv3 wrote beside them."""
    from ruppell.validate.witness import _pid_of_file, _read_csv

    by_pid: Dict[int, List[dict]] = defaultdict(list)
    for f in files:
        csv_ = _read_csv(f)
        rows = csv_["rows"]
        info.setdefault("columns", csv_["header"])  # the first file's, as the witness reports them
        fp = _pid_of_file(f)
        for r in rows:
            by_pid[r["pid"] if r.get("pid") is not None else fp].append(r)
        # memory copies beside the kernel trace, when rocprofv3 wrote them
        for mf in sorted(glob.glob(os.path.join(os.path.dirname(f) or ".", "*memory_copy_trace.csv"))):
            if len(files) > 1 and _pid_of_file(mf) != fp:
                continue  # each process's copies go with its own kernel file
            _rocprof_copies(mf, fp, by_pid)
    return by_pid


def _rocprof_part(b: Builder, pid, rows: List[dict]) -> None:
    """One process as a part of the table, with its coverage entry."""
    info = b.info
    mk = [w for w in rows if MARKER_KERNEL in w["name"]]
    k = [w for w in rows if MARKER_KERNEL not in w["name"]]
    names_i = _Intern()
    name_idx = np.array([names_i(w["name"]) for w in k], np.int64)
    start = np.array([w["start"] for w in k], np.int64)
    end = np.array([w["end"] for w in k], np.int64)
    n = len(k)
    steps, step = _marker_steps_of(mk, start, info, pid)
    b.add(
        {"rank": None, "process": f"pid {pid}", "pid": pid},
        n,
        names=names_i.items,
        name_idx=name_idx,
        start=start,
        end=end,
        device=np.array([w.get("agent") or 0 for w in k], np.int64),
        stream=np.array(
            [w.get("stream") if w.get("stream") is not None else (w.get("queue") or 0) for w in k], np.int64
        ),
        kind=np.array([KIND_MEMCPY if w.get("memcpy") else KIND_KERNEL for w in k], np.int8),
        step=step,
        linked=np.zeros(n, bool),
        steps=steps,
        extra=launch_ids(k, ("dispatch_id", "kernel_id", "corr", "queue", "bytes")),
        markers=_seq_markers(rows),
    )
    info["coverage"].append({"process": f"pid {pid}", "kernels": n})


def read_rocprof(src: str) -> Kernels:
    files = (
        sorted(glob.glob(os.path.join(src, "**", "*kernel_trace.csv"), recursive=True)) if os.path.isdir(src) else [src]
    )
    if not files:
        raise Refusal(f"{src}: no *kernel_trace.csv")
    info = {
        "format": "rocprof",
        "source": os.path.abspath(src),
        "profiler": "rocprofv3 --kernel-trace (CSV)",
        "files": [file_digest(p) for p in files],
        "same_clock": True,
        "coverage": [],
        "notes": [],
        "op_tree": False,
        "launches_recorded": False,
    }
    by_pid = _rocprof_rows(files, info)
    b = Builder(info)
    for pid in sorted(by_pid):
        _rocprof_part(b, pid, by_pid[pid])
    info["notes"].append(
        "rocprofv3's kernel trace does not say which call launched a kernel or whether a graph did: "
        "no ops, launch kind unknown"
    )
    return b.build()
