# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Compare a ruppell run with an independent collector's trace of the same work.

The witness is rocprofv3's kernel trace (CSV). The strong form runs both tools
in the same processes (`rocprofv3 --kernel-trace -o %pid% -- python -m ruppell
run ...`): they observe the same dispatches through the same SDK, so kernels
are compared by the SDK's kernel id and every dispatch is matched one to one
by dispatch id. With several processes, each witness file is matched to the
ruppell process directory of the same pid (the file name, or its rows' pids).
For two separate runs the kernels are compared by demangled name instead;
demanglers differ in style, so that form is weaker.
"""

from __future__ import annotations

import csv
import glob
import os
import re
from collections import Counter
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from ruppell.engine import MARKER_KERNEL, Proc, demangle, process_dirs

# The engines a comparison is computed with, as ``compare``'s ``engine`` and a result's "engine" name them.
ENGINE_SQL = "sql"
ENGINE_PYTHON = "python"


def _norm(name: str) -> str:
    return " ".join(name.split())


def _agent(v: Optional[str]) -> Optional[int]:
    """rocprofv3's Agent_Id: a number, or "Agent 2" (ROCm 7.2)."""
    if not v:
        return None
    v = v.strip()
    return int(v.split()[-1], 0) if v.lower().startswith("agent") else int(v, 0)


def _read_csv(path: str) -> Dict:
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        for row in reader:
            rows.append(
                {
                    "name": row.get("Kernel_Name") or row.get("Kernel-Name") or "",
                    "start": int(row.get("Start_Timestamp") or 0),
                    "end": int(row.get("End_Timestamp") or 0),
                    "dispatch_id": int(row["Dispatch_Id"]) if row.get("Dispatch_Id") else None,
                    "kernel_id": int(row["Kernel_Id"]) if row.get("Kernel_Id") else None,
                    "pid": int(row["Pid"]) if row.get("Pid") else None,
                    "queue": int(row["Queue_Id"], 0) if row.get("Queue_Id") else None,
                    # also read by birdeye (ruppell.birdeye.readers)
                    "agent": _agent(row.get("Agent_Id")),
                    "stream": int(row["Stream_Id"], 0) if row.get("Stream_Id") else None,
                    "corr": int(row["Correlation_Id"], 0) if row.get("Correlation_Id") else None,
                }
            )
    return {"path": path, "header": header, "rows": rows}


def _read_rocpd(path: str) -> List[Dict]:
    """rocprofv3's database (rocpd, its default output since ROCm 7.0), one entry per process in the
    form _read_csv gives, through rocpd's views ``kernels`` and ``memory_copies``; each entry's
    ``copies`` in _read_copy_csv's form (the direction from the copy's name, MEMORY_COPY_<DIRECTION>)."""
    import sqlite3

    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        have = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
        ver = (
            [v for (v,) in con.execute("SELECT value FROM rocpd_metadata WHERE tag = 'schema_version'")]
            if "rocpd_metadata" in have
            else []
        )
        by_pid: Dict[int, Dict] = {}

        def entry(pid):
            return by_pid.setdefault(
                pid, {"path": path, "header": [f"rocpd {ver[0] if ver else '?'}"], "pid": pid, "rows": [], "copies": []}
            )

        for pid, name, s, e, disp, kid, queue, agent, stream, corr in con.execute(
            'SELECT pid, name, start, "end", dispatch_id, kernel_id, queue_id, agent_abs_index, stream_id, corr_id '
            "FROM kernels ORDER BY start"
        ):
            entry(pid)["rows"].append(
                {
                    "name": name or "",
                    "start": int(s),
                    "end": int(e),
                    "dispatch_id": disp,
                    "kernel_id": kid,
                    "pid": pid,
                    "queue": queue,
                    "agent": agent,
                    "stream": stream,
                    "corr": corr,
                }
            )
        if "memory_copies" in have:
            for pid, name, s, e, size, corr in con.execute(
                'SELECT pid, name, start, "end", size, corr_id FROM memory_copies ORDER BY start'
            ):
                entry(pid)["copies"].append(
                    {
                        "corr": corr,
                        "start": int(s),
                        "end": int(e),
                        "direction": name or "",  # as the CSV's: MEMORY_COPY_HOST_TO_DEVICE
                        "bytes": int(size) if size is not None else None,
                    }
                )
    finally:
        con.close()
    return [by_pid[p] for p in sorted(by_pid)]


# ---- memory copies and sets (ruppell's copies.bin) -----------------------------------------


def _read_copy_csv(path: str) -> List[dict]:
    """rocprofv3 --memory-copy-trace: <pid>_memory_copy_trace.csv."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            b = (r.get("Bytes") or r.get("Size") or "").strip()
            rows.append(
                {
                    "corr": int(r["Correlation_Id"], 0) if r.get("Correlation_Id") else None,
                    "start": int(r.get("Start_Timestamp") or 0),
                    "end": int(r.get("End_Timestamp") or 0),
                    "direction": r.get("Direction") or "",
                    "bytes": int(b) if b.isdigit() else None,
                }
            )
    return rows


def compare_copies(proc: Proc, wrows: List[dict]) -> Dict:
    """In the same process, through the same SDK: each copy rocprofv3 saw is
    one of ruppell's with the same correlation id, start and end."""
    c = proc.copies
    # rocpd 3.0.1 records every copy's correlation id as 0: then copies match on start and end alone
    by_corr = any(r["corr"] for r in wrows)
    if by_corr:
        mine = Counter(zip(c["corr"].tolist(), c["start"].tolist(), c["end"].tolist()))
        theirs = Counter((r["corr"], r["start"], r["end"]) for r in wrows)
    else:
        mine = Counter(zip(c["start"].tolist(), c["end"].tolist()))
        theirs = Counter((r["start"], r["end"]) for r in wrows)
    matched = sum((mine & theirs).values())
    wb = [r["bytes"] for r in wrows if r["bytes"] is not None]
    return {
        "ruppell": int(len(c)),
        "witness": len(wrows),
        "matched_identical": matched,
        "matched_by": "correlation id, start and end"
        if by_corr
        else "start and end (the witness's copies carry no correlation id)",
        "all_matched": matched == len(c) == len(wrows),
        "bytes_ruppell": int(c["bytes"].sum()) if len(c) else 0,
        "bytes_witness": sum(wb) if wb else None,
    }


def _marker_steps(names: List[str], starts: List[int], ends: List[int]) -> Optional[List[tuple]]:
    """Step intervals from marker kernels alone (the witness knows no step
    ids): markers alternate begin, end in time order. None if they do not."""
    m = [i for i, n in enumerate(names) if MARKER_KERNEL in n]
    m.sort(key=lambda i: starts[i])
    if len(m) % 2:
        return None
    return [(starts[b], ends[e]) for b, e in zip(m[0::2], m[1::2])]


def _pid_of_file(path: str) -> int:
    m = re.findall(r"(\d+)", os.path.basename(path))
    return int(m[0]) if m else -1


def _sampled_steps_check(proc: Proc, wrows: List[dict]) -> Dict:
    """For a run with sampled detail: every dispatch the witness saw on a
    step's queue between that sampled step's begin and end markers must be
    in ruppell's records (turning dispatch tracing on and off loses nothing
    inside a sampled step)."""
    d = proc.d
    ext = d["ext"].astype(np.uint64)
    mk = (ext & np.uint64(1 << 63)) != 0
    code = ext[mk] & ~np.uint64(1 << 63)
    step, kind = (code >> np.uint64(2)).astype(np.int64), (code & np.uint64(3)).astype(np.int64)
    begin, end = {}, {}
    for i, s, k in zip(np.nonzero(mk)[0].tolist(), step.tolist(), kind.tolist()):
        (begin if k == 1 else end)[s] = i
    spans = [
        (int(d["queue_id"][begin[s]]), int(d["start"][begin[s]]), int(d["end"][end[s]]), s) for s in begin if s in end
    ]
    sampled_ids = {s for _, _, _, s in spans}
    ours = np.sort(d["dispatch_id"].astype(np.int64))
    n_in = n_missing = 0
    examples: List[dict] = []
    by_queue: Dict[int, List[tuple]] = {}
    for q, lo, hi, s in spans:
        by_queue.setdefault(q, []).append((lo, hi, s))
    for q in by_queue:
        by_queue[q].sort()
    starts = {q: np.array([x[0] for x in v], dtype=np.int64) for q, v in by_queue.items()}
    for w in wrows:
        q = w.get("queue")
        if q is None or q not in by_queue or w["dispatch_id"] is None:
            continue
        j = int(np.searchsorted(starts[q], w["start"], side="right")) - 1
        # inside the step as the engine counts it: from its begin marker's start to
        # its end marker's end (the next step's begin marker can start a few µs
        # before this step's end marker ends; it belongs to that next step)
        if j < 0 or w["end"] > by_queue[q][j][1]:
            continue
        n_in += 1
        k = int(np.searchsorted(ours, w["dispatch_id"]))
        if k >= len(ours) or ours[k] != w["dispatch_id"]:
            n_missing += 1
            if len(examples) < 12:
                lo, hi, s = by_queue[q][j]
                examples.append(
                    {
                        "kernel": w["name"][:80],
                        "queue": q,
                        "step": s,
                        "dispatch_id": w["dispatch_id"],
                        "ns_after_begin": w["start"] - lo,
                        "ns_before_end": hi - w["end"],
                        "first_of_run": (s - 1) not in sampled_ids,
                        "last_of_run": (s + 1) not in sampled_ids,
                    }
                )
    return {
        "sampled_steps": len(spans),
        "witness_dispatches_in_sampled_steps": n_in,
        "missing_from_ruppell": n_missing,
        "complete": n_missing == 0 and n_in > 0,
        "missing_examples": examples,
    }


def row_order(label: dict, k):
    """The rows' order: by kernel name, then by key, so kernels that share a name (a kernel compiled
    twice: two kernel ids, one name) come in one order whatever the engine."""
    return (str(label.get(k, k)), k if isinstance(k, int) else -1, str(k))


def _sampled_detail(proc: Proc, wrows: List[dict]) -> Tuple[Optional[Dict], List[dict]]:
    """For a run with sampled detail: the check of its sampled steps, and the witness's rows that ruppell
    recorded too, which the rest is compared on. For any other run: None, and the rows as they are."""
    d = proc.d
    sampled = None
    if int(proc.meta.get("detail_toggles") or 0) > 0 and len(d):
        # detail sampling: ruppell recorded the sampled steps' dispatches only;
        # check completeness inside them, then compare on what ruppell recorded
        sampled = _sampled_steps_check(proc, wrows)
        ours = set(d["dispatch_id"].tolist())
        sampled["witness_dispatches_total"] = len(wrows)
        wrows = [w for w in wrows if w["dispatch_id"] in ours]
    return sampled, wrows


class _PerDispatch(NamedTuple):
    """A process's dispatches against the witness's, one to one by dispatch id: how many matched
    (``matched``), how many of those have the witness's start and end (``same_time``) and its kernel id
    (``same_kernel``), the largest difference of a start or an end in ns (``max_dt``), and whether both saw
    the same dispatches of the same kernels, which is a witness in the same process (``in_process``)."""

    matched: int
    same_time: int
    same_kernel: int
    max_dt: int
    in_process: bool


def _per_dispatch(proc: Proc, wrows: List[dict]) -> _PerDispatch:
    """The process's dispatches matched with the witness's rows by dispatch id, and what the matched share."""
    d = proc.d
    have = [w for w in wrows if w["dispatch_id"] is not None]
    matched = same_time = same_kernel = max_dt = 0
    if have and len(d):
        w_id = np.array([w["dispatch_id"] for w in have], dtype=np.int64)
        w_k = np.array([w["kernel_id"] if w["kernel_id"] is not None else -1 for w in have], dtype=np.int64)
        w_s = np.array([w["start"] for w in have], dtype=np.int64)
        w_e = np.array([w["end"] for w in have], dtype=np.int64)
        o = np.argsort(w_id)
        w_id, w_k, w_s, w_e = w_id[o], w_k[o], w_s[o], w_e[o]
        did = d["dispatch_id"].astype(np.int64)
        pos = np.clip(np.searchsorted(w_id, did), 0, len(w_id) - 1)
        hit = w_id[pos] == did
        p = pos[hit]
        dt = np.maximum(
            np.abs(w_s[p] - d["start"][hit].astype(np.int64)), np.abs(w_e[p] - d["end"][hit].astype(np.int64))
        )
        matched = int(hit.sum())
        same_time = int((dt == 0).sum())
        same_kernel = int((w_k[p] == d["kernel_id"][hit].astype(np.int64)).sum())
        max_dt = int(dt.max()) if len(dt) else 0
    in_process = bool(have) and matched == len(d) == len(wrows) and same_kernel == matched
    return _PerDispatch(matched, same_time, same_kernel, max_dt, in_process)


class ByKey(NamedTuple):
    """One process's kernels and the witness's by the key they are compared by. ``mode`` says what the key
    is (the SDK's kernel id, or the demangled name) and ``label`` gives each key's name in the rows. By key:
    how many dispatches ruppell recorded and their GPU time in ns (``oc``, ``ot``), and the witness's
    (``wc``, ``wt``)."""

    mode: str
    label: dict
    oc: Counter
    ot: Counter
    wc: Counter
    wt: Counter


def _by_key(proc: Proc, wrows: List[dict], in_process: bool) -> ByKey:
    """The process's kernels and the witness's rows counted and timed by key: the SDK's kernel id for a
    witness in the same process, else the demangled name."""
    d = proc.d
    if in_process:
        mode = "kernel_id"
        label = {}
        for w in wrows:
            label.setdefault(w["kernel_id"], _norm(w["name"]))
        ours_key = d["kernel_id"].tolist()
        wit_key = [w["kernel_id"] for w in wrows]
    else:
        mode = "demangled name"
        raw = [proc.kernels.get(int(k), f"kernel_{int(k)}") for k in d["kernel_id"]]
        dem = demangle(raw + [w["name"] for w in wrows])
        ours_key = [_norm(dem.get(r, r)) for r in raw]
        wit_key = [_norm(dem.get(w["name"], w["name"])) for w in wrows]
        label = {k: k for k in set(ours_key) | set(wit_key)}
    dur = (d["end"] - d["start"]).tolist()
    oc, ot, wc, wt = Counter(), Counter(), Counter(), Counter()
    for k, t in zip(ours_key, dur):
        oc[k] += 1
        ot[k] += t
    for k, w in zip(wit_key, wrows):
        wc[k] += 1
        wt[k] += w["end"] - w["start"]
    return ByKey(mode, label, oc, ot, wc, wt)


def kernel_row(by: ByKey, k, time_tolerance: float) -> dict:
    """The row of the kernels with key ``k``: their count and GPU time on each side, whether the counts are
    equal, and whether the times' ratio is within the tolerance. Both engines' rows are made here."""
    label, oc, ot, wc, wt = by.label, by.oc, by.ot, by.wc, by.wt
    ratio = (ot[k] / wt[k]) if wt[k] else None
    return {
        "kernel": label.get(k, str(k)),
        "key": k,
        "count_ruppell": oc[k],
        "count_witness": wc[k],
        "counts_equal": oc[k] == wc[k],
        "gpu_time_ns_ruppell": ot[k],
        "gpu_time_ns_witness": wt[k],
        "time_ratio": round(ratio, 4) if ratio is not None else None,
        "time_within_tolerance": ratio is not None and abs(ratio - 1.0) <= time_tolerance,
    }


def compare_proc(proc: Proc, wrows: List[dict], time_tolerance: float) -> Dict:
    """One process's records against the witness's rows of it: the dispatches one to one by dispatch id,
    then the kernels by key, a row each."""
    d = proc.d
    sampled, wrows = _sampled_detail(proc, wrows)
    matched, same_time, same_kernel, max_dt, in_process = _per_dispatch(proc, wrows)
    by = _by_key(proc, wrows, in_process)
    rows = []
    for k in sorted(set(by.oc) | set(by.wc), key=lambda x: row_order(by.label, x)):
        rows.append(kernel_row(by, k, time_tolerance))
    return {
        "process": proc.label,
        "in_process": in_process,
        "compared_by": by.mode,
        "per_dispatch": {
            "ruppell_dispatches": int(len(d)),
            "witness_dispatches": len(wrows),
            "matched_by_dispatch_id": matched,
            "same_kernel_id": same_kernel,
            "identical_start_and_end": same_time,
            "max_timestamp_difference_ns": max_dt,
        },
        "kernels": len(rows),
        "all_counts_equal": all(r["counts_equal"] for r in rows),
        "all_times_within_tolerance": all(r["time_within_tolerance"] for r in rows),
        "sampled_detail": sampled,
        "rows": rows,
    }


def compare(
    run_dir: str, witness_dir: str, time_tolerance: float = 0.03, spread_dir: Optional[str] = None, engine: str = "auto"
) -> Dict:
    """The witness of ``run_dir`` against ``witness_dir``. ``engine``: "sql" compares the two databases
    (witness_sql), "python" the records as read here; "auto" (RUPPELL_WITNESS_ENGINE,
    else sql with DuckDB installed, else python). Both give the same result, field for field."""
    if engine == "auto":
        engine = os.environ.get("RUPPELL_WITNESS_ENGINE") or ENGINE_SQL
        if engine == ENGINE_SQL:
            try:
                from ruppell.db.builder import need

                need()
            except RuntimeError:
                engine = ENGINE_PYTHON
    if engine == ENGINE_SQL:
        from ruppell.validate.witness_sql import compare as compare_sql

        return compare_sql(run_dir, witness_dir, time_tolerance, spread_dir)
    if engine != ENGINE_PYTHON:
        raise ValueError(f"witness engine {engine}: sql, python or auto")
    res = _compare(run_dir, witness_dir, time_tolerance, spread_dir)
    res["engine"] = ENGINE_PYTHON
    return res


class _Witness(NamedTuple):
    """rocprofv3's kernel traces of a run as read: the files (``files``), whether they are its database
    (``rocpd``) and not its CSV, and their entries in _read_csv's form (``wit``), one for each CSV file or
    for each process of a database."""

    files: List[str]
    rocpd: bool
    wit: List[Dict]


class _WitnessCopies(NamedTuple):
    """rocprofv3's memory copies of a run as read: its copy-trace CSV files (``cfiles``) with each file's
    rows (``crows``), or, from a database, each process's copies by its pid (``wcopies``)."""

    cfiles: List[str]
    crows: Dict[str, List[dict]]
    wcopies: Dict[int, List[dict]]


def _read_witness(witness_dir: str) -> _Witness:
    """rocprofv3's kernel traces under ``witness_dir``: its CSV files, or, where there is none, its database."""
    files = sorted(glob.glob(os.path.join(witness_dir, "**", "*kernel_trace.csv"), recursive=True))
    rocpd = False
    if files:
        wit = [_read_csv(f) for f in files]
    else:
        # rocprofv3's database (rocpd), its default output since ROCm 7.0
        from ruppell.birdeye.readers import rocpd_files

        files = rocpd_files(witness_dir) if os.path.isdir(witness_dir) else []
        if not files:
            raise FileNotFoundError(f"no *kernel_trace.csv or rocpd database under {witness_dir}")
        wit = [e for f in files for e in _read_rocpd(f)]
        rocpd = True
    return _Witness(files, rocpd, wit)


def _rows_of_pid(src: _Witness, pid: int) -> List[dict]:
    """The witness's kernel rows of the process ``pid``: its entry's in a database; from CSV, the rows of
    the file named for the pid, or the rows that name the pid in a file whose first row does. Nothing when
    the witness has none."""
    wit, rocpd = src.wit, src.rocpd
    rows = []
    for w in wit:
        if rocpd:
            if w["pid"] == pid:
                rows = w["rows"]
                break
            continue
        if _pid_of_file(w["path"]) == pid:
            rows = w["rows"]
            break
        if w["rows"] and w["rows"][0].get("pid") == pid:
            rows = [r for r in w["rows"] if r.get("pid") == pid]
            break
    return rows


def _pairs(procs: List[Proc], src: _Witness) -> List[tuple]:
    """Each process of the run with the witness's kernel rows of it: the one process with the one entry
    where there is one of each, else by pid, without a process that has no dispatch and no rows."""
    wit = src.wit
    if len(procs) == 1 and len(wit) == 1:
        pairs = [(procs[0], wit[0]["rows"])]
    else:
        pairs = []
        for pr in procs:
            pid = int(pr.meta.get("pid", -1))
            rows = _rows_of_pid(src, pid)
            if len(pr.d) or rows:
                pairs.append((pr, rows))
    return pairs


def _read_witness_copies(witness_dir: str, src: _Witness) -> _WitnessCopies:
    """rocprofv3's memory copies of the run: its copy-trace files under ``witness_dir``, or the database's."""
    wit, rocpd = src.wit, src.rocpd
    # memory copies: rocprofv3 --memory-copy-trace, one file per process (-o %pid%), or the database's
    cfiles = (
        [] if rocpd else sorted(glob.glob(os.path.join(witness_dir, "**", "*memory_copy_trace.csv"), recursive=True))
    )
    crows = {f: _read_copy_csv(f) for f in cfiles}
    wcopies = {w["pid"]: w["copies"] for w in wit} if rocpd else {}
    return _WitnessCopies(cfiles, crows, wcopies)


def _copies_of(pr: Proc, src: _Witness, copies: _WitnessCopies, n_pairs: int) -> Optional[Dict]:
    """The process's copies against the witness's copies of its pid, or against the one witness's where one
    pair of processes is compared (``n_pairs``). None when the process recorded no copies or the witness has
    none for it."""
    wit, rocpd = src.wit, src.rocpd
    cfiles, crows, wcopies = copies
    if rocpd and pr.copies_recorded:
        own = wcopies.get(int(pr.meta.get("pid", -1)))
        if own is None and len(wit) == 1 == n_pairs:
            own = wit[0]["copies"]
        if own:
            return compare_copies(pr, own)
    elif pr.copies_recorded and cfiles:
        own = [f for f in cfiles if _pid_of_file(f) == int(pr.meta.get("pid", -1))]
        if own or len(cfiles) == 1 == n_pairs:
            return compare_copies(pr, crows[own[0] if own else cfiles[0]])
    return None


def _result(src: _Witness, cfiles: List[str], results: List[dict], time_tolerance: float) -> Dict:
    """The comparison's result: what the witness is, its files and columns, each process's result
    (``results``) and what holds for all of them."""
    files, rocpd, wit = src
    return {
        "witness": (
            "rocprofv3 (rocpd)" if rocpd else "rocprofv3 --kernel-trace" + (" --memory-copy-trace" if cfiles else "")
        ),
        "copies_all_matched": (
            all(r["copies"]["all_matched"] for r in results if "copies" in r)
            if any("copies" in r for r in results)
            else None
        ),
        "witness_files": files + cfiles,
        "witness_columns": wit[0]["header"] if wit else [],
        "time_tolerance": time_tolerance,
        "processes": results,
        "in_process": all(r["in_process"] for r in results) if results else False,
        "all_counts_equal": all(r["all_counts_equal"] for r in results) if results else False,
        "all_times_within_tolerance": all(r["all_times_within_tolerance"] for r in results) if results else False,
        # detail sampling: every witness dispatch inside a sampled step is in ruppell's records
        "sampled_steps_complete": (
            all(r["sampled_detail"]["complete"] for r in results if r["sampled_detail"])
            if any(r["sampled_detail"] for r in results)
            else None
        ),
    }


def _compare(run_dir: str, witness_dir: str, time_tolerance: float = 0.03, spread_dir: Optional[str] = None) -> Dict:
    """The comparison from the records and the witness's traces as read here: each process against the
    witness's rows of it, and its copies against the witness's."""
    src = _read_witness(witness_dir)
    procs = [Proc(p) for p in process_dirs(run_dir)]
    results = []
    pairs = _pairs(procs, src)
    copies = _read_witness_copies(witness_dir, src)
    for pr, rows in pairs:
        r = compare_proc(pr, rows, time_tolerance)
        compared = _copies_of(pr, src, copies, len(pairs))
        if compared is not None:
            r["copies"] = compared
        results.append(r)
    return _result(src, copies.cfiles, results, time_tolerance)
