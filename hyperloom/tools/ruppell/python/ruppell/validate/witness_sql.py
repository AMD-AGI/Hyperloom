# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The witness (witness.py) in SQL, over two databases.

Both sides are ruppell databases (ruppell.db): the run's, and the witness's own, built from
rocprofv3's kernel trace (CSV) or its database (rocpd). Since schema 3 they keep
what the witness compares: each dispatch's ids and times (``activities``' dispatch_id, kernel_id,
corr and queue), the step-marker dispatches (``markers``), copies with their correlation ids and
bytes, and each process's pid (``procs``). Each comparison is a join between the two, and the
result is the Python witness's, field for field: ``tests/test_db_offline.py`` checks it on every
case the tests make.

    from ruppell.validate import witness_sql
    res = witness_sql.compare(RUN, WITNESS_DIR)          # or: python -m ruppell witness RUN WITNESS_DIR

Both databases are built on first use and reused while their sources are unchanged, so a witness
of a whole run reads the records once; the run's database serves birdeye and the viewer too.
"""

from __future__ import annotations

import csv
import glob
import os
from collections import Counter
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from ruppell.engine import demangle
from ruppell.validate.witness import _norm, _pid_of_file, row_order
from ruppell.validate.witness import ENGINE_SQL, ByKey, kernel_row

PROC_COLS = ("proc", "rank", "process", "label", "pid", "platform", "dispatches", "copies_recorded", "detail_toggles")


def _esc(path: str) -> str:
    return path.replace("'", "''")


class _Db:
    """A database attached as ``alias``, with its processes (procs)."""

    def __init__(self, con, path: str, alias: str):
        con.execute(f"ATTACH '{_esc(path)}' AS {alias} (READ_ONLY)")
        self.con, self.a, self.path = con, alias, path
        have = {
            r[0]
            for r in con.execute(f"SELECT table_name FROM duckdb_tables() WHERE database_name = '{alias}'").fetchall()
        }
        if not {"procs", "markers"} <= have:
            raise ValueError(f"{path}: a database before schema 3 (no procs, markers); rebuild it")
        self.procs = [
            dict(zip(PROC_COLS, r))
            for r in con.execute(f"SELECT {', '.join(PROC_COLS)} FROM {alias}.procs ORDER BY proc").fetchall()
        ]

    def dispatches(self, p: Optional[dict]) -> str:
        """A process's dispatches as the records hold them: its kernels and its marker dispatches (m: 1),
        with the profiler's ids, times and name; nothing for none."""
        a = self.a
        cols = "m, seq, dispatch_id, kernel_id, queue, s, e, name"
        if p is None:
            return (
                "SELECT * FROM (SELECT 0 AS m, 0::BIGINT AS seq, 0::BIGINT AS dispatch_id, 0::BIGINT AS kernel_id, "
                "0::BIGINT AS queue, 0::BIGINT AS s, 0::BIGINT AS e, ''::VARCHAR AS name) WHERE false"
            )
        parts = [
            f"SELECT 1 AS m, seq, dispatch_id, kernel_id, queue, start_ns AS s, end_ns AS e, name "
            f"FROM {a}.markers WHERE proc = {int(p['proc'])}"
        ]
        if p["rank"] is not None and p["rank"] >= 0:
            parts.insert(
                0,
                f"SELECT 0 AS m, x.seq, x.dispatch_id, x.kernel_id, x.queue, x.start_ns AS s, "
                f"x.end_ns AS e, coalesce(n.name, '') AS name FROM {a}.activities x "
                f"LEFT JOIN {a}.names n ON n.name_id = x.name_id "
                f"WHERE x.rank = {int(p['rank'])} AND x.kind = 0",
            )
        return f"SELECT {cols} FROM (" + " UNION ALL ".join(parts) + ")"

    def copies(self, p: Optional[dict], kinds: str = "1, 2") -> str:
        if p is None or p["rank"] is None or p["rank"] < 0:
            return (
                "SELECT 0::BIGINT AS corr, 0::BIGINT AS s, 0::BIGINT AS e, 0::BIGINT AS bytes, 0 AS kind, "
                "0 AS direction WHERE false"
            )
        return (
            f"SELECT corr, start_ns AS s, end_ns AS e, bytes, kind, direction FROM {self.a}.activities "
            f"WHERE rank = {int(p['rank'])} AND kind IN ({kinds})"
        )


class _Dbs(NamedTuple):
    """The connection a comparison runs on (``con``), with the run's database (``ours``) and the witness's
    (``wit``) attached to it."""

    con: Any
    ours: _Db
    wit: _Db


def _one(con, sql: str):
    return con.execute(sql).fetchall()[0]


def _reg(con, name: str, cols: Dict[str, np.ndarray]) -> None:
    from ruppell.db.builder import need

    _, pa = need()
    con.register(
        name, pa.table({k: pa.array(v.tolist(), pa.string()) if v.dtype == object else v for k, v in cols.items()})
    )


def _sampled_steps_check(con, ours: _Db, p: dict) -> Dict:
    """witness._sampled_steps_check: every witness dispatch on a sampled step's queue between its begin
    and end markers is in ruppell's records. ``_o``: ours; ``_w0``: the witness's, unfiltered."""
    begin, end = {}, {}
    rows = con.execute(
        f"SELECT seq, code, queue, start_ns, end_ns FROM {ours.a}.markers "
        f"WHERE proc = {int(p['proc'])} AND code >= 0 ORDER BY seq"
    ).fetchall()
    for seq, code, q, s0, e0 in rows:
        (begin if (code & 3) == 1 else end)[code >> 2] = (q, s0, e0)
    spans = [(begin[s][0], begin[s][1], end[s][2], s) for s in begin if s in end]
    sampled_ids = {s for _, _, _, s in spans}
    _reg(con, "_sp", {k: np.array([x[i] for x in spans], np.int64) for i, k in enumerate(("q", "lo", "hi", "st"))})
    # the latest span on the row's queue that begins at or before it, as witness.py's searchsorted
    con.execute("""CREATE OR REPLACE TEMP VIEW _in AS
        SELECT w.m, w.seq, w.dispatch_id, w.queue, w.s, w.e, w.name, sp.lo, sp.hi, sp.st
        FROM (SELECT * FROM _w0 WHERE queue >= 0 AND dispatch_id >= 0) w
        ASOF JOIN (SELECT * FROM _sp ORDER BY lo, hi, st) sp ON w.queue = sp.q AND w.s >= sp.lo
        WHERE w.e <= sp.hi""")
    n_in, n_missing = _one(
        con, "SELECT count(*), count(*) FILTER (WHERE dispatch_id NOT IN (SELECT dispatch_id FROM _o)) FROM _in"
    )
    examples = [
        {
            "kernel": (name or "")[:80],
            "queue": int(q),
            "step": int(st),
            "dispatch_id": int(did),
            "ns_after_begin": int(s - lo),
            "ns_before_end": int(hi - e),
            "first_of_run": (st - 1) not in sampled_ids,
            "last_of_run": (st + 1) not in sampled_ids,
        }
        for name, q, st, did, s, lo, hi, e in con.execute(
            "SELECT name, queue, st, dispatch_id, s, lo, hi, e FROM _in "
            "WHERE dispatch_id NOT IN (SELECT dispatch_id FROM _o) ORDER BY m, seq LIMIT 12"
        ).fetchall()
    ]
    con.unregister("_sp")
    return {
        "sampled_steps": len(spans),
        "witness_dispatches_in_sampled_steps": int(n_in),
        "missing_from_ruppell": int(n_missing),
        "complete": n_missing == 0 and n_in > 0,
        "missing_examples": examples,
    }


def _demangled_keys(con) -> None:
    """``_dm``: every name of ``_o`` and ``_w``, demangled and whitespace-normalized (witness.py's key)."""
    names = [r[0] for r in con.execute("SELECT DISTINCT name FROM _o UNION SELECT DISTINCT name FROM _w").fetchall()]
    dem = demangle(names) if names else {}
    _reg(con, "_dm", {"name": np.array(names, object), "k": np.array([_norm(dem.get(n, n)) for n in names], object)})


def _dispatch_views(dbs: _Dbs, p: dict, wp: Optional[dict]) -> Tuple[int, Optional[Dict]]:
    """The views a process's comparison reads: ``_o``, ours; ``_w0``, the witness's, unfiltered; ``_w``, the
    witness's as compared, which with sampled detail is what ruppell recorded too. Returns how many
    dispatches ours has and, for a run with sampled detail, the check of its sampled steps."""
    con, ours, wit = dbs
    con.execute(f"CREATE OR REPLACE TEMP VIEW _o AS {ours.dispatches(p)}")
    con.execute(f"CREATE OR REPLACE TEMP VIEW _w0 AS {wit.dispatches(wp)}")
    n_d = _one(con, "SELECT count(*) FROM _o")[0]
    sampled = None
    con.execute("CREATE OR REPLACE TEMP VIEW _w AS SELECT * FROM _w0")
    if int(p.get("detail_toggles") or 0) > 0 and n_d:
        # detail sampling: completeness inside the sampled steps, then the rest on what ruppell recorded
        sampled = _sampled_steps_check(con, ours, p)
        sampled["witness_dispatches_total"] = _one(con, "SELECT count(*) FROM _w0")[0]
        con.execute(
            "CREATE OR REPLACE TEMP VIEW _w AS SELECT * FROM _w0 "
            "WHERE dispatch_id >= 0 AND dispatch_id IN (SELECT dispatch_id FROM _o)"
        )
    return n_d, sampled


class _Joined(NamedTuple):
    """A process's dispatches joined with the witness's by dispatch id: how many dispatches the witness has
    (``n_w``), how many matched (``matched``), how many of those have the witness's start and end
    (``same_time``) and its kernel id (``same_kernel``), the largest difference of a start or an end in ns
    (``max_dt``), and whether both saw the same dispatches of the same kernels, which is a witness in the
    same process (``in_process``)."""

    n_w: int
    matched: int
    same_time: int
    same_kernel: int
    max_dt: int
    in_process: bool


def _joined(con, n_d: int) -> _Joined:
    """Ours (``_o``, ``n_d`` dispatches) joined with the witness's (``_w``) by dispatch id, and what the
    matched share."""
    n_w, n_have = _one(con, "SELECT count(*), count(*) FILTER (WHERE dispatch_id >= 0) FROM _w")
    matched = same_time = same_kernel = max_dt = 0
    if n_have and n_d:
        matched, same_time, same_kernel, max_dt = _one(
            con,
            """
            SELECT count(*), count(*) FILTER (WHERE dt = 0), count(*) FILTER (WHERE wk = ok), coalesce(max(dt), 0)
            FROM (SELECT greatest(abs(h.s - o.s), abs(h.e - o.e)) AS dt, h.kernel_id AS wk, o.kernel_id AS ok
                  FROM _o o JOIN (SELECT dispatch_id, arg_min(kernel_id, seq) AS kernel_id, arg_min(s, seq) AS s,
                                         arg_min(e, seq) AS e FROM _w WHERE dispatch_id >= 0 GROUP BY dispatch_id) h
                  ON h.dispatch_id = o.dispatch_id)""",
        )
    in_process = bool(n_have) and matched == n_d == n_w and same_kernel == matched
    return _Joined(n_w, matched, same_time, same_kernel, max_dt, in_process)


def _by_key(con, in_process: bool) -> ByKey:
    """Ours (``_o``) and the witness's (``_w``) counted and timed by key: the SDK's kernel id for a witness
    in the same process, else the demangled name."""
    if in_process:
        mode = "kernel_id"
        label = {
            int(k): _norm(n)
            for k, n in con.execute("SELECT kernel_id, arg_min(name, seq) FROM _w GROUP BY kernel_id").fetchall()
        }
        oq, wq = "SELECT kernel_id AS k, e - s AS d FROM _o", "SELECT kernel_id AS k, e - s AS d FROM _w"
    else:
        mode = "demangled name"
        _demangled_keys(con)
        oq = "SELECT dm.k, o.e - o.s AS d FROM _o o JOIN _dm dm ON dm.name = o.name"
        wq = "SELECT dm.k, w.e - w.s AS d FROM _w w JOIN _dm dm ON dm.name = w.name"
    oc, ot, wc, wt = Counter(), Counter(), Counter(), Counter()
    for side, (c, t) in ((oq, (oc, ot)), (wq, (wc, wt))):
        for k, n, tot in con.execute(f"SELECT k, count(*), sum(d) FROM ({side}) GROUP BY k").fetchall():
            k = int(k) if in_process else k
            c[k] = int(n)
            t[k] = int(tot)
    if not in_process:
        label = {k: k for k in set(oc) | set(wc)}
        con.unregister("_dm")
    return ByKey(mode, label, oc, ot, wc, wt)


def compare_proc(dbs: _Dbs, p: dict, wp: Optional[dict], time_tolerance: float) -> Dict:
    """witness.compare_proc over the databases: process ``p`` of the run against ``wp`` of the witness."""
    con = dbs.con
    n_d, sampled = _dispatch_views(dbs, p, wp)
    n_w, matched, same_time, same_kernel, max_dt, in_process = _joined(con, n_d)
    by = _by_key(con, in_process)
    rows = []
    for k in sorted(set(by.oc) | set(by.wc), key=lambda x: row_order(by.label, x)):
        rows.append(kernel_row(by, k, time_tolerance))
    return {
        "process": p["label"],
        "in_process": in_process,
        "compared_by": by.mode,
        "per_dispatch": {
            "ruppell_dispatches": int(n_d),
            "witness_dispatches": int(n_w),
            "matched_by_dispatch_id": int(matched),
            "same_kernel_id": int(same_kernel),
            "identical_start_and_end": int(same_time),
            "max_timestamp_difference_ns": int(max_dt),
        },
        "kernels": len(rows),
        "all_counts_equal": all(r["counts_equal"] for r in rows),
        "all_times_within_tolerance": all(r["time_within_tolerance"] for r in rows),
        "sampled_detail": sampled,
        "rows": rows,
    }


def compare_copies(con, ours: _Db, p: dict, theirs_sql: str) -> Dict:
    """witness.compare_copies: each copy the witness saw is one of ruppell's with the same correlation
    id, start and end (start and end alone when the witness's copies carry no correlation id)."""
    con.execute(f"CREATE OR REPLACE TEMP VIEW _oc AS {ours.copies(p)}")
    con.execute(f"CREATE OR REPLACE TEMP VIEW _wc AS {theirs_sql}")
    by_corr = bool(_one(con, "SELECT count(*) FILTER (WHERE corr > 0) FROM _wc")[0])
    key = "corr, s, e" if by_corr else "s, e"
    matched = _one(
        con,
        f"""SELECT coalesce(sum(least(a.n, b.n)), 0) FROM
        (SELECT {key}, count(*) AS n FROM _oc GROUP BY ALL) a JOIN (SELECT {key}, count(*) AS n FROM _wc GROUP BY ALL) b
        USING ({key})""",
    )[0]
    n_o, b_o = _one(con, "SELECT count(*), coalesce(sum(bytes), 0) FROM _oc")
    n_w, b_w, have_b = _one(
        con, "SELECT count(*), sum(bytes) FILTER (WHERE bytes >= 0), count(*) FILTER (WHERE bytes >= 0) FROM _wc"
    )
    return {
        "ruppell": int(n_o),
        "witness": int(n_w),
        "matched_identical": int(matched),
        "matched_by": "correlation id, start and end"
        if by_corr
        else "start and end (the witness's copies carry no correlation id)",
        "all_matched": matched == n_o == n_w,
        "bytes_ruppell": int(b_o),
        "bytes_witness": int(b_w) if have_b else None,
    }


def _rocpd_header(path: str) -> List[str]:
    import sqlite3

    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        have = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
        ver = (
            [v for (v,) in con.execute("SELECT value FROM rocpd_metadata WHERE tag = 'schema_version'")]
            if "rocpd_metadata" in have
            else []
        )
    finally:
        con.close()
    return [f"rocpd {ver[0] if ver else '?'}"]


def compare(
    run_dir: str,
    witness_dir: str,
    time_tolerance: float = 0.03,
    spread_dir: Optional[str] = None,
    jobs: Optional[int] = None,
) -> Dict:
    """witness.compare over the databases of the run and of its witness (each built if missing or stale)."""
    from ruppell import db
    from ruppell.birdeye.readers import rocpd_files
    from ruppell.db.builder import need

    duckdb, _ = need()
    files = sorted(glob.glob(os.path.join(witness_dir, "**", "*kernel_trace.csv"), recursive=True))
    if files:
        fmt, wsrc = "rocprof", witness_dir
    else:
        files = rocpd_files(witness_dir) if os.path.isdir(witness_dir) else []
        if not files:
            raise FileNotFoundError(f"no *kernel_trace.csv or rocpd database under {witness_dir}")
        fmt, wsrc = "rocpd", witness_dir
    rpath, _ = db.ensure(run_dir, "ruppell", jobs=jobs)
    wpath, _ = db.ensure(wsrc, fmt)
    con = duckdb.connect()
    try:
        ours, wit = _Db(con, rpath, "r"), _Db(con, wpath, "w")
        res = _compare_rocm(_Dbs(con, ours, wit), fmt, witness_dir, files, time_tolerance)
    finally:
        con.close()
    res["engine"] = ENGINE_SQL
    res["databases"] = {"run": rpath, "witness": wpath}
    return res


class _Source(NamedTuple):
    """What a rocprofv3 witness's database was built from, as its comparison needs it: whether that is
    rocprofv3's own database (``rocpd``) and not its CSV, the kernel traces' files (``files``), the copy
    traces' CSV files (``cfiles``; none with a database), and the witness's first process of each pid
    (``by_pid``)."""

    rocpd: bool
    files: List[str]
    cfiles: List[str]
    by_pid: dict


def _pairs(dbs: _Dbs, by_pid: dict, n_wit: int) -> List[tuple]:
    """Each process of the run with the witness's process of it: the one with the one where there is one of
    each (``n_wit``: the witness's entries), else by pid, without a process that has no dispatch on either
    side. The witness's process is None when it has no dispatch."""
    con, ours, wit = dbs
    pairs = []
    if len(ours.procs) == 1 and n_wit == 1:
        pairs = [(ours.procs[0], wit.procs[0] if wit.procs else None)]
    else:
        for p in ours.procs:
            wp = by_pid.get(p["pid"]) if p["pid"] is not None else None
            n_w = _one(con, f"SELECT count(*) FROM ({wit.dispatches(wp)})")[0] if wp else 0
            if p["dispatches"] or n_w:
                pairs.append((p, wp if n_w else None))
    return pairs


def _copies_of(dbs: _Dbs, p: dict, src: _Source, n_pairs: int) -> Optional[Dict]:
    """Process ``p``'s copies against the witness's copies of its pid, or against the one witness's where
    one pair of processes is compared (``n_pairs``). None when the witness has none for it."""
    con, ours, wit = dbs
    rocpd, cfiles, by_pid = src.rocpd, src.cfiles, src.by_pid
    # the witness's copies of this pid, or the one witness's when there is one (witness.py's rules)
    own = by_pid.get(p["pid"]) if p["pid"] is not None else None
    n_own = _one(con, f"SELECT count(*) FROM ({wit.copies(own, '1')})")[0] if own else 0
    if rocpd:
        if own is None and len(wit.procs) == 1 == n_pairs:
            own, n_own = wit.procs[0], _one(con, f"SELECT count(*) FROM ({wit.copies(wit.procs[0], '1')})")[0]
        if n_own:
            return compare_copies(con, ours, p, wit.copies(own, "1"))
    elif cfiles:
        mine = [f for f in cfiles if _pid_of_file(f) == (p["pid"] if p["pid"] is not None else -1)]
        if mine or len(cfiles) == 1 == n_pairs:
            if not mine:  # the one copy file, whichever process its rows name
                own = next((q for q in wit.procs if _one(con, f"SELECT count(*) FROM ({wit.copies(q, '1')})")[0]), own)
            return compare_copies(con, ours, p, wit.copies(own, "1"))
    return None


def _columns(rocpd: bool, files: List[str]) -> List[str]:
    """The witness's columns as the result has them: a database's schema version, or the header of the first
    kernel-trace CSV."""
    if rocpd:
        header = _rocpd_header(files[0]) if files else []
    else:
        with open(files[0], newline="") as f:
            header = next(csv.reader(f), [])
    return header


def _result(src: _Source, header: List[str], results: List[dict], time_tolerance: float) -> Dict:
    """The result of a comparison with rocprofv3, as witness.py's: what the witness is, its files and
    columns (``header``), each process's result (``results``) and what holds for all of them."""
    rocpd, files, cfiles = src.rocpd, src.files, src.cfiles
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
        "witness_columns": header,
        "time_tolerance": time_tolerance,
        "processes": results,
        "in_process": all(r["in_process"] for r in results) if results else False,
        "all_counts_equal": all(r["all_counts_equal"] for r in results) if results else False,
        "all_times_within_tolerance": all(r["all_times_within_tolerance"] for r in results) if results else False,
        "sampled_steps_complete": (
            all(r["sampled_detail"]["complete"] for r in results if r["sampled_detail"])
            if any(r["sampled_detail"] for r in results)
            else None
        ),
    }


def _compare_rocm(dbs: _Dbs, fmt: str, witness_dir: str, files: List[str], time_tolerance: float):
    """The comparison with rocprofv3 over the two databases (``dbs``): each process against the witness's
    process of it, and its copies against the witness's."""
    wit = dbs.wit
    rocpd = fmt == "rocpd"
    by_pid = {}
    for q in wit.procs:
        by_pid.setdefault(q["pid"], q)
    n_wit = len(wit.procs) if rocpd else len(files)  # witness.py's entries: per process, or per file
    pairs = _pairs(dbs, by_pid, n_wit)
    cfiles = (
        [] if rocpd else sorted(glob.glob(os.path.join(witness_dir, "**", "*memory_copy_trace.csv"), recursive=True))
    )
    src = _Source(rocpd, files, cfiles, by_pid)
    results = []
    for p, wp in pairs:
        r = compare_proc(dbs, p, wp, time_tolerance)
        if p["copies_recorded"]:
            compared = _copies_of(dbs, p, src, len(pairs))
            if compared is not None:
                r["copies"] = compared
        results.append(r)
    header = _columns(rocpd, files)
    return _result(src, header, results, time_tolerance)
