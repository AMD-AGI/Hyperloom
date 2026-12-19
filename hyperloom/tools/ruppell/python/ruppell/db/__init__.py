# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""ruppell's run database: a source's normalized activity table, its dictionaries,
steps and provenance in one DuckDB file, built on first use and reused while the source is unchanged.

    python -m ruppell db SRC [--format F] [--jobs N] [--force] [--db PATH]
    python -m ruppell sql SRC [SRC ...] -e "SELECT ..." [--steps A:B] [--format table|csv|json|md]

    from ruppell import db
    con = db.connect(SRC, steps=(a, b))    # a DuckDB connection with the views below
    t = db.load(SRC)                       # birdeye's normalized table (readers.Kernels), from the database

SRC is anything birdeye reads: a ruppell run directory, its Chrome trace, a PyTorch profiler
trace, a rocprofv3 kernel trace. The database is ``RUN/ruppell.duckdb`` for a
directory and ``FILE.duckdb`` for a file; ``RUPPELL_DB_DIR`` puts them elsewhere, and a source in a
directory you cannot write to gets one under ``~/.cache/ruppell/db``. It is rebuilt when the
source's files change (size or time), when the schema changes, when ruppell's analysis code does, or when a
switch the analysis reads does (``builder.analysis_switch_names``).

Tables (times are int64 ns in the source's time base; ``*_id`` index the dictionaries, -1 none):

| table | one row per | columns |
| --- | --- | --- |
| ``activities`` | GPU activity | seq (birdeye's row order), rank, device, stream, name_id, start_ns, end_ns, kind (0 kernel, 1 memcpy, 2 memset), step (-1 none), scope_id, op_id, sig_id, inst (op invocation), launch (0 unknown, 1 eager, 2 graph), linked, coll_id |
| ``steps`` | traced step of a rank: one whose two marker kernels were recorded | seq, rank, step, start_ns, end_ns (GPU), kind_id, kind, fields (JSON) |
| ``all_steps`` | step a rank recorded, traced or not (schema 5) | rank, step, kind_id, kind, phase, host_begin_ns, host_end_ns (when the step began and ended on the host, on the rank's own clock, the one its GPU times are on; NULL: not recorded), traced (it is in ``steps``), fields (JSON). A run recorded with detail sampling has more of these than of ``steps``; a source that knows only the steps it has kernels for has the same |
| ``classes`` | (name, op, scope) that occurs (schema 6) | name_id, op_id, scope_id, category (ruppell.classify: the name's, and where it gives no hint, the op's and the module's; the views' ``category``) |
| ``names``, ``ops``, ``scopes``, ``sigs``, ``colls`` | dictionary entry | names: name, short_name, category (the name's alone); sigs: dims, types (JSON); colls: the call's op, backend, dtype, numel, bytes, world, algo, proto, channels |
| ``ranks`` | process | rank, label, rank_number, process, pid, info (JSON) |
| ``meta`` | key | schema_version, fingerprint, code_digest, format, source, built_at, build_s, rows, t0_ns, info (birdeye's provenance, JSON), ... |

A ruppell run's database also has (schema 2; other sources leave them empty and the columns -1):

| table | one row per | columns |
| --- | --- | --- |
| ``activities``, more columns | GPU activity | corr, dispatch_id, graph (``graphs``' row; -1 eager), replay, node, grid_x/y/z, block_x/y/z; a copy's bytes and direction |
| ``graphs`` | graph the analysis joined | rank, graph, key, joined, info (JSON) |
| ``api``, ``api_ops`` | runtime API call (every one); its operation's name | rank, thread, corr, ext, start_ns, end_ns, kind, op; (rank, op, name) |
| ``cpu_ops``, ``cpu_op_sigs`` | CPU op tree record (RUPPELL_CPU_OPS); an aten op's signature | rank, thread, start_ns, end_ns, id, kind (1 aten op, 2 scope, 3 autograd sequence), depth; (rank, id, name, dims, types) |
| ``ranges``, ``range_names`` | NVTX or ROCTX range (RUPPELL_NVTX) | rank, thread, end_thread, start_ns, end_ns, name_id, payload, kind (1 push, 2 start, 3 mark), depth; (rank, id, domain, text) |
| ``clock`` | clock pair (one a second) | rank, sdk_before_ns, sdk_after_ns, realtime_ns, monotonic_ns |

Schema 3 keeps what the witness (``ruppell.validate.witness_sql``) reads, for a
ruppell run and rocprofv3's traces alike (its CSV and its database):

| table | one row per | columns |
| --- | --- | --- |
| ``activities``, more columns | GPU activity | kernel_id (the SDK's), queue; and from rocprofv3 too, its dispatch, kernel and correlation ids, a copy's bytes |
| ``procs`` | process (a ruppell run's every one, working or not; another source's ranks) | proc, rank (-1: ran no kernels), process, label, pid, platform, dispatches, copies_recorded, detail_toggles |
| ``markers`` | step-marker dispatch, which ``activities`` leaves out | proc, seq (its place among the process's dispatches), start_ns, end_ns, dispatch_id, kernel_id, corr, queue, code (ruppell's: 4 × step + 1 for a begin, + 2 for an end; -1 none), name |

Schema 7 keeps each process's own result, as its worker computed it from the process's analysis, which
``ruppell check`` and ``ruppell census`` assemble a run from (``read_parts``; ``meta``'s ``parts`` is 1 when the
database has them, and a database built in slices has none):

| table | one row per | columns |
| --- | --- | --- |
| ``proc_parts`` | process, every one | proc, label, report (JSON: validate.report.part), census (JSON: census.part's own values and scope table, and ``summary``, census.process_summary; NULL for a process with no step) |
| ``census_steps`` | timed step of a process | proc, seq, step, start_ns, period_ns, busy_ns, kernel_ns, attributed_ns, copy_ns, copy_bytes, copies, layer_ns, outside, by_op_ns (JSON), fields (JSON) |
| ``census_scopes`` | (step, scope) of a process with GPU time | proc, seq, step, scope (the process's own scope id), gpu_ns |
| ``census_load`` | engine step a process recorded, traced or not | proc, seq, host_begin_ns, step, running (JSON), held, prefill, host_end_ns, kind (JSON), traced, step_rows (JSON), untimed |

Schema 9 keeps a process's hardware-counter records (gray-parrot; docs/gray-parrot/records.md), as they are
in its files, under its rank. A run recorded without counters has the tables, empty:

| table | one row per | columns |
| --- | --- | --- |
| ``counter_values`` | counter value of a counted dispatch (counters.bin; a dispatch's value can be split over records: sum them) | rank, dispatch_id (the record's key0: ``activities.dispatch_id`` on ROCm, the platform that counts per dispatch), key1, seq, agent, step (the step the tool counted in), grp, counter, value |
| ``device_samples`` | reading of a device counter (device_counters.bin) | rank, t0_ns, t1_ns (the interval read, on the rank's GPU clock), agent, step (0: a periodic sample; else the counter step read whole), grp, counter, value |
| ``counter_names`` | counter of a group (counters.tsv) | rank, grp, counter (its number; a counter that several groups hold keeps one), name (NAME[xcc=i] for a counter split by XCC), set_name, kind, source, reduce, unit |
| ``counter_meta`` | process with counters | rank, meta (JSON: meta.json's ``counters``: the arch, the scope, the device service's group, agents and rate) |

Views, beside the tables: ``kernels`` and ``copies`` (activities with names, ops and scopes joined,
``dur_ns``, launch as text), ``activities`` and ``steps`` with ``dur_ns`` and ``period_ns``,
``all_steps`` with ``host_ns``, and ``api``, ``cpu_ops`` and ``ranges`` with their names and ``dur_ns``.
With ``steps=(a, b)`` every view holds only steps a..b; API calls, ops, ranges and device samples, which
have no step of their own, those starting inside the window's steps' GPU span on their rank. The views
``counter_values`` and ``device_samples`` carry each counter's ``name``.
"""

from __future__ import annotations

import hashlib
import dataclasses
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ruppell.db.builder import (  # noqa: F401
    RUPPELL,
    SCHEMA_VERSION,
    build,
    limits,
    lock,
    need,
    stale_reason,
    wanted,
)
from ruppell.refusal import Refusal

DB_SUFFIX = ".duckdb"
DB_FILE = "ruppell.duckdb"
AUTO = "auto"  # the format that is told from the source
# tables a reader asks a database for by their names: one of an older schema lacks them
PROC_PARTS = "proc_parts"
ALL_STEPS = "all_steps"
PROCS = "procs"
#: a schema's name as connect takes it: the name is written into the SQL that makes the schema and its views
SCHEMA_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def db_path(src: str, db: Optional[str] = None) -> str:
    """Where ``src``'s database lives."""
    if db:
        return db
    src = os.path.abspath(src.rstrip("/\\"))
    digest = hashlib.sha1(src.encode(), usedforsecurity=False).hexdigest()  # a file's name, no secret
    tag = digest[:16] + "-" + os.path.basename(src) + DB_SUFFIX
    if os.environ.get("RUPPELL_DB_DIR"):
        return os.path.join(os.environ["RUPPELL_DB_DIR"], tag)
    p = os.path.join(src, DB_FILE) if os.path.isdir(src) else src + DB_SUFFIX
    if os.path.exists(p) or os.access(os.path.dirname(p), os.W_OK):
        return p
    return os.path.join(os.path.expanduser("~"), ".cache", "ruppell", "db", tag)


def detect(src: str, fmt: str = AUTO) -> str:
    from ruppell.birdeye.readers import detect as _detect

    return _detect(src) if fmt == AUTO else fmt


@dataclasses.dataclass(frozen=True)
class EnsureOptions:
    """What ensure may be asked beside the source and its format: its keywords, each with the default it
    had. ``jobs``: workers at once when a ruppell run's database is built; ``force``: build it again though
    it is current; ``db``: the database's path, where it is not the source's own; ``wait_s``: how long to
    wait for another build's lock; ``quiet``: say nothing on stderr."""

    jobs: Optional[int] = None
    force: bool = False
    db: Optional[str] = None
    wait_s: float = 4 * 3600
    quiet: bool = False


def ensure(src: str, fmt: str = AUTO, **asked) -> Tuple[str, bool]:
    """The path of ``src``'s current database, built if it is missing or stale; and whether this
    call built it. A database file (``*.duckdb``) is a source of its own, used as it is: one
    copied off the node that holds its records, for example."""
    path, built, _ = _ensure(src, fmt, EnsureOptions(**asked))
    return path, built


def ensure_view(src: str, view: str, **asked):
    """``ensure`` for the viewer's index (ruppell.view.index) of a ruppell run: when the database is
    built here, its workers also write each process's index columns under ``view``, and their parts
    come back (the index then needs no engine pass of its own); else None. (path, built, parts)."""
    if "force" in asked:  # the index is of the database as it is: ensure_view never took it
        raise TypeError("ensure_view() got an unexpected keyword argument 'force'")
    return _ensure(src, RUPPELL, EnsureOptions(**asked), view=view)


def _ensure(src, fmt, o: EnsureOptions, view=None):
    jobs, force, db, wait_s, quiet = o.jobs, o.force, o.db, o.wait_s, o.quiet
    if src.lower().endswith(DB_SUFFIX) and os.path.isfile(src) and not force:
        return src, False, None
    fmt = detect(src, fmt)
    path = db_path(src, db)
    want = wanted(src, fmt)
    why = "forced" if force else stale_reason(path, want)
    if why is None:
        return path, False, None
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lk = lock(path, wait_s)
    try:
        if not force and stale_reason(path, want) is None:  # another process built it meanwhile
            return path, False, None
        if not quiet:
            print(f"ruppell db: building {path} ({why})", file=sys.stderr)
        parts = [] if view and fmt == RUPPELL else None
        build(src, fmt, path, jobs=jobs, quiet=quiet, view=view if parts is not None else None, view_out=parts)
        return path, True, parts
    finally:
        import shutil

        shutil.rmtree(lk, ignore_errors=True)


def _has_table(con, cat: str, table: str) -> bool:
    return bool(
        con.execute(
            f"SELECT count(*) FROM duckdb_tables() WHERE database_name = '{cat}' AND table_name = '{table}'"
        ).fetchall()[0][0]
    )


def _catalog(con) -> str:
    """The catalog of the database a connection was opened on."""
    return con.execute("SELECT current_database()").fetchall()[0][0]


def read_all_steps(con, cat: str, where: str = "") -> dict:
    """A database's every recorded step as birdeye holds them (readers.ALL_STEP_COLS), in the order of
    rank and step id; ``where``: a WHERE clause over all_steps' columns. None for a database from before
    schema 5 (a file used as it is), which has no such table: its steps are all it knows."""
    from ruppell.birdeye.readers import ALL_STEP_COLS

    if not _has_table(con, cat, ALL_STEPS):
        return None
    r = con.execute(
        f"SELECT rank, step, kind_id AS kind, coalesce(phase = 'engine', FALSE) AS engine, "
        f"coalesce(host_begin_ns, -1) AS host_begin, coalesce(host_end_ns, -1) AS host_end, traced "
        f'FROM "{cat}".all_steps {where} ORDER BY rank, step'
    ).fetchnumpy()
    return {k: np.asarray(r[k]).astype(dt) for k, dt in ALL_STEP_COLS.items()}


def read_parts(con, cat: str) -> Optional[Tuple[list, list]]:
    """A database's processes' parts, in the processes' order: each one's side of the run's report
    (validate.report.part) and its census part (census.part; None for a process with none), as their worker
    computed them. None for a database that holds no parts: one from before schema 7, one of a source that
    is not a ruppell run, or one built in slices (a process analysed in slices has no report of its own)."""
    if not _has_table(con, cat, PROC_PARTS):
        return None
    rows = con.execute(f'SELECT proc, report, census FROM "{cat}".proc_parts ORDER BY proc').fetchall()
    if not rows:
        return None
    reports, parts = [], []
    for proc, report, census_json in rows:
        reports.append(json.loads(report))
        if census_json is None:
            parts.append(None)
            continue
        part = json.loads(census_json)
        part.pop("summary", None)  # the process's entry in the census summary: read_summaries reads it
        s = con.execute(
            f"SELECT step, start_ns, period_ns, busy_ns, kernel_ns, attributed_ns, copy_ns, copy_bytes, "
            f'copies, by_op_ns, layer_ns, outside, fields FROM "{cat}".census_steps WHERE proc = {proc} '
            f"ORDER BY seq"
        ).fetchall()
        part["steps"] = [
            {
                "step": r[0],
                "start_ns": r[1],
                "period_ns": r[2],
                "busy_ns": r[3],
                "kernel_ns": r[4],
                "attributed_ns": r[5],
                "copy_ns": r[6],
                "copy_bytes": r[7],
                "copies": r[8],
                "by_op_ns": json.loads(r[9]),
                "layer_ns": r[10],
                "side_stream_kernels_outside_step": r[11],
                "fields": json.loads(r[12]),
            }
            for r in s
        ]
        sc = con.execute(
            f'SELECT step, scope, gpu_ns FROM "{cat}".census_scopes WHERE proc = {proc} ORDER BY seq'
        ).fetchnumpy()
        part["scopes"] = {k: np.asarray(sc[k]).astype(np.int64) for k in ("step", "scope", "gpu_ns")}
        part["load"] = read_load(con, cat, proc)
        parts.append(part)
    return reports, parts


def read_load(con, cat: str, proc: int) -> List[tuple]:
    """A process's load as its census part holds it (census.part's ``load``): a tuple an engine step, in the
    order of the steps' begins on the host."""
    return [
        (r[0], r[1], json.loads(r[2]), r[3], r[4], r[5], json.loads(r[6]), r[7], json.loads(r[8]), r[9])
        for r in con.execute(
            f"SELECT host_begin_ns, step, running, held, prefill, host_end_ns, kind, traced, step_rows, untimed "
            f'FROM "{cat}".census_load WHERE proc = {int(proc)} ORDER BY seq'
        ).fetchall()
    ]


def rank_context(con, cat: str, rank: int) -> dict:
    """What the process that is rank ``rank`` recorded of the run in its context (the model, the ranks, the
    detail rule its adapter applied), as its side of the report has it. Empty for a database with no parts,
    and for a process that recorded none."""
    if not _has_table(con, cat, PROC_PARTS) or not _has_table(con, cat, PROCS):
        return {}
    for (report,) in con.execute(
        f'SELECT pp.report FROM "{cat}".proc_parts pp JOIN "{cat}".procs p ON p.proc = pp.proc '
        f"WHERE p.rank = {int(rank)} ORDER BY p.proc"
    ).fetchall():
        ctx = ((json.loads(report) if report else {}).get("report") or {}).get("context")
        if isinstance(ctx, dict) and ctx:
            return ctx
    return {}


def rank_load(con, cat: str, rank: int) -> List[tuple]:
    """The load of the process that is rank ``rank`` (its index in the database's ``ranks``): ``read_load`` of
    it. Empty for a database with no parts, and for a rank with no engine step."""
    if not _has_table(con, cat, "census_load") or not _has_table(con, cat, PROCS):
        return []
    for (proc,) in con.execute(f'SELECT proc FROM "{cat}".procs WHERE rank = {int(rank)} ORDER BY proc').fetchall():
        load = read_load(con, cat, proc)
        if load:
            return load
    return []


def read_summaries(con, cat: str) -> Optional[Tuple[list, Dict[str, dict]]]:
    """A database's processes' sides of the run's report, in the processes' order, and each process's entry
    in the summary of a census with no client phases (census.process_summary), by label, as its worker
    computed it: what a check reads of a run when it is given no input. Two columns of ``proc_parts``, and
    none of a part's rows. None for a database that holds no parts (``read_parts``)."""
    if not _has_table(con, cat, PROC_PARTS):
        return None
    rows = con.execute(f'SELECT report, census FROM "{cat}".proc_parts ORDER BY proc').fetchall()
    if not rows:
        return None
    reports, entries = [], {}
    for report, census_json in rows:
        reports.append(json.loads(report))
        if census_json is not None:
            part = json.loads(census_json)
            entries[part["label"]] = part["summary"]
    return reports, entries


def summaries_of(con, cat: str, path: str) -> Tuple[list, Dict[str, dict], dict]:
    """``run_summaries`` of a database that is open: ``con``, with the database as catalog ``cat`` (``path``
    names it in a refusal). For a reader that holds the database already, as birdeye's source does."""
    got = read_summaries(con, cat)
    if got is None:
        raise Refusal(
            f"{path}: built in slices, which keep no report of a process, so check and census cannot read "
            f"it: build it whole (ruppell db RUN --force, without --slice-dispatches or "
            f"RUPPELL_DB_SLICE_DISPATCHES)"
        )
    info = con.execute(f"SELECT value FROM \"{cat}\".meta WHERE key = 'info'").fetchall()
    return got[0], got[1], json.loads(info[0][0])["merge"]


def run_summaries(
    run_dir: str, jobs: Optional[int] = None, db: Optional[str] = None
) -> Tuple[list, Dict[str, dict], dict]:
    """A ruppell run for a check with no input: every process's side of the report, every process's entry in
    the census summary, and the cross-rank merge, from the run's database (built first when it is not
    current), as ``run_parts`` gives the parts. It reads a row a process.

    A run whose processes ran no kernel has no database: its entries are made in memory. A database built in
    slices holds no parts, and is refused."""
    from ruppell.engine import analyze_run, process_dirs
    from ruppell.refusal import NoWork

    if not process_dirs(run_dir):
        analyze_run(run_dir)  # refuses, and says what the directory lacks
    duckdb, _ = need()
    try:
        path, _ = ensure(run_dir, RUPPELL, jobs=jobs, db=db, quiet=True)
    except NoWork:
        from ruppell import census
        from ruppell.validate import report as run_report

        res = analyze_run(run_dir)
        parts = [census.part(a) for a in res["analyses"]]
        return (
            json.loads(json.dumps([run_report.part(a) for a in res["analyses"]])),
            json.loads(json.dumps({p["label"]: census.process_summary(p) for p in parts if p is not None})),
            json.loads(json.dumps(res["merge"])),
        )
    con = duckdb.connect(path, read_only=True)
    try:
        return summaries_of(con, _catalog(con), path)
    finally:
        con.close()


def run_parts(run_dir: str, jobs: Optional[int] = None, db: Optional[str] = None) -> Tuple[list, list, dict]:
    """A ruppell run for `ruppell check` and `ruppell census`: every process's side of the report, every
    process's census part, and the cross-rank merge, from the run's database (built first when it is not
    current, a process a worker, so no command holds every process's analysis).

    A run whose processes ran no kernel has no database: its parts are made in memory, from analyses that hold
    next to nothing. A database built in slices holds no parts, and is refused."""
    from ruppell.engine import analyze_run, process_dirs
    from ruppell.refusal import NoWork

    if not process_dirs(run_dir):
        analyze_run(run_dir)  # refuses, and says what the directory lacks
    duckdb, _ = need()
    try:
        path, _ = ensure(run_dir, RUPPELL, jobs=jobs, db=db, quiet=True)
    except NoWork:
        from ruppell import census
        from ruppell.validate import report as run_report

        res = analyze_run(run_dir)
        return (
            json.loads(json.dumps([run_report.part(a) for a in res["analyses"]])),
            [census.part(a) for a in res["analyses"]],
            json.loads(json.dumps(res["merge"])),
        )
    con = duckdb.connect(path, read_only=True)
    try:
        got = read_parts(con, _catalog(con))
        info = con.execute("SELECT value FROM meta WHERE key = 'info'").fetchall()
    finally:
        con.close()
    if got is None:
        raise Refusal(
            f"{path}: built in slices, which keep no report of a process, so check and census cannot read "
            f"it: build it whole (ruppell db RUN --force, without --slice-dispatches or "
            f"RUPPELL_DB_SLICE_DISPATCHES)"
        )
    return got[0], got[1], json.loads(info[0][0])["merge"]


def _base_views(con, cat: str, s: str, win: str) -> None:
    """The name tables as they are, the steps and every recorded step, and the activities, inside the window."""
    for t in ("meta", "names", "ops", "scopes", "sigs", "colls", "ranks"):
        con.execute(f"CREATE VIEW {s}{t} AS SELECT * FROM {cat}.{t}")
    con.execute(
        f"CREATE VIEW {s}steps AS SELECT seq, rank, step, start_ns, end_ns, end_ns - start_ns AS period_ns, "
        f"kind_id, kind, fields FROM {cat}.steps WHERE {win}"
    )
    if _has_table(con, cat, ALL_STEPS):
        con.execute(
            f"CREATE VIEW {s}all_steps AS SELECT rank, step, kind_id, kind, phase, host_begin_ns, host_end_ns, "
            f"host_end_ns - host_begin_ns AS host_ns, traced, fields FROM {cat}.all_steps WHERE {win}"
        )
    else:
        # a database file from before schema 5, used as it is: its steps are all it knows
        con.execute(
            f"CREATE VIEW {s}all_steps AS SELECT rank, step, kind_id, kind, "
            f"json_extract_string(fields, '$.phase') AS phase, NULL::BIGINT AS host_begin_ns, "
            f"NULL::BIGINT AS host_end_ns, NULL::BIGINT AS host_ns, TRUE AS traced, fields "
            f"FROM {cat}.steps WHERE {win}"
        )
    con.execute(f"CREATE VIEW {s}activities AS SELECT *, end_ns - start_ns AS dur_ns FROM {cat}.activities WHERE {win}")


def _activity_views(con, cat: str, s: str) -> None:
    """kernels and copies: the activities with their names, each with its category."""
    # a kernel's category is its (name, op, scope)'s (schema 6: classes); a database file from before, used
    # as it is, knows the name's alone
    has_classes = _has_table(con, cat, "classes")
    common = (
        "a.rank, a.device, a.stream, a.step, a.start_ns, a.end_ns, a.dur_ns, n.name, n.short_name, "
        + ("coalesce(cl.category, n.category) AS category" if has_classes else "n.category")
        + ", o.op, sc.scope, CASE a.launch WHEN 1 THEN 'eager' WHEN 2 THEN 'graph' ELSE 'unknown' "
        "END AS launch, a.linked, a.inst, a.coll_id, a.name_id, a.op_id, a.scope_id, a.sig_id, a.seq"
    )
    joins = (
        f"FROM {s}activities a LEFT JOIN {cat}.names n ON n.name_id = a.name_id "
        f"LEFT JOIN {cat}.ops o ON o.op_id = a.op_id LEFT JOIN {cat}.scopes sc ON sc.scope_id = a.scope_id"
        + (
            f" LEFT JOIN {cat}.classes cl ON cl.name_id = a.name_id AND cl.op_id = a.op_id AND cl.scope_id = a.scope_id"
            if has_classes
            else ""
        )
    )
    con.execute(
        f"CREATE VIEW {s}kernels AS SELECT {common}, a.corr, a.dispatch_id, a.graph, a.replay, a.node, "
        f"a.grid_x, a.grid_y, a.grid_z, a.block_x, a.block_y, a.block_z {joins} WHERE a.kind = 0"
    )
    con.execute(
        f"CREATE VIEW {s}copies AS SELECT CASE a.kind WHEN 1 THEN 'memcpy' ELSE 'memset' END AS kind, "
        f"{common}, a.corr, a.bytes, a.direction {joins} WHERE a.kind IN (1, 2)"
    )


def _side_views(con, cat: str, s: str, steps: Optional[Tuple[int, int]]) -> None:
    """A process's other records, where the database has them: its small tables as they are, and the API calls,
    CPU ops and ranges that start inside the window on their rank."""
    # a process's other records (schema 2): with a steps window, those that start inside the window's
    # steps' GPU span on their rank (API calls, ops and ranges are CPU-side and have no step of their own)
    for t in (
        "graphs",
        "api_ops",
        "cpu_op_sigs",
        "range_names",
        "clock",
        PROCS,
        "markers",
        "counter_names",
        "counter_meta",
    ):
        if _has_table(con, cat, t):
            con.execute(f"CREATE VIEW {s}{t} AS SELECT * FROM {cat}.{t}")
    win = ""
    if steps is not None:
        con.execute(
            f"CREATE VIEW {s}_window AS SELECT rank, min(start_ns) AS lo, max(end_ns) AS hi FROM {cat}.steps "
            f"WHERE step BETWEEN {int(steps[0])} AND {int(steps[1])} GROUP BY rank"
        )
        win = f"JOIN {s}_window w ON w.rank = x.rank AND x.start_ns BETWEEN w.lo AND w.hi"
    con.execute(
        f"CREATE VIEW {s}api AS SELECT x.*, x.end_ns - x.start_ns AS dur_ns, o.name FROM {cat}.api x {win} "
        f"LEFT JOIN {cat}.api_ops o ON o.rank = x.rank AND o.op = x.op"
    )
    con.execute(
        f"CREATE VIEW {s}cpu_ops AS SELECT x.*, x.end_ns - x.start_ns AS dur_ns, g.name, g.dims, g.types "
        f"FROM {cat}.cpu_ops x {win} LEFT JOIN {cat}.cpu_op_sigs g ON g.rank = x.rank AND g.id = x.id "
        f"AND x.kind = 1"
    )
    con.execute(
        f"CREATE VIEW {s}ranges AS SELECT x.*, x.end_ns - x.start_ns AS dur_ns, n.domain, n.text "
        f"FROM {cat}.ranges x {win} LEFT JOIN {cat}.range_names n ON n.rank = x.rank AND n.id = x.name_id"
    )


def _counter_views(con, cat: str, s: str, steps: Optional[Tuple[int, int]]) -> None:
    """The hardware counters' values and the device samples, each with its counter's name."""
    # the hardware counters (schema 9), with each counter's name: a dispatch's values by the step its record
    # names, a device sample by the window's GPU span on its rank, as the API calls are
    if _has_table(con, cat, "counter_values"):
        names = f"LEFT JOIN {cat}.counter_names n ON n.rank = x.rank AND n.grp = x.grp AND n.counter = x.counter"
        cut = "" if steps is None else f"WHERE x.step BETWEEN {int(steps[0])} AND {int(steps[1])}"
        con.execute(f"CREATE VIEW {s}counter_values AS SELECT x.*, n.name FROM {cat}.counter_values x {names} {cut}")
        span = "" if steps is None else f"JOIN {s}_window w ON w.rank = x.rank AND x.t0_ns BETWEEN w.lo AND w.hi"
        con.execute(
            f"CREATE VIEW {s}device_samples AS SELECT x.*, x.t1_ns - x.t0_ns AS dur_ns, n.name "
            f"FROM {cat}.device_samples x {span} {names}"
        )


def _views(con, cat: str, schema: str, steps: Optional[Tuple[int, int]]):
    win = "TRUE" if steps is None else f"step BETWEEN {int(steps[0])} AND {int(steps[1])}"
    s = f"{schema}." if schema else ""
    _base_views(con, cat, s, win)
    _activity_views(con, cat, s)
    _side_views(con, cat, s, steps)
    _counter_views(con, cat, s, steps)


@dataclasses.dataclass(frozen=True)
class ConnectOptions:
    """What connect may be asked beside the sources: its keywords, each with the default it had. ``steps``:
    a window of steps for every view; ``fmt``: the sources' format; ``names``: their schemas' names;
    ``jobs`` and ``quiet``: as ensure's."""

    steps: Optional[Tuple[int, int]] = None
    fmt: str = AUTO
    names: Optional[Sequence[str]] = None
    jobs: Optional[int] = None
    quiet: bool = False


def connect(*srcs: str, **asked):
    """An in-memory DuckDB connection over the databases of ``srcs`` (each built if needed),
    attached read-only. One source: its views in the main schema. Several: each in a schema of
    its own (``names``, default s0, s1, ...), and a table ``sources`` (name, source, database)."""
    o = ConnectOptions(**asked)
    steps, fmt, names, jobs, quiet = o.steps, o.fmt, o.names, o.jobs, o.quiet
    duckdb, _ = need()
    if not srcs:
        raise Refusal("connect: no source")
    names = list(names) if names else ([""] if len(srcs) == 1 else [f"s{i}" for i in range(len(srcs))])
    if len(names) != len(srcs):
        raise Refusal(f"connect: {len(srcs)} sources, {len(names)} names")
    unfit = [n for n in names if n and not SCHEMA_NAME.fullmatch(n)]
    if unfit:
        raise Refusal(
            "connect: a schema's name is letters, digits and underscores, and begins with no digit: "
            + ", ".join(repr(n) for n in unfit)
        )
    con = duckdb.connect()
    limits(con, quiet=quiet)
    rows = []
    for i, (src, name) in enumerate(zip(srcs, names)):
        path, _ = ensure(src, fmt, jobs=jobs, quiet=quiet)
        cat = f"src{i}"
        con.execute(f"ATTACH '{path.replace(chr(39), chr(39) * 2)}' AS {cat} (READ_ONLY)")
        if name:
            con.execute(f"CREATE SCHEMA {name}")
        _views(con, cat, name, steps)
        rows.append((name or "main", os.path.abspath(src), path))
    if len(srcs) > 1:
        con.execute("CREATE TABLE sources (name VARCHAR, source VARCHAR, db VARCHAR)")
        con.executemany("INSERT INTO sources VALUES (?, ?, ?)", rows)
    return con


def _read_lists(con, t) -> None:
    """A database's lists into birdeye's table: the names, ops, scopes, signatures, collective calls, ranks."""
    lst = lambda q: [x[0] for x in con.execute(q).fetchall()]  # noqa: E731
    t.names = lst("SELECT name FROM names ORDER BY name_id")
    t.ops = lst("SELECT op FROM ops ORDER BY op_id")
    t.scopes = lst("SELECT scope FROM scopes ORDER BY scope_id")
    t.sigs = [tuple(json.loads(s)) for s in lst("SELECT sig FROM sigs ORDER BY sig_id")]
    t.colls = [json.loads(c) for c in lst("SELECT call FROM colls ORDER BY coll_id")]
    t.ranks = [json.loads(x) for x in lst("SELECT info FROM ranks ORDER BY rank")]


def _read_steps(con, t, win: str) -> None:
    """A database's steps into birdeye's table, inside the window: the traced steps with their fields, and every
    recorded step."""
    from ruppell.birdeye.readers import all_steps_of_steps

    st = con.execute(f"SELECT rank, step, start_ns, end_ns, kind_id, fields FROM steps {win} ORDER BY seq").fetchnumpy()
    t.steps = {
        "rank": np.asarray(st["rank"]).astype(np.int32),
        "step": np.asarray(st["step"]).astype(np.int64),
        "start": np.asarray(st["start_ns"]).astype(np.int64),
        "end": np.asarray(st["end_ns"]).astype(np.int64),
        "kind": np.asarray(st["kind_id"]).astype(np.int32),
    }
    t.step_fields = [json.loads(f) for f in st["fields"].tolist()]
    every = read_all_steps(con, _catalog(con), win)
    t.all_steps = every if every is not None else all_steps_of_steps(t.steps, t.step_fields)


def load(
    src: str,
    fmt: str = AUTO,
    steps: Optional[Tuple[int, int]] = None,
    jobs: Optional[int] = None,
    db: Optional[str] = None,
):
    """birdeye's normalized table of ``src`` (readers.Kernels), from its database; and whether the
    steps window was already applied (in SQL: only when no step is a counter step, whose removal
    birdeye does first). ``info["t0_ns"]`` is the first activity of the whole source either way."""
    duckdb, _ = need()
    from ruppell.birdeye.readers import COLS, Kernels

    t_start = time.time()
    path, built = ensure(src, fmt, jobs=jobs, db=db)
    con = duckdb.connect(path, read_only=True)
    try:
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        cut = steps is not None and int(meta["counter_steps"]) == 0
        win = ""
        if cut:
            if con.execute("SELECT count(*) FROM steps").fetchall()[0][0] == 0:
                raise Refusal(f"{src}: --steps given, but the source has no steps")
            win = f"WHERE step BETWEEN {int(steps[0])} AND {int(steps[1])}"
        r = con.execute(
            "SELECT rank, device, stream, name_id, start_ns, end_ns, kind, step, scope_id, op_id, "
            f"sig_id, inst, launch, linked, coll_id FROM activities {win} ORDER BY seq"
        ).fetchnumpy()
        if cut and not len(r["rank"]):
            raise Refusal(f"{src}: no activity in steps {steps[0]}:{steps[1]}")
        src_col = {
            "name": "name_id",
            "start": "start_ns",
            "end": "end_ns",
            "scope": "scope_id",
            "op": "op_id",
            "sig": "sig_id",
            "coll": "coll_id",
        }
        t = Kernels()
        t.c = {k: np.asarray(r[src_col.get(k, k)]).astype(dt, copy=False) for k, dt in COLS.items()}
        _read_lists(con, t)
        _read_steps(con, t, win)
        t.step_kinds = json.loads(meta["step_kinds"])
        t.info = json.loads(meta["info"])
        t.info["t0_ns"] = int(meta["t0_ns"])
        t.info["database"] = {
            "path": path,
            "schema_version": int(meta["schema_version"]),
            "built_at": meta["built_at"],
            "build_s": float(meta["build_s"]),
            "built_now": built,
            "load_s": round(time.time() - t_start, 3),
        }
    finally:
        con.close()
    return t, cut


def info(src: str, fmt: str = AUTO, db: Optional[str] = None) -> dict:
    """The database's meta (without the provenance JSON) and its tables' row counts."""
    duckdb, _ = need()
    path = db_path(src, db)
    con = duckdb.connect(path, read_only=True)
    try:
        meta = {k: v for k, v in con.execute("SELECT key, value FROM meta").fetchall() if k not in ("info",)}
        have = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
        counts = {
            t: con.execute(f"SELECT count(*) FROM {t}").fetchall()[0][0]
            for t in (
                "activities",
                "steps",
                ALL_STEPS,
                "names",
                "ops",
                "scopes",
                "sigs",
                "colls",
                "ranks",
                "graphs",
                "api",
                "cpu_ops",
                "ranges",
                "clock",
                PROCS,
                "markers",
                "counter_values",
                "device_samples",
                "counter_names",
            )
            if t in have
        }
    finally:
        con.close()
    return {"path": path, "bytes": os.path.getsize(path), "meta": meta, "rows": counts}


@dataclasses.dataclass(frozen=True)
class SqlOptions:
    """What run_sql may be asked beside the sources and the query: its keywords, each with the default it
    had. ``steps``, ``fmt`` and ``names``: as connect's; ``out_format``: table, csv, json or md;
    ``max_rows``: the rows a table or md shows (0: all); ``out``: where to write (stdout)."""

    steps: Optional[Tuple[int, int]] = None
    fmt: str = AUTO
    names: Optional[Sequence[str]] = None
    out_format: str = "table"
    max_rows: int = 100
    out: Any = None


def _write_csv(cur, cols: List[str], out) -> None:
    """A query's result as CSV, a chunk of rows at a time."""
    import csv

    w = csv.writer(out, lineterminator="\n")
    w.writerow(cols)
    while True:
        chunk = cur.fetchmany(10000)
        if not chunk:
            break
        w.writerows(chunk)


def _write_json(cur, cols: List[str], out) -> None:
    """A query's result as a JSON list, an object a row."""
    rows = cur.fetchall()
    json.dump([dict(zip(cols, r)) for r in rows], out, default=str)
    out.write("\n")


def _md_row(cells) -> str:
    """A row of a markdown table, with its line's end."""
    return "| " + " | ".join(cells) + " |\n"


def _write_rows(cur, cols: List[str], out, o: SqlOptions) -> None:
    """A query's result as a table or as markdown, cut to ``max_rows`` rows with a line that says so."""
    out_format, max_rows = o.out_format, o.max_rows
    rows = cur.fetchmany(max_rows + 1) if max_rows > 0 else cur.fetchall()
    more = max_rows > 0 and len(rows) > max_rows
    rows = rows[:max_rows] if more else rows
    cells = [[_cell(v) for v in r] for r in rows]
    if out_format == "md":
        out.write(_md_row(cols) + _md_row("---" for _ in cols))
        for r in cells:
            out.write(_md_row(c.replace("|", "\\|") for c in r))
    else:
        wd = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(cols)]
        out.write("  ".join(c.ljust(wd[i]) for i, c in enumerate(cols)).rstrip() + "\n")
        out.write("  ".join("-" * wd[i] for i in range(len(cols))) + "\n")
        for r in cells:
            out.write(
                "  ".join(v.rjust(wd[i]) if _numeric(v) else v.ljust(wd[i]) for i, v in enumerate(r)).rstrip() + "\n"
            )
    if more:
        out.write(f"(first {max_rows} rows; --max-rows 0 for all)\n")


def run_sql(srcs: List[str], sql: str, **asked) -> int:
    """``ruppell sql``: run ``sql`` over the sources' views and print the result."""
    o = SqlOptions(**asked)
    steps, fmt, names, out_format = o.steps, o.fmt, o.names, o.out_format
    out = o.out or sys.stdout
    con = connect(*srcs, steps=steps, fmt=fmt, names=names)
    cur = con.execute(sql)
    if cur.description is None:
        return 0
    cols = [d[0] for d in cur.description]
    if out_format == "csv":
        _write_csv(cur, cols, out)
        return 0
    if out_format == "json":
        _write_json(cur, cols, out)
        return 0
    _write_rows(cur, cols, out, o)
    return 0


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def _numeric(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
