# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Building a source's database (ruppell.db): the change check, the lock, the per-process workers
and the DuckDB file.

A ruppell run is analysed one process per worker (``--jobs``, spawned processes), so memory is a
rank's, not the run's. Each worker runs the engine's analysis and birdeye's per-process part
(``readers.ruppell_parts``) and writes its rows to a Parquet part with part-local name ids; the
parent merges the parts' lists (``readers.merge_plan``, the same function birdeye's Builder uses)
and remaps the ids while DuckDB copies the rows in. Any other source (rocprofv3, a PyTorch
profiler trace, ruppell's Chrome trace) is read whole by its birdeye reader, in this process.

This module holds the schema, the change check, the lock and the build; a worker is ruppell.db.worker, and
what goes into each table ruppell.db.insert.

The schema's versions (SCHEMA_VERSION), each by what it brought:

- 2: activities' launch columns; api, cpu_ops, ranges, clock
- 3: kernel_id and queue; procs and markers, for the witness
- 4: ``inst`` and the collective calls' order from keys that mean the same in a slice of a process as in all
  of it (readers.RuppellPart); no column changed
- 5: all_steps, every step a rank recorded, traced or not (readers.recorded_steps)
- 6: classes, the category of each (name, op, scope) that occurs (ruppell.classify)
- 7: proc_parts and the census_* tables: each process's side of the run's report and its census part, as its
  worker computed them (PART_TABLES)
- 8: census_load holds each engine step's host end, kind and rows, and whether it was traced or left out of
  timing (census.step_coverage, decode_periods)
- 9: counter_values, device_samples, counter_names, counter_meta: a process's hardware-counter records
  (gray-parrot), as they are in its files
- 10: proc_parts' census holds the process's entry in the census summary (census.process_summary), which a
  check with no input reads; no column changed
"""

from __future__ import annotations

import dataclasses
import glob
import hashlib
import json
import logging
import os
import shutil
import socket
import sys
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
from ruppell.refusal import MissingDependency, NoWork, Refusal

log = logging.getLogger(__name__)

#: columns of the tables, and the records' fields of the same names
THREAD = "thread"
THREAD_ID = "thread_id"
END_NS = "end_ns"
DEPTH = "depth"
AGENT = "agent"
COUNTER = "counter"
VALUE = "value"
SEQ = "seq"
STEP = "step"
START_NS = "start_ns"
KIND = "kind"
#: the bits of a MiB's and of a GiB's bytes
MIB_BITS = 20
GIB_BITS = 30
#: the format of a run's own records
RUPPELL = "ruppell"

SCHEMA_VERSION = 10  # what each version brought: this module's docstring
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)

# record files the engine reads in a process directory (engine.Proc)
RECORD_GLOBS = ("*.bin", "*.tsv", "meta.json", "run.json")
LISTED_COLS = ("name", "op", "scope", "sig", "coll")
# activities' columns beyond birdeye's, with their part-file dtype (-1: none; ruppell runs only)
#: Rows of a worker's part built and written at a time (RUPPELL_DB_PART_ROWS, for tests): a block's columns are
#: about 150 bytes a row, so 0.6 GB.
PART_ROWS = 4_000_000
EXTRA_COLS = {
    "corr": np.int64,
    "dispatch_id": np.int64,
    "graph": np.int32,
    "replay": np.int64,
    "node": np.int32,
    "grid_x": np.int32,
    "grid_y": np.int32,
    "grid_z": np.int32,
    "block_x": np.int32,
    "block_y": np.int32,
    "block_z": np.int32,
    "bytes": np.int64,
    "direction": np.int32,
    "kernel_id": np.int64,
    "queue": np.int64,
}
# a process's other records, as tables (ruppell runs; engine's record layouts): (record attribute, columns as
# (table column, record field, dtype)); each gets the process's rank
SIDE_TABLES = {
    "api": (
        "api",
        [
            (THREAD, THREAD_ID, np.int64),
            ("corr", "corr", np.int64),
            ("ext", "ext", np.int64),
            (START_NS, "start", np.int64),
            (END_NS, "end", np.int64),
            (KIND, KIND, np.int32),
            ("op", "op", np.int32),
        ],
    ),
    "cpu_ops": (
        "ops",
        [
            (THREAD, THREAD_ID, np.int64),
            (START_NS, "t0", np.int64),
            (END_NS, "t1", np.int64),
            ("id", "id", np.int64),
            (KIND, KIND, np.int32),
            (DEPTH, DEPTH, np.int32),
        ],
    ),
    "ranges": (
        "ranges",
        [
            (THREAD, THREAD_ID, np.int64),
            ("end_thread", "end_thread_id", np.int64),
            (START_NS, "t0", np.int64),
            (END_NS, "t1", np.int64),
            ("name_id", "name", np.int64),
            ("payload", "payload", np.int64),
            (KIND, KIND, np.int32),
            (DEPTH, DEPTH, np.int32),
            ("payload_type", "payload_type", np.int32),
            ("category", "category", np.int32),
        ],
    ),
}
SIDE_CHUNK = 8_000_000  # rows per Parquet write: a rank's 136 M API calls never copied whole
# a process's hardware-counter records (gray-parrot; docs/gray-parrot/records.md), as tables: the record file,
# and the columns as (table column, record field, dtype). Read from the files, with no analysis: each gets the
# process's rank. A counter value's key0 is its dispatch id (ROCm, the platform that counts per dispatch).
COUNTER_TABLES = {
    "counter_values": (
        "counters.bin",
        [
            ("dispatch_id", "key0", np.int64),
            ("key1", "key1", np.int64),
            (SEQ, SEQ, np.int64),
            (AGENT, AGENT, np.int64),
            (STEP, STEP, np.int64),
            ("grp", "group", np.int32),
            (COUNTER, COUNTER, np.int32),
            (VALUE, VALUE, np.float64),
        ],
    ),
    "device_samples": (
        "device_counters.bin",
        [
            ("t0_ns", "t0", np.int64),
            ("t1_ns", "t1", np.int64),
            (AGENT, AGENT, np.int64),
            (STEP, STEP, np.int64),
            ("grp", "group", np.int32),
            (COUNTER, COUNTER, np.int32),
            (VALUE, VALUE, np.float64),
        ],
    ),
}
# a process's census part in rows (census.part): the tables, their columns after ``proc``, in the part's order
PART_TABLES = {
    "census_steps": (
        SEQ,
        STEP,
        START_NS,
        "period_ns",
        "busy_ns",
        "kernel_ns",
        "attributed_ns",
        "copy_ns",
        "copy_bytes",
        "copies",
        "layer_ns",
        "outside",
        "by_op_ns",
        "fields",
    ),
    "census_scopes": (SEQ, STEP, "scope", "gpu_ns"),
    "census_load": (
        SEQ,
        "host_begin_ns",
        STEP,
        "running",
        "held",
        "prefill",
        "host_end_ns",
        KIND,
        "traced",
        "step_rows",
        "untimed",
    ),
}

DDL = """
CREATE TABLE meta (key VARCHAR PRIMARY KEY, value VARCHAR);
CREATE TABLE ranks (rank INTEGER, label VARCHAR, rank_number INTEGER, process VARCHAR, pid BIGINT, info JSON);
CREATE TABLE names (name_id INTEGER, name VARCHAR, short_name VARCHAR, category VARCHAR);
CREATE TABLE classes (name_id INTEGER, op_id INTEGER, scope_id INTEGER, category VARCHAR);
CREATE TABLE ops (op_id INTEGER, op VARCHAR);
CREATE TABLE scopes (scope_id INTEGER, scope VARCHAR);
CREATE TABLE sigs (sig_id INTEGER, sig VARCHAR, dims JSON, types JSON);
CREATE TABLE colls (coll_id INTEGER, call VARCHAR, op VARCHAR, backend VARCHAR, dtype VARCHAR, numel BIGINT,
                    bytes BIGINT, world INTEGER, algo VARCHAR, proto VARCHAR, channels INTEGER);
CREATE TABLE steps (seq INTEGER, rank INTEGER, step BIGINT, start_ns BIGINT, end_ns BIGINT, kind_id INTEGER,
                    kind VARCHAR, fields JSON);
CREATE TABLE all_steps (rank INTEGER, step BIGINT, kind_id INTEGER, kind VARCHAR, phase VARCHAR,
                        host_begin_ns BIGINT, host_end_ns BIGINT, traced BOOLEAN, fields JSON);
CREATE TABLE activities (seq BIGINT, rank INTEGER, device BIGINT, stream BIGINT, name_id INTEGER, start_ns BIGINT,
                         end_ns BIGINT, kind TINYINT, step BIGINT, scope_id INTEGER, op_id INTEGER, sig_id INTEGER,
                         inst BIGINT, launch TINYINT, linked BOOLEAN, coll_id INTEGER,
                         corr BIGINT, dispatch_id BIGINT, graph INTEGER, replay BIGINT, node INTEGER,
                         grid_x INTEGER, grid_y INTEGER, grid_z INTEGER, block_x INTEGER, block_y INTEGER,
                         block_z INTEGER, bytes BIGINT, direction INTEGER, kernel_id BIGINT, queue BIGINT);
CREATE TABLE procs (proc INTEGER, rank INTEGER, process VARCHAR, label VARCHAR, pid BIGINT, platform VARCHAR,
                    dispatches BIGINT, copies_recorded BOOLEAN, detail_toggles BIGINT);
CREATE TABLE markers (proc INTEGER, seq BIGINT, start_ns BIGINT, end_ns BIGINT, dispatch_id BIGINT, kernel_id BIGINT,
                      corr BIGINT, queue BIGINT, code BIGINT, name VARCHAR);
CREATE TABLE graphs (rank INTEGER, graph INTEGER, key VARCHAR, joined BOOLEAN, info JSON);
CREATE TABLE api (rank INTEGER, thread BIGINT, corr BIGINT, ext BIGINT, start_ns BIGINT, end_ns BIGINT, kind INTEGER,
                  op INTEGER);
CREATE TABLE api_ops (rank INTEGER, op INTEGER, name VARCHAR);
CREATE TABLE cpu_ops (rank INTEGER, thread BIGINT, start_ns BIGINT, end_ns BIGINT, id BIGINT, kind INTEGER,
                      depth INTEGER);
CREATE TABLE cpu_op_sigs (rank INTEGER, id BIGINT, name VARCHAR, dims JSON, types JSON, info JSON);
CREATE TABLE ranges (rank INTEGER, thread BIGINT, end_thread BIGINT, start_ns BIGINT, end_ns BIGINT, name_id BIGINT,
                     payload BIGINT, kind INTEGER, depth INTEGER, payload_type INTEGER, category INTEGER);
CREATE TABLE range_names (rank INTEGER, id BIGINT, domain VARCHAR, text VARCHAR);
CREATE TABLE clock (rank INTEGER, sdk_before_ns BIGINT, sdk_after_ns BIGINT, realtime_ns BIGINT, monotonic_ns BIGINT);
CREATE TABLE proc_parts (proc INTEGER, label VARCHAR, report JSON, census JSON);
CREATE TABLE census_steps (proc INTEGER, seq BIGINT, step BIGINT, start_ns BIGINT, period_ns BIGINT, busy_ns BIGINT,
                           kernel_ns BIGINT, attributed_ns BIGINT, copy_ns BIGINT, copy_bytes BIGINT, copies BIGINT,
                           layer_ns BIGINT, outside BIGINT, by_op_ns JSON, fields JSON);
CREATE TABLE census_scopes (proc INTEGER, seq BIGINT, step BIGINT, scope BIGINT, gpu_ns BIGINT);
CREATE TABLE census_load (proc INTEGER, seq BIGINT, host_begin_ns BIGINT, step BIGINT, running JSON, held BIGINT,
                          prefill BOOLEAN, host_end_ns BIGINT, kind JSON, traced BOOLEAN, step_rows JSON,
                          untimed BOOLEAN);
CREATE TABLE counter_values (rank INTEGER, dispatch_id BIGINT, key1 BIGINT, seq BIGINT, agent BIGINT, step BIGINT,
                             grp INTEGER, counter INTEGER, value DOUBLE);
CREATE TABLE device_samples (rank INTEGER, t0_ns BIGINT, t1_ns BIGINT, agent BIGINT, step BIGINT, grp INTEGER,
                             counter INTEGER, value DOUBLE);
CREATE TABLE counter_names (rank INTEGER, grp INTEGER, counter INTEGER, name VARCHAR, set_name VARCHAR, kind VARCHAR,
                            source VARCHAR, reduce VARCHAR, unit VARCHAR);
CREATE TABLE counter_meta (rank INTEGER, meta JSON);
"""


_WARNED_OLD_DUCKDB = False


def old_duckdb_warning(version: str) -> Optional[str]:
    """What to say about a DuckDB older than 2.0, or None for 2.0 and later (or a version that does not parse)."""
    try:
        major = int(str(version).split(".")[0])
    except ValueError:
        return None
    if major >= 2:
        return None
    return (
        f"DuckDB {version} is older than 2.0, and ruppell's database commands (birdeye, sql, rules, index) run "
        f"many times slower on it: birdeye's tables for an 8-rank, 55 GB capture took 12 minutes on DuckDB 1.4.5 "
        f"and 26 seconds on 2.0. Upgrade with: pip install 'duckdb>=2.0' (it needs Python 3.11 or later)."
    )


def warn_old_duckdb(version: str, stream=None) -> bool:
    """Print the warning once per process, to stderr, as a red [WARNING] on a terminal (plain where stderr is
    not one, or NO_COLOR is set; FORCE_COLOR colours it anyway). Not from a worker process: a build starts one
    per rank. Returns whether it printed."""
    global _WARNED_OLD_DUCKDB
    text = old_duckdb_warning(version)
    if text is None or _WARNED_OLD_DUCKDB:
        return False
    import multiprocessing

    if multiprocessing.parent_process() is not None:
        return False
    _WARNED_OLD_DUCKDB = True
    stream = stream or sys.stderr
    colour = bool(os.environ.get("FORCE_COLOR")) or (
        not os.environ.get("NO_COLOR") and getattr(stream, "isatty", lambda: False)()
    )
    tag = "\033[1;31m[WARNING]\033[0m" if colour else "[WARNING]"
    print(f"{tag} {text}", file=stream, flush=True)
    return True


def need():
    """duckdb and pyarrow, which birdeye and the database require (pip install duckdb pyarrow). A DuckDB
    older than 2.0 works, and is warned about once (warn_old_duckdb)."""
    try:
        import duckdb
        import pyarrow
    except ImportError as e:
        raise MissingDependency(
            f"ruppell's database needs duckdb and pyarrow ({e}); "
            "pip install duckdb pyarrow (or, in the ruppell folder: pip install -e '.[analysis]')"
        ) from None
    warn_old_duckdb(getattr(duckdb, "__version__", ""))
    return duckdb, pyarrow


_SAID_LIMITS = False


#: Memory a DuckDB thread is given when only the memory limit is set: its parallel operators hold buffers a
#: thread (DuckDB asks for 125 MB at least; a join or a sort wants more). A limit of 4 GB on 384 threads ran
#: out of memory taking in a rank of 52 M rows.
MEMORY_A_THREAD = 500 << MIB_BITS


def _size(text: str) -> Optional[int]:
    """A size as DuckDB prints it ('3.7 GiB', '500.0 MiB'), in bytes; None when it does not read as one."""
    units = {
        "b": 1,
        "bytes": 1,
        "kib": 1 << 10,
        "mib": 1 << 20,
        "gib": 1 << 30,
        "tib": 1 << 40,
        "kb": 1_000,
        "mb": 1_000_000,
        "gb": 1_000_000_000,
        "tb": 1_000_000_000_000,
    }
    try:
        value, unit = str(text).split()
        return int(float(value) * units[unit.lower()])
    except (ValueError, KeyError):
        return None


def limits(con, quiet: bool = False) -> Dict[str, str]:
    """DuckDB's threads and memory limit on ``con``: set from RUPPELL_DB_THREADS and RUPPELL_DB_MEMORY when given
    (the command line's --threads and --memory set those), else DuckDB's own (every core, 80% of memory). With a
    memory limit and no thread count, the threads are lowered to what the limit holds (MEMORY_A_THREAD). Says
    once per process, on stderr, what the connection runs with and how to change it, so that a reader on a
    shared or small machine knows the two can be set. Returns {"threads", "memory_limit"}."""
    global _SAID_LIMITS
    threads, memory = os.environ.get("RUPPELL_DB_THREADS"), os.environ.get("RUPPELL_DB_MEMORY")
    if threads:
        if not threads.strip().isdigit() or int(threads) < 1:
            raise Refusal(f"RUPPELL_DB_THREADS={threads}: want a number of threads, 1 or more")
        con.execute(f"SET threads = {int(threads)}")
    if memory:
        try:
            con.execute(f"SET memory_limit = '{memory.replace(chr(39), '')}'")
        except Exception:  # DuckDB's parser error: not a size
            log.debug("DuckDB did not take the memory limit", exc_info=True)
            raise Refusal(f"RUPPELL_DB_MEMORY={memory}: want a size DuckDB reads, such as 64GB") from None
    th, mem = con.execute("SELECT current_setting('threads'), current_setting('memory_limit')").fetchall()[0]
    lowered = ""
    if memory and not threads:
        fit = max(1, (_size(mem) or 0) // MEMORY_A_THREAD) if _size(mem) else None
        if fit is not None and fit < int(th):
            con.execute(f"SET threads = {fit}")
            lowered, th = f" (lowered from {th}: a thread for each {MEMORY_A_THREAD >> MIB_BITS} MB of the limit)", fit
    import multiprocessing

    if not quiet and not _SAID_LIMITS and multiprocessing.parent_process() is None:
        _SAID_LIMITS = True
        print(
            f"ruppell db: DuckDB runs on {th} thread{'' if int(th) == 1 else 's'}{lowered} with a memory limit of {mem}, "
            f"and spills to disk beyond it. "
            f"To change them: --threads N and --memory 64GB (or RUPPELL_DB_THREADS, RUPPELL_DB_MEMORY)",
            file=sys.stderr,
            flush=True,
        )
    return {"threads": str(th), "memory_limit": str(mem)}


def jdefault(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=str)
    return str(o)


def jdump(o) -> str:
    return json.dumps(o, default=jdefault)


# ---- what the database was built from --------------------------------------------------------


def source_files(src: str, fmt: str) -> List[str]:
    """The files a source's reader reads; their sizes and times decide whether a database is current."""
    from ruppell.birdeye.readers import _json_files

    if fmt == RUPPELL:
        from ruppell.engine import process_dirs

        out = []
        for d in process_dirs(src):
            for g in RECORD_GLOBS:
                out += glob.glob(os.path.join(d, g))
            out += glob.glob(os.path.join(os.path.dirname(d.rstrip("/\\")), "run.json"))
        return sorted({p for p in out if os.path.isfile(p)})
    if os.path.isfile(src):
        out = [src]
        if fmt == "rocprof":
            out += glob.glob(os.path.join(os.path.dirname(src) or ".", "*memory_copy_trace.csv"))
        return sorted(set(out))
    if fmt == "rocprof":
        ks = glob.glob(os.path.join(src, "**", "*kernel_trace.csv"), recursive=True)
        ms = [m for k in ks for m in glob.glob(os.path.join(os.path.dirname(k), "*memory_copy_trace.csv"))]
        return sorted(set(ks + ms))
    if fmt == "rocpd":
        from ruppell.birdeye.readers import rocpd_files

        return rocpd_files(src)
    return sorted(_json_files(src))


def fingerprint(src: str, fmt: str) -> str:
    h = hashlib.sha256()
    base = os.path.abspath(src)
    for p in source_files(src, fmt):
        st = os.stat(p)
        h.update(f"{os.path.relpath(os.path.abspath(p), base)}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:32]


#: The modules that decide what a database holds, by their path in the package: the engine and what it
#: decides by, the readers of every format, the classifier, each process's census part and its side of the
#: report, and the build itself. A database built by other code of theirs is rebuilt, not trusted; an edit
#: anywhere else (the command line, birdeye's tables, the viewer, the adapters) leaves it current.
CONTENT_MODULES = (
    "engine.py",
    "analysis/__init__.py",
    "analysis/copies.py",
    "analysis/graphs.py",
    "analysis/names.py",
    "analysis/nccl.py",
    "analysis/ops.py",
    "analysis/proc.py",
    "analysis/ranges.py",
    "analysis/records.py",
    "analysis/report.py",
    "analysis/steps.py",
    "slices.py",
    "workarounds.py",
    "versions.py",
    "limits.py",
    "classify.py",
    "census/__init__.py",
    "validate/report.py",
    "validate/schema.py",
    "validate/witness.py",
    "birdeye/readers.py",
    "birdeye/chrome_trace.py",
    "birdeye/kernels.py",
    "birdeye/kineto.py",
    "birdeye/parts.py",
    "birdeye/rocprofv3.py",
    "birdeye/ruppell_run.py",
    "db/builder.py",
    "db/insert.py",
    "db/sliced.py",
    "db/worker.py",
)
#: What those modules import from the package that does not decide a database's content, and why. A test
#: holds the two lists to the code: a new import of theirs is one or the other.
NOT_CONTENT = {
    "ruppell": "the package's own module, the runtime's API",
    "ruppell.adapters": "which adapters did not attach: read from the run directory when a report is assembled",
    "ruppell.cli": "the version and commit a database is stamped with",
    "ruppell.db": "the reading side",
    "ruppell.formats": "the names of the files a host reads, given when a file is written",
    "ruppell.phases": "the client's phases, applied when a census is assembled",
    "ruppell.refusal": "the refusals' classes",
    "ruppell.validate": "a package",
    "ruppell.validate.witness_sql": "the witness comparison, a reader of databases",
    "ruppell.view.index": "the viewer's bundle, which has a version of its own",
}


def code_text(src: str) -> str:
    """A module's code without what cannot change a result: its comments, its docstrings, blank lines and
    trailing space. Text, not a syntax tree, so that two Python versions give the same."""
    import ast
    import io
    import tokenize

    drop = set()
    for node in ast.walk(ast.parse(src)):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body:
            first = body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                drop.update(range(first.lineno, first.end_lineno + 1))
    comments = {
        t.start[0]: t.start[1]
        for t in tokenize.generate_tokens(io.StringIO(src).readline)
        if t.type == tokenize.COMMENT
    }
    out = []
    for i, line in enumerate(src.splitlines(), 1):
        if i in drop:
            continue
        line = (line[: comments[i]] if i in comments else line).rstrip()
        if line:
            out.append(line)
    return "\n".join(out)


def schemas_dir(pkg: str) -> Optional[str]:
    """Where the workload schemas of the package at ``pkg`` are: inside it, or beside the source tree's
    ``python`` directory. None when neither is there."""
    for d in (os.path.join(pkg, "schemas"), os.path.join(pkg, "..", "..", "schemas")):
        if os.path.isdir(d):
            return d
    return None


def content_digest(pkg: str) -> str:
    """The digest of the code that decides a database's content, in the package at ``pkg``: CONTENT_MODULES'
    code (code_text) and the workload schemas, which a process's side of the report is checked against."""
    h = hashlib.sha256()
    for rel in CONTENT_MODULES:
        with open(os.path.join(pkg, *rel.split("/")), encoding="utf-8") as fh:
            h.update(rel.encode())
            h.update(code_text(fh.read()).encode())
    schemas = schemas_dir(pkg)
    for name in sorted(n for n in (os.listdir(schemas) if schemas else []) if n.endswith(".json")):
        with open(os.path.join(schemas, name), "rb") as fh:
            h.update(name.encode())
            h.update(fh.read())
    return h.hexdigest()[:16]


@lru_cache(maxsize=1)
def code_digest() -> str:
    """This ruppell's content_digest: a database built by other code is rebuilt, not trusted."""
    return content_digest(PKG)


#: The switches the engine reads while it analyses (beside the analysis-time workarounds' own): a database
#: holds the result of one value of each. A test holds this list to the code.
ANALYSIS_SWITCHES = ("RUPPELL_UNTIMED_AFTER_COUNTER", "RUPPELL_WORKAROUNDS")


def analysis_switch_names() -> List[str]:
    """Every switch the analysis reads: ANALYSIS_SWITCHES, and each analysis-time workaround's switch, with
    its adapter's when it has one (ruppell.workarounds)."""
    from ruppell import workarounds

    names = set(ANALYSIS_SWITCHES)
    for w in workarounds.REGISTRY.values():
        if w.where == "analysis":
            names.update(n for n in (w.switch, w.adapter) if n)
    return sorted(names)


def analysis_switches() -> str:
    """The analysis switches set in this environment, with their values, as JSON: a part of a database's key.
    One built under RUPPELL_UNTIMED_AFTER_COUNTER=0 is not the one the default builds, and was reused as it."""
    return json.dumps({n: os.environ[n] for n in analysis_switch_names() if n in os.environ})


def wanted(src: str, fmt: str) -> Dict[str, str]:
    """The meta values a current database has."""
    from ruppell.classify import user

    rules = user()
    return {
        "schema_version": str(SCHEMA_VERSION),
        "fingerprint": fingerprint(src, fmt),
        "code_digest": code_digest(),
        "format": fmt,
        "classes": rules.digest if rules is not None else "",
        "analysis_switches": analysis_switches(),
    }


def stale_reason(path: str, want: Dict[str, str]) -> Optional[str]:
    """None when the database at ``path`` is current, else why not."""
    if not os.path.exists(path):
        return "none yet"
    duckdb, _ = need()
    try:
        con = duckdb.connect(path, read_only=True)
        try:
            meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        finally:
            con.close()
    except Exception as e:  # unreadable: another DuckDB's file, or a broken one
        log.debug("the database could not be read", exc_info=True)
        return f"unreadable ({type(e).__name__}: {str(e).splitlines()[0][:120]})"
    for k, why in (
        ("schema_version", "schema changed"),
        ("format", "format changed"),
        ("fingerprint", "records changed"),
        ("code_digest", "ruppell's analysis code changed"),
        ("classes", "the classes file's rules changed"),
        ("analysis_switches", "an analysis switch changed"),
    ):
        if meta.get(k, "") != want[k]:
            return why
    return None


# ---- the lock ----------------------------------------------------------------------------------


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock(path: str, wait_s: float) -> str:
    """A directory lock beside the database (mkdir is atomic, NFS included). A lock whose owner
    on this host is gone, or older than RUPPELL_DB_LOCK_S (6 h), is broken."""
    lk = path + ".lock"
    max_age = float(os.environ.get("RUPPELL_DB_LOCK_S", 6 * 3600))
    t0 = time.time()
    said = False
    while True:
        try:
            os.mkdir(lk)
            with open(os.path.join(lk, "owner"), "w") as f:
                f.write(f"{socket.gethostname()} {os.getpid()} {time.time():.0f}\n")
            return lk
        except FileExistsError:
            try:
                host, pid, ts = Path(lk, "owner").read_text().split()
                dead = (host == socket.gethostname() and not _alive(int(pid))) or time.time() - float(ts) > max_age
            except (OSError, ValueError):
                dead = time.time() - os.path.getmtime(lk) > 60  # created, owner not written yet
                host, pid = "?", "?"
            if dead:
                shutil.rmtree(lk, ignore_errors=True)
                continue
            if time.time() - t0 > wait_s:
                raise TimeoutError(f"{path}: another build holds {lk} ({host} pid {pid})")
            if not said:
                print(f"ruppell db: waiting for the build by {host} pid {pid}", file=sys.stderr)
                said = True
            time.sleep(2)


# ---- the per-process worker: ruppell.db.worker; here, how many of them at once ------------------


def _peak_rss_mb() -> Optional[float]:
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except (ImportError, OSError):
        return None


#: A worker's peak memory over its process's records on disk, for the default number of workers. Measured: 2.2
#: on a rank of a synthetic 8-rank capture (6.8 GB, 52 M dispatches: 14.8 GB), since the worker writes its part
#: a block of rows at a time; it was 4.4 there before, and 2.2 on a served run (docs/analysing-a-run.md). The
#: analysis is the peak now. Too high costs time; too low, the build is killed for memory.
WORKER_MEMORY_FACTOR = 3


def default_jobs(dirs: List[str]) -> int:
    """Workers at once (jobs_plan's number)."""
    return jobs_plan(dirs)[0]


def jobs_plan(dirs: List[str]) -> Tuple[int, Optional[str]]:
    """Workers at once: one per process, at most the cores, and as many as free memory holds at
    WORKER_MEMORY_FACTOR times the largest process's records each. Returns the number, and, when it is fewer than
    the processes, a line that says why and how to change it (None otherwise, or when RUPPELL_DB_JOBS set it)."""
    env = os.environ.get("RUPPELL_DB_JOBS")
    if env:
        return max(1, int(env)), None
    per = 0
    for d in dirs:
        per = max(per, sum(os.path.getsize(p) for g in RECORD_GLOBS for p in glob.glob(os.path.join(d, g))))
    avail = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
    except OSError:
        pass  # no /proc/meminfo: the memory does not limit the workers
    by_mem = max(1, avail // (WORKER_MEMORY_FACTOR * per)) if avail and per else len(dirs)
    cores = os.cpu_count() or 1
    jobs = max(1, min(len(dirs), cores, by_mem))
    if jobs >= len(dirs):
        return jobs, None
    limit = (
        f"{avail / 2**GIB_BITS:.0f} GB of memory free, at {WORKER_MEMORY_FACTOR} times a process's records "
        f"({per / 2**GIB_BITS:.1f} GB) a worker"
        if by_mem <= cores
        else f"{cores} cores"
    )
    return jobs, (
        f"ruppell db: {jobs} of {len(dirs)} workers at once ({limit}). To change it: --jobs N (or RUPPELL_DB_JOBS)"
    )


# ---- writing: ruppell.db.insert puts the rows in; here, the build that calls it ------------------


def _classes_rules() -> str:
    from ruppell.classify import user

    rules = user()
    return rules.text if rules is not None else ""


@dataclasses.dataclass(frozen=True)
class Options:
    """What a build may be asked beside its source, its format and its place: build's keywords, each with the
    default it had (build's docstring says what each asks)."""

    jobs: Optional[int] = None
    quiet: bool = False
    view: Optional[str] = None
    view_out: Optional[list] = None
    slice_dispatches: Optional[int] = None


@dataclasses.dataclass(frozen=True)
class _Source:
    """What a source gives its database, analysed or read: the run's info, the lists of names, the ranks and
    the steps with their kinds and fields, every recorded step, the parts to insert, each rank's other records,
    the processes with their markers and parts, and what the build records of how it went."""

    info: dict
    lists: dict
    ranks: list
    steps: dict
    kinds: list
    fields: list
    every: tuple
    inserts: list
    side: list
    procs: list
    pmarkers: list
    pparts: list
    stats: dict


def _analysed(src: str, parts_dir: str, o: Options):
    """Every process of a ruppell run through its worker (ruppell.db.worker), ``jobs`` of them at once. Returns
    the processes' directories, what each worker returned, and the number of workers."""
    jobs, quiet, view, view_out, slice_dispatches = o.jobs, o.quiet, o.view, o.view_out, o.slice_dispatches
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    from ruppell.engine import process_dirs, refuse_no_records
    from ruppell.db.worker import ruppell_worker

    dirs = process_dirs(src)
    if not dirs:
        refuse_no_records(src)
    if not jobs:
        jobs, why = jobs_plan(dirs)
        if why and not quiet:
            print(why, file=sys.stderr, flush=True)
    paths = [os.path.join(parts_dir, f"part-{i}.parquet") for i in range(len(dirs))]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(ruppell_worker, dirs, paths, [view] * len(dirs), [slice_dispatches] * len(dirs)))
    else:
        res = [ruppell_worker(d, p, view, slice_dispatches) for d, p in zip(dirs, paths)]
    if view and view_out is not None:
        view_out.extend(r.pop("view", None) for r in res)
    return dirs, res, jobs


def _run_info(src: str, res: list):
    """A ruppell run's info from what its workers returned: the cross-process report over every process, and
    the facts of the ones that ran kernels (refused when none did). Returns those processes' results and the
    info."""
    from ruppell.birdeye.readers import ruppell_finish, ruppell_info
    from ruppell.engine import merge_report

    merge = merge_report(
        [
            SimpleNamespace(
                proc=SimpleNamespace(
                    label=r["facts"]["label"],
                    context={"rank_batches": r["facts"].get("rank_batches")},
                    engine_steps_recorded=r["facts"].get("engine_steps_recorded"),
                ),
                step_list=r["facts"]["engine_steps"],
            )
            for r in res
        ]
    )
    work = [r for r in res if r["facts"]["has_work"]]
    if not work:
        raise NoWork(f"{src}: no process ran kernels")
    wf = [r["facts"] for r in work]
    info = ruppell_info(wf, merge, os.path.abspath(src))
    info["coverage"] = [r["coverage"] for r in work]
    ruppell_finish(info, wf)
    return work, info


def _worker_stats(res: list, work: list, metas: list, jobs: int, dirs: list) -> dict:
    """What a build records of a ruppell run's workers: the slices of each part, each worker's times and peak
    memory, and the rows of each rank's other records."""
    stats = {}
    stats["slices"] = [len(m["slices"]) if m.get("slices") else None for m in metas]
    stats["parts_s"] = [r.get("parts_s") for r in res]
    return {
        **stats,
        "jobs": jobs,
        "processes": len(dirs),
        "analysis_s": [r["analysis_s"] for r in res],
        "worker_s": [r["worker_s"] for r in res],
        "worker_peak_rss_mb": [r["peak_rss_mb"] for r in res],
        "side_s": [r.get("side_s") for r in res],
        "view_s": [r.get("view_s") for r in res],
        "side_rows": {t: [r["side"][t][1] for r in work] for t in (*SIDE_TABLES, *COUNTER_TABLES)},
    }


def _ruppell_source(src: str, parts_dir: str, o: Options) -> _Source:
    """A ruppell run as its database takes it: each process analysed by a worker, the cross-process report, and
    the parts' lists merged into the run's (readers.merge_plan)."""
    from ruppell.birdeye.readers import merge_plan

    dirs, res, jobs = _analysed(src, parts_dir, o)
    work, info = _run_info(src, res)
    metas = [r["part"] for r in work]
    plan = merge_plan(info, metas)
    lists = {k: plan[k] for k in ("names", "ops", "scopes", "sigs", "colls")}
    ranks, steps, kinds, fields = plan["ranks"], plan["steps"], plan["step_kinds"], plan["step_fields"]
    every = (plan["all_steps"], plan["all_step_phase"], plan["all_step_fields"])
    inserts = [(m["path"], plan["maps"][i], m, i, m["n"]) for i, m in enumerate(metas)]
    side = [(i, r["side"], r["side_dicts"]) for i, r in enumerate(work)]
    wi = {id(r): i for i, r in enumerate(work)}
    procs = [{**r["proc"], "rank": wi.get(id(r), -1)} for r in res]
    pmarkers = [r["markers"] for r in res]
    pparts = [r.get("parts") for r in res]
    stats = _worker_stats(res, work, metas, jobs, dirs)
    return _Source(info, lists, ranks, steps, kinds, fields, every, inserts, side, procs, pmarkers, pparts, stats)


def _whole_part(t, p0: str, pa) -> None:
    """A table read whole (birdeye's) as the one part of its database, in the part file's columns."""
    import pyarrow.parquet as pq

    n = len(t)
    pq.write_table(
        pa.table(
            {
                "seq": np.arange(n, dtype=np.int64),
                "rank": t.rank,
                "device": t.device,
                "stream": t.stream,
                "name": t.name,
                "start": t.start,
                "end": t.end,
                "kind": t.kind,
                "step": t.step,
                "scope": t.scope,
                "op": t.op,
                "sig": t.sig,
                "inst": t.inst,
                "launch": t.launch,
                "linked": t.linked,
                "coll": t.coll,
                **{k: t.extra[k].astype(dt) if k in t.extra else np.full(n, -1, dt) for k, dt in EXTRA_COLS.items()},
            }
        ),
        p0,
        compression="zstd",
    )


def _read_source(src: str, fmt: str, parts_dir: str, pa) -> _Source:
    """Any other source as its database takes it: read whole by its birdeye reader in this process, one part,
    and no process parts."""
    from ruppell.birdeye.readers import read

    t = read(src, fmt)
    info = t.info
    lists = {
        "names": t.names,
        "ops": t.ops,
        "scopes": t.scopes,
        "sigs": [json.dumps(s, sort_keys=True, default=str) for s in t.sigs],
        "colls": [json.dumps(c, sort_keys=True, default=str) for c in t.colls],
    }
    ranks, steps, kinds, fields = t.ranks, t.steps, t.step_kinds, t.step_fields
    # these sources know of no step but the ones they have kernels for: every step is a traced one
    # (the rows in the steps' own order here, with their phases and fields; the insert orders them)
    every = (
        {
            "rank": steps["rank"],
            "step": steps["step"],
            "kind": steps["kind"],
            "host_begin": np.full(len(fields), -1, np.int64),
            "host_end": np.full(len(fields), -1, np.int64),
            "traced": np.ones(len(fields), bool),
        },
        [None if f.get("phase") is None else str(f["phase"]) for f in fields],
        fields,
    )
    p0 = os.path.join(parts_dir, "part-0.parquet")
    n = len(t)
    nk = np.bincount(t.rank[t.kind == 0], minlength=len(t.ranks)) if n else np.zeros(len(t.ranks), np.int64)
    mr = t.markers.get("rank", np.zeros(0, np.int32))
    procs = [
        {
            "process": r.get("process"),
            "label": r.get("label"),
            "pid": r.get("pid"),
            "rank": i,
            "dispatches": int(nk[i]) + int((mr == i).sum()),
        }
        for i, r in enumerate(t.ranks)
    ]
    pmarkers = [
        {k: v[mr == i] for k, v in t.markers.items() if k != "rank"} if len(mr) else None for i in range(len(t.ranks))
    ]
    _whole_part(t, p0, pa)
    inserts = [(p0, None, {"inst_max": int(t.inst.max()) if n else -1}, 0, n)]
    side = []  # the other sources' API calls and ops are not read yet
    pparts = []  # nor is there an analysis of theirs to take a report or a census from
    return _Source(info, lists, ranks, steps, kinds, fields, every, inserts, side, procs, pmarkers, pparts, {})


def _fill(con, pa, s: _Source) -> bool:
    """The tables of a database from what its source gave (ruppell.db.insert), in the order they need each
    other. Returns whether the processes' parts went in."""
    from ruppell.db.insert import (
        _all_steps,
        _classes,
        _dicts,
        _insert_part,
        _insert_parts,
        _insert_procs,
        _insert_side,
        _insert_sliced_part,
    )

    lists, kinds, every, inserts, side, stats = s.lists, s.kinds, s.every, s.inserts, s.side, s.stats
    procs, pmarkers, pparts = s.procs, s.pmarkers, s.pparts
    con.execute(DDL)
    _dicts(con, pa, s)
    _all_steps(con, pa, every, kinds)
    # each part's op invocations are numbered after the parts before it: a part written whole says
    # how many it has; one written in slices is numbered as it goes in, and counted then
    seq_base = inst_base = 0
    for p, maps, part, rank_base, n in inserts:
        if part.get("slices"):
            _insert_sliced_part(con, pa, part, maps, (seq_base, rank_base, inst_base))
            inst_base = int(con.execute("SELECT coalesce(max(inst), -1) + 1 FROM activities").fetchall()[0][0])
        else:
            _insert_part(con, pa, p, maps, (seq_base, rank_base, inst_base))
            if n and part["inst_max"] >= 0:
                inst_base += part["inst_max"] + 1
        seq_base += n
    _classes(con, pa, lists)
    _insert_procs(con, pa, procs, pmarkers)
    has_parts = _insert_parts(con, pa, pparts)
    t_side = time.time()
    for rank, files, dicts in side:
        _insert_side(con, rank, files, dicts)
    stats["side_insert_s"] = round(time.time() - t_side, 2)
    return has_parts


def _meta(con, s: _Source, has_parts: bool, origin: tuple) -> Dict[str, str]:
    """A built database's meta: what a current one has (``wanted``), what built it and when, its counts, and the
    run's info. ``origin``: the wanted values, the source, and when the build began."""
    want, src, t0 = origin
    duckdb, _ = need()
    info, kinds, fields, stats = s.info, s.kinds, s.fields, s.stats
    rows, t0_ns = con.execute("SELECT count(*), coalesce(min(start_ns), 0) FROM activities").fetchall()[0]
    counter_steps = sum(1 for f in fields if "counters" in f)
    return {
        **want,
        "ruppell_version": _version(),
        "ruppell_commit": _commit() or "",
        "duckdb_version": duckdb.__version__,
        "source": os.path.abspath(src),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_s": f"{time.time() - t0:.2f}",
        "rows": str(rows),
        "t0_ns": str(t0_ns),
        "counter_steps": str(counter_steps),
        "parts": "1" if has_parts else "0",
        "build_peak_rss_mb": str(_peak_rss_mb()),
        "step_kinds": jdump(list(kinds)),
        "info": jdump(info),
        "build": jdump(stats),
        # a host's rules the categories were decided with (ruppell.classify.Rules), as recorded
        "classes_rules": _classes_rules(),
    }


def build(src: str, fmt: str, path: str, **options) -> dict:
    """Build the database of ``src`` at ``path`` (the caller holds the lock). Returns its meta.
    With ``view`` (a ruppell run), the workers also write the viewer's index columns there, and
    their parts (index_proc's, one per process, None for one without kernels) go in ``view_out``.
    ``slice_dispatches`` (or RUPPELL_DB_SLICE_DISPATCHES): each process of a ruppell run is analysed in
    slices of about that many dispatches (ruppell.db.sliced), for a process whose worker does not fit in
    memory. The database is the same. Not with ``view``: the viewer's index needs a process whole."""
    o = Options(**options)
    quiet, view, slice_dispatches = o.quiet, o.view, o.slice_dispatches
    if slice_dispatches is None and os.environ.get("RUPPELL_DB_SLICE_DISPATCHES"):
        slice_dispatches = int(os.environ["RUPPELL_DB_SLICE_DISPATCHES"])
    if view:
        slice_dispatches = None
    o = dataclasses.replace(o, slice_dispatches=slice_dispatches)
    duckdb, pa = need()
    t0 = time.time()
    want = wanted(src, fmt)
    tmp = f"{path}.tmp-{os.getpid()}"
    parts_dir = f"{path}.parts-{os.getpid()}"
    for p in (tmp, tmp + ".wal"):
        if os.path.exists(p):
            os.remove(p)
    os.makedirs(parts_dir, exist_ok=True)
    try:
        s = _ruppell_source(src, parts_dir, o) if fmt == RUPPELL else _read_source(src, fmt, parts_dir, pa)
        con = duckdb.connect(tmp)
        try:
            limits(con, quiet=quiet)
            con.execute(f"SET temp_directory = '{os.path.join(parts_dir, 'spill')}'")
            has_parts = _fill(con, pa, s)
            meta = _meta(con, s, has_parts, (want, src, t0))
            con.register("_meta", pa.table({"key": list(meta), "value": [meta[k] for k in meta]}))
            con.execute("INSERT INTO meta SELECT * FROM _meta")
            con.unregister("_meta")
            con.execute("CHECKPOINT")
        finally:
            con.close()
        os.replace(tmp, path)
    finally:
        shutil.rmtree(parts_dir, ignore_errors=True)
        for p in (tmp, tmp + ".wal"):
            if os.path.exists(p):
                os.remove(p)
    if not quiet:
        print(f"ruppell db: {path}: {meta['rows']} rows, built in {meta['build_s']} s", file=sys.stderr)
    return meta


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("ruppell")  # the package's name, not the format's
    except Exception:
        log.debug("the package's version is not known", exc_info=True)
        return ""


def _commit() -> Optional[str]:
    try:
        from ruppell.cli import _commit as c

        return c()
    except Exception:
        log.debug("the package's commit is not known", exc_info=True)
        return None
