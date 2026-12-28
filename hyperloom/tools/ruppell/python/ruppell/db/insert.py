# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a build puts into a source's database (ruppell.db.builder), a table or a part at a time: the name
tables and the steps, every recorded step, each part's rows into activities (ids remapped from part-local to
the table's as DuckDB copies them in), the categories, the processes with their markers, each process's side
of the report and its census part, and its other records.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np

from ruppell.db.builder import COUNTER_TABLES, EXTRA_COLS, LISTED_COLS, PART_TABLES, SIDE_TABLES, jdump

GRAPH = "graph"
#: a single quote: SQL doubles it inside a quoted string
QUOTE = chr(39)


def _all_steps(con, pa, recorded: tuple, step_kinds: List[str]):
    """all_steps: every step each rank recorded (readers.merge_plan's ``all_steps``, with each row's phase
    and fields). A host time that was not recorded is NULL; a row's fields are JSON text, or a dict to write
    as one."""
    every, phase, fields = recorded

    def times(v):
        v = np.asarray(v, np.int64)
        return pa.array(v, pa.int64(), mask=v < 0)

    con.register(
        "_a",
        pa.table(
            {
                "rank": every["rank"].astype(np.int32),
                "step": every["step"].astype(np.int64),
                "kind_id": every["kind"].astype(np.int32),
                "kind": pa.array([step_kinds[k] for k in every["kind"].tolist()], pa.string()),
                "phase": pa.array(phase, pa.string()),
                "host_begin_ns": times(every["host_begin"]),
                "host_end_ns": times(every["host_end"]),
                "traced": every["traced"].astype(bool),
                "fields": pa.array([f if isinstance(f, str) else jdump(f) for f in fields], pa.string()),
            }
        ),
    )
    con.execute("INSERT INTO all_steps SELECT * FROM _a ORDER BY rank, step")
    con.unregister("_a")


def _classes(con, pa, lists: dict) -> None:
    """The category of each (kernel name, op, scope) that occurs in the activities: its name's, and where the
    name gives no hint, or says only top-k, what the op and the module say (ruppell.classify). The views
    `kernels` and `copies` read it; `names.category` stays the name's own."""
    from ruppell.classify import classes

    tri = con.execute("SELECT DISTINCT name_id, op_id, scope_id FROM activities ORDER BY ALL").fetchall()
    cats = classes(lists["names"], lists["ops"], lists["scopes"], tri)
    con.register(
        "_c",
        pa.table(
            {
                "name_id": np.array([t[0] for t in tri], np.int32),
                "op_id": np.array([t[1] for t in tri], np.int32),
                "scope_id": np.array([t[2] for t in tri], np.int32),
                "category": pa.array(cats, pa.string()),
            }
        ),
    )
    con.execute("INSERT INTO classes SELECT * FROM _c")
    con.unregister("_c")


def _names(con, pa, names: List[str]) -> None:
    """names: each kernel name, with its short form and the category its name alone gives."""
    from ruppell.classify import by_name
    from ruppell.engine import short_name

    con.register(
        "_n",
        pa.table(
            {
                "name_id": np.arange(len(names), dtype=np.int32),
                "name": pa.array(names, pa.string()),
                "short_name": pa.array([short_name(x) for x in names], pa.string()),
                "category": pa.array([by_name(x) for x in names], pa.string()),
            }
        ),
    )
    con.execute("INSERT INTO names SELECT * FROM _n")


def _ops_scopes(con, pa, lists: dict) -> None:
    """ops and scopes: the lists as they are, each under its place in the list."""
    for tbl, col, key in (("ops", "op", "ops"), ("scopes", "scope", "scopes")):
        v = lists[key]
        con.register("_d", pa.table({f"{col}_id": np.arange(len(v), dtype=np.int32), col: pa.array(v, pa.string())}))
        con.execute(f"INSERT INTO {tbl} SELECT * FROM _d")


def _sigs(con, pa, sigs: List[str]) -> None:
    """sigs: each signature's JSON text, with its dims and its types apart."""
    dec = [json.loads(s) for s in sigs]
    con.register(
        "_s",
        pa.table(
            {
                "sig_id": np.arange(len(sigs), dtype=np.int32),
                "sig": pa.array(sigs, pa.string()),
                "dims": pa.array([jdump(x[0]) if len(x) > 0 else None for x in dec], pa.string()),
                "types": pa.array([jdump(x[1]) if len(x) > 1 else None for x in dec], pa.string()),
            }
        ),
    )
    con.execute("INSERT INTO sigs SELECT * FROM _s")


def _colls(con, pa, colls: List[str]) -> None:
    """colls: each collective call's JSON text, with its fields as columns (NULL where a call has none, or
    a count that is no number)."""
    cd = [json.loads(c) for c in colls]

    def num(c, k):
        try:
            return int(c.get(k)) if c.get(k) is not None else None
        except (TypeError, ValueError):
            return None

    def txt(c, k):
        return None if c.get(k) is None else str(c.get(k))

    con.register(
        "_c",
        pa.table(
            {
                "coll_id": np.arange(len(colls), dtype=np.int32),
                "call": pa.array(colls, pa.string()),
                **{k: pa.array([txt(c, k) for c in cd], pa.string()) for k in ("op", "backend", "dtype")},
                **{k: pa.array([num(c, k) for c in cd], pa.int64()) for k in ("numel", "bytes")},
                "world": pa.array([num(c, "world") for c in cd], pa.int32()),
                **{k: pa.array([txt(c, k) for c in cd], pa.string()) for k in ("algo", "proto")},
                "channels": pa.array([num(c, "channels") for c in cd], pa.int32()),
            }
        ),
    )
    con.execute("INSERT INTO colls SELECT * FROM _c")


def _ranks(con, pa, ranks: List[dict]) -> None:
    """ranks: each rank's label, number, process and pid, and all it says of itself as JSON text."""

    def opt_int(v):
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    con.register(
        "_r",
        pa.table(
            {
                "rank": np.arange(len(ranks), dtype=np.int32),
                "label": pa.array([r.get("label") for r in ranks], pa.string()),
                "rank_number": pa.array([opt_int(r.get("rank")) for r in ranks], pa.int32()),
                "process": pa.array(
                    [None if r.get("process") is None else str(r.get("process")) for r in ranks], pa.string()
                ),
                "pid": pa.array([opt_int(r.get("pid")) for r in ranks], pa.int64()),
                "info": pa.array([jdump(r) for r in ranks], pa.string()),
            }
        ),
    )
    con.execute("INSERT INTO ranks SELECT * FROM _r")


def _steps(con, pa, steps: dict, step_kinds: List[str], step_fields: List[dict]) -> None:
    """steps: the traced steps in their order, each with its kind and its fields as JSON text."""
    ns = len(steps["step"])
    con.register(
        "_t",
        pa.table(
            {
                "seq": np.arange(ns, dtype=np.int32),
                "rank": steps["rank"].astype(np.int32),
                "step": steps["step"].astype(np.int64),
                "start_ns": steps["start"].astype(np.int64),
                "end_ns": steps["end"].astype(np.int64),
                "kind_id": steps["kind"].astype(np.int32),
                "kind": pa.array([step_kinds[k] for k in steps["kind"].tolist()], pa.string()),
                "fields": pa.array([jdump(f) for f in step_fields], pa.string()),
            }
        ),
    )
    con.execute("INSERT INTO steps SELECT * FROM _t")


def _dicts(con, pa, s) -> None:
    """The name tables (names, ops, scopes, sigs, colls), the ranks and the steps of a source as the build
    holds it (ruppell.db.builder's _Source)."""
    lists = s.lists
    _names(con, pa, lists["names"])
    _ops_scopes(con, pa, lists)
    _sigs(con, pa, lists["sigs"])
    _colls(con, pa, lists["colls"])
    _ranks(con, pa, s.ranks)
    _steps(con, pa, s.steps, s.kinds, s.fields)
    for v in ("_n", "_d", "_s", "_c", "_r", "_t"):
        con.unregister(v)


def _insert_part(con, pa, path: str, maps: Optional[Dict[str, np.ndarray]], bases: tuple):
    """A part's rows into activities: ids through ``maps`` (part-local to global), seq and rank
    offset, ordered by start within the part (the table is sorted by rank, then start)."""
    seq_base, rank_base, inst_base = bases  # where this part's rows, ranks and op invocations start
    joins, sel = [], {}
    for c in LISTED_COLS:
        if maps is None:
            sel[c] = f"p.{c}"
            continue
        m = maps[c]
        con.register(f"_m_{c}", pa.table({"l": np.arange(len(m), dtype=np.int32), "g": m.astype(np.int32)}))
        joins.append(f"LEFT JOIN _m_{c} m_{c} ON m_{c}.l = p.{c}")
        sel[c] = f"coalesce(m_{c}.g, -1)"
    extra = ", ".join(f"p.{c}" for c in EXTRA_COLS)
    con.execute(f"""
        INSERT INTO activities
        SELECT p.seq + {seq_base}, p.rank + {rank_base}, p.device, p.stream, {sel["name"]}, p.start, p."end",
               p.kind, p.step, {sel["scope"]}, {sel["op"]}, {sel["sig"]},
               CASE WHEN p.inst >= 0 THEN p.inst + {inst_base} ELSE -1 END, p.launch, p.linked, {sel["coll"]},
               {extra}
        FROM read_parquet('{path.replace("'", "''")}') p {" ".join(joins)}
        ORDER BY p.rank, p.start, p.seq""")
    if maps is not None:
        for c in LISTED_COLS:
            con.unregister(f"_m_{c}")


def _insert_sliced_part(con, pa, part: dict, maps: Dict[str, np.ndarray], bases: tuple):
    """A part written a slice of its process at a time (ruppell.db.sliced) into activities. Each slice's
    rows hold the slice's own list positions and graph index: they go through the slice's maps to the
    part's ids, and those through ``maps`` to the table's. The op invocations are numbered here, over the
    whole part: the rows carry the invocation's key, and the keys are numbered in their order, which is how
    a part written whole numbers them (readers.RuppellPart).

    Nothing here holds the part's rows in memory: the distinct keys are sorted into a table of their own
    (three narrow columns; a row's number in it is the invocation's), and the rows are joined to it and
    sorted in one insert, a sort and a join that DuckDB spills to disk. A window over the rows (dense_rank)
    held them all: 32 GB for a rank of 52 M rows, where its workers needed 7."""
    seq_base, rank_base, inst_base = bases  # where this part's rows, ranks and op invocations start
    files = "[" + ", ".join("'" + s["path"].replace("'", "''") + "'" for s in part["slices"]) + "]"
    cols = list(LISTED_COLS) + [GRAPH]
    joins, sel = [], {}
    for c in cols:
        sl, lo, gl = [], [], []
        for j, s in enumerate(part["slices"]):
            m = np.asarray(s["maps"][c], np.int64)
            if c != GRAPH:  # the part's ids to the table's (-1: none)
                g = np.asarray(maps[c], np.int64)
                m = np.where(m >= 0, g[np.clip(m, 0, max(len(g) - 1, 0))] if len(g) else -1, -1)
            sl.append(np.full(len(m), j, np.int16))
            lo.append(np.arange(len(m), dtype=np.int32))
            gl.append(m.astype(np.int32))
        con.register(
            f"_m_{c}", pa.table({"slice": np.concatenate(sl), "l": np.concatenate(lo), "g": np.concatenate(gl)})
        )
        joins.append(f"LEFT JOIN _m_{c} m_{c} ON m_{c}.slice = p.slice AND m_{c}.l = p.{c}")
        sel[c] = f"coalesce(m_{c}.g, -1)"
    con.execute(f"""
        CREATE TEMP TABLE _inst AS
        SELECT DISTINCT inst_type, inst_k1, inst_k2 FROM read_parquet({files})
        ORDER BY inst_type, inst_k1, inst_k2""")
    extra = ", ".join((sel["graph"] if c == GRAPH else f"p.{c}") for c in EXTRA_COLS)
    con.execute(f"""
        INSERT INTO activities
        SELECT p.seq + {seq_base}, p.rank + {rank_base}, p.device, p.stream, {sel["name"]}, p.start, p."end",
               p.kind, p.step, {sel["scope"]}, {sel["op"]}, {sel["sig"]}, i.rowid + {inst_base}, p.launch, p.linked,
               {sel["coll"]}, {extra}
        FROM read_parquet({files}) p
        JOIN _inst i ON i.inst_type = p.inst_type AND i.inst_k1 = p.inst_k1 AND i.inst_k2 = p.inst_k2
        {" ".join(joins)}
        ORDER BY p.rank, p.start, p.seq""")
    con.execute("DROP TABLE _inst")
    for c in cols:
        con.unregister(f"_m_{c}")


def _insert_parts(con, pa, parts: List[Optional[dict]]) -> bool:
    """Every process's parts (write_parts), in the processes' order, under their ``proc``. Nothing, and False,
    when a process has none: a process analysed in slices has no report of its own."""
    if not parts or any(p is None for p in parts):
        return False
    con.register(
        "_pp",
        pa.table(
            {
                "proc": np.arange(len(parts), dtype=np.int32),
                "label": pa.array([json.loads(p["report"])["label"] for p in parts], pa.string()),
                "report": pa.array([p["report"] for p in parts], pa.string()),
                "census": pa.array([p["census"] for p in parts], pa.string()),
            }
        ),
    )
    con.execute("INSERT INTO proc_parts SELECT * FROM _pp")
    con.unregister("_pp")
    for i, p in enumerate(parts):
        for t, (path, n) in p["files"].items():
            if n:
                con.execute(
                    f"INSERT INTO {t} SELECT {i}, {', '.join(PART_TABLES[t])} "
                    f"FROM read_parquet('{path.replace(QUOTE, QUOTE * 2)}') ORDER BY seq"
                )
    return True


def _insert_side(con, rank: int, files: dict, dicts: dict):
    """A process's API calls, CPU ops and ranges (in file order: each is mostly in time order per
    thread, and a sort of a rank's 136 M API calls would cost more than it saves), and its name
    tables, under its rank."""
    for t, (path, n) in files.items():
        if n:
            cols = ", ".join(c for c, _, _ in (SIDE_TABLES.get(t) or COUNTER_TABLES[t])[1])
            con.execute(f"INSERT INTO {t} SELECT {rank}, {cols} FROM read_parquet('{path.replace(QUOTE, QUOTE * 2)}')")
    for t, rows in dicts.items():
        if rows:
            ph = ", ".join("?" * (len(rows[0]) + 1))
            con.executemany(f"INSERT INTO {t} VALUES ({ph})", [(rank,) + tuple(r) for r in rows])


def _insert_procs(con, pa, procs: List[dict], markers: List[Optional[dict]]):
    """procs (one row per process, in order) and their markers."""
    con.register(
        "_p",
        pa.table(
            {
                "proc": np.arange(len(procs), dtype=np.int32),
                "rank": np.array([r["rank"] for r in procs], np.int32),
                "process": pa.array(
                    [None if r.get("process") is None else str(r["process"]) for r in procs], pa.string()
                ),
                "label": pa.array([r.get("label") for r in procs], pa.string()),
                "pid": pa.array([None if r.get("pid") is None else int(r["pid"]) for r in procs], pa.int64()),
                "platform": pa.array([r.get("platform") for r in procs], pa.string()),
                "dispatches": pa.array([r.get("dispatches") for r in procs], pa.int64()),
                "copies_recorded": pa.array([r.get("copies_recorded") for r in procs], pa.bool_()),
                "detail_toggles": pa.array([r.get("detail_toggles") for r in procs], pa.int64()),
            }
        ),
    )
    con.execute("INSERT INTO procs SELECT * FROM _p")
    con.unregister("_p")
    for i, m in enumerate(markers):
        if m is None or not len(m["start"]):
            continue
        con.register(
            "_mk",
            pa.table(
                {
                    "proc": np.full(len(m["start"]), i, np.int32),
                    "seq": m["seq"],
                    "start_ns": m["start"],
                    "end_ns": m["end"],
                    "dispatch_id": m["dispatch_id"],
                    "kernel_id": m["kernel_id"],
                    "corr": m["corr"],
                    "queue": m["queue"],
                    "code": m["code"],
                    "name": pa.array(m["name"].tolist(), pa.string()),
                }
            ),
        )
        con.execute("INSERT INTO markers SELECT * FROM _mk")
        con.unregister("_mk")
