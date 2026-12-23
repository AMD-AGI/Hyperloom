# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""birdeye: ruppell's basic built-in report (for analysis in production, export to TraceLens).

    python -m ruppell birdeye SRC [--format auto|ruppell|rocprof|kineto] [--steps A:B | --window START:END]
                                  [--phase NAME=START:END] [--rank N] [--out DIR] [--short-us 10] [--top 30]
                                  [--comm ruppell|tracelens]
    python -m ruppell birdeye-compare OUT_DIR SRC_OR_DIR... [--tags a,b,...]

SRC is a ruppell run directory, ruppell's Chrome trace, a PyTorch profiler
(Kineto) trace (`.json`, `.json.gz`, or a directory of per-rank files), or a
rocprofv3 kernel-trace CSV (or the directory holding them). Every source
becomes one normalized kernel table
(`readers.py`); the tables (`analyses.py`) carry TraceLens's sheet and column
names where the meaning is the same, and the report (`report.py`) writes
`OUT/<sheet>.csv`, `OUT/birdeye.json` and `OUT/REPORT.md`. `compare.py`
merges several reports. docs/birdeye.md says what each table means.
"""

from __future__ import annotations

import dataclasses
import os
import time
from typing import Any, Dict, Optional, Tuple
from ruppell.refusal import Refusal

#: a source's format when it is to be found from the source itself
AUTO = "auto"
#: seconds are written to the millisecond
S_DECIMALS = 3


def default_out(src: str) -> str:
    src = src.rstrip("/\\")
    if os.path.isdir(src):
        return os.path.join(src, "birdeye")
    base = src
    for ext in (".gz", ".json", ".sqlite", ".csv"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
    return base + "_birdeye"


def analysis_commit() -> Optional[str]:
    from ruppell.cli import _commit

    return _commit()


def counter_steps(st: dict, fields: list):
    """Which steps are counter steps (gray-parrot: steps whose fields name a counter group), and
    which to leave out: those, whose kernels counting serialized, so every time column leaves
    them out, as the engine does, and the step after each (RUPPELL_UNTIMED_AFTER_COUNTER=0 keeps it).
    Step ids are per rank."""
    import numpy as np

    cs = np.array(["counters" in f for f in fields], bool)
    drop = cs.copy()
    if cs.any() and os.environ.get("RUPPELL_UNTIMED_AFTER_COUNTER", "1") != "0":
        for r in np.unique(st["rank"]).tolist():
            idx = np.nonzero(st["rank"] == r)[0]
            idx = idx[np.argsort(st["start"][idx], kind="stable")]
            for a, b in zip(idx.tolist(), idx[1:].tolist()):
                if cs[a] and not cs[b]:
                    drop[b] = True
    return cs, drop


def parse_window(spec: Optional[str]):
    """``START:END`` in seconds as ``((relative, value) or None, (relative, value) or None)``. An end
    left empty is open. ``+N`` counts from the source's first engine step (the first step a served
    engine runs, when the load begins), or its first step when it has no engine steps; a plain number
    is on ``--phase``'s clock (realtime, that is Unix, seconds for a ruppell run, else seconds from the
    source's first activity)."""
    if not spec:
        return None
    if ":" not in spec:
        raise Refusal(
            f"--window {spec}: START:END in seconds, either end may be empty (+N: from the first engine step)"
        )

    def end(x: str):
        x = x.strip()
        if not x:
            return None
        try:
            return (x.startswith("+"), float(x))
        except ValueError:
            raise Refusal(f"--window {spec}: {x!r} is not a number of seconds") from None

    lo, _, hi = spec.partition(":")
    w = (end(lo), end(hi))
    if w == (None, None):
        raise Refusal(f"--window {spec}: give a start, an end or both")
    return w


def window_steps(st: dict, keep, clock: tuple, window, fields: Optional[list] = None) -> dict:
    """The steps that start inside a time window, as the step-id range ``--steps`` takes: what
    ``--window`` cuts a source to. Step ids run in time order, so the steps between the first and the
    last that start in the window are the window's. Seconds are ``--phase``'s: through a ruppell
    process's clock pairs, else from the source's first activity (``clock``: the ranks, and that
    activity's time)."""
    import numpy as np

    ranks, t0_ns = clock
    if not keep.any():
        raise Refusal("--window given, but the source has no steps")
    off = np.array(
        [
            (ranks[r].get("clock_offset_ns") if ranks[r].get("clock_offset_ns") is not None else t0_ns)
            for r in st["rank"].tolist()
        ],
        dtype=np.int64,
    )
    sec = (st["start"] - off) / 1e9
    engine = keep & np.array([f.get("phase") == "engine" for f in fields], bool) if fields else keep
    first = float(sec[engine if engine.any() else keep].min())
    lo, hi = (None if e is None else (first + e[1] if e[0] else e[1]) for e in window)
    sel = keep.copy()
    if lo is not None:
        sel &= sec >= lo
    if hi is not None:
        sel &= sec < hi
    if not sel.any():
        last = float(sec[keep].max())
        raise Refusal(
            f"--window: no step starts in it; on that clock the source's first engine step starts at "
            f"{first:.3f} s and its last step at {last:.3f} s ({last - first:.1f} s later)"
        )
    ids = st["step"][sel]
    return {
        "steps": [int(ids.min()), int(ids.max())],
        "steps_in_window": int(sel.sum()),
        "start_s": lo,
        "end_s": hi,
        "first_engine_step_s": first,
        "from_first_step_s": [
            round(float(sec[sel].min()) - first, S_DECIMALS),
            round(float(sec[sel].max()) - first, S_DECIMALS),
        ],
    }


def scope_cut(scopes: list, pattern: str) -> dict:
    """``--scope PATTERN`` against a source's scopes: {"pattern", "ids": the scope ids it names, "negated",
    "none": whether it names the activities under no scope, "scopes": how many it names, "of": how many the
    source has}.

    PATTERN is a glob (``*`` any run of characters, dots included; ``?`` one; ``[...]`` a set) that a whole
    scope must match: the scope as recorded, or without the backward pass's mark, so a module's name takes
    both of its passes and ``bwd:*`` the backward pass alone. A module's name from `module_by_step_kind`
    (``model.layers.*.mlp``) is such a pattern; end it with ``*`` to take what is under the module too.
    ``(no module)`` names the activities under no scope. A leading ``!`` takes everything but what the rest
    names."""
    from fnmatch import fnmatchcase

    from ruppell.birdeye.analyses import NO_MODULE
    from ruppell.classify import BACKWARD

    negated = pattern.startswith("!")
    pat = pattern[1:] if negated else pattern
    if not pat:
        raise Refusal(f"--scope {pattern}: give a pattern")
    none = pat == NO_MODULE
    ids = (
        []
        if none
        else [
            i
            for i, sc in enumerate(scopes)
            if fnmatchcase(sc, pat) or (sc.startswith(BACKWARD) and fnmatchcase(sc[len(BACKWARD) :], pat))
        ]
    )
    if not ids and not none:
        some = ", ".join(sorted(scopes, key=len)[:6])
        raise Refusal(
            f"--scope {pattern}: no scope matches"
            + (f"; the source's scopes are like: {some}" if some else ": the source has no scopes")
        )
    return {"pattern": pattern, "ids": ids, "negated": negated, "none": none, "scopes": len(ids), "of": len(scopes)}


@dataclasses.dataclass(frozen=True)
class SourceOptions:
    """What source may be asked beside the source, its format and a range of steps: its keywords, each with
    the default it had (source's docstring says what each asks)."""

    keep_counter_steps: bool = False
    window: Any = None
    scope: Optional[str] = None


def _opened(src: str, fmt: str) -> tuple:
    """The source's database (built on first use), attached read-only as ``d`` to a connection of its own.
    Returns the connection, the database's path, and whether it was built now."""
    from ruppell import db
    from ruppell.db.builder import limits, need

    duckdb, _ = need()
    path, built = db.ensure(src, fmt)
    con = duckdb.connect()
    limits(con)
    # a whole run's tables spill to disk when they outgrow memory
    import tempfile

    con.execute(f"SET temp_directory = '{os.path.join(tempfile.gettempdir(), f'ruppell-duckdb-{os.getpid()}')}'")
    con.execute(f"ATTACH '{path.replace(chr(39), chr(39) * 2)}' AS d (READ_ONLY)")
    return con, path, built


def _lists(con) -> tuple:
    """A database's lists: the names, ops, scopes, signatures, collective calls and ranks."""
    import json

    lst = lambda q: [x[0] for x in con.execute(q).fetchall()]  # noqa: E731
    names = lst("SELECT name FROM d.names ORDER BY name_id")
    ops = lst("SELECT op FROM d.ops ORDER BY op_id")
    scopes = lst("SELECT scope FROM d.scopes ORDER BY scope_id")
    sigs = [tuple(json.loads(x)) for x in lst("SELECT sig FROM d.sigs ORDER BY sig_id")]
    colls = [json.loads(x) for x in lst("SELECT call FROM d.colls ORDER BY coll_id")]
    ranks = [json.loads(x) for x in lst("SELECT info FROM d.ranks ORDER BY rank")]
    return names, ops, scopes, sigs, colls, ranks


def _traced_steps(con) -> tuple:
    """A database's traced steps, in their order, and each one's fields."""
    import json

    import numpy as np

    r = con.execute("SELECT rank, step, start_ns, end_ns, kind_id, fields FROM d.steps ORDER BY seq").fetchnumpy()
    st = {
        "rank": np.asarray(r["rank"]).astype(np.int32),
        "step": np.asarray(r["step"]).astype(np.int64),
        "start": np.asarray(r["start_ns"]).astype(np.int64),
        "end": np.asarray(r["end_ns"]).astype(np.int64),
        "kind": np.asarray(r["kind_id"]).astype(np.int32),
    }
    fields = [json.loads(f) for f in r["fields"].tolist()]
    return st, fields


def _info(meta: dict) -> dict:
    """The run's info from a database's meta, with its first activity's time and the host's rules its
    categories were decided with."""
    import json

    info = json.loads(meta["info"])
    info["t0_ns"] = int(meta["t0_ns"])
    if meta.get("classes_rules"):
        # the host's rules the database's categories were decided with
        from ruppell.classify import ENV

        info["classes"] = {
            "file": os.environ.get(ENV),
            "rules": len(json.loads(meta["classes_rules"])["rules"]),
            "digest": meta.get("classes"),
        }
    return info


def _dropped(con, st: dict, fields: list, keep_counter_steps: bool, info: dict) -> tuple:
    """The counter steps a source is read without (none with ``keep_counter_steps``). Returns which steps stay,
    and the join that leaves the others' activities out."""
    import numpy as np

    from ruppell.db.builder import need

    _, pa = need()
    cs, drop = counter_steps(st, fields)
    if keep_counter_steps:
        drop[:] = False
    keep = ~drop
    if drop.any():
        info["counter_steps_left_out"] = int(drop.sum())
    join = ""
    if drop.any():
        con.register("_drop", pa.table({"rank": st["rank"][drop].astype(np.int64), "step": st["step"][drop]}))
        join = "ANTI JOIN _drop x ON x.rank = a.rank AND x.step = a.step AND a.step >= 0"
    return keep, join


def _every(con, where: str, st: dict, fields: list, in_window) -> dict:
    """Every recorded step inside the cut, counter steps too."""
    from ruppell import db
    from ruppell.birdeye.readers import all_steps_of_steps

    every = db.read_all_steps(con, "d", where.replace("a.step", "step"))
    if every is None:  # a database from before the table: its steps are what it knows
        every = all_steps_of_steps(
            {k: v[in_window] for k, v in st.items()}, [f for f, k in zip(fields, in_window.tolist()) if k]
        )
    return every


def _scoped(con, scopes: list, scope: str, where: str, info: dict) -> str:
    """``where`` with the cut to the activities under the scopes ``scope`` names, which the info then says."""
    import numpy as np

    from ruppell.db.builder import need

    _, pa = need()
    cut = scope_cut(scopes, scope)
    con.register("_scope", pa.table({"scope_id": np.array(cut["ids"], np.int32)}))
    named = "a.scope_id < 0" if cut["none"] else "a.scope_id IN (SELECT scope_id FROM _scope)"
    where = (where + " AND " if where else "WHERE ") + (f"NOT ({named})" if cut["negated"] else named)
    info["scope_cut"] = {k: v for k, v in cut.items() if k != "ids"}
    return where


def _view(con, src: str, cut: str, steps, scope) -> None:
    """The view ``activities``: the database's under ``cut`` (the join that leaves the counter steps out, and
    the steps and the scope asked for). Refused when nothing is left."""
    con.execute(f"CREATE VIEW activities AS SELECT a.* FROM d.activities a {cut}")
    if steps is not None and not con.execute("SELECT count(*) FROM activities").fetchall()[0][0]:
        raise Refusal(
            f"{src}: no activity in steps {steps[0]}:{steps[1]}"
            + (f" under --scope {scope}" if scope is not None else "")
        )
    if scope is not None and not con.execute("SELECT count(*) FROM activities").fetchall()[0][0]:
        raise Refusal(f"{src}: --scope {scope}: no activity under it")


def source(src: str, fmt: str = AUTO, steps: Optional[Tuple[int, int]] = None, **asked):
    """A source as birdeye's tables read it (analyses.Source): its database (ruppell.db, built on
    first use, reused while the source is unchanged), without counter steps (with them:
    ``keep_counter_steps``), cut to steps A..B (step ids) if given, or to the steps that start in a
    time window (``window``: parse_window's; ``info["time_window"]`` says which steps that was). The rows
    stay in the database; the view ``activities`` selects them. Every recorded step (``all_steps``) is cut
    to the same step ids, and keeps the counter steps: they are steps the run ran. ``scope`` (scope_cut's
    pattern) cuts the activities to those under the scopes it names; the steps stay, every one."""
    import json

    import numpy as np

    from ruppell.birdeye.analyses import Parts, Source
    from ruppell.db.builder import need

    o = SourceOptions(**asked)
    keep_counter_steps, window, scope = o.keep_counter_steps, o.window, o.scope
    _, pa = need()
    t_start = time.time()
    con, path, built = _opened(src, fmt)
    meta = dict(con.execute("SELECT key, value FROM d.meta").fetchall())
    names, ops, scopes, sigs, colls, ranks = _lists(con)
    st, fields = _traced_steps(con)
    info = _info(meta)
    keep, join = _dropped(con, st, fields, keep_counter_steps, info)
    where = ""
    if window is not None:
        if steps is not None:
            raise Refusal("--steps and --window: give one")
        info["time_window"] = window_steps(st, keep, (ranks, info["t0_ns"]), window, fields)
        steps = tuple(info["time_window"]["steps"])
    in_window = np.ones(len(st["step"]), bool)
    if steps is not None:
        if not keep.any():
            raise Refusal(f"{src}: --steps given, but the source has no steps")
        lo, hi = int(steps[0]), int(steps[1])
        info["steps_cut"] = [lo, hi]
        where = f"WHERE a.step BETWEEN {lo} AND {hi}"
        in_window = (st["step"] >= lo) & (st["step"] <= hi)
        keep &= in_window
    every = _every(con, where, st, fields, in_window)
    if scope is not None:
        where = _scoped(con, scopes, scope, where, info)
    _view(con, src, f"{join} {where}", steps, scope)
    info["database"] = {
        "path": path,
        "schema_version": int(meta["schema_version"]),
        "built_at": meta["built_at"],
        "build_s": float(meta["build_s"]),
        "built_now": built,
        "open_s": round(time.time() - t_start, S_DECIMALS),
    }
    parts = Parts(
        names,
        ops,
        scopes,
        sigs,
        colls,
        ranks,
        json.loads(meta["step_kinds"]),
        {k: v[keep] for k, v in st.items()},
        [f for f, k in zip(fields, keep.tolist()) if k],
    )
    return Source(con, info, parts, all_steps=every)


def load(src: str, fmt: str = AUTO, steps: Optional[Tuple[int, int]] = None, keep_counter_steps: bool = False):
    """The normalized table of a source (readers.Kernels, in memory), as ``source`` selects it."""
    return source(src, fmt, steps, keep_counter_steps=keep_counter_steps).kernels()


@dataclasses.dataclass(frozen=True)
class RunOptions:
    """What run may be asked beside the source and the output directory: its keywords, each with the default
    it had (run's docstring says what each asks)."""

    fmt: str = AUTO
    steps: Optional[Tuple[int, int]] = None
    phases: Optional[Dict[str, Tuple[float, float]]] = None
    rank: Any = None
    short_us: float = 10.0
    top: int = 30
    comm: str = "ruppell"
    rules: bool = True
    arch: Optional[str] = None
    window: Optional[str] = None
    scope: Optional[str] = None
    check: bool = True


def _counter_sheets(s, res: dict, rank, arch: Optional[str], steps) -> None:
    """A ruppell run's two counter sheets into ``res``, where the run has them: the per-kernel counters and the
    device's readings, for the report's steps and the ranks asked for."""
    from ruppell.birdeye.readers import RUPPELL
    from ruppell.birdeye.tables import TABLES, sheet

    if s.info.get("format") == RUPPELL:
        # the two counter sheets, from the database's counter tables (gray-parrot: per-kernel counters, and the
        # device's readings): they follow the report's steps, and the ranks asked for (every rank when none was)
        from ruppell.gray_parrot import pm, table

        asked = [b["rank_index"] for b in res.get("by_rank") or []] or [res["summary"]["rank_index"]]
        of_ranks = asked if rank is not None else list(range(len(s.ranks)))
        rep = table.table_db(s.con, "d", of_ranks, arch, steps)
        if rep["processes"]:
            res["sheets"]["counters"] = sheet("counters", table.sheet_rows(rep))
        cols, rows = pm.sheet(pm.activity_db(s.con, "d", of_ranks, steps))
        if rows:
            res["sheets"]["device_activity"] = sheet(
                "device_activity", rows, more=cols[len(TABLES["device_activity"].columns) :]
            )


def run(src: str, out: Optional[str] = None, **asked) -> dict:
    """Read SRC, compute every table, write OUT. Returns the summary, the
    output directory and the files written. The tables are computed in SQL on
    the source's database; its rows are never loaded into Python. A ruppell run
    with per-kernel hardware counters also gets the `counters` sheet
    (gray_parrot/table.py, from the database's counter tables; ``arch``: an arch file for its peaks). ``steps`` (step
    ids A..B) or ``window`` (``START:END`` seconds, parse_window) cuts every table,
    and the rules, to those steps; ``phases`` only names the step tables' rows.
    ``rank`` is the rank of the per-rank tables: a number, or several (``all``, ``0,1``,
    ``0-4``, ``1-3,4-6``), which also writes each one's own tables to ``OUT/rank_N/``. ``scope`` (a glob,
    scope_cut) cuts every table to the activities under the scopes it names: the steps stay, so the tables
    of whole steps (`step_periods`, `step_coverage`) are what they were, and the rules, which read the whole
    GPU's activity, are not run.

    A ruppell run's report carries the run's check (``check``; validate.run_check.carried): the verdict of
    the whole run, whatever the report is cut to, from RUN/check.json or from the run's database, as
    birdeye.json's ``check`` and a line under REPORT.md's title. ``check=False`` leaves both out.

    Beside the report it writes profile.json (birdeye/profile.py): the report's facts as keys, each from a
    sheet or a key of the report, for a reader that is a program."""
    from ruppell.birdeye.analyses import analyze_source
    from ruppell.birdeye.report import write

    o = RunOptions(**asked)
    fmt, steps, phases, rank, short_us, top = o.fmt, o.steps, o.phases, o.rank, o.short_us, o.top
    comm, rules, arch, window, scope, check = o.comm, o.rules, o.arch, o.window, o.scope, o.check
    if comm not in ("ruppell", "tracelens"):
        raise Refusal(f"--comm {comm}: ruppell or tracelens")
    s = source(src, fmt, steps, window=parse_window(window), scope=scope)
    rules = rules and scope is None
    if s.info.get("time_window"):
        steps = tuple(s.info["time_window"]["steps"])
    # first, is the run sound: the tables of a run whose check failed are still wanted, with the verdict beside
    # them. Only a ruppell run has a check: a trace of another profiler has none.
    verdict = None
    if check:
        from ruppell.validate.run_check import carried, is_run

        if is_run(src, fmt):
            verdict = carried(src, source=(s.con, "d"))  # the source's own database, which it holds open
    res = analyze_source(s, rank=rank, short_us=short_us, comm=comm, phases=phases)
    if verdict is not None:
        res["check"] = verdict
    _counter_sheets(s, res, rank, arch, steps)
    if rules:
        from ruppell.db.rules import run as run_rules

        res["rules"] = run_rules(src, fmt, steps, source=s, short_us=short_us)
    out = out or default_out(src)
    opts = {
        "format": fmt,
        "steps": f"{steps[0]}:{steps[1]}" if steps else None,
        "window": window,
        "scope": scope,
        "phases": phases,
        "rank": rank,
        "short_us": short_us,
        "top": top,
        "comm": comm,
        "rules": rules,
    }
    files = write(out, s.info, res, opts, analysis_commit())
    # the report's facts in one file, for a host's gate, its map generator and its agents (birdeye/profile.py)
    from ruppell.birdeye import profile

    files.append(profile.write(out, s.info, res, con=s.con))
    return {
        "out": out,
        "files": files,
        "summary": res["summary"],
        "skipped": res["skipped"],
        "window": s.info.get("time_window"),
        "check": verdict,
        "rank_dirs": {b["rank"]: os.path.join(out, b["dir"]) for b in res.get("by_rank") or []},
        "tables": {k: len(v.rows) for k, v in res["sheets"].items()},
        "rules_fired": res["rules"]["fired"] if rules else None,
    }
