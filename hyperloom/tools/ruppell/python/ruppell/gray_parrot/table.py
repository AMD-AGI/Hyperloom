# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""gray-parrot's counters table (docs/gray-parrot/README.md): `ruppell report counters RUN --derived`, and
birdeye's `counters` sheet.

One row per kernel, grid and aten op (the CPU op tree's: its name and input dims, for a replayed kernel the
op open at its capture) that was counted:
- **measured:** each derived metric (derived.py) on the means of its counters over the row's counted
  dispatches, and how many dispatches each group counted;
- **modelled,** for a GEMM op: 2*B*M*N*K FLOPs and its operands' bytes (A and B read, C written once, C as
  A's dtype; birdeye's GEMM sheet's model), and measured over modelled. The model is the op's: a split-K
  GEMM's GEMM kernel and its reduction kernel each show it, and only their sum meets it;
- **timed:** the median duration of the row's dispatches in timing steps (counter steps serialize their
  kernels, so their own times are not used), and the rates it gives with the measured FLOPs and bytes;
- **against peaks,** with an arch file (TraceLens's format; ruppell.arch_bench writes one): the percent of
  the precision's peak and of memory bandwidth, and the roofline bound by measured HBM intensity.

Counting is per kernel (dispatch counting).
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from ruppell.birdeye.tables import TABLES
from ruppell.engine import Analysis, Proc, process_dirs, short_name
from ruppell.gray_parrot import Counters, base_name
from ruppell.gray_parrot.derived import MOPS, VALU_PEAK, describe, evaluate

# an MFMA precision's peak in the arch file
PEAK_KEY = {
    "F16": "matrix_fp16",
    "BF16": "matrix_bf16",
    "F32": "matrix_fp32",
    "XF32": "matrix_fp32",
    "F64": "matrix_fp64",
    "I8": "matrix_int8",
    "F8": "matrix_fp8",
    "F6F4": "matrix_fp8",
}

#: A thousand: the ns in a µs, and the step between a rate per ns and its T per second, and from TB/s to GB/s.
KILO = 1e3

#: The table's columns: birdeye's `counters` sheet, declared with its other tables.
COLUMNS = list(TABLES["counters"].columns)


def load_arch(path: Optional[str]) -> Optional[dict]:
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def _dims(x) -> str:
    """Input dims in one line: a tensor's 8x4096, a list's [8x4096, 4096], a scalar's -."""

    def one(dm):
        if not isinstance(dm, list) or not dm:
            return "-"
        if isinstance(dm[0], list):
            return "[" + ", ".join(one(t) for t in dm) + "]"
        return "x".join(str(v) for v in dm)

    return ", ".join(one(dm) for dm in x) if isinstance(x, list) else ""


def _gemm_model(op: str, dims, types):
    from ruppell.birdeye.analyses import DTYPE_BYTES, GEMM_OPS, _operand_types, gemm_shape

    if op not in GEMM_OPS:
        return None, None
    shp = gemm_shape(op, dims or [])
    if shp is None:
        return None, None
    B, M, N, K = shp
    ta, tb = _operand_types(op, types)
    ba, bb = DTYPE_BYTES.get(str(ta).lower()), DTYPE_BYTES.get(str(tb).lower())
    return 2.0 * B * M * N * K, (float((M * K * ba + K * N * bb + M * N * ba) * B) if ba and bb else None)


class _Pool:
    """Counted values pooled by key (a kernel, a grid and an op): each counter's values over the key's counted
    dispatches, and how many of them each counter group counted. ``missing``: the counted dispatches that
    have no record."""

    def __init__(self):
        self.samples: Dict[object, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        self.groups: Dict[object, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.missing = 0

    def add(self, key, group: int, vals: Dict[str, float]) -> None:
        self.groups[key][group] += 1
        for cn, x in vals.items():
            self.samples[key][cn].append(x)

    def measured(self, key, timing: tuple) -> dict:
        """What was measured of ``key``: each counter's mean, the dispatches each group counted, and the timed
        median with the number of dispatches it is over (``timing``)."""
        return {
            "means": {cn: float(np.mean(xs)) for cn, xs in self.samples[key].items()},
            "groups": dict(self.groups[key]),
            "time_ns": timing[0],
            "timed_n": timing[1],
        }


def _values_by_dispatch(rows, names: dict):
    """The counted values of ``rows`` (each a dispatch, a group, a counter and a value), by dispatch: counter
    name -> value (an XCC split summed), and the dispatch's group. A counter ``names`` lacks is left out."""
    per: Dict[int, Dict[str, float]] = defaultdict(dict)
    grp: Dict[int, int] = {}
    for dd, g, ci, x in rows:
        cn = names.get(ci)
        if cn is None:
            continue
        per[dd][cn] = per[dd].get(cn, 0.0) + x
        grp[dd] = g
    return per, grp


def _dispatch_keys(p: Proc, a: Analysis):
    """Each dispatch's key: its kernel, grid and op signature (-1 without an op). The distinct keys, and for
    each dispatch the index of its own."""
    d = p.d
    n = len(d)
    sig = np.full(n, -1, np.int64)
    if len(p.ops) and hasattr(a, "cpu_op"):
        has = a.cpu_op >= 0
        sig[has] = p.ops["id"][a.cpu_op[has]].astype(np.int64)
    if not n:
        return np.zeros((0, 5), np.int64), np.zeros(0, np.int64)
    keys = np.stack(
        [
            d["kernel_id"].astype(np.int64),
            d["gx"].astype(np.int64),
            d["gy"].astype(np.int64),
            d["gz"].astype(np.int64),
            sig,
        ],
        axis=1,
    )
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    return uk, np.asarray(inv).reshape(-1)


def _pool(per: dict, grp: dict, a: Analysis, inv) -> _Pool:
    """The counted values pooled by key (``inv``: each dispatch's), from the process's records: a marker's are
    left out, and a counted dispatch with no record is tallied."""
    pos = {int(x): i for i, x in enumerate(a.proc.d["dispatch_id"].tolist())}
    pool = _Pool()
    for dd, vals in per.items():
        i = pos.get(dd)
        if i is None:
            pool.missing += 1
        elif not a.is_marker[i]:
            pool.add(int(inv[i]), grp[dd], vals)
    return pool


def _medians(a: Analysis, inv) -> Dict[int, tuple]:
    """Each key's median duration over its dispatches in timing steps, and how many they are."""
    d = a.proc.d
    n = len(d)
    timed = ~a.untimed & ~a.is_marker & (a.step >= 0) if n else np.zeros(0, bool)
    dur = (d["end"].astype(np.int64) - d["start"].astype(np.int64)) if n else np.zeros(0, np.int64)
    med: Dict[int, tuple] = {}
    ti = np.nonzero(timed)[0]
    if len(ti):
        o = ti[np.lexsort((dur[ti], inv[ti]))]
        ks, starts = np.unique(inv[o], return_index=True)
        ends = np.append(starts[1:], len(o))
        for k, s, e in zip(ks.tolist(), starts.tolist(), ends.tolist()):
            med[k] = (float(np.median(dur[o[s:e]])), e - s)
    return med


def gather(pdir: str) -> Optional[dict]:
    """What the sheet reads of one process, from its records (None without per-kernel counters): its arch and
    its counts, and under ``keys``, for each kernel, launch grid and op that was counted, in the order they
    are first met: the kernel's name, the grid, the op with its record (``op_info``: dims and types), each
    counter's mean over the dispatches counted (``means``), how many of them each counter group counted
    (``groups``), and the median duration over the dispatches that were timed (``time_ns``, ``timed_n``).

    The arithmetic that makes the sheet's rows of this is ``rows_of``: it knows nothing of where these came
    from."""
    c = Counters(pdir)
    if not c.recorded or not len(c.values):
        return None
    p = Proc(pdir)
    a = Analysis(p)
    uk, inv = _dispatch_keys(p, a)
    v = c.values
    names = {r["counter"]: base_name(r["name"]) for r in c.dispatch_rows()}
    per, grp = _values_by_dispatch(
        zip(v["key0"].tolist(), v["group"].tolist(), v["counter"].tolist(), v["value"].tolist()), names
    )
    pool = _pool(per, grp, a, inv)
    med = _medians(a, inv)
    keys = []
    for k in pool.samples:
        kid, gx, gy, gz, sg = (int(x) for x in uk[k])
        info = p.op_sigs.get(sg, {}) if sg >= 0 else {}
        keys.append(
            {
                "kernel": short_name(a.kernel_name.get(kid, str(kid))),
                "grid": (gx, gy, gz),
                "op": info.get("name", "") if sg >= 0 else "",
                "op_info": info,
                **pool.measured(k, med.get(k, (None, 0))),
            }
        )
    return {
        "process": p.name,
        "label": p.label,
        "arch": c.meta.get("arch") or "gfx950",
        "counted_dispatches": len(per),
        "values_without_dispatch_record": pool.missing,
        "counter_steps": len(a.counter_step_ids),
        "keys": keys,
    }


class _Rank:
    """One rank's side of a run database (``con``, catalog ``cat``): what ``gather_db`` asks of it."""

    def __init__(self, con, cat: str, rank: int):
        self.con = con
        self.cat = cat
        self.rank = int(rank)

    def rows(self, sql: str) -> list:
        return self.con.execute(sql).fetchall()

    def has(self, table_name: str) -> bool:
        found = self.rows(
            f"SELECT count(*) FROM duckdb_tables() WHERE database_name = '{self.cat}' AND table_name = '{table_name}'"
        )
        return bool(found[0][0])

    def names(self) -> tuple:
        """The rank's process and its label (``rank N`` for both where the database names none)."""
        r = self.rank
        proc = self.rows(f'SELECT process, label FROM "{self.cat}".procs WHERE rank = {r} ORDER BY proc')
        return proc[0] if proc else (f"rank {r}", f"rank {r}")


def _counter_meta(db: _Rank) -> Optional[dict]:
    """The rank's counter metadata, or None for a rank with no per-kernel counter."""
    cat, r = db.cat, db.rank
    if not db.has("counter_values") or not db.rows(f'SELECT 1 FROM "{cat}".counter_values WHERE rank = {r} LIMIT 1'):
        return None
    m = db.rows(f'SELECT meta FROM "{cat}".counter_meta WHERE rank = {r}')
    meta = json.loads(m[0][0]) if m and m[0][0] else {}
    meta = meta if isinstance(meta, dict) else {}
    if str(meta.get("platform") or "rocm") != "rocm":
        return None  # not counted per kernel: `ruppell report counters` has those readings
    return meta


def _counter_names(db: _Rank, meta: dict) -> Dict[int, str]:
    """The rank's per-kernel counters, id -> name: the device service's group is not counted per kernel."""
    dev = meta.get("device")
    device_groups = {int(dev["group"])} if isinstance(dev, dict) and "group" in dev else set()
    return {
        int(c): base_name(n)
        for g, c, n in db.rows(
            f'SELECT grp, counter, name FROM "{db.cat}".counter_names WHERE rank = {db.rank} ORDER BY rowid'
        )
        if int(g) not in device_groups
    }


def _counted_values(db: _Rank, names: Dict[int, str]):
    """The rank's counted values by dispatch (``_values_by_dispatch``), from the database."""
    cat, r = db.cat, db.rank
    rows = db.rows(
        f'SELECT dispatch_id, grp, counter, sum(value) FROM "{cat}".counter_values WHERE rank = {r} '
        f"GROUP BY dispatch_id, agent, step, grp, counter ORDER BY dispatch_id, agent, step, grp, counter"
    )
    return _values_by_dispatch(((dd, g, int(ci), x) for dd, g, ci, x in rows), names)


def _counted_dispatches(db: _Rank):
    """Each counted dispatch's kernel, grid, op, op signature (-1 for the last two without an aten op) and
    step, by dispatch id; and each kernel's name id. A marker is in no row of activities."""
    cat, r = db.cat, db.rank
    disp, name_of = {}, {}
    for d, kid, n, gx, gy, gz, o, s, st in db.rows(
        f'SELECT dispatch_id, kernel_id, name_id, grid_x, grid_y, grid_z, op_id, sig_id, step FROM "{cat}".activities '
        f'WHERE rank = {r} AND kind = 0 AND dispatch_id IN (SELECT dispatch_id FROM "{cat}".counter_values '
        f"WHERE rank = {r})"
    ):
        disp[d] = (
            int(kid),
            int(gx),
            int(gy),
            int(gz),
            int(o) if s is not None and s >= 0 and o is not None else -1,
            int(s) if s is not None and s >= 0 else -1,
            int(st),
        )
        name_of[int(kid)] = int(n)
    return disp, name_of


def _marker_ids(db: _Rank) -> set:
    """The dispatch ids of the rank's markers (none in a database without their table)."""
    if not db.has("markers"):
        return set()
    cat, r = db.cat, db.rank
    return {
        d
        for (d,) in db.rows(
            f'SELECT m.dispatch_id FROM "{cat}".markers m JOIN "{cat}".procs p ON p.proc = m.proc WHERE p.rank = {r}'
        )
    }


def _pool_db(per: dict, grp: dict, disp: dict, markers: set, steps):
    """The counted values pooled by key, from the database's rows, and how many dispatches were counted: in
    ``steps`` alone when given (a marker, which no step holds, is then not counted). A counted dispatch that
    is neither in ``disp`` nor a marker is tallied as missing."""
    pool = _Pool()
    counted = 0
    for dd, vals in per.items():
        at = disp.get(dd)
        if at is None:
            if dd in markers:
                counted += steps is None
            else:
                pool.missing += 1
            continue
        if steps is not None and not int(steps[0]) <= at[6] <= int(steps[1]):
            continue
        counted += 1
        pool.add(at[:6], grp[dd], vals)
    return pool, counted


def _counter_steps(db: _Rank):
    """The rank's steps that are not timed (its counter steps and the step after each, as the engine leaves
    them out), and how many counter steps it has."""
    from ruppell.birdeye import counter_steps

    st = db.con.execute(f'SELECT rank, step, start_ns, fields FROM "{db.cat}".steps ORDER BY seq').fetchnumpy()
    fields = [json.loads(f) if f else {} for f in st["fields"].tolist()]
    steps = {"rank": np.asarray(st["rank"]), "step": np.asarray(st["step"]), "start": np.asarray(st["start_ns"])}
    cs, drop = counter_steps(steps, fields) if len(fields) else (np.zeros(0, bool), np.zeros(0, bool))
    mine = steps["rank"] == db.rank
    return sorted({int(x) for x in steps["step"][mine & drop].tolist()}), int((mine & cs).sum())


def _medians_db(db: _Rank, untimed: List[int], steps) -> Dict[tuple, tuple]:
    """Each key's median duration over its dispatches in timing steps (``untimed`` left out; in ``steps``
    alone when given), and how many they are."""
    cat, r = db.cat, db.rank
    cut = "" if steps is None else f"AND step BETWEEN {int(steps[0])} AND {int(steps[1])}"
    skip = f"AND step NOT IN ({', '.join(map(str, untimed))})" if untimed else ""
    # (a kernel with no aten op has its scope's op in op_id: the key leaves it out, or the kernel's dispatches
    # would be split by the scope they ran under)
    return {
        (int(n), int(gx), int(gy), int(gz), int(o), int(s)): (float(t), int(c))
        for n, gx, gy, gz, o, s, t, c in db.rows(
            f"SELECT kernel_id, grid_x, grid_y, grid_z, "
            f"CASE WHEN sig_id >= 0 AND op_id IS NOT NULL THEN op_id ELSE -1 END AS o, "
            f"CASE WHEN sig_id >= 0 THEN sig_id ELSE -1 END AS s, median(end_ns - start_ns), count(*) "
            f'FROM "{cat}".activities WHERE rank = {r} AND kind = 0 AND step >= 0 {skip} {cut} '
            f"GROUP BY kernel_id, grid_x, grid_y, grid_z, o, s"
        )
    }


def _keys_db(db: _Rank, pool: _Pool, name_of: Dict[int, int], med: Dict[tuple, tuple]) -> List[dict]:
    """``gather``'s ``keys`` of the pooled values: each key's kernel, grid and op by name, with what was
    measured of it."""
    cat = db.cat
    kernel_names = dict(db.rows(f'SELECT name_id, name FROM "{cat}".names'))
    ops = dict(db.rows(f'SELECT op_id, op FROM "{cat}".ops'))
    sigs = {
        int(i): (json.loads(d) if d else None, json.loads(t) if t else None)
        for i, d, t in db.rows(f'SELECT sig_id, dims, types FROM "{cat}".sigs')
    }
    keys = []
    for k in pool.samples:
        kid, gx, gy, gz, op_id, sig = k
        op = str(ops.get(op_id, "")) if sig >= 0 else ""
        dims, types = sigs.get(sig, (None, None)) if sig >= 0 else (None, None)
        keys.append(
            {
                "kernel": short_name(str(kernel_names.get(name_of.get(kid), kid))),
                "grid": (gx, gy, gz),
                "op": op,
                "op_info": {"name": op, "dims": dims, "types": types} if sig >= 0 else {},
                **pool.measured(k, med.get(k, (None, 0))),
            }
        )
    return keys


def gather_db(con, cat: str, rank: int, steps=None) -> Optional[dict]:
    """``gather`` of the process that is rank ``rank``, from the run database (``con``, catalog ``cat``)
    instead of the process's analysis: its counter values (``counter_values``), each counted dispatch's
    kernel, grid and op (``activities``), and the median duration of each kernel, grid and op over the
    dispatches in steps that are timed. None for a rank with no per-kernel counter.

    A row's key is the kernel (its id in the process), the grid, and the op's name, dims and types. The
    records' path keys the op by its record's id, so two of its rows of one kernel and grid whose ops show the
    same name, dims and types are one row here, their dispatches pooled.

    ``steps`` (ids A..B): the dispatches counted and timed in those steps alone."""
    db = _Rank(con, cat, rank)
    meta = _counter_meta(db)
    if meta is None:
        return None
    per, grp = _counted_values(db, _counter_names(db, meta))
    disp, name_of = _counted_dispatches(db)
    pool, counted = _pool_db(per, grp, disp, _marker_ids(db), steps)
    if steps is not None and not pool.samples:
        return None
    untimed, counter_step_count = _counter_steps(db)
    process, label = db.names()
    return {
        "process": process,
        "label": label,
        "arch": meta.get("arch") or "gfx950",
        "counted_dispatches": counted if steps is not None else len(per),
        "values_without_dispatch_record": pool.missing,
        "counter_steps": counter_step_count,
        "keys": _keys_db(db, pool, name_of, _medians_db(db, untimed, steps)),
    }


def table_db(con, cat: str, ranks: List[int], arch_file: Optional[str] = None, steps=None) -> dict:
    """``table`` from the run database: the ranks ``ranks`` (their indices), cut to ``steps`` if given. A
    database names no run folder, so ``run`` is None."""
    peaks = load_arch(arch_file)
    procs = [rows_of(got, peaks) for got in (gather_db(con, cat, r, steps) for r in ranks) if got is not None]
    return {
        "run": None,
        "arch_file": os.path.abspath(arch_file) if arch_file else None,
        "peaks": peaks,
        "processes": procs,
    }


def _precision(m: dict):
    """The precision whose peak applies to a kernel with the metrics ``m``, and the peak's key in the arch
    file: the MFMA precision with the most work, else (no MFMA work) VALU's. None for both with neither."""
    if any(f"mfma_ops_{q.lower()}" in m for q in MOPS):
        best = max(MOPS, key=lambda q: m.get(f"mfma_ops_{q.lower()}") or 0.0)
        if (m.get(f"mfma_ops_{best.lower()}") or 0) > 0:
            return best, PEAK_KEY[best]
    if any(f"valu_flops_{q.lower()}" in m for q in VALU_PEAK):
        best = max(VALU_PEAK, key=lambda q: m.get(f"valu_flops_{q.lower()}") or 0.0)
        if (m.get(f"valu_flops_{best.lower()}") or 0) > 0:
            return f"VALU {best}", VALU_PEAK[best]
    return None, None


def _work(m: dict):
    """A kernel's FLOPs and its HBM bytes (read and written) by the metrics ``m``: None for one not counted."""
    hbm = (m["hbm_read_bytes"] + m["hbm_write_bytes"]) if "hbm_read_bytes" in m and "hbm_write_bytes" in m else None
    return m.get("flops", m.get("mfma_flops")), hbm


def _counted_columns(key: dict) -> dict:
    """A row's own columns: its kernel, grid and op, and the dispatches each counter group counted."""
    info, groups = key["op_info"], key["groups"]
    gx, gy, gz = key["grid"]
    return {
        "kernel": key["kernel"],
        "grid": f"{gx}x{gy}x{gz}",
        "op": key["op"],
        "inputs": _dims(info.get("dims")),
        "types": ", ".join(str(t) for t in (info.get("types") or []) if t),
        "dispatches_counted": int(sum(groups.values())),
        "groups": {str(g): v for g, v in sorted(groups.items())},
    }


def _measured_columns(key: dict, m: dict, precision) -> dict:
    """A row's work and traffic as counted (the metrics ``m``), beside the GEMM model of its op."""
    info = key["op_info"]
    fl_model, by_model = _gemm_model(key["op"], info.get("dims"), info.get("types"))
    flops, hbm = _work(m)
    return {
        "flops": flops,
        "flops_model": fl_model,
        "flops_ratio": flops / fl_model if flops is not None and fl_model else None,
        "precision": precision,
        "fetch_bytes": m.get("fetch_bytes"),
        "write_bytes": m.get("write_bytes"),
        "hbm_read_bytes": m.get("hbm_read_bytes"),
        "hbm_write_bytes": m.get("hbm_write_bytes"),
        "bytes_model": by_model,
        "hbm_bytes_ratio": hbm / by_model if hbm is not None and by_model else None,
        "l2_hit": m.get("l2_hit"),
        "vl1d_hit": m.get("vl1d_hit"),
        "intensity_hbm": m.get("intensity_hbm"),
    }


def _timed_columns(key: dict, m: dict, peak, bw) -> dict:
    """A row's timed median and the rates it gives with the counted work and traffic; and, against the peaks
    (``peak``: the precision's, in TFLOP/s; ``bw``: memory bandwidth, in GB/s), the share of each and which
    of the two bounds the kernel."""
    t_ns = key["time_ns"]
    flops, hbm = _work(m)
    tflops = flops / t_ns / KILO if flops is not None and t_ns else None
    tbps = hbm / t_ns / KILO if hbm is not None and t_ns else None
    ih = m.get("intensity_hbm")
    bound = None
    if ih is not None and peak and bw:
        bound = "memory" if ih * bw / KILO < peak else "compute"  # the ridge: peak FLOP/s / bandwidth
    return {
        "time_us": t_ns / KILO if t_ns else None,
        "timed_n": int(key["timed_n"]),
        "tflops": tflops,
        "hbm_tbps": tbps,
        "pct_peak_flops": 100 * tflops / peak if tflops is not None and peak else None,
        "pct_peak_bw": 100 * tbps * KILO / bw if tbps is not None and bw else None,
        "bound": bound,
    }


def rows_of(got: dict, arch_peaks: Optional[dict] = None) -> dict:
    """A process's part of the sheet from what ``gather`` read of it: a row a kernel, grid and op, with what
    the counters' means, the timed median and the op's shape make (the metrics, the GEMM model beside them,
    the rates, and against ``arch_peaks`` the share of the peak and what bounds the kernel), the rows that
    took the most time first."""
    arch = got["arch"]
    peaks = (arch_peaks or {}).get("max_achievable_tflops") or {}
    bw = (arch_peaks or {}).get("mem_bw_gbps")
    rows = []
    for key in got["keys"]:
        m = evaluate(arch, key["means"])
        precision, peak_key = _precision(m)
        peak = peaks.get(peak_key) if peak_key else None
        rows.append(
            {
                **_counted_columns(key),
                **_measured_columns(key, m, precision),
                **_timed_columns(key, m, peak, bw),
                "metrics": m,
            }
        )
    # the rows that took the most time first (median x timed dispatches), then the untimed
    rows.sort(key=lambda r: -((r["time_us"] or 0) * r["timed_n"]))
    return {
        "process": got["process"],
        "label": got["label"],
        "arch": arch,
        "metrics": describe(arch),
        "counted_dispatches": got["counted_dispatches"],
        "values_without_dispatch_record": got["values_without_dispatch_record"],
        "counter_steps": got["counter_steps"],
        "rows": rows,
    }


def process_table(pdir: str, arch_peaks: Optional[dict] = None) -> Optional[dict]:
    """One process's rows (None without per-kernel counters)."""
    got = gather(pdir)
    return rows_of(got, arch_peaks) if got is not None else None


def table(run: str, arch_file: Optional[str] = None) -> dict:
    peaks = load_arch(arch_file)
    procs = [t for t in (process_table(pd, peaks) for pd in process_dirs(run)) if t]
    return {
        "run": run,
        "arch_file": os.path.abspath(arch_file) if arch_file else None,
        "peaks": peaks,
        "processes": procs,
    }


def _g(v, nd=3) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}g}" if abs(v) < 1e5 else f"{v:.3e}"
    return str(v)


def markdown(rep: dict, top: int = 40) -> str:
    out = []
    if rep.get("peaks"):
        out.append(f"Peaks: {rep['peaks'].get('name', '?')} ({rep['arch_file']}).\n")
    for p in rep["processes"]:
        out.append(
            f"## {p['label']} ({p['arch']}): {p['counted_dispatches']} counted dispatches in "
            f"{p['counter_steps']} counter steps\n"
        )
        out.append(
            "| kernel | grid | op | inputs | counted | FLOPs | model | ratio | HBM bytes | model | ratio | "
            "L2 hit | µs (n) | TFLOP/s | TB/s | % peak | % BW | bound |"
        )
        out.append("|" + " --- |" * 18)
        for r in p["rows"][:top] if top else p["rows"]:
            hbm = (r["hbm_read_bytes"] or 0) + (r["hbm_write_bytes"] or 0) if r["hbm_read_bytes"] is not None else None
            out.append(
                f"| `{r['kernel'][:60]}` | {r['grid']} | {r['op']} | {r['inputs'][:48]} | {r['dispatches_counted']} | "
                f"{_g(r['flops'])} | {_g(r['flops_model'])} | {_g(r['flops_ratio'], 4)} | {_g(hbm)} | "
                f"{_g(r['bytes_model'])} | {_g(r['hbm_bytes_ratio'])} | {_g(r['l2_hit'], 2)} | "
                f"{_g(r['time_us'])} ({r['timed_n']}) | {_g(r['tflops'])} | {_g(r['hbm_tbps'])} | "
                f"{_g(r['pct_peak_flops'], 2)} | {_g(r['pct_peak_bw'], 2)} | {r['bound'] or ''} |"
            )
        out.append("")
        out.append("Metrics: " + "; ".join(f"`{m['name']}` = {m['formula']}" for m in p["metrics"]))
        out.append("")
    return "\n".join(out)


def sheet_rows(rep: dict) -> List[list]:
    """The table as birdeye's `counters` sheet: one list per row, COLUMNS's order, every process."""
    rows = []
    for p in rep["processes"]:
        for r in p["rows"]:
            rows.append([r[c] if c != "groups" else json.dumps(r[c]) for c in COLUMNS])
    return rows
