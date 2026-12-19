# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""gray-parrot's device samples over the run (RUPPELL_DEVICE_COUNTERS).

- **The samples:** the device counting service's readings, each counter's difference over [previous read, this
  read] (step 0), turned into activity per reading by derived.activity: GPU, CU and MFMA busy as
  percentages of the interval's clocks, HBM GB/s, waves per µs, the clock.

- `activity(run)`: per process, each metric over the run and per step kind. A step's samples are those
  whose midpoint lies in its span: its kernels' span (its first kernel's start to its last kernel's end)
  when it has kernel records, else its markers' span (a step outside detail sampling's detail steps keeps
  only its markers), else its CPU window (the adapter's step begin and end), so under detail sampling
  every step has its samples. The metrics are weighted by each sample's interval.
"""

from __future__ import annotations

import dataclasses
import json
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from ruppell.engine import Analysis, Proc, process_dirs
from ruppell.gray_parrot import Counters, base_name
from ruppell.gray_parrot import derived

#: which of the device's readings: the device service's over the run, or the counter steps' own
DEVICE_ROWS = "device"
STEP_ROWS = "steps"
STABLE = "stable"
#: the column that counts a row's steps
STEPS = "steps"
STEP = "step"
COUNTER = "counter"
VALUE = "value"
KERNEL = "kernel"
CELL_BREAK = " | "


def _is_bytes(name: str) -> bool:
    return "bytes" in name and "pct" not in name


def scales_of(c: Counters):
    """A process's architecture and its CUs, SIMDs and XCCs (derived.device_scales: the agents meta.json
    records, the device service's or the counting service's, else the architecture's)."""
    return scales_of_meta(c.meta)


def scales_of_meta(meta: Optional[dict]):
    """``scales_of`` from what meta.json says of the counters."""
    meta = meta or {}
    arch = str(meta.get("arch") or "")
    agents = []
    for sec in (meta.get("device"), (meta.get("rocm") or {}).get("device"), (meta.get("rocm") or {}).get("dispatch")):
        if isinstance(sec, dict) and sec.get("agents"):
            agents = sec["agents"]
            break
    return arch, derived.device_scales(arch, agents)


def by_base(names: Dict[int, str], vals: np.ndarray) -> Dict[str, np.ndarray]:
    """Columns summed per vendor's name (an XCC split, RUPPELL_COUNTER_DIMS=xcc, back into one)."""
    out: Dict[str, np.ndarray] = {}
    for i, n in names.items():
        b = base_name(n)
        out[b] = vals[:, i] if b not in out else np.nansum([out[b], vals[:, i]], axis=0)
    return out


def samples(pd: str, rows: str = DEVICE_ROWS):
    """(names, t0, t1, values, platform): the process's readings, one row per reading, one column per metric.
    ``rows``: "device" (step 0, the device service over the run) or "steps" (RUPPELL_COUNTER_SCOPE=step's
    counter-step totals). The columns are derived.activity's metrics; for an architecture it has none for,
    the metrics recorded."""
    c = Counters(pd)
    return samples_of(c.device, c.names, c.meta, rows)


def samples_of(d, counter_names: Dict[int, str], meta: Optional[dict], rows: str = DEVICE_ROWS):
    """``samples`` from a process's device readings (an array with t0, t1, step, counter and value, in the
    file's order), its counters' names by number, and what meta.json says of the counters."""
    d = (d[d["step"] == 0] if rows == DEVICE_ROWS else d[d["step"] > 0]) if len(d) else d
    if not len(d):
        return {}, np.zeros(0, np.uint64), np.zeros(0, np.uint64), np.zeros((0, 0)), ""
    ids = sorted({int(x) for x in d["counter"].tolist()})
    key = d["t0"] if rows == DEVICE_ROWS else d["step"]
    k, inv = np.unique(key, return_inverse=True)
    t0, t1 = np.zeros(len(k), np.uint64), np.zeros(len(k), np.uint64)
    t0[inv], t1[inv] = d["t0"], d["t1"]
    vals = np.full((len(k), len(ids)), np.nan)
    col = {x: i for i, x in enumerate(ids)}
    vals[inv, [col[int(x)] for x in d["counter"].tolist()]] = d["value"]
    names = {i: counter_names.get(int(x), f"counter_{int(x)}") for i, x in enumerate(ids)}
    arch, scales = scales_of_meta(meta)
    if arch not in ("gfx950", "gfx942"):
        return names, t0, t1, vals, ""
    with np.errstate(divide="ignore", invalid="ignore"):
        act = derived.activity(arch, by_base(names, vals), (t1.astype(np.float64) - t0.astype(np.float64)), scales)
    keys = [m for m, *_ in derived.ACTIVITY if m in act]
    out = np.column_stack([np.asarray(act[m], np.float64) for m in keys]) if keys else np.zeros((len(k), 0))
    out[~np.isfinite(out)] = np.nan
    return dict(enumerate(keys)), t0, t1, out, "rocm"


def _summary(read, sel) -> dict:
    """Each metric over the samples ``sel``: the mean weighted by the samples' intervals (each of
    derived.activity's metrics is a rate over its interval); recorded byte counts as GB/s."""
    names, t0, t1, vals = read[:4]
    out = {}
    dt = (t1.astype(np.float64) - t0.astype(np.float64))[sel]
    for i, n in names.items():
        v = vals[sel, i]
        if not len(v):
            continue
        ok = ~np.isnan(v)
        if ok.any() and np.sum(dt[ok]) > 0:
            out[n] = float(np.sum(v[ok] * dt[ok]) / np.sum(dt[ok]))
    return out


def step_spans(a: Analysis) -> Dict[int, tuple]:
    """Each step's span: its kernels' span (first kernel's start to last kernel's end) when it has kernel records;
    else its markers' span (a sampled tracer's step outside its detail steps keeps only its markers); else its CPU
    window (the adapter's begin and end). (lo, hi, "kernel", "marker" or "cpu")."""
    d = a.proc.d
    spans: Dict[int, tuple] = {}
    if len(d):
        work = ~a.is_marker & ~a.is_profiler & (a.step >= 0)
        st, s0, s1 = a.step[work], d["start"][work], d["end"][work]
        if len(st):
            order = np.argsort(st, kind=STABLE)
            st, s0, s1 = st[order], s0[order], s1[order]
            ids, first = np.unique(st, return_index=True)
            lo = np.minimum.reduceat(s0, first).astype(np.float64)
            hi = np.maximum.reduceat(s1, first).astype(np.float64)
            spans = {int(s): (float(l_), float(h), KERNEL) for s, l_, h in zip(ids.tolist(), lo, hi)}
    for s in a.step_list:
        if s["step"] in spans:
            continue
        if s.get("end") is not None and s.get("start") is not None and s["end"] > s["start"]:
            spans[s["step"]] = (float(s["start"]), float(s["end"]), "marker")
        elif s.get("cpu_begin") is not None and s.get("cpu_end") is not None:
            spans[s["step"]] = (float(s["cpu_begin"]), float(s["cpu_end"]), "cpu")
    return spans


def merged_kernels(a: Analysis):
    """The union of a process's work kernels' intervals (markers left out): where each merged interval starts
    and where it ends, in time order. None for a process with no such kernel."""
    d = a.proc.d
    if not len(d):
        return None
    w = ~a.is_marker & ~a.is_profiler
    return merged_from(d["start"][w], d["end"][w])


def merged_from(start, end):
    """``merged_kernels`` from the kernels' starts and ends."""
    s, e = np.asarray(start).astype(np.float64), np.asarray(end).astype(np.float64)
    if not len(s):
        return None
    o = np.argsort(s, kind=STABLE)
    s, e = s[o], np.maximum.accumulate(e[o])
    # merged intervals: a new one starts where a start passes every earlier end
    new = np.ones(len(s), bool)
    new[1:] = s[1:] > e[:-1]
    idx = np.nonzero(new)[0]
    return s[idx], np.append(e[idx[1:] - 1], e[-1])


def busy_share(merged, spans) -> Optional[float]:
    """The share (percent) of the spans [(lo, hi), ...] inside the merged intervals (``merged_kernels``): the
    time a traced kernel was running. None without intervals or spans."""
    if merged is None or not spans:
        return None
    ms, me = merged
    cl = np.cumsum(me - ms)

    def upto(x):
        i = np.searchsorted(ms, x, side="right")
        j = np.maximum(i - 1, 0)
        return np.where(i > 0, cl[j] - np.maximum(me[j] - x, 0.0), 0.0)

    lo = np.array([u for u, _ in spans], np.float64)
    hi = np.array([v for _, v in spans], np.float64)
    tot = float(np.sum(hi - lo))
    return float(100.0 * np.sum(upto(hi) - upto(lo)) / tot) if tot > 0 else None


def kernel_busy(a: Analysis, spans) -> Optional[float]:
    """The share (percent) of the spans [(lo, hi), ...] with a traced kernel running (the union of the work kernels'
    intervals, markers left out): the trace's own measure of a busy GPU, read beside the counters' shader_busy_pct
    (and gpu_busy_pct, which the device service's reads raise in idle time, where it was read)."""
    return busy_share(merged_kernels(a), spans)


def _kind(f: dict) -> str:
    return str(f.get("kind") or f.get("phase") or "-")


def gather(pd: str) -> Optional[dict]:
    """What the sheet reads of one process, from its records (None for a process with no device reading): the
    device service's readings over the run (``device``: ``samples``'s) and the counter steps' own
    (``steps``), each step's kind (``kinds``), and for the readings over the run each step's span
    (``spans``: ``step_spans``'s) and the merged intervals a kernel was running in (``kernels``:
    ``merged_kernels``'s); for the counter steps, each reading's step, counter and value (``counter_steps``).

    The arithmetic that makes the sheet of this is ``activity_of``: it knows nothing of where these came
    from."""
    dev = samples(pd)
    stp = samples(pd, STEP_ROWS)
    if not len(dev[1]) and not len(stp[1]):
        return None
    p = Proc(pd)
    a = Analysis(p)
    got = {
        "process": p.name,
        "label": p.label,
        "device": dev,
        "steps": stp,
        "service": (p.meta.get("counters") or {}).get("device") if isinstance(p.meta.get("counters"), dict) else None,
        "kinds": {s["step"]: _kind(s["fields"]) for s in a.step_list},
    }
    if len(dev[1]):
        got["spans"] = step_spans(a)
        got["kernels"] = merged_kernels(a)
    if len(stp[1]):
        c = Counters(pd)
        arch, _ = scales_of(c)
        dv = c.device[c.device["step"] > 0]
        got["counter_steps"] = {
            "arch": arch,
            "step": [int(x) for x in dv["step"].tolist()],
            "counter": [base_name(c.name(ci)) for ci in dv["counter"].tolist()],
            "value": dv["value"].tolist(),
        }
    return got


#: a process's device readings as the arithmetic takes them
DEVICE_DT = [("t0", np.uint64), ("t1", np.uint64), (STEP, np.int64), (COUNTER, np.int64), (VALUE, np.float64)]


class _RankDb:
    """One rank's side of a run database (``con``, catalog ``cat``), cut to the steps ``steps`` when they are
    given: what ``gather_db`` asks of it."""

    def __init__(self, con, cat: str, rank: int, steps: Optional[Tuple[int, int]]):
        self.con, self.cat, self.rank = con, cat, rank
        self.cut = "" if steps is None else f"AND step BETWEEN {int(steps[0])} AND {int(steps[1])}"

    def rows(self, sql: str) -> list:
        return self.con.execute(sql).fetchall()

    def has(self, table: str) -> bool:
        found = self.rows(
            f"SELECT count(*) FROM duckdb_tables() WHERE database_name = '{self.cat}' AND table_name = '{table}'"
        )
        return bool(found[0][0])

    def readings(self):
        """The rank's device readings as the arithmetic takes them (DEVICE_DT); None for a rank with none."""
        con, cat, rank = self.con, self.cat, self.rank
        if not self.has("device_samples"):
            return None
        r = con.execute(
            f'SELECT t0_ns, t1_ns, step, counter, value FROM "{cat}".device_samples '
            f"WHERE rank = {int(rank)} ORDER BY rowid"
        ).fetchnumpy()
        if not len(r["t0_ns"]):
            return None
        dev = np.zeros(len(r["t0_ns"]), dtype=DEVICE_DT)
        for k, col in (("t0", "t0_ns"), ("t1", "t1_ns"), (STEP, STEP), (COUNTER, COUNTER), (VALUE, VALUE)):
            dev[k] = np.asarray(r[col])
        return dev

    def counter_names(self) -> Dict[int, str]:
        """The rank's counters' names by number."""
        cat, rank, q = self.cat, self.rank, self.rows
        return {
            int(c): n
            for c, n in q(f'SELECT counter, name FROM "{cat}".counter_names WHERE rank = {int(rank)} ORDER BY rowid')
        }

    def counter_meta(self) -> dict:
        """What the rank's meta.json says of the counters ({} where the database has none)."""
        cat, rank, q = self.cat, self.rank, self.rows
        m = q(f'SELECT meta FROM "{cat}".counter_meta WHERE rank = {int(rank)}')
        meta = json.loads(m[0][0]) if m and m[0][0] else {}
        return meta if isinstance(meta, dict) else {}

    def step_rows(self) -> list:
        """The rank's traced steps, in order: each one's id, its markers' start and end, and its fields."""
        cat, rank, cut = self.cat, self.rank, self.cut
        return self.rows(
            f'SELECT step, start_ns, end_ns, fields FROM "{cat}".steps WHERE rank = {int(rank)} {cut} ORDER BY seq'
        )

    def spans(self, st: list, prof: str) -> Dict[int, tuple]:
        """Each step's span: its kernels' in ``activities``, else its markers', else its window on the host.
        ``st``: the steps (``step_rows``); ``prof``: a condition that leaves the profiler's own kernels out.
        """
        cat, rank, cut, q = self.cat, self.rank, self.cut, self.rows
        spans: Dict[int, tuple] = {
            int(s): (float(lo), float(hi), KERNEL)
            for s, lo, hi in q(
                f'SELECT step, min(start_ns), max(end_ns) FROM "{cat}".activities WHERE rank = {int(rank)} '
                f"AND kind = 0 AND step >= 0 {cut} {prof} GROUP BY step ORDER BY step"
            )
        }
        host = {
            int(s): (b, e)
            for s, b, e in q(
                f'SELECT step, host_begin_ns, host_end_ns FROM "{cat}".all_steps WHERE rank = {int(rank)} {cut}'
            )
        }
        for s, start, end, _ in st:
            s = int(s)
            if s in spans:
                continue
            if end is not None and start is not None and end > start:
                spans[s] = (float(start), float(end), "marker")
            else:
                b, e = host.get(s, (None, None))
                if b is not None and e is not None and b >= 0 and e >= 0:
                    spans[s] = (float(b), float(e), "cpu")
        return spans

    def kernels(self, prof: str):
        """The merged intervals a kernel of the rank was running in (``merged_from``)."""
        con, cat, rank = self.con, self.cat, self.rank
        k = con.execute(
            f'SELECT start_ns, end_ns FROM "{cat}".activities WHERE rank = {int(rank)} AND kind = 0 {prof}'
        ).fetchnumpy()
        return merged_from(k["start_ns"], k["end_ns"])


def _cut_readings(dev, spans: Dict[int, tuple], steps: Tuple[int, int]):
    """The readings of a cut to the steps ``steps``: those taken inside its steps' span (``spans``), and its
    counter steps' own."""
    if spans:
        lo, hi = min(v[0] for v in spans.values()), max(v[1] for v in spans.values())
        mid = (dev["t0"].astype(np.float64) + dev["t1"].astype(np.float64)) / 2
        keep = ((dev["step"] == 0) & (mid >= lo) & (mid <= hi)) | (
            (dev["step"] >= int(steps[0])) & (dev["step"] <= int(steps[1])) & (dev["step"] > 0)
        )
    else:
        keep = np.zeros(len(dev), bool)
    return dev[keep]


def _counter_steps_of(dev, names: Dict[int, str], arch: str) -> dict:
    """The counter steps' own readings, as ``gather`` gives them: each reading's step, counter and value."""
    dv = dev[dev["step"] > 0]
    return {
        "arch": arch,
        "step": [int(x) for x in dv["step"].tolist()],
        "counter": [base_name(names.get(int(ci), f"counter_{int(ci)}")) for ci in dv["counter"].tolist()],
        "value": dv["value"].tolist(),
    }


def gather_db(con, cat: str, rank: int, steps: Optional[Tuple[int, int]] = None) -> Optional[dict]:
    """``gather`` of the process that is rank ``rank``, from the run database (``con``, catalog ``cat``)
    instead of the process's analysis: its device readings, its counters' names and meta, its traced steps
    with their kinds, each step's span (its kernels' in ``activities``, else its markers', else its window
    on the host) and the merged intervals a kernel was running in. None for a rank with no device reading.

    ``steps`` (ids A..B): the steps of the cut alone, the readings taken inside their span, and the counter
    steps among them; the sheet then follows a report cut to those steps."""
    db = _RankDb(con, cat, rank, steps)
    dev = db.readings()
    if dev is None:
        return None
    names, meta = db.counter_names(), db.counter_meta()
    proc = db.rows(f'SELECT process, label, platform FROM "{cat}".procs WHERE rank = {int(rank)} ORDER BY proc')
    process, label, platform = proc[0] if proc else (f"rank {rank}", f"rank {rank}", "")
    st = db.step_rows()
    kinds = {int(s): _kind(json.loads(f) if f else {}) for s, _, _, f in st}
    prof = ""
    spans = db.spans(st, prof)
    if steps is not None:
        dev = _cut_readings(dev, spans, steps)
        if not len(dev):
            return None
    device, stp = samples_of(dev, names, meta, DEVICE_ROWS), samples_of(dev, names, meta, STEP_ROWS)
    got = {
        "process": process,
        "label": label,
        "device": device,
        "steps": stp,
        "service": meta.get("device"),
        "kinds": kinds,
    }
    if len(device[1]):
        got["spans"] = spans
        got["kernels"] = db.kernels(prof)
    if len(stp[1]):
        got["counter_steps"] = _counter_steps_of(dev, names, scales_of_meta(meta)[0])
    return got


def activity_db(con, cat: str, ranks: List[int], steps: Optional[Tuple[int, int]] = None) -> dict:
    """``activity`` from the run database: the ranks ``ranks`` (their indices), cut to ``steps`` if given."""
    procs = [activity_of(got) for got in (gather_db(con, cat, r, steps) for r in ranks) if got is not None]
    return {"processes": procs}


@dataclasses.dataclass
class _Placed:
    """A process's samples placed in its steps' spans, by step kind: the samples that lie in a step of the kind
    (``per_kind``), how many steps of the kind hold samples (``steps_with``), how many steps were placed by each
    sort of span (``by``), and the spans of the steps placed by their kernels (``kernel_spans``: the trace's
    busy share is taken over them)."""

    per_kind: dict
    steps_with: dict
    by: dict
    kernel_spans: dict


def _place_samples(mid: np.ndarray, spans: Dict[int, tuple], kinds: Dict[int, str]) -> _Placed:
    """The samples (``mid``: each one's midpoint) placed in the steps' spans, by the steps' kinds."""
    per_kind = defaultdict(lambda: np.zeros(len(mid), bool))
    steps_with = defaultdict(int)
    placed = defaultdict(int)
    kspans = defaultdict(list)  # steps placed by their kernels, per kind: the trace's busy share
    # each step's samples are a run of the samples in time order: two binary searches per step, then one
    # pass per kind, where a comparison of every sample with every step took hours on a long run read at
    # 10 kHz (72,000 steps against 18 million samples a rank)
    order = None if bool(np.all(mid[1:] >= mid[:-1])) else np.argsort(mid, kind=STABLE)
    ms = mid if order is None else mid[order]
    sids = list(spans)
    i0 = np.searchsorted(ms, np.array([spans[s][0] for s in sids], np.float64), "left")
    i1 = np.searchsorted(ms, np.array([spans[s][1] for s in sids], np.float64), "right")
    diff: Dict[str, np.ndarray] = {}
    for j, sid in enumerate(sids):
        if i1[j] <= i0[j]:
            continue
        k, how = kinds.get(sid, "-"), spans[sid][2]
        d = diff.get(k)
        if d is None:
            d = diff[k] = np.zeros(len(ms) + 1, np.int32)
        d[i0[j]] += 1
        d[i1[j]] -= 1
        steps_with[k] += 1
        placed[how] += 1
        if how == KERNEL:
            kspans[k].append(spans[sid][:2])
    for k, d in diff.items():
        m = np.cumsum(d[:-1]) > 0
        if order is not None:
            back = np.zeros(len(ms), bool)
            back[order] = m
            m = back
        per_kind[k] = m
    return _Placed(per_kind, steps_with, placed, kspans)


def _run_activity(got: dict) -> dict:
    """The device service's readings over the run and per step kind, with the share of the steps placed by
    their kernels that a kernel was running in."""
    device = got["device"]
    t0, t1 = device[1], device[2]
    mid = (t0.astype(np.float64) + t1.astype(np.float64)) / 2
    placed = _place_samples(mid, got["spans"], got["kinds"])
    out = {
        "samples": int(len(t0)),
        "interval_ns": float(np.median(t1.astype(np.float64) - t0.astype(np.float64))),
        "span_s": float((int(t1.max()) - int(t0.min())) / 1e9),
        "steps_placed_by": dict(placed.by),
        "run": _summary(device, np.ones(len(t0), bool)),
        "per_kind": {
            k: {"steps": placed.steps_with[k], "samples": int(m.sum()), **_summary(device, m)}
            for k, m in sorted(placed.per_kind.items())
        },
    }
    kspans = placed.kernel_spans
    kb = busy_share(got["kernels"], [x for v in kspans.values() for x in v])
    if kb is not None:
        out["run"]["kernel_busy_pct"] = kb  # over the steps placed by their kernels
        for k, v in kspans.items():
            out["per_kind"][k]["kernel_busy_pct"] = busy_share(got["kernels"], v)
    return out


def _counter_step_activity(got: dict) -> dict:
    """The counter steps' own readings, by step kind."""
    steps, kinds = got["steps"], got["kinds"]
    st0 = steps[1]
    cs = got["counter_steps"]
    arch = cs["arch"]
    sids = sorted(set(cs["step"]))
    by = defaultdict(lambda: np.zeros(len(st0), bool))
    for i, sid in enumerate(sids):
        by[kinds.get(sid, "-")][i] = True
    # a step kind's totals per step: each counter's mean over the steps that read it, then the derived metrics
    raw = defaultdict(lambda: defaultdict(list))
    for sid, cn, x in zip(cs["step"], cs["counter"], cs["value"]):
        raw[kinds.get(sid, "-")][(sid, cn)].append(x)
    per_step = {}
    for k, vals_k in raw.items():
        tot = defaultdict(list)
        for (sid, cn), xs in vals_k.items():
            tot[cn].append(sum(xs))
        per_step[k] = {
            m: v
            for m, v in derived.evaluate(arch, {cn: float(np.mean(v)) for cn, v in tot.items()}).items()
            if not m.startswith(("mfma_ops_", "valu_flops_"))
        }
    return {
        k: {
            "steps": int(m.sum()),
            **_summary(steps, m),
            **{f"{x} per step": y for x, y in per_step.get(k, {}).items() if y is not None},
        }
        for k, m in sorted(by.items())
    }


def activity_of(got: dict) -> dict:
    """A process's part of the report from what ``gather`` read of it: the device service's readings over the
    run and per step kind (each step's span), with the share of those spans a kernel was running; and the
    counter steps' own readings per step kind."""
    plat, splat = got["device"][4], got["steps"][4]
    rec = {"process": got["process"], "label": got["label"], "platform": plat or splat, "device": got["service"]}
    if len(got["device"][1]):
        rec.update(_run_activity(got))
    if len(got["steps"][1]):
        rec["counter_steps"] = _counter_step_activity(got)
    return rec


def activity(run: str) -> dict:
    """Per process: the device service's readings over the run and per step kind (each step's span, step_spans),
    and, with RUPPELL_COUNTER_SCOPE=step, the counter steps' own readings per step kind."""
    procs = [activity_of(got) for got in (gather(pd) for pd in process_dirs(run)) if got is not None]
    return {"run": run, "processes": procs}


def sheet(rep: dict):
    """The report as birdeye's `device_activity` sheet: (columns, rows), one row per process and span (the run,
    a step kind, a kind's counter steps read whole)."""
    keys: List[str] = []
    for p in rep["processes"]:
        for sec in (
            [p.get("run") or {}]
            + list((p.get("per_kind") or {}).values())
            + list((p.get("counter_steps") or {}).values())
        ):
            keys += [k for k in sec if k not in (STEPS, "samples") and k not in keys]
    rows = []
    for p in rep["processes"]:
        if "run" in p:
            rows.append([p["label"], "the run", None, p["samples"]] + [p["run"].get(k) for k in keys])
            for kind, s in p["per_kind"].items():
                rows.append([p["label"], kind, s["steps"], s["samples"]] + [s.get(k) for k in keys])
        for kind, s in (p.get("counter_steps") or {}).items():
            rows.append(
                [p["label"], f"{kind} (counter steps, read whole)", s["steps"], None] + [s.get(k) for k in keys]
            )
    return ["process", "over", STEPS, "samples"] + keys, rows


def _run_markdown(p: dict) -> List[str]:
    """A process's readings over the run and per step kind, as a table."""
    out = []
    by = ", ".join(f"{n} by their {how} span" for how, n in sorted((p.get("steps_placed_by") or {}).items()))
    out.append(
        f"## {p['label']}: {p['samples']} device samples every {p['interval_ns'] / 1e3:.0f} us "
        f"over {p['span_s']:.1f} s{f' (steps: {by})' if by else ''}\n"
    )
    keys = list(p["run"])
    out.append("| over | steps | samples | " + CELL_BREAK.join(keys) + " |")
    out.append("| --- | ---: | ---: | " + CELL_BREAK.join("---:" for _ in keys) + " |")
    out.append(f"| the run | | {p['samples']} | " + CELL_BREAK.join(f"{p['run'][k]:.4g}" for k in keys) + " |")
    for kind, s in p["per_kind"].items():
        out.append(
            f"| {kind} | {s['steps']} | {s['samples']} | "
            + CELL_BREAK.join(f"{s[k]:.4g}" if k in s and s[k] is not None else "" for k in keys)
            + " |"
        )
    if "kernel_busy_pct" in keys:
        out.append(
            "\nkernel_busy_pct: the trace's share of the steps placed by their kernels with a kernel running "
            "(on the run's row, over all of them). shader_busy_pct: waves in flight, averaged over XCCs; "
            "the device service's reads do not count. gpu_busy_pct, where read, counts them, so it reads "
            "above both where the GPU idles."
        )
    out.append("")
    return out


def _counter_steps_markdown(p: dict) -> List[str]:
    """A process's counter steps, each read whole, as a table."""
    out = []
    keys = sorted({k for s in p["counter_steps"].values() for k in s if k != STEPS})
    out.append(f"## {p['label']}: counter steps, each read whole (RUPPELL_COUNTER_SCOPE=step)\n")
    out.append("| step kind | steps | " + CELL_BREAK.join(keys) + " |")
    out.append("| --- | ---: | " + CELL_BREAK.join("---:" for _ in keys) + " |")
    for kind, s in p["counter_steps"].items():
        out.append(
            f"| {kind} | {s['steps']} | " + CELL_BREAK.join(f"{s[k]:.4g}" if k in s else "" for k in keys) + " |"
        )
    out.append("")
    return out


def markdown(rep: dict) -> str:
    out = []
    for p in rep["processes"]:
        if "run" in p:
            out += _run_markdown(p)
        if p.get("counter_steps"):
            out += _counter_steps_markdown(p)
    return "\n".join(out)
