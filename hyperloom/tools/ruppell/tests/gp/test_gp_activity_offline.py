# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of gray-parrot's device activity over the run on ROCm (and RUPPELL_COUNTER_SCOPE=step), no GPU.

    PYTHONPATH=python python3 tests/gp/test_gp_activity_offline.py

- derived.activity: GPU, CU and MFMA busy, HBM GB/s, waves per µs and the clock from an interval's counts, for one
  interval and for arrays of them; a zero denominator; the CUs, SIMDs and XCCs from the agent records, else the
  architecture's;
- pm.activity on test_offline.py's synthetic run with device readings every µs whose activity is known (50% GPU
  busy, 25% CU busy, 10% MFMA busy, 3000 GB/s read, 2400 MHz): over the run and per step kind;
- a step's span: its kernels', else its markers' (a sampled tracer's step outside its detail steps), else its CPU
  window;
- RUPPELL_COUNTER_SCOPE=step's readings, one per counter step: their activity and FLOPs per step, per step kind;
- the outputs: `ruppell report counters`, the Chrome export's counter tracks, birdeye's device_activity sheet, the
  viewer's activity rows first;
- from the run database (pm.activity_db, what birdeye's sheet is made of): the report of the records, value for
  value, on both runs; and cut to some steps, the readings inside those steps' span and the steps of the cut.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.join(HERE, "..", "..", "python")
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np

import test_offline
from ruppell.engine import Analysis, Proc
from ruppell.gray_parrot import derived, pm

DR = struct.Struct("<QQQIHHd")  # ruppell_device_counter_rec: t0 t1 agent step group counter value
PASSED, FAILED = [], []
ACT = [
    "SQ_WAVES",
    "SQ_BUSY_CU_CYCLES",
    "SQ_VALU_MFMA_BUSY_CYCLES",
    "TCC_EA0_RDREQ_DRAM_32B",
    "TCC_EA0_WRREQ_WRITE_DRAM_32B",
    "GRBM_COUNT",
    "GRBM_SPI_BUSY",
]  # the activity set's group (GRBM_GUI_ACTIVE left out, no_common)
MOPS = ["SQ_INSTS_VALU_MFMA_MOPS_" + p for p in derived.MOPS]
AGENT = {"index": 0, "handle": 7, "arch": "gfx950", "cu": 256, "simd": 1024, "xcc": 8}


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def close(a, b, tol=1e-9):
    return a is not None and abs(a - b) <= tol * max(1.0, abs(b))


def counts(dt_ns):
    """An interval's counts at 40% shader busy (50% GUI-active), 25% CU busy, 10% MFMA busy, 3000 GB/s read and 1000 written, 5 waves
    per µs, 2400 MHz, on 8 XCCs of 256 CUs and 1024 SIMDs."""
    elapsed = 2.4 * dt_ns
    return {
        "GRBM_COUNT": 8 * elapsed,
        "GRBM_GUI_ACTIVE": 0.5 * 8 * elapsed,
        "GRBM_SPI_BUSY": 0.4 * 8 * elapsed,
        "SQ_BUSY_CU_CYCLES": 0.25 * elapsed * 256,
        "SQ_VALU_MFMA_BUSY_CYCLES": 0.10 * elapsed * 1024,
        "TCC_EA0_RDREQ_DRAM_32B": 3000 * dt_ns / 32,
        "TCC_EA0_WRREQ_WRITE_DRAM_32B": 1000 * dt_ns / 32,
        "SQ_WAVES": 5 * dt_ns / 1e3,
    }


def formulas():
    s = derived.device_scales("gfx950", [AGENT])
    check(s["from"] == "agent" and (s["cu"], s["simd"], s["xcc"]) == (256, 1024, 8), "the agent's CUs, SIMDs and XCCs")
    check(derived.device_scales("gfx950", [{"arch": "gfx950"}])["from"] == "gfx950 default", "without them, gfx950's")
    a = derived.activity("gfx950", counts(1000.0), 1000.0, s)
    want = {
        "shader_busy_pct": 40,
        "gpu_busy_pct": 50,
        "cu_busy_pct": 25,
        "mfma_busy_pct": 10,
        "hbm_read_gbps": 3000,
        "hbm_write_gbps": 1000,
        "waves_per_us": 5,
        "clock_mhz": 2400,
    }
    check(all(close(a[k], v) for k, v in want.items()), f"one interval's activity {a}")
    arr = derived.activity(
        "gfx950", {k: np.array([v, 0.0]) for k, v in counts(1000.0).items()}, np.array([1000.0, 1000.0]), s
    )
    check(
        close(float(arr["shader_busy_pct"][0]), 40)
        and np.isnan(arr["shader_busy_pct"][1])
        and close(float(arr["hbm_read_gbps"][1]), 0),
        "arrays: an interval with no clocks has no busy share, its bytes 0",
    )
    z = derived.activity("gfx950", {"GRBM_COUNT": 0.0, "GRBM_SPI_BUSY": 0.0}, 1000.0, s)
    check(z["shader_busy_pct"] is None, "one interval with no clocks: None")
    from ruppell import gray_parrot

    for arch in ("gfx950", "gfx942"):
        ((_, _, cs),) = gray_parrot.resolve("activity", arch)
        mem = gray_parrot.resolve("memory", arch)
        check(
            "GRBM_SPI_BUSY" in cs
            and "GRBM_COUNT" in cs
            and "GRBM_GUI_ACTIVE" not in cs
            and all("GRBM_GUI_ACTIVE" in g[2] for g in mem)
            and not gray_parrot.check_fits([("activity", "a1", cs)], arch),
            f"{arch}: activity reads GRBM_SPI_BUSY, takes no common counter and fits; memory keeps it",
        )


def tsv(run, rows):
    with open(os.path.join(run, "counters.tsv"), "w") as f:
        f.write("group\tcounter\tname\tset\tkind\tsource\treduce\tunit\n")
        for g, n, name, st in rows:
            f.write(f"{g}\t{n}\t{name}\t{st}\tbase\t{name.split('_')[0]}\tsum\tcount\n")


def device_run(tmp):
    run = os.path.join(tmp, "dev", "host-1")
    test_offline.make(run, replays=8, engine=True)
    a0 = Analysis(Proc(run))
    t_lo, t_hi = a0.step_list[0]["start"] - 5000, a0.step_list[-1]["end"] + 20000
    tsv(run, [(0, i, n, "activity") for i, n in enumerate(ACT)])
    recs = []
    for t in range(t_lo, t_hi, 1000):
        for i, n in enumerate(ACT):
            recs.append(DR.pack(t, t + 1000, 7, 0, 0, i, counts(1000.0)[n]))
    Path(run, "device_counters.bin").write_bytes(b"".join(recs))
    mp = os.path.join(run, "meta.json")
    meta = json.loads(Path(mp).read_text())
    meta["counters"] = {
        "version": 1,
        "platform": "rocm",
        "arch": "gfx950",
        "device": {"set": ["activity"], "agents": [AGENT], "group": 0},
    }
    Path(mp).write_text(json.dumps(meta))
    return run


def step_run(tmp):
    run = os.path.join(tmp, "stp", "host-1")
    test_offline.make(run, replays=8, engine=True)
    a0 = Analysis(Proc(run))
    span = {s["step"]: (s["start"], s["end"]) for s in a0.step_list}
    tsv(
        run,
        [(0, i, n, "activity") for i, n in enumerate(ACT)] + [(1, 10 + i, n, "roofline") for i, n in enumerate(MOPS)],
    )
    with open(os.path.join(run, "steps.tsv"), "a") as f:
        for st, g in ((2, 0), (5, 1)):
            f.write(f"{st}\t{span[st][0]}\t{json.dumps({'counters': g})}\n")
    recs = []
    t0, t1 = span[2]
    for i, n in enumerate(ACT):
        recs.append(DR.pack(t0, t1, 7, 2, 0, i, counts(float(t1 - t0))[n]))
    t0, t1 = span[5]
    for i, n in enumerate(MOPS):
        recs.append(DR.pack(t0, t1, 7, 5, 1, 10 + i, 1000.0 if n.endswith("_BF16") else 0.0))
    Path(run, "device_counters.bin").write_bytes(b"".join(recs))
    mp = os.path.join(run, "meta.json")
    meta = json.loads(Path(mp).read_text())
    meta["counters"] = {
        "version": 1,
        "platform": "rocm",
        "arch": "gfx950",
        "device": None,
        "rocm": {"dispatch": {"scope": "step", "agents": [AGENT]}},
    }
    Path(mp).write_text(json.dumps(meta))
    return run


def device_activity(tmp):
    run = device_run(tmp)
    rep = pm.activity(os.path.dirname(run))
    p = rep["processes"][0]
    want = {"shader_busy_pct": 40, "cu_busy_pct": 25, "mfma_busy_pct": 10, "hbm_read_gbps": 3000, "clock_mhz": 2400}
    check(p["platform"] == "rocm" and all(close(p["run"][k], v) for k, v in want.items()), f"over the run {p['run']}")
    dec = p["per_kind"]["decode"]
    check(
        dec["steps"] == 8 and all(close(dec[k], v) for k, v in want.items()),
        f"per step kind: decode {dec['steps']} steps",
    )
    check(p["steps_placed_by"] == {"kernel": 8}, f"steps placed by their kernels {p['steps_placed_by']}")
    md = pm.markdown(rep)
    check("gpu_busy_pct" in md and "8 by their kernel span" in md, "the report's table")
    env = dict(os.environ, PYTHONPATH=PYTHON_DIR)
    r = subprocess.run(
        [sys.executable, "-m", "ruppell", "report", "counters", os.path.dirname(run)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    check(
        r.returncode == 0 and "mfma_busy_pct" in r.stdout,
        f"ruppell report counters (rc {r.returncode}) {r.stderr[-200:]}",
    )
    from ruppell.export import chrome

    tr = chrome.build(os.path.dirname(run))
    cev = [e for e in tr["traceEvents"] if e.get("ph") == "C"]
    names = {e["name"] for e in cev}
    check(
        {"shader_busy_pct", "mfma_busy_pct", "hbm_read_gbps"} <= names
        and "gpu_busy_pct" not in names
        and all(close(e["args"]["value"], 40) for e in cev if e["name"] == "shader_busy_pct"),
        f"Chrome counter tracks ({len(cev)} events: {sorted(names)})",
    )
    try:
        import duckdb  # noqa: F401
        from ruppell import birdeye

        res = birdeye.run(os.path.dirname(run), out=os.path.join(tmp, "be"), rules=False)
        md = Path(tmp, "be", "REPORT.md").read_text(encoding="utf-8")
        check(
            res["tables"].get("device_activity", 0) == 2 and "## Device activity" in md,
            f"birdeye's device_activity sheet ({res['tables'].get('device_activity')} rows)",
        )
    except ImportError:
        print("skip birdeye: no duckdb")
    from ruppell.view import index as vindex
    from ruppell.view.server import Run

    vindex.build(os.path.dirname(run), log=lambda *_: None)
    v = Run(os.path.dirname(run))
    m = next(iter(v.procs.values())).meta
    labels = [t["label"] for t in m["tracks"] if t["kind"] == "counter"]
    check(
        labels[:3] == ["shader_busy_pct", "cu_busy_pct", "mfma_busy_pct"] and "GRBM_COUNT" in labels,
        f"the viewer's activity rows first ({labels[:4]})",
    )


def placement():
    """A step's span: its kernels', else its markers' (a sampled tracer's step outside its detail steps), else its
    CPU window."""
    from types import SimpleNamespace as NS

    d = {"start": np.array([100, 150, 50, 400], np.uint64), "end": np.array([200, 300, 60, 410], np.uint64)}
    a = NS(
        proc=NS(d=d),
        is_marker=np.array([False, False, True, True]),
        is_profiler=np.zeros(4, bool),
        step=np.array([1, 1, 2, 2]),
        step_list=[
            {"step": 1, "start": 90, "end": 310, "cpu_begin": 10, "cpu_end": 20},
            {"step": 2, "start": 50, "end": 410, "cpu_begin": 30, "cpu_end": 40},
            {"step": 3, "start": 500, "end": 500, "cpu_begin": 450, "cpu_end": 520},
        ],
    )
    sp = pm.step_spans(a)
    check(
        sp == {1: (100.0, 300.0, "kernel"), 2: (50.0, 410.0, "marker"), 3: (450.0, 520.0, "cpu")},
        f"step placement: kernels, markers, CPU window {sp}",
    )
    kb = [pm.kernel_busy(a, s) for s in ([(100, 300)], [(100, 500)], [(0, 100), (250, 350)], [(500, 600)])]
    check(kb == [100.0, 50.0, 25.0, 0.0], f"the trace's busy share: overlapping kernels merged, markers left out {kb}")


def step_scope(tmp):
    run = step_run(tmp)
    p = pm.activity(os.path.dirname(run))["processes"][0]
    cs = p["counter_steps"]["decode"]
    check("run" not in p and cs["steps"] == 2, f"two counter steps read whole, no device samples ({cs['steps']})")
    check(close(cs["shader_busy_pct"], 40) and close(cs["hbm_read_gbps"], 3000), "a counter step's activity")
    check(
        close(cs["mfma_flops per step"], 512 * 1000), f"a counter step's MFMA FLOPs ({cs.get('mfma_flops per step')})"
    )
    check("counter steps, each read whole" in pm.markdown({"processes": [p]}), "the report's counter-step table")


def from_database(tmp):
    """The report made from the run database's tables against the one made from the records."""
    from ruppell import birdeye

    def same(x, y, path="", out=None):
        out = [] if out is None else out
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    out.append(f"{path}.{k}")
                else:
                    same(x[k], y[k], f"{path}.{k}", out)
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (a, b) in enumerate(zip(x, y)):
                same(a, b, f"{path}[{i}]", out)
        elif isinstance(x, float) and isinstance(y, float):
            if not close(x, y):
                out.append(path)
        elif x != y:
            out.append(path)
        return out

    for name, make in (("device readings", device_run), ("counter steps read whole", step_run)):
        t = os.path.join(tmp, "db-" + name.split()[0])
        os.makedirs(t)
        run = os.path.dirname(make(t))
        of_records = pm.activity(run)["processes"]
        src = birdeye.source(run, keep_counter_steps=True)
        of_database = pm.activity_db(src.con, "d", list(range(len(src.ranks))))["processes"]
        diff = same(of_records, of_database)
        check(
            of_records and not diff,
            f"{name}: the report made from the run database is the records', value for value "
            f"({len(of_records)} process; {diff[:4]} differ)",
        )
        if name.startswith("device"):
            p = of_records[0]
            ids = sorted(int(x) for x in src.steps["step"].tolist())
            lo, hi = ids[1], ids[len(ids) // 2]
            cut = pm.activity_db(src.con, "d", [0], (lo, hi))["processes"][0]
            inside = sum(1 for x in ids if lo <= x <= hi)
            check(
                0 < cut["samples"] < p["samples"]
                and sum(v["steps"] for v in cut["per_kind"].values()) <= inside
                and sum(v["steps"] for v in cut["per_kind"].values()) < sum(v["steps"] for v in p["per_kind"].values())
                and set(cut["per_kind"]) <= set(p["per_kind"]),
                f"cut to steps {lo} to {hi}: the readings inside their span ({cut['samples']} of {p['samples']}), and "
                f"the steps of the cut by kind",
            )
            check(
                pm.activity_db(src.con, "d", [0], (10**9, 10**9 + 1))["processes"] == []
                and pm.activity_db(src.con, "d", [7])["processes"] == [],
                "a cut with no step, and a rank that is not there: no process",
            )


def main():
    formulas()
    placement()
    with tempfile.TemporaryDirectory() as tmp:
        device_activity(tmp)
        step_scope(tmp)
        from_database(tmp)
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
