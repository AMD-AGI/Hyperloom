# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of gray-parrot's sets, derived metrics and counters table (docs/gray-parrot), no GPU.

    PYTHONPATH=python python3 tests/gp/test_gp_derived_offline.py

- derived.py: each gfx950 metric from raw values by the SDK's formulas (FETCH_SIZE's and WRITE_SIZE's
  bytes, HBM bytes, MFMA FLOPs over all eight precisions, hit rates, intensity); a metric missing an input
  left out;
- the counters table (table.py) on test_offline.py's synthetic run, with an aten op at every kernel's launch
  (a replayed kernel's at its capture) and three counter steps, one per group (roofline r1 and r2, memory
  m3), whose values equal the model: a GEMM's FLOPs and HBM bytes at ratio 1, every group's dispatch
  counted, time from timing steps only (not counter steps, not the step after each), rates, percent of
  peak and the bound from an arch file;
- `ruppell report counters --derived` and birdeye's `counters` sheet on that run; `ruppell counters list`;
- ruppell.counters: a counter step records the CPU op tree, and stopping gives detail sampling's choice back.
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
sys.path.insert(0, HERE)

import numpy as np

import probe_check
import test_offline
from ruppell.engine import OP_DT, Analysis, Proc
from ruppell.gray_parrot import derived, table

CR = struct.Struct("<QQQQIHHd")  # ruppell_counter_rec: key0 key1 seq agent step group counter value
PASSED, FAILED = [], []

R1 = ["SQ_INSTS_VALU_MFMA_MOPS_" + p for p in derived.MOPS] + [
    "TCC_EA0_RDREQ_128B",
    "TCC_EA0_RDREQ_64B",
    "TCC_EA0_RDREQ_32B",
]
R2 = [
    "SQ_INSTS_VALU_FLOPS_FP16",
    "SQ_INSTS_VALU_FLOPS_FP32",
    "SQ_INSTS_VALU_FLOPS_FP64",
    "TCC_EA0_WRREQ",
    "TCC_EA0_WRREQ_64B",
]
M3 = ["TCC_EA0_RDREQ_DRAM_32B", "TCC_EA0_WRREQ_WRITE_DRAM_32B"]
BF = "c10::BFloat16"
# each kernel's op: k_fc1 and k_fc2 GEMMs (M = 8 tokens), k_act an elementwise op, k_attn none modelled
OPS = {
    "k_attn": ("vllm::attn", [[8, 4096]], [BF]),
    "k_fc1": ("aten::mm", [[8, 4096], [4096, 1024]], [BF, BF]),
    "k_act": ("aten::silu", [[8, 1024]], [BF]),
    "k_fc2": ("aten::mm", [[8, 1024], [1024, 4096]], [BF, BF]),
    "k_side": ("aten::add", [[8, 4096], [8, 4096], []], [BF, BF, "Scalar"]),
}


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def model(op, dims):
    if op != "aten::mm":
        return None, None
    (m, k), (_, n) = dims
    return 2 * m * n * k, 2 * (m * k + k * n + m * n)


def formulas():
    v = dict.fromkeys(R1 + R2 + M3 + ["TCC_HIT", "TCC_MISS", "TCP_TOTAL_CACHE_ACCESSES", "TCP_CACHE_MISS"], 0.0)
    v.update(
        {
            "SQ_INSTS_VALU_MFMA_MOPS_BF16": 1000,
            "SQ_INSTS_VALU_MFMA_MOPS_F8": 10,
            "SQ_INSTS_VALU_FLOPS_FP32": 300,
            "TCC_EA0_RDREQ_128B": 5,
            "TCC_EA0_RDREQ_64B": 3,
            "TCC_EA0_RDREQ_32B": 2,
            "TCC_EA0_WRREQ": 10,
            "TCC_EA0_WRREQ_64B": 4,
            "TCC_EA0_RDREQ_DRAM_32B": 100,
            "TCC_EA0_WRREQ_WRITE_DRAM_32B": 20,
            "TCC_HIT": 30,
            "TCC_MISS": 10,
            "TCP_TOTAL_CACHE_ACCESSES": 200,
            "TCP_CACHE_MISS": 50,
        }
    )
    m = derived.evaluate("gfx950", v)
    check(
        m["fetch_bytes"] == 5 * 128 + 3 * 64 + 2 * 32 and m["write_bytes"] == 6 * 32 + 4 * 64,
        f"FETCH_SIZE and WRITE_SIZE in bytes ({m['fetch_bytes']}, {m['write_bytes']})",
    )
    check(m["hbm_read_bytes"] == 3200 and m["hbm_write_bytes"] == 640, "HBM bytes: 32 per DRAM request unit")
    check(
        m["mfma_flops"] == 512 * 1010 and m["mfma_ops_f8"] == 5120 and m["flops"] == 512 * 1010 + 64 * 300,
        f"MFMA FLOPs over every precision, F8 included (the SDK's MfmaFlops leaves it out); VALU x 64 lanes; flops {m['flops']}",
    )
    check(m["l2_hit"] == 0.75 and m["vl1d_hit"] == 0.75, "L2 and vL1D hit rates")
    check(abs(m["intensity_hbm"] - m["flops"] / 3840) < 1e-9, "intensity at HBM")
    part = derived.evaluate("gfx950", {"SQ_INSTS_VALU_MFMA_MOPS_" + p: 1.0 for p in derived.MOPS})
    check(
        "mfma_flops" in part and "flops" not in part and "fetch_bytes" not in part,
        f"a metric missing an input is left out ({sorted(part)})",
    )
    check(
        all(x["formula"] for x in derived.describe("gfx950")) and derived.metrics("gfx1100") == [],
        "every metric has its formula; an architecture without one has none",
    )


def make_run(tmp):
    run = os.path.join(tmp, "run", "host-1")
    test_offline.make(run, replays=8, engine=True)
    a0 = Analysis(Proc(run))
    d = a0.proc.d
    st = probe_check._step_of(a0)
    kname = {i: a0.kernel_name.get(int(d["kernel_id"][i]), "?") for i in range(len(d))}
    # ops: one at every launch point, zero-length, depth 0: a replayed kernel's at its capture (the engine's
    # launch point), an eager one's at its launching call (the engine finds those only once a run has ops)
    sig_of = {name: i + 1 for i, name in enumerate(OPS)}
    api = a0.proc.api
    call = {int(c): (int(s), int(t)) for c, s, t in zip(api["corr"], api["start"], api["thread_id"])}
    seen, recs = set(), []
    for i in range(len(d)):
        if a0.is_marker[i]:
            continue
        k = (int(a0.launch_ts[i]), int(a0.launch_tid[i])) if a0.is_replayed[i] else call.get(int(d["corr"][i]))
        if not k or not k[0]:
            continue
        if k in seen:
            continue
        seen.add(k)
        recs.append((k[0], k[0], k[1], sig_of[kname[i]], 1, 0))
    o = np.zeros(len(recs), dtype=OP_DT)
    for j, f in enumerate(("t0", "t1", "thread_id", "id", "kind", "depth")):
        o[f] = [r[j] for r in recs]
    o.tofile(os.path.join(run, "ops.bin"))
    with open(os.path.join(run, "ops.tsv"), "w") as f:
        for name, (op, dims, types) in OPS.items():
            f.write(f"{sig_of[name]}\t{json.dumps({'name': op, 'dims': dims, 'types': types})}\n")
    # counter steps 2, 4 and 6: groups 0 (r1), 1 (r2), 2 (m3); a counter keeps its number across groups
    num = {c: i for i, c in enumerate(R1 + R2 + M3 + ["GRBM_GUI_ACTIVE"])}
    groups = {0: R1, 1: R2, 2: M3}
    with open(os.path.join(run, "counters.tsv"), "w") as f:
        f.write("group\tcounter\tname\tset\tkind\tsource\treduce\tunit\n")
        for g, cs in groups.items():
            for c in cs + ["GRBM_GUI_ACTIVE"]:
                f.write(
                    f"{g}\t{num[c]}\t{c}\t{'memory' if g == 2 else 'roofline'}\tbase\t{c.split('_')[0]}\tsum\tcount\n"
                )
    start = {s["step"]: s["start"] for s in a0.step_list}
    with open(os.path.join(run, "steps.tsv"), "a") as f:
        for step, g in ((2, 0), (4, 1), (6, 2)):
            f.write(f"{step}\t{start[step]}\t{json.dumps({'counters': g})}\n")
    cr = []
    for step, g in ((2, 0), (4, 1), (6, 2)):
        for i in np.nonzero(st == step)[0].tolist():
            if a0.is_marker[i]:
                continue
            op, dims, _ = OPS[kname[i]]
            fl, by = model(op, dims)
            v = dict.fromkeys(groups[g], 0.0)
            if g == 0 and fl:
                v["SQ_INSTS_VALU_MFMA_MOPS_BF16"] = fl / 512
                v["TCC_EA0_RDREQ_128B"] = 2 * (dims[0][0] * dims[0][1] + dims[1][0] * dims[1][1]) / 128
            if g == 1:
                v["SQ_INSTS_VALU_FLOPS_FP32"] = 8 * 1024 / 64 if kname[i] == "k_act" else 0.0
                v["TCC_EA0_WRREQ"] = v["TCC_EA0_WRREQ_64B"] = 256.0
            if g == 2 and by:
                n_out = dims[0][0] * dims[1][1]
                v["TCC_EA0_RDREQ_DRAM_32B"] = (by - 2 * n_out) / 32
                v["TCC_EA0_WRREQ_WRITE_DRAM_32B"] = 2 * n_out / 32
            did = int(d["dispatch_id"][i])
            for c, x in v.items():
                # a value split over two records, as the tool's callback can deliver it
                cr += [CR.pack(did, 0, 0, 7, step, g, num[c], x / 2), CR.pack(did, 0, 0, 7, step, g, num[c], x / 2)]
            cr.append(CR.pack(did, 0, 0, 7, step, g, num["GRBM_GUI_ACTIVE"], 1000.0))
    with open(os.path.join(run, "counters.bin"), "wb") as f:
        f.write(b"".join(cr))
    mp = os.path.join(run, "meta.json")
    meta = json.loads(Path(mp).read_text())
    meta["counters"] = {"version": 1, "platform": "rocm", "arch": "gfx950", "device": None}
    Path(mp).write_text(json.dumps(meta))
    return run


def counters_table(tmp):
    run = make_run(tmp)
    arch = os.path.join(tmp, "arch.json")
    Path(arch).write_text(
        json.dumps({"name": "T", "mem_bw_gbps": 5000, "max_achievable_tflops": {"matrix_bf16": 1000}})
    )
    rep = table.table(os.path.dirname(run), arch)
    p = rep["processes"][0]
    rows = {r["kernel"]: r for r in p["rows"]}
    check(p["arch"] == "gfx950" and set(rows) == set(OPS), f"a row per kernel and op ({sorted(rows)})")
    for k in ("k_fc1", "k_fc2"):
        r = rows[k]
        fl, by = model(*OPS[k][:2])
        check(
            r["op"] == "aten::mm" and r["flops"] == fl and r["flops_model"] == fl and r["flops_ratio"] == 1.0,
            f"{k}: measured FLOPs {r['flops']} = the model's 2*M*N*K {fl}",
        )
        check(r["bytes_model"] == by and r["hbm_bytes_ratio"] == 1.0, f"{k}: HBM bytes = the model's {by}")
        check(
            r["groups"] == {"0": 1, "1": 1, "2": 1} and r["dispatches_counted"] == 3,
            f"{k}: each group counted once ({r['groups']})",
        )
        check(r["time_us"] == 1.0 and r["timed_n"] == 2, f"{k}: time from the two timing steps only ({r['timed_n']})")
        check(
            abs(r["tflops"] - fl / 1000 / 1e3) < 1e-12 and abs(r["pct_peak_flops"] - 100 * r["tflops"] / 1000) < 1e-9,
            f"{k}: TFLOP/s {r['tflops']:.4g}, {r['pct_peak_flops']:.3g}% of the arch file's bf16 peak",
        )
        check(r["precision"] == "BF16" and r["bound"] == "memory", f"{k}: bf16 MFMA, memory-bound ({r['bound']})")
        check(
            r["inputs"] == "x".join(map(str, OPS[k][1][0])) + ", " + "x".join(map(str, OPS[k][1][1])),
            f"{k}: inputs as {r['inputs']}",
        )
    a = rows["k_act"]
    check(
        a["op"] == "aten::silu"
        and a["flops"] == 8 * 1024
        and a["flops_model"] is None
        and a["precision"] == "VALU FP32",
        f"k_act: VALU FLOPs {a['flops']} (a wave instruction counted once, x 64), no model, VALU fp32's peak",
    )
    check(
        rows["k_side"]["op"] == "aten::add" and rows["k_side"]["inputs"] == "8x4096, 8x4096, -",
        f"k_side (eager): its op at its launch ({rows['k_side']['inputs']})",
    )
    check(rows["k_attn"]["op"] == "vllm::attn" and rows["k_attn"]["flops"] == 0.0, "k_attn: an op without a model")
    md = table.markdown(rep)
    check("| `k_fc1` |" in md and "fetch_bytes" in md, "markdown: a row per kernel, the formulas")
    env = dict(os.environ, PYTHONPATH=PYTHON_DIR)
    r = subprocess.run(
        [sys.executable, "-m", "ruppell", "report", "counters", os.path.dirname(run), "--derived", "--arch", arch],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    check(
        r.returncode == 0 and "aten::mm" in r.stdout,
        f"ruppell report counters --derived (rc {r.returncode}) {r.stderr[-200:]}",
    )
    r = subprocess.run(
        [sys.executable, "-m", "ruppell", "counters", "list", "--arch", "gfx950"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    check(
        r.returncode == 0 and "roofline/r1" in r.stdout and "DOES NOT FIT" not in r.stdout,
        "ruppell counters list: gfx950 fits",
    )
    try:
        import duckdb  # noqa: F401
    except ImportError:
        print("skip birdeye's sheet: no duckdb")
        return
    from ruppell import birdeye

    res = birdeye.run(os.path.dirname(run), out=os.path.join(tmp, "be"), arch=arch, rules=False)
    rep_md = Path(tmp, "be", "REPORT.md").read_text(encoding="utf-8")
    check(
        res["tables"].get("counters") == len(OPS)
        and "## Hardware counters" in rep_md
        and os.path.exists(os.path.join(tmp, "be", "counters.csv")),
        f"birdeye's counters sheet ({res['tables'].get('counters')} rows)",
    )


def op_tree_in_counter_steps():
    from ruppell import _lib, api, cpu_ops

    class Tool:
        def ruppell_counters(self, on, group, step):
            return 0 if not on else 1

        def ruppell_detail(self, on):
            return 0

    calls = []
    real = (_lib.tool, api._mode, cpu_ops.pause, api._fine_scopes)
    _lib.tool, api._mode = (lambda: Tool()), "active"
    cpu_ops.pause = lambda paused: calls.append(paused)
    try:
        api._fine_scopes = False
        api.counters(True, group=1, step=3, drain=False)
        api.counters(False, drain=False)
        check(calls == [False, True], f"outside detail: the op tree on for the counter step, then paused ({calls})")
        calls.clear()
        api.detail(True)
        api.counters(True, group=1, step=4, drain=False)
        api.counters(False, drain=False)
        check(calls == [False, False, False], f"inside detail: it stays on ({calls})")
    finally:
        _lib.tool, api._mode, cpu_ops.pause, api._fine_scopes = real


def from_database(tmp):
    """The table made from the run database (table.table_db, what birdeye's sheet is made of) against the one
    made from the records, and cut to some steps."""
    from ruppell import birdeye

    t = os.path.join(tmp, "db")
    os.makedirs(t)
    run = make_run(t)
    arch = os.path.join(t, "arch.json")
    Path(arch).write_text(
        json.dumps({"name": "T", "mem_bw_gbps": 5000, "max_achievable_tflops": {"matrix_bf16": 1000}})
    )
    of_records = table.table(os.path.dirname(run), arch)
    src = birdeye.source(os.path.dirname(run), keep_counter_steps=True)
    of_database = table.table_db(src.con, "d", list(range(len(src.ranks))), arch)
    a, b = of_records["processes"][0], of_database["processes"][0]
    same = json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    check(
        len(of_database["processes"]) == 1 and same and table.sheet_rows(of_records) == table.sheet_rows(of_database),
        f"the table made from the run database is the records', value for value ({len(b['rows'])} rows, "
        f"{b['counted_dispatches']} counted dispatches, {b['counter_steps']} counter steps)",
    )
    ids = sorted(int(x) for x in src.steps["step"].tolist())
    counted = sorted(
        {
            int(x)
            for (x,) in src.con.execute(
                "SELECT a.step FROM d.activities a WHERE a.kind = 0 AND a.dispatch_id IN (SELECT dispatch_id FROM d.counter_values)"
            ).fetchall()
        }
    )
    one = table.table_db(src.con, "d", [0], arch, (counted[0], counted[0]))["processes"]
    check(
        len(counted) > 1
        and one
        and 0 < one[0]["counted_dispatches"] < b["counted_dispatches"]
        and {r["kernel"] for r in one[0]["rows"]} <= {r["kernel"] for r in b["rows"]},
        f"cut to step {counted[0]}: the dispatches counted in it alone ({one[0]['counted_dispatches'] if one else None} of "
        f"{b['counted_dispatches']}; the steps with counted dispatches are {counted} of {len(ids)})",
    )
    check(
        table.table_db(src.con, "d", [0], arch, (10**9, 10**9 + 1))["processes"] == []
        and table.table_db(src.con, "d", [5], arch)["processes"] == [],
        "a cut with no counted dispatch, and a rank that is not there: no process",
    )

    # a run with no aten op, where a kernel runs under several scopes (a layer each): the database has the
    # scope's op where the records have none, and the kernel's row is still over every one of its dispatches
    from ruppell.view import synth

    bare = os.path.join(tmp, "bare")
    synth.make(bare, ranks=1, steps=40, layers=3, seed=1)
    pdir = next(
        os.path.join(bare, d) for d in sorted(os.listdir(bare)) if os.path.exists(os.path.join(bare, d, "dispatch.bin"))
    )
    a0 = Analysis(Proc(pdir))
    d = a0.proc.d
    st = probe_check._step_of(a0)
    start = {x["step"]: x["start"] for x in a0.step_list}
    counted_steps = [x["step"] for x in a0.step_list if x["fields"].get("phase") == "engine"][3:8:2]
    with open(os.path.join(pdir, "counters.tsv"), "w") as f:
        f.write("group\tcounter\tname\tset\tkind\tsource\treduce\tunit\n")
        f.write("0\t0\tSQ_INSTS_VALU_MFMA_MOPS_BF16\troofline\tbase\tSQ\tsum\tcount\n")
    with open(os.path.join(pdir, "steps.tsv"), "a") as f:
        for step in counted_steps:
            f.write(f"{step}\t{start[step]}\t{json.dumps({'counters': 0})}\n")
    with open(os.path.join(pdir, "counters.bin"), "wb") as f:
        for step in counted_steps:
            for i in np.nonzero(st == step)[0].tolist():
                if not a0.is_marker[i]:
                    f.write(CR.pack(int(d["dispatch_id"][i]), 0, 0, 7, step, 0, 0, 512.0))
    mp = os.path.join(pdir, "meta.json")
    meta = json.loads(Path(mp).read_text())
    meta["counters"] = {"version": 1, "platform": "rocm", "arch": "gfx950", "device": None}
    Path(mp).write_text(json.dumps(meta))
    for stale in ("ruppell.duckdb", "ruppell.duckdb.wal"):
        if os.path.exists(os.path.join(bare, stale)):
            os.remove(os.path.join(bare, stale))
    of_records = table.table(bare, arch)
    src = birdeye.source(bare, keep_counter_steps=True)
    of_database = table.table_db(src.con, "d", [0], arch)
    a, b = of_records["processes"][0], of_database["processes"][0]
    under = src.con.execute(
        "SELECT max(n) FROM (SELECT count(DISTINCT op_id) AS n FROM d.activities WHERE kind = 0 "
        "AND dispatch_id IN (SELECT dispatch_id FROM d.counter_values) GROUP BY kernel_id)"
    ).fetchall()[0][0]
    same = json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    check(
        a["rows"]
        and under > 1
        and all(r["op"] == "" for r in b["rows"])
        and same
        and max(r["timed_n"] for r in b["rows"]) > len(counted_steps),
        f"with no aten op a kernel that runs under {under} scopes is one row, timed over every dispatch of it, as the "
        f"records have it ({len(b['rows'])} rows; the most timed {max(r['timed_n'] for r in b['rows']) if b['rows'] else None})",
    )


def main():
    formulas()
    with tempfile.TemporaryDirectory() as tmp:
        counters_table(tmp)
        from_database(tmp)
    op_tree_in_counter_steps()
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
