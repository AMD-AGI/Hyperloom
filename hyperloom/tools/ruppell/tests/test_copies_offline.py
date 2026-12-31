# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of memory copies and sets (copies.bin), no GPU.

    PYTHONPATH=python python3 tests/test_copies_offline.py

On the synthetic run of test_offline.py, adds copy records the way the tool
writes them (records.h: ruppell_copy_rec): a host-to-device copy on the DMA
engines per step, issued by a hipMemcpyAsync under scope "side" inside the
step's CPU window, and one copy issued by a graph launch.
Then checks each copy's scope, attribution and step, the report, the witness
comparison (rocprofv3's memory-copy trace in the same process), birdeye's
timeline and tables, the Chrome trace and the PyTorch profiler's form.
"""

import json
import os
import struct
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)


import test_offline
from ruppell.engine import Analysis, Proc
from ruppell.export.chrome import build
from ruppell.validate.witness import compare_copies

CP = struct.Struct("<10Q4I")  # ruppell_copy_rec
assert CP.size == 96
A = struct.Struct("<5Q2I")  # ruppell_api_rec
PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def append(path, name, recs):
    with open(os.path.join(path, name), "ab") as f:
        f.write(b"".join(recs))


def rocm(tmp):
    run = os.path.join(tmp, "rocm", "host-1")
    test_offline.make(run, replays=4, rank=0, engine=True)
    p = Proc(run)
    a0 = Analysis(p)
    copies, api = [], []
    corr = 50000
    for s in a0.step_list:
        corr += 1
        cb = s["cpu_begin"]
        api.append(A.pack(corr, 5, cb + 5, cb + 15, 11, 1, test_offline.MEMCPY_OP))
        # HtoD (ROCm operation 2) into agent 7, from host agent 1; runs inside the step
        copies.append(CP.pack(corr, 5, s["start"] + 300, s["start"] + 700, 4096, 0, 7, 1, 0, 11, 0, 1, 2, 0))
    gl = next(int(r[5]) for r in p.cap.tolist() if r[0] == 4)  # the first graph launch's corr
    s0 = a0.step_list[0]
    copies.append(CP.pack(gl, 0, s0["start"] + 800, s0["start"] + 900, 64, 0, 7, 7, 0, 11, 0, 1, 4, 0))
    append(run, "api.bin", api)
    append(run, "copies.bin", copies)

    p = Proc(run)
    a = Analysis(p)
    n = len(a0.step_list)
    check(len(p.copies) == n + 1 and p.copies_recorded, f"rocm: {n + 1} copies read")
    check(
        a.copy_names[:n] == ["Memcpy HtoD"] * n and a.copy_names[n] == "Memcpy DtoD", f"rocm: names {set(a.copy_names)}"
    )
    check((a.copy_scope[:n] == 5).all() and (a.copy_how[:n] == 1).all(), "rocm: eager copies take the pushed scope")
    check(a.copy_how[n] == 3 and a.copy_scope[n] == 0, "rocm: a copy issued by a graph launch is graph:no-scope")
    steps = [s["step"] for s in a0.step_list]
    check(
        a.copy_step[:n].tolist() == steps and (a.copy_step_rule[:n] == 2).all(),
        f"rocm: each copy in the step whose CPU window issued it {a.copy_step[:n].tolist()}",
    )
    rep = a.report["copies"]
    check(
        rep["count"] == n + 1
        and rep["by_name"]["Memcpy HtoD"]["bytes"] == 4096 * n
        and rep["attributed_by"] == {"eager": n, "graph:no-scope": 1},
        f"rocm: report {rep}",
    )

    # the witness: rocprofv3's memory-copy trace of the same process
    rows = [
        {"corr": int(c["corr"]), "start": int(c["start"]), "end": int(c["end"]), "direction": "", "bytes": None}
        for c in p.copies
    ]
    w = compare_copies(p, rows)
    check(w["all_matched"] and w["matched_identical"] == n + 1, f"rocm witness: all copies matched {w}")
    rows[0] = dict(rows[0], end=rows[0]["end"] + 1)
    check(not compare_copies(p, rows)["all_matched"], "rocm witness: a copy with another end does not match")

    # birdeye: copies in the timeline and the tables; the Chrome trace
    from ruppell.birdeye import load
    from ruppell.birdeye.analyses import analyze
    from ruppell.birdeye.report import limitations

    t = load(os.path.dirname(run))
    res = analyze(t)
    lims = limitations(t.info, res)
    tl = {r[1]: r[2] for r in res["sheets"]["gpu_timeline"].rows if r[0] == "rank 0"}
    check(
        abs(tl["total_memcpy_time"] - (400 * n + 100) / 1e6) < 1e-9,
        f"rocm birdeye: memcpy time {tl['total_memcpy_time']}",
    )
    cats = {r[0]: r[1] for r in res["sheets"]["category_summary"].rows}  # kernel_summary is kernels only, as TraceLens
    check(cats.get("memcpy") == n + 1, f"rocm birdeye: copies in category_summary {cats}")
    check(not any(x["id"] == "memcpy-unrecorded" for x in lims), "rocm birdeye: memcpy-unrecorded not claimed")
    tr = build(os.path.dirname(run))
    ev = [e for e in tr["traceEvents"] if e.get("cat") == "memcpy"]
    check(
        len(ev) == n + 1 and all(e["tid"] >= 200 for e in ev) and ev[0]["args"]["scope"]["name"] == "side",
        f"rocm chrome: {len(ev)} copy slices on the copies track",
    )

    # the census: each step's copies, their time and bytes
    from ruppell.census import compute

    out = os.path.join(tmp, "census_rocm")
    os.makedirs(out)
    compute(os.path.dirname(run), out_dir=out)
    lines = [json.loads(x) for x in Path(out, "census.jsonl").read_text().splitlines()]
    got = [(ln["step"], ln["copies"], ln["copy_ns"], ln["copy_bytes"]) for ln in lines]
    want = [(s, 2 if i == 0 else 1, 500 if i == 0 else 400, 4096 + (64 if i == 0 else 0)) for i, s in enumerate(steps)]
    check(got == want, f"rocm census: copies per step {got}")

    # the PyTorch profiler's form: the DMA engines' copies with their calls, and the copies HIP ran as kernels
    kernels = Path(run, "kernels.tsv")
    kernels.write_text(kernels.read_text().replace("k_side", "__amd_rocclr_copyBuffer"))
    from ruppell.export import torch_profiler

    evs = torch_profiler.build(os.path.dirname(run))["traceEvents"]
    calls = {e["args"]["correlation"]: e["name"] for e in evs if e.get("cat") == "cuda_runtime"}
    got = [(e["name"], calls[e["args"]["correlation"]]) for e in evs if e.get("cat") == "gpu_memcpy"]
    want = [("__amd_rocclr_copyBuffer", "hipLaunchKernel")] * n + [("Memcpy HtoD", "hipMemcpyAsync")] * n
    check(got == [*want, ("Memcpy DtoD", "hipGraphLaunch")], f"torch form: every copy and what launched it {got}")
    append(run, "copies.bin", [CP.pack(77777, 0, s0["start"] + 800, s0["start"] + 900, 64, 0, 7, 7, 0, 11, 0, 1, 2, 0)])
    evs = torch_profiler.build(os.path.dirname(run))["traceEvents"]
    left = {e["args"]["correlation"] for e in evs if e.get("cat") == "gpu_memcpy"} - {
        e["args"]["correlation"] for e in evs if e.get("cat") == "cuda_runtime"
    }
    check(len(left) == 1, f"torch form: a copy whose call was not recorded is written without one {left}")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        rocm(tmp)
    print(f"copies offline: {len(PASSED)} checks passed, {len(FAILED)} failed")
    if FAILED:
        sys.exit(1)


if __name__ == "__main__":
    main()
