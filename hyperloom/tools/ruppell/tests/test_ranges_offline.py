# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of NVTX and ROCTX ranges (ranges.bin), no GPU.

    PYTHONPATH=python python3 tests/test_ranges_offline.py

On the synthetic run of test_offline.py, adds range records the way the tool writes them
(records.h: ruppell_range_rec): "capture" around the graph's capture, with "fc" inside it around
the second and third captured launches; per replay, "step" around the side kernel's launch with
"side" inside it; an unscoped eager kernel inside "step"; a start/end range and a mark.
Then checks each kernel's range (replayed kernels by the range open at capture, eager ones by
the range open at launch), the nesting, that ruppell's scopes stay, the report (counts, nested
ranges counted in their parents, the GPU projection of eager kernels), the Chrome trace, and
birdeye's fallback to the range for a kernel with no scope.
"""

import os
import struct
import sys
import tempfile

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import numpy as np

import test_offline
from ruppell.engine import Analysis, Proc
from ruppell.export.chrome import build

R = struct.Struct("<6Q4I")  # ruppell_range_rec
assert R.size == 64
D = struct.Struct("<9Q6I")  # ruppell_dispatch_rec
A = struct.Struct("<5Q2I")  # ruppell_api_rec
PUSH, START, MARK = 1, 2, 3
PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def rng(t0, t1, name, kind=PUSH, depth=0, tid=11, payload=0, ptype=0, cat=0):
    return R.pack(t0, t1, tid, tid, name, payload, kind, depth, ptype, cat)


def write(run, names, recs):
    with open(os.path.join(run, "ranges.tsv"), "w") as f:
        f.write("".join(f"{i}\t{d}\t{t}\n" for i, (d, t) in names.items()))
    with open(os.path.join(run, "ranges.bin"), "wb") as f:
        f.write(b"".join(recs))


def rocm(tmp):
    run = os.path.join(tmp, "rocm", "host-1")
    test_offline.make(run, replays=4, rank=0, engine=True)
    a0 = Analysis(Proc(run))
    check(a0.report["nvtx"] is None and (a0.nvtx == -1).all(), "rocm: no ranges.bin, no ranges")
    p0 = a0.proc
    side = np.nonzero(p0.d["kernel_id"] == 5)[0]
    launch = {int(p0.api["corr"][j]): int(p0.api["start"][j]) for j in range(len(p0.api))}
    side_launch = [launch[int(p0.d["corr"][i])] for i in side.tolist()]

    # one unscoped eager kernel, launched inside replay 0's "step" but outside "side"
    s0 = int(p0.d["end"].max()) + 10_000
    with open(os.path.join(run, "dispatch.bin"), "ab") as f:
        f.write(D.pack(77777, 0, s0, s0 + 300, 5, 10**6, 2, 7, 11, 64, 1, 1, 64, 1, 1))
    with open(os.path.join(run, "api.bin"), "ab") as f:
        f.write(A.pack(77777, 0, side_launch[0] + 50, side_launch[0] + 60, 11, 1, test_offline.LAUNCH_OP))

    names = {
        1: ("roctx", "capture"),
        2: ("roctx", "fc"),
        3: ("roctx", "step"),
        4: ("roctx", "side"),
        5: ("roctx", "here"),
        6: ("roctx", "async"),
    }
    recs = [rng(1000, 1020, 1), rng(1003, 1004, 2, depth=1)]  # captured launches at 1002..1005
    for t in side_launch:
        recs += [rng(t - 30, t + 100, 3), rng(t - 10, t + 10, 4, depth=1)]
    recs += [rng(5, 5, 5, kind=MARK), rng(10, 20, 6, kind=START)]
    write(run, names, recs)

    p = Proc(run)
    a = Analysis(p)
    d = p.d
    R_ = len(side)
    check(p.ranges_recorded and len(p.ranges) == len(recs), f"rocm: {len(recs)} ranges read")

    def lab(i):
        return a.range_label(int(a.nvtx[i])) if a.nvtx[i] >= 0 else None

    for kid, want, path in [
        (1, "capture", ["capture"]),
        (2, "fc", ["capture", "fc"]),
        (3, "fc", ["capture", "fc"]),
        (4, "capture", ["capture"]),
    ]:
        ix = np.nonzero((d["kernel_id"] == kid) & a.is_replayed)[0]
        got = {lab(i) for i in ix.tolist()}
        check(
            got == {want} and a.range_path(int(a.nvtx[ix[0]])) == path,
            f"rocm: replayed kernel {kid} takes the range open at its capture: {got}",
        )
    check(
        {lab(i) for i in side.tolist()} == {"side"} and a.range_path(int(a.nvtx[side[0]])) == ["step", "side"],
        "rocm: eager side kernels take the range open at their launch, inside step",
    )
    check((a.scope[side] == 5).all(), "rocm: ruppell's scope stays on kernels with a range")
    extra = np.nonzero(d["corr"] == 77777)[0]
    check(
        len(extra) == 1 and lab(extra[0]) == "step" and a.scope[extra[0]] == 0,
        "rocm: an unscoped eager kernel takes its range, and no scope",
    )
    check((a.nvtx[a.is_marker] == -1).all(), "rocm: markers take no range")

    rep = a.report["nvtx"]
    by = {e["name"]: e for e in rep["by_name"]}
    check(
        rep["by_kind"] == {"push": 2 + 2 * R_, "mark": 1, "start": 1} and rep["by_domain"] == {"roctx": len(recs)},
        f"rocm report: kinds {rep['by_kind']} domains {rep['by_domain']}",
    )
    k = rep["kernels_in_a_range"]
    check(
        k["count"] == 5 * R_ + 1 and k["replayed"] == 4 * R_ and k["eager"] == R_ + 1,
        f"rocm report: kernels in a range {k}",
    )
    check(rep["kernels_with_a_range_and_no_scope"] == 1, "rocm report: one kernel with a range and no scope")
    check(
        by["capture"]["replayed_kernels"] == 4 * R_
        and by["capture"]["kernels"] == 0
        and by["fc"]["replayed_kernels"] == 2 * R_,
        f"rocm report: nested ranges count in their parent {by['capture']}",
    )
    check(
        by["side"]["kernels"] == R_
        and by["side"]["projected_ns"] == 500 * R_
        and by["step"]["kernels"] == R_ + 1
        and by["step"]["instances"] == R_,
        f"rocm report: eager kernels projected (side {by['side']['projected_ns']} ns)",
    )
    # step 0's projection spans the side kernel and the extra one (the first start to the last end)
    sk = int(side[0])
    span0 = (s0 + 300) - int(d["start"][sk])
    check(by["step"]["projected_ns"] == span0 + 500 * (R_ - 1), "rocm report: projection spans first to last kernel")
    check(by["here"]["instances"] == 1 and by["async"]["kind"] == "start", "rocm report: marks and start ranges kept")

    tr = build(os.path.dirname(run))
    nv = [e for e in tr["traceEvents"] if e.get("cat") == "nvtx"]
    check(
        sum(e["ph"] == "X" for e in nv) == 2 + 2 * R_
        and sum(e["ph"] == "i" for e in nv) == 1
        and sum(e["ph"] in ("b", "e") for e in nv) == 2,
        f"rocm chrome: {len(nv)} nvtx events",
    )
    ks = [e for e in tr["traceEvents"] if e.get("cat") == "kernel" and e["args"].get("corr") == 77777]
    check(
        ks and ks[0]["args"]["nvtx"] == ["step"] and ks[0]["name"].startswith("step · "),
        "rocm chrome: an unscoped kernel is labelled by its range",
    )

    from ruppell.birdeye import load

    t = load(os.path.dirname(run))
    sc = {t.scopes[int(s)] for s in t.scope[t.scope >= 0].tolist()}
    check("nvtx:step" in sc and "side" in sc, f"birdeye: the unscoped kernel's scope is its range ({sorted(sc)})")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        rocm(tmp)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
