# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of collective calls (the adapter's records), no GPU.

    PYTHONPATH=python python3 tests/test_collectives_offline.py

On the synthetic run of test_offline.py, the way the vLLM
adapter records a collective call (adapters/vllm/collectives.py: api.collective_id, a "collective"
definition with its parent scope, pushed as the external id): the third captured launch (scope
"layers.0.act") made inside an all-reduce call, its kernel named as vLLM's custom all-reduce; the
side kernel launched inside another call; a broadcast defined outside any scope.
And nccl.tsv, ruppell's NCCL profiler plugin: RCCL's lines (interface v4, wall_clock64 ticks of
10 ns, ncclDevKernel_Generic naming no function).
Then checks that those kernels keep their module scope and carry the call (eager and replayed),
the report's coverage and per-call rows, the Chrome trace, and that birdeye still reads the run.
"""

import csv
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import numpy as np

import test_offline
from ruppell.engine import HOW_EAGER, HOW_GRAPH, Analysis, Proc, _nccl_tick
from ruppell.export.chrome import build

C = struct.Struct("<7Q")  # ruppell_cap_rec
D = struct.Struct("<9Q6I")  # ruppell_dispatch_rec
PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def coll_def(cid, op, parent, **attrs):
    """A "collective" definition; with parent None, a kind the tool pairs with its scope."""
    a = {
        "backend": "custom",
        "method": "all_reduce",
        "dtype": "bfloat16",
        "numel": 16384,
        "bytes": 32768,
        "world": 2,
        "rank": 0,
        "captured": True,
        **attrs,
        **({} if parent is None else {"parent": parent}),
    }
    return f"{cid}\tcollective\t{op}\t{json.dumps(a)}\n"


COLL_AT_BASE = 1 << 56  # runtime/src/records.h, RUPPELL_EXT_COLL_AT_BASE


def coll_at_def(cid, kind, parent):
    """What ruppell_push_collective defines: a kind paired with the scope it was called from."""
    return f"{cid}\tcollective_at\t-\t{json.dumps({'collective': kind, 'parent': parent})}\n"


def rename_kernel(run, kid, name):
    rows = [ln.split("\t") for ln in Path(run, "kernels.tsv").read_text().splitlines()]
    with open(os.path.join(run, "kernels.tsv"), "w") as f:
        f.write("".join(f"{r[0]}\t{name if int(r[0]) == kid else r[1]}\n" for r in rows))


def rewrite(run, name, st, fn):
    b = Path(run, name).read_bytes()
    recs = [list(st.unpack_from(b, o)) for o in range(0, len(b), st.size)]
    with open(os.path.join(run, name), "wb") as f:
        f.write(b"".join(st.pack(*fn(r)) for r in recs))


def rocm(tmp):
    run = os.path.join(tmp, "rocm", "host-1")
    test_offline.make(run, replays=4, rank=0, engine=True)
    a0 = Analysis(Proc(run))
    check(a0.report["collectives"] is None and (a0.coll == 0).all(), "rocm: no collective definitions, no calls")
    rename_kernel(run, 3, "void vllm::cross_device_reduce_1stage<__hip_bfloat16, 2>(vllm::RankData*)")
    with open(os.path.join(run, "defs.tsv"), "a") as f:
        f.write(coll_def(50, "all_reduce", 3))
        f.write(coll_def(51, "all_reduce", 5, backend="nccl", captured=False))
        f.write(coll_def(52, "broadcast", 0, backend="torch.distributed"))
    # the third captured launch (ext 3, "layers.0.act") inside call 50; the side kernel inside 51
    rewrite(run, "capture.bin", C, lambda r: r[:5] + [50] + r[6:] if r[0] == 5 and r[5] == 3 else r)
    rewrite(run, "dispatch.bin", D, lambda r: r[:1] + [51] + r[2:] if r[4] == 5 else r)
    p = Proc(run)
    a = Analysis(p)
    d = p.d
    R = int((d["kernel_id"] == 5).sum())
    k3 = np.nonzero(d["kernel_id"] == 3)[0]
    ks = np.nonzero(d["kernel_id"] == 5)[0]
    check(
        len(k3) == R and (a.scope[k3] == 3).all() and (a.coll[k3] == 50).all() and (a.how[k3] == HOW_GRAPH).all(),
        "rocm: replayed all-reduce kernels keep their module scope and carry the captured call",
    )
    check(
        (a.scope[ks] == 5).all() and (a.coll[ks] == 51).all() and (a.how[ks] == HOW_EAGER).all(),
        "rocm: eager kernels inside a call keep their scope and carry it",
    )
    check(
        a.coll_info(50)
        == {
            "id": 50,
            "op": "all_reduce",
            "backend": "custom",
            "method": "all_reduce",
            "dtype": "bfloat16",
            "numel": 16384,
            "bytes": 32768,
            "world": 2,
            "rank": 0,
            "captured": True,
        },
        f"rocm: coll_info {a.coll_info(50)}",
    )
    check(a.report["attributed_share"] == a0.report["attributed_share"], "rocm: attribution unchanged by the calls")
    rep = a.report["collectives"]
    rows = {(r["op"], r["backend"]): r for r in rep["by_call"]}
    check(
        rep["collective_kernels"] == R
        and rep["with_a_call"] == R
        and rep["share_with_a_call"] == 1.0
        and rep["replayed"] == {"kernels": R, "with_a_call": R},
        f"rocm report: coverage {rep}",
    )
    check(
        rows[("all_reduce", "custom")]["collective_kernels"] == R
        and rows[("all_reduce", "custom")]["replayed"] == R
        and rows[("all_reduce", "custom")]["bytes"] == 32768,
        "rocm report: the all-reduce row",
    )
    check(
        rows[("all_reduce", "nccl")]["collective_kernels"] == 0 and rows[("all_reduce", "nccl")]["other_kernels"] == R,
        "rocm report: a call's non-collective kernels are counted apart",
    )
    tr = build(os.path.dirname(run))
    ev = [
        e
        for e in tr["traceEvents"]
        if e.get("cat") == "kernel" and "cross_device_reduce" in e["args"].get("kernel", "")
    ]
    check(
        ev and ev[0]["args"]["collective"]["op"] == "all_reduce" and ev[0]["args"]["scope"]["name"] == "layers.0.act",
        "rocm chrome: the kernel carries its call beside its scope",
    )
    from ruppell.birdeye import load

    t = load(os.path.dirname(run))
    check(len(t.scopes) > 0, "birdeye: reads a run with collective calls")


def rocm_paired(tmp):
    """Calls the tool paired with their scope (ruppell_push_collective): the kernels carry a
    "collective_at" id, keep its parent as their scope, and carry its kind as their call; the
    report counts kinds."""
    run = os.path.join(tmp, "rocm_at", "host-1")
    test_offline.make(run, replays=4, rank=0, engine=True)
    a0 = Analysis(Proc(run))
    rename_kernel(run, 3, "void vllm::cross_device_reduce_1stage<__hip_bfloat16, 2>(vllm::RankData*)")
    at0, at1 = COLL_AT_BASE, COLL_AT_BASE + 1
    with open(os.path.join(run, "defs.tsv"), "a") as f:
        f.write(coll_def(50, "all_reduce", None))
        f.write(coll_def(51, "all_reduce", None, backend="nccl", captured=False))
        f.write(coll_at_def(at0, 50, 3))
        f.write(coll_at_def(at1, 51, 5))
    rewrite(run, "capture.bin", C, lambda r: r[:5] + [at0] + r[6:] if r[0] == 5 and r[5] == 3 else r)
    rewrite(run, "dispatch.bin", D, lambda r: r[:1] + [at1] + r[2:] if r[4] == 5 else r)
    p = Proc(run)
    a = Analysis(p)
    d = p.d
    k3 = np.nonzero(d["kernel_id"] == 3)[0]
    ks = np.nonzero(d["kernel_id"] == 5)[0]
    check(
        len(k3) and (a.scope[k3] == 3).all() and (a.coll[k3] == 50).all() and (a.how[k3] == HOW_GRAPH).all(),
        "rocm paired: replayed kernels keep their module scope and carry the call's kind",
    )
    check(
        len(ks) and (a.scope[ks] == 5).all() and (a.coll[ks] == 51).all(),
        "rocm paired: eager kernels keep their scope and carry the call's kind",
    )
    check(
        a.coll_info(50)
        == {
            "id": 50,
            "op": "all_reduce",
            "backend": "custom",
            "method": "all_reduce",
            "dtype": "bfloat16",
            "numel": 16384,
            "bytes": 32768,
            "world": 2,
            "rank": 0,
            "captured": True,
        },
        f"rocm paired: coll_info {a.coll_info(50)}",
    )
    check(
        a.report["attributed_share"] == a0.report["attributed_share"] and a.report["collectives"]["calls_defined"] == 2,
        f"rocm paired: attribution unchanged, 2 kinds defined ({a.report['collectives']['calls_defined']})",
    )


def write_calls(run, a0, kinds):
    """calls.bin as the tool writes it (calls.h): a range around each launch point of the kernels
    named in kinds {kernel id: the call's kind}, from analysis a0's launch points."""
    from ruppell.engine import RANGE_DT

    d = a0.proc.d
    recs = []
    for kid, kind in kinds.items():
        for i in np.nonzero((d["kernel_id"] == kid) & (a0.launch_ts > 0))[0].tolist():
            ts, tid = int(a0.launch_ts[i]), int(a0.launch_tid[i])
            recs.append((ts, ts, tid, tid, kind, 0, 1, 0, 0, 0))  # the synthetic launches are ns apart
    np.array(sorted(set(recs)), dtype=RANGE_DT).tofile(os.path.join(run, "calls.bin"))
    return len(set(recs))


def rocm_ranged(tmp):
    """Calls recorded as ranges, with nothing pushed (RUPPELL_COLLECTIVE_MARK=range): a kernel
    launched inside one, eagerly or into a graph being captured, carries its kind and keeps its
    scope. And with both recorded, the two agree."""
    run = os.path.join(tmp, "rocm_rng", "host-1")
    test_offline.make(run, replays=4, rank=0, engine=True)
    rename_kernel(run, 3, "void vllm::cross_device_reduce_1stage<__hip_bfloat16, 2>(vllm::RankData*)")
    with open(os.path.join(run, "defs.tsv"), "a") as f:
        f.write(coll_def(50, "all_reduce", None))
        f.write(coll_def(51, "all_reduce", None, backend="nccl", captured=False))
    # one call far from any launch, so the engine finds the eager kernels' launch points, then the
    # calls around those points
    from ruppell.engine import RANGE_DT

    np.array([(1, 2, 0, 0, 0, 0, 1, 0, 0, 0)], dtype=RANGE_DT).tofile(os.path.join(run, "calls.bin"))
    a0 = Analysis(Proc(run))
    n = write_calls(run, a0, {3: 50, 5: 51})
    a = Analysis(Proc(run))
    d = a.proc.d
    k3 = np.nonzero(d["kernel_id"] == 3)[0]
    ks = np.nonzero(d["kernel_id"] == 5)[0]
    check(
        n > 0
        and len(k3)
        and (a.coll[k3] == 50).all()
        and (a.scope[k3] == a0.scope[k3]).all()
        and (a.how[k3] == HOW_GRAPH).all(),
        "rocm ranged: replayed kernels carry the call open when their graph was captured, scope kept",
    )
    check(
        len(ks) and (a.coll[ks] == 51).all() and (a.scope[ks] == a0.scope[ks]).all(),
        "rocm ranged: eager kernels carry the call open at their launch, scope kept",
    )
    chk = a.report["collectives"]["by_range"]
    check(
        chk["calls"] == n and chk["range_only"] == len(k3) + len(ks) and chk["pushed_only"] == 0,
        f"rocm ranged: every call from its range {chk}",
    )
    # both ways: the pushed collective_at ids too, as rocm_paired
    at0, at1 = COLL_AT_BASE, COLL_AT_BASE + 1
    with open(os.path.join(run, "defs.tsv"), "a") as f:
        f.write(coll_at_def(at0, 50, 3))
        f.write(coll_at_def(at1, 51, 5))
    rewrite(run, "capture.bin", C, lambda r: r[:5] + [at0] + r[6:] if r[0] == 5 and r[5] == 3 else r)
    rewrite(run, "dispatch.bin", D, lambda r: r[:1] + [at1] + r[2:] if r[4] == 5 else r)
    b = Analysis(Proc(run))
    chk = b.report["collectives"]["by_range"]
    check(
        chk["agree"] == len(k3) + len(ks) and chk["differ"] == 0 and chk["pushed_only"] == 0 and chk["range_only"] == 0,
        f"rocm both: the pushed and the ranged calls agree {chk}",
    )


def two_ranks(tmp):
    """birdeye on two ranks: each replayed all-reduce aligned across ranks, its transfer the
    shorter rank's 1,000 ns (rank 1's run 500 ns longer: waiting), bandwidth from 32,768 bytes."""
    base = os.path.join(tmp, "two")
    for rank in (0, 1):
        run = os.path.join(base, f"host-{rank + 10}")
        test_offline.make(run, replays=4, rank=rank, engine=True)
        rename_kernel(run, 3, "void vllm::cross_device_reduce_1stage<__hip_bfloat16, 2>(vllm::RankData*)")
        with open(os.path.join(run, "defs.tsv"), "a") as f:
            f.write(coll_def(50, "all_reduce", 3, rank=rank))
        rewrite(run, "capture.bin", C, lambda r: r[:5] + [50] + r[6:] if r[0] == 5 and r[5] == 3 else r)
        if rank == 1:
            rewrite(run, "dispatch.bin", D, lambda r: r[:3] + [r[3] + 500] + r[4:] if r[4] == 3 else r)
    from ruppell.birdeye import load
    from ruppell.birdeye.analyses import analyze

    t = load(base)
    res = analyze(t)
    cb = res["sheets"].get("coll_by_op")
    rows = cb.dicts() if cb else []
    check(len(rows) == 1, f"birdeye: one call kind across both ranks ({len(rows)})")
    if rows:
        r = rows[0]
        check(
            r["Operation"] == "all_reduce"
            and r["Backend"] == "custom"
            and r["Bytes"] == 32768
            and r["Group size"] == 2
            and r["Ranks"] == 2
            and r["Count"] == 8
            and r["Graph-replayed"] == 8,
            f"birdeye coll_by_op: the call {r}",
        )
        check(
            r["Aligned launches"] == 4 and abs(r["Transfer (µs)_mean"] - 1.0) < 1e-9,
            "birdeye coll_by_op: 4 aligned launches, transfer 1 µs (the shorter rank)",
        )
        check(
            abs(r["Algorithmic bandwidth (GB/s)"] - 32.768) < 1e-6 and abs(r["Bus bandwidth (GB/s)"] - 32.768) < 1e-6,
            "birdeye coll_by_op: algbw 32.768 GB/s, busbw the same at 2 ranks (factor 2(n-1)/n = 1)",
        )
        check(
            abs(r["Wait (%)"] - 20.0) < 1e-9,
            f"birdeye coll_by_op: waiting 250 of 1,250 ns per launch ({r['Wait (%)']})",
        )
    ca = {x["Collective"]: x for x in res["sheets"]["coll_analysis"].dicts()}
    k = next((v for n, v in ca.items() if "cross_device_reduce" in n), None)
    check(
        k is not None
        and k["Aligned launches"] == 4
        and abs(k["Transfer (µs)_sum"] - 4.0) < 1e-9
        and abs(k["Wait (µs)_sum_mean_rank"] - 1.0) < 1e-9,
        f"birdeye coll_analysis: unchanged by the rewrite {k}",
    )


def tick():
    """The GPU timer's unit, measured against the tasks' host times."""

    def tasks(ns_per_tick, n=20, gap=2_000_000_000, jitter=(0, 40_000, 7_000, 90_000)):
        return [
            {"t": 10**18 + j * gap + jitter[j % 4], "gpu_start": 5 * 10**14 + j * gap // ns_per_tick} for j in range(n)
        ]

    r = _nccl_tick(tasks(10), "cuda")
    check(
        r["ns_per_tick"] == 10 and r["source"] == "measured" and abs(r["measured_ns_per_tick"] - 10) < 1e-3,
        f"nccl timer: 10 ns ticks measured, whatever the platform ({r})",
    )
    r = _nccl_tick(tasks(1), "rocm")
    check(r["ns_per_tick"] == 1 and r["source"] == "measured", f"nccl timer: ns measured ({r})")
    r = _nccl_tick(tasks(10, gap=10_000_000), "rocm")
    check(
        r == {"ns_per_tick": 10, "measured_ns_per_tick": None, "source": "platform"},
        f"nccl timer: under 1 s of tasks, the platform's ({r})",
    )
    r = _nccl_tick([dict(k, gpu_start=k["gpu_start"] * 3 // 10) for k in tasks(10)], "cuda")
    check(
        r["ns_per_tick"] == 1 and r["source"] == "platform" and abs(r["measured_ns_per_tick"] - 100 / 3) < 0.01,
        f"nccl timer: a ratio that is no whole number is reported, not used ({r})",
    )


def rccl(tmp):
    """RCCL's lines on the ROCm run: interface v4 (no API lines), the eager side kernel named as
    RCCL's generic kernel, channel times in 10 ns ticks of a GPU clock 3 s ahead. The first two
    side kernels inside an all-reduce call whose bytes agree with RCCL's; the last two inside an
    all-gather recorded by its output (what the adapter did before it found the input by name),
    twice RCCL's bytes per rank. Each task's two channels as the plugin writes them now,
    one chs line."""
    run = os.path.join(tmp, "rccl", "host-4")
    test_offline.make(run, replays=4, rank=0)
    rename_kernel(run, 5, "ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)")
    with open(os.path.join(run, "defs.tsv"), "a") as f:
        f.write(coll_def(51, "all_reduce", 5, backend="nccl", captured=False))
        f.write(
            coll_def(
                52,
                "all_gather",
                5,
                backend="torch.distributed",
                method="all_gather_into_tensor",
                numel=32768,
                bytes=65536,
                captured=False,
            )
        )
    seen = []

    def call(r):
        if r[4] != 5:
            return r
        seen.append(r)
        return r[:1] + [51 if len(seen) <= 2 else 52] + r[2:]

    rewrite(run, "dispatch.bin", D, call)
    p0 = Proc(run)
    side = np.nonzero(p0.d["kernel_id"] == 5)[0]
    OFF = 3_000_000_000
    comm = 13529074560619800585
    lines = [f"comm\t{comm}\t\t1\t2\t0\t1\tv4\n"]
    for j, i in enumerate(side.tolist()):
        s0, e0 = int(p0.d["start"][i]), int(p0.d["end"][i])
        task = "AllReduce\t16384\tncclBfloat16" if j < 2 else "AllGather\t32768\tncclInt8"
        lines.append(f"coll\t{comm}\t{2 + j}\t0\t{j}\t{task}\t0\t2\t4\tRING\tSIMPLE\t{100 + j}\n")
        lines.append(f"chs\t{comm}\t{2 + j}\t2\t{(s0 + OFF) // 10}\t{(e0 + OFF - 20) // 10}\n")
    with open(os.path.join(run, "nccl.tsv"), "w") as f:
        f.write("".join(lines))
    a = Analysis(Proc(run))
    rep = a.report["nccl"]
    R = len(side)
    check(
        rep["gpu_timer"]["ns_per_tick"] == 10 and rep["comms"][str(comm)]["interface"] == "v4",
        f"rccl: interface v4, 10 ns ticks on ROCm ({rep['gpu_timer']})",
    )
    check(
        rep["paired"] == R and rep["names_unknown"] == R and rep["names_agree"] == 0 and rep["unpaired_kernels"] == 0,
        f"rccl: every generic kernel paired by order, names unknown {rep}",
    )
    off = next(iter(rep["gpu_timer_offset"].values()))
    check(
        off["median_ns"] == -OFF
        and off["spread_p1_p99_ns"] == 0
        and off["drift_ppm"] == 0
        and off["residual_max_ns"] == 0,
        f"rccl: the offset in ns once scaled, flat, no residual {off}",
    )
    ni = a.nccl_info(int(side[0]))
    check(ni and ni["gpu_span_ns"] == 480 and ni["proto"] == "SIMPLE", f"rccl: the span in ns {ni}")
    cb = rep["call_bytes"]
    check(
        cb["agree"] == 2
        and cb["differ"] == 2
        and cb["differing"]
        == [
            {
                "op": "all_gather",
                "backend": "torch.distributed",
                "method": "all_gather_into_tensor",
                "call_bytes": 65536,
                "nccl": "AllGather",
                "nccl_bytes": 32768,
                "kernels": 2,
            }
        ],
        f"rccl: calls' bytes against RCCL's, an all-gather recorded by its output caught {cb}",
    )


def rccl_stale(tmp):
    """A task whose GPU start is not its kernel's (RCCL at 8 ranks attaches other kernels'
    channel events to a task; one 10.8 s old in a 14 s DDP run): of the four
    side kernels' tasks, the second starts 10 s early. The timer's line is fitted on the others,
    flat, and only that one is far from it."""
    run = os.path.join(tmp, "rccl_stale", "host-7")
    test_offline.make(run, replays=4, rank=0)
    rename_kernel(run, 5, "ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)")
    p0 = Proc(run)
    side = np.nonzero(p0.d["kernel_id"] == 5)[0]
    OFF, comm = 3_000_000_000, 78
    lines = [f"comm\t{comm}\t\t1\t8\t0\t1\tv4\n"]
    for j, i in enumerate(side.tolist()):
        s0, e0 = int(p0.d["start"][i]) + OFF, int(p0.d["end"][i]) + OFF
        lines.append(
            f"coll\t{comm}\t{2 * j + 2}\t{2 * j + 1}\t{j}\tAllReduce\t16384\tncclBfloat16\t0\t2\t4\tRING\tSIMPLE\t{100 + j}\n"
        )
        lines.append(f"chs\t{comm}\t{2 * j + 2}\t2\t{(s0 - (10**10 if j == 1 else 0)) // 10}\t{e0 // 10}\n")
    with open(os.path.join(run, "nccl.tsv"), "w") as f:
        f.write("".join(lines))
    rep = Analysis(Proc(run)).report["nccl"]
    off = next(iter(rep["gpu_timer_offset"].values()))
    check(
        off["drift_ppm"] == 0 and off["residual_p50_abs_ns"] == 0 and off["within_100us"] == 0.75,
        f"rccl stale: the line fitted on the launches near it, flat; the stale one alone far {off}",
    )


def rccl_p2p(tmp):
    """RCCL at 8 ranks (MI350X): each task carries its group's id (as the plugin now writes it),
    and an all-gather runs as p2p tasks, a send and a receive per peer, in one kernel. The side
    kernels alternate: an all-reduce (one coll task), then a group of 4 sends and 4 receives.
    Each group pairs with one kernel; a p2p group is one SendRecv launch spanning its parts."""
    run = os.path.join(tmp, "rccl_p2p", "host-5")
    test_offline.make(run, replays=4, rank=0)
    rename_kernel(run, 5, "ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)")
    p0 = Proc(run)
    side = np.nonzero(p0.d["kernel_id"] == 5)[0]
    OFF, comm = 3_000_000_000, 77
    lines, tid = [f"comm\t{comm}\t\t1\t8\t0\t1\tv4\n"], 1
    for j, i in enumerate(side.tolist()):
        s0, e0 = int(p0.d["start"][i]), int(p0.d["end"][i])
        gid, tid = tid, tid + 1  # the group takes an id, as in the plugin
        if j % 2 == 0:
            lines.append(
                f"coll\t{comm}\t{tid}\t{gid}\t{j}\tAllReduce\t16384\tncclBfloat16\t0\t2\t4\tRING\tSIMPLE\t{100 + j}\n"
            )
            lines.append(f"chs\t{comm}\t{tid}\t2\t{(s0 + OFF) // 10}\t{(e0 + OFF - 20) // 10}\n")
            tid += 1
            continue
        for peer in range(4):
            for f, part in (("Send", 0), ("Recv", 1)):
                lines.append(f"p2p\t{comm}\t{tid}\t{gid}\t{f}\t2048\tncclBfloat16\t{peer}\t5\t{100 + j}\n")
                # the first part starts with the kernel's channels, the last stops with them
                lines.append(
                    f"chs\t{comm}\t{tid}\t5\t{(s0 + OFF) // 10 + peer + part}\t{(e0 + OFF - 20) // 10 - (3 - peer)}\n"
                )
                tid += 1
    with open(os.path.join(run, "nccl.tsv"), "w") as f:
        f.write("".join(lines))
    a = Analysis(Proc(run))
    rep = a.report["nccl"]
    check(
        rep["tasks"] == 4
        and rep["task_lines"] == 2 + 2 * 8
        and rep["paired"] == 4
        and rep["unpaired_tasks"] == 0
        and rep["unpaired_kernels"] == 0,
        f"rccl p2p: 18 task lines, 4 launches, each paired with its kernel {rep}",
    )
    ni, n0 = a.nccl_info(int(side[1])), a.nccl_info(int(side[0]))
    check(
        ni
        and ni["func"] == "SendRecv"
        and ni["parts"] == 8
        and ni["count"] == 2048
        and ni["gpu_span_ns"] == 480
        and n0["func"] == "AllReduce"
        and n0["parts"] == 1,
        f"rccl p2p: a group of sends and receives is one launch {ni}",
    )
    off = next(iter(rep["gpu_timer_offset"].values()))
    check(off["median_ns"] == -OFF and off["residual_max_ns"] == 0, f"rccl p2p: the offset flat across launches {off}")


def adapter_input():
    """The vLLM adapter records a call's input, found by parameter name, when the output comes
    first (torch.distributed.all_gather_into_tensor, pynccl's all_gather and reduce_scatter), by
    keyword too; a call with no tensor records none. A fake torch: the offline tests have none."""
    import types
    from ruppell import api
    from ruppell.adapters.vllm import collectives as cv

    class Tensor:
        def __init__(self, n):
            self.n, self.dtype = n, "torch.bfloat16"

        def numel(self):
            return self.n

        def element_size(self):
            return 2

    torch = types.ModuleType("torch")
    torch.Tensor = Tensor
    torch.cuda = types.SimpleNamespace(is_current_stream_capturing=lambda: False)
    dist = types.ModuleType("torch.distributed")
    dist.get_world_size, dist.get_rank = (lambda g=None: 2), (lambda g=None: 0)
    torch.distributed = dist
    saved = {k: sys.modules.get(k) for k in ("torch", "torch.distributed")}
    sysattrs = {
        k: getattr(api, k)
        for k in ("_mode", "_fine_scopes", "define_raw", "collective_push_kind", "collective_pop", "current_scope_id")
    }
    calls, blobs = [], []

    def define_raw(kind, op, blob):
        a = json.loads(blob)
        blobs.append(blob == json.dumps(a, sort_keys=True))
        calls.append((op, a["method"], a["numel"], a["bytes"]))
        return len(calls)

    try:
        sys.modules["torch"], sys.modules["torch.distributed"] = torch, dist
        api._mode, api._fine_scopes = "active", True
        api.define_raw = define_raw
        api.collective_push_kind, api.collective_pop, api.current_scope_id = (
            (lambda c: True),
            (lambda p: None),
            (lambda: 0),
        )
        cv._ids.clear()

        def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
            return None

        def all_gather(tensor_list, tensor, group=None, async_op=False):
            return None

        class PyNcclCommunicator:
            world_size, rank = 2, 0

            def all_reduce(self, in_tensor, out_tensor=None, op=None, stream=None):
                return None

            def reduce_scatter(self, output_tensor, input_tensor, op=None, stream=None):
                return None

        class CudaCommunicator:
            world_size, rank_in_group = 2, 0

            def recv(self, size, dtype, src=None):
                return None

        out, inp = Tensor(200), Tensor(100)
        cv._wrap("torch.distributed", "all_gather_into_tensor", all_gather_into_tensor, False)(out, inp)
        cv._wrap("torch.distributed", "all_gather_into_tensor", all_gather_into_tensor, False)(
            output_tensor=Tensor(400), input_tensor=Tensor(300)
        )
        cv._wrap("torch.distributed", "all_gather", all_gather, False)([Tensor(1), Tensor(1)], Tensor(50))
        pn = PyNcclCommunicator()
        cv._wrap("nccl", "all_reduce", PyNcclCommunicator.all_reduce, True)(pn, Tensor(70), Tensor(70))
        cv._wrap("nccl", "reduce_scatter", PyNcclCommunicator.reduce_scatter, True)(pn, Tensor(30), Tensor(60))
        cv._wrap("vllm", "recv", CudaCommunicator.recv, True)(CudaCommunicator(), (4, 4), "bf16", 1)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k, v in sysattrs.items():
            setattr(api, k, v)
        cv._ids.clear()
    check(
        calls
        == [
            ("all_gather", "all_gather_into_tensor", 100, 200),
            ("all_gather", "all_gather_into_tensor", 300, 600),
            ("all_gather", "all_gather", 50, 100),
            ("all_reduce", "all_reduce", 70, 140),
            ("reduce_scatter", "reduce_scatter", 60, 120),
            ("recv", "recv", -1, -1),
        ],
        f"adapter: each call records its input, not an output given first {calls}",
    )
    check(blobs and all(blobs), "adapter: a definition's attributes are what json.dumps(sort_keys=True) writes")


def adapter_timing(tmp):
    """RUPPELL_COLLECTIVES_TIMING=1 notes each recorded call's phases in order, and whether it was
    its kind's first use; RUPPELL_COLLECTIVES=time notes the call with no record (nothing defined,
    nothing pushed). Both go to collectives_timing.tsv in the process's run directory."""
    import socket
    import types
    from ruppell import api
    from ruppell.adapters.vllm import collectives as cv

    class Tensor:
        dtype = "torch.bfloat16"

        def numel(self):
            return 64

        def element_size(self):
            return 2

    torch = types.ModuleType("torch")
    torch.Tensor = Tensor
    torch.cuda = types.SimpleNamespace(is_current_stream_capturing=lambda: False)

    class Comm:
        world_size, rank_in_group = 2, 0

        def all_reduce(self, input_):
            return input_

    saved = sys.modules.get("torch")
    envs = {k: os.environ.get(k) for k in ("RUPPELL_OUT", "RUPPELL_COLLECTIVES", "RUPPELL_COLLECTIVES_TIMING")}
    sysattrs = {
        k: getattr(api, k)
        for k in ("_mode", "_fine_scopes", "define_raw", "collective_push_kind", "collective_pop", "current_scope_id")
    }
    defined, pushed = [], []
    pdir = os.path.join(tmp, "timing", f"{socket.gethostname().split('.')[0]}-{os.getpid()}")
    os.makedirs(pdir)
    try:
        sys.modules["torch"] = torch
        api._mode, api._fine_scopes = "active", True
        api.define_raw = lambda kind, op, blob: defined.append(op) or len(defined)
        api.collective_push_kind = lambda c: pushed.append(c) or True
        api.collective_pop, api.current_scope_id = (lambda p: None), (lambda: 0)
        cv._ids.clear()
        os.environ["RUPPELL_OUT"] = os.path.join(tmp, "timing")
        os.environ["RUPPELL_COLLECTIVES_TIMING"] = "1"
        os.environ.pop("RUPPELL_COLLECTIVES", None)
        w = cv._wrap("custom", "all_reduce", Comm.all_reduce, True)
        c, t = Comm(), Tensor()
        w(c, t)
        w(c, t)
        os.environ["RUPPELL_COLLECTIVES"] = "time"
        cv._wrap("custom", "all_reduce", Comm.all_reduce, True)(c, t)
        cv.flush_timing()
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved
        for k, v in envs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for k, v in sysattrs.items():
            setattr(api, k, v)
        cv._ids.clear()
    with open(os.path.join(pdir, "collectives_timing.tsv")) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    check(
        [(r["call"], r["first_use"], r["numel"]) for r in rows]
        == [("custom.all_reduce", "1", "64"), ("custom.all_reduce", "0", "64"), ("custom.all_reduce", "-1", "64")],
        f"timing: two recorded calls (the first a first use) and one timed alone {rows}",
    )
    phases = ("t_entry", "t_tensor", "t_capturing", "t_looked_up", "t_id", "t_pushed", "t_returned", "t_popped")
    check(
        all([int(r[k]) for k in phases] == sorted(int(r[k]) for k in phases) for r in rows),
        "timing: each call's phases in order",
    )
    check(
        defined == ["all_reduce"] and len(pushed) == 2,
        f"timing: the call defined once and pushed twice; timed alone, neither {defined} {pushed}",
    )


def adapter_capture_count():
    """With CUDAGraph's captures counted (patch_capture_count), an eager call asks the runtime
    nothing, and a call inside a capture asks it and is recorded captured."""
    import types
    from ruppell import api
    from ruppell.adapters.vllm import collectives as cv

    class Tensor:
        dtype = "torch.bfloat16"

        def numel(self):
            return 8

        def element_size(self):
            return 2

    asked = []
    state = {"capturing": False}

    class CUDAGraph:
        def capture_begin(self):
            state["capturing"] = True

        def capture_end(self):
            state["capturing"] = False

    torch = types.ModuleType("torch")
    torch.Tensor = Tensor
    torch.cuda = types.SimpleNamespace(
        CUDAGraph=CUDAGraph, is_current_stream_capturing=lambda: asked.append(1) or state["capturing"]
    )

    class Comm:
        world_size, rank_in_group = 2, 0

        def all_reduce(self, input_):
            return input_

    saved = sys.modules.get("torch")
    keep = {k: getattr(cv, k) for k in ("_capture_counted", "_open_captures")}
    sysattrs = {
        k: getattr(api, k)
        for k in ("_mode", "_fine_scopes", "define_raw", "collective_push_kind", "collective_pop", "current_scope_id")
    }
    defined = []
    try:
        sys.modules["torch"] = torch
        api._mode, api._fine_scopes = "active", True
        api.define_raw = lambda kind, op, blob: defined.append(json.loads(blob)["captured"]) or len(defined)
        api.collective_push_kind, api.collective_pop, api.current_scope_id = (
            (lambda c: True),
            (lambda p: None),
            (lambda: 0),
        )
        cv._ids.clear()
        cv.patch_capture_count()
        w = cv._wrap("custom", "all_reduce", Comm.all_reduce, True)
        c, t = Comm(), Tensor()
        w(c, t)
        eager_asked = len(asked)
        g = CUDAGraph()
        g.capture_begin()
        w(c, t)
        g.capture_end()
        open_after = cv._open_captures
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved
        for k, v in keep.items():
            setattr(cv, k, v)
        for k, v in sysattrs.items():
            setattr(api, k, v)
        cv._ids.clear()
    check(
        eager_asked == 0 and len(asked) == 1 and defined == [False, True] and open_after == 0,
        f"capture count: the runtime asked only inside the capture ({eager_asked}, {len(asked)}), "
        f"captured {defined}, open after {open_after}",
    )


def adapter_mark():
    """RUPPELL_COLLECTIVE_MARK: push (the default) pushes the kind and pops it; range enters and
    exits it as a range, pushing nothing; both does both."""
    import types
    from ruppell import api
    from ruppell.adapters.vllm import collectives as cv

    class Tensor:
        dtype = "torch.bfloat16"

        def numel(self):
            return 8

        def element_size(self):
            return 2

    torch = types.ModuleType("torch")
    torch.Tensor = Tensor
    torch.cuda = types.SimpleNamespace(is_current_stream_capturing=lambda: False)

    class Comm:
        world_size, rank_in_group = 2, 0

        def all_reduce(self, input_):
            return input_

    saved = sys.modules.get("torch")
    env = os.environ.get("RUPPELL_COLLECTIVE_MARK")
    names = (
        "_mode",
        "_fine_scopes",
        "define_raw",
        "collective_push_kind",
        "collective_pop",
        "collective_enter",
        "collective_exit",
    )
    sysattrs = {k: getattr(api, k) for k in names}
    seen = {}
    try:
        sys.modules["torch"] = torch
        api._mode, api._fine_scopes = "active", True
        api.define_raw = lambda kind, op, blob: 7
        for mode in ("push", "range", "both"):
            log = seen[mode] = []
            api.collective_push_kind = lambda k, log=log: log.append(("push", k)) or True
            api.collective_pop = lambda p, log=log: log.append(("pop", p))
            api.collective_enter = lambda k, log=log: log.append(("enter", k)) or True
            api.collective_exit = lambda e, log=log: log.append(("exit", e))
            os.environ["RUPPELL_COLLECTIVE_MARK"] = mode
            cv._ids.clear()
            cv._wrap("custom", "all_reduce", Comm.all_reduce, True)(Comm(), Tensor())
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved
        if env is None:
            os.environ.pop("RUPPELL_COLLECTIVE_MARK", None)
        else:
            os.environ["RUPPELL_COLLECTIVE_MARK"] = env
        for k, v in sysattrs.items():
            setattr(api, k, v)
        cv._ids.clear()
    check(
        seen
        == {
            "push": [("push", 7), ("pop", True)],
            "range": [("enter", 7), ("exit", True)],
            "both": [("push", 7), ("enter", 7), ("exit", True), ("pop", True)],
        },
        f"mark: push, range and both mark the call as they say {seen}",
    )


def main():
    tick()
    adapter_input()
    adapter_mark()
    adapter_capture_count()
    with tempfile.TemporaryDirectory() as tmp:
        rocm(tmp)
        rocm_paired(tmp)
        rocm_ranged(tmp)
        two_ranks(tmp)
        rccl(tmp)
        rccl_stale(tmp)
        rccl_p2p(tmp)
        adapter_timing(tmp)
    print(f"\ncollectives offline: {len(PASSED)} checks passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
