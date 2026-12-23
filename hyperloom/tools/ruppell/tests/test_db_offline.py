# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of ruppell's run database (python/ruppell/db; no GPU). Needs duckdb, pyarrow.

    PYTHONPATH=python python3 tests/test_db_offline.py

(a) Every source birdeye reads, through its database, gives exactly the table its reader gives:
    every column, list, rank, step and the provenance (a ruppell run of two ranks, its Chrome
    trace and PyTorch-profiler export, a rocprofv3 kernel trace, a PyTorch profiler trace).
(b) A ruppell run built by one worker and by one worker per process: the same database.
(c) Reuse and rebuilds: a current database is reused; changed records, a changed schema or
    analysis code, an unreadable file and --force rebuild it; a dead builder's lock is broken, a
    live one waited for; RUPPELL_DB_DIR moves it.
(d) The SQL views (kernels, copies, steps, the steps window, several sources) against numpy, and
    the CLI (db, sql).
(e) Every recorded step (all_steps), on a run recorded with detail sampling: against a hand count of
    steps.tsv, built whole and in slices, through the reader, in a steps window.

Exits nonzero on any failure.
"""

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import numpy as np

from ruppell import db
from ruppell.birdeye.readers import COLS, read
from ruppell.db import builder as dbb

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    if not cond:
        print("FAIL:", what)


def norm(o):
    return json.loads(json.dumps(o, default=dbb.jdefault, sort_keys=True))


def same_table(a, b, what):
    """Two Kernels tables, equal in everything birdeye reads."""
    diffs = []
    for k, dt in COLS.items():
        if a.c[k].dtype != b.c[k].dtype or not np.array_equal(a.c[k], b.c[k]):
            diffs.append(f"column {k}")
    for k in ("names", "ops", "scopes", "sigs", "colls", "step_kinds"):
        if norm(getattr(a, k)) != norm(getattr(b, k)):
            diffs.append(k)
    if [tuple(s) for s in a.sigs] != [tuple(s) for s in b.sigs] or not all(isinstance(s, tuple) for s in b.sigs):
        diffs.append("sigs as tuples")
    if norm(a.ranks) != norm(b.ranks):
        diffs.append("ranks")
    for k in a.steps:
        if not np.array_equal(a.steps[k], b.steps[k]) or a.steps[k].dtype != b.steps[k].dtype:
            diffs.append(f"steps.{k}")
    if norm(a.step_fields) != norm(b.step_fields):
        diffs.append("step_fields")
    for k in a.all_steps:
        if not np.array_equal(a.all_steps[k], b.all_steps[k]) or a.all_steps[k].dtype != b.all_steps[k].dtype:
            diffs.append(f"all_steps.{k}")
    ia = {k: v for k, v in a.info.items() if k not in ("database", "t0_ns")}
    ib = {k: v for k, v in b.info.items() if k not in ("database", "t0_ns")}
    if norm(ia) != norm(ib):
        diffs.append(f"info {sorted(k for k in set(ia) | set(ib) if norm(ia.get(k)) != norm(ib.get(k)))}")
    if b.info.get("t0_ns") != (int(a.start.min()) if len(a) else 0):
        diffs.append("t0_ns")
    check(not diffs, f"{what}: the database's table equals the reader's ({len(a)} rows) {diffs}")


def sources(tmp):
    """The inputs of birdeye's own tests, made by them (their checks run too, into their counts)."""
    import test_birdeye_offline as tb
    from test_offline import make
    from ruppell.export.chrome import build as chrome
    from ruppell.export.torch_profiler import write_ranks

    out = {}
    run_dir = os.path.join(tmp, "serve")
    make(os.path.join(run_dir, "host-100"), rank=0, engine=True, side_late=True)
    make(os.path.join(run_dir, "host-101"), rank=1, engine=True, side_late=True)
    out["ruppell run, two ranks"] = run_dir
    ch = os.path.join(tmp, "trace.json")
    with open(ch, "w") as f:
        json.dump(chrome(run_dir), f)
    out["ruppell Chrome trace"] = ch
    td = os.path.join(tmp, "tl")
    write_ranks(run_dir, td)
    out["PyTorch-profiler export, a directory"] = td
    rt = os.path.join(tmp, "rp")
    os.makedirs(rt)
    tb.test_rocprof(rt)
    out["rocprofv3 kernel trace"] = os.path.join(rt, "rocprof")
    kt = os.path.join(tmp, "kineto.json")
    with open(kt, "w") as f:
        json.dump(tb.kineto_trace(), f)
    out["PyTorch profiler trace"] = kt
    out["rocprofv3 database (rocpd)"] = make_rocpd(os.path.join(tmp, "rocpd", "1234_results.db"))
    return out


def make_rocpd(path):
    """A rocpd database as birdeye reads it, through rocpd's views (here tables of the same names and
    columns): two processes, each with two steps (ruppell's markers), a GEMM, a graph-replayed kernel,
    an all-reduce, a memory copy, and API regions for every launch but one."""
    import sqlite3

    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE rocpd_metadata (tag TEXT, value TEXT)")
    con.execute("INSERT INTO rocpd_metadata VALUES ('schema_version', '3.0.5')")
    con.execute(
        "CREATE TABLE kernels (guid TEXT, pid INT, name TEXT, agent_abs_index INT, queue_id INT, stream_id INT, "
        'start INT, "end" INT, graph_exec_id INT, graph_node_id INT, dispatch_id INT, corr_id INT)'
    )
    con.execute(
        'CREATE TABLE memory_copies (guid TEXT, pid INT, name TEXT, start INT, "end" INT, '
        "dst_agent_abs_index INT, stream_id INT, queue_id INT, graph_exec_id INT, corr_id INT)"
    )
    con.execute("CREATE TABLE regions (guid TEXT, pid INT, corr_id INT, category TEXT)")
    corr = 0
    for g, pid, ar in (("g1", 11, (150, 170)), ("g2", 12, (155, 180))):
        ks = [
            ("ruppell_step_marker(unsigned long)", 100, 101, 0),
            ("Cijk_Alik_Bljk_BBS_BH_MT64x16x128", 110, 150, 0),
            ("void vllm::cross_device_reduce_1stage<__hip_bfloat16, 4>(vllm::RankData*)", ar[0], ar[1], 0),
            ("ruppell_step_marker(unsigned long)", 200, 201, 0),
            ("ruppell_step_marker(unsigned long)", 300, 301, 0),
            ("_rms_norm_kernel", 310, 330, 9),
            ("ruppell_step_marker(unsigned long)", 400, 401, 0),
        ]
        for i, (name, s, e, gexec) in enumerate(ks):
            corr += 1
            con.execute(
                "INSERT INTO kernels VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (g, pid, name, 2 + pid % 2, 1, 0, s, e, gexec, i if gexec else 0, corr, corr),
            )
            if not (pid == 12 and "Cijk" in name):  # a graph's kernels: its hipGraphLaunch's region
                con.execute("INSERT INTO regions VALUES (?,?,?,?)", (g, pid, corr, "HIP_RUNTIME_API_EXT"))
        corr += 1
        con.execute(
            "INSERT INTO memory_copies VALUES (?,?,?,?,?,?,?,?,?,?)",
            (g, pid, "MEMORY_COPY_HOST_TO_DEVICE", 160, 190, 2 + pid % 2, 0, 1, 0, corr),
        )
        con.execute("INSERT INTO regions VALUES (?,?,?,?)", (g, pid, corr, "HIP_RUNTIME_API_EXT"))
    con.commit()
    con.close()
    return os.path.dirname(path)


def test_rocpd(src):
    from ruppell.birdeye import load
    from ruppell.birdeye.analyses import analyze
    from ruppell.birdeye.readers import KIND_MEMCPY, LAUNCH_GRAPH, detect

    check(detect(src) == "rocpd" and detect(os.path.join(src, "1234_results.db")) == "rocpd", "rocpd: detected")
    t = load(src)
    r0 = t.rank == 0
    check(
        [r["label"] for r in t.ranks] == ["rank 0", "rank 1"] and len(t.steps["step"]) == 4,
        "rocpd: a rank per process, two steps each from the markers",
    )
    check(
        int(((t.launch == LAUNCH_GRAPH) & r0).sum()) == 1 and int((t.kind == KIND_MEMCPY).sum()) == 2,
        "rocpd: the graph-launched kernel, the copies",
    )
    check(
        int((~t.linked & (t.rank == 1)).sum()) == 1 and bool(t.linked[r0].all()),
        "rocpd: linked by API region, one launch without its call",
    )
    res = analyze(t)
    tl = {r[1]: r[2] for r in res["sheets"]["gpu_timeline"].rows if r[0] == "rank 0"}
    # comp [110,150) [310,330); comm [150,170); copy [160,190): exposed copy [170,190)
    check(
        close_(tl["exposed_memcpy_time"], 20e-6)
        and close_(tl["exposed_comm_time"], 20e-6)
        and close_(tl["total_time"], 220e-6),
        f"rocpd: the timeline {tl}",
    )


def test_witness_rocpd(tmp):
    """The witness reads rocprofv3's database: a rocpd file made from a ruppell run's own dispatches
    (as rocprofv3 in the same process would see them) is in-process and matches dispatch by dispatch."""
    import sqlite3

    from test_offline import make
    from ruppell.engine import Proc
    from ruppell.validate.witness import compare

    run = os.path.join(tmp, "wit", "run")
    make(os.path.join(run, "host-321"), rank=0, engine=True)
    p = Proc(os.path.join(run, "host-321"))
    wd = os.path.join(tmp, "wit", "rocpd")
    os.makedirs(wd)
    con = sqlite3.connect(os.path.join(wd, "321_results.db"))
    con.execute("CREATE TABLE rocpd_metadata (tag TEXT, value TEXT)")
    con.execute("INSERT INTO rocpd_metadata VALUES ('schema_version', '3.0.1')")
    con.execute(
        'CREATE TABLE kernels (pid INT, name TEXT, start INT, "end" INT, dispatch_id INT, kernel_id INT, '
        "queue_id INT, agent_abs_index INT, stream_id INT, corr_id INT)"
    )
    pid = int(p.meta.get("pid", 321))
    con.executemany(
        "INSERT INTO kernels VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            (
                pid,
                p.kernels.get(int(r["kernel_id"]), ""),
                int(r["start"]),
                int(r["end"]),
                int(r["dispatch_id"]),
                int(r["kernel_id"]),
                int(r["queue_id"]),
                int(r["agent_id"]),
                0,
                int(r["corr"]),
            )
            for r in p.d
        ],
    )
    con.commit()
    con.close()
    res = compare(run, wd)
    pr = res["processes"][0]
    check(
        res["witness"] == "rocprofv3 (rocpd)"
        and res["in_process"]
        and res["all_counts_equal"]
        and pr["per_dispatch"]["matched_by_dispatch_id"] == len(p.d)
        and pr["per_dispatch"]["identical_start_and_end"] == len(p.d),
        f"witness from rocpd: in process, every dispatch matched ({pr['per_dispatch']})",
    )


def test_rules(srcs, tmp):
    """The rules on a two-rank ROCm run with four calls added on rank 0: a synchronize on the launching
    thread while serving that outlasts the run, a stream synchronize that lies inside one kernel, an event
    wait on another thread, an allocation before serving. Each rule's figure against the records; a call
    counts for the time nothing ran on the GPU, so the wait inside a kernel is no block; on a source
    without API calls, those rules skipped with the reason."""
    import struct

    from ruppell.birdeye import source
    from ruppell.birdeye.analyses import union_ns
    from ruppell.birdeye.readers import read
    from ruppell.db.rules import engine_steps, run as rules_run
    from ruppell.engine import Proc

    run = os.path.join(tmp, "rules")
    shutil.copytree(srcs["ruppell run, two ranks"], run, ignore=shutil.ignore_patterns("*.duckdb*", "birdeye"))
    d0 = os.path.join(run, "host-100")
    p = Proc(d0)
    th, n = np.unique(p.api["thread_id"], return_counts=True)
    main = int(th[np.argmax(n)])
    s0 = source(srcs["ruppell run, two ranks"])
    st, eng = s0.steps, engine_steps(s0)
    lo = int(st["start"][eng & (st["rank"] == 0)].min())
    hi = int(st["end"][eng & (st["rank"] == 0)].max())
    t = read(run)
    k0 = np.nonzero((t.rank == 0) & (t.start > lo + 8000))[0][0]  # a kernel of the second step
    w0, w1 = int(t.start[k0]) + 50, int(t.end[k0]) - 50  # a wait that lies inside it
    A = struct.Struct("<5Q2I")  # ruppell_api_rec
    with open(os.path.join(d0, "api_ops.tsv"), "a") as f:
        f.write("96\thipStreamSynchronize\n97\thipMalloc\n98\thipEventSynchronize\n99\thipDeviceSynchronize\n")
    with open(os.path.join(d0, "api.bin"), "ab") as f:
        f.write(A.pack(999996, 0, w0, w1, main, 1, 96))  # 900 ns, the GPU at work
        f.write(A.pack(999997, 0, lo - 100, lo - 100 + 2_500_000, main, 1, 97))  # 2.5 ms, before serving
        f.write(A.pack(999998, 0, lo + 2, lo + 2 + 4_000_000, main + 1, 1, 98))  # 4 ms, another thread
        f.write(A.pack(999999, 0, lo + 1, lo + 1 + 3_000_000, main, 1, 99))  # 3 ms, launching, serving
    # the GPU's idle time inside the 3 ms synchronize: the call, less the rank's kernels' union inside it
    m0 = (t.rank == 0) & (t.end > lo + 1) & (t.start < lo + 1 + 3_000_000)
    idle = 3_000_000 - union_ns(np.maximum(t.start[m0], lo + 1), np.minimum(t.end[m0], lo + 1 + 3_000_000))[0]
    res = rules_run(run, gap_ms=0.00001, block_ms=2.0, short_us=1e9)
    by = {r["id"]: r for r in res["rules"]}
    sc = by["sync_calls"]
    f0 = sc["findings"][0]
    check(
        sc["fired"]
        and f0["detail"].startswith(
            f"hipDeviceSynchronize: 1 calls, 3.0 ms, the GPU idle {round(idle / 1e6, 3)} ms of it"
        )
        and "hipStreamSynchronize: 1 calls, 0.001 ms, the GPU idle 0.0 ms of it" in f0["detail"]
        and "other threads while serving 4.0 ms" in f0["detail"]
        and f"launching thread {main}" in f0["detail"],
        f"rules: the synchronize on the launching thread by its time with the GPU idle, the event wait apart ({f0})",
    )
    check(
        f0["ns"] == {"in_sync_calls": 3_000_000 + (w1 - w0), "gpu_idle_in_sync_calls": idle, "serving": hi - lo}
        and f0["value"] == round(idle / (hi - lo), 4)
        and 0 < idle < 3_000_000,
        f"rules: sync_calls' share is the GPU's idle time inside the calls over serving ({f0['ns']})",
    )
    hb = by["host_blocks"]
    h0 = hb["findings"][0]
    check(
        hb["fired"]
        and h0["value"] == 1
        and h0["detail"].startswith(f"hipDeviceSynchronize 3.0 ms, the GPU idle {round(idle / 1e6, 3)} ms of it")
        and "other threads while serving: 1 calls, longest hipEventSynchronize 4.0 ms" in h0["detail"]
        and "outside serving (startup, shutdown): 1 calls, longest hipMalloc 2.5 ms" in h0["detail"],
        f"rules: blocks by thread and serving ({h0})",
    )
    check(
        not by["host_blocks"]["findings"][1:] or by["host_blocks"]["findings"][1]["value"] == 0,
        "rules: rank 1 has no block",
    )
    # a threshold under the wait inside a kernel: the calls that long with the GPU at work are waits, not
    # blocks (the stream synchronize, and each step's graph launch, which returns after its first kernel
    # has started), and the one block is still the synchronize that outlasts the run
    low = {r["id"]: r for r in rules_run(run, block_ms=0.0005)["rules"]}["host_blocks"]["findings"][0]
    # the launching thread's calls of 500 ns or more while serving: the run's own (its graph launches), and the
    # stream synchronize added above
    waits = 1 + int(
        (
            (p.api["end"] - p.api["start"] >= 500)
            & (p.api["thread_id"] == main)
            & (p.api["start"] >= lo)
            & (p.api["start"] <= hi)
        ).sum()
    )
    check(
        low["value"] == 1
        and f"{waits} more calls of 0.0005 ms or more with the GPU at work (a wait, not a block)" in low["detail"]
        and waits >= 2,
        f"rules: a wait as long as the threshold with the GPU at work is not a block ({low['detail'][:200]})",
    )
    for ri in range(len(t.ranks)):
        m = t.rank == ri
        o = np.lexsort((t.end[m], t.start[m]))
        s, e = t.start[m][o], t.end[m][o]
        pe = np.maximum.accumulate(e)[:-1]
        g = (s[1:] - pe) >= 10
        gs, ge = pe[g], s[1:][g]
        em = eng & (st["rank"] == ri)
        a0, a1 = st["start"][em], st["end"][em]
        ins = np.minimum(np.maximum(np.minimum(ge[:, None], a1) - np.maximum(gs[:, None], a0), 0).sum(1), ge - gs)
        before = np.maximum(np.minimum(ge, a0.min()) - gs, 0)
        after = np.maximum(ge - np.maximum(gs, a1.max()), 0)
        want = {
            "inside": int(ins.sum()),
            "before": int(before.sum()),
            "after": int(after.sum()),
            "between": int((ge - gs).sum() - ins.sum() - before.sum() - after.sum()),
            "records_off": 0,
        }  # a run traced in full: its kernel records were never off
        f = [x for x in by["gpu_gaps"]["findings"] if x["rank"] == t.ranks[ri]["label"]]
        check(
            f
            and f[0]["ns"] == want
            and f"{int((ins >= 10).sum())} gaps of" in f[0]["detail"]
            and f"({len(gs)} gaps in all)" in f[0]["detail"],
            f"rules: rank {ri}'s gaps inside, between, before and after steps against numpy ({want})",
        )
        if ri == 0 and (ins >= 10).any():
            check(
                "the launching thread in API calls 100.0% of it, longest hipDeviceSynchronize (3.0 ms)"
                in f[0]["detail"],
                f"rules: a gap's launching-thread calls ({f[0]['detail']})",
            )
        k = m & (t.kind == 0)
        noop = (t.end - t.start)[m & (t.op < 0)].sum() / (t.end - t.start)[m].sum()
        u = [x for x in by["unattributed"]["findings"] if x["rank"] == t.ranks[ri]["label"]][0]
        check(abs(u["value"] - round(noop, 4)) < 1e-12, f"rules: rank {ri}'s time with no op ({u['value']})")
        sk = [x for x in by["short_kernels"]["findings"] if x["rank"] == t.ranks[ri]["label"]][0]
        check(
            sk["value"] == 1.0 and f"{int(k.sum()):,} of {int(k.sum()):,}" in sk["detail"],
            "rules: every kernel short under a huge threshold",
        )
    check(
        set(res["fired"]) >= {"sync_calls", "host_blocks", "gpu_gaps", "short_kernels"}, f"rules fired {res['fired']}"
    )
    # short kernels are judged a kind of engine step at a time: each rank's and kind's two shares against the
    # records, at a threshold that splits the kernels (their median duration)
    from ruppell.db.rules import short_kind

    kern = np.nonzero(t.kind == 0)[0]
    cut_us = float(np.median((t.end - t.start)[kern])) / 1000 + 1e-6
    sk = {r["id"]: r for r in rules_run(run, only=["short_kernels"], short_us=cut_us)["rules"]}["short_kernels"]
    kind_of = {
        (int(r), int(s)): s0.step_kinds[int(k)]
        for r, s, k in zip(st["rank"][eng].tolist(), st["step"][eng].tolist(), st["kind"][eng].tolist())
    }
    want = {}
    for i in kern.tolist():
        kind = kind_of.get((int(t.rank[i]), int(t.step[i])))
        if kind is None:
            continue  # a kernel outside the engine's steps is not judged
        w = want.setdefault((t.ranks[int(t.rank[i])]["label"], kind), [0, 0, 0, 0])
        d = int(t.end[i] - t.start[i])
        w[0], w[2] = w[0] + 1, w[2] + d
        if d < cut_us * 1000:
            w[1], w[3] = w[1] + 1, w[3] + d
    got = {(f["rank"], f.get("kind")): f for f in sk["findings"]}
    rank_total = {}
    for (label, _), w in want.items():
        rank_total[label] = rank_total.get(label, 0) + w[2]
    check(
        set(got) == set(want)
        and len(want) > 0
        and all(
            got[k]["count_share"] == round(w[1] / w[0], 4)
            and got[k]["value"] == round(w[3] / w[2], 4)
            and got[k]["of_rank"] == round(w[2] / rank_total[k[0]], 4)
            and got[k]["fired"] == short_kind(w[1] / w[0], w[3] / w[2], w[2] / rank_total[k[0]])
            for k, w in want.items()
        )
        and sk["fired"] == any(f["fired"] for f in sk["findings"]),
        f"rules: short kernels by rank and kind of engine step against the records ({sorted(want)})",
    )
    # a kind that is next to nothing does not fire: the rule's test, the two shares over and the kind small
    check(
        short_kind(0.9, 0.9, 0.05)
        and not short_kind(0.9, 0.9, 0.049)
        and not short_kind(0.9, 0.1, 1.0)
        and not short_kind(0.4, 0.9, 1.0)
        and short_kind(0.9, 0.9),
        "rules: a kind fires for short kernels only when it holds 5% of the rank's kernel time in engine steps",
    )
    whole = {r["id"]: r for r in rules_run(srcs["PyTorch profiler trace"], only=["short_kernels"])["rules"]}
    whole = whole["short_kernels"]["findings"]
    check(
        bool(whole) and all("kind" not in f and f["unit"].startswith("of kernel time in kernels under") for f in whole),
        "rules: a source with no step has its short kernels judged whole, a rank at a time",
    )
    from ruppell.birdeye import run as birdeye_run

    with tempfile.TemporaryDirectory() as out:
        r = birdeye_run(run, out=out)
        rep = Path(out, "REPORT.md").read_text(encoding="utf-8")
        check(
            os.path.exists(os.path.join(out, "rules.json")) and "## Rules" in rep and r["rules_fired"] is not None,
            "birdeye writes the rules (rules.json, REPORT.md's Rules)",
        )


def _diff(a, b, path="$"):
    """The first place two JSON-like values differ, or None."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f"{path}.{k}: only in {'sql' if k in b else 'python'}"
            d = _diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} against {len(b)} items"
        for i, (x, y) in enumerate(zip(a, b)):
            d = _diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return (
        None
        if a == b and type(a) is type(b) or (a == b and {type(a), type(b)} <= {int, float})
        else f"{path}: {str(a)[:120]} against {str(b)[:120]}"
    )


def write_rocprof(run, wd, perturb=None, pid_column=True, copies=True):
    """rocprofv3's kernel and copy traces of a ruppell run as one file per process (-o %pid%), made from the
    run's own dispatches and copies, as rocprofv3 in the same process would see them; ``perturb(pid, rows,
    crows)`` edits them first."""
    import csv

    from ruppell.engine import Proc, process_dirs

    os.makedirs(wd, exist_ok=True)
    for d in process_dirs(run):
        p = Proc(d)
        pid = int(p.meta["pid"])
        rows = [
            {
                "Kind": "KERNEL_DISPATCH",
                "Agent_Id": int(r["agent_id"]),
                "Queue_Id": int(r["queue_id"]),
                "Stream_Id": 0,
                "Thread_Id": int(r["thread_id"]),
                "Dispatch_Id": int(r["dispatch_id"]),
                "Kernel_Id": int(r["kernel_id"]),
                "Kernel_Name": p.kernels.get(int(r["kernel_id"]), ""),
                "Correlation_Id": int(r["corr"]),
                "Start_Timestamp": int(r["start"]),
                "End_Timestamp": int(r["end"]),
                **({"Pid": pid} if pid_column else {}),
            }
            for r in p.d
        ]
        crows = [
            {
                "Kind": "MEMORY_COPY",
                "Direction": "MEMORY_COPY_HOST_TO_DEVICE",
                "Stream_Id": int(c["stream_id"]),
                "Correlation_Id": int(c["corr"]),
                "Start_Timestamp": int(c["start"]),
                "End_Timestamp": int(c["end"]),
                "Bytes": int(c["bytes"]),
            }
            for c in p.copies
        ]
        if perturb:
            perturb(pid, rows, crows)
        for name, rs in (
            (f"{pid}_kernel_trace.csv", rows),
            (f"{pid}_memory_copy_trace.csv", crows if copies else None),
        ):
            if rs is None or (not rs and name.endswith("copy_trace.csv")):
                continue
            with open(os.path.join(wd, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rs[0]) if rs else ["Kernel_Name"])
                w.writeheader()
                w.writerows(rs)


def test_witness_sql(srcs, tmp):
    """The witness in SQL (witness_sql, over the run's and the witness's databases) gives the Python
    witness's result, field for field, in every form: in process (rocprofv3's CSV, with copies; perturbed:
    a time, a dispatch dropped, one added, a copy's end; rocpd), sampled detail (complete, and one dispatch
    missing)."""
    from test_offline import make
    from ruppell.engine import DISPATCH_DT
    from ruppell.validate.witness import compare

    def same(run, wd, what, spread=None):
        py = compare(run, wd, 0.03, spread, engine="python")
        sq = compare(run, wd, 0.03, spread, engine="sql")
        py = json.loads(json.dumps(py, default=str))
        sq = json.loads(json.dumps(sq, default=str))
        for r in (py, sq):
            r.pop("engine", None)
            r.pop("databases", None)
        d = _diff(py, sq)
        check(d is None, f"witness in SQL = Python's: {what}" + (f" ({d})" if d else ""))
        return sq

    def with_pids(run):
        """A real run's meta.json has its pid; the fixtures' take it from their directory's name."""
        for d in os.listdir(run):
            mp = os.path.join(run, d, "meta.json")
            if os.path.exists(mp):
                m = json.loads(Path(mp).read_text())
                m.setdefault("pid", int(d.rsplit("-", 1)[-1]))
                Path(mp).write_text(json.dumps(m))

    run = os.path.join(tmp, "ws", "run")
    shutil.copytree(srcs["ruppell run, two ranks"], run, ignore=shutil.ignore_patterns("*.duckdb*", "birdeye", "view"))
    with_pids(run)
    wd = os.path.join(tmp, "ws", "csv")
    write_rocprof(run, wd)
    r = same(run, wd, "in process, two ranks, CSV with copies")
    check(
        r["in_process"] and r["all_counts_equal"] and r["processes"][0]["per_dispatch"]["matched_by_dispatch_id"] > 0,
        f"SQL witness: in process, every dispatch matched ({r['processes'][0]['per_dispatch']})",
    )

    def one_name(pid, rows, crows):
        """Two kernel ids under one name (a kernel compiled twice): the rows' order is the same either way."""
        kids = sorted({r["Kernel_Id"] for r in rows})
        name = next(r["Kernel_Name"] for r in rows if r["Kernel_Id"] == kids[1])
        for r in rows:
            if r["Kernel_Id"] in kids[:2]:
                r["Kernel_Name"] = name

    write_rocprof(run, os.path.join(tmp, "ws", "csv_one_name"), one_name)
    r = same(run, os.path.join(tmp, "ws", "csv_one_name"), "in process, two kernel ids under one name")
    names = [x["kernel"] for x in r["processes"][0]["rows"]]
    check(r["in_process"] and len(names) != len(set(names)), "SQL witness: a name on two rows, in process")

    def perturb(pid, rows, crows):
        if pid == min(
            int(json.loads(Path(run, d, "meta.json").read_text())["pid"])
            for d in os.listdir(run)
            if os.path.exists(os.path.join(run, d, "meta.json"))
        ):
            rows[3]["End_Timestamp"] += 7
            del rows[5]
            rows.append({**rows[1], "Dispatch_Id": 99999, "Start_Timestamp": rows[1]["Start_Timestamp"] + 1})
            if crows:
                crows[0]["End_Timestamp"] += 1

    wd2 = os.path.join(tmp, "ws", "csv_perturbed")
    write_rocprof(run, wd2, perturb, pid_column=False)
    r = same(run, wd2, "perturbed: a time, a dispatch dropped and one added, a copy's end; no Pid column")
    check(
        not r["in_process"] and r["processes"][0]["compared_by"] == "demangled name",
        "SQL witness: the perturbed process compared by name",
    )
    # rocpd, as test_witness_rocpd makes it
    same(os.path.join(tmp, "wit", "run"), os.path.join(tmp, "wit", "rocpd"), "rocpd")
    # detail sampling: ruppell keeps steps 0 and 2; the witness saw everything (as test_offline.py)
    sp = os.path.join(tmp, "ws", "sampled")
    make(sp, rank=0, engine=True)
    m = json.loads(Path(sp, "meta.json").read_text())
    m.setdefault("pid", 4321)
    Path(sp, "meta.json").write_text(json.dumps(m))
    full = np.fromfile(os.path.join(sp, "dispatch.bin"), dtype=DISPATCH_DT)
    sw = os.path.join(tmp, "ws", "sampled_csv")
    os.makedirs(os.path.join(tmp, "ws", "sampled_full"))
    shutil.copytree(sp, os.path.join(tmp, "ws", "sampled_full", "p"))
    write_rocprof(os.path.join(tmp, "ws", "sampled_full", "p"), sw, copies=False)
    ts = sorted(int(x["start"]) for x in full if int(x["ext"]) >> 63 and (int(x["ext"]) & 3) == 1)
    keep = np.zeros(len(full), bool)
    for st in (0, 2):
        lo, hi = ts[st], (ts[st + 1] if st + 1 < len(ts) else 1 << 62)
        keep |= (full["start"] >= lo) & (full["start"] < hi)
    full[keep].tofile(os.path.join(sp, "dispatch.bin"))
    meta = json.loads(Path(sp, "meta.json").read_text())
    meta["detail_toggles"] = 4
    Path(sp, "meta.json").write_text(json.dumps(meta))
    r = same(sp, sw, "sampled detail, complete")
    check(
        r["sampled_steps_complete"] and r["processes"][0]["sampled_detail"]["sampled_steps"] == 2,
        f"SQL witness: sampled steps complete ({r['processes'][0]['sampled_detail']})",
    )
    kept = full[keep]
    drop = [i for i, x in enumerate(kept) if not int(x["ext"]) >> 63][0]
    np.delete(kept, drop).tofile(os.path.join(sp, "dispatch.bin"))
    r = same(sp, sw, "sampled detail, one dispatch missing")
    check(r["processes"][0]["sampled_detail"]["missing_from_ruppell"] == 1, "SQL witness: the missing dispatch found")
    # copies (test_copies_offline's runs): rocprofv3's copy trace, matched and with one copy's end moved;
    # rocpd's memory_copies (corr 0, as rocpd 3.0.1 records them: matched on start and end)
    import sqlite3

    import test_copies_offline as tc
    from ruppell.engine import Proc

    ct = os.path.join(tmp, "ws", "copies")
    tc.rocm(ct)
    rr = os.path.join(ct, "rocm")
    with_pids(rr)
    write_rocprof(rr, os.path.join(ct, "csv"))
    r = same(rr, os.path.join(ct, "csv"), "copies: rocprofv3's copy trace")
    check(
        r["copies_all_matched"] is True and r["processes"][0]["copies"]["matched_identical"] > 0,
        f"SQL witness: every copy matched ({r['processes'][0].get('copies')})",
    )

    def move_copy(pid, rows, crows):
        crows[0]["End_Timestamp"] += 1

    write_rocprof(rr, os.path.join(ct, "csv_moved"), move_copy)
    r = same(rr, os.path.join(ct, "csv_moved"), "copies: one copy's end moved")
    check(r["copies_all_matched"] is False, "SQL witness: the moved copy found")
    pr = Proc(os.path.join(rr, "host-1"))
    os.makedirs(os.path.join(ct, "rocpd"))
    con = sqlite3.connect(os.path.join(ct, "rocpd", "1_results.db"))
    con.execute("CREATE TABLE rocpd_metadata (tag TEXT, value TEXT)")
    con.execute("INSERT INTO rocpd_metadata VALUES ('schema_version', '3.0.1')")
    con.execute(
        'CREATE TABLE kernels (pid INT, name TEXT, start INT, "end" INT, dispatch_id INT, kernel_id INT, '
        "queue_id INT, agent_abs_index INT, stream_id INT, corr_id INT)"
    )
    con.executemany(
        "INSERT INTO kernels VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            (
                1,
                pr.kernels.get(int(x["kernel_id"]), ""),
                int(x["start"]),
                int(x["end"]),
                int(x["dispatch_id"]),
                int(x["kernel_id"]),
                int(x["queue_id"]),
                int(x["agent_id"]),
                0,
                int(x["corr"]),
            )
            for x in pr.d
        ],
    )
    con.execute(
        'CREATE TABLE memory_copies (pid INT, name TEXT, start INT, "end" INT, size INT, corr_id INT, '
        "dst_agent_abs_index INT, stream_id INT, queue_id INT)"
    )
    con.executemany(
        "INSERT INTO memory_copies VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (1, "MEMORY_COPY_HOST_TO_DEVICE", int(c["start"]), int(c["end"]), int(c["bytes"]), 0, 7, 0, None)
            for c in pr.copies
        ],
    )
    con.commit()
    con.close()
    r = same(rr, os.path.join(ct, "rocpd"), "copies: rocpd, matched on start and end")
    check(
        r["copies_all_matched"] is True and "start and end" in r["processes"][0]["copies"]["matched_by"],
        f"SQL witness: rocpd's copies matched on start and end ({r['processes'][0].get('copies')})",
    )


def close_(a, b):
    return abs(a - b) <= 1e-12 + 1e-9 * max(abs(a), abs(b))


def fresh(src):
    """Remove a source's database, so the next use builds it."""
    p = db.db_path(src)
    if os.path.exists(p):
        os.remove(p)


def test_round_trip(srcs):
    for what, src in srcs.items():
        fresh(src)
        t2, cut = db.load(src)
        check(t2.info["database"]["built_now"] and not cut, f"{what}: built on first use")
        same_table(read(src), t2, what)
        t3, _ = db.load(src)
        check(not t3.info["database"]["built_now"], f"{what}: reused the second time")


def test_workers(run_dir):
    p1 = db.db_path(run_dir)
    fresh(run_dir)
    db.ensure(run_dir, jobs=1, quiet=True)
    t1, _ = db.load(run_dir)
    fresh(run_dir)
    db.ensure(run_dir, jobs=2, quiet=True)
    t2, _ = db.load(run_dir)
    same_table(t1, t2, "one worker against one per process")
    b = json.loads(db.info(run_dir)["meta"]["build"])
    check(b["jobs"] == 2 and b["processes"] == 2 and len(b["analysis_s"]) == 2, f"two workers recorded {b}")
    check(
        os.path.exists(p1)
        and not [f for f in os.listdir(run_dir) if ".parts-" in f or ".tmp-" in f or f.endswith(".lock")],
        "nothing left beside the database",
    )
    # a worker writes its part a block of rows at a time: blocks of 4 rows, a block that straddles the kernels
    # and the copies, and one block for the whole part give the same table
    saved = os.environ.get("RUPPELL_DB_PART_ROWS")
    try:
        for rows in ("4", "7", "1000000"):
            os.environ["RUPPELL_DB_PART_ROWS"] = rows
            fresh(run_dir)
            db.ensure(run_dir, jobs=1, quiet=True)
            tb, _ = db.load(run_dir)
            same_table(t1, tb, f"the part written in blocks of {rows} rows against the default")
    finally:
        if saved is None:
            os.environ.pop("RUPPELL_DB_PART_ROWS", None)
        else:
            os.environ["RUPPELL_DB_PART_ROWS"] = saved
    fresh(run_dir)
    db.ensure(run_dir, jobs=2, quiet=True)


#: each process's side of the run's report and its census part: a database built in slices holds none
PARTS = ("proc_parts", "census_steps", "census_scopes", "census_load")


def databases_differ(a, b, but=()):
    """What differs between two databases: for every table but meta and ``but``, the columns, and the rows in
    one and not in the other, counted with duplicates. And of meta, the run's info. Empty when they are the
    same."""
    import duckdb

    con = duckdb.connect()
    con.execute(f"ATTACH '{a}' AS a (READ_ONLY)")
    con.execute(f"ATTACH '{b}' AS b (READ_ONLY)")
    out = {}
    names = {
        x: sorted(
            r[0]
            for r in con.execute(
                f"SELECT table_name FROM information_schema.tables WHERE table_catalog = '{x}' AND table_type = 'BASE TABLE'"
            ).fetchall()
        )
        for x in "ab"
    }
    if names["a"] != names["b"]:
        out["tables"] = (names["a"], names["b"])
    for t in sorted(set(names["a"]) & set(names["b"]) - {"meta"} - set(but)):
        cols = {
            x: con.execute(
                f"SELECT column_name, data_type FROM information_schema.columns WHERE table_catalog = "
                f"'{x}' AND table_name = '{t}' ORDER BY ordinal_position"
            ).fetchall()
            for x in "ab"
        }
        if cols["a"] != cols["b"]:
            out[t] = "columns"
            continue
        n = [
            con.execute(
                f'SELECT count(*) FROM (SELECT * FROM {x}."{t}" EXCEPT ALL SELECT * FROM {y}."{t}")'
            ).fetchall()[0][0]
            for x, y in ("ab", "ba")
        ]
        if any(n):
            out[t] = tuple(n)
    info = [json.loads(con.execute(f"SELECT value FROM {x}.meta WHERE key = 'info'").fetchall()[0][0]) for x in "ab"]
    if info[0] != info[1]:
        out["meta.info"] = sorted(k for k in set(info[0]) | set(info[1]) if info[0].get(k) != info[1].get(k))
    con.close()
    return out


def synthetic_run(out, layout, args):
    """A run of two ranks from the viewer's generator, in a record layout: ROCm's is the generator's own."""
    cmd = [sys.executable, "-m", "ruppell.view.synth", out, "--ranks", "2", "--ops", *args]
    if layout != "rocm":
        cmd += ["--platform", layout]
    env = {**os.environ, "PYTHONPATH": os.path.abspath(os.path.join(HERE, "..", "python"))}
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)


def synthetic_sliced(tmp, whole, layout):
    """`ruppell db --slice-dispatches` on a synthetic run in a record layout gives the database built whole:
    graph replays, copies, collective calls, counter steps, NCCL's records."""
    run = os.path.join(tmp, f"synth_sliced_{layout}")
    p = synthetic_run(run, layout, ["--steps", "600", "--layers", "6", "--seed", "36"])
    check(p.returncode == 0, f"a synthetic {layout} run of two ranks is made ({p.stderr.strip()[-120:]})")
    db.ensure(run, jobs=2, quiet=True)
    shutil.copy(db.db_path(run), whole)
    p = subprocess.run(
        [sys.executable, "-m", "ruppell", "db", run, "--force", "--slice-dispatches", "9000", "--jobs", "2"],
        env={**os.environ, "PYTHONPATH": os.path.abspath(os.path.join(HERE, "..", "python"))},
        capture_output=True,
        text=True,
        timeout=900,
    )
    b = json.loads(json.loads(p.stdout)["meta"]["build"]) if p.returncode == 0 else {}
    diff = (
        databases_differ(whole, db.db_path(run), but=PARTS)
        if p.returncode == 0
        else {"ruppell db": p.stderr.strip()[-300:]}
    )
    check(
        not diff and all(s and s > 2 for s in b.get("slices", [None])),
        f"`ruppell db --slice-dispatches 9000` on a synthetic {layout} run of two ranks: the database built whole "
        f"({b.get('slices')} slices){' DIFFER ' + str(diff) if diff else ''}",
    )


def test_sliced_build(run_dir, tmp):
    """A run's database built with each process analysed in slices is the database built whole: every table,
    row for row, and the run's info."""
    saved = os.environ.pop("RUPPELL_DB_SLICE_DISPATCHES", None)
    try:
        fresh(run_dir)
        db.ensure(run_dir, jobs=1, quiet=True)
        whole = os.path.join(tmp, "whole.duckdb")
        shutil.copy(db.db_path(run_dir), whole)
        for jobs, per in ((1, "10"), (2, "7"), (1, "1")):
            os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = per
            fresh(run_dir)
            db.ensure(run_dir, jobs=jobs, quiet=True)
            b = json.loads(db.info(run_dir)["meta"]["build"])
            diff = databases_differ(whole, db.db_path(run_dir), but=PARTS)
            check(
                not diff and all(s and s > 1 for s in b["slices"]),
                f"slices of {per} dispatches, {jobs} worker(s): the database built whole, table for table "
                f"({b['slices']} slices){' DIFFER ' + str(diff) if diff else ''}",
            )
        os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = "1000000"
        fresh(run_dir)
        db.ensure(run_dir, jobs=1, quiet=True)
        b = json.loads(db.info(run_dir)["meta"]["build"])
        check(
            b["slices"] == [None, None] and not databases_differ(whole, db.db_path(run_dir)),
            "a process smaller than a slice is analysed whole",
        )
        os.environ.pop("RUPPELL_DB_SLICE_DISPATCHES")
        layouts = ["rocm"]
        for layout in layouts:
            synthetic_sliced(tmp, whole, layout)
    finally:
        if saved is None:
            os.environ.pop("RUPPELL_DB_SLICE_DISPATCHES", None)
        else:
            os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = saved
        fresh(run_dir)
        db.ensure(run_dir, jobs=2, quiet=True)


def _same_part(a, b):
    """Two census parts (census.part): equal, value for value and array for array."""
    import numpy as np

    if a is None or b is None:
        return a is b
    return (
        set(a) == set(b)
        and all(a[k] == b[k] for k in a if k not in ("scopes", "load", "scope_table"))
        and list(a["scope_table"].items()) == list(b["scope_table"].items())
        and [tuple(x) for x in a["load"]] == [tuple(x) for x in b["load"]]
        and all(
            a["scopes"][k].dtype == b["scopes"][k].dtype and np.array_equal(a["scopes"][k], b["scopes"][k])
            for k in ("step", "scope", "gpu_ns")
        )
    )


def test_parts(run_dir, tmp):
    """The database keeps each process's side of the run's report and its census part, as its worker computed
    them (schema 7). Read back, they are the ones made from the analyses in memory; the run's report and its
    census assembled from them are the ones `ruppell export` and `ruppell census` make. A database built in
    slices holds none, and says so."""
    import duckdb
    import numpy as np

    from ruppell import census
    from ruppell.engine import analyze_run
    from ruppell.validate import report as run_report

    def stored(src):
        con = duckdb.connect(db.db_path(src), read_only=True)
        try:
            cat = con.execute("SELECT current_database()").fetchall()[0][0]
            got = db.read_parts(con, cat)
            meta = dict(con.execute("SELECT key, value FROM meta WHERE key IN ('parts', 'info')").fetchall())
        finally:
            con.close()
        return got, meta

    def files(d):
        z = np.load(os.path.join(d, "census_scopes.npz"))
        return (
            [Path(d, n).read_text() for n in ("census.jsonl", "census_summary.json", "census_scopes.json")],
            {k: z[k].tolist() for k in z.files},
        )

    runs = {"two ranks": run_dir}
    synth = os.path.join(tmp, "synth_parts")
    small = ["--steps", "120", "--layers", "4", "--seed", "39"]
    p = synthetic_run(synth, "rocm", small)
    check(
        p.returncode == 0,
        f"a synthetic run with copies, collectives and a side queue is made ({p.stderr.strip()[-120:]})",
    )
    if p.returncode == 0:
        runs["synthetic, two ranks"] = synth
    saved = os.environ.pop("RUPPELL_DB_SLICE_DISPATCHES", None)
    try:
        for what, src in runs.items():
            res = analyze_run(src)
            want_r = json.loads(json.dumps([run_report.part(a) for a in res["analyses"]]))
            want_c = [census.part(a) for a in res["analyses"]]
            # a client's phase over the middle half of the first working process's steps, in realtime seconds
            first = next(c for c in want_c if c is not None)
            t = sorted(s["start_ns"] for s in first["steps"])
            phases = {
                "aiperf_profiling": [
                    (t[len(t) // 4] - first["offset"]) / 1e9,
                    (t[3 * len(t) // 4] - first["offset"]) / 1e9,
                ]
            }
            a_dir, b_dir = (os.path.join(tmp, f"parts_{len(what)}_{x}") for x in "ab")
            os.makedirs(a_dir, exist_ok=True)
            os.makedirs(b_dir, exist_ok=True)
            want_summary = census.assemble(want_c, census.run_facts(want_r, res["merge"]), phases, a_dir)
            want_report = json.loads(
                json.dumps(run_report.assemble([run_report.part(a) for a in res["analyses"]], res["merge"], src))
            )
            for jobs in (1, 2):
                fresh(src)
                db.ensure(src, jobs=jobs, quiet=True)
                (got, meta) = stored(src)
                ok = got is not None and meta.get("parts") == "1"
                check(
                    ok and got[0] == want_r,
                    f"{what}, {jobs} worker(s): every process's side of the report, as in memory",
                )
                check(
                    ok and len(got[1]) == len(want_c) and all(_same_part(x, y) for x, y in zip(got[1], want_c)),
                    f"{what}, {jobs} worker(s): every process's census part, as in memory",
                )
                if not ok:
                    continue
                reports, parts = got
                run = census.run_facts(reports, json.loads(meta["info"])["merge"])
                summary = census.assemble(parts, run, phases, b_dir)
                check(
                    json.loads(json.dumps(summary)) == json.loads(json.dumps(want_summary))
                    and files(a_dir) == files(b_dir),
                    f"{what}, {jobs} worker(s): the census assembled from the database is the one computed, file for file",
                )
                rep = run_report.assemble(reports, run["merge"], src)
                check(
                    json.loads(json.dumps(rep)) == want_report,
                    f"{what}, {jobs} worker(s): the run's report assembled from the database is the one computed",
                )
        # in slices: a process has no report of its own, so the database holds no parts
        os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = "7"
        fresh(run_dir)
        db.ensure(run_dir, jobs=1, quiet=True)
        (got, meta) = stored(run_dir)
        check(
            got is None and meta.get("parts") == "0", "a database built in slices holds no parts, and its meta says so"
        )
    finally:
        if saved is None:
            os.environ.pop("RUPPELL_DB_SLICE_DISPATCHES", None)
        else:
            os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = saved
        fresh(run_dir)
        db.ensure(run_dir, jobs=2, quiet=True)


def test_counters(run_dir, tmp):
    """The hardware counters' records are tables of the database (schema 9), as they are in each process's
    files: every value of a counted dispatch, every device sample, the counters' names, and what meta.json
    says of the counters. Built whole and in slices alike; cut by a steps window as the API calls are."""
    import duckdb
    import numpy as np

    from ruppell.engine import COUNTER_DT, DEVICE_COUNTER_DT
    from ruppell.gray_parrot import read_tsv

    def rows(path, table, order):
        con = duckdb.connect(path, read_only=True)
        try:
            return con.execute(f"SELECT * FROM {table} ORDER BY {order}").fetchall()
        finally:
            con.close()

    saved = os.environ.pop("RUPPELL_DB_SLICE_DISPATCHES", None)
    try:
        fresh(run_dir)
        db.ensure(run_dir, jobs=1, quiet=True)
        plain = db.db_path(run_dir)
        check(
            all(
                rows(plain, t, "1") == [] for t in ("counter_values", "device_samples", "counter_names", "counter_meta")
            ),
            "a run recorded without counters has the four counter tables, empty",
        )
        run = os.path.join(tmp, "counted")
        shutil.copytree(run_dir, run, ignore=shutil.ignore_patterns("*.duckdb*", "birdeye", "census*", "*.json.tmp"))
        want = {}
        for rank, name in enumerate(sorted(d for d in os.listdir(run) if os.path.isdir(os.path.join(run, d)))):
            pd = os.path.join(run, name)
            with open(os.path.join(pd, "counters.tsv"), "w") as f:
                f.write("group\tcounter\tname\tset\tkind\tsource\treduce\tunit\n")
                f.write("1\t1\tSQ_WAVES\tm1\tbase\tSQ\tsum\twaves\n1\t2\tTCC_HIT[xcc=0]\tm1\tbase\tTCC\tnone\thits\n")
                f.write("2\t3\tGRBM_GUI_ACTIVE\tdev\tbase\tGRBM\tmax\tcycles\npartial\tline\n")
            # a counted dispatch's values, one of them split over two records; and device samples, some
            # periodic (step 0) and one a counter step read whole
            cv = np.array(
                [
                    (10 + rank, 0, 0, 7, 2, 1, 1, 4096.0),
                    (10 + rank, 0, 1, 7, 2, 1, 2, 100.0),
                    (10 + rank, 0, 2, 7, 2, 1, 2, 28.0),
                    (20 + rank, 0, 3, 7, 3, 1, 1, 512.0),
                ],
                dtype=COUNTER_DT,
            )
            cv.tofile(os.path.join(pd, "counters.bin"))
            ds = np.array(
                [(1000 * i, 1000 * i + 900, 7, 0, 2, 3, 0.25 * i + rank) for i in range(1, 9)]
                + [(5000, 6000, 7, 3, 2, 3, 77.0)],
                dtype=DEVICE_COUNTER_DT,
            )
            ds.tofile(os.path.join(pd, "device_counters.bin"))
            mp = os.path.join(pd, "meta.json")
            meta = json.loads(Path(mp).read_text())
            meta["counters"] = {
                "arch": "gfx950",
                "scope": "kernel",
                "device": {"group": 2, "agents": [7], "rate_hz": 1000},
            }
            Path(mp).write_text(json.dumps(meta))
            want[rank] = (cv, ds, read_tsv(pd), meta["counters"])
        check(
            all(len(w[2]) == 3 for w in want.values()),
            "the counters' names as gray-parrot reads them: three, the header and a partial line left out",
        )

        def same(path):
            cv = rows(path, "counter_values", "rank, seq")
            ds = rows(path, "device_samples", "rank, step, t0_ns")
            cn = rows(path, "counter_names", "rank, counter")
            cm = rows(path, "counter_meta", "rank")
            ok = True
            for rank, (v, d, names, meta) in want.items():
                ok &= [r[1:] for r in cv if r[0] == rank] == [
                    (
                        int(x["key0"]),
                        int(x["key1"]),
                        int(x["seq"]),
                        int(x["agent"]),
                        int(x["step"]),
                        int(x["group"]),
                        int(x["counter"]),
                        float(x["value"]),
                    )
                    for x in v
                ]
                ok &= [r[1:] for r in ds if r[0] == rank] == sorted(
                    (
                        (
                            int(x["t0"]),
                            int(x["t1"]),
                            int(x["agent"]),
                            int(x["step"]),
                            int(x["group"]),
                            int(x["counter"]),
                            float(x["value"]),
                        )
                        for x in d
                    ),
                    key=lambda r: (r[3], r[0]),
                )
                ok &= [r[1:] for r in cn if r[0] == rank] == [
                    (n["group"], n["counter"], n["name"], n["set"], n["kind"], n["source"], n["reduce"], n["unit"])
                    for n in names
                ]
                ok &= [json.loads(r[1]) for r in cm if r[0] == rank] == [meta]
            return ok and len(cm) == len(want)

        db.ensure(run, jobs=2, quiet=True)
        whole = os.path.join(tmp, "counted_whole.duckdb")
        shutil.copy(db.db_path(run), whole)
        check(same(whole), "the four tables hold each process's records, names and settings, as its files do")
        info = db.info(run)["rows"]
        check(
            info.get("counter_values") == 8 and info.get("device_samples") == 18 and info.get("counter_names") == 6,
            f"`ruppell db` counts them ({ {k: v for k, v in info.items() if 'counter' in k or 'device' in k} })",
        )
        os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = "7"
        fresh(run)
        db.ensure(run, jobs=1, quiet=True)
        b = json.loads(db.info(run)["meta"]["build"])
        check(
            all(s and s > 1 for s in b["slices"])
            and same(db.db_path(run))
            and not databases_differ(whole, db.db_path(run), but=PARTS),
            "built in slices: the same four tables, and the same database",
        )
        os.environ.pop("RUPPELL_DB_SLICE_DISPATCHES")
        # the views: each counter's name; with a steps window, a dispatch's values by the step its record names
        con = db.connect(whole, quiet=True)
        named = con.execute("SELECT DISTINCT name FROM counter_values ORDER BY 1").fetchall()
        dur = con.execute("SELECT min(dur_ns), max(dur_ns), count(DISTINCT name) FROM device_samples").fetchall()[0]
        con.close()
        check(
            named == [("SQ_WAVES",), ("TCC_HIT[xcc=0]",)] and dur == (900, 1000, 1),
            f"the views carry each counter's name, and a sample's length ({named}, {dur})",
        )
        con = db.connect(whole, steps=(3, 3), quiet=True)
        cut = con.execute("SELECT DISTINCT step FROM counter_values").fetchall()
        inside = con.execute(
            "SELECT count(*) FROM device_samples x JOIN _window w ON w.rank = x.rank "
            "WHERE x.t0_ns NOT BETWEEN w.lo AND w.hi"
        ).fetchall()[0][0]
        con.close()
        check(
            cut == [(3,)] and inside == 0,
            "with --steps, the counted dispatches of those steps and the samples in their span",
        )
    finally:
        if saved is None:
            os.environ.pop("RUPPELL_DB_SLICE_DISPATCHES", None)
        else:
            os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = saved
        fresh(run_dir)
        db.ensure(run_dir, jobs=2, quiet=True)


def _set_meta(path, key, value):
    import duckdb

    con = duckdb.connect(path)
    con.execute("UPDATE meta SET value = ? WHERE key = ?", [value, key])
    con.close()


def steps_by_hand(proc_dir):
    """A process's steps as steps.tsv has them, read here line by line: {step: {"kind", "begin", "end",
    "fields"}}. What all_steps is checked against."""
    out = {}
    with open(os.path.join(proc_dir, "steps.tsv")) as f:
        for line in f:
            step, ts, text = line.rstrip("\n").split("\t")
            e = out.setdefault(int(step), {"kind": None, "begin": None, "end": None, "fields": {}})
            obj = json.loads(text)
            if list(obj) == ["_cpu"]:
                e["begin" if obj["_cpu"] == 1 else "end"] = int(ts)
            else:
                e["fields"].update(obj)
                e["kind"] = e["fields"].get("kind")
    return out


def test_all_steps(srcs, tmp):
    """Schema 5: every step a rank recorded is a row of all_steps, traced or not. On a run recorded with
    detail sampling (steps that wrote their fields and host times, and no marker or kernel), against a hand
    count of steps.tsv; built whole and in slices; through the reader; in a steps window; and for a
    database file from before the table."""
    import duckdb

    from test_offline import SAMPLED_KINDS, SAMPLED_UNTRACED, make_sampled

    run = os.path.join(tmp, "sampled")
    hand = {rank: steps_by_hand(d) for rank, d in make_sampled(run).items()}
    want = {}
    for rank, steps in hand.items():
        for s, e in steps.items():
            n = want.setdefault((rank, e["kind"]), [0, 0])
            n[0] += 1
            n[1] += s not in SAMPLED_UNTRACED
    check(
        want[(0, "decode")] == [8, 3] and want[(0, "prefill")] == [3, 1] and want[(0, "mixed")] == [1, 0],
        f"the sampled run's steps, counted by hand from steps.tsv ({want})",
    )
    con = db.connect(run, quiet=True)
    got = {
        (r, k): [n, t]
        for r, k, n, t in con.execute(
            "SELECT rank, kind, count(*), count(*) FILTER (WHERE traced) FROM all_steps GROUP BY rank, kind"
        ).fetchall()
    }
    check(got == want, f"all_steps: each kind's recorded and traced steps equal the hand count ({got})")
    traced = con.execute("SELECT rank, step FROM all_steps WHERE traced ORDER BY rank, step").fetchall()
    in_steps = con.execute("SELECT rank, step FROM steps ORDER BY rank, step").fetchall()
    with_kernels = con.execute("SELECT DISTINCT rank, step FROM kernels WHERE step >= 0 ORDER BY rank, step").fetchall()
    check(
        traced == in_steps == with_kernels and len(traced) == 2 * (len(SAMPLED_KINDS) - len(SAMPLED_UNTRACED)),
        f"all_steps: the traced steps are the steps table's, and the only ones with kernels ({len(traced)})",
    )
    rows = con.execute(
        "SELECT rank, step, kind, phase, host_begin_ns, host_end_ns, host_ns, fields FROM all_steps ORDER BY rank, step"
    ).fetchall()
    ok = len(rows) == 2 * len(SAMPLED_KINDS)
    for rank, step, kind, phase, b, e, host, fields in rows:
        h = hand[rank][step]
        ok &= (kind, phase, b, e, host, json.loads(fields)) == (
            h["kind"],
            "engine",
            h["begin"],
            h["end"],
            h["end"] - h["begin"],
            h["fields"],
        )
    check(ok, f"all_steps: every step's kind, phase, host times and fields equal steps.tsv ({len(rows)} rows)")
    kinds = json.loads(con.execute("SELECT value FROM meta WHERE key = 'step_kinds'").fetchall()[0][0])
    ids = dict(con.execute("SELECT DISTINCT kind, kind_id FROM all_steps").fetchall())
    check(
        kinds == ["decode", "prefill", "mixed"]
        and ids == {"decode": 0, "prefill": 1, "mixed": 2}
        and dict(con.execute("SELECT DISTINCT kind, kind_id FROM steps").fetchall()) == {"decode": 0, "prefill": 1},
        f"a kind only untraced steps have is numbered after the traced steps' kinds ({kinds})",
    )
    check(
        all(t > 0 for (t,) in con.execute("SELECT detail_toggles FROM procs").fetchall()),
        "procs.detail_toggles says the run was sampled",
    )
    con.close()
    w = db.connect(run, steps=(1, 6), quiet=True)
    n = w.execute("SELECT count(*), count(*) FILTER (WHERE traced), min(step), max(step) FROM all_steps").fetchall()[0]
    w.close()
    check(n == (12, 4, 1, 6), f"all_steps in a steps window: the window's steps, traced or not {n}")
    # the reader's table holds them too, and the database's table equals it
    t = read(run)
    check(
        len(t.all_steps["step"]) == 2 * len(SAMPLED_KINDS)
        and int(t.all_steps["traced"].sum()) == len(t.steps["step"])
        and bool(t.all_steps["engine"].all()),
        "the reader's table has every recorded step",
    )
    same_table(t, db.load(run)[0], "a run recorded with detail sampling")
    tw, cut = db.load(run, steps=(1, 6))
    check(
        cut and len(tw.all_steps["step"]) == 12 and len(tw.steps["step"]) == 4, "load cuts all_steps to the window too"
    )
    # built in slices: the same database
    whole = os.path.join(tmp, "sampled_whole.duckdb")
    shutil.copy(db.db_path(run), whole)
    saved = os.environ.get("RUPPELL_DB_SLICE_DISPATCHES")
    try:
        os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = "7"
        fresh(run)
        db.ensure(run, jobs=1, quiet=True)
        b = json.loads(db.info(run)["meta"]["build"])
        diff = databases_differ(whole, db.db_path(run), but=PARTS)
        check(
            not diff and all(s and s > 1 for s in b["slices"]),
            f"the sampled run built in slices: the database built whole ({b['slices']} slices)"
            f"{' DIFFER ' + str(diff) if diff else ''}",
        )
    finally:
        if saved is None:
            os.environ.pop("RUPPELL_DB_SLICE_DISPATCHES", None)
        else:
            os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = saved
    check(db.info(run)["rows"]["all_steps"] == 2 * len(SAMPLED_KINDS), "ruppell db counts all_steps' rows")
    # a run traced in full, and a source that is not a ruppell run: the steps, each traced
    for what, src, host in (
        ("a run traced in full", srcs["ruppell run, two ranks"], True),
        ("a rocprofv3 kernel trace", srcs["rocprofv3 kernel trace"], False),
    ):
        c = db.connect(src, quiet=True)
        a = c.execute(
            "SELECT rank, step, kind, fields::VARCHAR FROM all_steps WHERE traced ORDER BY rank, step"
        ).fetchall()
        s = c.execute("SELECT rank, step, kind, fields::VARCHAR FROM steps ORDER BY rank, step").fetchall()
        n, hosts = c.execute("SELECT count(*), count(host_begin_ns) FROM all_steps").fetchall()[0]
        c.close()
        check(
            a == s and n == len(s) and hosts == (n if host else 0),
            f"{what}: all_steps is its steps, each traced ({n}; {hosts} with host times)",
        )
    # a database file from before schema 5, used as it is: its steps are what it knows
    old = os.path.join(tmp, "schema4.duckdb")
    shutil.copy(whole, old)
    c = duckdb.connect(old)
    c.execute("DROP TABLE all_steps")
    c.execute("UPDATE meta SET value = '4' WHERE key = 'schema_version'")
    c.close()
    c = db.connect(old, quiet=True)
    n = c.execute(
        "SELECT count(*), count(*) FILTER (WHERE traced), count(host_begin_ns), count(*) FILTER "
        "(WHERE phase = 'engine') FROM all_steps"
    ).fetchall()[0]
    c.close()
    t4, _ = db.load(old)
    check(
        n == (8, 8, 0, 8) and len(t4.all_steps["step"]) == 8 and bool(t4.all_steps["traced"].all()),
        f"a database file from before all_steps: the view and the table hold its steps {n}",
    )


def test_step_kind(srcs, tmp):
    """A step's kind is an engine step's kind and a startup step's phase. A warmup that runs a decode step
    carries the kind "decode" with the phase "warmup": it is a warmup step in both tables, not one more of the
    engine's decode steps."""
    from ruppell.birdeye.readers import recorded_steps, step_kind

    cases = [
        ({"phase": "engine", "kind": "decode"}, "decode"),
        ({"phase": "warmup", "kind": "decode"}, "warmup"),
        ({"phase": "load_model"}, "load_model"),
        ({"kind": "prefill"}, "prefill"),
        ({"phase": "engine"}, "engine"),
        ({}, "step"),
    ]
    check(all(step_kind(f) == k for f, k in cases), f"step_kind: {[(f, step_kind(f)) for f, _ in cases]}")
    ev = recorded_steps({1: {"phase": "engine", "kind": "decode"}, 2: {"phase": "warmup", "kind": "decode"}}, {}, [2])
    check(
        ev["kind"] == ["decode", "warmup"]
        and ev["phase"] == ["engine", "warmup"]
        and ev["traced"].tolist() == [False, True],
        "recorded_steps: a warmup step that ran a decode step is a warmup step",
    )
    # on records: the two-rank run's second step made a warmup step that ran a decode step
    run = os.path.join(tmp, "warm")
    shutil.copytree(srcs["ruppell run, two ranks"], run, ignore=shutil.ignore_patterns("*.duckdb*", "birdeye"))
    for d in ("host-100", "host-101"):
        p = os.path.join(run, d, "steps.tsv")
        with open(p) as f:
            lines = f.read().splitlines()
        out = []
        for line in lines:
            step, ts, text = line.split("\t")
            obj = json.loads(text)
            if step == "1" and "phase" in obj:
                obj["phase"] = "warmup"
            out.append("\t".join((step, ts, json.dumps(obj))))
        with open(p, "w") as f:
            f.write("\n".join(out) + "\n")
    c = db.connect(run, quiet=True)
    kinds = c.execute("SELECT kind, count(*) FROM steps WHERE rank = 0 GROUP BY kind ORDER BY kind").fetchall()
    every = c.execute(
        "SELECT kind, phase, json_extract_string(fields, '$.kind') FROM all_steps WHERE rank = 0 AND step = 1"
    ).fetchall()
    c.close()
    check(
        kinds == [("decode", 4), ("warmup", 1)] and every == [("warmup", "warmup", "decode")],
        f"the database: the warmup step is a warmup step in steps and all_steps, its own kind in its fields {kinds}",
    )


def test_rebuilds(run_dir, tmp):
    path, built = db.ensure(run_dir, quiet=True)
    check(not built, "a current database is reused")
    f = os.path.join(run_dir, "host-100", "dispatch.bin")
    st = os.stat(f)
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    check(dbb.stale_reason(path, dbb.wanted(run_dir, "ruppell")) == "records changed", "a touched record: stale")
    _, built = db.ensure(run_dir, quiet=True)
    check(built, "changed records rebuild it")
    # files the reader does not read leave it current (reports written into the run)
    with open(os.path.join(run_dir, "host-100", "census.jsonl"), "w") as fh:
        fh.write("{}\n")
    os.makedirs(os.path.join(run_dir, "birdeye"), exist_ok=True)
    _, built = db.ensure(run_dir, quiet=True)
    check(not built, "a report written into the run does not make it stale")
    for key, why in (("schema_version", "schema changed"), ("code_digest", "ruppell's analysis code changed")):
        _set_meta(path, key, "x")
        check(dbb.stale_reason(path, dbb.wanted(run_dir, "ruppell")) == why, f"{key} differs: {why}")
        _, built = db.ensure(run_dir, quiet=True)
        check(built, f"{key} differs: rebuilt")
    # a switch the analysis reads: a database built under one value is not reused under another; a switch
    # that only says how to build it (threads, where it goes) leaves it current
    names = dbb.analysis_switch_names()
    check(
        {"RUPPELL_UNTIMED_AFTER_COUNTER", "RUPPELL_WORKAROUNDS", "RUPPELL_WA_REPLAY_RECORRELATION"} <= set(names),
        f"the analysis switches: the engine's own and the analysis-time workarounds' ({names})",
    )
    import re

    read = set()
    for rel in (
        "engine.py",
        os.path.join("analysis", "__init__.py"),
        os.path.join("analysis", "copies.py"),
        os.path.join("analysis", "graphs.py"),
        os.path.join("analysis", "names.py"),
        os.path.join("analysis", "nccl.py"),
        os.path.join("analysis", "ops.py"),
        os.path.join("analysis", "proc.py"),
        os.path.join("analysis", "ranges.py"),
        os.path.join("analysis", "records.py"),
        os.path.join("analysis", "report.py"),
        os.path.join("analysis", "steps.py"),
        "slices.py",
        os.path.join("census", "__init__.py"),
        os.path.join("birdeye", "readers.py"),
        os.path.join("birdeye", "chrome_trace.py"),
        os.path.join("birdeye", "kernels.py"),
        os.path.join("birdeye", "kineto.py"),
        os.path.join("birdeye", "parts.py"),
        os.path.join("birdeye", "rocprofv3.py"),
        os.path.join("birdeye", "ruppell_run.py"),
        os.path.join("validate", "report.py"),
        os.path.join("validate", "schema.py"),
        "limits.py",
    ):
        for ln in Path(HERE, "..", "python", "ruppell", rel).read_text(encoding="utf-8").splitlines():
            if "environ" in ln:
                read.update(re.findall(r"RUPPELL_[A-Z0-9_]+", ln))
    check(
        read <= set(names),
        f"every switch the analysis modules read from the environment is in the key ({sorted(read)})",
    )
    saved = {n: os.environ.pop(n, None) for n in names}
    try:
        _, built = db.ensure(run_dir, quiet=True)
        for name, value in (("RUPPELL_UNTIMED_AFTER_COUNTER", "0"), ("RUPPELL_WA_REPLAY_RECORRELATION", "off")):
            os.environ[name] = value
            why = dbb.stale_reason(path, dbb.wanted(run_dir, "ruppell"))
            _, built = db.ensure(run_dir, quiet=True)
            meta = db.info(run_dir)["meta"]
            check(
                why == "an analysis switch changed"
                and built
                and json.loads(meta["analysis_switches"]) == {name: value},
                f"{name}={value}: stale ({why}), rebuilt, and the database says what it was built under",
            )
            del os.environ[name]
            _, built = db.ensure(run_dir, quiet=True)
            check(built, f"{name} unset again: rebuilt")
        os.environ["RUPPELL_DB_THREADS"] = "2"
        try:
            _, built = db.ensure(run_dir, quiet=True)
            check(not built, "a switch that only says how to build leaves it current")
        finally:
            del os.environ["RUPPELL_DB_THREADS"]
    finally:
        for n, v in saved.items():
            if v is not None:
                os.environ[n] = v
        _, built = db.ensure(run_dir, quiet=True)
    with open(path, "wb") as fh:
        fh.write(b"not a database")
    check(
        (dbb.stale_reason(path, dbb.wanted(run_dir, "ruppell")) or "").startswith("unreadable"),
        "a broken file: unreadable",
    )
    _, built = db.ensure(run_dir, quiet=True)
    check(built, "a broken file is rebuilt")
    _, built = db.ensure(run_dir, force=True, quiet=True)
    check(built, "--force rebuilds")
    # a dead builder's lock is broken; a live one is waited for
    lk = path + ".lock"
    os.mkdir(lk)
    with open(os.path.join(lk, "owner"), "w") as fh:
        fh.write(f"{socket.gethostname()} 999999 {time.time():.0f}\n")
    _, built = db.ensure(run_dir, force=True, quiet=True)
    check(built and not os.path.exists(lk), "a dead builder's lock is broken")
    os.mkdir(lk)
    with open(os.path.join(lk, "owner"), "w") as fh:
        fh.write(f"{socket.gethostname()} {os.getpid()} {time.time():.0f}\n")
    try:
        dbb.lock(path, wait_s=1)
        check(False, "a live builder's lock is waited for")
    except TimeoutError:
        check(True, "a live builder's lock is waited for")
    shutil.rmtree(lk)
    # RUPPELL_DB_DIR moves it
    alt = os.path.join(tmp, "dbs")
    os.environ["RUPPELL_DB_DIR"] = alt
    try:
        p2, built = db.ensure(run_dir, quiet=True)
        check(built and p2.startswith(alt) and os.path.exists(p2), f"RUPPELL_DB_DIR moves it ({p2})")
    finally:
        del os.environ["RUPPELL_DB_DIR"]


def test_content_key():
    """The code in a database's key: the modules that decide its content, without their comments and
    docstrings, and the workload schemas. Nothing else in the package."""
    import ast

    a = dbb.code_text(
        '"""A module."""\nX = 1  # a constant\n\n\ndef f(a):\n    """What f does,\n    on two lines."""\n    return a + X\n'
    )
    b = dbb.code_text("X = 1\ndef f(a):\n    return a + X\n")
    check(a == b, "a module's code without its comments, docstrings and blank lines")
    check(
        dbb.code_text("X = 2\n") != dbb.code_text("X = 1\n")
        and dbb.code_text('S = """not a docstring"""\n') != dbb.code_text('S = ""\n'),
        "a changed value differs, and a string that is not a docstring counts",
    )
    pkg = os.path.abspath(os.path.join(HERE, "..", "python", "ruppell"))
    mods = {"ruppell." + m[:-3].replace("/", ".").replace(".__init__", ""): m for m in dbb.CONTENT_MODULES}
    stray = {}
    for rel in dbb.CONTENT_MODULES:
        for n in ast.walk(ast.parse(Path(pkg, *rel.split("/")).read_text(encoding="utf-8"))):
            names = []
            if isinstance(n, ast.Import):
                names = [x.name for x in n.names]
            elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
                names = [n.module] + [f"{n.module}.{x.name}" for x in n.names]
            for m in names:
                q = os.path.join(pkg, *m.split(".")[1:])
                if (
                    m.split(".")[0] == "ruppell"
                    and (os.path.exists(q + ".py") or os.path.isdir(q))
                    and m not in mods
                    and m not in dbb.NOT_CONTENT
                ):
                    stray.setdefault(m, rel)
    check(
        not stray,
        f"every ruppell module the content modules import decides the content, or is declared not to ({stray})",
    )
    tmp = tempfile.mkdtemp(prefix="ruppell_key_")
    try:
        copy = os.path.join(tmp, "python", "ruppell")
        shutil.copytree(pkg, copy, ignore=shutil.ignore_patterns("__pycache__"))
        if dbb.schemas_dir(copy) is None:  # the schemas beside the source tree's python directory
            shutil.copytree(dbb.schemas_dir(pkg), os.path.join(tmp, "schemas"))
        want = dbb.content_digest(copy)
        check(want == dbb.content_digest(pkg), "the same code, elsewhere: the same digest")

        def edit(rel, old, new):
            path = (
                os.path.join(copy, *rel.split("/"))
                if not rel.startswith("schemas/")
                else os.path.join(dbb.schemas_dir(copy), rel.split("/", 1)[1])
            )
            text = Path(path).read_text(encoding="utf-8")
            assert old in text, (rel, old)
            Path(path).write_text(text.replace(old, new, 1), encoding="utf-8")

        edit("engine.py", "def merge_report(", "# a comment, and nothing else\ndef merge_report(")
        edit("engine.py", '"""Cross-process checks:', '"""Checks across processes:')
        edit("cli.py", "def cmd_db(a) -> int:", "def cmd_db(a) -> int:\n    a.jobs = a.jobs or None")
        edit("birdeye/report.py", "import ", "import os as _os\nimport ")
        check(
            dbb.content_digest(copy) == want,
            "a comment or a docstring in the engine, and code in the command line or birdeye's report: the same digest",
        )
        edit("engine.py", "def merge_report(", "MERGE = 1\ndef merge_report(")
        changed = dbb.content_digest(copy)
        check(changed != want, "code in the engine: another digest")
        edit("schemas/serving.json", '"version": 1', '"version": 2')
        check(dbb.content_digest(copy) != changed, "a workload schema: another digest")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_sql(run_dir, other):
    """``other``: a second source, one that is not a ruppell run."""
    t, _ = db.load(run_dir)
    con = db.connect(run_dir, quiet=True)
    k = t.kind == 0
    n, s = con.execute("SELECT count(*), sum(dur_ns) FROM kernels").fetchall()[0]
    check(n == int(k.sum()) and s == int((t.end - t.start)[k].sum()), f"kernels: count and time ({n}, {s})")
    rows = con.execute("SELECT name, count(*) FROM kernels WHERE rank = 0 GROUP BY name ORDER BY name").fetchall()
    exp = {}
    for i in np.nonzero(k & (t.rank == 0))[0].tolist():
        exp[t.names[t.name[i]]] = exp.get(t.names[t.name[i]], 0) + 1
    check(dict(rows) == exp, "kernels by name on rank 0")
    ns = con.execute("SELECT count(*), min(period_ns) FROM steps").fetchall()[0]
    check(ns[0] == len(t.steps["step"]) and ns[1] == int((t.steps["end"] - t.steps["start"]).min()), f"steps {ns}")
    con.close()
    w = db.connect(run_dir, steps=(1, 3), quiet=True)
    n = w.execute("SELECT count(*) FROM activities").fetchall()[0][0]
    ns = w.execute("SELECT count(*) FROM steps").fetchall()[0][0]
    check(n == int(((t.step >= 1) & (t.step <= 3)).sum()) and ns == 6, f"the steps window ({n} rows, {ns} steps)")
    w.close()
    tw, cut = db.load(run_dir, steps=(1, 3))
    check(cut and len(tw) == n and len(tw.steps["step"]) == 6, "load cuts the window in SQL")
    m = db.connect(run_dir, other, names=["run", "ns"], quiet=True)
    a = m.execute(
        "SELECT (SELECT count(*) FROM run.kernels), (SELECT count(*) FROM ns.kernels), "
        "(SELECT count(*) FROM ns.copies), (SELECT count(*) FROM sources)"
    ).fetchall()[0]
    tn, _ = db.load(other)
    check(a == (int(k.sum()), int((tn.kind == 0).sum()), int((tn.kind != 0).sum()), 2), f"two sources {a}")
    m.close()
    # the database file is a source of its own: used as it is, never rebuilt
    p = db.db_path(run_dir)
    mt = os.stat(p).st_mtime_ns
    c2 = db.connect(p, quiet=True)
    n2 = c2.execute("SELECT count(*) FROM kernels").fetchall()[0][0]
    c2.close()
    from ruppell.birdeye import run as birdeye_run

    with tempfile.TemporaryDirectory() as out:
        r2 = birdeye_run(p, out=out)
    check(
        n2 == int(k.sum())
        and r2["summary"]["kernels"] == int((k & (t.rank == 0)).sum())
        and os.stat(p).st_mtime_ns == mt,
        f"a .duckdb file as the source ({n2} kernels)",
    )
    buf = io.StringIO()
    db.run_sql(
        [run_dir], "SELECT rank, count(*) AS n FROM kernels GROUP BY rank ORDER BY rank", out_format="csv", out=buf
    )
    check(buf.getvalue().splitlines()[0] == "rank,n" and len(buf.getvalue().splitlines()) == 3, "sql as CSV")
    env = dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "python"))
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruppell",
            "sql",
            run_dir,
            "-e",
            "SELECT count(*) AS n FROM kernels",
            "--out-format",
            "json",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    check(
        r.returncode == 0 and json.loads(r.stdout) == [{"n": int(k.sum())}],
        f"ruppell sql CLI {r.stdout} {r.stderr[-300:]}",
    )
    r = subprocess.run([sys.executable, "-m", "ruppell", "db", run_dir], capture_output=True, text=True, env=env)
    out = json.loads(r.stdout) if r.returncode == 0 else {}
    check(
        out.get("built_now") is False and out.get("rows", {}).get("activities") == len(t),
        f"ruppell db CLI {r.stderr[-300:]}",
    )


def test_schema2(srcs, tmp):
    """Schema 2: a ruppell run's API calls, CPU ops, ranges and clock pairs as
    tables, and the activities' launch columns, each against the records and the engine."""
    import struct

    from ruppell.engine import Analysis, Proc, process_dirs

    # a two-rank ROCm run, with ranges added to one rank
    run = os.path.join(tmp, "s2")
    shutil.copytree(srcs["ruppell run, two ranks"], run, ignore=shutil.ignore_patterns("*.duckdb*", "birdeye"))
    p0dir = os.path.join(run, "host-100")
    R = struct.Struct("<6Q4I")  # ruppell_range_rec
    pr = Proc(p0dir)
    t0 = int(pr.d["start"].min())
    with open(os.path.join(p0dir, "ranges.tsv"), "w") as f:
        f.write("1\troctx\tstep\n2\tmy.domain\tfc\n")
    with open(os.path.join(p0dir, "ranges.bin"), "wb") as f:
        f.write(R.pack(t0, t0 + 500, 11, 11, 1, 0, 1, 0, 0, 0) + R.pack(t0 + 10, t0 + 20, 11, 11, 2, 0, 1, 1, 0, 0))
    con = db.connect(run, quiet=True)
    for d in process_dirs(run):
        a = Analysis(Proc(d))
        p = a.proc
        if not len(p.d):
            continue
        ri = [r[0] for r in con.execute("SELECT rank FROM ranks WHERE process = ?", [p.name]).fetchall()]
        if not ri:
            continue
        ri = ri[0]
        work = np.nonzero(~a.is_marker)[0]
        api = con.execute(f"SELECT count(*), sum(corr), sum(start_ns) FROM api WHERE rank = {ri}").fetchall()[0]
        check(
            api == (len(p.api), int(p.api["corr"].astype(np.int64).sum()), int(p.api["start"].astype(np.int64).sum())),
            f"{p.name}: every API call, ids and times ({api[0]})",
        )
        k = con.execute(
            f"SELECT corr, dispatch_id, graph, replay, node, grid_x, block_x FROM activities "
            f"WHERE rank = {ri} AND kind = 0 ORDER BY seq"
        ).fetchnumpy()
        check(
            np.array_equal(k["corr"], p.d["corr"][work].astype(np.int64))
            and np.array_equal(k["dispatch_id"], p.d["dispatch_id"][work].astype(np.int64))
            and np.array_equal(k["graph"], a.graph[work])
            and np.array_equal(k["replay"], a.replay[work])
            and np.array_equal(k["node"], a.node[work])
            and np.array_equal(k["grid_x"], p.d["gx"][work].astype(np.int32))
            and np.array_equal(k["block_x"], p.d["wx"][work].astype(np.int32)),
            f"{p.name}: kernels' launch columns equal the records and the graph join",
        )
        nc = con.execute(f"SELECT count(*) FROM clock WHERE rank = {ri}").fetchall()[0][0]
        check(nc == len(p.clock), f"{p.name}: clock pairs ({nc})")
        ng = con.execute(f"SELECT count(*), count(*) FILTER (WHERE joined) FROM graphs WHERE rank = {ri}").fetchall()[0]
        check(ng == (len(a.graphs), sum(1 for g in a.graphs if g.get("joined"))), f"{p.name}: graphs {ng}")
        n_join = con.execute(
            f"SELECT count(*) FROM kernels k JOIN api x ON x.rank = k.rank AND x.corr = k.corr "
            f"WHERE k.rank = {ri} AND k.launch = 'eager'"
        ).fetchall()[0][0]
        eager = int((~a.is_replayed[work]).sum()) if hasattr(a, "is_replayed") else n_join
        check(n_join == eager, f"{p.name}: each eager kernel joins its launching call by corr ({n_join})")
    rr = con.execute("SELECT text, domain, kind, depth, dur_ns FROM ranges ORDER BY start_ns").fetchall()
    check(rr == [("step", "roctx", 1, 0, 500), ("fc", "my.domain", 1, 1, 10)], f"ranges with their names {rr}")
    names = {r[0] for r in con.execute("SELECT DISTINCT name FROM api").fetchall()}
    check(None not in names and len(names) >= 1, f"API calls named ({sorted(names)[:3]})")
    con.close()
    # the window: API calls inside the window's steps' GPU span, per rank
    full = db.connect(run, quiet=True)
    want = full.execute(
        "SELECT count(*) FROM api x JOIN (SELECT rank, min(start_ns) lo, max(end_ns) hi FROM steps "
        "WHERE step BETWEEN 1 AND 3 GROUP BY rank) w ON w.rank = x.rank "
        "AND x.start_ns BETWEEN w.lo AND w.hi"
    ).fetchall()[0][0]
    full.close()
    w = db.connect(run, steps=(1, 3), quiet=True)
    got = w.execute("SELECT count(*) FROM api").fetchall()[0][0]
    w.close()
    check(got == want and got > 0, f"the steps window's API calls ({got})")


def test_islands():
    """The ranks' busy stretches (``_isl``, which ``Ctx2.with_idle`` builds) and the idle gaps (``_gaps``, which
    the rule gpu_gaps builds), on hand-made ranks, against stretches, gaps and idle times written by hand.
    Times are in ms here, and in ns in the tables. The ranks: intervals that touch, two identical rows, a
    zero-length row alone and one at a stretch's end, an interval inside another, records-off intervals among
    the activities; a rank with records-off intervals alone; a rank with nothing; and a rank whose rows are
    inserted out of order under one long row."""
    from types import SimpleNamespace

    import duckdb

    from ruppell.db import rules

    ms = 1_000_000
    con = duckdb.connect()
    con.execute("CREATE TABLE activities (rank INTEGER, start_ns BIGINT, end_ns BIGINT)")
    con.execute("CREATE TABLE _rec_off (rank BIGINT, lo BIGINT, hi BIGINT)")
    acts = {
        0: [
            (0, 10),
            (10, 20),  # touch: one stretch
            (30, 40),
            (30, 40),  # two identical rows
            (50, 50),  # a zero-length row, alone
            (60, 100),
            (70, 80),  # one inside another
            (100, 100),  # a zero-length row at a stretch's end
            (200, 210),
            (205, 260),
            (259, 300),
            (1000, 1001),
        ],
        3: [(1500, 1500), (500, 600), (1000, 1200), (10, 20), (0, 1000)],
    }
    off = {
        0: [(300, 400), (2000, 2500)],  # one touches the activities' end, one stands apart
        1: [(5, 50), (50, 70), (900, 950)],
    }  # a rank whose kernel records were off throughout
    con.executemany(
        "INSERT INTO activities VALUES (?, ?, ?)", [(r, a * ms, b * ms) for r, v in acts.items() for a, b in v]
    )
    con.executemany(
        "INSERT INTO _rec_off VALUES (?, ?, ?)", [(r, a * ms, b * ms) for r, v in off.items() for a, b in v]
    )
    # the tables gpu_gaps reads after its gaps: empty, so the rule returns once _gaps is made
    con.execute("CREATE TABLE _serve (rank BIGINT, lo BIGINT, hi BIGINT)")
    con.execute("CREATE TABLE _eng (rank BIGINT, step BIGINT, kind VARCHAR, s0 BIGINT, s1 BIGINT)")
    c = rules.Ctx2.__new__(rules.Ctx2)
    c.s = SimpleNamespace(con=con, q=lambda sql: con.execute(sql).fetchall())
    c._islands = False
    c.off_ns = {}

    # (rank, start, end, the busy time before the stretch)
    stretches = [
        (0, 0, 20, 0),
        (0, 30, 40, 20),
        (0, 50, 50, 30),
        (0, 60, 100, 30),
        (0, 200, 400, 70),
        (0, 1000, 1001, 270),
        (0, 2000, 2500, 271),
        (1, 5, 70, 0),
        (1, 900, 950, 65),
        (3, 0, 1200, 0),
        (3, 1500, 1500, 1200),
    ]
    # calls (rank, start, end) and the part of each with nothing on its rank's GPU
    calls = [
        (0, 15, 35, 10),  # over the end of one stretch and the start of the next
        (0, 100, 200, 100),  # between two stretches, touching both
        (0, 250, 1001, 600),  # from inside a stretch to the end of a later one
        (0, 45, 55, 10),  # over a zero-length stretch
        (0, 2600, 2700, 100),  # after the last stretch
        (1, 0, 5, 5),  # before the first
        (1, 60, 910, 830),
        (2, 0, 10, 10),  # a rank with no stretch
        (3, 100, 1600, 400),
    ]  # over the long row's end and a zero-length stretch
    con.execute("CREATE TABLE _calls (rank BIGINT, start_ns BIGINT, end_ns BIGINT, d BIGINT)")
    con.executemany(
        "INSERT INTO _calls VALUES (?, ?, ?, ?)", [(r, a * ms, b * ms, (b - a) * ms) for r, a, b, _ in calls]
    )
    idle = con.execute(
        f"SELECT rank, start_ns, end_ns, idle FROM ({c.with_idle('SELECT * FROM _calls')}) ORDER BY rank, start_ns"
    ).fetchall()
    got = con.execute("SELECT rank, s, e, cum FROM _isl ORDER BY rank, s").fetchall()
    check(
        c._islands and got == [(r, a * ms, b * ms, u * ms) for r, a, b, u in stretches],
        f"rules: the ranks' busy stretches are the ones written by hand: touching intervals one stretch, identical "
        f"rows one, a zero-length row its own, a records-off interval joined to the stretch it touches "
        f"({[(r, a // ms, b // ms, u // ms) for r, a, b, u in got]})",
    )
    check(
        idle == sorted((r, a * ms, b * ms, i * ms) for r, a, b, i in calls),
        f"rules: a call's idle part is its time outside its rank's stretches, as written by hand "
        f"({[(r, a // ms, b // ms, i // ms) for r, a, b, i in idle]})",
    )

    # (rank, start, end): a zero-length stretch ends one gap and starts the next
    gaps = [
        (0, 20, 30),
        (0, 40, 50),
        (0, 50, 60),
        (0, 100, 200),
        (0, 400, 1000),
        (0, 1001, 2000),
        (1, 70, 900),
        (3, 1200, 1500),
    ]
    same, seen = True, []
    for gap_ms in (10, 11, 601):  # a gap of exactly the threshold counts
        c.th = {"gap_ms": gap_ms}
        r = rules._gpu_gaps(c)
        g = con.execute("SELECT rank, gs, ge FROM _gaps ORDER BY rank, gs").fetchall()
        want = [(k, a * ms, b * ms) for k, a, b in gaps if b - a >= gap_ms]
        same &= g == want and r == {"fired": False, "findings": [], "advice": ""}
        seen.append(len(g))
    check(
        same and seen == [8, 5, 2],
        f"rules: the idle gaps are the ones written by hand at three thresholds, the first equal to a gap's length "
        f"({seen} gaps)",
    )


def test_old_duckdb_warning():
    """A DuckDB older than 2.0 is warned about once, in red on a terminal, and not from a worker."""
    import io

    from ruppell.db import builder

    check(
        builder.old_duckdb_warning("1.4.5") is not None
        and "pip install 'duckdb>=2.0'" in builder.old_duckdb_warning("1.4.5")
        and builder.old_duckdb_warning("0.10.2") is not None,
        "DuckDB 1.4.5 and 0.10.2: a warning, with the upgrade command",
    )
    check(
        all(builder.old_duckdb_warning(v) is None for v in ("2.0.0", "2.1.0.dev12", "3.0.0", "", "unknown")),
        "DuckDB 2.0 and later, or a version that does not parse: none",
    )

    class Tty(io.StringIO):
        def isatty(self):
            return True

    saved = builder._WARNED_OLD_DUCKDB, os.environ.pop("NO_COLOR", None), os.environ.pop("FORCE_COLOR", None)
    try:
        builder._WARNED_OLD_DUCKDB = False
        tty = Tty()
        check(
            builder.warn_old_duckdb("1.4.5", tty)
            and tty.getvalue().startswith("\033[1;31m[WARNING]\033[0m DuckDB 1.4.5"),
            "on a terminal: a red [WARNING]",
        )
        again = Tty()
        check(not builder.warn_old_duckdb("1.4.5", again) and again.getvalue() == "", "once per process")
        builder._WARNED_OLD_DUCKDB = False
        plain = io.StringIO()
        check(
            builder.warn_old_duckdb("1.4.5", plain) and plain.getvalue().startswith("[WARNING] DuckDB 1.4.5"),
            "not a terminal (a log file): [WARNING], without colour codes",
        )
        builder._WARNED_OLD_DUCKDB = False
        os.environ["NO_COLOR"] = "1"
        nc = Tty()
        check(
            builder.warn_old_duckdb("1.4.5", nc) and nc.getvalue().startswith("[WARNING]"),
            "NO_COLOR: plain on a terminal too",
        )
        del os.environ["NO_COLOR"]
        builder._WARNED_OLD_DUCKDB = False
        os.environ["FORCE_COLOR"] = "1"
        fc = io.StringIO()
        check(
            builder.warn_old_duckdb("1.4.5", fc) and fc.getvalue().startswith("\033[1;31m"),
            "FORCE_COLOR: red in a log too",
        )
        del os.environ["FORCE_COLOR"]
        builder._WARNED_OLD_DUCKDB = False
        ok = io.StringIO()
        check(not builder.warn_old_duckdb("2.0.0", ok) and ok.getvalue() == "", "DuckDB 2.0: nothing printed")
    finally:
        builder._WARNED_OLD_DUCKDB = saved[0]
        for k, v in (("NO_COLOR", saved[1]), ("FORCE_COLOR", saved[2])):
            if v is not None:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)


def test_limits(run):
    """DuckDB's threads and memory limit can be set, a command says what it runs with and how to change it, and
    the default number of workers says why it is fewer than the processes."""
    import contextlib
    import io

    import duckdb

    from ruppell.db import builder
    from ruppell.refusal import Refusal

    saved = {k: os.environ.pop(k, None) for k in ("RUPPELL_DB_THREADS", "RUPPELL_DB_MEMORY", "RUPPELL_DB_JOBS")}
    said = builder._SAID_LIMITS
    try:
        builder._SAID_LIMITS = False
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            got = builder.limits(duckdb.connect())
            builder.limits(duckdb.connect())
        line = err.getvalue()
        check(
            line.count("\n") == 1
            and f"on {got['threads']} threads" in line
            and got["memory_limit"] in line
            and "--threads N and --memory 64GB" in line
            and "RUPPELL_DB_THREADS, RUPPELL_DB_MEMORY" in line,
            f"a database command says once what DuckDB runs with and how to change it ({line.strip()[:70]}...)",
        )
        os.environ.update(RUPPELL_DB_THREADS="2", RUPPELL_DB_MEMORY="3GB")
        con = duckdb.connect()
        got = builder.limits(con, quiet=True)
        mem_bytes = con.execute("SELECT value FROM duckdb_settings() WHERE name = 'memory_limit'").fetchall()[0][0]
        check(
            got["threads"] == "2" and mem_bytes.startswith("2.7") and "GiB" in mem_bytes,
            f"RUPPELL_DB_THREADS and RUPPELL_DB_MEMORY set them (2 threads, {mem_bytes})",
        )
        for k, v, text in (
            ("RUPPELL_DB_THREADS", "many", "want a number of threads"),
            ("RUPPELL_DB_THREADS", "0", "want a number of threads"),
            ("RUPPELL_DB_MEMORY", "lots", "want a size DuckDB reads"),
        ):
            os.environ.update(RUPPELL_DB_THREADS="2", RUPPELL_DB_MEMORY="3GB")
            os.environ[k] = v
            try:
                builder.limits(duckdb.connect(), quiet=True)
                refused = ""
            except Refusal as e:
                refused = str(e)
            check(f"{k}={v}" in refused and text in refused, f"{k}={v} is refused, with what it wants")
        os.environ.pop("RUPPELL_DB_THREADS"), os.environ.pop("RUPPELL_DB_MEMORY")
        # a memory limit alone: the threads follow it, since each needs memory of its own
        os.environ["RUPPELL_DB_MEMORY"] = "1GB"
        builder._SAID_LIMITS = False
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            got = builder.limits(duckdb.connect())
        cores = os.cpu_count() or 1
        check(
            got["threads"] == "1" and ("lowered from" in err.getvalue()) == (cores > 1),
            f"a memory limit of 1 GB alone: 1 thread, and the line says it was lowered ({err.getvalue().strip()[:90]}...)",
        )
        check(
            builder._size("3.7 GiB") == int(3.7 * 2**30)
            and builder._size("500.0 MiB") == 500 << 20
            and builder._size("nonsense") is None,
            "DuckDB's sizes are read",
        )
        os.environ.pop("RUPPELL_DB_MEMORY")

        p = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruppell",
                "sql",
                run,
                "--threads",
                "1",
                "--memory",
                "2GB",
                "-e",
                "SELECT current_setting('threads') AS t",
            ],
            env={**os.environ, "PYTHONPATH": os.path.abspath(os.path.join(HERE, "..", "python"))},
            capture_output=True,
            text=True,
            timeout=300,
        )
        check(
            p.returncode == 0 and "on 1 thread with" in p.stderr and "1.8 GiB" in p.stderr,
            f"`ruppell sql --threads 1 --memory 2GB` runs with them and says so ({p.stderr.strip()[-90:]})",
        )

        from ruppell.engine import process_dirs

        dirs = process_dirs(run)
        jobs, why = builder.jobs_plan(dirs)
        check(
            jobs == len(dirs) and why is None and builder.default_jobs(dirs) == jobs,
            "a small run: a worker per process, and nothing to say",
        )
        factor = builder.WORKER_MEMORY_FACTOR
        try:
            builder.WORKER_MEMORY_FACTOR = 10**9  # as if a worker needed far more than the machine has
            jobs, why = builder.jobs_plan(dirs)
        finally:
            builder.WORKER_MEMORY_FACTOR = factor
        check(
            jobs == 1
            and why
            and f"1 of {len(dirs)} workers at once" in why
            and "of memory free" in why
            and "--jobs N (or RUPPELL_DB_JOBS)" in why,
            "short of memory: fewer workers, with why and how to change it",
        )
        os.environ["RUPPELL_DB_JOBS"] = "1"
        check(builder.jobs_plan(dirs) == (1, None), "RUPPELL_DB_JOBS sets it, with nothing to say")
    finally:
        builder._SAID_LIMITS = said
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)


def main():
    tmp = tempfile.mkdtemp(prefix="ruppell_db_")
    try:
        srcs = sources(tmp)
        test_round_trip(srcs)
        test_workers(srcs["ruppell run, two ranks"])
        test_sliced_build(srcs["ruppell run, two ranks"], tmp)
        test_parts(srcs["ruppell run, two ranks"], tmp)
        test_counters(srcs["ruppell run, two ranks"], tmp)
        test_rebuilds(srcs["ruppell run, two ranks"], tmp)
        test_content_key()
        test_sql(srcs["ruppell run, two ranks"], srcs["rocprofv3 kernel trace"])
        test_schema2(srcs, tmp)
        test_all_steps(srcs, tmp)
        test_step_kind(srcs, tmp)
        test_rocpd(srcs["rocprofv3 database (rocpd)"])
        test_witness_rocpd(tmp)
        test_witness_sql(srcs, tmp)
        test_rules(srcs, tmp)
        test_islands()
        test_old_duckdb_warning()
        test_limits(srcs["ruppell run, two ranks"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"ruppell db offline: {len(PASSED)} checks passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
