# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the viewer's index and server (no GPU, no browser).

    PYTHONPATH=python python3 tests/test_view.py

Builds a synthetic multi-rank run (ruppell/view/synth.py: ROCm records with
captured graphs, eager prefill and mixed steps, a drafter on a side queue, CPU ops,
and host stalls on one rank at a time), indexes it, and checks against what
the generator put in: every kernel indexed once with its step; each stalled
step shows the host block on the stalled rank and the same time as
collective wait on every other rank; tiles are raw slices when few and
level-of-detail buckets whose busy time matches the slices' when many; the
C++ bucketing equals the numpy reference; analysis over a range counts only
the time inside it; the HTTP endpoints answer. Index version 2: every
collective kernel carries its call and every kernel its NVTX range, copies
are counted per step, the findings and stragglers name the stalled ranks,
and Events, Ranks, Stats (birdeye) and Run answer for them. The CPU op tree:
a replayed GEMM's details give its op's inputs (dims, strides) and both ops it
was captured under, an eager GEMM's only its op, and a norm op its epsilon; an
attention kernel launched in a vLLM eager break's replay, the op the break was
captured in (synth: unified_attention_with_output around each attention node).

The screens themselves: tests/viewers/view_shots.mjs.
"""

import json
import os
import re
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from ruppell.view import index as vindex, native, synth
from ruppell.view.server import Run, Handler
from ruppell.view.server_compare import _module_rows

RANKS, STEPS = 3, 120


def check_index(run_dir):
    ix = vindex.build(run_dir, log=lambda *_: None)
    run = Run(run_dir)
    with open(os.path.join(run_dir, "run.json")) as f:
        stalled = {int(k): v for k, v in json.load(f)["stalled_steps"].items()}
    assert len(run.procs) == RANKS, len(run.procs)
    for p in run.procs.values():
        st = np.asarray(p.cols["k_step"])
        assert len(st) and (st >= 0).all(), "a kernel outside every step"
        assert (np.asarray(p.cols["k_end"]) >= np.asarray(p.cols["k_start"])).all()
    by_rank = {p["rank"]: p["dir"] for p in ix["processes"]}
    steps = {s["step"]: s for s in run.index["steps"]}
    checked = 0
    for sid, (rank, ns) in stalled.items():
        if sid not in steps:
            continue
        s = steps[sid]
        blocks = s["host_blocks"].get(by_rank[rank]) or []
        assert any(abs(b["ms"] - ns / 1e6) < 0.2 for b in blocks), (sid, rank, ns, blocks)
        for r, d in by_rank.items():
            w = s["comm_wait_ns"][d]
            if r == rank:
                assert w < 1e6, (sid, r, w)
            else:
                assert abs(w - ns) < 1e6, (sid, r, w, ns)
        checked += 1
    assert checked >= 5, checked
    return run, stalled, steps


def busy_in(s, e, t0, t1):
    return int(np.clip(np.minimum(e, t1) - np.maximum(s, t0), 0, None).sum())


def check_tiles(run, stalled, steps):
    pn = next(iter(run.procs))
    p = run.procs[pn]
    t = next(i for i, tr in enumerate(p.meta["tracks"]) if tr["kind"] == "gpu" and tr["compute"])
    tr = p.meta["tracks"][t]
    s = np.asarray(p.cols["k_start"][tr["lo"] : tr["hi"]]).astype(np.int64) - run.T0
    e = np.asarray(p.cols["k_end"][tr["lo"] : tr["hi"]]).astype(np.int64) - run.T0
    # whole run: buckets, busy matching the slices (one stream: they do not overlap)
    T1 = run.index["t1"]
    lod = run.tile(pn, t, 0, T1, 500)
    assert lod["mode"] == "lod"
    width = T1 / 500
    got = sum(lod["busy"]) / 100 * width
    want = busy_in(s, e, 0, T1)
    assert abs(got - want) / want < 0.01, (got, want)
    assert len(lod["long"]["i"]) > 0
    # one decode step: raw slices, exactly the kernels that overlap it
    sid = next(k for k, v in steps.items() if v["kind"] == "decode" and k not in stalled)
    a, b = steps[sid]["start"], steps[sid]["start"] + steps[sid]["period_ns"]
    raw = run.tile(pn, t, a, b, 1500)
    assert raw["mode"] == "raw"
    assert len(raw["s"]) == int(((s < b) & (e > a)).sum()), (len(raw["s"]), int(((s < b) & (e > a)).sum()))
    # a stalled step on a waiting rank: the collective is flagged
    sid, (rank, ns) = next((k, v) for k, v in stalled.items() if k in steps)
    waiting = next(d["dir"] for d in run.index["processes"] if d["rank"] != rank)
    a, b = steps[sid]["start"], steps[sid]["start"] + steps[sid]["period_ns"]
    q = run.procs[waiting]
    tq = next(i for i, tr in enumerate(q.meta["tracks"]) if tr["kind"] == "gpu" and tr["compute"])
    raw = run.tile(waiting, tq, a, b, 1500)
    assert raw["mode"] == "raw" and sum(raw["w"]) >= 1, raw["mode"]
    i = raw["i"][raw["w"].index(1)]
    d = run.slice(waiting, "k", i)
    assert d["category"] == "comm" and abs(d["wait_ns"] - ns) < 1e6, d
    peers = run.peers(waiting, i)
    assert len(peers) == RANKS and min(x["wait_ns"] for x in peers) < 1e6
    # analysis over a range inside that collective: no more than the range per kernel stream
    mid = (d["start"] + d["end"]) // 2
    an = run.analysis({"group": "category", "t0": mid - 10_000_000, "t1": mid + 10_000_000, "procs": [waiting]})
    rows = an["processes"][waiting]["rows"]
    comm = next(r for r in rows if r["key"] == "comm")
    assert comm["ns"] <= 20_000_000 and comm["wait_ns"] <= comm["ns"], comm
    return s, e


def check_native(s, e):
    cats = np.zeros(len(s), np.uint8)
    md = int((e - s).max())
    s64, e64 = (s + 10**18).astype(np.uint64), (e + 10**18).astype(np.uint64)
    t0, t1 = int(s64[len(s) // 3]), int(e64[2 * len(s) // 3])
    ref = native.bucketize(native.Slices(s64, e64, cats, md), t0, t1, 777, force_numpy=True)
    if not native.native():
        print("native: library not built, numpy reference only (runtime/build_view.sh)")
        return
    got = native.bucketize(native.Slices(s64, e64, cats, md), t0, t1, 777)
    for a, b in zip(ref, got):
        assert np.allclose(a, b), "C++ bucketing differs from numpy"


def check_http(run_dir):
    from http.server import ThreadingHTTPServer

    Handler.run = Run(run_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        ix = json.load(urllib.request.urlopen(base + "/api/index"))
        assert ix["t0"] == 0 and ix["origin_ns"] > 0 and len(ix["metas"]) == RANKS
        assert ix["thresholds"] == vindex.thresholds(), "the page gets the thresholds its texts say"
        for path in ("/", "/app.js", "/drawer.js", "/style.css"):
            assert urllib.request.urlopen(base + path).status == 200, path
        req = urllib.request.Request(
            base + "/api/analysis",
            data=json.dumps({"group": "module"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        an = json.load(urllib.request.urlopen(req))
        assert len(an["processes"]) == RANKS
        check_http_v2(base)
    finally:
        srv.shutdown()


def check_refusal():
    """Collectives are paired by order within a step only when every rank ran
    as many: step 1 below has one more on rank b, so it gets no wait."""
    comm = vindex.CATEGORIES.index("comm")

    class P:
        def __init__(self, name, steps, durs, names=None):
            self.name = name
            n = len(steps)
            st = np.arange(n, dtype=np.uint64) * 1000
            self.cols = {
                "k_start": st,
                "k_end": st + np.array(durs, np.uint64),
                "k_step": np.array(steps, np.int64),
                "k_cat": np.full(n, comm, np.uint8),
            }
            if names is not None:  # each kernel's name, as the index holds them: ids into the process's names
                self.knames = sorted(set(names))
                self.kid_list = list(range(len(self.knames)))
                self.cols["k_name"] = np.array([self.knames.index(x) for x in names], np.int64)

    a = P("a", [0, 0, 1], [10, 20, 30])
    b = P("b", [0, 0, 1, 1], [15, 20, 300, 5])
    waits, refused, strag, worst = vindex._comm_waits([a, b])
    assert list(refused) == [1] and refused[1] == {"a": 1, "b": 2}, refused
    assert waits["a"].tolist() == [0, 0, 0] and waits["b"].tolist() == [5, 0, 0, 0], waits
    # waits of 5 ns are below the stragglers' threshold, and a refused step counts for nothing
    assert strag["a"]["last"] == 0 and strag["b"]["last"] == 0 and strag["b"]["spent_ns"] == 5 and not worst, (
        strag,
        worst,
    )
    # as many collectives, and not the same ones in order: no match either (birdeye's alignment, the rule's)
    c = P("c", [0, 0, 1, 1], [10, 20, 30, 40], names=["all_reduce", "all_gather", "all_reduce", "all_gather"])
    d = P("d", [0, 0, 1, 1], [15, 20, 35, 40], names=["all_reduce", "all_gather", "all_gather", "all_reduce"])
    waits, refused, strag, worst = vindex._comm_waits([c, d])
    assert list(refused) == [1] and refused[1] == {"c": 2, "d": 2}, refused
    assert waits["c"].tolist() == [0, 0, 0, 0] and waits["d"].tolist() == [5, 0, 0, 0], waits
    by_step = vindex.coll_by_step([c, d], waits, refused)
    assert by_step == {0: (65, 5)}, by_step  # the matched step's collectives' time and wait, both ranks
    # a start-up step's id starts at 2**40: its collectives are matched with its own, never with those of the
    # engine step that shares its low bits (step 6 and step 2**40 + 6)
    up = (1 << 40) + 6
    e = P("e", [6, up], [100, 7])
    f = P("f", [6, up], [100, 9])
    waits, refused, strag, worst = vindex._comm_waits([e, f])
    assert not refused and waits["e"].tolist() == [0, 0] and waits["f"].tolist() == [0, 2], waits
    assert vindex.coll_by_step([e, f], waits, refused) == {6: (200, 0), up: (16, 2)}


def check_rules_agree(run, d):
    """The page's findings and the report's rules judge collective waits and short kernels by one test each: on
    the synthetic run, a kind of engine step has the same figures and the same verdict in both."""
    from ruppell.db import rules
    from ruppell.refusal import Refusal

    try:
        res = {
            r["id"]: r
            for r in rules.run(d, only=["collective_wait", "short_kernels", "rank_skew", "small_gemm"])["rules"]
        }
    except (Refusal, ImportError) as e:
        print(f"rules against findings: skipped ({str(e)[:80]})")
        return
    fs = {f["id"]: f for f in run.index["findings"]}
    cw = res["collective_wait"]
    assert not cw.get("skipped"), cw
    rk = {f["kind"]: f for f in cw["findings"] if f.get("kind") is not None}
    vk = {k["kind"]: k for k in fs["comm_wait"]["kinds"]}
    assert rk and set(rk) == set(vk), (sorted(rk), sorted(vk))
    for k in rk:
        assert abs(rk[k]["value"] - vk[k]["share"]) < 1e-4 and abs(rk[k]["of_aligned"] - vk[k]["of_aligned"]) < 1e-4, (
            rk[k],
            vk[k],
        )
        assert rk[k]["fired"] == vk[k]["fired"] == rules.wait_kind(vk[k]["share"], vk[k]["of_aligned"]), (rk[k], vk[k])
    outside = [f for f in cw["findings"] if f.get("kind") is None]
    assert all(f["fired"] is False for f in outside), outside
    assert cw["fired"] == any(f["fired"] for f in rk.values()), cw
    assert abs(sum(k["of_aligned"] for k in vk.values()) - 1) < 1e-9
    # short kernels: the first rank's kinds
    first = run.index["processes"][0]["label"]
    sk = {f["kind"]: f for f in res["short_kernels"]["findings"] if first.startswith(f["rank"])}
    if "short_kernels" in fs:
        for k in fs["short_kernels"]["kinds"]:
            assert abs(sk[k["kind"]]["value"] - k["time_share"]) < 1e-4 and sk[k["kind"]]["fired"] == k["fired"], (
                sk,
                k,
            )
    # rank skew: the kernels that are not collectives, a kind at a time, over the steps every rank has
    rs = res["rank_skew"]
    t_skew_floor = rules.THRESHOLDS["skew_of_engine"]
    assert not rs.get("skipped"), rs
    rsk = {f["kind"]: f for f in rs["findings"]}
    table = [
        s
        for s in run.index["steps"]
        if s.get("phase") in ("engine", None)
        and not s.get("untimed")
        and len(s["work_ns"]) == len(run.index["processes"])
    ]
    want = {}
    for s in table:
        e = want.setdefault(s["kind"], [0, 0, 0])
        e[0], e[1], e[2] = e[0] + 1, e[1] + (s["skew"] >= vindex.SKEW), e[2] + sum(s["work_ns"].values())
    tot = sum(e[2] for e in want.values())
    assert set(rsk) == set(want), (sorted(rsk), sorted(want))
    for k, (n, over, ns) in want.items():
        assert (rsk[k]["steps"], rsk[k]["over"]) == (n, over) and abs(rsk[k]["of_engine"] - ns / tot) < 1e-4, (
            k,
            rsk[k],
            n,
            over,
        )
        assert rsk[k]["fired"] == rules.skew_kind(over / n, ns / tot), (k, rsk[k])
    assert rs["fired"] == any(f["fired"] for f in rsk.values())
    # the same with the threshold at the steps' median skew, so that steps are over it: the rule's count, its
    # verdict, its largest steps, against the step table cut there
    # the table's skew is rounded to four digits, the rule's is not: the threshold goes between two of the
    # table's values that are far enough apart, near the median, so that no step is on it
    sv = sorted(s["skew"] for s in table)
    at = min((i for i in range(1, len(sv)) if sv[i] - sv[i - 1] >= 3e-4), key=lambda i: abs(i - len(sv) // 2))
    cut = (sv[at - 1] + sv[at]) / 2
    low = {r["id"]: r for r in rules.run(d, only=["rank_skew"], skew=cut, skew_steps=0.25)["rules"]}["rank_skew"]
    lowk = {f["kind"]: f for f in low["findings"]}
    cutw = {}
    for s in table:
        e = cutw.setdefault(s["kind"], [0, 0, 0, 0])
        ns = sum(s["work_ns"].values())
        e[0], e[1], e[2], e[3] = e[0] + 1, e[1] + (s["skew"] >= cut), e[2] + ns, e[3] + (ns if s["skew"] >= cut else 0)
    assert 0 < sum(e[1] for e in cutw.values()) < len(table) and set(lowk) == set(cutw), (cut, cutw)
    for k, (n, over, ns, over_ns) in cutw.items():
        assert (lowk[k]["steps"], lowk[k]["over"]) == (n, over) and abs(lowk[k]["over_time"] - over_ns / ns) < 1e-4, (
            k,
            lowk[k],
            n,
            over,
        )
        assert lowk[k]["fired"] == (over / n >= 0.25 and ns / tot >= t_skew_floor), (k, lowk[k])
        assert ("the largest: step " in lowk[k]["detail"]) == (over > 0), lowk[k]["detail"]
    assert low["fired"] and any(f["fired"] for f in lowk.values()), low
    worst = max((s for s in table if s["kind"] == "decode"), key=lambda s: s["skew"])
    assert f"step {worst['step']} {worst['skew']:.1%}" in lowk["decode"]["detail"], (
        worst["step"],
        lowk["decode"]["detail"],
    )
    assert f"{100 * cut:g}% of their mean" in lowk["decode"]["unit"], lowk["decode"]["unit"]
    if "rank_skew" in fs:
        vk = {k["kind"]: k for k in fs["rank_skew"]["kinds"]}
        assert {k: (v["steps"], v["over"], v["fired"]) for k, v in vk.items()} == {
            k: (v["steps"], v["over"], v["fired"]) for k, v in rsk.items()
        }, (vk, rsk)
        assert len(fs["rank_skew"]["occurrences"]) == sum(e[1] for e in want.values())
    else:
        assert not any(e[1] for e in want.values()) and not rs["fired"], want
    # small GEMMs: the finding is the rule's rows for the first rank, an op's calls by shape
    sg = res["small_gemm"]
    assert not sg.get("skipped") and "small_gemm" in fs, (sg.get("skipped"), sorted(fs), run.index["findings_not_run"])
    first_rank = next(f for f in sg["findings"] if first.startswith(f["rank"]))
    gf = fs["small_gemm"]
    assert (
        sum(o["ns"] for o in gf["occurrences"]) == first_rank["small_ns"]
        and len(gf["occurrences"]) == first_rank["shapes"]
    ), (gf, first_rank)
    assert first_rank["work_ns"] > first_rank["small_ns"] > 0 and "collectives left out" in first_rank["unit"], (
        first_rank
    )
    assert abs(gf["share"] - first_rank["value"]) < 1e-4 and gf["fired"] == first_rank["fired"], (
        gf["share"],
        first_rank,
    )
    assert sg["fired"] == any(f["fired"] for f in sg["findings"]) and len(sg["findings"]) == len(run.index["processes"])
    # the rule builds the table of op calls for the calls with a GEMM kernel alone: its rows are the GEMM sheet's
    # as the whole table gives them, on every rank, and the rank's time is every activity's that is no collective
    from ruppell.birdeye import source
    from ruppell.birdeye.analyses import COMM, GEMM_OPS, Ctx, gemm, instances

    src = source(d)
    ctx = Ctx(src)
    for ri in range(len(src.ranks)):
        whole, _ = gemm(ctx, instances(ctx, ri))
        at = {
            k: whole.col(k)
            for k in (
                "name",
                "param: B",
                "param: M",
                "param: N",
                "param: K",
                "param: dtype_A_B",
                "name_count",
                "Kernel Time (µs)_sum",
            )
        }
        want_rows = sorted(
            (
                r[at["name"]],
                r[at["param: B"]],
                r[at["param: M"]],
                r[at["param: N"]],
                r[at["param: K"]],
                r[at["param: dtype_A_B"]],
                r[at["name_count"]],
                int(round(r[at["Kernel Time (µs)_sum"]] * 1000)),
            )
            for r in whole.rows
            if r[at["param: M"]] <= rules.THRESHOLDS["small_m"]
        )
        every_call = src.q("SELECT count(*) FROM _inst")[0][0]
        gemm_ops = [i for i, name in enumerate(src.ops) if name in GEMM_OPS]
        kept = instances(ctx, ri, ops=gemm_ops)
        rows, work, why = rules.small_gemms(ctx, ri)
        got_rows = sorted((r["op"], r["B"], r["M"], r["N"], r["K"], r["dtype"], r["count"], r["ns"]) for r in rows)
        # the partial table is gone afterwards: a reader that does not build it fails
        assert src.q("SELECT count(*) FROM duckdb_tables() WHERE table_name = '_inst'")[0][0] == 0, ri
        assert instances(ctx, ri, ops=[]) == 0, ri  # no such op: no call is built
        assert why is None and got_rows == want_rows and want_rows, (ri, got_rows[:2], want_rows[:2])
        assert 0 < kept < every_call, (ri, kept, every_call)  # fewer calls were built than the rank ran
        assert work == src.q(f"SELECT sum(d)::BIGINT FROM a WHERE rank = {ri} AND cls <> {COMM}")[0][0], (ri, work)
    src.con.close()
    # the count is of the op's calls: the rows' calls equal a count of the op records that launched GEMM kernels
    said = (
        ", ".join("%s %.3f" % (k, v["value"]) for k, v in rk.items())
        + "; small GEMMs %.3f of rank 0" % first_rank["value"]
        + "; rank skew "
        + ", ".join("%s %d of %d" % (k, v["over"], v["steps"]) for k, v in rsk.items())
    )
    print(f"rules against findings: collective wait by kind agrees ({said})")


def check_v2(run, stalled, steps, d):
    """What index version 2 adds: collectives, ranges and copies per kernel and as rows; findings;
    stragglers; and the endpoints behind Events, Ranks, Stats and Run, each against the generator."""
    by_rank = {p["rank"]: p["dir"] for p in run.index["processes"]}
    comm = vindex.CATEGORIES.index("comm")
    kinds = [s["kind"] for s in steps.values()]
    for pn, p in run.procs.items():
        c = p.cols
        tk = [t["kind"] for t in p.meta["tracks"]]
        assert "copies" in tk and "ranges" in tk, tk
        cm = np.asarray(c["k_cat"]) == comm
        assert cm.any() and (np.asarray(c["k_coll"])[cm] > 0).all(), "a collective kernel without its call"
        assert (np.asarray(c["k_coll"])[~cm] == 0).all()
        assert (np.asarray(c["k_nvtx"]) >= 0).all(), "a kernel outside the synthetic run's NVTX ranges"
        # copies: the batch's inputs in every prefill and mixed step, the sampled tokens in every step
        assert len(c["c_start"]) == len(kinds) + sum(k != "decode" for k in kinds), len(c["c_start"])
        assert (np.asarray(c["c_step"]) >= 0).all()
        assert p.meta["recorded"]["copies"] and p.meta["recorded"]["ranges"] and p.meta["recorded"]["collectives"]
    inside = {k: v for k, v in stalled.items() if k in steps}
    hb = run.finding("host_block")["occurrences"]
    assert len(hb) == len(inside), (len(hb), len(inside))
    for o in hb:
        rank, ns = inside[o["step"]]
        assert o["proc"] == by_rank[rank] and abs(o["ns"] - ns) < 0.2e6 and abs(o["others_wait_ns"] - ns) < 1e6, o
    cw = {o["step"]: o for o in run.finding("comm_wait")["occurrences"]}
    for sid, (rank, ns) in inside.items():
        assert cw[sid]["proc"] == by_rank[rank] and abs(cw[sid]["ns"] - ns) < 1e6, (sid, cw.get(sid))
    idle = run.finding("gpu_idle")["occurrences"]
    for sid, (rank, ns) in inside.items():
        g = [o for o in idle if o["step"] == sid and o["proc"] == by_rank[rank]]
        assert g and abs(g[0]["ns"] - ns) < 1e6 and g[0]["host"] == "in runtime calls", (sid, g)
    facts = run.run_facts()
    for s_ in facts["stragglers"]:
        rank = next(r for r, dd in by_rank.items() if dd == s_["proc"])
        assert s_["last"] == sum(1 for r, _ in inside.values() if r == rank), s_
    # Events: the compute queue's custom all-reduces, longest first (RCCL's kernel names no operation)
    pn = next(iter(run.procs))
    p = run.procs[pn]
    t = next(i for i, tr in enumerate(p.meta["tracks"]) if tr["kind"] == "gpu" and tr["compute"])
    tr = p.meta["tracks"][t]
    ev = run.events(pn, t, 0, run.index["t1"], q="cross_device_reduce", sort="dur", limit=5)
    on_track = slice(tr["lo"], tr["hi"])
    rccl = np.array([k["name"].startswith("ncclDevKernel") for k in p.meta["kernels"]])
    want = int(((np.asarray(p.cols["k_cat"][on_track]) == comm) & ~rccl[np.asarray(p.cols["k_name"][on_track])]).sum())
    assert ev["total"] == want and len(ev["rows"]) == 5 and ev["rows"][0]["dur"] >= ev["rows"][-1]["dur"], ev["total"]
    k = run.slice(pn, "k", ev["rows"][0]["i"])
    assert k["collective"]["op"] == "all_reduce" and k["launch"]["latency_ns"] >= 0 and k["ranges"], k
    # Ranks: a stalled step aligned, the stalled rank waited for
    sid, (rank, ns) = next(iter(inside.items()))
    rs = run.rankstep(sid)
    assert rs["last"] == by_rank[rank], rs["last"]
    for r in rs["ranks"]:
        if r["p"] == by_rank[rank]:
            assert any(abs(b["ns"] - ns) < 0.2e6 for b in r["blocks"]), r["blocks"]
        else:
            assert any(abs(cl["wait"] - ns) < 1e6 for cl in r["colls"]), r["colls"]
    # Stats: birdeye's tables over one step, and over a range (kernels clipped to it)
    st = run.stats({"steps": [sid], "rank": rank})
    assert "kernel_summary" in st["sheets"] and st["summary"]["kernels"] > 0, st.get("error")
    s0 = steps[sid]["start"]
    st2 = run.stats({"t0": s0, "t1": s0 + 1_000_000})
    assert st2["summary"]["kernel_time_ns"] <= RANKS * 1_000_000 * 2, st2["summary"]


def check_extras(run, steps, d):
    """NCCL's record per kernel, gray-parrot's rows and readings, counter steps left out of the rules,
    the rules over kernels, and Compare against a second run without stalls."""
    with open(os.path.join(d, "run.json")) as f:
        counted = set(json.load(f)["counter_steps"])
    assert counted and all(steps[s]["counted"] for s in counted), counted
    for pn, p in run.procs.items():
        c = p.cols
        names = np.array([k["name"].startswith("ncclDevKernel") for k in p.meta["kernels"]])
        nk = names[np.asarray(c["k_name"])]
        assert nk.any() and (np.asarray(c["k_nccl"])[nk] >= 0).all() and (np.asarray(c["k_nccl"])[~nk] == -1).all()
        k = run.slice(pn, "k", int(np.nonzero(nk)[0][0]))
        assert k["nccl"]["func"] == "AllReduce" and k["nccl"]["algo"] == "RING" and k["nccl"]["channels"] == 2, k[
            "nccl"
        ]
        assert k["collective"]["backend"] == "nccl", k["collective"]
        # the counter rows: the device's activity derived from its counts, then the counts themselves; every
        # sample once, percentages within 0-100
        ctr = [(i, t) for i, t in enumerate(p.meta["tracks"]) if t["kind"] == "counter"]
        assert {t["unit"] for _, t in ctr} == {"%", "GB/s", "1/us", "MHz", "count"}, ctr
        for i, t in ctr:
            # over the samples' own span: the last ones outlast the run's last kernel
            a = int(np.asarray(c["d_t0"][t["lo"] : t["hi"]]).min()) - run.T0
            b = int(np.asarray(c["d_t1"][t["lo"] : t["hi"]]).max()) - run.T0
            s = run.tile(pn, i, a, b + 1, 300)
            vals = [x for x in s["v"] if x is not None]
            assert s["mode"] == "series" and s["samples"] == t["hi"] - t["lo"] and vals, (t, s["samples"])
            if t["unit"] == "%":
                assert 0 <= min(vals) and max(vals) <= 100, (min(vals), max(vals))
            # zoomed in past the sampling period, inside a run of back-to-back samples: every pixel has a
            # value, not one in many
            t0s = np.asarray(c["d_t0"][t["lo"] : t["hi"]]).astype(np.int64)
            t1s = np.asarray(c["d_t1"][t["lo"] : t["hi"]]).astype(np.int64)
            brk = np.r_[0, np.nonzero(t0s[1:] != t1s[:-1])[0] + 1, len(t0s)]
            j = int(np.argmax(np.diff(brk)))
            z0 = int(t0s[brk[j]]) - run.T0
            assert brk[j + 1] - brk[j] >= 10, np.diff(brk).max()
            z = run.tile(pn, i, z0, z0 + 500_000, 200)
            assert sum(x is not None for x in z["v"]) == 200, sum(x is not None for x in z["v"])
        # a counted step's kernels carry their own counts (the step's group counted each), and the step no reading
        sid = min(counted)
        ks = p.step_kernels(sid)
        k = run.slice(pn, "k", int(ks[0]))
        assert k["step_counters"]["counted"] and not k["step_counters"]["readings"], k["step_counters"]
        assert k["counters"]["GRBM_GUI_ACTIVE"]["value"] > 0, k["counters"]
    for f in run.index["findings"]:
        assert not any(o.get("step") in counted for o in f["occurrences"]), f["id"]
    # the step after a counter step is left out too, as the report leaves it out: no finding has a place in it
    after = {s + 1 for s in counted if s + 1 in steps and s + 1 not in counted}
    assert after and all(steps[s]["untimed"] and not steps[s]["counted"] for s in after), after
    assert all(steps[s]["untimed"] for s in counted)
    for f in run.index["findings"]:
        assert not any(o.get("step") in after for o in f["occurrences"]), (f["id"], after)
    fs = {f["id"]: f for f in run.index["findings"]}
    sch = fs["scheduling"]["occurrences"][0]
    assert "get_mla_metadata" in sch["scheduler"] and sch["sched_ns"] > sch["work_ns"], sch
    # small GEMMs are the report's rule, from the run database: without DuckDB the finding is not run
    if "small_gemm" in fs:
        gm = fs["small_gemm"]["occurrences"][0]
        assert gm["op"] == "aten::mm" and gm["shape"] == "12×2048×7168" and gm["gbps"] > 0, gm
    else:
        assert any(f["id"] == "small_gemm" for f in run.index["findings_not_run"]), run.index["findings_not_run"]
    if "short_kernels" in fs:
        from ruppell.db import rules

        sk = fs["short_kernels"]
        assert all(o["mean_ns"] < vindex.SHORT_NS for o in sk["occurrences"])
        hit = {k["kind"] for k in sk["kinds"] if k["fired"]}
        assert hit and {o["kind"] for o in sk["occurrences"]} <= hit, "places only in the kinds over the rule's shares"
        assert all(k["fired"] == rules.short_kind(k["count_share"], k["time_share"], k["of_rank"]) for k in sk["kinds"])
        assert abs(sum(k["of_rank"] for k in sk["kinds"]) - 1) < 1e-9, "the kinds' shares of the rank's kernel time"
    # Compare: the same program with one stall (the first mixed step's) against one every other mixed step;
    # the stalls' waits show in the mixed steps' collectives
    with tempfile.TemporaryDirectory() as d2:
        synth.make(d2, ranks=RANKS, steps=STEPS, layers=4, ops=True, seed=2, mixed_every=10, stall_every=1000)
        vindex.build(d2, log=lambda *_: None)
        cmp_ = run.compare_with(Run(d2))
    kinds = {k["kind"]: k for k in cmp_["kinds"]}
    assert kinds["decode"]["a"]["steps"] and kinds["decode"]["b"]["steps"], kinds["decode"]
    assert kinds["mixed"]["a"]["host_blocks"] > 3 * kinds["mixed"]["b"]["host_blocks"] >= 3, kinds["mixed"]
    assert kinds["mixed"]["a"]["wait_ns"] > 3 * kinds["mixed"]["b"]["wait_ns"], kinds["mixed"]
    assert any(b["kind"] == "decode" and b["a_steps"] and b["b_steps"] for b in cmp_["batches"])
    mixed = {r["key"]: r for r in cmp_["modules"]["mixed"]["rows"]}
    rp = mixed["RowParallelLinear"]
    assert rp["a"]["ns_per_step"] > 2 * rp["b"]["ns_per_step"] and rp["a"]["share"] > rp["b"]["share"], rp
    # modules of one share come in the order of their names, whatever order a set gives them in: of sixteen
    # that tie behind one larger, the same thirteen show on every start of the viewer
    tied = {f"m{i:02d}": {"share": 0.05, "ns_per_step": 1.0} for i in range(16)}
    rows = _module_rows({"top": {"share": 0.2, "ns_per_step": 4.0}, **tied}, dict(reversed(list(tied.items()))))
    assert [r["key"] for r in rows] == ["top"] + sorted(tied)[:13], [r["key"] for r in rows]


def check_http_v2(base):
    for path in ("/util.js", "/panels.js", "/index.html"):
        assert urllib.request.urlopen(base + path).status == 200, path
    f = json.load(urllib.request.urlopen(base + "/api/findings?id=host_block"))
    assert f["occurrences"], f
    ix = json.load(urllib.request.urlopen(base + "/api/index"))
    assert ix["findings"] and "occurrences" not in ix["findings"][0]
    run = json.load(urllib.request.urlopen(base + "/api/run"))
    assert len(run["processes"]) == RANKS and run["stats"]
    p = ix["processes"][0]["dir"]
    ev = json.load(urllib.request.urlopen(base + f"/api/events?p={p}&t=0&t0=0&t1={ix['t1']}&limit=3"))
    assert ev["total"] > 3 and len(ev["rows"]) == 3
    step = f["occurrences"][0]["step"]
    rs = json.load(urllib.request.urlopen(base + f"/api/rankstep?step={step}"))
    assert len(rs["ranks"]) == RANKS
    req = urllib.request.Request(
        base + "/api/stats", data=json.dumps({"steps": [step]}).encode(), headers={"Content-Type": "application/json"}
    )
    st = json.load(urllib.request.urlopen(req))
    assert st["sheets"]["kernel_summary"]["rows"], st.get("error")
    cm = json.load(urllib.request.urlopen(base + "/api/compare"))
    assert "--compare" in cm["error"], cm
    assert urllib.request.urlopen(base + "/panels.js").read().count(b"class Compare") == 1


def check_ops(run):
    """The CPU op tree in the details: a GEMM's aten::mm with its inputs; replayed, the linear it was captured
    in around it (synth: two ops at each captured GEMM); eager, no capture stack; an op slice's scalar value."""
    pn = sorted(run.procs)[0]
    c, m = run.procs[pn].cols, run.procs[pn].meta
    kop, graph = np.asarray(c["k_op"]), np.asarray(c["k_graph"])
    name = {i: (m["op_sigs"].get(str(int(c["o_id"][j])), {}).get("name")) for i, j in enumerate(kop) if j >= 0}
    mm = [i for i, n in name.items() if n == "aten::mm"]
    rep = next(i for i in mm if graph[i] >= 0)
    eag = next(i for i in mm if graph[i] < 0)
    k = run.slice(pn, "k", rep)
    assert k["op"]["name"] == "aten::mm" and k["op"]["strides"] == [[7168, 1], [1, 7168]], k["op"]
    assert [o["name"] for o in k["captured"]] == ["aten::linear", "aten::mm"], k["captured"]
    assert k["captured"][-1]["i"] == k["op"]["i"] and k["captured"][0]["dims"][1] == [2048, 7168], k["captured"]
    assert k["eager_op"] is None
    k = run.slice(pn, "k", eag)
    assert k["op"]["name"] == "aten::mm" and k["captured"] == [], k
    o = run.slice(
        pn,
        "o",
        next(int(k_) for k_ in kop if k_ >= 0 and m["op_sigs"][str(int(c["o_id"][k_]))]["name"] == "_C::rms_norm"),
    )
    assert o["kind"] == "op" and o["concrete"][-1] == "1e-06" and o["types"][-1] == "Scalar", o
    # vLLM's eager breaks (synth: each attention kernel's): launched eagerly, in the break's later intervals,
    # a kernel gets the op the break was captured in; replayed from the first graph, that op is around its own
    att = [i for i, n in name.items() if n == "vllm::mla_decode"]
    k = run.slice(pn, "k", next(i for i in att if graph[i] < 0))
    assert k["eager_op"] and k["eager_op"]["name"] == "vllm::unified_attention_with_output", k["eager_op"]
    assert k["op"]["name"] == "vllm::mla_decode" and k["captured"] == [], k
    stacks = {tuple(o["name"] for o in run.slice(pn, "k", i)["captured"]) for i in att if graph[i] >= 0}
    assert ("vllm::unified_attention_with_output", "vllm::mla_decode") in stacks, stacks
    assert all(run.slice(pn, "k", i)["eager_op"] is None for i in att[:40] if graph[i] >= 0)


def check_sampled():
    """Stats over a run recorded with detail sampling (tests/test_offline.py's make_sampled: on each rank
    decode is traced 3 times in 8 and prefill once in 3, and a traced step holds 4,500 ns of kernels). The
    tables by step kind weigh a kind's traced time to the steps the selection holds, traced or not: the
    whole run's, and a time range's, where an untraced step is in the range by its host times."""
    sys.path.insert(0, os.path.dirname(__file__))
    from test_offline import make_sampled

    def by_kind(st):
        sh = st["sheets"]["category_by_step_kind"]
        c = {name: i for i, name in enumerate(sh["columns"])}
        out = {}
        for r in sh["rows"]:
            k = out.setdefault(r[c["step kind"]], [r[c["steps"]], r[c["steps traced"]], 0.0])
            k[2] += r[c["weighted time (ms)"]]
        return {k: (v[0], v[1], round(v[2] * 1e6)) for k, v in out.items()}

    with tempfile.TemporaryDirectory() as d:
        make_sampled(d)
        vindex.build(d, log=lambda *_: None)
        run = Run(d)
        whole = by_kind(run.stats({}))
        assert whole == {"decode": (8, 3, 36000), "prefill": (3, 1, 13500)}, whole
        steps = {s["step"]: s for s in run.index["steps"]}
        part = by_kind(run.stats({"t0": steps[0]["start"], "t1": steps[4]["start"] + steps[4]["period_ns"]}))
        # steps 0 to 4: decode 0, 1, 2 and 4 (0 and 4 traced), prefill 3 (traced)
        assert part == {"decode": (4, 2, 18000), "prefill": (1, 1, 4500)}, part
        one = by_kind(run.stats({"steps": [4]}))
        assert one == {"decode": (1, 1, 4500)}, one


def check_idle_places():
    """An idle gap counts for its part inside a step: whole inside, a step's idle head, its idle tail, and a
    gap over two steps; a part under the threshold is no place."""
    ms = 1_000_000
    st0 = np.array([100, 200, 300], np.int64) * ms
    st1 = np.array([140, 240, 340], np.int64) * ms
    g0 = np.array([110, 195, 232, 290, 60], np.int64) * ms
    g1 = np.array([120, 207, 250, 345, 103], np.int64) * ms
    got = vindex.gaps_in_steps(g0, g1, st0, st1, 5 * ms)
    want = [
        (110 * ms, 120 * ms, 0),  # whole inside the first step
        (200 * ms, 207 * ms, 1),  # the second step's head: the gap began 5 ms before it
        (232 * ms, 240 * ms, 1),  # its tail: the gap runs 10 ms past its end
        (300 * ms, 340 * ms, 2),
    ]  # a step with nothing in it at all
    assert got == want, got  # the last gap has 3 ms inside the first step: no place
    assert vindex.gaps_in_steps(np.array([130 * ms]), np.array([310 * ms]), st0, st1, 5 * ms) == [
        (130 * ms, 140 * ms, 0),
        (200 * ms, 240 * ms, 1),
        (300 * ms, 310 * ms, 2),
    ], "a gap over three steps is a place in each"
    assert vindex.gaps_in_steps(np.zeros(0, np.int64), np.zeros(0, np.int64), st0, st1, 5 * ms) == []
    print("idle places: a gap counts for its part inside a step, head and tail included")


def check_thresholds():
    """The three thresholds the page's findings share with the report's rules are the rules' own."""
    from ruppell.db import rules

    t = rules.THRESHOLDS
    assert vindex.HOST_BLOCK_NS == t["block_ms"] * 1_000_000 == 50_000_000, vindex.HOST_BLOCK_NS
    assert vindex.IDLE_NS == t["gap_ms"] * 1_000_000 == 5_000_000, vindex.IDLE_NS
    assert vindex.SHORT_NS == t["short_us"] * 1_000 == 10_000, vindex.SHORT_NS
    # the module that defines them (the index gives them on)
    src = Path(sys.modules[vindex.thresholds.__module__].__file__).read_text(encoding="utf-8")
    assert (
        "HOST_BLOCK_NS = 50_000_000" not in src and "IDLE_NS = 5_000_000" not in src and "SHORT_NS = 10_000" not in src
    )
    print("thresholds: the viewer's host block, idle gap and short kernel are the rules'")
    # the bundle carries the thresholds its findings were made with, and no text of the page spells one
    got = vindex.thresholds()
    assert vindex.WAIT_NS == t["wait_ms"] * 1_000_000 == 1_000_000, vindex.WAIT_NS
    assert vindex.SKEW == t["skew"] == 0.2, vindex.SKEW
    assert got == {
        "block_ms": t["block_ms"],
        "gap_ms": t["gap_ms"],
        "wait_ms": t["wait_ms"],
        "skew": t["skew"],
        "short_us": t["short_us"],
        "short_count": t["short_count"],
        "short_time": t["short_time"],
        "short_of_rank": t["short_of_rank"],
        "wait_share": t["wait_share"],
        "wait_of_aligned": t["wait_of_aligned"],
        "skew_steps": t["skew_steps"],
        "skew_of_engine": t["skew_of_engine"],
        "small_m": t["small_m"],
        "small_gemm_time": t["small_gemm_time"],
    }, got
    assert vindex.SMALL_M == t["small_m"] == 16, vindex.SMALL_M
    assert not hasattr(vindex, "SHORT_SHARE"), "the finding's own share is gone: a kind is held to the rule's two"
    # the collectives' wait: a kind fires at wait_share of its aligned time, and only when it holds
    # wait_of_aligned of the aligned time in engine steps
    assert rules.wait_kind(0.2, 0.05) and rules.wait_kind(0.9), "the rule's test of a kind's collective wait"
    assert not rules.wait_kind(0.9, 0.049) and not rules.wait_kind(0.19, 1.0), "the share, and the floor"
    # the ranks' skew: a kind fires when its steps over the skew are skew_steps of its steps, and only when it
    # holds skew_of_engine of the engine steps' kernel time without collectives
    assert (
        rules.skew_kind(0.05, 0.05)
        and rules.skew_kind(0.5)
        and not rules.skew_kind(0.5, 0.049)
        and not rules.skew_kind(0.049, 1.0)
    ), "the rule's test of a kind's rank skew"
    # where a step is not the same work on every rank, the ranks are not compared
    assert (
        rules.own_batches({"rank_batches": "own", "merge_ok": True})
        and rules.own_batches({"merge_ok": False})
        and rules.own_batches({"merge_ok": True}) is None
    )
    # a source with no merge record does not say that a step is the same work on every rank: not compared
    assert rules.own_batches(None) and rules.own_batches({}) and rules.own_batches({"processes": ["a", "b"]})
    static = os.path.join(os.path.dirname(vindex.__file__), "static")
    spelled = re.compile(r"\d+(\.\d+)? ?(ms|µs|us|%) or more|[≥>] ?\d+(\.\d+)? ?(ms|µs|us|%)")
    for name in sorted(os.listdir(static)):
        if name.endswith((".js", ".html")):
            text = Path(static, name).read_text(encoding="utf-8")
            found = [m.group(0) for m in spelled.finditer(text)]
            assert not found, f"{name} spells a threshold: {found[:3]}"
    print("thresholds: the bundle carries them, and the page's texts read them there")


def main():
    check_refusal()
    check_thresholds()
    check_idle_places()
    check_sampled()
    with tempfile.TemporaryDirectory() as d:
        synth.make(d, ranks=RANKS, steps=STEPS, layers=4, ops=True, seed=1, mixed_every=10, stall_every=2)
        run, stalled, steps = check_index(d)
        s, e = check_tiles(run, stalled, steps)
        check_v2(run, stalled, steps, d)
        check_rules_agree(run, d)
        check_extras(run, steps, d)
        check_ops(run)
        check_native(s, e)
        check_http(d)
    print("test_view: ok")


if __name__ == "__main__":
    main()
