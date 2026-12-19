# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of gray-parrot's Python side (hardware counters; docs/gray-parrot), no GPU.

    PYTHONPATH=python python3 tests/gp/test_gp_offline.py

- the sets: every gfx950 and gfx942 group fits its per-block slots; resolution adds the common
  counters; `ruppell run`'s variables; raw groups; malformed switches refused;
- counter steps: the K/N rule, never on a detail step, 0/N never;
- the records: counters.bin read and a dispatch split over two records summed, headers apart;
  device_counters.bin;
- the probe checks (tests/gp/probe_check.py) on test_offline.py's synthetic run with counter
  records added the way the tool writes them: coverage per counter step, replays, a missing
  kernel, a count spilled into the next step, step kinds, the device totals, the witness.
"""

import csv
import json
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import numpy as np

import probe_check
import test_offline
from ruppell import api, gray_parrot
from ruppell.engine import Analysis, Proc

CR = struct.Struct("<QQQQIHHd")  # ruppell_counter_rec: key0 key1 seq agent step group counter value
DR = struct.Struct("<QQQIHHd")  # ruppell_device_counter_rec: t0 t1 agent step group counter value
assert (CR.size, DR.size) == (48, 40)
PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def sets():
    for arch in ("gfx950", "gfx942"):
        doc = gray_parrot.load_sets(arch)
        names = sorted(doc["sets"])
        groups = gray_parrot.resolve(",".join(names), arch)
        check(
            not gray_parrot.check_fits(groups, arch),
            f"{arch}: every group of {names} fits its slots {gray_parrot.check_fits(groups, arch)}",
        )
        no_common = set(doc.get("no_common") or [])
        check(
            all(("GRBM_GUI_ACTIVE" in cs) != (st in no_common) for st, _, cs in groups),
            f"{arch}: every group takes the common counter, but no_common's ({sorted(no_common)})",
        )
        check(all(len(set(cs)) == len(cs) for _, _, cs in groups), f"{arch}: no counter twice in a group")
    r1 = {g: cs for s, g, cs in gray_parrot.resolve("roofline", "gfx950")}["r1"]
    check(
        sum(c.startswith("SQ_INSTS_VALU_MFMA_MOPS_") for c in r1) == 8, "gfx950 roofline/r1: the eight MFMA precisions"
    )
    check(gray_parrot.slot_use(r1) == {"SQ": 8, "TCC": 3, "GRBM": 1}, f"gfx950 r1 slots {gray_parrot.slot_use(r1)}")
    bad = gray_parrot.check_fits([("x", "g", ["TCC_A", "TCC_B", "TCC_C", "TCC_D", "TCC_E"])], "gfx950")
    check(bad == ["x/g: TCC 5 > 4"], f"FETCH_SIZE with WRITE_SIZE's five TCC counters do not fit {bad}")
    raw = gray_parrot.resolve("raw:SQ_WAVES,FETCH_SIZE; WRITE_SIZE", "gfx950")
    check(raw == [("raw", "r1", ["SQ_WAVES", "FETCH_SIZE"]), ("raw", "r2", ["WRITE_SIZE"])], f"raw groups {raw}")
    env = gray_parrot.run_env({"RUPPELL_COUNTERS": "memory,compute", "RUPPELL_COUNTER_STEPS": "1/50"})
    v = env.get("RUPPELL_COUNTER_GROUPS_GFX950", "")
    check(
        v.startswith("memory/m1=TCC_EA0_RDREQ_128B,") and v.count(";") == 4 and "compute/c2=" in v,
        f"run_env: gfx950's five groups {v[:80]}...",
    )
    check("RUPPELL_COUNTER_GROUPS_GFX942" in env, "run_env: one variable per architecture with a set file")
    check(gray_parrot.run_env({"RUPPELL_COUNTERS": "raw:SQ_WAVES"}) == {}, "run_env: raw: needs no resolution")
    check(gray_parrot.run_env({}) == {}, "run_env: off adds nothing")
    dev = gray_parrot.run_env({"RUPPELL_DEVICE_COUNTERS": "activity@1kHz"})
    check(dev.get("RUPPELL_DEVICE_COUNTER_GROUPS_GFX950", "").startswith("activity/a1=SQ_WAVES,"), f"device set {dev}")
    check("RUPPELL_DEVICE_COUNTERS" not in dev, "run_env: a device spec with its rate is left as given")
    rates = [
        gray_parrot.run_env({"RUPPELL_DEVICE_COUNTERS": "activity"}, p).get("RUPPELL_DEVICE_COUNTERS")
        for p in ("rocm", None)
    ]
    check(rates == ["activity@1kHz", "activity@1kHz"], f"run_env: without a rate, the default (1 kHz) {rates}")
    for bad_env, why in [
        ({"RUPPELL_COUNTERS": "nosuchset"}, "an unknown set"),
        ({"RUPPELL_COUNTERS": "memory", "RUPPELL_COUNTER_STEPS": "3/2"}, "K > N"),
        ({"RUPPELL_DEVICE_COUNTERS": "memory@1kHz"}, "a device set of three groups"),
        ({"RUPPELL_DEVICE_COUNTERS": "activity@"}, "a device spec with an empty rate"),
    ]:
        try:
            gray_parrot.run_env(bad_env)
            check(False, f"run_env refuses {why}")
        except ValueError as e:
            check(True, f"run_env refuses {why}: {e}")


def counter_steps():
    old = dict(os.environ)
    try:
        os.environ.pop("RUPPELL_COUNTERS", None)
        check(api.counter_steps() is None and not api.is_counter_step(99), "unset: no counter steps")
        os.environ["RUPPELL_COUNTERS"] = "memory"
        os.environ.pop("RUPPELL_COUNTER_STEPS", None)
        os.environ.pop("RUPPELL_DETAIL", None)
        check(
            api.counter_steps() == (1, 100) and api.counter_rule()["rule"] == "readings",
            "default (ROCm): the readings rule, from 1/100",
        )
        os.environ["RUPPELL_COUNTER_READINGS"] = "0"
        check(
            api.counter_rule()["rule"] == "fixed"
            and [s for s in range(300) if api.is_counter_step(s)] == [99, 199, 299],
            "RUPPELL_COUNTER_READINGS=0: the fixed rule, the last of every 100",
        )
        os.environ.pop("RUPPELL_COUNTER_READINGS")
        readings_rule()
        os.environ["RUPPELL_COUNTER_STEPS"] = "1/10"
        os.environ["RUPPELL_DETAIL"] = "1/5"
        got = [s for s in range(40) if api.is_counter_step(s)]
        check(got == [9, 19, 29, 39], f"1/10 beside detail 1/5: {got}")
        os.environ["RUPPELL_DETAIL"] = "5/10"
        got = [s for s in range(40) if api.is_counter_step(s)]
        check(got == [9, 19, 29, 39] and not any(s % 10 < 5 for s in got), "never a detail step")
        os.environ["RUPPELL_DETAIL"] = "10/10"
        check(not any(api.is_counter_step(s) for s in range(40)), "every step a detail step of a sampled run: none")
        os.environ.pop("RUPPELL_DETAIL")
        os.environ["RUPPELL_COUNTER_STEPS"] = "0/10"
        check(
            api.counter_steps() == (0, 10) and not any(api.is_counter_step(s) for s in range(40)),
            "0/N: configured, never started",
        )
    finally:
        os.environ.clear()
        os.environ.update(old)


def readings_rule():
    """ROCm's default: per step kind, once in 100 of its own steps until every group
    has 3 readings, then once in 1000; the least-read group; the same on every rank. RUPPELL_COUNTER_RARE_KINDS=1:
    the gap counts every step, so a rare kind is counted at its next step."""

    def run(kinds, groups=5, env=None):
        saved_env = dict(os.environ)
        os.environ.update(env or {})
        api._creadings.update(
            {"first": None, "seen": {}, "last": {}, "reads": {}, "decided": None, "pending": None, "noted": False}
        )
        saved = api._counter_groups
        api._counter_groups = lambda: groups
        try:
            out = []
            for sid, k in enumerate(kinds, start=1):
                if api.is_counter_step(sid, k):
                    out.append((sid, k, api._creadings["pending"][1]))
                api.is_counter_step(sid, k)  # asked twice: the same answer, no second reading
            return out, dict(api._creadings["reads"])
        finally:
            api._counter_groups = saved
            os.environ.clear()
            os.environ.update(saved_env)

    # a served load: decode, with a prefill every 700 steps and a mixed step every 1,100
    kinds = ["prefill" if s % 700 == 0 else "mixed" if s % 1100 == 0 else "decode" for s in range(1, 30001)]
    got, reads = run(kinds)
    dec = [s for s, k, _ in got if k == "decode"]
    gaps = [b - a for a, b in zip(dec, dec[1:])]
    check(
        len(dec) >= 15 and set(gaps[:14]) <= {100, 101} and all(g >= 1000 for g in gaps[15:]),
        f"decode: once in 100 for 15 readings (5 groups x 3), then once in 1000 ({len(dec)} counter steps)",
    )
    check(
        all(reads.get(("decode", g)) >= 3 for g in range(5)) and len({reads[("decode", g)] for g in range(5)}) <= 2,
        f"decode: every group read at least 3 times, evenly ({[reads[('decode', g)] for g in range(5)]})",
    )
    check(
        not any(k in ("prefill", "mixed") for _, k, _ in got),
        "prefill and mixed (42 and 24 steps): never 100 of their own steps, so not counted, and TTFT untouched",
    )
    cost = sum(1 for _ in got) / len(kinds)
    check(cost < 0.002, f"a 30,000-step served run: {len(got)} counter steps, {cost:.2%} of steps (1/100: 1%)")
    again, _ = run(kinds)
    check(again == got, "deterministic: every rank, seeing the same steps and kinds, picks the same steps and groups")
    rare, _ = run(kinds, env={"RUPPELL_COUNTER_RARE_KINDS": "1"})
    pre = [s for s, k, _ in rare if k == "prefill"]
    check(
        pre[:15] == list(range(700, 30001, 700))[:15] and any(k == "mixed" for _, k, _ in rare),
        "RUPPELL_COUNTER_RARE_KINDS=1: prefill and mixed counted at their next step until their groups have 3 readings",
    )
    one, _ = run(["train"] * 2000)
    check(
        [s for s, _, _ in one] == list(range(100, 1501, 100)) and [g for _, _, g in one] == list(range(5)) * 3,
        f"one kind: once in 100 until 5 x 3 readings, groups in turn, then none before 2,500 ({[s for s, _, _ in one]})",
    )
    stop, _ = run(["train"] * 3000, env={"RUPPELL_COUNTER_BACKOFF": "0/1"})
    check(len(stop) == 15, f"RUPPELL_COUNTER_BACKOFF=0/1: no counting after the readings ({len(stop)})")
    k1, _ = run(["train"] * 3000, env={"RUPPELL_COUNTER_READINGS": "1"})
    check(
        len([s for s, _, _ in k1 if s <= 600]) == 5
        and all(b - a >= 1000 for a, b in zip([s for s, _, _ in k1][4:], [s for s, _, _ in k1][5:])),
        "RUPPELL_COUNTER_READINGS=1: 5 counter steps, then once in 1000",
    )
    check(
        api.counter_rule({"RUPPELL_COUNTERS": "m", "RUPPELL_COUNTER_STEPS": "1/100"})["rule"] == "fixed",
        "a RUPPELL_COUNTER_STEPS the user sets keeps the fixed rule",
    )


def adapter_counter_steps():
    """The vLLM adapter: counting on before a counter step's begin marker, off after its end
    marker, never on a sampled detail step."""
    import ruppell
    from ruppell.adapters import vllm as av

    calls = []
    saved = (ruppell.counters, ruppell.is_counter_step, ruppell.step_end, dict(av._state))
    ruppell.counters = lambda on, group=None, step=0, drain=None: (
        calls.append(("on", step) if on else "off") or (1 if on else 0)
    )
    ruppell.is_counter_step = lambda sid, kind=None: sid % 10 == 9
    ruppell.step_end = lambda sid, **kw: calls.append(("end", sid))
    try:
        av._state.update(counter_steps=True, open=None, counting=False)
        g = av._counter_step(9, None)
        check(g == 1 and av._state["counting"], "vLLM adapter: step 9 a counter step, group 1")
        av._state["open"] = 9
        av._close_open()
        check(
            calls == [("on", 9), ("end", 9), "off"] and not av._state["counting"],
            f"vLLM adapter: on before the step, off after its end {calls}",
        )
        check(
            av._counter_step(19, True) is None
            and av._counter_step(8, False) is None
            and calls == [("on", 9), ("end", 9), "off"],
            "vLLM adapter: no counters on a sampled detail step, nor off the rate",
        )
        av._state["counter_steps"] = False
        check(av._counter_step(9, None) is None, "vLLM adapter: off without RUPPELL_COUNTERS")
    finally:
        ruppell.counters, ruppell.is_counter_step, ruppell.step_end = saved[:3]
        av._state.clear()
        av._state.update(saved[3])


def write_counters(run, recs, rows, device_group=None):
    with open(os.path.join(run, "counters.bin"), "wb") as f:
        f.write(b"".join(recs))
    with open(os.path.join(run, "counters.tsv"), "w") as f:
        f.write("group\tcounter\tname\tset\tkind\tsource\treduce\tunit\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    mp = os.path.join(run, "meta.json")
    meta = json.load(open(mp))
    meta["counters"] = {
        "version": 1,
        "platform": "rocm",
        "device": {"group": device_group} if device_group is not None else None,
    }
    json.dump(meta, open(mp, "w"))


def records_and_probes(tmp):
    run = os.path.join(tmp, "run", "host-1")
    test_offline.make(run, replays=8)
    a0 = Analysis(Proc(run))
    d = a0.proc.d
    st = probe_check._step_of(a0)
    # the replay steps, steps 2 and 5 counter steps (groups 0 and 1)
    with open(os.path.join(run, "steps.tsv"), "a") as f:
        for s in a0.step_list:
            fields = {"phase": "replay"}
            if s["step"] in (2, 5):
                fields["counters"] = 0 if s["step"] == 2 else 1
            f.write(f"{s['step']}\t{s['start']}\t{json.dumps(fields)}\n")
    # counters.tsv (records.md): a counter keeps its number across groups; group 2 is the device's
    rows = [
        (0, 0, "SQ_WAVES", "raw", "base", "SQ", "sum", "count"),
        (0, 1, "GRBM_GUI_ACTIVE", "raw", "base", "GRBM", "sum", "count"),
        (1, 2, "TCC_HIT", "raw", "base", "TCC", "sum", "count"),
        (1, 1, "GRBM_GUI_ACTIVE", "raw", "base", "GRBM", "sum", "count"),
        (2, 0, "SQ_WAVES", "raw", "base", "SQ", "sum", "count"),
    ]
    recs = []
    agent = 7
    side = None
    for i in np.nonzero(st == 2)[0].tolist():
        did = int(d["dispatch_id"][i])
        waves = 64.0 * int(d["gx"][i])
        # the first half of the waves in one callback, the rest in the next: the reader sums
        recs += [
            CR.pack(did, 0, 0, agent, 2, 0, 0, waves / 2),
            CR.pack(did, 0, 0, agent, 2, 0, 1, 100.0),
            CR.pack(did, 0, 0, agent, 2, 0, 0, waves / 2),
        ]
    for i in np.nonzero(st == 5)[0].tolist():
        if a0.kernel_name.get(int(d["kernel_id"][i])) == "k_side":
            side = int(d["dispatch_id"][i])
            continue  # the side kernel's counters never arrived
        did = int(d["dispatch_id"][i])
        recs += [CR.pack(did, 0, 0, agent, 5, 1, 2, 7.0), CR.pack(did, 0, 0, agent, 5, 1, 1, 101.0)]
    # the begin marker of step 6, queued before counting stopped: counted outside counter steps
    m6 = [i for i in np.nonzero(st == 6)[0].tolist() if a0.is_marker[i]][0]
    did6 = int(d["dispatch_id"][m6])
    recs += [CR.pack(did6, 0, 0, agent, 5, 1, 2, 1.0), CR.pack(did6, 0, 0, agent, 5, 1, 1, 1.0)]
    write_counters(run, recs, rows, device_group=2)
    # device readings, as the tool writes them: SQ_WAVES over [previous read, this read], 64 per us
    t_lo, t_hi = a0.step_list[0]["start"], a0.step_list[-1]["end"]
    dev = []
    for t in range(t_lo + 2000, t_hi, 2000):
        dev.append(DR.pack(t - 2000, t, agent, 0, 2, 0, 128.0))
    with open(os.path.join(run, "device_counters.bin"), "wb") as f:
        f.write(b"".join(dev))

    c = gray_parrot.Counters(run)
    n2 = int((st == 2).sum())
    check(
        c.recorded and len(c.counted()) == n2 + int((st == 5).sum()) - 1 + 1,
        f"counters.bin: {len(c.counted())} counted dispatches",
    )
    w = c.per_dispatch("SQ_WAVES")
    first2 = int(d["dispatch_id"][np.nonzero(st == 2)[0][0]])
    check(
        w.get(first2) == 64.0 * int(d["gx"][np.nonzero(st == 2)[0][0]]),
        "a dispatch's value split over two records is summed",
    )
    check(
        c.name(2) == "TCC_HIT"
        and [r["name"] for r in c.device_rows()] == ["SQ_WAVES"]
        and c.group_sizes() == {0: 2, 1: 2},
        "counters.tsv read: numbers, the device's group, group sizes",
    )

    cov = probe_check.coverage(os.path.dirname(run))["processes"][0]
    check(cov["counter_steps"] == 2, f"coverage: two counter steps {cov['steps']}")
    s2 = [x for x in cov["steps"] if x["step"] == 2][0]
    s5 = [x for x in cov["steps"] if x["step"] == 5][0]
    check(
        s2["full"] == s2["dispatches"] == n2 and s2["replayed_full"] == s2["replayed"] == 4,
        f"coverage: step 2 every dispatch, the graph's 4 replayed kernels included {s2}",
    )
    check(
        s5["full"] == s5["dispatches"] - 1 and cov["kernels_without_counters"] == {"k_side": 1},
        f"coverage: step 5 names the kernel without counters {cov['kernels_without_counters']}",
    )
    check(
        cov["counted_outside_counter_steps"] == 1 and cov["counted_outside_by_step_offset"] == {1: 1},
        f"coverage: the next step's marker, counted before the stop {cov['counted_outside_by_step_offset']}",
    )
    check(
        cov["deterministic_single_valued"] == cov["deterministic_keys"] > 0,
        "coverage: SQ_WAVES one value per kernel and grid",
    )

    stp = probe_check.steps([os.path.dirname(run)])
    r = list(stp.values())[0]
    check(
        r["counter"]["n"] == 2 and r["after_counter"]["n"] == 2 and r["timing"]["n"] == 4,
        f"steps: 2 counter, 2 after, 4 timing {[(k, v['n']) for k, v in r.items() if isinstance(v, dict) and 'n' in v]}",
    )

    dv = probe_check.device(os.path.dirname(run), os.path.dirname(run))["processes"][0]
    e = dv["counters"]["SQ_WAVES"]
    check(
        e["reads_as"] == "per interval" and dv["samples"] == len(dev),
        f"device: {dv['samples']} readings, each over its interval",
    )
    check(
        e["window"]["steps_inside"] > 0 and e["window"]["total"] > 0, f"device: a window of whole steps {e['window']}"
    )

    # the witness: rocprofv3's rows for the same dispatches, one SQ_WAVES off by one for the side kernel
    rp = os.path.join(tmp, "rocprof", "pmc_1")
    os.makedirs(rp)
    with open(os.path.join(rp, "1_counter_collection.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["Dispatch_Id", "Kernel_Name", "Counter_Name", "Counter_Value"])
        for i in range(len(d)):
            nm = a0.kernel_name.get(int(d["kernel_id"][i]), "?")
            wr.writerow([int(d["dispatch_id"][i]), nm, "SQ_WAVES", 64 * int(d["gx"][i]) + (1 if nm == "k_side" else 0)])
    wt = probe_check.witness(os.path.dirname(run), os.path.join(tmp, "rocprof"))["processes"][0]
    check(
        wt["dispatch_ids_in_both"] == len(d) and wt["same_kernel_name"] == len(d),
        f"witness: dispatch ids and names {wt['same_kernel_name']}",
    )
    by = {(x["kernel"], x["counter"]): x for x in wt["pairs"]}
    check(
        by[("k_fc1", "SQ_WAVES")]["distinct_equal"] and not by[("k_side", "SQ_WAVES")]["distinct_equal"],
        "witness: equal where equal, not where off by one",
    )

    g = probe_check.groups(os.path.dirname(run))["processes"][0]
    check(g["tsv"] == 5, "groups: counters.tsv's rows")

    analysis_left_out(tmp, run, st)

    # report counters: per kernel and grid
    from ruppell.gray_parrot.report import markdown, per_kernel

    rep = per_kernel(os.path.dirname(run))["processes"][0]
    row = [r for r in rep["table"] if r["kernel"] == "k_fc1" and r["counter"] == "SQ_WAVES"][0]
    check(
        row["n"] == 1 and row["mean"] == 64.0 * 64 and rep["counted_dispatches"] == len(c.counted()),
        f"report counters: k_fc1's SQ_WAVES {row}",
    )
    check(
        "| `k_fc1` | 64x1x1 | SQ_WAVES | 1 |" in markdown({"processes": [rep]}), "report counters: the markdown table"
    )

    # witness --counters, separate runs: rocprofv3's dispatches in enqueue order, markers included
    from ruppell.gray_parrot import witness as gw

    rp2 = os.path.join(tmp, "rocprof_runs")
    order = np.argsort(d["dispatch_id"], kind="stable")
    for run_i, bump in enumerate((0, 0, 3)):
        rd = os.path.join(rp2, f"r{run_i}")
        os.makedirs(rd)
        with open(os.path.join(rd, "x_counter_collection.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["Dispatch_Id", "Kernel_Name", "Counter_Name", "Counter_Value"])
            for n_, i in enumerate(order.tolist()):
                nm = a0.kernel_name.get(int(d["kernel_id"][i]), "?")
                wr.writerow([1000 + n_, nm, "SQ_WAVES", 64 * int(d["gx"][i])])
                wr.writerow([1000 + n_, nm, "GRBM_GUI_ACTIVE", 100 + bump])
                wr.writerow([1000 + n_, nm, "TCC_HIT", 7 + bump])
    w2 = gw.compare(os.path.dirname(run), [os.path.join(rp2, f"r{i}") for i in range(3)], include_markers=True)
    p2 = w2["processes"][0]
    # by default ruppell's own step markers are left out, and only they
    w2m = gw.compare(os.path.dirname(run), [os.path.join(rp2, f"r{i}") for i in range(3)])
    p2m = w2m["processes"][0]
    n_mark = p2m["marker_dispatches_left_out"]
    from ruppell.engine import MARKER_KERNEL

    marker_rows = [r for r in p2["by_kernel_and_counter"] if MARKER_KERNEL in r["kernel"]]

    def others(p):
        return sorted(
            (r["kernel"], r["counter"], r["compared"])
            for r in p["by_kernel_and_counter"]
            if MARKER_KERNEL not in r["kernel"]
        )

    check(
        w2m["markers"] == "left out"
        and n_mark > 0
        and marker_rows
        and p2m["values_compared"] == p2["values_compared"] - sum(r["compared"] for r in marker_rows)
        and not any(MARKER_KERNEL in r["kernel"] for r in p2m["by_kernel_and_counter"])
        and others(p2m) == others(p2),
        f"witness --counters: the step markers left out by default ({n_mark} dispatches), and nothing else; "
        "kept with include_markers",
    )
    check(
        p2["steps_paired"] == 2 and p2["dispatches_unpaired"] == 0 and p2["note"] is None,
        f"witness --counters: two counter steps paired by order {p2['steps_paired']}, {p2['note']}",
    )
    check(
        p2["all_deterministic_equal"] and p2["deterministic"]["compared"] == n2,
        f"witness --counters: SQ_WAVES equal at every position {p2['deterministic']}",
    )
    check(
        p2["all_others_within_spread"] and p2["other"]["compared"] > 0,
        f"witness --counters: GRBM_GUI_ACTIVE and TCC_HIT within rocprofv3's runs {p2['other']}",
    )
    check(
        w2["passes"] and p2["other"]["medians_within_spread"] == p2["other"]["kernel_counter_pairs"] > 0,
        f"witness --counters passes: every cache-dependent median within rocprofv3's spread {p2['other']['medians_within_spread']}",
    )
    # the pass rule fails a median outside rocprofv3's spread over all steps and runs
    rp3 = os.path.join(tmp, "rocprof_runs_far")
    for run_i in range(3):
        rd = os.path.join(rp3, f"r{run_i}")
        os.makedirs(rd)
        with open(os.path.join(rd, "x_counter_collection.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["Dispatch_Id", "Kernel_Name", "Counter_Name", "Counter_Value"])
            for n_, i in enumerate(order.tolist()):
                nm = a0.kernel_name.get(int(d["kernel_id"][i]), "?")
                wr.writerow([1000 + n_, nm, "SQ_WAVES", 64 * int(d["gx"][i])])
                wr.writerow([1000 + n_, nm, "TCC_HIT", 70 + run_i])
    w3 = gw.compare(os.path.dirname(run), [os.path.join(rp3, f"r{i}") for i in range(3)])
    p3 = w3["processes"][0]
    check(
        not w3["passes"]
        and w3["all_deterministic_equal"]
        and p3["other"]["medians_outside_spread"]
        and all(x["counter"] == "TCC_HIT" for x in p3["other"]["medians_outside_spread"]),
        f"witness --counters fails a median outside the spread {[x['kernel'] for x in p3['other']['medians_outside_spread']]}",
    )


def analysis_left_out(tmp, run, st):
    """Counter steps out of every time: the engine's report, the census, birdeye; counts kept. Checked
    with RUPPELL_UNTIMED_AFTER_COUNTER=0, the counter steps alone; the default, the steps after too."""
    old = os.environ.get("RUPPELL_UNTIMED_AFTER_COUNTER")
    os.environ["RUPPELL_UNTIMED_AFTER_COUNTER"] = "0"
    try:
        _analysis_left_out(tmp, run, st)
    finally:
        if old is None:
            os.environ.pop("RUPPELL_UNTIMED_AFTER_COUNTER", None)
        else:
            os.environ["RUPPELL_UNTIMED_AFTER_COUNTER"] = old


def _analysis_left_out(tmp, run, st):
    import shutil
    from ruppell.census import compute

    a = Analysis(Proc(run))
    plain = os.path.join(tmp, "plain", "host-1")
    shutil.copytree(run, plain)
    with open(os.path.join(plain, "steps.tsv")) as f:
        lines = [ln.replace(', "counters": 0', "").replace(', "counters": 1', "") for ln in f]
    with open(os.path.join(plain, "steps.tsv"), "w") as f:
        f.writelines(lines)
    b = Analysis(Proc(plain))
    d = a.proc.d
    dur = (d["end"] - d["start"]).astype(np.int64)
    cs_work = np.isin(st, [2, 5]) & ~a.is_marker
    check(
        a.counter_step_ids == {2, 5} and a.after_counter_step_ids == {3, 6}, "engine: counter steps and the steps after"
    )
    check(
        a.report["gpu_time_ns"]["work"] == b.report["gpu_time_ns"]["work"] - int(dur[cs_work].sum()),
        f"engine: counter steps' kernels out of the GPU time {a.report['gpu_time_ns']}",
    )
    check(
        a.report["dispatches"] == b.report["dispatches"] and a.report["counter_steps"]["kernels"] == int(cs_work.sum()),
        f"engine: counts unchanged {a.report['counter_steps']}",
    )
    check(b.report["counter_steps"] is None and not b.untimed.any(), "engine: a run without counter steps is unchanged")
    os.environ.pop("RUPPELL_UNTIMED_AFTER_COUNTER", None)  # the default
    try:
        a2 = Analysis(Proc(run))
        aft_work = np.isin(st, [3, 6]) & ~a2.is_marker
        check(
            a2.untimed_step_ids == {2, 3, 5, 6}
            and a2.report["counter_steps"]["left_out_of_timing"] == ["after", "counter"]
            and a2.report["gpu_time_ns"]["work"] == a.report["gpu_time_ns"]["work"] - int(dur[aft_work].sum()),
            "engine: by default the steps after counter steps are left out too",
        )
        from ruppell.birdeye import load as bload

        ta, tpa = bload(os.path.dirname(run)), bload(os.path.dirname(plain))
        check(
            sorted(ta.steps["step"].tolist())
            == [s for s in sorted(tpa.steps["step"].tolist()) if s not in (2, 3, 5, 6)],
            "birdeye: by default the steps after counter steps are left out too",
        )
    finally:
        os.environ["RUPPELL_UNTIMED_AFTER_COUNTER"] = "0"
    for r, tag in ((run, "counted"), (plain, "plain")):
        out = os.path.join(tmp, "census_" + tag)
        os.makedirs(out)
        compute(os.path.dirname(r), out_dir=out)
    lines = lambda t: [json.loads(x) for x in open(os.path.join(tmp, "census_" + t, "census.jsonl"))]  # noqa: E731
    got = sorted(x["step"] for x in lines("counted"))
    check(
        got == [s for s in sorted(x["step"] for x in lines("plain")) if s not in (2, 5)],
        f"census: counter steps left out {got}",
    )
    from ruppell.birdeye import load

    t = load(os.path.dirname(run))
    tp = load(os.path.dirname(plain))
    check(
        t.info.get("counter_steps_left_out") == 2
        and len(tp) - len(t) == int(cs_work.sum()) + 0
        and sorted(t.steps["step"].tolist()) == [s for s in sorted(tp.steps["step"].tolist()) if s not in (2, 5)],
        f"birdeye: counter steps' kernels and rows left out ({len(tp)} -> {len(t)})",
    )
    from ruppell.birdeye.analyses import analyze
    from ruppell.birdeye.report import limitations

    check(any(x["id"] == "counter-steps" for x in limitations(t.info, analyze(t))), "birdeye: the limitation is stated")

    # off is off: a run without counter files reads as none
    off = os.path.join(tmp, "off", "host-1")
    test_offline.make(off, replays=3)
    c0 = gray_parrot.Counters(off)
    check(not c0.recorded and not c0.device_recorded and not len(c0.values) and not c0.rows, "off: no counter records")


def main():
    sets()
    counter_steps()
    adapter_counter_steps()
    with tempfile.TemporaryDirectory() as tmp:
        records_and_probes(tmp)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
