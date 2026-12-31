# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of ruppell.db.sliced: a process's part of the database, written a slice at a time.

    PYTHONPATH=python python3 tests/test_sliced_part_offline.py [PROC_DIR ...]

The part a worker writes from the whole process (RuppellPart, Builder) against the part written from the
process's slices, on a ROCm-layout process and a synthetic rank, cut by steps and by dispatches, in
blocks of a few rows and of many:
- the process's lists (names, ops, scopes, signatures, collective calls) are the same, in the same order;
- the steps are the same;
- every row is the same, row for row by its place (``seq``): every column, the list columns through each
  slice's maps, the graph renumbered, the replay counted across slices, and the op invocation numbered from
  its keys as the database numbers it (in the keys' order).
The same for what a worker reports beside the rows (RankMerge): the coverage is the whole part's, and the
report's sums are the whole process's report's (Analysis.report), key by key in its order of keys, but for the
keys left for later (REPORT_LATER, STEPS_LATER): also where a slice has no step of its own, startup's kernels
before the first step.
A slice's kernels are placed among the process's steps, by the process's rule: a process with one step that has
no host window is the same in slices, and the plan's steps are the analysis's. And a process that cannot be cut
is refused: one where a kernel of one slice belongs to a step of another, by its time on the GPU or by its
launch's time on the host.
With PROC_DIR arguments, the same on those processes (a recorded run).
"""

import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, "..", "python"))
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ruppell.birdeye.readers import Builder, RuppellPart
from ruppell.db.builder import EXTRA_COLS
from ruppell import census
from ruppell.db.sliced import (
    INST_KEY,
    REPORT_LATER,
    STEPS_LATER,
    CensusMerge,
    RankMerge,
    Writing,
    write_sliced_part,
)
from ruppell.engine import API_DT, DISPATCH_DT, Analysis, Proc
from ruppell.refusal import Refusal
from ruppell.slices import SlicePlan
from test_offline import make
from test_slices_offline import synthetic_rank

PASSED, FAILED = [], []
CENSUS = {}  # a process's census part and report from its whole analysis, computed once
LAST = {}  # of the last comparison: how many slices had no step of their own
ROWS = ("name", "start", "end", "device", "stream", "kind", "step", "op", "scope", "sig", "launch", "linked", "coll")


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def whole_part(proc_dir):
    """The part as a worker builds it from the whole process: its lists, steps, columns in row order, and its
    coverage."""
    rp = RuppellPart(Analysis(Proc(proc_dir)))
    cols, extra = rp.rows(0, rp.n)
    lists, maps = Builder.lists_of(**rp.lists())
    p = Builder.rows_of(rp.n, maps, **cols)
    table = {k: p[k] for k in ROWS + ("inst",)}
    table.update({k: np.asarray(extra[k]).astype(dt) for k, dt in EXTRA_COLS.items()})
    table["seq"] = np.arange(rp.n, dtype=np.int64)
    return lists, rp.steps, table, rp.coverage


def sliced_part(proc_dir, tmp, block_rows, each=None, **cut):
    """The same part from the process's slices, put together as the database does."""
    plan = SlicePlan(proc_dir, **cut)
    how = Writing(pa, pq, block_rows, EXTRA_COLS)
    part = write_sliced_part(plan, os.path.join(tmp, "part.parquet"), how, each=each)
    cols = {}
    for s in part["slices"]:
        t = pq.read_table(s["path"])
        for name in t.column_names:
            v = t.column(name).to_numpy()
            if name in s["maps"]:  # the slice's own positions to the process's part ids
                m = s["maps"][name]
                v = np.where(v >= 0, m[np.clip(v, 0, max(len(m) - 1, 0))] if len(m) else -1, -1).astype(v.dtype)
            cols.setdefault(name, []).append(v)
        os.remove(s["path"])
    table = {k: np.concatenate(v) for k, v in cols.items()}
    # the op invocation: the keys numbered in their order, over the whole process's rows
    typ, k1, k2 = (table.pop(k) for k in INST_KEY)
    order = np.lexsort((k2, k1, typ))
    new = np.ones(len(order), bool)
    if len(order) > 1:
        new[1:] = (
            (typ[order][1:] != typ[order][:-1]) | (k1[order][1:] != k1[order][:-1]) | (k2[order][1:] != k2[order][:-1])
        )
    inst = np.empty(len(order), np.int64)
    inst[order] = np.cumsum(new) - 1
    table["inst"] = inst
    by_seq = np.argsort(table["seq"], kind="stable")
    return plan, part, {k: v[by_seq] for k, v in table.items()}


def census_differs(w, m):
    """What differs between two census parts (census.part), [] when they are the same: every key, every row,
    the arrays' values and types, and the order of the keys and of the scope table."""
    if w is None or m is None:
        return [] if w is m else ["one of the two is None"]
    out = []
    if list(w) != list(m):
        out.append(f"keys {sorted(set(w) ^ set(m)) or 'in another order'}")
    for k in w:
        if k not in m:
            continue
        if k == "scopes":
            for c in w[k]:
                a, b = np.asarray(w[k][c]), np.asarray(m[k].get(c, []))
                if a.dtype != b.dtype or not np.array_equal(a, b):
                    out.append(f"scopes.{c}")
        elif k == "scope_table":
            if w[k] != m[k] or list(w[k]) != list(m[k]):
                out.append("scope_table")
        elif k == "load":
            if [tuple(r) for r in w[k]] != [tuple(r) for r in m[k]]:
                out.append("load")
        elif w[k] != m[k]:
            out.append(k)
    return out


def same_json(a, b):
    return json.dumps(a, default=str) == json.dumps(b, default=str)


def report_differs(w, m):
    """What differs between a whole process's report and the one put together from its slices, [] when they
    are the same: the keys left out are those left for later, the others are in the report's order, and each
    value is the same, the order of a dict's keys included."""
    out = []
    left = [k for k in w if k not in m]
    if sorted(left) != sorted(REPORT_LATER):
        out.append(f"left out {left}")
    if [k for k in w if k in m] != list(m):
        out.append("the keys' order")
    for k, b in m.items():
        a = w.get(k)
        if k == "steps":
            a = {x: y for x, y in a.items() if x not in STEPS_LATER}
        if same_json(a, b):
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            keys = list(a) + [x for x in b if x not in a]
            out += [
                f"{k}.{x} ({str(a.get(x))[:50]} whole, {str(b.get(x))[:50]} in slices)"
                for x in keys
                if not same_json(a.get(x), b.get(x))
            ] or [f"{k} (its keys' order)"]
        else:
            out.append(f"{k} ({str(a)[:50]} whole, {str(b)[:50]} in slices)")
    return out


def compare(name, proc_dir, tmp, block_rows, **cut):
    lists, steps, w, coverage = whole_part(proc_dir)
    cm, rm, nostep = CensusMerge(), [], []

    def each(an, rp):
        cm.add(an)
        if not rm:
            rm.append(RankMerge(an.proc.plan))
        rm[0].add(an, rp)
        nostep.append(not an.step_list)

    plan, part, s = sliced_part(proc_dir, tmp, block_rows, each=each, **cut)
    LAST["nostep"] = sum(nostep)
    how = f"{name}, {len(plan)} slices by {next(iter(cut)).split('_')[0]}, blocks of {block_rows}"
    check(
        part["n"] == len(w["seq"]) and np.array_equal(s["seq"], w["seq"]),
        f"{how}: {part['n']} rows, each at its place in the file's order",
    )
    check(
        part["lists"] == lists,
        f"{how}: the process's lists are the whole part's ({', '.join(f'{len(v)} {k}' for k, v in lists.items())})",
    )
    check(part["steps"] == steps, f"{how}: the steps are the whole part's ({len(steps)})")
    bad = {k: int((s[k] != w[k]).sum()) for k in w if k in s and len(s[k]) == len(w[k]) and (s[k] != w[k]).any()}
    missing = sorted(set(w) - set(s))
    check(
        not bad and not missing,
        f"{how}: every column of every row is the whole part's ({len(w)} columns)"
        + (f" DIFFER {bad}" if bad else "")
        + (f" MISSING {missing}" if missing else ""),
    )
    # the census part (census.part): the whole process's against the slices' put together
    wc = CENSUS.get(proc_dir)
    if wc is None:
        an = Analysis(Proc(proc_dir))
        wc = CENSUS[proc_dir] = (census.part(an), an.report)
    (wc, wr), mc = wc, cm.part()
    diff = census_differs(wc, mc)
    size = (
        "none"
        if wc is None
        else (
            f"{len(wc['steps'])} steps, {len(wc['scopes']['step'])} rows by scope, "
            f"{len(wc['load'])} recorded steps, {wc['counter_steps_left_out']} left out of timing"
        )
    )
    check(not diff, f"{how}: the census part is the whole process's ({size})" + (f" DIFFER {diff}" if diff else ""))
    # what the worker reports beside the rows: the coverage, and the report's sums
    mcov = rm[0].coverage()
    diff = [
        k
        for k in list(coverage) + [k for k in mcov if k not in coverage]
        if not same_json(coverage.get(k), mcov.get(k))
    ]
    check(
        not diff and list(coverage) == list(mcov),
        f"{how}: the coverage is the whole part's ({len(coverage)} keys)" + (f" DIFFER {diff}" if diff else ""),
    )
    diff = report_differs(wr, rm[0].report())
    st = wr["steps"]
    check(
        not diff,
        f"{how}: the report's sums are the whole process's ({wr['dispatches']['total']} dispatches, "
        f"{st['count']} steps, {st.get('kernels_outside_any_step')} kernels outside any step, "
        f"{st.get('overlapping_steps')} steps that overlap; {LAST['nostep']} slices with no step of their own; "
        f"{len(REPORT_LATER)} keys left for later)" + (f" DIFFER {diff}" if diff else ""),
    )
    return w


def plan_agrees(name, proc_dir):
    """The plan's steps, their windows on the GPU and the marker queues are the whole process's analysis's:
    what a slice's kernels are placed among. Returns the analysis."""
    an = Analysis(Proc(proc_dir))
    plan = SlicePlan(proc_dir, steps_per_slice=1)
    check(
        plan.step_ids.tolist() == [s["step"] for s in an.step_list]
        and plan.step_start.tolist() == [s["start"] for s in an.step_list]
        and plan.step_end.tolist() == [s["end"] for s in an.step_list]
        and plan.step_queue.tolist() == [s["queue"] for s in an.step_list]
        and plan.compute_queues == getattr(an, "compute_queues", []),
        f"{name}: the plan's steps, their windows and the marker queues are the analysis's ({len(an.step_list)} "
        f"steps, {int((an.step >= 0).sum())} kernels and {int((an.copy_step >= 0).sum())} copies in a step, by rules "
        f"{sorted(set(np.unique(an.step_rule).tolist()) - {0})})",
    )
    return an


def steps_tsv(proc_dir, change):
    """Rewrite a process's steps.tsv: ``change(step, time, fields)`` gives a line's new time, or None to drop it."""
    path = os.path.join(proc_dir, "steps.tsv")
    out = []
    with open(path) as f:
        for line in f:
            r = line.rstrip("\n").split("\t")
            t = change(int(r[0]), int(r[1]), json.loads(r[2]))
            if t is not None:
                out.append("\t".join([r[0], str(t), r[2]]) + "\n")
    with open(path, "w") as f:
        f.write("".join(out))


def refused(proc_dir, tmp, **cut):
    """The refusal's text when the process is not built in these slices, else None."""
    try:
        sliced_part(proc_dir, tmp, 1000, **cut)
    except Refusal as e:
        return str(e)
    return None


def add_startup(proc_dir, n=4):
    """Kernels launched and run before the first step, on the markers' queue, as a framework's startup has
    them: cut by dispatches, they are a slice with no step of its own."""
    f = os.path.join(proc_dir, "dispatch.bin")
    d = np.fromfile(f, dtype=DISPATCH_DT)
    new = np.repeat(d[d["kernel_id"] == 1][:1], n)
    new["corr"], new["ext"] = 900 + np.arange(n), 0
    new["start"] = 50000 + 1000 * np.arange(n)
    new["end"] = new["start"] + 500
    new["dispatch_id"] = 1 + np.arange(n)
    d["dispatch_id"] += n
    np.concatenate([new, d]).tofile(f)
    f = os.path.join(proc_dir, "api.bin")
    a = np.fromfile(f, dtype=API_DT)
    calls = np.repeat(a[:1], n)  # a kernel launch: the first begin marker's
    calls["corr"], calls["start"], calls["end"] = new["corr"], new["start"] - 50, new["start"] - 10
    np.concatenate([calls, a]).tofile(f)


def cannot_be_cut(tmp):
    """The two cases a slice cannot see: the rule decided by a step of another slice, and a kernel that belongs
    to a step of another slice."""
    side = 5  # the fixture's kernel on the queue without markers
    # one step without its host window: every kernel of the process goes by its time on the GPU, also in the
    # slices whose own steps have theirs
    g = os.path.join(tmp, "norule", "host-100")
    make(g, rank=0, engine=True, side_late=True)
    steps_tsv(g, lambda s, t, f: None if (s, f.get("_cpu")) == (3, 2) else t)
    an = plan_agrees("a process with a step without its host window", g)
    check(
        an.cpu_rule is False and not (an.step[an.proc.d["kernel_id"] == side] >= 0).any(),
        "its kernels go by their time on the GPU: the late ones on the other queue are in no step",
    )
    compare("a process with a step without its host window", g, tmp, 7, steps_per_slice=1)
    compare("a process with a step without its host window", g, tmp, 7, steps_per_slice=2)

    # by time on the GPU: the same process, its side kernels run inside the step after theirs
    h = os.path.join(tmp, "gpu", "host-100")
    make(h, rank=0, engine=True, side_late=True)
    steps_tsv(h, lambda s, t, f: None if (s, f.get("_cpu")) == (3, 2) else t)
    f = os.path.join(h, "dispatch.bin")
    d = np.fromfile(f, dtype=DISPATCH_DT)
    late = d["kernel_id"] == side
    d["start"][late] += 2000
    d["end"][late] += 2000
    d.tofile(f)
    an = plan_agrees("a process whose kernels run in the step after theirs", h)
    check(
        an.step[an.proc.d["kernel_id"] == side].tolist() == [1, 2, 3, 4, -1],
        "in the whole process, each side kernel is in the step after the one that launched it",
    )
    msg = refused(h, tmp, steps_per_slice=1)
    check(
        msg is not None
        and "it cannot be built in slices: 1 kernels of one slice belong to a step of another slice (step 1 among them)"
        in msg
        and msg.endswith("build it whole, without --slice-dispatches"),
        f"a slice a step: refused ({msg})",
    )
    check(refused(h, tmp, steps_per_slice=2) is not None, "two steps a slice: refused too (steps 1 and 2 are apart)")
    compare("a process whose kernels run in the step after theirs", h, tmp, 7, steps_per_slice=1000)  # one slice

    # by the launch's time on the host: step 2's host window opens before step 1's side kernel is launched
    i = os.path.join(tmp, "host", "host-100")
    make(i, rank=0, engine=True, side_late=True)
    times = {}
    steps_tsv(i, lambda s, t, f: times.setdefault((s, f.get("_cpu")), t))
    steps_tsv(i, lambda s, t, f: times[(1, 2)] - 700 if (s, f.get("_cpu")) == (2, 1) else t)
    an = plan_agrees("a process with a launch inside the next step's host window", i)
    check(
        an.cpu_rule is True and an.step[an.proc.d["kernel_id"] == side].tolist() == [0, 2, 2, 3, 4],
        "in the whole process, step 1's side kernel is step 2's, by its launch's time on the host",
    )
    msg = refused(i, tmp, steps_per_slice=1)
    check(
        msg is not None and "1 kernels of one slice belong to a step of another slice (step 2 among them)" in msg,
        f"a slice a step: refused ({msg})",
    )
    check(refused(i, tmp, steps_per_slice=2) is not None, "two steps a slice: refused too (steps 1 and 2 are apart)")
    # steps 1 and 2 in one slice: the kernel's step is one of its own slice's, and the slices are the whole
    compare("a process with a launch inside the next step's host window", i, tmp, 7, steps_per_slice=3)


def main(layout="ROCm"):
    with tempfile.TemporaryDirectory() as tmp:
        a = os.path.join(tmp, "serve", "host-100")
        make(a, rank=0, engine=True, side_late=True)
        plan_agrees("a ROCm process", a)
        compare("a ROCm process", a, tmp, 7, steps_per_slice=2)
        compare("a ROCm process", a, tmp, 1000, dispatches_per_slice=10)
        compare("a ROCm process", a, tmp, 3, steps_per_slice=1)
        # startup before the first step: cut by dispatches, a slice with no step, whose kernels are outside any
        c = os.path.join(tmp, "startup", "host-100")
        make(c, rank=0, engine=True, side_late=True)
        add_startup(c)
        an = plan_agrees("a ROCm process with startup", c)
        check(
            an.report["steps"]["kernels_outside_any_step"] == 4
            and an.report["steps"]["kernels_outside_any_step_before_first_engine_step"] == 4,
            "its four kernels before the first step are outside any step, before the first engine step",
        )
        compare("a ROCm process with startup", c, tmp, 7, dispatches_per_slice=3)
        check(LAST["nostep"] == 1, "cut by dispatches, its first slice has no step of its own")
        compare("a ROCm process with startup", c, tmp, 7, steps_per_slice=2)
        cannot_be_cut(tmp)
        p, b = synthetic_rank(tmp, layout)
        check(p.returncode == 0, f"a synthetic rank is made ({p.stderr.strip()[-120:]})")
        plan_agrees(f"a synthetic {layout} rank", b)
        w = compare(f"a synthetic {layout} rank", b, tmp, 5000, steps_per_slice=150)
        check(
            int((w["graph"] >= 0).sum()) > 0
            and int(w["replay"].max()) > 0
            and int((w["kind"] != 0).sum()) > 0
            and len(np.unique(w["coll"])) > 1,
            "the rank has graph replays, copies and collective calls for the columns to differ in",
        )
        compare(f"a synthetic {layout} rank", b, tmp, 977, dispatches_per_slice=10000)
        compare(f"a synthetic {layout} rank", b, tmp, 100000, steps_per_slice=1000)  # one slice: the whole process
        # a counter step as a slice's last step (the rank has one every 100 steps): the step after it, the next
        # slice's first, is left out of timing too
        compare(f"a synthetic {layout} rank", b, tmp, 100000, steps_per_slice=101)
        check(
            (CENSUS[b][0] or {}).get("counter_steps_left_out", 0) > 0 and any(r[9] for r in CENSUS[b][0]["load"]),
            "the rank has counter steps, for the census part's two flags to differ in",
        )
        for d in sys.argv[1:]:
            plan_agrees(os.path.basename(d.rstrip("/")), d)
            compare(os.path.basename(d.rstrip("/")), d, tmp, 200000, dispatches_per_slice=150000)
            compare(os.path.basename(d.rstrip("/")), d, tmp, 50000, steps_per_slice=100)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    status = main()
    sys.exit(status)
