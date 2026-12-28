# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of ruppell.slices: a traced process's records, a slice at a time.

    PYTHONPATH=python python3 tests/test_slices_offline.py [PROC_DIR ...]

On a small ROCm-layout process (test_offline.make) and a synthetic rank (ruppell.view.synth), cut
every few steps, and by a number of dispatches a slice:
- the slices' rows partition each record file: every dispatch, API call and copy is in exactly one slice, and a
  slice's records are the file's;
- every step is in exactly one slice;
- the analysis of each slice gives the whole process's results, dispatch for dispatch: scope, attribution,
  collective, step, graph (by its capture), node, replay (up to a shift per graph), launch point, the CPU op and
  the NVTX range (through the slice's row numbers), and the copies';
- one slice (more steps than the process has) is the whole process.
NCCL's pairing counts from the start of the run, and is carried across slices separately.

A process cut around a window of steps (``SlicePlan(path, window=(A, B))``), for a reader of the window:
- the window's span is the one the exporters take from the whole analysis, and from the slice's;
- the slice holds every dispatch, API call, copy, op and range that starts inside the span;
- inside the span, the slice's analysis gives the whole process's results, dispatch for dispatch and copy for
  copy;
- the plan knows each record file's first time over the whole process.
And a process cut around steps picked over the run (``SlicePlan(path, picked=[...])``), analysed as the slices
that hold them, as one: it holds every dispatch the whole analysis puts in a picked step, and for the records
of those steps its results are the whole process's, but for what is numbered across the process (NCCL's task,
a replay's number).
With PROC_DIR arguments, the window's and the picked steps' checks on those processes too (a recorded run).
"""

import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, "..", "python"))
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

import numpy as np

from ruppell.engine import Analysis, Proc
from ruppell.slices import SlicePlan
from test_offline import make

PASSED, FAILED = [], []
PER_DISPATCH = (
    "scope",
    "how",
    "coll",
    "step",
    "step_rule",
    "outside_owner",
    "node",
    "launch_ts",
    "launch_tid",
    "untimed",
    "nccl_task",
)


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def by_capture(an, graph):
    caps = np.array([g["capture"] for g in an.graphs] + [-9], np.int64)
    return np.where(graph >= 0, caps[np.clip(graph, 0, len(caps) - 1)], -9)


def results_differ(an, sp, whole, differ, m=None, cm=None):
    """Adds to ``differ``, result by result, how many of a slice's dispatches (those ``m`` marks; all) and of
    its copies (those ``cm`` marks; all) have another result than the whole process's analysis gives them."""
    idx = sp.rows.get("dispatch.bin", np.zeros(0, np.int64))
    m = np.ones(len(idx), bool) if m is None else m

    def add(key, x, y, mask=m):
        differ[key] = differ.get(key, 0) + int((np.asarray(x)[mask] != np.asarray(y)[mask]).sum())

    for k in PER_DISPATCH:
        add(k, getattr(an, k), getattr(whole, k)[idx])
    add(
        "is_replayed",
        getattr(an, "is_replayed", np.zeros(len(idx), bool)),
        getattr(whole, "is_replayed", np.zeros(len(whole.proc.d), bool))[idx],
    )
    for k, f in (("cpu_op", "ops.bin"), ("nvtx", "ranges.bin")):
        loc, rows = getattr(an, k), sp.rows.get(f, np.zeros(0, np.int64))
        glob = np.where(loc >= 0, rows[np.clip(loc, 0, max(len(rows) - 1, 0))] if len(rows) else -1, -1)
        add(k, glob, getattr(whole, k)[idx])
    gl, gw = by_capture(an, an.graph), by_capture(whole, whole.graph[idx])
    add("graph", gl, gw)
    both = (gl == gw) & (gl >= 0) & m
    shift = whole.replay[idx][both] - an.replay[both]
    differ["replay"] = differ.get("replay", 0) + sum(
        int((shift[gl[both] == c] != shift[gl[both] == c][0]).sum()) for c in np.unique(gl[both]).tolist()
    )
    cidx = sp.rows.get("copies.bin", np.zeros(0, np.int64))
    cm = np.ones(len(cidx), bool) if cm is None else cm
    for k in ("copy_step", "copy_scope", "copy_how"):
        if len(cidx):
            add(k, getattr(an, k), getattr(whole, k)[cidx], cm)


def compare_picked(name, proc_dir, picked, floor, whole_p, whole, slices=None):
    """A process cut around the steps ``picked``, analysed as the slices that hold them, as one."""
    plan = SlicePlan(proc_dir, picked=picked, floor=floor)
    sp = plan.picked_proc()
    an = Analysis(sp)
    how = f"{name}, {len(picked)} steps picked (a floor of {floor} dispatches)"
    idx = sp.rows.get("dispatch.bin", np.zeros(0, np.int64))
    of_picked = np.nonzero(np.isin(whole.step, np.array(picked, np.int64)))[0]
    check(
        bool(np.isin(of_picked, idx).all())
        and set(picked) <= {s["step"] for s in an.step_list}
        and plan.window_exact
        and (slices is None or len(plan.picked_slices) == slices)
        and len(sp.d) < len(whole_p.d),
        f"{how}: {len(plan.picked_slices)} slices as one ({len(sp.d)} of {len(whole_p.d)} dispatches) hold every "
        f"dispatch of the picked steps ({len(of_picked)})",
    )
    differ = {}
    m = np.isin(an.step, np.array(picked, np.int64))
    cm = np.isin(an.copy_step, np.array(picked, np.int64)) if len(sp.copies) else np.zeros(0, bool)
    results_differ(an, sp, whole, differ, m, cm)
    numbered = {k: differ.pop(k) for k in ("nccl_task", "replay")}
    bad = {k: v for k, v in differ.items() if v}
    check(
        not bad and int(m.sum()) == len(of_picked),
        f"{how}: for the picked steps' records the analysis gives the whole process's results ({len(differ)} results, "
        f"{int(m.sum())} dispatches, {int(cm.sum())} copies; numbered across the process and not held: {numbered})"
        f"{' DIFFER ' + str(bad) if bad else ''}",
    )
    return plan


def compare_window(name, proc_dir, lo, hi, floor, whole_p, whole, smaller=False):
    """A process cut around the window of steps lo..hi: what a reader of the window takes from the slice is
    what it takes from the whole process."""
    from ruppell.export.chrome import _window

    plan = SlicePlan(proc_dir, window=(lo, hi), floor=floor)
    sp = plan.window_proc()
    an = Analysis(sp)
    w0, w1 = plan.window_span
    how = f"{name}, steps {lo}..{hi} (a floor of {floor} dispatches)"
    check(
        _window(whole, (lo, hi)) == (w0, w1) and _window(an, (lo, hi)) == (w0, w1) and plan.window_exact,
        f"{how}: the window's span is the exporters', from the whole analysis and from the slice's "
        f"({(w1 - w0) / 1e6:.3f} ms)",
    )
    held, n = True, {}
    for f, attr, t in (
        ("dispatch.bin", "d", "start"),
        ("api.bin", "api", "start"),
        ("copies.bin", "copies", "start"),
        ("ops.bin", "ops", "t0"),
        ("ranges.bin", "ranges", "t0"),
    ):
        rec = getattr(whole_p, attr)
        inside = np.nonzero((rec[t] >= w0) & (rec[t] <= w1))[0] if len(rec) else np.zeros(0, np.int64)
        held &= bool(np.isin(inside, sp.rows.get(f, np.zeros(0, np.int64))).all())
        n[f.split(".")[0]] = len(inside)
    check(
        held and (not smaller or len(sp.d) < len(whole_p.d)),
        f"{how}: the slice ({len(sp.d)} of {len(whole_p.d)} dispatches, slice {plan.window_slice} of {len(plan)}) "
        f"holds every record that starts in the span ({n})",
    )
    differ = {}
    m = (sp.d["start"] >= w0) & (sp.d["start"] <= w1) if len(sp.d) else np.zeros(0, bool)
    cm = (sp.copies["start"] >= w0) & (sp.copies["start"] <= w1) if len(sp.copies) else np.zeros(0, bool)
    results_differ(an, sp, whole, differ, m, cm)
    bad = {k: v for k, v in differ.items() if v}
    steps_in = [s["step"] for s in whole.step_list if w0 <= s["start"] <= w1]
    check(
        not bad and steps_in == [s["step"] for s in an.step_list if w0 <= s["start"] <= w1],
        f"{how}: inside the span the slice's analysis gives the whole process's results ({len(differ)} results, "
        f"{int(m.sum())} dispatches, {int(cm.sum())} copies, {len(steps_in)} steps){' DIFFER ' + str(bad) if bad else ''}",
    )
    first = {
        f: (plan.first(f, t), int(getattr(whole_p, attr)[t].min()) if len(getattr(whole_p, attr)) else None)
        for f, attr, t in (("dispatch.bin", "d", "start"), ("api.bin", "api", "start"), ("ops.bin", "ops", "t0"))
    }
    check(
        all(a == b for a, b in first.values()),
        f"{how}: the plan knows each record file's first time over the "
        f"whole process{'' if all(a == b for a, b in first.values()) else ' DIFFER ' + str(first)}",
    )
    return plan


def compare(name, proc_dir, steps_per_slice, want_slices, dispatches_per_slice=None):
    whole_p = Proc(proc_dir)
    whole = Analysis(whole_p)
    if dispatches_per_slice is None:
        plan = SlicePlan(proc_dir, steps_per_slice)
        check(
            len(plan) == want_slices and plan.steps == len(whole.step_list) and plan.platform == whole_p.platform,
            f"{name}: {plan.steps} steps cut every {steps_per_slice} into {len(plan)} slices ({plan.platform})",
        )
    else:
        plan = SlicePlan(proc_dir, dispatches_per_slice=dispatches_per_slice)
        sizes = [len(plan.proc(j).d) for j in range(len(plan))]
        check(
            len(plan) == want_slices
            and all(s >= dispatches_per_slice for s in sizes[:-1])
            and max(sizes[:-1]) < 2 * dispatches_per_slice
            and sum(sizes) == len(whole_p.d),
            f"{name}: cut every {dispatches_per_slice} dispatches into {len(plan)} slices, each that many and "
            f"under twice as many, the last the rest ({min(sizes[:-1])}..{max(sizes[:-1])}, then {sizes[-1]})",
        )
    seen = {f: [] for f in ("dispatch.bin", "api.bin", "copies.bin")}
    differ = {}
    steps, records_equal = [], True
    for j in range(len(plan)):
        sp = plan.proc(j)
        an = Analysis(sp)
        idx = sp.rows.get("dispatch.bin", np.zeros(0, np.int64))
        for f in seen:
            seen[f].append(sp.rows.get(f, np.zeros(0, np.int64)))
        records_equal &= bool((sp.d == whole_p.d[idx]).all()) and bool(
            (sp.api == whole_p.api[sp.rows["api.bin"]]).all()
        )
        steps += [s["step"] for s in an.step_list]
        results_differ(an, sp, whole, differ)
    for f, attr in (("dispatch.bin", "d"), ("api.bin", "api"), ("copies.bin", "copies")):
        rows = np.concatenate(seen[f]) if seen[f] else np.zeros(0, np.int64)
        check(
            len(rows) == len(getattr(whole_p, attr))
            and np.array_equal(np.sort(rows), np.arange(len(getattr(whole_p, attr)))),
            f"{name}: every record of {f} is in exactly one slice ({len(rows)})",
        )
    check(records_equal, f"{name}: a slice's dispatches and API calls are the file's rows")
    check(sorted(steps) == sorted(s["step"] for s in whole.step_list), f"{name}: every step is in exactly one slice")
    bad = {k: v for k, v in differ.items() if v}
    check(
        not bad,
        f"{name}: each slice's analysis gives the whole process's results "
        f"({len(differ)} per-dispatch results, {len(whole_p.d)} dispatches){' DIFFER ' + str(bad) if bad else ''}",
    )
    return whole_p, whole


def layout_args(layout: str) -> list:
    """The generator's arguments for a record layout: none for ROCm's, its default."""
    return [] if layout == "ROCm" else ["--platform", layout.lower()]


def synthetic_rank(tmp: str, layout: str):
    """One rank of a synthetic run in a record layout, made below ``tmp`` by the viewer's generator (600 steps,
    six layers, with ops): the generator's finished process, and the rank's folder (None when it made none)."""
    run = os.path.join(tmp, "synth")
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruppell.view.synth",
            run,
            "--ranks",
            "2",
            "--steps",
            "600",
            "--layers",
            "6",
            "--ops",
            "--seed",
            "36",
            "--only-rank",
            "0",
        ]
        + layout_args(layout),
        env={**os.environ, "PYTHONPATH": PYTHON_DIR},
        capture_output=True,
        text=True,
        timeout=600,
    )
    made = sorted(os.listdir(run)) if os.path.isdir(run) else []
    return p, next((os.path.join(run, d) for d in made if os.path.exists(os.path.join(run, d, "dispatch.bin"))), None)


def main(layout="ROCm"):
    with tempfile.TemporaryDirectory() as tmp:
        a = os.path.join(tmp, "serve", "host-100")
        make(a, rank=0, engine=True, side_late=True)
        wp, wa = compare("a ROCm process", a, 2, 3)
        # around a window of steps: the middle, the first, the last, every step, and steps the process has not
        plan = compare_window("a ROCm process", a, 1, 2, 1, wp, wa, smaller=True)
        check(
            len(plan) == 3 and plan.window_slice == 1 and len(Analysis(plan.window_proc()).step_list) == 4,
            "the slice is the window's steps and one more on each side (steps 0 to 3 of 5), between two cuts",
        )
        compare_window("a ROCm process", a, 0, 0, 1, wp, wa, smaller=True)
        compare_window("a ROCm process", a, 4, 4, 1, wp, wa, smaller=True)
        compare_window("a ROCm process", a, 0, 100, 1, wp, wa)
        plan = compare_window("a ROCm process", a, 7, 9, 1, wp, wa, smaller=True)
        check(
            plan.window_span == (0, 0), "a window with no step of the process has an empty span: nothing starts in it"
        )
        plan = compare_picked("a ROCm process", a, [0, 4], 1, wp, wa, slices=2)
        check(
            len(plan) == 4 and plan.picked_slices == [1, 3], "two picked steps apart: two slices, with one between them"
        )
        plan = compare_window("a ROCm process", a, 2, 2, 1000, wp, wa)
        check(len(Analysis(plan.window_proc()).step_list) == 5, "a floor above the process's dispatches: every step")
        one = SlicePlan(a, 1000)
        sp = one.proc(0)
        check(
            len(one) == 1 and len(sp.d) == len(wp.d) and bool((sp.d == wp.d).all()) and len(sp.ops) == len(wp.ops),
            "more steps a slice than the process has: one slice, the whole process",
        )
        try:
            SlicePlan(a, 0)
            check(False, "slices of 0 steps are refused")
        except ValueError as e:
            check("want 1 or more" in str(e), "slices of 0 steps are refused")

        p, b = synthetic_rank(tmp, layout)
        check(p.returncode == 0, f"a synthetic rank is made ({p.stderr.strip()[-120:]})")
        wpb, wb = compare(f"a synthetic {layout} rank", b, 150, 4)
        compare_window(f"a synthetic {layout} rank", b, 100, 120, 1, wpb, wb, smaller=True)
        compare_window(f"a synthetic {layout} rank", b, 100, 120, 5000, wpb, wb, smaller=True)
        compare_window(f"a synthetic {layout} rank", b, 0, 10, 1, wpb, wb, smaller=True)
        compare_window(f"a synthetic {layout} rank", b, 585, 599, 1, wpb, wb, smaller=True)
        compare_window(f"a synthetic {layout} rank", b, 298, 302, 1, wpb, wb, smaller=True)  # across a counter step
        spread = [s["step"] for s in wb.step_list][10::60]
        compare_picked(f"a synthetic {layout} rank", b, spread, 1, wpb, wb, slices=len(spread))
        compare_picked(f"a synthetic {layout} rank", b, spread, 8000, wpb, wb)
        compare_picked(f"a synthetic {layout} rank", b, [100, 101, 102, 400], 1, wpb, wb, slices=2)
        plan = SlicePlan(b, 150)
        paired = int((wb.nccl_task >= 0).sum())
        check(
            paired > 0
            and sum(plan.nccl_total.values()) >= paired
            and plan.nccl_seen[0] == {}
            and sum(plan.nccl_seen[-1].values()) > 0,
            f"NCCL's pairing is carried by the plan: {paired} kernels paired, {dict(plan.nccl_total)} eager NCCL "
            f"kernels in all, {dict(plan.nccl_seen[-1])} before the last slice",
        )
        compare(f"a synthetic {layout} rank, by dispatches", b, None, 5, dispatches_per_slice=10000)
        # a counter step as a slice's last: the step after it, left out of timing, is the next slice's first
        import shutil

        c = os.path.join(tmp, "counter", os.path.basename(b))
        shutil.copytree(b, c)
        # (cut every 120 steps: the rank has counter steps of its own every 100, and the step after must not be one)
        in0 = {s["step"] for s in Analysis(SlicePlan(b, 120).proc(0)).step_list}
        at = max(i for i, s in enumerate(wb.step_list) if s["step"] in in0)  # the first slice's last step, in time
        last, nxt = wb.step_list[at], wb.step_list[at + 1]
        with open(os.path.join(c, "steps.tsv"), "a") as f:
            f.write(f"{last['step']}\t{last['start']}\t" + '{"counters": "memory"}\n')
        _, wc = compare("a rank with a counter step", c, 120, 5)
        cplan = SlicePlan(c, 120)
        s0 = {s["step"] for s in Analysis(cplan.proc(0)).step_list}
        s1 = {s["step"] for s in Analysis(cplan.proc(1)).step_list}
        check(
            last["step"] in wc.counter_step_ids
            and nxt["step"] in wc.after_counter_step_ids
            and last["step"] in s0
            and nxt["step"] in s1,
            "a counter step is a slice's last, and the step after it the next slice's first",
        )
        check(
            cplan.after_counter_steps == wc.after_counter_step_ids and int(wc.untimed.sum()) > int(wb.untimed.sum()),
            f"the plan's steps after a counter step are the whole analysis's ({len(cplan.after_counter_steps)} steps, "
            f"{int(wc.untimed.sum())} dispatches left out of timing)",
        )
        check(
            plan.after_counter_steps == wb.after_counter_step_ids,
            f"and on the rank as it was made ({len(plan.after_counter_steps)} steps)",
        )
        check(
            SlicePlan(a, 2).after_counter_steps == set() and not SlicePlan(a, 2).nccl_total,
            "a process without counter steps or NCCL records has nothing for the plan to tell",
        )
        compare("a ROCm process, by dispatches", a, None, 3, dispatches_per_slice=10)
        for kw in ({}, {"steps_per_slice": 2, "dispatches_per_slice": 10}):
            try:
                SlicePlan(a, **kw)
                check(False, f"a slice's size given {len(kw)} ways is refused")
            except ValueError as e:
                check("give one" in str(e), f"a slice's size given {len(kw)} ways is refused")
        for kw in ({"steps_per_slice": 2, "window": (0, 1)},):
            try:
                SlicePlan(a, **kw)
                check(False, "a size and a window together are refused")
            except ValueError as e:
                check("give one" in str(e), f"a slice's size given {len(kw)} ways is refused")
        # records in a format this ruppell does not read: the plan refuses them before it maps the files, as a
        # whole process's analysis does
        import json

        from ruppell import formats
        from ruppell.refusal import Refusal

        meta_path = os.path.join(a, "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        with open(meta_path, "w") as f:
            json.dump({**meta, "record_format": "ruppell.records/999"}, f)
        try:
            SlicePlan(a, 2)
            check(False, "a plan over records in another format is refused")
        except Refusal as e:
            check(
                "ruppell.records/999" in str(e) and formats.RECORDS in str(e),
                "a plan over records in another format is refused, naming both formats",
            )
        with open(meta_path, "w") as f:
            json.dump({**meta, "record_format": formats.RECORDS}, f)
        check(len(SlicePlan(a, 2)) == 3, "and records that name this ruppell's format are cut as before")
        for d in sys.argv[1:]:
            wpd = Proc(d)
            wd = Analysis(wpd)
            nm = os.path.basename(d.rstrip("/"))
            ids = sorted(s["step"] for s in wd.step_list if s["fields"].get("phase") == "engine") or sorted(
                s["step"] for s in wd.step_list
            )
            mid = ids[len(ids) // 2]
            compare_window(nm, d, mid, mid + 40, 100000, wpd, wd, smaller=True)
            compare_window(nm, d, ids[0], ids[0] + 5, 1, wpd, wd, smaller=True)
            compare_window(nm, d, ids[-1] - 5, ids[-1], 1, wpd, wd, smaller=True)
            compare_picked(nm, d, ids[20 :: len(ids) // 24][:24], 1, wpd, wd)
            compare_picked(nm, d, ids[20 :: len(ids) // 24][:24], 100000, wpd, wd)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    status = main()
    sys.exit(status)
