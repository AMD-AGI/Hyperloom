# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of a windowed export made from slices (ruppell.export.window).

    PYTHONPATH=python python3 tests/test_export_window_offline.py [RUN_DIR ...]

`ruppell export --steps A:B` analyses, for each process, the slice that holds the window, and reads the run's
validation report from the run database. On a ROCm-layout run of two ranks (test_offline.make) and a synthetic
run of two ranks (ruppell.view.synth), for windows at the start, the middle and the end, with slices of a
few steps and of thousands of dispatches:
- the processes are analysed in slices (not whole);
- the Chrome trace is the one made from whole processes, byte for byte: every event, the flow and range ids,
  the replay numbers;
- so is the report the trace carries.
And where a window cannot be made from slices, every process is analysed whole and one line says why: a
database built in slices, and no DuckDB.

The PyTorch-profiler form of a window (`ruppell tracelens --steps A:B`, `ruppell export --format torch --steps
A:B`) is made from the same slices, with no database: each rank's file, LIMITATIONS.md and the one process's
trace are the ones made from whole processes, byte for byte. So are the files of steps picked over the run
(`ruppell tracelens --kind K --max-steps N`), made from the slices that hold the picked steps: the steps picked
from the markers and the step fields are the ones picked from a whole analysis.
With RUN_DIR arguments, the same comparison on those runs (a recorded run).
"""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, "..", "python"))
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

from ruppell.engine import Analysis, Proc, process_dirs
from ruppell.export import chrome, torch_profiler, window
from ruppell.refusal import MissingDependency
from test_offline import make

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def whole(run, steps):
    """The export as it is made from whole processes."""
    load = window.load
    window.load = lambda *a, **k: None
    try:
        return chrome.build(run, steps=steps)
    finally:
        window.load = load


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return f"event {i}: {json.dumps(x)[:160]} | whole: {json.dumps(y)[:160]}"
    return f"{len(a)} events against {len(b)}"


def compare(name, run, steps, floor, sliced=None):
    win = window.load(run, steps, floor)
    got, want = chrome.build(run, steps=steps, floor=floor), whole(run, steps)
    how = f"{name}, steps {steps[0]}..{steps[1]} (a floor of {floor} dispatches)"
    n = None if win is None else win["sliced"]
    check(
        win is not None and (n == sliced if sliced is not None else n > 0),
        f"{how}: {n} of {len(process_dirs(run))} processes are analysed in a slice"
        + ("" if win is None else f" ({[len(a.proc.d) for a in win['analyses']]} dispatches held)"),
    )
    same = json.dumps(got["traceEvents"]) == json.dumps(want["traceEvents"])
    kinds = {}
    for e in want["traceEvents"]:
        kinds[e.get("cat", e["ph"])] = kinds.get(e.get("cat", e["ph"]), 0) + 1
    check(
        same,
        f"{how}: the trace is the one made from whole processes, byte for byte ({len(want['traceEvents'])} events: "
        f"{kinds})" + ("" if same else " DIFFER " + first_difference(got["traceEvents"], want["traceEvents"])),
    )
    rg, rw = json.dumps(got["otherData"]), json.dumps(want["otherData"])
    check(
        rg == rw,
        f"{how}: the report the trace carries is the whole run's, byte for byte ({len(rw)} bytes)"
        + (
            ""
            if rg == rw
            else f" DIFFER at byte {next((i for i, (x, y) in enumerate(zip(rg, rw)) if x != y), -1)}: "
            f"{rg[max(0, next((i for i, (x, y) in enumerate(zip(rg, rw)) if x != y), 0) - 80) :][:200]}"
        ),
    )
    return want


def compare_torch(name, run, steps, floor, tmp):
    """The PyTorch-profiler form of a window: every rank's file (tracelens) and one process's trace (export
    --format torch), from slices against whole processes."""
    how = f"{name}, steps {steps[0]}..{steps[1]} (a floor of {floor} dispatches), the PyTorch-profiler form"
    dirs = {k: os.path.join(tmp, f"tl_{k}") for k in ("slices", "whole")}
    for d in dirs.values():
        shutil.rmtree(d, ignore_errors=True)
    held = [len(a.proc.d) for a in window.analyses(run, steps, floor) if getattr(a.proc, "plan", None) is not None]
    got = torch_profiler.write_ranks(run, dirs["slices"], steps=steps, floor=floor)
    last = len(got) - 1
    one = torch_profiler.build(run, process=last, steps=steps, floor=floor)
    analyses = window.analyses
    window.analyses = lambda run_dir, steps, floor=None, dirs=None: [
        Analysis(Proc(d)) for d in (process_dirs(run_dir) if dirs is None else dirs)
    ]
    try:
        want = torch_profiler.write_ranks(run, dirs["whole"], steps=steps)
        one_whole = torch_profiler.build(run, process=last, steps=steps)
    finally:
        window.analyses = analyses
    files = sorted(os.listdir(dirs["whole"]))
    same, size = sorted(os.listdir(dirs["slices"])) == files, 0
    for f in files:
        with open(os.path.join(dirs["whole"], f), "rb") as x, open(os.path.join(dirs["slices"], f), "rb") as y:
            w = x.read()
            same &= w == y.read()
            size += len(w)
    kernels = sum(1 for e in one_whole["traceEvents"] if e.get("cat") == "kernel")
    check(
        same and len(held) > 0 and [os.path.basename(p) for p in got] == [os.path.basename(p) for p in want],
        f"{how}: every rank's file and LIMITATIONS.md are the ones made from whole processes, byte for byte "
        f"({files}, {size} bytes), from slices of {held} dispatches",
    )
    check(
        json.dumps(one) == json.dumps(one_whole) and kernels > 0,
        f"{how}: one process's trace is the one made from the whole process ({len(one_whole['traceEvents'])} events, "
        f"{kernels} kernels)",
    )


def compare_kind(name, run, steps, kind, max_steps, floor, tmp, slices=None):
    """`tracelens --kind K --max-steps N`: the steps picked, and every rank's file, from the slices that hold
    them against whole processes."""
    how = f"{name}, up to {max_steps} {kind} steps{'' if steps is None else f' of {steps[0]}..{steps[1]}'} (a floor of {floor})"
    kd = [d for d in process_dirs(run) if os.path.getsize(os.path.join(d, "dispatch.bin"))]
    want_only = torch_profiler.pick_steps(Analysis(Proc(kd[0])), steps, kind, max_steps)
    only = window.pick(kd[0], steps, kind, max_steps)
    check(
        only == want_only and len(only) > 0,
        f"{how}: the steps picked from the markers and the step fields are the "
        f"ones picked from the whole analysis ({len(only)}: {only[:6]}{'...' if len(only) > 6 else ''})",
    )
    got_a = window.picked(run, only, floor, kd)
    held = [(len(a.proc.d), len(a.proc.plan.picked_slices)) for a in got_a if getattr(a.proc, "plan", None) is not None]
    dirs = {k: os.path.join(tmp, f"tk_{k}") for k in ("slices", "whole")}
    for d in dirs.values():
        shutil.rmtree(d, ignore_errors=True)
    got = torch_profiler.write_ranks(run, dirs["slices"], steps=steps, kind=kind, max_steps=max_steps, floor=floor)
    picked = window.picked
    window.picked = lambda run_dir, only, floor=None, dirs=None: [
        Analysis(Proc(d)) for d in (process_dirs(run_dir) if dirs is None else dirs)
    ]
    try:
        want = torch_profiler.write_ranks(run, dirs["whole"], steps=steps, kind=kind, max_steps=max_steps)
    finally:
        window.picked = picked
    files = sorted(os.listdir(dirs["whole"]))
    same, size = sorted(os.listdir(dirs["slices"])) == files, 0
    for f in files:
        with open(os.path.join(dirs["whole"], f), "rb") as x, open(os.path.join(dirs["slices"], f), "rb") as y:
            w = x.read()
            same &= w == y.read()
            size += len(w)
    check(
        same
        and len(held) > 0
        and (slices is None or all(n == slices for _, n in held))
        and [os.path.basename(p) for p in got] == [os.path.basename(p) for p in want],
        f"{how}: every rank's file and LIMITATIONS.md are the ones made from whole processes, byte for byte "
        f"({files}, {size} bytes), from (dispatches, slices) {held}",
    )


def layout_args(layout: str) -> list:
    """The generator's arguments for a record layout: none for ROCm's, its default."""
    return [] if layout == "ROCm" else ["--platform", layout.lower()]


def main(layout="ROCm"):
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["RUPPELL_DB_DIR"] = os.path.join(tmp, "db")  # no database is left beside a run
        run = os.path.join(tmp, "serve")
        make(os.path.join(run, "host-100"), rank=0, engine=True, side_late=True)
        make(os.path.join(run, "host-101"), rank=1, engine=True, side_late=True)
        compare("a ROCm run of two ranks", run, (1, 2), 1, sliced=2)
        compare("a ROCm run of two ranks", run, (0, 0), 1, sliced=2)
        compare("a ROCm run of two ranks", run, (4, 4), 1, sliced=2)
        compare("a ROCm run of two ranks", run, (3, 9), 1, sliced=2)
        compare_torch("a ROCm run of two ranks", run, (1, 2), 1, tmp)
        compare_torch("a ROCm run of two ranks", run, (0, 0), 1, tmp)
        compare_torch("a ROCm run of two ranks", run, (3, 9), 1, tmp)
        w = compare("a ROCm run of two ranks", run, (7, 9), 1, sliced=2)
        check(
            not [e for e in w["traceEvents"] if e["ph"] == "X"],
            "a window with no step of the run: no slice in the trace",
        )
        # the command, with the floor it has: the slice is every step, and the files are the whole path's
        out = os.path.join(tmp, "trace.json")
        p = subprocess.run(
            [sys.executable, "-m", "ruppell", "export", run, "--steps", "1:2", "-o", out],
            env={**os.environ, "PYTHONPATH": PYTHON_DIR},
            capture_output=True,
            text=True,
            timeout=600,
        )
        want = whole(run, (1, 2))
        with open(out) as f:
            trace = f.read()
        with open(os.path.join(run, "report.json")) as f:
            rep = f.read()
        check(
            p.returncode == 0
            and trace == json.dumps(want, separators=(",", ":"))
            and rep == json.dumps(want["otherData"]["ruppell"], indent=2),
            f"`ruppell export RUN --steps 1:2` writes the whole path's trace.json and report.json ({p.stderr.strip()[-200:]})",
        )

        # steps picked over a run: two decode steps with three prefill steps between them, two slices as one
        mixed = os.path.join(tmp, "mixed")
        kinds = ["decode", "prefill", "prefill", "prefill", "decode"]
        make(os.path.join(mixed, "host-100"), rank=0, engine=True, side_late=True, kinds=kinds)
        make(os.path.join(mixed, "host-101"), rank=1, engine=True, side_late=True, kinds=kinds)
        compare_kind("a ROCm run of two ranks", mixed, None, "decode", 0, 1, tmp, slices=2)
        compare_kind("a ROCm run of two ranks", mixed, (1, 3), "prefill", 2, 1, tmp)
        for kw in ({"kind": "mixed"}, {"kind": "decode", "steps": (1, 3)}):
            try:
                torch_profiler.write_ranks(mixed, os.path.join(tmp, "none"), **kw)
                check(False, f"no traced step of the kind ({kw}): refused")
            except ValueError as e:
                check(
                    str(e) == f"no traced {kw['kind']} steps in {kw.get('steps')}",
                    f"no traced step of the kind ({kw}): refused as from whole processes ({e})",
                )
        synth = os.path.join(tmp, "synth")
        p = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruppell.view.synth",
                synth,
                "--ranks",
                "2",
                "--steps",
                "600",
                "--layers",
                "6",
                "--ops",
                "--seed",
                "36",
            ]
            + layout_args(layout),
            env={**os.environ, "PYTHONPATH": PYTHON_DIR},
            capture_output=True,
            text=True,
            timeout=600,
        )
        check(p.returncode == 0, f"a synthetic {layout} run of two ranks is made ({p.stderr.strip()[-120:]})")
        w = compare(f"a synthetic {layout} run", synth, (100, 120), 1, sliced=2)
        graphs = [e["args"]["graph"]["replay"] for e in w["traceEvents"] if "graph" in e.get("args", {})]
        check(
            len(graphs) > 0 and min(graphs) > 0 and any("id" in e and e["ph"] == "s" for e in w["traceEvents"]),
            f"the window has graph replays numbered from the process's start ({min(graphs) if graphs else None} to "
            f"{max(graphs) if graphs else None}) and flows, for the two to differ in",
        )
        compare(f"a synthetic {layout} run", synth, (100, 120), 5000, sliced=2)
        compare(f"a synthetic {layout} run", synth, (0, 10), 1, sliced=2)
        compare(f"a synthetic {layout} run", synth, (585, 599), 1, sliced=2)
        compare(f"a synthetic {layout} run", synth, (298, 302), 1, sliced=2)
        compare_torch(f"a synthetic {layout} run", synth, (100, 120), 1, tmp)
        compare_torch(f"a synthetic {layout} run", synth, (100, 120), 5000, tmp)
        compare_torch(f"a synthetic {layout} run", synth, (0, 10), 1, tmp)
        compare_torch(f"a synthetic {layout} run", synth, (585, 599), 1, tmp)
        compare_torch(f"a synthetic {layout} run", synth, (298, 302), 1, tmp)
        compare_kind(f"a synthetic {layout} run", synth, None, "decode", 8, 1, tmp, slices=8)
        compare_kind(f"a synthetic {layout} run", synth, None, "decode", 8, 8000, tmp)
        compare_kind(f"a synthetic {layout} run", synth, (100, 400), "decode", 5, 1, tmp)
        compare_kind(f"a synthetic {layout} run", synth, None, "prefill", 3, 1, tmp)
        compare_kind(f"a synthetic {layout} run", synth, None, "mixed", 0, 1, tmp)

        # a database built in slices keeps no report of a process: every process whole, and a line that says so
        other = os.path.join(tmp, "other")
        shutil.copytree(synth, other)
        os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = "10000"
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                win = window.load(other, (100, 120), 1)
                got = chrome.build(other, steps=(100, 120), floor=1)
        finally:
            del os.environ["RUPPELL_DB_SLICE_DISPATCHES"]
        said = [ln for ln in err.getvalue().splitlines() if ln.startswith("ruppell export:")]
        check(
            win is None
            and len(said) == 2
            and "built in slices" in said[0]
            and "analysed whole" in said[0]
            and json.dumps(got) == json.dumps(whole(other, (100, 120))),
            f"a database built in slices: every process is analysed whole, and one line says why ({said[:1]})",
        )
        # no DuckDB: the same
        from ruppell.db import builder

        need = builder.need

        def no_duckdb():
            raise MissingDependency("ruppell's database needs duckdb and pyarrow")

        builder.need = no_duckdb
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                win = window.load(synth, (100, 120), 1)
        finally:
            builder.need = need
        check(
            win is None and "needs duckdb and pyarrow" in err.getvalue() and err.getvalue().count("\n") == 1,
            f"no DuckDB: every process is analysed whole, and one line says why ({err.getvalue().strip()[:120]})",
        )

        for run_dir in sys.argv[1:]:
            name = os.path.basename(run_dir.rstrip("/"))
            a = next(a for a in (Analysis(Proc(d)) for d in process_dirs(run_dir)) if len(a.proc.d) and a.step_list)
            ids = sorted(s["step"] for s in a.step_list if s["fields"].get("phase") == "engine") or sorted(
                s["step"] for s in a.step_list
            )
            del a
            mid = ids[len(ids) // 2]
            compare(name, run_dir, (mid, mid + 40), 100000)
            compare_torch(name, run_dir, (mid, mid + 40), 100000, tmp)
            compare_torch(name, run_dir, (ids[0], ids[0] + 5), 1, tmp)
            compare_torch(name, run_dir, (ids[-1] - 5, ids[-1]), 1, tmp)
            compare_kind(name, run_dir, None, "decode", 24, 1, tmp)
            compare_kind(name, run_dir, None, "decode", 24, 100000, tmp)
            compare_kind(name, run_dir, (ids[0], mid), "prefill", 4, 1, tmp)
            compare(name, run_dir, (ids[0], ids[0] + 5), 1)
            compare(name, run_dir, (ids[-1] - 5, ids[-1]), 1)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    status = main()
    sys.exit(status)
