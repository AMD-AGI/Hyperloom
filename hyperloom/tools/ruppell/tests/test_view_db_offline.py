# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The viewer's index folded into the run database, offline.

    PYTHONPATH=python python3 tests/test_view_db_offline.py

On the viewer's synthetic run (ruppell/view/synth.py, as tests/test_view.py makes it), the bundle
is built three ways and must be the same: analysed here, process by process (RUPPELL_INDEX_DB=0,
the index without the database); by the database's workers, when the index builds the database; by the
index's own workers, when the database is current. Every column byte for byte, every meta.json,
index.json but for its timing, and birdeye's table but for the database's own facts. And the
database the index built equals the one `ruppell db` builds.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

PASS = FAIL = 0


def check(ok, what):
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL: {what}")


def bundle(run, keep, db_on):
    """Index ``run`` (RUPPELL_INDEX_DB on or off) and keep its bundle at ``keep``."""
    from ruppell.view import index as vindex

    shutil.rmtree(os.path.join(run, "view"), ignore_errors=True)
    old = os.environ.pop("RUPPELL_INDEX_DB", None)
    if not db_on:
        os.environ["RUPPELL_INDEX_DB"] = "0"
    logs = []
    try:
        ix = vindex.build(run, log=logs.append)
    finally:
        os.environ.pop("RUPPELL_INDEX_DB", None)
        if old is not None:
            os.environ["RUPPELL_INDEX_DB"] = old
    shutil.copytree(os.path.join(run, "view"), keep)
    return ix, logs


def files(d):
    return sorted(os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs)


def same_bundle(a, b, what):
    fa, fb = files(a), files(b)
    check(fa == fb, f"{what}: the same files ({sorted(set(fa) ^ set(fb))[:6]})")
    differ = []
    for f in sorted(set(fa) & set(fb)):
        pa_, pb_ = os.path.join(a, f), os.path.join(b, f)
        if os.path.basename(f) == "index.json":
            ja, jb = (json.loads(Path(p).read_text()) for p in (pa_, pb_))
            for j in (ja, jb):
                for k in ("built_s", "from_database"):
                    j.pop(k, None)
                # one finding is the report's rule and needs the run database (small GEMMs): an index built
                # without it says so in findings_not_run; main() holds both sides
                j["findings"] = [x for x in j.get("findings") or [] if x["id"] != "small_gemm"]
                j["findings_not_run"] = [x for x in j.get("findings_not_run") or [] if x["id"] != "small_gemm"]
            ok = ja == jb
        elif os.path.basename(f) == "kernels.json":
            ja, jb = (json.loads(Path(p).read_text()) for p in (pa_, pb_))
            for j in (ja, jb):
                for k in ("database", "t0_ns"):  # the database's facts about itself
                    j["info"].pop(k, None)
            ok = ja == jb
        else:
            ok = Path(pa_).read_bytes() == Path(pb_).read_bytes()
        if not ok:
            differ.append(f)
    check(not differ, f"{what}: every file the same ({len(fa)} files; differ: {differ[:8]})")
    return len(fa)


def main():
    from ruppell import db
    from ruppell.birdeye import load
    from ruppell.view import synth

    with tempfile.TemporaryDirectory() as tmp:
        run = os.path.join(tmp, "run")
        synth.make(run, ranks=3, steps=120, layers=4, ops=True, seed=1, mixed_every=10, stall_every=2)
        # and a process that ran no kernels (a serving run's API server): its API calls, nothing else
        first = sorted(d for d in os.listdir(run) if d.startswith("synth-"))[0]
        idle = os.path.join(run, "synth-99999")
        shutil.copytree(os.path.join(run, first), idle)
        for f in os.listdir(idle):
            if f not in ("meta.json", "api.bin", "api_ops.tsv"):
                open(os.path.join(idle, f), "wb").close()
        m = json.loads(Path(idle, "meta.json").read_text())
        m["pid"] = 99999
        Path(idle, "meta.json").write_text(json.dumps(m))
        p = db.db_path(run)
        if os.path.exists(p):
            os.remove(p)
        ix_a, _ = bundle(run, os.path.join(tmp, "a"), db_on=False)
        check(not ix_a["from_database"] and not os.path.exists(p), "RUPPELL_INDEX_DB=0: every process analysed here")
        ix_b, logs_b = bundle(run, os.path.join(tmp, "b"), db_on=True)
        check(
            ix_b["from_database"]
            and os.path.exists(p)
            and any("built, with the index's columns" in x for x in logs_b)
            and sum("in a worker" in x for x in logs_b) == 3,
            f"the database built with the index's columns ({logs_b[:2]})",
        )
        ix_c, logs_c = bundle(run, os.path.join(tmp, "c"), db_on=True)
        check(
            ix_c["from_database"] and any(": current" in x for x in logs_c),
            "the database current: the index's own workers",
        )
        n = same_bundle(os.path.join(tmp, "a"), os.path.join(tmp, "b"), "from the database's build")
        same_bundle(os.path.join(tmp, "a"), os.path.join(tmp, "c"), "from the index's workers")
        check(n > 50 and ix_a["stats"] and ix_b["stats"], f"a full bundle ({n} files) with birdeye's table")
        # the finding of small GEMMs is the report's rule, from the database: there with it, not run without it
        why = [x.get("why", "") for x in ix_a["findings_not_run"] if x["id"] == "small_gemm"]
        got = {
            name: [x for x in ix["findings"] if x["id"] == "small_gemm"]
            for name, ix in (("a", ix_a), ("b", ix_b), ("c", ix_c))
        }
        # its rates are means over the op's calls, summed on several threads: their last digits can differ between
        # two builds, so the two database builds are held on what is counted
        counted = {
            name: [(o["op"], o["shape"], o["dtype"], o["count"], o["ns"]) for x in v for o in x["occurrences"]]
            for name, v in got.items()
        }
        check(
            not got["a"]
            and why
            and "run database" in why[0]
            and len(got["b"]) == 1
            and len(got["c"]) == 1
            and counted["b"]
            and counted["b"] == counted["c"]
            and not any(x["id"] == "small_gemm" for x in ix_b["findings_not_run"]),
            f"small GEMMs: the finding with the database ({len(got['b'][0]['occurrences']) if got['b'] else 0} shapes), "
            f"not run without it ({why[0] if why else None})",
        )
        # the database the index built equals `ruppell db`'s
        t1 = load(run)
        api1 = db.connect(run).execute("SELECT count(*), sum(end_ns - start_ns) FROM api").fetchall()
        os.remove(p)
        db.ensure(run)
        t2 = load(run)
        api2 = db.connect(run).execute("SELECT count(*), sum(end_ns - start_ns) FROM api").fetchall()
        check(
            all(np.array_equal(t1.c[k], t2.c[k]) for k in t1.c) and t1.names == t2.names and api1 == api2,
            f"the index's database equals ruppell db's ({len(t1)} rows, API {api1})",
        )
    print(f"view db offline: {PASS} checks passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
