# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check a Chrome trace written by `ruppell export`.

    python tests/check_trace.py TRACE.json[.gz]

Structural checks (Trace Event Format): every complete event has name, pid,
tid, ts and a non-negative dur; every flow start has a matching finish and
each finish lies inside a kernel slice; metadata names every process. Then,
if the `perfetto` package is installed, loads the file with Perfetto's trace
processor (the importer ui.perfetto.dev uses) and counts slices and flows.
Prints a JSON summary; exits non-zero on any failure.
"""

import gzip
import json
import sys
from collections import Counter


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


def structural(trace):
    ev = trace["traceEvents"]
    errors = []
    kinds = Counter(e.get("ph") for e in ev)
    procs = {e["pid"] for e in ev if e.get("ph") == "M" and e.get("name") == "process_name"}
    slices_by_track = {}
    for e in ev:
        if e.get("ph") == "X":
            for k in ("name", "pid", "tid", "ts", "dur"):
                if k not in e:
                    errors.append(f"X event without {k}")
                    break
            else:
                if e["dur"] < 0:
                    errors.append("negative dur")
                if e["pid"] not in procs:
                    errors.append(f"pid {e['pid']} has no process_name")
                if e.get("cat") in ("kernel", "marker"):
                    slices_by_track.setdefault((e["pid"], e["tid"]), []).append((e["ts"], e["ts"] + e["dur"]))
    starts = {e["id"]: e for e in ev if e.get("ph") == "s"}
    finishes = {e["id"]: e for e in ev if e.get("ph") == "f"}
    if set(starts) != set(finishes):
        errors.append(f"{len(set(starts) ^ set(finishes))} unpaired flow ids")
    import bisect

    for v in slices_by_track.values():
        v.sort()
    unbound = 0
    for fid, f in finishes.items():
        v = slices_by_track.get((f["pid"], f["tid"]), [])
        k = bisect.bisect_right(v, (f["ts"], float("inf"))) - 1
        if k < 0 or not (v[k][0] <= f["ts"] <= v[k][1]):
            unbound += 1
    if unbound:
        errors.append(f"{unbound} flow finishes not inside a kernel slice")
    backwards = sum(1 for fid, f in finishes.items() if fid in starts and f["ts"] < starts[fid]["ts"])
    if backwards:
        errors.append(f"{backwards} flows end before they start")
    kernels = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"]
    with_scope = sum(1 for e in kernels if "scope" in e.get("args", {}))
    with_step = sum(1 for e in kernels if "step" in e.get("args", {}))
    return {
        "events": dict(kinds),
        "processes": len(procs),
        "kernel_slices": len(kernels),
        "kernel_slices_with_scope": with_scope,
        "kernel_slices_with_step": with_step,
        "step_slices": sum(1 for e in ev if e.get("ph") == "X" and e.get("cat") == "step"),
        "flows": len(starts),
        "errors": errors[:20],
    }


def perfetto(path, trace):
    try:
        from perfetto.trace_processor import TraceProcessor
    except ImportError:
        return {"loaded": None, "note": "perfetto package not installed"}
    plain = path
    if path.endswith(".gz"):
        plain = path[:-3]
        with open(plain, "w") as f:
            json.dump(trace, f)
    tp = TraceProcessor(trace=plain)
    q = lambda sql: next(iter(tp.query(sql))).__dict__  # noqa: E731
    out = {
        "loaded": True,
        "slices": q("select count(*) as n from slice")["n"],
        "flows": q("select count(*) as n from flow")["n"],
        "tracks": q("select count(*) as n from thread_track")["n"],
        "flows_by_destination_category": {
            r.cat: r.n
            for r in tp.query(
                "select s.category as cat, count(*) as n from flow f join slice s on f.slice_in = s.id group by 1"
            )
        },
        "nonzero_stats": [
            {"name": r.name, "idx": r.idx, "severity": r.severity, "value": r.value}
            for r in tp.query(
                "select name, idx, severity, value from stats where value > 0 and (severity in ('error', 'data_loss') or name like 'flow%')"
            )
        ],
    }
    tp.close()
    return out


def main():
    path = sys.argv[1]
    trace = load(path)
    s = structural(trace)
    p = perfetto(path, trace)
    summary = {"trace": path, "structural": s, "perfetto": p}
    print(json.dumps(summary, indent=2))
    ok = not s["errors"] and (p.get("loaded") is not False)
    if p.get("loaded"):
        ok = ok and p["slices"] > 0 and p["flows"] == s["flows"] and not p["nonzero_stats"]
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
