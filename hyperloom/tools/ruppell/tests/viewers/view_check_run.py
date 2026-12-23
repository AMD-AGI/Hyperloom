# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A real run's viewer bundle against its census, and the server's endpoints timed on it
(the viewer opens a full run and its numbers agree with the census).

    PYTHONPATH=python python3 tests/viewers/view_check_run.py RUN [--json OUT]

RUN holds census.jsonl (`ruppell census`) and view/ (`ruppell index`). For every step both have,
on every rank: the step's period (the rank's own step bounds), its kernel time, and its GPU busy
time (the run's step table keeps the lowest rank's busy share) must agree. Then the server is
loaded in this process and each endpoint the UI calls on opening is timed: /api/index (bytes,
gzipped), a whole-run tile per rank, a step's tiles, the step table's slowest mixed step in Ranks,
Stats over it, Events, a kernel's details and its peers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from ruppell.view.server import Run


def agree(run_dir: str) -> dict:
    """Index against census, per rank and step: period, kernel time, busy (as the lowest rank's share)."""
    with open(os.path.join(run_dir, "view", "index.json")) as f:
        ix = json.load(f)
    label_dir = {p["label"]: p["dir"] for p in ix["processes"]}
    cen = {}
    with open(os.path.join(run_dir, "census.jsonl")) as f:
        for line in f:
            x = json.loads(line)
            if x.get("process") in label_dir:
                cen[(label_dir[x["process"]], x["step"])] = x
    bounds = {}
    for p in ix["processes"]:
        with open(os.path.join(run_dir, "view", p["dir"], "meta.json")) as f:
            for s in json.load(f)["steps"]:
                bounds[(p["dir"], s["step"])] = s["end"] - s["start"]
    n = dk = dp = db = 0
    worst = {"kernel_ns": 0, "period_ns": 0, "busy": 0.0}
    for row in ix["steps"]:
        sid = row["step"]
        busy_min = []
        for d, kn in row["kernel_ns"].items():
            c = cen.get((d, sid))
            if c is None:
                continue
            n += 1
            e_k = abs(kn - c["kernel_ns"])
            e_p = abs(bounds.get((d, sid), -1) - c["period_ns"])
            worst["kernel_ns"] = max(worst["kernel_ns"], e_k)
            worst["period_ns"] = max(worst["period_ns"], e_p)
            dk += e_k > 0
            dp += e_p > 0
            if c["period_ns"]:
                busy_min.append(c["busy_ns"] / c["period_ns"])
        if busy_min:
            e_b = abs(row["busy"] - round(min(busy_min), 4))
            worst["busy"] = max(worst["busy"], e_b)
            db += e_b > 1e-4
    return {
        "rank_steps_compared": n,
        "steps": len(ix["steps"]),
        "kernel_ns_differ": dk,
        "period_differ": dp,
        "busy_differ": db,
        "worst": worst,
        "ok": n > 0 and dk == 0 and dp == 0 and db == 0,
    }


def timed(fn, *a, **k):
    t = time.time()
    r = fn(*a, **k)
    return r, round(time.time() - t, 3)


def endpoints(run_dir: str) -> dict:
    out = {}
    run, out["load_s"] = timed(Run, run_dir)
    (body, gz), out["index_s"] = timed(run.index_body)
    out["index_bytes"], out["index_gzip_bytes"] = len(body), len(gz)
    T1 = run.index["t1"]
    tiles = []
    for pn, p in run.procs.items():
        t = next(i for i, tr in enumerate(p.meta["tracks"]) if tr["kind"] == "gpu" and tr.get("compute"))
        d, s = timed(run.tile, pn, t, 0, T1, 3200)
        tiles.append({"proc": pn, "s": s, "bytes": len(json.dumps(d))})
    out["whole_run_tiles"] = tiles
    eng = [x for x in run.index["steps"] if x.get("phase") == "engine" and not x.get("counted")]
    mixed = sorted([x for x in eng if x["kind"] == "mixed"], key=lambda x: -x["period_ns"])
    st = mixed[0] if mixed else eng[len(eng) // 2]
    out["step"] = {"step": st["step"], "kind": st["kind"], "period_ns": st["period_ns"]}
    step_tiles = []
    for pn, p in run.procs.items():
        for t, tr in enumerate(p.meta["tracks"]):
            if tr["kind"] in ("gpu", "host", "ranges", "copies", "counter"):
                _, s = timed(run.tile, pn, t, st["start"], st["start"] + st["period_ns"], 3200)
                step_tiles.append(s)
    out["step_tiles"] = {"n": len(step_tiles), "max_s": max(step_tiles), "sum_s": round(sum(step_tiles), 3)}
    pn = next(iter(run.procs))
    p = run.procs[pn]
    t = next(i for i, tr in enumerate(p.meta["tracks"]) if tr["kind"] == "gpu" and tr.get("compute"))
    ev, out["events_s"] = timed(run.events, pn, t, st["start"], st["start"] + st["period_ns"], "", "dur", 500)
    out["events_total"] = ev["total"]
    if ev["rows"]:
        k = ev["rows"][0]["i"]
        _, out["slice_s"] = timed(run.slice, pn, "k", k)
        _, out["peers_s"] = timed(run.peers, pn, k)
    _, out["rankstep_s"] = timed(run.rankstep, st["step"])
    _, out["stats_step_s"] = timed(run.stats, {"steps": [st["step"]]})
    an, out["analysis_mixed_by_module_s"] = timed(
        run.analysis, {"group": "module", "steps": [x["step"] for x in mixed]}
    )
    out["findings"] = {f["id"]: [f["count"], f["impact"]] for f in run.index.get("findings") or []}
    out["findings_not_run"] = [f["id"] for f in run.index.get("findings_not_run") or []]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {"agree": agree(a.run), "endpoints": endpoints(a.run)}
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return 0 if res["agree"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
