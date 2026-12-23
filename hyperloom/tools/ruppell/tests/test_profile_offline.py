# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of profile.json, the report's facts in one file (ruppell.birdeye.profile), no GPU.

    PYTHONPATH=python python3 tests/test_profile_offline.py

On the tests' sampled serving run, on a synthetic run of two ranks with collectives, and on a PyTorch
profiler trace, checks that:
- `ruppell birdeye` writes profile.json beside its report, with its format, and names it among its files;
- every column the profile takes of a table is one birdeye's registry declares;
- each part is what the table behind it holds: the steps by kind, traced or not (step_coverage), the traced
  steps' period and busy share (steps), the shares by step kind, category, op and module (the tables by step
  kind, each map summing to 100), the kernels, the collectives, the ranks' spread;
- the requests in flight over the report's steps are the census's own count over the same steps, and follow a
  cut to some steps;
- the kernels are the 30 largest and every one at 1% or more of its step kind;
- recorded.detail_rule is the detail rule the report's rank recorded in its context, absent where none was;
- the check, the window, the findings and the limitations are the report's own; a part that does not apply
  is absent: no findings when the rules did not run, no load or steps on another profiler's trace;
- a sampled run's profile has every part a run can have, so a key renamed in the report's summary fails here;
- a report cut with --scope says so: its shares are the scope's kernels', and it has no findings;
- with a check.json made with a client file, the load carries that check's comparison;
- a fault in building the profile leaves the report standing, and the file says the error.
"""

import csv
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, "..", "python"))
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

from test_offline import make_sampled

PASSED, FAILED = [], []
ENV = {**os.environ, "PYTHONPATH": PYTHON_DIR}
PCT = "Percent of weighted time (%)"


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def ruppell(*args):
    return subprocess.run(
        [sys.executable, "-m", "ruppell", *args], env=ENV, capture_output=True, text=True, timeout=900
    )


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def table(out, name):
    path = os.path.join(out, name + ".csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    return None if x in (None, "") else float(x)


def profile_of(out):
    with open(os.path.join(out, "profile.json"), encoding="utf-8") as f:
        return json.load(f)


def test_sampled(tmp):
    from ruppell import census, db, formats
    from ruppell.birdeye import profile, run as birdeye, tables
    from ruppell.db.rules import RULES

    declared = {t["name"]: t["columns"] for t in tables.describe()}
    gone = {n: [c for c in cols if c not in declared.get(n, ())] for n, cols in profile.COLUMNS.items()}
    check(
        not any(gone.values()),
        f"every column the profile takes is one birdeye declares "
        f"({sum(map(len, profile.COLUMNS.values()))} columns of {len(profile.COLUMNS)} tables; "
        f"{ {n: c for n, c in gone.items() if c} } not)",
    )

    run = os.path.join(tmp, "sampled")
    make_sampled(run)
    res = birdeye(run, out=os.path.join(tmp, "be"))
    out = res["out"]
    doc = profile_of(out)
    meta = json.load(open(os.path.join(out, "birdeye.json")))
    check(
        doc[formats.KEY] == formats.of("profile.json") == "ruppell.profile/1"
        and os.path.join(out, "profile.json") in res["files"]
        and doc["source"] == meta["source"]
        and doc["rank"] == "rank 0"
        and doc["ranks"] == ["rank 0", "rank 1"],
        "birdeye writes profile.json beside its report, with its format, its source and its rank",
    )
    check(
        doc["check"] == meta["check"] and doc["check"]["of"] == "the whole run" and doc["window"] == {"cut": False},
        "the check is the report's, of the whole run; a report of every step is not cut",
    )

    cov = {r["step kind"]: r for r in table(out, "step_coverage") if r["rank"] == "rank 0"}
    by = doc["steps"]["by_kind"]
    check(
        doc["steps"]["rank"] == "rank 0"
        and set(by) == set(cov) == {"decode", "prefill", "mixed"}
        and all(
            by[k]["recorded"] == int(float(cov[k]["steps"]))
            and by[k]["traced"] == int(float(cov[k]["steps traced"]))
            and by[k]["with_kernels"] == int(float(cov[k]["steps with kernels"]))
            and close(by[k]["host_time_pct"], cov[k]["Percent of host time (%)"])
            and close(by[k]["requests_mean"], cov[k]["requests_mean"])
            for k in by
        )
        and "requests_mean_traced" not in by["mixed"]
        and close(by["decode"]["requests_mean_traced"], cov["decode"]["requests_mean (traced)"]),
        f"steps by kind are step_coverage's, every step traced or not; a kind never traced has no traced mean ({by['mixed']})",
    )
    st = {r["step kind"]: r for r in table(out, "steps") if r["rank"] == "rank 0"}
    tr = doc["traced_steps"]["by_kind"]
    check(
        set(tr) == set(st)
        and all(
            tr[k]["steps"] == int(float(st[k]["steps"]))
            and close(tr[k]["period_us_median"], st[k]["period (µs)_median"])
            and close(tr[k]["busy_pct"], 100 * float(st[k]["busy/period"]))
            for k in tr
        ),
        f"the traced steps' period and busy share are the steps table's ({tr})",
    )

    sh = doc["shares"]
    for part, name, key in (
        ("by_category", "category_by_step_kind", "category"),
        ("by_op", "op_by_step_kind", "op"),
        ("by_module", "module_by_step_kind", "module"),
    ):
        want = {}
        for r in table(out, name):
            want[r[key]] = want.get(r[key], 0.0) + float(r[PCT])
        got = sh[part]["shares"]
        check(
            sh[part]["unit"] == "percent"
            and set(got) == set(want)
            and all(close(got[k], want[k]) for k in got)
            and close(sum(got.values()), 100.0)
            and list(got.values()) == sorted(got.values(), reverse=True),
            f"shares.{part}: each key's percent summed over the step kinds, from {name}; they sum to 100, the largest first",
        )
    kinds = {}
    for r in table(out, "category_by_step_kind"):
        kinds[r["step kind"]] = kinds.get(r["step kind"], 0.0) + float(r[PCT])
    check(
        sh["unit"] == "percent"
        and sh["rank"] == "rank 0"
        and all(close(sh["by_step_kind"][k], v) for k, v in kinds.items())
        and close(sum(sh["by_step_kind"].values()), 100.0),
        f"shares.by_step_kind sums to 100 ({sh['by_step_kind']})",
    )

    ks = table(out, "kernel_by_step_kind")
    got = doc["kernels"]
    want = {(r["name"], r["step kind"]): r for r in ks}
    check(
        len(got) == len(ks)
        and [k["weighted_ms"] for k in got] == sorted((k["weighted_ms"] for k in got), reverse=True)
        and all(
            close(k["weighted_ms"], want[(k["kernel"], k["step_kind"])]["weighted time (ms)"])
            and close(k["pct"], want[(k["kernel"], k["step_kind"])][PCT])
            and close(k["pct_of_step_kind"], want[(k["kernel"], k["step_kind"])]["Percent of the step kind (%)"])
            and close(k["calls_per_step"], want[(k["kernel"], k["step_kind"])]["Count per step"])
            and k["category"] == want[(k["kernel"], k["step_kind"])]["category"]
            # the op most of the kernel's time runs under: the sheet's cell, and no key where it is empty
            and k.get("op") == (want[(k["kernel"], k["step_kind"])]["op"] or None)
            for k in got
        )
        and any("op" in k for k in got),
        f"kernels: kernel_by_step_kind's rows, the largest weighted time first, each with its op ({len(got)})",
    )

    # the requests in flight: the census's own count over the same steps
    load = db.rank_load(db.connect(run), "d", 0) if False else None
    con = db.connect(run)
    try:
        cat = con.execute("SELECT current_database()").fetchall()[0][0]
        load = db.rank_load(con, cat, 0) if db._has_table(con, cat, "procs") else []
        if not load:  # the views' connection holds the database under its own name
            for (c,) in con.execute("SELECT database_name FROM duckdb_databases()").fetchall():
                load = db.rank_load(con, c, 0)
                if load:
                    break
    finally:
        con.close()
    reports, parts, merge = db.run_parts(run)
    part = next(p for p in parts if p["label"].startswith("rank 0"))
    check(
        len(load) == len(part["load"])
        and json.dumps(load, sort_keys=True) == json.dumps([list(x) for x in part["load"]], sort_keys=True)
        or [tuple(x) for x in load] == [tuple(x) for x in part["load"]],
        f"a rank's load read from the database is its census part's ({len(load)} steps)",
    )
    off = part["offset"]
    t = [x[0] for x in part["load"]]
    phase = {"w": ((t[0] - off) / 1e9 - 1e-9, (t[-1] - off) / 1e9)}
    summ = census.assemble(parts, census.run_facts(reports, merge), phase, tmp)
    of_census = summ["processes"][part["label"]]["by_client_phase"]["w"]["mean_running_requests_time_weighted"]
    ld = doc["load"]
    check(
        close(ld["running_requests_time_weighted"], of_census, 1e-6)
        and ld["steps"] == len(t) - 1
        and close(ld["seconds"], (t[-1] - t[0]) / 1e9),
        f"load: the requests in flight over the report's steps are the census's count over the same steps "
        f"({ld['running_requests_time_weighted']:.6f} against {of_census:.6f})",
    )
    lo, hi = part["load"][2][1], part["load"][6][1]
    cut_out = birdeye(run, out=os.path.join(tmp, "be-steps"), steps=(lo, hi))["out"]
    cut = profile_of(cut_out)
    want = census.running_over(part["load"], lo, hi)
    cut_cov = {r["step kind"]: int(float(r["steps"])) for r in table(cut_out, "step_coverage") if r["rank"] == "rank 0"}
    check(
        cut["window"] == {"cut": True, "by": "steps", "steps": [lo, hi]}
        and close(cut["load"]["running_requests_time_weighted"], want["running"])
        and cut["load"]["steps"] == want["steps"] == 5
        and not close(cut["load"]["running_requests_time_weighted"], ld["running_requests_time_weighted"])
        and {k: v["recorded"] for k, v in cut["steps"]["by_kind"].items()} == cut_cov
        and sum(cut_cov.values()) == 5
        and cut["check"] == doc["check"],
        f"a report cut to steps {lo} to {hi}: the load and the steps by kind are of those steps; the check stays the whole run's",
    )
    r = census.running_over([(0, 0, 2, 4, False), (10, 1, 4, 6, False), (30, 2, 9, None, False)])
    check(
        r == {"running": (2 * 10 + 4 * 20) / 30, "held": 5.333333333333333, "steps": 2, "seconds": 3e-08}
        and census.running_over([(0, 0, 2, None, False), (10, 1, 4, 6, False), (30, 2, 9, 9, False)])["held"] is None
        and census.running_over([(0, 0, 2, 4, False)]) is None
        and census.running_over([]) is None,
        "running_over: a step's count holds until the next step begins; the requests held only where every step recorded them",
    )

    w = profile_of(birdeye(run, out=os.path.join(tmp, "be-window"), window="+0:")["out"])
    wm = json.load(open(os.path.join(tmp, "be-window", "birdeye.json")))["window"]
    check(
        w["window"]["cut"] is True
        and w["window"]["by"] == "window"
        and w["window"]["steps"] == wm["steps"]
        and w["window"]["steps_in_window"] == wm["steps_in_window"]
        and w["window"]["from_first_step_s"] == wm["from_first_step_s"],
        "a report cut to a window: the window as birdeye.json has it",
    )

    # the findings, and their absence
    rules = json.load(open(os.path.join(out, "rules.json")))
    check(
        [f["id"] for f in doc["findings"]] == [r["id"] for r in rules["rules"]]
        and all(
            f["fired"] == r["fired"] and f.get("skipped") == r["skipped"]
            for f, r in zip(doc["findings"], rules["rules"])
        )
        and len(doc["findings"]) == len(RULES),
        "findings: each rule by its id, whether it fired, and why it was skipped",
    )
    have = {
        "recorded",
        "check",
        "window",
        "steps",
        "traced_steps",
        "load",
        "shares",
        "kernels",
        "timeline",
        "ranks_spread",
        "attribution",
        "findings",
        "limitations",
        "tables",
    }
    check(
        have <= set(doc)
        and "scope" not in doc
        and "error" not in doc
        and {"detail_sampled", "steps_recorded", "steps_traced", "platform"} <= set(doc["recorded"])
        and {"steps", "total_ms", "busy_pct", "idle_pct", "exposed_comm_pct", "exposed_memcpy_pct"}
        <= set(doc["timeline"])
        and {"by_step_kind", "by_category", "by_op", "by_module", "unit", "rank", "of"} <= set(doc["shares"]),
        f"a sampled run's profile has every part a run can have ({sorted(have - set(doc))} missing)",
    )
    sc_out = birdeye(run, out=os.path.join(tmp, "be-scope"), scope="layers.*.attn")["out"]
    sc = profile_of(sc_out)
    sc_meta = json.load(open(os.path.join(sc_out, "birdeye.json")))
    check(
        sc.get("scope") == sc_meta["scope"]
        and sc["scope"]
        and "findings" not in sc
        and list(sc["shares"]["by_module"]["shares"]) == ["layers.*.attn"]
        and sc["shares"] != doc["shares"]
        and sc["steps"] == doc["steps"],
        f"a report cut with --scope says so: the shares are the scope's kernels', there are no findings, and the steps "
        f"are every step ({json.dumps(sc.get('scope'))[:80]})",
    )
    none = profile_of(birdeye(run, out=os.path.join(tmp, "be-norules"), rules=False)["out"])
    check(
        "findings" not in none and none["shares"] == doc["shares"],
        "with the rules not run there are no findings, not an empty list",
    )
    check(
        profile.findings({"rules": {"rules": [{"id": "a", "fired": False, "skipped": "no API calls"}]}})
        == [{"id": "a", "fired": False, "skipped": "no API calls"}]
        and profile.findings({}) is None,
        "a skipped rule says why: neither fired nor passed",
    )
    lim = doc["limitations"]
    check(
        lim
        and all(set(x) <= {"id", "applies_to"} and x["id"] for x in lim)
        and [x["id"] for x in lim] == [x["id"] for x in meta["limitations"]],
        f"limitations: the report's, by id ({len(lim)})",
    )
    check(
        doc["recorded"]["detail_sampled"] is True
        and doc["recorded"]["steps_recorded"] == meta["summary"]["steps_recorded"]
        and doc["recorded"]["steps_traced"] == meta["summary"]["steps_traced"]
        and doc["recorded"]["step_kinds_never_traced"] == {"mixed": 1},
        "recorded: a sampled run says so, with the steps recorded and traced and the kinds never traced",
    )
    # the detail rule the rank's adapter applied, when the rank recorded it in its context
    rule = {"detail": [3, 12], "covers": ["decode"], "kinds": {"prefill": [1, 3]}, "skip": ["mixed", "empty"]}
    ruled = os.path.join(tmp, "ruled")
    for pdir in make_sampled(ruled).values():
        with open(os.path.join(pdir, "defs.tsv"), "a") as f:
            f.write(f"0\tcontext\tdetail_rule\t{json.dumps({'value': rule})}\n")
    with_rule = profile_of(birdeye(ruled, out=os.path.join(tmp, "be-ruled"))["out"])
    check(
        with_rule["recorded"].get("detail_rule") == rule
        and "detail_rule" not in doc["recorded"]
        and db.rank_context(db.connect(ruled), "nothing", 0) == {},
        f"recorded.detail_rule is the rule the rank's adapter recorded; a run recorded before the key has none "
        f"({with_rule['recorded'].get('detail_rule')})",
    )
    check(
        doc["tables"]["steps"] == ["step_coverage.csv"]
        and doc["tables"]["kernels"] == ["kernel_by_step_kind.csv"]
        and all(os.path.exists(os.path.join(out, f)) for fs in doc["tables"].values() for f in fs)
        and set(doc["tables"]) <= set(doc),
        "tables names the CSV behind each part that is there",
    )
    tl = doc["timeline"]
    t0 = meta["summary"]["engine_steps_timeline"]
    check(
        close(tl["busy_pct"], 100 * t0["busy_time"] / t0["total_time"])
        and close(tl["idle_pct"], 100 * t0["idle_time"] / t0["total_time"])
        and close(tl["busy_pct"] + tl["idle_pct"], 100.0)
        and tl["steps"] == t0["steps"],
        f"timeline: busy and idle over the report's engine steps ({tl['busy_pct']:.1f}% busy)",
    )
    check(
        close(
            doc["attribution"]["attributed_share"],
            next(c for c in meta["coverage"] if c["process"].startswith("rank 0"))["attributed_share"],
        ),
        "attribution: the rank's attributed share of work GPU time",
    )

    # the kernels kept: the 30 largest, and every one at 1% or more of its step kind
    class Fake:
        columns = list(profile.COLUMNS["kernel_by_step_kind"])
        rows = [["decode", "c", f"k{i:02d}", 1.0, 1.0, 100.0 - i, 0.5, 1.0] for i in range(35)] + [
            ["prefill", "c", "p_big", 1.0, 1.0, 0.001, 40.0, 0.01],
            ["prefill", "c", "p_small", 1.0, 1.0, 0.0005, 0.9, 0.01],
        ]

        def col(self, c):
            return self.columns.index(c)

    kept = profile.kernels({"sheets": {"kernel_by_step_kind": Fake()}})
    check(
        [k["kernel"] for k in kept] == [f"k{i:02d}" for i in range(30)] + ["p_big"]
        and profile.TOP == 30
        and profile.KERNEL_PCT == 1.0,
        "kernels: the 30 largest by weighted time, and beyond them every one at 1% or more of its step kind",
    )
    return run


def test_others(tmp, sampled):
    from test_birdeye_offline import kineto_trace

    from ruppell.birdeye import profile, run as birdeye

    # two ranks with collectives: the collectives and the ranks' spread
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
            "200",
            "--layers",
            "4",
            "--ops",
            "--seed",
            "36",
        ],
        env=ENV,
        capture_output=True,
        text=True,
        timeout=900,
    )
    check(p.returncode == 0, f"a synthetic run of two ranks is made ({p.stderr.strip()[-120:]})")
    out = birdeye(run, out=os.path.join(tmp, "be-synth"))["out"]
    doc = profile_of(out)
    co = {r["Collective"]: r for r in table(out, "coll_analysis")}
    check(
        co
        and {c["collective"] for c in doc["collectives"]} == set(co)
        and all(
            c["count"] == int(float(co[c["collective"]]["Count"]))
            and close(c["transfer_us_sum"], co[c["collective"]]["Transfer (µs)_sum"])
            and close(c["wait_pct"], co[c["collective"]]["Wait (%)"])
            for c in doc["collectives"]
        ),
        f"collectives: coll_analysis's, by transfer and wait ({len(co)})",
    )
    sp = {r["category"]: r for r in table(out, "category_by_rank")}
    check(
        sp
        and set(doc["ranks_spread"]) == set(sp)
        and all(
            close(v["lowest_ms"], sp[k]["lowest (ms)"])
            and close(v["highest_ms"], sp[k]["highest (ms)"])
            and v["lowest_rank"] == sp[k]["lowest rank"]
            and v["ranks"] == int(float(sp[k]["ranks with it"]))
            for k, v in doc["ranks_spread"].items()
        ),
        f"ranks_spread: category_by_rank's lowest and highest rank ({len(sp)} categories)",
    )
    ops = doc["shares"]["by_op"]["shares"]
    check(
        len(ops) > 1 and close(sum(ops.values()), 100.0) and "load" in doc and doc["load"]["steps"] > 100,
        f"a run with ops: shares.by_op has them, summing to 100 ({len(ops)} ops)",
    )

    # a check.json made with a client file: the load carries that check's comparison
    client = os.path.join(tmp, "client.json")
    with open(client, "w") as f:
        json.dump(
            {"phases": {"aiperf_profiling": [0.0, 1e12]}, "in_flight_time_weighted": {"aiperf_profiling": 5.0}}, f
        )
    ruppell("check", sampled, "--expect-ranks", "2", "--aiperf", client)
    full = json.load(open(os.path.join(sampled, "check.json")))
    crit = next(v for v in full["criteria"].values() if v["id"] == "load")
    doc = profile_of(birdeye(sampled, out=os.path.join(tmp, "be-checked"))["out"])
    lc = doc["load"].get("check") or {}
    check(
        doc["check"]["from"] == "check.json"
        and lc.get("client_in_flight") == 5.0
        and lc.get("ratio") == crit["value"]["ratio"]
        and lc.get("bound") == crit["value"]["bound"]
        and lc.get("pass") == crit["pass"]
        and "steady" not in doc["load"],
        f"with a check.json made with the client's file, load.check is that check's comparison, and no steady verdict ({lc.get('pass')})",
    )

    # another profiler's trace: what a run alone has is absent
    trace = os.path.join(tmp, "k.json")
    with open(trace, "w") as f:
        json.dump(kineto_trace(), f)
    doc = profile_of(birdeye(trace, out=os.path.join(tmp, "be-kineto"))["out"])
    check(
        doc["format"] == "kineto"
        and all(k not in doc for k in ("check", "load", "steps", "ranks_spread", "attribution"))
        and doc["window"] == {"cut": False}
        and doc["file_format"] == "ruppell.profile/1",
        f"a PyTorch profiler trace: a profile with no check, load or steps by kind ({sorted(doc)})",
    )

    # a fault in the profile is not the report's
    real = profile.build

    def broken(*a, **k):
        raise KeyError("no such column")

    profile.build = broken
    try:
        res = birdeye(sampled, out=os.path.join(tmp, "be-broken"))
    finally:
        profile.build = real
    doc = profile_of(res["out"])
    check(
        os.path.exists(os.path.join(res["out"], "REPORT.md"))
        and doc.get("error") == "KeyError: 'no such column'"
        and doc["file_format"] == "ruppell.profile/1"
        and "shares" not in doc,
        "a fault in building the profile leaves the report standing, and the file says the error",
    )

    p = ruppell("birdeye", sampled, "--out", os.path.join(tmp, "be-cli"))
    printed = json.JSONDecoder().raw_decode(p.stdout)[0] if p.returncode == 0 else {}
    check(
        p.returncode == 0 and os.path.exists(os.path.join(printed.get("out", ""), "profile.json")),
        "`ruppell birdeye` writes it",
    )


def main():
    with tempfile.TemporaryDirectory() as tmp:
        sampled = test_sampled(tmp)
        test_others(tmp, sampled)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
