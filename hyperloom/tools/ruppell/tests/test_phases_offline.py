# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of client phases of several intervals, no GPU.

    PYTHONPATH=python python3 tests/test_phases_offline.py

On test_offline's synthetic serving run (two ranks, five engine steps 8.2 us apart, running 1..5), checks that:
- `ruppell.phases` reads a phase as one interval or several, finds the phase and interval holding a time, and
  parses a repeated --phase NAME into one phase;
- the census's time-weighted running count over a phase of two intervals leaves out the time between them
  (exactly 2.0 here), where one interval spanning both counts it (1.794), and the CLI gives the same;
- `ruppell check RUN --aiperf F` computes the census over F's phases, even with a census present, so the load
  criterion compares one window (ratio 1.0 here); and with a client file without the profiling phase the
  criterion fails as before (its pass and value are stable fields), now with a status that says why;
- tests/sgl/bench_phases.py turns SGLang client results into that file: windows, in-flight counts, the union.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, "..", "python"))
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

from test_check_offline import ruppell
from test_offline import make

PASSED, FAILED = [], []
RUN_NAME = "running requests (census, time-weighted) vs aiperf in flight, profiling phase"
COV_NAME = "coverage: decode GPU time attributed to a (layer, op) key, aiperf profiling phase (>= 95%)"


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def main():
    from ruppell import phases as P
    from ruppell.census import compute

    iv = P.intervals({"a": (1.0, 2.0), "b": [(3.0, 4.0), [5.0, 6.0]]})
    check(iv == {"a": [(1.0, 2.0)], "b": [(3.0, 4.0), (5.0, 6.0)]}, "a phase is one interval or several")
    check(
        P.at(iv, 5.5) == ("b", 6.0) and P.at(iv, 4.5) == (None, None) and P.end_in(iv, "b", 3.5) == 4.0,
        "the phase holding a time, and its interval's end; nothing between intervals",
    )
    check(
        P.at({"x": [(0.0, 2.0)], "y": [(1.0, 3.0)]}, 1.5) == ("x", 2.0)
        and P.at({"x": [(0.0, 2.0)], "y": [(1.0, 3.0)]}, 1.5, last=True) == ("y", 3.0),
        "overlapping phases: the first, or the last as the census places its lines",
    )
    check(
        P.all_at({"x": [(0.0, 2.0)], "y": [(1.0, 3.0)]}, 1.5) == [("x", 2.0), ("y", 3.0)]
        and P.all_at({"x": [(0.0, 2.0)], "y": [(1.0, 3.0)]}, 2.5) == [("y", 3.0)]
        and P.all_at(iv, 4.5) == [],
        "overlapping phases: every phase that holds a time, in order",
    )
    check(
        P.parse(["m=1:2", "n=5:6", "m=3:4"]) == {"m": [(1.0, 2.0), (3.0, 4.0)], "n": (5.0, 6.0)}
        and P.parse([]) is None,
        "a repeated --phase NAME is one phase of several intervals; a single one stays (start, end)",
    )

    with tempfile.TemporaryDirectory() as tmp:
        run = os.path.join(tmp, "serve")
        make(os.path.join(run, "host-100"), rank=0, engine=True)
        make(os.path.join(run, "host-101"), rank=1, engine=True)
        # step r's host start, realtime seconds: sdk ns (99940 + 8200 r), sdk = realtime + 1e9 (test_offline's clock)
        s = [(99940 + 8200 * r - 10**9) / 1e9 for r in range(5)]
        ns = 1e-9
        two = [[s[0] - 10 * ns, s[0] + 4000 * ns], [s[2] - 10 * ns, s[2] + 4000 * ns]]
        span = (s[0] - 10 * ns, s[2] + 4000 * ns)

        def mean(summ, name):
            return [
                v["by_client_phase"][name]["mean_running_requests_time_weighted"] for v in summ["processes"].values()
            ]

        m_two = mean(compute(run, phases={"m": two}), "m")
        lines = [json.loads(x) for x in Path(run, "census.jsonl").read_text().splitlines()]
        placed = sorted({x["step"] for x in lines if x["client_phase"] == "m"})
        check(
            all(abs(v - 2.0) < 1e-9 for v in m_two) and len(m_two) == 2,
            f"two intervals: running 1 over 4 us and 3 over 4 us, the gap left out: {m_two}",
        )
        check(placed == [0, 2], f"census lines in the phase: the steps inside its intervals ({placed})")
        m_span = mean(compute(run, phases={"m": span}), "m")
        check(all(abs(v - 36600 / 20400) < 1e-9 for v in m_span), f"one interval over both counts the gap: {m_span}")

        p = ruppell(
            "census", run, "--phase", f"m={two[0][0]!r}:{two[0][1]!r}", "--phase", f"m={two[1][0]!r}:{two[1][1]!r}"
        )
        cli = mean(json.loads(p.stdout), "m") if p.returncode == 0 else []
        check(
            len(cli) == 2 and all(abs(v - 2.0) < 1e-9 for v in cli),
            f"the CLI's repeated --phase gives the same ({cli})",
        )

        # the client file's phases feed the census, even over a census computed without them
        compute(run)
        f = os.path.join(tmp, "client.json")
        Path(f).write_text(
            json.dumps({"phases": {"aiperf_profiling": two}, "in_flight_time_weighted": {"aiperf_profiling": 2.0}})
        )
        ruppell("check", run, "--expect-ranks", "2", "--aiperf", f)
        crit = json.loads(Path(run, "check.json").read_text())["criteria"]
        v = crit[RUN_NAME]
        check(
            v["pass"] is True and all(abs(r - 1.0) < 1e-9 for r in v["value"]["ratio"].values()),
            f"check --aiperf: the census over the file's two intervals, ratio 1.0 ({v['value'].get('ratio')})",
        )
        check(crit[COV_NAME]["pass"] is not None, "the coverage criterion reads the same phase")

        # a client file that names each replay and, as one more phase, all of them (bench_phases.py writes that): a
        # step counts in every phase that holds it, whichever is given first
        alone = compute(run, phases={"m": two})
        for order in (("replay_1", "replay_2", "m"), ("m", "replay_1", "replay_2")):
            ph = {"replay_1": two[0], "replay_2": two[1], "m": two}
            both = compute(run, phases={k: ph[k] for k in order})
            same = all(
                both["processes"][k]["by_client_phase"]["m"] == alone["processes"][k]["by_client_phase"]["m"]
                for k in alone["processes"]
            )
            parts = [v["by_client_phase"] for v in both["processes"].values()]
            check(
                same
                and all(
                    p["replay_1"]["engine_steps"] + p["replay_2"]["engine_steps"] == p["m"]["engine_steps"]
                    and p["replay_1"]["mean_running_requests_time_weighted"] is not None
                    for p in parts
                ),
                f"phases that overlap ({', '.join(order)}): the union reads as it does alone, and each replay has its steps and load",
            )
        for order in (("replay_1", "aiperf_profiling"), ("aiperf_profiling", "replay_1")):
            ph = {"replay_1": two[0], "aiperf_profiling": two}
            Path(f).write_text(
                json.dumps(
                    {
                        "phases": {k: ph[k] for k in order},
                        "in_flight_time_weighted": {"replay_1": 1.0, "aiperf_profiling": 2.0},
                    }
                )
            )
            ruppell("check", run, "--expect-ranks", "2", "--aiperf", f)
            crit = json.loads(Path(run, "check.json").read_text())["criteria"]
            v = crit[RUN_NAME]
            check(
                v["pass"] is True
                and all(abs(r - 1.0) < 1e-9 for r in v["value"]["ratio"].values())
                and crit[COV_NAME]["pass"] is not None,
                f"check --aiperf with a replay beside the profiling phase ({', '.join(order)}): load ratio 1.0, coverage read",
            )

        Path(f).write_text(json.dumps({"phases": {"replay_1": two[0]}, "in_flight_time_weighted": {"replay_1": 2.0}}))
        ruppell("check", run, "--expect-ranks", "2", "--aiperf", f)
        v = json.loads(Path(run, "check.json").read_text())["criteria"][RUN_NAME]
        check(
            v["pass"] is False
            and set(v["value"]) == {"aiperf", "census", "ratio", "bound"}
            and "client file" in v.get("status", ""),
            f"no profiling phase in the client file: still failed, same value fields, and says why ({v.get('status')})",
        )

        # The client counts the requests outstanding; a step's own count is its batch's. A prefill step that
        # runs alone leaves the requests that wait out of it: the census is short of the client's count.
        held = os.path.join(tmp, "held")
        for rank in (0, 1):
            make(
                os.path.join(held, f"host-10{rank}"),
                rank=rank,
                engine=True,
                kinds=["prefill", "decode", "prefill", "decode", "decode"],
            )
        whole = [s[0] - 10 * ns, s[4] + 10 * ns]

        def load(client, expect=("--expect-ranks", "2")):
            Path(f).write_text(
                json.dumps(
                    {"phases": {"aiperf_profiling": whole}, "in_flight_time_weighted": {"aiperf_profiling": client}}
                )
            )
            ruppell("check", held, *expect, "--aiperf", f)
            return json.loads(Path(held, "check.json").read_text())["criteria"][RUN_NAME]

        # steps 0 to 3 weigh 8200 ns each, with 1, 2, 3 and 4 requests: 2.5; steps 0 and 2 are prefill, half the time
        v = load(4.0)
        check(
            v["pass"] is None
            and v["status"].startswith("not run: prefill steps take 50% of the phase")
            and abs(v["value"]["prefill_share"] - 0.5) < 1e-6
            and all(abs(r - 0.625) < 1e-6 for r in v["value"]["ratio"].values()),
            f"steps with their own count only, short by no more than the prefill steps' share: not run, and why ({v['status'][:40]})",
        )
        v = load(2.5)
        check(
            v["pass"] is True and "prefill_share" not in v["value"],
            "the same steps against a client that counts what they do: passed",
        )
        v = load(8.0)
        check(v["pass"] is False and "status" not in v, "short by more than the prefill steps can explain: failed")
        v = load(1.5)
        check(
            v["pass"] is False and "status" not in v,
            "a census above the client's count: failed, whatever the prefill share",
        )

        # the adapter recorded what each scheduler holds beside its batch: 4 in flight at every step
        def with_held(run_dir):
            for rank in (0, 1):
                path = os.path.join(run_dir, f"host-10{rank}", "steps.tsv")
                out = []
                for ln in Path(path).read_text().splitlines():
                    step, ts, obj = ln.split("\t")
                    obj = json.loads(obj)
                    if "running_requests" in obj:
                        obj["queued_requests"] = 1 if obj["kind"] == "prefill" else 0
                        obj["paused_requests"] = 4 - obj["running_requests"] - obj["queued_requests"]
                    out.append("\t".join((step, ts, json.dumps(obj))) + "\n")
                Path(path).write_text("".join(out))

        with_held(held)
        v = load(4.0)
        check(
            v["pass"] is True
            and v["value"]["census_counts"] == "requests held by the scheduler"
            and all(abs(x - 4.0) < 1e-6 for x in v["value"]["census"].values())
            and set(v["value"]) == {"aiperf", "census", "ratio", "bound", "census_counts"},
            f"steps that record what their scheduler holds: the census counts the client's requests ({v['value']['ratio']})",
        )
        v = load(8.0)
        check(
            v["pass"] is False and "status" not in v, "and a load that differs fails, with no prefill share to hide in"
        )
        summ = json.loads(Path(held, "census_summary.json").read_text())
        ph = [p["by_client_phase"]["aiperf_profiling"] for p in summ["processes"].values()]
        check(
            all(
                abs(p["mean_running_requests_time_weighted"] - 2.5) < 1e-6
                and abs(p["mean_requests_held_time_weighted"] - 4.0) < 1e-6
                and abs(p["prefill_seconds"] / p["seconds"] - 0.5) < 1e-6
                for p in ph
            ),
            "the census keeps the steps' own count, the count held, and the time in prefill steps",
        )

        # ranks that each schedule their own requests (data-parallel attention): the client's load is theirs together
        for rank in (0, 1):
            with open(os.path.join(held, f"host-10{rank}", "defs.tsv"), "a") as fh:
                fh.write("\t".join(("0", "context", "rank_batches", '{"value": "own"}')) + "\n")
        v = load(8.0)
        check(
            v["pass"] is True and v["value"]["ratio"] == {"all ranks": 1.0} and v["value"]["census_all_ranks"] == 8.0,
            f"ranks with their own batches: their counts together against the client's ({v['value']['ratio']})",
        )
        v = load(4.0)
        check(v["pass"] is False, "and one rank's share of the load is not the load")

        # SGLang's client: two replays, one without `concurrency` (an older client)
        r1, r2 = os.path.join(tmp, "r1.jsonl"), os.path.join(tmp, "r2.jsonl")
        with open(r1, "w") as fh:
            fh.write(json.dumps({"duration": 99.0, "completed": 1}) + "\n")  # an earlier run in the same file
            fh.write(json.dumps({"duration": 10.0, "completed": 32, "concurrency": 8.0}) + "\n")
        with open(r2, "w") as fh:
            fh.write(json.dumps({"duration": 20.0, "completed": 64, "mean_e2e_latency_ms": 2500.0}) + "\n")
        bp = os.path.join(HERE, "sgl", "bench_phases.py")
        p = subprocess.run([sys.executable, bp, f"{r1}@1000.0", f"{r2}@1100.0"], capture_output=True, text=True)
        out = json.loads(p.stdout) if p.returncode == 0 else {}
        ph, fl = out.get("phases", {}), out.get("in_flight_time_weighted", {})
        check(
            ph.get("replay_1") == [989.5, 1000.0]
            and ph.get("replay_2") == [1079.5, 1100.0]
            and ph.get("aiperf_profiling") == [[989.5, 1000.0], [1079.5, 1100.0]],
            f"bench_phases: each replay's window [END - duration - slack, END], and their union ({ph})",
        )
        check(
            abs(fl.get("replay_1", 0) - 80 / 10.5) < 1e-9
            and abs(fl.get("replay_2", 0) - 160 / 20.5) < 1e-9
            and abs(fl.get("aiperf_profiling", 0) - 240 / 31) < 1e-9
            and out["requests"]["aiperf_profiling"] == 96,
            f"bench_phases: in flight over each window and over the union ({fl})",
        )
        p = subprocess.run([sys.executable, bp, f"{r1}@1000.0", f"{r2}@1001.0"], capture_output=True, text=True)
        check(p.returncode == 2 and "overlap" in p.stderr, "bench_phases refuses replay windows that overlap")
        # the client's median inter-token latency, where every replay's result has one
        check("itl_median_ms" not in out, "bench_phases: no ITL where a replay's result has none")
        for path, itl in ((r1, 16.5), (r2, 20.5)):
            last = json.loads(Path(path).read_text().splitlines()[-1])
            with open(path, "a") as fh:
                fh.write(json.dumps({**last, "median_itl_ms": itl}) + "\n")
        p = subprocess.run([sys.executable, bp, f"{r1}@1000.0", f"{r2}@1100.0"], capture_output=True, text=True)
        out = json.loads(p.stdout) if p.returncode == 0 else {}
        check(
            out.get("itl_median_ms") == {"replay_1": 16.5, "replay_2": 20.5, "aiperf_profiling": 18.5},
            f"bench_phases: each replay's median ITL, and the median of them for the union ({out.get('itl_median_ms')})",
        )

        # what the census reads of every engine step: the decode steps of a phase with their host period, traced
        # or not, and the steps by kind
        from ruppell import census

        ms = 1_000_000

        def step(i, begin_ms, period_ms, kind="decode", traced=False, r=4, n_rows=4, untimed=False, end=True):
            return (
                begin_ms * ms,
                i,
                r,
                None,
                kind == "prefill",
                (begin_ms + period_ms) * ms if end else None,
                kind,
                traced,
                n_rows,
                untimed,
            )

        part = {
            "steps": [{"step": 3, "kernel_ns": 5}, {"step": 4, "kernel_ns": 0}, {"step": 6, "kernel_ns": 9}],
            "load": [
                step(0, 100, 10),
                step(1, 120, 10),
                step(2, 140, 10),
                step(3, 160, 14, traced=True),
                step(4, 180, 16, traced=True),
                step(5, 200, 900, kind="prefill", n_rows=5000),
                step(6, 1200, 30, traced=True),  # after the phase
                step(7, 220, 50, untimed=True, traced=True),  # a counter step: left out
                step(8, 240, 10, end=False),  # no host end: left out
                step(9, 260, 12, n_rows=24),
            ],
        }  # six rows a request
        per = census.decode_periods(part, P.intervals({"p": (0.0, 1.0), "q": (0.15, 0.19)}), 0)
        check(
            per["p"]
            == {
                "steps": 6,
                "median_ns": 11.0 * ms,
                "traced": {"steps": 2, "median_ns": 15.0 * ms},
                "untraced": {"steps": 4, "median_ns": 10.0 * ms},
                "more_rows_than_requests": 1,
            }
            and per["q"]["steps"] == 2
            and per["q"]["untraced"] == {"steps": 0, "median_ns": None},
            f"the decode steps of a phase, traced and untraced, with their host period ({per['p']})",
        )
        # the token cadence: each step that decodes, its begin to the next engine step's begin (the load is in
        # the order of the steps' begins)
        part["load"].sort()
        cad = census.token_cadence(part, P.intervals({"p": (0.0, 1.0), "q": (0.15, 0.19)}), 0)
        check(
            cad["p"]
            == {
                "steps": 7,
                "median_ns": 20.0 * ms,
                "by_request_median_ns": 20.0 * ms,
                "traced": {"steps": 2, "median_ns": 20.0 * ms, "by_request_median_ns": 20.0 * ms},
                "untraced": {"steps": 5, "median_ns": 20.0 * ms, "by_request_median_ns": 20.0 * ms},
                "decode_steps": 7,
                "more_rows_than_requests": 1,
            }
            and cad["q"]["steps"] == 2
            and cad["q"]["untraced"] == {"steps": 0, "median_ns": None, "by_request_median_ns": None},
            f"the token cadence of a phase: a decoding step's begin to the next step's, whatever the next is ({cad['p']})",
        )
        mixed = {
            "steps": [],
            "load": [
                step(0, 100, 10, kind="mixed", n_rows=900),
                step(1, 130, 10),
                step(2, 150, 10, untimed=True),
                step(3, 170, 10),
            ],
        }
        cad = census.token_cadence(mixed, P.intervals({"p": (0.0, 1.0)}), 0)["p"]
        check(
            cad["steps"] == 1 and cad["median_ns"] == 30.0 * ms and cad["decode_steps"] == 0,
            f"a mixed step decodes too, and a step before a counter step has no cadence ({cad})",
        )
        # two regimes in one phase: 300 quick steps of 2 requests, then 100 slower steps of 24. Counted by step
        # the median is the quick regime's; counted by request, the slow one's, where the tokens are
        regimes = {
            "steps": [],
            "load": [step(i, 100 + 10 * i, 5, r=2, n_rows=2) for i in range(300)]
            + [step(300 + i, 3100 + 13 * i, 5, r=24, n_rows=24) for i in range(101)],
        }
        cad = census.token_cadence(regimes, P.intervals({"p": (0.0, 10.0)}), 0)["p"]
        check(
            cad["steps"] == 400 and cad["median_ns"] == 10.0 * ms and cad["by_request_median_ns"] == 13.0 * ms,
            f"a phase whose batch changes: 10 ms by step, 13 ms by request ({cad['median_ns'] / ms}, {cad['by_request_median_ns'] / ms})",
        )
        check(
            census.token_cadence(part, {}, 0) == {}
            and census.token_cadence({"load": [x[:5] for x in part["load"]]}, P.intervals({"p": (0.0, 1.0)}), 0) == {},
            "the cadence too: no phases, or a part from before these values: nothing",
        )
        check(
            census.decode_periods(part, {}, 0) == {}
            and census.decode_periods(part, P.intervals({"p": (0.0, 1.0)}), None) == {}
            and census.decode_periods({"load": [x[:5] for x in part["load"]]}, P.intervals({"p": (0.0, 1.0)}), 0) == {},
            "no phases, no clock offset, or a part from before these values: nothing",
        )
        cov = census.step_coverage(part)
        check(
            cov
            == {
                "decode": {
                    "steps": 7,
                    "host_ns": 102 * ms,
                    "traced": 3,
                    "with_kernels": 2,
                    "traced_host_ns": 60 * ms,
                    "rows": 48,
                },
                "prefill": {
                    "steps": 1,
                    "host_ns": 900 * ms,
                    "traced": 0,
                    "with_kernels": 0,
                    "traced_host_ns": 0,
                    "rows": 5000,
                },
            },
            f"the steps by kind: every one with its host times, the traced ones, and those a kernel ran in ({cov})",
        )

        # a client file with the ITL reaches the check; the fixture's decode steps run several rows a request
        Path(f).write_text(
            json.dumps(
                {
                    "phases": {"aiperf_profiling": two},
                    "in_flight_time_weighted": {"aiperf_profiling": 2.0},
                    "itl_median_ms": {"aiperf_profiling": 0.005},
                }
            )
        )
        ruppell("check", run, "--expect-ranks", "2", "--aiperf", f)
        v = next(
            v
            for k, v in json.loads(Path(run, "check.json").read_text())["criteria"].items()
            if "inter-token latency" in k
        )
        check(
            v["pass"] is None
            and v["value"]["client_itl_median_ms"] == 0.005
            and "more rows than requests" in v["status"],
            f"check --aiperf with the client's ITL: read, and not compared where a step is not a token ({v['status'][:60]})",
        )
        cad = [
            x["by_client_phase"]["aiperf_profiling"]["token_cadence"]
            for x in json.loads(Path(run, "census_summary.json").read_text())["processes"].values()
        ]
        check(
            len(cad) == 2 and all(c["steps"] >= 1 and c["median_ns"] == 8200.0 for c in cad),
            f"the census has the phase's token cadence: the fixture's steps begin 8.2 us apart ({cad[0]})",
        )
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
