# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of `ruppell check RUN`, no GPU.

    PYTHONPATH=python python3 tests/test_check_offline.py

On test_offline's synthetic serving run (two ranks, engine steps), checks that:
- `ruppell check RUN --expect-ranks 2` writes check.json and report.json, and no Chrome trace, and fails
  exactly what the synthetic records lack (named startup steps), with exit 1 and a summary naming it;
- its report is export's, but for the trace-only fields (flows, tracks);
- the census is computed when missing and reused when present;
- a wrong rank count fails the run (exit 1), and the summary names the criterion;
- ranks that each schedule their own batch (the run field `rank_batches`) pass the merge on fingerprints
  that differ, in `check` and in the run database, and fail it when one recorded fewer steps;
- `check` and `census` read the run database: they build it once and reuse it, put it where `--db` says,
  refuse one built in slices, refuse in one line without DuckDB, and still answer for a run whose processes
  ran no kernel.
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

from test_offline import make

PASSED, FAILED = [], []
ENV = {**os.environ, "PYTHONPATH": PYTHON_DIR}


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def ruppell(*args):
    return subprocess.run(
        [sys.executable, "-m", "ruppell", *args], env=ENV, capture_output=True, text=True, timeout=300
    )


def main():
    with tempfile.TemporaryDirectory() as tmp:
        run = os.path.join(tmp, "serve")
        make(os.path.join(run, "host-100"), rank=0, engine=True, side_late=True)
        make(os.path.join(run, "host-101"), rank=1, engine=True, side_late=True)

        # the synthetic records name no startup steps (warmup, capture): that criterion fails on both
        # ranks, and every other evaluated one passes
        startup = {f"rank {r} (worker): named startup steps" for r in (0, 1)}
        p = ruppell("check", run, "--expect-ranks", "2")
        result = json.loads(Path(run, "check.json").read_text())
        crit = result["criteria"]
        failed = {k for k, v in crit.items() if v["pass"] is False}
        check(
            p.returncode == 1 and result["ok"] is False and failed == startup,
            f"check fails exactly the startup-steps criteria ({sorted(failed)})",
        )
        check(
            p.stdout.startswith("ruppell check: FAILED") and all(f"failed: {k}" in p.stdout for k in startup),
            "the summary gives the verdict and names each failed criterion",
        )
        check(result["inputs"]["expect_ranks"] == 2, "check.json records its inputs")
        check(
            crit["worker_processes_with_engine_steps"]["pass"] and crit["merge"]["pass"] and crit["census"]["pass"],
            "the workers, the merge and the census pass",
        )
        check(
            crit["witness"]["pass"] is None and crit["witness"]["status"] == "not run", "what was not given is not run"
        )
        check(not os.path.exists(os.path.join(run, "trace.json")), "no Chrome trace written")
        check(os.path.exists(os.path.join(run, "census_summary.json")), "the census computed when missing")

        mine = json.loads(Path(run, "report.json").read_text())
        p = ruppell("export", run, "-o", os.path.join(tmp, "trace.json"))
        theirs = json.loads(Path(run, "report.json").read_text())
        trace_only = ("flows", "tracks")
        check(
            p.returncode == 0
            and {k: v for k, v in mine.items() if k not in trace_only}
            == {k: v for k, v in theirs.items() if k not in trace_only},
            "check's report is export's, but for the trace-only fields",
        )

        os.utime(os.path.join(run, "census_summary.json"), (1, 1))
        p = ruppell("check", run, "--expect-ranks", "3")
        bad = json.loads(Path(run, "check.json").read_text())
        check(
            p.returncode == 1 and bad["criteria"]["worker_processes_with_engine_steps"]["pass"] is False,
            "a wrong rank count fails its criterion (exit 1)",
        )
        check("failed: worker_processes_with_engine_steps" in p.stdout, "the summary names it")
        act = bad["criteria"]["worker_processes_with_engine_steps"].get("action") or ""
        check(
            "--expect-ranks" in act and f"    do: {act}" in p.stdout,
            "a failed criterion carries what to do, and the summary prints it under the failure",
        )
        check(
            all("action" not in v for v in bad["criteria"].values() if v["pass"] is not False and not v.get("warning")),
            "a criterion that passed or was not run carries no action",
        )
        from ruppell.validate import run_check

        said = run_check.summary(
            {
                "ok": False,
                "criteria": {
                    "load": {
                        "pass": False,
                        "status": "no aiperf_profiling phase in the client file",
                        "action": "fix it",
                    },
                    "other": {"pass": False, "action": "fix that"},
                },
            }
        )
        check(
            "  failed: load\n    why: no aiperf_profiling phase in the client file\n    do: fix it" in said
            and "  failed: other\n    do: fix that" in said,
            "the summary says why a criterion failed where the check knows the reason, above what to do",
        )
        only_report = ("attributed by", "kernels before the first engine step", ": buffer", "top unattributed kernels")
        check(
            all(bool(run_check.action(k)) != any(x in k for x in only_report) for k in bad["criteria"]),
            "every criterion that can fail has an action, and one that only reports has none",
        )
        check(
            run_check.action(
                "running requests (census, time-weighted) vs aiperf in flight, profiling phase"
            ).startswith("The steps the census covered")
            and run_check.action("census").startswith("The census names"),
            "a name that holds two needles takes the first (the load check, not the census)",
        )
        check(os.path.getmtime(os.path.join(run, "census_summary.json")) == 1, "a census present is reused")

        # the coverage of the engine's time by traced steps, and the decode steps' period against the client's
        # median inter-token latency
        cov_name = next(k for k in crit if k.startswith("traced steps:"))
        itl_name = next(k for k in crit if "inter-token latency" in k)
        check(
            crit[cov_name]["pass"] is True
            and crit[cov_name]["value"]["holes"] == []
            and crit[itl_name]["pass"] is None
            and crit[itl_name]["status"] == "not run",
            "a run traced in full has no hole, and without a client file the token cadence is not run",
        )
        rep = json.loads(Path(run, "report.json").read_text())
        census = json.loads(Path(run, "census_summary.json").read_text())
        n_proc = len(census["processes"])

        def with_coverage(kinds):
            c = json.loads(json.dumps(census))
            for v in c["processes"].values():
                v["step_coverage"] = {
                    k: {
                        "steps": n,
                        "host_ns": host,
                        "traced": t,
                        "with_kernels": t,
                        "traced_host_ns": 0,
                        "rows": n_rows,
                    }
                    for k, (n, host, t, n_rows) in kinds.items()
                }
            return c

        # prefill is most of the time and untraced; the engine's idle steps ran no row; decode has its steps
        hole = run_check.evaluate(
            rep,
            with_coverage(
                {"prefill": (101, 625, 0, 800000), "decode": (3610, 313, 380, 19000), "empty": (47, 62, 0, 0)}
            ),
        )
        v = hole["criteria"][cov_name]
        check(
            v["pass"] is None
            and v.get("warning") is True
            and [h["kind"] for h in v["value"]["holes"]] == ["prefill"] * n_proc
            and "prefill is 62% of the engine's time, with 0 of its 101 steps in the tables" in v["status"]
            and "RUPPELL_DETAIL_KINDS" in v["action"]
            and "skips them by default (RUPPELL_DETAIL_SKIP)" in v["action"]
            and hole["ok"] == run_check.evaluate(rep, census)["ok"],
            f"a kind that is much of the engine's time with no traced step warns, names it and its share, and "
            f"does not fail the check ({v['status'][:80]})",
        )
        said = run_check.summary(hole)
        check(
            f"  warning: {cov_name}\n    why: " in said
            and "    do: A step kind" in said
            and said.splitlines()[0].endswith("1 with a warning)"),
            "the summary prints a warning with why and what to do, and counts it apart from what was not run",
        )
        few = run_check.evaluate(rep, with_coverage({"decode": (3454, 900, 2, 9000), "mixed": (38, 100, 38, 9000)}))[
            "criteria"
        ][cov_name]
        check(
            few.get("warning") is True and [h["kind"] for h in few["value"]["holes"]] == ["decode"] * n_proc,
            "a kind traced on fewer than three steps is the same case",
        )
        fine = run_check.evaluate(
            rep,
            with_coverage({"decode": (3454, 900, 80, 9000), "mixed": (38, 100, 38, 9000), "prefill": (4, 10, 0, 100)}),
        )["criteria"][cov_name]
        check(
            fine["pass"] is True and "warning" not in fine and "action" not in fine,
            "kinds with three steps or more in the tables pass, and an untraced kind under 5% of the time is no hole",
        )
        old = json.loads(json.dumps(census))
        for proc in old["processes"].values():
            proc.pop("step_coverage")
        v = run_check.evaluate(rep, old)["criteria"][cov_name]
        check(
            v["pass"] is None and "earlier ruppell" in v["status"] and "warning" not in v,
            "a census summary from before the steps by kind is not run, and says to compute it again",
        )
        saved = run_check.HOLE_FAILS
        run_check.HOLE_FAILS = True
        try:
            failing = run_check.evaluate(
                rep, with_coverage({"prefill": (101, 625, 0, 800000), "decode": (3610, 313, 380, 19000)})
            )
        finally:
            run_check.HOLE_FAILS = saved
        v = failing["criteria"][cov_name]
        check(
            v["pass"] is False
            and failing["ok"] is False
            and "prefill is 67%" in v["status"]
            and "RUPPELL_DETAIL_KINDS" in v["action"]
            and "warning" not in v,
            "with HOLE_FAILS a hole fails the check, with the same reason and action",
        )

        def with_period(all_ms, traced_ms, untraced_ms, more=0, by_step_ms=None):
            # the cadence of the phase's decoding steps (by request; by step where it differs), and their own
            # period 3 ms under it (a step that ends before the scheduler's turn)
            c = json.loads(json.dumps(census))
            for v in c["processes"].values():
                v["by_client_phase"] = {
                    "aiperf_profiling": {
                        "token_cadence": {
                            "steps": 3069,
                            "median_ns": (by_step_ms or all_ms) * 1e6,
                            "by_request_median_ns": all_ms * 1e6,
                            "traced": {
                                "steps": 320,
                                "median_ns": traced_ms * 1e6,
                                "by_request_median_ns": traced_ms * 1e6,
                            },
                            "untraced": {
                                "steps": 2749,
                                "median_ns": untraced_ms * 1e6,
                                "by_request_median_ns": untraced_ms * 1e6,
                            },
                            "decode_steps": 3060,
                            "more_rows_than_requests": more,
                        },
                        "decode_host_period": {
                            "steps": 3060,
                            "median_ns": (all_ms - 3) * 1e6,
                            "traced": {"steps": 320, "median_ns": (traced_ms - 3) * 1e6},
                            "untraced": {"steps": 2740, "median_ns": (untraced_ms - 3) * 1e6},
                            "more_rows_than_requests": more,
                        },
                    }
                }
            return c

        client = {"phases": {}, "in_flight_time_weighted": {}, "itl_median_ms": {"aiperf_profiling": 16.578}}
        v = run_check.evaluate(rep, with_period(16.5, 20.217, 16.442), aiperf=client)["criteria"][itl_name]
        check(
            itl_name == run_check.CADENCE_NAME
            and v["pass"] is True
            and all(abs(r - 16.5 / 16.578) < 1e-9 for r in v["value"]["ratio"].values())
            and all(abs(x - 16.5) < 1e-9 for x in v["value"]["cadence_median_ms"].values())
            and all(abs(x - 20.217) < 1e-9 for x in v["value"]["traced_cadence_median_ms"].values())
            and all(abs(x - 17.217) < 1e-9 for x in v["value"]["traced_decode_period_median_ms"].values())
            and all(abs(x - 13.442) < 1e-9 for x in v["value"]["untraced_decode_period_median_ms"].values()),
            f"a cadence within 10% of the client's median ITL passes, though a step's own period is 18% under it; the "
            f"traced and untraced medians are beside it ({sorted(set(v['value']['ratio'].values()))})",
        )
        slow = run_check.evaluate(rep, with_period(20.2, 20.2, 16.4), aiperf=client)
        v = slow["criteria"][itl_name]
        check(
            v["pass"] is False
            and slow["ok"] is False
            and "warning" not in v
            and "token cadence" in v["action"]
            and "begin to the next step's is 1.22 of the client's" in v["status"],
            f"a cadence 22% over the client's fails the check ({v['status'][:70]})",
        )
        saved = run_check.CADENCE_FAILS
        run_check.CADENCE_FAILS = False
        try:
            warned = run_check.evaluate(rep, with_period(20.2, 20.2, 16.4), aiperf=client)
        finally:
            run_check.CADENCE_FAILS = saved
        v = warned["criteria"][itl_name]
        check(
            v["pass"] is None
            and v.get("warning") is True
            and "1.22" in v["status"]
            and warned["ok"] == run_check.evaluate(rep, census)["ok"],
            "without CADENCE_FAILS it warns, with the same reason, and leaves the verdict",
        )
        # a phase whose batch changes: most steps are quick ones of few requests, most tokens come from slower
        # steps of many. The client's median is over tokens, and so is the figure compared
        v = run_check.evaluate(rep, with_period(16.5, 20.2, 16.4, by_step_ms=12.7), aiperf=client)["criteria"][itl_name]
        check(
            v["pass"] is True
            and all(abs(x - 12.7) < 1e-9 for x in v["value"]["cadence_by_step_median_ms"].values())
            and all(abs(x - 16.5) < 1e-9 for x in v["value"]["cadence_median_ms"].values()),
            "where the batch changes inside the phase, the cadence by request is compared, and the one by step is beside it",
        )
        old = with_period(16.5, 20.2, 16.4)
        for proc in old["processes"].values():
            proc["by_client_phase"]["aiperf_profiling"].pop("token_cadence")
        v = run_check.evaluate(rep, old, aiperf=client)["criteria"][itl_name]
        check(
            v["pass"] is None and "earlier ruppell" in v["status"],
            "a census summary from before the cadence: not run, and says to compute it again",
        )
        none = run_check.evaluate(rep, None)["criteria"]
        check(
            none[cov_name] == {"value": None, "pass": None, "status": "not run", "id": "traced_steps"}
            and none[itl_name]["status"] == "not run"
            and none[itl_name]["id"] == "token_cadence",
            "without a census both are in the list, not run",
        )
        v = run_check.evaluate(
            rep, with_period(16.5, 20.2, 16.4), aiperf={"phases": {}, "in_flight_time_weighted": {}}
        )["criteria"][itl_name]
        check(
            v["pass"] is None and "no itl_median_ms" in v["status"], "a client file without the ITL: not run, and why"
        )
        for bad in (0, 0.0, -1.5, "16.5", True, float("nan")):
            v = run_check.evaluate(
                rep, with_period(16.5, 20.2, 16.4), aiperf={**client, "itl_median_ms": {"aiperf_profiling": bad}}
            )
            v = v["criteria"][itl_name]
            check(
                v["pass"] is None and "not a positive number" in v["status"] and "warning" not in v,
                f"a client's ITL of {bad!r}: not run, and why",
            )
        v = run_check.evaluate(rep, with_period(16.5, 20.2, 16.4, more=3000), aiperf=client)["criteria"][itl_name]
        check(
            v["pass"] is None and "speculative" in v["status"],
            "decode steps of several rows a request: not run, and why",
        )
        v = run_check.evaluate(rep, with_period(16.5, 20.2, 16.4, more=3), aiperf=client)["criteria"][itl_name]
        check(v["pass"] is True, "a handful of such steps does not stop the comparison")

        # a run recorded with detail sampling, end to end: the warning is in check.json and in the summary, the
        # verdict is what the other criteria make it, and the census's steps by kind are birdeye's table
        from test_offline import make_sampled
        from ruppell.birdeye import run as be_run

        sampled = os.path.join(tmp, "sampled")
        make_sampled(sampled)
        p = ruppell("check", sampled, "--expect-ranks", "2")
        sc = json.loads(Path(sampled, "check.json").read_text())
        v = sc["criteria"][cov_name]
        check(
            v.get("warning") is True
            and v["pass"] is None
            and sorted({h["kind"] for h in v["value"]["holes"]}) == ["mixed", "prefill"]
            and f"  warning: {cov_name}" in p.stdout
            and {k for k, x in sc["criteria"].items() if x["pass"] is False} == startup,
            f"a sampled run: the kinds with too few traced steps warn, and fail nothing ({v['status'][:70]})",
        )
        be_run(sampled, out=os.path.join(tmp, "be_sampled"))
        import csv

        with open(os.path.join(tmp, "be_sampled", "step_coverage.csv"), newline="", encoding="utf-8") as f:
            table = {(r["rank"], r["step kind"]): r for r in csv.DictReader(f)}
        summ = json.loads(Path(sampled, "census_summary.json").read_text())["processes"]
        same = bool(table) and sum(len(x["step_coverage"]) for x in summ.values()) == len(table)
        for label, x in summ.items():
            for kind, c in x["step_coverage"].items():
                r = table.get((label.split(" (")[0], kind))
                same = (
                    same
                    and r is not None
                    and (int(r["steps"]), int(r["steps traced"]), int(r["steps with kernels"]))
                    == (c["steps"], c["traced"], c["with_kernels"])
                    and abs(float(r["host time (ms)"]) - c["host_ns"] / 1e6) < 1e-9
                )
        check(same, f"the census's steps by kind are birdeye's step_coverage, process for rank ({len(table)} rows)")

        # an adapter that did not attach left its note in the run directory: the check fails on it and says why
        check(
            crit["adapters attached"]["pass"] is True and crit["adapters attached"]["value"] == [],
            "adapters attached: no note in the run directory",
        )
        note = os.path.join(run, "adapter_not_active-host-7.json")
        Path(note).write_text(
            json.dumps({"adapter": "vllm", "pid": 7, "problems": ["execute_model: the signature changed"]})
        )
        p = ruppell("check", run, "--expect-ranks", "2")
        c = json.loads(Path(run, "check.json").read_text())["criteria"]["adapters attached"]
        check(
            p.returncode == 1
            and c["pass"] is False
            and c["value"][0]["problems"] == ["execute_model: the signature changed"]
            and "did not attach" in c["action"]
            and "failed: adapters attached" in p.stdout,
            "an adapter that did not attach fails the check, with the process and what differs",
        )
        os.remove(note)

        # records that did not reach the disk, or whose last flush failed, are not complete, and the check
        # says which: the tool writes both in meta.json
        def with_meta(rank_dir, **keys):
            path = os.path.join(run, rank_dir, "meta.json")
            meta = json.loads(Path(path).read_text())
            meta = {k: v for k, v in {**meta, **keys}.items() if v is not None}
            Path(path).write_text(json.dumps(meta))

        name = "rank {} (worker): records complete (a final flush, or the adapter's flush at shutdown)"
        with_meta("host-100", write_errors={"dispatch.bin": "No space left on device"}, final=True)
        with_meta("host-101", final=False, flush_failures=1)
        p = ruppell("check", run, "--expect-ranks", "2")
        crit = json.loads(Path(run, "check.json").read_text())["criteria"]
        c0, c1 = crit[name.format(0)], crit[name.format(1)]
        check(
            p.returncode == 1
            and c0["pass"] is False
            and c0["value"]["write_errors"] == {"dispatch.bin": "No space left on device"}
            and "write_errors" in c0["action"]
            and "free the space" in c0["action"],
            "a record file with a failed write: the records are not complete though meta.json says final",
        )
        check(
            c1["pass"] is False
            and c1["value"] == {"records_complete": False, "finalized": False, "write_errors": {}, "flush_failures": 1},
            "a last flush that failed: not final, so not complete, with the count of failed flushes",
        )
        # the adapter's own flush at shutdown ended the records before the tool's last flush failed
        with open(os.path.join(run, "host-101", "defs.tsv"), "a") as f:
            f.write("\t".join(("0", "context", "records_complete", '{"value": true}')) + "\n")
        with_meta("host-100", write_errors=None)
        p = ruppell("check", run, "--expect-ranks", "2")
        crit = json.loads(Path(run, "check.json").read_text())["criteria"]
        check(
            crit[name.format(1)]["pass"] is True and crit[name.format(0)]["pass"] is True,
            "records the adapter's shutdown flush ended are complete, whatever the tool's last flush did after",
        )

        # Ranks whose fingerprints differ fail the merge. Where each rank schedules its own batch (data-parallel
        # attention) they differ by design: the run field says so, and the merge then holds the ranks to the
        # number of engine steps each recorded.
        dp = os.path.join(tmp, "dp")
        make(os.path.join(dp, "host-100"), rank=0, engine=True, side_late=True)
        make(os.path.join(dp, "host-101"), rank=1, engine=True, side_late=True, fp_shift=3)
        ruppell("check", dp, "--expect-ranks", "2")
        m = json.loads(Path(dp, "check.json").read_text())["criteria"]["merge"]
        check(
            m["pass"] is False and m["value"]["first_divergent_step"] == 3 and "rank_batches" in m["action"],
            "ranks that share their batches and differ on a fingerprint fail the merge",
        )
        for host in ("host-100", "host-101"):
            with open(os.path.join(dp, host, "defs.tsv"), "a") as f:
                f.write("\t".join(("0", "context", "rank_batches", '{"value": "own"}')) + "\n")
        ruppell("check", dp, "--expect-ranks", "2")
        m = json.loads(Path(dp, "check.json").read_text())["criteria"]["merge"]
        v = m["value"]
        both = {"rank 0 (worker)": 5, "rank 1 (worker)": 5}
        check(
            m["pass"] is True
            and v["rank_batches"] == "own"
            and v["fingerprint_mismatches"] is None
            and v["engine_steps_recorded_per_rank"] == both,
            "ranks that schedule their own batches pass it on the number of steps each recorded",
        )
        try:
            import duckdb
        except ImportError:
            duckdb = None
            print("skip the run database's merge (no duckdb)")
        if duckdb is not None:
            from ruppell import db

            p = ruppell("db", dp)
            con = duckdb.connect(db.db_path(dp), read_only=True)
            merge = json.loads(con.execute("SELECT value FROM meta WHERE key = 'info'").fetchall()[0][0])["merge"]
            con.close()
            check(
                p.returncode == 0
                and merge["merge_ok"] is True
                and merge["rank_batches"] == "own"
                and merge["engine_steps_recorded_per_rank"] == both,
                "the run database's merge says the same",
            )
        # a rank that lost its last step's records
        steps = os.path.join(dp, "host-101", "steps.tsv")
        kept = [ln for ln in Path(steps).read_text().splitlines(keepends=True) if not ln.startswith("4\t")]
        Path(steps).write_text("".join(kept))
        ruppell("check", dp, "--expect-ranks", "2")
        m = json.loads(Path(dp, "check.json").read_text())["criteria"]["merge"]
        check(
            m["pass"] is False
            and "lost its last records" in m["action"]
            and m["value"]["engine_steps_recorded_per_rank"] == {"rank 0 (worker)": 5, "rank 1 (worker)": 4},
            "and fail it when one rank recorded fewer steps",
        )

        # `check` and `census` read the run database (ruppell.db.run_parts): built once, then reused
        dbrun = os.path.join(tmp, "dbrun")
        make(os.path.join(dbrun, "host-100"), rank=0, engine=True, side_late=True)
        make(os.path.join(dbrun, "host-101"), rank=1, engine=True, side_late=True)
        base = os.path.join(dbrun, "ruppell.duckdb")
        p = ruppell("check", dbrun, "--expect-ranks", "2", "--jobs", "1")
        check(p.returncode == 1 and os.path.exists(base), "check builds the run's database, beside the run")
        os.utime(base, (1, 1))
        first = json.loads(Path(dbrun, "check.json").read_text())
        p = ruppell("census", dbrun)
        q = ruppell("check", dbrun, "--expect-ranks", "2")
        check(
            p.returncode == 0
            and q.returncode == 1
            and os.path.getmtime(base) == 1
            and json.loads(Path(dbrun, "check.json").read_text()) == first,
            "census and a second check reuse it, and the check says the same",
        )
        other = os.path.join(tmp, "elsewhere.duckdb")
        os.remove(base)
        p = ruppell("check", dbrun, "--expect-ranks", "2", "--db", other)
        check(
            p.returncode == 1
            and os.path.exists(other)
            and not os.path.exists(base)
            and json.loads(Path(dbrun, "check.json").read_text()) == first,
            "--db puts the database elsewhere, and the check says the same",
        )
        # one built in slices keeps no report of a process: refused, in one line, with what to do
        p = subprocess.run(
            [sys.executable, "-m", "ruppell", "db", dbrun, "--force", "--slice-dispatches", "7"],
            env=ENV,
            capture_output=True,
            text=True,
            timeout=300,
        )
        for cmd in ("check", "census"):
            q = ruppell(cmd, dbrun)
            err = [ln for ln in q.stderr.splitlines() if ln.startswith(f"ruppell {cmd}: ") and "built in slices" in ln]
            check(
                p.returncode == 0
                and q.returncode == 2
                and len(err) == 1
                and "ruppell db RUN --force" in err[0]
                and "Traceback" not in q.stderr,
                f"{cmd} refuses a database built in slices, in one line",
            )
        os.remove(base)
        # without DuckDB: one line that names the install, exit 2
        shadow = os.path.join(tmp, "shadow")
        os.makedirs(shadow)
        with open(os.path.join(shadow, "duckdb.py"), "w") as f:
            f.write("raise ImportError('no duckdb in this environment')\n")
        for cmd in ("check", "census"):
            q = subprocess.run(
                [sys.executable, "-m", "ruppell", cmd, dbrun],
                env={**ENV, "PYTHONPATH": shadow + os.pathsep + PYTHON_DIR},
                capture_output=True,
                text=True,
                timeout=300,
            )
            err = [ln for ln in q.stderr.splitlines() if ln.startswith(f"ruppell {cmd}: ")]
            check(
                q.returncode == 2
                and len(err) == 1
                and "needs duckdb and pyarrow" in err[0]
                and "pip install" in err[0]
                and "Traceback" not in q.stderr,
                f"{cmd} without DuckDB refuses in one line that names the install",
            )
        # a run whose processes ran no kernel has no database (`ruppell db` refuses it); check still answers
        nowork = os.path.join(tmp, "nowork")
        make(os.path.join(nowork, "host-100"), rank=0, engine=True)
        for name in ("dispatch.bin", "copies.bin"):
            path = os.path.join(nowork, "host-100", name)
            if os.path.exists(path):
                open(path, "wb").close()
        p = ruppell("db", nowork)
        q = ruppell("check", nowork, "--expect-ranks", "1")
        c = (
            json.loads(Path(nowork, "check.json").read_text())
            if os.path.exists(os.path.join(nowork, "check.json"))
            else {}
        )
        check(
            p.returncode == 2
            and "no process ran kernels" in p.stderr
            and q.returncode == 1
            and c.get("criteria", {}).get("worker_processes_with_engine_steps", {}).get("pass") is False
            and not os.path.exists(os.path.join(nowork, "ruppell.duckdb")),
            "a run whose processes ran no kernel: no database, and check fails it on its criteria",
        )
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
