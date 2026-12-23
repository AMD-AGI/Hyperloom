# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the check an analysis runs first, and of the verdict it carries, no GPU.

    PYTHONPATH=python python3 tests/test_check_first_offline.py

On synthetic serving runs of two ranks (one whole, one recorded with detail sampling, one with a replay
that does not join), checks that:
- the light check (ruppell.validate.run_check.light) finds what `ruppell check RUN` finds, criterion for
  criterion, and writes no file but the run's database;
- the run database keeps each process's entry in the census summary, as the census of its parts has it, so
  the light check reads a row a process and none of a part's rows;
- a verdict has the few keys an analysis carries: ok, the counts, and each criterion that failed or warns by
  its id, name, process and status;
- the verdict an analysis carries is of the whole run; it comes from check.json when `ruppell check` wrote
  one, with that file's time and what the check was given, and from the database otherwise, with no input;
  a check.json of another format, or one that does not parse, is not read;
- a run the check cannot read (a database built in slices) gives a verdict that says so, and no error; nor
  does a fault in the check itself: the analysis that carries the verdict goes on;
- `ruppell birdeye` carries it in birdeye.json, in what it prints and in one line under REPORT.md's title,
  the same under --window; `ruppell rules` in its JSON and its text; `ruppell sql` says on stderr when the
  check failed, and its result is what it was;
- --no-check leaves all of it out, and the report is then the one without the line and the key; a trace of
  another profiler has no check.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, "..", "python"))
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

from test_offline import make, make_sampled

PASSED, FAILED = [], []
ENV = {**os.environ, "PYTHONPATH": PYTHON_DIR}
VERDICT = ("ok", "passed", "not_run", "failed", "warnings")
HEAD = "Check of the whole run: "


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def ruppell(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", "ruppell", *args], env=env or ENV, capture_output=True, text=True, timeout=600
    )


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def verdict_of(v):
    return {k: v.get(k) for k in VERDICT}


def serving(run):
    for r in (0, 1):
        make(os.path.join(run, f"host-10{r}"), rank=r, engine=True, side_late=True)
    return run


def test_light(tmp):
    from ruppell import census, db, formats
    from ruppell.validate import run_check

    runs = {
        "whole": serving(os.path.join(tmp, "whole")),
        "sampled": os.path.join(tmp, "sampled"),
        "broken": os.path.join(tmp, "broken"),
    }
    for r in (0, 1):
        make(os.path.join(runs["broken"], f"host-10{r}"), rank=r, engine=True, break_replay=None if r else 2)
    make_sampled(runs["sampled"])

    light = {}
    for name, run in runs.items():
        before = set(os.listdir(run))
        light[name] = run_check.light(run)
        wrote = sorted(set(os.listdir(run)) - before)
        check(
            wrote == ["ruppell.duckdb"], f"{name}: the light check writes the run's database and nothing else ({wrote})"
        )

    # what it reads: each process's entry in the census summary, kept by the database's workers
    for name, run in runs.items():
        reports, parts, merge = db.run_parts(run)
        got_reports, entries, got_merge = db.run_summaries(run)
        facts = census.run_facts(reports, merge)
        out = os.path.join(tmp, "census-" + name)
        os.makedirs(out)
        whole = census.assemble(parts, facts, None, out)
        check(
            same(entries, whole["processes"])
            and list(entries) == list(whole["processes"])
            and len(entries) == 2
            and same(got_reports, reports)
            and same(got_merge, merge),
            f"{name}: the database keeps each process's entry in the census summary, as the census of its parts has it",
        )
        check(
            same(census.summarise(entries, facts, sum(e["steps"] for e in entries.values())), whole)
            and all(same(census.process_summary(p), entries[p["label"]]) for p in parts)
            and all("summary" not in p for p in parts),
            f"{name}: the summary made from the kept entries is the census's own, and the parts read back are the parts",
        )

    # what `ruppell check RUN` finds
    full = {}
    for name, run in runs.items():
        p = ruppell("check", run)
        full[name] = json.loads(Path(run, "check.json").read_text())
        check(
            p.returncode == (0 if full[name]["ok"] else 1)
            and same(light[name]["criteria"], full[name]["criteria"])
            and light[name]["ok"] == full[name]["ok"],
            f"{name}: the light check finds what `ruppell check RUN` finds ({len(full[name]['criteria'])} criteria)",
        )
    check(
        light["whole"][formats.KEY] == formats.of("check.json") and light["whole"]["inputs"].get("light") is True,
        "its result is a check's, and says it is the light one",
    )
    failed = [k for k, v in light["broken"]["criteria"].items() if v["pass"] is False]
    check(any("registry" in k for k in failed), f"a replay that does not join fails it ({len(failed)} failed)")

    # the verdict an analysis carries
    v = run_check.verdict(light["sampled"])
    crit = light["sampled"]["criteria"]
    check(
        set(v) == set(VERDICT)
        and v["ok"] is light["sampled"]["ok"]
        and v["passed"] + v["not_run"] + len(v["failed"]) + len(v["warnings"]) == len(crit),
        f"a verdict: ok, the counts, what failed and what warns ({v['passed']} passed, {v['not_run']} not run)",
    )
    w = v["warnings"]
    check(
        len(w) == 1
        and w[0]["id"] == "traced_steps"
        and w[0]["name"] == run_check.HOLE_NAME
        and w[0].get("status")
        and "process" not in w[0],
        "a criterion that warns: its id, its name and its status",
    )
    f = run_check.verdict(light["broken"])["failed"]
    check(
        f
        and all(x["id"] and x["name"].startswith(x["process"] + ": ") for x in f if "process" in x)
        and any(x["id"] == "registry" and x.get("process") == "rank 0 (worker)" for x in f),
        "a process's own criterion that failed: its id, its name and its process",
    )

    # where it comes from: check.json when `ruppell check` wrote one, else the database
    run = runs["whole"]
    path = os.path.join(run, "check.json")
    got = run_check.carried(run)
    check(
        got["from"] == run_check.FROM_FILE
        and got["of"] == run_check.OF
        and same(verdict_of(got), run_check.verdict(full["whole"]))
        and got["inputs"] == {"expect_ranks": None, "given": []}
        and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", got.get("written", "")),
        f"with a check.json of this format the verdict is its own, with the file's time ({got.get('written')})",
    )
    line = run_check.carried_line(got)
    check(
        line.startswith(HEAD + "FAILED (")
        and f"from check.json of {got['written']}, checked with no input)" in line
        and "\n" not in line,
        f"in one line ({line[:100]}...)",
    )
    client = os.path.join(tmp, "client.json")
    with open(client, "w") as fh:
        json.dump({"phases": {}, "in_flight_time_weighted": {}}, fh)
    ruppell("check", run, "--expect-ranks", "3", "--aiperf", client)
    got = run_check.carried(run)
    check(
        got["from"] == run_check.FROM_FILE
        and any(x["id"] == "workers" for x in got["failed"])
        and not any(x["id"] == "workers" for x in run_check.verdict(light["whole"])["failed"])
        and got["inputs"] == {"expect_ranks": 3, "given": ["aiperf"]}
        and "checked with expect_ranks 3, aiperf)" in run_check.carried_line(got),
        "so it has what the host gave the check: one rank too many expected fails `workers` there, and the inputs are named",
    )
    for what, text in (
        ("of another format", json.dumps({**full["whole"], formats.KEY: "ruppell.check/0"})),
        ("with no format", json.dumps({k: x for k, x in full["whole"].items() if k != formats.KEY})),
        ("that does not parse", "{"),
    ):
        with open(path, "w") as fh:
            fh.write(text)
        got = run_check.carried(run)
        check(
            got.get("from") == run_check.FROM_DB
            and same(verdict_of(got), run_check.verdict(light["whole"]))
            and "written" not in got
            and got["inputs"] == {"expect_ranks": None, "given": []},
            f"a check.json {what} is not read: the verdict is the database's",
        )
    os.remove(path)
    got = run_check.carried(run)
    line = run_check.carried_line(got)
    check(
        got["from"] == run_check.FROM_DB
        and got["of"] == run_check.OF
        and "from the run database, with no input: the criteria that need one were not run)" in line
        and line.startswith(HEAD),
        "and with none, the database's, which says no input was given",
    )
    os.remove(os.path.join(runs["sampled"], "check.json"))
    line = run_check.carried_line(run_check.carried(runs["sampled"]))
    check(
        "1 with a warning; from the run database" in line and line.endswith("; warns: traced_steps"),
        "a criterion that warns is named after the ones that failed",
    )

    # what a command that prints only its result says on stderr
    ok = {
        "of": run_check.OF,
        "ok": True,
        "passed": 3,
        "not_run": 0,
        "failed": [],
        "warnings": [],
        "from": run_check.FROM_DB,
        "inputs": {"expect_ranks": None, "given": []},
    }
    warns = {**ok, "warnings": [{"id": "traced_steps", "name": "n"}]}
    bad = {**warns, "ok": False, "failed": [{"id": "merge", "name": "merge"}]}
    said = run_check.carried_warning(bad, "sql", "RUN") or ""
    check(
        run_check.carried_warning(ok, "sql", "RUN") is None
        and run_check.carried_warning(warns, "sql", "RUN") is None
        and run_check.carried_warning({"of": run_check.OF, "ok": None, "status": "not checked: x"}, "sql", "RUN")
        is None
        and said.startswith("ruppell sql: [WARNING] RUN: " + HEAD + "FAILED (")
        and "failed: merge; warns: traced_steps" in said
        and "--no-check" in said
        and "\n" not in said,
        "a run that passed, that only warns, or that was not checked says nothing on stderr; one that failed says one line",
    )

    # a fault in the check itself is not the analysis's: the verdict says "not checked", and why
    real = run_check.light

    def broken(*a, **k):
        raise KeyError("summary")

    run_check.light = broken
    try:
        got = run_check.carried(runs["whole"])
    finally:
        run_check.light = real
    check(
        got.get("ok") is None
        and got["of"] == run_check.OF
        and "from" not in got
        and "not checked: the check itself failed (KeyError: 'summary')" in got.get("status", "")
        and run_check.carried_warning(got, "sql", "RUN") is None
        and run_check.carried_line(got).startswith(HEAD + "not checked: "),
        f"an error of the light check: not checked, with the error, and no exception ({got.get('status', '')[:60]})",
    )
    check(
        run_check.is_run(runs["whole"])
        and not run_check.is_run(None)
        and not run_check.is_run(os.path.join(tmp, "nothing"))
        and not run_check.is_run(runs["whole"], "kineto")
        and not run_check.is_run(tmp),
        "a ruppell run is a directory with a process in it, read as ruppell's: not a missing path, another format or none",
    )

    # a run the check cannot read: a verdict that says so
    saved = os.environ.get("RUPPELL_DB_SLICE_DISPATCHES")
    os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = "3"
    try:
        db.ensure(runs["broken"], "ruppell", force=True, quiet=True)
        kept = run_check.carried(runs["broken"])
        os.remove(os.path.join(runs["broken"], "check.json"))
        got = run_check.carried(runs["broken"])
    finally:
        if saved is None:
            os.environ.pop("RUPPELL_DB_SLICE_DISPATCHES")
        else:
            os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = saved
    check(
        kept.get("from") == run_check.FROM_FILE and kept["ok"] is False,
        "a database built in slices beside a check.json: the verdict is the file's",
    )
    check(
        got.get("ok") is None
        and "built in slices" in got.get("status", "")
        and "from" not in got
        and got["of"] == run_check.OF
        and run_check.carried_line(got).startswith(HEAD + "not checked: "),
        f"a database built in slices: not checked, and why ({got.get('status', '')[:70]})",
    )


def test_carrying(tmp):
    from test_birdeye_offline import kineto_trace

    from ruppell.validate import run_check

    run = serving(os.path.join(tmp, "carry"))

    def birdeye(name, *args, src=run):
        out = os.path.join(tmp, name)
        p = ruppell("birdeye", src, "--out", out, *args)
        printed = json.JSONDecoder().raw_decode(p.stdout)[0] if p.returncode == 0 else {}  # then REPORT.md's path
        meta = json.loads(Path(out, "birdeye.json").read_text()) if p.returncode == 0 else {}
        report = Path(out, "REPORT.md").read_text(encoding="utf-8").split("\n") if p.returncode == 0 else []
        return printed, meta, report, out

    printed, meta, report, out = birdeye("with")
    v = meta.get("check") or {}
    check(
        v.get("of") == run_check.OF
        and v.get("from") == run_check.FROM_DB
        and v.get("ok") is False
        and any(x["id"] == "startup_steps" for x in v.get("failed", []))
        and printed.get("check") == v,
        f"birdeye carries the run's check in birdeye.json and in what it prints ({run_check.carried_line(v)[:80]}...)",
    )
    check(
        report[:5][0].startswith("# birdeye: ")
        and report[1] == ""
        and report[2] == run_check.carried_line(v)
        and report[3] == ""
        and report[4].startswith("|")
        and sum(x.startswith(HEAD) for x in report) == 1,
        "and in one line under REPORT.md's title, before the provenance table",
    )
    check(
        not os.path.exists(os.path.join(run, "check.json"))
        and not os.path.exists(os.path.join(run, "report.json"))
        and not os.path.exists(os.path.join(run, "census_summary.json")),
        "the check it ran wrote no check.json, no report.json and no census in the run directory",
    )
    rules_json = json.loads(Path(out, "rules.json").read_text())
    check("check" not in rules_json, "the rules.json beside it does not repeat it")

    printed_no, meta_no, report_no, _ = birdeye("without", "--no-check")
    check(
        "check" not in meta_no and "check" not in printed_no and not any(x.startswith(HEAD) for x in report_no),
        "--no-check: no key in birdeye.json or in what is printed, and no line",
    )
    check(
        report_no == report[:2] + report[4:]
        and same({k: x for k, x in meta.items() if k != "check"}, meta_no)
        and same(
            {k: x for k, x in printed.items() if k not in ("check", "out")},
            {k: x for k, x in printed_no.items() if k != "out"},
        ),
        "and the report is the one with the check, less the line and the key",
    )

    _, cut, cut_report, _ = birdeye("window", "--window", "+0:")
    check(
        cut.get("window") and cut.get("check") == v and cut_report[2] == report[2],
        "a report cut to a window carries the check of the whole run, word for word",
    )

    ruppell("check", run, "--expect-ranks", "3")
    _, after, after_report, _ = birdeye("after")
    w = after.get("check") or {}
    check(
        w.get("from") == run_check.FROM_FILE
        and any(x["id"] == "workers" for x in w.get("failed", []))
        and w.get("inputs") == {"expect_ranks": 3, "given": []}
        and "from check.json of " in after_report[2],
        "after `ruppell check RUN --expect-ranks 3` it is that check's verdict, with what it was given",
    )

    trace = os.path.join(tmp, "k.json")
    with open(trace, "w") as f:
        json.dump(kineto_trace(), f)
    k_printed, k_meta, k_report, _ = birdeye("kineto", src=trace)
    check(
        k_meta.get("format") == "kineto"
        and "check" not in k_meta
        and "check" not in k_printed
        and not any(x.startswith(HEAD) for x in k_report),
        "a PyTorch profiler trace has no check: no key, no line",
    )

    # ruppell rules
    p = ruppell("rules", run, "--out-format", "json")
    res = json.loads(p.stdout) if p.returncode == 0 else {}
    q = ruppell("rules", run)
    check(
        res.get("check") == w
        and q.stdout.split("\n")[0] == run_check.carried_line(w)
        and q.stdout.split("\n")[1] == "",
        "`ruppell rules` carries it in its JSON and as the first line of its text",
    )
    p = ruppell("rules", run, "--out-format", "json", "--no-check")
    res_no = json.loads(p.stdout) if p.returncode == 0 else {"check": 1}
    q_no = ruppell("rules", run, "--no-check")
    check(
        "check" not in res_no
        and q_no.stdout == q.stdout.split("\n", 2)[2]
        and [r["id"] for r in res_no.get("rules", [])] == [r["id"] for r in res.get("rules", [])],
        "--no-check: no key, and its text is the one with the check, less the line",
    )

    # ruppell sql: the result as it was, and one line on stderr
    query = ("sql", run, "-e", "SELECT count(*) AS n FROM steps", "--out-format", "csv")
    p, p_no = ruppell(*query), ruppell(*query, "--no-check")
    lines = [x for x in p.stderr.split("\n") if x.startswith("ruppell sql: [WARNING] ")]
    check(
        p.returncode == 0
        and p.stdout == p_no.stdout
        and p.stdout.startswith("n\n")
        and len(lines) == 1
        and f"{run}: {HEAD}FAILED (" in lines[0]
        and f"`ruppell check {run}`" in lines[0],
        f"`ruppell sql` on a run whose check failed: the same result, and one line on stderr ({lines[0][:70] if lines else p.stderr[-120:]}...)",
    )
    # (the check's own line is looked for, by its start: another warning may stand on stderr, as the one for a
    # DuckDB older than 2.0, which is what Python 3.10 gets)
    check(
        p_no.returncode == 0 and "ruppell sql: [WARNING] " not in p_no.stderr and HEAD not in p_no.stderr,
        "--no-check: no line",
    )
    p = ruppell("sql", trace, "-e", "SELECT count(*) AS n FROM kernels", "--out-format", "csv")
    check(p.returncode == 0 and HEAD not in p.stderr, "and none for a trace of another profiler")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_light(tmp)
        test_carrying(tmp)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
