# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`python -m ruppell ...`

  run     --out DIR [--build DIR] [--witness] [--allow-untested] -- COMMAND...
          Run COMMAND with the runtime loaded, writing records to DIR.
          --witness runs it without the runtime, in witness mode, for an
          independent collector wrapped around it (see `witness`).
          On a platform version ruppell has not been run on, it says so and
          asks before it traces; --allow-untested (or RUPPELL_ALLOW_UNTESTED=1)
          skips the question, and without a terminal to ask on it refuses
          unless one of the two is given.
  env     --out DIR [--build DIR] [--witness] [--allow-untested] [--plugins] [-- COMMAND...]
          What `run` would give COMMAND, for a host that launches the command
          itself (a serving harness that owns the server's command line):
          writes DIR/run.json, runs nothing, and prints JSON with every
          variable set or changed ("set") and removed ("unset"), and whether
          ruppell has been run on this platform ("supported"). Set the
          adapter's switch (RUPPELL_SGLANG=1, RUPPELL_VLLM=1) in its environment
          first: run's decisions read it. --plugins also declares ruppell's
          framework plugins (DIR/site, last on PYTHONPATH).
  check   RUN_DIR [--expect-ranks N] [--phase NAME=START:END ...] [--witness F]
          [--greedy-off F --greedy-on F] [--program F] [--aiperf F] [-o FILE]
          [--birdeye]
          A run's checks in one command: the validation report (report.json,
          without the Chrome trace), the census (census_summary.json, computed
          when missing, or over the phases given: --phase, and --aiperf F's
          own) and its criteria (joins, coverage, steps, schema, records,
          load), written to
          RUN/check.json with "ok"; prints a short summary. Exit 0 only when
          every evaluated criterion passes. F: {"phases": {NAME: [START, END]
          or [[START, END], ...]}, "in_flight_time_weighted": {NAME: X}}, from
          the load client (aiperf's export, or tests/sgl/bench_phases.py from
          SGLang's client); the load and coverage criteria read its
          aiperf_profiling phase.
  export  RUN_DIR [-o trace.json] [--no-flows] [--steps A:B]
          Write a Chrome trace (a window of steps, for serving-size runs) and
          print the validation block, per process, with the cross-rank merge
          and the schema check. --format torch [--process N]: one process in
          the PyTorch profiler's vocabulary, ruppell scopes as the ops that
          launched each kernel, for tools such as AMD TraceLens.
  census  RUN_DIR [--phase NAME=START:END ...]
          Per step and process: GPU time by op and scope, busy time, period,
          fields, client phase (census.jsonl, census_scopes.npz). A NAME given
          again adds an interval to that phase: replays measured one after
          another are one phase, without the idle time between them.
  witness RUN_DIR WITNESS_DIR [--tolerance 0.03]
          Compare RUN_DIR with rocprofv3's kernel trace in WITNESS_DIR (CSV, or
          its database, rocpd: <pid>_results.db).
          --counters [--also DIR ...] [--same-process]: hardware counters
          (gray-parrot) against rocprofv3 --pmc's counter_collection.csv, by
          step and position in separate runs, or by dispatch id in one process
          (ruppell/gray_parrot/witness.py).
  report counters RUN_DIR [--json FILE] [--top N] [--derived [--arch FILE]]
          Hardware counters (gray-parrot) per kernel name and grid: each
          counter's mean, minimum, maximum and number of samples. --derived:
          the counters table, per kernel, grid and aten op: derived metrics
          (FLOPs, bytes, hit rates), the GEMM model beside them, rates from
          timing steps, and with --arch percent of peak
          (ruppell/gray_parrot/table.py).
  counters list [--arch ARCH]
          The counter sets of an architecture (or every one): groups and the
          slots each takes per block.
  workarounds [--build DIR] [--json]
          The platform's versions as `run` finds them, and what it would
          decide for each workaround here (docs/workarounds.md).
  build   [--out DIR] [--platform rocm] [--arch ARCH] [--python PYTHON]
          [--no-probes] [--no-cpu-ops] [--strict] [--json]
          Find the platform's toolchain, build the runtime into DIR (default
          runtime/build) and write build.json: what was built, from which
          commit, each file with its SHA-256 (ruppell/build.py).
  doctor  [--build DIR] [--out DIR] [--no-smoke] [--allow-untested] [--json]
          The preflight, where the traced program will run: the build, the
          platform, the switches, the frameworks, and a short traced program
          with a graph replay. Exit 1 when a trace here would fail
          (ruppell/doctor.py).
  index   RUN_DIR [--no-stats]
          The viewer's bundle (RUN/view/): every kernel with its step, scope,
          op, graph, collective and range as columns, the step table across
          ranks, collective waits, findings, and birdeye's table for the Stats
          tab (--no-stats: without it).
  view    RUN_DIR [--port 9100] [--host 127.0.0.1] [--compare OTHER_RUN]
          [--agent] [--agent-model M]
          Serve the viewer for an indexed run; on a
          remote node, ssh -L 9100:localhost:9100 and open http://localhost:9100.
          --compare: a second indexed run for the Compare tab. --agent: an Ask
          panel, a Claude model on your own credentials answering from the
          viewer's data (the agent extra; what it reads leaves the machine).
  tracelens RUN_DIR [-o DIR] [--steps A:B] [--op-names path|op]
          Every rank in the PyTorch profiler's vocabulary, one file each
          (rank<N>.json), for TraceLens, the analysis recommended in production
          (see ruppell/export/torch_profiler.py).
          Ops are named by module path with layers folded (path, the default)
          or by the scope's op (op); aten names with the CPU op tree.
          --kind K [--max-steps N]: only N traced steps of kind K, evenly
          spaced (files TraceLens reads in minutes, not hours).
  birdeye SRC [--format auto|ruppell|rocprof|rocpd|kineto]
          [--steps A:B | --window START:END] [--phase NAME=START:END ...]
          [--rank N|all|0,1|0-4] [--out DIR] [--short-us 10] [--top 30]
          [--comm ruppell|tracelens] [--no-rules] [--no-check] [--threads N]
          [--memory 64GB]
          ruppell's basic report (REPORT.md and one CSV per table: GPU
          timeline, kernels, ops, categories, time by step kind weighted to
          every step, short kernels, collectives, steps, GEMM) from a ruppell run, its Chrome trace, a PyTorch
          profiler trace or a rocprofv3 kernel trace
          (docs/birdeye.md). OUT defaults to RUN/birdeye or FILE_birdeye.
          --steps and --window cut every table: --window +600: is the steady
          state 600 s after the load begins. --phase only names the step
          tables' rows. The tables come from the run database (see db), so a
          large capture costs a rank's memory, not the run's
          (docs/analysing-a-run.md). A ruppell run's report carries the
          run's check (birdeye.json's check, a line under REPORT.md's title),
          from RUN/check.json or from the database; so do rules, and sql says
          on stderr when it failed. --no-check leaves it out.
  birdeye-compare OUT_DIR SRC_OR_DIR... [--tags a,b,...]
          Several birdeye reports (or sources, reported first) side by side,
          the first as the baseline: compare_<table>.csv and COMPARE.md.
  db      SRC [--format F] [--jobs N] [--slice-dispatches N] [--force]
          [--db PATH] [--threads N] [--memory 64GB]
          Build SRC's database (RUN/ruppell.duckdb, FILE.duckdb), or check that
          it is current, and print its tables' sizes. birdeye, sql, rules and
          index build it on first use and rebuild it when the source or ruppell
          changes (ruppell/db/__init__.py says what it holds). A ruppell run is
          analysed by one worker per process, --jobs at once (default: as many
          as cores and free memory hold; --jobs 1 on a small machine).
          --slice-dispatches N analyses each process in slices of about N
          dispatches, for a process whose worker does not fit in memory: the
          same database. --threads and --memory cap DuckDB, here and on
          birdeye, sql and rules (docs/analysing-a-run.md). Needs duckdb,
          pyarrow.
  sql     SRC [SRC ...] (-e SQL | -f FILE) [--steps A:B] [--names a,b]
          [--out-format table|csv|json|md] [--max-rows 100] [--no-check]
          SQL over the sources' databases: views kernels, copies, activities,
          steps, names, ops, scopes, sigs, colls, ranks, meta (several
          sources: one schema each, s0, s1, ... or --names).
  rules   SRC [--steps A:B] [--rule NAME,...] [--set NAME=VALUE ...]
          [--json FILE] [--out-format md|json] [--no-check]
          What stands out in a run, each with what to do about it: steps
          and gaps where the GPU idles, API calls that synchronize or block
          the host, short kernels, exposed communication, collectives waiting
          on a late rank, GPU time with no op. From the database; birdeye's
          REPORT.md carries them too.
"""  # fmt: skip

from __future__ import annotations

import argparse
import os

#: Options that several commands take.
FLAG_OUT = "--out"
FLAG_BUILD = "--build"
FLAG_WITNESS = "--witness"
FLAG_ALLOW_UNTESTED = "--allow-untested"
FLAG_PHASE = "--phase"
FLAG_JOBS = "--jobs"
FLAG_DB = "--db"
FLAG_STEPS = "--steps"
FLAG_FORMAT = "--format"
FLAG_JSON = "--json"
FLAG_ARCH = "--arch"
#: The two positional arguments most commands begin with: a run's folder, or a source of any format.
RUN_DIR = "run_dir"
SRC = "src"
#: argparse's actions for a switch and for an option that may be given more than once.
STORE_TRUE = "store_true"
APPEND = "append"

#: The tree this package is in, as ruppell.cli has it: a build directory's default place is under it.
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
#: The formats a source may be in, the first the default (which finds out).
FORMATS = ("auto", "ruppell", "rocprof", "rocpd", "kineto")
#: Whose names classify a collective, the first the default.
CLASSIFIERS = ("ruppell", "tracelens")
#: What a witness comparison is computed with, the first the default (which decides by what is installed).
ENGINES = ("auto", "sql", "python")


def _default_build() -> str:
    """The build directory when none is named: RUPPELL_BUILD, else runtime/build under the tree."""
    return os.environ.get("RUPPELL_BUILD", os.path.join(REPO, "runtime", "build"))


def _launching(sub) -> None:
    """run and env: a command launched with the runtime, or the environment for a host that launches it."""
    r = sub.add_parser("run")
    r.add_argument(FLAG_OUT, required=True)
    r.add_argument(FLAG_BUILD, default=_default_build())
    r.add_argument(FLAG_WITNESS, action=STORE_TRUE)
    r.add_argument(
        FLAG_ALLOW_UNTESTED,
        action=STORE_TRUE,
        help="trace on a platform version ruppell has not been run on, without asking",
    )
    r.add_argument("command", nargs=argparse.REMAINDER)
    en = sub.add_parser("env", help="the environment `run` would give a command, for a host that launches it")
    en.add_argument(FLAG_OUT, required=True)
    en.add_argument(FLAG_BUILD, default=_default_build())
    en.add_argument(FLAG_WITNESS, action=STORE_TRUE)
    en.add_argument(
        FLAG_ALLOW_UNTESTED,
        action=STORE_TRUE,
        help="as run's: a host that launches from a job has no terminal to be asked on",
    )
    en.add_argument("--plugins", action=STORE_TRUE, help="declare ruppell's framework plugins (OUT/site)")
    en.add_argument("command", nargs=argparse.REMAINDER)


def _check(sub) -> None:
    """check: a run's checks in one command."""
    ck = sub.add_parser("check", help="a run's checks in one command: report, census, criteria (check.json)")
    ck.add_argument(RUN_DIR)
    ck.add_argument("--expect-ranks", type=int)
    ck.add_argument(FLAG_PHASE, action=APPEND, help="NAME=START:END for the census (computed again)")
    ck.add_argument(FLAG_WITNESS)
    ck.add_argument("--greedy-off")
    ck.add_argument("--greedy-on")
    ck.add_argument("--program")
    ck.add_argument("--aiperf")
    ck.add_argument("-o", help="where to write the result (default RUN/check.json)")
    ck.add_argument("--birdeye", action=STORE_TRUE, help="also birdeye's report (RUN/birdeye)")
    ck.add_argument(
        FLAG_JOBS, type=int, help="worker processes when the run's database is built (default: by cores and memory)"
    )
    ck.add_argument(FLAG_DB, help="the run's database (default RUN/ruppell.duckdb)")


def _exports(sub) -> None:
    """export, tracelens and census: a run's records in other forms."""
    e = sub.add_parser("export")
    e.add_argument(RUN_DIR)
    e.add_argument("-o")
    e.add_argument("--no-flows", action=STORE_TRUE)
    e.add_argument(FLAG_STEPS, help="export a window of steps A:B (engine steps when the run has them)")
    e.add_argument(
        FLAG_FORMAT,
        choices=("chrome", "torch"),
        default="chrome",
        help="torch: one process in the PyTorch profiler's vocabulary, scopes as ops (for TraceLens)",
    )
    e.add_argument("--process", type=int, default=0, help="--format torch: which process that ran kernels (index)")
    t = sub.add_parser("tracelens")
    t.add_argument(RUN_DIR)
    t.add_argument("-o")
    t.add_argument(FLAG_STEPS, help="a window of steps A:B (engine steps when the run has them)")
    t.add_argument("--op-names", choices=("path", "op"), default="path")
    t.add_argument("--kind", help="only traced engine steps of this kind (decode, prefill, mixed)")
    t.add_argument("--max-steps", type=int, default=0, help="with --kind: at most this many, evenly spaced")
    c = sub.add_parser("census")
    c.add_argument(RUN_DIR)
    c.add_argument(FLAG_PHASE, action=APPEND, help="NAME=START:END in realtime seconds (repeatable)")
    c.add_argument(
        FLAG_JOBS, type=int, help="worker processes when the run's database is built (default: by cores and memory)"
    )
    c.add_argument(FLAG_DB, help="the run's database (default RUN/ruppell.duckdb)")


def _witness(sub) -> None:
    """witness: a run against another tool's trace of the same program."""
    w = sub.add_parser("witness")
    w.add_argument(RUN_DIR)
    w.add_argument("witness_dir")
    w.add_argument("--tolerance", type=float, default=0.03)
    w.add_argument("--counters", action=STORE_TRUE, help="hardware counters against rocprofv3 --pmc (gray-parrot)")
    w.add_argument("--also", action=APPEND, help="with --counters: another rocprofv3 run, for the spread (repeatable)")
    w.add_argument("--same-process", action=STORE_TRUE, help="with --counters: rocprofv3 counted in ruppell's process")
    w.add_argument(
        "--include-markers",
        action=STORE_TRUE,
        help="with --counters: compare ruppell's own step-marker kernels too (left out by default)",
    )
    w.add_argument(
        "--engine",
        choices=ENGINES,
        default=ENGINES[0],
        help="sql: over the run's and the witness's databases (default with duckdb); python: the records",
    )


def _counters(sub) -> None:
    """report and counters: gray-parrot's hardware counters."""
    rp = sub.add_parser("report", help="reports on a run's records")
    rp.add_argument("what", choices=("counters",))
    rp.add_argument(RUN_DIR)
    rp.add_argument(FLAG_JSON, help="write the whole report as JSON here")
    rp.add_argument("--top", type=int, default=0, help="rows per process (0: all)")
    rp.add_argument(
        "--derived",
        action=STORE_TRUE,
        help="the counters table instead: per kernel, grid and op, derived metrics, the GEMM model and rates",
    )
    rp.add_argument(FLAG_ARCH, help="with --derived: an arch file (TraceLens's format, ruppell.arch_bench) for peaks")
    cl = sub.add_parser("counters", help="gray-parrot's counter sets")
    cl.add_argument("what", choices=("list",))
    cl.add_argument(FLAG_ARCH, help="one architecture (default: every one with a set file)")


def _birdeye(sub):
    """birdeye: the basic report. Returns its parser, for the options the database commands share."""
    be = sub.add_parser("birdeye", help="ruppell's basic report from a run or a trace")
    be.add_argument(SRC)
    be.add_argument(FLAG_FORMAT, choices=FORMATS, default=FORMATS[0])
    be.add_argument(FLAG_STEPS, help="cut every table to steps A:B (step ids)")
    be.add_argument(
        "--window",
        help="cut every table to the steps that start in START:END seconds; either end "
        "may be empty. +N: seconds after the first engine step (when the load begins), "
        "so --window +600: is the steady state after a 600 s ramp. A plain number is on "
        "--phase's clock",
    )
    be.add_argument(
        "--scope",
        help="cut every table to the activities under the scopes a glob names: a module's "
        "name as module_by_step_kind has it (model.layers.*.mlp; end it with * for what "
        "is under it too), '(no module)', or '!PATTERN' for everything else",
    )
    be.add_argument(
        FLAG_PHASE,
        action=APPEND,
        help="NAME=START:END: name the step tables' rows by phase; it cuts "
        "nothing (--window does). Realtime (Unix) s for ruppell runs, "
        "else s from the source's first activity (repeatable)",
    )
    be.add_argument(
        "--rank",
        help="the rank of the per-rank tables (default: the lowest). Several ranks (all, "
        "0,1, 0-4, 1-3,4-6) also write each one's own tables to OUT/rank_N/; the tables "
        "by rank (category_by_rank, kernel_by_rank) compare every rank in any case",
    )
    be.add_argument(FLAG_OUT, help="output directory (default RUN/birdeye, FILE_birdeye)")
    be.add_argument("--short-us", type=float, default=10.0, help="short-kernel threshold, µs")
    be.add_argument("--top", type=int, default=30, help="rows per table in REPORT.md")
    be.add_argument(
        "--comm",
        choices=CLASSIFIERS,
        default=CLASSIFIERS[0],
        help="collective classifier: ruppell's (limits.COLLECTIVE) or TraceLens's names",
    )
    be.add_argument("--no-rules", action=STORE_TRUE, help="leave out the rules (rules.json, REPORT.md's Rules)")
    be.add_argument(FLAG_ARCH, help="an arch file (TraceLens's format) for the counters sheet's peaks")
    return be


def _database(sub):
    """db, sql and rules: the run database. Returns the three parsers, for the options they share."""
    dbp = sub.add_parser("db", help="build (or check) a source's database")
    dbp.add_argument(SRC)
    dbp.add_argument(FLAG_FORMAT, choices=FORMATS, default=FORMATS[0])
    dbp.add_argument(FLAG_JOBS, type=int, help="worker processes for a ruppell run (default: by cores and memory)")
    dbp.add_argument("--force", action=STORE_TRUE, help="rebuild even when current")
    dbp.add_argument(
        "--slice-dispatches",
        type=int,
        metavar="N",
        help="analyse each process in slices of about N dispatches, for a process whose worker does not "
        "fit in memory (a worker needs about 300 bytes a dispatch whole). The database is the same; "
        "the build takes longer (RUPPELL_DB_SLICE_DISPATCHES)",
    )
    dbp.add_argument(FLAG_DB, help="the database's path (default RUN/ruppell.duckdb, FILE.duckdb)")
    sq = sub.add_parser("sql", help="SQL over one or more sources' databases")
    sq.add_argument(SRC, nargs="+")
    sq.add_argument("-e", "--execute", help="the query")
    sq.add_argument("-f", "--file", help="a file holding the query")
    sq.add_argument(FLAG_STEPS, help="only steps A:B (step ids), in every view")
    sq.add_argument(
        FLAG_FORMAT,
        choices=FORMATS,
        default=FORMATS[0],
        help="the sources' format",
    )
    sq.add_argument("--names", help="with several sources: their schema names, comma-separated (default s0,s1,...)")
    sq.add_argument("--out-format", choices=("table", "csv", "json", "md"), default="table")
    sq.add_argument("--max-rows", type=int, default=100, help="table and md: rows shown (0: all)")
    ru = sub.add_parser("rules", help="rules over a source's database")
    ru.add_argument(SRC)
    ru.add_argument(FLAG_FORMAT, choices=FORMATS, default=FORMATS[0])
    ru.add_argument(FLAG_STEPS, help="only steps A:B (step ids)")
    ru.add_argument("--rule", help="only these rules, comma-separated")
    ru.add_argument("--set", action=APPEND, help="a threshold, NAME=VALUE (ruppell/db/rules.py THRESHOLDS); repeatable")
    ru.add_argument("--out-format", choices=("md", "json"), default="md")
    ru.add_argument(FLAG_JSON, help="also write the result as JSON here")
    return dbp, sq, ru


def _viewing(sub) -> None:
    """birdeye-compare, index and view: reports side by side, and the viewer."""
    bc = sub.add_parser("birdeye-compare", help="several birdeye reports side by side")
    bc.add_argument("out_dir")
    bc.add_argument("inputs", nargs="+")
    bc.add_argument("--tags", help="comma-separated tags, one per input (default: their base names)")
    bc.add_argument("--comm", choices=CLASSIFIERS, default=CLASSIFIERS[0])
    bc.add_argument("--short-us", type=float, default=10.0)
    ix = sub.add_parser("index")
    ix.add_argument(RUN_DIR)
    ix.add_argument("--no-stats", action=STORE_TRUE, help="skip birdeye's table (the Stats tab)")
    ix.add_argument(
        "--reuse-stats", action=STORE_TRUE, help="keep birdeye's table from the last index of these records"
    )
    v = sub.add_parser("view")
    v.add_argument(RUN_DIR)
    v.add_argument("--port", type=int, default=9100)
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--compare", help="a second indexed run, for the Compare tab")
    v.add_argument(
        "--agent",
        action=STORE_TRUE,
        help="an agent that answers questions about the run, on your Anthropic key (the agent extra); "
        "what it reads from the run goes to Anthropic",
    )
    v.add_argument("--agent-model", help="the agent's model (default claude-opus-5-5)")


def _setup(sub) -> None:
    """workarounds, version, build and doctor: the platform, this ruppell and its runtime."""
    wa = sub.add_parser("workarounds", help="the platform's versions and each workaround's decision, here")
    wa.add_argument(FLAG_BUILD, default=_default_build())
    wa.add_argument(FLAG_JSON, action=STORE_TRUE)
    ve = sub.add_parser("version", help="this ruppell's version; with --json, what it writes (docs/hosts.md)")
    ve.add_argument(FLAG_JSON, action=STORE_TRUE)
    default_build = _default_build()
    bu = sub.add_parser("build", help="find the toolchain, build the runtime, write build.json")
    bu.add_argument(FLAG_OUT, default=default_build, help="the build directory (default runtime/build)")
    bu.add_argument("--platform", choices=("rocm",), help="rocm, the default")
    bu.add_argument("--arch", help="the GPU architecture (default: this node's first GPU)")
    bu.add_argument("--python", help="the traced program's Python, for the CPU op library (default python3)")
    bu.add_argument("--no-probes", action=STORE_TRUE, help="skip the test programs (doctor's smoke run needs them)")
    bu.add_argument("--no-cpu-ops", action=STORE_TRUE, help="skip the CPU op library")
    bu.add_argument("--strict", action=STORE_TRUE, help="more compiler warnings (-Wextra)")
    bu.add_argument(FLAG_JSON, action=STORE_TRUE, help="print build.json; the build's own lines go to stderr")
    do = sub.add_parser("doctor", help="the preflight: is this environment ready to be traced")
    do.add_argument(FLAG_BUILD, default=default_build)
    do.add_argument(FLAG_OUT, help="where a run's records would go: checked for room, and doctor.json written there")
    do.add_argument("--no-smoke", action=STORE_TRUE, help="skip the short traced programs (no GPU work)")
    do.add_argument(
        FLAG_ALLOW_UNTESTED,
        action=STORE_TRUE,
        help="run the smoke programs on a platform version ruppell has not been run on",
    )
    do.add_argument(FLAG_JSON, action=STORE_TRUE)


def _shared(be, dbp, sq, ru) -> None:
    """The options the database commands share (DuckDB's limits, the host's categories), and the run's check
    for the three that carry it."""
    for sp in (be, dbp, sq, ru):
        sp.add_argument("--threads", type=int, help="DuckDB's threads (default: every core; RUPPELL_DB_THREADS)")
        sp.add_argument(
            "--memory",
            help="DuckDB's memory limit, such as 64GB; beyond it the tables spill to disk "
            "(default: 80%% of the machine's memory; RUPPELL_DB_MEMORY)",
        )
        sp.add_argument(
            "--classes",
            metavar="FILE",
            help="a file of the host's own category rules, which come before ruppell's (docs/birdeye.md; "
            "RUPPELL_CLASSES). The database records them, and is rebuilt when they change",
        )
    for sp in (be, sq, ru):
        sp.add_argument(
            "--no-check",
            action=STORE_TRUE,
            help="leave the run's check out: on a ruppell run the command first gets the check's "
            "verdict (RUN/check.json, or the criteria the records decide, from the database) and "
            "carries it with its output",
        )


def parser() -> argparse.ArgumentParser:
    """The command line of `python -m ruppell`: this module's text as its description, and a parser a command,
    in the order the usage lists them in."""
    # (the command is named as the package)
    p = argparse.ArgumentParser(
        prog=__package__, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    _launching(sub)
    _check(sub)
    _exports(sub)
    _witness(sub)
    _counters(sub)
    be = _birdeye(sub)
    dbp, sq, ru = _database(sub)
    _shared(be, dbp, sq, ru)
    _viewing(sub)
    _setup(sub)
    return p
