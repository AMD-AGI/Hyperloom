---
name: profiler
description: Profile a GPU workload on ROCm (LLM serving on vLLM or SGLang, or training) to find where GPU time goes. Trace it with ruppell, the host's copy, which attributes every kernel (graph replays included) to its module, op and step, instead of the PyTorch profiler; collect hardware counters with rocprofv3; read windows with TraceLens. Use when asked to profile, trace, collect counters, find bottlenecks or rank optimization sites; when a dossier needs its profile or kernel census; or when a framework or workload has no ruppell adapter yet.
metadata:
  arbor:
    modes: [use]
    chapters: [map.measure, iterate]
---

# Profiling on ROCm: ruppell traces, rocprofv3 counters, TraceLens reports

Audience: an agent (or a person) asked where a workload's GPU time goes and
what to optimize. Read this file, then ruppell's own skill for your target
(below). Counters are in [counters.md](counters.md); the host's record of its copies is
`hyperloom/VENDOR.md`.

**In this tree ruppell is not below this skill.** The host carries its own copy of ruppell (in Hyperloom's
tree: `hyperloom/tools/ruppell`, at the commit `hyperloom/VENDOR.md` names), and every path on this page
that begins `ruppell/` is a path of that copy. It is in a checkout of the host's tree; an install from the
host's wheel does not carry it.

In an Arbor campaign, a pack loads this skill by naming it in `lifecycle.load`
in its `pack.yaml` (`docs/skills.md`). Arbor then gives it to the agent in the
measure chapter and in the iterations. Every profile the campaign takes then
follows this skill, ahead of any profiling procedure in the pack's knowledge.
A pack without it keeps its own way of profiling.

## Why ruppell, not the PyTorch profiler

On graph-replayed workloads the PyTorch profiler (Kineto) misleads. Seen on
a graph-replayed MoE serving workload (`ruppell/docs/background.md`):

- every kernel of a graph replay shares the replay's one `hipGraphLaunch`
  correlation id, so call sites and shapes are gone;
- steps are CPU ranges the GPU work outlives: kernels of a whole op family
  can fall outside every GPU `ProfilerStep#` span;
- the trace export runs inside the server, and can block it for seconds.

Serving with `--enforce-eager` avoids the first, but profiles a program
production does not run (no graphs, other launches).
ruppell traces the served program with graphs on, attributes every replayed
kernel to the scope that captured it, defines steps on the GPU timeline, and
checks its records against `rocprofv3` dispatch by dispatch.

> **ROCm 7 now; revisit at ROCm 10.** On ROCm 7 the profiler SDK tags a
> replay's dispatches with the launch's correlation id but not with their
> graph node, so ruppell joins each replay to its capture by position and
> refuses a replay that does not match. ROCm 10's rocprofiler-sdk puts
> `graph_exec_id` and `graph_node_id` on every dispatch from a graph launch,
> and the PyTorch trace will probably improve on top of it ([Kineto PR 1567](https://github.com/pytorch/kineto/pull/1567);
> PyTorch 2.15's capture-time annotations, not on ROCm so far). Our images
> are ROCm 7, so we stay with ruppell. When an image with the ROCm 10 SDK
> becomes the baseline, re-evaluate: `ruppell/docs/upstream.md`
> says what could then shrink (ruppell's runtime layer) and what stays (the
> adapters, schemas, census and checks).

## Which tool answers what

| Question | Tool | Never from |
| --- | --- | --- |
| Whether the trace can be trusted | `ruppell check` | a report read before its checks |
| Where GPU time goes per step, by module, op, kernel and step kind, graph replays included | `ruppell birdeye` on the run database, cut to the measured window (`--window`); on a sampled run, its tables by step kind (Workflow, step 5) | the PyTorch profiler; an eager-mode run; a report over the whole capture, ramp included |
| Which kernels run, how often, at which shapes | birdeye's `kernel_summary` and `ops_summary`; its `GEMM` table and aten ops with the CPU op tree; `ruppell sql` for any other grouping | kernel names alone: many call sites share one symbol |
| Why a kernel is slow: bytes moved, cache, occupancy | `rocprofv3` counters at the shapes the census found ([counters.md](counters.md)) | a ruppell trace: its counter module, gray-parrot, is off by default and not part of this skill's procedure yet |
| A window read in detail: kernel summary, ops by shape, performance models, collectives across ranks | TraceLens, the analysis ruppell recommends in production, on ruppell's TraceLens export | a PyTorch trace of a graph-replayed server: a replayed kernel carries no op there |
| Latency, throughput, host-side gaps | untraced runs (the benchmark) | any traced run: tracing slows the host |

## Get ruppell where the workload runs

`ruppell/` is the host's copy of ruppell, at the commit the host's record of its copies names
(`hyperloom/VENDOR.md`). Never edit it.
Build it on the machine, or in the container, that runs the workload:

```bash
docker cp <the host's copy of ruppell> <container>:/ruppell   # for a containerized server
bash /ruppell/runtime/build.sh           # ROCm with the profiler SDK: libruppell_tool.so, libruppell_marker.so, and
                                         #   libruppell_cpu_ops.so (the CPU op tree, on by default) when python3 has torch
pip install -e '/ruppell[analysis]'      # the vLLM and SGLang plugins, and duckdb and pyarrow (birdeye, sql, the viewer)
```

- **Build with the workload's Python** (`PYTHON=...`): the CPU op tree is built against its torch,
  and ruppell refuses to load it into another. `runtime/build_cpu_ops.sh` rebuilds only that
  library.
- **The framework finds ruppell's plugin only through its entry point.** An install declares it.
  - **Without an install, under `ruppell run`:** `PYTHONPATH=/ruppell/python` is enough when the adapter's
    switch (`RUPPELL_VLLM=1`, `RUPPELL_SGLANG=1`) is in `ruppell run`'s own environment: `run` then declares
    the plugin for the server (`RUN/site`). Set after `--`, or inside a wrapper script, the switch reaches the
    server but no plugin is declared. The server then runs untraced, and `ruppell check` fails
    `worker_processes_with_engine_steps`.
  - **A launch that is not `ruppell run`'s:** `ruppell env --plugins`
    (`ruppell/docs/hosts.md`).
  - **The analysis extras without an install:** `pip install --target "${XDG_CACHE_HOME:-$HOME/.cache}/ruppell-deps"
    'duckdb>=2.0' pyarrow`, then that directory on `PYTHONPATH`. Every command that reads a run needs them,
    `ruppell check` and the census included since ruppell 0.20.0: without them a command refuses in one line that
    names the install.
- **Use DuckDB 2.0 or later.** birdeye's tables for an 8-rank capture took 26 s on DuckDB 2.0 and 12 min on
  1.4 (On a cluster, below).
  - **It needs Python 3.11 or later.** On Python 3.9 or 3.10, pip installs DuckDB 1.4, and every database
    command prints a red `[WARNING]` once.
  - **Where the server's Python is older,** read the run with a newer Python on the same node: the database
    commands need numpy, duckdb and pyarrow with `/ruppell/python` on `PYTHONPATH`, and neither the GPU nor the
    framework.
- **Platforms ruppell has run on:** ROCm 7.0.2 to 7.2.4 and ROCm 10.0.0, on MI350X and MI355X
  (`RUN_ON` in `ruppell/python/ruppell/versions.py`, which lists every one).
  - **On another ROCm the launch asks before it traces,** and where there is no terminal (a job, an agent's
    shell) it refuses in one line. Pass `--allow-untested` to `ruppell run` or `ruppell env`, or set
    `RUPPELL_ALLOW_UNTESTED=1`, and say beside every number that the platform is untested.
- **On ROCm 7.2.x a traced tensor-parallel server can hang at start-up,** logging `Async signal handler still
  waiting on signal` without end. It is reported in the profiler SDK's queue interposition (ruppell has not
  reproduced it), with two settings to try: ruppell's
  `docs/limitations.md`, "On ROCm 7.2.x, tracing can hang".

**The launch checks that the build is of this copy** (since ruppell 0.20.0). `ruppell run` and
`ruppell env` refuse, in one line with exit status 2, a tool library built from another commit than the
copy's Python side, and any library built by 0.15.0 or earlier.

- **Why it happens:** when the host takes a new commit into its copy, a build already in a running container is older
  than its Python side. Before 0.20.0 the Python side then traced without saying so, skipping what the
  old tool lacked.
- **What to do:** rerun `build.sh` (and `build_cpu_ops.sh`) from this copy with the same `RUPPELL_BUILD`.
- **`python -m ruppell build`** (since ruppell 0.21.0) calls that script after it has found the toolchain:
  a missing piece (the HIP compiler, the profiler SDK's headers) is refused in one line that names it,
  before anything is compiled. It writes `build.json` beside the libraries, and the launch then also
  refuses a build directory whose libraries changed since. A directory built by `build.sh` alone has no
  manifest and is not held to one.
- **`python -m ruppell doctor --build DIR --json`** is a preflight, a few seconds on one GPU, in the image
  the server will run in: the launch's own checks, what the framework and the analysis have, and a short
  traced program with a graph replay (build with the probes for it). Exit status 1 when a check failed;
  each check has `id`, `result`, `found` and `action`
  (`ruppell/docs/hosts.md`).
- **`RUPPELL_FAIL_OPEN=1`** starts the command untraced in place of the refusal. Such a run has no
  records, and every command that reads it says it "was not traced": never take it for a profile.

## Route by target

Follow ruppell's skill, in the host's copy:
`ruppell/.claude/skills/ruppell-profile/SKILL.md`.
It has the routing table, ten recommendations that hold for any target, and
the workflow; `reference.md`
has the commands, checks, outputs, limitations, TraceLens use and the report
template. Where things stand at the copy's commit:

| Target | State | Do |
| --- | --- | --- |
| vLLM's v2 model runner, the MoE model ruppell's skill names in its first route row, TP4, an agentic replay at C8 and C32, MI350X | a profiling mode that passed its gates (`RUPPELL_DETAIL=5/1000` with `RUPPELL_DETAIL_KINDS=mixed,prefill`) | ruppell's skill, "Route by target", its first row; then its reference.md |
| the same stack on MI355X | traced there: C8 and C32, every mixed step traced, decode at 5/1000; the operating-point gate has not run on MI355X | `new-target.md`, "Same stack, different load"; say beside each number that the gate has not run there |
| the same stack, another load | the adapter works; gates not run for that load | new-target.md, "Same stack, different load"; label every number unvalidated until they have run |
| several axes at once: another model, framework build, load or parallelism (for example another model on MI350X at TP8) | nothing validated carries over: a check that passed on a target differing in any one axis says nothing here | every section of new-target.md that one of the axes calls for, all run on this target, starting with "Another model"'s facts job; label every number unvalidated until they have run |
| DLRMv4 training (TorchRec, 8 ranks, MI350X) | traced; attribution, witness and overhead checked | `ruppell/python/ruppell/adapters/dlrm/`; `ruppell/docs/adapting-frameworks.md`, "A training loop: the DLRMv4 adapter" |
| a plain PyTorch program | the script calls `instrument`, `scope`, `capture`, `step_begin`/`step_end` | `ruppell/QUICKSTART.md`, "4. Instrument a PyTorch program" |
| SGLang v0.5.22 (`RUPPELL_SGLANG=1`) on ROCm 7.2.4 (MI350X) | the adapter passes `ruppell check` on Qwen3-0.6B and Qwen3-8B at TP1 and TP2; no operating-point gate; no production model or workload; not run on MI355X | `targets/sglang.md`, then new-target.md, "Same stack, different load"; label every number unvalidated until that load's gates have run |
| another SGLang version | the adapter checks the signatures it wraps, logs `sglang adapter NOT active` and leaves the server untraced when one moved | ruppell's `follow-frameworks` skill, in a ruppell checkout (the next section's steps 2 and 3) |
| ATOM, other serving engines, another training stack | no adapter | the next section |

## A framework or workload without an adapter

ruppell's runtime knows nothing of frameworks. An adapter tells it each
kernel's scope, each capture's graph key and each step's fields; a new kind
of workload may also need a schema (`ruppell/python/ruppell/schemas/serving.json`,
`training.json`).

1. Read `ruppell/docs/adapting-frameworks.md`
   (the process, what an adapter provides, what bit us in vLLM) and
   new-target.md, "Another framework". The SGLang adapter
   (`ruppell/python/ruppell/adapters/sglang/`) is a worked second example.
2. Write the adapter in a ruppell checkout, on a branch from `main`, never in
   the host's copy. It needs offline tests, and a GPU validation run as a
   job that exits when done, recorded with ruppell's validation runs.
3. Upstream it: a pull request to ruppell, following its contribution rules.
   Once merged, the host takes the new commit into its copy (`hyperloom/VENDOR.md` says how).
4. Until then, `rocprofv3 --kernel-trace` gives a kernel census (names,
   counts, GPU time) without scopes or steps. Say so beside every number, and
   do not rank sites by module from it.

## Workflow

1. **Know the workload first**: what the client sends, what each
   concurrency puts in flight, the regimes, the step kinds (the dossier's
   workload part; ruppell's recommendation 8).
2. **Route and choose the mode** from the route file: detail sampling, the
   step kinds to trace in full, the CPU op tree. Pin run-time tuning
   (`RUPPELL_TUNING`) on every server you will compare.
3. **Run**: `python -m ruppell run --out RUN -- <command>`, with the
   adapter's switch in `ruppell run`'s own environment: `RUPPELL_VLLM=1`
   for vLLM, `RUPPELL_SGLANG=1` for SGLang (`run` reads it to declare the
   plugin for the server, and to choose SGLang's launch workarounds). Stop an SGLang server with SIGTERM, never
   SIGINT, or its schedulers' records read incomplete. Exact settings:
   reference.md, "Running by hand"; for SGLang, targets/sglang.md, "Run".
   A host that launches the server itself uses `ruppell env --plugins`
   (`ruppell/docs/hosts.md`). `ruppell run` checks
   its switches before anything starts: a value it cannot read is refused
   (exit 2), and a `RUPPELL_` name it does not read gets one line on stderr.
   A launcher's own variables of that prefix get that line too, and nothing
   else happens to them.
4. **Check before reading**: `python -m ruppell check RUN --expect-ranks N
   --aiperf phases.json` (reference.md, "Checks"), then the phase coverage
   and the sampled load against the whole run's. A failed or unrun check
   travels with every number it touches.
   - **`check` reads the run database** (since ruppell 0.20.0) and builds it
     when it is not there: it needs the analysis extras, takes `--jobs N` as
     `ruppell db` does, and leaves `ruppell.duckdb` beside the run. It
     refuses a database built in slices.
   - **`adapters attached`** fails when a framework's adapter could not
     attach: that process then recorded no kernels, and the criterion names
     it and what differed (usually a framework version the adapter does not
     know).
   - **A failed criterion says why and what to do.** The summary prints
     `why:` under it, where the check knows the reason, and `do:`;
     `check.json` holds them as the criterion's `status` and `action`. Do
     that before reading on.
   - **A criterion can warn:** the summary prints `warning:` with `why:` and
     `do:`, `check.json` has `warning: true`, and the run still passes. One
     criterion warns: a step kind that takes 5% or more of the engine's time
     with fewer than three steps with kernels (step 5, a sampled run).
   - **The token cadence can fail a run** (since ruppell 0.21.0; id
     `token_cadence`): the time from a decoding step's begin to the next
     engine step's begin, against the client's median inter-token latency,
     outside 10%. It runs only when the client file has `itl_median_ms`,
     which `tests/sgl/bench_phases.py` writes. In 0.20.0 it warned.
   - **Granularity** is one of the checks: a `torch.compile` region the
     adapter does not scope passes coverage with its time on one scope and
     fails it. Rank such a run by aten op and by kernel, never by module.
     vLLM's compiled path (`-O2`) is scoped since ruppell 0.9.0.
   - **The load check** compares the client's in-flight count with the
     census's over the measured window. Give `ruppell check` the client's
     file with `--aiperf`: `{"phases": {"aiperf_profiling": [START, END]},
     "in_flight_time_weighted": {"aiperf_profiling": X}}` in realtime
     seconds, written from the client's own results (reference.md, "Running
     by hand"; `tests/sgl/bench_phases.py` writes it from SGLang's client).
     The measured phase must be named `aiperf_profiling`, whatever the
     client: under another name the criterion fails for want of a phase
     (`why: no aiperf_profiling phase in the client file`). For vLLM, `X` is
     the requests the server runs, not those it holds waiting. For SGLang
     the check compares it with the requests each scheduler holds: the
     step's own, those in its running batch that the step does not run, and
     those in its queue. Under DP attention the ranks are compared together.
   - **Several replays** go in as one phase of several intervals, never one
     window over all of them: the idle time between them would count as load.
   - **On a capture of tens of GB,** `check` first needs the database
     build's memory (`--jobs N` workers at once, `--jobs 1` for the least),
     then some of its own (On a cluster, below). With the database built, a
     second `check` takes seconds.
5. **Read** the run from its database, cut to the measured window:

   ```bash
   python -m ruppell db RUN                              # the run database, built once: one worker per rank
   python -m ruppell birdeye RUN --window +600: --out <session>/profiles/<name>/birdeye
   ```

   - **One call covers every rank.** The timeline, the steps and the
     collectives are across ranks in every call, and `category_by_rank` and
     `kernel_by_rank` put the ranks' time side by side: read those to see
     whether a rank differs. `--rank N` only picks whose own tables
     (`kernel_summary`, `ops_summary`) the call shows; `--rank all` (or
     `0,1`, `0-4`) writes each rank's to `OUT/rank_N/` in the same call.
     Never start one call per rank at once, and never merge per-rank
     reports by hand.
   - **`--window START:END`** cuts every table, and the rules, to the steps
     that start in the window. `+N` counts seconds from the first engine
     step, which is when the load begins, so `--window +600:` leaves a 600 s
     ramp out. Use one window per regime, never one over a ramp and a steady
     state together.
   - **`--phase` cuts nothing:** it only names rows of the step tables. Never
     edit the client's `phases.json` to move a window either: `check` reads
     it.
   - **What the window resolved to** is `window` in `birdeye.json` and in
     the JSON the command prints (the step ids, how many steps, their offsets
     from the first engine step), and in `REPORT.md`'s header. Cite it in the
     report. The capture record takes it from there (Where the report goes,
     below).
   - **Give each window its own `--out`.** Without it the report goes to
     `RUN/birdeye/`, over another window's.
   - **The report carries the run's check** (since ruppell 0.21.0): one line
     under `REPORT.md`'s title, "Check of the whole run:", and `check` in
     `birdeye.json`. It is from `check.json` when `ruppell check` wrote one,
     else a light check from the run database, which runs no criterion that
     needs an input (the client's file, the expected ranks). It is the whole
     run's verdict, whatever the window. A report that says the check failed
     is read with that failure, as step 4 says; `ruppell rules` and
     `ruppell sql` say it too. Step 4's `check` is still the one to run.
   - **`profile.json`** (since ruppell 0.21.0), beside `REPORT.md`, holds the
     report's facts in one file: the window, the steps by kind, the load, the
     shares by step kind, category, op and module, the largest kernels with
     the op each runs under, and the check. Take numbers from it, or from the
     CSVs it names, in place of copying them from the report's prose
     (`ruppell/docs/hosts.md`, "One file of facts").
   - **A sampled run** (`RUPPELL_DETAIL=K/N`) holds kernels for its sampled
     steps only, so birdeye's totals are sums over the sample. Rank from
     `category_by_step_kind.csv` and `kernel_by_step_kind.csv`, which weigh
     each step kind's traced time to every step the run recorded of that
     kind (`steps`, beside `steps traced`), for the chosen rank inside the
     window. A kind with few traced steps rests on those few: compare the
     two counts before trusting its row. By module and by op, the same
     weighting is in `module_by_step_kind.csv` and `op_by_step_kind.csv`.
     `kernel_by_step_kind.csv` names, in its last column `op`, the op most
     of a kernel's time in the step kind runs under (since ruppell 0.21.0).
     For any other grouping, use the query under "Kernel time by step kind,
     weighted" in
     `ruppell/docs/analysing-a-run.md`, with
     `--steps A:B` set to the window's step ids.
   - **On a sampled run, read `step_coverage.csv` first.** It gives each step
     kind's share of the host's time in engine steps beside its traced
     steps. `RUPPELL_DETAIL=K/N` alone traces no prefill or mixed step, on
     purpose: tracing a step that carries first tokens delays the requests
     behind it. A kind with a large share and no traced step is ranked by no
     table. Either trace it (`RUPPELL_DETAIL_KINDS=mixed,prefill`, as the
     route above does; it moves first-token latency, so the operating point
     needs its check), or say that the profile covers decode only.
   - **What tracing cost this run** is `traced_step_cost` in `birdeye.json`:
     a traced step against an untraced one of the same batch, per step and
     per kernel. `step_periods.csv` has every recorded step. Quote the run's
     own figure, never a constant.
   - **One module's report:** `--scope PATTERN` cuts every table to the
     kernels under the scopes a glob names (`'model.layers.*.mlp*'`, or
     `'!drafter*'` for everything but one).
   - **Kernel categories** come from the kernel's name and, where that says
     little, its op and module (since ruppell 0.20.0). Category shares from a
     report made with 0.15.0 or earlier are not comparable with one made
     now: read both runs with the same ruppell. A pack can give its own
     rules (`--classes FILE` or `RUPPELL_CLASSES`): set them for the whole
     analysis, since the database is built under them.
   - **A startup step's kind is its phase** (`warmup`, `server_warmup`),
     whatever it ran: a `decode` row holds the engine's decode steps only.
   - **A command that refuses** prints one line, `ruppell <command>:
     <message>`, and exits 2.
     `ruppell/docs/refusals.md` lists every
     message, what it means and what to do. A crash is not a refusal: it
     exits 70, with a line that says so. Report it.
   - **Collectives** by transfer, never by wait.
6. **TraceLens** on a window of steps inside the birdeye window (below).
7. **Counters** for the kernels that matter ([counters.md](counters.md)).
8. **Report** with reference.md's template, plus a counters section. Give
   each site its Amdahl ceiling; say which numbers are measured and which
   inferred; an A/B decides, not a profile. Where it goes: below.

## A kernel inside the workload

A kernel bench runs a kernel hot and alone. The server calls it between other kernels, with the
caches, the clocks and the memory as those left them, and a kernel that wins alone can tie where
it runs: a faster median with a heavier tail gives the same mean. **Before an A/B on a kernel
change** (a kernel plan's S4 on its way to S5, or any kernel swapped for another), time it in a
trace of the workload. It costs minutes; the A/B it can spare costs hours.

1. **Trace both at the same operating point:** the server with the incumbent, and the server with
   the candidate (its switch on), by the Workflow above: the same route, the same
   `RUPPELL_TUNING`, the same load, each checked. One run is enough when it serves both (a switch
   that only some steps take).
2. **Take each run's window** from its own `birdeye --window`: the step ids it printed. The two
   runs number their steps apart, so each gets its own range below. Do not take a run's smallest
   and largest step for it: a kernel outside any step has step -1, and startup steps have ids of
   their own, far from the engine's.
3. **Per call,** the two kernels side by side (the names as `kernel_summary` prints them; `%` is
   the wildcard). `BASE` and `CAND` are the two run folders, each with its records and its
   database, and writable: the command opens a run, not a database file.

   ```bash
   python -m ruppell sql BASE CAND --names base,cand -e "
   WITH k AS (
     SELECT 'base' AS run, rank, step, dur_ns FROM base.kernels
      WHERE name LIKE '%<the incumbent kernel>%' AND step BETWEEN <A> AND <B>
     UNION ALL
     SELECT 'cand' AS run, rank, step, dur_ns FROM cand.kernels
      WHERE name LIKE '%<the candidate kernel>%' AND step BETWEEN <C> AND <D>),
   med AS (SELECT run, median(dur_ns) AS m FROM k WHERE rank = 0 GROUP BY run)
   SELECT k.run, count(*) AS calls,
          round(avg(k.dur_ns) / 1e3, 2) AS mean_us, round(median(k.dur_ns) / 1e3, 2) AS median_us,
          round(quantile_cont(k.dur_ns, 0.9) / 1e3, 2) AS p90_us, round(max(k.dur_ns) / 1e3, 2) AS worst_us,
          round(100.0 * count(*) FILTER (WHERE k.dur_ns > 1.5 * med.m) / count(*), 1) AS slow_calls_pct
   FROM k JOIN med USING (run) WHERE k.rank = 0 GROUP BY k.run ORDER BY k.run"
   ```

4. **Per step,** what the workload pays: the calls a step makes and their summed time. Replace the
   last `SELECT` with:

   ```sql
   , per AS (SELECT run, rank, step, count(*) AS calls, sum(dur_ns) AS ns FROM k GROUP BY ALL)
   SELECT run, count(*) AS steps, round(avg(calls), 1) AS calls_per_step,
          round(avg(ns) / 1e3, 1) AS us_per_step, round(max(ns) / 1e3, 1) AS worst_step_us
   FROM per WHERE rank = 0 GROUP BY run ORDER BY run
   ```

5. **Read it by the mean and the tail, never by the median alone:**
   - **The saving a step** is the incumbent's `us_per_step` less the candidate's. Its share of the
     step's period (`step_periods.csv`, or `steps.period_ns`) is the most an A/B of this change
     can show.
   - **Under the campaign's bar, or inside its noise band:** the A/B cannot show it. Do not run it.
     In a kernel plan, that is the stage's `stop`, with these numbers as its measured values.
   - **A faster median and an equal mean** is a heavier tail (`slow_calls_pct`, `p90_us`). The tail
     is the finding: what runs before the slow calls (the kernel before it in the step, a first
     call after an idle gap, another rank's collective) is the next thing to trace.
   - **Different calls a step** on the two sides means the two kernels do not serve the same
     sites: say which the candidate took over before comparing times.
6. **On a sampled run** (`RUPPELL_DETAIL=K/N`) both sides hold their sampled steps only. The
   per-call numbers stand; weigh the per-step ones by the step kind's count, as step 5 of the
   Workflow says.
7. **In the report:** both tables, the two runs' windows, the saving a step with its share of the
   period, and which of the readings above applies.

## Where the report goes

In an Arbor campaign, each profile gets its own directory,
`<session>/profiles/<name>/`, named for what it profiled (`c8-decode`,
`c32-regime2`):

- `PROFILE.md`: the report, from reference.md's template. Keep the
  template's `## Candidates` section: the knowledge collector's summary
  quotes it.
- Beside it, the small files a reader needs to check the report:
  birdeye's directory (`REPORT.md`, `birdeye.json`, its CSVs), `check.json`,
  `census_summary.json`, and the TraceLens CSVs with their `LIMITATIONS.md`.
- Never raw records, `census.jsonl` or traces: they stay node-local (below).
- **Record the capture**, once the capture is done and before the tree
  changes:

  ```bash
  python3 -m arbor.profile_gate record <name> --birdeye <session>/profiles/<name>/birdeye --running N --steady-running M
  ```

  - `--birdeye`: the directory of the birdeye report the profile was read
    with. The record takes the window that `birdeye --window` resolved, and
    its steps, so the record and the report describe the same steps. A report
    over the whole capture has no window and is refused. Without a birdeye
    report, give `--window START:END` instead, in seconds on the client's
    phase clock.
  - `--running`: the mean number of requests in flight inside the window.
  - `--steady-running`: the same in the measured phase of an untraced run.
    Where no such count can be had, give `--steady-reason` instead, saying
    why the window is steady.

  Arbor starts a direction map only from a profile of the served tree whose
  record passes: a window that held under 80 % of the steady count caught the
  ramp, and a capture on a tree with changes that are not kept is a
  candidate's. `python3 -m arbor.profile_gate show` says which of the
  session's profiles count now, and why the others do not.

  Run `record` right after the capture, where the campaign's container and
  workspace are reachable. A record that cannot read the container's image,
  or cannot tell whether the tree had changes that were not kept, does not
  count, and the profile is captured again. `--steady-running` is a count
  above 0.

The `knowledge-collector` skill shares every directory under
`<session>/profiles/` as it is. A profile kept elsewhere is passed to it with
`--profiles <dir>`, laid out the same way. Outside a campaign, keep the same
layout wherever the project keeps its profiles.

## TraceLens

TraceLens is the analysis recommended for reading a window in detail: its perf report, its
performance models and rooflines, and its multi-rank collective report. ruppell's own report,
birdeye, is the basic one this skill ranks from.

```bash
python -m ruppell tracelens RUN --steps A:B -o DIR      # A:B: step ids inside the window (`window.steps`, as birdeye printed it); one file per rank
TraceLens_generate_perf_report_pytorch --profile_json_path DIR/rank0.json --output_csvs_dir OUT \
    --include_unlinked_kernels --enable_kernel_summary --disable_coll_analysis --short_kernel_study
TraceLens_generate_multi_rank_collective_report_pytorch --trace_pattern "DIR/rank*.json" --world_size N --output_csvs_dir OUT_coll
```

- **Which reports hold** on these files, and which do not (the GPU timeline,
  category summaries when most time is `other`, roofline columns without an
  arch file, Excel output): reference.md, "TraceLens".
- **Two runs:** compare their CSVs. Ask for CSV output, as above: the Excel
  output is not used on these files.
- `LIMITATIONS.md`, written beside the TraceLens files, travels with any
  number taken from them.
- **Versions.** ruppell's TraceLens files were checked against TraceLens
  `e34b294`. Arbor installs no TraceLens: the container, or the host that
  runs Arbor, provides it. If a report disagrees with reference.md, check
  which version ran.
- `arbor/knowledge/tracelens-usage.md` captures with `vllm serve
  --profiler-config`, the PyTorch-profiler path, which this skill does not
  take on a graph-replayed server. TraceLens's roofline and WAIT/VMEM reading
  needs aten-keyed ops and an arch file for the GPU: turn the CPU op tree on,
  and where TraceLens bundles no arch file for the GPU, measure one
  (`python -m ruppell.arch_bench`).

## On a cluster

- **Analyse on the GPU node, never on a login node.** Memory follows one
  rank's records, and how many ranks a command holds at once. Measured on a
  synthetic 8-rank capture of the size a long serving run writes (55 GB of
  records, 419 M kernels;
  `ruppell/docs/analysing-a-run.md`, "A large
  capture"):

  | Command | Time | Peak memory |
  | --- | --- | --- |
  | `ruppell db RUN`, 8 workers at once | 2.3 to 3.3 min | 14.8 GB a worker since ruppell 0.14.3, measured on one rank (31 to 39 GB when the table was read) |
  | `ruppell birdeye RUN`, one call for every rank | 19 min with the counter sheets; the tables alone 26 s on DuckDB 2.0, 12 min on 1.4 (32 threads) | 58 GB |
  | eight `ruppell birdeye RUN --rank N` at once | 48 min | 434 GB in all |
  | `ruppell check`, with no database yet | 5.0 min | 36 GB in the largest process, 144 GB over 8 workers at once (`--jobs`) |
  | `ruppell check` again; `ruppell census` with the database built | 12 s; 2.6 min | 11 GB; 28 GB |

  - **A database worker** needs a little over twice its rank's records in
    memory. On a small node, `ruppell db RUN --jobs 1` takes one worker's
    memory, and `birdeye --window` costs what the window's steps cost.
  - **A rank whose worker does not fit:** `ruppell db RUN --jobs 1
    --slice-dispatches 4000000 --memory 4GB` analyses each rank in slices,
    and builds the same database. On a rank of 52 M dispatches the worker
    held 2.5 GB where it held 14.3 whole, and the build's own process
    4.7 GB. `ruppell check` and the census refuse a database built in
    slices (ruppell 0.20.0): such a rank has its tables and not its check.
  - **Cap DuckDB** on a node shared with a server, or in a container whose
    memory is less than the machine's: `--threads N` and `--memory 64GB` on
    `db`, `birdeye`, `sql` and `rules` (`RUPPELL_DB_THREADS`,
    `RUPPELL_DB_MEMORY`). Each command prints what it runs with, once.
    An analysis takes the memory it is allowed, so a peak measured with no
    limit says how much room there was: on that capture `birdeye` with its
    rules took 96 GB with no limit and 33 GB under `--memory 32GB`, in the
    same time, and stopped with DuckDB's out-of-memory error under `16GB`.
    The build's workers are bounded by `--jobs`, not by `--memory`.
  - **A window of steps is cheap to export** (since ruppell 0.21.0):
    `ruppell tracelens --steps A:B` and `ruppell export --steps A:B` analyse,
    for each rank, the slice of its records that holds the steps, not the
    whole rank. `export --steps` builds the run database first when it is
    not current.
  - **On disk,** a traced C8 run wrote 6.4 GB per rank per 18 minutes.
  - **Measure your own first:** `ruppell db RUN` prints the build's time and
    each worker's peak memory.
- **Raw records stay node-local.** Bring back birdeye's directory, the check
  and census summaries, the TraceLens CSVs with `LIMITATIONS.md`, and any
  window a conclusion cites (in a campaign, to `<session>/profiles/<name>/`).
  The run database is 6 to 17 % of the records, and can be copied out for
  `ruppell sql` elsewhere.
- **Nothing else runs on the node's GPUs** while a traced or counter run is
  measuring, including GPUs the workload does not use.
- **Record the platform**: GPU and arch, ROCm and profiler SDK versions,
  image digest, ruppell commit (`run.json` keeps library digests). ruppell's
  gates ran on MI350 (SDK 1.0.1 and 1.3.2). On MI355X its records agree
  with `rocprofv3`'s dispatch for dispatch on ROCm 7.2.4 and 10.0.0, and a
  served run on ROCm 10.0.0 passes `ruppell check`; the operating-point gate
  has not run there. Other ROCm versions are untested (`RUN_ON` in
  `ruppell/python/ruppell/versions.py` lists the ones run).
- **Stop every server you start.**
