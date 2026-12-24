# birdeye: ruppell's basic built-in report

`ruppell birdeye` is a basic report: the standard tables (GPU timeline, kernel
summary, ops, categories, short kernels, collectives, GEMM) and ruppell's own
step table, from a ruppell run or from another profiler's trace. It is there
so that `ruppell view` and a first look at a run have their tables with no
second tool to install and keep in step. The tables carry TraceLens's file and
column names where the meaning is the same, so the two can be read side by
side.

**For analysis in production, use TraceLens** ([tracelens.md](tracelens.md)):
`ruppell tracelens` writes the run in the format it reads. TraceLens has what
birdeye does not: performance models and a roofline per op, an inference
report, an analysis agent that ranks bottlenecks, and a projection of a model
from its config with no trace at all.

It reads every source through the source's database ([run-db.md](run-db.md)),
built on first use and reused while the source is unchanged, and computes
every table in SQL on it, so the rows of a whole run never enter Python. It
needs `duckdb` and `pyarrow` (`pip install duckdb pyarrow`) beside numpy.
A database file (`RUN/ruppell.duckdb`) is a source too, read as it is.

```bash
python -m ruppell birdeye RUN                       # a ruppell run: RUN/birdeye/
python -m ruppell birdeye RUN/trace.json --steps 6928:6948 --out OUT   # its Chrome trace, a window
python -m ruppell birdeye rank0.json.gz             # a PyTorch profiler (Kineto) trace
python -m ruppell birdeye W/                        # rocprofv3 --kernel-trace --output-format csv
python -m ruppell birdeye W/1234_results.db         # rocprofv3's database (rocpd, its default since ROCm 7.0)
python -m ruppell birdeye-compare CMP base_out cand_out --tags base,cand
```

Options:

| Option | What it does |
| --- | --- |
| `--format auto\|ruppell\|rocprof\|rocpd\|kineto` | the source's format (auto by default) |
| `--steps A:B` | cuts every table, and the rules, to steps A..B (step ids) |
| `--window START:END` | cuts every table, and the rules, to the steps that start in a time window, in seconds; either end may be empty. `+N` counts from the first engine step (when the load begins), so `--window +600:` is the steady state after a 600 s ramp. A plain number is on `--phase`'s clock. The report and the command's JSON say which steps the window was |
| `--scope PATTERN` | cuts every table to the activities under the scopes a glob names; see [A report of one module](#a-report-of-one-module) |
| `--phase NAME=START:END` | names the rows of the step tables (`steps`, `gpu_timeline_by_step_kind`) by phase. **It cuts nothing:** the kernel, op, category and collective tables stay the whole run's. Seconds are realtime (Unix time, as `date +%s` prints) for a ruppell run, through its clock pairs, and seconds from the first activity otherwise. Repeatable |
| `--rank N` | the rank of the per-rank tables (default the lowest). Several ranks, as `all`, `0,1`, `0-4` or `1-3,4-6`, also write each one's own tables to `OUT/rank_N/`; the first named is the report's rank |
| `--short-us 10`, `--top 30` | the short-kernel threshold; rows per table in REPORT.md |
| `--comm ruppell\|tracelens` | the collective classifier, below |
| `--no-rules` | leaves out the rules |

**Per rank, and across ranks.** One call covers a run:
- **Every recorded step, traced or not:** `step_periods`, `step_coverage`.
- **Tables of one rank** (`--rank`): `kernel_summary`, `ops_summary*`, `category_summary`, `short_kernel*`, `GEMM`,
  `category_by_step_kind`, `kernel_by_step_kind`, `module_by_step_kind`, `op_by_step_kind`.
- **Tables of every rank, in every call:** `gpu_timeline`, `gpu_timeline_by_step_kind`, `steps`, `coll_analysis`,
  `coll_by_op`, and the ranks side by side: `category_by_rank`, `kernel_by_rank`.
- **Do the ranks differ?** Read `category_by_rank` and `kernel_by_rank` ([below](#category_by_rank-kernel_by_rank-birdeyes-own)):
  one row per category or kernel, with each rank's time and how far apart the ranks are. No per-rank run is needed
  for that.
- **Every rank's own tables:** `--rank all` (or `0,1`, `0-4`, `1-3,4-6`) writes each named rank's tables to
  `OUT/rank_N/` in the same call. The tables across ranks, the rules and the counter sheets are computed once.

A window, a large capture and which command to use for what: [analysing-a-run.md](analysing-a-run.md).

Outputs, in `OUT` (default `RUN/birdeye/` or `FILE_birdeye/`):

- `<sheet>.csv` per table, with TraceLens's file and column names where the
  meaning is the same;
- on a ruppell run, the run's check: `birdeye.json`'s `check` (the whole run's
  verdict, where it is from, and each criterion that failed or warns by its
  id) and one line under `REPORT.md`'s title that begins
  `Check of the whole run:`. The command prints the same object.
  `--no-check` leaves both out
  ([analysing-a-run.md](analysing-a-run.md#which-command));
- `profile.json`: the report's facts as keys, for a reader that is a program:
  the check, the window, the steps by kind, the requests in flight over the
  report's steps, the shares by step kind, category, op and module, the
  largest kernels, the collectives, the findings
  ([hosts.md](hosts.md#one-file-of-facts-profilejson) has every part and
  where it comes from);
- `birdeye.json`: provenance (the recording build, the file digest, the
  analysing commit), coverage, the tables not written and why, the
  limitations. With `--window`, `window` is the window as resolved: the
  first and last step (`steps`), how many start in it (`steps_in_window`),
  and its times after the first engine step (`from_first_step_s`). The
  command prints the same object, and `options.window` is the option as
  given. `duckdb` is the DuckDB that computed the tables, and `warnings`
  holds the warning for one older than 2.0, which `REPORT.md`'s first table
  also shows: a script that redirects stderr hides the command's own;
- `REPORT.md`: provenance, coverage, a mechanical "what stands out" list,
  the rules that fired, then the tables;
- `rules.json`: every rule's result (`--no-rules` leaves the rules out).

## Rules

birdeye runs `ruppell rules` on the same database: each
rule is SQL with a threshold, and when it fires it names where, how much, and
what to look at next ([run-db.md](run-db.md#rules) lists them).

## Sources

Every source becomes one normalized kernel table
(`python/ruppell/birdeye/readers.py`): one row per GPU activity with its rank,
device, stream, name, GPU interval, kind (kernel, memcpy, memset), step, scope,
op, op signature (input dims and types), op invocation, launch kind (eager or
graph) and whether its launching call is in the source.

| source | reader | ops | steps | launches | copies |
| --- | --- | --- | --- | --- | --- |
| ruppell run directory | `engine.analyze_run` (graph join, steps, scopes, CPU op tree, backward attribution) | scope's op (module class), or the aten op with `RUPPELL_CPU_OPS` | ruppell's (markers, step ids, fields) | yes | ROCm blit kernels |
| ruppell Chrome trace (`ruppell export`) | its kernel events' `scope`, `op`, `step`, `attribution` | as recorded | ruppell's | yes (the window's API calls) | as recorded |
| PyTorch profiler / ruppell's `--format torch` files | the innermost `cpu_op` open on the thread of the runtime call that launched the kernel (same `correlation`), as TraceLens links them; TraceLens's pass-through `execute` op is skipped | `cpu_op` events, `Input Dims`, `Input type` | `ruppell_step` on kernels; else ruppell's marker kernels; else `ProfilerStep#N` GPU annotations; else `ProfilerStep#N` CPU ranges by launch time | `cuda_runtime`/`hip_runtime` events; `*GraphLaunch` is a graph | `gpu_memcpy`, `gpu_memset` |
| rocprofv3 kernel trace CSV | `validate.witness._read_csv`, plus `*memory_copy_trace.csv` beside it | none | ruppell's marker kernels | unknown | memory copies, and rocclr copy kernels |
| rocprofv3 database (rocpd, `<pid>_results.db`; rocprofv3's default since ROCm 7.0) | `readers.read_rocpd`, through rocpd's views `kernels`, `memory_copies`, `regions` (they hold across its schema versions); a rank per process | none | ruppell's marker kernels | graph when rocpd gives the kernel a graph exec id (schema 3.0.5 on; before it, every launch is unknown); linked when its correlation id is among its process's API regions | memory copies |

On a ROCm 7.2 run of a small program (rocprofv3 writing CSV and rocpd at once, rocpd schema 3.0.1),
the rocpd and CSV readers gave the same 26 kernels and 3 copies, with the same
names and the same start and end for every one.

A source that does not name its ranks (rocprofv3, a PyTorch trace
without `distributedInfo`) gets them numbered in process order, and the
report says so. Step markers are never counted as work.

## The tables

TraceLens means its perf report, `generate_perf_report_pytorch`, at e34b294.

Every table is declared once, in `python/ruppell/birdeye/tables.py`: its name, its columns, the columns that
name a row, whether it is of the run, of one rank or of a process, and whether a window cuts it. A sheet
is made from its declaration, the order below is the declarations', and `birdeye-compare` matches rows by
them. A table that is not declared there is refused.

Every table is computed in SQL (`python/ruppell/birdeye/analyses.py` and the modules it puts together): groupings, interval unions, op invocations, the alignment of
collectives and the steps, in integer ns. Python only turns the aggregates
into rows. Against the numpy implementation it replaced,
on every table the offline tests compute, every key, count, integer and string is equal, and
every float to 1e-9. The exception is rows that tie on a table's sort column,
which can come in another order: numpy's sums of float µs broke those ties by rounding, SQL's exact
sums break them by the group's keys.

### `gpu_timeline` (TraceLens: `gpu_timeline`)

Columns `rank,type,time ms,percent`; types `computation_time`,
`exposed_comm_time`, `exposed_memcpy_time`, `busy_time`, `idle_time`,
`total_time`, `total_comm_time`, `total_memcpy_time`, per rank and their mean.

Each activity is communication (its name is a collective's), memcpy (a
memcpy event, or a ROCm `__amd_rocclr_copyBuffer*`/`MEMORY_COPY_*` kernel, as
TraceLens re-buckets them) or computation (everything else, fills
included). Each class is the union of its intervals; exposed communication is
communication minus computation; exposed memcpy is memcpy minus computation
and communication; busy is the union of everything; total is the last end
minus the first start; idle is total minus busy. The arithmetic is exact in
integer ns, so computation + exposed comm + exposed memcpy + idle = total.

**On a run recorded with detail sampling** (`RUPPELL_DETAIL=K/N`), total and idle leave out the idle time
while kernel records were off.
- **Why:** nothing is recorded then, so that time is not idle time. With it in, one such run read "GPU idle
  96.6% of the window" where the GPU idled 12.3% inside its traced decode steps.
- **Which time:** the adapters switch kernel records at a step's begin. So the records are off from the host
  begin of the first step of a stretch of untraced steps to the host begin of the traced step after it. Every
  step records its host begin, traced or not (the run database's `all_steps`).
- **What is left** is startup and the stretches the records were on: the traced steps and the time between
  consecutive ones. The table's note and the report give the time left out, per rank.
- **A kernel in flight** when the records went off keeps its time.
- **The report leads with the engine steps instead:** the GPU's idle share inside the rank's traced engine
  steps (`gpu_timeline_by_step_kind`'s arithmetic over them), then the window, then startup's named steps
  apart. `birdeye.json`'s summary holds the three (`engine_steps_timeline`, `startup_steps_timeline`,
  `unrecorded_idle_ns`).

Where birdeye's table is not TraceLens's of the same name:
- **Collectives.** By default birdeye uses ruppell's classifier
  (`limits.COLLECTIVE`: RCCL/NCCL, MSCCL, vLLM's and AITER's custom
  all-reduce and quick reduce kernels). `--comm tracelens` uses TraceLens's names (`nccl`,
  `rccl`, `cross_device_reduce`) and gives its numbers (below).
- **Unlinked kernels.** birdeye counts every activity, as TraceLens does with
  `--include_unlinked_kernels`. The coverage section counts the unlinked ones.
- **Every rank** of a multi-process source, and their mean, where TraceLens
  takes a file a rank.

### `gpu_timeline_by_step_kind` (birdeye's own)

The same timeline inside steps: each step's activities clipped to its GPU
period (begin marker to end marker), summed over the steps of each kind
(decode, prefill, mixed, a startup phase), per rank. Total is the sum of the
periods, so idle is the GPU's idle time inside steps, not between them.

**A step's kind** is an engine step's kind, and a startup step's phase. A
warmup that runs a decode step is a `warmup` step in every table by step kind,
not a `decode` step: it carries first-use costs, and it is not serving.

### `kernel_summary` (TraceLens: `kernel_summary`)

Kernels (not copies) of the chosen rank grouped by `Parent op category`,
`Parent cpu_op`, `Kernel name` (the demangled full name) and `Kernel stream`:
`Kernel duration (µs)_sum, _count, _mean, _min, _max`, `Percent of kernels
time (%)`, `Percent of total time (%)` (of the timeline's total).

- `Parent cpu_op`: the kernel's op (the aten op with the CPU op tree or in a
  PyTorch trace; otherwise the ruppell scope's op, the module class). A
  kernel with no ruppell scope but a ROCTX range (`RUPPELL_NVTX=1`) takes
  `nvtx:<range>`, its innermost range, as its scope and op. A kernel
  with none: `graph` (graph-replayed), `runtime` (an eager launch outside any
  op), `unlinked` (its launching call is not in the source), empty (the
  source records no launches: rocprofv3).
- `Parent op category`: the op's category when its name decides it (aten and
  registered `namespace::op` GEMMs, attention, norms, MoE ops), otherwise the
  kernel's category from its name (below): where the CPU op tree is off, ruppell's
  ops are modules, and a module's name decides no category.

### `ops_summary` and `ops_summary_by_category` (TraceLens: same names)

`ops_summary`: `name,total_direct_kernel_time_sum,total_direct_kernel_time_ms,Count,Categories,Percentage (%),Cumulative Percentage (%)`.
`ops_summary_by_category`: `op category,Count,total_direct_kernel_time_ms,Percentage (%),Cumulative Percentage (%)`.

An op invocation's direct kernel time is the union of its kernels' intervals;
an op's time is the sum over its invocations, `Count` the number of
invocations. Collective kernels are left out, as TraceLens's kernel launchers
leave out NCCL kernels. An invocation is:
- with the CPU op tree: the aten op record that launched the kernel (eager),
  or (that op record, graph, replay) for a replayed kernel, so a
  split-K GEMM's two kernels count once;
- without it: the launching call (eager), or the replayed kernel itself. That
  is one op per launch as `ruppell export --format torch` writes it, so the
  table agrees with TraceLens's on those files;
- in a PyTorch trace: the `cpu_op` event, else the runtime call.

`Categories` and `op category` are birdeye's (the op's category, else the
category of the invocation's longest kernel), not TraceLens's op categorizer.
Sources without ops (rocprofv3) get no ops tables; `category_summary`
covers them.

### `category_summary` (birdeye's own)

Every activity of the chosen rank by kernel category: `category,Count,Kernel
duration (µs)_sum,busy (µs),Percent of kernels time (%),Percent of total time
(%)`. It needs no op attribution, so it is the table that compares across
profilers.

### `short_kernel_histogram`, `short_kernels_summary` (TraceLens: same names)

Kernels under `--short-us` (10 µs): a 100-bin histogram of their durations
(`bin_start,bin_end,count`, as `np.histogram`), and per `Parent cpu_op` and
`Kernel name` their `Short Kernel duration (µs) sum`, `Short Kernel count`,
`Short Kernel duration (µs) mean` and `Short Kernel duration (µs) percent of
total time`. TraceLens's table also groups by input dims, strides and concrete
inputs, which ruppell's files carry when the CPU op tree is on.

### `coll_analysis` (TraceLens: `coll_analysis`, which differs)

TraceLens's collective analysis reads NCCL metadata (process groups, message
sizes) that only a PyTorch trace carries. birdeye has kernels only. Per
collective kernel (short name), over every rank: `Ranks`, `Count`, `Duration
(µs)_sum, _mean, _min, _max`. With several ranks, each launch is aligned
across ranks (same step, same position among the step's collectives, and the
step's sequence of collective names identical on every rank; steps that differ
are skipped) and split into transfer and waiting: `Transfer
(µs)_sum` (each launch's shortest duration across ranks), `Wait
(µs)_sum_mean_rank` (the rest, mean per rank) and `Wait (%)`; and `Start skew
(µs)_mean, _max` (the latest start minus the earliest) when the ranks share a
clock (one ruppell run on one host, one rocprofv3 node; not
separate PyTorch files). Waiting and skew are untrusted in a traced run
(limitation `collective-wait`).

### `coll_by_op` (birdeye's own; ruppell records only)

One row per call kind, over every rank: the call's `Operation`, `Backend`, `Dtype`, `Elements`,
`Bytes` and `Group size`, from the vLLM adapter's records, or from the NCCL plugin's record of a
call no adapter recorded. Then `Ranks`, `Count`, `Graph-replayed`, `Duration (µs)_sum, _mean`;
`Aligned launches` and `Transfer (µs)_mean`, aligned as `coll_analysis` aligns them;
`Algorithmic bandwidth (GB/s)` and `Bus bandwidth (GB/s)` from the transfer, with nccl-tests'
size and bus factor per operation; `Wait (%)`; and the library's `NCCL algorithm`, `NCCL
protocol` and `NCCL channels`. With one rank there is no transfer estimate, so no bandwidth.
Against rccl-tests, the run reads slower by a few µs per call, which the
libraries' own timers show too. The table is in `REPORT.md` as "By call".

### `GEMM` (TraceLens: `GEMM`; the columns differ)

`name,param: B,param: M,param: N,param: K,param: dtype_A_B,GFLOPS_first,Data
Moved (MB)_first,FLOPS/Byte_first,TFLOPS/s_mean,TB/s_mean,Kernel Time
(µs)_sum,Kernel Time (µs)_mean,name_count`, one row per op and shape.

Ops: `aten::mm`, `addmm`, `bmm`, `baddbmm`, `matmul`, `linear` and
`_scaled_mm`, from their input dims (the innermost op owns the kernels, so
`linear` around `addmm` counts once, as `addmm`). FLOPs = 2·B·M·N·K; bytes =
(M·K + K·N + M·N)·B at each operand's element size (the output at A's); MB is
2^20 bytes and TB/s 10^12 bytes per second, as TraceLens's are. Times are each
invocation's direct kernel time. No bias, stride or transpose parameters and
no roofline (no arch file). The table needs op shapes: the CPU op tree
(`RUPPELL_CPU_OPS=1`) or a PyTorch trace recorded with shapes; without them it
is not written, and the report says why (`gemm-needs-shapes`).

### `counters` (birdeye's own; ruppell runs with per-kernel hardware counters)

What gray-parrot measured, one row per kernel, grid and aten op
(`ruppell/gray_parrot/table.py`; the same table as `ruppell report counters
RUN --derived`):
- **Measured:** FLOPs (MFMA, every precision, and VALU), bytes (HBM read and
  written; L2's fetch and write), hit rates, and HBM intensity. Each is the mean
  of its counters over the row's counted dispatches. Formulas are in
  `ruppell/gray_parrot/derived.py`.
- **Modelled:** the GEMM sheet's model beside the measured values, with the
  ratio. The model is the op's: a split-K GEMM's two kernels each show it.
- **Rates:** from the kernel's median time in timing steps.
- **Against peaks:** with `--arch FILE` (TraceLens's format), percent of peak,
  percent of bandwidth, and the roofline bound.

Written only for a ruppell run recorded with per-kernel counters. Counters read per step
(`RUPPELL_COUNTER_SCOPE=step`) are in `ruppell report counters`.

It is made from the run database (`counter_values`, joined to `activities`), and
follows the report's cut: with `--window` or `--steps`, the dispatches counted
and timed in those steps; with `--rank`, the ranks asked for, and every rank
otherwise. A row is a kernel, a grid, and an op's name, dims and types: a
kernel's dispatches under two op records that show the same op are one row.
`ruppell report counters` has the whole run's, a row per kernel and op record
of each process.

### `device_activity` (birdeye's own; ruppell runs with the device's sampled counters)

What gray-parrot's device service sampled (`RUPPELL_DEVICE_COUNTERS`), one row per process and span: the
run, each step kind, and a kind's counter steps read whole. The columns after `process`, `over`, `steps`
and `samples` are the activity counters that were read, so they differ from run to run
(`ruppell/gray_parrot/pm.py`; `ruppell report counters` has the same figures).

Written only for a ruppell run recorded with the device's counters. It is made from the run database's
`device_samples`, and follows the report's cut: with `--window` or `--steps`, "the run" is the cut's steps'
span and the step kinds are of those steps; with `--rank`, it has the ranks asked for, and every rank
otherwise. `ruppell report counters` has the whole run's.

### `steps` (birdeye's own)

Per rank and step kind (and phase with `--phase`): `steps`, `steps with
kernels`, `period (µs)_mean, _median, _p90` (begin marker to end marker),
`busy (µs)_mean` (the union of the step's activities inside its period),
`busy/period`, `kernels per step_mean`, `kernel time (µs) per step_mean`,
`graph kernels per step_mean`, `eager kernels per step_mean`, `steps recorded`,
`busy (µs)_median`, `kernel time (µs) per step_median`.

- **`steps` are the traced steps:** the ones whose two markers were recorded, so they have a GPU period. Every
  other column is of them.
- **`steps recorded`** is every step the run ran of the kind (the run database's `all_steps`). On a run recorded
  with `RUPPELL_DETAIL=K/N` it is the larger number, and `steps` over it is the share that was sampled.
- **A kind the run never traced has no row.** The report and the tables by step kind name it.
- **The two medians at the end** are of the busy time and of the kernel time in a step. A few long steps move
  a mean: where a kind's mean is well over its median, read the median for what a step of the kind takes.

### `step_periods` (birdeye's own; a ruppell run's database)

Every engine step the run recorded, traced or not, by rank, step kind and the requests the step ran
(`requests`: its running requests, empty where the adapter records none): `steps`, and the
`host period (µs)_mean`, `_median` and `_p90`. `traced` is `yes` for the steps whose kernels were recorded.

- **The host period** is a step's begin to its end on the host, as the adapter marks them. Every step has
  one, traced or not; only a traced step has a GPU period, which `steps` has.
- **Traced beside untraced, at the same number of requests,** is what tracing costs a step, read inside one
  run: no second, untraced run is needed. `REPORT.md` gives it per step kind as a ratio (the traced steps'
  median over the untraced ones', then the median over the batch sizes that have three steps or more of
  each), and `birdeye.json` has it as `traced_step_cost`.
  - **In time, and per kernel:** `extra_us_per_step` is the traced median less the untraced one, and
    `extra_us_per_kernel` is that spread over the kernels a traced step of the kind runs
    (`kernels_per_step`, from `steps`). It is this run's figure for what a traced kernel costs the host, on
    its platform release and at its load: quote it, not a constant.
  - **What it is not:** a split of that time. The profiler's callback, the tool's own record and a flush
    are in it together.
- **On a run traced in full** every row is `yes`, and there is nothing to set beside it.
- **Counter steps are left out:** they stop the device to read it.
- **Written only for a ruppell run:** the database of another profiler's trace has no record of a step it
  did not trace.

### `step_coverage` (birdeye's own; a ruppell run's database)

How much of the run the other tables hold. Per rank and step kind, over every engine step the run recorded:

- **`steps`, `Percent of steps (%)`:** the kind's steps, and their share of the rank's.
- **`host time (ms)`, `Percent of host time (%)`:** the steps' begin to end on the host, summed, and its
  share of the rank's. A kind can be few steps and most of the time: prefill on a replay of long prompts.
- **`steps traced`, `steps with kernels`:** the steps whose kernels were recorded, and those with a kernel
  in the tables.
- **`host time traced (ms)`, `Percent of the kind's host time traced (%)`:** the traced steps' part of the
  kind's host time.
- **`requests_mean`, `rows_mean`, `context_mean`:** the load a step ran, as the adapter records it (running
  requests, rows, and the tokens behind a request, averaged over the step's requests), over every step;
  each beside the same over the traced steps only, `(traced)`. Empty where the adapter records none.

What to read in it, on a run recorded with detail sampling:

- **A hole:** a kind that is much of the host's time and has no traced step, or a handful. Every other
  table ranks what was traced, so it ranks the rest of the run. `REPORT.md` says so in bold for a kind that
  is 5% of the time or more with fewer than three steps with kernels. A kind whose steps ran no row (the
  engine idling between requests) has nothing to trace, and is no hole.
  - **Expected of the default sampled recipe:** a detail window never lands on a prefill, mixed or empty
    step (`RUPPELL_DETAIL_SKIP`), because tracing a step that carries first tokens delays every request
    queued behind it. So a run recorded with `RUPPELL_DETAIL=K/N` alone has no traced prefill step, and
    where prefill is much of the time the tables are of decode.
  - **Two ways to read such a run:** as a profile of the kinds it traced, saying so with every number; or
    record again with `RUPPELL_DETAIL_KINDS=prefill` (or `mixed,prefill`), which traces the kind at a rate
    of its own and moves first-token latency, so check the operating point then.
- **A sample that is not the average step:** the traced steps' rows beside every step's. The tables by step
  kind weigh a kind's sampled time to its recorded steps, which is right where the two agree. `REPORT.md`
  says when they differ by more than 10%.

Counter steps are left out, as in `step_periods`, and the table is written only for a ruppell run.

`ruppell check` reads the same per process and warns of a hole (`traced steps: ...` in `check.json`), with
what to do ([hosts.md](hosts.md)).

### `category_by_step_kind`, `kernel_by_step_kind` (birdeye's own)

One rank's time in steps, by step kind and kernel category, and by step kind and kernel, **weighted to every step of
the kind**. Rank optimization sites from these on a sampled run.

- **`kernel_by_step_kind`'s last column, `op`:** the op most of the kernel's time in the step kind runs under,
  named as `op_by_step_kind` names ops (an op, or `graph`, `runtime`, `unlinked` for a kernel with none). A
  kernel that several ops launch has one row here and the op that holds most of its time; `kernel_summary`
  has a row for each.

- **Why:** a run recorded with `RUPPELL_DETAIL=K/N` holds kernels for its sampled steps only, so the other tables
  sum the sample. A kind traced at a rate of its own (`RUPPELL_DETAIL_KINDS`) is then over-counted beside the rest.
- **The weight:** a kind's time per traced step, times the steps the run recorded of the kind.
  - **The recorded steps** are every step the run ran, traced or not: each writes its fields and host times
    whether or not its kernels are recorded (the run database's `all_steps`).
  - **The traced steps** are the sample: the steps with a GPU period. One in which no kernel ran counts, with no
    time.
- **Columns:** `step kind` (and phase with `--phase`), `category` (and `name`, the kernel), `steps` (recorded),
  `steps traced`, `steps with kernels`, `Count per step`, `Kernel duration (µs) per step` (both per traced step),
  `weighted time (ms)`, `Percent of the step kind (%)`, `Percent of weighted time (%)`,
  `Kernel duration (µs) per step_median`.
- **The median** is of the row's time in a step, over the kind's traced steps; a step the row did not run in
  counts as 0, so a row that runs in fewer than half the steps has a median of 0.
  - `Kernel duration (µs) per step` is the mean of the same numbers, and the weighted time rests on it.
  - A mean well over its median is a row whose time is in a few steps: check those steps before ranking by it.
  - Medians do not add: a kind's rows' medians do not sum to the median of the kind's kernel time (`steps` has
    that).
- **The two percent columns are shares of summed activity time,** not of wall time or of a step's period:
  - `Percent of the step kind (%)`: the row's weighted time over all the weighted time of its step kind;
  - `Percent of weighted time (%)`: over the weighted time of every kind, on this rank.
  - Kernels that overlap on the GPU each count in full, so a share is a kernel's part of the kernel time.
    Removing a kernel saves at most its own time (`Kernel duration (µs) per step`); set that against the step's
    period in `steps` for what it is of the step.
- **A kind with few traced steps** rests on those few. Compare `steps traced` with `steps` before trusting a row.
- **On a run traced in full** every recorded step is traced, and the weighted time is the plain sum.
- **Whether the run was sampled** comes from its records (kernel records switched off and on), and the report
  says so under its header: how many of the rank's steps, and of its engine steps, have kernels.
- **Not in these tables:** activities outside every step (startup, between steps). A kind the run recorded and
  never traced has no time to weigh, so no row: the tables' note and the report name it, with its steps.
- **A table read without the recorded steps** (a Chrome trace, a profiler's trace, a database file from before
  `all_steps`) knows its traced steps only, and its weight is 1.

### A report of one module

`--scope PATTERN` cuts every table to the kernels and copies under the scopes the pattern names: a module, a
speculative decoder apart from its target, the backward pass.

```
python -m ruppell birdeye RUN --scope 'model.layers.*.mlp*' --out RUN/birdeye-mlp     # the MLPs and what is under them
python -m ruppell birdeye RUN --scope '!draft*' --out RUN/birdeye-target              # everything but the drafter
python -m ruppell birdeye RUN --scope 'bwd:*' --out RUN/birdeye-backward              # the backward pass
python -m ruppell birdeye RUN --scope '(no module)'                                   # what no module claims
```

- **The pattern is a glob a whole scope must match:** `*` is any run of characters, dots included, `?` is
  one, `[...]` a set. A module's name as `module_by_step_kind` prints it (`model.layers.*.mlp`) is such a
  pattern. It names that module alone: end it with `*` to take what is under it too.
- **Both passes:** a pattern is tried on a scope with and without the backward pass's mark, so a module's
  name takes its forward and backward kernels, and `bwd:*` the backward pass alone.
- **`(no module)`** names the activities under no scope, and a leading **`!`** takes everything but what the
  rest names.
- **The two counter sheets** (`counters`, `device_activity`) are not cut by a scope: the steps stay, so they are
  the whole report's.
- **What the tables then mean:** each holds the scope's activities only. Idle time in the timeline is
  everything else, the scope's kernels or not, and a percentage is of the scope's time. The header of
  `REPORT.md` says so, and `birdeye.json` has the cut as `scope`.
- **What is not cut:** the steps (every one stays, and a step the scope did not run in counts in the tables
  by step kind, with no time), `step_periods` and `step_coverage`.
- **The rules are not run:** they read the whole GPU's activity.
- **A pattern that matches no scope is refused,** with a few of the source's scopes.

### `module_by_step_kind`, `op_by_step_kind` (birdeye's own)

The same weighting as `category_by_step_kind`, grouped by where the time is in the model:

- **`module_by_step_kind`:** by step kind, module and pass. The module is the kernel's scope, with the layers'
  numbers folded: `model.layers.12.self_attn.attn` and `model.layers.13.self_attn.attn` are one row,
  `model.layers.*.self_attn.attn`. The pass is `backward` for a scope the backward pass marked (`bwd:`), else
  `forward`. Kernels under no scope are the row `(no module)`.
- **`op_by_step_kind`:** by step kind and the op that launched the kernels, as `kernel_summary`'s
  `Parent cpu_op` names it: the op, or `graph`, `runtime` or `unlinked` for a kernel with none.
- **Columns** are those of `category_by_step_kind`: `steps`, `steps traced`, `steps with kernels`,
  `Count per step`, `Kernel duration (µs) per step`, `weighted time (ms)`, and the two percentages.
- **The four tables by step kind group the same activities,** so a kind's weighted time is the same in
  each.
- **`REPORT.md`** shows the modules.

### `category_by_rank`, `kernel_by_rank` (birdeye's own)

Every rank's time side by side, by kernel category and by kernel: where one rank differs from the others. In
tensor-parallel serving the ranks run the same program, so the question is rarely "what does rank 5 do" and usually
"does any rank differ, and on what".

- **One row** per category, or per kernel (with its category).
- **Columns:** `ranks with it`, `mean (ms)`, `lowest (ms)`, `highest (ms)`, `spread (%)`, `highest rank`, `lowest
  rank`, `Count lowest`, `Count highest`, then one column of time per rank (`rank 0 (ms)`, ...).
  - **Spread** is the highest rank's time less the lowest's, over the mean. Where the ranks agree it is 0, and
    `highest rank` and `lowest rank` are empty.
  - **A rank without the kernel** counts as 0, and `ranks with it` says how many have it. `Count lowest` and
    `Count highest` differ when ranks ran the kernel a different number of times.
- **Every activity is counted,** collectives and copies included, as in `category_summary`.
- **On a sampled run** the ranks record the same steps, so their sums compare. They are sums over the sample: for
  time weighted to every step, use the tables by step kind.
- **Collective waiting is here too,** as kernel time: a rank that waits for the others runs its collective kernel
  longer. Tracing moves which rank waits, so do not rank sites by it ([limitations.md](limitations.md)).
- **`REPORT.md`** shows the categories, and the kernels the ranks are furthest apart on.
- **A source of one rank** has neither table.

## Kernel categories

`python/ruppell/classify.py`, which the run database and the viewer ask too,
names each kernel's category from its name first, and where the name gives
no hint, from its op and its module (below). The names, from the
demangled name with ordered rules: comm (the collective classifier), memcpy,
memset, triton (`triton_` prefix), sampling as reduce (a sampler's top-k and
top-p included), the attention indexer's kernels and sparse or paged decode as
attention, MoE (`moe`, `fmoe`, a bare `topk`, the router), attention (flash,
fmha, MLA, MQA, paged attention, KV cache writes, gated delta rule), norm
(unless the name is a GEMM; a fused norm's `sqrsum`), quantization as
elementwise (unless a GEMM), GEMM (`gemm`, `gemv`,
hipBLASLt `Cijk_`, `bmm_`, `*linear_kernel`), elementwise, loss, reduce, other;
and before GEMM, a state-space model's kernels (`state-space`) and a
convolution's (`conv`). The
order is the rule: a name with several hints takes the first, and the module
docstring says why each comes where it does.

- **Where the name gives no hint, the op and the module decide.** A kernel
  whose name leaves it in `other` takes the category of its op, when the op's
  name decides one (an aten GEMM, an attention op), else of the module it ran
  under, read from the innermost part of its path outwards: a part that says
  `sampl` is a reduce, `attn`, `attention` or `indexer` attention, `norm` a
  norm, `moe` or `experts` MoE. So a sampler's `_temperature_kernel` under
  `runner.sample_tokens` is a reduce, and an attention kernel named
  `_fwd_kernel` is attention by its op or by `self_attn.attn`.
  - **A name that says what the kernel is keeps its class** wherever it runs:
    a GEMM under an attention module is a GEMM.
  - **One kernel name can have two categories,** under two modules. The tables
    by kernel then have a row for each.
  - **A source without ops or scopes** (a rocprofv3 trace) has the names' own.
- **A top-k is MoE routing unless its name or its module says otherwise:** an
  attention indexer's (`indexer`, `topk_transform`, `_dsv4_topk_kernel`) is
  attention, a sampler's (`topk_topp`) a reduce, and a bare `topk` under an
  indexer's or a sampler's module is theirs. A top-k kernel that neither its
  name nor its module places is counted as MoE (`categories-by-name`).
- **A sampler's kernels are a reduce:** `sampling`, `sampler`, the top-k and
  top-p forms, and `sample`, `sampled` or `topp` between underscores
  (`greedy_sample_kernel`, `_topp_sb_step_kernel`).
- **Convolution, state-space models and losses have classes of their own:**
  `conv` (an implicit-GEMM convolution too, which is not a GEMM),
  `state-space` (a selective scan, and the causal convolution that feeds it)
  and `loss` (cross-entropy and NLL; the softmax before one is a reduce). An
  aten convolution or loss op decides its kernels' parent category, as a GEMM
  op does.
- **A grouped GEMM is a GEMM,** as its aten op is. Under an op whose name says
  MoE, the op's category is MoE.
- **Expert-parallel dispatch and combine are communication:** DeepEP's kernels
  (`deep_ep::*`) and kernels named `ep_dispatch` or `ep_combine` send tokens to
  the ranks that hold their experts and back. They are in the collective
  classifier, so the timeline counts them as communication and the collective
  tables have them.
- **No class yet for hyper-connection kernels:** they are `other`. A
  hyper-connection mix is not read as a reduction for the word `reduce` in its
  name.

### A host's own rules

A host that knows its model can add rules of its own, in a file, for the
kernels ruppell's rules leave in `other` or place where the host would not:

```json
{"format": "ruppell.classes/1",
 "rules": [
   {"category": "attention", "name": "^_my_score_kernel$"},
   {"category": "embedding", "scope": "embed_tokens$"},
   {"category": "MoE", "op": "^mylib::route", "scope": "mlp"}
 ]}
```

- **Give it** with `--classes FILE` on `birdeye`, `db`, `sql`, `rules` or
  `index`, or as `RUPPELL_CLASSES=FILE`. A pack can ship one.
- **A rule** has a `category` and one pattern or more: `name` (the kernel's
  name), `op` (the op it ran under), `scope` (its module's path). The patterns
  are regular expressions, searched without regard to case. A rule matches a
  kernel when every pattern it gives is found; a kernel with no op, or no
  scope, matches no rule that asks for one.
- **The first rule that matches names the category,** before any rule of
  ruppell's own.
- **A category may be a new one.** It is listed after ruppell's, in the tables
  and in the viewer, which draws it as other.
- **The run database records the rules** (`meta`: `classes_rules`, and their
  digest in `classes`) and is rebuilt when they change, or when the file is
  taken away. The report's provenance names the file.
- **What counts as communication in the timeline is not the file's to say:**
  that is the collective classifier's, for every output. A rule that names
  `comm` changes the category tables only.

## Compare

`ruppell birdeye-compare OUT_DIR A B ...` merges reports (or sources, reported
first into `OUT_DIR/<tag>/`), the first as the baseline, like TraceLens's
`compare_perf_reports_pytorch`: per table an outer join on its keys
(`gpu_timeline`: rank and type; `category_summary`: category; ops tables: op
or op category; `kernel_summary`: kernel name, summed over ops and streams;
`steps`: rank and step kind; `coll_analysis`: collective), columns
`tag::column`, and for each later report `tag::column__diff` and
`tag::column__pct` against the baseline. Output `compare_<table>.csv`,
`COMPARE.md` and `compare.duckdb`. Kernel names do not match across
library versions; the timeline, category and step tables are the ones that
compare across them.

The merge is SQL. `compare.duckdb` holds every report's
table as `report_<table>` (tag, j, rn: its row, then its columns as its CSV
has them, as text) and each merge as `compare_<table>`, so a question the
CSVs do not answer is a query over the reports. Its CSVs equal the Python
merge it replaced byte for byte, on 17 MI350X reports
in 10 groupings (every source of a workload, C8 against C32, across
workloads). Repeated tags are refused.

## Limitations

The ones birdeye adds are in `ruppell.limits` and in every `birdeye.json` and
REPORT.md, beside the source's own (`collective-wait`, `traced-latency`,
`module-ops`, ...):

- `comm-by-name`: collectives are recognized by kernel name;
- `categories-by-name`: kernel categories come from names, and from the op and the module where a name gives no hint;
- `gemm-needs-shapes`: the GEMM table needs op shapes.

Also: a ruppell run is analysed once into its database, by one worker per
process, as many at once as memory holds ([run-db.md](run-db.md)), and the
tables are computed there in SQL; the rocprofv3 and
PyTorch-profiler readers are tested on synthetic files only; rooflines, per-op
perf models other than GEMM, and an inference report are TraceLens's, on the
files `ruppell tracelens` writes.
