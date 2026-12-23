# Analysing a run

Which command answers which question, how to analyse part of a run, what a large capture costs, and how to read
every rank. For what each table means, see [birdeye.md](birdeye.md); for the database, [run-db.md](run-db.md).

## Which command

| You want | Run | It reads | Covers |
| --- | --- | --- | --- |
| The report: GPU time by kernel, op, category and step kind, collectives, steps, what stands out | `ruppell birdeye RUN` | the run database | the whole run, or `--window` / `--steps` |
| Any other question, in SQL | `ruppell sql RUN -e "SELECT ..."` | the run database | the whole run, or `--steps` |
| What stands out, with what to do about it | `ruppell rules RUN` (also in birdeye's `REPORT.md`) | the run database | the whole run, or `--steps` |
| Whether the trace can be trusted | `ruppell check RUN` | the run database | the whole run |
| Each step's load (running requests, rows, context), its GPU time by op and scope, and client phase | `ruppell census RUN` | the run database | the whole run |
| A timeline to look at | `ruppell index RUN`, then `ruppell view RUN` | the run database, then its own bundle | the whole run |
| Hardware counters, per kernel (a run recorded with `RUPPELL_COUNTERS`) | `ruppell report counters RUN` | the run's counter records | the whole run |
| A Chrome trace of a window | `ruppell export RUN --steps A:B` | the slice of each process that holds the window, and the run database | a window of steps |
| Files for TraceLens of a window, or of steps of one kind picked over the run | `ruppell tracelens RUN --steps A:B`, `ruppell export RUN --format torch --steps A:B`, `ruppell tracelens RUN --kind K --max-steps N` | the slices of each process that hold those steps | the steps asked for |
| A Chrome trace, or files for TraceLens, of the whole run | `ruppell export RUN`, `ruppell tracelens RUN` | every process, in memory | the whole run |

- **The run database** (`RUN/ruppell.duckdb`) is built on first use by `birdeye`, `sql`, `rules`, `index`,
  `check`, `census` or `export --steps`, or ahead of time by `ruppell db RUN`. It is rebuilt when the records or ruppell's analysis code change.
- **`check` and `census` read what the database keeps of each process:** its side of the run's report and its
  part of the census, computed by the build's workers, a process each (`--jobs` says how many at once). They
  hold no process's analysis, and need DuckDB and pyarrow as birdeye does. A database built in slices
  (`--slice-dispatches`) keeps no such parts, and the two commands refuse it.
- **`export --steps A:B` analyses the slice of each process that holds the window,** not the whole process:
  the steps of the window, widened until the slice holds every record that starts inside the window's span,
  and a million dispatches. The trace is the one made from whole processes, byte for byte. The run's report,
  which the trace carries and the command writes to `report.json`, is read from the run database, built
  first when it is not current.
  - **Where it cannot:** without DuckDB and pyarrow, or on a database built in slices, every process is
    analysed whole, as for an export of the whole run, and one line on stderr says why.
  - **`tracelens --steps A:B` and `export --format torch --steps A:B` do the same,** and read no database:
    their files carry no report. With `--kind K --max-steps N` the steps are picked over the run, from the
    first rank's markers and step fields, and each rank is analysed as the slices that hold them.
- **`birdeye`, `rules` and `sql` first get the run's check, and carry its verdict.** From `RUN/check.json` when
  `ruppell check` wrote one, with what that check was given (the ranks expected, the client's file). Else the
  criteria the records decide alone, computed from what the database keeps of each process, with no file
  written: what `ruppell check RUN` finds with no option.
  - **Where it is:** `birdeye.json`'s `check` and one line under `REPORT.md`'s title, which begins
    `Check of the whole run:`; the same key in the rules' JSON and the first line of their text; for `sql`, one
    line on stderr when the check failed. A warning is in the report and the rules only: a run sampled as
    documented warns, and `sql` is called many times.
  - **It is the whole run's verdict,** whatever `--window`, `--steps` or `--scope` cut.
  - **A failed check does not stop the analysis** or change its exit status: the tables of such a run are still
    wanted, with the verdict beside them. `ruppell check RUN` says why and what to do.
  - **`--no-check`** leaves it out. A trace of another profiler has no check. A database built in slices is
    "not checked", and so is a run on which the check itself fails: the analysis goes on.
  - **`check.json` is looked for in `RUN`.** One written elsewhere (`ruppell check RUN -o FILE`) is not found,
    and the verdict is then the database's, with no input.
- **"Every process, in memory"** means the command analyses all ranks in one Python process. On a large capture
  that is the whole run's memory at once ([below](#a-large-capture)).

## Part of a run

A capture often holds more than the state you want: a load ramp before the steady state, a warm-up, several
replays one after another.

```bash
python -m ruppell birdeye RUN --window +600:            # from 600 s after the load begins, to the end
python -m ruppell birdeye RUN --window +600:+1800       # 600 s to 1800 s after the load begins
python -m ruppell birdeye RUN --window 1794198585:      # from a Unix time, as the client logged it
python -m ruppell birdeye RUN --steps 12452:13000       # a range of step ids
```

- **`--window START:END`** cuts every table, and the rules, to the steps that start in the window. Times are in
  seconds, and either end may be empty.
  - **`+N`** counts from the first engine step: the first step a served engine runs, which is when the load
    begins. A source without engine steps counts from its first step.
    - A client's warm-up requests run engine steps too. If the client warms up before its ramp, add the warm-up's
      length to N, or give the ramp's end as a Unix time from the client's log.
  - **A plain number** is realtime (Unix time, as `date +%s` prints) for a ruppell run, and seconds from the first
    activity for another profiler's trace.
  - **What it resolved to** is in the command's JSON (`window`: the step ids, how many steps, and their offsets
    from the first engine step), in `birdeye.json` (`window`) and in `REPORT.md`'s header. A window that holds
    no step is refused, with the range the run's steps cover.
  - **Give each window its own `--out`.** Without it the report goes to `RUN/birdeye/`, over the whole run's
    report or another window's.
- **`--steps A:B`** cuts to step ids. `sql` and `rules` take it too. To turn a window into step ids for them, read
  birdeye's `window.steps`.
- **`--phase NAME=START:END` cuts nothing.** It names the rows of the step tables (`steps`,
  `gpu_timeline_by_step_kind`) by phase, so one report shows several phases side by side. The kernel, op,
  category and collective tables stay the whole run's.
- **Do not edit the client's phases file** (`phases.json`) to move a window. `ruppell check --aiperf` reads it to
  compare the traced load with the client's.

## A large capture

Memory follows the records of one rank, and how many ranks a command holds at once.

- **The database build** analyses one process per worker, as many workers at once as the cores and free memory
  hold. A worker needs a little over twice its rank's records in memory: 14.8 GB for a rank of 6.8 GB and 52 M
  dispatches of the synthetic capture below. Its peak is the analysis; the part is written a block of rows at
  a time. (Before that a worker held the part's columns whole, and peaked at 30 GB on the same rank: the 31–39 GB
  a worker in the table below.)
  - **`--jobs N`** (or `RUPPELL_DB_JOBS`) sets how many run at once. `--jobs 1` needs one worker's memory and
    takes the workers' times in turn (not timed; with eight at once, each took 2 to 4 minutes below).
  - **The default** runs as many workers as the free memory holds at three times the largest rank's records
    each. When that is fewer than the ranks, the build says so, with the memory it found and how to change it
    (`ruppell db: 3 of 8 workers at once (...)`).
  - **With one worker** (`--jobs 1`) the build's own process does the analysis and then the merge: 17.5 GB on
    that rank, in 107 s.
  - **A rank whose worker does not fit:** `ruppell db RUN --slice-dispatches N` (or
    `RUPPELL_DB_SLICE_DISPATCHES`) analyses each rank in slices of about N dispatches, cut between steps. A
    worker then needs a slice's memory, not the rank's, and **the database is the same**, table for table,
    but for what it keeps of each process for `check` and `census`: a database built in slices has none, and
    the two commands refuse it.
    - **Measured** on the rank of 52 M dispatches above, a worker alone:

      | The rank | Slices | Time | The worker's own memory |
      | --- | ---: | ---: | ---: |
      | whole | 1 | 102 s | 14.3–14.7 GB |
      | `--slice-dispatches 4000000` | 14 | 117 s | 2.5 GB |
      | `--slice-dispatches 1000000` | 53 | 173–180 s | 1.2 GB |

      A sliced worker maps the record files instead of reading them, so its resident memory also counts the
      pages of those files it has touched (4 GB more here). They are the system's file cache, given back
      when memory is short.
    - **Choosing N:** a slice needs about 450 bytes a dispatch, over what every slice carries: the records
      of the graph captures, which startup sets, not the run's length (under 1 GB on this capture). So N is
      the memory you can give a worker, less that, over 450 bytes.
    - **Give `--memory` too.** Once the workers are small, the build's own process is the largest: it takes
      every slice in, sorted, and holds about the limit DuckDB has, spilling the rest to disk (`TMPDIR`). On
      two such ranks it held 4.7 GB of its own at `--memory 4GB` and 18 GB at `--memory 16GB`.
    - **What it costs:** time. Each slice reads the process's small tables again and analyses the capture
      records again, and a lower limit spills more. Two such ranks, two workers at once: 114–118 s whole;
      128 s in slices of 4 M at `--memory 16GB` and 144 s at `4GB`; 380–400 s in slices of 1 M with one
      worker at a time.
    - **It is an option, not the default,** and it refuses a training run: slicing is checked on served runs.
    - **It refuses a process it cannot cut.** A kernel belongs to a step by its time on the GPU, or by its
      launch's time on the host, and a slice holds the kernels launched between two cuts. Where a kernel of
      one slice belongs to a step of another, the build stops and says to build it whole
      ([refusals.md](refusals.md)); it never gives the kernel another step than the whole process would.
    - **Such a rank is nearly always a serving run traced in full.** Recorded with `RUPPELL_DETAIL=5/1000` the
      same run writes kernels for 5 of every 1,000 engine steps, a small fraction of the records, and that is
      also the recording whose operating point holds ([limitations.md](limitations.md)).
  - **The database is small:** 6–17% of the records. Build it on the node that holds the run, then copy
    `ruppell.duckdb` anywhere to run `sql`, or keep it beside the records for `birdeye` and `rules`.
- **birdeye, sql and rules** compute in the database, in SQL that spills to disk (`TMPDIR`) when it outgrows
  memory. They use every core by default, and their time falls with the cores. They are many times faster on
  DuckDB 2.0 than on 1.4 (below).
  - **Their threads and memory can be capped:** `--threads N` and `--memory 64GB` on `birdeye`, `sql`, `rules`
    and `db` (or `RUPPELL_DB_THREADS`, `RUPPELL_DB_MEMORY`). The defaults are DuckDB's: every core, and 80% of the
    machine's memory before it spills. On a node shared with other work, or inside a container whose memory is
    less than the machine's, set both.
  - **Each command says what it runs with,** once, on stderr: `ruppell db: DuckDB runs on 32 threads with a
    memory limit of 201.3 GiB, and spills to disk beyond it. To change them: ...`.
  - **A memory limit alone lowers the threads.** Each DuckDB thread holds buffers of its own, so a small
    limit on many cores runs out of memory where it should spill: `--memory 4GB` on 384 threads failed
    taking in a rank of 52 M rows. With `--memory` and no `--threads`, DuckDB gets one thread for each 500 MB
    of the limit, and the line says so (`7 threads (lowered from 384: ...)`). A `--threads` you give is kept.
  - **What a cap costs:** on the capture below, birdeye's tables took 26 s on 32 threads and 77 s on 8 (DuckDB
    2.0). A lower memory limit spills more, which is slower and needs the disk space; it was not timed.
- **`check` and `census`** analyse nothing themselves: they read what the build's workers kept of each process.
  Their memory is the build's, when the database is not there yet, and then their own.
  - **Their own** is the census's rows by step and scope, for every rank at once, which they hold to write
    `census_scopes.npz`: 28 GB below, for 240 M rows, half of it the process's label on every row. It grows
    with the steps times the scopes, not with the kernels.
  - **`check` writes the census once.** With `census_summary.json` there and no phase given, it reads the
    report's side alone: 12 s and 11 GB below.
  - **`--jobs N`** sets how many workers build at once, as for `ruppell db`.
- **`export` and `tracelens` with no window** analyse every process in one Python process, so they hold every
  rank at once, on one core (the census did too: 131 GB below, where a database worker needs 14.8).
  - **With a window** (`--steps A:B`, or `tracelens --kind K --max-steps N`) they analyse the slices that
    hold the steps. On that capture, 100 engine steps took 1.6 to 2.5 min and 6 to 14 GB, against 10 to
    12 min and 86 to 90 GB from whole ranks, with the same files.
- **birdeye's `counters` and `device_activity` sheets** (a run recorded with gray-parrot's counters) are made
  from the run database (`counter_values`, `device_samples`), as the other tables are: they follow `--window`,
  `--steps` and `--rank`, and cost a query each. `ruppell report counters` reads the processes' records, a
  process at a time, and has the whole run's.
  - **`coverage` in `birdeye.json` is the capture's too:** each process's counts as the database was built, not a
    count over the window.

**Measured** on a synthetic capture of the size a long serving run writes (`ruppell.view.synth`, 8 ranks, 55 GB of
records, 419 M kernels, 576,000 steps, device counters at 10 kHz), on one node with 384 cores and 3 TB of memory:

| Command | Time | Peak memory |
| --- | --- | --- |
| `ruppell db RUN`, 8 workers at once | 2.3–3.3 min | 14.8 GB a worker now, measured on one rank (above). When this table was read a worker held its part whole: 31–39 GB a worker, 140–230 GB in all |
| `ruppell birdeye RUN`: every table, the rules, the counter sheets | 19.4 min | 58 GB |
| its tables alone, on 384, 32 and 8 DuckDB threads | 4.4, 12 and 42 min | 46 GB, 35 GB, not read |
| `ruppell birdeye RUN --rank 5` | 19.3 min | 57 GB |
| `ruppell birdeye RUN --window +600:` (80% of the steps) | 17.9 min | 49 GB |
| eight `ruppell birdeye RUN --rank N` at once | 48 min | 434 GB in all |
| `ruppell check RUN`, no database yet: the build (8 workers at once), then the report and the census | 5.0 min | 144 GB in all; 36 GB the largest process |
| `ruppell census RUN`, the database built | 2.6 min | 28 GB |
| `ruppell check RUN` again, the database and the census there | 12 s | 11 GB |
| the check `birdeye`, `rules` and `sql` run first, the database there (a row a process) | 1.0 s | 0.1 GB |
| before `check` and `census` read the database: `ruppell census RUN`, then `ruppell check RUN` (every rank in one process) | 28.8 min, then 10.2 min | 131 GB, then 86 GB |

- **One call, not one per rank at once.** Every call computes the cross-rank tables and the counter sheets again,
  so eight calls side by side took two and a half times as long as one, at seven times the memory. For every
  rank's own tables, call once per rank, one after another, or use `ruppell sql`.
- **The rules now reuse the tables' work** (after these measurements): they took 13.5 min alone at 32 threads,
  about 6 of them repeating three of the tables' passes.

- **Where birdeye's 19 minutes go:** the tables take 4.4 (timed apart). The other 15 are the rules, the report
  and the `device_activity` and `counters` sheets, which analysed each of the 8 processes in memory in turn; they
  were not timed apart. A run recorded without gray-parrot's counters has no such sheets. Since then the two
  sheets are made from the run database, and analyse no process.
- **Inside the tables:** each rank's GPU-busy intervals, 84 s; the same per step kind, 65 s; aligning collectives
  across ranks, 24 s; the steps table, 17 s; the rest, 66 s.
- **Use DuckDB 2.0 or later** (it needs Python 3.11 or later). On an older one, every database command prints
  a red `[WARNING]` once, on stderr. The table above was read with DuckDB 1.4.5, the newest that installs on that
  node's Python 3.9. The same capture and the same commands on another node (200 cores, Python 3.12, DuckDB 2.0):

  | | DuckDB 1.4.5 | DuckDB 2.0 |
  | --- | --- | --- |
  | birdeye's tables, 32 threads | 12 min | 26 s |
  | birdeye's tables, 8 threads | 42 min | 77 s |
  | birdeye's tables, every core | 4.4 min (384 cores) | 35 s (200 cores) |
  | its tables and rules, 32 threads | 25 min | 57 s |
  | `ruppell db RUN`, 8 workers at once | 2.3–3.3 min | 4 min, 30 GB a worker |

  - **What differs between the two columns:** the node (its cores and disk) and Python, as well as DuckDB. With
    only DuckDB changed, on one laptop and a capture 72 times smaller, 1.4.5 took 2.2 times as long as 2.0.
  - **A complete `birdeye` was not timed on DuckDB 2.0.** Its counter sheets do not run in DuckDB.
- **On a real run** the commands were as quick as the second column: DeepSeek-V4.1-Flash served at TP4 for 300 s
  (52 GB, 171 M kernels, a 240-core node, [run-db.md](run-db.md#measured)) built in 125 s at 28 GB a worker, and
  birdeye took 15 s.
- **Measure your own first:** `ruppell db RUN` prints the build's time and each worker's peak memory.

**On a small machine:**
1. `ruppell db RUN --jobs 1` on the node that holds the run: one worker's memory, a little over twice the
   largest rank's records.
   - **Where that does not fit:** `ruppell db RUN --jobs 1 --slice-dispatches 4000000 --memory 4GB`. Measured
     above on ranks of 52 M dispatches: 2.5 GB for the worker and 4.7 GB for the build's own process.
   - **A database built in slices gives the tables, not the check:** birdeye, `sql` and `rules` read it as any
     other; `check` and the census refuse it, since it keeps no report of a process. Say beside every number
     from such a run that the check has not run, or check it where a rank's analysis fits.
2. `ruppell birdeye RUN --window ... --memory 16GB`: the tables' cost follows the window's steps, and beyond the
   limit they spill to disk (`TMPDIR`); their time under a limit is not measured. The counter sheets, where a
   run has them, read the whole run.
3. `ruppell check RUN --jobs 1` and `ruppell census RUN --jobs 1` read the database of step 1, when it was built
   whole. Their own memory is the census's rows by step and scope, for every rank (the table above).
4. `export` and `tracelens`: give a window (`--steps A:B`, or `tracelens --kind K --max-steps N`), and they
   analyse the slices that hold it. With no window each holds every rank in one process: run that where the
   memory is free.
5. Copy `RUN/ruppell.duckdb` out for `ruppell sql` elsewhere. The other commands need the records beside it.

## Every rank

One `birdeye` call covers a run: there is nothing to run per rank and merge.

- **Across ranks, in every call:** `gpu_timeline` (each rank and their mean), `gpu_timeline_by_step_kind`, `steps`
  (per rank and step kind), `coll_analysis` and `coll_by_op` (each collective aligned across ranks, split into
  transfer and waiting), and `category_by_rank` and `kernel_by_rank`.
- **Do the ranks differ, and on what?** `category_by_rank` and `kernel_by_rank` put every rank's time side by
  side: one row per category or kernel, with each rank's time, the spread between the lowest and the highest
  rank, and which ranks those are. `REPORT.md` shows the kernels the ranks are furthest apart on. This is the
  table to read before asking for any rank's own tables.
- **One rank's own tables:** `kernel_summary`, `ops_summary*`, `category_summary`, `short_kernel*`, `GEMM`,
  `category_by_step_kind`, `kernel_by_step_kind`, `module_by_step_kind` and `op_by_step_kind` are the lowest
  rank's, or `--rank N`'s.
- **Several ranks' own tables, in one call:** `--rank all`, or a list or ranges (`--rank 0,1`, `--rank 0-4`,
  `--rank 1-3,4-6`). Each named rank's tables go to `OUT/rank_N/`; the first named is the report's rank. The
  tables across ranks, the rules and the counter sheets are computed once, where one call per rank computed them
  each time.
- **Any table by rank, in SQL:** `ruppell sql RUN -e "SELECT rank, category, sum(dur_ns)/1e6 AS ms FROM kernels
  GROUP BY ALL ORDER BY rank, ms DESC"`.
- **Which rank the others wait for:**
  - `coll_analysis` gives each collective's waiting as one mean over the ranks (`Wait (µs)_sum_mean_rank`). It
    says how much the ranks wait, not which one;
  - `ruppell rules RUN` reports `collective_wait` when ranks wait on each other;
  - step by step, the viewer shows it (`ruppell view`: the Ranks tab, and Findings). No command prints it yet.
- **Tracing moves which rank waits.** Rank collectives by transfer, not by wait
  ([limitations.md](limitations.md)).

## Kernel time by step kind, weighted

A run recorded with `RUPPELL_DETAIL=K/N` holds kernels for its sampled steps only, so a plain sum is a sum over
the sample. To rank sites, weight each kind of step by all of its steps: its traced steps' kernel time per step,
times the steps the run recorded of the kind. The run database has both counts: `steps` holds the traced steps,
`all_steps` every step the run ran ([run-db.md](run-db.md)).

**birdeye writes this** for the chosen rank: `category_by_step_kind.csv` and `kernel_by_step_kind.csv`, and a
section of `REPORT.md` ([birdeye.md](birdeye.md)). With `--window`, they cover the window.

**Which rule a run was recorded with** is in the run: each traced process's adapter writes the detail rule it
applied into its context, as `detail_rule`, when it attaches. It is the rule after the defaults and after the
switches are weighed against each other, so nobody has to rebuild it from a launch command.
`report.json` carries it with each process's `context`.

```json
"detail_rule": {"detail": [10, 100], "covers": ["decode"], "kinds": {"mixed": [1, 1]}, "skip": ["prefill", "empty"]}
```

| Key | What it says | From |
| --- | --- | --- |
| `detail` | `"all"`: every engine step has kernel detail. `[K, N]`: K of every N engine steps | `RUPPELL_DETAIL` |
| `covers` | the step kinds those K steps are taken from. With `"all"`, every kind | what `RUPPELL_DETAIL_SKIP` leaves |
| `kinds` | the kinds with a rate of their own, each `[K, N]` counted within the kind (`[1, 1]`: every step of it), added to what `detail` gives them | `RUPPELL_DETAIL_KINDS` |
| `skip` | the kinds with no kernel detail at all | `RUPPELL_DETAIL_SKIP`, less the kinds in `kinds` |

- **Every step kind** (decode, prefill, mixed, empty) stands in `covers`, in `kinds` or in `skip`. A kind in
  `skip` was set not to be traced: its missing kernels are the rule, not a hole.
- **With `"all"`,** the other two switches have no effect, and the record shows none: no rates, nothing skipped.
- **The rule picks engine steps only.** The steps before the first engine step (startup, graph capture,
  warmup) have kernel detail. A named step between engine steps has the detail of the engine step before it.
- **The training adapter** records `{"detail": "all"}`, or `{"detail": "steps", "steps": [A, B]}`: kernel detail on
  training steps A to B, both included (`RUPPELL_DLRM_DETAIL=A:B`).
- **No `detail_rule`:**
  - a process with no adapter (a plain PyTorch program): every kernel is recorded;
  - an adapter that could not attach: it switched the process's kernel records off, and its
    `adapter_not_active` file in the run directory says so (`kernel_records`); `ruppell check` fails on it;
  - a run recorded before the key.

**For another grouping** (by op or by module), the same weighting as a query:

```bash
python -m ruppell sql RUN --max-rows 40 -e "
WITH per AS (SELECT rank, kind, count(*) AS steps, count(*) FILTER (WHERE traced) AS steps_traced
             FROM all_steps GROUP BY ALL),
     t AS (SELECT k.rank, s.kind, k.category, sum(k.dur_ns) AS ns
           FROM kernels k JOIN steps s USING (rank, step) GROUP BY ALL)
SELECT t.kind, t.category, per.steps, per.steps_traced,
       round(t.ns / per.steps_traced / 1e3, 1) AS us_per_step,
       round(t.ns * per.steps / per.steps_traced / 1e6, 1) AS weighted_ms
FROM t JOIN per USING (rank, kind) WHERE t.rank = 0 ORDER BY weighted_ms DESC"
```

- **Other groupings:** replace `k.category` with `k.op` (the aten op) or `k.scope` (the module).
- **A kind with few traced steps** rests on those few: compare `steps_traced` with `steps` before trusting
  its row, and trace that kind on purpose with `RUPPELL_DETAIL_KINDS`.
- **A kind with no traced step** has no row here. This lists them:
  `SELECT kind, count(*) FROM all_steps WHERE rank = 0 GROUP BY kind HAVING count(*) FILTER (WHERE traced) = 0`.
- **A window:** add `--steps A:B`, with the ids `birdeye --window` printed.
- **On a run traced in full,** `steps_traced` equals `steps` and the weight is 1.
- **Not from `steps` alone:** it holds the traced steps only, so a weight made from it is 1 on every run.
- **birdeye's own tables differ in one thing:** they leave counter steps out of the sample, as every time table
  does. This query keeps them.

## When a command refuses

- **A refusal is one line,** `ruppell <command>: <message>`, with exit status 2. [refusals.md](refusals.md) lists
  every message, what it means and what to do. A traceback is not a refusal: report it.
- **`ruppell check RUN`** says whether the trace can be trusted, criterion by criterion, in `RUN/check.json`.
  - **A failure comes with what to do:** the summary prints it under the failed criterion (`do:`), and
    `check.json` holds it as that criterion's `action`. Where the check knows the reason, such as a client
    file with no `aiperf_profiling` phase, the summary prints it too (`why:`, the criterion's `status`).
  - **What each failure means** is in the profiling skill's
    [reference](../.claude/skills/ruppell-profile/reference.md#checks).
  - **"Not run"** is a criterion that was not given its input (a witness, the client's phases). It is neither a
    pass nor a failure.
- **Records incomplete** (a worker killed before its last flush): serve vLLM with `--shutdown-timeout 60`.
- **Every output carries the limitations that hold for its run** (`limitations` in `birdeye.json` and
  `REPORT.md`); each is explained in [limitations.md](limitations.md).
