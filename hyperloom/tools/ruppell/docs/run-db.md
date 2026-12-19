# The run database: a source as tables you query

`ruppell db` turns a run, or another profiler's trace, into one DuckDB file of tables. birdeye
and `ruppell sql` build it on first use and reuse it while the source is unchanged.

```bash
python -m ruppell db RUN                          # RUN/ruppell.duckdb, or say it is current
python -m ruppell sql RUN -e "SELECT category, count(*), sum(dur_ns)/1e6 AS ms FROM kernels GROUP BY 1 ORDER BY 3 DESC"
python -m ruppell sql RUN --steps 6928:6948 -e "SELECT op, sum(dur_ns) FROM kernels GROUP BY op" --out-format csv
python -m ruppell sql BASE CAND --names base,cand -e "SELECT (SELECT sum(dur_ns) FROM base.kernels), (SELECT sum(dur_ns) FROM cand.kernels)"
duckdb RUN/ruppell.duckdb                         # or DuckDB's own shell, on the tables
```

```python
from ruppell import db
con = db.connect("RUN", steps=(6928, 6948))       # DuckDB connection with the views
df = con.execute("SELECT * FROM kernels WHERE rank = 0").df()
```

It needs `duckdb` and `pyarrow` (`pip install duckdb pyarrow`), and so does birdeye. The traced
program never imports them.

## Why

- **The analysis ran on every command.** Each birdeye report re-ran the engine's analysis of the
  whole run in memory: the graph join, steps, scopes and the CPU op tree. A run is now analysed
  once, one process per worker, and every later report reads the database.
- **Whole runs.** SQL over columns answers whole-run questions in seconds. On one rank of a whole
  run (27 M kernels, synthetic), DuckDB gave the kernel summary in 0.2–0.4 s. SQLite, rocpd's
  format, took 43 s, in a file 4.5–6× larger.
- **Any source.** Every format birdeye reads becomes the same tables: a ruppell run, its Chrome
  trace, a PyTorch profiler trace, a rocprofv3 kernel trace or database (rocpd). One query then
  runs on any of them.

## Where it lives, and when it is rebuilt

- **The file:** `RUN/ruppell.duckdb` for a directory, `FILE.duckdb` for a file (`trace.json.duckdb`).
  A `.duckdb` file given as the source is used as it is, never rebuilt.
  - **`RUPPELL_DB_DIR`** puts every database there instead.
  - **A source in a directory you cannot write to** gets one under `~/.cache/ruppell/db/`.
  - **`--db PATH`** names it.
- **Rebuilt, never trusted, when:**
  - the source's files change (size or time): for a run, its record files (`*.bin`, `*.tsv`,
    `meta.json`, `run.json`), not the reports written beside them;
  - the schema version changes;
  - the code that decides a database's content changes: the engine, the readers, the classifier, the census
    part, the report and the build (`db.builder.CONTENT_MODULES`), and the workload schemas. Their comments
    and docstrings do not count, and neither does an edit anywhere else in ruppell;
  - the host's category rules change (`--classes FILE` or `RUPPELL_CLASSES`: a digest of the rules), or are
    given where there were none, or taken away;
  - a switch the analysis reads changes: `RUPPELL_UNTIMED_AFTER_COUNTER`, `RUPPELL_WORKAROUNDS`, or an
    analysis-time workaround's own (`RUPPELL_WA_REPLAY_RECORRELATION`). `meta`'s `analysis_switches` has the
    ones that were set, with their values;
  - the file cannot be read;
  - you pass `--force`.
- **One builder at a time:** a lock directory beside it (`.lock`). A lock whose process is gone,
  or older than 6 h (`RUPPELL_DB_LOCK_S`), is broken. A build writes to a temporary file and
  renames it, so a killed build leaves no half database.
- **Workers:** one per process of a run, each analysing its process and writing a Parquet part.
  The parent merges the parts' name lists and copies the rows in.
  A worker writes its part a block of rows at a time, so its peak is the analysis: measured, 2.2
  times its records on disk, on a rank of 52 M dispatches
  ([analysing-a-run.md](analysing-a-run.md#a-large-capture)). `--jobs N` or `RUPPELL_DB_JOBS` set
  how many run at once. The default is bounded by the cores and by memory, at three times a
  process's records each. When the default is fewer than the processes, the build prints why and
  how to change it.
- **Threads and memory:** `--threads N` and `--memory 64GB` (or `RUPPELL_DB_THREADS`,
  `RUPPELL_DB_MEMORY`) cap DuckDB for `db`, `birdeye`, `sql` and `rules`. Each command prints, once,
  what it runs with. A memory limit given alone also lowers the threads, to one for each 500 MB of
  it: DuckDB's threads each hold buffers, and a small limit on many cores runs out of memory.
  - **An analysis takes the memory it is allowed.** With no limit DuckDB may use 80% of the machine's
    memory, and on a large machine it does. A peak measured that way says how much room there was, not
    how much the run needs.
  - **A limit costs little time, down to a floor.** Measured on a synthetic run of eight ranks and 410
    million activities: `ruppell birdeye` with its rules peaked at 96 GB with no limit and at 33 GB under
    `--memory 32GB`, in 165 s both times.
  - **Below the floor a command stops** with DuckDB's out-of-memory error: not every step spills to disk.
    On that run `--memory 16GB` was too little, and the step that stopped was the alignment of the
    collectives across ranks (`birdeye`, and the rule `collective_wait`). Give it more.
  - **The build's workers are not under that limit.** Each one analyses a process in memory, and `--jobs`
    bounds how many do at once. On that run (6.9 GB of records a rank) `ruppell db` took 144 GB and
    2.6 min with a worker a rank, with `--memory 32GB` or without; 37 GB and 8.8 min with `--jobs 2`;
    19 GB and 17 min with `--jobs 1`, a worker's own peak, which `--slice-dispatches` lowers.
  - **On a machine you share, set both:** `--memory`, since the default leaves the others a fifth of
    the memory, and `--jobs` for the build.
- **A process in slices:** `ruppell db RUN --slice-dispatches N` (or `RUPPELL_DB_SLICE_DISPATCHES`)
  analyses each process of a ruppell run in slices of about N dispatches, cut at a step's begin
  marker, for a process whose worker does not fit in memory. The database is the same as the one
  built whole, the same tables, row for row, but for what a whole build keeps of each process for
  `check` and the census (the four tables of schema 7, below): one built in slices has none, and
  those two commands refuse it. Measured on a rank of 52 M dispatches, a worker's own
  memory fell from 14.3 GB to 2.5 GB in slices of 4 M and 1.2 GB in slices of 1 M
  ([analysing-a-run.md](analysing-a-run.md#a-large-capture)); give `--memory` with it, since the
  build's own process then holds the most. It is checked on served runs, and refuses a training
  run. It also refuses a process where a kernel of one slice belongs to a step of another (by its
  time on the GPU, or by its launch's time on the host), so a kernel never gets another step than
  the whole process gives it. How the slices are cut and put together is in `ruppell/slices.py`
  and `ruppell/db/sliced.py`.
- **Where to run it:** on the GPU node that holds the run, as for every analysis of a large run,
  not on a shared host with little memory.
- **DuckDB 2.0 or later.** An older one works, many times slower on a large run
  ([analysing-a-run.md](analysing-a-run.md#a-large-capture)), and each command warns once.

## Tables and views

Times are int64 ns in the source's time base. `*_id` columns index the dictionaries, with -1 for
none. The module docstring (`python/ruppell/db/__init__.py`) is the reference.

| Table | One row per | Columns |
| --- | --- | --- |
| `activities` | GPU activity | seq (birdeye's row order), rank, device, stream, name_id, start_ns, end_ns, kind (0 kernel, 1 memcpy, 2 memset), step (-1 none), scope_id, op_id, sig_id, inst (the op invocation), launch (0 unknown, 1 eager, 2 graph), linked (its launching call is in the source), coll_id |
| `steps` | traced step of a rank: one whose two marker kernels were recorded, so it has a GPU period | rank, step, start_ns, end_ns (GPU), kind, fields (the step's JSON fields) |
| `all_steps` | step a rank recorded, traced or not (schema 5) | rank, step, kind, phase, host_begin_ns, host_end_ns, traced, fields |
| `names` | kernel or copy name | name, short_name, category (what the name alone says: `ruppell/classify.py`, with ruppell's collective classifier) |
| `classes` | (kernel name, op, scope) that occurs (schema 6) | name_id, op_id, scope_id, category: the name's, and where the name gives no hint, or says only top-k, what the op and the module say |
| `ops`, `scopes`, `sigs` | op, scope, op signature | sigs: dims and types (JSON) |
| `colls` | collective call | op, backend, dtype, numel, bytes, world, algo, proto, channels |
| `ranks` | process | label, rank_number, process, pid, info (JSON) |
| `meta` | key | schema_version, fingerprint, code_digest, format, classes (the digest of the host's category rules, empty without any), classes_rules (those rules, as recorded), source, built_at, build_s, rows, t0_ns, info (birdeye's provenance: coverage, limitations, notes) |

**The four tables of schema 9 are the hardware counters' records as the files have them,** read with no
analysis, under each process's rank ([gray-parrot's records](gray-parrot/records.md)).
- **A counted dispatch's kernel:** `counter_values` joins `activities` on `(rank, dispatch_id)`.
- **A counter's name:** the views `counter_values` and `device_samples` carry it, from `counter_names`.
- **With `--steps`:** `counter_values` holds the values whose record names a step of the window;
  `device_samples`, the samples that begin in the window's GPU span on their rank.
- **A run recorded without counters** has the tables, empty.

**The four tables of schema 7 are a process's own result, as its worker computed it** from the process's
analysis: its side of the run's report, and its part of the census.
- **Why they are kept:** `ruppell check` and `ruppell census` need every process's result and nothing else of
  its analysis. Kept here, a run is checked without holding its processes in memory.
- **They are not a view of the other tables.** A scope here is the process's own scope id, with its op and its
  shape; `activities.scope_id` is a name, shared by the ranks. Counter steps, and the kernels the census leaves
  out, are already left out.
- **`meta`'s `parts` says whether the database has them** (`1`). One built in slices (`--slice-dispatches`) has
  none: a process analysed in slices has no report of its own.

**`steps` and `all_steps` differ on a run recorded with detail sampling** (`RUPPELL_DETAIL=K/N`).
- **Why:** with kernel records off, a step launches no marker kernel, so it has no GPU period and is
  not in `steps`. It still records its fields, and when it began and ended on the host.
- **`all_steps` has every one of them,** and `traced` says which are in `steps`:

  ```sql
  SELECT kind, count(*) AS recorded, count(*) FILTER (WHERE traced) AS traced
  FROM all_steps WHERE rank = 0 GROUP BY kind ORDER BY recorded DESC
  ```
- **A sum over `kernels` is a sum over the traced steps.** To estimate a step kind's time over the run,
  take its time per traced step and multiply by its recorded steps. birdeye's tables by step kind do that, and
  [analysing-a-run.md](analysing-a-run.md#kernel-time-by-step-kind-weighted) has the query.
- **`kind`,** in both tables, is an engine step's kind (decode, prefill, mixed) and a startup step's
  phase. A warmup that runs a decode step has the kind `warmup`; its own kind is in `fields`.
- **The host times** (`host_begin_ns`, `host_end_ns`) are on the rank's own profiler clock, the clock of
  its GPU times. They are NULL for a step that did not record them, and for every step of a source
  that is not a ruppell run.
- **Whether the run was sampled** is in the records, not in these counts: `procs.detail_toggles` is above
  zero when kernel records were switched off and on.
- **On a run traced in full, and on any other source,** the two tables hold the same steps.

**A ruppell run's database also has** (schema 2). Other sources leave these tables
empty and the extra columns -1.

| Table | One row per | Columns |
| --- | --- | --- |
| `activities`, more columns | GPU activity | corr, dispatch_id, graph (a `graphs` row; -1 eager), replay, node, grid_x/y/z, block_x/y/z; a copy's bytes and direction |
| `graphs` | graph the analysis joined | rank, graph, key, joined, info (JSON) |
| `api`, `api_ops` | runtime API call, every one; its operation's name | rank, thread, corr, ext, start_ns, end_ns, kind, op |
| `cpu_ops`, `cpu_op_sigs` | CPU op tree record (`RUPPELL_CPU_OPS=1`); an aten op's signature | rank, thread, start_ns, end_ns, id, kind (1 aten op, 2 scope, 3 autograd sequence), depth |
| `ranges`, `range_names` | ROCTX range (`RUPPELL_NVTX=1`) | rank, thread, end_thread, start_ns, end_ns, name_id, payload, kind (1 push, 2 start, 3 mark), depth |
| `clock` | clock pair, one a second | rank, sdk_before_ns, sdk_after_ns, realtime_ns, monotonic_ns |

**Schema 3 keeps what the witness reads**, for a ruppell run and the profilers alike:

| Table | One row per | Columns |
| --- | --- | --- |
| `activities`, more columns | GPU activity | kernel_id (the profiler SDK's), queue; for rocprofv3 (CSV, rocpd) also its dispatch, kernel and correlation ids and a copy's bytes |
| `procs` | process: a run's every one, working or not; another source's ranks | proc, rank (-1: ran no kernels), process, label, pid, platform, dispatches, copies_recorded, detail_toggles |
| `proc_parts` | process, every one (schema 7) | proc, label, report (JSON: the process's side of the run's validation report, as `report.json` has it, with its clock offset and its side of the schema check), census (JSON: its census part's own values and its scopes' table; NULL for a process with no step; since schema 10 also `summary`, its entry in the census summary with no client phases, which a check with no input reads instead of the part's rows) |
| `census_steps` | timed step of a process (schema 7) | proc, seq (the census's order), step, start_ns, period_ns, busy_ns, kernel_ns, attributed_ns, copy_ns, copy_bytes, copies, layer_ns, outside (side-stream kernels running outside the step), by_op_ns (JSON), fields (JSON): a line of `census.jsonl`, without its client phase |
| `census_scopes` | (step, scope) of a process with GPU time (schema 7) | proc, seq, step, scope (the process's own scope id, 0 none; `proc_parts.census` has its name, op and shape), gpu_ns: `census_scopes.npz` |
| `census_load` | engine step a process recorded, traced or not (schema 7; the last five columns schema 8) | proc, seq (by host begin time), host_begin_ns, step, running (the step's `running_requests`, JSON), held (with the requests its scheduler holds beside the step; NULL when not recorded), prefill, host_end_ns (NULL when not recorded), kind (the step's `kind`, JSON), traced (its kernels were recorded), step_rows (the step's `rows`, JSON), untimed (a counter step, or the step after one) |
| `counter_values` | counter value of a counted dispatch (schema 9; `counters.bin`, a run recorded with `RUPPELL_COUNTERS`) | rank, dispatch_id (`activities.dispatch_id` on ROCm, the platform that counts per dispatch), key1, seq, agent, step (the step the tool counted in), grp, counter, value. A dispatch's value can be split over records: sum them |
| `device_samples` | reading of a device counter (schema 9; `device_counters.bin`) | rank, t0_ns, t1_ns (the interval read, on the rank's GPU clock), agent, step (0: a periodic sample; else a counter step read whole), grp, counter, value |
| `counter_names` | counter of a group (schema 9; `counters.tsv`) | rank, grp, counter (its number; a counter that several groups hold keeps one, so a value is named by its group and counter), name, set_name, kind, source, reduce, unit |
| `counter_meta` | process with counters (schema 9) | rank, meta (JSON: `meta.json`'s `counters`: the arch, the scope, the device service's group, agents and rate) |
| `markers` | step-marker dispatch (`activities` leaves them out) | proc, seq (its place among the process's dispatches), start_ns, end_ns, dispatch_id, kernel_id, corr, queue, code (ruppell's: 4 × step + 1 for a begin, + 2 for an end; -1 none), name |

**The views:**
- `kernels` and `copies`: `activities` with name, short name, category (from `classes`: the
  one birdeye's tables and the viewer use), op and scope joined,
  `dur_ns`, and the launch as text; `kernels` with its launch columns, `copies` with bytes and
  direction.
- `activities`, with `dur_ns`; `steps`, with `period_ns`; `all_steps`, with `host_ns`.
- `api`, `cpu_ops` and `ranges`, with their names and `dur_ns`.
  - **A kernel's launching call** is `api` on the same rank and `corr`.
- **`--steps A:B`** (`steps=` in Python) limits every view to those steps. API calls, ops and
  ranges have no step: they are kept when they start inside the window steps' GPU span on their rank.
- **Several sources** each get a schema: `s0`, `s1`, ... or `--names` (each name of letters, digits
  and underscores; any other is refused). A `sources` table says which is which.

## Measured

**The tests:**
- `tests/test_db_offline.py`: every format's table through the database equals its reader's,
  exactly; one worker and two give the same database; the rebuild rules; the views against numpy.
- `tests/test_birdeye_offline.py` reads every source through the database. Its checks pass.

## birdeye on it

birdeye computes every table in SQL on the database, so a whole run's rows never
enter Python. `ruppell birdeye RUN/ruppell.duckdb` reads a database on its own, without the records it
was built from: copy one off the node and report on it anywhere. [birdeye.md](birdeye.md) says how
the SQL tables compare with the numpy ones they replaced.

**At a whole run's scale** (a synthetic database in this schema: 13,186 steps and 27 M kernels per
rank; a 16-thread laptop with 13 GB):

| Report | Time | Peak memory |
| --- | --- | --- |
| one rank, SQL | 31 s | 5.1 GB |
| one rank, the numpy tables it replaced | 100 s, 10 s of it loading the rows | 7.1 GB |
| four ranks (108 M kernels), SQL | 82 s | 5.9 GB |
| four ranks, numpy | not run: about four times one rank's memory | |

- **The interval unions** (timelines, busy time) fold each 1 ms bucket's intervals in one ordered
  pass, one rank at a time. DuckDB's window aggregates took about 5 s per class set per 27 M rows.
- **An op invocation's longest kernel** is picked with a window over the invocations of more than
  one kernel. The four ordered aggregates first used took 17 s.

## Rules

`ruppell rules` runs rules over a source's database.
Each rule is SQL with a threshold. When one fires it says where, how much, and
what to look at next. birdeye runs them too: `rules.json`, and REPORT.md's Rules section
(`--no-rules` leaves them out).

```bash
python -m ruppell rules RUN                                    # every rule, as markdown
python -m ruppell rules RUN --steps 11182:11202 --rule gpu_gaps,host_blocks --set gap_ms=1 --json rules.json
```

**Serving and the launching thread.**
- **Serving** is a rank's engine steps, from the first to the last. A ruppell run's named steps
  (`load_model`, `profile_run`, `capture_model`, `warmup`) are startup.
- **The launching thread** is the rank's thread with the most API calls. Calls on other threads,
  such as vLLM's output thread waiting on an event, do not hold the launches; the rules report them
  apart.

| Rule | Fires when | Reads |
| --- | --- | --- |
| `idle_steps` | engine steps whose GPU is busy under `idle_busy` (0.5) of their period hold `idle_share` (5%) of step time | the steps' busy time |
| `gpu_gaps` | the GPU sits idle `gap_ms` (5) or longer inside an engine step; with each gap, how much of it the launching thread spent in API calls, and its longest. Gaps between steps, before the first and after the last are reported, not fired on. On a run recorded with detail sampling, the time kernel records were off is not a gap: the rule reports it apart | activities; API calls; `all_steps` |
| `sync_calls` | synchronizing calls on the launching thread (device, stream or event synchronize; synchronous copies and sets) leave the GPU idle for `sync_share` (1%) of serving | API calls; activities |
| `host_blocks` | a call on the launching thread while serving leaves the GPU idle `block_ms` (50) or longer | API calls; activities |
| `short_kernels` | in some kind of engine step (prefill, decode) that holds `short_of_rank` (5%) of a rank's kernel time in engine steps, kernels under `short_us` (10) are `short_count` (50%) of the kind's kernels and `short_time` (20%) of their time. One finding per rank and kind, with the kind's share of the rank's kernel time (`of_rank`) and whether the kind fires the rule (`fired`). Kernels outside the engine's steps are not judged; a source with no engine step is judged whole | activities; the engine's steps |
| `exposed_comm` | communication not under computation is `comm_share` (5%) of the window | birdeye's GPU timeline |
| `rank_skew` | in some kind of engine step, the steps whose ranks' kernel time differs by `skew` (20%) of their mean are `skew_steps` (5%) of the kind's steps. The collectives are left out: one that waits is longer on the rank that waits, which `collective_wait` judges. A kind fires only when it holds `skew_of_engine` (5%) of that kernel time. Over the steps every rank has; skipped where a step is not the same work on every rank (each rank schedules its own batch, or the run's merge check failed) | activities; the engine's steps; the run's merge |
| `collective_wait` | in some kind of engine step (prefill, decode) that holds `wait_of_aligned` (5%) of the aligned collective time in engine steps, collectives aligned across ranks spend `wait_share` (20%) of their time waiting. One finding per kind, with the kind's share of the aligned time (`of_aligned`), whether it fires the rule (`fired`), and how many launches waited `wait_ms` (1) or more on some rank. The collectives outside the engine's steps (start-up, no step) are in a finding of their own, which never fires; a source with no engine step is judged whole | birdeye's collective alignment; the engine's steps |
| `small_gemm` | GEMMs of `small_m` (16) rows or fewer hold `small_gemm_time` (5%) of a rank's kernel time, collectives left out. From the `GEMM` sheet as the report makes it: an op's calls by shape, each call's time the union of the kernels it launched; so of the aten GEMM ops with input dims, over every step the report holds. One finding per rank, with the largest shapes. Skipped with the sheet's reason when it is not made (no op shapes recorded) | birdeye's `GEMM` sheet |
| `unattributed` | activity time with no op is `noop_share` (10%) of it | activities |

**A wait for GPU work is not a block.** `sync_calls` and `host_blocks` count a call for the time nothing
ran on the rank's GPU while the launching thread was in it.
- **Why:** a server that waits for each step with one synchronize spends most of serving in that call,
  with the GPU at work on the step's own kernels. Counted by the call's length, both rules fired on
  every such run, with advice that did not apply.
- **What is reported:** each call's time and the part of it with the GPU idle. A call as long as
  `block_ms` with the GPU at work is listed apart, as a wait.
- **On a run recorded with detail sampling,** the time kernel records were off counts for neither: nothing
  is known of the GPU there. `sync_calls` then takes its share of the serving time the records cover.

`--set NAME=VALUE` changes a threshold. A rule needing a table the source lacks is skipped with the
reason; API calls, for example, are in a ruppell run's database only.

## Comparing runs

- **`ruppell birdeye-compare OUT A B ...`** merges the reports in SQL. `OUT/compare.duckdb` holds
  every report's tables (`report_<table>`) and each merge (`compare_<table>`).
  - **Its CSVs equal** the Python merge's, byte for byte, on 17 MI350X reports (not in this repository) in 10
    groupings ([birdeye.md](birdeye.md#compare)).
- **`ruppell sql A B --names a,b`** puts several sources' databases in one connection, for
  questions over the records themselves.

## The viewer's index

`ruppell index RUN` is folded into the database's build.
- **When the database is missing or stale,** its workers, one per process, also write each
  process's index columns and `meta.json` from the analysis they already run. One engine pass
  serves both.
- **With the database current,** the index's own workers make that pass, in parallel.
- **Then the parent** reads the columns back, memory-mapped, for the cross-rank pass (collective
  waits, the step table, findings). It saves birdeye's table for the Stats tab from the database.
- **Before,** the index analysed every process in turn and kept every analysis in memory, then built
  birdeye's table from them. Without DuckDB, or with `RUPPELL_INDEX_DB=0`, it still does.

## The witness

`ruppell witness RUN W` compares the run's database with the witness's own, built from rocprofv3's
CSV or its database (rocpd)
(`ruppell/validate/witness_sql.py`).
- **The checks:**
  - each dispatch matched by dispatch id, with its kernel id, start and end;
  - kernels by kernel id, or by demangled name when the two did not run in one process;
  - copies by correlation id, start and end;
  - the sampled-detail check.

  Each is a join over the two databases' `activities`, `markers` and `procs` (schema 3).
- **Both databases are reused** while their sources are unchanged. The run's also serves birdeye and
  the viewer.
- **`--engine python`** reads the records as before; so does a host without DuckDB. Both engines
  give the same report, field for field.
  - **Rows:** both order them by kernel name, then by key, so kernels compiled more than once (one
    name, several kernel ids) come in one order.

**On MI350X runs,** the two engines' reports are identical in all 18 pairs:
- rocprofv3 in process, CSV and rocpd;
- 1 to 8 ranks, copies included;
- 26 to 4.0 M dispatches a pair, 26.2 M in all.

| Pair (dispatches) | Python | SQL, building both databases | SQL, reusing them |
| --- | --- | --- | --- |
| Qwen3-8B TP1 (1.06 M) | 6.1 s, 1.21 GB | 17.9 s, 1.31 GB | 0.46 s, 0.37 GB |
| Qwen3-30B TP2 (4.02 M) | 20.7 s, 3.67 GB | 43.5 s, 4.01 GB | 0.59 s, 1.07 GB |
| DDP, 8 ranks (1.09 M) | 6.5 s, 1.18 GB | 17.7 s, 1.33 GB | 0.73 s, 0.28 GB |

- **The first SQL witness costs about twice the Python one:** it builds both databases, the run's
  analysis included. Every later one takes under a second.
- **What the real runs do not cover:** name matching (they all ran in one process) and sampled
  detail. `tests/test_db_offline.py` covers those on synthetic runs.

## Not yet

- **The other sources' API calls and ops:** rocpd and the PyTorch profiler have them; their
  readers do not read them yet.
- **gray-parrot's counters** as a table.
- **An export** to rocpd's SQLite schema.
