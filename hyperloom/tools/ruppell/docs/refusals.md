# When a command refuses

A refusal is an answer, not a crash. The command could not do what was asked, and says why.

- **How it prints:** one line on stderr, `ruppell <command>: <message>`, and exit status 2, from every
  command. `ruppell run` refuses before it starts its command.
- **A traceback is something else:** an error nobody foresaw, with exit status 70. Report it.
  `RUPPELL_TRACEBACK=1` prints one for a refusal too, which still exits 2.
- **`ruppell check` is not a refusal when a criterion fails.** It exits 1 and prints what to do under each failure
  ([below](#ruppell-check-a-criterion-failed)).
- **A warning is not a refusal either:** the command goes on ([below](#warnings)).

In the tables, `RUN`, `PATH`, `N` and the like stand for what the message prints.

## The source: what you gave the command

| The message | What it means | What to do |
| --- | --- | --- |
| `PATH: no such file or directory` | the path does not exist on this machine | check the path; a run recorded on a node's local disk is not on the login node |
| `PATH: no ruppell records, rocprofv3 CSV or database, or JSON trace found` | the directory holds none of the formats birdeye reads | give the directory `ruppell run --out` wrote, not its parent and not one process's folder |
| ``no process records under PATH: give the directory `ruppell run --out` wrote`` (`check`, `census`, `export`, `tracelens`) | these commands read ruppell's own records only, and the directory has none | the same; for another profiler's trace use `birdeye` |
| `PATH was not traced: its command was started without the runtime (REASON); there are no records` (every command that reads a run) | the launch itself started the command untraced: under `RUPPELL_FAIL_OPEN=1`, with a tool library of another build, or on a platform version nobody confirmed. `RUN/run.json` says `mode: off`. The run is not a profile | fix what the reason names (build the runtime again from the tree, or pass `--allow-untested`) and record again |
| `PATH: cannot tell its format; pass --format` | a file whose name does not say what it is | add `--format` with `ruppell`, `rocprof`, `rocpd` or `kineto` |
| `PATH: no JSON trace`, `PATH: no *kernel_trace.csv`, `PATH: no rocpd database (*.db with rocpd's views)`, `unknown format X` | `--format` names a format the path does not hold | leave `--format` out, and birdeye finds the format itself |
| `PATH: one ruppell Chrome trace at a time (it holds every rank already)` | the directory holds several traces of a kind that is read one at a time | give the one file |
| `PATH: no process ran kernels` | the records are there, but no traced process launched a GPU kernel. `check` and `census` do not refuse such a run: they say what its records lack | check that the workload ran while traced, and that the command under `ruppell run` is the one that starts the workers |
| `PATH: built in slices, which keep no report of a process, so check and census cannot read it: build it whole (ruppell db RUN --force, without --slice-dispatches or RUPPELL_DB_SLICE_DISPATCHES)` (`check`, `census`) | the run's database was built with `--slice-dispatches`: each process was analysed a slice at a time, and no slice has the process's report | build it whole, as it says, where a process's analysis fits in memory (about twice its records) |
| `PATH: record version A != B for platform P; refusing` | the records were written by another ruppell version's runtime | analyse with the version that recorded them (`RUN/run.json`, `commit`), or record again |
| `PATH: its records are in format ruppell.records/N, and this ruppell reads ruppell.records/M; analyse them with the ruppell that recorded them (the run's run.json names its commit), or record again` | the record files were written with other layouts than this ruppell reads (a newer or an older ruppell recorded them). Read with the wrong layouts they would be garbage, with no error | analyse with the ruppell at the commit `RUN/run.json` names, or record again with this one |
| `PATH: a record of FILE is N bytes there, and this ruppell reads M; analyse them with the ruppell that recorded them, or record again` | the same, found by a record's size: the tool that wrote the file and this ruppell disagree on one layout | the same; if both are the same commit, report it |
| `PATH: meta.json unreadable and the platform unknown; refusing` | that process was killed while it wrote its first records | record again; to analyse the other processes, move that process's folder out of the run |

## A part of the run

| The message | What it means | What to do |
| --- | --- | --- |
| `--window SPEC: START:END in seconds, either end may be empty (+N: from the first engine step)` | the window is not written as `START:END` | `--window +600:` (from 600 s after the load begins), `--window +600:+900`, or realtime seconds |
| `--window SPEC: 'X' is not a number of seconds`, `--window SPEC: give a start, an end or both` | the same | the same |
| `--window: no step starts in it; on that clock the source's first engine step starts at A s and its last step at B s` | the window lies outside the run. A plain number is realtime (Unix) seconds; `+N` counts from the first engine step | read A and B from the message; `+N` is the form that needs no clock |
| `--window given, but the source has no steps`, `PATH: --steps given, but the source has no steps` | the source has no steps to cut by: a rocprofv3 or PyTorch-profiler trace, or a run whose adapter was off | leave the option out, or record with the adapter on (`RUPPELL_VLLM=1`) |
| `--steps and --window: give one` | both name the part of the run | keep one |
| `--scope PATTERN: no scope matches; the source's scopes are like: A, B, C`, `--scope PATTERN: no scope matches: the source has no scopes` | the glob names no scope of the source. A whole scope must match | take a module's name from `module_by_step_kind.csv`, and end it with `*` for what is under it; a source with no scopes (another profiler's trace, a run with no adapter) has nothing to cut by |
| `--scope PATTERN: give a pattern` | the pattern is empty, or only `!` | `--scope 'model.layers.*.mlp*'`, or `--scope '!draft*'` for everything else |
| `PATH: --scope PATTERN: no activity under it`, `PATH: no activity in steps A:B under --scope PATTERN` | the scopes exist and no kernel ran under them, in the steps asked for | widen the pattern, or the window |
| `PATH: no activity in steps A:B` | no kernel ran in those step ids: they are outside the run, or between the sampled steps of a run recorded with `RUPPELL_DETAIL=K/N` | list the steps that hold kernels: `ruppell sql RUN -e "SELECT min(step), max(step), count(DISTINCT step) FROM activities WHERE step >= 0"` |
| `no rank N: ranks are [...]` | `--rank` names a rank the run does not have (a range may run past the last one) | use ranks from the list, or `--rank all`. `--rank` picks whose per-rank tables are written; the cross-rank tables cover every rank in any case |
| `--rank SPEC: a rank, a list or ranges of ranks (0 0,1 0-4 1-3,4-6), or all` | `--rank` is not a rank number, a comma list, ranges or `all` | `--rank 2`, `--rank 0,1`, `--rank 0-3`, `--rank all` |
| `no kernels` | the source, or the part of it you asked for, holds no kernel | widen the window, or see "no process ran kernels" above |

## The run database

| The message | What it means | What to do |
| --- | --- | --- |
| `ruppell's database needs duckdb and pyarrow (...); pip install duckdb pyarrow (or, in the ruppell folder: pip install -e '.[analysis]')` | `birdeye`, `db`, `sql`, `rules`, `index`, `check` and `census` run on DuckDB | install as it says. DuckDB 2.0 or later needs Python 3.11 or later |
| `PATH: another build holds LOCK (HOST pid N)` | another process is building this run's database, and this one stopped waiting | wait for that build and run the command again. A lock left by a process on another host is broken after 6 hours (`RUPPELL_DB_LOCK_S`); if you know that build is dead, remove the `.lock` directory |
| `FILE: the classes file cannot be read (...)` | `--classes FILE` or `RUPPELL_CLASSES` names a file that is not there, or cannot be opened | give the file's path; without the flag and the variable, ruppell's own rules are used |
| `FILE: not a classes file (...)` | the file is not JSON, its `format` is not `ruppell.classes/1`, it has no list `rules`, or a rule has no category, no pattern, or a pattern that is not a regular expression. The message says which | correct the file ([birdeye.md](birdeye.md), "A host's own rules") |
| `RUPPELL_DB_THREADS=X: want a number of threads, 1 or more`, `RUPPELL_DB_MEMORY=X: want a size DuckDB reads, such as 64GB` | `--threads` or `--memory` (or the variable) has a value DuckDB does not take | a whole number of threads; a size with its unit, `64GB` or `500MB` |
| `PATH: it cannot be built in slices: N kernels of one slice belong to a step of another slice (step S among them), so the slices' steps would not be the whole process's: build it whole, without --slice-dispatches` (or `N copies`) | a kernel belongs to a step by its time on the GPU, or by its launch's time on the host, and a slice holds the kernels launched between two cuts. In this process a kernel launched before a step's begin marker runs inside that step, or is launched inside its host window, across a cut: the step's slice would lack it | build the database without `--slice-dispatches` (and without `RUPPELL_DB_SLICE_DISPATCHES`), on a machine that holds a rank whole. Larger slices cut at fewer steps, and can pass |
| `PATH: a training run is not built in slices yet (its backward attribution has not been checked across slices): build it whole, without --slice-dispatches` | `ruppell db --slice-dispatches` analyses a process in slices, which is checked on served runs only | build the database without `--slice-dispatches` (and without `RUPPELL_DB_SLICE_DISPATCHES`), on a machine that holds a rank whole |
| `no rule [...]: rules are [...]`, `no threshold [...]: thresholds are [...]` | `ruppell rules` was given a name it does not have | use names from the list |
| `birdeye-compare needs at least two reports or sources`, `N tags for M inputs`, `tags repeat: [...]` | `birdeye-compare` compares two or more inputs, each with its own tag | give two inputs, and as many distinct tags |
| `connect: N sources, M names`, `connect: no source`, `connect: a schema's name is letters, digits and underscores, and begins with no digit: 'NAME'` | `ruppell sql` over several sources takes one schema name per source, and writes each name into the SQL that makes its schema | give `--names` as many names as sources, each of letters, digits and underscores, or leave it out (`s0`, `s1`, ...) |
| `ruppell sql: give the query with -e SQL or -f FILE` | `ruppell sql` got no query, or both forms | give one of the two |
| `--comm X: ruppell or tracelens` | birdeye's `--comm` chooses whose definition of communication time the tables use | give one of the two |

These lines are not refusals. The database rebuilds itself and the command goes on:

| The line | What it means |
| --- | --- |
| `ruppell db: building PATH (none yet)` | the first database command on this run builds it |
| `... (records changed)` | the run's files changed since the build |
| `... (schema changed)`, `... (ruppell's analysis code changed)` | ruppell was updated since the build |
| `... (unreadable (...))` | the file was written by another DuckDB version, or is damaged |
| `ruppell db: waiting for the build by HOST pid N` | another process is building it; this one waits |
| `ruppell db: DuckDB runs on N threads with a memory limit of X, and spills to disk beyond it. To change them: --threads N and --memory 64GB (or RUPPELL_DB_THREADS, RUPPELL_DB_MEMORY)` | what the tables are computed with: by default every core and 80% of the machine's memory. On a shared or small machine, lower them. `N threads (lowered from M: a thread for each 500 MB of the limit)`: a memory limit was given without a thread count, and DuckDB's threads each need memory of their own |
| `ruppell db: J of N workers at once (X GB of memory free, at 3 times a process's records (Y GB) a worker). To change it: --jobs N (or RUPPELL_DB_JOBS)` | the build runs fewer workers than the run has processes, so that they fit in memory. It takes longer, and is not an error |

## Recording: `ruppell run`

| The message | What it means | What to do |
| --- | --- | --- |
| `ruppell run: PATH not found; build first (runtime/build.sh)` | the runtime libraries are not built, or `--build` points elsewhere | build them (`python -m ruppell build`, which calls that script), or pass `--build` (or `RUPPELL_BUILD`) |
| ``ruppell run: PATH is not as `ruppell build` left it: FILE changed since (build.json); build it again (python -m ruppell build)`` | the build directory has a manifest, and the tool or the marker library is not the file it names: one was replaced, or rebuilt by hand, after the build (`runtime/build.sh` itself removes the manifest when it rebuilds) | build again, so that the two libraries and the manifest are one build. With `RUPPELL_FAIL_OPEN=1` the command runs untraced instead, except in witness mode |
| `ruppell run: no command given` | nothing follows `--` | `ruppell run --out RUN -- <command>` |
| `ruppell run: PATH is not this package's build: it was built from commit A and this package is commit B; build it again from this tree (runtime/build.sh)` | the tool library was built from another commit than the Python package that launches it. A library of another build can lack what the package calls, and the run would record less without saying so | build the runtime again from the tree `ruppell` runs from (or point `--build` at that tree's build). `RUPPELL_FAIL_OPEN=1` runs the command untraced instead |
| `ruppell run: PATH is not this package's build: its C API is number A and this package binds number B; ...` | the same, and the library's functions are not the ones this package calls | the same |
| `ruppell run: PATH is not this package's build: it carries no build mark, so an older ruppell built it; ...` | the library was built by ruppell 0.15.0 or earlier, which did not say what it built | the same |
| `ruppell run: rocm X.Y.Z is not a version ruppell has been run on (RANGES): a trace there is untested, and there is no terminal to confirm on; pass --allow-untested, or set RUPPELL_ALLOW_UNTESTED=1, to trace it anyway` | the platform is outside the versions ruppell has a validation run on, and the launch has nobody to ask (a job, a host's script) | pass `--allow-untested`, or set `RUPPELL_ALLOW_UNTESTED=1` in the launch's environment, to trace anyway, and check the run against an independent collector. `RUPPELL_FAIL_OPEN=1` runs the command untraced instead |
| `ruppell run: not confirmed; nothing was started` | on a terminal, the question "Trace anyway?" was answered with anything but `y` or `yes` | answer `y`, or pass `--allow-untested` (or set `RUPPELL_ALLOW_UNTESTED=1`) |
| `ruppell run: the counters asked for cannot be set up: REASON` | `RUPPELL_COUNTERS` or `RUPPELL_DEVICE_COUNTERS` names a set no architecture has, or is not of the form the reason gives | correct the value ([gray-parrot](gray-parrot/README.md)); `ruppell counters list` shows the sets |
| `ruppell run: SWITCH=VALUE: expected on, off or auto` | a workaround switch has a value it does not take | set it to `on`, `off` or `auto` ([workarounds.md](workarounds.md)) |
| `ruppell run: SWITCH=VALUE: want 1 (on) or 0 (off)` | a switch that is on only at `1` (an adapter's `RUPPELL_VLLM`, `RUPPELL_SGLANG` or `RUPPELL_DLRM`, `RUPPELL_FAIL_OPEN` or `RUPPELL_ALLOW_UNTESTED`) has a value that says neither. It would have been read as off | `1` or `0`. `true`, `yes`, `on`, `false`, `no` and `off` are taken, and the launch says how it read them |
| `ruppell run: SWITCH=VALUE: want 0 (off) or 1 (on)` | a switch that is off only at `0` (`RUPPELL_DISPATCH`, `RUPPELL_COPIES`, `RUPPELL_LAUNCH_CALLBACKS`, an adapter's `_HOOKS` or `_COMPILED` switch, `RUPPELL_SGLANG_SIGTERM_FLUSH`) has a value that says neither. It would have been read as on | the same |
| `ruppell run: RUPPELL_COLLECTIVES=VALUE: want 1 (the calls recorded), 0 (not), or time (timed, not recorded)` | the collectives switch has a value that is none of its three | one of the three |
| `ruppell run: RUPPELL_DETAIL=VALUE: want all, or K/N with 0 < K <= N (kernel detail for K of every N engine steps)` | the sampling rate is not a fraction, or asks for no step | `RUPPELL_DETAIL=5/1000`, or `all`. For no kernel records at all: `RUPPELL_DISPATCH=0` |

`ruppell env` refuses the same values, as `ruppell env: ...`.

Inside the traced program, from ruppell's Python API:

| The message | What it means | What to do |
| --- | --- | --- |
| `ruppell runtime is not loaded in this process: start it with python -m ruppell run --out DIR -- <command>` | the program called ruppell without being started under it | start it under `ruppell run` |
| `RUPPELL_MARKER_LIB is not set: start the program with python -m ruppell run` | the same | the same |
| `PATH is another build's tool library (its C API is number A, this package binds number B): build it again from this tree (runtime/build.sh)` | the process loaded a tool library whose functions are not the ones this package calls: a program started past `ruppell run`, with the library's path set by hand | build the runtime from the tree the program imports `ruppell` from |

Inside the traced server, from the adapter as it reads its switches. These are raised in the server's own
processes: look for them in the server's log, as the last line of a Python traceback:

| The message | What it means | What to do |
| --- | --- | --- |
| `RUPPELL_DETAIL=VALUE: want all, or K/N with 0 < K <= N (...)` | the sampling rate is not a fraction. `ruppell run` and `env` refuse it at the launch; this is a server whose environment was set past them | `RUPPELL_DETAIL=5/1000`, or `all` |
| `RUPPELL_DETAIL_KINDS=VALUE: unknown kind 'X'`, `RUPPELL_DETAIL_KINDS=VALUE: want kind:K/N with 0 < K <= N` | a step kind it does not know, or a rate that is not a fraction | kinds are `decode`, `prefill`, `mixed` and `empty`; `mixed,prefill` or `mixed:1/5` |
| `RUPPELL_DETAIL_SKIP=VALUE: unknown kind 'X' (want some of decode, prefill, mixed, empty, or none)` | the same, for the kinds a detail window skips | a comma list of those kinds, or `none` |

## The build and the preflight: `ruppell build`, `ruppell doctor`

`ruppell build` looks for the toolchain before it compiles, and refuses in one line that names the missing piece.

| The message | What it means | What to do |
| --- | --- | --- |
| `no ROCm with a HIP compiler found (ROCM_PATH, /opt/rocm, hipcc on PATH, rocm-sdk): set ROCM_PATH to a ROCm that has bin/hipcc` | none of the four places holds `bin/hipcc` | set `ROCM_PATH`; in an image with ROCm as Python packages, install its development packages (`rocm-sdk path --root` names the place) |
| `PATH has no profiler SDK headers (include/rocprofiler-sdk): install the profiler SDK's development package there` | the ROCm found has a compiler and no `rocprofiler-sdk` headers | install `rocprofiler-sdk`'s development package for that ROCm |
| `PATH has no profiler SDK library (lib/librocprofiler-sdk.so): install the profiler SDK there` | the headers are there and the library is not | install `rocprofiler-sdk` for that ROCm |
| `no g++ on PATH: the runtime's libraries need a C++17 compiler` | the image has no C++ compiler | install `g++` |
| `--platform X: want rocm` | another platform's name | leave `--platform` out, or give `rocm` |
| `this ruppell has no runtime sources beside it (an installed package): build from a source tree, with the tree's python directory on PYTHONPATH` | an installed ruppell carries no C++ sources | clone or unpack the same commit's tree, and run `python -m ruppell build` from it |
| `the build failed (runtime/build.sh exited N); its own lines are above` | a compiler line failed | read the compiler's error above it; no manifest is left behind |
| `the library just built is not this package's build: REASON` | the build finished, and the library's mark is not this package's (a build script from another tree) | build with the tree this package is in |
| `PATH cannot be read (REASON); build again (ruppell build)` | the build directory's `build.json` is not JSON, or has no file list | build again |

`ruppell doctor` does not refuse: it prints each check as `ok`, `warn`, `fail` or `not run`, with what to do under a
warning or a failure, and exits 1 when a check failed.

## `ruppell check`: a criterion failed

`check` exits 1, names each failed criterion and prints what to do under it (`do:`), after the reason where it
knows one (`why:`). `RUN/check.json` holds the same texts as that criterion's `action` and `status`. What each failure means is in the profiling skill's
[reference](../.claude/skills/ruppell-profile/reference.md#checks).

- **"Not run"** is a criterion that was not given its input (a witness, the client's phases). It is neither a pass
  nor a failure.
- **Records incomplete** is the one met most: a worker was killed before its last flush. Serve vLLM with
  `--shutdown-timeout 60`.
- **No worker with engine steps** on a served run usually means the framework never loaded ruppell's plugin:
  - the adapter's switch (`RUPPELL_VLLM=1`) was not in `ruppell run`'s own environment. Set after `--`, or inside
    a wrapper script, it reaches the server but `run` declares no plugin for it;
  - a host launched the server from `ruppell env` without `--plugins`, with ruppell not installed in the server's
    Python.

**When the join refuses a graph's replays** ("every replay joined or refused with a reason"), the reason is in
`check.json`, under that criterion's `refused_detail`, per graph:

| The reason | What it means | What to do |
| --- | --- | --- |
| `node not recorded at capture (captured before tracing started, or built without stream capture)` | the graph existed before ruppell saw it being captured, or was built node by node | start the server under `ruppell run`, so that capture is traced; a graph built without stream capture has no scopes to give |
| `node created outside any stream capture` | the same, for one node | the same |
| `graph node parameters changed after capture; the registry holds the captured ones` | the program updated a node of the graph after capturing it, so what was captured may not be what ran, and ruppell does not attribute it | rank those kernels by name; report it if they are a large share |
| `no replay has as many dispatches as the capture's N kernel launches`, `... and no alignment of its memory operations to blit kernels fits` | the replays run another number of kernels than the capture launched, so they cannot be matched by position | report it, with the graph's entry in `report.json`; rank those kernels by name |
| `in ORDER order, at position K the capture launched A and the replays ran B` | the counts agree, but a kernel differs at that position | the same |
| `different dispatch count`, `different kernel sequence` (counts, per graph) | some replays of a graph that joined differ from its usual one | below 1% of a graph's replays the criterion still passes; above, quote the joined share with any module table |

## Warnings

| The line | What it means | What to do |
| --- | --- | --- |
| `[WARNING] DuckDB X is older than 2.0 ...` (red on a terminal) | the tables run many times slower on DuckDB 1.x (12 minutes against 26 seconds on one 8-rank capture) | `pip install 'duckdb>=2.0'`, on Python 3.11 or later |
| `[ruppell] the profiler SDK here is A and this tool was built against B, another ABI: not tracing (build the tool where it runs)` (in the traced program's output) | the ROCm tool was built against another major version of the profiler SDK than the one this process loaded. It reads the SDK's records as the headers it was built with lay them out, so it did not register, and the process runs untraced | build the runtime in the environment the program runs in (`runtime/build.sh`) |
| `[ruppell] the profiler SDK here is A, a version ruppell has not been run on: tracing, untested (meta.json says so)` | the process is traced, on a profiler SDK ruppell has no validation run on (`TESTED` in `runtime/src/sdk_version.h`). Its `meta.json` says `sdk_tested: false` | check the run against an independent collector before using it (`ruppell witness`) |
| `[ruppell] the profiler SDK here is A and this tool was built against B: tracing; build the tool where it runs` | the tool was built in another environment than the one it traces: both versions have been run on, but not this pair | build the runtime where the program runs |
| `ruppell run: SWITCH=VALUE is read as SWITCH=1` (or `=0`) | an on/off switch was given in other words (`true`, `off`, `none`, ...). Its reader takes `1` or `0` only, so the launch rewrote it for the command | nothing, if that is what was meant |
| `ruppell run: cannot tell whether the tool library and this package are one build (the library's commit: A; this package's: B); only the number of its C API was checked` | the library or the package does not know its commit: a tree copied without `.git` and without a filled `.commit` | nothing, if the two were built together. To have it checked, copy the tree with `git archive`, or write the commit to `.commit` before building |
| `ruppell run: PATH is not this package's build: ...; RUPPELL_FAIL_OPEN=1: the command runs untraced` | the tool library is another build's, and the host asked to fail open: the command was started without the runtime, and `run.json` says `mode: off` and why (`untraced`) | build the runtime again from this tree |
| `ruppell run: rocm X.Y.Z is not a version ruppell has been run on (RANGES): a trace there is untested; tracing (--allow-untested)` (or `(RUPPELL_ALLOW_UNTESTED=1)`) | the launch went ahead on a platform version with no validation run, because the flag or the switch said so. `run.json` records it (`untested`) | check the run against an independent collector before using it (`ruppell witness`) |
| `ruppell run: rocm X.Y.Z is not a version ruppell has been run on ...; RUPPELL_FAIL_OPEN=1: the command runs untraced (--allow-untested, or RUPPELL_ALLOW_UNTESTED=1, traces it)` | the same platform, nobody to ask, and the host asked to fail open: the command was started without the runtime | pass `--allow-untested`, or set `RUPPELL_ALLOW_UNTESTED=1`, for a trace |
| `ruppell run: NAME is not a name ruppell reads (did you mean OTHER?)` | a variable with ruppell's prefix that no code reads: most often a misspelt switch, which would have left the default in force without a word | correct the name. A host's own variable under the prefix is left alone |

Every report also carries the limitations that hold for its run (`limitations` in `birdeye.json` and `REPORT.md`).
Each is explained in [limitations.md](limitations.md).
