# Running ruppell inside a host

A host is a harness that owns the traced command's launch and reads ruppell's results, such as a test
framework that starts a server, profiles it and reads the profile. It cannot wrap the server in `ruppell run`,
builds ruppell in a sandbox with no network, and must keep working when ruppell does not. This page is
what such a host relies on.

## Source and build

- **The source:** a pinned commit's tree, from git or from an archive of it (`git archive`, or the archive
  a mirror serves).
  - **The commit:** an archive's `.commit` holds the commit (`export-subst`).
  - **Changes after it:** in a tree without a `.git` of its own, `.dirty` lists the files changed since that commit,
    and ruppell then prints the commit with `+dirty`.
  - **No `.git`:** `runtime/build.sh` reads `.commit` when the tree is not a git checkout of its own. A tree
    copied inside another repository no longer records that repository's HEAD.
- **The build:** `RUPPELL_BUILD_PROBES=0 bash runtime/build.sh` builds the two libraries a run needs and
  skips the test programs (`graph_probe`).
  - **Its time:** it prints `done in Ns` at the end.
  - **Its outputs:** it writes `COMMIT`, `PLATFORM`, `ARCH` and `DIGESTS` beside the libraries.
- **Or `python -m ruppell build --no-probes`,** which calls that script after it has found the toolchain:
  - **A missing piece is refused in one line** that names it (the HIP compiler, the profiler SDK's headers,
    a C++ compiler), with exit status 2, before anything is compiled.
  - **It writes `build.json`** beside the libraries (`ruppell.build/1`): the version, the commit, the number of
    the tool library's C API, the platform, the GPU architecture, the toolchain's versions, and each file with
    its SHA-256. `--json` prints it.
  - **`ruppell run` and `ruppell env` hold the two libraries against it,** and refuse a directory changed since
    the build. A directory built by the script alone has no manifest, and is not held to one: the script
    removes a manifest it finds, since it replaces the files the manifest names.
- **The preflight:** `python -m ruppell doctor --build DIR --json`, in the image the server will run in, before
  the server is started.
  - **What it does:** the launch's own checks (the build, the platform's versions, the switches, the
    workarounds), what the frameworks and the analysis have, and a short traced program with a graph replay
    (`graph_probe`, so build with the probes for it; with torch, a PyTorch graph too). A few seconds on one GPU.
  - **What it answers:** exit status 0, or 1 when a check failed. Each check has `id`, `result` (`ok`, `warn`,
    `fail`, `not run`), `found` and `action`; the whole is `ruppell.doctor/1`, with `ok` at the top, also written
    to `--out`'s `doctor.json`. `id` and `action` are `check.json`'s names; `result` is one of the four words,
    where `check.json`'s `status` is a sentence.
  - **Not on the stable list yet:** the checks' names may still change.

## The launch

```bash
RUPPELL_SGLANG=1 RUPPELL_DETAIL=5/1000 python -m ruppell env --out RUN --plugins -- <the server's command>
```

**What it does:** everything `ruppell run` does before it launches, and nothing more:
- it writes `RUN/run.json`, which records the command, `launched_by`, the versions, every workaround's
  decision, and `supported`;
- it prints JSON:
  - `set`: every variable to add or change in the server's environment;
  - `unset`: the variables to remove;
  - `plugin_site`;
  - `supported`.

**How it stays the same as `run`:** the two share their code. `tests/test_env_offline.py` compares the
environment `run` gives a command with the one `env` describes, variable for variable.

**What to know:**
- **The adapter's switch belongs in `env`'s own environment** (`RUPPELL_SGLANG=1`, `RUPPELL_VLLM=1`), with
  the image's `ROCM_PATH`.
  - **Its value is checked there,** as every on/off switch's is: `RUPPELL_SGLANG=true` comes back in `set`
    as `1`, the only value the adapter takes, and a value that says neither on nor off is refused (exit 2,
    one line). Give the server `set`'s values, not the ones `env` was given.
  - **Why:** the decisions read them. On ROCm 7.2.4, for one, HIP graph packet capture is turned off under
    the SGLang adapter only (`docs/workarounds.md`).
- **`--plugins`** declares ruppell's framework plugins (entry points `sglang.srt.plugins`,
  `vllm.general_plugins`) in `RUN/site`, last on `PYTHONPATH`. Each plugin does nothing unless its
  adapter's switch is on.
  - **`ruppell run` declares them by itself** when an adapter's switch is in its environment. `env` does so
    only with `--plugins`: a host may have ruppell installed in the server's Python, or declare the plugins
    its own way. Declared twice, a plugin still registers once.
- **`RUPPELL_TORCH_PROFILER=1`: the server's own profile control drives ruppell.** The adapters put a class of their own
  in the place of `torch.profiler.profile`, which vLLM and SGLang make when their window opens.
  - **What a host does:** what it does for a PyTorch profile: `--profiler-config.*` or `/start_profile`'s body, then the
    trace files where the server was told to put them, one a rank. They are written before the server goes on.
  - **What is recorded:** the start-up, then only the window's steps. A step that did not begin and end in the window is
    left out: under SGLang, the one in whose launch a `start_step` window opens.
  - **SGLang's `--enable-profile-cuda-graph` must be off:** it runs the PyTorch profiler over the captures.
  - **An adapter that does not match the framework** ends the process with a line that says why, and leaves
    `adapter_not_active-<host>-<pid>.json` in the run directory. So does vLLM's v1 model runner, which has no hooks.
- **The start-up hook** (`python/ruppell/_rocm_early`, first on `PYTHONPATH` on ROCm) chains to the next
  `sitecustomize` after its own place, under that name. A host's own hook may stand before or after it, and each runs once.
- **Stop the server with SIGTERM.** The SGLang adapter flushes its records in
  `Scheduler.release_host_resources`, which SGLang reaches on SIGTERM to the server.
  - **A SIGTERM to the whole process group** also signals each scheduler, which SGLang leaves no handler
    for: it died before that exit, and its records read incomplete.
    - **Now:** each traced scheduler handles its own SIGTERM. It does the same last flush, marked
      complete, then takes the signal's own action (`RUPPELL_SGLANG_SIGTERM_FLUSH`, on by default).
  - **A killed worker** (SIGKILL) loses what it recorded after its last flush (every 5 s). The census
    lists it in `incomplete_processes`.
  - **PyTorch's profiler in the same process** is not verified yet.

## Failing safe

- **`supported`:** `true` when the platform is one ruppell has been run on (`versions.RUN_ON`: ROCm 7.0.2
  to 7.2.4, 10.0.0 and 10.1.0 on MI300X, MI350X and MI355X), `false` outside it, and `null` when the
  version is not known before launch.
  - **`supported.run_on`** names the ranges (`ranges`, each with `from` and `to`, ends included) and the
    releases run inside them. Nothing later than 10.1.0 in ROCm 10 has been run, nor a release between the two.
  - **Outside it, somebody confirms before anything is traced.** `ruppell run` and `ruppell env` always say
    that the version is one ruppell has not been run on. On a terminal they ask, and wait for the answer.
    - **`--allow-untested`, or `RUPPELL_ALLOW_UNTESTED=1` in the launch's environment,** skips the
      question: a host that launches from a job gives one of them when it wants the trace anyway.
      `run.json` then carries `untested` (`version`, and `confirmed`: the flag, the switch, or at the
      terminal).
    - **With no terminal and neither** the launch refuses in one line that names both, with exit status 2,
      and starts nothing.
    - **With `RUPPELL_FAIL_OPEN=1`** and nobody to ask, the command is started without the runtime: it
      runs untraced, and `run.json` says `mode: off` and why.
  - **Inside the process** the tool holds the profiler SDK it runs under against the one it was built
    against: under another major version it does not register; under a minor ruppell has not been run on
    it traces, and `meta.json` says `sdk_tested: false`.
  - **Also printed by** `ruppell workarounds --json`.
- **`RUPPELL_FAIL_OPEN=1`:** an adapter that finds no runtime loaded (no tool, or one that fails to load)
  runs its process untraced instead of failing it.
- **A tool library of another build is refused at the launch.** `ruppell run` and `ruppell env` read what the
  library says it is (the number of its C API, and the commit it was built from) and hold it against the
  package's own. They refuse another build's library in one line, with exit status 2, before anything starts
  ([refusals.md](refusals.md)). So build the runtime from the tree `ruppell` runs from, every time that tree
  changes.
  - **With `RUPPELL_FAIL_OPEN=1`** the launch does not refuse: the command gets no runtime and runs untraced,
    and `run.json` says `mode: off` with the reason in `untraced`.
  - **`run.json` records the library's build** as `tool_build` (`abi`, `version`, `commit`), beside the
    package's `commit`.
  - **What you see:** `ruppell.init` returns `off`, says so once on stderr, and every API call does
    nothing.
  - **The default refuses,** so a traced run never silently turns untraced. Use it only where a host's
    own record says the attempt ran untraced.
- **An adapter that does not attach** (the framework moved a method it wraps) does not fail the server, with or
  without that switch, unless the server's own profile control drives ruppell (`RUPPELL_TORCH_PROFILER=1`, above):
  then it ends the process, as nobody would take the profile.
  - **What you see:** a line with `NOT active` in the process's stderr, naming the method and what differs.
  - **What it does:** the process runs with no steps and no scopes, and with its kernel records switched off,
    so it does not pay for records no analysis can use. The runtime's API calls are still recorded.
  - **What the run says:** a file `adapter_not_active-<host>-<pid>.json` in the run directory, and
    `ruppell check` fails "adapters attached" with the process and what differs.

## Results

```bash
python -m ruppell check RUN --expect-ranks <TP>    # [--phase NAME=START:END ...] [--aiperf F] [--birdeye]
```

**What it writes:**
- `RUN/report.json`: the validation report `ruppell export` writes, built without the Chrome trace;
- `RUN/census_summary.json`: computed when missing, or again with `--phase` or `--aiperf F`, whose phases
  it is computed over;
  - **F:** `{"phases": {NAME: [START, END] or [[START, END], ...]}, "in_flight_time_weighted": {NAME: X}}`,
    written by the client's side: `tests/sgl/bench_phases.py` writes it from SGLang's client's results.
  - **The load and coverage criteria** read its `aiperf_profiling` phase. A phase of several intervals
    (one per replay) leaves the time between them out of the census's running count.
  - **`"itl_median_ms": {NAME: X}`** is optional: the client's median inter-token latency over the phase, in
    ms. With it, the phase's token cadence is held to it, within 10%: the median, over every step that
    decodes (kind decode or mixed), traced or not, of the time from the step's begin on the host to the
    next engine step's begin, each step counted once per request it ran (the client's median is over
    tokens). Not run where a decode step is not one token a request (speculative decoding). The
    criterion's value has the traced and the untraced steps' medians apart, for the cadence and for a
    decode step's own period: what tracing costs a step in that phase; and the cadence with each step
    counted once, which differs where the batch changed inside the phase.
- `RUN/check.json`: every criterion (joins, coverage, steps, schema, dropped records, load, and, when given,
  the witness comparison, greedy outputs, the program check and the client's phases) with its value and
  pass, fail or "not run", and `ok`.
  - **One criterion warns and does not fail:** `traced steps: ...`, on a run recorded with detail sampling
    where a step kind is 5% or more of the engine's time and has fewer than three steps with kernels. Every
    table of such a run ranks the other kinds alone. It reads `pass: null` with `warning: true`, a `status`
    naming the kind and its share, and an `action`; `ok` and the exit status do not change.
  - **`token cadence (a decoding step's begin to the next step's) vs the client's median inter-token
    latency, profiling phase`** fails where the two are more than 10% apart. It is the cadence, not a step's
    own period, because an adapter's step may end before the scheduler's turn: on vLLM a decode step is a
    third to a half of the time between tokens, on SGLang nearly all of it, and the cadence is the client's
    figure within 0.5% on both.

It prints a short summary, with what to do under each failed criterion and under each one that warns
(`warning:`, `why:`, `do:`), and exits 0 only when every evaluated criterion passes. The criteria are in
`ruppell.validate.run_check`.

**Exit status, for every analysis command:**
- **0:** done.
- **1:** the run or the comparison is bad: `check` found a failed criterion, `witness` a mismatch, or
  `report counters` a run with no counters. What is wrong is in the command's output.
- **2:** the command refused, in one line on stderr: `ruppell <command>: <message>`. [refusals.md](refusals.md)
  lists the messages. In 0.14.2 and earlier a refusal was a traceback with exit status 1.
- **70:** the command crashed: an error nobody foresaw, with a traceback on stderr and a last line
  `ruppell <command>: an error nobody foresaw ...`. It is ruppell's fault, not the run's: report it. In 0.15.0
  and earlier a crash exited 1, as a failed check does.
- **`ruppell run`** refuses with 2 as the others do, before it starts its command; once the command is
  started, it returns the command's own status.

**The analyses carry the check.** `ruppell birdeye`, `ruppell rules` and `ruppell sql` on a run first get its
check: `RUN/check.json` when `ruppell check` wrote one, else the criteria the records decide alone, computed
from the run database with nothing written. So a host that did not run `ruppell check` still finds the verdict
beside the tables, as `birdeye.json`'s `check`:

- `check.of`: `the whole run`, whatever window, steps or scope the report is cut to;
- `check.ok`: `true`, `false`, or `null` for a run that could not be checked (`check.status` says why: a
  database built in slices, or an error of the check itself, which never ends the analysis);
- `check.from`: `check.json`, with `check.written` (the file's time) and `check.inputs` (`expect_ranks`, and
  the input files `given`, such as `aiperf`); or `the run database`, with no input, so the criteria that need
  one were not run;
- `check.passed` and `check.not_run`, counts; `check.failed[]` and `check.warnings[]`, each criterion by its
  `id`, its `name`, its `process` when it is a process's own, and its `status` where the check knows a reason.

`REPORT.md` has it as one line under the title, which begins `Check of the whole run:`; `ruppell birdeye`
prints the key with the rest; `ruppell rules` has it as `check` in its JSON and as the first line of its text;
`ruppell sql` prints its result as before and says one line on stderr, tagged `[WARNING]`, when the check
failed; a warning is in the report and the rules only. `--no-check` on the three leaves it out, and a trace
of another profiler has none. `check.json` is looked for in `RUN`: one written elsewhere (`ruppell check -o`)
is not found.

**Their exit status does not change:** an analysis of a run whose check failed exits 0. What to do with such
a run is the host's decision; `ruppell check RUN` says why each criterion failed and what to do.

### One file of facts: `profile.json`

`ruppell birdeye` writes it beside `REPORT.md` and `birdeye.json`: the report's facts as keys, for a reader
that is a program (a gate, a map generator, an agent). Every number in it is written by code from a table or
a key of the report; `tables` names the CSV behind each part. It follows the report's cut (`--window`,
`--steps`, `--rank`, `--scope`), and says what the cut is. **A part that does not apply is absent, not empty.**

| Part | What it holds | From |
| --- | --- | --- |
| `recorded` | how the run was recorded: the commit, the mode, the platform, its versions and `supported`, the counters' switches, `detail_rule` (the detail rule the rank's adapter applied: `detail`, `covers`, `kinds`, `skip`; absent for a run recorded before the key), whether kernels were recorded for a sample of the steps, the steps recorded and traced | `run.json`, the report's summary |
| `check` | the run's check, of the whole run | as `birdeye.json` carries it |
| `window` | `cut`: whether the report is cut; then `by` (`window` or `steps`), the first and last step, and for a window its seconds after the first engine step and the steps that start in it | `birdeye.json`'s `window` |
| `scope` | on a report cut with `--scope`: the pattern and what it matched. Every share and kernel below is then of the kernels under those scopes, not of the run, and there are no `findings` | `birdeye.json`'s `scope` |
| `steps` | by step kind, of the report's rank, every step traced or not: `recorded`, `traced`, `with_kernels`, the share of the host's time, the mean requests and rows of every step beside the traced ones' | `step_coverage.csv` |
| `traced_steps` | by step kind, the traced steps: how many, their median period, the share of it the GPU was busy | `steps.csv` |
| `load` | `running_requests_time_weighted`: the requests in flight over the report's steps, a step's count held until the next engine step begins, as the census counts; `requests_held_time_weighted` where the adapter records the requests held. `check`: the load criterion's comparison with the client's count, when `ruppell check` was given the client's file | the run database; `check.json` |
| `shares` | GPU kernel time in percent, each step kind weighted to every step it stands for: `by_step_kind`, and `by_category`, `by_op`, `by_module`, each `{"unit": "percent", "shares": {name: share}}` summing to 100 over every step kind | the tables by step kind |
| `kernels` | the 30 largest by weighted time, and every one at 1% or more of its step kind: the kernel, its category and step kind, its weighted time, its share of all and of its step kind, its calls and time a step, and `op`, the op most of its time in the step kind runs under (absent where the table names none) | `kernel_by_step_kind.csv` |
| `collectives` | each collective aligned across ranks: its count, its time in transfer, the share waiting | `coll_analysis.csv` |
| `timeline` | the GPU's time over the report's engine steps: busy, idle, and communication or copies not under computation, in percent | the report's summary |
| `ranks_spread` | by category, the lowest and the highest rank's time and the spread | `category_by_rank.csv` |
| `attribution` | the rank's share of work GPU time attributed to a scope; the decode coverage and granularity values when the check has them | `birdeye.json`'s coverage; `check.json` |
| `tracing_cost` | on a sampled run, what tracing costs a step: the traced steps' period beside the untraced ones' | the report's summary |
| `findings` | each rule by its `id`, whether it `fired`, and why it was `skipped` when it was. Absent when the rules did not run | `rules.json` |
| `limitations` | the report's limitations, by `id` | `birdeye.json` |

- **`shares.by_op` is the map to give a generator of directions:** an op's name says what it is. A category
  (`comm`, `other`) or a wrapper module may not.
- **`load` is not a steady-state verdict.** It is this traced run's count. Whether the window is at steady
  state takes the in-flight count of an untraced run, which a host has and ruppell has not.
- **A rule that was skipped** is neither fired nor passed.
- **A fault in making the file is not the report's:** the file then holds `error`, a line on stderr says so,
  and the report stands.

**Each JSON file says what it is,** under a top-level key `file_format`, so that a host can tell one ruppell's
files from another's without knowing its version (`ruppell.formats`):

| File | `file_format` |
| --- | --- |
| `check.json` | `ruppell.check/1` |
| `report.json` | `ruppell.report/1` |
| `census_summary.json` | `ruppell.census-summary/1`; its `files` names the two written beside it: `census.jsonl` (`ruppell.census/1`) and `census_scopes.npz` (`ruppell.census-scopes/1`) |
| `run.json` | `ruppell.run/1` |
| `birdeye.json` | `ruppell.birdeye/1` |
| `profile.json` | `ruppell.profile/1` |

- **The number moves** when a field listed below as stable goes away or changes its meaning, and for nothing
  else. A key that is added leaves it as it is: read the keys you know, and ignore the others.
- **A file without the key** was written by 0.15.0 or earlier.
- **`format` and `schema` mean other things:** `birdeye.json`'s `format` is the source's (`ruppell`, `kineto`),
  and `report.json`'s `schema` is the workload schema's check.

**`ruppell version --json` says what this ruppell writes,** in one call and with no run at hand: `version`,
`commit`, `file_formats` (the table above, by file name), `database_schema` (the run database's schema number),
`record_format` (the record files' format, which a process's `meta.json` carries), `record_version` (the
records' version) and `tool_abi` (the number of the tool library's C API, which the
launch holds a built library to). `ruppell version` alone prints one line.

**Each criterion of `check.json` has an id,** `criteria.<name>.id`: a short fixed word, where `<name>` is prose
that carries a threshold and, for a process's own criterion, begins with the process's label. A process's own
criterion also has `criteria.<name>.process`, the label. `<name>` stays the key, as it was. An id is never given
another meaning; it is found once in a run, or once in each process:

| Of the run | Of each process |
| --- | --- |
| `workers`, `adapters_attached`, `merge`, `schema`, `census`, `decode_coverage`, `decode_granularity`, `traced_steps` (warns), `load`, `token_cadence`, `witness`, `greedy_outputs`, `first_token_logprobs`, `gpu_program` | `replays_joined`, `registry`, `graph_keys`, `attributed_share`, `attributed_by`, `kernels_in_one_step`, `side_stream_kernels`, `startup_steps`, `kernels_before_first_step`, `dropped_records`, `records_complete`, `buffer`, `top_unattributed` |

## The stable list

What a host may read and pass. It is kept as data in `ruppell.contract`, and
`tests/test_hosts_contract_offline.py` holds the files, the views, the tables, the commands and this page to
it: a rename or a removal fails that test before it reaches a host.

- **Stable means:** a name listed here does not go away and does not change its meaning without a notice to
  hosts, and for a file's field a new number in the file's `file_format`. Anything may be added beside it.
- **Everything else** in these files, tables and commands may change between versions.

**Fields.** `<name>`, `<label>` and `<phase>` stand for any key (a criterion's name, a process's label, a
client phase), and `[]` for each element of a list:

| File | Always there | There when it has something to say |
| --- | --- | --- |
| `check.json` | `file_format`, `ok`, `criteria.<name>.pass` (`true`, `false`, `null` for not run), `criteria.<name>.value`, `criteria.<name>.id` | `criteria.<name>.process` (on a process's own criterion), `criteria.<name>.status` (the reason, where the check knows one: why a criterion was not run, or why it failed, such as `no aiperf_profiling phase in the client file`), `criteria.<name>.action` (what to do, on a failed criterion and on one that warns), `criteria.<name>.warning` (`true` on a criterion that found something and does not fail the check) |
| `report.json` | `file_format`, `processes[].label`, `processes[].context` (what the adapter recorded of the run), `merge.merge_ok`, `schema.ok`, `adapters_not_active` | |
| `census_summary.json` | `file_format`, `files`, `incomplete_processes`, `processes.<label>.engine_steps`, `processes.<label>.records_complete` | With client phases (`--phase`, `--aiperf`), the load and the decode shares of each: `processes.<label>.by_client_phase.<phase>.mean_running_requests_time_weighted`, `processes.<label>.by_client_phase.<phase>.decode_steps`, `processes.<label>.by_client_phase.<phase>.decode_attributed_share`, `processes.<label>.by_client_phase.<phase>.decode_module_share` |
| `census.jsonl` (one line per step and process) | `process`, `step`, `fields.kind`, `fields.phase`, `kernel_ns`, `attributed_ns`, `by_op_ns` | |
| `run.json` | `file_format`, `commit`, `tool_build`, `mode`, `versions`, `workarounds`, `supported` | `launched_by` (a launch by `ruppell env`), `untested` (a version ruppell has not been run on, and who confirmed), `untraced` (why the command runs without the runtime) |
| `birdeye.json` | `file_format`, `summary`, `coverage`, `limitations`, `notes_per_sheet` | On a report cut with `--window`, also in the JSON `ruppell birdeye` prints: `window.from_first_step_s`, `window.steps_in_window`, `window.steps` (the first and the last step id). On a ruppell run's report, unless `--no-check`, and printed too: `check.of`, `check.ok`, `check.from`, `check.failed[].id`, `check.warnings[].id` |
| `profile.json` | `file_format`, `source`, `rank`, `ranks`, `window.cut` | Each part when it applies ([below](#one-file-of-facts-profilejson)): `window.steps`, `window.from_first_step_s`, `window.steps_in_window`; `check.ok`; `recorded.detail_rule`; `steps.by_kind.<kind>.recorded`, `steps.by_kind.<kind>.traced`, `steps.by_kind.<kind>.with_kernels`; `load.running_requests_time_weighted`; `shares.unit`, `shares.by_step_kind`, `shares.by_op.unit`, `shares.by_op.shares`, `shares.by_category.shares`, `shares.by_module.shares`; `kernels[].kernel`, `kernels[].step_kind`, `kernels[].weighted_ms`, `kernels[].pct`, `kernels[].pct_of_step_kind`, `kernels[].op`; `findings[].id`, `findings[].fired` |

**File names.** In the run directory after `ruppell check`: `check.json`, `report.json`,
`census_summary.json`, `census.jsonl`. In a birdeye directory: `REPORT.md`, `birdeye.json`, `profile.json`,
`category_by_step_kind.csv`, `kernel_by_step_kind.csv`. `REPORT.md` is for people: none of its sentences is
held.

**The summary `ruppell check` prints.** Its first line begins `ruppell check:`, with the verdict and the
counts. Under it, each criterion that failed begins `failed:` and each one that warns `warning:`, after two
spaces; under each of those, after four spaces, `why:` (its status, where there is one) and `do:` (its
action). The last line is the path of `check.json`.

**Views of `ruppell sql`,** with the columns a host may name ([run-db.md](run-db.md) has every view and
column):

| View | Columns |
| --- | --- |
| `steps` | `rank`, `step`, `kind` |
| `all_steps` | `rank`, `step`, `kind`, `traced` |
| `kernels` | `rank`, `step`, `dur_ns`, `short_name`, `op`, `scope`, `category` |

**Commands and their options:**

| Command | Options |
| --- | --- |
| `ruppell run` | `--out` |
| `ruppell env` | `--out`, `--plugins` |
| `ruppell db` | `--jobs` |
| `ruppell check` | `--expect-ranks`, `--aiperf`, `--phase`, `--jobs` |
| `ruppell census` | `--phase`, `--jobs` |
| `ruppell birdeye` | `--window`, `--steps`, `--rank`, `--out`, `--no-check` |
| `ruppell sql` | `-e`, `--steps`, `--max-rows`, `--out-format`, `--no-check` |
| `ruppell tracelens` | `--steps`, `-o` |
| `ruppell version` | `--json` |

**Tables of birdeye.** Each is `<name>.csv` in a birdeye directory, written when the run has what it is about
(no `coll_analysis` without collectives). A host and its agents may read these by their columns, as
`ruppell.contract.TABLES` lists them: a table may gain columns, and none of the listed ones is renamed or
removed. [birdeye.md](birdeye.md) says what each column means.

| Tables | |
| --- | --- |
| Of one rank | `kernel_summary`, `ops_summary`, `GEMM` |
| By step kind, weighted to every step | `category_by_step_kind`, `kernel_by_step_kind`, `module_by_step_kind`, `op_by_step_kind`; each has `steps` and `steps traced`, and `kernel_by_step_kind` has `op`, the op most of a kernel's time runs under |
| Of every rank | `steps`, `coll_analysis`, `category_by_rank`, `kernel_by_rank` |

## What left, and what replaces it

Nothing on the stable list has left. What hosts' scripts called before there was a list:

| Left | In | Use instead |
| --- | --- | --- |
| `tests/m2/check_m2.py` | 0.13.0 | `ruppell check RUN --expect-ranks N`: the run's criteria in `check.json`, a summary, and an exit status |
| `tests/m3/profile_report.py` | 0.13.0 | `ruppell birdeye RUN`: the tables as CSV files, `REPORT.md` and `birdeye.json`. Its `--split N` is `--window +N:` (0.14.1). On a large capture run `ruppell db RUN` first |

Two exit statuses changed their meaning (Results, above): a refusal exits 2 since 0.14.3, and a crash 70
since 0.20.0. Each was 1 before.

From here on, a removal from the stable list comes with a notice to hosts, and is added to this table with
what replaces it.
