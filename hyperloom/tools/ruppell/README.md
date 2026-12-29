# ruppell

See executions through a Rüppell's vulture's eyes.

ruppell is a GPU tracer for programs that run their hot path as captured graphs, such as
LLM serving. It attributes every kernel, eager or replayed from a graph, to the code scope
that launched it (module path, op, shape). It assigns each kernel to a step defined on the
GPU timeline, and checks its own numbers against an independent collector.

**[Quickstart](QUICKSTART.md)** · **[Features, limitations and what it is built on](docs/features.md)** ·
**[Full documentation](docs/README.md)**

## Why ruppell

LLM serving, and more and more training, runs its hot path as captured graphs. A decode step is a
few graph launches, and the GPU runs work the CPU enqueued long before. The usual profilers anchor
on the CPU, so on these workloads they mislead:
- **The code is lost.** A replayed kernel carries only the graph launch's correlation id, so the
  module, op and shape that produced it are gone.
- **Steps miss their work.** A step is a CPU range, and its GPU work outlives it.
- **Windows mislead.** A short window samples a load it may not represent.

On DeepSeek V4.1 Flash on MI355X, none of 10,874 indexer kernels fell inside the GPU spans of their
`ProfilerStep#`, and shapes survived for only 9.2–19.8% of GEMM calls
([`docs/background.md`](docs/background.md)).

ruppell records where the answers are:
- it joins every replayed kernel to the launch that captured it;
- it defines steps on the GPU with marker kernels;
- it traces the whole run, sampling kernel detail when it serves;
- it checks its records against the vendor's collector before a number is used.

## Use cases

| You want to know | ruppell gives | Start with |
| --- | --- | --- |
| Where a serving step's GPU time goes, by layer and op, when decode runs as graph replays | every kernel, replayed or eager, under its module path, op and shape | `ruppell birdeye`; `ruppell census` for each step's load |
| How long steps take on the GPU, and where the GPU idles inside them | steps between marker kernels on the GPU timeline, with the scheduler's state per step | `ruppell census`; the viewer's Steps and Findings |
| Which rank the others wait for in a collective | each collective's operation, size and group; one step aligned across ranks | the viewer's Ranks, step by step. birdeye's `coll_analysis` says how much the ranks wait, not which one |
| Whether a change helped, by kind of step | two runs side by side | `ruppell view --compare`, `ruppell birdeye-compare` |
| An analysis for production: performance models, rooflines, ranked bottlenecks | the run in the format TraceLens reads, every kernel under a `cpu_op` named by its scope | `ruppell tracelens`, then TraceLens (recommended) |
| Whether the profiler's numbers can be trusted | a dispatch-by-dispatch comparison with `rocprofv3`, in the same process | `ruppell witness` |
| How a training step decomposes, backward included | scopes on forward and backward kernels (DLRMv4 on TorchRec) | the DLRM adapter ([`docs/adapting-frameworks.md`](docs/adapting-frameworks.md)) |
| Why a kernel is slow | hardware counters per kernel | gray-parrot (`RUPPELL_COUNTERS`); the defaults under [Switches](#switches) |
| Anything else about a run | the whole run as DuckDB tables | `ruppell sql`, `ruppell rules` |
| Only part of a run (the steady state after a load ramp), or a capture of tens of GB | every table cut to a time window; an analysis whose memory is a rank's, not the run's | `ruppell birdeye --window +600:`; [`docs/analysing-a-run.md`](docs/analysing-a-run.md) |
| To leave notes on a run for the people who open it next | markers on the timeline, kept in the run directory | **M** in `ruppell view`; its Markers tab |
| To ask about a run in plain words, beside its timeline | a Claude agent that reads the viewer's data on your Anthropic key; what it reads goes to Anthropic | `ruppell view --agent` (the `agent` extra), **Q** |

## Architecture

![ruppell's architecture: in each traced process, the tool records through the ROCm profiler SDK, the Python API pushes scopes, and a marker kernel marks steps; afterwards the analysis joins every process's records into its outputs](docs/architecture.svg)

- **The tool library** (`runtime/src/tool.cpp`) records, through a lossless
  buffer:
  - every kernel dispatch and runtime API call;
  - the graph lifecycle: capture, instantiate, launch, and every launch made while capturing;
  - kernel names.

  It writes compact binary records and serializes nothing in the traced process. Details:
  [`runtime/README.md`](runtime/README.md).
- **The marker library** (`runtime/src/marker.hip`) holds the step marker kernel.
- **The Python API** (`python/ruppell/api.py`) is how a program or a framework adapter says
  what is running: it pushes scopes, names graph captures and launches step markers.
- **The analysis** (`python/ruppell/engine.py`, its parts in `python/ruppell/analysis/`) joins the records of
  every process and checks them across ranks.

### How a kernel gets its scope and its step

| Kernel | How it is attributed |
| --- | --- |
| Launched eagerly | The scope active on the launching thread is pushed as the external correlation id, which the collector stamps on the dispatch. |
| Replayed from a graph | Capture runs the program's Python, so every launch made while capturing is recorded with its scope. A replay's dispatches are joined to those launches by position. The positions follow the order the runtime enqueues the graph in: the capture's on one stream, and across streams depth-first (a whole branch before the next) or, under HIP's classic executor, level by level, rebuilt from the streams and events recorded during capture. Each replayed kernel is checked against its captured launch by name, and a graph whose replays fit no order is refused, with the reason. |
| Any | A step is the GPU time between two marker kernels (`step_begin`, `step_end`) on the program's stream. Kernels are assigned by GPU timestamps, so a CPU running ahead does not matter. |

### Three layers

| Layer | Where | Written once per |
| --- | --- | --- |
| Runtime | `runtime/`, `python/ruppell/` | platform (ROCm) |
| Framework adapter | `python/ruppell/torch_hooks.py`, `python/ruppell/adapters/<framework>/` | framework (plain PyTorch, vLLM, DLRM) |
| Workload schema | [`python/ruppell/schemas/`](python/ruppell/schemas/README.md) | workload type (serving, training) |

ruppell builds on the platform's documented tracing interface and does not reimplement how
timestamps come off the GPU. Design of record: [`docs/design.md`](docs/design.md).

## How it compares

| | ruppell | PyTorch profiler | `rocprofv3` |
| --- | --- | --- | --- |
| A kernel replayed from a graph | its module path, op and shape, checked against its capture; refused on a mismatch | no op: only the graph launch | the graph launch and the node's ordinal in it (SDK `develop`), no capture-time scope |
| Steps | GPU time between marker kernels | `ProfilerStep#`, a CPU range | ROCTX ranges, CPU-timed |
| A whole serving run | yes, with kernel detail on sampled steps | short windows | whole run, or regions between `roctxProfilerPause` and `Resume` |
| Checks itself against another collector | yes (`ruppell witness`) | no | no |
| Hardware counters | opt-in: per kernel, not yet on a served model | not on ROCm | per kernel |
| CPU side | scopes, aten ops (opt-in), API calls | ops, shapes, Python stacks, memory | HIP, HSA and other API calls |
| Viewer | whole run, across ranks and runs | Perfetto (Chrome trace) | Perfetto |

As of 2026-10, from ruppell's measurements and the tools' documentation:
- **The PyTorch profiler:** [`docs/background.md`](docs/background.md).
- **rocprofiler-sdk:** [`docs/upstream.md`](docs/upstream.md).
- **TraceLens:** the analysis we recommend in production. It reads PyTorch profiler traces, and
  ruppell exports to it
  ([`docs/related-tools.md`](docs/related-tools.md)).

## Platforms

| | ROCm |
| --- | --- |
| Records through | ROCm profiler SDK |
| Tested on | MI300X, MI350X, MI355X; ROCm 7.0.2 to 7.2.4, 10.0.0 and 10.1.0 |
| Outside it | the launch says so and asks first (`--allow-untested` or `RUPPELL_ALLOW_UNTESTED=1` skips the question); the tool does not register under another major version of the SDK |
| Independent check | `rocprofv3`, in the same process |

Workloads traced so far:
- plain PyTorch with captured graphs;
- vLLM serving through its v2 model runner (DeepSeek V4.1 Flash at TP4, Qwen3);
- DLRMv4 training on TorchRec.

What was run: `RUN_ON` in `python/ruppell/versions.py`.

## Switches

Every switch is an environment variable, set where `ruppell run` starts so that `run` and the traced command
both see it (`RUPPELL_VLLM=1 python -m ruppell run --out RUN -- vllm serve ...`), except the analysis ones, which
are read where the records are read. Unset means the default below,
as the code applies it. `ruppell run` and `ruppell env` check the values before anything starts: an on/off
switch given in other words (`true`, `off`) is rewritten to the `1` or `0` its reader takes, with a line that
says so; a value its reader would misread is refused; and a `RUPPELL_` name nothing reads is named, with
the nearest one that is ([`docs/refusals.md`](docs/refusals.md)). `python -m ruppell workarounds` prints what the workaround switches decide here, and each
run's `run.json` records it.

**Tracing detail and output**

| Switch | Default | What it does |
| --- | --- | --- |
| `RUPPELL_DETAIL` | `all` | `K/N`: kernel, copy and CPU-op records for K of every N engine steps, so a server runs near its untraced operating point; for serving, `5/1000` (`ruppell run` says so when a serving adapter runs at full detail). Each window of N step ids gets its first K steps that `RUPPELL_DETAIL_SKIP` does not skip. Startup, capture and warmup are always traced ([`docs/limitations.md`](docs/limitations.md)) |
| `RUPPELL_DETAIL_SKIP` | `prefill,mixed,empty` | Step kinds a detail window never lands on. Prefill and mixed steps carry first tokens; detail costs such a step about +9 ms of host time (Qwen3-8B, MI350X), and every request queued behind it waits that long too. `none`: windows by step id alone, `id mod N < K`, as before 0.12.3 |
| `RUPPELL_DETAIL_KINDS` | none | Per step kind, a detail rate of its own on top of `RUPPELL_DETAIL`'s sample (`mixed`, `prefill:1/2`); only with `RUPPELL_DETAIL=K/N` |
| `RUPPELL_TORCH_PROFILER` | off | `1`: vLLM's and SGLang's own profile control (`/start_profile`, their step window) decides which engine steps are recorded, and the trace they write is ruppell's, in the PyTorch profiler's form; the PyTorch profiler does not run. Startup is always recorded; `RUPPELL_DETAIL` and `RUPPELL_DETAIL_KINDS` sample the window's steps. A server whose methods the adapter does not match ends at start-up ([`docs/hosts.md`](docs/hosts.md)) |
| `RUPPELL_HIP_API` (ROCm) | the analysis's subset (launches, copies, syncs, graphs, allocations) | `all`: every HIP call, at about ten times the records |
| `RUPPELL_COPIES` | on | `0` or `none`: no copy records (`copies.bin`) |
| `RUPPELL_FLUSH_S` | `5` | Seconds between flushes of the record files and `meta.json`; a process killed before it finalizes loses at most that much. `0`: never |
| `RUPPELL_TRACE_API_SERVER` (ROCm) | off | `1`: the tool also initializes in vLLM's API server (`vllm serve`'s own process), which loads HIP but never calls it. Off, it stays out: initialized there, it delayed the server's first burst of requests by about 15 ms ([`docs/limitations.md`](docs/limitations.md)) |

**Collectives**

| Switch | Default | What it does |
| --- | --- | --- |
| `RUPPELL_COLLECTIVES` | on | The vLLM and SGLang adapters wrap each collective call, so its kernels carry the operation, backend, dtype, size and group. `0`: off |
| `RUPPELL_COLLECTIVE_MARK` | `push` | How a call reaches its kernels: `push` (external correlation), `range` (a range in `calls.bin`), or `both`, to check that the two agree |
| `RUPPELL_COLLECTIVES_TIMING` | off | `1`: the wrapper's own phase times, to `collectives_timing.tsv` (a cost study) |
| `RUPPELL_NCCL` | on | `ruppell run` loads ruppell's NCCL/RCCL profiler plugin (`nccl.tsv`), unless `NCCL_PROFILER_PLUGIN` is already set. `0`: not loaded |
| `RUPPELL_NCCL_CHANNELS` | off | `1`: the plugin also writes each channel's GPU times; needs channel events (`RUPPELL_NCCL_KERNEL_CH`, under workarounds) |

**CPU ops and ranges**

| Switch | Default | What it does |
| --- | --- | --- |
| `RUPPELL_CPU_OPS` | on, with inputs | The CPU op tree: aten ops with their inputs' dims, dtypes, strides and scalar values, so each kernel carries the op that launched it. `names`: op names only; `0`: off. Needs `libruppell_cpu_ops.so`, which `runtime/build.sh` builds when its Python has torch; without it, on by default, a process runs without the tree and says why, and `1` refuses to start ([`docs/cpu-ops.md`](docs/cpu-ops.md)) |
| `RUPPELL_CPU_OPS_SEQ` | on | With the op tree, each op's autograd sequence number, to attribute backward kernels. `0`: off |
| `RUPPELL_CPU_OPS_LIB` | beside the tool library | Another path for `libruppell_cpu_ops.so` |
| `RUPPELL_NVTX` | off | `1`: the program's own ROCTX ranges, to `ranges.bin` |
| `RUPPELL_NVTX_DOMAINS` | every domain | A comma list of domains to keep (`default` is the unnamed one, `roctx` ROCTX's) |

**Adapters**

| Switch | Default | What it does |
| --- | --- | --- |
| `RUPPELL_VLLM` | off | `1`: the vLLM adapter: engine steps, module scopes, graph keys ([`docs/adapting-frameworks.md`](docs/adapting-frameworks.md)) |
| `RUPPELL_VLLM_COMPILED` | on | Scopes inside vLLM's compiled path (`-O2`); while on, it sets `VLLM_DISABLE_COMPILE_CACHE=1` unless set. `0`: off |
| `RUPPELL_TUNING` | off | A JSON file: pins run-time autotuning to the choices it records, so traced and untraced servers, and every rank, run the same kernels (with `RUPPELL_VLLM=1`) |
| `RUPPELL_SGLANG` | off | `1`: the SGLang adapter (v0.5.22 to v1.0.1) |
| `RUPPELL_SGLANG_SIGTERM_FLUSH` | on | Each traced SGLang scheduler handles a SIGTERM of its own (a host's SIGTERM to the server's process group): its last flush, marked complete, then the signal's own action. `0`: SIGTERM left to SGLang, whose scheduler then dies before its graceful exit and its records read incomplete |
| `RUPPELL_FAIL_OPEN` | off | `1`: an adapter that finds no runtime loaded runs its process untraced, said once on stderr, instead of failing it; for a host that would rather profile without ruppell than fail (`ruppell.init` returns `off`) |
| `RUPPELL_ALLOW_UNTESTED` | off | `1`: `ruppell run` and `ruppell env` trace on a platform version ruppell has not been run on without asking, as `--allow-untested` does; for a host that launches from a job and cannot change the command line ([`docs/hosts.md`](docs/hosts.md)) |
| `RUPPELL_DLRM` | off | `1`: the DLRMv4 training adapter (its `site/` directory on `PYTHONPATH`) |
| `RUPPELL_DLRM_DETAIL` | every step | `A:B`: kernel detail for training steps A to B only |
| `RUPPELL_INDUCTOR` | every level | The levels `ruppell.adapters.inductor.install()` scopes: `regions`, `programs`, both; `0` none |
| `RUPPELL_VLLM_HOOKS`, `RUPPELL_SGLANG_HOOKS`, `RUPPELL_DLRM_HOOKS` | on | `0`: no module hooks, a diagnostic of their cost; kernels lose their module scopes |

**Hardware counters (gray-parrot, [`docs/gray-parrot/README.md`](docs/gray-parrot/README.md))**: off unless
`RUPPELL_COUNTERS` or `RUPPELL_DEVICE_COUNTERS` is set; then nothing else here is created. What they read:
`ruppell report counters RUN` (raw, per kernel or step); on ROCm `--derived [--arch FILE]` for the counters
table (FLOPs, bytes, hit rates per kernel and op, beside the GEMM model, with rates and percent of peak), which
birdeye also writes as its `counters` sheet. `ruppell counters list` prints each architecture's sets.

| Switch | Default | What it does |
| --- | --- | --- |
| `RUPPELL_COUNTERS` | off | Counter sets on counter steps (`memory`, `compute`, `occupancy`, `roofline`, or `raw:A,B`): per kernel |
| `RUPPELL_COUNTER_STEPS` | the readings rule | `K/N`: the last K of every N step ids (the fixed rule). `0/N` configures counting and counts nothing |
| `RUPPELL_COUNTER_READINGS` (ROCm) | `3` | The readings rule: each step kind is counted once in 100 of its own steps until every group has this many readings, then at `RUPPELL_COUNTER_BACKOFF`. `0`: the fixed rule at 1/100 |
| `RUPPELL_COUNTER_BACKOFF` (ROCm) | `1/1000` | The rate once a kind has its readings; `0/1` stops counting it |
| `RUPPELL_COUNTER_RARE_KINDS` (ROCm) | off | `1`: a rare kind (prefill, mixed) counted at its next step until it has its readings. Those steps carry first tokens: median TTFT +64–119% on a served Qwen3-8B. For profiling, not a load whose TTFT is read |
| `RUPPELL_COUNTER_KERNELS` (ROCm) | every kernel | A regex on kernel names: count those only |
| `RUPPELL_COUNTER_DIMS` (ROCm) | summed | `xcc`: each XCC's value kept as its own counter |
| `RUPPELL_COUNTER_SCOPE` | `kernel` | `step`: one device-wide reading per counter step, kernels left concurrent (not with `RUPPELL_DEVICE_COUNTERS` or `RUPPELL_COUNTER_KERNELS`) |
| `RUPPELL_DEVICE_COUNTERS` | off | `SET` or `SET@RATE` (`activity`; without a rate, 1 kHz; the vLLM and SGLang adapters lower it to 100 Hz in a process that is one of several ranks, where 1 kHz costs 12–13% of a TP2 server's throughput, and keep a rate given): device-wide readings over the whole run, to `device_counters.bin`; `ruppell report counters`, birdeye's `device_activity` sheet, the viewer and the Chrome export show shader, CU and MFMA busy, HBM GB/s and the clock |
| `RUPPELL_DEVICE_AGENTS` (ROCm) | the GPUs this process uses | Which GPUs the device service reads. Unset: each GPU HIP sees, once the process loads a code object on it, so each worker of a tensor-parallel server reads its own GPU and a process with no GPU work reads none. `visible`: every GPU HIP sees, from the start (each worker then reads every GPU). A comma list of GPU indices: those, from the start. `meta.json`'s `counters.device.read` names the GPUs read |
| `RUPPELL_UNTIMED_AFTER_COUNTER` | on | The step after each counter step is left out of every time too (it spans about 7% longer). `0` keeps it. Read at analysis |

**Workarounds** ([`docs/workarounds.md`](docs/workarounds.md)): each takes `on`, `off` or `auto` (unset), plus the
older values shown; `auto` decides by the versions `ruppell run` finds.

| Switch | Default (`auto`) | What it does |
| --- | --- | --- |
| `RUPPELL_WORKAROUNDS` | each workaround decides | `off`: every workaround off that its own switch does not force on; `on`: every one applied |
| `RUPPELL_WA_HIP_GRAPH_PACKET_CAPTURE` (ROCm) | applies on ROCm 7.2.0–7.2.3 | HIP graph packet capture off (`DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`), which crashed or slowed graph replays under dispatch tracing. A value you set for that variable wins |
| `RUPPELL_WA_SGLANG_GRAPH_PACKET_CAPTURE` (ROCm) | applies on ROCm 7.2.4, with `RUPPELL_SGLANG=1` | The same, for SGLang |
| `RUPPELL_ROCM_EARLY_INIT` (ROCm) | applies | Loads the profiler SDK before HIP (a Python start-up hook); `1`, `0` |
| `RUPPELL_COUNTER_DRAIN` | both drains | Waits for the device before counting starts and before it stops; `1`/`both`, `start`, `stop`, `0` |
| `RUPPELL_COUNTER_THROTTLE` (ROCm) | applies | While counting, waits for the device every N kernel launches, except while a stream captures: the SDK's dispatch counting stalls with thousands queued. `1`, `0` |
| `RUPPELL_COUNTER_THROTTLE_EVERY` (ROCm) | `16` | The throttle's N; `0` turns it off |
| `RUPPELL_NCCL_KERNEL_CH` | channel events off (RCCL 2.27) | `1`: events on (the workaround off); `0`: off. Use `1`/`0`: here `on`/`off` name the workaround, not the events |
| `RUPPELL_WA_REPLAY_RECORRELATION` (ROCm) | applies | At analysis: repairs a graph replay whose kernels the SDK tagged with another call's correlation id |
| `RUPPELL_ROCTX_PRELOAD` (ROCm) | applies | With `RUPPELL_NVTX`: preloads the SDK's ROCTX library, so PyTorch's ROCTX calls reach it; `1`, `0` |

**Analysis, the run database and the build**

| Switch | Default | What it does |
| --- | --- | --- |
| `RUPPELL_WITNESS_ENGINE` | `sql` with DuckDB, else `python` | The engine `ruppell witness --engine auto` compares with |
| `RUPPELL_DB_DIR` | beside the run (`RUN/ruppell.duckdb`), or `~/.cache/ruppell/db/` if that is read-only | Where run databases go; `--db` wins ([`docs/run-db.md`](docs/run-db.md)) |
| `RUPPELL_DB_JOBS` | by cores and memory | Processes building a database at once; `--jobs` wins. The default holds as many as free memory fits at three times a process's records each, and says so when that is fewer than the processes |
| `RUPPELL_DB_THREADS` | every core | DuckDB's threads for `birdeye`, `sql`, `rules` and `db`; `--threads` wins |
| `RUPPELL_CLASSES` | none | A file of the host's own category rules, by kernel name, op and module path, which come before ruppell's ([`docs/birdeye.md`](docs/birdeye.md), "A host's own rules"); `--classes` wins. The run database records them and is rebuilt when they change |
| `RUPPELL_DB_MEMORY` | 80% of the machine's memory | DuckDB's memory limit for the same commands, such as `64GB`; beyond it the tables spill to disk (`TMPDIR`). `--memory` wins. Given without a thread count, it also lowers the threads to one for each 500 MB of the limit. Each command prints the threads and the limit it runs with, once, on stderr |
| `RUPPELL_DB_SLICE_DISPATCHES` | off | Analyse each process of a run in slices of about this many dispatches when building its database, for a process whose worker does not fit in memory (about 300 bytes a dispatch whole). The database is the same; the build takes longer. `ruppell db --slice-dispatches` wins. Served runs only |
| `RUPPELL_DB_LOCK_S` | 6 h | Age after which another builder's lock is broken |
| `RUPPELL_INDEX_DB` | on, with DuckDB | `0`: `ruppell index` analyses each process in memory instead (about 3× slower) |
| `RUPPELL_VIEW_LIB` | `$RUPPELL_BUILD/libruppell_view.so` | Where the viewer's native library is loaded from |
| `RUPPELL_BUILD` | `runtime/build` | Where the build scripts put the libraries; `ruppell run --build`'s default |
| `RUPPELL_PLATFORM`, `RUPPELL_ARCH` (build) | `rocm`; the node's GPU (`gfx950`) | What `runtime/build.sh` builds, and for which GPU |
| `RUPPELL_BUILD_STRICT` (build) | off | `1`: `runtime/build.sh` compiles with more warnings (`-Wextra`); `python -m ruppell build --strict` sets it |
| `RUPPELL_BUILD_PROBES` (build) | `1` | `0`: skip the test programs (`graph_probe`), as a host's build does ([`docs/hosts.md`](docs/hosts.md)) |

**Not switches to set:**
- **Diagnostics that make a trace invalid:** each turns off a part the analysis needs, to find where the host cost
  goes: `RUPPELL_DISPATCH=0`, `RUPPELL_HIP_API=none` and `RUPPELL_LAUNCH_CALLBACKS=0`.
- **A test knob:** `RUPPELL_COUNTER_MAX=K` counts at most K dispatches per counter step.
- **Set by `ruppell run` for the traced process:**
  - `RUPPELL_TOOL_LIB`, `RUPPELL_MARKER_LIB` and `RUPPELL_OUT` (from `--out`);
  - `RUPPELL_MODE` (`--witness`);
  - `RUPPELL_VERSIONS` and `RUPPELL_PLATFORM`;
  - `RUPPELL_COUNTER_GROUPS_<ARCH>`.

## Limitations

The main ones:
- **Full tracing slows the host** by about 2 µs per dispatch, which moves a server's operating
  point. For serving, sample with `RUPPELL_DETAIL`. Never compare a traced run's latency with
  an untraced one.
- **Collective time includes waiting for other ranks,** and tracing changes which rank waits.
  Use the transfer estimate, not per-rank wait.
- **The vLLM adapter covers the v2 model runner,** with breakable graphs or with vLLM's
  compiled path (`-O2`, since 0.9.0: compiled pieces, Inductor's launch sites and the split
  ops get their modules' scopes). Hooks do not fire inside other `torch.compile` regions; the
  Inductor adapter scopes those by `record_function` region and program call instead.
- **Scopes are modules, not aten ops,** unless the CPU op tree is on
  ([`docs/cpu-ops.md`](docs/cpu-ops.md)). Without it there are no FLOP rates.
- **Hardware counters are off by default** (gray-parrot, `RUPPELL_COUNTERS`).

Each output carries the limitations that apply to its run
([`python/ruppell/limits.py`](python/ruppell/limits.py)). The short list:
[`docs/features.md`](docs/features.md#limitations). The full list, with evidence:
[`docs/limitations.md`](docs/limitations.md).

## Upstream

Issues and PRs this work has filed. All were open on 2026-10-27; the reasoning is in
[`docs/upstream.md`](docs/upstream.md).

| Filed | What it asks for | ruppell's counterpart |
| --- | --- | --- |
| [ROCm/rocm-systems#14200](https://github.com/ROCm/rocm-systems/issues/14200) (issue), PRs [#14204](https://github.com/ROCm/rocm-systems/pull/14204) and [#14211](https://github.com/ROCm/rocm-systems/pull/14211) | rocprofiler-sdk: a replayed graph dispatch carries its graph launch (#14204) and the HIP call that captured it (#14211, stacked on #14204) | graph replays under their capture-time scope |
| [#14201](https://github.com/ROCm/rocm-systems/issues/14201) (issue), PR [#14207](https://github.com/ROCm/rocm-systems/pull/14207) | named, GPU-timed marks on a stream; HIP event barriers timed on the GPU (#14207) | steps on GPU time |
| [#14202](https://github.com/ROCm/rocm-systems/issues/14202) (issue) | key/value attributes on ROCTx ranges | scopes with attributes |
| [#14208](https://github.com/ROCm/rocm-systems/issues/14208) (issue) | heap corruption in `hsa_amd_signal_wait_any` with rocprofiler-sdk `develop` on ROCm 7.2.x, found while testing #14204 | none: a bug report |
| [ROCm/rccl#2194](https://github.com/ROCm/rccl/pull/2194) (PR, ROCm 7.2) | serialize proxy-op uploads between the launching thread and graph host callbacks | RCCL channel events, off by default until the race is fixed |

## The name

Rüppell's vulture (*Gyps rueppelli*) is a griffon vulture of the Sahel and East Africa, named after
the German naturalist Eduard Rüppell.
- **The highest-flying bird on record:** in 1973 one struck an airliner at 11,300 m (37,000 ft) over
  Côte d'Ivoire.
- **How it flies:** it rides thermals for hours over open country and finds its food by sight, from far
  above. A haemoglobin with a high affinity for oxygen lets it breathe where the air is thin.
- **Its status:** the IUCN lists it as Critically Endangered.

The tool borrows its view: the whole run from high above, every kernel, step and rank, and still
the detail of which code each kernel came from.

## Layout

```text
QUICKSTART.md     build, trace, view, check
runtime/          the tool library, the marker kernel, record layouts, build.sh
python/ruppell/   API, CLI, PyTorch hooks, analysis engine, export, census, witness, birdeye,
                  view (the viewer), adapters (vllm, sglang, dlrm, inductor),
                  gray_parrot (hardware counters), schemas (the workload schemas: serving, training)
examples/         torch_graph_demo.py, nvtx_demo.py
tests/            offline tests, GPU probe programs, viewer checks (index: tests/README.md)
docs/             features, design, limitations, guides (index: docs/README.md)
```

Rules for working on this repository: [`AGENTS.md`](AGENTS.md).

## Contact

Questions and bug reports: an issue in this repository ([CONTRIBUTING.md](CONTRIBUTING.md)). Every change is
reviewed by the code owners in [.github/CODEOWNERS](.github/CODEOWNERS). A vulnerability is reported privately, as
[SECURITY.md](SECURITY.md) says.

## License

ruppell is licensed under the [MIT License](LICENSE), Copyright (c) 2026 Advanced Micro Devices, Inc.
NCCL's profiler-plugin headers in `runtime/third_party/nccl_profiler/` keep NVIDIA's BSD-3-Clause license
([`THIRD_PARTY.md`](THIRD_PARTY.md)). Every file's license is declared with SPDX, in its header or in
[`REUSE.toml`](REUSE.toml); `reuse lint` checks it.
