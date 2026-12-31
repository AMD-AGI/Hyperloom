# Quickstart

From a build to a trace, a whole-run view and a check against the vendor's collector. What ruppell
does and does not do: [`docs/features.md`](docs/features.md).

## 1. What you need

- **ROCm:** an MI300X, MI350X or MI355X, ROCm 7.0.2 to 7.2.4, 10.0.0 or 10.1.0 (on another version `ruppell run` says so and asks before it traces;
  `--allow-untested`, or `RUPPELL_ALLOW_UNTESTED=1`, skips the question), `hipcc`.
- **Python** with numpy. For `check`, the census, birdeye, the database and SQL:
  `pip install -e '.[analysis]'` (DuckDB, pyarrow).

## 2. Build

```bash
bash runtime/build.sh            # libruppell_tool.so, libruppell_marker.so, graph_probe
export PYTHONPATH=$PWD/python    # or: pip install -e .  (the Python side only)
```

**An installed ruppell** (`pip install .`, or a wheel) carries the Python side whole: the commands that read a
run (`check`, `birdeye`, `db`, `sql`, `view` and the rest) work from it without the source tree. It does not
carry the runtime: `ruppell run` and `ruppell env` take the libraries from a build of the source tree, named
with `--build` or `RUPPELL_BUILD`.

## 3. Trace a program

```bash
python -m ruppell run --out RUN -- python my_program.py     # records to RUN/
python -m ruppell export RUN -o RUN/trace.json              # Chrome trace and validation block
```

Open `trace.json` in [ui.perfetto.dev](https://ui.perfetto.dev) or `chrome://tracing`.

## 4. Instrument a PyTorch program

```python
import ruppell
ruppell.init()                                  # refuses unless started by `ruppell run`
ruppell.instrument(model, prefix="model")       # scope every module by its path
with ruppell.scope("sampler", op="topk"):       # any code outside modules
    ...

ruppell.step_begin(0, phase="capture")          # markers on the current torch stream
with ruppell.capture("decode.b16", batch=16):   # name the next graph captured on this thread
    with torch.cuda.graph(g):
        model(x)
ruppell.step_end(0)

for step in range(1, n + 1):
    ruppell.step_begin(step, phase="decode", running=4)   # fields go to the step's args
    g.replay()
    ruppell.step_end(step)
```

Scopes nest, and the innermost wins. A complete example:
[`examples/torch_graph_demo.py`](examples/torch_graph_demo.py). Without Python, a program calls the
same C API through `dlsym`, as [`tests/probes/graph_probe.hip`](tests/probes/graph_probe.hip) does.

## 5. vLLM

```bash
RUPPELL_VLLM=1 RUPPELL_DETAIL=5/1000     python -m ruppell run --out RUN -- vllm serve ... --shutdown-timeout 60
python -m ruppell check RUN                                           # can the trace be trusted? RUN/check.json
python -m ruppell birdeye RUN --window +600:                          # the tables, for the steady state after a 600 s ramp
python -m ruppell export RUN --steps 12590:12610 -o RUN/trace.json    # a window of engine steps, as a Chrome trace
```

- **Set ruppell's switches in `run`'s own environment,** before `python -m ruppell run`, not after `--`. `run`
  reads them to set up counters and to warn about full detail; after `--` only the server sees them.
- **The switch tells `run` to load the adapter.** vLLM and SGLang load ruppell's plugin through an entry point.
  With `RUPPELL_VLLM=1` (or `RUPPELL_SGLANG=1`) in its own environment, `ruppell run` declares it for the server
  (`RUN/site`), installed or from the source tree. Set after `--`, or inside a wrapper script, the switch reaches
  the server but no plugin is declared: the run then has no engine steps and no module scopes, and `ruppell check`
  fails `worker_processes_with_engine_steps`. A host that launches the server itself uses `ruppell env --plugins`
  ([`docs/hosts.md`](docs/hosts.md)).
- **Sample when serving.** `RUPPELL_DETAIL=5/1000` records kernels for 5 of every 1,000 engine steps. Without it
  every kernel is traced, at about 2 µs of host time per dispatch: on DeepSeek V4.1 Flash that made per-token
  latency 1.26–1.47 times as long and put a quarter more requests in flight, so the traced server ran another load
  ([`docs/limitations.md`](docs/limitations.md)).
  - **What the sample holds:** decode steps. A detail window never lands on a prefill or mixed step by default
    (`RUPPELL_DETAIL_SKIP`), because tracing a step that carries first tokens delays every request queued behind it.
  - **To see prefill and mixed steps too,** add `RUPPELL_DETAIL_KINDS=mixed,prefill`, which traces every such step
    at a cost in time to first token. It is the mode the
    [profiling skill](.claude/skills/ruppell-profile/SKILL.md) measured for DeepSeek V4.1 Flash. A lower rate:
    `mixed:1/5,prefill:1/5`.
  - **Either way, rank from birdeye's weighted tables** (`category_by_step_kind`, `kernel_by_step_kind`), which
    scale each kind's sample to all of its steps.
- **On ROCm 7.2.x a traced tensor-parallel server can hang at start-up,** logging `Async signal handler still
  waiting on signal` without end. It is the profiler SDK's bug, with two settings to try:
  [`docs/limitations.md`](docs/limitations.md) ("On ROCm 7.2.x, tracing can hang").

- **How it works:** the plugin (`python/ruppell/adapters/vllm/`) wraps the v2 model runner, its graph
  captures and every module, and records each engine step's scheduler state. vLLM itself is
  unchanged.
- **Requirements:**
  - vLLM's v2 model runner with breakable graphs: `VLLM_USE_V2_MODEL_RUNNER=1
    VLLM_USE_BREAKABLE_CUDAGRAPH=1` in the server's environment;
  - `--shutdown-timeout 60`. At vLLM's default of 0, the workers are killed before their last flush.
- **More:** why vLLM needs an adapter is in [`adapters/vllm/README.md`](adapters/vllm/README.md);
  adapting another framework is in [`docs/adapting-frameworks.md`](docs/adapting-frameworks.md).
- **Profiling a server end to end:** the [`ruppell-profile` skill](.claude/skills/ruppell-profile/SKILL.md).

## 6. View a whole run

```bash
bash runtime/build_view.sh                  # optional: the C++ tile bucketing (numpy otherwise)
python -m ruppell index RUN                 # RUN/view/: columns per process, steps, waits, findings
python -m ruppell view RUN                  # http://localhost:9100 (ssh -L 9100:localhost:9100 from a laptop)
python -m ruppell view RUN --compare OTHER  # and the Compare tab: two runs by kind of step and batch
```

The viewer opens the whole run, every rank, rather than a window of steps.
- **Moving around:** drag to pan, use the wheel to zoom, and type `step N` to jump.
- **The timeline:** hover a slice for what launched it; click it for its launch arrow and its copies
  on the other ranks.
- **The drawer underneath:**
  - Details;
  - Events: one row's events;
  - Stats: birdeye's tables for any selection;
  - Findings: host blocks, collective waits, GPU idle inside steps, rank skew;
  - Steps: the step explorer;
  - Ranks: one step aligned across ranks, with the rank the others waited for;
  - Compare: two runs side by side;
  - Run: the checks, and what was not recorded.

To try it without a GPU: `python -m ruppell.view.synth /tmp/syn --ranks 4 --steps 300 --ops`.

## 7. Read the results

```bash
python -m ruppell birdeye RUN                                     # RUN/birdeye/REPORT.md and CSVs
python -m ruppell birdeye-compare CMP RUN_A/birdeye RUN_B/birdeye --tags a,b
python -m ruppell tracelens RUN --steps 12452:12472 -o RUN/tracelens   # for AMD TraceLens
python -m ruppell sql RUN -e "SELECT op, sum(dur_ns)/1e6 AS ms FROM kernels GROUP BY op ORDER BY ms DESC"
python -m ruppell rules RUN                                       # what stands out, with what to do
```

- **Which command for what, a window of the run, and a large capture** (memory, time, what to run on a small
  machine): [`docs/analysing-a-run.md`](docs/analysing-a-run.md).
- **When a command refuses,** it prints one line (`ruppell <command>: <message>`) and exits 2. Every message, with
  what to do: [`docs/refusals.md`](docs/refusals.md).
- **birdeye** is ruppell's basic built-in report, which also gives the viewer its tables. It reads a
  ruppell run, a PyTorch profiler trace or a `rocprofv3` CSV, and writes its
  tables (under TraceLens's names where they mean the same) plus ruppell's step table:
  [`docs/birdeye.md`](docs/birdeye.md).
- **The run database** (`ruppell db`, `ruppell sql`) holds a run, or any of those traces, as DuckDB
  tables, built on first use and reused while the source is unchanged: [`docs/run-db.md`](docs/run-db.md).
- **For analysis in production, use TraceLens.** The export puts every kernel, replayed or eager,
  under a `cpu_op` named by its scope, and TraceLens's reports, performance models and rooflines
  run on it: [`docs/tracelens.md`](docs/tracelens.md).

## 8. Check against an independent collector

```bash
# both tools in one process, compared dispatch by dispatch
rocprofv3 --kernel-trace --output-format csv -d W -o %pid% -- \
    python -m ruppell run --out RUN -- python my_program.py
python -m ruppell witness RUN W
```

With DuckDB installed, the witness compares the run's database with the witness's own in SQL;
`--engine python` reads the records instead. Both give the same result
([`docs/run-db.md`](docs/run-db.md#the-witness)). A served model under `rocprofv3` must be stopped
process by process, or the GPU processes end without writing their files
([`docs/limitations.md`](docs/limitations.md)).

## What a run directory holds

Each process writes its own `RUN/<host>-<pid>/`, and the outputs sit at the top.

| File | Written by | Holds |
| --- | --- | --- |
| `dispatch.bin` | tool | one record per kernel dispatch |
| `copies.bin` | tool | one record per memory copy |
| `ranges.bin`, `ranges.tsv` | tool, with `RUPPELL_NVTX=1` | one record per ROCTX range or mark, when it closes; range names by domain |
| `nccl.tsv` | ruppell's NCCL profiler plugin, which `ruppell run` loads (`RUPPELL_NCCL=0` turns it off) | NCCL's or RCCL's own record of each call: communicators, API calls, launches, and tasks with their count, datatype, algorithm, protocol, channels and channel span on the GPU. On ROCm no spans unless `RUPPELL_NCCL_KERNEL_CH=1`: RCCL 2.27's channel events crashed a server, through a race in RCCL that [ROCm/rccl#2194](https://github.com/ROCm/rccl/pull/2194) (open, not merged as of 2026-12) proposes to fix ([`docs/limitations.md`](docs/limitations.md)) |
| `api.bin`, `api_ops.tsv` | tool | one record per runtime API call; operation names |
| `capture.bin` | tool | graph capture, instantiate, launch; launches made while capturing, with their streams and kernel names, and the events that link streams |
| `kernels.tsv` | tool | kernel id to symbol |
| `defs.tsv`, `steps.tsv` | tool, from the Python API | scope, graph-key and collective-call definitions (the vLLM adapter's; `RUPPELL_COLLECTIVES=0` turns them off); per-step fields |
| `clock.tsv`, `self.bin`, `meta.json` | tool | clock pairs; the tool's own time; counts and drops, and what wrote the records: `platform`, `tool` with its version, commit and C API number, and the record files' format (`record_format`, `record_sizes`) (rewritten every 5 s) |
| `run.json` | `ruppell run` | command, commit, library digests |
| `trace.json`, `report.json` | `ruppell export` | Chrome trace; validation block |
| `witness.json` | `ruppell witness` | the comparison with the independent collector |
| `census.jsonl`, `census_summary.json`, `census_scopes.*` | `ruppell census` | per step and rank: period, busy time, GPU time by op and scope |
| `birdeye/` | `ruppell birdeye` | `REPORT.md`, one CSV per table |
| `ruppell.duckdb` | `ruppell db`, or birdeye and `ruppell sql` on first use | the run as tables: activities, steps, names, ops, scopes, collectives, ranks, provenance ([`docs/run-db.md`](docs/run-db.md)) |
