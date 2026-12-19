# ruppell-profile: reference

Look-up material for [SKILL.md](SKILL.md), true for any target. Measured
values for a target are in its route file (`targets/`), where one exists.

## Running by hand

```bash
bash runtime/build.sh                 # RUPPELL_BUILD=DIR to choose where; libruppell_tool.so, libruppell_marker.so
bash runtime/build_cpu_ops.sh         # the CPU op tree, against the torch the server runs (build.sh builds it when its Python has torch)
pip install -e '.[analysis]'          # registers the plugins (entry points vllm.general_plugins, sglang.srt.plugins); duckdb, pyarrow
RUPPELL_VLLM=1 RUPPELL_DETAIL=5/1000 RUPPELL_DETAIL_KINDS=mixed,prefill \
RUPPELL_TUNING=tuning.json \
    python -m ruppell run --out RUN -- vllm serve ... --shutdown-timeout 60   # then drive the workload
# --shutdown-timeout: at 0 (vLLM's default) vLLM SIGKILLs its workers on SIGINT before their last flush
python -m ruppell check RUN --expect-ranks N --aiperf phases.json   # RUN/check.json; phases.json: the client's phases
python -m ruppell birdeye RUN                               # the whole run: tables and REPORT.md, from the run database
python -m ruppell birdeye RUN --window +600: --out DIR      # the same, for the steady state 600 s after the load begins
python -m ruppell sql RUN -e "SELECT ..."                   # anything else, over the same database
python -m ruppell census RUN --phase profiling=START:END    # census.jsonl, census_summary.json: every step's load
python -m ruppell export RUN --steps A:B -o RUN/trace.json  # a window, as a Chrome trace
python -m ruppell tracelens RUN --steps A:B -o DIR          # TraceLens files, one per rank
```

- **The server's own environment** also needs vLLM's v2 model runner with breakable graphs:
  `VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1`.
- **The sample:** `RUPPELL_DETAIL=5/1000` alone holds decode steps only, since a detail window skips prefill and
  mixed steps by default (`RUPPELL_DETAIL_SKIP`). `RUPPELL_DETAIL_KINDS=mixed,prefill` adds every such step, at a
  cost in time to first token; give a rate (`mixed:1/5`) to lower it. Choose from the phase coverage
  ([Checks](#checks)): a kind with a real share of engine time needs samples.
- **`RUPPELL_TUNING=tuning.json`** names a file you do not write. The first server pointed at it benchmarks as
  usual and records its choices there; every later server replays them. Give the same path to every server you
  compare, and start with no file for a new image or model.
- **On ROCm 7.2.x a traced tensor-parallel server can hang at start-up** (`Async signal handler still waiting on
  signal`): [`docs/limitations.md`](../../../docs/limitations.md).
- **Part of a run** (a load ramp to leave out, one of several replays): `birdeye --window START:END` cuts every
  table to the steps that start in the window, and `--steps A:B` to a range of step ids. `--phase` only names the
  rows of the step tables. Never edit `phases.json` to move a window.
- **A large capture** (tens of GB): `birdeye`, `sql` and `rules` read the run database, which one worker per rank
  builds, so they need a rank's memory. `check` and `census` read what that database keeps of each process; `export`
  and `tracelens` analyse the slices that hold their steps when given `--steps A:B` (or `tracelens --kind`), and
  hold every rank at once when not. Sizes,
  times and what to run on a small machine: [`docs/analysing-a-run.md`](../../../docs/analysing-a-run.md).
- **Every rank:** birdeye's cross-rank tables (timeline, steps, collectives) are in every call, with the ranks side
  by side in `category_by_rank` and `kernel_by_rank`: read those to see whether a rank differs. A rank's own tables
  take `--rank N`; `--rank all` (or `0,1`, `0-4`) writes each rank's to `OUT/rank_N/` in one call, with nothing to
  merge.

`phases.json` is `{"phases": {NAME: [START, END] or [[START, END], ...]}, "in_flight_time_weighted": {NAME: X}}`
(and, optionally, `"itl_median_ms": {NAME: X}`, the client's median inter-token latency, which the decode steps'
period is then held to)
in realtime seconds, written from the client's own results; `tests/sgl/bench_phases.py` writes it from SGLang's
client ([docs/hosts.md](../../../docs/hosts.md)). Phases may overlap, as when each replay is a phase and all of
them one more: a step counts in every phase that holds it. **Name the measured phase `aiperf_profiling`,** whatever the
client: the load, coverage and granularity criteria read the phase of that name, and under another name they
fail or do not run.

| variable | values | what it does |
| --- | --- | --- |
| `RUPPELL_VLLM` | `1` | activates the vLLM adapter in every process |
| `RUPPELL_DETAIL` | `all`, `K/N` | kernel records for K of every N engine steps (the same steps on every rank); startup, capture and warmup always traced. For serving, `5/1000` |
| `RUPPELL_DETAIL_SKIP` | `prefill,mixed,empty` (default), `none` | step kinds a `RUPPELL_DETAIL` window never lands on: a detail step carrying first tokens delays every request queued behind it; `none` is the old rule, by step id alone |
| `RUPPELL_DETAIL_KINDS` | e.g. `mixed:1/5,prefill:1/5`, or `mixed` for every step | those step kinds traced at a rate of their own (counted per kind), whatever `RUPPELL_DETAIL` samples |
| `RUPPELL_CPU_OPS` | unset (on, since 0.11.0), `0`, `names` | the aten op tree, with input shapes, or names only; `0` turns it off |
| `RUPPELL_TUNING` | a file path | pins Inductor and Triton autotuning across ranks and servers; give every server you compare the same file |
| `RUPPELL_VLLM_COMPILED` | `0` | turns off the scopes inside vLLM's compiled regions (on by default; they set `VLLM_DISABLE_COMPILE_CACHE=1`, and `TRITON_CACHE_DIR` where Inductor would when unset) |
| `RUPPELL_HIP_API` | `analysis` (default), `all`, `none` | which HIP API calls are recorded |
| `RUPPELL_MODE` | `witness` | markers only, for running under an independent collector |

## Checks

`ruppell check` writes `RUN/check.json`, per rank. Its summary prints what to do under each failure (`do:`), after the
reason where it knows one (`why:`, such as a client file with no `aiperf_profiling` phase), and `check.json` holds
the same texts as the failed criterion's `action` and `status`:

| check | what a failure means | what to do |
| --- | --- | --- |
| worker processes with engine steps (as many as `--expect-ranks`) | no worker recorded a step, or a rank is missing | check that the adapter's switch (`RUPPELL_VLLM=1`) was in `ruppell run`'s own environment (after `--` or in a wrapper script, `run` declares no plugin for the framework to load; a host that launches the server uses `ruppell env --plugins`), that requests ran before the server stopped, and that `--expect-ranks` is the tensor-parallel size |
| every replay joined or refused with a reason; registry ≥ 99% of each graph's replays; no key shared by several graphs | replayed kernels without attribution, or with another graph's | read the reason per graph (`refused_detail`). "node not recorded at capture": the graph was captured before tracing started, so start the server under `ruppell run`. Otherwise quote module shares with the joined share, or rank by kernel |
| attributed share of work GPU time ≥ 95% | kernels with no scope: the adapter was off, or the model ran inside a `torch.compile` region | read `top unattributed kernels`; say that module shares cover the attributed part only, or rank by kernel |
| coverage: decode GPU time on a (layer, op) key ≥ 95% | more than 5% of decode time in the runner or nowhere; module shares are of a smaller whole | quote module shares with the coverage; rank the rest by kernel |
| granularity: decode GPU time on a layer (`decode_layer_share`) ≥ 80%, and on the largest single scope (`decode_top_scope_share`) ≤ 50% | the time is on a coarse scope, though covered: a `torch.compile` region runs no module hooks, and its kernels carry the scope around it (vLLM `-O2` before 0.9.0: `model`, 86–92% of decode) | rank by aten op and by kernel, not by module |
| running requests, census against the client's in-flight count | the steps the census saw are not the load the client drove | check the phases file's times against the run's, and that a sampled run's steps fall in the client's profiling phase; do not quote the run as that load. The census counts what each step's scheduler holds where the adapter records it (SGLang: `queued_requests`, `paused_requests`), else the step's own batch. With the batch's count only, a run whose prefill steps run alone reads "not run", with the prefill steps' share of the phase: it is neither confirmed nor failed |
| every kernel after the first engine step in exactly one step; side-stream kernels owned; named startup steps | per-step numbers unreliable, or startup work in no step | on a supported target, report it; on a new one the adapter misses a code path: put it in a named step ([adapting-frameworks.md](../../../docs/adapting-frameworks.md)) |
| merge (fingerprints across ranks; where each rank schedules its own batch, the number of steps each recorded) | ranks disagree on their steps | a rank with fewer steps lost its last records (next rows); with equal counts, do not read this run's cross-rank tables, unless the run is one of data-parallel attention recorded before the run field `rank_batches` (its ranks' batches differ by design) |
| schema | engine steps lack fields the workload's schema requires | record again with one ruppell version in the adapter and the analysis |
| dropped records = 0 | the tool dropped records: counts and times are lower bounds | record again with less detail (`RUPPELL_DETAIL=K/N`); quote the count with any total |
| records complete: a final flush, or the adapter's flush at shutdown (census `incomplete_processes`) | the worker was killed before its last flush and lost its last records, which `dropped records` does not count; or a record file could not be written (`write_errors` in the value: a full disk, a quota); or the profiler's last flush failed (`flush_failures`, `finalized` false) | killed: serve vLLM with `--shutdown-timeout 60`, stop it with SIGTERM or SIGINT, and record again, or read the run as cut short. Write errors: free the space and record again |
| witness (when run under `rocprofv3`); greedy outputs, first-token logprobs and the GPU program, traced against untraced (when given) | ruppell's records differ from an independent collector's, or tracing changed what the model computed | do not use the run; report it with `check.json` |

A criterion that was not given its input reads "not run", which is neither a pass nor a failure: say so with the
numbers.

Then the phase coverage, from birdeye's `steps` table (per rank and step kind: `steps recorded`, every step the
run ran of the kind; `steps`, the traced ones; the mean period of those):
- **Each kind's share of engine time** over every step (`steps recorded` × mean period), against its sampled
  steps (`steps`). A kind with ≥ 5% of the time and fewer than 20 samples is under-sampled. One the run never
  traced is uncovered: it has no row, and `REPORT.md` names it under "By step kind, weighted".
- **The sample against the load:** the sampled steps' running requests and rows against every step's.

## Outputs

- **Census:** `census.jsonl` (every step: fields, GPU time by op, busy, period, client phase) and
  `census_summary.json`.
- **birdeye:** `birdeye/` (`REPORT.md`, `gpu_timeline.csv`, `gpu_timeline_by_step_kind.csv`, `kernel_summary.csv`,
  `ops_summary*.csv`, `category_summary.csv`, `category_by_step_kind.csv`, `kernel_by_step_kind.csv`,
  `short_kernel*.csv`, `coll_analysis.csv` with each collective's
  transfer and wait, `steps.csv`, `GEMM.csv` with the CPU op tree, `birdeye.json`); `birdeye-compare` for two runs
  ([`docs/birdeye.md`](../../../docs/birdeye.md)).
- **Weighted by kind:** a sampled run's totals cover its sampled steps only. birdeye's `category_by_step_kind.csv`
  and `kernel_by_step_kind.csv` weight each kind's kernel time per traced step by the steps the run recorded of
  the kind (`steps`, beside `steps traced`). **Rank from these.** By op or by module, the same weighting is a query in
  [`docs/analysing-a-run.md`](../../../docs/analysing-a-run.md#kernel-time-by-step-kind-weighted).
- **Chrome trace:** `trace.json`, a window.
- **Host blocks:** the viewer's Findings, and `ruppell rules` (`host_blocks`).
- **TraceLens:** `tracelens_*/` (CSVs, per-rank files, `LIMITATIONS.md`).
- **Limitations:** the ones that hold for the run, in every output (`python/ruppell/limits.py`).

## Reconciling the limitations

The ids are `python/ruppell/limits.py`'s, carried in every output. Measure each one's size on your target.

| limitation | symptom | what to do |
| --- | --- | --- |
| **collective wait** (`collective-wait`) | per-rank collective time differs by large factors; the traced straggler is not the untraced one | use the transfer estimate (each launch's shortest duration across ranks); rank skew needs an untraced measurement |
| **straggler's compute shift** | one rank's compute kernels a few percent faster or slower than the others | compare ranks; differences smaller than the target's measured shift are unresolved |
| **host time of traced steps** | kinds traced at every step take a larger share of engine time than when sampled | step-time weights from a lower-rate run; kernel-time estimates (GPU time) are not inflated this way |
| **sampling** (`detail-sampled`) | totals over sampled steps | weight by kind; a kind's estimate rests on its sampled steps only |
| **under-sampled kind** | a kind under-sampled or uncovered (Checks, above); sampled load far from the whole run's | add the kind to `RUPPELL_DETAIL_KINDS`, or state its time share as unseen |
| **runner work** | coverage under 95% | the rest is the framework's own work (`runner.*` scopes); rank it as framework overhead |
| **compiled region** | the granularity check fails; one scope (`model`) holds most of decode | a `torch.compile` region the adapter does not cover runs no module hooks (vLLM's compiled path is covered since 0.9.0; `compiled.piece` is a kernel no launch site placed); rank by aten op and by kernel, or serve with breakable graphs (`VLLM_USE_BREAKABLE_CUDAGRAPH=1`) |
| **no aten op** (`module-ops`) | `(no op)` among the ops | kernels launched outside any op (Triton from Python); rank them by module |
| **tuning pinned** | `tuning.json`, "tuning: replayed" log lines | block sizes are the first process's choice on every rank; untraced production may differ per rank |
| **latency and throughput** (`traced-latency`) | | never from a traced run |
| **host-side analysis** | | the traced host is slower (per-dispatch tracing, op-tree callbacks); no launch-boundness or CPU-gap conclusions from a traced run |
| **TraceLens files** (`synthetic-cpu-intervals`) | | host intervals of replayed kernels are made up; the timeline counts gaps between sampled steps as idle |
| **unvalidated target** | no route file, or gates not run for this load | label every number unvalidated; see [new-target.md](new-target.md) |

## TraceLens

```bash
python -m ruppell tracelens RUN --steps A:B -o DIR       # A:B = a window of one regime's steps
pip install git+https://github.com/AMD-AGI/TraceLens.git  # or a clone of it (TraceLens on PyPI is another project)
TraceLens_generate_perf_report_pytorch --profile_json_path DIR/rank0.json --output_csvs_dir OUT \
    --include_unlinked_kernels --enable_kernel_summary --disable_coll_analysis --short_kernel_study
TraceLens_generate_multi_rank_collective_report_pytorch --trace_pattern "DIR/rank*.json" --world_size N --output_csvs_dir OUT_coll
```

- **Use:**
  - `kernel_summary.csv`;
  - `ops_summary.csv`: its ops are ruppell's module paths
    (`--op-names path`, layers folded) or module classes (`--op-names op`),
    and aten ops with the CPU op tree;
  - the per-category CSVs, with shapes;
  - `short_kernel_histogram.csv`;
  - the collective report: latency against skew, with collective-wait in
    mind.
- **Or birdeye** (`python -m ruppell birdeye`): the same tables without
  TraceLens, every rank's timeline, the timeline inside steps by kind,
  kernel categories, collectives split into
  transfer and waiting, and ruppell's steps. It reproduces TraceLens's
  timeline and summaries with `--comm tracelens`; by default it counts
  custom all-reduce kernels (FlashInfer, vLLM, AITER) as communication.
  On a sampled run its `gpu_timeline.csv` leaves out the idle time while
  kernel records were off, so it is startup and the sampled stretches. Read
  serving's idle share from the report's first line (inside the traced engine
  steps) or from `gpu_timeline_by_step_kind.csv`, which is inside steps.
- **Do not use:**
  - `gpu_timeline.csv`: the files hold sampled steps only;
  - `ops_summary_by_category.csv`, when most time is `other`;
  - roofline columns, without an arch file for the GPU;
  - Excel output (its writer fails on these files; CSVs only).
- **Not run on ruppell's files yet:** TraceLens's Analysis agent. It needs an arch file for the GPU, and
  reads one rank and one window (`docs/related-tools.md`).

## Report template

**The Amdahl ceiling** of a site is the most a step can gain if the site cost nothing: `1 / (1 - s)`, where `s`
is the site's kernel time per step of that kind (`Kernel duration (µs) per step` in `kernel_by_step_kind.csv`,
or the weighted query by scope) over the step's period (`steps.csv`). A site at 20% of the period gives at most
1.25 times. It is a ceiling: the host's time and every other kernel stay.

```markdown
# <model> on <workload>: profile at <concurrencies>

**Run.** <GPUs>, <framework version, image>, <seed, workload settings>;
mode <settings> (gates: <passed where, or unvalidated>); ruppell <version or commit>.
**Checks.** <every `ruppell check` criterion: pass, or fail and why>; phase coverage per regime
(<kind: time share, sampled>); sample against load (<running, rows>).

## <concurrency>, <regime>
| rank | site (module) | share, weighted by kind | kernels | step kinds | Amdahl ceiling |
Collectives: transfer <ms> (<kernels>); waiting not used (collective-wait).

## Candidates
1. <site>: <share> per concurrency and regime; <why it is a lever>; limitations: <ids>.

## What this cannot say
<latency, rank skew, host gaps, uncovered kinds, unvalidated parts, anything a check left open>
```

## Evidence

- `docs/limitations.md`: what the traces cannot be trusted for yet, with the measurements behind it.
- `docs/related-tools.md`: TraceLens, what it does on a graph-replayed run, and how ruppell's files fit it.
