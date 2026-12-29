# Features, limitations, and what ruppell is built on

The short list.
The full limitations, with their evidence: [`limitations.md`](limitations.md).

## Features

- **Scope attribution.** Every kernel, eager or replayed from a graph, gets the scope that launched
  it: module path, op, shape.
- **Graph replays joined to their capture.**
  - **By position,** multi-stream graphs included (the runtime's depth-first order, or the classic executor's, level by level).
  - **Checked:** each replayed kernel is matched to its captured launch by name. A replay that fits no
    order is refused, with the reason.
- **Steps on the GPU timeline.** A marker kernel marks each step boundary, and kernels are assigned
  to steps by GPU time, so a CPU running ahead does not matter.
- **What is recorded:** kernels, memory copies, runtime API calls, kernel names and clock pairs, for
  every process and rank of a run.
- **ROCTX ranges** (opt-in, `RUPPELL_NVTX=1`). A replayed kernel takes the range open at
  capture.
- **Collectives,** from the vLLM adapter or from NCCL's and RCCL's own record.
- **Hardware counters** (gray-parrot, opt-in, [`gray-parrot/`](gray-parrot/README.md)):
  - **Per kernel,** graph replays included: served models at TP1 and TP2, and an eager training step.
  - **Per step:** `RUPPELL_COUNTER_SCOPE=step`, one reading per counter step with kernels left
    concurrent.
  - **Derived metrics and the counters table:** per kernel, grid and aten op, with rates and percent of peak
    (`report counters --derived`, `ruppell counters list`, birdeye's `counters` sheet). MFMA FLOPs are the
    tiles' work, padding included.
  - **Device activity over the run** (`RUPPELL_DEVICE_COUNTERS=activity`; 1 kHz):
    - **What it gives:** shader, CU and MFMA busy, HBM GB/s and the clock.
    - **Where:** per step kind in `ruppell report counters` and birdeye's `device_activity` sheet; as rows in the
      viewer and counter tracks in the Chrome export.
    - **Beside it:** the trace's own busy share (`kernel_busy_pct`).
- **CPU op tree** (on by default since 0.11.0, `RUPPELL_CPU_OPS=0` off; [`cpu-ops.md`](cpu-ops.md)): aten ops beside
  the scopes.
  - **Each op's inputs:** types, dims, strides and scalar values.
  - **Replays:** a replayed kernel keeps the ops it was captured under.
  - **vLLM's eager breaks:** each gets its op.
- **Adapters:**
  - plain PyTorch;
  - vLLM's v2 model runner, with graphs or the compiled path (`-O2`). Steps are annotated in vLLM's own format.
    The tool stays out of the API server (`RUPPELL_TRACE_API_SERVER=1` traces it);
  - SGLang's scheduler and model runner (`RUPPELL_SGLANG=1`), with its CUDA graphs and breakable prefill
    graphs, target and drafter apart (v0.5.22 to v1.0.1);
  - DLRM on TorchRec;
  - `torch.compile`'d programs (Inductor): a scope per `record_function` region and per call of a compiled
    program; after the run, `python -m ruppell.adapters.inductor.join RUN` gives each kernel its op.
    `RUPPELL_INDUCTOR` picks the levels: `regions`, `programs` (the join needs it), both (the default), or `0`.
    Tested on PyTorch 2.9, 2.11 and 2.13: the scopes have the same names on each. The compiler's own
    regions, which PyTorch 2.9 opens through the same calls, get no scope.
- **Detail sampling** (`RUPPELL_DETAIL`): kernel records for chosen steps, so a server runs near its
  untraced operating point. DSV4.1 Flash at 5/1000 on 0.12.3 (MI350X, CPU op tree on): the operating point holds
  at C8 and C32, and per-request ITL is within ±1% in every populous bucket ([`limitations.md`](limitations.md)).
- **Workarounds for the platform's bugs,** each with a switch, decided by the ROCm, HIP, RCCL and SDK versions
  found, and recorded in `run.json` (`ruppell workarounds` lists them; [`workarounds.md`](workarounds.md)).
- **Outputs:**
  - a Chrome trace (Perfetto);
  - the census;
  - birdeye's tables, a basic report ([`birdeye.md`](birdeye.md));
  - a TraceLens export ([`tracelens.md`](tracelens.md)), for the analysis recommended in production:
    TraceLens's perf models and inference report run on it.
    It carries steps in vLLM's and SGLang's formats, op inputs, and replays with their capture-time ops;
  - measured arch files for TraceLens's roofline (`python -m ruppell.arch_bench`: MI350X so far);
  - a DuckDB database with SQL and rules ([`run-db.md`](run-db.md));
  - a whole-run viewer, across ranks and runs. It shows each kernel's op
    and inputs, a replay's ops at capture, and device activity rows.
- **A built-in check (the witness):** against `rocprofv3` in the same process.
- **Platform:** ROCm on MI300X, MI350X and MI355X (ROCm 7.0.2 to 7.2.4, 10.0.0 and 10.1.0).

## Limitations

- **Host cost:** about 2 µs per dispatch, which moves a server's operating point. Sample, and never
  compare a traced run's latency with an untraced one.
- **Detail sampling's TTFT cost:** none measurable since 0.12.3, whose detail steps skip steps carrying first
  tokens (vLLM, Qwen3-8B, MI350X: mean TTFT equal to no detail at C8 and C32).
- **Collective time includes waiting** for other ranks, and tracing changes which rank waits.
- **vLLM:** the v2 model runner only, with breakable graphs or `-O2`. Hooks do not fire inside other
  `torch.compile` regions.
- **With the CPU op tree off** (`RUPPELL_CPU_OPS=0`), scopes are modules, not aten ops, and there are no FLOP rates.
- **Kernels called outside torch ops** (direct Triton, TVM-FFI JIT kernels) have only their module scope, so
  the TraceLens export carries no shapes for them.
- **Replays** join only when each replay matches its capture's kernel count and sequence;
  otherwise the graph is refused.
- **Counters:**
  - off by default;
  - **Device activity:**
    - `shader_busy_pct` is averaged over the XCCs, so decode reads below "a kernel is running";
    - **Cost at TP1:** 10 kHz costs 3–4% of throughput, and 1 kHz (the default) is within the spread.
    - **Cost under tensor parallelism:** it follows the rate; at TP2, 1 kHz costs 12–13%, 100 Hz about 1%, 10 Hz
      nothing measurable. So the vLLM and SGLang adapters read at 100 Hz when the process is one of several ranks,
      unless a rate was given.
    - **The clock:** the reads lower a partly busy GPU's clock; on one GPU this costs no throughput.
    - **Where checked:** on MI350X only; the costs on a served Qwen3-8B ([`limitations.md`](limitations.md)).
- **Ranges:**
  - opt-in;
  - a cost per call: measure it on your platform;
  - start/end ranges and marks attribute no kernel.
- **Collective coverage:**
  - RCCL's MSCCL kernels get no record;
  - RCCL's channel events are off by default (a race in RCCL 2.27; a fix is proposed in
    [ROCm/rccl#2194](https://github.com/ROCm/rccl/pull/2194), open, not merged as of 2026-12).
- **Operations:**
  - long runs strain the analysis;
  - a killed worker loses what it recorded after its last flush (every 5 s);
  - a server under `rocprofv3` must be stopped process by process.

## What it is built on

**The ROCm profiler SDK (rocprofiler-sdk)**, loaded through `ROCP_TOOL_LIBRARIES`:
- **Buffer tracing** (lossless): kernel dispatch, memory copy, HIP runtime API.
- **Callback tracing:**
  - HIP runtime API: graph capture begin and end, instantiate, launch, and every launch made while
    capturing;
  - code objects: kernel names;
  - marker API: ROCTX ranges.
- **External correlation ids** (push and pop): scopes and step markers.
- **Counters:** the dispatch counting and device counting services.

**ruppell's own pieces:**
- **The marker library:** a one-thread marker kernel (HIP) for steps.
- **The Python API, over ctypes:** scopes, graph keys, step markers and fields.
- **Adapters:**
  - PyTorch module hooks;
  - the vLLM plugin;
  - the Inductor adapter: `record_function` regions, program-call scopes, Triton's cache pinned;
  - the CPU op tree, through `RecordFunction`.
- **The NCCL and RCCL profiler plugin** (interface v4): collectives.

**Analysis and checking:**
- numpy for the engine;
- DuckDB and pyarrow for the database, SQL and birdeye;
- `rocprofv3` as the witness.

## Upstream

Three of ruppell's features are being proposed to the ROCm profiler SDK
([`upstream.md`](upstream.md)):
- **Graph replays labelled with their capture-time scope:** [ROCm/rocm-systems#14200](https://github.com/ROCm/rocm-systems/issues/14200),
  PRs #14204 and #14211.
- **Steps on GPU time:** [#14201](https://github.com/ROCm/rocm-systems/issues/14201), PR #14207.
- **Scopes with attributes:** [#14202](https://github.com/ROCm/rocm-systems/issues/14202).
