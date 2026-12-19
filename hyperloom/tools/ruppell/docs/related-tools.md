# Related tools: TraceLens, and how ruppell's files fit it

As of 2026-11, from the sources named below. Recheck them when the tools move.

## TraceLens

Source: [`TraceLens/Agent/Analysis/README.md`](https://github.com/AMD-AGI/TraceLens/blob/main/TraceLens/Agent/Analysis/README.md),
`TraceLens/Agent/Profiling/README.md`, and the code on `main` at `054c15a` (2026-11-04:
`examples/custom_workflows/inference_analysis/`, `docs/conceptual/inference-analysis.md`,
`TraceUtils/utils/annotation_utils.py`, `PerfModel/`).

**The short of it.** TraceLens analyses PyTorch-profiler traces, and ruppell writes them
(`ruppell tracelens`, [tracelens.md](tracelens.md)). ruppell records which code launched each kernel,
also when the kernel is replayed from a graph; TraceLens says what that kernel should cost on the
hardware. ruppell has no performance models, and exports to TraceLens for them. TraceLens is the
analysis we recommend in production; ruppell's own report, birdeye, is a basic one that keeps the
viewer self-contained.

**Planned:** TraceLens's projection and performance models inside `ruppell view`, so that a module's
measured time sits beside what TraceLens projects for it on the same hardware.

**What TraceLens is.** An analysis toolkit for `torch.profiler` traces:
- **Deterministic reports:** the perf report by op and category, the multi-rank collective report,
  and comparisons of two reports.
- **Performance models:** a roofline per op from its name, shapes and an arch file for the GPU. Since
  2026-11 they cover DeepSeek-V4's ops under SGLang and vLLM (TraceLens #1150): preshuffle GEMM, the
  MoE stages and sort, the router, MLA decode, FP8-KV sparse decode. 140 op names map to models: 95
  aten, 22 AITER, the rest Primus, flash-attn, vLLM and others.
- **An analysis agent:** an LLM workflow on top of the reports. It takes one rank's trace, generates
  the perf report, prepares data by category, runs analyzers for the system (CPU idle; memcpy and
  blocking communication; fusion) and for nine compute categories, and writes a ranked `analysis.md`
  of bottlenecks: roofline efficiency per kernel, with an impact estimate. It needs a
  `<platform>.json` arch file and aten ops with shapes, which the roofline models key on.
- **A trace-free projection** (TraceLens #1175, #1185): `TraceLens_model_roofline_projection` costs a
  model kernel by kernel from its config and modeling source, with no trace or GPU.

**What ruppell's files give TraceLens.** ruppell records every launch made while a graph is captured,
and joins each replayed kernel to its captured launch ([design.md](design.md)). In the files `ruppell
tracelens` writes:
- **every replayed kernel sits under its op,** with aten names, shapes, strides and scalar arguments
  when the CPU op tree is on ([cpu-ops.md](cpu-ops.md));
- **there is a file a rank,** which the multi-rank collective report reads;
- **a step is the GPU time between two marker kernels,** and its annotation is the framework's own
  where the adapter computed it;
- **the window is picked from the whole run:** ruppell records every engine step's fields, sampled or
  not, so a window can be chosen from the step table and checked against the rest of the run (below,
  "Phase coverage").

**What TraceLens's perf models read that ruppell's export does not carry yet:**
- **The step's request aggregates, where the adapter did not compute them:** for the attention
  roofline, each step's context and generation requests with `sq`, `sk`, `sqsq` and `sqsk`, in vLLM's own
  detailed annotation (upstream since 0.26:
  `execute_<tokens>_context_<n>(sq…sk…sqsq…sqsk…)_generation_<n>(…)`) or SGLang's `step[…]`. Without it
  ruppell names a step `step N kind rR rowsN`.
- **Shapes of kernels called outside torch ops:** Triton, FlashInfer and AITER entry points called
  directly. ruppell gives such a kernel its module scope only.
- **Ops whose trip counts live on the device** (paged top-k, MLA stage 2) stay category-only.

**What is TraceLens's, and not in ruppell:** the performance models and rooflines, the arch files (on
2026-11-04 bundled for MI300X and MI325X; `python -m ruppell.arch_bench` measures one for another
GPU), the analysis agent's ranked findings, and the trace-free projection.

**What has been run on ruppell's files:** TraceLens's deterministic reports, the perf report and the
multi-rank collective report ([tracelens.md](tracelens.md)). The analysis agent has not been run on
them yet. For whoever does, on a serving capture:
- it reads one rank and one window, so pick the window from the whole run's step table, and read the
  collective report for the other ranks;
- its rooflines need an arch file for the GPU the run was recorded on.

## Phase coverage: a profile that misses a phase

**The failure.** A profile window that captures no prefill steps (or too few)
drops that phase's share out of the denominator an optimizer ranks by. On an
agentic serving replay, where prefill steps are few but long, an optimizer
then works on the phase that happened to be captured. A phase the profile did
not capture is unmeasured, not free.

**Detecting it is not enough.** A check that a window holds at least one step
of each phase passes a window that holds one prefill step, however much of the
run's time prefill takes. What ranking needs is the size of the hole: each
phase's share of the run's time against how much of it was sampled, over the
run rather than one window. At C8 on AgentX, 1.1–1.5 requests are in flight
and prefill steps come once per turn, so a short window can hold few or none
by chance.

**What ruppell does about it.** Every engine step's fields (kind, rows,
running requests, context lengths) and its host begin and end times are
recorded, sampled or not. So coverage can be measured, not guessed: each step
kind's share of engine time over every step, against how many of its steps
carry kernel detail. birdeye's `step_coverage` table has it per rank, its
report names a kind that is much of the time with too few traced steps, and
`ruppell check` warns of one.

ruppell's own exposure: detail sampling picks steps by count (5 in every 1000).
So a kind that is few steps but much time, like prefill on agentic replays, can
be under-sampled. `RUPPELL_DETAIL_KINDS` gives such kinds a detail rate of
their own; it needs its own operating-point check, since those steps carry
first tokens.
