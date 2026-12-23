---
name: ruppell-profile
description: Profile LLM serving with ruppell (graph-aware GPU tracing with module and aten attribution), check that the trace can be trusted, reconcile its limitations, read it with TraceLens's reports, and rank optimization sites. Routes to target-specific instructions (vLLM's v2 model runner on ROCm; SGLang v0.5.22, an adapter checked on small models; MLPerf DLRMv4 training on MI350X, a training adapter) and says what to build and validate for any other target. Use when asked to profile, trace or find bottlenecks in model serving or DLRMv4 training, or to read a ruppell run.
---

# Profiling model serving with ruppell

Audience: an agent (or a person) asked "where does the time go, and what
should we optimize?" for a model server. Read this file, then the route for
your target; look things up in [reference.md](reference.md).

ruppell records every GPU kernel a program runs, including kernels replayed
from captured graphs, and attributes each to the module (and, with the CPU op
tree, the aten op) that launched it, per engine step. Tracing changes what it
measures. How much, and in which numbers, has to be measured for each
target. Most of this skill is about that: which numbers from a traced run
may be used, and for what.

## Route by target

A target is a framework and version, a model, a workload, and a platform.
Find yours; if no row matches exactly, what differs decides what you must do
first ([new-target.md](new-target.md)).

| target | status | follow |
| --- | --- | --- |
| vLLM (v2 model runner) serving DeepSeek V4.1 Flash at TP4, ROCm (MI350X), an agentic replay at C8 and C32 | a profiling mode (`RUPPELL_DETAIL=5/1000` with `RUPPELL_DETAIL_KINDS=mixed,prefill`): C32 throughput −2.5%, C8 in flight +0.7%; correctness checked; limits measured | [reference.md](reference.md) and [new-target.md](new-target.md), "Same stack, different load" |
| the same stack, another model, workload, concurrency or MI355X | the adapter works; gates not run for that load | [new-target.md](new-target.md), "Same stack, different load" |
| another model on vLLM, another vLLM version | not validated | [new-target.md](new-target.md) |
| MLPerf DLRMv4 training (TorchRec, HSTU on Yambda-5b, eager), ROCm (MI350X), one node, 8 ranks | the `dlrm` adapter (`RUPPELL_DLRM=1`), with backward attribution; attribution, witness and overhead checked | [docs/adapting-frameworks.md](../../../docs/adapting-frameworks.md), "A training loop: the DLRMv4 adapter" |
| the same DLRMv4 training on MI355X, on more than one node, or on another training code version | the adapter is unchanged; not traced there | [new-target.md](new-target.md), "Same stack, different load", after the DLRMv4 row above |
| SGLang v0.5.22 (`RUPPELL_SGLANG=1`), ROCm 7.2.4 (MI350X) | the adapter passes `ruppell check` on Qwen3-0.6B and Qwen3-8B at TP1 and TP2; no operating-point gate; no production model or workload yet | [targets/sglang.md](targets/sglang.md), then [new-target.md](new-target.md), "Same stack, different load" |
| another SGLang version | the adapter refuses a scheduler or model runner whose signatures moved | the [follow-frameworks](../follow-frameworks/SKILL.md) skill |
| ATOM, another training loop | no adapter | [new-target.md](new-target.md), "Another framework" |

## General recommendations (any target)

1. **Know what the mode does to the server.** Tracing is for finding where
   to optimize, not for benchmarking: a traced server
   that runs slower is acceptable. What a profile needs is:
   - the same GPU program (the GPU-program check);
   - kernel times that carry over (kernel-time parity);
   - a load close to the untraced one.

   The operating-point measurement says how close the load is; report it
   with the profile, and say what moved (C32 throughput −2.5% is a slower
   server; in-flight far off is another batching regime). A mode never
   tested on your target is unvalidated: say so beside every number.
2. **Check before you read.** Run `ruppell check` (joins, coverage,
   steps, schema, dropped records, load) and the phase coverage before
   quoting any share. A failed or not-run check travels with every number
   it affects. `ruppell birdeye`, `rules` and `sql` carry the run's verdict
   with their output (`birdeye.json`'s `check`, the line under
   `REPORT.md`'s title that begins `Check of the whole run:`): read it
   before the tables. It is the whole run's, not the window's, and "from
   the run database" means the criteria that need the client's file were
   not run: run `ruppell check` with it. `profile.json`, beside the report,
   has the same facts as keys (the check, the window, the steps by kind, the
   requests in flight, the shares by op and module, the largest kernels):
   take a number from it rather than from the report's prose.
3. **Know what the sample holds.** Sampling by step count starves kinds of
   step that are few but long (prefill, mixed batches). Compare each kind's
   share of engine time over every step with its sampled count. Trace the
   long kinds on purpose (`RUPPELL_DETAIL_KINDS`) and weight each kind by
   its steps. A profile that silently drops a phase steers optimization to
   the phase it happened to capture.
4. **Rank by GPU kernel time, weighted by step kind, per regime.** Not by:
   - collective waiting;
   - host step time of traced steps;
   - a timeline that counts unsampled gaps as idle;
   - a categorizer that does not know the model's kernels.
5. **Collectives: transfer, not wait.** A collective kernel's time is
   transfer plus waiting for the slowest rank, and any tracer moves which
   rank is slowest. Use each launch's shortest duration across ranks.
6. **Latency, throughput and host-side behaviour come from untraced runs.**
   Tracing slows the host. The operating-point gate says the load is kept,
   not the latency.
7. **Make run-time choices reproducible before comparing.** Kernels chosen
   by timing (Inductor, `@triton.autotune`, a library's own tuner) must be
   pinned across ranks and servers (`RUPPELL_TUNING`), or a traced and an
   untraced server run different programs.
8. **Know the workload before reading its profile.** The load regimes
   (C32 at seed 42 is two regimes), what each concurrency actually puts in
   flight, and what the benchmark sends. Report every regime and
   concurrency separately; never pool them.
9. **A kernel share is not a serving gain.** Give the Amdahl ceiling, and
   say an A/B decides.
10. **Report a gate as it stands.** If it cannot be evaluated or looks
    wrong, say so and still report it; never change it to fit the result.

## Workflow (any target)

1. **Route.** Find the target above. If it is not validated, do the work in
   [new-target.md](new-target.md) first, or label the profile unvalidated.
2. **Choose the mode and the load.** From the route row or file: the mode that
   passed; the workload, concurrency, seed and duration; the regimes.
3. **Run.** The route file's recipe, or by hand ([reference.md](reference.md#running-by-hand)).
4. **Check.** `ruppell check`, phase coverage, and the sampled load against
   the whole run's ([reference.md](reference.md#checks)). `check` and the
   census read the run database, a process at a time: for what each costs
   on a capture of tens of GB, see
   [docs/analysing-a-run.md](../../../docs/analysing-a-run.md). A
   failed criterion prints what to do under it (`do:`). A command that
   refuses prints one line, `ruppell <command>: <message>`, and exits 2:
   find the message in [docs/refusals.md](../../../docs/refusals.md) before
   writing a script around it.
5. **Read.** `ruppell birdeye` over the regime's window (`--window`): kernel
   time per regime and rank, weighted by step kind; collectives by transfer
   ([reference.md](reference.md#outputs)).
6. **Reconcile.** Every number against the limitations
   ([reference.md](reference.md#reconciling-the-limitations)), with the
   target's measured values.
7. **Read it with TraceLens**, using only the reports that hold on these
   files ([reference.md](reference.md#tracelens)).
8. **Rank and report** with the template
   ([reference.md](reference.md#report-template)). Say which numbers are
   measured and which inferred.

## Improving it

If a limitation blocks the question you were asked, [new-target.md](new-target.md)
lists what would lift it and how to contribute it to this repository.
