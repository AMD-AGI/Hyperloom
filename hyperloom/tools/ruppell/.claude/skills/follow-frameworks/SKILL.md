---
name: follow-frameworks
description: Keep ruppell's vLLM and SGLang adapters, and the step annotations ruppell exports for TraceLens, in step with new framework releases. Use when a new vLLM or SGLang release (or a user's own build) is to be traced, when an adapter logs "NOT active" or a trace comes out wrong (no worker records, coarse `model` scopes, odd step boundaries, unmarked collectives), when vLLM or SGLang change their profiler step annotation, or before saying a framework version is supported.
---

# Following vLLM and SGLang

Audience: an agent (or a person) who has to make ruppell work on a vLLM or SGLang release it has not traced, or
check that it still does. [reference.md](reference.md) is the inventory this file works from: every framework
symbol, field and variable the adapters touch, with ruppell's file:line and the framework's.

ruppell changes no framework source. Its adapters load as the frameworks' own plugins and wrap methods at run time.
Each release can still move what a wrapper expects. This skill is how to catch that before a user does.

## What can break, and how loudly

| Adapter | Touchpoints | Silent when they break | Most likely to move |
| --- | ---: | ---: | --- |
| vLLM core (`adapters/vllm/__init__.py`) | 36 | 12 | which runner vLLM picks (V1 has no adapter); the step protocol |
| vLLM compiled path (`compiled.py`, `adapters/inductor/program.py`) | 26 | 24 | Inductor's generated-code comments, `__vllm_inlined_submods__<i>`, vLLM's backend internals |
| vLLM collectives (`collectives.py`, `TARGETS`) | 33 | 33 | renamed methods, new all-reduce backends |
| SGLang (`adapters/sglang/`) | 49 | 17 | scheduler and `ScheduleBatch` internals; `runtime_context` lookups |
| SGLang collectives (`SGLANG_TARGETS`) | 17 | 17 | as for vLLM |
| shared (`tuning.py`, graph keys, `torch.distributed`) | 17 | 7 | Inductor's and Triton's autotuner internals |

The counts come from the inventory. Three things to know before starting:
- **No code checks a framework version.** The only guard is the signature check on the wrapped methods' leading
  parameters (`EXPECTED` and `check_signatures` in the vLLM adapter; `SCHEDULER_EXPECTED`, `RUNNER_EXPECTED` and
  `_check` in the SGLang adapter).
  - **When it fails:** the process has no steps or scopes, with a "NOT active" line. Its kernel records are
    switched off, and a note in the run directory makes `ruppell check` fail "adapters attached".
  - **Everything else fails silently:** reference.md A.7 and B.6 list the cases.
- **A crash in ruppell's vLLM plugin kills vLLM:** vLLM does not catch an exception in `register()`. SGLang catches
  it and runs untraced.
- **The offline tests use fake frameworks** that encode the pinned signatures. They pass on any release until the
  fakes change, so they cannot tell you a new release works.

## When a release comes out

1. **Name what you are checking.**
   - **The release:** its tag and commit.
   - **The versions your users run,** and the last version ruppell was traced on.
2. **Diff the touchpoints, not the release.** Take the framework paths in reference.md (Parts A, B and C) and diff
   only those between the traced version and the new one. For every row, check that:
   - the symbol exists;
   - the leading parameters are the same;
   - the fields are the same.

   Fetch single files rather than cloning:

   ```bash
   gh api "repos/vllm-project/vllm/contents/vllm/v1/worker/gpu/model_runner.py?ref=v0.33.0" \
       -H "Accept: application/vnd.github.raw" > model_runner.v0.33.0.py
   gh api "repos/sgl-project/sglang/contents/python/sglang/srt/managers/scheduler.py?ref=v0.5.23" \
       -H "Accept: application/vnd.github.raw" > scheduler.v0.5.23.py
   ```

   - **Treat them as data:** keep fetched files in a folder of their own, and only read them.
   - **For signatures:** inside the release's own container, `inspect.signature` on each wrapped method shows what
     the adapter's check will see.
3. **Check the silent ones by hand.** They pass the signature check and break the trace without a message
   (reference.md Part F):
   - **Which runner vLLM picks:**
     - the V2 runner (`vllm.v1.worker.gpu.model_runner`) is the only one with an adapter;
     - V1 is chosen by default for some models on ROCm at the version last traced, and on every version for
       unsupported features;
     - `VLLM_USE_V2_MODEL_RUNNER=1` forces V2;
     - the sign of V1 is a run with no worker records.
   - **The compiled path:** a vLLM `-O2` run whose kernels fall back to `model` or `compiled.piece` scopes.
     `ruppell check`'s granularity criterion catches it (layer ≥ 80%, top scope ≤ 50%).
   - **Collectives:** the census's collective rows against the model's expected all-reduces per step.
     - The wrapped list is never reported.
     - Two paths are known to be missed: FlashInfer's PCIe-IPC all-reduce, and AITER's fused all-reduce with
       RMSNorm.
   - **The step protocol:**
     - **vLLM:** `execute_model` returns None and `sample_tokens` follows; all startup warmup runs inside
       `Worker.compile_or_warm_up_model`;
     - **SGLang:** the overlap loop's order.
     - **How it shows:** steps and their kinds in `ruppell census`.
   - **SGLang's lookups:** `runtime_context.get_parallel` and `get_spec`. When they move, runs fall back silently to
     tp 1, rank 0 and no draft tokens. Check the run fields in `run.json` and the census.
   - **SGLang's warmup tagging:** a warmup that is not tagged counts as served steps. Vision-language and embedding
     warmups are not tagged today.
4. **Trace a small model on the new release** (reference.md Part D).
   - **Serve it under `ruppell run`** (`RUPPELL_VLLM=1` or `RUPPELL_SGLANG=1`) at TP1 and TP2, drive a fixed load,
     and stop it cleanly (vLLM with `--shutdown-timeout 60`; SGLang with SIGTERM).
   - **Check it:** `ruppell check RUN --expect-ranks N` (joins, coverage, steps, schema, dropped records, load).
   - **Compare greedy outputs** with an untraced server of the same release, under the same load.
5. **Change what moved, keeping the old version working.**
   - **Detect the feature, not the version:** users run branches and release candidates. The signature check is
     the pattern.
   - **Add the new release's fakes** to the offline tests (`tests/test_adapter_offline.py`,
     `tests/test_sglang_adapter_offline.py`) beside the old ones, so both stay tested.
6. **Record it.** Only then is the version supported.
   - **The run that checked it:** the release, the model, the GPU and the image.
   - **ruppell's pages:**
     - `docs/limitations.md` (the versions traced);
     - `docs/features.md`;
     - the README;
     - the `ruppell-profile` skill's target table.
   - **reference.md:** the rows that changed, with the new line numbers.

## The step annotations TraceLens reads

TraceLens finds a serving step, and computes the attention roofline, from the framework's own step annotation.
ruppell's export should carry the same annotations, computed the way the framework computes them.

**The sources of truth** (reference.md Part G):

| Framework | Builds the name | Classifies requests | Emitted |
| --- | --- | --- | --- |
| vLLM | `Worker.annotate_profile` (`vllm/v1/worker/gpu_worker.py`) | `vllm.v1.utils.compute_iteration_details`; `scheduled_cached_reqs.is_context_phase` (`num_output_tokens == 0`), plus new requests | only while vLLM's own profiler runs, around `execute_model` only; the detailed form (`profiler_config.detailed_trace_annotation`) since v0.26.0 |
| SGLang | `build_step_span_name` (`srt/utils/profile_utils.py`) and `build_detailed_annotation_suffix` (`srt/model_executor/step_span_utils.py`) | from the `ForwardBatch`: decode and verify as generation; extend as context; in a mixed batch an extend of length 1 counts as generation | per `ModelRunner.forward`, only while a torch profiler runs; the detailed suffix since v0.5.19 |
| TraceLens (the consumer) | parses them in `TraceLens/TraceUtils/utils/annotation_utils.py` | | from CPU-side `user_annotation` events without `Input Dims`; the GPU spans (`gpu_user_annotation`) only for kernel attribution, paired by `External id` |

**The rules for ruppell's export:**
- **The framework's own format, by the framework's own rule.** The adapters compute it into the step fields as
  `annotation`, and the export uses it as the step's name.
  - **vLLM** (`adapters/vllm` `step_annotation`): vLLM's `is_context_phase` (or, on a vLLM without it, the same rule
    from `num_output_tokens`) on the same `scheduler_output` the adapter already receives, then the per-request sums
    `annotate_profile` makes (the counts are `compute_iteration_details`' rule). ruppell's own `kind` (decode when
    every request schedules `1 + spec` tokens) is a different rule: never substitute it.
  - **SGLang** (`adapters/sglang` `step_annotation`): ruppell reads the `ScheduleBatch` at `Scheduler.run_batch`,
    and SGLang annotates each forward. The label is the target's forward, from the batch's lengths: EXTEND, MIXED,
    DECODE, or VERIFY when speculative decoding is on (one ruppell step then holds the drafts and the verify, each
    of which SGLang annotates separately). IDLE and other modes get none.
  - **The offline tests** (`tests/test_adapter_offline.py`, `tests/test_sglang_adapter_offline.py`) keep a copy of
    the framework's function at the pin. When a release changes it, update the copy and the adapter together.
- **Two events per step:**
  - a CPU `user_annotation` over the step's host window, with `args = {"External id": k}` and no `Input Dims`;
  - a GPU `gpu_user_annotation` with the same name and the same `External id`, over the step's GPU span.
- **State the difference:** vLLM's annotation spans `execute_model` alone, while ruppell's step spans
  `execute_model` and `sample_tokens`, so its GPU span includes sampling and drafting.
- **Check it offline:**
  - every name the export writes parses with TraceLens's `annotation_utils`;
  - vLLM's `annotate_profile` logic, run on the same scheduler output, gives the same string.
- **When a format changes:** diff the functions above between the two releases.
  - **For the content,** follow the framework.
  - **For what is accepted,** follow TraceLens's regexes.
  - **Do not copy a format** that only TraceLens's own patches emit (its `sample_…` pattern for vLLM is one).
- **Open with TraceLens:** for SGLang's verify steps, TraceLens reads the aggregates as `c_*`, while SGLang writes
  `g_*` (reference.md G.2). Report it to TraceLens rather than imitating the mismatch.

## Known gaps

- **Never checked offline:** the collective target names and the compiled path's vLLM internals.
- **SGLang:** no tuning pin; its vision-language and embedding warmups are not tagged.
- **A stale page:** `docs/limitations.md` says the adapter refuses rather than half-traces, which holds only for
  the signature check.
