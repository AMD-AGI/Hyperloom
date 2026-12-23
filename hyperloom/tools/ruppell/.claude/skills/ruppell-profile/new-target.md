# A target without a route: what to build, what to validate, how to contribute

Read this when your target (framework and version, model, workload,
platform) is not in [SKILL.md](SKILL.md)'s routing table, or when a
limitation blocks the question you were asked. The first row of that table,
vLLM serving DeepSeek V4.1 Flash on ROCm, went through every step below.

Until a target has been through the steps below, a profile of it is
**unvalidated**. Say so beside every number; do not rank optimization sites
from it as if it were not.

## Start from what differs

| what differs from the validated route | do | effort |
| --- | --- | --- |
| workload, concurrency, seed, duration | "Same stack, different load" | a few GPU-days |
| GPU of the same family (MI355X), ROCm version | "Same stack, different load", plus the platform facts | a few GPU-days |
| model, on the same vLLM | "Another model" | days |
| vLLM version | "Another framework version" | days |
| framework (ATOM, a training loop other than DLRMv4) | "Another framework" | weeks |
| SGLang: v0.5.22 | [targets/sglang.md](targets/sglang.md), then "Same stack, different load" | a few GPU-days |
| SGLang: another version | the [follow-frameworks](../follow-frameworks/SKILL.md) skill, then the row above | days |

## Same stack, different load

The adapter and runtime are unchanged. What changes is what tracing costs
and what the sample holds.

1. **Characterize the workload first:**
   - what the client sends;
   - what each concurrency actually puts in flight;
   - the regimes (a replayed trace can pace its load in phases: the same
     concurrency can be client-limited first and server-limited later);
   - the step kinds and their shares of engine time.
2. **Define the regimes** as phases of the run: `--phase NAME=START:END` on
   `ruppell census` and `ruppell check`, or the client's phases file
   (`--aiperf`). For a regime's tables, cut birdeye with `--window START:END`,
   one call per regime: on birdeye `--phase` only names rows of the step
   tables, and cuts nothing.
3. **Run the operating-point gate for the mode at this load.** Tracing cost
   is per traced dispatch, so it depends on the step rate and on which kinds
   are traced. Run the same server untraced and traced, alternating on one
   node, three of each, under the same seeded load, and compare throughput,
   per-token latency and the in-flight count.
4. **Choose `RUPPELL_DETAIL_KINDS` from the phase coverage** of a first
   5/1000 run: every kind with a real share of time needs samples.
5. **Correctness:** a traced and an untraced server run the same GPU program
   (the same kernels per step, as an independent collector sees them), with
   `RUPPELL_TUNING` pinning run-time choices. Rerun it if the serve flags
   change.
6. **Write a route file** in `targets/`, with the mode table, run commands,
   measured limits and quirks, and add a row to SKILL.md's table.

## Another model (same vLLM)

The adapter hooks every module generically; whether that covers the model
has to be shown.

1. **Facts first** (`docs/adapting-frameworks.md`, "Process" step 1):
   - Do module forward hooks fire inside graph captures?
   - Which subsystems capture graphs (target, drafter, encoder)?
   - What runs at startup?
2. **`ruppell check` on a short serve:**
   - Registry: every replay joined.
   - Coverage: decode GPU time on a (layer, op) key ≥ 95%. Custom ops
     outside any hooked module land in `runner` or nowhere.
   - Granularity: decode GPU time on a layer ≥ 80%, and on the largest
     single scope ≤ 50%. A compiled region (`torch.compile`) passes coverage
     with all its time on the scope around it, and fails this.
   - Steps and fingerprints across ranks.
3. **Collectives.** Check `ruppell.limits.COLLECTIVE` recognizes the model's
   communication kernels (FlashInfer, custom all-reduce, all-to-all for
   expert parallelism). Add the names, with a test, if not.
4. **Tuning.** Check the model's run-time tuners are pinned by
   `RUPPELL_TUNING` (Inductor and Triton are); a library's own tuner needs
   its own pin (development in `python/ruppell/adapters/tuning.py`).
5. **Correctness:**
   - identical greedy outputs where the model is reproducible;
   - otherwise the GPU-program check;
   - either way, control against control first, to know what the check
     reads with nothing traced.
6. **Then the gates at the load**, as in "Same stack, different load".

## Another framework version

The adapter checks every signature it wraps and refuses to trace when one
moved (`check_signatures`). Update the wrappers for the new version, keep
the old one working, and rerun `ruppell check` on a small model (the
[follow-frameworks](../follow-frameworks/SKILL.md) skill).

## Another platform

- **MI355X or another ROCm.** Record the platform facts (ROCm, profiler
  SDK versions), rerun `ruppell check` and the gates. Results from MI350X do
  not carry over.

## Another framework

Write an adapter: `docs/adapting-frameworks.md` gives the process, what an
adapter provides, and what bit us in vLLM. An adapter provides:
- **Run fields:** model, TP, rank, role.
- **Scopes:** for every kernel.
- **Graph keys:** for every capture.
- **Engine steps:** with the workload's fields; the kind is what kind-aware
  sampling uses.
- **Named startup steps.**
- **Reproducible run-time choices:** the tuning pin.
- **Detail sampling hooks.**

The SGLang adapter (`python/ruppell/adapters/sglang/`, [targets/sglang.md](targets/sglang.md))
is a worked second example: the facts came first, then the adapter. Then every step of
"Another model" and "Same stack, different load".

## What would make profiling better (any target)

Open work, where each piece goes, and how it would be validated. Pick what
blocks your question.

| development | lifts | where | validated by |
| --- | --- | --- | --- |
| **parity in the sampled modes** | whether kernel times in sampled steps match untraced ones (measured at full detail only) | a parity check with sampling that covers first-token steps | kernel parity, control against control alongside |
| **host-time inflation per step** | a correction for always-traced kinds' step times | the tool's own intervals (`self.bin`, recorded, not exported) in the census | a sampled run's step times against a lower-rate run's |
| **aten op for Triton kernels launched from Python** | 19–24% of DeepSeek V4.1 Flash's kernel time has no aten op | a hook on Triton's launcher emitting an op record (`python/ruppell/`, `runtime/src/cpu_ops.cpp`) | `(no op)` share falls; offline test with a fake launcher |
| **finer runner scopes** | coverage (just under 95% on some ranks at C8) | `adapters/vllm` `_runner_scope` | the coverage check |
| **rank skew without the tracer's distortion** | per-rank collective waiting is untrusted | an untraced measurement design (open question: anything that times kernels is a tracer) | control against control of the skew itself |
| **kernel categories for TraceLens** | 78–79% of DeepSeek V4.1 Flash's time is `other`; no roofline for MI350X/MI355X | a category map for AITER, Triton and custom HIP kernels, and arch files, contributed upstream to TraceLens (or a ruppell-side map in the exporter) | TraceLens's category report on a known run |
| **regimes from the load** | hand-set phases | the census | offline test; agreement with the workload characterization |
| **large traces** | JSON size | Perfetto protobuf output | viewers open it |

## How to contribute

This repository's rules are in `AGENTS.md`; the ones that matter most:
- **Evidence travels with the change.** A change that affects what ruppell
  records is checked against an independent collector (the witness) on real
  work. Coverage is stated. Cost is measured by a paired A/B, not assumed.
- **Refuse rather than guess.** A join, a sample or a check whose
  preconditions do not hold refuses and says why.
- **One change per commit**, layers separate (the runtime knows nothing of a
  framework; an adapter knows nothing of a workload).

The steps:
1. **Branch** from `main`; open a pull request (the maintainers merge).
2. **Offline tests** pass, and new code has one: every `tests/test_*.py` and
   `tests/gp/test_*_offline.py` ([tests/README.md](../../../tests/README.md)).
3. **GPU validation.** `ruppell check` on a traced run, the witness against
   an independent collector, and a paired cost A/B; state the GPU, the
   framework version and the image beside the numbers.
4. **Update the skill.**
   - A new target gets a route file in `targets/` and a row in SKILL.md.
   - A new limitation goes in `python/ruppell/limits.py`, in reference.md
     and in `docs/limitations.md`.
5. **Propose gates; do not set them.** Propose a gate or a change to one,
   with its evidence.
6. **No secrets.** Before committing, scan for keys and tokens.
