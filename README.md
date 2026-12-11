# ROCm Hyperloom

[![Tests](https://github.com/AMD-AGI/Hyperloom/actions/workflows/tests-coverage.yml/badge.svg)](https://github.com/AMD-AGI/Hyperloom/actions/workflows/tests-coverage.yml)
[![Lint](https://github.com/AMD-AGI/Hyperloom/actions/workflows/lint.yml/badge.svg)](https://github.com/AMD-AGI/Hyperloom/actions/workflows/lint.yml)
[![Version](https://img.shields.io/badge/version-1.2.1-blue)](https://github.com/AMD-AGI/Hyperloom/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/AMD-AGI/Hyperloom/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/AMD-AGI/Hyperloom/blob/main/pyproject.toml)

**ROCm™ Hyperloom** is a multi-agent harness that autonomously optimizes inference
on AMD Instinct™ and AMD Radeon™ GPUs. It profiles each workload, searches framework
and kernel optimizations, validates every candidate end to end, and carries proven
results into a recipe knowledge base — without per-model human tuning.

It supports text generation, image generation, and custom pipelines on vLLM,
SGLang, and xDiT.

<p align="center"><img width="700" alt="Hyperloom architecture" src="https://raw.githubusercontent.com/AMD-AGI/Hyperloom/main/docs/images/Hyperloom_architecture.png" /></p>

## Merged upstream

Hyperloom found each of these in a real optimization session on AMD Instinct GPUs, and vLLM or
SGLang merged it. The numbers are quoted from the linked PR and were measured on the upstream
revision it names; the PR also carries the benchmark commands, the accuracy checks, and the
operating points where the gain does not apply.

| Upstream PR | Merged | Model / workload | GPU | Measured effect |
|-------|------|-------|------|-------|
| [sglang#41071](https://github.com/sgl-project/sglang/pull/41071) | 2026-10-10 | Qwen3-32B-FP8, 1024 in / 512 out, concurrency 4 | MI300X | +314 % output tok/s against the untuned Triton default; made the gfx942 default by sglang#43815 |
| [sglang#50196](https://github.com/sgl-project/sglang/pull/50196) | 2026-11-17 | GLM-5.3-Flash FP8, InferenceX AgentX trace replay, concurrency 4, TP=4, EP=4, EAGLE with a simulated acceptance length of 3.6 | MI300X | +123 % E2E-normalized interactivity P50, and 5312.5 against 3169.3 tok/s per GPU; about +10 % P50 at concurrency 24 with HiCache, on top of a Triton mHC path |
| [sglang#43815](https://github.com/sgl-project/sglang/pull/43815) | 2026-10-27 | Qwen3-235B-A22B-Instruct-2507-FP8, 1024 in / 512 out, concurrency 4, TP=4 | MI325X | +118 % output tok/s, and +28 % at concurrency 128 |
| [vllm#58539](https://github.com/vllm-project/vllm/pull/58539) | 2026-09-30 | DeepSeek-V4.1-Flash, 307 in / 23 out, TP=2 | MI355X | +53.9 % total tok/s, −37.0 % mean TTFT |
| [sglang#47042](https://github.com/sgl-project/sglang/pull/47042) | 2026-11-02 | Llama-3.1-8B-Instruct, 1024 in / 1024 out, concurrency 256 | MI355X | +45.9 % output tok/s, −35.1 % median TPOT; +8.2 % at concurrency 64 |
| [sglang#45295](https://github.com/sgl-project/sglang/pull/45295) | 2026-10-29 | Gemma 3 12B it, 12288 in / 2048 out, concurrency 128 | MI325X | +14 % output tok/s, from more KV capacity for the full-attention layers |
| [sglang#46528](https://github.com/sgl-project/sglang/pull/46528) | 2026-10-27 | fp8-KV checkpoints with calibrated KV scales, such as Llama-3.1-8B-Instruct-FP8-KV | MI355X, MI325X | Correctness: the default aiter backend produced garbage with no flag set, GSM8K 0.000; now 0.760 |
| [vllm#57108](https://github.com/vllm-project/vllm/pull/57108) | 2026-10-10 | Block-FP8 checkpoint missing a weight scale | MI300X, MI325X | Correctness: a checkpoint that had served garbage (GSM8K 0.00) now fails the load and names the parameter |

62 Hyperloom optimizations are merged upstream as of 2026-12-02, 34 for throughput and 28 for
correctness; the eight with the largest measured effect are above.
[Upstream optimizations merged into vLLM and SGLang](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/upstream-results.md)
has the full list, the per-row caveats, and the rule for what enters it.

If Hyperloom is useful to you, starring this repository helps others find it.

## Why Hyperloom

Serving efficiency determines hardware capacity, latency, and operating cost.
Tuning a workload across serving configuration, framework source, and GPU kernels
has traditionally taken weeks from a scarce specialist pool, and that work
repeats for every new model, framework release, and accelerator generation.

Handing the same loop to an LLM is not enough. A real session runs for hundreds
of turns, starts and stops many inference servers, and edits a serving
framework's source tree. Left as the only source of truth, the model drifts from
the original goal, rediscovers the same dead ends on every run, and can apply
unsafe patches. Hyperloom is the harness around that loop: it keeps the mission
grounded, reuses what earlier sessions already learned, and bounds what an agent
is allowed to change.

## How it works

A session is a closed loop: **input → optimize → validate → learn**.

```text
PRELUDE → EXPLORE → FINAL → CLOSE
```

The search is a tree of branches. Each branch is worked by one specialist agent;
an integration branch collects the changes that hold up together, and FINAL
chooses between it and the best single branch.

| Phase | What it does |
|-------|----------------|
| **Prelude** | Measures a stock baseline (the anchor for every later comparison, and the noise bar a gain must clear), profiles it so the specialists know where the time goes, and replays the closest recipe from the knowledge base. |
| **Explore** | Specialists work on their branches in parallel, each in its own worktree: serving flags, environment, framework source and kernels. Every candidate is measured end to end in a fresh sandbox. A judge decides which branches go on and which open, and an integrator merges the gains that combine. |
| **Final** | Validates the integration head and the best single branch with a cold-start reproduction, a concurrency sweep and every regression case, and chooses one. |
| **Close** | Records why the session stopped, writes the chosen recipe to the knowledge base, and writes the final report and machine-readable session artifacts. |

Benchmarks are run by the toolbox, not by the model. A gain an agent predicts
never decides a keep: a measured gain must clear the session's noise bar and be
confirmed on another sandbox, and keep the accuracy gate, before it lands on its
branch. A merge is tested again on the integration head with its regression
cases, so nothing on the integration branch is ever reverted.

See the [optimization loop](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/conceptual/optimization-loop.md) for each
phase, how a candidate is judged, and the files a session leaves.

### Multi-agent harness

The scheduler runs the session and holds its caps; LLM roles bring judgement
inside them:

| Role | When it runs | How it keeps the run on-goal |
|------|----------------|------------------------------|
| **Specialist** | One per branch, for as long as the branch is open | A long-running agent that writes changes and submits tests; the rule gate, not the specialist, decides from the measurement what lands on its branch |
| **Judge** | Every judge interval (10 minutes by default), and at once when an event changes what the branches are worth | Reads each branch's measured progress and the budget left, and decides each branch's test concurrency, which branches stop and which open; the scheduler applies the decision within its caps |

The judge decides where to look; the measurement decides what stays. A
candidate that carries patches is compiled and imported before it is given cards,
and a refused candidate names the rule it broke so the next attempt is a fix, not
a repeat.

### Recipe knowledge base

Every session reads the recipe knowledge base (Recipe KB) before it starts and
writes back when it finishes. A row stores the winning configuration, measured
throughput, useful lessons, and failures worth remembering. Lookup matches the
session's model, hardware, framework, model type, architecture and precision,
and takes a recipe measured on another framework version too, so the previous
release's champion can warm-start the next run. Past failures are evidence in
prompt context, not hard disqualifiers; what *enters* the KB is strict, because a
bad entry outlives the run that created it.

Profiling and bottleneck analysis are Hyperloom's own trace digest, over traces
collected by the profile rounds of
[InferenceSuite](docs/reference/inference-suite.md), the in-tree package that
runs every benchmark round. Long-horizon search and
the knowledge base are described further in
[Arbor](https://arxiv.org/abs/2606.12563).

## Supported features

| Feature | Options |
|------|-------|
| Workload | Text generation, image generation, and custom / scriptable pipelines |
| Platform | Instinct MI300X, MI325X, MI355X validated; Radeon AI PRO R9700, Radeon AI PRO R9600D, Radeon PRO W7900 and Radeon PRO W7900D with the frameworks the [compatibility matrix](docs/compatibility.rst) lists for each; any other AMD GPU `amd-smi` describes runs untested |
| Framework | SGLang, vLLM, xDiT |
| Kernel language | HIP, Triton, FlyDSL |
| Kernel backends | KernelForge (in dev sandboxes, `--dev-leases`), GEAK (as an autonomous agent, `--autonomous-agent`) |
| LLM backend | Claude, Codex, DeepSeek Harness (opt-in) |

## Get started

| Goal | Guide |
|------|-------|
| Set up Hyperloom and run a demo | [Quickstart](https://github.com/AMD-AGI/Hyperloom/blob/main/examples/README.md) |
| Launch and monitor a session | [Run a Hyperloom session](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/how-to/run-multibranch.md) |
| Understand the algorithm | [Optimization loop](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/conceptual/optimization-loop.md) |
| Upgrade from an earlier release | [Upgrade guide](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/reference/upgrade.md) |

```bash
hyperloom run --model /path/to/model
```

## Documentation

| Topic | Link |
|-------|------|
| ROCm Docs | [Hyperloom](https://rocm.docs.amd.com/projects/hyperloom/en/latest/index.html) |
| Authentication and credentials | [Authentication & credentials](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/reference/authentication.md) |
| Environment variables | [Environment variables](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/reference/environment-variables.md) |
| Components | [Components](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/components/index.md) |
| Compatibility | [Compatibility matrix](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/compatibility.rst) |
| Troubleshooting | [Troubleshooting](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/reference/troubleshooting.md) |
| Operations | [Operations & self-hosting](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/reference/operations.md) |
| Session output schema | [`session_breakdown.json`](https://github.com/AMD-AGI/Hyperloom/blob/main/docs/reference/session-breakdown.md) |

## File issues and feedback

If you encounter problems or bugs while running Hyperloom, open an
[issue](https://github.com/AMD-AGI/Hyperloom/issues/new/choose), or send
feedback through the
[beta survey](https://www.feedback.amd.com/se/5A1E27D2004A9E15).

---

## Developer entry points

- Runtime package: `src/hyperloom/`
- Contributor & AI authoring contract: [`AGENTS.md`](https://github.com/AMD-AGI/Hyperloom/blob/main/AGENTS.md)
- Agent launch instructions: [`src/hyperloom/skills/hyperloom-run/SKILL.md`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/skills/hyperloom-run/SKILL.md)
- CLI entry point: `hyperloom <command>` (or `python -m hyperloom <command>`)
- Compute-partition sweep: `python3 scripts/partition_mode_sweep.py` — sets each
  AMD partition mode (`SPX`/`DPX`/`QPX`/`CPX`) on one card in turn, runs the same
  benchmark on every partition that mode creates, sums the throughput and restores
  the entry mode. Answers which shape a workload wants before a session commits to
  one; a session itself never sets the mode. Needs privilege for the set, so
  it is a script rather than part of the loop.
- Platform tuning audit: `python3 scripts/platform_audit.py` — checks the host CPU
  tuning that silently changes benchmark results. Judges Core Performance Boost and
  the cpufreq governor against [AMD's BIOS & Workload Tuning Guide for EPYC 9004][58011];
  records determinism, SMT and NPS without a verdict, because chapter 5 varies those
  by workload or the OS layer can only infer them. Reads `/sys`, `/proc` and — as
  root — the HWCR MSR; no credentials, nothing written. Exit `0` on target, `1` a
  knob is wrong, `2` unresolved, which CI should treat as missing coverage rather
  than as a failure. The BIOS-only knobs are not reachable this way; see below.
- BIOS audit over the BMC: `sudo python3 scripts/platform_audit_bmc.py --bmc-user <ro>`
  — covers the three knobs the OS cannot see (High Performance profile, APBDIS, DF
  C-states), targeted per [58011][58011] §4.2.1, §4.4.3 and §4.4.4. Without
  `--bmc-user` it refuses to run unless `--allow-account-creation` is passed, because
  that path **mints a temporary ADMINISTRATOR account on the BMC**; exit `3` means
  such an account was left enabled or could not be confirmed revoked, and should page
  someone. The script's docstring has the account lifecycle and the rest of the exit
  codes.
- Documentation source: `docs/`

[58011]: https://docs.amd.com/v/u/en-US/58011-epyc-9004-tg-bios-and-workload

For contribution workflow, testing, and linting, see
[`CONTRIBUTING.md`](https://github.com/AMD-AGI/Hyperloom/blob/main/CONTRIBUTING.md).

---

## Licensing

Hyperloom is released under the **MIT License**. The full license text
is in [`LICENSE`](https://github.com/AMD-AGI/Hyperloom/blob/main/LICENSE).

You may use Hyperloom commercially, modify it, and distribute it under
the terms of the MIT license, provided the copyright notice and the
permission notice are retained in all copies or substantial portions of
the software.

Third-party tools and agents (Claude Code, Codex, DeepSeek Harness, and Cursor)
that Hyperloom invokes are governed by their own separate license terms
and are NOT covered by the MIT license above — see the "Third-party
tools and agents" section in [`THIRD_PARTY.md`](https://github.com/AMD-AGI/Hyperloom/blob/main/THIRD_PARTY.md). You are responsible
for reviewing and complying with each tool's individual license.

A few files distributed *inside* Hyperloom are also third-party — reference
kernels and a Triton oracle carried in forge's knowledge base and examples.
They keep their own licences; [`THIRD_PARTY.md`](https://github.com/AMD-AGI/Hyperloom/blob/main/THIRD_PARTY.md) lists them and
`REUSE.toml` carries the machine-readable form.

For security-relevant issues, see [`SECURITY.md`](https://github.com/AMD-AGI/Hyperloom/blob/main/SECURITY.md). For
contribution conventions, see [`CONTRIBUTING.md`](https://github.com/AMD-AGI/Hyperloom/blob/main/CONTRIBUTING.md).
