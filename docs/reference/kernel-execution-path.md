---
myst:
    html_meta:
        "description": "Understand who runs kernel optimization in a Hyperloom session. Covers the specialists and KernelForge, communication operators, trace analysis, toolkit installation and where the trace digest is written."
        "keywords": "Hyperloom, kernel optimization, GEAK, Forge, kernel execution, AMD GPU, ROCm, specialist, trace digest, rewrite controller"
---

# Hyperloom kernel optimization execution path

Kernel work in Hyperloom is done by the agents a session runs: its
specialists, with KernelForge's tools, and GEAK on an autonomous branch.
Hyperloom's own part is the trace digest they read and the measurement their
patches are judged by.

## Who runs kernel work

A specialist runs the kernel tools itself, in the
sandbox it leases from the toolbox: KernelForge's `forge-fuse`, `forge-loop`
and `forge-rewrite-by-flydsl`, each as `python -m kernelforge.cli <command>`
on a copy of its worktree, as its prompt (`specialist/prompts.py`) tells it.
It applies the patch Forge publishes to its worktree and submits a test;
Forge's own timings never enter the gate. A trace reaches it through the
toolbox's `trace` tool (see [Trace analysis](#trace-analysis)). GEAK runs only
as the agent of an autonomous branch (see [GEAK](../components/geak.md)).

## Communication operators

Collectives are ordinary rewrite targets. The trace digest lists a collective
kernel in its op table (`ops.csv`) like any other op row, in the
`Communication` category. A vendor RCCL/NCCL kernel has no rewritable source:
the library is an opaque binary. The controller's opportunity analysis reads the other rows
like any candidate, locates their source itself, and decides whether to publish
a task for them.

What separates such a task is only its measurement harness: it declares
`world_size`, the controller forwards `--nproc-per-node` to forge-loop, and the
task preparer authors a driver that launches its own ranks, checks correctness
against the matching `torch.distributed` collective, and reduces latency and SNR
across ranks before reporting.

## Trace analysis

The toolbox's `trace` tool (`toolbox/tools/trace.py`) digests the trace a
profile test left, in process with no LLM
(`trace_analysis/hl_trace/digest.py`). `trace_analysis/` holds the trace-file reading
both analyses share, with `hl_trace/` (the digest) and `tracelens/` (the
optional TraceLens report) beneath it.

- **What it reads.** One rank trace: the first trace of the profile that holds
  GPU kernels, never a graph-capture sidecar. Beside it, the framework's
  graph-capture traces (SGLang `graph_capture_profile/`, ATOM
  `capture_traces/`). Kernels are split by the phase of the step annotation
  they fall in (SGLang `step[...]`, vLLM `execute_*`, ATOM `prefill[...]` /
  `decode[...]`); a trace with no step annotations, such as xDiT's, is one
  `whole` window, and the analysis is marked degraded. Each
  kernel is labelled with the module and host op that launched it: an eager
  kernel from its own launch, a graph replay from the capture. vLLM records no
  capture, so a replayed kernel there gets a label only when every eager launch
  of that kernel name ran under one module and host op.
- **What it writes.** `trace_digest.json` (phases with their steps, tokens and
  batch sizes; the GPU timeline of busy, idle, exposed communication and
  exposed copies; coverage; warnings; GEMM shapes), `ops.csv` (each phase's op
  table: kernel, label, module, host op, shapes, count, time, share, category,
  and a GEMM's roofline against the card's vendor peaks) and `digest.md` (an
  Executive Summary and the top of each table, for a model to read). No row
  names a source file; the agent that rewrites a kernel locates its source.
- **Coverage warnings.** The digest measures the share of kernel time it could
  place in a step (`stepped`), of the graph-replayed time it could label from
  a capture or an unambiguous kernel name (`graph_labelled`), give shapes
  (`with_shapes`) and give a module (`with_module`), and warns as
  `low_<name>` when one falls below its floor (0.9, 0.9, 0.5 and 0.5). It also
  warns `no_step_annotations` when the trace marks no serving step and
  `no_graph_captures` when graph replays have no capture trace beside them.
  Each warning reaches the tool's `trace_health_warnings` under its code;
  `no_step_annotations` and `low_stepped` leave the phase split and the shares
  in doubt, not just some labels.
- **Raw-trace fallback.** Every output names the raw trace it read. When the
  digest warns, or lacks what a reader needs, the model reading it (a
  specialist or Forge) reads the raw trace itself.
- **Optional TraceLens report.** With `HYPERLOOM_TRACELENS_REPORT` on, each
  digest also starts TraceLens's analysis of the same trace in the background,
  into `tracelens/` beside the digest's files, on its `non-llm` route, so no
  model session runs for it. No Hyperloom
  decision reads the report, and its `status.json` records a timeout or
  failure without affecting the digest. See
  [Optional TraceLens report](environment-variables/env-vars-tracelens-report.md).

## Toolkit installation

Shell paths in this section follow the recommended `pip install --target .` layout.
In a source checkout, replace the `hyperloom/` prefix with `src/hyperloom/`.

The trace tools are modules of the `hyperloom.trace_analysis` package, and
KernelForge's tools run as `python -m kernelforge.cli <command>`. Install
everything using:

```bash
export REPO_ROOT="$(pwd -P)"    # workspace holding the hyperloom package
# Pin the artifact root so the env file below has a known path. Left unset, the
# CLI picks /workspace/hyperloom when writable and session/ under $PWD otherwise.
export USER_DATA_PATH="${USER_DATA_PATH:-$REPO_ROOT/session}"
bash "$REPO_ROOT/hyperloom/host_setup/assets/install.sh"
```

`install.sh` is idempotent. It sets up GEAK and writes the
env file. The session loads that file in process; do not source it over
the launching shell's selections. Re-run installation after a venv rebuild or
when the prepared runtime is no longer valid.

Required env vars:

| Variable | Set by | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | operator | Anthropic-side key; GEAK runs Claude Code |
| `ANTHROPIC_BASE_URL` | operator | Anthropic-side endpoint (point it at your gateway) |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | operator | OpenAI-side key and endpoint; with only this side configured, Forge runs on Codex and GEAK cannot start. The DeepSeek Harness (`INFERENCE_OPTIMIZER_AGENT_BACKEND=deepseek`) authenticates on this side too |
| `INFERENCE_OPTIMIZER_AGENT_BACKEND` | operator | `claude`, `codex` or `deepseek`: the agent CLI specialists and Forge run on, instead of the credential-ranked choice. Quantization honours only `deepseek`. With `deepseek`, specialists run on the `dsh` CLI with `DSH_PERMISSION_MODE=danger-full-access` |
| `KERNEL_OPT_BACKEND_ORDER` | the session, from `--kernel-optimizer` | `forge` or `geak`: the backend of the kernel tuning the toolbox runs |

Forge needs no path variable: it ships inside the Hyperloom wheel. The
optional dev override is `KERNELFORGE_PROJECT_ROOT` (a writable root whose
resource subtrees take precedence over the packaged copies); see
[environment variables](environment-variables.md).

## Where the digest is written

The `trace` tool writes the digest into `trace/` in its job's directory under
the toolbox's results:

```
trace/
  digest.md
  ops.csv
  trace_digest.json
  kernel_shares.csv             # only when the graded wave's shares are not degraded
  tracelens/                    # only with HYPERLOOM_TRACELENS_REPORT on
```

The tool's result names each file (`digest_md_path`, `ops_csv_path`,
`trace_digest_path`) and carries the digest's text (`digest`), since a
specialist's sandbox may not show the toolbox's files.
