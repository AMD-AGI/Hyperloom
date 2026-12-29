---
myst:
    html_meta:
        "description": "Understand who runs kernel optimization in a Hyperloom session. Covers the specialists and KernelForge, communication operators, trace analysis, installation and where the trace digest is written."
        "keywords": "Hyperloom, kernel optimization, Forge, kernel execution, AMD GPU, ROCm, specialist, trace digest, collectives"
---

# Hyperloom kernel optimization execution path

Kernel work in Hyperloom is done by the agents a session runs: its
specialists, with KernelForge's tools.
Hyperloom's own part is the trace digest they read and the measurement their
patches are judged by.

## Who runs kernel work

A specialist runs the kernel tools itself, in the
sandbox it leases from the toolbox: KernelForge's `forge-fuse`, `forge-loop`
and `forge-rewrite-by-flydsl`, each as `python -m kernelforge.cli <command>`
on a copy of its worktree, as its prompt (`specialist/prompts.py`) tells it.
It applies the patch Forge publishes to its worktree and submits a test;
Forge's own timings never enter the gate. A trace reaches it through the
toolbox's `trace` tool (see [Trace analysis](#trace-analysis)).

## Communication operators

Collectives are ordinary rewrite targets. The trace digest lists a collective
kernel in its op table (`ops.csv`) like any other op row, in the
`Communication` category. A vendor RCCL/NCCL kernel has no rewritable source:
the library is an opaque binary. A specialist that rewrites a collective runs
`forge-loop --nproc-per-node N`, whose driver launches its own ranks; the
options are in KernelForge's [CLI reference](../components/kernelforge/reference/cli.md).

## Trace analysis

The toolbox's `trace` tool (`toolbox/tools/trace.py`) digests the trace a
profile test left, in process with no LLM
(`trace_analysis/hl_trace/digest.py`). `trace_analysis/` holds the trace-file reading,
with `hl_trace/` (the digest) beneath it.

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
- **What another profiler can add.** A trace in the PyTorch profiler's format
  that another profiler wrote can name a kernel's module itself (`args.module`,
  such as `MLP.RowParallelLinear`), a replayed kernel's too. A step's
  `user_annotation` can say the step's time on the GPU (`args.gpu_us`) and,
  in a trace that holds a sample of the steps, how long after it the GPU was
  not recorded (`args.unrecorded_us`), which the digest leaves out; both in
  microseconds.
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
- **A profile of a server under no torch profiler.** The runner writes a table
  of the server's dispatches, and from it the tool ranks them by summed device
  time. It reports no phases, op shares or rooflines.
  - Loom: the profile test turns on the server's HAL statistics, written to
    `profile/loom-hal.json`. They cover the server's whole lifetime, startup
    and warmup included. For a dense package whose geometry the tool can read,
    with the workload and card bandwidth known, the digest adds a bandwidth
    model of undrafted decode.
  - llama.cpp: the profile test runs `llama-server` under `rocprofv3`, and its
    kernel trace is summed by kernel name into `profile/kernel-dispatches.json`.
    Only kernels inside the measured window count. The raw trace is deleted once
    the table is written.

## Installation

The trace tools are modules of the `hyperloom.trace_analysis` package, and
KernelForge ships inside the Hyperloom wheel, so `install.sh` installs both (see
[Install Hyperloom](../install/install.md)). The agent CLI that specialists and
Forge run on follows the credentials ([Authentication and credentials](authentication.md))
unless `HYPERLOOM_AGENT_BACKEND` names one
([credential variables](environment-variables/env-vars-credentials.md)).

## Where the digest is written

The `trace` tool writes the digest into `trace/` in its job's directory under
the toolbox's results:

```
trace/
  digest.md
  ops.csv
  trace_digest.json
  kernel_shares.csv             # only when the graded wave's shares are not degraded
```

The tool's result names each file (`digest_md_path`, `ops_csv_path`,
`trace_digest_path`) and carries the digest's text (`digest`), since a
specialist's sandbox may not show the toolbox's files.

For a Loom or llama.cpp profile the directory holds `digest.md` and `dispatches.csv`
(dispatch, count, total milliseconds and share of summed dispatch time). The
result names them as `digest_md_path` and `ops_csv_path`, has no
`trace_digest_path`, and gives the summed time as `dispatch_ms`.
