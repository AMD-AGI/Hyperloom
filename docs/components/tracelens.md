---
myst:
    html_meta:
        "description": "Learn how Hyperloom uses TraceLens: an optional reference perf report written beside Hyperloom's own trace digest."
        "keywords": "TraceLens, Hyperloom, GPU performance, trace analysis, roofline modeling, PyTorch profiler, AMD GPU, ROCm, LLM inference, vLLM, SGLang"
---
# TraceLens

TraceLens is a Python library focused on automating analysis from trace
files. It turns raw PyTorch, JAX, or rocprofv3 traces into hierarchical
performance breakdowns, roofline metrics, and multi-GPU communication analysis.

- **Source**: <https://github.com/AMD-AGI/TraceLens>
- **License**: MIT

## Role in Hyperloom

Hyperloom analyses its profile traces with its own trace digest (see
[Kernel execution path](../reference/kernel-execution-path.md)); nothing in a
session needs TraceLens. With `HYPERLOOM_TRACELENS_REPORT=1`, install.sh clones
TraceLens (`TRACELENS_ROOT`), and every digest, in a single-branch or a
multi-branch session, also starts TraceLens's analysis of the same rank trace
in the background (`src/hyperloom/orchestrator/trace_analysis/tracelens/`). A
single-branch report takes TraceLens's `agent` route by default, as the
analysis did before the digest, and writes the `analysis.md` GEAK's profiler
reads; a multi-branch report takes the no-model route. The report lands in
`tracelens/` beside the digest's files, with its outcome in
`tracelens/status.json`. No Hyperloom decision reads it, and a report still
running after an hour is stopped. See
[Optional TraceLens report](../reference/environment-variables/env-vars-tracelens-report.md).

## TraceLens documentation

For detailed documentation on TraceLens, see [TraceLens on ROCm Docs](https://rocm.docs.amd.com/projects/tracelens/en/latest/).
