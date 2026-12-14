---
myst:
    html_meta:
        "description": "Explore Hyperloom's specialized components: KernelForge for GPU kernel development and optimization."
        "keywords": "Hyperloom, components, KernelForge, GPU profiling, benchmarking, kernel optimization, AMD GPU, ROCm"
---
# Hyperloom components

Hyperloom orchestrates several specialized tools. Each has its own
documentation page; the overarching optimization flow that ties them together
is described in [Hyperloom optimization loop](../conceptual/optimization-loop.md).
Benchmark rounds run in-tree, through InferenceSuite; see the
[InferenceSuite reference](../reference/inference-suite.md). Trace analysis is
in-tree too: Hyperloom's own trace digest, described in
[Kernel execution path](../reference/kernel-execution-path.md).

The following table lists each component with its role, source repository, and documentation link.

| Component | Role | Source | Documentation|
|-----------|------|--------|--------------|
| [KernelForge](kernelforge/what-is-kernelforge.md) | Autonomous GPU kernel development and optimization; ships inside Hyperloom as the built-in kernel-optimization agent | [AMD-AGI/Hyperloom](https://github.com/AMD-AGI/Hyperloom) (`src/kernelforge`) | [KernelForge docs](kernelforge/what-is-kernelforge.md) |
