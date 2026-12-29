---
myst:
    html_meta:
        "description": "Explore Hyperloom's specialized components: KernelForge for GPU kernel development and optimization."
        "keywords": "Hyperloom, components, KernelForge, GPU profiling, benchmarking, kernel optimization, AMD GPU, ROCm"
---
# Hyperloom components

KernelForge is the kernel optimizer that ships inside Hyperloom. A session's specialists run it on a hot
kernel in a dev sandbox and submit what it produces as a test like any other change; the session itself is
described in [Hyperloom optimization loop](../conceptual/optimization-loop.md).
Benchmark rounds run in-tree, through InferenceSuite; see the
[InferenceSuite reference](../reference/inference-suite.md). Trace analysis is
in-tree too: Hyperloom's own trace digest, described in
[Kernel execution path](../reference/kernel-execution-path.md).

The following table lists each component with its role, source repository, and documentation link.

| Component | Role | Source | Documentation|
|-----------|------|--------|--------------|
| [KernelForge](kernelforge/what-is-kernelforge.md) | Autonomous GPU kernel development and optimization; ships inside Hyperloom, and a session's specialists run it as a tool | [AMD-AGI/Hyperloom](https://github.com/AMD-AGI/Hyperloom) (`hyperloom/libs/kernelforge`) | [KernelForge docs](kernelforge/what-is-kernelforge.md) |
