---
myst:
  html_meta:
    "description": "Learn what Hyperloom is: an autonomous agentic system that optimizes LLM inference workloads on AMD GPUs through profiling, kernel optimization, and iterative benchmarking."
    "keywords": "Hyperloom, what is Hyperloom, LLM inference, AMD GPU, ROCm, agentic optimization, TraceLens, GEAK, InferenceSuite, kernel optimization, optimization loop"
---

# What is Hyperloom?

ROCm Hyperloom is a multi-agent harness that autonomously optimizes inference on AMD Instinct™ and AMD Radeon™ GPUs. It profiles each workload, searches framework and kernel optimizations, validates every candidate end-to-end, and carries proven results into a recipe knowledge base — without per-model human tuning. 

The system operates through a multi-stage pipeline. 

First, Hyperloom measures the stock configuration as a baseline, replays the closest recipe that worked on a similar setup before, and profiles the workload. It also establishes a roofline for the workload, determining what the GPU would be able to deliver given its compute throughput and memory bandwidth. 

Next, Hyperloom employs multiple agents to optimize the workload in a closed loop, iteratively performing framework and kernel optimizations.  

For the framework optimization, Hyperloom works on how the model is served, optimizing server flags and environment variables, the numeric precision of the weights and of the KV cache, the attention implementation, and how requests are batched. The kernel optimization goes one level deeper, where Hyperloom hands the busiest kernels to one of two AMD kernel optimization tools, GEAK and KernelForge. GEAK runs its own search over which kernels to optimize and how, while KernelForge works through a sequence of focused passes such as tuning, fusing, or rewriting kernels. All of these optimizations pass through a measurement gate which validates that the kernels achieved a performance improvement without any loss in accuracy before they are applied. Any optimizations that fail this gate are discarded. Once an optimization iteration completes, Hyperloom checks whether there is sufficient time budget as well as room between the current workload performance and roofline before starting another optimization cycle. 

Once Hyperloom has reached the roofline or runs out of time budget, it wraps up the session by generating a final report of all optimizations that were kept, generating session artifacts, and recording what was learned in its knowledge base. 

This end-to-end automation enables developers to achieve significant performance improvements while maintaining code quality and reducing the manual effort traditionally required for GPU optimization. Provide your workload, and Hyperloom works toward an optimized configuration: profiling against peak hardware potential, identifying bottlenecks, and iteratively optimizing your workload to maximize throughput on AMD GPUs. 

The following diagram describes how Hyperloom processes a workload from submission to validated delivery. 

## The optimization loop

The following diagram describes how Hyperloom processes a workload from submission to validated delivery.

```{image} images/Hyperloom_architecture.png
:alt: Hyperloom architecture diagram showing the multi-stage optimization pipeline from workload profiling through kernel optimization to validated delivery.
:class: hl-lightbox-trigger
```

```{raw} html
<style>
  img.hl-lightbox-trigger { cursor: zoom-in; }
  dialog.hl-lightbox-overlay {
    max-width: 90vw; max-height: 90vh; padding: 0; border: none;
    background: transparent; overflow: visible;
  }
  dialog.hl-lightbox-overlay::backdrop { background: rgba(0,0,0,0.75); }
  dialog.hl-lightbox-overlay img { max-width: 90vw; max-height: 90vh; display: block; cursor: zoom-out; }
</style>
<script>
  document.addEventListener('DOMContentLoaded', function() {
    if (window._hlLightboxInit) return;
    window._hlLightboxInit = true;
    document.querySelectorAll('img.hl-lightbox-trigger').forEach(function(img) {
      img.addEventListener('click', function() {
        var dialog = document.createElement('dialog');
        dialog.className = 'hl-lightbox-overlay';
        var clone = new Image();
        clone.src = img.src;
        clone.alt = img.alt;
        dialog.appendChild(clone);
        dialog.addEventListener('click', function() { dialog.close(); dialog.remove(); });
        document.body.appendChild(dialog);
        dialog.showModal();
      });
    });
  });
</script>
```


Hyperloom combines:

- Trace analysis, identifying kernel bottlenecks and bridge planning through
  [TraceLens](https://github.com/AMD-AGI/TraceLens) Agent, over traces from
  [InferenceSuite](reference/inference-suite.md) profile rounds.
- Kernel optimization through the
  [GEAK](https://github.com/AMD-AGI/GEAK) backend.
- Agentic search space exploration through
  [Arbor](https://arxiv.org/abs/2606.12563), a tree-based cognition layer
  with dynamic agents, long-horizon campaigns, and self-evolving optimization
  guided by a curated knowledge base of hardware learnings, pitfalls, and
  prior campaign artifacts.
