---
myst:
  html_meta:
    "description": "Learn what Hyperloom is: an autonomous agentic system that optimizes LLM inference on AMD GPUs by running specialist agents on a tree of branches and keeping only the changes its measurements confirm."
    "keywords": "Hyperloom, what is Hyperloom, LLM inference, AMD GPU, ROCm, agentic optimization, session, specialist, rule gate, judge, InferenceSuite, KernelForge"
---

# What is Hyperloom?

ROCm Hyperloom is an autonomous agentic system that optimizes end-to-end LLM inference on AMD GPUs, in host code
and in GPU kernels. You name a model, a framework and a workload; a Hyperloom session searches for a faster
configuration of that serving stack, and hands back one whose gain and correctness it has measured.

A session (`hyperloom run`) runs four phases. PRELUDE measures the baseline and profiles it, through
[InferenceSuite](reference/inference-suite.md) benchmark rounds and Hyperloom's trace digest. EXPLORE runs
specialist agents (Claude Code, Codex or the DeepSeek Harness) on a tree of branches: they change server
arguments, environment variables, framework code and kernels, and may run
[KernelForge](components/kernelforge/what-is-kernelforge.md) on a hot kernel. Every change is measured in a fresh
sandbox, a rule gate decides what lands, an LLM judge decides which branches to grow or stop, and an integrator
merges the changes that hold up together. FINAL validates the best candidates and chooses one, and CLOSE writes
the reports and saves the chosen recipe to the Recipe KB when it beats the best one known for that scope.
[Hyperloom optimization loop](conceptual/optimization-loop.md) describes each phase, the rules and the files a
session leaves.

## The optimization loop

The following diagram gives an overview of how Hyperloom processes a workload; the
[optimization loop](conceptual/optimization-loop.md) page is the reference for each step.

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
