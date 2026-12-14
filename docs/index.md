---
myst:
    html_meta:
        "description": "Documentation of Hyperloom 2.0, which optimizes the serving of a large language model on AMD GPUs: what is written so far, and where each part of the tree describes itself."
        "keywords": "Hyperloom, Hyperloom 2.0, LLM inference, AMD GPU, optimization, ROCm, documentation"
---
# Hyperloom 2.0 documentation

Hyperloom optimizes the serving of a large language model on AMD GPUs: it measures a workload, changes how the
model is served, and keeps a change that measures better and still answers correctly.

Hyperloom 2.0 is in development and is not a release. For a released Hyperloom, read the documentation of
Hyperloom 1.x on the [ROCm documentation site](https://rocm.docs.amd.com/projects/hyperloom/en/latest/).

The source is on GitHub, on the branch
[`hyperloom-2.0`](https://github.com/AMD-AGI/Hyperloom/tree/hyperloom-2.0) of AMD-AGI/Hyperloom.

## What is written

These pages are being written. Until a part has its page here, the part describes itself in the source tree.

| Part | Where it is described today |
| --- | --- |
| Installing Hyperloom and making a host ready | [Install Hyperloom 2.0](install/install.md) |
| The skills a coding agent follows, and the two demos | [Run Hyperloom with a coding agent](how-to/skills.md) |
| After a campaign: the concurrency sweep and the accuracy check | [Sweep a finished campaign and check what it kept](how-to/after-a-campaign.md) |
| The `hyperloom` command: `optimize`, `setup`, `check`, a session's commands | [`hyperloom/frontdoor/README.md`](https://github.com/AMD-AGI/Hyperloom/blob/hyperloom-2.0/hyperloom/frontdoor/README.md) |
| Campaigns arranged into a workflow | [`hyperloom/workflow/README.md`](https://github.com/AMD-AGI/Hyperloom/blob/hyperloom-2.0/hyperloom/workflow/README.md) |
| The environment variables Hyperloom reads | [Environment variables](reference/environment-variables.md) |
| What a line Hyperloom prints means, and what to do | [Troubleshooting](reference/troubleshooting.md) |
| What changes for a user of Hyperloom 1.x | [Upgrade from Hyperloom 1.x](reference/upgrade.md) |
| The benchmark rounds every measurement is | [InferenceSuite benchmark rounds](reference/inference-suite.md) |
| KernelForge's command | [KernelForge CLI reference](components/kernelforge/reference/cli.md) |
| The legs a release is tested with | [Release test legs](reference/release-legs.md) |

## Licence

Hyperloom is released under the MIT licence: see
[`LICENSE`](https://github.com/AMD-AGI/Hyperloom/blob/hyperloom-2.0/LICENSE).
