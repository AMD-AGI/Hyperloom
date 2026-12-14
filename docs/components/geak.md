---
myst:
    html_meta:
        "description": "Learn about GEAK, Hyperloom's agent-driven GPU kernel optimization framework. Covers Triton, HIP, and FlyDSL kernel rewriting, parallel optimization, and patch validation."
        "keywords": "GEAK, Hyperloom, GPU kernel optimization, Triton, HIP, FlyDSL, AMD GPU, ROCm, kernel rewriting, benchmarking, parallel optimization, LLM inference, agent"
---
# GEAK

GEAK (Generating Efficient AI-Centric Kernels) is a multi-agent framework for end-to-end GPU kernel
optimization in real codebases. It runs a closed loop of profiling, optimization, and
validation, and produces reviewable patches backed by reproducible benchmarks.
GEAK supports Triton, HIP (and CUDA, Composable Kernel (CK), and HSA Code Object (HSACO)), and FlyDSL
kernels. It is driven by [Claude Code](https://www.anthropic.com/claude-code) and ships two
deterministic JS Workflows — `e2e_workflow` for whole-model serving throughput and `kernel_workflow`
for single kernels — with a deterministic control plane (budget loop, parallel fan-out, verification,
stop conditions) that invokes LLM agents only for judgment.

Within Hyperloom, GEAK is a whole-pipeline end-to-end optimization agent: a session runs it as the agent of
an autonomous branch, through the stable `interface/run_e2e.py` contract (a `handoff.json` in, a `result.json`
back). Parallel exploration of
candidate kernels then happens inside GEAK's Workflows on the on-box GPUs.

- **Source**: <https://github.com/AMD-AGI/GEAK>
- **License**: MIT

## Role in Hyperloom

A multi-branch session runs GEAK only when asked to: `hyperloom run --autonomous-agent
https://github.com/AMD-AGI/GEAK` opens one branch whose agent is GEAK's end-to-end workflow.
`src/hyperloom/specialist/geak_interface.py` recognises the checkout by its `interface/run_e2e.py`, writes the
handoff for the branch and reads each accepted configuration of the result as the branch's keep. See
[GEAK on an autonomous branch](../how-to/run-multibranch.md#geak-on-an-autonomous-branch).

On its branch GEAK runs the whole optimization loop itself — both the
end-to-end serving optimization *and* the per-kernel work underneath it, since
GEAK's `e2e_workflow` recursively drives `kernel_workflow` to author and tune the
individual hot kernels worth fixing. See
[Hyperloom optimization loop](../conceptual/optimization-loop.md).

## Current-best launch configuration

The handoff's `baseline_env_spec.config` carries the accepted server arguments,
environment assignments, `remove_args`, `unset_envs`, and `args_mode`. An explicit
`args_mode: replace` preserves a complete argument list even when it is empty.
Without an observed `server_launch_flags` snapshot, this mode prevents recipe
arguments from being restored. A nonempty snapshot from the same promoted
measurement remains the complete launch base, including script-derived defaults.

The environment assignments include those of the measured round's own launch,
except a credential (`HF_TOKEN`, `AWS_SECRET_ACCESS_KEY`), which is never
written into the handoff, and a loader or path variable, which would displace
the overlay; a launch setting whose name merely contains `TOKEN`
(`SGLANG_SIMULATE_ACC_TOKEN_MODE`) is carried like any other.
Environment removals precede the accepted assignments, so a later explicit
assignment can re-add a variable. The launch identity includes removal and
replacement controls: changing them invalidates the same-configuration throughput
reference. Handoffs with default append mode and no removals retain their existing
identities.

## GEAK documentation

For detailed documentation on GEAK, see [GEAK on ROCm Docs](https://rocm.docs.amd.com/projects/geak/en/latest/).
