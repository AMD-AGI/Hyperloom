---
myst:
    html_meta:
        "description": "Kernel optimization backend variables for Hyperloom: backend selection ladder, GPU-time share gate, aiter hit logging, the GEAK agent switch, and KernelForge settings."
        "keywords": "Hyperloom, environment variables, kernel backend, KERNEL_OPT_BACKEND_ORDER, HYPERLOOM_KERNEL_OPT_MIN_GPU_PCT, AITER_LOG_TUNED_CONFIG, forge, geak"
---
# Hyperloom kernel backend selection

The following variables control the kernel optimization backend ladder.

| Variable                       | Default                       | Description                                                                                                                                                                                       |
|--------------------------------|-------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `KERNEL_OPT_BACKEND_ORDER`     | Unset (resolves to `geak`) | Selects the kernel-opt backend. An unset or blank value resolves to `geak` for every framework, ATOM included; no framework overrides it at launch. Setup never writes it; a value already in `.env` stays. Existing `.env` values, including `geak`, are not automatically migrated; remove that assignment and unset the shell variable to use the shared default. Only an exact, case-insensitive `forge` enables the per-kernel Forge backend (`forge_explicitly_enabled` in `hyperloom_common/env.py`). Read once when a session is created and recorded as the session's `kernel_optimizer`; a resumed session keeps that backend and does not re-read the variable. Despite the historical name, a comma list is not parsed: `forge,geak` stays on `geak`, as does any other nonblank value, legacy alias, or payload override. |
| `HYPERLOOM_KERNEL_OPT_MIN_GPU_PCT` | `5.0`                     | GPU-time share, in percent, at which a reusable hot kernel in the latest trace still counts as owed work until some backend has produced a patch for it (queued for integration, gated end to end, landed on the stack, or published by the rewrite controller). One gate reads it: KERNEL's work-pending check, which keeps the phase from settling while such a kernel exists, and the same list is printed as `untried_hot_kernels` in the mission summary and as the report's completeness annotation. It selects nothing for dispatch; the backends choose their own targets. `HYPERLOOM_KERNEL_OPT_GATE_TOP_N` (default `5`) caps how many ranked rows the gate considers. It was `10.0` until a 60-layer sparse-MoE decoder showed the assumption behind that number — that hot kernels concentrate — does not hold: nothing but a graph-launch wrapper reached double digits and the largest real operator sat at 9.47%. |
| `AITER_LOG_TUNED_CONFIG`       | `1` (set for every serving run) | Makes aiter log each tuned-config lookup it *hits*, not only the ones it misses. Two checks have no input without it: the GEMM demand list, which learns the shapes the runtime actually asks for (config-derived shapes covered 0.4% of them), and the apply verdict, which cannot tell "the tuned table was never read" from "it was read and did not help". A scan of 60 production logs found it set in none of them, so it is now injected by default. In a single-branch run an operator value wins — set `0` to turn hit logging off, at the cost of both checks going inconclusive. A multi-branch session runs every measured point with `1` and refuses a recipe that launches with any other value. Every miss already prints a line regardless of this setting; hit logging adds roughly one line per lookup that succeeds. |
| `GEAK_AGENT_AUTO` | `1` | GEAK's own switch, mirrored by the installer and the preflight: `0` / `false` / `no` stops an OpenAI-only configuration from selecting GEAK's Codex backend, so Node and the Codex CLI are not required. |

## KernelForge

| Variable | Default | Description |
|---|---|---|
| `FORGE_BASELINE_DRIFT_TOLERANCE` | `0.25` | Fraction by which the pristine baseline may deviate from the shipped baseline reference before the run is refused. The refusal names it; raise it on hardware the reference was not measured on. |
| `FORGE_AITER_WARM_JIT_DIR` | Unset (the installed aiter package's JIT directory) | Directory of prebuilt aiter JIT modules Forge seeds its isolated JIT cache from, so the baseline does not cold-compile. A warning names it when nothing was seeded. |
| `FORGE_EVIDENCE_MAX_LINES` | `2000000` | Serving-log lines the GEMM demand parse reads; a warning names it when the log is longer. Zero, negative or non-integer raises `EnvValueError`. |
| `FORGE_EVIDENCE_MAX_KEYS` | `50000` | Distinct demand keys listed per tuning table; a warning names it when a table reaches it. Zero, negative or non-integer raises `EnvValueError`. |
| `FORGE_ISOLATE_SHAPES` | Unset (off) | Opt-in: truthy runs the aiter dense and fused-MoE tuners one shape per process and blocklists shapes that fault. |

The example scripts under `src/kernelforge/examples/` read three more:

| Variable | Default | Description |
|---|---|---|
| `FORGE_MODEL` | Unset (forge's default model) | Model each example's `run_example.sh` passes as `--model`. |
| `FORGE_ALLOW_EXISTING_WORKSPACE` | `0` | `1` lets `mori_ep_dispatch_combine/run_example.sh` reuse a non-empty workspace; it refuses one otherwise and says so. |
| `FORGE_COLLECTIVE_SUITE` | Set by `aiter-allreduce-forge-loop/run_example.sh` from `SUITE` (`default`) | The shape suite that example's driver measures when forge passes it no shape. |
