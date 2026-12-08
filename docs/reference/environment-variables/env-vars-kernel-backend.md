---
myst:
    html_meta:
        "description": "Kernel optimization backend variables for Hyperloom: backend selection ladder, GEMM shape capture, GPU-time share gate, aiter hit logging, and GEAK end-to-end budget settings."
        "keywords": "Hyperloom, environment variables, kernel backend, KERNEL_OPT_BACKEND_ORDER, HYPERLOOM_GEMM_SHAPE_CAPTURE, GEAK_E2E_TIMEOUT_S, forge, geak"
---
# Hyperloom kernel backend selection

The following variables control the kernel optimization backend ladder.

| Variable                       | Default                       | Description                                                                                                                                                                                       |
|--------------------------------|-------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `KERNEL_OPT_BACKEND_ORDER`     | Unset (resolves to `geak`) | Selects the kernel-opt backend. An unset or blank value resolves to `geak` for every framework, ATOM included; no framework overrides it at launch. Bare-metal setup preserves nonempty choices (process env > `.env`) without filling or persisting a backend default. Existing `.env` values, including `geak`, are not automatically migrated; remove that assignment and unset the shell variable to use the shared default. Slurm launchers still export `${KERNEL_OPT_BACKEND_ORDER:-geak}`. Only an exact, case-insensitive `forge` enables the per-kernel Forge backend (`forge_explicitly_enabled` in `hyperloom_common/env.py`). Read once when a session is created and recorded as the session's `kernel_optimizer`; a resumed session keeps that backend and does not re-read the variable. Despite the historical name, a comma list is not parsed: `forge,geak` stays on `geak`, as does any other nonblank value, legacy alias, or payload override. |
| `HYPERLOOM_GEMM_SHAPE_CAPTURE` | `1`                           | Enables automatic runtime GEMM-shape capture for eligible single-node dense vLLM Forge tuning when no explicit shape input is available. Block-FP8 first reuses shapes from the trace the digest of a successful Roofline read, when its model, workload, server arguments, environment, and backend controls match exactly. Missing or stale evidence runs a standard Roofline (profile, then trace digest) as a fallback. Set to `0` to preserve the no-capture path. |
| `HYPERLOOM_GEMM_SHAPE_CAPTURE_TIMEOUT_SEC` | `1800`          | Timeout in seconds for the dense vLLM TunableOp recording benchmark. Block-FP8 fallback uses the standard Roofline/ProfileExecutor timeout. Values below `60` are clamped to `60`. |
| `HYPERLOOM_KERNEL_OPT_MIN_GPU_PCT` | `5.0`                     | GPU-time share, in percent, at which a reusable hot kernel in the latest trace still counts as owed work until some backend has produced a patch for it (queued for integration, gated end to end, landed on the stack, or published by the rewrite controller). One gate reads it: KERNEL's work-pending check, which keeps the phase from settling while such a kernel exists, and the same list is printed as `untried_hot_kernels` in the mission summary and as the report's completeness annotation. It selects nothing for dispatch; the backends choose their own targets. `HYPERLOOM_KERNEL_OPT_GATE_TOP_N` (default `5`) caps how many ranked rows the gate considers. It was `10.0` until a 60-layer sparse-MoE decoder showed the assumption behind that number — that hot kernels concentrate — does not hold: nothing but a graph-launch wrapper reached double digits and the largest real operator sat at 9.47%. |
| `AITER_LOG_TUNED_CONFIG`       | `1` (set for every serving run) | Makes aiter log each tuned-config lookup it *hits*, not only the ones it misses. Two checks have no input without it: the GEMM demand list, which learns the shapes the runtime actually asks for (config-derived shapes covered 0.4% of them), and the apply verdict, which cannot tell "the tuned table was never read" from "it was read and did not help". A scan of 60 production logs found it set in none of them, so it is now injected by default. In a single-branch run an operator value wins — set `0` to turn hit logging off, at the cost of both checks going inconclusive. A multi-branch session runs every measured point with `1` and refuses a recipe that launches with any other value. Every miss already prints a line regardless of this setting; hit logging adds roughly one line per lookup that succeeds. |
| `HYPERLOOM_GEMM_PAIRED_PAIRS`  | `0` (off)                     | How many interleaved baseline/tuned pairs to re-measure before a GEMM tuning KEEP is reported as confirmed. One end-to-end measurement cannot separate a gain from drift on this fleet: three rounds of a single unchanged configuration spanned 58%, and one controlled repeat moved 16%. Each pair costs two extra benchmark rounds. When `0`, the gain is still promoted — it is the best number available — but recorded as an unpaired block comparison rather than presented as a paired one. |
| `GEAK_E2E_TIMEOUT_S` | `43200` | GEAK end-to-end timeout in seconds. Used as the fallback when no run deadline is set. A malformed value raises `EnvValueError`. |
| `GEAK_BUDGET_MARGIN_S` | `300` | Seconds subtracted from the remaining kill budget before passing the runner timeout to GEAK, so the runner self-stops before the hard subprocess kill. A malformed value raises `EnvValueError`. |
| `GEAK_MIN_RUN_S` | `600` | Minimum GEAK runner seconds required to attempt a run. If the remaining budget is below this, GEAK is skipped and the phase winds down to CYCLE_END. A malformed value raises `EnvValueError`. |
| `GEAK_AGENT_AUTO` | `1` | GEAK's own switch, mirrored by the installer and the preflight: `0` / `false` / `no` stops an OpenAI-only configuration from selecting GEAK's Codex backend, so Node and the Codex CLI are not required. |

## KernelForge

| Variable | Default | Description |
|---|---|---|
| `FORGE_BASELINE_DRIFT_TOLERANCE` | `0.25` | Fraction by which the pristine baseline may deviate from the shipped baseline reference before the run is refused. The refusal names it; raise it on hardware the reference was not measured on. |
| `FORGE_AITER_WARM_JIT_DIR` | Unset (the installed aiter package's JIT directory) | Directory of prebuilt aiter JIT modules Forge seeds its isolated JIT cache from, so the baseline does not cold-compile. A warning names it when nothing was seeded. |
| `FORGE_EVIDENCE_MAX_LINES` | `2000000` | Serving-log lines the GEMM demand parse reads; a warning names it when the log is longer. Zero, negative or non-integer raises `EnvValueError`. |
| `FORGE_EVIDENCE_MAX_KEYS` | `50000` | Distinct demand keys listed per tuning table; a warning names it when a table reaches it. Zero, negative or non-integer raises `EnvValueError`. |
| `FORGE_ISOLATE_SHAPES` | Unset (off) | Opt-in: truthy runs the aiter dense and fused-MoE tuners one shape per process and blocklists shapes that fault (`~/.forge_gemm_tune/faulted_shapes.json`). |

The example scripts under `src/kernelforge/examples/` read three more:

| Variable | Default | Description |
|---|---|---|
| `FORGE_MODEL` | Unset (forge's default model) | Model each example's `run_example.sh` passes as `--model`. |
| `FORGE_ALLOW_EXISTING_WORKSPACE` | `0` | `1` lets `mori_ep_dispatch_combine/run_example.sh` reuse a non-empty workspace; it refuses one otherwise and says so. |
| `FORGE_COLLECTIVE_SUITE` | Set by `aiter-allreduce-forge-loop/run_example.sh` from `SUITE` (`default`) | The shape suite that example's driver measures when forge passes it no shape. |
