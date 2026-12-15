---
myst:
    html_meta:
        "description": "Kernel optimization variables for Hyperloom: aiter tuned-config hit logging and KernelForge settings."
        "keywords": "Hyperloom, environment variables, kernel optimization, AITER_LOG_TUNED_CONFIG, forge, FORGE_FUSION_CALIBRATION"
---
# Hyperloom kernel optimization variables

The following variable controls aiter's tuned-config hit logging.

| Variable                       | Default                       | Description                                                                                                                                                                                       |
|--------------------------------|-------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `AITER_LOG_TUNED_CONFIG`       | `1` (set for every serving run) | Makes aiter log each tuned-config lookup it *hits*, not only the ones it misses. Two checks have no input without it: the GEMM demand list, which learns the shapes the runtime actually asks for (config-derived shapes covered 0.4% of them), and the apply verdict, which cannot tell "the tuned table was never read" from "it was read and did not help". A scan of 60 production logs found it set in none of them, so it is now injected by default. A session runs every measured point with `1` and refuses a recipe that launches with any other value. Every miss already prints a line regardless of this setting; hit logging adds roughly one line per lookup that succeeds. |

## KernelForge

| Variable | Default | Description |
|---|---|---|
| `FORGE_BASELINE_DRIFT_TOLERANCE` | `0.25` | Fraction by which the pristine baseline may deviate from the shipped baseline reference before the run is refused. The refusal names it; raise it on hardware the reference was not measured on. |
| `FORGE_AITER_WARM_JIT_DIR` | Unset (the installed aiter package's JIT directory) | Directory of prebuilt aiter JIT modules Forge seeds its isolated JIT cache from, so the baseline does not cold-compile. A warning names it when nothing was seeded. |
| `FORGE_EVIDENCE_MAX_LINES` | `2000000` | Serving-log lines the GEMM demand parse reads; a warning names it when the log is longer. Zero, negative or non-integer raises `EnvValueError`. |
| `FORGE_EVIDENCE_MAX_KEYS` | `50000` | Distinct demand keys listed per tuning table; a warning names it when a table reaches it. Zero, negative or non-integer raises `EnvValueError`. |
| `FORGE_ISOLATE_SHAPES` | Unset (off) | Opt-in: truthy runs the aiter dense and fused-MoE tuners one shape per process and blocklists shapes that fault. |
| `FORGE_FUSION_CALIBRATION` | Unset (built-in discount) | Opt-in: path to a JSON list of measured `{"share", "gain"}` points. When set, `forge-fuse` interpolates a fusion recipe's predicted gain from them instead of the built-in discount. |

The example scripts under `src/kernelforge/examples/` read three more:

| Variable | Default | Description |
|---|---|---|
| `FORGE_MODEL` | Unset (forge's default model) | Model each example's `run_example.sh` passes as `--model`. |
| `FORGE_ALLOW_EXISTING_WORKSPACE` | `0` | `1` lets `mori_ep_dispatch_combine/run_example.sh` reuse a non-empty workspace; it refuses one otherwise and says so. |
| `FORGE_COLLECTIVE_SUITE` | Set by `aiter-allreduce-forge-loop/run_example.sh` from `SUITE` (`default`) | The shape suite that example's driver measures when forge passes it no shape. |
