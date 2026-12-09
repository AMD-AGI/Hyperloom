---
myst:
    html_meta:
        "description": "Phase tuning variables for Hyperloom: macro-cycle duration, backend error streak threshold, minimum remaining time for a new cycle, and kernel idle ticks and seconds."
        "keywords": "Hyperloom, environment variables, phase tuning, INFERENCE_OPTIMIZER_CYCLE_HOURS, INFERENCE_OPTIMIZER_KERNEL_IDLE_MAX_TICKS, macro-cycle"
---
# Hyperloom Phase tuning

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `INFERENCE_OPTIMIZER_CYCLE_HOURS` | Optional | `24.0` | Duration of one macro-cycle in hours. Multiplied by 60 to obtain `cycle_minutes` on the first session start. A malformed value raises `EnvValueError`. |
| `INFERENCE_OPTIMIZER_CYCLE_RELOOP_MIN_REMAINING_SEC` | Optional | `10800` | Absolute minimum remaining session seconds to justify opening a new macro-cycle. Values at or below `0` are treated as `10800`. For bounded sessions the effective floor is `max(min(this, max_minutes * 60 * 0.15), min(benchmark_timeout, max_minutes * 60 * 0.5))`, where `benchmark_timeout` is the hard cap of one benchmark round (`INFERENCE_OPTIMIZER_BENCHMARK_TIMEOUT_SEC`): shorter sessions are not unconditionally blocked, and a cycle is not opened with less time than one round needs. |
| `INFERENCE_OPTIMIZER_KERNEL_IDLE_MAX_TICKS` | Optional | `3` | Consecutive no-work KERNEL_AGENT ticks before the phase winds down to CYCLE_END. Values below `1` are treated as `3`. A malformed value raises `EnvValueError`. |
| `INFERENCE_OPTIMIZER_KERNEL_IDLE_MIN_SECONDS` | Optional | `600` | Wall-clock seconds a KERNEL idle streak must last before winding down to CYCLE_END. Values at or below `0` are treated as `600`. A malformed value raises `EnvValueError`. |
