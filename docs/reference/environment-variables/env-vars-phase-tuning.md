---
myst:
    html_meta:
        "description": "Phase tuning variables for Hyperloom: minimum remaining time for a new macro-cycle."
        "keywords": "Hyperloom, environment variables, phase tuning, INFERENCE_OPTIMIZER_CYCLE_RELOOP_MIN_REMAINING_SEC, macro-cycle"
---
# Hyperloom Phase tuning

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `INFERENCE_OPTIMIZER_CYCLE_RELOOP_MIN_REMAINING_SEC` | Optional | `10800` | Absolute minimum remaining session seconds to justify opening a new macro-cycle. Values at or below `0` are treated as `10800`. For bounded sessions the effective floor is `max(min(this, max_minutes * 60 * 0.15), min(benchmark_timeout, max_minutes * 60 * 0.5))`, where `benchmark_timeout` is the hard cap of one benchmark round (`INFERENCE_OPTIMIZER_BENCHMARK_TIMEOUT_SEC`): shorter sessions are not unconditionally blocked, and a cycle is not opened with less time than one round needs. |
