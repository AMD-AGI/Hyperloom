---
myst:
    html_meta:
        "description": "TraceLens analysis route variable for Hyperloom: selects agent (LLM-driven) or non-llm (TraceLens-only) route of the optional single-branch TraceLens report."
        "keywords": "Hyperloom, environment variables, TraceLens, HYPERLOOM_TRACE_ANALYSIS_ROUTE, trace_analyze, non-llm, agent, analysis route"
---
# Hyperloom TraceLens analysis route

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_TRACE_ANALYSIS_ROUTE` | `agent` | Read only with `HYPERLOOM_TRACELENS_REPORT` on, by the single-branch analysis: the route of the [optional TraceLens report](env-vars-tracelens-report.md). `agent` runs TraceLens's skill under the session's model and writes `analysis.md`, the prior GEAK's profiler reads. `non-llm` runs TraceLens without a model and writes `analysis.json` from its perf report, with no collective candidates and no prose. Any other value starts no report and records `failed` in its `status.json`, naming the variable. The multi-branch `trace` tool's report always takes `non-llm`. |
