---
myst:
    html_meta:
        "description": "Optional TraceLens report variable for Hyperloom: HYPERLOOM_TRACELENS_REPORT adds TraceLens's analysis of a profile's trace beside the trace digest, as reference material."
        "keywords": "Hyperloom, environment variables, TraceLens, HYPERLOOM_TRACELENS_REPORT, trace digest, reference report"
---
# Hyperloom optional TraceLens report

The trace digest is the analysis every reader uses. TraceLens's analysis of the
same trace can be added beside it as reference material; nothing decides on it,
and the analysis does not wait for it.

| Variable                     | Default     | Effect |
|------------------------------|-------------|--------|
| `HYPERLOOM_TRACELENS_REPORT` | Unset (off) | Truthy (`1` / `true` / `yes` / `on`): `install.sh` clones TraceLens at its pinned commit (`TRACELENS_ROOT`), and every trace digest (single-branch `trace_analyze`, multi-branch `trace` tool) starts `python -m hyperloom.orchestrator.trace_analysis.tracelens.tracelens_analysis --route non-llm` on the same rank trace and graph-capture folder in the background, split for the digest's workload. It writes `tracelens/` beside the digest's files: the analysis's `kernel-agent/runs/report/` and `reports/`, `tracelens.log` and `status.json`. The analysis result carries `tracelens_report_dir`; the multi-branch tool's summary names it too. |

The report runs no arch microbenchmark, since the benchmark rounds hold the
session's GPUs, so its roofline reads the checkout's arch spec or the vendor
peaks. `status.json` holds `state`: `running` (with the report's `pid`, its
start and its budget), then `succeeded`, `failed` (with the return code, or the
error when there is no checkout or no published GPU card) or `timed_out`. A
report still running after 3600 s is ended with every process it started. It
runs at the lowest CPU priority, on the host the benchmark rounds run on, and
can take tens of minutes on a large trace.
