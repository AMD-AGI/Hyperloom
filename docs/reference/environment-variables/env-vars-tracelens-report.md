---
myst:
    html_meta:
        "description": "Optional TraceLens report variable for Hyperloom: HYPERLOOM_TRACELENS_REPORT adds TraceLens's report of a profile's trace beside the trace digest, as reference material."
        "keywords": "Hyperloom, environment variables, TraceLens, HYPERLOOM_TRACELENS_REPORT, trace digest, reference report"
---
# Hyperloom optional TraceLens report

The trace digest is the analysis every reader uses. TraceLens's inference perf
report of the same trace can be added beside it as reference material; nothing
decides on it, and the analysis does not wait for it.

| Variable                     | Default     | Effect |
|------------------------------|-------------|--------|
| `HYPERLOOM_TRACELENS_REPORT` | Unset (off) | Truthy (`1` / `true` / `yes` / `on`): `install.sh` installs TraceLens at its pinned commit (its build fetches torch CPU requirements from `download.pytorch.org`), and every trace digest (single-branch `trace_analyze`, multi-branch `trace` tool) starts `TraceLens_generate_perf_report_pytorch_inference` on the same rank trace and graph-capture folder in the background, writing `tracelens/` beside the digest's files: `csvs/`, `report.xlsx`, `tracelens.log` and `status.json`. The analysis result carries `tracelens_report_dir`; the multi-branch tool's summary names it too. |

`status.json` holds `state`: `running` (with the report's `pid`, its start and
its budget), then `succeeded`, `failed` (with the return code, or the error
when TraceLens is not installed) or `timed_out`. A report still running after
3600 s is ended with every process it started. It runs at the lowest CPU
priority, on the host the benchmark rounds run on, and can take tens of minutes
on a large trace.
