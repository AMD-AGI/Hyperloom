---
myst:
    html_meta:
        "description": "Optional TraceLens report variable for Hyperloom: HYPERLOOM_TRACELENS_REPORT adds TraceLens's report of a profile's trace beside the trace digest, as reference material."
        "keywords": "Hyperloom, environment variables, TraceLens, HYPERLOOM_TRACELENS_REPORT, trace digest, reference report"
---
# Hyperloom optional TraceLens report

The trace digest is the analysis every reader uses. TraceLens's inference perf
report of the same trace can be added beside it as reference material; it
decides nothing, and a report that fails or times out costs only itself.

| Variable                                  | Default            | Effect |
|-------------------------------------------|--------------------|--------|
| `HYPERLOOM_TRACELENS_REPORT`              | Unset (off)        | Truthy (`1` / `true` / `yes` / `on`): `install.sh` installs TraceLens at its pinned commit, and every trace digest (single-branch `trace_analyze`, multi-branch `trace` tool) starts `TraceLens_generate_perf_report_pytorch_inference` on the same rank trace and graph-capture folder in the background, writing `tracelens/` beside the digest (`csvs/`, `report.xlsx`, `tracelens.log`, `status.json`). `digest.md` ends with the report's location, and the result carries `tracelens_report_dir`. |
| `HYPERLOOM_TRACELENS_REPORT_TIMEOUT_SEC`  | `3600`             | Seconds the background report may run before it is ended; `status.json` then says `timed_out`. |

`status.json` holds `state` (`running`, `succeeded`, `timed_out` or `failed`),
the command, and the seconds it took or the error. TraceLens can take longer
than the default budget on large traces.
