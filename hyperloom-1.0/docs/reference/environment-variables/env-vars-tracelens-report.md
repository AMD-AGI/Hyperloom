---
myst:
    html_meta:
        "description": "Optional TraceLens report variable for Hyperloom: HYPERLOOM_TRACELENS_REPORT adds TraceLens's analysis of a profile's trace beside the trace digest, as reference material."
        "keywords": "Hyperloom, environment variables, TraceLens, HYPERLOOM_TRACELENS_REPORT, trace digest, reference report"
---
# Hyperloom optional TraceLens report

The trace digest is the analysis every Hyperloom reader uses. TraceLens's
analysis of the same trace can be added beside it; nothing in Hyperloom decides
on it, and the analysis does not wait for it.

| Variable                     | Default     | Effect |
|------------------------------|-------------|--------|
| `HYPERLOOM_TRACELENS_REPORT` | Unset (off) | Truthy (`1` / `true` / `yes` / `on`): `install.sh` clones TraceLens at its pinned commit ([`TRACELENS_ROOT`](env-vars-paths.md)) and installs `pandas<3` into the session's Python (TraceLens at that commit fails on pandas 3), and every trace digest (single-branch `trace_analyze`, multi-branch `trace` tool) starts `python -m hyperloom.orchestrator.trace_analysis.tracelens.tracelens_analysis` on the same rank trace and graph-capture folder in the background, split for the digest's workload. It writes `tracelens/` beside the digest's files: the analysis's `kernel-agent/runs/report/` and `reports/`, `tracelens.log` and `status.json`. The analysis result carries `tracelens_report_dir`; the multi-branch tool's summary names it too. |

**Route.** The single-branch report takes the [route](env-vars-tracelens-route.md)
`HYPERLOOM_TRACE_ANALYSIS_ROUTE` names, `agent` when unset, as the single-branch
analysis did before the digest: TraceLens's skill runs under the session's
model (its requests are booked on the session's ledger, within the
[budgets](env-vars-tracelens-budgets.md)) and writes `analysis.md`. The
multi-branch tool's report takes `non-llm`, as its TraceLens tool did: no model
session per profile.

On vLLM the `agent` route writes TraceLens's deterministic fallback
`analysis.md`, not the model's analysis: vLLM writes no graph-capture traces, so
most decode kernel time stays under its graph launches, and TraceLens skips the
model when more than 10% of the kernel time is graph replay it cannot split.
That report keeps each kernel's name, time and share, without shapes, launcher
or efficiency. SGLang writes graph-capture traces beside its profile, and ATOM
too; the report passes them to TraceLens.

**GEAK.** GEAK looks for TraceLens's files under the session's `kernel-agent/`
directory when it starts: with `analysis.md` there its profiler builds its first
Top-N from it, and its architect reads the newest `kernel_candidates.json` as a
prior, which may be the report's rather than the digest's. A report still running
when GEAK starts has written no `analysis.md` yet, and GEAK then profiles on its
own, as it does with the report off.

The report runs no arch microbenchmark, since the benchmark rounds hold the
session's GPUs, so its roofline reads the checkout's arch spec or the vendor
peaks. `status.json` holds `state`: `running` (with the report's `pid`, its
start and its budget), then `succeeded`, `failed` (with the return code, or the
error when there is no checkout, no published GPU card or a route that names
none) or `timed_out`. A report still running after 3600 s is ended with every
process it started; one a cancelled job or an ended session started still runs
until it ends or reaches that budget. It runs at the lowest CPU priority, on the
host the benchmark rounds run on, and can take tens of minutes on a large
trace; each profile analysis starts one, so several can run at once.
