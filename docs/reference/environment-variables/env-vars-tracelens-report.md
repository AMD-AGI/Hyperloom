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
| `HYPERLOOM_TRACELENS_REPORT` | Unset (off) | Truthy (`1` / `true` / `yes` / `on`): `install.sh` clones TraceLens at its pinned commit ([`TRACELENS_ROOT`](env-vars-paths.md)) and installs `pandas<3` into the session's Python (TraceLens at that commit fails on pandas 3), and every trace digest of the `trace` tool starts `python -m hyperloom.trace_analysis.tracelens.tracelens_analysis` on the same rank trace and graph-capture folder in the background, split for the digest's workload. It writes `tracelens/` beside the digest's files: the analysis's `kernel-agent/runs/report/` and `reports/`, `tracelens.log` and `status.json`. The analysis result carries `tracelens_report_dir`, and the tool's summary names it. |

**Route.** The report takes the `non-llm` route: TraceLens runs without a model
and writes `analysis.json` from its perf report, with no collective candidates
and no prose, so no model session is opened per profile. SGLang and ATOM write
graph-capture traces beside their profile; the report passes them to TraceLens.

**What it writes.** In `tracelens/kernel-agent/runs/report/<run>/`:
`kernel_candidates.json`, the hot kernels it ranks, split into the ones a kernel
backend can take (`routable_kernels`) and the rest (`skipped_kernels`), and
`trace_input_manifest.json`, the trace files it read. In that run's
`tracelens/`: `analysis.json`, mapped from TraceLens's perf report of the trace;
`summary.json`, the same hot kernels as tasks and skipped kernels, each skipped
one with its reason; and `tracelens_report.json`. In `tracelens/reports/`:
`kernel_roofline.json`. The `non-llm` route writes no `analysis.md`. Nothing in
Hyperloom reads these files.

The report runs no arch microbenchmark, since the benchmark rounds hold the
session's GPUs, so its roofline reads the checkout's arch spec or the vendor
peaks. `status.json` holds `state`: `running` (with the report's `pid`, its
start and its budget), then `succeeded`, `failed` (with the return code, or the
error when there is no checkout or no published GPU card) or `timed_out`. A report still running after 3600 s is ended with every
process it started; one a cancelled job or an ended session started still runs
until it ends or reaches that budget. It runs at the lowest CPU priority, on the
host the benchmark rounds run on, and can take tens of minutes on a large
trace; each profile analysis starts one, so several can run at once.
