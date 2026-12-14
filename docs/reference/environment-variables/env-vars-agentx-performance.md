---
myst:
    html_meta:
        "description": "AgentX performance metric variables for Hyperloom: 2-D interactivity grading, noise band, early-stop mode, and the MLPerf agentic backend for MLCommons inference-endpoint replays."
        "keywords": "Hyperloom, environment variables, AgentX, HYPERLOOM_PERF_METRIC, HYPERLOOM_AGENTX_EARLY_STOP, HYPERLOOM_AGENTIC_BACKEND, mlperf, interactivity, intvty_v1"
---
# Hyperloom AgentX performance metric

Grading defaults to output throughput alone. On an agentic replay that is the
wrong objective: the canonical corpus averages ~114k prompt tokens against ~810
output tokens per request, so output-only grading optimises about 1% of the
token budget, and a variant can lift decode tok/s while degrading user-perceived
latency with no visible cost.

An AgentX workload (`--workload agentx`, the default when `HYPERLOOM_AGENTX=1`; the
session writes its workload YAML from the flags) adopts the 2-D grading shape InferenceX uses. Upstream
sweeps a concurrency ladder, keeps TTFT / ITL / TPOT percentiles separately, and
publishes a Pareto frontier with E2E normalised interactivity as the x-axis
and token throughput per chip as the y-axis. It never collapses the axes into one
weighted number, and it has no fixed interactivity target — interactivity is
a frontier coordinate, not a constraint, so a point that trades interactivity for
throughput moves along the frontier rather than violating a rule.

The rule gate on an AgentX workload (fixed concurrency, no ladder) approximates
the per-concurrency arm selection maintainers apply before submitting. A
candidate's gain is its gain over its parent on the session's objective
(`--agentx-objective`): E2E normalised interactivity P50 (median) by default, or
total token throughput. A measurement clears the bar at a gain of at least 2%.
Read against its parent, a measurement can show these defects:

- a guard broken: an axis below the noise band under the parent's, or missing
  on either side — under the P50 objective the P90 slow tail
  (`p90_regressed`), total token throughput (`total_regressed`) and the P50
  decode speed per user, `1000 / tpot_p50_ms` (`decode_speed_regressed`);
  under the total-throughput objective the P90 slow tail and P50
  interactivity (`p50_regressed`);
- under the P50 objective, a P50 decode speed more than a fixed 5% below the
  session's baseline measurement (`decode_speed_below_root`,
  `DECODE_SPEED_FLOOR_PCT` in `hyperloom.common.agentx_objective`; the noise
  band does not widen it, and a candidate that reports no `tpot_p50_ms` against
  a baseline that does breaks it);
- a failure rate more than 0.5 points above the parent's with more requests left
  unserved (`extra_failed_requests`); more short answers alone are recorded, not
  refused;
- the power budget (`--max-power-w`, `--max-per-gpu-power-w`) exceeded, or
  not measured;
- the error-rate bar: a request error rate above 10%, or none reported.

The pair is not comparable when the two benchmark windows differ by more than
5% (`duration_drift`) or a side did not report what that check reads
(`comparability_inputs_missing`).

One measurement is judged (`compare()` in `hyperloom.rulegate.agentx`):

- **improved**, and committed on that one measurement — it clears the bar, the
  pair is comparable and it shows no defect.
- A gain held back by a defect — it clears the bar and the pair is comparable,
  but it shows at least one defect — goes to a retest, which ends it (`confirm()`)
  **blocked** when the retest also clears the bar on a comparable pair and
  shows a defect of any kind, not necessarily the one the first showed, so a
  defect on both measurements; or **inconclusive** otherwise, a clean retest
  included. A blocked gain is handed to its specialist to diagnose; an
  inconclusive one is only recorded.
- **regressed** — the pair is not comparable, even when the gain clears the
  bar; or a guard, the root floor, the extra failed requests or the power
  budget breaks on a gain short of the bar; or the objective falls by the bar or
  more.
- **flat** — anything else.

A flat or regressed candidate is only recorded, unless it is a correctness fix
whose error rate is within the bar: that commits on **flat** as on
**improved**, and on **regressed** requests a fork, so the branch it was found
on keeps what it had (`hyperloom.rulegate.decision`).

The median bar is the P50 objective's fixed `bar_pct` in
`hyperloom.common.agentx_objective` (2%), a property of the objective, the
same however far into the session a test lands. Output throughput is recorded
but guards nothing: it follows the replayed window's output-length mix, not the
server.

The P90 slow tail is `e2e_norm_intvty_p90`, aiperf's summary P10 of the
per-request rate `OSL / E2EL_s`, representing the slow tail for a
`LARGER_IS_BETTER` metric.

TTFT is included in E2EL, unlike per-user `1/ITL`; on a ~114k-prompt replay TTFT
is most of what a user waits for so grading on `1/ITL` would miss it.

Default-on for AgentX runs, explicit opt-in via `HYPERLOOM_PERF_METRIC=intvty_v1`
otherwise. Any AgentX signal turns it on: `HYPERLOOM_AGENTX=1`, the bound AgentX YAML, or
the session's recorded `benchmark_mode=agentx` — so a round in a subprocess that never
inherited the env var still grades on the agentic axis. Serving frameworks only;
scriptable frameworks (xDiT, custom) keep output-throughput grading.

| Variable                       | Default                       | Description                                                                                                                                                                                       |
|--------------------------------|-------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `HYPERLOOM_PERF_METRIC`        | `intvty_v1` for AgentX, else output tput | `intvty_v1` grades E2E normalised interactivity P50 (median) as the primary objective, with the P90 slow tail, total token throughput and the P50 decode speed (`1000 / tpot_p50_ms`) each held as a guard. |
| `HYPERLOOM_PERF_NOISE_PCT`     | `5.0`                         | Noise band in percent applied to the guards. A candidate whose slow tail, total token throughput or decode speed sits within this band of the anchor is not considered worse on that axis; the median has its own fixed bar and is not subject to the band. The default is the top of the 1–5% run-to-run noise upstream records for this workload. An unparseable value raises `EnvValueError` naming the variable, rather than grading against a band nobody chose. |
| `HYPERLOOM_AGENTX_EARLY_STOP`  | `shadow`                      | AgentX checkpoint after 1800 s of profiling: the round's median interactivity over the requests finished by then, against the reference's own first 1800 s. The ruling is written to `agentx_checkpoint.json` in the round's slot. `enforce` stops an explore test that trails by more than 2%; `shadow` only writes the ruling; `off` skips the checkpoint. Any other value raises `EnvValueError`. A reference measured without a checkpoint median is never compared. A session reads it once at start, keeps the mode in `MB-manifest.json`, and judges only explore tests under `p50_interactivity`; see [Run a multi-branch session](../../how-to/run-multibranch.md#environment). |

## MLPerf agentic backend

`HYPERLOOM_AGENTIC_BACKEND=mlperf` (with `HYPERLOOM_AGENTX=1`) swaps the
AgentX client for the MLCommons `inference-endpoint` harness
(`utility/run_agentic.sh`), replaying `agentic_combined_v6` trajectories instead
of aiperf Weka traces. Each round runs on inference_suite: it serves the
session's frozen base launch (golden layer included) and runs the harness from
`MLPERF_ENDPOINTS_DIR` as the round's load, then maps the harness's
`result_summary.json` and `scores.json` into the run directory's
`client/inferencex_result.json`. A session that froze no base launch is refused
at preflight. The backend is recorded at seed; resuming a session under the
other backend is refused.

The harness publishes no per-request OSL/E2EL series, so MLPerf sessions grade
on output throughput (`HYPERLOOM_PERF_METRIC` is not honoured here) and hold
every candidate to the harness's inline accuracy (`scores.json` `score`) against the
baseline's smoke score, within the usual accuracy tolerance. A round with
unscored turns, or over the 10% error-rate ceiling, fails that gate. A baseline
without a fully scored inline accuracy stops the session
(`baseline_accuracy_failed`), so the gate is never left without a reference.

Search runs the 150-trajectory smoke set. The canonical 613-trajectory
submission is not run by Hyperloom: run `run_agentic.sh full` and upstream
`check_compliance.py` on the published recipe.

The AgentX switch pins `PORT=30000`, `MLPERF_AGENTIC_MODEL=kimi-k3` and
`--served-model-name kimi-k3`, and settles `MLPERF_AGENTIC_FLOW`,
`AGENTIC_NUM_TRAJECTORIES` and `AGENTIC_CONCURRENCY` (from the round's `CONC`)
into the recipe. The round's server serves under `kimi-k3`, the name the
harness requests, on the round's `PORT`, which the harness is given.

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_AGENTIC_BACKEND` | — | `mlperf` selects the separate MLPerf client together with `HYPERLOOM_AGENTX=1`; `inferencex` or unset does not, and any other value is refused. Otherwise `HYPERLOOM_AGENTX=1` selects native AgentX; an explicit AgentX YAML also selects it. |
| `MLPERF_ENDPOINTS_DIR` | `/opt/mlperf-endpoints` | Checkout of `mlcommons/endpoints` holding `utility/run_agentic.sh`. Checked at preflight. |
| `AGENTIC_DATASET_PATH` | — (required) | Path to `agentic_combined_v6.jsonl`. Checked at preflight; its stem is recorded as the corpus. |
| `MLPERF_TOKENIZER_DIR` | — (required) | Kimi-K3 fast-tokenizer directory the harness counts tokens with. Checked at preflight. |
| `MLPERF_AGENTIC_FLOW` | `smoke_test` | `run_agentic.sh` flow: `smoke_test` (150 trajectories) or `full` (613). |
| `AGENTIC_NUM_TRAJECTORIES` | Derived from the flow | Overrides the trajectory count. Sizes the benchmark timeout. |
| `MLPERF_AGENTIC_HARDWARE` | The session's GPU type (`$GPU_TYPE`) | Hardware key passed to `run_agentic.sh`. With neither set, the point is refused in suite config. |

Preflight also refuses a non-SGLang framework and a model path that is not
Kimi. With `INFERENCE_OPTIMIZER_BENCHMARK_TIMEOUT_SEC` unset, the benchmark cap
defaults to `trajectories × 26 s × 2 + 1800 s` (26 s per trajectory measured on
8×MI355X at concurrency 16, doubled for a cold first round, plus boot), and never
below the stock 7800 s: about 9600 s for smoke and 33,700 s for `full`.

With `HYPERLOOM_AGENTX=1`, Hyperloom generates and archives the AgentX workload YAML
from its ordinary workload flags. `--docker-image` supplies an explicit serving
image identity, required for custom models.

Canonical replay warms up 11 requests per lane plus one probe before it opens its
fixed profiling window, so its round grows with the concurrency being measured
while the window does not. That shape is fixed by `CANON_WARMUP_PER_LANE` and
`CANON_PROFILING_WINDOW_SEC` in `hyperloom.common.agentx_workload`; Hyperloom
composes only `CONC`, and the numbers below have to be re-measured when either moves. With
`INFERENCE_OPTIMIZER_BENCHMARK_TIMEOUT_SEC` unset and a `CONC` pinned, the cap
defaults to `(11 × CONC + 1) × 20 s + 3640 s + 300 s + 1800 s` (20 s per warmup
request, sized to the slowest rung of one 8×MI355X sweep -- 18.8 s at `CONC` 20 --
with about 6% over it, plus the `metric_window_s` window, metrics finalisation and
boot), and never below the stock 7800 s: about 10,200 s at `CONC` 20. A
concurrency sweep sizes this per rung from the environment the rung's own config
is launched with -- whether the `CONC` in it was pinned by the rung, inherited
from the base config or cleared by the rung -- so the rung that measures more
lanes is granted more time rather than the ladder sharing one grant. The
override itself stays the operator's: it is read from the process environment
that preflight validated, never from a rung's config. Sizing reads a rung's
workload pins as its launch would, so a rung whose config spells one the reader
refuses (`HYPERLOOM_AGENTX=maybe`) is recorded as failed with error class
`benchmark_cap_error` and the sweep carries on with the next rung.

Native AgentX profiling shares its profiler setup with fixed-sequence profiling. Configure capture steps and delay through
`benchmark.profiler.torch_profiler` (`num_steps`, `start_seconds`); a missing setting
becomes one capture of 256 steps, starting 300 seconds after measurement. A profile round
captures one window, so a YAML whose `num_profiles` is not 1 is refused when the session
starts. A profile round adds the profiler layer to the round's launch, preserving the server's runtime paths, and opens its
capture window once the replay reaches measurement. InferenceSuite owns the profiler
flags and the capture and flush; the trace digest reads each window's trace.
Profile reports are diagnostic only: the rule gate judges no profile test.
See [An AgentX session](../../how-to/run-multibranch.md#an-agentx-session).
