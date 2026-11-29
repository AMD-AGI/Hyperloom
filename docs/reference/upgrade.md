---
myst:
    html_meta:
        "description": "Step-by-step migration guide for upgrading Hyperloom. Covers required and recommended changes from 0.5.x to 0.6.0 and the generic upgrade procedure."
        "keywords": "Hyperloom, upgrade, migration, version, release notes, 0.6.0, USER_DATA_PATH, GEAK, TraceLens, Ray, AMD GPU, ROCm, session, inference optimizer"
---
# Upgrade Hyperloom version

Per-version migration steps. This page is a companion to
[Releases](https://github.com/AMD-AGI/Hyperloom/releases): a release answers *what
changed*, this page answers *what you have to do about it*.

If you are starting fresh, skip this page and follow the
[installation instructions](../install/install.md).

---

## Conventions

These labels are used throughout this page to indicate urgency:

* **Required**: Your run will fail or behave incorrectly until you do
  this.
* **Recommended**: Your run will still work, but you'll get a
  deprecation warning or sub-optimal behavior.
* **Optional**: Strictly improves UX or unlocks new features.

Hyperloom doesn't mutate your `.env` on upgrade; all migrations
below are explicit.

```{note}
Shell paths on this page follow the recommended `pip install --target .` layout.
In a source checkout, replace the `hyperloom/` prefix with `src/hyperloom/`.
The command blocks assume `REPO_ROOT` points at that workspace. No installer
exports it for you, so run `export REPO_ROOT="$(pwd -P)"` from the workspace
first — it does not survive a new shell.

The `${USER_DATA_PATH:-/workspace/hyperloom}` fallback below is the last resort
in the chain and only correct where `/workspace` is writable; on a bare-metal
host the CLI defaults to `session/` under the current directory instead. Prefer
`KERNEL_AGENT_ENV`, which the installer writes for you.
```

---

## Upgrading from 1.2.x

### Required: removed flags

These flags are rejected with `unrecognized arguments`:

* `--proposal-scoring`, `--no-proposal-scoring` and `--proposal-scorer-models`
  (the advisory proposal scorer is removed; while it was off they changed
  nothing): drop them.
* `hyperloom-multibranch run --make-before-break` and `--no-make-before-break`
  (a hosted test now closes its sandbox when it ends): drop them.

A campaign spec may keep `multibranch.make_before_break`, which is ignored with a
warning. Where the grant fits three or more tests, a hosted session now runs one more
test at once than the default did, and each test's sandbox queues for a node.

`INFERENCE_OPTIMIZER_PROPOSAL_SCORER_TIMEOUT_SEC` is no longer read and is
silently ignored, so drop it.

### Required: `session_breakdown.json` drops `ensemble_scores`

The schema stays `v6.1`, but neither a specialist round's action row nor a
Framework run row carries `ensemble_scores` any more. Only a run launched with
`--proposal-scoring` wrote it. The action row is closed to other properties, so
a breakdown whose action row holds the key no longer validates against the
packaged schema. Consumers that read it should stop.

### Required: the integrate re-baseline starts with the session's memory budget

`HL_INTEGRATE_VRAM_GUARD` and `HL_INTEGRATE_VRAM_UTIL_CAP` are no longer read
and are silently ignored, so drop them. On vLLM, an integrate re-baseline now
starts its server with the session's own `--gpu-memory-utilization`, where it
appended `--gpu-memory-utilization 0.9` unless the integrate request set the
flag itself. To keep a 0.9 budget, pass `--gpu-memory-utilization 0.9` in
`--server-args`.

A launch that pins `--moe-runner-backend` on a checkpoint that has no runner
for that backend now fails its round with the server's error, where the round
was relaunched without the flag. Fix the pin where it was set.

### Required: the hosted single-session flow is retired

`hyperloom hosted run` now only runs the multi-branch flow, handing every run
to `hyperloom-multibranch hosted run`. In 1.2.0 a campaign spec with no `flow`
ran the single-session flow; that default is gone.

* A spec must now set `"flow": "multibranch"` or carry a `multibranch`
  section, and a multi-branch run needs `multibranch.workload`,
  `workload.conc` and `workload.precision`. An unchanged 1.2.0 single spec
  (neither `flow` nor `multibranch`) ends the run with a final `exit.json`
  (`"final": true`, return code 2) and the error
  `campaign spec refused: a spec with neither flow nor multibranch ran the single flow, which is retired; set flow to 'multibranch' and add a multibranch section with workload, and give workload.conc and workload.precision`.
* A spec that still says `"flow": "single"` ends the same way with
  `campaign spec refused: flow 'single' is retired; leave flow out or set it to 'multibranch'`.
* `placement.measurement` now defaults to `hosted` for every spec; the single
  flow defaulted it to `local`. Set `"measurement": "local"` (with
  `placement.profile` `hosted-gpu`) to measure on the application container's
  own cards.
* A single-flow run in flight does not resume on this release: restarted, its
  spec is judged as a multi-branch one and refused as above, and the single
  flow's session files are ignored. Let such runs finish on 1.2.0 before
  upgrading the host.
* `optimize` no longer selects plug implementations: `--plug-profile`,
  `--manifest`, `--plug` and `--plug-config` are removed and, like any
  unknown argument, exit 2 with `unrecognized arguments`. Drop them.
  `HYPERLOOM_MANIFEST` and `HYPERLOOM_MANIFEST_OVERRIDES` are no longer read,
  and a session's `plugs.resolved.json` is no longer written or read back on
  `--resume-from`; an old session that has one resumes and ignores it.
* `HYPERLOOM_EVENTS_DIR`, `HYPERLOOM_MCP_HOST`, `HYPERLOOM_MCP_PORT` and
  `HYPERLOOM_MCP_TOKEN` are no longer read or checked; a host may stop
  setting them (any value is accepted and removed from the environment of
  every child). The single flow's MCP host tools and progress events are gone,
  and the Coordinator no longer reads `hosted/control/stop.json`; stop a run
  with a signal.
* `options.conc_sweep` is no longer part of the spec: it switched the single
  flow's sweep, and like any unknown field it is now accepted and ignored.
  Turn a multi-branch run's sweep off with `"multibranch": {"conc_sweep": false}`.
  The single flow's two other sweep behaviours go with it: restarted, the
  hosted entry no longer runs the unfinished sweep of a closed single-flow
  session, and that sweep no longer warns when its estimate outlasts the
  hosted grant.

### Required: `session_breakdown.json` drops the held Critic verdict

The schema stays `v6.1`, but a Critic ruling no longer carries `held_to_rule`,
`effective_verdict` or `failure_reason_code`: not in `critic_review` on a phase
or framework proposal, not on its `critic_review.variants[]` rows, and
`critic.iterations[].framework_reviews[]` no longer carries `effective_verdict`
or `failure_reason_code`. Consumers that read `effective_verdict` read
`verdict` instead: the loop no longer downgrades a ruling, so `verdict` is the
one it acted on.

### Required: `session_breakdown.json` drops `critic_review.variants`

The schema stays `v6.1`, but `critic_review` on a phase or framework proposal
no longer carries `variants`. A `review_verdict` rules on a proposal with one
`verdict`; its per-variant `verdict_map` form had no producer and is now
rejected as a `review_verdict` with no `verdict`. 1.2.x wrote `variants` as an
empty list on every reviewed phase proposal. Consumers that read it should stop.

### Required: `state.json` drops the policy denial log

`state.json` no longer carries `policy_denial_history` or
`policy_denial_streak`, the Orchestration prompt no longer has a
`=== Recent policy denials ===` block, and the `why_denied` context tool is
removed. A session written by an earlier release still resumes: the two keys
are dropped on load. A denial is still recorded where it was read from before:
as a `policy_denied` observation in the denied agent's inbox, as a `denials`
row on the phase event in `session_breakdown.json`, and as a
`PolicyGate denied intent` warning in the log. Anything that read the two
`state.json` keys reads the `denials` rows instead.

### Required: `SWEEP` is renamed `CYCLE_END` and runs no concurrency sweep

The phase between `KERNEL_AGENT` and `CLOSE` is now `CYCLE_END`. It integrates
pending KEEPs and validates the stack, then loops back or closes; it no longer
dispatches a `conc_sweep` task. Update anything that matches on the old names:

* The phase is `CYCLE_END` in `state.json`, `phase_history` and
  `session_breakdown.json`.
* It has no phase budget and no budget flag: the session budget alone gates it.
  The SWEEP budget flag is rejected with `unrecognized arguments`, and so is
  `--conc-sweep-total-budget-sec`. The share SWEEP held moves to the
  optimisation phases: `FRAMEWORK_AGENT` defaults to 0.40 and `KERNEL_AGENT` to
  0.50, what a session with the sweep off already ran with.
* Its exit is `cycle_end_done` (also the stop reason when no further cycle
  runs); the SWEEP stop reasons no longer occur.
* Its predicate input is `cycle_end_result` (`settled`, `reloop`) instead of
  `sweep_result`.
* A session that reached it reports `outcome.stage_reached` `cycle_end` where it
  reported `conc_sweep`.
* The workflow-evaluation contract is `hyperloom.workflow_evaluation.v4`
  (`workflow_contract.v4.json`); a consumer that matches the version string or
  the SWEEP vocabulary moves to it.

The concurrency sweep runs after CLOSE instead of inside the session.
`--enable-conc-sweep` is on by default (`--no-enable-conc-sweep` turns it off),
and `hyperloom conc-sweep SESSION_DIR` runs it by hand. It writes the same files:
`reports/conc_sweep_summary.json`, `reports/conc_sweep_raw.csv`,
`reports/conc_sweep_curve.png` and the `conc_sweep_summary` /
`conc_sweep_curve_png` keys of `final.json`, and packages the session again so
the package carries them. The `conc_sweep` timeline event of
`session_breakdown.json` and the sweep's result in `state.json` are gone. A
session recorded in `SWEEP` does not resume: finish it under the build that
started it.

The sweep also adds its report to `session_breakdown.json` as the top-level
`conc_sweep_summary`, rewritten after every point. A consumer that read the
sweep from the `conc_sweep` timeline event reads it there instead, and has to
read the breakdown again after CLOSE to see it. The key is the one breakdowns
carried the sweep under before #1455, but the section is the schema `2.0`
report: its point rows, `comparison` and `summary` keep their fields, while its
header names the ladder `concs`, drops the budget keys, `was_skipped` and the
report paths, and adds `partial`, `in_progress` and `cancelled` to `status`.
Both lineages' shapes are in
[`session_breakdown.json` integration in Hyperloom](session-breakdown.md).

### Required: `hyperloom session report` is removed

`hyperloom session report` (and `python -m
hyperloom.inference_optimizer.tools.dump_session_report`) no longer exists:
the command prints the `hyperloom` usage and exits 2, and the module fails
with `No module named`. Nothing writes `session_report.md`,
`session_report_prompt.json` or `session_report_llm_raw.txt` any more; a
session never wrote them on its own, only this command did. Drop the command
from scripts, and read `reports/final.md` for the session's own summary and
`session_breakdown.json` for the recorded facts. Neither file changes.

`HYPERLOOM_REPORT_LLM_BACKEND`, `HYPERLOOM_REPORT_MODEL` and
`HYPERLOOM_REPORT_MAX_TOKENS` are no longer read and are silently ignored, so
drop them.

### Required: files outside a round's run directory are no longer copied into it

Since 1.2.0 a round on InferenceSuite writes its server log, results and
traces inside its own run directory. Hyperloom still looked for them elsewhere
after every explore, integrate, rebench, concurrency-sweep and multi-branch
round, and that search is removed:

* `server.log`, `gpu_metrics.csv`, `profile_*.trace.json.gz`,
  `inferencex_result*.json` and `results*.json` files written during the round
  at the top of `/workspace`, `$INFERENCEX_PATH` and `$RESULT_DIR` are no
  longer copied into the round's run directory, and a round's
  `nonfatal_warnings` no longer carry `harvested_leaked_artifact:<path>`. A
  file another process wrote under one of those names could replace the
  round's own `server.log` or be read as its accuracy result.
* `INFERENCE_OPTIMIZER_LEAK_ROOTS`, which named other directories to search, is
  no longer read and is silently ignored, so drop it.
* The multi-branch measurement runner no longer copies those names from the top
  of its work directory into the files it signs. On a host that reports itself
  multi-node it also no longer writes a merged `gpu_metrics.csv` at the top of
  those files; each round's run directory still gets its own.

### Required: the accuracy eval runs after the measured bench

On a single node, `hyperloom optimize` tests a served fixed workload in two
rounds on one server: a bench that boots the server and is discarded, then the
measured bench. The accuracy eval now runs after the measured bench, in the
measured round, and never in the discarded one. This holds for a genuine
baseline and its retries, a PRELUDE warm replay, the KERNEL stack validation,
the KERNEL integrate re-baseline, the FRAMEWORK integrate bench and an EXPLORE
variant. In 1.2.x the eval ran in the discarded round, before the measured
bench; the integrate bench ran it in both rounds, and the KERNEL re-baseline
ran it in a third round after a second load. An eval before the measured bench
left the server's KV pool filled, so the measured bench read lower, and a
KERNEL candidate measured on a server no eval had touched was graded against
an anchor measured after one.

* **Throughput shifts once.** Every figure a single-node fixed-workload
  session measures is now taken on a server no eval has loaded. A session's
  anchor and its candidates move together. Do not resume a session started on
  an earlier build: its anchor was measured after an eval, and the candidates
  measured after the upgrade would be graded against it. Do not compare
  sessions, reports or Recipe KB records taken before and after the upgrade.
  Multi-node sessions do not move: their discarded pass still runs the eval
  before the measured pass. AgentX, MLPerf and scriptable workloads, profiled
  rounds and concurrency sweeps run the rounds they ran, with two exceptions
  for an MLPerf point: a specialist's rebench of it (see *allow a specialist's
  rebench two benches* below), and a warm replay of it, which is still refused
  (`yaml_build_error`: the harness scores an MLPerf point inline, so the eval
  a replay forces has no round to run in) but now by its measured round,
  after the discarded bench ran; it used to be refused before any round.
* The integrate bench runs the eval once, in its measured round; it ran it
  twice.
* The KERNEL integrate re-baseline evaluates every candidate in its measured
  round. It used to evaluate only a candidate whose throughput cleared the
  KEEP gate, in a third round that repeated the load. Its task directory has
  no `accuracy_round/`, and its result no longer carries `accuracy_stage` with
  `status: succeeded` or `skipped`. The task parameters
  `defer_accuracy_until_after_measure`, `post_measure_accuracy_min_tput` and
  `post_measure_accuracy_keep_policy` are no longer read. Every candidate
  now pays for an eval: a re-baseline is a boot, two loads and an eval,
  where a candidate below the KEEP gate cost a boot and two loads, so fewer
  candidates fit a KERNEL budget when the eval is long.
* A KERNEL candidate whose measured round did not run to its end gets no
  verdict. The re-baseline is now held to the budget check a baseline's
  measured round is, at the price of the session's last measured round with
  its eval. When the session cannot pay for the round, or its clock stops
  the round, the integrate request fails with `decision: NEEDS_REVIEW` and
  `error_class: session_time_exhausted`, the patch is reverted, and
  `rebaseline_detail` carries the re-baseline's result with
  `measure_round_dropped`. In 1.2.x the round was not checked against the
  budget: it ran into the session clock, and a candidate the clock stopped
  there was graded on its discarded bench, which usually read as a REVERT.
  A candidate the session has time to measure but not to evaluate is no
  longer measured.
* An EXPLORE variant's decision round evaluates and its warm-up round does
  not (`eval.enabled: false` in the `config.yaml` of the warm-up's run
  directory). The eval's results file lies under the decision round's run
  directory (`vNN_<name>/variant_00_<name>/`), no longer under
  `vNN_<name>/warmup_round/`.
* An eval that fails after the measured bench leaves the bench standing. The
  attempt's result is `succeeded` with its throughput, carries
  `accuracy_stage` (`status: failed`, the eval's `error_class` and `error`,
  and the run directory as `workspace`) and `post_measure_accuracy_failed` in
  `nonfatal_warnings`, and has no `accuracy`. In 1.2.x the eval failed the
  warm-up round and the attempt with it (`baseline_warmup_round_failed`),
  before any measured bench ran. What follows depends on the caller:
  * A genuine baseline whose eval exited non-zero (`eval_failed`) is ruled as
    an eval failure, as before: with `--enablement eval` or `all` on a single
    node it is recorded with `baseline_eval_failure_kind:
    eval_runtime_failure` and not promoted; otherwise the run stops with
    `stop_reason: baseline_accuracy_failed`. In the second case the baseline
    is now promoted with its throughput and no accuracy reference, where it
    used to be a failed baseline.
  * A genuine baseline whose eval was stopped by the round's cap, or whose
    server died during the eval, is ruled like any baseline without a score:
    recorded as an eval failure of kind `accuracy_unavailable` and not
    promoted, or the run stops with `baseline_accuracy_failed`.
    `accuracy_stage.error_class` names the stop (`round_timeout`, a
    server-death class). In 1.2.x the same stop ended the warm-up round, and
    the attempt ended under that class.
  * A genuine baseline whose eval the session clock stopped
    (`accuracy_stage.error_class: session_time_exhausted`) is not ruled on
    accuracy: the run's own stop is neither an eval failure nor a reason for
    `baseline_accuracy_failed`. The baseline is promoted with its throughput
    and leaves `baseline_accuracy: 0.0` in `state.json`. In 1.2.x the clock
    stopped the warm-up round and the attempt ended as
    `session_time_exhausted` with no baseline.
  * A warm replay has no result without its score, so its bench does not
    stand: the replay fails under the eval's class (`eval_failed`, or
    `session_time_exhausted` when the session clock stopped the eval) and is
    rolled back, as a replay whose eval failed was in 1.2.x.
  * A KERNEL re-baseline is graded on its throughput, and a KEEP-eligible
    candidate ends `NEEDS_REVIEW` in a session that holds an accuracy
    reference, as one whose third round failed did.
  * An integrate bench or EXPLORE variant keeps its row
    (`nonzero_rc_after_complete_protocol:1` in its warnings) and its accuracy
    gate rules on the missing score (`accuracy_unavailable`). One whose eval
    the session clock stopped is skipped and stays out of the ledger, as a
    round the clock stops anywhere is.
* A baseline that kept its cold warm-up figure
  (`baseline_measure_round_dropped_low_budget`) carries no accuracy and has
  `run_eval_disabled: true`: the round the budget refused is the one that
  evaluates. It used to carry the warm-up's score. It is not ruled on
  accuracy: it neither stops the run nor is recorded as an eval failure, and
  an enablement revalidation that ends this way leaves its window open for
  another revalidation (recorded as a window the run stopped). Once promoted
  it leaves `baseline_accuracy: 0.0` in `state.json`. PRELUDE still retries a
  cold anchor or closes on it (`baseline_anchor: cold`).
* A warm replay keeps no cold warm-up figure. When the budget refuses its
  measured round, or the session clock stops that round, the replay ends
  `failed` with `error_class: session_time_exhausted` (and the gate's
  evidence as `budget_shortfall` when the round was refused) and is rolled
  back. In 1.2.x it kept the warm-up's figure with the warm-up's score and
  was judged on them.
* An eval the round refuses before it starts (`eval_context_too_short`, eval
  tooling that is not staged) is reported by the measured round, after the
  discarded bench ran. The warm-up used to report it before it booted.
* The measured round's wall-clock, which `state.json` keeps as
  `baseline_warm_runtime_sec` and which prices the next measured round, an
  EXPLORE decision round and one more variant, now includes the eval. The
  warm-up's wall-clock no longer does: `baseline_runtime_sec` and
  `baseline_post_ready_runtime_sec` in `state.json`, and `runtime_sec` and
  `post_ready_runtime_sec` in the PRELUDE inputs of
  `session_breakdown.json`, are a boot and a load, and a load. For a
  workload whose eval is long these drop by most of their value while
  `baseline_warm_runtime_sec` and `warm_runtime_sec` grow by the same
  amount; one test of the point costs what it did. Do not compare these
  fields across the upgrade. A session's first measured round is priced at
  its warm-up's time after ready, which holds no eval, so that one round can
  be admitted with less time left than its eval needs: `priced_by` in
  `measure_round_dropped` reads `warmup_post_ready` (was
  `warmup_post_ready_less_eval`), and `eval_runtime_sec` is no longer
  subtracted anywhere.
* A baseline that kept its warm-up's figure because the measured bench fell
  more than 25% below it (`baseline_downward_drift_anchor`) now carries the
  rejected round's wall-clock as `measure_round_runtime_sec`, so
  `baseline_warm_runtime_sec` is set after such an anchor too. It was `0`,
  which priced every later measured round at the warm-up's time after ready.
* CLOSE waits for its full-stack revalidation twice what one test of the
  point cost the baseline (`baseline_runtime_sec` plus
  `baseline_warm_runtime_sec`), no less than 600 s. It waited twice
  `baseline_runtime_sec`, which no longer covers a revalidation whose eval
  outlasts its boot. A point measured in one round keeps the old wait.
* A specialist that benches is admitted only when one test of the point and
  ten minutes of startup fit (`baseline_runtime_sec` plus
  `baseline_warm_runtime_sec`, plus 10 min), since its rebench runs that
  test. The floor was `baseline_runtime_sec` plus 10 min.
* In `session_breakdown.json`, a baseline action has no round row labelled
  `accuracy`. Its `measure` row carries the eval's figures and
  `run_eval_disabled: false`; its `warmup` row has `run_eval_disabled: true`
  and no accuracy.
* The error lines for an eval-rooted baseline failure read `the accuracy eval
  failed on a genuine baseline, ...` and `the accuracy eval failed; the
  attempt is not run again without it.` (they named `InferenceX run_eval`),
  and the line for an eval that never reached its server ends `it is not
  ruled on as an eval failure.`

### Required: a baseline takes its accuracy from its own attempt

A benchmark attempt that runs a discarded warm-up round and then a measured
round on the same server (a genuine baseline, a PRELUDE warm replay, the KERNEL
stack validation) runs the accuracy eval after its measured bench (see the
section above). The result the attempt returns carries that round's score. In
1.2.x the eval ran in the warm-up round, the result of the measured round
carried no score, and each reader searched the attempt's directory for the
warm-up's results file. A baseline is no longer given a score found by
searching the directory above its round: it is ruled on what its own attempt
measured.

* The result of such an attempt carries `accuracy`, `accuracy_task`,
  `accuracy_metric`, `accuracy_source`, `accuracy_definition_digest` and
  `accuracy_eval_kind` of the round that ran the eval. The `measurement` the
  session breakdown records for the action carries the first four of them;
  for a warm replay and a stack validation its `accuracy` was `null`.
  `accuracy_eval_kind` did not appear on such a result before; it is `""` for
  an `lm-eval` score. The score, and every verdict taken on it, is the one
  the search found.
* A warm replay evaluates even when its recipe sets `RUN_EVAL=false`. The
  round that runs the forced eval, now the measured round, is recorded as one
  that evaluated: its round row has `run_eval_disabled: false` and its score.
  In 1.2.x the forced eval ran in the warm-up round, whose row had `true` and
  no score.
* A warm replay is judged on the score its result carries; it no longer looks
  for an `lm-eval` results file under its task directory. `eval_ran` in
  `warm_replay_outcome` (`state.json`) and in the warm-replay `measurement` of
  `session_breakdown.json` is `true` when the replay's result carries a score
  and `false` otherwise. A results file that could not be decoded, or that held
  no recognised metric, used to give `eval_ran: true` with no score; it now
  gives `false`. For a replay without a score, `eval_error`, the reason on its
  accuracy gate row and the log line `warm-replay admitted without an accuracy
  verdict` read `the replay's result carries no accuracy score`, where they
  quoted the results-file search (such as `no results*.json in <directory>`).
  The verdict on a score is unchanged: a collapsed score rejects the replay,
  and a score taken under another eval definition than the baseline's is no
  verdict. A replay without a score is admitted and marked as before, now also
  when a results file lies elsewhere under its task directory; for a
  multi-node replay that file was its own discarded warm pass's (see below).
* A genuine baseline whose own attempt left no usable score no longer
  continues on a score found in the directory above its round. For an attempt
  of one round (a multi-node, AgentX or scriptable baseline) that directory is
  `runs/baseline`, so the score could come from any other attempt of the
  session, and nothing tied it to this attempt's launch. The search also
  replaced a score the attempt itself measured as zero or below the
  enablement floor; the baseline is now ruled on the score it measured.
  Such a baseline takes the route a first baseline without a usable score
  always took. With `--enablement eval` or `all` on a single node it is
  recorded as an eval failure and not promoted: a first baseline opens the
  enablement lane, a re-baseline leaves the anchor and its reference as they
  were. A re-baseline that used to pass this ruling on the score the search
  found now leaves what a failed baseline leaves: a `baseline` row in
  `last_action_failures` (`state.json`, shown to the model each turn), the gap
  derived from that row, and a `what_failed` entry in the published recipe.
  Otherwise, and in a multi-node session, the run stops with
  `stop_reason: baseline_accuracy_failed`; so does a genuine baseline whose
  eval aborted its round, which another attempt's score used to keep
  running. The stop line and the round's eval output name the failure to fix.
  A run that used to continue on another attempt's score now takes one of
  these two routes.
* In a multi-node session the searched directory also held the attempt's own
  discarded warm pass (`mn_warmup`), which runs the same eval as the measured
  pass, so the score the search found could be that pass's as well as another
  attempt's. A multi-node attempt is ruled on its measured pass alone, and
  three outcomes change when that pass has no usable score of its own. A
  baseline whose measured pass succeeded without one stops the run with
  `baseline_accuracy_failed`, where the found score let the run continue on
  it. A baseline whose measured pass was aborted by its eval stops the
  run on that attempt, where the found score left a failed attempt that was
  retried. A warm replay whose measured pass left no score is admitted
  without an accuracy verdict and marked (`eval_ran: false`), where it was
  judged on its warm pass's score and rejected when that score had collapsed.
  A multi-node attempt whose measured pass scores is unchanged.
* A native AgentX baseline whose accuracy round did not run, because it was
  refused before it started or stopped by the run (the session clock, a
  shutdown), has no score and is ruled like any baseline without one:
  recorded as an eval failure and not promoted, with the
  `last_action_failures` row above, or the run stops with
  `baseline_accuracy_failed`. That was already the ruling for the first
  baseline of a session; a later attempt used to pass on the score an earlier
  attempt's accuracy round had left. `agentx_accuracy_round.error_class` on
  the result names why the round did not run.
* The session's accuracy reference (`baseline_accuracy` and its digest in
  `state.json`) is written only when a baseline is promoted, together with
  its throughput. Measuring a baseline used to write the score the search
  found into the session state while the baseline was still running, so a
  baseline that was not promoted (`anchor_held`, an eval failure, a failed
  attempt) replaced the reference while the throughput anchor stayed; it now
  leaves both as they were.
* `baseline_accuracy_salvaged_from_sibling_attempt` no longer appears in a
  result's `nonfatal_warnings`. Every log line that names a salvage or a
  sibling attempt is gone: `cold-start guard — reading accuracy=... from the
  warmup round`, `salvaged a measured baseline accuracy=... from a sibling
  attempt`, `eval-rooted baseline failure, but salvaged a valid baseline
  accuracy=... from a sibling attempt (...); not stopping the run` and
  `eval-rooted baseline failure and the sibling attempt measured
  accuracy=... (...); stopping the run`. The warning for an eval failure that
  goes to enablement reads `eval-rooted failure; routing to enablement
  (RUN_EVAL stays on).`
* A promoted baseline that scored nothing leaves the session without an
  accuracy reference: `baseline_accuracy` is `0.0` and
  `baseline_accuracy_definition_digest` is empty in `state.json`. The score
  and digest of the anchor it replaced used to stay beside the new
  `baseline_tput`. A re-baseline whose eval left no score reaches this when
  the run stops with `stop_reason: baseline_accuracy_failed` (`--enablement
  off` or `launch`, or a multi-node session) and it is promoted: it measured
  higher than the anchor, it is an enablement revalidation, or it corrects a
  cold anchor. Its throughput becomes the anchor as before, and the reference
  is dropped with the anchor it belonged to. One that is not promoted
  (`anchor_held`) leaves the anchor and its reference as they were. A session
  resumed after a promoted one stopped the run grades candidates on
  throughput alone, as it does after a first baseline that stopped the same
  way; it used to grade them against the score of the previous stack. With
  `--enablement eval` or `all` on a single node such a re-baseline is recorded
  as an eval failure and not promoted, so the anchor and its reference stay
  as they were.

### Recommended: drop `INFERENCE_OPTIMIZER_RESCUE_PATHS` and `INFERENCE_OPTIMIZER_BASELINE_SERVER_READY_SEC`

Both are no longer read and are silently ignored. Since 1.2.0 the first has
had no effect, because a round's results are read from its run directory
alone, and an integer value of the second has had none, because every round
already held its server boot to the round's own time limit. A value of the
second that was not an integer raised `ValueError` when the configuration of a
round that keeps its server across rounds was written, before that round ran;
it is now ignored like any other. The readers that went with them could not
run either, so the warnings
`rescued_from_leaked_path:<path>`, `rescued_copy_into_workspace_failed`,
`raw_inferencex_result_used` and `benchmark_report_success_false`, and the
error classes `no_benchmark_workspace` and `benchmark_report_invalid_metric`,
no longer occur.

### Recommended: `result_dir` is no longer a task parameter

`result_dir` told the benchmark script of the harness before 1.2.0 where to
write. No round has been handed it since 1.2.0, and the `baseline`, `explore`
and `integrate` tasks now ignore it, whatever its value:

* `integrate` still read it: a task that carried `result_dir` had its bench's
  accuracy searched in that directory, where no round writes, and its accuracy
  round written below it. The accuracy of a bench is now always read from, and
  its accuracy round always written into, the bench's own directory.
* A `result_dir` with whitespace or a shell metacharacter failed a `baseline`
  attempt and an `explore` round as `bad_param`; it no longer does.
* A baseline result no longer carries `result_dir`. On a succeeded round it
  repeated `workspace`, which still names the round's run directory.
* The baseline fingerprint, which decides whether a proposed baseline repeats
  one already queued or measured, is six parameters instead of seven. Two
  proposals that differ only in `result_dir` are now the same baseline. In a
  session resumed across the upgrade, a baseline proposed again is not matched
  with one measured before the upgrade and runs once more.

Custom workload scripts are not affected: a script is still run with
`RESULT_DIR` in its environment and writes its result there.

### Recommended: the session package no longer collects `benchmark_report.json` and `summary.txt`

The package collected every `runs/**/benchmark_report.json` and
`runs/**/summary.txt`, the report and summary of a round before 1.2.0. No
round writes either. A 1.2.0 session that replayed a GEAK candidate on GEAK's
own harness has a `benchmark_report.json` per replayed point under
`runs/integrate/`; packaged again by this build, the package leaves those
files out. They stay in the session directory. A round's `report.json`,
`launch.json`, `config.yaml`, `phase_marks.json` and
`inferencex_result.json` are collected as before.

### Recommended: drop the EXPLORE pre-filter settings

The opt-in EXPLORE pre-filters are removed: the cross-session measurement
store, the InferaSim projection, the recording of measured anchors and the
anchor harvest. A session that set none of their switches measures the same
variants and reaches the same verdicts as before. Its explore result no longer
carries `projection`, which was `null` unless the projection was on.

These variables are no longer read and are silently ignored, so drop them:

* `HYPERLOOM_MEASUREMENT_STORE` and `HYPERLOOM_MEASUREMENT_MAX_AGE_DAYS`;
* `HYPERLOOM_EXPLORE_PROJECTION`, `HYPERLOOM_EXPLORE_PROJECTION_MARGIN_PCT`,
  `HYPERLOOM_EXPLORE_PROJECTION_CALIBRATED_MARGIN_PCT` and
  `HYPERLOOM_EXPLORE_PROJECTION_TOP_K`;
* `HYPERLOOM_INFERASIM_ROOT`, `HYPERLOOM_INFERASIM_MODE`,
  `HYPERLOOM_INFERASIM_ESTIMATOR`, `HYPERLOOM_INFERASIM_MODEL`,
  `HYPERLOOM_INFERASIM_WORKLOAD`, `HYPERLOOM_INFERASIM_GPU_ARCH`,
  `HYPERLOOM_INFERASIM_HBM_GB` and `HYPERLOOM_INFERASIM_SERVING_MODEL`;
* `HYPERLOOM_INFERASIM_ANCHOR_STORE`, `HYPERLOOM_INFERASIM_ANCHOR`,
  `HYPERLOOM_INFERASIM_ANCHOR_SCALING`, `HYPERLOOM_INFERASIM_HARVEST`,
  `HYPERLOOM_INFERASIM_HARVEST_PYTHON`, `HYPERLOOM_INFERASIM_HARVEST_GPUS` and
  `HYPERLOOM_INFERASIM_HARVEST_TIMEOUT_SEC`.

A session that had set one of the switches now sees this:

* A variant a filter used to drop is benchmarked. The `skipped_dup` reasons
  `measured_revert_before`, `projection_decisively_slower` and
  `projection_outranked` no longer occur, and a round takes as long as its
  whole grid. Nothing replaces the cross-session skip: a launch that REVERTed
  in an earlier session is measured again in a new one.
* A round no longer writes `_projection/` or `_anchor_spec/` under its output
  directory.
* Hyperloom no longer writes into the anchor-store directory: no
  `measured/*.json` point from a decision round, no `harvested/*.json`, no
  index update and no `.harvest-*.lock`. Files already there are left as they
  are. Tooling outside Hyperloom that read the measured anchors gets no new
  point from a session.
* The measurement-store directory is no longer read or written. Its records
  are left in place and can be deleted.
* No server is booted for an anchor harvest
  (`HYPERLOOM_INFERASIM_MODE=benchmark` booted one when the store had no anchor
  for the regime).

Two packaging changes come with it:

* The `inferasim` extra is removed: drop it from install commands.
* The wheel no longer ships the projection's workload template,
  `hyperloom/inference_optimizer/assets/inferasim/inferasim_workload.yaml`.

The multi-node `infera` backend is a different thing and is unchanged.

### Recommended: read a baseline round's config from its run directory

A benchmark attempt that runs a discarded warm-up round and a measured round
on one server (a genuine baseline, a PRELUDE warm replay, the KERNEL stack
validation and the KERNEL integrate re-baseline) used to write a copy of its
config for each round, `warmup_round/baseline_lifecycle.yaml` and
`measure_round/baseline_lifecycle.yaml`, with a `server_lifecycle` block, a
pinned `PORT` and that round's `RUN_EVAL`. Neither file is written. Both
rounds run the attempt's one config, `baseline_config.with_envs.yaml`; which
round boots the server, the port it answers on and which round evaluates are
set on the round, and the rounds they produce are the ones they produced.

* If you read `baseline_lifecycle.yaml`, read `config.yaml` in the round's
  run directory (`warmup_round/suite_run_<n>/`, `measure_round/suite_run_<n>/`)
  instead: it holds what the round ran, its port and its eval switch included.
* `baseline_config.with_envs.yaml` of such an attempt now carries the round's
  cap as `timeout_seconds` and `PYTHONUNBUFFERED: '1'` under `envs`, as the
  config of a single-round attempt (multi-node, AgentX, a profiled round)
  already did. The server was started with that variable before; the
  attempt's `launch_evidence.json` now also lists it in
  `requested_server_env`, and its `recipe_digest` is the digest of the file
  with those two values.
* A single-round attempt no longer looks for a server record in its task
  directory when it ends; its round stops the server it started, as before.
  The info line `cold-start double-run not eligible (...)` is no longer
  logged.

### Recommended: drop `INFERENCE_OPTIMIZER_RUN_GRID_WARMUP` from `hyperloom optimize` launches

The FRAMEWORK integrate bench discards a first bench exactly where a baseline
does: on a single node, for a served fixed workload that is not profiled.
There it boots one server, runs the discarded bench, then the measured bench
and its eval, and stops the server. `hyperloom optimize` no longer reads
`INFERENCE_OPTIMIZER_RUN_GRID_WARMUP`: set to `0` it used to make the bench a
single round on a server booted for it, while the baseline the bench is
graded against was measured on a warmed one.

* Remove the variable from `hyperloom optimize` launches. A launch that set it
  to `0` now runs the discarded bench: the integrate bench takes one more
  load, and its row carries `run_grid_warmup_discarded_first` and
  `warmup_round_tput:<value>` in `nonfatal_warnings`. A launch that left it
  unset runs the rounds it ran.
* `hyperloom-multibranch` still reads the variable, as the default of a test
  whose request names no warm-up count.
* A variant's two rounds run from its one config,
  `variant_NN_<name>/config.yaml`. `variant_NN_<name>/warmup_round/config.yaml`
  is no longer written, and the variant's `config.yaml` no longer carries a
  `server_lifecycle` block or the port picked for the pair (it keeps a `PORT`
  the point itself names, which the pair does not run on). Read
  `config.yaml` in a round's run directory
  (`variant_NN_<name>/warmup_round/suite_run_<n>/`,
  `variant_NN_<name>/suite_run_<n>/`) for what the round ran, its port
  included. The variant's `launch_evidence.json` follows the file: its
  `requested_server_env` no longer lists the picked `PORT`, and its
  `recipe_digest` is the digest of the file without the block.
* A variant whose discarded bench failed (`warmup_round_failed`) leaves a
  `config.yaml` that carries the round's cap as `timeout_seconds` and
  `PYTHONUNBUFFERED: '1'`, as one whose measured bench ran always did.
* The error class `warmup_yaml_build_error` no longer occurs: the variant's
  config is built once, and a build that fails is `yaml_build_error` or the
  refusal's own class, as before.
* The info line `warmup-before-measure not eligible (...)` is no longer
  logged. Server pids that outlive the stop of the pair's server are logged
  as `held test: pids ... outlived SIGKILL` (was `grid: pids ...`).
* On a multi-node host, and for a profiled or scriptable point, a launch
  that set the variable to `0` runs the rounds it ran, but an integrate bench
  or an EXPLORE variant there must now have session time for one more round
  before it starts, as on a launch that left the variable unset.

### Recommended: read an EXPLORE variant's round config from its run directory

An EXPLORE variant whose server can be held (a single node, a served workload
that is not profiled) runs the rounds it ran: for a fixed workload a
discarded warm-up bench and then the decision bench with its eval, on one
server in the variant's directory `vNN_<name>/`; for AgentX one round. Which
round boots the server, the port it answers on and which round evaluates are
now set on the round. They are no longer written into the two configs the
rounds run from.

* `vNN_<name>/warmup_round/variant_00_<name>/config.yaml` and
  `vNN_<name>/variant_00_<name>/config.yaml` no longer carry a
  `server_lifecycle` block or the port picked for the variant (each keeps a
  `PORT` the point itself names, which the rounds do not run on), and the
  warm-up's file carries the variant's own `RUN_EVAL`, where it used to say
  `false`. Read `config.yaml` in a round's run directory
  (`.../warmup_round/variant_00_<name>/suite_run_<n>/`,
  `.../variant_00_<name>/suite_run_<n>/`) for what the round ran: its
  `lifecycle`, its `server.port` and `eval.enabled`, which is `false` for
  the warm-up whatever the variant asks.
* The `launch_evidence.json` beside each of the two configs follows its file,
  and so does the `launch_evidence` of the variant's ledger row and of a
  KEEP: `requested_server_env` no longer lists the picked `PORT`,
  `recipe_digest` is the digest of the file without the block, and the
  evidence of a variant whose warm-up failed lists the variant's own
  `RUN_EVAL`.
* Every variant is tested on a port of its own. The variants of one EXPLORE
  round used to share one port, one after the other.
* An `explore` task's `baseline_double_run` parameter is no longer read.
  Hyperloom never set it on an `explore` task; a task that carried `false`
  ran the variant's decision bench on a freshly booted server, without the
  warm-up the baseline it is graded against had. A variant of a fixed
  workload whose server can be held now always runs both rounds.
* A variant's server is stopped once, when the variant ends or before its
  AgentX accuracy round. Server pids that outlive the stop are logged once,
  as `held test: pids ... outlived SIGKILL` (was `explore: pids ...`).

### Recommended: allow a specialist's rebench two benches

The optional rebench a GPU specialist can run on its leased cards
(`python -m hyperloom.orchestrator.specialists.rebench`) now measures the way
the integrate bench does. On a single node, for a served fixed workload that
is not profiled, it boots one server on `--port`, runs a bench it discards,
then the measured bench and the eval the point asks for, and stops the
server. In 1.2.x it ran one bench on a server booted for it, while the
integrate bench its figure is compared with was measured on a warmed server.
The flags and the keys of the JSON result are unchanged, and `port` still
reports the port the server answered on.

* `output_throughput` and the latency figures are the second bench's. Do not
  compare a rebench result from before the upgrade with one from after.
* A rebench takes about two benches of wall time: one boot, as before, and
  one more load. The specialist prompt says so.
* `warnings` of a rebench that measured carries
  `run_grid_warmup_discarded_first` and `warmup_round_tput:<value>`. A rebench
  whose discarded bench failed is `ok: false` with `status: failed`, carries
  `run_grid_warmup_round_failed` beside `rebench_failed:<error>` in
  `warnings`, and names the discarded bench's run directory as `workspace`;
  its `abort_reason.json` has `error_class: warmup_round_failed`.
* The discarded bench writes its run directory under
  `<output>/variant_00_specialist-rebench/warmup_round/`. The variant's
  `config.yaml` no longer carries a `server_lifecycle` block or `--port` as
  `PORT` (it keeps a `PORT` the point itself names, which the rounds do not
  run on); read `config.yaml` in a round's run directory for the port and for
  which round evaluates. `launch_evidence.json` follows the file: its
  `requested_server_env` no longer lists that `PORT`, and its `recipe_digest`
  is the digest of the file without the block.
* A rebench of an MLPerf point is two harness runs on one server too, as
  the integrate bench of an MLPerf point is; it was one. The harness takes
  no warm-up seed, so the discarded run sends the trajectories the measured
  run sends, and neither runs the eval.
* A rebench of a point that is measured in one round runs the rounds it ran:
  one round on a server of its own on `--port` for an AgentX or profiled
  point, and on a multi-node host the cluster's restart, its discarded pass
  and its measured pass. The `config.yaml` and `launch_evidence.json` changes
  above apply there too. On a single node where `BENCHMARK_BASE_URL` is
  exported, the rebench sends both benches to that server, as the integrate
  bench does.

### Recommended: drop `apply_only` from `integrate_patch` tasks

`apply_only` made an `integrate_patch` task apply its patches, artifacts and
launch config, skip the bench, and end `applied_no_bench` with the candidate
left in the framework tree, ungraded. No Hyperloom component sets it, and it
is now ignored: a task that still carries it is benched and graded like any
other, and its candidate is kept or reverted on the measurement.

* The integrate status `applied_no_bench` no longer occurs. The FRAMEWORK
  phase's candidate summary no longer counts it as tested.
* The recovery phases `applied` and `applied_with_restored_stash` of a pending
  integration no longer occur (the phase itself has moved out of `state.json`,
  see the change-window entry below). A session that an earlier build stopped
  with an `apply_only` candidate still applied does not resume: it stops with
  `patch_recovery_incomplete`. Finish such a session under the build that
  started it.

### Optional: a stopped `integrate_patch` waits for its runtime install

An enablement round's `integrate_patch` builds the attempt's runtime (a venv,
and a checkout for an editable ref) under
`<session>/enablement/stacks/<framework>/<specialist task>/` before it applies
anything. A task cancelled during that build stopped at once while the install
ran on, and the directory stayed on disk with no record naming it: nothing
removed it, and a retry of the same specialist task built into it.

* The cancellation now takes effect when the install returns (each of its
  commands is bounded at 30 minutes), and the attempt's `venv` and `src` are
  removed then. `provision.log` stays, as after a failed provision.
* A process killed during the install still leaves the directory: no record
  names it at that point.

### Optional: a KEEP commit holds the kept files only and runs no hook

A KEEP in a framework checkout is recorded as a commit: an `integrate_patch`
KEEP, a promoted warm replay's overlays, a kernel rewrite the Controller
validated, and the kept source layers a resume reinstalls. That commit was
`git add` of the kept paths followed by `git commit` under the repository's
and the account's git configuration. It is now built from `HEAD` plus exactly
the kept files and moves `HEAD` only if `HEAD` is still the commit it was
built on.

* Hooks (`pre-commit`, `commit-msg`, `post-commit`, `reference-transaction`),
  commit signing and clean filters no longer run for this commit. A hook that
  refused it used to end the candidate `reverted` with `keep_commit_failed`
  (`reverted_commit_failed` for a Controller rewrite, `promotion_failed` for a
  warm replay, `patch_recovery_incomplete` on resume); the KEEP now stands. A
  file under a clean filter (Git LFS, for example) is committed as it is in
  the tree.
* Content staged for other paths is no longer part of the commit and stays
  staged. An unmerged index elsewhere no longer fails the commit.
* A kept file that a `.gitignore` rule names, and one inside a nested
  repository, stays in the tree uncommitted and the KEEP stands; the log names
  the file. `git add` refused such a file, which ended the candidate
  `keep_commit_failed`.
* A framework tree that lies inside a repository which does not track it (a
  virtual environment under a project checkout), a repository without a
  commit, and a tree whose `.git` file names a directory that is gone get no
  KEEP commit: they are trees without a checkout, where a kept file is durable
  as written. The commit used to be attempted in the enclosing repository. An
  enablement KEEP records such a root with `is_git: false` and no `base_sha`.
* `realized.patch` in a KEEP's source snapshot is rendered the same way on
  every host, whatever `diff.*` settings the account has: `a/` and `b/`
  prefixes, a binary file with its content, a rename as a removal and a
  creation, line endings byte for byte.

### Optional: a stale patch is merged outside the tree, and a refused merge writes nothing

A patch whose context an earlier KEEP moved is merged onto the tree: by
`integrate_patch` in a framework checkout, and by the kernel Controller's
integration in a campaign repository. The merge ran in the tree: `git apply -3`
wrote the files and staged them, conflict markers were rewritten in place, and
a merge that was then refused was undone by unstaging and restoring the files
to `HEAD`. It is now computed on copies. The base of each file is the blob the
patch's `index` line names, the patch is applied to those bases, and the
result is merged with the file as it stands by `git merge-file`; only a merge
that is accepted is written.

* A refused merge leaves the tree and the index exactly as they were. Content
  you staged in the checkout is no longer unstaged by it.
* A merged patch is written to the working tree only. It used to be staged as
  well; the KEEP commit does not need that.
* The strategies (`three_way`, `union_disjoint`, `llm`) and what each accepts
  are unchanged. A patch without `index` lines, or whose blobs the repository
  does not hold, still has no merge.
* `integrate_patch`: an overlapping region ends the merge steps with
  `<file>: N overlapping region(s), no resolver available` (it read
  `<file>: resolver returned nothing`). The steps, in `error` and in
  `patches_merged[].steps`, no longer start with `verbatim apply refused: ...`;
  the strict apply's own error still precedes them.
* Controller integration: the `reason` of a `reverted_apply_conflict` row
  quotes what `git apply` said at every strip level it tried, one `-p<n>:`
  entry each, instead of the `-p1` message alone.
* A merge that drops a line a landed patch added is still refused. A line a
  landed patch added that the file no longer held before the merge is not
  counted against the merge.
* Merge drivers and conflict-marker settings in the repository's
  `.gitattributes` or git configuration do not apply to this merge.

### Optional: the kernel Controller's integration writes and undoes a patch through a change window

The integration of the kernel Controller's published patches wrote each patch
into its repository, validated it, and committed it or took it back with
`git apply -R`, falling back to restoring the tracked files to `HEAD`. It kept
no record while a patch was written and undecided. Each publication now gets a
change window, a directory `runtime/change_windows/<id>/` in the session that
holds `record.json` (phase `open`, `committing`, `accepted` or `restored`),
`ledger.jsonl` and a copy of every file as it was. What each file held and
will hold is recorded there before the first write, and a patch is taken back
by restoring those files. `state.json` is unchanged.

* New status `skipped_already_present` in `integration/results/*.json` and
  `summary.json`: the repository already holds the patch. Nothing is written
  and no E2E round is run; the row counts in `skipped_count`, is not filed
  under `last_action_failures`, and a pass that holds only such rows ends
  `completed`. Such a patch used to be validated, end
  `reverted_commit_failed` with `nothing to commit`, and be reverse-applied
  out of the working tree.
* A patch that is taken back leaves the repository as it was found: files it
  created are removed, and a file something rewrote during the validation is
  restored as well. A row's `reason` no longer ends with
  `(revert: left files the patch created in place: ...)` or
  `(revert failed: ...)`; a file that cannot be restored is named in
  `(undo incomplete: ...)`.
* The KEEP commit and the KEEP's source layer hold every file the patch wrote,
  files it created included. A file git ignores is in the source layer and not
  in the commit.
* `skipped_dirty_worktree` also covers an untracked file at a path the patch
  edits. Its `reason` reads
  `uncommitted work on the files this patch changes: <paths>`.
* A validation the run cancels takes its patch back before the cancellation
  goes on. The patch used to stay in the repository.
* A pass killed while a patch was written and undecided is undone when the
  session resumes: the resume report holds `undid_open_change_window` with the
  window, its owner and the files restored. A window that cannot be undone is
  reported as `change_window_undo_failed` and the resume stops with
  `patch_recovery_incomplete` before anything is measured. Such a patch used
  to stay in the repository, was measured by every later round when the
  repository is the served checkout, and made the next pass answer
  `skipped_dirty_worktree` for its publication.
* While a window is open, `integrate_patch` is refused with
  `integrate_restore_incomplete`, as it is while an earlier integration is
  unrestored, and a specialist's worktree is not refreshed from the tree. A
  window stays open in a running session only when its undo could not finish.

### Recommended: `integrate_patch` applies, keeps and reverts a candidate through a change window

`integrate_patch` stashed a checkout's uncommitted work (`git stash push -u`,
tagged `hyperloom-auto-stash`), applied the candidate with `git apply` in the
tree (GNU `patch` in a tree without git), and reverted it with
`git reset --hard` and `git clean -fd`, then popped the stash. It now writes
through a change window, as the kernel Controller's integration does: the
patch is applied to copies, what every file holds and will hold is recorded
under `runtime/change_windows/<id>/` before the first write, and the only undo
is restoring those files. No stash entry is made and no tree is reset or
cleaned. `git` must be on `PATH` on every host, also for a tree without a
checkout (the patch is computed with `git apply` outside any repository); GNU
`patch` is still used there for a patch that does not apply exactly.

What is measured does not change: the checkout's `HEAD` plus the candidate.

* **A REVERT now removes the files a candidate created that git ignores.**
  `git clean -fd` left them (a built extension, a generated config under an
  ignore rule), and every later round measured them. Check a session that ran
  under an earlier build for such files before comparing its numbers.
* Uncommitted work is set aside as files under the session and given back on
  every exit: after a REVERT, a cancelled round, a refused apply, and a resume
  after a kill, every file, the index and `HEAD` are as you left them. Staged
  content stays staged; an unresolved merge of yours is given back as it was
  (it used to be moved to a `hyperloom-quarantine` stash entry and not
  restored). A symbolic link you changed or added is left in place during the
  measurement.
* After a KEEP the uncommitted work goes back on top of the kept commit. A
  file you and the candidate both changed is merged. It does not merge when
  both changed the same lines, when one of you removed or renamed the file
  the other changed, or when both created it; then
  the result is `failed` with `integrate_restore_incomplete`, the session
  stops with `patch_recovery_incomplete`, `recovery_errors` names the file and
  the copy of yours kept under the window, and `hyperloom optimize --resume`
  takes the KEEP back and returns your file. A failed `git stash pop` left
  such a session unable to resume.
* Files that something other than the candidate creates in the checkout
  during the round (a server run, another tool) are no longer removed by the
  REVERT.
* A framework tree inside a repository that does not track it, a repository
  without a commit, and a tree whose `.git` file names a directory that is
  gone are trees without a checkout: nothing outside the tree is read or
  written, nothing is set aside, and a candidate is taken back file by file.
  The enclosing repository used to be stashed and reset. The source layer of
  a KEEP or of a promoted warm replay on such a tree records an empty
  `base_sha`; it recorded the enclosing repository's `HEAD`.
* A framework root below the top of its checkout now receives the patch. `git
  apply` run there skipped every path outside the directory and reported
  success, so the candidate was benchmarked with nothing written.
* `already_present[].check` is always `git_reverse_apply_check`
  (`patch_reverse_dry_run` is gone), and on a tree without a checkout a patch
  the tree holds at another line offset now counts as present.
* Result classes: `stash_failed` and `artifact_backup_failed` no longer occur.
  An I/O error while a change is recorded or written (a full disk), and git
  not answering, fail the task with that error instead of ending the round
  `apply_failed` and sending the patch back to its author; the tree is
  restored first. In `retry_feedback[]`, `stderr` lists what the tool said at
  each strip level, the hunks GNU `patch` rejected after its message, and the
  `rejected_hunks` key is gone; the patch author's mandate has no separate
  *Rejected hunks* section.
* A KEEP's source layer (`target_files`, the snapshot under
  `optimization_stack/src/`) lists the files the round wrote. A patch the tree
  already held contributes none.
* `state.json`: `pending_integrate.recovery` is `{"window": "<id>"}`; `version`,
  `phase`, `git_head`, `stash_oid`, `tree_instance`, `artifacts_prepared` and
  `root` leave it. The phase is `phase` in the window's `record.json`. A
  sentinel that cannot be saved now ends the task before anything is written
  (the round used to go on without it). A session an earlier build stopped
  with a pending integration does not resume: it stops with
  `patch_recovery_incomplete`. Finish such a session under the build that
  started it.
* Resume report: a kill at any point of an integration is rolled back, also
  one before the uncommitted work was set aside (that sentinel used to stop
  every resume). `rolled_back_pending_integrate` gains `restored` (the files
  written back) and reports `reversed` only when a patch file had to be taken
  out. `tree_replaced` is a list of roots, judged from the candidate's files:
  a root is replaced when none of them holds what the candidate wrote, at
  least one holds something the window never recorded for it (neither your
  file nor `HEAD`'s), and no patch of the candidate reverses there; a tree
  where every such file holds what it held before is not reported, and
  uncommitted work set aside goes back into it. `unrestored_stash_oid` becomes `unrestored_operator_files`
  (`{"window", "files"}`): uncommitted work that was set aside in a replaced
  tree stays under the window's directory. `<git dir>/hyperloom-source-tree-id`
  is no longer written or read, so a candidate file edited by hand after a
  kill makes the tree count as replaced (left as it is, reported) where the
  resume used to stop.
* `runs/integrate_patch/<task>/recovery-*/` (`artifact_backups`,
  `patch_backups`, `backup_ledger.jsonl`) is no longer written. In
  `artifacts_applied[]`, `backup` names the copy under the window, and
  `pre_image_sha256` and `mode` are gone.

### Optional: a warm replay whose required overlay fails no longer stops the session

A PRELUDE warm replay that carries a kernel overlay and a required patch
timeline took the kernel overlay back twice when one of the patches did not
apply: once in the round, once when the replay was settled. The second revert
was reported as a failure, so the session stopped with
`warm_replay_rollback_failed` on trees that were in fact restored. The kernel
overlay is now taken back once, when the replay is settled:

* Such a replay ends `warm_replay_outcome.status = "failed"` with
  `error_class = "required_patch_failed"` and the session goes on from its
  baseline. `warm_replay_rollback_failed` still stops a session whose trees
  did not come back.
* A resume that finds the kernel overlay already taken back (a kill between
  the revert and the save of `state.json`) clears the pending replay and goes
  on; it used to stop with `warm_replay_rollback_failed`.
* The round's result drops `warm_kernel_rolled_back`, and its
  `warm_replay_rollback` is the restore report of the patched trees
  (`ok`, `errors`, `restored`) without the `recipe` and `kernel` members.
* `state.json`: until the replay is settled, `warm_replay_pending` keeps its
  kernel rows (`kernel_apply_results`, `kernel_snapshots`) and the
  `recipe_window` that names the change window the patches were written
  through, already undone. It was emptied at that point.

### Recommended: a warm replay writes, keeps and takes back its recipe patches through a change window

A PRELUDE warm replay applied the recipe's code patches with `git apply` in
the checkout (GNU `patch` in a tree without git), from a snapshot of the
files the patch headers named, kept them with a `git commit` and took a
rejected replay back from the snapshot and a `git reset`. It now writes
through one change window per replay, as `integrate_patch` does: each patch
is applied to copies, what every file holds and will hold is recorded under
`runtime/change_windows/<id>/` before the first write, and the only undo is
restoring those files and moving `HEAD` back from the one commit the
promotion made. `git` must be on `PATH` on every host.

The status of each patch keeps its words (`applied`, `applied_3way`,
`applied_nogit`, `already_present`, `present_in_dirty_worktree`), and a
replay is still measured on the tree as it stands: uncommitted work is not
set aside.

* **A kill while the patches are written is rolled back on every tree.** The
  window is named in `state.json` before the first write. On a tree without a
  checkout the record used to be written after the patches, so a kill in
  between left a pip-installed framework patched and the resume did not
  restore it.
* A recorded root inside a repository that does not track it, in a
  repository without a commit, or below a `.git` file whose target is gone is
  written as a plain tree. The enclosing repository is not read or written;
  it used to be the tree the patch was applied to.
* On a checkout a patch is tried at the strip levels 1, 0, 2 to 8, as on a
  tree without one; it was tried at 1 only. A patch that no longer applies
  as written lands as `applied_3way` only when its base blobs merge without
  a conflict, computed outside the tree: a merge that conflicts writes
  nothing (no conflict markers, no unmerged index entries to clean up).
* The promotion commit holds the files the window recorded: the ones the
  replay wrote and the ones it found already holding a patch
  (`present_in_dirty_worktree`). They were the paths parsed from the patch
  headers.
* A rejected replay is taken back by restoring its files and moving `HEAD`
  back from its own commit with a compare-and-swap; `git reset` is no longer
  run. A `HEAD` that is neither that commit nor the one before it still
  fails the rollback (`warm_replay_rollback_failed`).
* `patches` on a round without `required_patch_timeline` are not applied. No
  phase produces such a task; a hand-built one used to have its patches
  applied for the round and reverted after it.
* New refusal `change_window_failed:<error>` (the window's record could not
  be written; nothing was touched) replaces `snapshot_failed:<error>`. The
  promotion failures `validated_recipe_checkout_invalid:*` and
  `validated_recipe_checkout_manifest_mismatch` no longer occur.
* `state.json`: `warm_replay_pending` gains `recipe_window` and loses
  `recipe_patch_trees`, `recipe_patch_target`, `recipe_patch_pre_sha`,
  `recipe_patch_snapshot_manifest` and `recipe_overlays_committed`. A session
  stopped by an earlier build with a replay pending stops on resume with
  `warm_replay_rollback_failed`: restore its trees by hand, or start a new
  session.
* The round's result drops `warm_patch_trees`, `warm_patch_pre_sha`,
  `warm_patch_target` and `warm_patch_snapshot_manifest`; `warm_patch_result`
  drops `pre_sha`, `target_repo`, `snapshot_manifest` and `trees` and gains
  `window`. Each row of `warm_patch_result.patches` still names its
  `target_repo`. `<run>/warm_patch_snapshot`, `<run>/warm_patch_trees` and
  `<run>/warm_patches/patch_backups` are no longer written; the copies of
  the patches under `<run>/warm_patches/` are.
* The stack entry of an adopted replay snapshots the files the window
  recorded for its one tree, instead of the paths parsed from the patch
  headers.

### Recommended: the round library is `hyperloom.rounds`

The modules that compose one benchmark round, run it, hold or stop its server
and read its run directory were part of the Coordinator's package
(`hyperloom.orchestrator.actions`). They are now a package of their own,
`hyperloom.rounds`, which `hyperloom optimize` and `hyperloom-multibranch`
both drive. No flag, environment variable, artifact, persisted key, result
field or log message changes, and a session an earlier build wrote names no
module path. Two things do:

* **Logger names in the session log.** Both commands print the logger name on
  every log line (`optimizer_runs/*.log`, the multi-branch session log). A
  line a round-library module logs now starts with
  `hyperloom.rounds.<module>` where it started with
  `hyperloom.orchestrator.actions.executors._<module>`; for example
  `hyperloom.orchestrator.actions.executors._grid_runner` is now
  `hyperloom.rounds.grid.grid_runner`. Change a log filter or an alert that
  matches the old names. The message text after the level is unchanged,
  including the `_server_patcher:` prefix of the profiler-patch lines. The
  modules that stay with the Coordinator (`baseline`, `explore`,
  `integrate`, `target_analysis` and the rest of
  `hyperloom.orchestrator.actions.executors`) keep their names.
* **Python import paths.** Code outside this repository that imports one of
  the modules below from its old path fails with `ModuleNotFoundError`; no
  old path resolves. A module file lost its leading underscore, and some are
  grouped in a sub-package:

  | 1.2.0 module under `hyperloom.orchestrator.actions` | Now under `hyperloom.rounds` |
  |---|---|
  | `cancel_channel`, `stop_attribution` | same names |
  | `executors.agentx_point`, `executors.benchmark_config`, `executors.benchmark_result` | same names |
  | `executors._accuracy_gate`, `_aiter_jit`, `_aiter_serving_once`, `_benchmark_interpreter`, `_failed_step`, `_file_lock`, `_git`, `_patch_laying`, `_profile_setup`, `_round_folder`, `_server_patcher`, `_spec_decode_context_copy`, `_spec_decode_pin`, `_subprocess_kill` | same names without the underscore |
  | `executors._gpu_metrics`, `_gpu_pin`, `_gpu_power` | `gpu.gpu_metrics`, `gpu.gpu_pin`, `gpu.gpu_power` |
  | `executors._grid_base`, `_grid_runner` | `grid.grid_base`, `grid.grid_runner` |
  | `executors._server_argv`, `_server_lifecycle` | `serving.server_argv`, `serving.server_lifecycle` |
  | `executors._agentx_checkpoint`, `_agentx_prefix_cache`, `_benchmark_runtime`, `_launch_evidence`, `_workload_envs` | `workload.` and the same names without the underscore |
  | `executors._suite.config`, `executors._suite.rounds` | `suite.config`, `suite.rounds` |

  The failure vocabulary the library names a failed round with moved with
  it: `hyperloom.orchestrator.state.failure_evidence` is now
  `hyperloom.rounds.failure_evidence`, with the same names in it.

  `hyperloom.rounds` itself exports nothing: import a name from the module
  that defines it. The package `hyperloom.orchestrator.actions.executors`
  no longer re-exports the library's names and keeps
  `TargetAnalysisExecutor`, `baseline_executor`, `content_fingerprint`,
  `controls_of`, `explore_executor`, `is_executable`, `normalize_proposal`,
  `report_executor` and `session_breakdown_executor`. The names it exported
  for the library are now imported from:

  | Module under `hyperloom.rounds` | Names |
  |---|---|
  | `failed_step` | `failed_step_error_class` |
  | `grid.grid_base` | `GridVariant`, `VariantResult`, `grid_run_dirs`, `variant_slot` |
  | `grid.grid_runner` | `GridLaunch`, `GridRecipe`, `GridStop`, `run_grid`, `teardown_variant_server` |
  | `patch_laying` | `PatchedServer`, `is_patched_copy` |
  | `profile_setup` | `SGLANG_PATCH_SERVER_FLAG`, `VLLM_PATCH_PROFILER_FIELDS` |
  | `round_folder` | `RoundFolder`, `is_round_folder`, `read_round_launch` |
  | `server_patcher` | `ensure_patched_copy`, `ensure_vllm_patched_for_tracelens`, `is_kernel_shape_tool`, `lay_tracelens_patch` |
  | `serving.server_lifecycle` | `resolve_lifecycle_params` |
  | `spec_decode_context_copy` | `CONTEXT_COPY_REFUSAL`, `context_copy_refusal` |
  | `spec_decode_pin` | `SpeculativeDecodingPinnedError`, `declared_acceptance_reason`, `refuse_unpinned_speculative_change`, `speculative_pin_reason` |
  | `subprocess_kill` | `BOOT_BUDGET_ENV`, `COOPERATIVE_REAP_BUDGET_SEC`, `ORCHESTRATOR_CANCELLED_RETURNCODE`, `RoundWatch`, `SESSION_TIME_EXHAUSTED_RETURNCODE`, `run_with_session_kill` |
  | `suite.config` | `CHECK_SERVER_ENVS`, `fixed_workload` |
  | `suite.rounds` | `SERVER_CPUS_ENV`, `SuiteRoundRefused`, `TOOL_CACHE_ENV`, `external_agentx_config`, `staged_tool_cache` |
  | `workload.agentx_checkpoint` | `AgentxCheckpoint`, `CHECKPOINT_ARTIFACT_NAME` |
  | `workload.agentx_prefix_cache` | `PREFIX_CACHE_OFF_ERROR_CLASS`, `refuse_cacheless_agentx_baseline` |
  | `workload.workload_envs` | `BenchmarkTarget`, `LaunchLayer`, `MaterializeOptions`, `PromptDatasetError`, `default_baseline_config`, `materialize_benchmark_config` |

  Fifteen names other packages import from these modules lost their leading
  underscore: `resolve_probe_python` (`benchmark_interpreter`); `run_git`,
  `run_git_cp` and `git_head_sha` (`git`); `tracelens_patch_enabled`
  (`profile_setup`); `find_server_logs` (`benchmark_result`);
  `resolve_handoff_gpu_ids`, `resolve_handoff_gpu_ids_space`,
  `resolve_handoff_physical_gpus`, `resolve_handoff_tp` and
  `resolve_serving_fidelity` (`gpu.gpu_pin`); `safe` and
  `default_grid_for_framework` (`grid.grid_base`); `build_variant_yaml`
  (`grid.grid_runner`); `SGLANG_PROFILE_CUDA_GRAPH_FLAG`
  (`workload.workload_envs`).

  The multi-node modules (`executors._multi_node_env`,
  `executors.serving._multi_node_server_lifecycle` and the others) did not
  move.

---

## Upgrading from 1.1.x

### Required: launch through `hyperloom <command>`

Every command now runs under one entry point, `hyperloom <command>`, or
`python -m hyperloom <command>` where no console script is installed. Update
launchers, skills and scripts:

| Before | After |
|---|---|
| `python -m hyperloom.inference_optimizer.cli --verbose optimize ...` | `python -m hyperloom optimize --verbose ...` |
| `inference_optimizer optimize ...` | `hyperloom optimize ...` |
| `... recover-session --session-dir S` | `hyperloom recover --session-dir S` |
| `python -m hyperloom.inference_optimizer.setup ...` / `hyperloom --check-only` | `hyperloom setup ...` / `hyperloom setup --check-only` |
| `quantization-agent ...` | `hyperloom quantize ...` |
| `python -m hyperloom.inference_optimizer.multi_node SUB ...` | `hyperloom multi-node SUB ...` |
| `python -m hyperloom.inference_optimizer.tools.dump_session_breakdown` | `hyperloom session breakdown` |
| `python -m hyperloom.inference_optimizer.tools.dump_session_report` | removed; see *Upgrading from 1.2.x* above |
| `python -m hyperloom.inference_optimizer.tools.backfill_langfuse` | `hyperloom session backfill` |
| `.../tools/event_counts.py` | `hyperloom session events` |
| `.../tools/read_optimizer_state.py` | `hyperloom session state` |
| `.../tools/preflight_optimizer.py MODEL_PATH` | `hyperloom check MODEL_PATH` |

`--verbose` now follows the command name. `hyperloom` without a command prints
its usage and exits 2 instead of running setup.

### Required: removed flags

These flags are rejected with `unrecognized arguments`:

* `--kernel-codex`, `--kernel-claude`, `--kernel-prompt` (no-ops since the
  kernel LLM role was retired): drop them.
* `--max-minutes-{prelude,framework,explore,kernel,sweep,close}-pct` and
  `--phase-budget-explore-pct`: use `--phase-budget-<phase>-pct`
  (`--phase-budget-framework-pct` covers what the explore spelling set).
* `recover --backfill-trace`: run `hyperloom session backfill --session-dir S`.
* On the rayjob backend, `--pd-prefill-ep`, `--pd-decode-ep` and
  `--pd-*-extra-args` now fail the server restart instead of being ignored;
  they are supported on infera only.
* `--pr-feed-window-days` and `--local-kb-root` (no reader left): drop them;
  select the knowledge root with `KNOWLEDGE_LOCAL_ROOT`.
* `kernelforge forge-loop --return-after-read-kb`, and the TraceLens kernel tool's
  `--skip-split` / `--source-root` (with `TRACELENS_SOURCE_ROOT`): drop them.
* `hyperloom multi-node kernel-bench` is removed; nothing in the optimizer calls it.
* The TraceLens kernel tool's `--use-llm-orchestrator` / `--no-llm-orchestrator`:
  use `--route {agent,non-llm}`. Its `--num-denoise-steps`, `--model-path` and
  `--precision` fed the removed diffusion latency roofline: drop them.
* `python -m hyperloom.orchestrator.trace_analysis.bypass_trace_analysis` is
  removed and fails with `No module named`; use `tracelens_analysis --route non-llm`.
* `python -m hyperloom.measure.consistency` and
  `python -m hyperloom.measure.consistency_resume`, the local-versus-hosted
  consistency check, are removed and fail with `No module named`; nothing in
  Hyperloom runs them, so drop any script that does.

### Required: the `bypass` trace-analysis route is replaced by `non-llm`

`HYPERLOOM_TRACE_ANALYSIS_ROUTE=bypass`, or `analysis_route: bypass` in a
`trace_analyze` request, now fails the request with `invalid_analysis_route`.
Set `non-llm` instead; it needs a TraceLens checkout and writes `analysis.json`
rather than `analysis.md`.

These are no longer read and are silently ignored, so drop them:

* `HYPERLOOM_BYPASS_STEADY_STATE`, `HYPERLOOM_BYPASS_CORR_WARN_PCT`,
  `HYPERLOOM_BYPASS_OTHERS_WARN_PCT`, `HYPERLOOM_TRACE_SHAPE_MANIFEST` and
  `HYPERLOOM_TRACE_SHAPE_MANIFEST_MAX_CAPTURES` (the bypass route).
* `HYPERLOOM_NUM_DENOISE_STEPS` and the `trace_analyze` keys `num_denoise_steps`,
  `model_path`, `precision` and `analysis_mode`.
* `KERNEL_AGENT_USE_LLM_ORCHESTRATOR`; the agent route always runs unless
  `--route non-llm` is given.

### Required: pass `--workspace-path` to `tracelens_analysis`

`python -m hyperloom.orchestrator.trace_analysis.tracelens_analysis` now
requires `--workspace-path` and exits 2 without it; it no longer falls back to
`$USER_DATA_PATH`, `$WORKSPACE_PATH` or the workspace root. Scripts that run
the tool directly must pass the root its output lands under
(`<workspace_path>/kernel-agent/runs/<session_id>/`); the optimizer's
`trace_analyze` step already passes the session directory.

### Required: sessions created before this release do not resume

Every session's `storage/coordinator.db` now records schema version 8, and
there are no in-place migrations. `optimize --resume-from` on a session whose
database records an older version, which is every session started by 1.1.5 or
earlier, exits 2 at resume admission, before `state.json` or the database is
touched:

```text
ERROR: --resume-from coordinator.db is at schema version 7, older than this build's 8:
sessions created before this release cannot be resumed. Finish the session under the
build that started it, or start a new session.
```

Opening such a database through the coordinator storage raises the same
message without writing to it. The legacy shapes the old migrations handled
(`events.priority`, a `leases` table without `owner_scope`, `state.json`
without `elapsed_charged_sec` or `phase_elapsed_totals`, manifests without
`workflow_contract_version`) are no longer read. Finish in-flight sessions
before upgrading.

### Required: `session_breakdown.json` drops `robustness`

The top-level `robustness` key, `close.robustness` and the
`robustness_escalated` stop reason are gone; they were always empty since the
robustness agent was retired. Consumers that read them should stop.

### Required: `session_breakdown.json` drops the latency roofline and `bypass` keys

The schema stays `v6.1` but drops the keys only the diffusion latency roofline
or the `bypass` route produced; read `ceiling_available` instead of
`close.roofline_progress.ceiling_kind`. Each key and its disposition is under
Versioning in [`session_breakdown.json` integration in Hyperloom](session-breakdown.md).
The trace certificate's `production_*` keys go with them; read `selected_role`.

### Required: the Critic's knowledge-base client is removed

`python -m hyperloom.agents.critic.runtime.cli replay-dead-letter` is removed
and exits 2 as an unknown subcommand; there was never anything to replay.

These are no longer read and are silently ignored, so drop them:

* `CRITIC_KB_CLIENT_MODE` and `KB_BASE_URL`; `optimize` no longer exits 2 on
  an unknown mode, or on `live` without a base URL.
* `KB_READ_ENABLED`, `KB_WRITE_ENABLED`, `KB_TIMEOUT_MS`, `KB_RETRY_MAX`,
  `KB_DEAD_LETTER_DIR` and `KB_SERVICE_TOKEN`.
* `CRITIC_PRIOR_CACHE_TTL_SECONDS`, `CRITIC_KB_PRIOR_LIMIT`,
  `CRITIC_KB_BREAKER_THRESHOLD` and `CRITIC_KB_BREAKER_COOLDOWN_SECONDS`.

`session_breakdown.json` drops `kb_priors` from critic iteration rows and `kb`
from `critic_review` on framework proposals. Consumers that read them should
stop.

### Required: the Critic stops writing unread session memory

`critic-session-memory/<session_id>/decisions.jsonl` and `context.json` are no
longer written. Every verdict is still in `critic-workdir/<NNNNNN>/emit.json`,
which keeps the newest 50 turns, and the applied ones are in the session
breakdown's phase-event `proposal` rows under `critic_review`.
`judge_bundle.json` renames `merged_context` to `context` and drops
`missing_context`; it, `emit.json` and the `reviewed_msg_ids.json` entries
drop the always-null `decision_id`. Consumers that read them should stop.

`python -m hyperloom.agents.critic.runtime.cli` ignores a request's
`proposals`, `options` and `decision_id`, and no longer fills an empty
`context` from the prompt's `Shared session state` section: a request
without `context` now lists `model` and `framework` in `required_context`.
Pass `context` explicitly.

`hyperloom optimize` no longer sets `WORKSPACE_PATH`, which nothing read.

### Required: the multi-branch image check is removed

A multi-branch session no longer checks the rule pack's facts against its
environment before PRELUDE.

`HYPERLOOM_IMAGE_CHECK` is no longer read and is silently ignored, so drop it:
`strict` no longer stops a session before PRELUDE, and a value that is no mode
is no longer refused as a usage error.

`python -m hyperloom.common.outside_facts.image_check` is removed. A session no
longer writes the `image_check` field of `MB-manifest.json` or
`MB-reports/image_check.json`; consumers that read them should stop. A manifest
an earlier session wrote with the field still reads.

A rule pack named by `HYPERLOOM_RULE_PACK` must drop the `image_check` block of
every entry: a pack that keeps one fails every import of
`hyperloom.common.outside_facts` with `RulePackError`. The shipped pack is
version 25 and no longer holds `aiter_merged_view`.

### Required: quantization failure exits 4

A failed `--quantize` prelude now exits 4 instead of 3; exit 3 means only
that another optimizer holds the session lock. Launchers that branch on the
exit code should treat 4 as a non-retryable failure. See also
[operations.md](operations.md) for the full exit-code table.

### Required: stop the local Ray head and end running sessions

A single-node `hyperloom optimize` no longer uses Ray: serving rounds and GPU
specialists run as local subprocesses, and GPU specialists get their GPUs from
the session's GPU pool. The installer no longer installs Ray or starts a Ray
head, and preflight no longer checks Ray. A head that an earlier installer
started keeps running until you stop it, so run this once on each host or
container that ran an earlier version:

```bash
ray stop --force
```

There is no migration for a session in flight: end running `optimize` sessions
before upgrading. These environment variables are no longer read and can be
removed from `.env` and launchers: `INFERENCE_OPTIMIZER_RAY_EXEC`,
`INFERENCE_OPTIMIZER_RAY_GPU_PENDING_LIMIT`,
`INFERENCE_OPTIMIZER_RAY_SERVING_PRIORITY`,
`INFERENCE_OPTIMIZER_RAY_ROUND_WAIT_SEC`, `INFERENCE_OPTIMIZER_RAY_NUM_GPUS`,
`INFERENCE_OPTIMIZER_RAY_SPECIALIST_SCHED_TIMEOUT_SEC`,
`HYPERLOOM_RAY_{CONNECT_PROBE,READY,STATUS,STOP,INIT}_TIMEOUT_SEC`,
`HL_RAY_HEAD_PORT`, `RAY_MIN_NOFILE`, `RAY_VERSION`, `RAY_NUM_GPUS` and
`SKIP_RAY_START`. The failure classes `ray_round_unplaced`,
`ray_cluster_infeasible` and `ray_actor_error` and the return codes -913 and
-916 no longer occur, and `session_breakdown.json` no longer reports the
conc-sweep arm strategy `serving_lease_held` or the `ensure_ray` install step.
Multi-node runs (RayJob through the Ray Dashboard) are unchanged.

### Recommended: commands that stay outside `hyperloom.cli`

`hyperloom <command>` covers setup, check, optimize, recover, quantize,
multi-node, and `session {breakdown,backfill,events,state}`. These
entry points are **intentionally separate** (same as before the unification,
only the optimizer-family commands moved under `hyperloom`):

| Entry | Typical use |
|---|---|
| `kernelforge` / `python -m kernelforge.cli` | KernelForge campaigns (orchestrator dispatches `-m kernelforge.cli`) |
| `hyperloom-kb-serve`, `hyperloom-kb-collect`, `python -m hyperloom_kb` | Experience KB service and collect CLI |
| `hyperloom-kb` / `python -m hyperloom_kb.cli` | Operate an Experience KB service: health, labels, restore, exclusions, list, export |
| `python -m hyperloom.inference_optimizer.experience_kb_service {init-env,ensure,...}` | Per-workspace Experience KB sidecar, with every `hyperloom-kb` command (setup skill, optimizer SKILL) |
| `python -m hyperloom.agents.critic.runtime.cli {prepare-review,commit-review}` | Critic backend subprocess (not operator-facing) |
| Kernel agent tool modules (`tracelens_analysis`, …) | Orchestrator subprocess scripts with their own `__main__` |
| `multi_node/scripts/*.py` on remote pods | Payload scripts SSH'd by `hyperloom multi-node`, not local `-m` entry points |

There is no `hyperloom kb` subcommand in 1.1.x; keep using
`experience_kb_service`, `hyperloom-kb`, or the `hyperloom-kb-*` console scripts above.

---

## Upgrading from 0.5.x → 0.6.0

Apply the following changes in order. Required steps must be completed before running; recommended and optional steps improve behavior or unlock new features.

### Required: rename multi-node image / GPU flags and envs

The `optimize` CLI multi-node image and per-node GPU flags were renamed
and the legacy names are no longer accepted (no alias). Any launcher that
passes the old flags will fail with `unrecognized arguments`. The image
is platform-owned and `--mn-image` is accepted but ignored; the per-node GPU
count is set through `--gpus-per-node`. The previous
`INFERENCE_OPTIMIZER_RAYJOB_IMAGE` env is no longer read.

```diff
# run launchers, k8s ConfigMaps, .env
- --rayjob-image harbor/...
+ --mn-image harbor/...
- --rayjob-gpus-per-node 8
+ --gpus-per-node 8
- INFERENCE_OPTIMIZER_RAYJOB_IMAGE=harbor/...
```

The new flags cover both multi-node backends (`rayjob` head+workers and
`infera` worker/prefill/decode pods), which is why they dropped the
`rayjob`-specific prefix.

### Recommended: review `--model-class` if you relied on live classification

The live `classify` action was removed. Current Coordinator boot still infers
and persists `model_class` from model metadata or model-path family keywords
when possible, but launchers that know the class should pass it explicitly to
avoid a generic fallback:

```diff
python3 -m hyperloom optimize \
    --model /path/to/GLM-5-FP8 \
    --framework sglang \
    --gpu-type mi355x \
+   --model-class moe_mla_nsa \
    --isl 1024 --osl 1024 \
    --max-hours 2.0
```

Recognised `--model-class` values (case-insensitive, with `-`/`+`/space
tolerated; see [Inference Optimizer Skill](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/SKILL.md)):
`dense`, `moe_mla`, `moe_swa`, `moe_mla_nsa`.

If `--model-class` is omitted and inference cannot determine the family, the
Coordinator falls back to a generic dense prior — likely sub-optimal for mixture of experts (MoE) /
multi-head latent attention (MLA) / native sparse attention (NSA) models.

### Required: pass `--compare-against-gpu` to opt into InferenceX reference fetching

The `classify` action used to derive this implicitly. Without
`--compare-against-gpu`, `target_analysis` writes a
`no_target_gpu_configured` marker and the run proceeds without an
external reference (the optimisation still works; you just don't get
the "vs B200" comparison number).

```diff
+ --compare-against-gpu B200
```

### Required: setup is no longer an in-loop action

Earlier launchers might have waited for the Coordinator to emit a
`setup` action. Move all setup work to **before** the
`python -m hyperloom optimize` call:

```diff
# launcher.sh
- python3 -m hyperloom.inference_optimizer.cli optimize ... # expects setup as first action
+ bash "$REPO_ROOT/hyperloom/inference_optimizer/assets/install.sh"
+ kernel_agent_env_file="$(. "$REPO_ROOT/hyperloom/inference_optimizer/assets/runtime_env.sh"; runtime_env_kernel_agent_env_path)" && . "$kernel_agent_env_file"
+ ray stop --force; ulimit -Sn "${RAY_MIN_NOFILE:-65536}" 2>/dev/null || true; ray start --head --num-gpus="$RAY_NUM_GPUS" --include-dashboard=false --resources='{"serving_slot":1}'
+ python3 -m hyperloom optimize ...
```

### Recommended: review the `KERNEL_OPT_BACKEND_ORDER` default

Bare-metal installs now default `KERNEL_OPT_BACKEND_ORDER` to `geak`. If you
had a custom order hard-coded, confirm it is still intentional.

### Recommended: stop expecting `standalone_analysis.md` or `tracelens_report.md`

The kernel-agent no longer aliases the TraceLens v0.3 report. The
canonical analysis path is now surfaced by the `trace_analyze` request
handler as `trace_report_path` and forwarded to the lifecycle as
`analysis_report_path` (pointing at
`$SESSION_DIR/kernel-agent/runs/<session_id>/tracelens/analysis.md`).
The `--compat-report-path` argument was removed.

### Roofline is now on by default (no PMC env toggle)

There is no `HYPERLOOM_ENABLE_PMC_ROOFLINE` environment variable. Roofline
analysis (the composite `profile` + `trace_analyze` + `analysis.md` path) is
controlled by the CLI flag `--enable-roofline`, which defaults **on**. Pass
`--no-enable-roofline` for a profile-only run. See
[Environment variables](environment-variables.md).

### Schema compatibility

`session_breakdown.json` emits `hyperloom.session_breakdown.v6.1`. 6.1 changes
three things inside the 6 major, a declared exception to the major-bump rule: it
renames `throughput_tok_s_per_gpu` in `outcome.baseline`, `outcome.final` and
the `baseline` event's `measurement` to `output_throughput` (the old key is no
longer written), removes keys no producer populated, that only carried a
constant or whose producer was removed, and reports two unmeasured figures as null. Archived 6.0 documents and documents exported by 1.1.x keep
the old key, so readers must accept both keys or migrate.
Re-exporting a 6.0 session directory emits a null
`outcome.baseline.output_throughput` and the `contract_digest` recorded at
session creation, and the default output overwrites the archived
`<session_dir>/session_breakdown.json`. The removed keys (disposition: removed
in 6.1, never populated) are `policy.force_exit_budget_pct`,
`policy.variant_timeout_sec`, `policy.overtime_kill_ratio`,
`trace_validate_ref`, `critic_review.iteration`, `geak.product.cfg_hash`,
`geak.product.final_overlay_digest`, `entry.budget_remaining_sec` and the
roofline rows' `rocprof_roofline`; the roofline rows' `roofline_measured` and the
baseline action's `convergence` (disposition: removed in 6.1, constant) are
removed as well.
`attributed_gain_pct`, `unattributed_gain_pct` and run `empty` are null when
unmeasured or not provided.

V6 was the preceding cutover, for the timeline: each action records its own event as it
runs, so an event's `start_time` is when the work started rather than when its
artefacts were written, and the KERNEL and BASELINE projections are no longer
emitted. Ordering that relied on the old collapsed windows changes as a result.

V5 was the preceding cutover, for optimization results: adopted optimizations
are reported only through `optimizations`, and the `optimization_stack`,
`attribution`, GEAK invocation, Forge invocation, and GEMM-tuning projections
are no longer emitted. Consumers reading archived v2 / v3 / v4 / v5 documents
need a downstream migration, as described in
[`session_breakdown.json` integration in Hyperloom](session-breakdown.md).

---

## Upgrading from pre-0.5 (training and MLPerf-training)

Hyperloom is **inference-only** since v0.4. If you are still on a
training-mode build:

* The training-mode TraceLens CLI
  (`TraceLens_generate_perf_report_pytorch_training`) is no longer
  accepted by `install.sh`. Use the `_inference` variant.
* Training and MLPerf-training skills have been removed from this
  repo. There is no in-place migration; switch to the inference flow
  documented in the [setup and examples guide](../../examples/README.md).

---

## Required: migrate to exclusive KnowledgePlane modes

KnowledgePlane now selects exactly one Recipe backend. This is a breaking
change for deployments that previously got remote-first reads merely by
exporting GBrain credentials:

```diff
  GBRAIN_BASE_URL=https://gbrain.example
  GBRAIN_TOKEN=...
+ KNOWLEDGE_STORE_MODE=remote
```

Without the explicit mode, local/default ignores both credentials. Set
`KNOWLEDGE_STORE_MODE=local` (or leave it unset) for local-only operation.

The implicit local root changed from `$USER_DATA_PATH/kb` (or
`/workspace/hyperloom/kb`) to `$USER_DATA_PATH/knowledge` (or
`~/.cache/hyperloom/knowledge`). Data under the old root is neither read nor
migrated; `--local-kb-root` and `HYPERLOOM_LOCAL_KB_ROOT` are removed, so use
`KNOWLEDGE_LOCAL_ROOT` to select a root.

---

## Generic upgrade procedure

For any minor or patch upgrade:

1. Pull the new Hyperloom revision into `$REPO_ROOT`.
2. Re-run `bash "$REPO_ROOT/hyperloom/inference_optimizer/assets/install.sh"`. The
   installer is idempotent: it picks up new GEAK / TraceLens versions,
   refreshes generated LLM gateway aliases, and regenerates `kernel-agent.env.sh`.
3. Re-source the env file. `runtime_env.sh` prints it only when `install.sh` wrote it in this
   container and no other account could have changed it; otherwise it says why and nothing is sourced:
   ```bash
   kernel_agent_env_file="$(. "$REPO_ROOT/hyperloom/inference_optimizer/assets/runtime_env.sh"; runtime_env_kernel_agent_env_path)" && . "$kernel_agent_env_file"
   ```
4. To resume an ongoing session across the upgrade, first check the target
   release's upgrade section: a release that raises the `coordinator.db`
   schema version (1.1.x → this release does) refuses sessions started before
   it, so finish those under the build that started them. Otherwise verify
   `manifest.json`, `state.json` and `storage/coordinator.db` are intact, then run
   `python -m hyperloom optimize --resume-from "$SESSION_DIR"`.

Upgrades do not move storage or rewrite historical sessions.

---

## Related guides

Use these resources for related reference information:

* [Releases](https://github.com/AMD-AGI/Hyperloom/releases): Full per-release notes.
* [Hyperloom authentication and credentials](authentication.md): Credential and path env reference.
* [Environment variables](environment-variables.md): Every
  environment variable read by the runtime.
* [Hyperloom self-hosting and operations guide](operations.md): Self-host runbook.
