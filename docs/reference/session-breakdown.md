---
myst:
    html_meta:
        "description": "Reference for the session_breakdown.json contract in Hyperloom. Covers schema versioning, top-level shape, all sections, a worked example, and stability guarantees."
        "keywords": "Hyperloom, session_breakdown.json, schema, API contract, LLM inference, AMD GPU, ROCm, session data, downstream integration, versioning, telemetry, observability"
---
# `session_breakdown.json` integration in Hyperloom

```{note}
This page is for integrators and downstream consumers — teams building
dashboards, reporting pipelines, or services
that read Hyperloom session output programmatically. If you just ran an
optimization and want to check your results, read the three headline fields
described in [Run a Hyperloom optimization](../how-to/optimize.md#output-and-artifacts)
first.
```

`session_breakdown.json` is the single external contract between
the `inference_optimizer` runtime (producer) and any downstream
consumer (results service, notebooks, custom
dashboards). One file per session, written to
`$SESSION_DIR/session_breakdown.json` at session end (and on
operator demand using [`dump_session_breakdown.py`](operator-scripts.md)).

The authoritative source of truth for the wire shape is
[`src/hyperloom/inference_optimizer/breakdown/schema.py`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/breakdown/schema.py),
with the FRAMEWORK_AGENT and KERNEL timeline events in
[`schema_framework.py`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/breakdown/schema_framework.py) and
[`schema_kernel.py`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/breakdown/schema_kernel.py), and the enablement, phase and stack sections in
[`schema_phase.py`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/breakdown/schema_phase.py) beside it.
This page describes the contract from a consumer's perspective.

---

## Versioning

The top-level `schema_version` field is a stable string. New exports use the
recorded-timeline wire shape:

```json
"schema_version": "hyperloom.session_breakdown.v6.1"
```

6.1 changes three things inside the 6 major, an exception to the compatibility
rules below: it renames one key, removes keys no producer populated, that
only carried a constant or whose producer was removed, and reports two unmeasured figures as null. `throughput_tok_s_per_gpu` in
`outcome.baseline`, `outcome.final` and the `baseline` event's `measurement` is
now `output_throughput`, and the old key is no longer written. The value is
unchanged: the whole-server output throughput, not a per-GPU figure. Archived
6.0 documents and documents exported by 1.1.x carry the old key, so readers must
accept both keys or migrate. Within 6.1, `perf.output_tput_per_gpu` also carries
its value on the `baseline` event and on stack validation rows.

6.1 also removes keys that no producer ever populated. Each carries the
disposition `removed in 6.1, never populated`:

- `framework_agent` `policy.force_exit_budget_pct`, `policy.variant_timeout_sec`
  and `policy.overtime_kill_ratio`
- `kernel_agent` `trace_analyze_runs[].trace_validate_ref`
- `kernel_agent` `geak.product.cfg_hash` and `geak.product.final_overlay_digest`
- `kernel_agent` `entry.budget_remaining_sec`
- `roofline` event `ext.actions[].kernel_roofline.kernels[].rocprof_roofline`
- `framework_agent` `policy.source.authoring_enabled`
- `kernel_agent` `geak.rebench.max_attempts`
- `kernel_agent` `rebench[].source_ref`, `rebench[].dispatched_at` and
  `rebench[].settled_at`
- `conc_sweep` `budget.session_soft_deadline_sec`

The `event_id` and `ordinal` row-scope declarations are removed from the schema
types: they were already stripped before export and never appeared on the wire.
`conc_sweep` `points[].budget_remaining_sec` is unchanged.

Four keys that only ever carried a constant are removed with the disposition
`removed in 6.1, constant`: `roofline` event
`ext.actions[].kernel_roofline.kernels[].roofline_measured` (always `false`;
every row of the table carries a computed bound),
`baseline` event `ext.actions[].convergence` (always `insufficient_rounds`), and
`conc_sweep` `budget.raised` (always `false`) and `budget.granted_total_sec`
(always equal to `budget.declared_total_sec`).

Keys that existed only for the diffusion latency roofline, the `bypass`
analysis route or the trace certificate's step annotations, all removed in this
release, are removed with the disposition `removed in 6.1, producer removed`:

- `close.roofline_progress.ceiling_kind`: read `ceiling_available`. `true` was
  `"throughput"` and `false` was `"none"`; `"latency"` came only from the
  diffusion latency roofline.
- `close.roofline_progress.latency_ceiling_ms`, `achieved_latency_ms`,
  `latency_ceiling_available` and `current_best_pct_of_latency_ceiling`, and
  `roofline` event `ext.actions[].outcome.snapshot.e2e_mean_ms` and
  `roofline_ideal_ms`: only the diffusion latency roofline set them; they were
  null or `false` on every other session.
- `roofline` event
  `ext.actions[].kernel_roofline.kernels[].roofline_attainment_pct`: only
  `bypass` rows carried it.
- `roofline` event
  `ext.actions[].profile.runs[].validate.trace_quality.aggregation_scope`: the
  trace certificate no longer selects a steady window, so its counts cover the
  whole parsed trace; `truncated` and `truncation_reason` say when they do not.
- `roofline` event
  `ext.actions[].profile.runs[].validate.trace_quality.production_selected_role`
  and `production_would_analyze_split_chunk`: they compared the certified file
  with the `bypass` route's resolver. The certificate now reads the file the
  analysis reads, so `selected_role` answers both.
- `roofline` event
  `ext.actions[].profile.runs[].validate.thresholds_effective.min_repeats`: the
  trace certificate no longer finds iteration roots, and their count was the
  only thing compared with it.
- `steady_state.source` and `steady_state.aggregation_scope` in
  `roofline` event `ext.actions[].analysis.effective_run` and `kernel_agent`
  `trace_analyze_runs[]`: only the `bypass` route varied them.

The value `bypass` is no longer written either, and the warning code
`bypass_graph_under_recorded` is now `graph_under_recorded`.

Hyperloom's own trace digest replaces the TraceLens analysis. In the
`roofline` event's `ext.actions[].analysis` blocks, `tool` is `trace_digest`
and `duration_sec` is new; `route`, `tool_run_id`, `steady_state`,
`preflight`, `split`, `selection`, `steps` and `route_ext`, and the artifact
keys `analysis_report_path`, `tracelens_summary_path` and `cli_log_path`, are
removed with the disposition `removed in 6.1, producer removed`. `artifacts`
gains `ops_csv_path` and `trace_digest_path`, and `trace_report_path` names
the digest's `digest.md`. `metadata.versions.tools` has no `tracelens` entry. A
trace certificate's `usable_by` names `trace_digest`, its
`file_count_by_role` has no `split_chunk`, and it writes no
`split_chunk_annotations`, `steady_state_split_naming`, `sglang_shape_profiler`
or `instrumentation_preflight` check. In `ext.actions[].kernel_roofline`,
`schema_version` and `trace_input_type`, and on its `kernels[]` rows
`bottleneck`, `compute_utilization_pct`, `bandwidth_utilization_pct`,
`roofline_name`, `roofline_source`, `suggestion` and `recommended_actions`, are
removed with the same disposition. Sessions recorded before keep the old
values.
On `kernel_agent` `ext.forge.discovered_kernels[]` rows the keys stay, but
the digest's rows carry no bottleneck, utilization, suggestion or
recommendation: `bottleneck` and `optimization_notes` are empty,
`bandwidth_util_pct` and `compute_util_pct` are null,
`recommended_backends` and `recommended_actions` are empty lists, and
`selected` now means `reusable_native_kernel`.

The PerfModel now rests on the card's vendor peak rather than TraceLens'
measured achievable peak, so its key is renamed. Disposition: `roofline` event
`ext.actions[].outcome.snapshot.perfmodel_breakdown.peak_achievable_tflops` →
`perfmodel_breakdown.peak_tflops`. Snapshots recorded before keep the old key,
so readers must accept both.

Orchestration can no longer request a trace analysis of the kernel agent, so
`kernel_agent` `ext.forge.trace_analyze_runs` is removed with the disposition
`removed in 6.1, producer removed`, and no `ext.forge.discovered_kernels[]` row
carries the provenance `trace_analyze_run`. An analysis is recorded by the
roofline action that ran it: on a `roofline` event, or under
`ext.forge.reprofile.run` when the KERNEL entry re-profile ran it.

A proposal is queued as a task without a review step, so the keys that recorded
one are removed with the disposition `removed in 6.1, producer removed`:

- the top-level `critic` section, with `critic.iterations[]` and every key
  under it. Nothing replaces it.
- `timeline[type=phase].ext.proposals`, with its `count`, `reviewed` and
  `materialized` counters and its `rows[]`, including each row's
  `critic_review` and `outcome`. The task a proposal became is the dispatch
  row in `ext.actions.rows[]` of the same phase event; a refused intent is a
  row in `ext.denials.rows[]`.
- `critic_review` on the `proposals[]` rows of a `framework_agent` event, with
  every key under it, and the `reviewed` step of those rows' `lifecycle`.

`timeline[type=phase].ext.denials.rows[].proposal_msg_id` is still written,
because the packaged schema requires it; no intent type names a proposal any
more, so it is `null`.

The enablement lane no longer derives a replay recipe or writes replay scripts
when it closes, so the keys that recorded them are removed from the
`timeline[type=enablement]` event with the disposition
`removed in 6.1, producer removed`:

- `ext.recipe`, with every key under it: `recipe_steps`, `replay_sufficiency`,
  `dependency_closure_status`, `setup_script`, `accepted_config_source`,
  `launch_evidence`, `roots`, `source_snapshots`, `accepted_stack_targets`,
  `base_sha`, `runtime_provenance`, `environment_closure`,
  `installed_versions_at_keep`, `build_extensions_not_carried`,
  `levers_without_readers` and `kept_rounds`. Read the accepted stack from
  `enablement` in `state.json`.
- `ext.result.setting_script`. Nothing replaces it.
- `ext.human_review`, with its `count` and `rows[]`. Nothing replaces it.

The same event no longer repeats what `state.json` and its own rows already
hold. These keys are removed with the same disposition:

- `ext.result.kept_patches`, `kept_artifacts`, `setup_commands`,
  `accepted_config`, `accepted_config_path`, `framework_root`,
  `active_runtime` and `attempt_runtimes`: read the fields of the same names
  under `enablement` in `state.json`. `ext.result` keeps `outcome`, `reason`
  and `stall_streak`.
- `ext.engaged`: the event exists only for a lane that was engaged.
- `ext.attempts.count`, `settled`, `landed`, `validation_pending` and
  `advanced`, and `ext.revalidations.count` and `promoted`: count
  `ext.attempts.rows[]` by `status` and `advanced`, and
  `ext.revalidations.rows[]` by `verdict`.
- `landed` and `validation_pending` on each `ext.attempts.rows[]` row, and
  `keep_ref` on each `ext.revalidations.rows[]` row: a kept round landed when
  a later window's `verdict` is `promoted`.
- `files` on each `ext.attempts.rows[]` row: list
  `reports/enablement/<task_id>/`.
- `ext.builds`, with its `count`, `failed` and `rows[]`: read
  `enablement.build_manifest` in `state.json`.

Two figures are null instead of a fabricated default when they were not
measured or not provided. `outcome.validation.attributed_gain_pct` and
`unattributed_gain_pct` are null when no adoption could be measured, rather than
`0.0`, and `empty` on `framework_agent` runs is null when the producer did not
report it, rather than `false`. `kernel_agent` `entry.snapshot_staleness` is the
string `"absent"` or `"fresh"`.

Re-exporting a 6.0 session directory reads its old `baseline`
event, so `outcome.baseline.output_throughput` is null while `outcome.final` and
the gain keep their values, and `metadata.workflow.contract_digest` keeps the
digest recorded at session creation rather than the one pinned by the packaged
workflow-evaluation schema. The default output path overwrites the archived
`<session_dir>/session_breakdown.json`; pass `--output` to keep it.

Within 6.1 the `conc_sweep` timeline event is no longer written: the session
runs no concurrency sweep. The phase that closes each macro-cycle is
`CYCLE_END` rather than `SWEEP` in every `phase` value, and its predicate
inputs are `cycle_end_result` (`settled`, `reloop`) rather than
`sweep_result`. The SWEEP stop reasons are replaced by `cycle_end_done`, so
`metadata.workflow.workflow_contract_version` moves to
`hyperloom.workflow_evaluation.v4` and the contract digest changes with it. A
session that reached the phase reports `outcome.stage_reached` `cycle_end`
where it reported `conc_sweep`.

The concurrency sweep that runs after CLOSE (`--enable-conc-sweep` or
`hyperloom conc-sweep`) adds its report to the breakdown as the top-level
`conc_sweep_summary`: the `reports/conc_sweep_summary.json` it writes,
verbatim, rewritten after every point. A breakdown of a session that ran no
sweep has no such key. The copy is best effort: a breakdown the sweep cannot
read or replace keeps its earlier content, and the report stays in `reports/`.
Because the sweep runs after CLOSE, the breakdown CLOSE sends to Langfuse never
carries it, and a consumer that read the breakdown at CLOSE has to read it again
for the sweep.

The section is the schema `2.1` report, under the key breakdowns carried the
sweep under before #1455. Its point rows, `comparison` and `summary` keep the
fields of that earlier block; its header does not: `concs` and `concs_source`
replace `concs_requested`, the budget keys, `was_skipped` and the report paths
are gone, `estimated_sec` and `cancel_reason` are new, and `status` is one of
`in_progress`, `succeeded`, `partial`, `failed`, `skipped` or `cancelled`.

A multi-branch breakdown carries it the same way, from
`MB-reports/conc_sweep_summary.json`, and its arms differ in shape: a
single-lineage arm holds the launch settings it ran (`extra_server_args`,
`extra_envs`, `overlay`) and fixed point fields, a multi-branch arm holds the
`commit` it measured and points that name the test they came from in
`request_id`: an AgentX arm runs one test per point, an InferenceX arm one test
over all its points, which then share one `request_id`. The breakdown's own
`schema_version` (`hyperloom.session_breakdown.v6.1` or `multibranch-2`) tells
them apart. A later multi-branch CLOSE (a resume, a `final-only`) rebuilds the
breakdown without the section; the sweep that runs after that CLOSE writes it
again.

V6 was the preceding cutover, for the timeline: each action records its own event
while it runs, so an event's `start_time` is when the work began rather than
when its artefacts were written, and the KERNEL and BASELINE projections are no
longer emitted. Consumers that ordered events around the old collapsed windows
see a different ordering.

The round ledger arrives inside v6, as an added section of `enablement` rather
than a new version: the round lifecycle is read from the durable round ledger
in `storage/coordinator.db` — the only record that outlives the process that
took a round — and is reported through `rounds[]` and its counters. The three
state-sourced fields that ledger replaces are no longer emitted; each one's
disposition is under
[`enablement`](#enablement--admission-round-lifecycle-builds--attempt-runtimes).
That block reports on the runtime a session built rather than on its results,
and is emitted as `{}` on every session that ran no enablement, so it has never
carried a field a consumer could gate on.

V5 was the preceding cutover, for optimization results: consumers read only
`optimizations`; the old `optimization_stack`, attribution, GEAK invocation,
Forge invocation, and GEMM-tuning result projections are no longer emitted.
Archived V2/V3/V4/V5 documents require a downstream migration before V6 readers
consume them.

Compatibility rules:

* **Parse the version, do not gate on string equality**. Read the
  `vN[.M]` prefix and compare the major component so a future minor
  revision of V6 is still accepted.
* **New optional fields** might appear at any time without bumping
  the major version. Consumers must tolerate unknown keys.
* **Renamed, removed, or semantically changed** fields of a result section
  require a major bump; `enablement` is outside that rule, as the stability
  guarantee below records, and so are the 6.1 changes declared above. Only one
  version is written per session; there is no parallel write of the previous
  version's file.
* **Missing data** is always represented as `null`, `[]`, or `{}` —
  never as a default / fabricated value. Consumers MUST treat
  missing data as "not available". The one exception is the optional
  top-level `conc_sweep_summary`, which is absent until a concurrency sweep
  has run.
* All values are JSON-serializable (no dataclasses, enums, or
  Python-specific types in the wire shape).

The `exporter_version` field carries the exporter implementation version
(currently `"session-breakdown-1.0.0"`), independent of the Hyperloom package
version, for incident triage and per-version filtering.

---

## Top-level shape

The following JSON structure shows all top-level fields in `session_breakdown.json`.

```text
{
  "schema_version": "hyperloom.session_breakdown.v6.1",
  "exported_at_utc": "2026-05-17T12:34:56.789Z",
  "exporter_version": "session-breakdown-1.0.0",

  "metadata":           { /* §3  Session identity, launch config, versions, Langfuse, warnings */ },
  "outcome":            { /* terminal result — SaFE contract core */ },
  "timeline":           [ /* the run itself: one event per stage, in order */ ],
  "close":              { /* what the session settled at close */ },

  "conc_sweep_summary": { /* optional: the concurrency sweep run after CLOSE */ }
}
```

The first seven keys are always present; a section the run produced nothing for
is `{}` or `[]` rather than absent. `conc_sweep_summary` is the exception: it
is absent until a concurrency sweep has run after CLOSE, and then holds that
sweep's report.

A reader of an older export will look for the flat per-topic sections
(`baseline`, `final`, `phase_timeline`, `capability_summary`,
`kernel_lifecycle`, `param_search`, `geak`, `telemetry`, `optimizations`,
`source_files` and the optional tail) and not find them:
each was a projection of the run rather than a fact of it, and they now come
out of `timeline`, whose events carry the same facts attached to the stage
that produced them.

How the export itself went is reported once, on `metadata.warnings`. An
earlier shape also carried a top-level `warnings`, taken partway through the
export; it was a strict subset and so disagreed with `metadata.warnings`
about the same export.

The V6 surface is identified by
`metadata.versions.schema_version = "hyperloom.session_breakdown.v6.1"`. Startup
source events are stored in execution order under `reports/sbd_v6/timeline/`;
writer failures are reported through `metadata.warnings` rather than being
indistinguishable from a stage that never ran.

All sections use the `total=False` TypedDict convention — every field
is optional. Consumers should expect partial documents when a session
ended early (`baseline_failed`, `time_exhausted` before kernel-opt
started, …).

---

## `metadata` — `V6Metadata`

Task identity, recorded as each fact is decided rather than re-derived at
export. Five blocks: `session`, `task_config`, `grading`, `versions` and
`langfuse`, plus the export's own `exported_at_utc` and `warnings`, and
`base_launch` when the session froze a base.

`metadata.session` — identity and lifecycle:

| Field              | Type    | Description                                                                                  |
|--------------------|---------|----------------------------------------------------------------------------------------------|
| `session_id`       | string  | Hyperloom-internal session id (from `manifest.session_id`).                                  |
| `claw_session_id`  | string \| null | Hosted SaFE / Claw id; populated from env `CLAW_SESSION_ID`.                          |
| `sandbox_user_id`  | string \| null | Hosted SaFE user id; populated from env `SANDBOX_USER_ID`.                            |
| `created_at_utc`   | string  | ISO-8601 UTC.                                                                                |
| `start_ts`         | string  | The anchor `--max-hours` is counted from; a resume may re-anchor it.                         |
| `ended_at_utc`     | string  | ISO-8601 UTC; empty while the session is still running.                                      |
| `max_minutes`      | int     | Configured time budget.                                                                       |
| `elapsed_minutes`  | float   | Actual wall-clock, measured from `start_ts` to the recorded end (or to now).                 |
| `host`             | string  | Hostname of the Coordinator pod.                                                              |
| `code_revision`    | string  | Hyperloom git SHA.                                                                            |
| `pid`              | int     | Coordinator PID.                                                                              |
| `session_dir`      | string  | Concrete session directory, typically `$USER_DATA_PATH/<model_basename>/<timestamp>/`.       |
| `user_data_path`   | string  | The operator-chosen workspace base.                                                           |
| `tick_count`       | int     | Number of Coordinator ticks.                                                                  |
| `image`            | string \| null | Container image fully-qualified, if configured.                                       |
| `image_id`         | string \| null | The image reference without its registry path.                                        |
| `recovery`         | object  | Crash / interruption / resume history: `recovered`, `crash_count`, `crash_timestamps`, `degraded_mode`, `resume_pending_revalidation` (true while the optimization stack holds entries no validation has covered yet), `last_tick_exception`. |

Why the run ended is an outcome rather than an identity, and lives on
`outcome.stop_reason`.

`metadata.task_config` — the workload the session optimised: model, framework,
GPU type, shape, precision, launch overrides, and the optimization objective
(gain %, target throughput, baseline-relative, or time-only). Consumers should
treat the `objective.kind` enum as the canonical optimisation goal. Its
`architecture` sub-object is the structural model summary parsed from the
model's own `config.json`, and is empty on non-transformers models. Its
`launch_env` keeps every operator-supplied variable name, but a credential's
value (an API key, secret, password, passphrase, private or access key, auth,
signature or header variable, or a name with a `TOKEN` segment) is written as
`[REDACTED]`. Tuning knobs such as `MAX_NUM_BATCHED_TOKENS` or `*_PER_TOKEN`
keep their values, with any recognizable credential inside a value masked.
Replaying a session takes credentials from its own environment, never from the
breakdown.

`metadata.grading` — the grading mode this session was started in:
`benchmark_mode` (`agentx` or `synthetic`), `objective`, and the `tput_guard`
that rides along with the interactivity objective (`enabled`, `noise_pct`).
`prompt_dataset: true` is present on a session whose fixed rounds sent a
`DATASET_PATH` file: `task_config.isl` and `osl` do not describe its requests, so
it publishes no Experience and reads none, and the Recipe KB neither warm-starts
it nor takes its recipe.

An AgentX replay is ranked on the median interactivity percentile
(`e2e_norm_intvty_p50`) with the slow tail (`e2e_norm_intvty_p90`) and total
token throughput each held as a guard; a synthetic run
is ranked on output throughput alone. Every throughput field elsewhere in this
document is the output axis by construction, so without this block a consumer
cannot tell the two kinds of session apart — and on the canonical corpus the
two axes differ by roughly two orders of magnitude.

`grading.objective` is a mode marker written when the session starts: an
interactivity session always carries `e2e_norm_intvty_p90`, which is not the
axis promotions are decided on. The deciding axis is
`outcome.validation.graded_on` (and `outcome.final.graded_on`), read off the
promotion itself (`e2e_norm_intvty_p50` on an AgentX replay). A session that
adopted nothing has no `graded_on`; one that adopted but never validated
reports the adoption axis.

`tput_guard.noise_pct` is null on a session that predates the band being
recorded.

`metadata.versions` — the schema version, the Hyperloom revision, the framework
and its version, and a `tools` map carrying `{tool, root_dir, commit, version}`
per external tool.

`metadata.langfuse` — the live-Langfuse entrypoint: `enabled`,
`disabled_reason`, `trace_id`, `session_id`, `trace_url` and push `counts`. The
local trace jsonl is always written regardless.

`metadata.base_launch` — the `source`, `image` and `topology` of the session's
frozen `base_launch.json`; the base's args and env stay in the file. `source`
says where the base was resolved from, by `kind`: for an InferenceX recipe,
`inferencex`, the `repo` and `commit` it was read at, the recipe `path`, the
`locator` of the variant it bound (`<recipe>:override_tp4_c32`) and the sha256 of
every file read (`files`); a cookbook, a recipe API, the default table, a shipped
script or an operator's `--reference-script` fills the fields it has and leaves
the rest null. Every location in `source` (`repo`, `path`, `entry`, `locator` and
the keys of `files`) is reported without a URL's userinfo or a recognizable
credential value, and an operator's file (`kind` `user_file`) without a URL's
query and fragment too, since it is recorded as given and may be a signed URL;
a recipe source keeps its query, which names the point it read. `image.recipe`
is the image reference the base named, with its digest, and `topology` the TP
and EP every round runs at. A consumer can match the session against
InferenceX's own runs of the same recipe on these. A multi-branch breakdown
carries the same block, from `MB-toolbox/base_launch.json`. The key is absent
for a session that froze no base, and for one whose file cannot be read, is no
base launch or fails its digest check (single-lineage: named on
`metadata.warnings`). That check covers what the base launches (framework,
entrypoint, model, topology, args, env, golden acceptance and client), not
`source` or `image`.

---

## `outcome.baseline` — `Baseline`

The starting point Hyperloom measured before any modifications.
Includes throughput, accuracy, optional time to first token (TTFT) and end-to-end latency (E2EL), the materialised
benchmark config path, attempt history (in case the baseline required
retries), and the `BenchmarkInvocation` record needed to replay
the exact baseline benchmark.

Disposition: `baseline.throughput_tok_s_per_gpu` (6.0) → `baseline.output_throughput` (6.1).

`baseline.invocation.framework_args_source` is one of:

* `log_non_default_args`: Most authoritative (parsed from the
  vllm/sglang server's own arg echo).
* `log_args_line`: `Args: Namespace(...)` header.
* `log_python_cmd`: Literal `python …` launch line scraped from logs.
* `yaml_cmd`: `cmd:` / `command:` / `launch:` field in the
  materialised config YAML.
* `yaml_benchmark`: Synthesised from the materialised config's
  `benchmark.*` YAML fields.
* `unknown`: None of the above; a warning is appended to
  `metadata.warnings`.

`extra_envs` is allowlist-filtered to keep secrets out of the
breakdown. Do not assume it contains every env var the session ran with.

`baseline.perf` and `final.perf` carry the AgentX axes the measurement
reported, each an explicit `null` where nothing measured it. Absent would
be indistinguishable from an axis the framework failed to report, and zero
reads as "measured, and it was zero", so the AgentX-only axes stay `null`
in a synthetic run, while `output_tput_per_gpu` carries a value whenever the
tensor-parallel degree is known. The set is
`common/perf_metric.py:GRADED_AXIS_KEYS`, which both publishing projections
read, and it is grouped as:

* the objective and its guards — `e2e_norm_intvty_p50`,
  `e2e_norm_intvty_p90`, `output_tput_per_gpu`; the decode-speed guard,
  `1000 / tpot_p50_ms`, is published as the `tpot_p50_ms` below;
* the comparability inputs a candidate/anchor pair is refused on —
  `duration_seconds`, `request_error_rate`. A pair is graded only when both
  replayed a window of the same length and the candidate's error rate exceeds
  its anchor's by no more than `ERROR_RATE_SLACK_PCT` percentage points, so a
  verdict published without them could not be re-derived from the record;
* the latency detail — `ttft_p50_ms`, `ttft_p90_ms`, `tpot_p50_ms`,
  `tpot_p90_ms`;
* reported for continuity and part of no verdict — `total_throughput`,
  `input_throughput`.

`baseline.submission_valid` is upstream's own verdict on whether the round was
a submittable measurement at all. Tri-state: `null` means the framework never
answered, which is not the same fact as it answering no, and a reader weighing
any axis above needs to know the round it came from was admissible. The reasons
behind a `false` travel with it as `baseline.submission_invalid_reasons`, and
on the timeline as `submission_invalid_reasons` on the baseline round's
`measurement`.

`final.graded_on` names the axis `final.gain_pct` is on, and always agrees with
`outcome.validation.graded_on`: they are the same figure read twice.

---

## `outcome.final` — `Final` (SaFE contract core)

The end-state Hyperloom validated against the SaFE (Safe and Fast Execution) contract. The two most important fields for
downstream consumers:

| Field                              | Meaning                                                                                   |
|------------------------------------|-------------------------------------------------------------------------------------------|
| `output_throughput`                | Validated end-of-session output throughput. The headline number. See the scope note below. |
| `cumulative_gain_pct_validated`    | Validated cumulative gain vs `baseline.output_throughput`. The headline %.                   |
| `action_path`                      | Ordered list of `action:variant` labels that made the final stack — the recipe.            |
| `extra_server_args`                | The exact extra args needed to reproduce the final config.                                 |
| `extra_envs`                       | The exact env overrides needed to reproduce the final config (allowlisted, no secrets).    |
| `invocation`                       | Same shape as `baseline.invocation`; lets a consumer replay the final benchmark.          |
| `closing_phase_entered`            | True iff Coordinator entered the closing phase cleanly (vs SIGTERM exit).                  |

> Scope of `output_throughput`: whole-server total in `throughput_unit`, not per-GPU.
> Do not divide it by a GPU count.
> `cumulative_gain_pct_validated` is a ratio of two such numbers and is unaffected.
> Disposition: `throughput_tok_s_per_gpu` (6.0) → `output_throughput` (6.1).

> Consumer best practice: index on
> `(session.session_id, final.output_throughput,
> final.cumulative_gain_pct_validated, workload.model_name,
> workload.gpu_type)`. Everything else is detail.

---

## `outcome`, `timeline` and `close`

`outcome` is the terminal result: `status`, `stop_reason`, `stage_reached`,
the `baseline` and `final` blocks documented above, and the `validation`
block that reconciles the optimization stack's parts against its total. That
reconciliation is single-axis and `validation.graded_on` names the axis: an
attributed figure on one axis against an unattributed figure on another makes
the gap meaningless. Every adoption in that sum is on the named axis by
construction — a comparison that could not supply the configured axis pair
failed instead of being graded on another one.

`outcome.variants` counts what the framework phase benched: `bench_runs`
configuration variants and source patches, of which `kept` were adopted into
the stack, `reverted` were measured and not adopted, and `failed` reached the
bench without a measurement; the `distinct` changes among them; and
`keep_rate_pct`, kept per bench run. Each attempt row says whether it reached
the bench (`benched`), so a patch that never applied is not counted, and a
change benched again on a later stack is one distinct change and two bench
runs. Kernel candidates are not variants: the kernel lane reports its own
funnel.

`timeline` is the run itself — one event per stage, oldest first. An event
carries its `type`, its identity (`event_id`, `phase`, `macro_cycle`), its
span, its `status`, and an `ext` block holding what that kind of stage
records. This is where the facts the older flat sections projected now live,
attached to the stage that produced them.

`close` is what the session settled at close: the `steps` the close sequencer
ran and the `artifacts` it published.

`V6Outcome`, `V6TimelineEvent` and `V6Close` in
`src/hyperloom/inference_optimizer/breakdown/schema.py` are the authority on
the fields of each; they are typed and versioned with the export.

---

## Worked example

The following example shows a complete `session_breakdown.json` for a finished GLM-5 session.

```text
{
  "schema_version": "hyperloom.session_breakdown.v6.1",
  "exported_at_utc": "2026-05-17T14:02:15.001Z",
  "exporter_version": "session-breakdown-1.0.0",

  "metadata": {
    "exported_at_utc": "2026-05-17T14:02:15.001Z",
    "versions": {
      "schema_version": "hyperloom.session_breakdown.v6.1",
      "hyperloom": "a1b2c3d",
      "framework": "sglang",
      "framework_version": "0.5.23",
      "tools": {
        "geak": { "tool": "geak", "root_dir": "/opt/geak", "commit": "9f8e7d6", "version": "0.4.2" }
      }
    },
    "session": {
      "session_id": "sess-20260517-1130",
      "claw_session_id": "claw-abc123",
      "sandbox_user_id": "user-42",
      "created_at_utc": "2026-05-17T11:30:00Z",
      "start_ts": "2026-05-17T11:30:00Z",
      "ended_at_utc": "2026-05-17T13:58:42Z",
      "max_minutes": 240,
      "elapsed_minutes": 148.7,
      "host": "claw-sandbox-7",
      "code_revision": "a1b2c3d",
      "pid": 12345,
      "session_dir": "/workspace/hyperloom/GLM-5-FP8/20260517T113000Z",
      "user_data_path": "/workspace",
      "tick_count": 89,
      "image": "lmsysorg/sglang-rocm:v0.5.23-rocm10-mi30x-20261102",
      "image_id": "sglang-rocm:v0.5.23-rocm10-mi30x-20261102",
      "recovery": {
        "recovered": false,
        "crash_count": 0,
        "crash_timestamps": [],
        "degraded_mode": false,
        "resume_pending_revalidation": false,
        "last_tick_exception": null
      }
    },
    "task_config": {
      "framework_name": "sglang",
      "framework_version": "0.5.23",
      "model_name": "GLM-5-FP8",
      "model_path": "/models/GLM-5-FP8",
      "gpu_type": "mi355x",
      "tp": 4,
      "conc": 64,
      "isl": 1024,
      "osl": 1024,
      "max_model_len": 8192,
      "precision": "fp8",
      "objective": { "kind": "tput", "value": 150.0 },
      "launch_env": {},
      "launch_server_args": "",
      "architecture": { "model_class": "moe_mla_nsa", "model_type": "glm5", "is_moe": true }
    },
    "grading": {
      "benchmark_mode": "synthetic",
      "objective": "output_throughput",
      "tput_guard": { "enabled": false, "noise_pct": 5.0 }
    },
    "langfuse": { "enabled": false, "disabled_reason": "no_credentials", "trace_url": null, "counts": {} },
    "warnings": []
  },

  "outcome": {
    "status": "succeeded",
    "stop_reason": "target_reached",
    "stage_reached": "CLOSE",

    "baseline": {
        "output_throughput": 100.0,
      "accuracy": 0.812,
      "ttft_mean_ms": 0.0,
      "e2el_mean_ms": 0.0,
      "perf": {
        "e2e_norm_intvty_p50": null,
        "e2e_norm_intvty_p90": null,
        "output_tput_per_gpu": 25.0,
        "duration_seconds": null,
        "request_error_rate": null,
        "ttft_p50_ms": null,
        "ttft_p90_ms": null,
        "tpot_p50_ms": null,
        "tpot_p90_ms": null,
        "total_throughput": null,
        "input_throughput": null
      },
      "submission_valid": null,
      "submission_invalid_reasons": [],
      "ttft_e2el_source": "state_workspace",
      "config_path": "runs/baseline/baseline_config.with_envs.yaml",
      "benchmark_report_path": "runs/baseline/report.json",
      "attempts_history": [{
        "ts": "2026-05-17T11:32:10Z",
        "task_id": "t-baseline-1",
        "status": "succeeded",
        "decision": "promoted",
        "key_metric": 100.0,
        "workspace": "runs/baseline",
        "error_class": null
      }],
      "failure_streak": 0,
      "invocation": {
        "framework_args": "python -m sglang.launch_server --model /models/GLM-5-FP8 --tp 4",
        "framework_args_source": "log_non_default_args",
        "extra_envs": { "GPU_TYPE": "mi355x", "TP": "4", "ISL": "1024", "OSL": "1024" },
        "config_path": "runs/baseline/baseline_config.with_envs.yaml",
        "server_log_path": "runs/baseline/server.log"
      }
    },

    "final": {
      "output_throughput": 150.0,
      "graded_on": "output_throughput",
      "perf": {
        "e2e_norm_intvty_p50": null,
        "e2e_norm_intvty_p90": null,
        "output_tput_per_gpu": 37.5,
        "duration_seconds": null,
        "request_error_rate": null,
        "ttft_p50_ms": null,
        "ttft_p90_ms": null,
        "tpot_p50_ms": null,
        "tpot_p90_ms": null,
        "total_throughput": null,
        "input_throughput": null
      },
      "cumulative_gain_pct_validated": 50.0,
      "validated_at_stack_len": 4,
      "validated_ts": "2026-05-17T13:48:01Z",
      "stack_changed_after_validation": false,
      "extra_server_args": "--nsa-decode-backend aiter --enable-mixed-chunk --enable-aiter-allreduce-fusion",
      "extra_envs": {},
      "action_path": [
        "explore:nsa_decode_aiter",
        "explore:mixed_chunk",
        "explore:aiter_allreduce_fusion",
        "kernel_opt:moe_router_gemm_n256_k6144"
      ],
      "ttft_mean_ms": 0.0,
      "e2el_mean_ms": 0.0,
      "ttft_e2el_source": "current_best",
      "invocation": {
        "framework_args": "python -m sglang.launch_server --model ... --nsa-decode-backend aiter --enable-mixed-chunk --enable-aiter-allreduce-fusion",
        "framework_args_source": "log_non_default_args",
        "extra_envs": { "GPU_TYPE": "mi355x", "TP": "4" },
        "config_path": "runs/explore/final_config.with_envs.yaml",
        "server_log_path": "runs/explore/server.log"
      },
      "closing_phase_entered": true,
      "closing_started_unix": 1747487201.0,
      "closing_report_task_id": "t-close-final"
    },

    "variants": { "bench_runs": 12, "distinct": 10, "kept": 3, "reverted": 8, "failed": 1, "keep_rate_pct": 25.0 }
  },

  "timeline": [
    {
      "event_id": "framework_agent:2:phase",
      "type": "phase",
      "phase": "FRAMEWORK_AGENT",
      "macro_cycle": 2,
      "start_time": "2026-05-17T12:10:00Z",
      "end_time": "2026-05-17T12:41:33Z",
      "status": "succeeded",
      "ext": { "actions": { "count": 0, "rows": [] }, "denials": { "count": 0, "rows": [] } }
    }
  ],

  "close": {
    "status": "succeeded",
    "close_sequence_done": true,
    "start_time": "2026-05-17T13:48:10Z",
    "end_time": "2026-05-17T13:58:42Z",
    "steps": [],
    "artifacts": {}
  }
}
```

(Rows are elided here for brevity but follow the same TypedDict shapes.)

---

## Producing the file

* **Live, in-session**: The Coordinator emits the `session_breakdown`
  action and the `cli.py` finally-block as a safety net.
* **Offline and historical**: See
  [Hyperloom operator scripts](operator-scripts.md):
  ```bash
  python -m hyperloom session breakdown \
      --session-dir /path/to/session \
      [--output /tmp/breakdown.json]
  ```

All three paths share the same builder
(`hyperloom.inference_optimizer.breakdown.build`), so the output is identical
regardless of producer.

A multi-branch session's breakdown (`schema_version` `multibranch-2`) is
written by its CLOSE into `MB-reports/`. For a session killed before CLOSE
ended, the same command, or `hyperloom-multibranch rebuild-reports`, rebuilds
it from the session directory with the builder CLOSE uses. A rebuilt
breakdown differs from CLOSE's in that `close.kb_write_back` and every step
of `close.knowledge` are `skipped` with the reason
`rebuilt offline from the session directory: the outcome of CLOSE's exports was not recorded`,
`metadata.session.image` and `node_name` are `null`, `close.final` and
`close.selection` are empty unless a report recorded FINAL's choice, and
`exported_at_utc` is the time of the rebuild. See
[Rebuilding the reports of a killed session](../how-to/run-multibranch.md#rebuilding-the-reports-of-a-killed-session).

---

## Stability guarantee

The Hyperloom team commits to the following compatibility guarantees.

1. Never removing or renaming a documented field of a result section within
   a major `schema_version`. Such changes require a major bump, as the `v5.0`
   optimization cutover did, and every removed or renamed field is given a
   disposition in the section it left. The 6.1 changes recorded under
   Versioning, each with its disposition, are a declared exception to this
   rule. `enablement` is outside this guarantee:
   it reports on the runtime a session built rather than on its results, is
   emitted as `{}` whenever no enablement ran, and its fields move with the
   runtime they describe — every field the round ledger replaced is still given
   a disposition in that section.
2. Never fabricating values for fields the runtime did not
   actually measure. Missing → null / `[]` / `{}`.
3. Adding new optional fields freely. Consumers must tolerate
   unknown keys.

Consumers can rely on these guarantees for production indexing and
alerting.

## Related topics

Use the following resources for related reference information.

* [Hyperloom operator scripts](operator-scripts.md): How to produce a breakdown from a finished session directory.
* [Hyperloom self-hosting and operations guide](operations.md): Retention recommendations.
* [`src/hyperloom/inference_optimizer/breakdown/schema.py`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/breakdown/schema.py): TypedDict source of truth.
* [`src/hyperloom/inference_optimizer/breakdown/schema_framework.py`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/breakdown/schema_framework.py): FRAMEWORK_AGENT timeline event shapes.
* [`src/hyperloom/inference_optimizer/breakdown/schema_kernel.py`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/breakdown/schema_kernel.py): KERNEL timeline event shapes.
* [`src/hyperloom/inference_optimizer/breakdown/schema_phase.py`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/breakdown/schema_phase.py): enablement, phase and stack shapes.
