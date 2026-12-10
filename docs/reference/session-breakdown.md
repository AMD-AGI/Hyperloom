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
A multi-branch session writes its own, under `MB-reports/`; see
[Multi-branch sessions](#multi-branch-sessions).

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

Live Langfuse tracing is removed, so `metadata.langfuse`, with every key under
it, is removed with the disposition `removed in 6.1, producer removed`, and
`close.steps` no longer has a `langfuse_flush` step. Nothing replaces them; the
local `reports/trace/*.jsonl` ledger is written as before.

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
Because the sweep runs after CLOSE, the breakdown CLOSE writes never carries
it, and a consumer that read the breakdown at CLOSE has to read it again for the
sweep.

The section is the schema `2.1` report, under the key breakdowns carried the
sweep under before #1455. Its point rows, `comparison` and `summary` keep the
fields of that earlier block; its header does not: `concs` and `concs_source`
replace `concs_requested`, the budget keys, `was_skipped` and the report paths
are gone, `estimated_sec` and `cancel_reason` are new, and `status` is one of
`in_progress`, `succeeded`, `partial`, `failed`, `skipped` or `cancelled`.
A multi-branch sweep whose FINAL chose no commit beside the root that gained
sweeps the root alone: `status` is judged on the baseline points, the
`optimized` arm is `{"commit": null, "points": [], "skip_reason":
"no_optimization"}`, `comparison` is empty and the `summary` pairs are 0. The
whole sweep reports `skipped` only with one of these `skip_reason`s:
`no_optimization` (the session closed with no FINAL), `no_source_launches` (an
InferenceX base frozen before it recorded a launch per concurrency) and
`no_sweep_points` (any other base, swept without `--conc-sweep-concs`). A frozen
base that cannot be read writes no summary: the sweep ends with a usage error.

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

Enablement is reported by its own `timeline` event rather than by a top-level
section: one row per authoring round under `ext.attempts.rows[]` and one per
revalidation window under `ext.revalidations.rows[]`; see
[`enablement` timeline event](#enablement-timeline-event). Early 6.0 exports
carried a top-level `enablement` block, with `rounds[]` and its counters, in
its place; no later export writes it. The event reports on the runtime a
session built rather than on its results, and a session that ran no
enablement has none.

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
  require a major bump; the `enablement` event is outside that rule, as the
  stability guarantee below records, and so are the 6.1 changes declared
  above. Only one version is written per session; there is no parallel write
  of the previous version's file.
* **Missing data** is represented as `null`, `[]`, or `{}`, or by
  leaving the key out — never as a default / fabricated value. Consumers
  MUST treat missing data as "not available". The tables below name the
  keys a section leaves out rather than writes empty, and the optional
  top-level `conc_sweep_summary` is absent until a concurrency sweep has run.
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
  "exported_at_utc": "2026-05-17T12:34:56+00:00",
  "exporter_version": "session-breakdown-1.0.0",

  "metadata":           { /* §3  Session identity, launch config, versions, warnings */ },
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

The V6 surface is identified by the top-level
`schema_version = "hyperloom.session_breakdown.v6.1"`. The timeline's source
events are stored in execution order under `reports/sbd_v6/timeline/`;
writer failures are reported through `metadata.warnings` rather than being
indistinguishable from a stage that never ran.

All sections use the `total=False` TypedDict convention — every field
is optional. Consumers should expect partial documents when a session
ended early (`baseline_failed`, `time_exhausted` before kernel-opt
started, …).

### Contract core

These are the fields to index, join and alert on. Everything else in the file
is the detail behind them, in the shape of the flow that wrote it.

| Field | Meaning |
|---|---|
| `schema_version`, `exporter_version`, `exported_at_utc` | The wire contract, the exporter build, and when this export ran. |
| `metadata.session.session_id`, `claw_session_id`, `code_revision` | The session, its hosted SaFE id (`null` outside a hosted sandbox), and the Hyperloom revision that ran it. |
| `metadata.task_config.model_name`, `framework_name`, `gpu_type`, `precision`, `tp`, `conc`, `isl`, `osl` | The workload the session optimised. |
| `metadata.grading.benchmark_mode` | `agentx` or `synthetic`, the mode the session was graded in. |
| `outcome.status`, `stop_reason`, `stage_reached` | How the run ended and how far it got. |
| `outcome.baseline.output_throughput` | The anchoring baseline. |
| `outcome.final.output_throughput`, `gain_pct`, `graded_on` | The headline result, its gain over the baseline, and the axis that gain is on. Every `output_throughput` is on the output axis, so a session graded on another axis has its graded figures under `perf`. |

---

## `metadata` — `V6Metadata`

Task identity, recorded as each fact is decided rather than re-derived at
export. Five blocks: `session`, `task_config`, `grading`, `versions` and
`workflow`, plus the export's own `exported_at_utc` and `warnings`, and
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
| `elapsed_minutes`  | float   | How long this run leg ran, from its start (the resume, or `start_ts`) to its recorded end.   |
| `total_elapsed_minutes` | float | How long every leg ran together, the budget the session charged; neither figure counts the gap between two legs. |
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
GPU type, shape, precision, the TP and EP degrees (`tp`, `ep`), launch
overrides, and the optimization objective (gain %, target throughput,
baseline-relative, roofline %, or time-only). Consumers should treat the
`objective.kind` enum as the canonical optimisation goal. `compute_partition`
is the GPU compute-partition shape the session was measured in, as observed at
launch, and `workload_signature` a 12-character digest of `conc`, `isl`,
`osl`, `precision` and `tp` with the `benchmark_mode`, which two sessions of
the same workload share; it is absent when none of those five is known. The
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

`metadata.versions` — the `framework` and its `framework_version`, and a
`tools` map carrying `{tool, root_dir, commit, version}` per external tool.
The breakdown's own version is the top-level `schema_version`, and the
Hyperloom revision is `metadata.session.code_revision`.

`metadata.workflow` — the workflow-evaluation contract the session was created
under: its `workflow_contract_version` and the `contract_digest` of the
packaged contract, the `run_flags` the session started with
(`kernel_enabled`, `framework_agent_enabled`, `enablement_mode`), and the
action surfaces the contract fixes — `phase_actions`,
`llm_proposable_actions`, `coordinator_internal_actions`,
`coordinator_reserved_actions` and `kernel_lane_task_kinds`. It is written
when the session is created, so a re-export keeps the contract the session
ran under; a session whose manifest records no run flags has no
`metadata.workflow`.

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

The starting point Hyperloom measured before any modifications, in seven keys:
`output_throughput`, `accuracy`, the mean time to first token (`ttft_mean_ms`)
and end-to-end latency (`e2el_mean_ms`), the graded axes in `perf`, and
upstream's `submission_valid` verdict with its `submission_invalid_reasons`.
They are read off the anchoring measurement — the latest quality-reference
baseline that produced a usable figure — on the `baseline` timeline event that
`outcome.derived_from_event_ids.baseline` names. A session that anchored no
baseline reports every figure and `perf` axis as `null`.

Disposition: `baseline.throughput_tok_s_per_gpu` (6.0) → `baseline.output_throughput` (6.1).

The rest of the measurement stays on that event, in its `ext.actions[]` entry:
`baseline.invocation` → `invocation`, `baseline.config_path` →
`materialized_config`, and `baseline.benchmark_report_path` and
`baseline.ttft_e2el_source` → `measurement.benchmark_report_path` and
`measurement.ttft_e2el_source`. `baseline.attempts_history` → every
`ext.actions[]` entry of a `baseline` event whose
`request.establishes_quality_ref` is `true`, failed attempts included, and
`baseline.failure_streak` → `close.baseline_progress.failure_streak`.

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
| `output_throughput`                | End-of-session output throughput of the configuration the session closed on (`close.final_recipe.throughput`). The headline number. See the scope note below. |
| `gain_pct`                         | Gain over the baseline that the settled stack validation measured (`outcome.validation.validated_total_gain_pct`); `null` when nothing was validated. The headline %. |
| `graded_on`, `perf`                | The axis `gain_pct` is on, and the graded axes that validation measured.                   |
| `action_path`                      | Ordered list of `action:variant` labels that made the final stack — the recipe.            |
| `extra_server_args`, `extra_envs`  | The extra server args and environment overrides of the final configuration, as the close-out recorded them. |
| `ttft_mean_ms`, `e2el_mean_ms`     | Mean TTFT and E2EL of the settled validation, or of the final configuration when the stack was never validated. |
| `invocation`                       | `framework_args`, the server launch flags the settled validation ran; `framework_args_source`, which is `settled_validation`, or `unrecorded` when no flags were recorded; and `workspace`, that validation's run directory. |

> Scope of `output_throughput`: whole-server total in `throughput_unit`, not per-GPU.
> Do not divide it by a GPU count.
> `gain_pct` is a ratio of two measurements on its `graded_on` axis and is unaffected.
> When the stack changed after its validation (`outcome.validation.stack_changed_after_validation`), the two come from
> different measurements: do not derive one from the other.
> Disposition: `throughput_tok_s_per_gpu` (6.0) → `output_throughput` (6.1).

Disposition: `final.cumulative_gain_pct_validated` → `final.gain_pct`;
`final.validated_at_stack_len`, `validated_ts`,
`stack_changed_after_validation` and `ttft_e2el_source` → the same keys on
`outcome.validation`; `final.closing_phase_entered` → `close.status` and
`close.close_sequence_done`; `final.closing_started_unix` →
`close.start_time`; `final.closing_report_task_id` → the `task_id` of the
`report` row in `close.steps`.

> Consumer best practice: index on the [contract core](#contract-core).
> Everything else is detail.

---

## `outcome`, `timeline` and `close`

`outcome` is the terminal result:

| Field | Meaning |
|---|---|
| `status` | `completed`, `failed` or `aborted`; see below. |
| `stop_reason` | The stop reason the session ended on; empty while it is running. |
| `stage_reached` | The furthest stage the run reached: `install`, `model_gate`, `prelude`, `warm_start`, `baseline`, `warm_replay`, `profile`, `roofline`, `enablement`, `framework_agent`, `kernel_agent`, `kernel`, `cycle_end` or `close`. |
| `stage_reached_recorded` | The same stage as the run itself recorded it. Absent when the run recorded none, and `stage_reached` was then derived from `state.json` and the timeline at export. |
| `baseline`, `final` | Documented above. |
| `anchoring_eval` | The accuracy verdict on the latest quality-reference baseline, usable or not: `status` (`succeeded`, `failed`, `unavailable` or `disabled`), `accuracy`, the eval's `task`, `metric` and `source_file`, and the `task_id`, `action_status` and `decision` of the baseline it judged. `null` when no quality-reference baseline ran. |
| `derived_from_event_ids` | The ids of the timeline events `baseline` and `validation` were read from, under those two keys. |
| `validation`, `variants` | Described below. |

`status` is `completed` when the session stopped on a success reason
(`target_reached`, `global_converged`, `time_exhausted`, `max_ticks` or
`cycle_end_done`) with a measured baseline; `aborted` when it has no stop
reason, stopped on `signal`, or stopped on a fault of the machine or the
harness rather than of the model (`INFRASTRUCTURE_STOP_REASONS` in
`breakdown/stop_reasons.py`); and `failed` otherwise, including a success
reason with no measured baseline and a failed `install` or `model_gate` event.

`outcome.validation` reconciles the optimization stack's parts against its
total. That reconciliation is single-axis and `validation.graded_on` names
the axis: an attributed figure on one axis against an unattributed figure on
another makes the gap meaningless. Every adoption in that sum is on the named
axis by construction — a comparison that could not supply the configured axis
pair failed instead of being graded on another one.

`outcome.variants` counts what the framework phase benched: `bench_runs`
configuration variants and source patches, of which `kept` were adopted into
the stack, `reverted` were measured and not adopted, and `failed` reached the
bench without a measurement; the `distinct` changes among them; and
`keep_rate_pct`, kept per bench run. Each attempt row says whether it reached
the bench (`benched`), so a patch that never applied is not counted, and a
change benched again on a later stack is one distinct change and two bench
runs. Kernel candidates are not variants: the kernel lane reports its own
funnel.

`timeline` is the run itself — one event per stage, oldest first. Every event
carries its `type` (`install`, `model_gate`, `warm_start`, `baseline`,
`warm_replay`, `roofline`, `phase`, `enablement`, `framework_agent`, `kernel`
or `stack`), its `kind`, its `status`, its span (`start_time` and `end_time`,
each once known), and an `ext` block holding what that kind of stage records.
This is where the facts the older flat sections projected now live, attached
to the stage that produced them. Every event also carries:

| Field | Meaning |
|---|---|
| `id` | `<phase>:<macro_cycle>:<component>`, such as `framework_agent:2:phase` or `enablement:0:enablement`; the preflight events, which run before any phase, are `install:0:install` and `model_gate:0:model_gate`. A resumed session has one `install` event per leg, all with that id. |
| `process_status` | The same value as `status`. |
| `business_outcome` | What the stage concluded, apart from whether it ran: `ext.match_status` on `warm_start`, `ext.verdict.outcome_status` on `warm_replay`, `ext.result.outcome` on `enablement` and `ext.outcome.verdict` on `kernel`. `null` on every other type, and until the stage reaches a verdict. |
| `failure` | The event's failure (`stage`, `error_class`, `message`); `null` when nothing failed. |
| `blocked_by` | The gate that ended a `warm_replay` that did not succeed; `null` otherwise. |

`status` is `running` while the event is open, `interrupted` when the session
ended with it still open, and otherwise the terminal the stage reached:
`succeeded`, `failed`, `degraded`, `skipped` or `rejected`. A `phase` event
carries its `phase` and `macro_cycle` in `ext`, beside the `segments` of each
entry into the phase, the `actions` dispatched in it and the `denials`
refused there.

`close` is what the session settled at close:

| Field | Meaning |
|---|---|
| `status` | `succeeded` when the close sequence finished with no failed step, `degraded` when it finished with one, `running` from its start until it finishes (so also when the process died partway), and `failed` when the session recorded no close-out at all. |
| `start_time`, `end_time` | When the sequence started and when it settled; empty until each happens. |
| `close_sequence_done` | `true` once the sequence ran to its end. |
| `steps` | The steps the sequencer ran, in order: `step` (`sequencer_started`, `stack_revalidation`, `fact_finalize`, `report`, `session_breakdown`, `done`; any other name is passed through and named on `metadata.warnings`), `status` (`running`, `done`, `failed` or `skipped`), `ts`, `task_id` and `detail`, with `optional`, `artifact_path`, `artifact_digest` and `error` when recorded. |
| `artifacts` | `final_json_path`, `final_md_path` and `session_breakdown_path`. |
| `sequence_schema_version`, `source` | The close sequence's version (`hyperloom.close.v1`), and whether the sequencer (`normal_close`) or the safety-net export (`safety_net`) recorded the close-out; absent when nothing did. |
| `final_recipe` | The configuration the session ended on, where `outcome.final` takes its throughput, `action_path` and launch overrides from: `throughput`, `ttft_mean_ms`, `e2el_mean_ms`, `action_path`, `extra_server_args`, `extra_envs`. |
| `baseline_progress` | The session's baseline failure tally: `failure_streak`, `total_failures`. |
| `roofline_progress`, `geak_candidate`, `kb_write_back` | Where the roofline work, the unsettled GEAK candidate and the Recipe KB write-back stood at close. |

The last three rows are present only once the close-out recorded them, and
`geak_candidate` only when a candidate was still unsettled.

`V6Outcome`, `V6TimelineEvent` and `V6Close` in
`src/hyperloom/inference_optimizer/breakdown/schema.py` are the authority on
the fields of each; they are typed and versioned with the export.

---

## `enablement` timeline event

A combo that cannot boot, or boots and fails its accuracy eval, opens the
enablement lane: it dispatches an authoring specialist, applies its patch,
benches the result, and either lands or rearms against the next gap. The lane
records one `timeline` event for the whole session, with `type` and `kind`
`enablement` and `id` `enablement:0:enablement`. It is not scoped to a phase
because the lane is not: a combo that cannot boot never leaves PRELUDE, and the
round repairing it is judged in FRAMEWORK_AGENT. A session whose lane never
opened has no such event. Its `ext` (`V6EnablementExt` in `schema_phase.py`):

| Field | Meaning |
|---|---|
| `mode`, `origin` | The session's enablement mode, and what opened the lane: a baseline that could not launch (`boot`) or one that launched and failed its accuracy eval (`eval`). |
| `trigger` | The failure that opened the lane: `kind`, `recorded_at` and `evidence_excerpt`, with `observed_accuracy`, `accuracy_floor`, `observed_task`, `observed_metric`, `eval_definition_digest` and `probe_config_path` filled on an `eval` lane. A lane reopened on the same gap keeps its first trigger. |
| `attempts.rows[]` | One row per authoring round, keyed by the specialist task that authored it. The dispatch writes `attempt`, `task_id`, `failure_kind`, `dispatched_at` and `launch_log_excerpt`. The settlement adds `settled_at`, `status` (`kept`, `advanced` or `reverted`), `advanced`, `reason`, `stall_streak_after`, the `patches_applied`, `artifacts_applied` and `setup_commands_applied`, the `patches_dropped_by_grounding` (at most eight), `patches_span_multiple_roots`, `framework_root`, `effective_config`, `stack_action`, `runtime`, and the `next_launch_log_excerpt` the round revealed. A row with no `settled_at` is a round that was dispatched and never settled. |
| `revalidations.rows[]` | On an `eval` lane, one row per revalidation window, keyed by `generation`. Opening writes `opened_at`, with `task_id`, `config_path` and `reason`; closing adds `closed_at`, `promoted`, `verdict` (`promoted`, `rejected`, `stopped` or `cleared`), `accuracy` and `accuracy_floor`, with `error_class` when the baseline failed rather than measuring under the floor. |
| `result` | The lane's terminal: `outcome` (`succeeded`, `stalled` or `pending`), `reason` and `stall_streak`; `null` until the lane reaches one. |
| `failure` | The first fault that struck mid-lane (`stage`, `error_class`, `message`); `null` when none did. |

On a round row, `artifacts_applied` holds `target`, `rel_target` and `kind`
per installed artifact; `effective_config` the `extra_server_args` and
`extra_envs` the round benched with; `stack_action` the `framework`,
`capability`, `acquisition_method`, `repo_url`, `ref`, `index_url` and
`reason` of the stack action it acquired its capability through; and
`runtime` the `venv_root`, `bin_path`, `python_path`, `installed_versions` and
`promoted` of the framework runtime it provisioned. Each log excerpt is the
last 2000 characters of its log, the part that names the gap.

The event's `status` is `succeeded` when the lane landed a fix, and `failed`
when it stalled or a fault struck mid-lane. A lane that closed on neither is
`degraded` if it ran rounds and `skipped` if it ran none, and one still
working when the session ended is `interrupted`. `business_outcome` is
`result.outcome`. The stack the lane kept is read from `enablement` in
`state.json`, and each round's patches from `reports/enablement/<task_id>/`.
Read validated optimization results from `outcome`: a landed round says the
combo runs, not that it got faster.

---

## Worked example

The following example shows a complete `session_breakdown.json` for a finished GLM-5 session.

```text
{
  "schema_version": "hyperloom.session_breakdown.v6.1",
  "exported_at_utc": "2026-05-17T14:02:15+00:00",
  "exporter_version": "session-breakdown-1.0.0",

  "metadata": {
    "exported_at_utc": "2026-05-17T14:02:15+00:00",
    "versions": {
      "framework": "sglang",
      "framework_version": "1.0.0",
      "tools": {
        "geak": { "tool": "geak", "root_dir": "/opt/geak", "commit": "9f8e7d6", "version": "0.4.2" }
      }
    },
    "session": {
      "session_id": "sess-20260517-1130",
      "claw_session_id": "claw-abc123",
      "sandbox_user_id": "user-42",
      "created_at_utc": "2026-05-17T11:30:00+00:00",
      "start_ts": "2026-05-17T11:30:00.412337+00:00",
      "ended_at_utc": "2026-05-17T13:58:42Z",
      "max_minutes": 240,
      "elapsed_minutes": 148.7,
      "total_elapsed_minutes": 148.7,
      "host": "claw-sandbox-7",
      "code_revision": "a1b2c3d",
      "pid": 12345,
      "session_dir": "/workspace/hyperloom/GLM-5-FP8/20260517T113000Z",
      "user_data_path": "/workspace",
      "tick_count": 89,
      "image": "lmsysorg/sglang-rocm:v1.0.0-rocm10-mi30x-20261206",
      "image_id": "sglang-rocm:v1.0.0-rocm10-mi30x-20261206",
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
      "framework_version": "1.0.0",
      "model_name": "GLM-5-FP8",
      "model_path": "/models/GLM-5-FP8",
      "gpu_type": "mi355x",
      "tp": 4,
      "ep": 0,
      "compute_partition": {
        "mode": "SPX", "partitions": 1, "cu_per_partition": 256, "gib_per_partition": 288.0,
        "streams_per_partition": 1, "fanout_expected": false
      },
      "conc": 64,
      "isl": 1024,
      "osl": 1024,
      "max_model_len": 8192,
      "precision": "fp8",
      "objective": { "kind": "tput", "value": 150.0 },
      "launch_env": {},
      "launch_server_args": "",
      "workload_signature": "a86ddc0101e5",
      "architecture": { "model_class": "moe_mla_nsa", "model_type": "glm5", "is_moe": true }
    },
    "grading": {
      "benchmark_mode": "synthetic",
      "objective": "output_throughput",
      "tput_guard": { "enabled": false, "noise_pct": 5.0 }
    },
    "workflow": {
      "workflow_contract_version": "hyperloom.workflow_evaluation.v4",
      "contract_digest": "b9418b6e89703bb38c7f39a642d4233a1fb7b76291f66d21f8ab5f6b25582427",
      "run_flags": { "kernel_enabled": true, "framework_agent_enabled": true, "enablement_mode": "all" },
      "phase_actions": {
        "PRELUDE": ["baseline", "profile", "replay_warm_recipe", "roofline"],
        "ENABLEMENT": ["baseline", "integrate_patch", "profile", "roofline", "specialist", "targeted_build"],
        "FRAMEWORK_AGENT": ["explore", "integrate_patch", "profile", "roofline", "specialist"],
        "KERNEL_AGENT": ["integrate", "kernel_agent", "profile", "roofline"],
        "CYCLE_END": [],
        "CLOSE": ["report", "session_breakdown"]
      },
      "llm_proposable_actions": {
        "PRELUDE": ["baseline"],
        "ENABLEMENT": [],
        "FRAMEWORK_AGENT": ["explore", "integrate_patch", "specialist"],
        "KERNEL_AGENT": ["integrate"],
        "CYCLE_END": [],
        "CLOSE": ["report", "session_breakdown"]
      },
      "coordinator_internal_actions": ["kernel_agent", "profile", "replay_warm_recipe", "roofline", "targeted_build"],
      "coordinator_reserved_actions": { "ENABLEMENT": ["baseline", "integrate_patch", "specialist"] },
      "kernel_lane_task_kinds": ["integrate", "kernel_agent", "profile", "roofline"]
    },
    "warnings": []
  },

  "outcome": {
    "status": "completed",
    "stop_reason": "target_reached",
    "stage_reached": "close",
    "stage_reached_recorded": "close",
    "derived_from_event_ids": { "baseline": ["prelude:0:baseline"], "validation": ["stack:0:stack"] },

    "baseline": {
      "output_throughput": 100.0,
      "accuracy": 0.812,
      "ttft_mean_ms": 412.6,
      "e2el_mean_ms": 9870.3,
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
      "submission_invalid_reasons": []
    },
    "anchoring_eval": {
      "task_id": "t-baseline-1",
      "action_status": "succeeded",
      "decision": "promoted",
      "task": "gsm8k",
      "metric": "exact_match,strict-match",
      "source_file": "runs/baseline/eval/results.json",
      "accuracy": 0.812,
      "status": "succeeded"
    },

    "final": {
      "output_throughput": 150.0,
      "gain_pct": 50.0,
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
      "extra_server_args": "--nsa-decode-backend aiter --enable-mixed-chunk --enable-aiter-allreduce-fusion",
      "extra_envs": {},
      "action_path": [
        "explore:nsa_decode_aiter",
        "explore:mixed_chunk",
        "explore:aiter_allreduce_fusion",
        "integrate:moe_router_gemm_n256_k6144"
      ],
      "ttft_mean_ms": 378.1,
      "e2el_mean_ms": 8102.4,
      "invocation": {
        "framework_args": "--tp 4 --nsa-decode-backend aiter --enable-mixed-chunk --enable-aiter-allreduce-fusion",
        "framework_args_source": "settled_validation",
        "workspace": "runs/stack_revalidation/4"
      }
    },

    "validation": {
      "graded_on": "output_throughput",
      "perf": {
        "e2e_norm_intvty_p50": null, "e2e_norm_intvty_p90": null, "output_tput_per_gpu": 37.5,
        "duration_seconds": null, "request_error_rate": null, "ttft_p50_ms": null, "ttft_p90_ms": null,
        "tpot_p50_ms": null, "tpot_p90_ms": null, "total_throughput": null, "input_throughput": null
      },
      "adoption_count": 4,
      "attributed_gain_pct": 50.0,
      "attributed_gain_pct_excluding_fixes": 50.0,
      "by_keep_reason": {},
      "unattributed_gain_pct": 0.0,
      "chain_total_gain_pct": 50.0,
      "validated_total_gain_pct": 50.0,
      "reconciliation_gap_pct": 0.0,
      "attribution": {
        "available": true,
        "by_source": {
          "warm_replay": { "total_gain_pct": 0.0, "keep_count": 0, "unmeasured_keep_count": 0 },
          "framework_agent": { "total_gain_pct": 41.0, "keep_count": 3, "unmeasured_keep_count": 0 },
          "kernel": {
            "total_gain_pct": 9.0, "keep_count": 1, "unmeasured_keep_count": 0,
            "by_backend": {
              "geak": { "total_gain_pct": 9.0, "keep_count": 1, "unmeasured_keep_count": 0 },
              "forge": { "total_gain_pct": 0.0, "keep_count": 0, "unmeasured_keep_count": 0 }
            }
          }
        }
      },
      "validated_at_stack_len": 4,
      "validated_ts": "2026-05-17T13:48:01+00:00",
      "measurement_basis": "e2e_rebench",
      "ttft_mean_ms": 378.1,
      "e2el_mean_ms": 8102.4,
      "ttft_e2el_source": "benchmark_report",
      "server_launch_flags": "--tp 4 --nsa-decode-backend aiter --enable-mixed-chunk --enable-aiter-allreduce-fusion",
      "workspace": "runs/stack_revalidation/4",
      "stack_changed_after_validation": false,
      "guards": { "unmeasured": 0, "chain_breaks": 0 },
      "notes": []
    },

    "variants": { "bench_runs": 12, "distinct": 10, "kept": 3, "reverted": 8, "failed": 1, "keep_rate_pct": 25.0 }
  },

  "timeline": [
    {
      "type": "phase",
      "id": "framework_agent:2:phase",
      "kind": "phase",
      "status": "succeeded",
      "process_status": "succeeded",
      "business_outcome": null,
      "failure": null,
      "blocked_by": null,
      "start_time": "2026-05-17T12:10:00+00:00",
      "end_time": "2026-05-17T12:41:33+00:00",
      "ext": {
        "phase": "FRAMEWORK_AGENT",
        "macro_cycle": 2,
        "entered_at": "2026-05-17T12:10:00+00:00",
        "exited_at": "2026-05-17T12:41:33+00:00",
        "exit_reason": "target_reached",
        "entries": 1,
        "duration_sec": 1893.0,
        "open": false,
        "segments": [],
        "actions": { "count": 0, "settled": 0, "kinds": [], "rows": [] },
        "markers": { "count": 0, "rows": [] },
        "denials": { "count": 0, "rows": [] }
      }
    }
  ],

  "close": {
    "status": "succeeded",
    "start_time": "2026-05-17T13:48:10.004512+00:00",
    "end_time": "2026-05-17T13:58:42.118230+00:00",
    "close_sequence_done": true,
    "sequence_schema_version": "hyperloom.close.v1",
    "source": "normal_close",
    "steps": [],
    "artifacts": {
      "final_json_path": "reports/final.json",
      "final_md_path": "reports/final.md",
      "session_breakdown_path": "session_breakdown.json"
    },
    "baseline_progress": { "failure_streak": 0, "total_failures": 0 },
    "final_recipe": {
      "throughput": 150.0,
      "ttft_mean_ms": 378.1,
      "e2el_mean_ms": 8102.4,
      "action_path": [
        "explore:nsa_decode_aiter",
        "explore:mixed_chunk",
        "explore:aiter_allreduce_fusion",
        "integrate:moe_router_gemm_n256_k6144"
      ],
      "extra_server_args": "--nsa-decode-backend aiter --enable-mixed-chunk --enable-aiter-allreduce-fusion",
      "extra_envs": {}
    }
  }
}
```

(Rows, and every timeline event but one, are elided here for brevity but follow the same TypedDict shapes.)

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

---

## Multi-branch sessions

A `hyperloom-multibranch` session writes its breakdown to
`MB-reports/session_breakdown.json` in its session directory, beside
`MB-report.json`. CLOSE writes it once, after it has stopped everything; a
later CLOSE (a `run --resume`, a `final-only`) rebuilds it, and the
concurrency sweep after CLOSE adds `conc_sweep_summary` as
[Versioning](#versioning) describes. Nothing writes it while the session runs.

A tree of branches is not one lineage of phases, so the file has its own
`schema_version`, `multibranch-2`, and `exporter_version`,
`hyperloom-multibranch-breakdown-3`. `schema_version` is what tells the two
flows apart; it has no `vN` prefix to parse. The contract core reads as
follows:

| Field | In a multi-branch breakdown |
|---|---|
| `schema_version`, `exporter_version`, `exported_at_utc` | The same keys, with the versions above. |
| `metadata.session.session_id`, `claw_session_id`, `code_revision` | The same keys. The block also has `created_at_utc` and `ended_at_utc`: when the session started and when it last stopped everything. |
| `metadata.task_config` fields, `metadata.grading.benchmark_mode` | The single-lineage keys and value formats, as far as the session profile PRELUDE records fills them. `task_config.workload_signature` is the digest a single-lineage session of the same workload carries, and `metadata.versions` names the framework. A session that stopped before PRELUDE recorded its profile has no `task_config`, `grading` or `versions`. |
| `outcome.status` | `completed` exactly when the session exits 0; `aborted` when it stopped for `signal`, `killed` or `no_measurement_cards`; `failed` otherwise: an error the session does not handle (stop reason `aborted`), a failed PRELUDE baseline, a FINAL that chose nothing, or a stop that left a process or a test behind. |
| `outcome.stop_reason` | The multi-branch vocabulary: `time_exhausted`, `gpu_hours_exhausted`, `llm_budget_exhausted`, `judge_stopped`, `finished_after_restart`, `mapped`, `review_rejected`, `signal`, `killed`, `no_measurement_cards`, `prelude_baseline_failed` or `aborted`. |
| `outcome.stage_reached` | The furthest of `prelude`, `explore` and `final` the session entered, `""` when it entered none; never `close`. |
| `outcome.baseline` | The root's recorded baseline as `output_throughput` and `perf`, laid out as a single-lineage baseline is; no other key. |
| `outcome.final` | `output_throughput`, `perf`, `gain_pct` and `graded_on`: FINAL's reproduced value of the commit it chose, on the session's metric alone. A session graded on the output axis has it under `output_throughput`, every `perf` axis null; any other, an AgentX session included, has a null `output_throughput` and the value under `perf` on the axis `graded_on` names. Every figure is null when FINAL chose nothing. |

A second stop signal can still cut CLOSE short after the breakdown is
written, so `MB-report.json` stays authoritative for how CLOSE ended.

The single-lineage sections a tree of branches has nothing for are left out
rather than written empty, under the missing-data rule above:

- `timeline`, `metadata.workflow` and `outcome.stage_reached_recorded`: the
  branches run concurrently, so there is no single sequence of stages.
  Without them a multi-branch breakdown does not validate against the
  workflow-evaluation JSON Schema, and is not meant to.
- `outcome.validation`, `variants`, `anchoring_eval` and
  `derived_from_event_ids`, and `outcome.final.action_path`: each describes
  one linear stack of adopted changes. A multi-branch commit's ancestry is a
  graph, and the gain of each `committed` row is over its parent.
- `close.status`, `steps`, `artifacts` and `close_sequence_done`, and the
  progress blocks: the breakdown is written before CLOSE ends, and
  `MB-report.json` records how it ended.
- `metadata.session.tick_count`, `pid` and `recovery`: there is no tick loop.

The rest of the file is the multi-branch flow's own: `baseline` (the root's
recorded values, their dispersion and the thresholds), `lineage`, `branches`,
`committed`, `spend`, `card_holds`, `tests`, `measurement_nodes`, `builds`,
`environment_changes` and `agent_manifests`, and `session_profile`,
`manifest_fingerprints` and `base_launch` under `metadata`; the
[multi-branch exporter](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom_multibranch/blackboard/knowledge/breakdown.py)
describes each. `close` keeps its name with another shape: the commit FINAL
chose and its recipe (`final`), how the scheduler chose it (`selection`), the
Recipe KB write-back (`kb_write_back`, which shares `status`, `canonical_id`
and `session_id` with the single-lineage block and names what it wrote in
`primary_metric` and `primary_value`), and, when CLOSE ran them, its
knowledge steps (`knowledge`), merges (`merges`) and stranded leads
(`stranded`).

---

## Stability guarantee

The Hyperloom team commits to the following compatibility guarantees.

1. Never removing or renaming a documented field of a result section within
   a major `schema_version`. Such changes require a major bump, as the `v5.0`
   optimization cutover did, and every removed or renamed field is given a
   disposition in the section it left. The 6.1 changes recorded under
   Versioning, each with its disposition, are a declared exception to this
   rule. The [`enablement` timeline event](#enablement-timeline-event) is
   outside this guarantee: it reports on the runtime a session built rather
   than on its results, is absent whenever no enablement ran, and its fields
   move with the runtime they describe — a key it stops writing is still given
   a disposition under Versioning.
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
* [`src/hyperloom/inference_optimizer/breakdown/contracts/session_breakdown.v6.workflow-evaluation.v4.schema.json`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/breakdown/contracts/session_breakdown.v6.workflow-evaluation.v4.schema.json): JSON Schema of the workflow-evaluation profile. It checks `schema_version`, `metadata.workflow`, every timeline event's envelope and each `phase` event's `ext`, `outcome.stop_reason`, `derived_from_event_ids` and `stage_reached_recorded`, and the `close` sequence, and leaves the rest of the file open.
