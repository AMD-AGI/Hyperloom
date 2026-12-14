---
myst:
    html_meta:
        "description": "Reference for the session_breakdown.json contract in Hyperloom. Covers schema versioning, top-level shape, all sections, and stability guarantees."
        "keywords": "Hyperloom, session_breakdown.json, schema, API contract, LLM inference, AMD GPU, ROCm, session data, downstream integration, versioning, telemetry, observability"
---
# `session_breakdown.json` integration in Hyperloom

```{note}
This page is for integrators and downstream consumers — teams building
dashboards, reporting pipelines, or services
that read Hyperloom session output programmatically. If you just ran a
session and want to check your results, read `MB-reports/MB-report.md` in its
session directory first (see [Run a Hyperloom session](../how-to/run-multibranch.md)).
```


`session_breakdown.json` is the single external contract between
a Hyperloom session (producer) and any downstream
consumer (results service, notebooks, custom
dashboards). One file per session, written to
`MB-reports/session_breakdown.json` in its session directory, beside
`MB-report.json`.

The authoritative source of truth is
[`src/hyperloom/blackboard/knowledge/breakdown.py`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/blackboard/knowledge/breakdown.py).
This page describes the contract from a consumer's perspective.

---

## Versioning

The top-level `schema_version` is `multibranch-2` and `exporter_version`
`hyperloom-multibranch-breakdown-3`. `schema_version` has no `vN` prefix to
parse: compare it as a string.

Compatibility rules:

* **New optional fields** might appear at any time without a new
  `schema_version`. Consumers must tolerate unknown keys.
* **Missing data** is represented as `null`, `[]`, or `{}`, or by
  leaving the key out — never as a default / fabricated value. Consumers
  MUST treat missing data as "not available".
* All values are JSON-serializable (no dataclasses, enums, or
  Python-specific types in the wire shape).

---

## When it is written

CLOSE writes the file once, after it has stopped everything; a later CLOSE (a
`run --resume`, a `final-only`) rebuilds it. Nothing writes it while the
session runs. A second stop signal can still cut CLOSE short after the
breakdown is written, so `MB-report.json` stays authoritative for how CLOSE
ended.

The concurrency sweep that runs after CLOSE adds its report as the top-level
`conc_sweep_summary`: the `MB-reports/conc_sweep_summary.json` it writes,
verbatim, rewritten after every test. A breakdown of a session that ran no
sweep has no such key. The copy is best effort: a breakdown the sweep cannot
read or replace keeps its earlier content, and the report stays in
`MB-reports/`. Because the sweep runs after CLOSE, the breakdown CLOSE writes
never carries it, and a consumer that read the breakdown at CLOSE has to read it
again for the sweep.

The section is the schema `2.1` report: the `baseline` and `optimized` arms
with their points, `comparison` and `summary`, beside `concs`,
`concs_source`, `estimated_sec`, `elapsed_sec`, `cancel_reason` and a `status` of `in_progress`, `succeeded`, `partial`,
`failed`, `skipped` or `cancelled`. A sweep whose FINAL chose no commit beside
the root that gained sweeps the root alone: `status` is judged on the baseline points, the
`optimized` arm is `{"commit": null, "points": [], "skip_reason":
"no_optimization"}`, `comparison` is empty and the `summary` pairs are 0. The
whole sweep reports `skipped` only with one of these `skip_reason`s:
`no_optimization` (the session closed with no FINAL), `no_source_launches` (an
InferenceX base frozen before it recorded a launch per concurrency) and
`no_sweep_points` (any other base, swept without `--conc-sweep-concs`). A frozen
base that cannot be read writes no summary: the sweep ends with a usage error.

Each arm holds the `commit` it measured and points that name the test they came
from in `request_id`: an AgentX arm runs one test per point, an InferenceX arm
one test over all its points, which then share one `request_id`. A later
CLOSE (a resume, a `final-only`) rebuilds the breakdown without the section;
the sweep that runs after that CLOSE writes it again.

---

## Top-level shape

```text
{
  "schema_version": "multibranch-2",
  "exporter_version": "hyperloom-multibranch-breakdown-3",
  "exported_at_utc": "...",
  "outcome":             { /* how the session ended; once it has */ },
  "metadata":            { /* session identity, workload, hosted and agent records, base launch */ },
  "baseline":            { /* the root's recorded values, dispersion and thresholds */ },
  "lineage":             { /* every commit and branch */ },
  "branches":            [ /* each branch's progress */ ],
  "spend":               { /* GPU hours, held card hours, LLM dollars */ },
  "card_holds":          { /* leases of cards outside the tests */ },
  "committed":           [ /* each commit with its gain and merge state */ ],
  "tests":               [ /* every test record */ ],
  "measurement_nodes":   [ /* usage per measurement environment */ ],
  "builds":              { /* native builds the tests paid for or reused */ },
  "environment_changes": [ /* where a node's environment moved */ ],
  "agent_manifests":     { /* third-party agent manifests, by branch */ },
  "close":               { /* what CLOSE settled */ },
  "conc_sweep_summary":  { /* only once the concurrency sweep ran */ }
}
```

### Contract core

These are the fields to index, join and alert on. Everything else in the file
is the detail behind them.

| Field | Meaning |
|---|---|
| `schema_version`, `exporter_version`, `exported_at_utc` | The wire contract, the exporter build, and when this export ran. |
| `metadata.session.session_id`, `claw_session_id`, `code_revision` | The session, its hosted Claw id (`null` outside a hosted run), and the Hyperloom revision that ran it. |
| `metadata.task_config.model_name`, `framework_name`, `gpu_type`, `precision`, `tp`, `conc`, `isl`, `osl` | The workload the session optimised. |
| `metadata.grading.benchmark_mode` | `agentx` or `synthetic`, the mode the session was graded in. |
| `outcome.status`, `stop_reason`, `stage_reached` | How the run ended and how far it got. |
| `outcome.baseline.output_throughput` | The root's recorded baseline. |
| `outcome.final.output_throughput`, `gain_pct`, `graded_on` | The headline result, its gain over the baseline, and the axis that gain is on. |

---

## `metadata`

`metadata.session`: `session_id`, `code_revision` (the source revision the
session's manifest recorded at start), `created_at_utc` and `ended_at_utc`
(when the session started and when it last stopped everything,
second-precision ISO-8601 UTC), and the hosted run's `claw_session_id`, `image`
(the framework image the session runs) and `node_name`, read from
`CLAW_SESSION_ID`, the active image reference and `NODE_NAME`; each `null`
where unset.

`metadata.task_config`, `metadata.grading` and `metadata.versions` are
projected from the session profile PRELUDE records; a session that stopped
before PRELUDE recorded it has none of them.

- `task_config`: `model_name`, `model_path`, `framework_name`,
  `framework_version`, `gpu_type`, `tp`, `conc`, `isl`, `osl`, `precision`,
  and `architecture` (`model_type` and `architectures`, from the model's
  `config.json`). `workload_signature` is a 12-character digest of `conc`,
  `isl`, `osl`, `precision` and `tp` with the `benchmark_mode`, which two
  sessions of the same workload share; it is absent when none of those five is
  known.
- `grading`: `benchmark_mode` (`agentx` or `synthetic`) and the `objective`
  the session is graded on. `prompt_dataset: true` is present on a session whose
  fixed rounds sent a `DATASET_PATH` file: `task_config.isl` and `osl` do not
  describe its requests, so the Recipe KB takes no recipe from it.
- `versions`: `framework` and `framework_version`.

`metadata.session_profile` is the session profile as recorded, and
`metadata.manifest_fingerprints` the manifest fingerprint of each activity.

In a hosted run `metadata` also holds, as written, what the run leaves in the
session directory: `hosted_measurement` (`hosted/measurement_stats.json`), and
`measurement_sandboxes`, the rows of `hosted/measurement_sandboxes.jsonl`, one
per test, keyed by `request_id` as `tests` are. From the agent runner's samples
it holds `specialist_resources`, one record per specialist, and
`container_resources`, the container's last reading.

`metadata.base_launch` — the `source`, `image` and `topology` of the session's
frozen `MB-toolbox/base_launch.json`; the base's args and env stay in the file.
`source` says where the base was resolved from, by `kind`: for an InferenceX
recipe, `inferencex`, the `repo` and `commit` it was read at, the recipe `path`,
the `locator` of the variant it bound (`<recipe>:override_tp4_c32`) and the
sha256 of every file read (`files`); a cookbook, a recipe API, the default
table, a shipped script or an operator's `--reference-script` fills the fields
it has and leaves the rest null. Every location in `source` (`repo`, `path`,
`entry`, `locator` and the keys of `files`) is reported without a URL's
userinfo or a recognizable credential value, and an operator's file (`kind`
`user_file`) without a URL's query and fragment too, since it is recorded as
given and may be a signed URL; a recipe source keeps its query, which names the
point it read. `image.recipe` is the image reference the base named, with its
digest, and `topology` the TP and EP every test runs at. A consumer can match
the session against InferenceX's own runs of the same recipe on these. The key
is absent for a session that froze no base, and for one whose file cannot be
read, is no base launch or fails its digest check. That check covers what the
base launches (framework, entrypoint, model, topology, args, env, golden
acceptance and client), not `source` or `image`.

---

## `outcome`

Written once the session has ended, or handed itself over at the end of a leg; absent before.

| Field | Meaning |
|---|---|
| `status` | `completed` exactly when the session exits 0; `aborted` when it stopped for `signal`, `killed` or `no_measurement_cards`; `handed_over` when the time of the leg it ran in was used up and nothing is chosen yet, or when a leg reached the review of its agent map before EXPLORE (exit 75): the session has not ended, and its next leg carries it on; `failed` otherwise: an error the session does not handle (stop reason `aborted`), a failed PRELUDE baseline, a FINAL that chose nothing, a handed-over session a `final-only` finished, or a stop that left a process or a test behind. |
| `stop_reason` | `time_exhausted`, `gpu_hours_exhausted`, `llm_budget_exhausted`, `judge_stopped`, `finished_after_restart`, `mapped`, `review_rejected`, `signal`, `killed`, `no_measurement_cards`, `prelude_baseline_failed`, `leg_time_exhausted`, `review_awaited` or `aborted`. |
| `stage_reached` | The furthest of `prelude`, `explore` and `final` the session entered, `""` when it entered none; never `close`. |
| `baseline` | The root's recorded baseline as `output_throughput` and `perf`; no other key. |
| `final` | `output_throughput`, `perf`, `gain_pct` and `graded_on`: FINAL's reproduced value of the commit it chose, on the session's metric alone. A session graded on the output axis has it under `output_throughput`, every `perf` axis null; any other, an AgentX session included, has a null `output_throughput` and the value under `perf` on the axis `graded_on` names. Every figure is null when FINAL chose nothing. |

Every `output_throughput` is the whole-server output throughput, not a per-GPU
figure. `perf` carries every graded axis, each an explicit `null` where
nothing measured it: absent would be indistinguishable from an axis the
framework failed to report, and zero reads as "measured, and it was zero". The
set is `common/perf_metric.py:GRADED_AXIS_KEYS`:

* the objective and its guards — `e2e_norm_intvty_p50`,
  `e2e_norm_intvty_p90`, `total_throughput`, `output_tput_per_gpu`; the
  decode-speed guard, `1000 / tpot_p50_ms`, is published as the `tpot_p50_ms`
  below;
* the comparability inputs a candidate/anchor pair is refused on —
  `duration_seconds`, `request_error_rate`;
* the latency detail — `ttft_p50_ms`, `ttft_p90_ms`, `tpot_p50_ms`,
  `tpot_p90_ms`;
* reported for continuity — `input_throughput`.

---

## The other sections

- `baseline`: the root's recorded values, their dispersion and the thresholds.
- `lineage`: every commit and branch, with when each was made, opened or
  stopped, and a commit's recipe digest when its writer named it.
- `branches` and `committed`: each branch's progress, and each commit with its
  gain over its parent and its merge state. A commit's ancestry is a graph, not
  one linear stack of adopted changes.
- `spend` and `card_holds`: the tests' GPU hours, the card hours leases held
  outside the tests and the LLM dollars; and each lease of cards outside the
  tests (an autonomous branch's, a dev sandbox's or a tool job's), with when its
  cards went back and the card hours it held, totalled by the branch charged and
  by kind.
- `tests`: every test record: request, result with its attempts and GPU time,
  judgement, conclusion, commit and times.
- `measurement_nodes`: per node, GPU model, backend and image, the tests run
  there, their GPU time and failed attempts. `environment_changes`: where a
  node's image, GPU model, power cap or partition mode moved between its
  results. `builds`: by branch and component, the native builds the tests paid
  for, with their build seconds, and those they reused, and the session's totals.
- `agent_manifests`: by autonomous branch, the manifest of the third-party agent
  that drove it, credentials dropped.
- `close`: the commit FINAL chose and its recipe (`final`: `commit_id`,
  `recipe_digest`, `recipe`), how the scheduler chose it (`selection`), the
  Recipe KB write-back (`kb_write_back`: `status`, `reason`, `canonical_id`,
  `session_id`, `primary_metric` and `primary_value`), and, when CLOSE ran them,
  its knowledge steps (`knowledge`), merges (`merges`) and the branches whose
  lead over integration was stranded (`stranded`).

The file has no `timeline`, no close-sequence `steps` and no per-stage events:
the branches run concurrently, so there is no single sequence of stages, and
`MB-report.json` records how CLOSE ended.

---

## Stability guarantee

The Hyperloom team commits to the following compatibility guarantees.

1. Never removing or renaming a documented field without a new
   `schema_version`.
2. Never fabricating values for fields the runtime did not
   actually measure. Missing → null / `[]` / `{}`.
3. Adding new optional fields freely. Consumers must tolerate
   unknown keys.

Consumers can rely on these guarantees for production indexing and
alerting.

## Related topics

Use the following resources for related reference information.

* [Hyperloom self-hosting and operations guide](operations.md): Retention recommendations.
* [`src/hyperloom/blackboard/knowledge/breakdown.py`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/blackboard/knowledge/breakdown.py): source of truth of the file.
