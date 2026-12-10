---
name: session_breakdown
description: |
  Build a single self-contained `session_breakdown.json` capturing every
  fact a dashboard needs about one hyperloom optimization session. Use
  when the user mentions session-breakdown, kernel attribution,
  a stats/reporting service, capability summary, or wants to surface hyperloom
  data to an external consumer (a results/stats service, notebook, dashboard).
globs:
  - "**/breakdown/**"
  - "**/session_breakdown*"
  - "**/dump_session_breakdown*"
---

# Session Breakdown Skill

## What it produces

A single JSON file: **`<session_dir>/session_breakdown.json`**.

- Schema:   `hyperloom.session_breakdown.v6.1` (hardcoded; see `SCHEMA_VERSION_V6` in `session/sbd_v6.py`).
- Producer: `src/hyperloom/inference_optimizer/breakdown/exporter.py`
- Filename: `BREAKDOWN_FILENAME` (= `session_breakdown.json`)

Beyond the envelope (`schema_version` / `exported_at_utc` / `exporter_version`), the JSON
carries the sections below. This is the subset most consumers use, not the full set —
`breakdown/exporter.py` (the `breakdown = {...}` literal) and `breakdown/schema.py` (with `schema_framework.py`, `schema_kernel.py` and `schema_phase.py`) are
authoritative.

| Section             | What it carries                                                                                          |
|---------------------|----------------------------------------------------------------------------------------------------------|
| `schema_version`    | The wire contract. Gate features on the **major** version, not the exact string.                         |
| `exported_at_utc`   | When this export was built.                                                                              |
| `exporter_version`  | Which exporter built it.                                                                                 |
| `metadata`          | Session identity, launch configuration, `grading` -- the mode marker the session started in, not the axis promotions were decided on (`outcome.validation.graded_on`) -- component versions, and `warnings`, how the export itself went, reported once and only here. |
| `outcome`           | Terminal status, stage reached, stop reason, the `baseline` and `final` measured results with the graded axes each reported, the `validation` that reconciles the stack's parts against its total on one axis, named by `graded_on`, and `variants`, the framework phase's bench runs counted by how each ended. |
| `timeline`          | The run itself: one event per stage, oldest first, each carrying its span, status, and an `ext` block of what that kind of stage records. The timeline's source events live under `reports/sbd_v6/timeline/`. |
| `close`             | What the session settled at close: the steps the sequencer ran and the artifacts it published. |

## Who reads it

- **A downstream stats/reporting service** — primary consumer. Replaces the
  MAE-synthesized `raw_report` / `fact_sheet`. Recommended read order:
  prefer `session_breakdown.json` if present, fall back to legacy MAE
  output otherwise.
- **Offline / notebook analysis** — single file, easy to load, no DB
  needed.

## When to refresh (LLM Orchestrator decision tree)

The Coordinator's `cli.py` finally block writes `session_breakdown.json`
unconditionally at end-of-session — that's the safety net. But you
should ALSO refresh it eagerly when downstream dashboards may be
watching this session live:

1. **Always** at end-of-session (handled by `cli.py finally` — you do not need to dispatch this).
2. After every KEEP'd explore, specialist, framework, or kernel result
   whose benchmark changed the final stack.
3. After a successful sweep when a live dashboard is observing this session.
4. **Never** mid-action — collectors expect a coherent state snapshot.

Dispatch action `session_breakdown` — a single 1-minute action, no inputs
required.

## How to invoke

### LLM-driven (Coordinator action)

```yaml
# Issue an action intent like any other action
{ "action": "session_breakdown", "params": {} }
```

### Code-driven (Python import)

```python
from hyperloom.inference_optimizer.breakdown import build, write_breakdown_json

# Just compute the dict (no side effects)
breakdown = build("/workspace/hyperloom")

# Compute + atomically write to <sd>/session_breakdown.json
out_path = write_breakdown_json("/workspace/hyperloom")
```

### CLI / offline (`hyperloom session breakdown`)

```bash
# Live session in this sandbox
python -m hyperloom session breakdown

# Historical session on a shared filesystem
python -m hyperloom session breakdown \
    --session-dir /shared/hyperloom-sessions/<user>/<sid>

# Override output path (e.g. write to a staging area)
python -m hyperloom session breakdown \
    --session-dir <SD> --output /tmp/breakdown.json
```

### Bulk historical (operator)

```bash
for d in /shared/hyperloom-sessions/*/*; do
    [ -d "$d" ] || continue
    python -m hyperloom session breakdown \
        --session-dir "$d" > /dev/null
done
```

## Field reference (what comes from where)

The collector for each section reads only from the listed sources. All
collectors are pure functions; failure in one section never poisons
another (each becomes a `warnings[]` entry instead). Like the table above,
this reference is partial — `breakdown/exporter.py` is authoritative.

| Section     | Read from                                                                                                       |
|-------------|-----------------------------------------------------------------------------------------------------------------|
| `metadata`  | `manifest.json` + `state.json`, overlaid by the recorder's own `session` / `task_config` / `grading` / `versions` fragments. `grading` is recorded only: the axis is resolved at seed, where the run can still see its own configuration, and re-deriving it here would read the exporting subprocess's environment |
| `outcome`   | The session's stop reason, the timeline's `baseline` and stack events (the baseline and the validation), the close-out's `final_recipe`, and the stage the recorder recorded, derived from `state.json` and the timeline when it recorded none |
| `timeline`  | The event fragments in the spool, closed and assembled per event; orphans left open by a killed phase are closed on first build |
| `close`     | The CLOSE sequencer's own `close` / `close_step` fragments                                                        |

## What is NOT in scope

- **Real-time event streaming** — use `claw_session_events` for that.
- **LLM-based attribution** — every collector is deterministic /
  rule-based. Attribution is `delta_pct` math, not natural language.
- **Schema migration** — consumers MUST check `schema_version` and gate
  features on it, comparing the **major** version (`vN`) rather than the
  exact string: the producer emits `…v6.1` today (see Versioning policy),
  and a later v6 minor revision is still a v6 document.
- **Cross-session aggregation** — one file per session. Use a Jupyter
  notebook or downstream analytics job for fleet views.

## Failure modes

| Symptom                                            | Cause                                                                                            | Mitigation                                                                                |
|----------------------------------------------------|--------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------|
| `warnings: ["state.json missing at <path>"]`       | Session was created (manifest written) but `Coordinator.save()` never ran                        | Sections fall back to manifest-only data.                                                  |
| `warnings: ["manifest.json missing at <path>"]`    | Session was created without the standard cli.py path (rare)                                      | `session.session_id` falls back to `state.session_id`.                                     |

## Versioning policy

- `schema_version` (in `schema.py`) carries the **major** contract
  version; it is bumped ONLY on breaking changes (renamed/removed
  fields, changed semantics), apart from the declared 6.1 changes below.
- New exports carry `hyperloom.session_breakdown.v6.1`. 6.1 changes three
  things inside the 6 major, a declared exception to the major-bump rule: it
  renames one key, removes keys no producer populated (disposition: removed in
  6.1, never populated) or that only carried a constant (`roofline_measured`,
  the baseline action's `convergence`; disposition: removed in 6.1, constant),
  and reports `attributed_gain_pct`,
  `unattributed_gain_pct` and run `empty` as null when unmeasured or not
  provided. `throughput_tok_s_per_gpu` in `outcome.baseline`, `outcome.final`
  and the `baseline` event measurement is now `output_throughput`, and the old key is
  no longer written. Archived 6.0 documents and 1.1.x exports keep the old key,
  so readers must accept both or migrate. Re-exporting a 6.0 session directory
  yields a null `outcome.baseline.output_throughput`, keeps the session's old
  `contract_digest`, and overwrites the archived file at the default output
  path.
- V6 was a breaking
  cutover for the timeline: the actions record their own events as they run,
  so an event's `start_time` is when the work began rather than when its
  artefacts were written, and the KERNEL and BASELINE projections are gone.
  Consumers that sorted around the old collapsed windows need to be rechecked.
- Enablement is reported by its own `timeline` event, with one row per
  authoring round and one per revalidation window; early 6.0 exports carried
  a top-level `enablement` block with `rounds[]` in its place, which no later
  export writes. The event is runtime observability that a session which ran
  no enablement does not have, so it carries no field a consumer can gate a
  version on; `docs/reference/session-breakdown.md` documents it.
- V5 was the preceding cutover, for optimization results: `optimizations` is
  reshaped, and the `optimization_stack`, `attribution`, `geak_invocations`,
  `forge_invocations`, and `gemm_tuning` projections are gone. Consumers
  MUST match on the `vN` major prefix, never on exact-string equality, and
  archived V2/V3/V4/V5 documents need a migration before a V6 reader sees them.
- Adding optional fields is **never** a breaking change.
- `exporter_version` tracks the exporter implementation independently;
  consumers can ignore it.

## Testing

Each collector has a unit test under `src/hyperloom/inference_optimizer/tests/`
that runs it against a fixture session_dir tree. An end-to-end test calls
`build(...)` on a fully-populated fixture and JSON-schema-validates the
result. Run:

```bash
pytest src/hyperloom/inference_optimizer/tests/ -k breakdown -v
```
