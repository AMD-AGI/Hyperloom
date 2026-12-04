---
myst:
    html_meta:
        "description": "Reference for Hyperloom operator scripts: dump_session_breakdown and event_counts. Use these utilities to inspect and export session data."
        "keywords": "Hyperloom, operator scripts, session breakdown, event counts, LLM inference, AMD GPU, ROCm, debugging, observability, operator tools"
---
# Hyperloom operator scripts

A short reference for the operator-facing scripts under
`src/hyperloom/inference_optimizer/tools/`. These are not part of the agent loop —
they are utilities you run by hand against a finished or in-progress
session directory.

When no explicit `--session-dir` is given, scripts resolve the active session in
two steps: `INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR` when set, otherwise the
workspace root (`USER_DATA_PATH`, falling back to `/workspace/hyperloom`). This
does not auto-discover the latest `$USER_DATA_PATH/<model>/<ts>/` per-session
subdir — under the per-model timestamp layout, pass `--session-dir` explicitly
(or rely on `INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR`, which the CLI sets during
a run). See [Hyperloom authentication and credentials](authentication.md).

---

## `dump_session_breakdown.py`

Produce a `session_breakdown.json` from a session directory. Same
builder as the live Coordinator `session_breakdown` action and the
`cli.py` finally-block safety net.

Use this when:

* You want to (re)produce the breakdown for a historical session on a shared
  filesystem.
* A live session crashed before reaching the closing phase and you
  want the partial breakdown anyway.
* You need to bulk-export breakdowns for downstream indexing.

### Usage

Use these commands to produce a session breakdown.

```bash
# Live session in the current sandbox (USER_DATA_PATH or /workspace/hyperloom)
python -m hyperloom session breakdown

# Historical session on a shared filesystem
python -m hyperloom session breakdown \
    --session-dir /shared/hyperloom-sessions/<user>/<sid>

# Override output path (don't touch session_dir)
python -m hyperloom session breakdown \
    --session-dir <SD> --output /tmp/breakdown-<sid>.json

# Bulk historical
for d in /shared/hyperloom-sessions/*/*; do
    [ -d "$d" ] || continue
    python -m hyperloom session breakdown \
        --session-dir "$d" > /dev/null
done
```

The default output path is `<session_dir>/session_breakdown.json`
(overwrites if present; the file is rebuilt deterministically from raw
artifacts).

A `--session-dir` that holds neither the `state.json` nor the `manifest.json`
of a `hyperloom optimize` session is handed, options as given, to
`hyperloom-multibranch rebuild-reports`, which rebuilds the breakdown and the
report of a multi-branch session from its directory and refuses any other
directory with exit code 2. There the default output is
`<session_dir>/MB-reports/session_breakdown.json`, `--output` writes the
breakdown alone, and a session whose CLOSE already wrote a breakdown is
rebuilt only with `--output`. See
[Rebuilding the reports of a killed session](../how-to/run-multibranch.md#rebuilding-the-reports-of-a-killed-session).
The command fails with exit code 2 when `hyperloom-multibranch` is not
installed.

### Output

`session_breakdown.json` conforming to
[`session_breakdown.json` integration in Hyperloom](session-breakdown.md).
The script exits 0 on success, prints a one-line summary, and writes
collector warnings to the `warnings[]` field rather than failing.

---

## `event_counts.py`

Print recent action / proposal / kernel counts from a session's
`coordinator.db`.

Use this when:

* You want a quick "is this session making progress?" check without
  reading logs.
* You are debugging an apparent stall and want to see what kind of
  events are landing.

### Usage

Use the following commands to print event counts for a session.

```bash
python -m hyperloom session events            # default session_dir
python -m hyperloom session events /path/to/session
```

Reads at most the last 500 events from
`$SESSION_DIR/storage/coordinator.db` and emits a JSON object of
`{category: count}`. Exit code 2 if the database (DB) is missing.

### Example output

The script emits a JSON object of event categories and counts.

```json
{
  "delegated:kernel_optimization:succeeded": 7,
  "delegated:tracelens_analysis:succeeded": 1,
  "kernel_request:kernel_optimization": 7,
  "kernel_request:tracelens_analysis": 1,
  "kernel_response:kernel_optimization:KEEP": 3,
  "kernel_response:kernel_optimization:NEEDS_REVIEW": 4,
  "proposal:explore": 12,
  "proposal:specialist": 4,
  "proposal:kernel_opt": 5
}
```

A long run with healthy progress has roughly proportional
`proposal:*` and `delegated:*:succeeded` counts. A stuck run typically
shows many `kernel_request:*` and few `kernel_response:*`.

---

## Additional operator tools

The same tools package also contains smaller utilities that are useful during
incident response or launch validation:

* `backfill_langfuse.py`: replay one finished session's `reports/trace/` into
  Langfuse after the fact:
  `python -m hyperloom session backfill --session-dir <SD> [--dry-run]`.
* `preflight_optimizer.py`: launcher-side local preflight for stale serving
  processes, torch/ROCm device visibility, GPU VRAM occupancy (exits non-zero
  when any card exceeds 1% of its total capacity), and model path existence:
  `python -m hyperloom check MODEL_PATH`.
  A non-zero exit must abort the launch.
* `read_optimizer_state.py`: concise `state.json` / lifecycle summary:
  `python -m hyperloom session state SESSION_DIR`.
* `recover`: explicit offline artifact recovery without restarting the
  optimization loop:
  `python -m hyperloom recover --session-dir <SD>`.
  With `--confirm-scope-gone OWNER_SCOPE --confirmation-reason TEXT` (or
  `--confirm-stopped TASK_ID` for a blocked task that names no owner scope)
  it
  instead records a cleanup confirmation so a refused resume can proceed;
  see [Disaster recovery](operations.md#scenario-a-pod-was-oom-killed-mid-session).
  To keep optimizing instead, inspect the failed run and explicitly use
  `optimize --resume-from <SD>`.

---

## Related topics

Use these resources for related reference information:

* [`session_breakdown.json` integration in Hyperloom](session-breakdown.md): The schema produced by `dump_session_breakdown.py`.
* [Hyperloom self-hosting and operations guide](operations.md): Retention recommendations, including which scripts' outputs to back up long-term.
* [Troubleshooting Hyperloom](troubleshooting.md): Symptoms vs which script to reach for first.
