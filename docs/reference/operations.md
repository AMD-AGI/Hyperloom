---
myst:
    html_meta:
        "description": "Operations guide for self-hosted Hyperloom. Covers Kubernetes sizing, USER_DATA_PATH backup, LLM gateway credential checks, observability, disaster recovery, and capacity planning."
        "keywords": "Hyperloom, self-hosting, operations, Kubernetes, USER_DATA_PATH, backup, LLM gateway, observability, disaster recovery, AMD GPU, ROCm, capacity planning"
---
# Hyperloom self-hosting and operations guide

This topic covers Kubernetes sizing, `USER_DATA_PATH` backup and
retention, LLM gateway credential checks, log/metrics surface, and a
disaster-recovery runbook.

```{note}
This topic is intended for Site reliability and platform engineers self-hosting
Hyperloom on their own AMD GPU infrastructure (Kubernetes, bare metal, or a managed platform as a service (PaaS)). For the hosted Primus-Claw experience AMD owns operations; this document does not apply.
```

For application-level configuration see
[Environment variables](environment-variables.md); for
credential setup see [Hyperloom authentication and credentials](authentication.md); for
recurring symptoms see [Troubleshooting Hyperloom](troubleshooting.md).

```{note}
Shell paths on this page follow the recommended `pip install --target .` layout.
In a source checkout, replace the `hyperloom/` prefix with `src/hyperloom/`.
The command blocks assume `REPO_ROOT` points at that workspace. No installer
exports it for you, so run `export REPO_ROOT="$(pwd -P)"` from the workspace
first — it does not survive a new shell.
```

---

## Sizing and resource requirements

The following resource requirements apply to a single session.

### Per-session sandbox

A single Hyperloom session is a long-running Python process, the
scheduler, that drives one specialist agent per open branch; the heavy
GPU work happens in the inference servers its tests start (sglang or
vllm), each in a sandbox of its own on the session's cards.

| Component                          | CPU       | RAM       | GPU                                       | Disk                                                                                       |
|------------------------------------|-----------|-----------|-------------------------------------------|--------------------------------------------------------------------------------------------|
| Scheduler and specialists          | 4 cores   | 16 GiB    | none                                      | minimal                                                                                    |
| Inference server (sglang or vllm)  | 16 cores  | 128 GiB   | 1–8 × MI300X, MI325X, or MI355X (matches TP)| weights + KV cache; depends on model                                                      |

Minimum viable node: one AMD GPU (MI300X, MI325X, or MI355X) with
≥ 256 GiB system RAM, 32 cores, and 500 GB local fast disk for the
session directory and its tests' output.

### Storage for `USER_DATA_PATH`

Each session lives under a per-model directory named by its start time and
a random id:

```text
$USER_DATA_PATH/<model_basename>/MB-<YYYYMMDDTHHMMSSZ>-<id>/
```

Commands below use `$SESSION_DIR` for that concrete session directory.

| Session length            | Retention recommendation                |
|---------------------------|-----------------------------------------|
| A few hours               | 30 days (then archive `MB-reports/` only) |
| 24 hours                  | 14 days (then archive selectively)      |
| Multi-day                 | 7 days (move artifacts to cold storage) |

The largest contributors are:

* `$SESSION_DIR/MB-toolbox/tests/<request_id>/attempt-<n>/`, the output of
  every test (server and client logs, `report.json`, profile traces).
* `$SESSION_DIR/MB-branches/<branch>/`, each branch's worktree and its
  specialist's session.
* `$SESSION_DIR/MB-repo/` and `$SESSION_DIR/MB-blobs/`, the experiment
  repository and the patch and kernel files its recipes name.

If you only need long-term observability, the files you must preserve
are `MB-reports/session_breakdown.json` and `MB-reports/MB-report.json`.

When `USER_DATA_PATH` must stay on a cluster-wide shared mount, keep session
directories there but, for Codex SDK turns, set `HYPERLOOM_RUNTIME_DIR` to a
private node-local directory outside source checkouts (installers often default
it to `$USER_DATA_PATH/runtime`, which follows the shared mount). See
[Codex SDK turns stall](troubleshooting.md#codex-sdk-turns-stall).

---

## Kubernetes layout

Hyperloom does not ship its own Helm chart. Recommended layout for
self-hosters:

```
namespace: hyperloom
├── Job: hyperloom-session-<session_id>   # one per session
│   └── Pod: session                      # hyperloom run: the scheduler, its specialists and its tests
├── PersistentVolumeClaim: user-data       # mounted at /workspace/hyperloom
├── Secret: hyperloom-creds                # OPENAI_API_KEY
└── ConfigMap: hyperloom-env               # path env, KB env, observability env
```

Notes:

* The specialists and every test's server run as processes of the
  session's pod. A session does not use Ray and does not require Ray's
  Kubernetes operator.
* Pin the pod to a single node with `nodeSelector` matching your AMD
  GPU labels; the session measures on the cards visible in the pod.
* Mount `USER_DATA_PATH` on a fast local SSD or NVMe (RWO). Network
  storage (NFS, WekaFS) works but adds latency to the blackboard's reads and writes.
  If session outputs must use shared storage and Codex SDK turns are enabled,
  also provide node-local disk for `HYPERLOOM_RUNTIME_DIR` (see
  [Storage for `USER_DATA_PATH`](#storage-for-user_data_path)).
  (`RWO` = ReadWriteOnce, a persistent volume (PV) access mode.)
* LLM calls go directly to the configured upstream gateway; no in-pod
  auth-proxy Service or NetworkPolicy is required.

### Lifecycle

The following table describes the key lifecycle events for a Hyperloom session.

| Phase           | Trigger                                            | Action                                                  |
|-----------------|----------------------------------------------------|---------------------------------------------------------|
| Session start   | API call / Job creation                            | `hyperloom run` creates `$SESSION_DIR`, prints the launch line and writes `MB-manifest.json`. |
| Progress        | While the session runs                             | The scheduler appends to `MB-logs/MB-scheduler.log` and `MB-scheduling/MB-decisions.jsonl`. |
| Session end     | `time_exhausted` / `gpu_hours_exhausted` / `llm_budget_exhausted` / `judge_stopped` / a stop signal | CLOSE writes `MB-reports/MB-report.json`, `MB-report.md` and `session_breakdown.json`; exit 0 when the session ran its course, 1 otherwise. |
| Crash recovery  | Pod OOM / preemption                               | `hyperloom run --resume "$SESSION_DIR"` continues a session that stopped before FINAL; `hyperloom final-only "$SESSION_DIR"` finishes it ([Scenario A](#scenario-a-pod-was-oom-killed-mid-session)). |

---

## Backup and retention

The following guidelines cover what to back up and for how long.

### What to back up

Back up the following artifacts from each session.

| Artifact                                | Source path                                                       | Retention                                                                                                |
|-----------------------------------------|-------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| Session manifest                        | `$SESSION_DIR/MB-manifest.json`                                    | Until the session ends; `run --resume` and `final-only` read it.                                         |
| Session report and breakdown            | `$SESSION_DIR/MB-reports/`<br>`MB-report.json`, `session_breakdown.json` | Permanent. The record downstream dashboards and notebooks read.                                    |
| Local knowledge root                    | `${KNOWLEDGE_LOCAL_ROOT:-$USER_DATA_PATH/knowledge}` | Permanent: its `multibranch` sub-directory is the local Recipe KB. Backup before cleanup of `USER_DATA_PATH`. |
| RSI archive                             | `$HYPERLOOM_RSI_ARCHIVE`, else `$USER_DATA_PATH/rsi-archive`       | Permanent: the search trees later sessions learn from.                                                   |
| Test output                             | `$SESSION_DIR/MB-toolbox/tests/`                                   | 7–14 days. Cold-archive only if you need full reproducibility.                                           |

### Suggested cron

Use the following cron jobs to automate session backup and cleanup.

```bash
# Daily: ship each session's MB-reports + KB to S3
find "$USER_DATA_PATH" -mindepth 3 -maxdepth 3 -type d -name MB-reports -mtime -1 \
  -exec sh -c 'aws s3 sync "$1" "s3://my-bucket/hyperloom/sessions/$(basename "$(dirname "$1")")/"' _ {} \;
KB_ROOT="${KNOWLEDGE_LOCAL_ROOT:-${USER_DATA_PATH:-$HOME/.cache/hyperloom}/knowledge}"
aws s3 sync "$KB_ROOT" s3://my-bucket/hyperloom/knowledge/

# Weekly: prune session dirs older than 14 days
find "$USER_DATA_PATH" -mindepth 2 -maxdepth 2 -type d -name 'MB-20??????T??????Z-*' -mtime +14 -exec rm -rf {} \;
```

---

## LLM gateway credential checks

The specialists, the judge and KernelForge call the configured upstream
gateway directly using the aliases generated by preflight and the kernel-agent installer.

Operational checks:

```bash
test -n "${OPENAI_API_KEY:-${ANTHROPIC_API_KEY:-${ANTHROPIC_AUTH_TOKEN:-}}}"
test -n "${OPENAI_BASE_URL:-${ANTHROPIC_BASE_URL:-}}"
bash "$REPO_ROOT/hyperloom/host_setup/assets/install.sh" --check-only
```

Child processes inherit the gateway settings prepared by preflight; keep
operator-facing gateway configuration in `OPENAI_API_KEY` / `OPENAI_BASE_URL`
or the split Anthropic/OpenAI credentials.

---

## Host readiness check

Before a launcher starts a session, `hyperloom check MODEL_PATH` checks the
host: running or leftover Hyperloom sessions and serving processes, torch/ROCm
device visibility, GPU VRAM occupancy (it exits non-zero when the kernel lists a
process with more than 1 GiB on any card; where that cannot be read, when a card
uses more than 1% of its total capacity and more than 1 GiB), and that the model
path exists. A non-zero exit must abort the launch.

---

## Launcher contract

Launchers can rely on these outputs of `hyperloom run`, `hyperloom run --resume`, `hyperloom final-only` and
`hyperloom conc-sweep`. The guide's
[Launcher contract](../how-to/run-multibranch.md#launcher-contract) has every key and when it is printed.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | The session ran its course, a spent budget included |
| 1 | The session failed or was stopped, or the environment kept it from starting |
| 2 | A usage error |
| 3 | Another process holds the session: a lock file `MB-final-only.lock`, or a process the session recorded that still runs |

### Launch line

Once the session directory exists, stdout carries the directory on a line of its own, then one line

```text
HYPERLOOM_LAUNCH event=launch pid=... session_dir=... session_id=... run_log=... manifest=... gpu_type=... framework=... model=...
```

with shell-quoted values, and `--launch-info-file PATH` writes the same keys as JSON. `manifest` names
`MB-manifest.json`, which a new session writes a moment after the line is printed, `run_log` names the scheduler's
log `MB-logs/MB-scheduler.log`, and `session_id` is the name of the session directory. The line says where the
session is, not how it went: read `stop_reason` from `MB-reports/MB-report.json`; a session with no report whose
`pid` is gone was killed.

`hyperloom enablement` prints the line too, with `manifest` naming the `handover/verdict.json` its run ends with and
exit code 3 for a held `--out` directory.

---

## Observability

Hyperloom does not ship a metrics endpoint of its own; observability
is JSONL-on-disk + (optional) downstream collectors, plus the read-only
[Inspector](#inspector) web view for a live or finished session.

| Signal                         | File / location                                                                  | Format          |
|--------------------------------|----------------------------------------------------------------------------------|-----------------|
| Scheduler log                  | `$SESSION_DIR/MB-logs/MB-scheduler.log`                                          | text            |
| Scheduling decisions           | `$SESSION_DIR/MB-scheduling/MB-decisions.jsonl`                                  | JSONL, append   |
| Judge calls                    | `$SESSION_DIR/MB-scheduling/MB-judge.jsonl`                                      | JSONL, append   |
| Merge attempts                 | `$SESSION_DIR/MB-integration/MB-merges.jsonl`                                    | JSONL, append   |
| Session report (final)         | `$SESSION_DIR/MB-reports/MB-report.json`                                         | JSON, snapshot  |
| Session breakdown (final)      | `$SESSION_DIR/MB-reports/session_breakdown.json`                                 | JSON, snapshot  |
| Test output, server logs       | `$SESSION_DIR/MB-toolbox/tests/<request_id>/attempt-<n>/`                        | text            |

Recommended pipeline: `vector` / `fluentbit` tailing the JSONL files
and forwarding to your observability stack of choice (Datadog, Loki,
Elastic, …). `session_breakdown.json` is the highest-signal artefact —
ingest it whole on session end.

### Inspector

The Inspector is a read-only web view of a live or finished `hyperloom run` session: the run's facts, every test with
its state, the scheduler's decisions as they are recorded, the judge's calls, every artifact with a diff, and replay.
It only reads files and needs no GPU, so it is safe next to a running session. With `--narrate` an LLM, the one the run
asks, summarizes the session and explains a test, branch, commit, decision or judge call; without it the Inspector
calls no LLM and writes nothing:

```bash
hyperloom inspect --session-dir "$SESSION_DIR"
```

How to run it (in a pod too) and what it shows is in the [Inspector](../inspector/README.md) reference.

---

## Disaster recovery

### Scenario A: pod was OOM-killed mid-session

1. Locate the affected session directory, from the launch line or the
   `--launch-info-file` JSON, and verify the PV is intact:
   `ls "$SESSION_DIR/MB-manifest.json"`.
2. Confirm the old session process is gone. A session that ran in a pod
   that no longer exists records processes of another environment, which
   do not keep it busy; a lock file `MB-final-only.lock` whose pid is gone
   is deleted by hand.
3. Continue the session, which runs EXPLORE again on the integration head,
   then FINAL and CLOSE:
   ```bash
   hyperloom run --resume "$SESSION_DIR" --extend-hours 2
   ```
   Without `--extend-hours` the session has only the time it had left when
   it stopped. Or finish it now, FINAL and CLOSE alone:
   ```bash
   hyperloom final-only "$SESSION_DIR"
   ```

There is no automatic supervision or resume. Inspect the failure before
relaunching. A resume is refused (exit 2, nothing changed) when the session
already chose in FINAL, failed in PRELUDE or was written by another release;
the refusals and what a resume continues are under
[Resuming a stopped session](../how-to/run-multibranch.md#resuming-a-stopped-session).
A session whose `MB-reports/MB-report.json` exists has closed: nothing is left
to recover.

### Scenario B: PV lost or corrupted

1. The session is unrecoverable. Start a new one with
   `hyperloom run --model …`.
2. KB is unaffected if `KNOWLEDGE_LOCAL_ROOT` lives on a different
   volume (recommended). The next run gets the same local recipe store.

### Scenario C: Gateway 401 after credential or config drift

1. Confirm the pod has a current key and base URL (`OPENAI_API_KEY` /
   `OPENAI_BASE_URL`, or split Anthropic/OpenAI credentials).
2. Re-run `bash "$REPO_ROOT/hyperloom/host_setup/assets/install.sh" --check-only`
   and then without `--check-only` if it reports missing aliases.
3. Inspect `~/.claude/config.json`; `customApiUrl` must point at the upstream
   gateway.

### Scenario D: Local KB store corrupted

1. Move the selected local KB root aside before starting a new run:
   ```bash
   KB_ROOT="${KNOWLEDGE_LOCAL_ROOT:-${USER_DATA_PATH:-$HOME/.cache/hyperloom}/knowledge}"
   mv "$KB_ROOT" "$KB_ROOT.corrupt.$(date -u +%Y%m%dT%H%M%SZ)"
   ```
2. Start the next session with the same `KNOWLEDGE_LOCAL_ROOT` (or default),
   which makes the local Recipe KB's directory again when it starts.

---

## Upgrading

See [Upgrade Hyperloom version](upgrade.md) for per-version migration steps.
The summary policy: `USER_DATA_PATH` is forward-compatible across
patch releases, except that a session is resumed only by the release that
wrote it; minor releases might add new fields to
`session_breakdown.json` (backwards-compatible) without bumping
`schema_version`.

---

## Capacity planning checklist

Before going to production with self-hosted Hyperloom, ensure:

- AMD GPU pool sized to your concurrent-session count (1 session
  = 1–8 GPUs depending on workload TP).
- `USER_DATA_PATH` PV ≥ 200 GB per active session, ideally local
  NVMe.
- `KNOWLEDGE_LOCAL_ROOT` (or the default `$USER_DATA_PATH/knowledge`) on persistent
  storage with daily backup.
- `OPENAI_API_KEY` rotation runbook (key is long-lived; rotation
  requires only re-export + `install.sh` re-run).
- LLM gateway credential and endpoint check in the session startup probe.
- Daily ship of `MB-reports/` to long-term storage.
- Weekly prune of `USER_DATA_PATH` for completed sessions
  > 14 days old.
- Pager rotation for "session exit code ≠ 0".
