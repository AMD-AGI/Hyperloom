---
myst:
    html_meta:
        "description": "Multi-node and prefill-decode cluster hand-off variables for Hyperloom: topology hand-off file, service URL, SSH keys, pod IPs, and Ray Dashboard connection details."
        "keywords": "Hyperloom, environment variables, multi-node, prefill-decode, TOPOLOGY_HANDOFF_FILE, HYPERLOOM_MN_EXT_SERVICE_URL, HYPERLOOM_MN_EXT_SSH_KEY, infera, rayjob"
---
# Hyperloom multi-node prefill-decode

Use CLI flags for multi-node topology and prefill-decode configuration:

`--nodes`, `--mn-backend`, `--gpus-per-node`, `--tp`, `--ep`,
`--pd-mode`, `--pd-prefill-nodes`, `--pd-decode-nodes`, `--pd-prefill-tp`,
`--pd-decode-tp`, `--pd-transfer-backend`, and `--pd-ib-device`.

`optimize` never creates or releases a multi-node cluster. The provisioning
platform (for example, Primus-Claw) creates the RayJob or InferaDeployment and hands it
over through the variables below; without a hand-off `--nodes >= 2` exits 2.

## Cluster hand-off variables

`TOPOLOGY_HANDOFF_FILE` is read first. The file carries `backend` (`rayjob` or
`infera`), `nodes`, `gpus_per_node`, `service_url`, and the block of that
backend: `ray` (`head_ip`, `dashboard_token_file`) or `infera` (`ssh_key_file`,
`ssh_port_base`, `known_hosts_file`, `prefill_ips`, `decode_ips`, `worker_ips`,
`router_ips`).
Credentials are file paths; the Ray Dashboard token is read from its file. A set
variable naming a file that is unreadable, not valid JSON, of an unsupported
schema major, or missing a required field is an error that names the file and
the problem; Hyperloom does not fall back to the legacy variables. If legacy
variables are also set and differ from the file, the file wins and a warning
names the differing fields. The exceptions are `--nodes`, `--gpus-per-node` and
`--mn-backend`: a launch flag always wins over the file, so a `--nodes 1` run is
single-node and a `--nodes 3` run is stored as three nodes whatever the file says.

Without `TOPOLOGY_HANDOFF_FILE`, `HYPERLOOM_MN_EXT_SERVICE_URL` is the only variable
that tells the optimizer a cluster is ready; the rest describe how to reach it.

| Variable | Backend | Required | Description |
|----------|---------|----------|-------------|
| `TOPOLOGY_HANDOFF_FILE` | both | No | Path to a TopologyHandoff v1 JSON file (`"schema": "topology-handoff/v1"`) the platform wrote. When set (non-empty) it is the hand-off and the `HYPERLOOM_MN_EXT_*` and `INFERENCE_OPTIMIZER_MN_BACKEND` variables are not read for the fields it carries. The launch flags win over it: `--mn-backend` over `backend`, `--gpus-per-node` over `gpus_per_node`, and `--nodes` over `nodes` (`optimize` exports `INFERENCE_OPTIMIZER_NODES` and `INFERENCE_OPTIMIZER_GPUS_PER_NODE` from the flags, and a value set there is never replaced by the file's); the file fills in `backend` and `gpus_per_node` when their flag is omitted. When unset, the variables below apply unchanged. |
| `HYPERLOOM_MN_NODE_LIST` | atomesh, sglangrouter, infera | atomesh and sglangrouter | JSON node list the platform hands over: the framework, model, service URL, router, each role's hosts, GPUs per node and SSH access. See [Multi-node](../multi-node.md). |
| `HYPERLOOM_MN_EXT_SERVICE_URL` | both | yes | Benchmark frontend URL (`http(s)://…`; infera frontend typically `:8000`). Its presence triggers external mode. |
| `HYPERLOOM_MN_EXT_SSH_KEY` | infera | yes | Private SSH key already authorized on the pods (the platform installs the public half at create time). |
| `HYPERLOOM_MN_EXT_PREFILL_IPS` / `_DECODE_IPS` | infera | PD | Prefill / decode pod IPs (comma-separated) for PD-disaggregated runs. |
| `HYPERLOOM_MN_EXT_WORKER_IPS` | infera | aggregated | Worker pod IPs (comma-separated) for aggregated (non-PD) runs. At least one of `_PREFILL_IPS` / `_DECODE_IPS` / `_WORKER_IPS` is required. |
| `HYPERLOOM_MN_EXT_ROUTER_IPS` | infera | No | Frontend pod IPs (comma-separated). Each restart starts `python3 -m infera.server` on them unless it already runs, and fails when it does not listen within 120 s; SSH port offset `+20`. |
| `HYPERLOOM_MN_EXT_SSH_PORT` | infera | No (default `2233`) | SSH base port; decode role is offset `+10`. |
| `HYPERLOOM_MN_EXT_SSH_KNOWN_HOSTS` | infera | No | `known_hosts` path; else a relaxed host-key check is used. |
| `HYPERLOOM_MN_EXT_HEAD_IP` | rayjob | No (recommended) | Ray head IP (Dashboard `:8265`, GCS `:6379`). Enables per-round restarts; omit for benchmark-only. |
| `HYPERLOOM_MN_EXT_RAY_DASHBOARD_TOKEN` | rayjob | No | Ray Dashboard auth token, only if the dashboard is authenticated. |

Infera external mode requires `HYPERLOOM_MN_EXT_SSH_KEY` plus at least one
`*_IPS` list, or the run fails fast at startup. RayJob external mode ignores
the SSH / IP vars and uses `HYPERLOOM_MN_EXT_HEAD_IP` for restarts.

## Restart and health settings

Each multi-node restart reads these; a set value that is not an integer fails
the restart naming it. The defaults suit a cold cluster; raise a wait when a
slow boot is the only problem.

| Variable | Default | Description |
|----------|---------|-------------|
| `HYPERLOOM_MN_HEALTH_WAIT_AITER_S` | `1800` | Worker `/health` wait, in seconds, used instead of `HYPERLOOM_MN_HEALTH_WAIT_S` when the launch uses aiter kernels (cold JIT), unless that variable is set. |
| `HYPERLOOM_MN_WORKER_WEDGE_GRACE_S` | `420` | Seconds after which a worker whose log shows a wedged detokenizer (weights loaded, `/health` never up) fails the restart early. |
| `HYPERLOOM_MN_WORKER_WEDGE_FASTFAIL` | `1` (on) | `0` turns off both early failures (wedge and startup crash), so a pending worker waits out the full health timeout. |
| `HYPERLOOM_MN_WORKER_CRASH_GRACE_S` | `45` | Seconds after which a worker whose log shows a startup crash fails the restart early. |
| `HYPERLOOM_MN_COMPLETION_PROBE_COUNT` | `2` | Consecutive `/v1/completions` probes that must succeed before the cluster counts as serving. |
| `HYPERLOOM_MN_COMPLETION_PROBE_TOKENS` | `8` | `max_tokens` each readiness probe requests. |
| `HYPERLOOM_MN_COMPLETION_PROBE_MIN_TOKENS` | `2` | Fewest generated tokens that count a probe as served. |
| `HYPERLOOM_MN_COMPLETIONS_GRACE_S` | `480` | Seconds after `/v1/models` answers within which completions must start serving, or the restart fails. |
| `HYPERLOOM_MN_PUBLISHED_READY_S` | `300` | RayJob: seconds to wait for the published `service_url` to answer `/health` after the reachable address does; `0` or less skips that gate. |
| `HYPERLOOM_MN_PUBLISHED_READY_OK_STREAK` | `2` | Consecutive `200` answers that gate needs (at least `1`). |
| `HYPERLOOM_MN_PUBLISHED_DNS_SKIP_AFTER` | `6` | Consecutive name-resolution failures of the published host after which that gate is skipped (at least `1`). |
| `HYPERLOOM_MN_RESTART_RECLAIM_RETRY` | `1` (on) | When a restart fails, kill the remote inference processes to reclaim VRAM and retry once as a full restart; `0` fails at once. |
