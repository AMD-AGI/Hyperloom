---
name: hyperloom-run
description: Launches and watches a Hyperloom `hyperloom run` session on AMD GPUs -- turns the user's workload into flags, runs the pre-launch checks, starts the session in the background, checks its health, tells when it ended and why, reports the result, and resumes a stopped session or finishes it with final-only. Use when the user asks to run or resume a Hyperloom session, to finish one that stopped, or to read a session's result; the demo skills load it for their launch.
---

# Hyperloom Run

You are the launcher and the watcher. `hyperloom run` does the work: it measures a
baseline (PRELUDE), lets specialists try changes on branches (EXPLORE), validates the
best commit (FINAL), and writes its report (CLOSE). Do not tune anything by hand in
chat. Launch the command, check on it when you are invoked, and report what its files
say.

`hyperloom run` opens one branch unless `--max-branches` says otherwise. It runs the
session in its own process, so the pid it reports is the session's.

## Session layout

```text
$USER_DATA_PATH/                         # the workspace root /hyperloom-setup wrote to .env
├── run-launches/                        # this skill's launch logs, pid and launch-info files
└── <model_basename>/
    └── MB-<UTC>-<id>/                   # the session directory
        ├── MB-manifest.json
        ├── MB-logs/MB-scheduler.log     # the scheduler's own log
        └── MB-reports/
            ├── MB-report.json           # written at CLOSE: how the session ended
            ├── MB-report.md             # the same, for people, with the final selection
            └── conc_sweep_summary.json  # the concurrency sweep after CLOSE
```

Learn the session directory from the launch-info file `--launch-info-file` writes
(`session_dir`), or from the `HYPERLOOM_LAUNCH ... session_dir=...` line on stdout.
Never pick the newest `MB-*` directory: two sessions on one host make that the wrong
one.

## Execution shell

Start every shell with this block, inside the container in `docker` mode. Each tool
call is a new shell, so repeat it. It fills what the shell leaves unset from the
workspace `.env`; a value the shell already exports, an empty one too, wins.

```bash
set -e
export REPO_ROOT="${REPO_ROOT:-$(pwd -P)}"
INSTALL_SH="${REPO_ROOT}/hyperloom/host_setup/assets/install.sh"
if [ ! -f "$INSTALL_SH" ]; then
  INSTALL_SH="${REPO_ROOT}/hyperloom/program/hyperloom/host_setup/assets/install.sh"
fi
. "${INSTALL_SH%/*}/runtime_env.sh"
load_dotenv_no_clobber
export USER_DATA_PATH
```

Do not modify `USER_DATA_PATH`, and never print the values of keys, tokens or custom
headers from `.env`.

In `docker` mode (`HYPERLOOM_RUN_MODE=docker`) start the container as
[Docker container](#docker-container) says. Run setup, install, the host check and the
launch inside it; run the GPU probe below on the docker host. Every `docker exec` that runs a block of this skill passes `-e CLAW_SESSION_ID`:
the container does not inherit it, and it names `RUN_ENV`, the file later blocks find
the session through, and the session's owner.

## Docker container

This section owns the container of every demo. With `HYPERLOOM_RUN_MODE` unset or
`baremetal` there is none: everything runs on this host. With `docker`:

- **Where.** When `.env` names a `HYPERLOOM_DOCKER_TARGET_HOST` other than
  `$(hostname)`, SSH to that host first and run everything below there; never start
  the container on a login host.
- **Which image.** Keep `HYPERLOOM_IMAGE` when it is set. Otherwise ask the user for a
  `vllm` or `sglang` image and set `HYPERLOOM_IMAGE` to one of these, matching the
  cards for SGLang; for ATOM, the `hyperloom-qwen3-14b-fp8-12h` demo's ATOM section
  picks the image. The framework comes from the image: never install one inside the
  container.
  - `vllm`: `docker.io/vllm/vllm-openai-rocm:v0.36.0-rocm101`
  - `sglang` MI300X: `docker.io/lmsysorg/sglang-rocm:v1.0.1-rocm10-mi30x`
  - `sglang` MI355X: `docker.io/lmsysorg/sglang-rocm:v1.0.1-rocm10-mi35x`
- **Before `docker run`** in place of a failed or abandoned run, run the GPU probe of
  [Before every launch](#before-every-launch) on the docker host, and never skip its
  approval step.

Start one long-running container on the docker host, from the workspace:

```bash
export REPO_ROOT="$(pwd -P)"
HOST_CA_BUNDLE=""
for f in "${SSL_CERT_FILE:-}" /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/ca-bundle.pem /etc/ssl/cert.pem; do
  if [ -f "$f" ]; then HOST_CA_BUNDLE="$(readlink -f "$f")"; break; fi
done
docker run -d \
  --name "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}" \
  --shm-size "${HYPERLOOM_SHM_SIZE:-64g}" \
  --entrypoint tail \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add video \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "${HOST_CA_BUNDLE:?no CA bundle found on this host}:/etc/hyperloom/host-ca.pem:ro" \
  -e SSL_CERT_FILE=/etc/hyperloom/host-ca.pem \
  -e NODE_EXTRA_CA_CERTS=/etc/hyperloom/host-ca.pem \
  "$HYPERLOOM_IMAGE" \
  -f /dev/null
```

Mount the workspace at the same absolute path so paths in `.env`, logs and session
artifacts stay valid. If `USER_DATA_PATH` or the model directory is outside the
workspace, add matching `-v host_path:host_path` mounts. The container trusts the CAs
this host trusts: the host's `SSL_CERT_FILE` if it names a file, else the system bundle,
is mounted read-only; `SSL_CERT_FILE` points the Python clients of the LLM gateway and
the KB service at it, `NODE_EXTRA_CA_CERTS` the Claude CLI.

Then run setup inside the container as `hyperloom-setup` § Step 4 `docker` says (ATOM:
as the 12h demo's ATOM section says), even when setup already ran on the host, and never
run it on the host again. It writes the
image's framework to `FRAMEWORK` in `.env`. Every later block of this skill and the demo
runs in this container through `docker exec -e CLAW_SESSION_ID -w "$REPO_ROOT"`;
[Launch](#launch) says how a launch goes through it.

When the run is finished, ask the user whether to stop the container, and only on a yes:

```bash
docker stop "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}"
```

## Before every launch

Run these in order before a new session and before a resume. Stop on the first
failure and report it.

### 1. Setup and install

`/hyperloom-setup` has written `.env`. Run the installer in the environment that will
launch the session, on the Python [Launch](#launch) uses:

```bash
PYTHON="${PYTHON:-$(command -v python3)}" HYPERLOOM_FORCE_PYTHON=1 bash "$INSTALL_SH"
```

It stages the InferenceSuite tool cache every test runs and the `claude` CLI the
specialists run, and writes the kernel-agent env file the session loads; do not source
that file. `install.sh --check-only` is a diagnostic, not a substitute.

### 2. The GPUs are free

A server left over from an earlier run shares VRAM with the baseline and makes every
number after it wrong; nothing in the session can tell afterwards. Run this probe on the
docker host (bare metal: this host) before every launch, and always after a failed or
abandoned run. Do not run it through `docker exec`: a container's PID namespace hides
processes in other containers.

```bash
set -e
export REPO_ROOT="${REPO_ROOT:-$(pwd -P)}"
INSTALL_SH="${REPO_ROOT}/hyperloom/host_setup/assets/install.sh"
if [ ! -f "$INSTALL_SH" ]; then
  INSTALL_SH="${REPO_ROOT}/hyperloom/program/hyperloom/host_setup/assets/install.sh"
fi
. "${INSTALL_SH%/*}/runtime_env.sh"
load_dotenv_no_clobber
export USER_DATA_PATH
export RUN_DIR="${USER_DATA_PATH:?USER_DATA_PATH missing}/run-launches"
CURRENT_CONTAINER="${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}"

# The previous launch's handles, from this skill's own launch files.
LATEST_PID_FILE="$(ls -t "$RUN_DIR"/run_*.pid 2>/dev/null | head -1 || true)"
LATEST_LAUNCH_INFO="$(ls -t "$RUN_DIR"/launch_*.json 2>/dev/null | head -1 || true)"
PRIOR_SESSION=""
if [ -n "$LATEST_LAUNCH_INFO" ]; then
  PRIOR_SESSION="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("session_dir") or "")' "$LATEST_LAUNCH_INFO" 2>/dev/null || true)"
fi
PRIOR_PID=""
PRIOR_PID_LIVE=false
if [ -n "$LATEST_PID_FILE" ] && [ -f "$LATEST_PID_FILE" ]; then
  PRIOR_PID="$(tr -d '[:space:]' < "$LATEST_PID_FILE" 2>/dev/null || true)"
fi
# Live = that pid still runs a session (`python -m hyperloom ...`): a pid file can
# outlive its process, and the pid be reused. In docker mode the session ran in the
# container, so the pid is one of the container's.
IS_SESSION='import sys; a = open(f"/proc/{sys.argv[1]}/cmdline", "rb").read().split(b"\0"); sys.exit(a[1:3] != [b"-m", b"hyperloom"])'
if [ -n "$PRIOR_PID" ] && [ "${HYPERLOOM_RUN_MODE:-}" = docker ]; then
  if docker exec "$CURRENT_CONTAINER" python3 -c "$IS_SESSION" "$PRIOR_PID" 2>/dev/null; then PRIOR_PID_LIVE=true; fi
elif [ -n "$PRIOR_PID" ]; then
  if python3 -c "$IS_SESSION" "$PRIOR_PID" 2>/dev/null; then PRIOR_PID_LIVE=true; fi
fi
echo "prior_pid_file=${LATEST_PID_FILE:-none}"
echo "prior_pid=${PRIOR_PID:-none}"
echo "prior_pid_live=${PRIOR_PID_LIVE}"
echo "prior_launch_info=${LATEST_LAUNCH_INFO:-none}"
echo "prior_session=${PRIOR_SESSION:-none}"

# Sessions and servers. Both spellings of vLLM are needed: a test starts its server
# through the vLLM CLI, which then renames its processes (APIServer, EngineCore,
# Worker_TP<n>) so that no entrypoint scan sees them. A server still loading weights
# holds no VRAM yet, so the host check's GPU lines do not cover for a missed match. The
# patterns are the host check's STALE_PROCESS_PATTERNS (host_setup/check.py), whose
# session lines also find a session started through the console script, the session
# module and the specialists. Each pattern brackets a letter so that it does not match
# this shell's own command line.
pgrep -af '[h]yperloom (run|final-only|review|enablement|conc-sweep)|[h]yperloom\.cli\.session|[h]yperloom\.specialist\.' || true
pgrep -af '[a]tom\.entrypoints|[s]glang\.launch_server|[s]glang::|[v]llm\.entrypoints|[v]llm serve|[V]LLM::' || true

# Other hyperloom-named containers -- exclude the one we will reuse
docker ps --filter "name=hyperloom" --format '{{.Names}}' 2>/dev/null \
  | grep -v "^${CURRENT_CONTAINER}$" || true
```

Whether a card is in use is the host check's to say (§ 3), from the kernel: a line per
card it can read, `gpu<i>_vram_used=<used>/<total> MiB (<share>) BUSY|idle`, `BUSY`
when the kernel lists a process holding more than 1 GiB on the card.

**If anything is found** (`prior_pid_live=true`, a process from `pgrep`, a GPU line
of the host check marked `BUSY`, an `existing_process` line of the host check, or
another running hyperloom-named container), stop and ask the user, e.g. *"The previous
run may still be active (session ..., PID ..., GPU VRAM ...). Stop it before we
continue?"* Wait for the answer.

- **Yes:** stop the serving processes from `pgrep`, then the session, then only the
  other hyperloom-named containers listed (`docker stop <name>`). Then continue. Stop the
  session by `$PRIOR_PID` when `prior_pid_live=true` -- `kill "$PRIOR_PID"` on bare
  metal, `docker exec "$CURRENT_CONTAINER" kill "$PRIOR_PID"` in docker mode, where that
  pid is the container's and means another process on the host -- else by the pid of
  its `pgrep` match, which is the host's. Stop a process the host check names by its
  `pgrep` pid too: in `docker` mode the check's `existing_process` pid is the
  container's.
- **No:** continue only if the user insists, and put this caveat verbatim in every
  report of the run:

  > **Contaminated baseline warning:** Prior GPU workload was not stopped per user
  > choice. Baseline and gain numbers may be unreliable.

Never kill a process or stop a container without the user's explicit approval.

Pin GPUs with `ROCR_VISIBLE_DEVICES` when the user asks for it; do not set
`HIP_VISIBLE_DEVICES`, which can hide every card from torch on the ROCm stack.

### 3. Host check

Run it in a shell where `MODEL_PATH` is set -- by the demo's model step, or in a later
shell from the `model` of the session's `MB-manifest.json` -- and on ATOM where `PYTHON`
is the ATOM Python the demo selects: another interpreter has no framework to find.
On ROCm 7.2 with vLLM it is the `PYTHON` setup wrote to `.env`, not the `python3` on
`PATH`.

```bash
"${PYTHON:-python3}" -m hyperloom check "${MODEL_PATH:?MODEL_PATH missing}"
```

A GPU line marked `BUSY` or an `existing_process` line is a prior workload: handle it
as § 2 says, then run the GPU probe and this check again before launching. Any other
non-zero exit means the GPU state is unknown (`gpu_vram=unreadable`) or a requirement
is not met: report it and do not launch.

## Workload flags

Every value the user states goes on the command line as its flag. A value the user
did not state is left out: the session takes its default or detects it, and logs one
`workload:` line naming each value and whether it was `passed`, a `default` or
`detected`. `hyperloom run` reads no workload from environment variables such as `TP`
or `FRAMEWORK`.

| User says | Flag | Notes |
|---|---|---|
| Model | `--model` | Required. A local path, or a model id found under `HL_MODEL_BASE` or in the Hugging Face cache. |
| Framework | `--framework` | The one the user names, else `$FRAMEWORK` from `.env`, where setup writes the framework it found. Without the flag the session takes the one framework package this machine holds, and refuses when it holds none or several. |
| GPU | `--gpu-type` | Only when the user names it, as a label such as `mi355x`. Default: the label of this machine's cards. |
| Workload kind | `--workload` | `inferencex`, `agentx`, or `scriptable`. Default `inferencex`. |
| The user's own benchmark script | `--workload scriptable --framework custom --framework-path DIR --benchmark-scripts-dir DIR` | Both directories are required: the checkout the script runs, and the directory holding its `custom_<gpu-type>.sh`. `--extra-env NAME=VALUE`, repeatable, hands the script a variable. A diffusion model under xDiT is `--workload scriptable --framework xdit --xdit-model-name ID` instead. A scriptable workload takes no `--conc` but its default, 1, and refuses `--isl`, `--osl` and `--reference-script`; `--max-latency-ms` caps its latency. The script's contract: [Optimize a custom workload](https://rocm.docs.amd.com/projects/hyperloom/en/latest/how-to/optimize-custom-workload.html). |
| TP / EP | `--tp`, `--ep` | Default: what the session's base launch resolves to on this machine's cards. |
| Concurrency | `--conc` | Default 64 for `inferencex`; required for `agentx`. |
| ISL / OSL | `--isl`, `--osl` | `inferencex` only; default 1024 each. |
| Precision | `--precision` | Default: what the checkpoint's `config.json` names. |
| Time budget | `--max-hours` | Wall clock, baseline included; default 2, `0` for none. |
| GPU hours | `--max-gpu-hours` | Default none. |
| LLM spend | `--max-llm-usd` | Dollars; default none. |
| Branches | `--max-branches` | Default 1. |
| Baseline launch script | `--reference-script` | A shell launch script, or a base launch record another session froze. |
| A result of launch configuration only | `--no-source-changes` | Only when the user asks for a result that holds nothing but server arguments and environment variables: "no patches", or one that goes where no patch and no kernel file can follow. Every test whose recipe holds a patch or a kernel artifact is refused. Not taken with `--autonomous-agent`, `--dev-leases` or `--workload scriptable`. |
| A direction for the work | `--specialist-prompt` | Write the user's text verbatim to a file and pass its path; repeatable, one branch each, so give `--max-branches` at least as many. |
| Concurrency sweep | `--no-enable-conc-sweep`, `--conc-sweep-concs` | The sweep after CLOSE is on by default. Its points default to the concurrencies of the InferenceX recipe; a `--reference-script` base has none, so without `--conc-sweep-concs` that sweep is skipped. |
| Kernel work in a dev sandbox | `--dev-leases` | Cards lent to the specialists at once for kernel work (KernelForge among their tools); taken from the cards tests run on. Default 0. |

There is no flag for these, so do not invent one:

- **A target gain.** The session runs its budget, or stops when the judge decides
  there is nothing more to find.
- **Server arguments or extra environment for an `inferencex` or `agentx` baseline.**
  Write them into a launch script and pass it as `--reference-script`.
  (`--extra-env` is for the scriptable `custom` workload only.)
- **Phase switches or phase budgets.** There are no phases to switch.
- **Quantizing in the session.** Run `"${PYTHON:-python3}" -m hyperloom quantize` first and
  pass the quantized checkpoint as `--model`.

Before launching, show the user the plan -- model path, run mode, every flag above that
you pass, and `USER_DATA_PATH` -- and get the go-ahead: the session owns the GPUs for
hours.

## Launch

Two conditions decide how the command is put in the background: `$CLAW_SESSION_ID` is
set, and your bash tool takes a `run_in_background` parameter.

- **Both hold:** hand the block below to the bash tool with `run_in_background=true`,
  with no `setsid`, `nohup` or trailing `&`; the tool detaches it.
- **Otherwise:** prefix the `hyperloom run` command with `setsid nohup` and end it with
  ` &`. A harness's own background shell may not outlive the connection that started
  it (Cursor's dies on SSH disconnect).

Why it matters under Claw: the platform deletes a sandbox once it has seen no traffic
for about fifteen minutes, and it stops seeing traffic when the agent's turn ends. A
run detached by hand is invisible to it, so the sandbox is reclaimed under a live
session. A background shell is registered with the platform, which keeps the sandbox
for as long as the shell runs and lets it go once it exits. Its cost: a restart of the
platform's shell host ends the run, where `setsid` would have outlived it.

```bash
set -e
export REPO_ROOT="${REPO_ROOT:-$(pwd -P)}"
INSTALL_SH="${REPO_ROOT}/hyperloom/host_setup/assets/install.sh"
if [ ! -f "$INSTALL_SH" ]; then
  INSTALL_SH="${REPO_ROOT}/hyperloom/program/hyperloom/host_setup/assets/install.sh"
fi
. "${INSTALL_SH%/*}/runtime_env.sh"
load_dotenv_no_clobber
: "${USER_DATA_PATH:?USER_DATA_PATH missing}"
export USER_DATA_PATH
export PYTHON="${PYTHON:-$(command -v python3)}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export RUN_TAG="run-$(date +%Y%m%d_%H%M%S)"
export RUN_DIR="$USER_DATA_PATH/run-launches"
export RUN_LOG="$RUN_DIR/run_${RUN_TAG}.log"
export PID_FILE="$RUN_DIR/run_${RUN_TAG}.pid"
export LAUNCH_INFO_FILE="$RUN_DIR/launch_${RUN_TAG}.json"
mkdir -p "$RUN_DIR"
# Later checks run in other shells; they source this file, which also keeps the
# interpreter the session runs on and, once known, its directory: empty for a new
# session until the health check adds it, kept by a resume or final-only even when
# it is refused. One per Claw session (else per host): set RUN_ENV yourself first if
# two runs share a host.
export RUN_ENV="${RUN_ENV:-$RUN_DIR/run_env_${CLAW_SESSION_ID:-$(hostname)}.sh}"
printf 'export RUN_TAG=%q RUN_DIR=%q RUN_LOG=%q PID_FILE=%q LAUNCH_INFO_FILE=%q PYTHON=%q SESSION_DIR=%q\n' \
  "$RUN_TAG" "$RUN_DIR" "$RUN_LOG" "$PID_FILE" "$LAUNCH_INFO_FILE" "$PYTHON" "${SESSION_DIR:-}" > "$RUN_ENV"

RUN_FLAGS=()  # replace with the flags from "Workload flags", or a demo's preset
"$PYTHON" -m hyperloom run \
  --model "${MODEL_PATH:?MODEL_PATH missing}" \
  "${RUN_FLAGS[@]}" \
  --launch-info-file "$LAUNCH_INFO_FILE" \
  > "$RUN_LOG" 2>&1 < /dev/null
```

**Docker.** Run the block above in the container through one attached `docker exec`
that reads it as its script; it holds single quotes, so do not wrap it in `bash -lc
'...'`. The script inherits nothing from the host shell but `CLAW_SESSION_ID`, which
names `RUN_ENV` and the session's owner, so export `MODEL_PATH` at its top:

```bash
docker exec -i -e CLAW_SESSION_ID -w "$REPO_ROOT" "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}" bash -s <<'LAUNCH'
export MODEL_PATH=/path/to/the/model
# the launch block above
LAUNCH
```

Apply the rule above to that `docker exec` command: under Claw it goes to
`run_in_background=true`, elsewhere the `hyperloom run` command in the script gets
`setsid nohup ... &`. Do not use `docker exec -d`: a detached exec discards stdout and
stderr, so a session that dies on startup looks like a backgrounding problem. Run the
health check, the watch and the result blocks below the same way, in the container: the
pid in the launch-info file is the container's, and the host cannot see that process.

If the launch-info file never appears, read `$RUN_LOG` and fix that error; do not retry
with another way of backgrounding.

## Health check

Run this as a separate foreground call about 30 seconds after the launch. Under Claw
it cannot be part of the launch block, which runs in the background.

```bash
sleep 30
RUN_ENV="${RUN_ENV:-${USER_DATA_PATH:?USER_DATA_PATH missing}/run-launches/run_env_${CLAW_SESSION_ID:-$(hostname)}.sh}"
. "$RUN_ENV"
# Prints nothing while the launch-info file is not there yet.
read_json() { python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get(sys.argv[2],''))" "$1" "$2" 2>/dev/null || true; }
# The session's own pid: under Claw the tool returned a shell id, under setsid `$!` is the wrapper.
pid="$(read_json "$LAUNCH_INFO_FILE" pid)"
if [ -z "$pid" ]; then
  # No session directory yet; find the session by its command line, which names the launch-info file.
  python3 - "$LAUNCH_INFO_FILE" <<'PY'
import os, sys

def launched(args):
    if args[1:3] != ["-m", "hyperloom"]:
        return False
    tail = args[args.index("--launch-info-file") + 1 :] if "--launch-info-file" in args else []
    return tail[:1] == [sys.argv[1]]

found = False
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            found = found or launched(f.read().decode(errors="replace").split("\0")[:-1])
    except OSError:
        pass
print(f"starting={str(found).lower()}")
PY
  tail -n 20 "$RUN_LOG"
else
  session_dir="$(read_json "$LAUNCH_INFO_FILE" session_dir)"
  echo "$pid" > "$PID_FILE"
  printf 'export SESSION_DIR=%q\n' "$session_dir" >> "$RUN_ENV"
  # Not `test -d /proc/$pid`: a zombie keeps its /proc entry and a sandbox's PID 1
  # does not reap it. Ask for the state and reject Z.
  if ps -o stat= -p "$pid" 2>/dev/null | grep -qv '^Z'; then echo "alive=true pid=$pid"; else echo "alive=false pid=$pid"; fi
  test -f "$session_dir/MB-manifest.json" && echo "manifest=present session_dir=$session_dir"
  test -f "$session_dir/MB-reports/MB-report.json" && echo "report=present"
  grep -m1 'workload: ' "$RUN_LOG" || true
fi
```

- **`starting=true`:** the process is alive but has made no session directory yet. It
  checks the environment and the LLM gateway, probes the software stack and starts its
  services first, which can take minutes. Run this block again later, without the
  `sleep`. Never launch a second time while it runs.
- **`starting=false`:** the process exited before it made a session: the end of
  `$RUN_LOG` says why. Fix that, then launch again.
- **`alive=true`, `MB-manifest.json` present, no report:** healthy. The manifest
  appears a moment after the session directory; while the process is alive, a missing
  one is not a failure yet.
- **A report within the first minutes, or `alive=false`:** the session ended early;
  read [How the session ended](#how-the-session-ended).

Under Claw, `bash_output` on the launch's shell id is also a liveness answer. A health
check only observes: it never kills, restarts or resumes anything.

## Watching a running session

When you are invoked, look once and report; never wait for the next look. No `sleep`
loops, no `tail -f`, no background watchdog, no automatic resume. A call that blocks
holds the sandbox connection open; if that connection drops, the harness may rebuild
the sandbox and kill the session with it. For recurring checks, use the platform's
scheduled invocations.

Until the health check has found the session's pid, run the health check instead.

```bash
RUN_ENV="${RUN_ENV:-${USER_DATA_PATH:?USER_DATA_PATH missing}/run-launches/run_env_${CLAW_SESSION_ID:-$(hostname)}.sh}"
. "$RUN_ENV"
pid="$(cat "$PID_FILE" 2>/dev/null || true)"
if [ -n "$pid" ] && ps -o stat= -p "$pid" 2>/dev/null | grep -qv '^Z'; then echo "alive=true"; else echo "alive=false"; fi
test -f "$SESSION_DIR/MB-reports/MB-report.json" && echo "report=present" || echo "report=absent"
tail -n 30 "$SESSION_DIR/MB-logs/MB-scheduler.log"
```

While the session runs, report that it is alive and the few log lines that matter. The
results come from the report at the end; do not compute gains from the log.

## How the session ended

| Process | `MB-reports/MB-report.json` | Meaning |
|---|---|---|
| alive | absent | Running. |
| alive | present | CLOSE has run; the concurrency sweep is running in the same process. |
| gone | present | Ended, or handed over. Read `stop_reason`, `error`, `final.chosen` and `stop.clean`. With `stop_reason` `leg_time_exhausted` or `review_awaited`, no FINAL and an empty `error` the session has not ended: see [A session across several legs](#a-session-across-several-legs). |
| gone | absent | Killed before CLOSE: read the end of `$RUN_LOG`, then [resume or finish it](#resume-or-finish-a-stopped-session). |

A caller that waits for the process itself can use its exit code: 0 the session ran
its course (a spent budget included), FINAL chose a commit and the stop left nothing
behind (`stop.clean`), or a `mapped` or `review_rejected` session stopped cleanly; 1 it
failed, was stopped, or the environment kept it from starting; 2 a usage error, or a
resume or `final-only` the session refuses, except for an image that differs from the
one its root was committed on, which exits 1; 3 another process holds the session; 75
the leg's time was used up, or the leg reached a review, before the work was over: the
session handed itself over and has not ended, or it ran its course and its concurrency
sweep has points left (only in a leg told its time, see
[A session across several legs](#a-session-across-several-legs)).

```bash
RUN_ENV="${RUN_ENV:-${USER_DATA_PATH:?USER_DATA_PATH missing}/run-launches/run_env_${CLAW_SESSION_ID:-$(hostname)}.sh}"
. "$RUN_ENV"
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print("stop_reason=%s final=%s clean=%s error=%s" % (r["stop_reason"], "none" if r["final"] is None else "ran", r["stop"]["clean"], r["error"] or "none"))' \
  "$SESSION_DIR/MB-reports/MB-report.json"
sed -n '1,/^## Close/p' "$SESSION_DIR/MB-reports/MB-report.md"
```

## Stop reasons

| `stop_reason` | What happened | Next step |
|---|---|---|
| `time_exhausted`, `gpu_hours_exhausted`, `llm_budget_exhausted`, `judge_stopped`, with `final=ran` | Ran its course; FINAL ran. | Report. `Chosen: none` means FINAL kept no commit. |
| `time_exhausted` with `final=none` | The deadline passed before FINAL ran. | Ask the user; [resume it](#resume-or-finish-a-stopped-session) with `--extend-hours`, or finish it with `final-only`. |
| `signal`, `aborted` with `final=ran` | Stopped by a signal or an error before FINAL; `final-only` ran FINAL over it later. | Report the result. The original error, if it matters, is in `MB-logs/MB-scheduler.log`. |
| `signal` with `final=none` | Stopped by a signal before FINAL. | Ask the user; [resume or finish it](#resume-or-finish-a-stopped-session). |
| `aborted` with `final=none` | The session raised an error before FINAL; `error` says which. | Fix the cause, then resume or finish it. |
| `leg_time_exhausted` with `final=none` and an empty `error` | The time of the leg the session ran in was used up. The session handed itself over (exit 75) and has not ended. | Do not report it as ended. In a chain of jobs the next leg resumes it; with no next leg, ask the user. See [A session across several legs](#a-session-across-several-legs). |
| `leg_time_exhausted` with `final=none` and an `error` | The leg did not hand the session over (exit 1); `error` says why. | Stop the chain. When the leg's time was over before PRELUDE recorded the baseline, start a new session in a leg that has the time for PRELUDE: a resume is refused. When the leg had no time to run anything, or no step of FINAL ended in it, resume it in a leg as long as `error` asks for. |
| `leg_time_exhausted` with `final=ran` | `final-only` ran FINAL over a handed-over session. | Report the result. With `Chosen: none` the session stays handed over. |
| `review_awaited` | In a leg told its time, the session reached the review of its agent map before EXPLORE. It asked for the review and handed itself over (exit 75); no branch opened, and it has not ended. | Show the review to the user and pass on their decision ([Agent map review](#agent-map-review)). Only then start the next leg: a leg that finds the review still pending hands over again at once. |
| `killed` | Reported by `final-only` for a session that died without a report. | Already finished. |
| `prelude_baseline_failed` | There is no root to build on: the baseline never came up, or an AgentX root's GSM8K score was below the session's floor or missing; `error` says which. | Baseline: fix the environment. Accuracy: check the serving image, the model files and the launch flags against `error`; `hyperloom enablement` does not help, it runs no GSM8K on AgentX. Then start a new session. A resume and `final-only` are refused. |
| `no_measurement_cards` | Fewer usable cards than one test needs. | Free the cards (step 2 above), then resume. |
| `mapped` | `--stop-after-map` stopped it once the agent map was made, for a review offline. | A resume is refused. See [Agent map review](#agent-map-review) for the second run. |
| `review_rejected` | A person rejected the agent map. | Report. |

## Resume or finish a stopped session

Resuming is the user's decision: ask first, and never start a fresh session to continue
a stopped one -- a new session measures a new baseline in a new directory. Run the GPU
probe and the host check again before either command.

Both commands run as the session's launch did, in the same shell setup (on ATOM, the
ATOM shell and its Python selection) and through the launch block. Put this line in the
block right after `export USER_DATA_PATH`; it sets `SESSION_DIR` and `PYTHON` to those
of the session's launch before the block writes a fresh `RUN_ENV`, overwriting any set
above it:

```bash
. "${RUN_ENV:-$USER_DATA_PATH/run-launches/run_env_${CLAW_SESSION_ID:-$(hostname)}.sh}"
```

- **Another session than the last one launched here:** set `RUN_ENV`, before the
  block, to the `run_env_*.sh` under `run-launches/` that names that session.
- **No such file** (a new Claw session, host or container wrote none): leave the line
  out, and set `SESSION_DIR` (the `session_dir` of the session's `launch_*.json` under
  `run-launches/`) and `PYTHON` (the interpreter it ran on; on ATOM, the ATOM Python)
  above the block yourself.

- **Resume** continues a session that stopped before FINAL, on the settings its manifest
  holds, with new branches from the integration head:

  ```bash
  "$PYTHON" -m hyperloom run --resume "${SESSION_DIR:?SESSION_DIR missing}" --extend-hours 2 --launch-info-file "$LAUNCH_INFO_FILE"
  ```

  `--extend-hours 2` moves the deadline two hours later, on top of the time the session
  was down; leave it out for a session started with `--max-hours 0`, which has no
  deadline to move and refuses it. It takes no other option but `--extend-hours`, `-v`, `--launch-info-file`,
  `--degraded-kb` and `--apply-gpu-power-settings`; anything else is a usage error. Give
  `--apply-gpu-power-settings` again when the session ran with it: the command that set the cards put them back as
  it ended. Without `--extend-hours` it has only
  the time that was left when the session stopped, and a session past its deadline ends
  at once as `time_exhausted`, with no FINAL. One session is not ended that way: when its
  EXPLORE had ended and its FINAL was cut, the resume enters at FINAL, which the deadline
  does not cut, and FINAL runs; it explores nothing, so it uses none of the hours
  `--extend-hours` adds. GPU hours and LLM dollars already spent are not given
  back.
  One resume is for a session that has ended: without `--extend-hours`, over a session
  that closed after FINAL and whose concurrency sweep is still to run (it never started,
  a stop cut it, or a leg's time left points), the command runs the sweep alone, which can
  take hours on the GPUs, and exits with the session's own code, or 75 where a leg's time
  leaves points again. Give it only when that sweep is wanted. A session that chose in
  FINAL and has no sweep left is refused (exit 2).
- **Finish** runs FINAL and CLOSE alone over a session that ended before FINAL, a killed
  one included; its exit code stays what that session earned:

  ```bash
  "$PYTHON" -m hyperloom final-only "${SESSION_DIR:?SESSION_DIR missing}" --launch-info-file "$LAUNCH_INFO_FILE"
  ```

Launch either one as in [Launch](#launch), with this command in place of the `hyperloom
run` command there, and health-check it the same way.

A refused resume or `final-only` exits 2 and says why on stderr; it changed nothing. One
refused because the image pinned now is not the one the session's root was committed on
exits 1: run it where that image is.
Exit 3 means another process holds the session. If stderr names a process the session
recorded that is still alive, the session is still running: stop it or wait for it, and
delete nothing. If it names the lock file `MB-final-only.lock` and the pid in that file
is gone, delete the file and run the command again.

## A session across several legs

Where a machine is held for a few hours at a time, one session runs as a chain of legs,
a scheduler job each: the first leg is the launch, every later one a resume. Do this
only when the user asked for a session that runs as such a chain; a session told no
hand-off time behaves as the sections above say.

- **Tell each leg when it is over:** export `HYPERLOOM_LEG_UNTIL` in the leg's
  environment, before the launch block: the Unix seconds at which the leg is over, which
  is when the job ends less what the job itself needs after the session. It is not an
  option of `run`. A value that is no time (words, `inf`, `nan`, 0, a negative number)
  is a usage error, exit 2, before anything runs. A time already past is taken,
  and nothing runs in it: exit 1 (see the hand-over below).
- **Name each leg:** export `HYPERLOOM_LEG`, the name of the leg (the scheduler's job id
  is the natural one), and from the second leg on `HYPERLOOM_LEG_BEFORE`, the name the
  leg before it was given. A name is letters, digits, dots, dashes and underscores,
  starting with a letter or a digit; anything else is a usage error, exit 2. A job the
  scheduler starts again under its id is another leg: add its restart count. A named leg
  holds the session's lock file `MB-final-only.lock` under its name while it runs, the
  first leg included, and leaves none when it ends by itself, a hand-over included. A
  leg that was killed leaves the lock: the next leg takes it over when
  `HYPERLOOM_LEG_BEFORE` names that leg. Without the names, or with another name, it is
  refused as any run over a held session (exit 3), and stderr names the leg that holds
  the lock. So in a chain do not delete a killed leg's lock file by hand: name the legs.
- **The hand-over:** one CLOSE grace before that time the session hands itself over.
  EXPLORE ends, FINAL starts no step of its validation that would end later, CLOSE runs,
  and the process exits 75. The report reads `stop_reason` `leg_time_exhausted` with no FINAL, and
  `outcome.status` in `MB-reports/session_breakdown.json` reads `handed_over`. No
  concurrency sweep follows a hand-over; it runs after the leg that ends the session.
  A leg whose time is over before PRELUDE recorded the baseline hands nothing over: the
  next leg would have no baseline to go on from. The process exits 1, the report reads
  `stop_reason` `leg_time_exhausted` with an `error` that says so, and `outcome.status`
  reads `failed`. Start a new session in a leg that has the time for PRELUDE.
  A leg with no time to run anything, or one that has only FINAL to run and is too
  short for a step of it, exits 1 in the
  same way, and so does a leg on another node than the baseline's that is too short to
  measure the baseline there, or that measured it and ended no other test; its
  `error` says how many minutes a leg needs. That session is not lost:
  resume it in a leg that long.
- **The next leg** is the resume of
  [Resume or finish a stopped session](#resume-or-finish-a-stopped-session), with its
  own `HYPERLOOM_LEG_UNTIL` and names, and without `--extend-hours`: the deadline moves by the time
  the session was down, so the wait between two legs costs it nothing. It goes on where
  the session stood: EXPLORE again, or FINAL alone when EXPLORE had ended, carried on
  from the steps that ended (on another node its tests are run again, except an AgentX accuracy test). A keep whose merge the hand-over
  cut is merged by the next leg. Give `--apply-gpu-power-settings` again when the session ran with it. In a chain
  the user asked for, the next leg's resume needs no further question.
- **What the exit code tells the chain:** 75 run the next leg; 0 the session ended in
  this leg, its sweep included; anything else stop the chain and read the report. A leg
  that failed, or whose stop left something behind, exits 1 and never 75.
- **The sweep goes on across legs too:** in a leg told its time the concurrency sweep
  starts no point that would end too late. With points left the command exits 75 though
  the session has ended: the report shows the commit FINAL chose, and it is a result to
  report, with the sweep still to end. The next leg is the same resume, which is then
  admitted though FINAL chose, runs the sweep alone and exits 0 once no point is left
  for want of time. A leg too short for any point exits with the session's own code and
  logs a WARNING: use a longer leg, or `conc-sweep`. A session that failed exits 1 with the points left, and the chain
  stops there: no leg carries it on for its sweep. A resume that is asked for those
  points runs the sweep alone and exits 1 too, whatever the sweep did: the code is the
  session's, so read the sweep's report for the sweep. A point that failed is not left:
  the sweep's report says so.
- **One 75 waits for a person:** with `stop_reason` `review_awaited` the session handed
  over because a leg does not wait at the review of an agent map (a map given with
  `--agent-directions`, the review on). The chain starts no next leg while
  `MB-review/review.json` says `pending`: get the user's decision first
  ([Agent map review](#agent-map-review)). Approved, the next leg opens the agents'
  branches; rejected, it ends the session with `review_rejected` (exit 0).
- **The first leg must be long enough for PRELUDE.** A leg whose time is over before the
  baseline is recorded hands nothing over and exits 1 (the hand-over, above). A resume of
  that session is refused (exit 2): it recorded no baseline to resume from. Start a new
  session with a longer first leg.
- **`final-only` on a handed-over session** runs FINAL and CLOSE and so ends it before
  its time. When FINAL chose a commit, report it: the exit code is 1, as for any session
  finished before it ran its course, and `stop_reason` stays `leg_time_exhausted`. When
  FINAL chose nothing the session stays handed over (exit 75), and a later resume
  explores again. In a leg told its time it can leave steps of FINAL (exit 75 too): the
  next resume ends that FINAL and explores nothing.

## Agent map review

Only for a session given `--autonomous-agent`. Once the component agents' map is made,
their branches wait, holding no cards, for a person's review; the other branches go on.
Show the review to the user and pass on their decision. Run this after the execution
shell, where the health check runs (inside the container in `docker` mode): the session
directory comes from `RUN_ENV`, which the health check filled.

```bash
RUN_ENV="${RUN_ENV:-${USER_DATA_PATH:?USER_DATA_PATH missing}/run-launches/run_env_${CLAW_SESSION_ID:-$(hostname)}.sh}"
. "$RUN_ENV"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
"${PYTHON:-python3}" -m hyperloom review show --session "${SESSION_DIR:?SESSION_DIR missing}"
```

Once the user has decided, run the same block with `approve --note "<their reason>"` (or
`reject --note ...`) in place of `show`. For an unattended run, pass `--no-review-gate`
at launch and nothing waits. A decision on a map given with `--agent-directions` stands:
a resumed session does not ask again, unless the map or the dossier was edited since.
Decide where both can be read at the paths `REVIEW.md` names: a decision given elsewhere
stands for the files as the resumed session finds them, an edit after it included. That
holds for a map the session made too, until its share branches were asked for: a map it
makes after that waits for a review of its own.

A session given `--stop-after-map` does not wait: it ends `mapped` once the map is
made, and the map is reviewed offline. `MB-agent-map/agent-map.json` in its directory
names the map (`map`) and its dossier (`dossier`). After the user has reviewed them,
start a new session with the same workload and agents, without `--stop-after-map`
(refused beside a given map), adding `--agent-directions <map> --no-review-gate`, and
`--agent-dossier <dossier>` unless `dossier` is empty.

## Concurrency sweep points left

A sweep that ended `partial` or `cancelled` measures only the points not yet measured
when it runs again. It runs for hours on the GPUs, so run the GPU probe and the host
check first, then put this block in the background as [Launch](#launch) says (inside
the container in `docker` mode) and [health-check](#health-check) it the same way: a
running sweep shows the process alive with the report already present. It is done once
the process is gone; then read `status` in `MB-reports/conc_sweep_summary.json`.

```bash
RUN_ENV="${RUN_ENV:-${USER_DATA_PATH:?USER_DATA_PATH missing}/run-launches/run_env_${CLAW_SESSION_ID:-$(hostname)}.sh}"
. "$RUN_ENV"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
RUN_TAG="conc-sweep-$(date +%Y%m%d_%H%M%S)"
RUN_LOG="$RUN_DIR/run_${RUN_TAG}.log" PID_FILE="$RUN_DIR/run_${RUN_TAG}.pid" LAUNCH_INFO_FILE="$RUN_DIR/launch_${RUN_TAG}.json"
printf 'export RUN_TAG=%q RUN_LOG=%q PID_FILE=%q LAUNCH_INFO_FILE=%q\n' \
  "$RUN_TAG" "$RUN_LOG" "$PID_FILE" "$LAUNCH_INFO_FILE" >> "$RUN_ENV"
"${PYTHON:-python3}" -m hyperloom conc-sweep "${SESSION_DIR:?SESSION_DIR missing}" \
  --launch-info-file "$LAUNCH_INFO_FILE" > "$RUN_LOG" 2>&1 < /dev/null
```

## Report

When the session ends, report:

- the session directory, `$RUN_LOG` and `MB-logs/MB-scheduler.log`;
- the `workload:` line the first launch's health check printed, from that launch's
  `run_*.log` (a resume, `final-only` or sweep log has none);
- `stop_reason`, `error` and whether the stop was clean;
- the final selection from `MB-report.md`: the chosen commit and its gain (`gain %`), which
  is over the higher of the root FINAL measured beside it and the baseline, with the
  `Warning:` line above the table when there is one, or why none was chosen;
- unless the sweep was off, the `status` in `MB-reports/conc_sweep_summary.json`; for
  the points it did not reach, see [Concurrency sweep points left](#concurrency-sweep-points-left).

Include the contaminated-baseline warning when it applies. Never print API keys, tokens
or custom header values.
