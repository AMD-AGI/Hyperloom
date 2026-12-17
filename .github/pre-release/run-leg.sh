#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Runs ONE pre-release validation leg inside an environment that already IS the
# leg's isolated, single-GPU container (whoever scheduled it chose the image and
# the GPU). From the leg id alone it derives the scenario, backend and duration,
# installs this checkout's wheel into a per-leg workspace, writes that workspace's
# .env, then drives the setup prompt and the demo prompt through `claude --print`
# (resuming one session, nudging a turn that ended early). The demo launches a
# `hyperloom run` session that writes the workspace's launch-info.json; the runner
# judges the session that file names by its MB-reports/MB-report.json.
#
# HYPERLOOM_RUN_MODE is always baremetal here: a `docker-*` leg means "the
# framework image is the container", not docker-in-docker.
#
# Usage:
#   run-leg.sh <leg-id>              run the leg; exit 0 = pass, 1 = fail, 2 = bad input
#   run-leg.sh --resolve <leg-id>    print what the leg resolves to and exit; needs no env
#
# Leg id: (baremetal|docker)-(sglang|vllm|atom)-12h. Every leg runs Qwen3-14B-FP8 (fp8)
# for 12 hours.
#
# Required env (no defaults: every location, model, endpoint and credential comes
# from the caller):
#   CI_VERSION          unique id of this attempt; keys the workspace and the claude
#                       session, so a new attempt never resumes an old conversation
#   LEG_WORK_DIR        writable root; the leg workspace is LEG_WORK_DIR/CI_VERSION/<leg>
#   USER_DATA_PATH      Hyperloom session root (written to .env unchanged). It may be
#                       shared with other runs: the runner judges only the session its
#                       launch-info.json names. Until that file exists, a write under
#                       the root counts as this leg's progress only with CLAW_SESSION_ID unset
#   LEG_MODEL_PATH      model directory for this leg, or
#   LEG_MODELS_DIR      a directory holding Qwen3-14B-FP8/
#   ANTHROPIC_API_KEY  ANTHROPIC_BASE_URL  CLAUDE_MODEL
#   CLAUDE_CLI_VERSION  only when no `claude` is on PATH
# Optional env: LEG_WHEEL (prebuilt wheel instead of building this checkout),
#   CLAW_SESSION_ID (the session records it in MB-manifest.json; see USER_DATA_PATH),
#   HYPERLOOM_CODE_REVISION (default: this checkout's short HEAD; the installed wheel
#   is not a checkout, and a session without a code revision is refused by consumers
#   that key on it),
#   HYPERLOOM_KB_HOME (default: the leg workspace's experience-kb/, so legs sharing a
#   session root do not contend for one Experience KB home, which serves one service),
#   LEG_PATH_PREFIX (prepended to PATH before anything runs: the directories the
#   image's own PATH puts first, e.g. its venv's bin, for a scheduler whose
#   container env replaces the image's PATH; without them `python3` can be a system
#   interpreter with no framework and the image's ROCm toolchain is not found),
#   HF_TOKEN, ANTHROPIC_CUSTOM_HEADERS (a gateway that needs a header gets it from
#   the caller; none is assumed),
#   OPENAI_BASE_URL, OPENAI_API_KEY,
#   CODEX_MODEL; timing knobs LEG_SETUP_DEADLINE_S, LEG_SETUP_STALL_S,
#   LEG_SETUP_MAX_TURNS, LEG_TURN_GAP_S, LEG_WAIT_INTERVAL_S, LEG_STALL_GRACE_S,
#   LEG_DEMO_REDRIVES, LEG_DEADLINE_S.
#
# Every claude turn runs with CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1: a turn's
# background shells end with the turn, so a session started that way dies the
# moment the runner moves on; with the option gone the prompts fall back to
# `setsid nohup`. The runner logs to stdout and to its workspace's run-leg.log.
#
# Secrets: the LLM key is written only into the leg's 0600 .env (Hyperloom's setup
# treats that file as authoritative and drops ambient ANTHROPIC_* values), and the
# EXIT trap scrubs it. Nothing here prints a secret value. Setup reads credentials
# from that .env only when no other account can write the directory it sits in, so
# the runner makes the leg workspace writable by its own account alone, whatever
# group write a shared LEG_WORK_DIR (setgid, a group umask, a default ACL) hands down.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PROMPTS_DIR="$SCRIPT_DIR/prompts/pre-release"

LEG_ID_RE='^(baremetal|docker)-(sglang|vllm|atom)-12h$'
# Mirrors COMPLETED_REASONS in hyperloom/scheduling/stops.py.
COMPLETED_REASONS="time_exhausted gpu_hours_exhausted llm_budget_exhausted judge_stopped finished_after_restart"
# Keys copied from the caller's env into .env when set. The EXIT trap scrubs the
# secret ones, and those setup writes there: the subscription token the installers
# keep and the Experience KB token /hyperloom-setup generates.
PASSTHROUGH_KEYS="ANTHROPIC_CUSTOM_HEADERS OPENAI_BASE_URL OPENAI_API_KEY CODEX_MODEL"
SECRET_KEYS="ANTHROPIC_API_KEY ANTHROPIC_CUSTOM_HEADERS OPENAI_API_KEY CLAUDE_CODE_OAUTH_TOKEN HYPERLOOM_KB_TOKEN"

log() {
  local line; line="[run-leg $(date -u +%H:%M:%S)] $*"
  echo "$line"
  # The caller's log may be shared by several legs; this copy is the leg's own.
  if [ -n "${RUN_LOG:-}" ]; then echo "$line" >>"$RUN_LOG" 2>/dev/null || true; fi
}
die_usage() { echo "run-leg: $*" >&2; exit 2; }

# Sets LEG SCENARIO BACKEND HOURS MODEL_NAME SETUP_PROMPT DEMO_PROMPT, or fails.
resolve_leg() {
  LEG="$1"
  [[ "$LEG" =~ $LEG_ID_RE ]] || die_usage "invalid leg id '$LEG' (expected (baremetal|docker)-(sglang|vllm|atom)-12h)"
  SCENARIO="${BASH_REMATCH[1]}"
  BACKEND="${BASH_REMATCH[2]}"
  HOURS=12
  MODEL_NAME=Qwen3-14B-FP8
  if [ "$SCENARIO" = baremetal ]; then
    SETUP_PROMPT="$PROMPTS_DIR/setup-baremetal-${BACKEND}.md"
  else
    SETUP_PROMPT="$PROMPTS_DIR/setup-image-${BACKEND}.md"
  fi
  DEMO_PROMPT="$PROMPTS_DIR/demo-12h.md"
  [ -f "$SETUP_PROMPT" ] || die_usage "leg '$LEG' has no setup prompt ($SETUP_PROMPT)"
  [ -f "$DEMO_PROMPT" ] || die_usage "leg '$LEG' has no demo prompt ($DEMO_PROMPT)"
}

print_resolution() {
  printf 'leg=%s\nscenario=%s\nbackend=%s\nhours=%s\nmodel=%s\nsetup_prompt=%s\ndemo_prompt=%s\n' \
    "$LEG" "$SCENARIO" "$BACKEND" "$HOURS" "$MODEL_NAME" \
    "${SETUP_PROMPT#"$SRC_DIR"/}" "${DEMO_PROMPT#"$SRC_DIR"/}"
}

require_env() {
  local missing=() k
  for k in CI_VERSION LEG_WORK_DIR USER_DATA_PATH ANTHROPIC_API_KEY ANTHROPIC_BASE_URL CLAUDE_MODEL; do
    [ -n "${!k:-}" ] || missing+=("$k")
  done
  [ -n "${LEG_MODEL_PATH:-}${LEG_MODELS_DIR:-}" ] || missing+=("LEG_MODEL_PATH or LEG_MODELS_DIR")
  [ "${#missing[@]}" -eq 0 ] || die_usage "missing required env: ${missing[*]}"
  case "$CI_VERSION" in */*|.|..) die_usage "CI_VERSION must be a single path segment" ;; esac
  for k in LEG_WORK_DIR USER_DATA_PATH; do
    case "${!k}" in /*) ;; *) die_usage "$k must be an absolute path" ;; esac
  done
  MODEL_PATH="${LEG_MODEL_PATH:-${LEG_MODELS_DIR%/}/$MODEL_NAME}"
  [ -f "$MODEL_PATH/config.json" ] || die_usage "no config.json under the model path $MODEL_PATH"
}

# The launched session's pid and directory, one per line, from the launch-info file
# the demo prompt has `hyperloom run` write; nothing until it is there and whole.
# python3, not jq: some framework images cannot install jq.
launched_session() {
  python3 - "$LAUNCH_INFO" 2>/dev/null <<'PY' || true
import json, sys

try:
    with open(sys.argv[1]) as fh:
        info = json.load(fh)
except (OSError, ValueError):
    sys.exit(0)
print(info["pid"])
print(info["session_dir"])
PY
}

# "PASS stop_reason=..." or "FAIL <why>" for the session in $1 run by pid $2; nothing
# while it still runs. The report decides before the process does: a session writes
# its report at CLOSE, before its process exits. PASS restates the ran-its-course case
# of session_status in hyperloom/scheduling/stops.py, as
# a runner judging another process's files has no exit code to read. A mapped or
# review_rejected session fails here: no leg passes --stop-after-map or
# --autonomous-agent, so a leg that ends that way is broken.
session_verdict() {
  python3 - "$1" "$2" "$COMPLETED_REASONS" 2>/dev/null <<'PY' || true
import json, os, sys

session_dir, pid, completed = sys.argv[1], sys.argv[2], sys.argv[3].split()
try:
    with open(os.path.join(session_dir, "MB-reports", "MB-report.json")) as fh:
        report = json.load(fh)
except FileNotFoundError:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            # A zombie keeps its /proc entry, and a container's PID 1 may never reap it.
            alive = fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        alive = False
    if not alive:
        print(f"FAIL session process {pid} is gone and left no MB-report.json: killed before CLOSE")
    sys.exit(0)
stop_reason, final, error = report["stop_reason"], report["final"], " ".join(report["error"].split())
failed = []
if stop_reason not in completed:
    failed.append("the session did not run its course")
if final is None:
    failed.append("FINAL did not run")
elif final["chosen"] is None:
    failed.append("FINAL chose no commit")
if error:
    failed.append(f"error={error}")
if not report["stop"]["clean"]:
    failed.append("stop.clean is false")
print(f"FAIL stop_reason={stop_reason}: {'; '.join(failed)}" if failed else f"PASS stop_reason={stop_reason}")
PY
}

# Deterministic UUID from (leg, attempt): version nibble 4, variant nibble 8.
leg_session_uuid() {
  local h; h="$(printf '%s|%s' "$1" "$2" | sha1sum | cut -c1-32)"
  printf '%s-%s-4%s-8%s-%s' "${h:0:8}" "${h:8:4}" "${h:12:3}" "${h:15:3}" "${h:18:12}"
}

# Seconds since the newest file under the workspace, and under USER_DATA_PATH with
# CLAW_SESSION_ID unset, was written, floored at $1 so a previous attempt's files
# never count as progress. Another run's writes under a shared root are not this
# leg's progress.
leg_idle_s() {
  local since="$1" now="$2" last dirs=("$ROOT")
  if [ -z "${CLAW_SESSION_ID:-}" ]; then dirs+=("$USER_DATA_PATH"); fi
  # awk reads all input: `sort | head` would SIGPIPE on a large tree and, under
  # pipefail, end the runner.
  last="$(find "${dirs[@]}" -type f -printf '%T@\n' 2>/dev/null \
          | awk '$1 > m { m = $1 } END { if (m) printf "%d\n", m }' || true)"
  if [ -n "$last" ] && [ "$last" -ge "$since" ] 2>/dev/null; then since="$last"; fi
  echo $(( now - since ))
}

ensure_claude_cli() {
  if command -v claude >/dev/null 2>&1; then
    log "claude CLI present: $(claude --version 2>/dev/null || echo unknown)"; return 0
  fi
  : "${CLAUDE_CLI_VERSION:?no claude on PATH and CLAUDE_CLI_VERSION is unset}"
  if ! command -v npm >/dev/null 2>&1; then
    local node_version="${NODE_VERSION:-v20.18.0}" node_prefix="$ROOT/.node"
    log "installing Node ${node_version} under $node_prefix"
    mkdir -p "$node_prefix"
    curl -fsSL "https://nodejs.org/dist/${node_version}/node-${node_version}-linux-x64.tar.xz" \
      | tar -xJ -C "$node_prefix" --strip-components=1
    export PATH="$node_prefix/bin:$PATH"
  fi
  log "installing Claude CLI @ ${CLAUDE_CLI_VERSION}"
  npm install -g "@anthropic-ai/claude-code@${CLAUDE_CLI_VERSION}" >"$ROOT/npm-claude.log" 2>&1 \
    || { log "ERROR: claude CLI install failed (see $ROOT/npm-claude.log)"; return 1; }
  command -v claude >/dev/null 2>&1 || { log "ERROR: claude not on PATH after install"; return 1; }
}

install_hyperloom() {
  local wheel="${LEG_WHEEL:-}"
  if [ -z "$wheel" ]; then
    local wheel_dir="$ROOT/wheel"
    rm -rf "$wheel_dir"; mkdir -p "$wheel_dir"
    log "building the wheel from $SRC_DIR"
    pip wheel --no-input --no-deps --wheel-dir "$wheel_dir" "$SRC_DIR" >"$ROOT/pip-wheel.log" 2>&1 \
      || { log "ERROR: wheel build failed (see $ROOT/pip-wheel.log)"; return 1; }
    local built=("$wheel_dir"/hyperloom_inference_optimizer-*.whl)
    wheel="${built[0]}"
  fi
  [ -f "$wheel" ] || { log "ERROR: no wheel at $wheel"; return 1; }
  log "pip install $(basename "$wheel") --target $ROOT"
  pip install --no-input --target "$ROOT" "$wheel" >"$ROOT/pip-install.log" 2>&1 \
    || { log "ERROR: wheel install failed (see $ROOT/pip-install.log)"; return 1; }
}

# Writes the runner's keys with this start's values (a passthrough key unset this
# time is dropped) and keeps every other line of an existing .env: a rerun of the
# attempt reuses the workspace and its agent.log, and finds setup's lines here.
# Read first and written in place, so only .env ever holds the key the EXIT trap scrubs.
write_dotenv() {
  local k old=""
  [ -f "$ENV_FILE" ] && old="$(cat "$ENV_FILE")"
  ( umask 077
    {
      echo "ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}"
      echo "ANTHROPIC_BASE_URL=${ANTHROPIC_BASE_URL}"
      echo "CLAUDE_MODEL=${CLAUDE_MODEL}"
      for k in $PASSTHROUGH_KEYS; do
        # Double-quoted: a header value carries a space and a colon.
        [ -n "${!k:-}" ] && printf '%s="%s"\n' "$k" "${!k}"
      done
      echo "USER_DATA_PATH=${USER_DATA_PATH}"
      echo "HYPERLOOM_KB_HOME=${HYPERLOOM_KB_HOME}"
      echo "HYPERLOOM_RUN_MODE=baremetal"
      echo "FRAMEWORK=${BACKEND}"
      echo "MODEL_PATH=${MODEL_PATH}"
    } | awk -F= -v passthrough="$PASSTHROUGH_KEYS" '
      BEGIN { split(passthrough, keys, " "); for (i in keys) owned[keys[i]] = 1 }
      NR == FNR { owned[$1] = 1; print; next }
      !($1 in owned)' - <(printf '%s' "$old") > "$ENV_FILE"
  )
}

scrub_dotenv() {
  local k
  [ -f "$ENV_FILE" ] || return 0
  for k in $SECRET_KEYS; do sed -i "/^${k}=/d" "$ENV_FILE" 2>/dev/null || true; done
}

# Extra env for the agent's turns only (see use_setup_venv); the runner's own
# helpers keep the caller's PATH.
AGENT_ENV=()

agent_turn() {
  # No background tasks: a turn's background shell is torn down with the turn, and
  # the demo prompt then launches the session with `setsid nohup` instead.
  # CLAW_SESSION_ID stays in the env: the session writes it into its MB-manifest.json.
  env ${AGENT_ENV[@]+"${AGENT_ENV[@]}"} CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1 \
    claude --print --dangerously-skip-permissions "$@" >>"$AGENT_LOG" 2>&1
}

SETUP_RESUME_NUDGE='Your previous turn ended before setup finished. Do NOT restart anything that is already running. Check on the install you launched: if it is still in progress, keep monitoring it and only answer once it has finished. Once it has finished successfully, complete any remaining setup steps and then reply with exactly the completion line the setup instructions asked for. If it has failed, report the failure.'
DEMO_RESUME_NUDGE='Your previous turn ended without leaving a running hyperloom run session behind, and nothing has been written under the workspace since, so the work is not progressing. Do NOT fabricate a result. First, if "$REPO_ROOT/run_env.sh" exists, run the hyperloom-run Health check with RUN_ENV set to that file: if it prints starting=true, the session is still starting, so do NOT launch again; wait and run the Health check again until it names the pid. Otherwise finish the launch in THIS turn: complete the install if it is still needed, start hyperloom run detached with setsid nohup, RUN_ENV="$REPO_ROOT/run_env.sh" and --launch-info-file "$REPO_ROOT/launch-info.json" so it survives the end of this turn, then confirm that file exists, the session_dir it names exists and its pid is alive, and report them.'

# "complete" once the agent has printed the completion line as a line of its own
# and the installer has finished; "unfinished" when it printed the line but the
# installer did not finish; nothing until it prints the line, which may come
# wrapped in backticks or asterisks. A sentence quoting the line ("not reporting
# `setup complete: ...`") is not a report. The installer
# has finished when .env holds HYPERLOOM_FRAMEWORK_ENV: only write_runtime_dotenv
# in install_baremetal.sh writes that key, as the last step of a successful
# install (--install-framework none included), and write_dotenv only keeps it from
# an earlier start, so its FRAMEWORK line cannot stand in for a setup that failed.
setup_state() {
  grep -qiE "^[[:space:]]*[\`*]*setup complete: (baremetal|docker)/${BACKEND}[\`*]*[[:space:]]*\$" "$AGENT_LOG" || return 0
  if grep -q '^HYPERLOOM_FRAMEWORK_ENV=' "$ENV_FILE"; then echo complete; else echo unfinished; fi
}

# Setup: resume one session until setup_state is complete, bounded by an overall
# deadline, a no-progress window and a turn count.
run_setup() {
  local deadline="${LEG_SETUP_DEADLINE_S:-2700}" stall="${LEG_SETUP_STALL_S:-600}"
  local max_turns="${LEG_SETUP_MAX_TURNS:-30}" turn=0 now idle
  while :; do
    turn=$(( turn + 1 ))
    if [ "$turn" = 1 ]; then
      log "setup turn 1 (session $SESSION_UUID)"
      agent_turn --session-id "$SESSION_UUID" < "$SETUP_PROMPT" \
        || log "WARN: setup turn 1 exited non-zero; anything it detached keeps running"
    else
      log "setup turn $turn (resuming $SESSION_UUID)"
      if ! printf '%s\n' "$SETUP_RESUME_NUDGE" | agent_turn --resume "$SESSION_UUID"; then
        log "WARN: could not resume $SESSION_UUID; re-feeding the setup prompt"
        agent_turn < "$SETUP_PROMPT" || true
      fi
    fi
    case "$(setup_state)" in
      complete) log "setup reported complete on turn $turn"; return 0 ;;
      unfinished)
        log "ERROR: the agent reported setup complete but install_baremetal.sh never finished (no HYPERLOOM_FRAMEWORK_ENV in .env)"
        return 1 ;;
    esac
    now="$(date +%s)"; idle="$(leg_idle_s "$LEG_T0" "$now")"
    if [ "$idle" -ge "$stall" ]; then log "ERROR: setup stalled, nothing written for ${idle}s"; return 1; fi
    if [ $(( now - LEG_T0 )) -ge "$deadline" ]; then log "ERROR: setup incomplete after ${deadline}s ($turn turns)"; return 1; fi
    if [ "$turn" -ge "$max_turns" ]; then log "ERROR: setup incomplete after $max_turns turns"; return 1; fi
    log "WARN: setup turn $turn ended early (idle ${idle}s); resuming"
    sleep "${LEG_TURN_GAP_S:-30}"
  done
}

# Puts the interpreter setup installed the framework into (the VIRTUAL_ENV it wrote
# to .env) first on the demo turns' PATH, as activating it would. A scheduler that
# replaces the image's PATH drops the image's own venv, and the launch then picks a
# python3 without the framework, so the baseline fails on an import.
use_setup_venv() {
  local venv
  venv="$(sed -n 's/^VIRTUAL_ENV=//p' "$ENV_FILE" | tail -n 1)"
  venv="${venv%\"}"; venv="${venv#\"}"
  [ -n "$venv" ] && [ -x "$venv/bin/python3" ] || return 0
  AGENT_ENV=("PATH=$venv/bin:$PATH" "VIRTUAL_ENV=$venv")
  log "demo uses setup's interpreter $venv/bin/python3"
}

# Demo: one resumed turn launches `hyperloom run` detached; then poll the session the
# launch-info file names until session_verdict has a verdict. A launch that left
# nothing running is re-driven a bounded number of times.
run_demo() {
  local interval="${LEG_WAIT_INTERVAL_S:-45}" grace="${LEG_STALL_GRACE_S:-600}"
  local deadline="${LEG_DEADLINE_S:-$(( HOURS * 3600 + 3600 ))}" max_redrives="${LEG_DEMO_REDRIVES:-5}"
  local start now elapsed grace_ts pid="" sdir="" verdict redrives=0 launched=()
  log "demo ${HOURS}h turn (resuming $SESSION_UUID)"
  if ! agent_turn --resume "$SESSION_UUID" < "$DEMO_PROMPT"; then
    log "WARN: could not resume $SESSION_UUID for the demo; running it standalone"
    agent_turn < "$DEMO_PROMPT" || true
  fi
  start="$(date +%s)"; grace_ts="$start"
  while :; do
    now="$(date +%s)"; elapsed=$(( now - start ))
    if [ -z "$sdir" ]; then
      mapfile -t launched < <(launched_session)
      if [ "${#launched[@]}" -eq 2 ]; then
        pid="${launched[0]}"; sdir="${launched[1]}"
        log "session dir: $sdir (pid $pid)"
      elif [ "$(leg_idle_s "$grace_ts" "$now")" -ge "$grace" ]; then
        if [ "$redrives" -ge "$max_redrives" ]; then
          log "ERROR: no launch-info.json after $redrives demo re-drive(s)"; return 1
        fi
        redrives=$(( redrives + 1 ))
        log "WARN: no launch-info.json and no progress; re-driving the launch ($redrives/$max_redrives)"
        if ! printf '%s\n' "$DEMO_RESUME_NUDGE" | agent_turn --resume "$SESSION_UUID"; then
          agent_turn < "$DEMO_PROMPT" || true
        fi
        grace_ts="$(date +%s)"
        continue
      fi
    fi
    if [ -n "$sdir" ]; then
      verdict="$(session_verdict "$sdir" "$pid")"
      case "$verdict" in
        PASS*) log "PASS: ${verdict#PASS } after ${elapsed}s"; return 0 ;;
        FAIL*) log "FAIL: ${verdict#FAIL }"; return 1 ;;
      esac
    fi
    if [ "$elapsed" -ge "$deadline" ]; then
      log "ERROR: no MB-report.json within ${deadline}s (session dir: ${sdir:-none})"; return 1
    fi
    sleep "$interval"
  done
}

main() {
  if [ "${1:-}" = --resolve ]; then
    [ "$#" -eq 2 ] || die_usage "usage: run-leg.sh --resolve <leg-id>"
    resolve_leg "$2"; print_resolution; return 0
  fi
  [ "$#" -eq 1 ] || die_usage "usage: run-leg.sh <leg-id> | --resolve <leg-id>"
  resolve_leg "$1"
  require_env

  ROOT="${LEG_WORK_DIR%/}/${CI_VERSION}/${LEG}"
  mkdir -p "$ROOT" "$USER_DATA_PATH"
  # The workspace holds the leg's credential .env, which setup refuses to read
  # from a directory its group or others can write (see Secrets above).
  chmod go-w "$ROOT" 2>/dev/null \
    || die_usage "cannot make the leg workspace $ROOT writable by this account alone (is it another account's?)"
  # One runner per workspace: a second start would drive the same session twice.
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$ROOT/.run-leg.lock"
    flock -n 9 || { log "ERROR: another run-leg.sh holds $ROOT"; exit 2; }
  fi
  ENV_FILE="$ROOT/.env"
  # The demo prompt has `hyperloom run` write it, as $REPO_ROOT/launch-info.json.
  LAUNCH_INFO="$ROOT/launch-info.json"
  AGENT_LOG="$ROOT/agent.log"
  RUN_LOG="$ROOT/run-leg.log"
  # The leg's own Experience KB: a shared session root would otherwise put every
  # leg's service on one home, which serves one service at a time.
  export HYPERLOOM_KB_HOME="${HYPERLOOM_KB_HOME:-$ROOT/experience-kb}"
  LEG_T0="$(date +%s)"
  SESSION_UUID="$(leg_session_uuid "$LEG" "$CI_VERSION")"
  trap scrub_dotenv EXIT

  if [ -n "${LEG_PATH_PREFIX:-}" ]; then export PATH="${LEG_PATH_PREFIX}:${PATH}"; fi
  log "leg=$LEG scenario=$SCENARIO backend=$BACKEND hours=$HOURS model=$MODEL_PATH"
  log "workspace=$ROOT user_data_path=$USER_DATA_PATH claw_session=$([ -n "${CLAW_SESSION_ID:-}" ] && echo set || echo unset) hf_token=$([ -n "${HF_TOKEN:-}" ] && echo set || echo unset)"
  log "python3=$(command -v python3 || echo none)$([ -n "${LEG_PATH_PREFIX:-}" ] && echo " path_prefix=$LEG_PATH_PREFIX")"
  log "setup_prompt=${SETUP_PROMPT#"$SRC_DIR"/} demo_prompt=${DEMO_PROMPT#"$SRC_DIR"/}"

  ensure_claude_cli
  install_hyperloom
  write_dotenv

  # The session records its code revision from the checkout it runs from, and the
  # wheel installed into the workspace is not one.
  if [ -z "${HYPERLOOM_CODE_REVISION:-}" ]; then
    HYPERLOOM_CODE_REVISION="$(git -C "$SRC_DIR" rev-parse --short HEAD 2>/dev/null || true)"
  fi
  if [ -n "$HYPERLOOM_CODE_REVISION" ]; then
    export HYPERLOOM_CODE_REVISION
    log "code_revision=$HYPERLOOM_CODE_REVISION"
  else
    log "WARN: no code revision: $SRC_DIR is not a git checkout and HYPERLOOM_CODE_REVISION is unset"
  fi

  # The claude CLI reads ANTHROPIC_MODEL, not Hyperloom's CLAUDE_MODEL.
  export ANTHROPIC_MODEL="$CLAUDE_MODEL" ANTHROPIC_SMALL_FAST_MODEL="$CLAUDE_MODEL"
  export IS_SANDBOX=1 REPO_ROOT="$ROOT" PYTHONPATH="$ROOT:${PYTHONPATH:-}"
  cd "$ROOT"

  # A rerun of the same attempt reuses the workspace: an earlier launch's file must
  # not name the session this one is judged by.
  rm -f "$LAUNCH_INFO"
  run_setup || exit 1
  use_setup_venv
  run_demo || exit 1
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
