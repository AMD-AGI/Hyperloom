#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Runs ONE pre-release validation leg of Hyperloom 2.0, inside an environment that already IS the leg's own: one
# container of the serving image with the leg's GPU (whoever scheduled it chose both). From the leg id alone it
# derives the scenario, the framework and the hours, installs this checkout into a workspace of the leg's own,
# drives a coding agent through the setup prompt and the demo prompt with `claude --print` (one session, resumed;
# a turn that ended early is nudged), and waits for the campaign to end. The leg passes when the session's
# reports say the campaign completed.
#
# It is Hyperloom 1.x's runner with 1.x's contract: the same leg ids, exit codes and variables. What differs is
# what 2.0 itself changed: no `.env` is written (2.0 reads none, so the credential stays in this process's
# environment and reaches the agent's turns through it), and the end of a campaign is read from the session's
# reports, where 1.x read a `stop_reason` from `state.json`.
#
# Usage:
#   run-leg.sh <leg-id>              run the leg; exit 0 = pass, 1 = fail, 2 = bad input
#   run-leg.sh --resolve <leg-id>    print what the leg resolves to and exit; needs no environment
#
# Leg id: (baremetal|docker)-(sglang|vllm|atom)[-forge]-(3h|12h), as in 1.x. `docker-*` means the framework's
# image is the container this runs in, not a container the leg starts. `baremetal-*` means a host that has ROCm
# and a python3 whose torch is built for ROCm, and no framework: the leg's setup installs it
# (`hyperloom setup --install-framework`), into LEG_FRAMEWORK_DIR where it needs a place of its own. 2.0 runs
# the sglang and vllm legs of both: the 3-hour ones (Qwen3-8B, bf16, no kernel work) and the 12-hour ones
# (Qwen3-14B-FP8, kernel work too). A 12-hour leg needs an environment that lasts the whole demo: the runner
# carries no campaign from one scheduler's job to the next. Every other id of 1.x's matrix is refused by
# --resolve, by name, with what it waits for.
#
# Required environment (no defaults: every location, model and credential comes from the caller):
#   CI_VERSION       unique id of this attempt; it keys the workspace and the agent's session, so a new attempt
#                    never resumes an old conversation
#   LEG_WORK_DIR     writable root; the leg's workspace is LEG_WORK_DIR/CI_VERSION/<leg>
#   USER_DATA_PATH   where Hyperloom's sessions go. It must be this leg's alone: the runner judges the newest
#                    session written under it since the leg began
#   LEG_MODEL_PATH   the model's directory for this leg, or
#   LEG_MODELS_DIR   a directory that holds Qwen3-8B/ (the 3-hour legs) and Qwen3-14B-FP8/ (the 12-hour legs)
#   CLAUDE_MODEL     the model of the coding agent and of the campaign's own agent
#   a credential     ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or CLAUDE_CODE_OAUTH_TOKEN (a gateway also needs
#                    ANTHROPIC_BASE_URL)
#   the engine       this checkout's arbor/ (the submodule, checked out), or HYPERLOOM_ENGINE_ROOT
# Optional: LEG_WHEEL (a wheel built before, in place of a build of this checkout; it must carry the engine, or
#   HYPERLOOM_ENGINE_ROOT must name one), LEG_PATH_PREFIX (prepended to PATH before anything runs: what the image's
#   own PATH puts first, for a scheduler whose container environment replaces it), LEG_PIP (the pip command, default
#   `python3 -m pip`), CLAUDE_CLI_VERSION (only when no `claude` is on PATH), HF_TOKEN,
#   LEG_FRAMEWORK_DIR (a bare-metal leg: where the framework's install may write, an absolute path this account
#   owns; the workspace's framework/ without it. A build from source is far quicker on a host's own disk),
#   LEG_REHEARSAL_HOURS (run the demo for this many hours in place of the leg's: a rehearsal, which is never the
#   leg's pass and says so), and the timing knobs LEG_SETUP_DEADLINE_S, LEG_SETUP_STALL_S, LEG_SETUP_MAX_TURNS,
#   LEG_TURN_GAP_S, LEG_WAIT_INTERVAL_S, LEG_STALL_GRACE_S, LEG_DEMO_REDRIVES, LEG_DEADLINE_S.
#
# Every agent turn runs with CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1: a turn's background shells end with the turn,
# so a campaign started that way dies the moment the runner moves on; without the option the skills launch it with
# `setsid nohup`. The runner logs to stdout and to its workspace's run-leg.log.
#
# Secrets: nothing here writes or prints a credential's value. The agent's output goes to the workspace's
# agent.log; a prompt tells the agent to print none.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${LEG_SRC_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
PROMPTS_DIR="$SCRIPT_DIR/prompts/pre-release"

LEG_ID_RE='^(baremetal|docker)-(sglang|vllm|atom)(-forge)?-(3h|12h)$'
CREDENTIALS="ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN CLAUDE_CODE_OAUTH_TOKEN"

log() {
  local line; line="[run-leg $(date -u +%H:%M:%S)] $*"
  echo "$line"
  # The caller's log may be shared by several legs; this copy is the leg's own.
  if [ -n "${RUN_LOG:-}" ]; then echo "$line" >>"$RUN_LOG" 2>/dev/null || true; fi
}
die_usage() { echo "run-leg: $*" >&2; exit 2; }

# Sets LEG SCENARIO BACKEND FORGE HOURS MODEL_NAME SETUP_PROMPT DEMO_PROMPT, or fails.
resolve_leg() {
  LEG="$1"
  [[ "$LEG" =~ $LEG_ID_RE ]] || die_usage "invalid leg id '$LEG' (expected (baremetal|docker)-(sglang|vllm|atom)[-forge]-(3h|12h))"
  SCENARIO="${BASH_REMATCH[1]}"
  BACKEND="${BASH_REMATCH[2]}"
  FORGE=0; [ -n "${BASH_REMATCH[3]}" ] && FORGE=1
  HOURS="${BASH_REMATCH[4]%h}"
  # What 2.0 cannot run yet, each by name. The order is the order a reader fixes them in.
  [ "$BACKEND" != atom ] || die_usage "leg '$LEG' is not in 2.0: Hyperloom 2.0 serves sglang and vllm only"
  [ "$FORGE" = 0 ] || die_usage "leg '$LEG' is not in 2.0 yet: no demo skill runs KernelForge"
  # Each demo has its model, as in 1.x.
  case "$HOURS" in
    3) MODEL_NAME=Qwen3-8B ;;
    12) MODEL_NAME=Qwen3-14B-FP8 ;;
  esac
  # Each scenario has its setup: an image brings its framework, and a host with none has it installed.
  case "$SCENARIO" in
    baremetal) SETUP_PROMPT="$PROMPTS_DIR/setup-baremetal-${BACKEND}.md" ;;
    *) SETUP_PROMPT="$PROMPTS_DIR/setup-image-${BACKEND}.md" ;;
  esac
  DEMO_PROMPT="$PROMPTS_DIR/demo-${HOURS}h.md"
  [ -f "$SETUP_PROMPT" ] || die_usage "leg '$LEG' has no setup prompt ($SETUP_PROMPT)"
  [ -f "$DEMO_PROMPT" ] || die_usage "leg '$LEG' has no demo prompt ($DEMO_PROMPT)"
}

print_resolution() {
  printf 'leg=%s\nscenario=%s\nbackend=%s\nforge=%s\nhours=%s\nmodel=%s\nsetup_prompt=%s\ndemo_prompt=%s\n' \
    "$LEG" "$SCENARIO" "$BACKEND" "$FORGE" "$HOURS" "$MODEL_NAME" \
    "${SETUP_PROMPT#"$SRC_DIR"/}" "${DEMO_PROMPT#"$SRC_DIR"/}"
}

require_env() {
  local missing=() k credential=""
  for k in CI_VERSION LEG_WORK_DIR USER_DATA_PATH CLAUDE_MODEL; do
    [ -n "${!k:-}" ] || missing+=("$k")
  done
  for k in $CREDENTIALS; do [ -z "${!k:-}" ] || credential="$k"; done
  [ -n "$credential" ] || missing+=("a credential (${CREDENTIALS// /, })")
  [ -n "${LEG_MODEL_PATH:-}${LEG_MODELS_DIR:-}" ] || missing+=("LEG_MODEL_PATH or LEG_MODELS_DIR")
  [ "${#missing[@]}" -eq 0 ] || die_usage "missing required env: ${missing[*]}"
  case "$CI_VERSION" in */*|.|..) die_usage "CI_VERSION must be a single path segment" ;; esac
  for k in LEG_WORK_DIR USER_DATA_PATH LEG_FRAMEWORK_DIR; do
    case "${!k:-/}" in /*) ;; *) die_usage "$k must be an absolute path" ;; esac
  done
  MODEL_PATH="${LEG_MODEL_PATH:-${LEG_MODELS_DIR%/}/$MODEL_NAME}"
  [ -f "$MODEL_PATH/config.json" ] || die_usage "no config.json under the model path $MODEL_PATH"
  if [ -n "${LEG_REHEARSAL_HOURS:-}" ]; then
    [[ "$LEG_REHEARSAL_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]] || die_usage "LEG_REHEARSAL_HOURS must be a number of hours"
  fi
  # The engine: a campaign cannot run without it, and a public clone of this tree has none.
  ENGINE_ROOT="${HYPERLOOM_ENGINE_ROOT:-$SRC_DIR/arbor}"
  if [ -z "${LEG_WHEEL:-}" ] || [ -n "${HYPERLOOM_ENGINE_ROOT:-}" ]; then
    [ -f "$ENGINE_ROOT/arbor/__init__.py" ] \
      || die_usage "no engine at $ENGINE_ROOT: check out this tree's arbor/ submodule, or set HYPERLOOM_ENGINE_ROOT"
  fi
}

# Prints the key's value in a JSON file, or the default when the key is missing, null, false or the file cannot be
# read. python3, not jq: some framework images cannot install jq.
json_field() {
  python3 - "$1" "$2" "$3" 2>/dev/null <<'PY'
import json, sys

path, key, default = sys.argv[1:4]
try:
    with open(path) as fh:
        value = json.load(fh).get(key)
except Exception:
    value = None
print(default if value is None or value is False or value == "" else value)
PY
}

# Deterministic UUID from (leg, attempt): version nibble 4, variant nibble 8.
leg_session_uuid() {
  local h; h="$(printf '%s|%s' "$1" "$2" | sha1sum | cut -c1-32)"
  printf '%s-%s-4%s-8%s-%s' "${h:0:8}" "${h:8:4}" "${h:12:3}" "${h:15:3}" "${h:18:12}"
}

# Seconds since the newest file under the workspace, the session root or the framework's install was written,
# floored at $1 so that a previous attempt's files never count as progress.
leg_idle_s() {
  local since="$1" now="$2" last
  # awk reads all input: `sort | head` would SIGPIPE on a large tree and, under pipefail, end the runner.
  last="$(find "$ROOT" "$USER_DATA_PATH" ${LEG_FRAMEWORK_DIR:+"$LEG_FRAMEWORK_DIR"} -type f -printf '%T@\n' 2>/dev/null \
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

# The workspace gets the package as a user gets it: `pip install --target`. A build of this checkout carries the
# engine (HYPERLOOM_WHEEL_ENGINE=1), from an unpacked copy of the tree, since a build writes beside its sources.
install_hyperloom() {
  local pip="${LEG_PIP:-python3 -m pip}" what="${LEG_WHEEL:-}"
  if [ -z "$what" ]; then
    what="$ROOT/src"
    rm -rf "$what"; mkdir -p "$what"
    log "copying the tree at $SRC_DIR for a build that carries the engine at $ENGINE_ROOT"
    if git -C "$SRC_DIR" rev-parse --git-dir >/dev/null 2>&1; then
      git -C "$SRC_DIR" archive HEAD | tar -x -C "$what"
    else
      tar -c -C "$SRC_DIR" --exclude=./hyperloom-1.0 --exclude=./arbor --exclude=./build --exclude=./.git . | tar -x -C "$what"
    fi
    export HYPERLOOM_WHEEL_ENGINE=1 HYPERLOOM_WHEEL_ENGINE_ROOT="$ENGINE_ROOT"
  else
    [ -f "$what" ] || { log "ERROR: no wheel at $what"; return 1; }
  fi
  log "pip install $(basename "$what") --target $ROOT"
  # shellcheck disable=SC2086  # the pip command may be several words
  $pip install --no-input --disable-pip-version-check --no-deps --target "$ROOT" "$what" >"$ROOT/pip-install.log" 2>&1 \
    || { log "ERROR: the install failed (see $ROOT/pip-install.log)"; return 1; }
  unset HYPERLOOM_WHEEL_ENGINE HYPERLOOM_WHEEL_ENGINE_ROOT
}

agent_turn() {
  # No background tasks: a turn's background shell is torn down with the turn, and the skills then launch the
  # campaign with `setsid nohup` instead.
  env CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1 \
    claude --print --dangerously-skip-permissions "$@" >>"$AGENT_LOG" 2>&1
}

SETUP_RESUME_NUDGE='Your previous turn ended before setup finished. Do NOT restart anything that is already running. Check on the setup you launched: if it is still in progress, keep monitoring it and only answer once it has finished. Once it has finished successfully, complete any remaining setup steps and then reply with exactly the completion line the setup instructions asked for. If it has failed, report the failure.'
DEMO_RESUME_NUDGE='Your previous turn ended without leaving a running campaign behind, and nothing has been written under the workspace since, so the work is not progressing. Do NOT fabricate a result. Finish the launch in THIS turn: start hyperloom optimize detached with setsid nohup so it survives the end of this turn, then confirm the HYPERLOOM_LAUNCH line is in its log and report the session directory it names.'

# Setup: resume one session until it prints the completion line, bounded by an overall deadline, a no-progress
# window and a turn count. A bare-metal leg's setup installs the framework, which may be a build from source: it
# gets two hours, and half an hour in which a build may write nothing where the runner looks.
run_setup() {
  local deadline="${LEG_SETUP_DEADLINE_S:-2700}" stall="${LEG_SETUP_STALL_S:-600}"
  local max_turns="${LEG_SETUP_MAX_TURNS:-30}" turn=0 now idle
  if [ "$SCENARIO" = baremetal ]; then
    deadline="${LEG_SETUP_DEADLINE_S:-7200}"; stall="${LEG_SETUP_STALL_S:-1800}"
  fi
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
    if grep -qiE "setup complete: ${SCENARIO}/${BACKEND}" "$AGENT_LOG"; then
      log "setup reported complete on turn $turn"; return 0
    fi
    now="$(date +%s)"; idle="$(leg_idle_s "$LEG_T0" "$now")"
    if [ "$idle" -ge "$stall" ]; then log "ERROR: setup stalled, nothing written for ${idle}s"; return 1; fi
    if [ $(( now - LEG_T0 )) -ge "$deadline" ]; then log "ERROR: setup incomplete after ${deadline}s ($turn turns)"; return 1; fi
    if [ "$turn" -ge "$max_turns" ]; then log "ERROR: setup incomplete after $max_turns turns"; return 1; fi
    log "WARN: setup turn $turn ended early (idle ${idle}s); resuming"
    sleep "${LEG_TURN_GAP_S:-30}"
  done
}

# After setup the Python that serves may be an environment's own: a vLLM install goes into one. The skills take
# `python3` from PATH, so the demo's turns get that environment's directory first, as 1.x's runner gave them the
# interpreter its setup had made. What setup kept is asked of setup itself, which names such a Python in a comment.
use_setup_python() {
  local python dir
  python="$(python3 -m hyperloom setup --print-env 2>/dev/null \
            | sed -n 's/^# the framework is in an environment of its own: run Hyperloom with //p' | tail -n 1 || true)"
  [ -n "$python" ] || return 0
  dir="$(dirname "$python")"
  if [ ! -x "$dir/python3" ]; then
    log "WARN: setup names $python, and $dir holds no python3: the demo keeps the leg's own"; return 0
  fi
  export PATH="$dir:$PATH"
  log "the demo uses the Python setup installed the framework for: $dir/python3"
}

# The newest session this attempt made: the directory of the newest manifest.json written since the leg began that
# is a session's. The front door makes optimizer_runs/ with the session, before it writes the manifest; a file of
# that name elsewhere is not one (the staged benchmark tools, which setup puts under the same root, hold some).
find_session_dir() {
  local dir
  find "$USER_DATA_PATH" -mindepth 2 -type f -name manifest.json -newermt "@$LEG_T0" -printf '%T@ %h\n' 2>/dev/null \
    | sort -rn | while read -r _ dir; do
        if [ -d "$dir/optimizer_runs" ]; then printf '%s\n' "$dir"; break; fi
      done || true
}

# How the campaign in $1 ended: nothing while it has not, else the status its reports give it. The engine writes
# its end (engine/exit.json) first and the front door the reports after, so a report older than that end is one
# somebody wrote while the campaign ran, and says nothing of how it ended.
session_verdict() {
  local sdir="$1" end="$1/engine/exit.json" final="$1/reports/final.json"
  [ -f "$end" ] && [ -f "$final" ] && [ ! "$final" -ot "$end" ] || return 0
  json_field "$final" status unknown
}

# The demo prompt as the agent gets it. A rehearsal adds its hours as one more instruction.
demo_prompt() {
  cat "$DEMO_PROMPT"
  if [ -n "${LEG_REHEARSAL_HOURS:-}" ]; then
    printf '\n## Rehearsal\n\nThis run is a rehearsal. Use `--max-hours %s` in place of the hours the demo skill gives, and change nothing else.\n' \
      "$LEG_REHEARSAL_HOURS"
  fi
}

# Demo: one resumed turn launches the campaign detached; then poll the session until its campaign has ended. A
# launch that left nothing running is re-driven a bounded number of times.
run_demo() {
  local interval="${LEG_WAIT_INTERVAL_S:-45}" grace="${LEG_STALL_GRACE_S:-600}"
  local hours="${LEG_REHEARSAL_HOURS:-$HOURS}" max_redrives="${LEG_DEMO_REDRIVES:-5}"
  local deadline start now elapsed grace_ts sdir="" status redrives=0
  deadline="${LEG_DEADLINE_S:-$(python3 -c 'import sys; print(int(float(sys.argv[1]) * 3600 + 3600))' "$hours")}"
  log "demo ${hours}h turn (resuming $SESSION_UUID)"
  if ! demo_prompt | agent_turn --resume "$SESSION_UUID"; then
    log "WARN: could not resume $SESSION_UUID for the demo; running it standalone"
    demo_prompt | agent_turn || true
  fi
  start="$(date +%s)"; grace_ts="$start"
  while :; do
    now="$(date +%s)"; elapsed=$(( now - start ))
    if [ -z "$sdir" ]; then
      sdir="$(find_session_dir)"
      if [ -n "$sdir" ]; then
        log "session dir: $sdir"
      elif [ "$(leg_idle_s "$grace_ts" "$now")" -ge "$grace" ]; then
        if [ "$redrives" -ge "$max_redrives" ]; then
          log "ERROR: no session after $redrives demo re-drive(s)"; return 1
        fi
        redrives=$(( redrives + 1 ))
        log "WARN: no session and no progress; re-driving the launch ($redrives/$max_redrives)"
        if ! printf '%s\n' "$DEMO_RESUME_NUDGE" | agent_turn --resume "$SESSION_UUID"; then
          demo_prompt | agent_turn || true
        fi
        grace_ts="$(date +%s)"
        continue
      fi
    fi
    if [ -n "$sdir" ]; then
      status="$(session_verdict "$sdir")"
      if [ -n "$status" ]; then
        local why; why="$(json_field "$sdir/reports/final.json" stop_reason unknown)"
        if [ "$status" != completed ]; then log "FAIL: the campaign's status is $status ($why)"; return 1; fi
        if [ -n "${LEG_REHEARSAL_HOURS:-}" ]; then
          log "REHEARSAL PASS: the campaign completed ($why) after ${elapsed}s of a ${hours}h rehearsal. This is not the leg's pass"
        else
          log "PASS: the campaign completed ($why) after ${elapsed}s"
        fi
        return 0
      fi
    fi
    if [ "$elapsed" -ge "$deadline" ]; then
      log "ERROR: the campaign had not ended within ${deadline}s (session dir: ${sdir:-none})"; return 1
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
  # One runner per workspace: a second start would drive the same session twice.
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$ROOT/.run-leg.lock"
    flock -n 9 || { log "ERROR: another run-leg.sh holds $ROOT"; exit 2; }
  fi
  AGENT_LOG="$ROOT/agent.log"
  RUN_LOG="$ROOT/run-leg.log"
  LEG_T0="$(date +%s)"
  SESSION_UUID="$(leg_session_uuid "$LEG" "$CI_VERSION")"

  if [ -n "${LEG_PATH_PREFIX:-}" ]; then export PATH="${LEG_PATH_PREFIX}:${PATH}"; fi
  log "leg=$LEG scenario=$SCENARIO backend=$BACKEND forge=$FORGE hours=$HOURS model=$MODEL_PATH"
  log "workspace=$ROOT user_data_path=$USER_DATA_PATH rehearsal=${LEG_REHEARSAL_HOURS:-no} hf_token=$([ -n "${HF_TOKEN:-}" ] && echo set || echo unset)"
  log "python3=$(command -v python3 || echo none)$([ -n "${LEG_PATH_PREFIX:-}" ] && echo " path_prefix=$LEG_PATH_PREFIX")"
  log "setup_prompt=${SETUP_PROMPT#"$SRC_DIR"/} demo_prompt=${DEMO_PROMPT#"$SRC_DIR"/}"

  ensure_claude_cli
  install_hyperloom

  # What the skills read from the shell. 2.0 reads no .env: these, and the credential the caller exported, reach
  # the agent's turns through this process's environment.
  export FRAMEWORK="$BACKEND" MODEL_PATH USER_DATA_PATH
  # A wheel that carries no engine runs with the one the caller named.
  if [ -n "${HYPERLOOM_ENGINE_ROOT:-}" ]; then export HYPERLOOM_ENGINE_ROOT; fi
  # The claude CLI reads ANTHROPIC_MODEL, not Hyperloom's CLAUDE_MODEL.
  export ANTHROPIC_MODEL="$CLAUDE_MODEL" ANTHROPIC_SMALL_FAST_MODEL="$CLAUDE_MODEL"
  export IS_SANDBOX=1 REPO_ROOT="$ROOT" PYTHONPATH="$ROOT:${PYTHONPATH:-}"
  # A host with no framework: the one place this leg's install may write. The setup prompt puts vLLM's own
  # environment and the installer's checkouts under it, and a build of vLLM from source is made there.
  if [ "$SCENARIO" = baremetal ]; then
    export LEG_FRAMEWORK_DIR="${LEG_FRAMEWORK_DIR:-$ROOT/framework}"
    mkdir -p "$LEG_FRAMEWORK_DIR"
    if [ "$BACKEND" = vllm ]; then export VLLM_ROOT="${VLLM_ROOT:-$LEG_FRAMEWORK_DIR/vllm}"; fi
    log "framework_dir=$LEG_FRAMEWORK_DIR"
  fi
  cd "$ROOT"

  run_setup || exit 1
  use_setup_python
  run_demo || exit 1
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
