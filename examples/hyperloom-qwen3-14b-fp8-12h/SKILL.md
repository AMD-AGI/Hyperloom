---
name: hyperloom-qwen3-14b-fp8-12h
description: Run a 12-hour Hyperloom Qwen3-14B-FP8 session with hyperloom run on SGLang, vLLM or ATOM. Use when the user wants a medium-length Hyperloom demo on the local AMD ROCm environment.
---

# Hyperloom Qwen3-14B-FP8 12h Run

This skill gives the workload preset, the model and the container for a 12-hour
Qwen3-14B-FP8 demo. Load the `hyperloom-run` skill (source checkout:
`@src/hyperloom/skills/hyperloom-run/SKILL.md`) and follow it for the rest: its
sections named below own the checks before the launch, the launch, the health check,
watching the session, the report and resume.

The serving framework is `sglang`, `vllm` or `atom`. SGLang and vLLM follow the
sections below as written. For ATOM (`FRAMEWORK=atom`, or the user asked for
ATOM, including a Docker run whose container has not been detected yet), use the
[ATOM](#atom) section for the execution shell, run mode, setup and Python; the
[Workload Preset](#workload-preset), [Model](#model) and [Run It](#run-it) apply to
ATOM unchanged.

Start every shell, inside Docker too, with `hyperloom-run` § Execution shell. It loads
`.env`, which `/hyperloom-setup` wrote: LLM keys and base URLs, `FRAMEWORK`,
`USER_DATA_PATH`, `HF_TOKEN`. Do not copy secret values into the prompt, terminal
output, reports or logs. Do not modify `USER_DATA_PATH`.

## Run Mode

Resolve the run mode before launching:

1. If `HYPERLOOM_RUN_MODE=baremetal` or it is unset, run this demo directly on the host.
2. If `HYPERLOOM_RUN_MODE=docker`, this skill owns the Docker setup. Ask the user whether they want a `vllm` or `sglang` Docker image unless `HYPERLOOM_IMAGE` is already set. Use a ROCm image that already contains the selected framework; do not install the framework inside Docker.

In docker mode:
- If `hyperloom-setup` already ran, do **not** re-run setup on the host.
- Read `HYPERLOOM_DOCKER_TARGET_HOST` from `.env` when present. If it names a
  host different from `$(hostname)`, first SSH to that host and continue this
  Docker setup there; do not start Docker on the login/current host.
- Always run setup **inside the container** after `docker run`.
- Pass `--install-framework none --yes` in the container (ROCm/framework comes from
  the image). Do **not** use `--skip-base-check` — let Phase 1 preflight validate
  the container environment.
- Do not launch the session on the host.

Before replacing a failed or abandoned demo run (`docker run`, `install.sh`, or a new
launch), run the GPU probe in `hyperloom-run` § Before every launch on the **docker
host** and the host check where the session runs; never skip the user-approval step
when the GPU probe or the host check finds a prior workload.

Suggested Docker images:

- `vllm`: `docker.io/vllm/vllm-openai-rocm:v0.35.0-rocm101`
- `sglang` MI300X: `docker.io/lmsysorg/sglang-rocm:v1.0.0-rocm10-mi30x-20261206`
- `sglang` MI355X: `docker.io/lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206`
- `atom`: see [ATOM Docker container](#atom-docker-container)

In Docker mode, start a long-running container on `HYPERLOOM_DOCKER_TARGET_HOST`
(or the current host when it is unset) before running setup or the session:

```bash
export REPO_ROOT="$(pwd -P)"
docker run -d \
  --name "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}" \
  --shm-size "${HYPERLOOM_SHM_SIZE:-64g}" \
  --entrypoint tail \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add video \
  -v "$REPO_ROOT:$REPO_ROOT" \
  "$HYPERLOOM_IMAGE" \
  -f /dev/null
```

Mount the Hyperloom workspace at the same absolute path (`-v "$REPO_ROOT:$REPO_ROOT"`) so paths in `.env`, logs, and session artifacts stay valid. If `USER_DATA_PATH` or a pre-downloaded model directory is outside the workspace, add matching `-v host_path:host_path` mounts before starting the container.

Then run the setup backend inside the container:

```bash
docker exec -w "$REPO_ROOT" "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}" bash -lc \
  'REPO_ROOT="$(pwd -P)"; PYTHONPATH="$REPO_ROOT" python3 -m hyperloom setup -- --install-framework none --yes'
```

Setup inside the container writes the image's framework to `FRAMEWORK` in `.env`.
Run every remaining command for this demo inside the same container with
`docker exec -e CLAW_SESSION_ID -w "$REPO_ROOT" ...`; `hyperloom-run` § Launch says how to launch through
`docker exec`.

When the demo is finished, ask the user whether to stop the container. If they say yes, run:

```bash
docker stop "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}"
```

## Workload Preset

Put this in the launch block of `hyperloom-run` § Launch, in place of its `RUN_FLAGS`
line:

```bash
RUN_FLAGS=(
  --framework "${FRAMEWORK:?FRAMEWORK missing from .env: run /hyperloom-setup (inside the container in docker mode)}"
  --tp 1 --conc 64 --isl 1024 --osl 1024
  --precision fp8
  --max-hours 12
)
```

- `--framework` comes from `.env`, where setup writes the framework it found, or from
  the ATOM execution shell, which sets `atom`: `hyperloom run` does not read
  `FRAMEWORK` from the environment.
- The concurrency sweep after CLOSE stays on; it runs outside the twelve hours.
- Leave `--gpu-type` out; the session reads the card. Do not add flags this preset
  does not list.

## Model

Before resolving or downloading any model, always ask the user which model path to use. Present the currently resolved option when `MODEL_PATH` is already set, and always offer a custom local path plus the demo default. Do not continue until the user chooses one.

Use this decision flow:

- If the user chooses the existing `MODEL_PATH`, inspect that path and use it only when it contains `config.json`; otherwise ask again for a valid path or the demo default.
- If the user provides a custom local path, export `MODEL_PATH` to that path and require `config.json` before launch.
- If the user chooses the demo default, set `MODEL_PATH=${REPO_ROOT}/.cache/hyperloom-models/Qwen3-14B-FP8` and download `Qwen/Qwen3-14B-FP8` there when `config.json` is not already present.

Do not assume the Hugging Face CLI exists; resolve or download the selected model with Python:

```bash
python -m pip install -U huggingface_hub
export REPO_ROOT="$(pwd -P)"
export MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/.cache/hyperloom-models/Qwen3-14B-FP8}"
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

target = Path(os.environ["MODEL_PATH"]).expanduser()
if (target / "config.json").is_file():
    print(f"Using existing model at {target.resolve()}")
else:
    snapshot_download(
        repo_id="Qwen/Qwen3-14B-FP8",
        local_dir=str(target),
    )
print(target.resolve())
PY
```

## Run It

Follow `hyperloom-run` in this order, in the run mode resolved above:

1. § Before every launch: install, the GPU probe, the host check.
2. Show the launch plan: model path and whether it is a local model or the downloaded
   default, run mode and container, the preset flags above, and `USER_DATA_PATH`. Get
   the user's go-ahead.
3. § Launch with the preset, then § Health check. Report the PID, `$RUN_LOG`, the
   launch-info file, the session directory and the health check result.
4. § Watching a running session on each status check the user asks for.
5. § How the session ended and § Report once it ends.

After the first launch, never start a new session for this demo: a stopped session is
resumed or finished as `hyperloom-run` § Resume or finish a stopped session says, with
the user's approval.

## ATOM

ATOM is an AMD out-of-tree serving engine that Hyperloom launches as
`python3 -m atom.entrypoints.openai_server`. The subsections below replace the
generic execution shell, run mode and setup for `FRAMEWORK=atom`; everything else
above applies unchanged.

### ATOM run mode

Follow the setup skill's **Run Mode Resolution**, shared with the vLLM/SGLang
workflow. Reuse the user's `HYPERLOOM_RUN_MODE` selection (`baremetal` or `docker`)
from setup, the caller, or `.env`. If no valid selection is available, ask the user
to choose before setup, container creation, or launch. Do not default to either mode
or infer a preference from the framework or a previous validation run.

- `docker`: run in an ATOM container on the selected development host.
- `baremetal`: run directly in that host's ATOM/ROCm Python environment. A
  development platform that is itself a container still counts as baremetal
  when no additional Docker container is started.

Export the selected `HYPERLOOM_RUN_MODE` in the execution shell and run only its
matching entry below; both entries use the same setup, runtime install and
launch steps.

### ATOM execution shell

In the chosen Hyperloom workspace, use the shared loader with caller exports
taking precedence. Repeat this preamble in each new execution shell, including
inside Docker, with the selected `HYPERLOOM_RUN_MODE` exported. Keep
`USER_DATA_PATH` unchanged; the loader handles readonly roots and Docker's host
Python isolation without a new shell.

```bash
set -e
export REPO_ROOT="$(pwd -P)"
INSTALL_SH="${REPO_ROOT}/hyperloom/host_setup/assets/install.sh"
if [ ! -f "$INSTALL_SH" ]; then
  INSTALL_SH="${REPO_ROOT}/src/hyperloom/host_setup/assets/install.sh"
fi
. "${INSTALL_SH%/*}/runtime_env.sh"
load_dotenv_no_clobber
export FRAMEWORK=atom
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${PYTHONPATH:-}"
```

### ATOM baremetal

After choosing direct execution, select the mode in that execution shell:

```bash
export HYPERLOOM_RUN_MODE=baremetal
```

Activate the existing ATOM environment, or select its executable with `PYTHON`;
if the environment has no ATOM yet, setup can install it (see
[ATOM Python and setup](#atom-python-and-setup)). Do not run any Docker commands.

### ATOM Docker container

Only after the user selects `HYPERLOOM_RUN_MODE=docker`: use the approved
`HYPERLOOM_DOCKER_TARGET_HOST`, or the current development host if unset. Do not
create containers or run setup or the session on a login host. Reuse completed setup
only in the actual execution environment, not a different host Python.

Suggested MI355X image: `docker.io/rocm/atom-dev:v0.1.7-rc0`; preserve an explicit
`HYPERLOOM_IMAGE`. Choose an image compatible with the target GPU.
After approval, mount the workspace at the same absolute path. Add matching
mounts for `USER_DATA_PATH` and any model directory outside the workspace:

```bash
export HYPERLOOM_RUN_MODE=docker
export REPO_ROOT="$(pwd -P)"
export HYPERLOOM_IMAGE="${HYPERLOOM_IMAGE:-docker.io/rocm/atom-dev:v0.1.7-rc0}"
docker run -d \
  --name "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}" \
  --shm-size "${HYPERLOOM_SHM_SIZE:-64g}" \
  --entrypoint tail \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add video \
  -v "$REPO_ROOT:$REPO_ROOT" \
  "$HYPERLOOM_IMAGE" \
  -f /dev/null
```

Enter the container and feed the ATOM steps below to Bash. This non-TTY form
forwards exported selections by name without printing their values; use `-it`
instead of `-i` for an interactive terminal. Add any other required shell-only
credential/provider variables to the list. Mounted `.env` supplies missing values.
Do not forward host `PYTHON`, `PATH`, or venv settings: select the container's
existing ATOM environment after entry.

```bash
set -e
_atom_container_env=()
for _atom_name in HYPERLOOM_RUN_MODE USER_DATA_PATH MODEL_PATH CLAW_SESSION_ID \
  FORGE_AGENT_BACKEND FORGE_AGENT_CLI CLAUDE_MODEL CODEX_MODEL \
  ANTHROPIC_API_KEY ANTHROPIC_BASE_URL ANTHROPIC_AUTH_TOKEN OPENAI_API_KEY OPENAI_BASE_URL; do
  if printenv "$_atom_name" > /dev/null; then
    _atom_container_env+=(--env "$_atom_name")
  fi
done
unset _atom_name
docker exec -i -w "$REPO_ROOT" "${_atom_container_env[@]}" \
  "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}" bash
```

Inside that shell, repeat the [ATOM execution shell](#atom-execution-shell)
preamble, then run the setup, runtime install and launch steps below. Repeat the
preamble and Python selection for each new `docker exec` shell. Stop this
session's container only with approval after the run finishes.

### ATOM prior workload cleanup

Before replacement launches, run the GPU probe and the host check in `hyperloom-run`
§ Before every launch, on the direct environment or Docker target as applicable.
ATOM worker command lines can omit the server entrypoint. Identify this session's
PIDs, process groups, ports and container before proposing cleanup; never broadly
kill Python workers or restart the machine. Look for the workers the probe's patterns
miss before GPU work:

```bash
pgrep -af "openai_server|spawn_main"
```

### ATOM Python and setup

Activate the existing ATOM venv or select an explicit `PYTHON`; otherwise use
`python3` from PATH. Do not create a fresh venv or require `/opt/venv`. Repeat this
selection in every shell, on bare metal as in docker: a shell starts with no `PYTHON`
of its own, and a session launched or resumed on another interpreter runs on another
stack.

```bash
export PYTHON="${PYTHON:-$(command -v python3)}"
export INFERENCE_OPTIMIZER_FORCE_PYTHON=1
```

Setup checks the selected Python, ROCm torch and ATOM import/server readiness.
Run its read-only check even when setup previously completed:

```bash
"$PYTHON" -m hyperloom setup --check-only -- \
  --install-framework none --frameworks atom --require-frameworks \
  --user-data-path "${USER_DATA_PATH:?USER_DATA_PATH missing}"
```

Reuse successful setup in this environment. Only if setup is needed, explain its
changes and obtain approval before running:

```bash
"$PYTHON" -m hyperloom setup -- \
  --install-framework none --frameworks atom --require-frameworks \
  --user-data-path "${USER_DATA_PATH:?USER_DATA_PATH missing}" --yes
```

If the check reports ATOM missing in a baremetal environment and the operator
approves installing it, run setup with `atom` instead of `none`. It installs
AITER and ATOM from source into the selected Python, keeping its ROCm torch.
Setup refuses when SGLang or vLLM also imports from that Python, because those
engines would then load ATOM's plugins; report the refusal and propose a
separate container for ATOM rather than removing the other engine. Do not do
this in Docker mode, where ATOM comes from the image:

```bash
"$PYTHON" -m hyperloom setup -- \
  --install-framework atom \
  --user-data-path "${USER_DATA_PATH:?USER_DATA_PATH missing}" --yes
```

`none` skips framework installation only: actual setup writes `.env` and may
apply ROCm hotfixes; `--yes` is not user consent. Do not bypass base checks, repeat
onboarding unnecessarily, or install SGLang/vLLM to compensate for missing ATOM.

For additional serving settings, write a launch script and pass it as
`--reference-script` (see `hyperloom-run` § Workload flags). Do not launch a separate
server or export `EXTRA_ATOM_ARGS`: Hyperloom materializes that transport variable.
Keep the initial configuration untuned; do not copy another GPU's block/KV settings
or the final settings of a previous session.
Persist `FRAMEWORK=atom` in `.env` only when requested.

Resolve the model with the decision flow in [Model](#model), in the
actual execution environment, running its Python steps with the selected
`"$PYTHON"`. If `huggingface_hub` is missing, obtain approval before installing
it with `"$PYTHON" -m pip install huggingface_hub`.

### ATOM launch

Run [Run It](#run-it) in the ATOM execution shell, with the Python selected above:
`hyperloom-run` § Launch takes `$PYTHON` as it is, and the preset's `--framework`
reads the `atom` that shell exports. Start the script of every launch, a resume or
`final-only` included, with the ATOM execution shell, the Python selection and these
lines, which stop it when that Python has no ATOM or the shell is not ATOM's, then the
launch block:

```bash
# < /dev/null: in a `bash -s` script, standard input is the rest of the script.
"$PYTHON" -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("atom") is None)' < /dev/null \
  || { echo "PYTHON=$PYTHON has no ATOM: select the ATOM Python in this shell" >&2; exit 1; }
[ "$FRAMEWORK" = atom ] || { echo "FRAMEWORK is '$FRAMEWORK', not atom: run the ATOM execution shell first" >&2; exit 1; }
```

The installer in § Before every launch prepares the runtime for that Python; it needs
approval because it installs dependencies. If
the shell and setup's `.env` disagree on `USER_DATA_PATH`, reconcile the selected root
first: the installer treats setup's `.env` as authoritative. Never silently replace
the artifact root.

After the health check, confirm that the launch-info file says `framework` is `atom`.
Report a mismatch without silently replacing the session.
