---
name: hyperloom-custom-advanced
description: Run a configurable Hyperloom session with hyperloom run, asking for the model, framework, workload and budget explicitly. Use when the user wants more control than the fixed 3h or 12h demo presets.
---

# Hyperloom Custom Advanced Run

Use this skill after `/hyperloom-setup` has prepared the current Hyperloom
workspace. Setup writes `.env` with the run mode, framework, LLM
configuration, and `USER_DATA_PATH`; this skill reuses those values and asks
only for the workload choices that differ from the fixed demo presets. Load the
`hyperloom-run` skill (source checkout: `@src/hyperloom/skills/hyperloom-run/SKILL.md`)
and follow it for the checks before the launch, the launch, the health check,
watching the session, the report and resume.

## Setup Configuration

Start every shell, inside Docker too, with `hyperloom-run` § Execution shell. It loads
`.env` with existing non-empty exports taking precedence; do not ask the user to
re-enter setup values that are already present. Do not copy secret values into the
prompt, terminal output, reports or logs. Do not modify `USER_DATA_PATH`.

When `HYPERLOOM_RUN_MODE=baremetal` or it is unset, run this demo directly in
the current environment.

When `HYPERLOOM_RUN_MODE=docker`, this skill owns the Docker setup. Use
`HYPERLOOM_IMAGE` when it is set. Otherwise choose a recommended ROCm image for
the selected framework. The image must already contain the framework; do not
install the framework inside Docker.

In docker mode:
- If `hyperloom-setup` already ran, do **not** re-run setup on the host.
- Read `HYPERLOOM_DOCKER_TARGET_HOST` from `.env` when present. If it names a
  host different from `$(hostname)`, first SSH to that host and continue this
  Docker setup there; do not start Docker on the login/current host.
- Always run setup **inside the container** after `docker run`.
- Pass `--install-framework none --yes` in the container because ROCm and the
  framework must come from the image. Do **not** use `--skip-base-check`.
- Do not launch the session on the host.

Before replacing a failed or abandoned run (`docker run`, `install.sh`, or a new
launch), run the GPU probe in `hyperloom-run` § Before every launch on the **docker
host** and the host check where the session runs; never skip the user-approval step
when the GPU probe or the host check finds a prior workload.

Suggested Docker images:

- `vllm`: `docker.io/vllm/vllm-openai-rocm:v0.35.0-rocm101`
- `sglang` MI300X: `docker.io/lmsysorg/sglang-rocm:v1.0.0-rocm10-mi30x-20261206`
- `sglang` MI355X: `docker.io/lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206`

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

Mount the Hyperloom workspace at the same absolute path
(`-v "$REPO_ROOT:$REPO_ROOT"`) so paths in `.env`, logs, and session artifacts
stay valid. If `USER_DATA_PATH` or the selected model directory is outside the
workspace, add matching `-v host_path:host_path` mounts before starting the
container.

Then run the setup backend inside the container:

```bash
docker exec -w "$REPO_ROOT" "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}" bash -lc \
  'REPO_ROOT="$(pwd -P)"; PYTHONPATH="$REPO_ROOT" python3 -m hyperloom setup -- --install-framework none --yes'
```

After that, run all remaining commands for this run inside the same container
with `docker exec -e CLAW_SESSION_ID -w "$REPO_ROOT" ...`; `hyperloom-run` § Launch says how to launch
through `docker exec`. When the run is finished, ask the user whether to stop the container. If
they say yes, run:

```bash
docker stop "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}"
```

## Workload Choices

Use the agent's structured question UI when available, and ask about the values below
one group at a time. Each value the user gives becomes its flag in `hyperloom-run`
§ Workload flags; a value the user leaves unset is not passed, so the session takes its
default or detects it and names where each came from in its `workload:` line. Do not
continue until the model, the framework and the time budget are resolved.

Required:

- Model source: the existing `MODEL_PATH`, a custom local path containing
  `config.json`, or a Hugging Face repo id plus a local cache directory (see
  [Model Resolution](#model-resolution)).
- Framework: `sglang` or `vllm`. Offer the `FRAMEWORK` value from `.env` first:
  `hyperloom run` does not read it from the environment, so it is always passed as
  `--framework`. For ATOM, use the `hyperloom-qwen3-14b-fp8-12h` demo, whose ATOM
  section prepares the ATOM interpreter this skill does not.

Workload, each optional:

- Workload kind (`--workload`): `inferencex` by default; `agentx` needs a concurrency.
- `TP` / `EP` (`--tp`, `--ep`): default what the base launch resolves to on this
  machine's cards.
- `CONC` (`--conc`): default 64 for `inferencex`.
- `ISL` / `OSL` (`--isl`, `--osl`): `inferencex` only, default 1024 each.
- `PRECISION` (`--precision`): default what the checkpoint's `config.json` names.
- GPU type (`--gpu-type`): only when the user names the GPU; otherwise the session
  reads the card.

Budget:

- `MAX_HOURS` (`--max-hours`): always ask and pass it; offer `8`, a medium-length
  run, a short check such as `3`, or a long run such as `24` (the session's own
  default is 2).
- Optional caps: GPU hours (`--max-gpu-hours`) and LLM dollars (`--max-llm-usd`).
- Branches (`--max-branches`): default 1; more branches let specialists work on
  different directions at once on the same cards.

Optional advanced values:

- A baseline launch script (`--reference-script FILE`): server arguments or
  environment the baseline must use go into this script.
- A direction for the work (`--specialist-prompt FILE`): write the user's text
  verbatim to a file; each one takes a branch, so for more than one raise
  `--max-branches` to at least their number.
- The concurrency sweep after CLOSE: on by default; `--no-enable-conc-sweep` turns it
  off, `--conc-sweep-concs C1,C2,...` names its points. A `--reference-script` base has
  no recipe points, so without `--conc-sweep-concs` its sweep is skipped.
- Kernel work in a dev sandbox (`--dev-leases N`): lends N cards to the specialists
  at once, taken from the cards tests run on.

There are no phase toggles, phase budgets, target gain, server-argument or extra-env
flags; `hyperloom-run` § Workload flags says where each of those goes instead.

## Model Resolution

Before resolving or downloading any model, always ask the user which model path
or Hugging Face repo to use. Present the currently resolved option when
`MODEL_PATH` is already set, and always offer a custom local path. Do not
continue until the user chooses one.

Use this decision flow:

- If the user chooses the existing `MODEL_PATH`, inspect that path and use it
  only when it contains `config.json`; otherwise ask again for a valid path.
- If the user provides a custom local path, export `MODEL_PATH` to that path and
  require `config.json` before launch.
- If the user provides a Hugging Face repo id, ask for a local cache path, set
  `HF_REPO_ID` to the repo id, set `MODEL_PATH` to the cache path, and download
  the repo there when `config.json` is not already present.

Do not assume the Hugging Face CLI exists; resolve or download Hugging Face
models with Python:

```bash
python -m pip install -U huggingface_hub
export REPO_ROOT="$(pwd -P)"
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

target = Path(os.environ["MODEL_PATH"]).expanduser()
repo_id = os.environ.get("HF_REPO_ID", "").strip()
if (target / "config.json").is_file():
    print(f"Using existing model at {target.resolve()}")
elif repo_id:
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target),
    )
    print(target.resolve())
else:
    raise SystemExit(f"MODEL_PATH does not contain config.json: {target}")
PY
```

## Run It

Build the `RUN_FLAGS` line from the resolved values, passing `--framework` and only
the values the user chose, for example:

```bash
RUN_FLAGS=(--framework "${FRAMEWORK:?FRAMEWORK missing}" --tp 2 --conc 32 --isl 2048 --osl 512 --precision fp8 --max-hours 8)
```

Then follow `hyperloom-run` in this order, in the run mode resolved above:

1. § Before every launch: install, the GPU probe, the host check.
2. Show the launch plan: model path and its source, run mode and container, every flag
   in `RUN_FLAGS` with the defaults the session will take for the rest, and
   `USER_DATA_PATH`. Get the user's go-ahead.
3. § Launch with `RUN_FLAGS` in place of its `RUN_FLAGS` line, then § Health check.
   Report the PID, `$RUN_LOG`, the launch-info file, the session directory and the
   health check result.
4. § Watching a running session on each status check the user asks for.
5. § How the session ended and § Report once it ends.

After the first launch, never start a new session for this run: a stopped session is
resumed or finished as `hyperloom-run` § Resume or finish a stopped session says, with
the user's approval.
