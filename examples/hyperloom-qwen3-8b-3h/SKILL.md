---
name: hyperloom-qwen3-8b-3h
description: Run a 3-hour Hyperloom Qwen3-8B session with hyperloom run, a short first end-to-end check. Use when the user wants a short Hyperloom demo on the local AMD ROCm environment.
---

# Hyperloom Qwen3-8B 3h Run

This skill gives the workload preset, the model and the Docker container for a short
Qwen3-8B demo. Load the `hyperloom-run` skill (source checkout:
`@src/hyperloom/skills/hyperloom-run/SKILL.md`) and follow it for the rest: its
sections named below own the checks before the launch, the launch, the health check,
watching the session, the report and resume.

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
  --precision bf16
  --max-hours 3
  --no-enable-conc-sweep
)
```

- `--framework` comes from `.env`, where setup writes the framework it found:
  `hyperloom run` does not read `FRAMEWORK` from the environment.
- `--no-enable-conc-sweep`: the concurrency sweep runs after CLOSE, outside the
  three hours, so this demo turns it off.
- Leave `--gpu-type` out; the session reads the card. Do not add flags this preset
  does not list.

## Model

Before resolving or downloading any model, always ask the user which model path to use. Present the currently resolved option when `MODEL_PATH` is already set, and always offer a custom local path plus the demo default. Do not continue until the user chooses one.

Use this decision flow:

- If the user chooses the existing `MODEL_PATH`, inspect that path and use it only when it contains `config.json`; otherwise ask again for a valid path or the demo default.
- If the user provides a custom local path, export `MODEL_PATH` to that path and require `config.json` before launch.
- If the user chooses the demo default, set `MODEL_PATH=${REPO_ROOT}/.cache/hyperloom-models/Qwen3-8B` and download `Qwen/Qwen3-8B` there when `config.json` is not already present.

Do not assume the Hugging Face CLI exists; resolve or download the selected model with Python:

```bash
python -m pip install -U huggingface_hub
export REPO_ROOT="$(pwd -P)"
export MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/.cache/hyperloom-models/Qwen3-8B}"
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

target = Path(os.environ["MODEL_PATH"]).expanduser()
if (target / "config.json").is_file():
    print(f"Using existing model at {target.resolve()}")
else:
    snapshot_download(
        repo_id="Qwen/Qwen3-8B",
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
