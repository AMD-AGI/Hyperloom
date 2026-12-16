---
name: hyperloom-qwen3-8b-3h
description: Run a 3-hour Hyperloom Qwen3-8B session with hyperloom run, a short first end-to-end check. Use when the user wants a short Hyperloom demo on the local AMD ROCm environment.
---

# Hyperloom Qwen3-8B 3h Run

This skill gives the workload preset and the model for a short Qwen3-8B demo. Load
the `hyperloom-run` skill (source checkout:
`@hyperloom/program/hyperloom/skills/hyperloom-run/SKILL.md`) and follow it for the rest: its
sections named below own the checks before the launch, the launch, the health check,
watching the session, the report and resume.

Start every shell, inside Docker too, with `hyperloom-run` § Execution shell. It loads
`.env`, which `/hyperloom-setup` wrote: LLM keys and base URLs, `FRAMEWORK`,
`USER_DATA_PATH`, `HF_TOKEN`. Do not copy secret values into the prompt, terminal
output, reports or logs. Do not modify `USER_DATA_PATH`.

## Run Mode

In `docker` mode (`HYPERLOOM_RUN_MODE=docker`), `hyperloom-run` § Docker container
picks the image, starts the container, runs setup in it and stops it at the end; with
`baremetal` or no run mode, this demo runs on the host.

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

1. In `docker` mode, § Docker container; then § Before every launch: install, the GPU
   probe, the host check.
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
