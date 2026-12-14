---
name: hyperloom-qwen3-14b-fp8-12h
description: Runs the 12-hour Hyperloom 2.0 demo, a campaign on Qwen3-14B-FP8 with one GPU that changes how the model is served, the framework's code and its kernels. Finds or downloads the model, checks the host, launches `hyperloom optimize` with the demo's settings, carries it over a scheduler's jobs when they are shorter than the demo, and reports. Use when the user asks for the 12-hour demo, the Qwen3-14B demo, or a longer first campaign.
---

# The 12-hour Qwen3-14B-FP8 demo

A longer campaign for a host that has run the 3-hour demo: one GPU, twelve hours, changes to the serving
framework's launch and code, and to its kernels where the campaign finds time there. This skill holds the demo's
own choices. Launching, watching and reporting are the `hyperloom-optimize` skill's: read it first, and follow it
for everything this page does not say.

## Rules

- **The host is set up first.** `hyperloom setup --check-only` must exit 0. If it does not, use the
  `hyperloom-setup` skill, then come back.
- **Ask before a download.** The demo's model is large.
- **One launch.** A second `hyperloom optimize` makes a second session. After the first launch the demo is
  carried on with `--resume-from`, never started again.
- **Leave the GPUs as they are.** The demo serves on GPU 0. Do not choose another one or change which GPUs a
  process sees.

## The demo's settings

| | |
| --- | --- |
| Model | `Qwen/Qwen3-14B-FP8`, served in fp8 as it is stored |
| Framework | the one this Python serves, `vllm` or `sglang` |
| GPUs | one (`--tp 1`) |
| Load | concurrency 64, 1,024 tokens in and 1,024 out for each request |
| Time | twelve hours at most |
| Rounds | as many as the hours hold: when its plan is worked through, the campaign plans again (`--max-rounds 0`) |
| Target | a gain of 50 % over the campaign's own baseline (`--target-gain 50`): a campaign that reaches it ends there |
| Kernels | the campaign's to change, with the framework's launch and code |

## Steps

**1. The shell,** in the workspace the package was installed into:

```bash
export REPO_ROOT="$(pwd -P)"; export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="$(command -v python3)"                         # the Python that serves the model
"$PYTHON" -m hyperloom setup --check-only              # exit 0: the host is ready
export USER_DATA_PATH="${USER_DATA_PATH:-$HOME/hyperloom-workspace}"
```

**2. The model.** Ask the user which one to use, and wait for the answer:

- the directory `$MODEL_PATH` names, when it is set;
- another directory on this host;
- the demo's default, `$REPO_ROOT/.cache/hyperloom-models/Qwen3-14B-FP8`, downloaded when it is not there yet.

A directory is a model when it holds `config.json`. For the default:

```bash
export MODEL_PATH="$REPO_ROOT/.cache/hyperloom-models/Qwen3-14B-FP8"
"$PYTHON" -c 'import huggingface_hub' || "$PYTHON" -m pip install huggingface_hub
"$PYTHON" - <<'PY'
import os
from pathlib import Path

from huggingface_hub import snapshot_download

target = Path(os.environ["MODEL_PATH"]).expanduser()
if not (target / "config.json").is_file():
    snapshot_download(repo_id="Qwen/Qwen3-14B-FP8", local_dir=str(target))
print(target.resolve())
PY
```

**3. The host, for this model.** Every line of the check must be ready, and the exit code 0:

```bash
"$PYTHON" -m hyperloom check "$MODEL_PATH"; echo "check exit: $?"
```

Its `framework_ok` line names what this Python serves. Use `$FRAMEWORK` when the user set it; when the line names
both frameworks and the user set none, ask which.

**4. Say the plan before the launch:** the model's directory and whether it was there or downloaded, the framework,
the settings above, where the session will be (`$USER_DATA_PATH`), and whether the host's scheduler gives twelve
hours in one job (step 6).

**5. The launch.** Every setting is a flag on the command line:

```bash
mkdir -p "$USER_DATA_PATH/launch"
LOG="$USER_DATA_PATH/launch/$(date -u +%Y%m%dT%H%M%SZ).log"
setsid nohup "$PYTHON" -m hyperloom optimize \
    --model "$MODEL_PATH" --framework "$FRAMEWORK" --tp 1 --conc 64 --isl 1024 --osl 1024 \
    --precision fp8 --target-gain 50 --max-hours 12 --max-rounds 0 > "$LOG" 2>&1 &
echo "pid $!  log $LOG"
```

**6. A scheduler whose jobs are shorter than the demo.** Before the launch, give this job's hand-off time in
minutes from now, a little less than the job has left. The campaign then saves itself before that time, and the
command exits with code 75: handed over, not ended. In the next job, set the hand-off time again and carry the
same session on. The twelve hours are the campaign's own, counted over its jobs.

```bash
export HYPERLOOM_JOB_MINUTES=225                       # in each job, before the command: its hand-off time
"$PYTHON" -m hyperloom optimize --resume-from "$SESSION_DIR"     # in the next job; exit code 75 again, or the end
```

`SESSION_DIR` is the directory the `HYPERLOOM_LAUNCH` line of the first job names.

**7. After the launch,** as the `hyperloom-optimize` skill says: read the `HYPERLOOM_LAUNCH` line from the log and
tell the user the session's id, its directory, the pid and the log; look every five minutes and say only what
changed; at the end report from `reports/final.md`.

## What to expect

- **The first measurement is the baseline.** Each change the campaign tries is served and measured again, and
  kept only when it measures better and the model's answers still pass the accuracy check.
- **It uses its hours.** A campaign plans a list of directions and works them. When every one is closed and hours
  are left, the demo plans again and goes on, where a campaign of your own ends there unless told otherwise.
- **It may still end before the twelve hours are up.** It ends when a kept change reaches the target, 50 % over
  its own baseline, and it starts no change that it expects to end after its time limit.
- **A demo that kept nothing is still a finished demo.** The report says what was tried and why each change was
  dropped.

## What differs from Hyperloom 1.x

- **No `.env` is read, and there is no `install.sh` before the launch.** The user exports what a run needs in
  their shell; `hyperloom setup` once and `hyperloom check` before the launch take the installer's place.
- **`--phase-budget-framework-pct 0.43` and `--phase-budget-kernel-pct 0.42` are not passed.** 2.0 refuses both
  by name: they share out the time of Hyperloom 1.x's own loop, which 2.0 does not run. The campaign shares its
  time between the framework and the kernels itself.
- **The framework is `vllm` or `sglang`.** 2.0 does not serve ATOM.
- **This skill starts no container.** In a container, run it inside: the image's Python is the one that serves.
- **The demo with KernelForge is not carried yet.** `KERNEL_OPT_BACKEND_ORDER=forge` is the switch for it; leave
  it unset for this demo.
- **The end of a campaign** is the command's exit code and `reports/final.json` (`status`), where 1.x had a
  `stop_reason` in `state.json`.
