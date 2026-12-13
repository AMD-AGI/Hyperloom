---
name: hyperloom-optimize
description: Starts and watches a Hyperloom 2.0 optimization campaign on one host. Checks the host with `hyperloom check`, launches `hyperloom optimize` detached, reads the launch line, monitors the session, and reports the result from the session's reports. Use when the user asks to optimize inference for a model, to resume a campaign, or to say how one is going.
---

# Run a Hyperloom 2.0 campaign

A campaign serves a model, measures it, tries changes to how it is served, and keeps the ones that measure better.
`hyperloom optimize` runs it to its time limit and leaves a session directory with the result.

## Rules

- **The host is checked before every launch.** `hyperloom check <model directory>` must exit 0. A GPU that a
  process holds, or a server left from a run before, makes every number of the campaign wrong.
- **Never stop a process you did not start.** When the check names a process, show it to the user and wait.
- **One campaign for a set of GPUs at a time.** A campaign at tensor-parallel size N uses GPUs 0 to N-1.
- **Do not edit the session directory or the served framework's tree while a campaign runs.** The campaign
  commits what it keeps in that tree.
- **Report what the files say.** A gain is the one in `reports/final.json`; do not compute another.

## Before a launch

```bash
export REPO_ROOT="$(pwd -P)"; export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="$(command -v python3)"                         # the Python that serves the model
"$PYTHON" -m hyperloom setup --check-only              # once set up, this exits 0; else use hyperloom-setup
"$PYTHON" -m hyperloom check "$MODEL_PATH"; echo "check exit: $?"
```

`check` prints one `name=value` line for each thing it looked at. Exit 2 means not ready: fix what the lines name
(`gpuN=BUSY`, `existing_process`, `..._missing`) and run it again.

## The launch

Ask the user for what is not given: the model's directory, the framework (`vllm` or `sglang`), the tensor-parallel
size, the concurrency, the input and output lengths, and the hours.

```bash
mkdir -p "$USER_DATA_PATH/launch"
LOG="$USER_DATA_PATH/launch/$(date -u +%Y%m%dT%H%M%SZ).log"
setsid nohup "$PYTHON" -m hyperloom optimize \
    --model "$MODEL_PATH" --framework vllm --tp 1 --conc 64 --isl 1024 --osl 1024 \
    --max-hours 3 > "$LOG" 2>&1 &
echo "pid $!  log $LOG"
```

- **The server's launch.** With nothing given, the base launch is resolved for the model, the framework and the
  card. `--reference-script <file>` gives the user's own launch (a shell script with one server command, or a
  frozen `base_launch.json`); `--server-args "..."` and `--extra-env NAME=VALUE` add to it.
- **Kernel rewrites with KernelForge.** A campaign changes kernels only when its agent chooses to. To have it work
  a planned kernel rewrite in turns, and hand that rewrite's stages to KernelForge, export
  `KERNEL_OPT_BACKEND_ORDER=forge` before the launch; one forge then gets two hours (`HYPERLOOM_FORGE_MINUTES`), so
  give the campaign the hours for it. Do this only when the user asks for it.
- **An AgentX workload** is asked for with `--benchmark-config <file>` in place of the workload flags. One
  measurement may take two hours or more: set `--max-hours` for the number of measurements wanted.
- **A flag of 1.x that 2.0 does not have** is refused by name, with exit code 2, before anything is made. Tell the
  user which, and leave it out only if they agree.

Within a minute the log holds one line that says where the session is:

```
HYPERLOOM_LAUNCH event=launch pid=... session_dir=... session_id=... run_log=... manifest=...
```

Tell the user the session's id, its directory, the pid and the log.

## While it runs

Look every five minutes, and say only what changed:

```bash
kill -0 "$PID" 2>/dev/null && echo running || echo ended
"$PYTHON" -m hyperloom session state "$SESSION_DIR"    # where it stands: the baseline, the best so far, the last events
tail -n 5 "$RUN_LOG"                                   # the campaign's own output
```

- **`session state` reads the session and writes nothing.** Its `phase` line says what the campaign is doing now,
  `current_best` the best reading with its gain, and `run` whether the campaign's job runs, was handed over, is
  gone or ended.
- **A campaign that seems to stand still:** `"$PYTHON" -m hyperloom session events "$SESSION_DIR"` counts what its
  journal holds. Starts with no end beside them are work still under way.

The session directory holds the campaign's records under `engine/`. Read them; do not change them.

## When it ends

The command's exit code, also the last lines of the log:

| Code | Meaning |
| --- | --- |
| 0 | the campaign finished |
| 1 | it failed, or was stopped before its end: `hyperloom optimize --resume-from <session>` carries it on |
| 2 | the command line was refused, or the start was |
| 3 | another process holds the session |
| 75 | the campaign was handed over at this job's hand-off time, not ended: the next job resumes it (below) |

The result is in the session directory, written also when the campaign ended badly:

| File | What it is |
| --- | --- |
| `reports/final.md` | the result for a person: the baseline, the kept launch, the gain, what was kept |
| `reports/final.json` | the same for a program |
| `current_setting.sh` | the launch the campaign ended on, as a script |
| `patches/landed.patch` | the source changes it kept |
| `session_breakdown.json` | the whole session, one event for each change tried |

Report from `reports/final.md`: the gain, the figures at both ends, and how many changes were tried and kept.
`hyperloom session breakdown --session-dir <session>` writes the reports again from the records.

**After a job that was killed, or a run that broke before it wrote its reports:**

```bash
"$PYTHON" -m hyperloom recover --session-dir "$SESSION_DIR"
```

It writes the reports again from the records, measures nothing, and says how the campaign stands. When the
campaign can go on, its `to carry it on` line gives the command for that; run it only after the user agrees. A
session whose job still runs is left to that job.

## A resume

```bash
"$PYTHON" -m hyperloom check "$MODEL_PATH" && \
setsid nohup "$PYTHON" -m hyperloom optimize --resume-from "$SESSION_DIR" > "$LOG" 2>&1 &
```

A resume carries on the same campaign: a setting given differently from the session's is refused. In another
container of the same image the served tree is as installed: the resume lays the campaign's tree into it first,
from the session's latest checkpoint, and says so.

## A campaign longer than a job

On a cluster whose jobs are short, give each job its hand-off time, and resume in the next job:

```bash
export HYPERLOOM_JOB_MINUTES=225    # minutes from now; leave a quarter of an hour before the job's own limit
"$PYTHON" -m hyperloom optimize --resume-from "$SESSION_DIR"; echo "exit: $?"   # 75: handed over
```

- **The session directory must be on storage every job reads.** The first job runs the campaign's own command
  line, with the same variable.
- **Exit code 75 is no failure.** Submit the next job with the same lines. `HYPERLOOM_JOB_SUCCESSOR="<your
  scheduler's command>"` has the campaign submit it itself, before the job ends.
- **`--max-hours` is the whole campaign's time,** summed over the time it runs in each job; the wait between
  jobs does not count. `--extend-hours H` with `--resume-from` gives a campaign more.
