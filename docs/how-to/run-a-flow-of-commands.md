---
myst:
    html_meta:
        "description": "Run several Hyperloom commands as one flow with hyperloom workflow: the flow file, the four kinds of step (enablement, quantize, session, sweep), what a step hands the next, where a step runs, the record of a run, carrying a flow on, and the exit codes."
        "keywords": "Hyperloom, workflow, flow, steps, enablement, quantize, session, conc-sweep, resume, exit codes"
---
# Run several Hyperloom commands as one flow

Some work is more than one Hyperloom command: a combo is enabled before its session, a model is quantized before
the session that serves it, a closed session is swept over concurrencies. `hyperloom workflow` runs such a list
from one JSON file, the flow. Each step is one command, run as you would type it. The flow keeps a record of how
each step ended, a step that depends on a failed one does not start, and a flow that was cut is carried on from
its record.

```bash
hyperloom workflow run FLOW        # run the steps; start it again to carry the flow on
hyperloom workflow status FLOW     # how far the flow is, and how each step ended; --json prints the state
```

## Write the flow file

A flow that enables a combo, runs a session from the base launch the enablement left, and sweeps the closed
session:

```json
{"workdir": "run",
 "nodes": ["here"],
 "launch": "{command}",
 "steps": [
   {"id": "repair", "kind": "enablement",
    "config": {"argv": ["--model", "/models/m"], "enablement_out": "/data/repair"}},
   {"id": "session", "kind": "session", "needs": "repair",
    "config": {"argv": ["--model", "/models/m", "--reference-script", "/data/repair/handover/base_launch.json"]}},
   {"id": "sweep", "kind": "sweep", "needs": "session", "config": {"concs": [16, 64]}}]}
```

| Key | What it is |
|---|---|
| `steps` | The steps, in the order they run. Each has a unique `id`, a `kind`, a `config` object, and may name one earlier step by its `id` in `needs` |
| `workdir` | The folder of the run's record, relative to the flow file; `run` when not named |
| `nodes` | The names of the places a step may run on, one at least: a flow file that names none is refused. One name is enough for a flow on one machine |
| `launch` | The line that starts a step on a node. It must include `{command}` and may use `{node}`; see [Where a step runs](#where-a-step-runs) |
| `keep` | The keys of a step's result that `status` shows and the run's state keeps; `["status"]` when not named |
| `measure.job_hours` | The time limit for each kind, a positive finite number of hours, as in `{"session": 30}`; 26 for a kind not named. A step past it is sent SIGTERM and ends with 124. On this machine that is once its command has ended, and the next step starts only then; a step a launch line started elsewhere is not reached: see [Where a step runs](#where-a-step-runs) |
| `handover` | `"stop"` (the default) ends the run with 75 when a step hands itself over; `"again"` relaunches the step in the same run |
| `job` | The module that runs each step, for a flow whose steps are not Hyperloom commands. `hyperloom.cli.workflow.kinds` when not named: the four kinds below |

- **Step IDs and node names** are non-empty strings without `/`, a null character or surrounding whitespace, of
  200 bytes at most. Use `"2"`, not `2`, for a numeric label. `needs` must match an earlier ID exactly.
- **The flow file is checked before the first step starts:** a `kind` that is none of the four below, a key a
  kind's config does not take or of another type than its table says, and a key it cannot do without are refused
  with the step's ID, and no step runs.
- **The order:** the steps run one after the other. A step that `needs` an earlier one waits for it to end.
  If the earlier step failed, the dependent step skips its command, inherits the failure code recorded by
  the runner and leaves `not_run` in its result. A step that needs none runs whatever the steps before it did.
- **A flow can be written before any step has run:** a step finds what the one before it left at a path the flow
  file names, or in the folder of the step it needs.
- **The flow above is a file of the repository,** with two more: `examples/workflow-defs/` of a checkout. Copy one
  to where the run's record should be, and put your paths in.

## The kinds of step

In a flow that names no `job`, a step's `kind` is one of four. Its `config` is what the command is given, and
what the step leaves is a `result.json` in its folder.

### `enablement`

Runs `hyperloom enablement`.

| Key of the config | What it is |
|---|---|
| `argv` | The arguments of `hyperloom enablement`, without `--out` |
| `enablement_out` | The directory the command is given as `--out`; a folder `enablement` in the step's own folder when not named. Name one, so the session after it can be given a path |

- **Leaves:** `status` (`enabled`, or why not), `enabled`, the verdict as this run of the command wrote it (none
  when it wrote none: one an earlier run left in the directory is not read), `reference_script`
  (the base launch record, when the combo is enabled), `left_in_place` (what the enablement installed into the
  environment that no launch carries) and `rebuild` (the script that puts it back after a container restart, when
  there is one).
- **Exit codes:** 0 enabled; 1 not enabled, or the machine cannot run it; 2 usage; 3 another run holds the
  directory.

### `quantize`

Runs `hyperloom quantize`, with nobody to ask (`--interactive off`).

| Key of the config | What it is |
|---|---|
| `prompt` | The request, in plain words |
| `workspace` | Where the command writes its runs |
| `quark_root` | The AMD Quark checkout; `QUARK_ROOT` of the environment when not named |
| `acceptable_eval_gap`, `max_requantize_attempts` | The command's options of those names |
| `model_link` | A path at which the step leaves a link to the quantized model, for the next step's `--model`. Name the link after the model: a session takes the model's name from the last part of the path |
| `allow_partial` | `false` makes a partial result fail the step; `true`, the default, lets the flow go on |

- **Leaves:** `status` (the command's: `success`, `partial` or `failed`), `quantized_model_dir`, `model_link`,
  `run_dir` and the command's assessment. The command's answer is kept whole as `quantize.json` beside the result.
- **Exit codes:** 0 a model was written; 1 failed; 2 usage. A `partial` result is a model that loads and whose
  audit or evaluation is incomplete: the command ends with 0 for it, and so does the step unless the config says
  `"allow_partial": false`.

See [Quantize a model with AMD Quark](quantization-quark.md) for what the command needs.

### `session`

Runs `hyperloom run`.

| Key of the config | What it is |
|---|---|
| `argv` | The arguments of `hyperloom run`, without `--resume` and `--launch-info-file`: the step gives both |

- **Leaves:** `session_dir`, `status` (the stop reason the session's report gives) and `final` (what FINAL chose).
- **Exit codes:** the command's: 0 the session ran its course; 1 it failed or was stopped; 2 usage; 3 another
  process holds it; 75 its leg's time (`HYPERLOOM_LEG_UNTIL`) was over and it handed itself over.
- **A session across several jobs:** where each job of a scheduler runs `hyperloom workflow run FLOW` with its own
  `HYPERLOOM_LEG_UNTIL`, the session step ends each job with 75 and the next job's `run` carries the session on.
  Keep the flow's `handover` at `"stop"`, its default: with `"again"` the step is launched again at once, in a leg
  whose time is already over, and it fails.
- **`time_exhausted` is the ordinary end:** a session that ran its course under `--max-hours` leaves that stop
  reason as its `status`. A flow goes by the exit code, which is 0 for it.

See [Run a Hyperloom session](run-multibranch.md) for the command's options.

### `sweep`

Runs `hyperloom conc-sweep` on a closed session.

| Key of the config | What it is |
|---|---|
| `session_dir` | The session to sweep; without it, the session of the step this one `needs` |
| `concs` | The concurrencies, in place of those the session's recipe publishes |

- **Leaves:** `session_dir`, `status` and `summary`, the path of the summary file this run of the sweep wrote. The
  status is the summary's own: `succeeded`, `partial`, `skipped`, `failed` or `cancelled`; `not swept` when the
  command wrote no summary.
- **Exit codes:** the command's: 0 for a sweep that settled, one that measured nothing (`skipped`) or not every
  point (`partial`) among them. Read `status` for which.

## What a step hands the next

| From | To | How |
|---|---|---|
| An enablement | A session | The session's `argv` holds `--reference-script <enablement_out>/handover/base_launch.json`, and the session step `needs` the enablement, so it starts only when the combo is enabled, and from that launch |
| A quantization | A session | The quantization's config names a `model_link`; the session's `argv` holds `--model <that path>`, and the session step `needs` the quantization |
| A session | A sweep | The sweep step `needs` the session and names no `session_dir` |

- **An enablement may install into the environment it runs in.** Its result lists what it left in place. The
  session after it runs in that same environment; after a container restart, run the `rebuild` script the result
  names first.

## Where a step runs

A step runs on one of the flow's `nodes`, started by the flow's `launch` line. In the line, `{command}` stands for
the step's command and `{node}` for the node's name; `launch_by_node` gives one node a line of its own.

- **On the machine `run` was started on:** `"nodes": ["here"]` and `"launch": "{command}"`. The name is only a
  name.
- **Elsewhere:** a line such as `"ssh {node} {command}"`, or a queue's client. The step's command is one simple
  command, `bash` and a script in the step's folder (`step.sh`), so the whole step runs where the line takes it.
  Leave `{command}` unquoted. With `ssh` or `exec ssh` the planner quotes the script path for both shells.
  A line that ends with an error before the step's script began (no `job.log` in the step's folder) started
  nothing: the step is launched again, three times at most. Once the script began, a line that ends with an error
  (a connection that dropped) leaves the step where it runs: `run` says so once in its log and waits for its `rc`
  until its bound, as for a step a cut `run` left running.
- **A step elsewhere is stopped where it runs.** At a step's time limit `run` sends SIGTERM to its launch line on
  this machine. That ends the line, such as the `ssh` client, and not the step it started, which `run` then books
  with 124 while it may still run there. Stop such a step on its node first, or the next step may start beside it.
  The script runs the step by the Python that runs `hyperloom workflow run`, at that Python's path, so the place
  a line reaches needs `bash`, the same installation at the same path, and the flow's `workdir` and every path
  the configs name on storage both places see.
- **The environment:** a step's command inherits the environment of its launch line. With `{command}` alone that
  is the environment `hyperloom workflow run` was started in, so set what the commands read (the variables that
  name the image, `QUARK_ROOT`, the LLM credentials) before `run`.

## Read the record

```bash
hyperloom workflow status FLOW
```

While the session of the flow above runs:

```text
1 of 3 steps booked
  repair: exit 0, enabled
  session: not run yet
  sweep: not run yet

Block session: 0/1 jobs booked, 1 running
- s1-session on here since 2026-01-01T10:00:00Z
```

Once the flow has ended:

```text
3 of 3 steps booked
  repair: exit 0, enabled
  session: exit 0, time_exhausted
  sweep: exit 0, succeeded
```

- **A step is booked when it has ended:** its line then gives its exit code and its `status`. Until then it reads
  `not run yet`, and the lines below the list name the step that runs now, its node and since when.
- **`run` prints the same list when the flow has ended.**
- **A step that did not run for the step it needs** is listed with that step's exit code and that step's status
  word: a sweep whose enablement was refused reads `exit 2, refused`. That it did not run is in its `result.json`
  (`not_run`) and in its log, not in the list.
- **`status` reads files only,** so it can be run while `run` is at work, from any place that sees the `workdir`.
- **`--json`** prints the state: each step's exit code, the keys of its result the flow keeps, and its folder.

The record is the folder `workdir` names, beside the flow file. A step's folder is `<workdir>/run/s<n>-<id>/`,
where `<n>` counts the steps from 0:

| File | What it holds |
|---|---|
| `config.json` | The step's config as it was handed over; for a step that `needs` another, also that step's folder (`_needs`) |
| `step.sh` | What the step's command runs: the step's job, with its output to `job.log` and its exit code to `rc` |
| `job.log` | What the step's command printed |
| `rc` | The exit code left by the job. Use `status` for the runner's decision: a timeout is 124 even if the job handled the stop and wrote a different code |
| `result.json` | What the step left. A key named `rc` cannot override the recorded exit code, even when listed in `keep` |
| `launch.json` | For a session step: the launch record of `hyperloom run`, which names the session's directory |

## Carry a flow on

`hyperloom workflow run FLOW` on a flow that was cut (the machine went down, the job that ran it ended) finds
every step's record:

- **A step that ended is not run again.**
- **A step that was running is looked at,** not started a second time: a step is launched once, whatever happened
  to the `run` that launched it. A step whose launch was lost is booked failed.
- **A step that died with the machine is still taken as running:** it left no `rc`, and nothing tells the next
  `run` that it is gone. That `run` waits for it until the step's bound (`measure.job_hours`, 26 hours for a kind
  not named, counted from the step's launch) and then books it with 124.
- **To carry on sooner, write the step's `rc` yourself,** once its processes are gone:
  `echo 75 > <workdir>/run/s<n>-<id>/rc`. The next `run` takes the step as one that handed itself over, launches
  it again and goes on with the flow; a session step goes on with the session it began. Any other number books the
  step as ended with that exit code.
- **A session step launched again continues the session in `launch.json`** (`hyperloom run --resume`).
  A missing session directory or an unreadable record fails the step instead of starting a second session.
  The session keeps its own settings; the step gives again the three switches of its `argv` that hold for one run
  of the command and that no session keeps: `--degraded-kb`, `--apply-gpu-power-settings` and `-v`. Write each in
  full: the command would take `--degraded`, but the step could not give it again, so the flow file is refused
  for a switch cut short, and for `-vv`.
- **A step that hands itself over ends the run:** when a step's command ends with 75, `run` ends there with 75 and
  runs no step after it. The flow has not ended: `hyperloom workflow run FLOW` again, in the next job, launches
  that step again and it goes on, a session with the session it began. The step's folder keeps each earlier launch
  as `handover-<n>.json`, `handover-<n>.rc` and `handover-<n>.log`. A flow file that says `"handover": "again"` has
  the step launched again in the same run instead, sixteen times at most.
- **An enablement or a quantization that was cut starts over:** both commands begin a new run each time. A
  killed enablement leaves its lock, `<enablement_out>/enablement.lock` (`enablement/` in the step's folder when
  the config names no `enablement_out`): once its process is gone, delete that file before the step is launched
  again, or the enablement is refused as held and the step fails with 3.
- **A started step is not changed.** `run` refuses a flow file whose started step has another kind or config,
  or another `job` (exit 2). Give another request a new `workdir`.
- **One `run` at a time:** a second `run` on the same `workdir` is refused (exit 4).
- **Ctrl-C stops `run`, not the step:** the step runs in a session of its own and goes on, and `run` again looks
  at it. To stop a step that runs on this machine, send SIGTERM to its process group, whose ID is the `pid` in
  the step's `started.json`: `kill -TERM -- -<pid>`. The step's command ends in its own way, and `run` books the
  step by the exit code it leaves.

## Exit codes of `run`

| Exit code | Meaning |
|---|---|
| 0 | Every step ended with 0 |
| a step's own | The exit code of the first step that did not end with 0, which is its command's; `status` says which |
| 2 | A started step was changed in the flow file |
| 3 | Only the program that wrote the record can drive this flow (see [Other planners](#other-planners)) |
| 4 | Another `run` holds the `workdir` |
| 6 | No node is left for the steps that wait: the launch line failed on every one |
| 75 | A step handed itself over: the flow has not ended, and `run` again carries it on |

- **A step's own code can be one of these numbers too:** 2 from a step is its command's usage error. `status`
  tells the two apart: it gives a step an exit code only when the step ended.
- **Only a job can hand itself over.** If the launch line itself exits with 75 without a job exit file and
  exhausts its retries, the step fails with 1. Starting the flow again will not retry that completed step.
- **Three codes are the runner's, given to a step:** 124 for a step stopped at its bound (`measure.job_hours`),
  125 for a step whose launch was lost, and 76 for a step that handed itself over more often than the runner
  allows (only with `"handover": "again"`).

## Other planners

A flow file as above is a flow of fixed steps. `--planner P` names another planner, a module, for a flow whose
blocks are planned as it runs; the option may stand before or after the flow. A session keeps its phases as such
a flow. To read its record:

```bash
hyperloom workflow status --planner hyperloom.scheduling.session_flow "$SESSION_DIR/MB-flow/flow.json"
```

Only the session can run its phases. `hyperloom workflow run` with this planner exits with 3 and leaves the
record unchanged. To continue the session, use `hyperloom run --resume "$SESSION_DIR"`.
