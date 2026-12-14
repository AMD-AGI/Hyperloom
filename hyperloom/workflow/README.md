# `hyperloom.workflow`

Arranges campaigns into a workflow.

- **What a workflow is:** the engine runs one campaign, on one operating point. A workflow says which campaigns
  run, in what order and on what, what each hands to the next, and how their results come together.
- **What belongs here:**
  - the description of a workflow: its steps, what each step needs and what it leaves;
  - the runner that starts each campaign and reads what it left;
  - the merge across campaigns: one tree from the changes several campaigns kept;
  - the record of a workflow's run, so that it can be stopped and carried on.
- **What does not:** anything inside one campaign. That is the engine's.

## Status

The runner is built: it starts jobs, keeps the record of a run and carries on after a stop. It runs on fake nodes
in the tests. A job that is a campaign, a reading, a sweep over concurrencies or an accuracy check goes through
the front door (`job.py`), on the front door's stand-in engine in the tests. The description of a workflow and every decision about the work belong to a planner.
One planner is in this package, `fixed.py`: a flow of the steps a spec lists, each one job. A planner that
searches (which campaigns to run next, from what the last ones taught) is not here. The merge across campaigns
is not built.

## The parts

| File | What it is |
| --- | --- |
| `planner.py` | what a planner is, and how the runner finds one |
| `fixed.py` | the planner of the tree's own: a flow is the steps its spec lists, each one job of `job.py`, in their order |
| `after.py` | what follows a campaign, as such a flow on the machine the call is made on: the session's accuracy check and its sweep, each as steps of its own, a job a round and a job a point |
| `steps.py` | the steps of a run: `init`, `gate`, `plan`, `job`, `book`, `status` |
| `driver.py` | the built-in driver: one process that goes through the blocks and, in passes, looks at every running job and starts every job that can start |
| `__main__.py` | `python -m hyperloom.workflow run`, `status`, `go` |
| `job.py` | one job on its node, through the front door: a campaign, a reading, or what reads a session after its campaign, a sweep or an accuracy check (`python -m hyperloom.workflow.job`) |
| `snakemake/` | the same steps as Snakemake rules: a second driver, for people who run Snakemake |

## A runner and a planner

- **The runner decides nothing about the work.** It knows blocks, jobs, nodes and files.
- **A planner knows what the work is.** It reads the spec, says which jobs a block has and what command each
  runs, reads what a job left, books it, and says how far the whole run is. `planner.py` lists the functions.
- **A planner is named** by `--planner` or by `HYPERLOOM_WORKFLOW_PLANNER`: a module name, or the path of a
  `.py` file.
- **A spec without blocks of its own** runs the planner's fixed list of steps, when the planner has one (`steps`
  and `plan`). Each fixed step is then a block.
- **The planner of the tree's own** (`--planner hyperloom.workflow.fixed`) plans nothing and learns nothing. Its
  spec is a JSON file that lists the steps: `{"steps": [{"id": ..., "kind": ..., "config": {...}}]}`. A step's
  kind is a job of `job.py` (a campaign, a reading, a sweep, an accuracy check) and its config is that job's.
  The steps run one after the other; a step that failed does not stop the ones after it, and the run's state
  says how each ended.

## A run

A workflow is a list of blocks. A block's jobs are known only when the block before it is booked, so a block is
three steps.

```
state0 -> [gate] -> plan 0 -> job, job, ... -> book 0 -> [gate] -> plan 1 -> ... -> book N-1
```

```bash
python -m hyperloom.workflow run    flow.yaml        # drive it; start it again to carry on
python -m hyperloom.workflow status flow.yaml        # how far it is, and what runs now
python -m hyperloom.workflow go     flow.yaml 2 "alice: round 1 looks right"
```

| `run` exits | Meaning |
| --- | --- |
| 0 | the workflow is done |
| 2 | a block that has started was changed in the spec, or removed |
| 3 | it waits for a go-ahead: the message names the file to write, and `go` writes it |
| 4 | another driver holds the workdir |
| 6 | no node is left for the jobs that wait: launches failed on every one. Run it again once they work |
| 75 | a job handed itself over, and the spec says the driver ends there (`handover: stop`) |

## What a run leaves

Under the spec's workdir:

| Path | What it holds |
| --- | --- |
| `state0.json`, `blocks/<k>/state_after.json` | the state before the first block, and after each one |
| `blocks/<k>/plan.json`, `plan.pinned.json` | a block's jobs; the pinned copy is written once |
| a job's folder, with `started.json` and `rc` | the launch record, written before the launch, and the job's exit code |
| `done/<job id>.json` | what a job left, once it ended |
| `nodes/<node>.claim` | which job holds a node |
| `nodes/failures.json` | each node's failed launches in a row |
| `blocks/<k>/events.json` | what happened to a block's jobs and nodes while it ran, for the state's log |
| a job's folder, with `tries.json` and `launch-<n>.json` | how often its launch failed and where, and each failed launch's record |
| `go/round<r>`, `gates/` | a round's go-ahead, and the record that it was seen |
| `blocks/<k>/pins.json` | the jobs pinned to another node since the plan |
| `driver.lock` | held by the one driver of this run. A planner with a state file of its own names it (`_state`), and the lock is then beside that file |

## What the runner holds to

- **A job is launched at most once,** however often a driver runs its step. The pinned plan, the launch record
  and the node's claim are files no driver owns.
- **A job outlives its driver.** It runs in a session of its own; its step only waits for its `rc`.
- **One job a node.** A job that closes another runs on that job's node, before any other job can take it.
- **A killed driver is carried on:** a booked block is not run again, a planned block keeps its plan, and a
  started job is waited for.
- **A launch that fails before its job ran is tried again,** three times at most, on another node when one has
  not failed it. Three failed launches in a row take a node out, until a driver is run again; a launch that
  worked ends the row.
- **A job past its bound is sent SIGTERM, and never SIGKILL.** While its processes still run it keeps its node,
  and the log says so once; when they are gone it is booked failed. A job the runner ended itself teaches the
  planner nothing.
- **A pending job pinned to a node it cannot use is pinned again:** to a node that its repeats are not on, when
  its own left the spec or is out. A job that closes another is not moved: it fails.
- **A run goes on only under the spec that began it:** a started block that was changed or removed is refused,
  and so is a run of the planner's fixed steps given blocks, or the other way round.
- **A job may hand itself over.** One that leaves `rc` 75 has ended its part and not its work, as a campaign
  does at its job's hand-off time. Nothing is booked for it: its node goes back to the pool and its command is
  launched again, sixteen times at most, and the job is booked when a run of it ends another way.
- **A round can wait for a person** (`go_ahead: true` in the spec).
- **A driver can end at a hand-over** (`handover: stop` in the spec): a flow that runs inside one job of a
  scheduler ends with exit code 75 when one of its jobs hands itself over, and a driver run again launches it.
- **A driver can be asked to stop** by its caller: it does so before the next block, so a job that runs is
  waited for and booked (exit code 7).

## What the runner reads of a spec and a state

A planner defines both. The runner reads these keys, and no others.

| Of | Keys |
| --- | --- |
| The spec | `_workdir`, `_flow` (each block's `id`, `block`, `round`), `_state` (the planner's own state file, when it keeps one), `nodes`, `launch`, `launch_by_node`, `measure.job_hours`, `until`, `name`; and its own two, `go_ahead` and `reattach` |
| A job | `id` (it starts with `s<block number>-`), `kind`, `node`, `of` (the job it closes), `after: prepare`, `point` and `recipe` (two jobs with the same pair are repeats of one another) |
| The state | `step`, `log`, `jobs`, `candidate`, `ended_early` |
| A status | `beaten_or_on_par`, `of` |

## What follows a campaign

A campaign that has finished may be followed by steps that read its session and change nothing: an accuracy
check, a sweep over concurrencies. `after.py` runs them as a flow of fixed steps on the machine the call is
made on. `hyperloom conc-sweep SESSION` is such a run with the sweep alone.

```bash
python -m hyperloom.workflow.after <session> --accuracy --sweep --concs 16,128
```

- **A run** is a folder in the session, `<session>/flows/after-<n>/`: its spec, the runner's record, and a
  folder for each step with the step's output and what it left.
- **A sweep is steps of its own,** each a job: `sweep-begin` (which arms can be read here, the summary begun),
  a step for each point (`sweep-baseline-c64`), a step that stops each arm's server (`sweep-baseline-stop`),
  and a last one, `sweep`, which settles the sweep and whose result is the sweep's. What one leaves for the
  next is in the session: the summary, and the arm's server with the tree it serves. So the runner's record
  says which points are read, a stop comes between two points, and a point is the least that is read again.
- **An accuracy check is steps too:** `accuracy-begin`, a step for each arm's round (`accuracy-baseline`,
  `accuracy-optimized`), and a last one, `accuracy`, which gives the verdict and whose result is the check's.
- **A step may need an earlier one** (`needs` in the spec; `fixed.py`). Every step of a sweep or of a check
  needs its first: one that is refused there ends every one of its steps with that refusal, and none of them
  runs.
- **Carried on:** a call with the steps of the session's latest run, when that run is not over, carries it on.
  A step that ended is not run again; one that was cut is launched again and goes on from what it left in the
  session. Any other call begins a new run.
- **A stop:** SIGINT or SIGTERM is passed on to the step that runs, which ends in its own way, and no later
  step is started: the call ends with 7. The signal goes to the step's whole process group, so the round in
  flight is stopped too. A sweep's point or a check's round that was cut that way is no failed one: it leaves
  no row, its step is not ended, and the same call again launches the step and reads it. The shell of a
  step's launch line outlives the signal, so the step's own exit code is always written.
- **A job's hand-off time:** a step that hands itself over ends the call with exit code 75 (the spec's
  `handover: stop`). It is not launched again in the same job, where it would run past the job's end. A point
  of a sweep that would not end before that time stops its arm's server first. Every step counts to the same
  time: minutes in the environment count from the call, not from each step's start.
- **Its exit code:** the runner's when the run did not end (75, 4 another call drives the same run, 7 stopped
  before a step), 2 for what is no session, else the highest of its steps' own.

## A job on its node

A job's command is the spec's, and the runner only starts it and reads its folder. For a campaign and for a
reading, `job.py` is that command: it calls the front door where the served tree is, and leaves `result.json` in
the job's folder.

```bash
python -m hyperloom.workflow.job campaign --config c32.json --out <the job's folder>
python -m hyperloom.workflow.job reading  --config c32.json --out <the job's folder>
python -m hyperloom.workflow.job sweep    --config c32.json --out <the job's folder>
python -m hyperloom.workflow.job accuracy --config c32.json --out <the job's folder>
```

- **A job's config** is a JSON file: a campaign's `hyperloom optimize` arguments and its session, or which launch
  of a session a reading reads, on which tree, at which point. `job.py` lists the keys.
- **A campaign's config is its closing reading's too:** the launch it kept, on the tree as it stands, at its
  point.
- **What a campaign learned** is left as two files a planner can read: its lessons and its map of directions.
- **A campaign whose session is already there is carried on,** so a job that is started again begins nothing
  twice.
- **A sweep and an accuracy check read a session whose campaign has ended:** the launch it began with and the
  one it kept, over concurrencies, or scored by the bench's eval with a verdict. Each leaves its report in the
  session and how it ended in `result.json`. Cut at the job's hand-off time, the job exits 75 and, launched
  again, does what is missing.
- **A sweep's job is the whole sweep, or one step of it** (`step` in its config), and so is an accuracy
  check's: the steps of one sweep may be different processes, since what one leaves for the next is in the
  session.
- **A job that needs another** (`_needs` in its config, written by `fixed.py`) does not run when that one did
  not end with 0: it leaves that job's result as its own and ends with its code.
- **A campaign can go from job to job.** With a hand-off time in the job's environment, the campaign ends its
  part there and the job exits 75; the runner launches it again and the campaign is carried on from its session.

## With Snakemake

```bash
export HYPERLOOM_WORKFLOW_PLANNER=<planner>
bash hyperloom/workflow/snakemake/flow.sh run    flow.yaml
bash hyperloom/workflow/snakemake/flow.sh status flow.yaml
bash hyperloom/workflow/snakemake/flow.sh go     flow.yaml 2 "alice: round 1 looks right"
```

It needs Snakemake 9 on `PATH`. The rules run the same steps on the same files, so a run started by one driver
can be carried on by the other.

| A workflow needs | Snakemake | The steps |
| --- | --- | --- |
| the next block's jobs chosen from results | a checkpoint a block | nothing more |
| a job that ended is never run again | it runs a step again when it did not see it end, and removes that step's output first | the pinned plan, the launch record, the claim |
| a job that outlives the driver | a step is the driver's child | the job runs in a session of its own |
| one job a node | its resources count jobs; they do not name nodes | the claim files |
| a go-ahead | none | a step that fails until a file is there; `flow.sh` turns it into exit 3 and a message |
| a resume after a kill | needs `--unlock` and `--rerun-incomplete` | `flow.sh` passes both, behind the driver's lock |

## Where to read first

| In | What is there |
| --- | --- |
| `hyperloom-1.0/src/hyperloom_multibranch/` | 1.x's session of several branches: its queue, its rule gate and its integrator are the nearest things to a workflow's runner and its merge |
| `hyperloom-1.0/src/hyperloom/` | the `conc-sweep` command: a sweep over operating points is a workflow step |
