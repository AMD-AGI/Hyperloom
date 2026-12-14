---
myst:
    html_meta:
        "description": "What to run after a Hyperloom 2.0 campaign has finished: a sweep of the launch it began with and the launch it kept over concurrencies, and an accuracy check of the two; what each leaves in the session, how a run that was cut is carried on, and the exit codes."
        "keywords": "Hyperloom, Hyperloom 2.0, concurrency sweep, hyperloom conc-sweep, accuracy check, GSM8K, workflow, hyperloom optimize"
---
# Sweep a finished campaign and check what it kept

A campaign works at one concurrency and is graded on speed. When it has finished, two questions are left: how
its result holds at other concurrencies, and whether the launch it kept still answers correctly. Two readers of
the campaign's session answer them:

- **The concurrency sweep** measures two launches at each concurrency of a ladder: the launch the campaign
  began with, and the launch it kept.
- **The accuracy check** scores the same two launches with an eval, and gives a verdict.

Both change nothing. They serve the model and measure, so they need the GPUs the campaign had.

## Before you start

- **A session whose campaign has ended.** A campaign that still runs is refused: what it kept is read once it
  has ended or handed over.
- **The host as the campaign had it:** the same workspace and the same framework tree, set up as the
  [install page](../install/install.md) says. In another container of the same image, the tree the campaign
  kept is laid in before anything is served.
- **matplotlib, for the sweep's curve.** Hyperloom does not install it. Without it the sweep draws no curve and
  says so; everything else is written.

The session is the directory `hyperloom optimize` printed at its end (`session:`).

## Sweep over concurrencies

Ask for the sweep with the campaign, and it runs when the campaign has finished:

```bash
hyperloom optimize --model <model> --framework vllm --conc 64 --conc-sweep-concs 16,128
```

Or sweep a session afterwards:

```bash
hyperloom conc-sweep <session> --conc-sweep-concs 16,128
```

- **The ladder** is the campaign's own concurrency first, then the ones you give, ascending. Without
  `--conc-sweep-concs`, the ones the base launch's recipe publishes are taken; `--enable-conc-sweep` asks for
  the sweep with those.
- **Two arms:** `baseline`, the launch the campaign began with on the tree it began on, and `optimized`, the
  launch it kept on the tree it kept.
- **One server an arm.** The baseline arm's server is booted once and read at every concurrency, then the
  optimized arm's. A point that does not measure ends its server, and the next point boots one.
- **An AgentX session** is swept by replays: each point replays the campaign's corpus for the campaign's own
  window, on a server of its own. A ladder of seven concurrencies is fourteen such replays.
- **The sweep is outside the campaign's hours.**

### What it leaves

In the session's `reports/`, written again after every point:

| File | What it holds |
| --- | --- |
| `conc_sweep_summary.json` | the sweep's `status`, each arm's points, a `comparison` row for each concurrency (the two values and the optimized over the baseline), and a `summary` (the pairs that measured, the best and the median speedup) |
| `conc_sweep_raw.csv` | a row a point |
| `conc_sweep_curve.png` | both arms, a point a concurrency, drawn at the sweep's end |

The session's reports are written again with the sweep in them: `reports/final.md` has a table, a row a
concurrency, and `reports/final.json` points at the summary and the curve. The pair at the campaign's own
concurrency is the campaign's whole gain measured again, and the reports give it as the validated gain.

### How a sweep ends

| `status` | What it means |
| --- | --- |
| `succeeded` | both arms measured at every concurrency |
| `partial` | at least one concurrency has both arms, and at least one has not |
| `failed` | no concurrency has both arms |
| `skipped` | there is nothing to compare; `skip_reason` says why |
| `cancelled` | the sweep was cut: a stop, or the job's hand-off time (`cancel_reason`) |

A sweep is skipped when the campaign kept no change (`no_optimization`), when there is no concurrency to sweep
(`no_sweep_points`), and when the campaign kept a source change and its tree is not here
(`kept_tree_not_here`; `skip_detail` says why).

## Check the accuracy

```bash
python -m hyperloom.workflow.after <session> --accuracy --limit 400
```

- **Two rounds,** each on a server of its own: the launch the campaign began with, then the launch it kept.
  A round sends no load and runs the eval alone (GSM8K). `--limit` is how many of the task's questions a round
  scores; without it, all.
- **The model's own text is scored.** A launch that simulates the acceptance of a draft has the simulation
  taken out for the round.
- **The verdict:** the kept launch passes when its score is at most 0.05 below the baseline's.
- **After an AgentX campaign** `hyperloom optimize` runs the check by itself, before the sweep when one is
  asked for; `--no-agentx-accuracy` says no. A check that finds a drop fails the command: a launch that lost
  accuracy is not delivered.

It leaves `reports/accuracy.json`:

| `status` | What it means |
| --- | --- |
| `passed` | both launches scored, and the kept one is within the tolerance (`passed` is true) |
| `dropped` | both scored, and the kept one is more than the tolerance below (`passed` is false) |
| `not_scored` | a round did not score, or the two evals were not defined alike; `reason` says which |
| `skipped` | nothing to compare: a campaign that kept no change has its baseline scored, and no verdict |
| `cancelled` | the check was cut: a stop, or the job's hand-off time |

Each side of the report, `baseline` and `optimized`, has its `accuracy`, its round's status, the round's folder
and how long the round took.

## Both in one run

```bash
python -m hyperloom.workflow.after <session> --accuracy --limit 400 --sweep --concs 16,128
```

The check runs first, then the sweep.

## A run that was cut

What follows a campaign runs as steps, each a process of its own: a sweep's first step, a step for each point,
a step that stops each arm's server, and a last one that settles the sweep; a check's first step, a step for
each round, and one for the verdict. The session keeps the record of each run under `flows/after-<n>/`: a folder
for each step, with the step's output (`job.log`) and what it left (`result.json`).

- **The same command again carries the run on.** A step that ended is not run again, and a point the summary
  holds is not measured again. A later sweep with more concurrencies measures only the new ones, as long as
  each arm's launch and tree are what they were.
- **A stop.** Ctrl-C, or SIGTERM to the command, is passed on to the step that runs, and the command exits 7.
  The point or the round in flight is stopped with it: it is not measured, and it is not written as one that
  failed. The arm's server is stopped, the framework tree is put back as the sweep found it, and no later
  step is started. The same command again reads that point and goes on.
- **A job's hand-off time.** With `HYPERLOOM_JOB_UNTIL` or `HYPERLOOM_JOB_MINUTES` in the environment
  ([Environment variables](../reference/environment-variables.md)), a point or a round that would not end
  before that time is not started. The command exits 75, and the same command in the next job goes on from
  there. After `hyperloom optimize`, the next job's `--resume-from` carries the check and the sweep on without
  starting the campaign again.
- **One reader of a session at a time.** A second sweep or check of the same session is refused while the
  first one runs.

## Exit codes

| Code | `hyperloom conc-sweep` and `python -m hyperloom.workflow.after` |
| --- | --- |
| 0 | the sweep ended `succeeded`, `partial` or `skipped`; the check ended `passed`, `dropped` or `skipped` |
| 1 | the sweep ended `failed` or `cancelled`; the check ended `not_scored` or `cancelled` |
| 2 | refused: what is no session, a campaign that still runs, a concurrency or a limit that is none |
| 3 | another sweep or check holds the session |
| 4 | another call drives the same run |
| 7 | stopped before a step |
| 75 | handed over at the job's hand-off time: not ended, and the same command carries it on |

A verdict against the kept launch (`dropped`) is a result of the check, not a failure of it: the check exits 0,
and `hyperloom optimize`, which delivers the launch, exits 1.

## Reading the figures

- **A point is one round.** Read a difference between the two arms against the spread of rounds on your host,
  which a sweep does not measure.
- **Each arm's first point is read on a server that was just booted,** the later ones on a server that has
  served. The pair at one concurrency is like for like; the shape of an arm's curve is not, at its first point.
- **A change may pay on the campaign's load only.** The sweep sends the campaign's kind of load at other
  concurrencies; it says nothing of another workload.

When a line of the output is not clear, see [Troubleshooting](../reference/troubleshooting.md).
