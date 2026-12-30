---
myst:
    html_meta:
        "description": "Understand the Hyperloom optimization loop: a session of PRELUDE, EXPLORE, FINAL and CLOSE, its branches and specialists, the judge, the rule gate, the integrator, and the files a session leaves."
        "keywords": "Hyperloom, optimization loop, PRELUDE, EXPLORE, FINAL, CLOSE, branch, specialist, judge, rule gate, integrator, blackboard, recipe, session artifacts, AMD GPU, ROCm, LLM inference"
---
# Hyperloom optimization loop

A Hyperloom session is one scheduler process, started by `hyperloom run` (see
[Run a Hyperloom session](../how-to/run-multibranch.md)). It runs four phases in
order, then sweeps concurrency:

```text
PRELUDE -> EXPLORE -> FINAL -> CLOSE
```

The search is a tree of branches. Each specialist branch is worked by one
specialist, an LLM agent that proposes changes and asks for them to be measured;
the measurements, not the agents, decide what is kept. The integration branch
collects the changes that hold up together, and FINAL chooses the commit the
session hands on.

## The parts of a session

| Part | What it does |
|---|---|
| Scheduler | Runs the phases, opens and stops branches within the session's caps, applies the judge's decisions and ends the session. |
| Specialist | One long-running agent per branch (`claude`, `codex` or the DeepSeek Harness), working in a worktree of its own. It writes changes, submits tests and reads their results. |
| Toolbox | Measures every test in a fresh sandbox on this machine's cards. It queues tests by priority and by each branch's K, the tests that branch may run at once; a profile test runs alone. |
| Rule gate | Judges each measurement against its parent's record, holds it to the accuracy gate and decides what lands: commit it, retest it, fork for its fix, or only record it. It is the one writer of a branch. |
| Judge | An LLM the scheduler asks every 600 s and when an event changes what the branches are worth. Inside the scheduler's caps it decides each branch's K, which branches to stop and what new branches to open. |
| Integrator | Carries specialist commits onto the integration branch, testing each merge before it lands. |
| Blackboard | The one store the parts coordinate through: test records, claims, branch logs, learnings and each branch's inbox. |

A change is a **recipe**: the launch's added and removed server arguments and
environment variables, patches by component, and kernel artifacts. Each commit
of the session's experiment repository is one recipe. The root commit is the
framework as the session runs it: the checkout `FRAMEWORK_REPO_PATH` names, at
its `HEAD`, or the installed package, on the session's image and frozen base
launch.

## PRELUDE

PRELUDE roots the session and measures its baseline:

1. The root recipe is committed and the integration branch is opened on it.
2. Three things are started together, and any of them failing ends the others:
   - the baseline: the rule gate measures the root as many times as it needs (three
     for an InferenceX workload) and sets the session's bar from the spread of
     those readings. An AgentX root is tested for accuracy beside it, as FINAL
     tests a candidate (see [FINAL](#final));
   - a profile test of the root, and its trace digest, so the first judge call and
     the specialists read where the time goes. The toolbox runs a profile test
     alone, so it runs before or after the baseline tests, not beside them;
   - the replay of the Recipe KB champion for the session's scope, when the KB
     has one (see [Local Recipe KB](../reference/integrate-kb.md#local-recipe-kb)).
     The champions are also warm-start leads for the specialists.
3. The longest root test is how long one test of this workload takes. It is
   FINAL's reserve.

A baseline that does not serve, or an AgentX root whose GSM8K score is missing or below
the floor [FINAL](#final) describes, ends the session in PRELUDE (`prelude_baseline_failed`), with the reason;
PRELUDE repairs nothing. `hyperloom enablement` repairs a baseline that does not
serve before the session and hands its launch over (see
[Repairing a combo first](../how-to/run-multibranch.md#repairing-a-combo-first-hyperloom-enablement));
it runs no GSM8K on AgentX, so it does not help a root that serves and scores too low.
A resumed session runs no PRELUDE: it reads back what the first one recorded.

## EXPLORE

EXPLORE opens the branches the operator asked for first: one per
`--specialist-prompt` direction, then one per `--autonomous-agent`. The opening
judge call fills the slots left under `--max-branches` with an opening batch.
They all start from the root, or from the Recipe KB champion when its replay beat
the baseline. Gains are still measured from the root.

Component agents work the directions of one map, a share each, and a session
given `--max-rounds N` maps for them again, from the integration head, once the
branches of the round before have ended; see
[Options of `run`](../how-to/run-multibranch.md#options-of-run).

### What a specialist does

A specialist reads its branch's brief, the profile, the warm-start leads and what
other branches learned, then writes a change in its worktree and submits a test
of it. It claims the state it is about to test, so two branches do not measure
the same one. It can also start analyses (a trace of a candidate, a `knob_tune`
sweep of a compile-time kernel parameter) and, with `--dev-leases`, borrow cards
for a while to check that a kernel runs or to run KernelForge.

On a local session with one GPU and TP=1, the toolbox normally reserves the
card for tests. Set `HYPERLOOM_SHARE_MEASUREMENT_CARDS=1` on the host to lend
it **between** tests. A running, queued or submitting test takes priority over
a new lease. A test submitted during a lease waits outside its execution
timeout until the sandbox stops and the driver confirms the card is free.
If the driver cannot confirm that, the toolbox keeps checking without a
timeout. A failed lease watch ends the shared lease and returns the card
through the same cleanup path.

- A dev sandbox gets up to five minutes. A long KernelForge lease renews in
  five-minute intervals only while a process runs and no test waits, up to
  the requested duration or six hours, whichever comes first. A waiting test
  stops renewals. An idle sandbox yields at the next check; an active one
  gets a yield notice and a bounded shutdown period. Once a lease ends,
  that branch waits ten minutes before it can borrow again.
- For `forge-loop`, prepare a fresh Git workspace below the long lease's
  root. Call `dev_sandbox_start` with `forge_loop_args` instead of `command`
  and `cwd`: an array of CLI arguments starting with `--workspace`, its
  absolute path, `--kernel`, the kernel path, `--driver`, the driver path,
  and any session options. Run this job alone. Keep reading the same process
  number with `dev_sandbox_read` while it yields. `dev_sandbox_release`
  cancels the job, including a pending resume.

  When any test queues, even one from the branch running Forge, Hyperloom
  creates the workspace's `.stop` file.
  Forge checks it between iterations. If Forge records a `force_stop` pause,
  Hyperloom returns the card and resumes the same campaign with `--resume`
  when the GPU is idle. A paused job keeps the only dev sandbox slot, not
  the GPU. Waiting counts against the original deadline.
  The 60-second shutdown budget allows 5 seconds for detection, 25 for
  voluntary shutdown and 30 for termination. Driver cleanup can take
  longer. If a long iteration prevents Forge from reaching a checkpoint in
  time, unsaved work may be lost. Hyperloom preserves the workspace but
  does not replay a shell command, start over or override an operator stop.
  Other Forge workflows do not resume automatically.

This does not enable `knob_tune` on the only GPU, and it changes nothing for
multi-GPU sessions.

A specialist that crashes is restarted on its branch; one that ends idle again and
again, or gives up, is stopped and its slot freed. The commits it made stay on
the blackboard, so the integrator may still merge them.

### How a candidate is judged

Every test is held to the same rule, whoever submitted it:

- **The bar.** An InferenceX candidate's throughput is compared with its parent's
  recorded value. A gain must clear the bar PRELUDE set, twice the relative
  spread of the baseline readings and at least 0.6%, and is then retested on
  another sandbox before it counts. An AgentX candidate is judged on its objective
  (`--agentx-objective`), with guards on the other axes; see
  [Options of `run`](../how-to/run-multibranch.md#options-of-run).
- **Correctness.** A candidate must keep the accuracy gate (an eval score on
  InferenceX, the request error rate on AgentX), and an InferenceX candidate that
  drops requests is refused.
- **The decision.** A gain that holds is committed on its branch. A correctness
  fix is checked against its reproduction case, then landed or forked onto a
  branch of its own. The rest is recorded, with the reason, in the branch's log.

Before a test that carries patches is given cards, its toolbox compiles and
imports the patched files on CPU; a stack that does not import fails as the
candidate's (see [Environment](../how-to/run-multibranch.md#environment)).

### The judge

The judge reads the roster and each branch's progress, the remaining budget, how
similar archived sessions went, what each branch changed on its own, how far
each lies behind the integration head, and what is known of each specialist. It
answers with one decision: the K of each branch, the branches to stop, the
branches to open (each briefed on a focus, an op of the profile), or
`stop_session`. The scheduler cuts the decision to its caps. A branch is held
until its first explore tests are judged, while a candidate of it waits for its
confirm, and while it waits for a dev sandbox: the judge may not stop it then. A
failed judge call keeps things as they are.

### Integration

The integrator offers the committed specialist commits to the integration branch
in rounds, as many at once as the integration branch's K. Each merge is tested
from the integration head and judged by the rule gate; the one that may be merged
and gained most lands, and the other candidates of the round are tried again on
the new head. A merge also runs the regression set, the reproduction cases of
every correctness fix the commit builds on, so nothing on the integration branch
is ever reverted. A branch whose head leads the integration head by more than the
bar while its own commits fail to merge is adopted whole. Where two branches set
one value differently, the candidate's wins and the integrator records the
override in `MB-integration/MB-merges.jsonl`.

### When EXPLORE ends

EXPLORE ends when the time FINAL and CLOSE need is all that is left before the
deadline (`--max-hours`), when the GPU hours or LLM dollars run out
(`--max-gpu-hours`, `--max-llm-usd`), when the judge stops the session, or on a
stop signal. Every specialist branch is then stopped and its tests withdrawn, and
a profile of the integration head still running is taken back; a merge whose
first reading already gained is given the time of one test to confirm and land.
A session left with fewer usable cards than one test needs ends EXPLORE too and
skips FINAL (`no_measurement_cards`).

## FINAL

FINAL chooses between two candidates: the integration head and the specialist
head with the highest recorded value. Each is validated as a session measurement:
a cold-start reproduction at the workload's concurrency, held to the accuracy
gate and compared with the commit's own record; for InferenceX, one sweep test
over the concurrencies around it; for AgentX, whose trace replay checks no answer, an
accuracy test; and every case of the session's regression set.
If the first two AgentX tests disagree on whether all applicable speed guards
hold, FINAL runs a third and clears the speed refusals when two of the three keep
every guard. Request completion, power and accuracy are not decided by the vote.
The candidate that carries the fewest of the root's defects and measures best at
the operating point is chosen, unless its sweep points fall more than 5% below the
other's at the same concurrency. A FINAL that chooses nothing names each
candidate's reason.

FINAL cold-starts the root once beside the candidates as well, and the gain it
reports is over the higher of that value and the baseline, which was measured
hours earlier: a machine that was slow at either time does not raise the gain.

The AgentX accuracy test runs the full GSM8K at the session's concurrency on a
server of its own: the candidate's launch with its draft and without simulated
acceptance, so the answers are the model's own. Two rules hold
its strict-match score:

- **InferenceX's score for the model** at the pinned commit
  (`infx/evals/thresholds.yaml`): 0.90, or a model's own, such as 0.94 for
  Qwen3.5. A model is found by its Hugging Face id or directory name in
  `configs/amd-master.yaml`; one that is not named there is held to 0.5, the floor
  of an InferenceX workload's eval.
- **At most 5 percentage points under the root's score** in PRELUDE, the drop an
  InferenceX workload allows too.

A candidate that breaks either, or has no score, cannot be chosen. The root is held
to the first rule in PRELUDE, and FINAL does not run its accuracy test again.
`MB-report.md` gives the scores and, apart from them, the request error rate gate.

## CLOSE

CLOSE stops everything (no fork is admitted, no test runs, no process the session
started is left) and then exports what the session found:

- the chosen commit's recipe to the Recipe KB, when it beats the scope's
  champion;
- its search tree to the RSI archive and its learnings to the lesson pool
  beside it, from which the next sessions' briefs are
  drawn;
- `MB-reports/session_breakdown.json`, `MB-reports/MB-report.json` and
  `MB-reports/MB-report.md`.

After CLOSE the session sweeps the root and the chosen commit over concurrency;
see [Concurrency sweep after CLOSE](../how-to/run-multibranch.md#concurrency-sweep-after-close).

A session that stopped before FINAL is continued with `hyperloom run --resume`
or finished with `hyperloom final-only`; see
[Resuming a stopped session](../how-to/run-multibranch.md#resuming-a-stopped-session).

## Artifacts to inspect

Paths are relative to the session directory, `MB-<UTC>-<id>` under
`$USER_DATA_PATH/<model>/`.

| Path | What it holds |
|---|---|
| `MB-manifest.json` | The session's settings, deadline, image and code version; what a resume reads. |
| `MB-logs/MB-scheduler.log` | The scheduler's log. |
| `MB-repo/` | The experiment repository, a bare git repository: one recipe document per commit, from the root commit PRELUDE makes. |
| `MB-blobs/` | The patch and kernel files the session's recipes name, each under its sha256. |
| `MB-scheduling/MB-decisions.jsonl` | One line per scheduling decision: phases, judge calls, branches opened and stopped. |
| `MB-scheduling/MB-judge.jsonl` | Every judge call: its prompt, the reply and any error. |
| `MB-scheduling/MB-roster.json` | The branches, where each started, its K and why it stopped. |
| `MB-flow/` | The session as a flow of its phases: which phase it is in, and how each one ended; in a session that is to be swept, one block more after `final`, `sweep`, pending while the sweep has points left. `hyperloom workflow status --planner hyperloom.scheduling.session_flow MB-flow/flow.json` prints it. A phase it counts as running has started and not ended: the record does not say whether the session's process still runs, and shows a killed session the same. Its `closed.json` is the last close CLOSE reported: how the session ended then, whether FINAL chose, and where the flow stood; a run that goes on from that close removes the file, and its own CLOSE writes the next. A session an earlier version wrote has no `MB-flow/`. |
| `MB-scheduling/MB-alive` | The driver's sign of life, written each minute while the session runs, but not while it pauses for a review before EXPLORE; a resume reckons the time a killed session was down from it. |
| `MB-integration/MB-merges.jsonl` | One line per merge attempt: the candidate, the head, the outcome and the overridden values. |
| `MB-branches/<branch>/` | Each branch's worktree, its specialist's session and its dev sandboxes. |
| `MB-toolbox/` | The frozen base launch (`base_launch.json`) and every test's output. |
| `MB-final/` | Each step of FINAL's validation that ended with an answer, by candidate, the first two cold starts of a reproduction that needs a third, and what FINAL chose. Made when FINAL has a step to keep; over a session whose FINAL was cut, a `final-only`, or a `run --resume` that goes straight to FINAL, reads the steps back. |
| `MB-reports/MB-report.json`, `MB-report.md` | How the session ended (`stop_reason`), the commit FINAL chose, and the exports. |
| `MB-reports/session_breakdown.json` | The session's tests, branches, lineage, spend and final choice, for dashboards and the RSI. |
| `MB-reports/conc_sweep_summary.json`, `conc_sweep_raw.csv`, `conc_sweep_curve.png` | The [concurrency sweep after CLOSE](../how-to/run-multibranch.md#concurrency-sweep-after-close), which runs unless `--no-enable-conc-sweep` is given: its summary (also carried into `session_breakdown.json`), every point measured and, with matplotlib installed, the curve. |
