---
myst:
  html_meta:
    "description": "Hyperloom release notes: headline capabilities and breaking changes for versions 1.3.0, 1.2.1 and 1.2.0."
    "keywords": "Hyperloom, release notes, LLM inference, AMD GPU, ROCm, agentic optimization, TraceLens, GEAK, KernelForge, Primus-Claw, bare metal, kernel optimization"
---

# Hyperloom release notes

The current packaged version is 1.3.0 (`pyproject.toml`). This page
summarizes the headline capabilities and carries the changes on `main` that no
release has shipped yet. For the per-change history of earlier releases, see
that release's `docs/release-notes.md` at its tag — for example
[v1.1.5](https://github.com/AMD-AGI/Hyperloom/blob/v1.1.5/docs/release-notes.md)
carries all entries back to 1.0.0a1.

## Unreleased

### Release notes

Merged to `main` and not yet carried by a tagged release. Each entry moves
into the [release](https://github.com/AMD-AGI/Hyperloom/releases) that ships
it.

### Added

- **A llama.cpp session can profile.** A `profile` test of `--framework llamacpp` was refused with
  `unsupported_kind`; it now runs `llama-server` under `rocprofv3`, and the `trace` tool ranks the kernels of the
  measured window by summed device time, as it ranks a Loom server's dispatches. Such a profile leaves no op shares,
  so only a specialist's request starts one. The host needs `rocprofv3`. A dispatch table the tool cannot read now
  fails with `invalid_dispatch_profile` (it was `invalid_hal_profile`). See [Kernel execution
  path](reference/kernel-execution-path.md).

- **A session can give a branch to the engine.** **Breaking** where an adapter package for the engine is installed
  beside Hyperloom: uninstall it; and for an unattended session given an Arbor checkout as `--autonomous-agent PATH`:
  it now waits for a person to review the map, so pass `--no-review-gate` (see [Upgrade](reference/upgrade.md)).
  `hyperloom run --autonomous-agent engine` opens a branch that the
  engine ([Arbor](https://arxiv.org/abs/2606.12563), an optimizer with a loop of its own) runs inside the cards and
  the time the session gives it; every change it keeps is measured again by the session before it counts, committed
  on the branch and merged into the integration branch as a specialist's is. The word `engine` asks for the
  engine: the checkout `HYPERLOOM_ENGINE_ROOT` names, else the folder `hyperloom/campaign` of a clone, when there is
  an engine in it; an agent of your own in a folder named `engine` is now given as `./engine`. The wheel carries
  the engine, without its tests, in the folder `hyperloom/campaign` where its packages are installed, so a
  `pip install` is enough and there is nothing to clone and no variable to set. A session asked for the engine
  where none is
  found, or by an installation that declares no adapter for it, is refused as a usage error, and so is a
  `run --resume` of such a session there. Hyperloom
  now declares the engine's adapter itself (entry-point group `hyperloom_multibranch.component_agents`): before, no
  adapter was shipped, and an engine's checkout given as `--autonomous-agent PATH` was onboarded by a model, as any
  agent with no adapter is. The
  adapter writes the engine's config from the session's own settings; hands a credential the base launch lends as
  its digest, never its value; tells the engine the session's rules (the variables a change may not set, that the
  prefix cache's switch is not a keep's to change, the form a server flag must have, where the dossier the session
  carried is); and refuses a checkout that lacks a setting the session needs, naming the release that has it.
  See [Run a session with an engine branch](how-to/engine-branch.md).

- **Component agents can map more than once: `--max-rounds N`.** One map round is one map, split into a share for
  each agent. With `--max-rounds N` (default 1, which is a session as before) a further round opens once every
  agent's branch of the round before has ended: a mapping branch maps again from the integration head, and its
  shares open as the first round's did, while EXPLORE has time left for a dossier pass, a share and the
  tests that judge what it keeps. With the review on, each round's map waits for a person. A count below 1, or above 1 with no
  `--autonomous-agent`, is a usage error.

- **`hyperloom workflow` runs several Hyperloom commands as one flow.** A JSON file lists steps, each one command
  (an enablement, a quantization, a session, a sweep); `hyperloom workflow run FLOW` runs them in their order and
  keeps a record of how each ended, a step that needs a failed one does not run, and `run` on a flow that was cut
  carries it on. The flow file is checked whole before its first step starts: a kind, a config key or a value
  the step could not run is refused with the step's ID. `run` exits 0 when every step did, else with the first
  failed step's code; a step that hands itself over ends the run with 75, and the next `run` launches that step
  again. See
  [Run several Hyperloom commands as one flow](how-to/run-a-flow-of-commands.md).

- **A session can place its agents' branches on other nodes: `HYPERLOOM_NODES`.** The variable names a JSON file
  of the other nodes a session is given, each with its name, its cards and the words that run a command in the
  session's container there. The branch of an `--autonomous-agent` is then placed on another node first, on that
  node's cards; a specialist's branch and every test the session runs itself stay on the node the session runs on.
  Each node is proved once when the session starts (its name, the account, the image, the session's directory, free
  cards of the session's kind that read as it declares, the credentials by name, the model and what the gate's client
  reads, the session's `python3` and the agent's CLI, its clock), and a node with a problem is left out, with the
  problem in the log and in `MB-toolbox/nodes/nodes.json`. A credential whose variable's name or value gives it away
  is not sent to a node: the node's container must hold it. An agent on another node runs unconfined in that
  container, which the session's isolation record says. A branch's stop ends what it has on its node, and one the node
  did not confirm is named in the report. A session given other nodes must be in a directory no other account can
  reach, and is refused otherwise (exit 1).
  See [A session on several nodes](how-to/run-multibranch.md#a-session-on-several-nodes).

- **A session is a flow of its phases, with a record: `MB-flow/`.** PRELUDE, the map, EXPLORE, FINAL and the
  concurrency sweep run as the blocks of one flow, and `MB-flow/` in the session's directory records which phase the
  session is in and how each one ended (`hyperloom workflow status --planner hyperloom.scheduling.session_flow
  SESSION_DIR/MB-flow/flow.json`). `hyperloom run --resume` goes on from where the flow stands. A session cut in
  EXPLORE goes on with EXPLORE, as before. A session whose EXPLORE had ended and whose FINAL was cut enters at FINAL
  alone: before, a resume always went through EXPLORE again, and one whose deadline had passed ended at once with no
  FINAL. Hours given to such a resume with `--extend-hours` are not used, and a WARNING says so. A session an earlier
  version wrote has no `MB-flow/`, and `run --resume` and `final-only` refuse it as before: a session is resumed by
  the tree that wrote it, the same release or, from a checkout, the same commit. See
  [Upgrade](reference/upgrade.md#recommended-run---resume-goes-on-from-where-the-session-stood).

- **A FINAL that was cut goes on from the steps that had ended.** FINAL keeps each step of a validation that ended (in
  `MB-final/`, which is made when FINAL has a step to keep: a new session's directory has no empty one). A `final-only`
  over a session whose FINAL was cut, and a `run --resume` that goes straight to FINAL, read those steps back and run
  the ones that are left, where they started over before. A reproduction or a sweep is read back only on the node that
  measured it, and a regression verdict only while the session holds the cases it covered, which a case registered by
  another session can join. A sweep that the infrastructure failed, or a regression set whose only failures are cases
  without a verdict, runs again.

- **A session can run as a chain of scheduler jobs, and says so with exit code 75.** **Breaking** only for a
  launcher or a reader of a session that sets the new variable. A leg told when it is over
  (`HYPERLOOM_LEG_UNTIL`, Unix seconds, in the environment) hands the session over one CLOSE grace before that
  time: EXPLORE ends with no merge waited for, FINAL starts no step that would end later, CLOSE runs, and the command
  exits **75**. The report then has `stop_reason` `leg_time_exhausted` and no FINAL, and
  `session_breakdown.json` has `outcome.status` `handed_over`: the session has not ended, and
  `hyperloom run --resume` in the next job carries it on, as often as its time takes. A leg that failed, or whose
  stop left something behind, exits 1 and never 75, and so does a leg too short for PRELUDE, for anything but
  CLOSE, or for one step of FINAL where it has nothing else to run: its `error` says how long a leg must be. `HYPERLOOM_LEG` and
  `HYPERLOOM_LEG_BEFORE` name a leg and the leg before it: a named leg holds the session's lock under its name, the
  first leg too, and the next leg takes over the lock a killed leg left, where before a person had to delete it.
  The search tree is archived by the leg that ends the session. Before, a session longer than a job was killed by the
  scheduler's wall, with the test in flight lost and nothing to say the session should go on. A session told no time is
  as it was. See [A session across several legs](how-to/run-multibranch.md#a-session-across-several-legs) and
  [Upgrade](reference/upgrade.md#required-a-launcher-that-tells-a-session-its-jobs-end-handles-exit-code-75).

- **A map a mapping branch's dossier pass made outlives its leg.** The session records how the pass ended, in
  `warm/pass.json` under its agent plans, before the map is reviewed or split. A mapping branch that opens in a later
  run, a plain `hyperloom run --resume` included, while that map is still to hand out, runs no pass again and records
  `agent map: the dossier pass of an earlier run is used`. So a leg that holds the pass and too little time for a
  share after it leaves the map to the next leg, and a review of the map that a person decided between two legs is the
  one the next leg reads. A review still pending gets a new page with that leg's clock. The map is split as the person
  left it, one generated from the root's profile included, and a share that opens in a later leg is given the dossier
  the pass wrote. Before, the next leg ran the pass and asked for the review again. See
  [Review the agent map](how-to/multibranch-review-gate.md).

- **The concurrency sweep is the last block of a session's flow and goes on across legs.** In a leg that is told
  its time the sweep starts no point that would end later than one CLOSE grace before that time, and with points
  left the command exits 75 though the session has ended and chosen. `hyperloom run --resume` over a session that
  closed after FINAL and whose sweep is left is then admitted, though FINAL chose, and runs the sweep alone: before,
  it was refused (exit 2), and in a chain of jobs the scheduler's wall cut the sweep and nothing ran the rest. A
  sweep's report marks each point left for want of time, the session's flow record says how many, and a point's row
  names the node its test ran on. `--extend-hours` over a session whose sweep is left goes on with the session
  instead, when FINAL chose nothing: the sweep that round left is not run, and the round it then runs ends with a
  sweep of its own. Without it, a session whose FINAL chose nothing is swept alone too, where a resume explored again
  before.

- **A session resumed on another node measures its baseline there, and FINAL reads each value against its own node's
  baseline.** **Breaking** for a reader of the report's FINAL table: the column `waived for the root` is now `waived
  (the root, or a record of another node)`. A `run --resume` on another node of the same kind measures the root and
  the integration head again before EXPLORE opens, or before a FINAL it enters alone: before, every new test was
  judged against the baseline another node had measured. In another image, on another count of cards or from another
  base launch the resume is refused (exit 1), on the baseline's node too, and the session is left as it was. The
  deadline does not cut these tests: with no time left after them the session goes on to FINAL, and a leg told its
  time that is too short for them starts none, exits 1 and says how long a leg must be. So does a leg that measured
  them and ended no other test, where legs on a node each would go on without end. FINAL ranks heads recorded on
  different nodes by what each gained
  over its own node's baseline, and holds each candidate to its record carried to the node FINAL runs on: the value
  the judgement that made the commit recorded, times this node's baseline over the baseline that value was read
  against, within the tolerance a record always had. That holds a head recorded on another node, and the head a leg
  measured again on its node, so a commit that does not hold its record is not reproduced under another node name
  either. Two things every session on this machine's cards now writes, whether or not it changes node:
  `MB-toolbox/baseline-environment.json`, what the baseline was measured on (before, only a hosted session wrote it),
  which the resume reads; and, in `MB-report.json`, the keys `node` and `carried` for each FINAL candidate, null
  unless the baseline was measured more than once.

### Changed

- **vLLM and SGLang are profiled with ruppell.** **Breaking** for a package that declares a tracer under the
  entry-point group `hyperloom.measure.second_tracers`, which is no longer asked, and for a reader of
  `module_shares_path` or `tracer_*` in the `trace` tool's result, which are gone. A profile test of either framework,
  AgentX included, now runs its server under ruppell, which names the module of a kernel of a graph replay
  too. Where ruppell cannot be used, the profile is taken with the PyTorch profiler as before, and the result's
  warnings say why; `HYPERLOOM_PROFILER=pytorch` asks for that profiler. The default profile of an AgentX replay is a
  sample over a longer window, and its digest gives no timeline and its coverage phase by phase. Under the
  PyTorch profiler a replayed kernel no longer gets the module of an eager kernel of its name. See
  [Upgrade](reference/upgrade.md#required-a-second-tracer-declared-as-an-entry-point-is-no-longer-asked).

- **The validated vLLM stack is 0.36.0 (ROCm 10.1 docker image and source build).** The recommended image is
  `docker.io/vllm/vllm-openai-rocm:v0.36.0-rocm101` (docs, examples and the installer hint), and the bare-metal
  default for ROCm 10.1 is `VLLM_SOURCE_REF` at the `v0.36.0` release commit. The bare-metal source route now stops on
  Python 3.10, which vLLM no longer supports. Upgrade note: move from `v0.35.0-rocm101` to
  `v0.36.0-rocm101`, and use Python >= 3.11, < 3.15 for a source build. 0.36.0 removed no vLLM server argument.

- **The validated SGLang stack is 1.0.1.** The recommended images are `lmsysorg/sglang-rocm:v1.0.1-rocm10-mi30x` and
  `-mi35x` (docs and the installer hint; these tags carry no date), and a bare-metal install defaults to `SGLANG_REF`
  at the `v1.0.1` release commit with `SGLANG_PRETEND_VERSION=1.0.1`. Upgrade note: move from
  `v1.0.0-rocm10-*-20261206` to `v1.0.1-rocm10-*`. 1.0.1 removed no SGLang server argument; it deprecates
  `--max-loaded-loras`, `--max-loras-per-batch`, `--lora-eviction-policy` and `--kda-dwdp-size` for
  `--max-host-loras`, `--max-device-loras`, `--device-lora-eviction-policy` and `--dense-dwdp-size`.

- **An AgentX session tests accuracy, in PRELUDE and in FINAL.** It judged correctness by the request error rate alone,
  so a change that made the model answer wrongly could be handed on, and its report said accuracy had passed. GSM8K
  now runs, in a test of its own, on the root and on each candidate of FINAL, with the draft kept and no simulated
  acceptance. A root below the score InferenceX asks of the model (0.90, for Qwen3.5 0.94), or without one, ends the
  session in PRELUDE (`prelude_baseline_failed`); such a candidate, or one more than 5 percentage points below the
  root, cannot be chosen. A session takes one more test at its start and one per candidate at FINAL. See
  [FINAL](conceptual/optimization-loop.md#final) and
  [Upgrade](reference/upgrade.md#recommended-session-report-fields-and-files-that-changed).

- **FINAL measures the root again beside its candidates, and the gain it reports is over the higher of that value and
  the baseline.** **Breaking** for a reader of `gain_pct` (see
  [Upgrade](reference/upgrade.md#required-a-reader-of-a-session-s-final-gain-reads-it-over-the-higher-of-two-root-values)).
  The gain was over the baseline PRELUDE measured hours earlier, so a baseline that was measured too low was reported
  as a gain. FINAL now cold-starts the root once, in the same queue as its candidates, and `MB-report.md` gives both
  values. FINAL takes one root test longer; an AgentX test at the default trace window takes 75 to 90 minutes.

- **The Recipe KB is given the gain FINAL reports.** CLOSE wrote the gain over PRELUDE's baseline, so one that was
  measured too low raised the gain of the record, and an AgentX champion is chosen by its gain. An AgentX record's
  `candidate_interactivity` and `baseline_interactivity` are the two values that gain compares. When FINAL could not
  measure the root, an InferenceX record is written without its gain and an AgentX one is not written
  (`root_not_measured`). A record an earlier session wrote keeps its gain.

- **`--max-branches` defaults to 1 for every way of starting a session.** **Breaking** for `python -m
  hyperloom.cli.session run`, which opened four branches without the option and now opens one; `hyperloom run` is
  unchanged. `hyperloom run` no longer rewrites the command line it hands over: the session command's own default is
  one. Pass `--max-branches 4` to keep four. See
  [Upgrade](reference/upgrade.md#required-hyperloom-multibranch-and---judge-interval-sec-are-removed-one-branch-by-default).

- **`--workload` alone chooses the workload kind.** **Breaking** for a launcher that relied on `HYPERLOOM_AGENTX=1`
  to make `agentx` the default: the default is the kind of a base launch record given as `--reference-script`, else
  `inferencex`, and a shell whose `HYPERLOOM_AGENTX` contradicts the workload is refused (exit 2) as before. Give
  `--workload agentx`. See
  [Upgrade](reference/upgrade.md#required-hyperloom-multibranch-and---judge-interval-sec-are-removed-one-branch-by-default).

- **Every session plays the fixed scheduling rules.** The rules the H0 playbook held are constants, and the judge
  reads them in its system prompt. A session that would have drawn a challenger playbook, or whose RSI archive had
  crowned a champion other than H0, now plays H0, and so does a session without an archive. The `judge_prompt` and
  `scheduling` versions in `policy_versions` change. See
  [Upgrade](reference/upgrade.md#required-every-session-plays-the-fixed-scheduling-rules-run---playbook-is-removed).

- **The session's MCP service logs as `hyperloom.mcp.server`.** It logged as `hyperloom.hosted.mcp_server`; the
  service moved out of `hyperloom.hosted` unchanged. A log filter keyed on the old name needs the new one. See
  [Upgrade](reference/upgrade.md#recommended-session-report-fields-and-files-that-changed).

- **The judge reads each branch's own change.** Each branch row the judge reads carries `own_change`, what the branch
  changed since the commit it last followed, filled for running specialist branches only (empty for a stopped branch,
  the integration branch and a branch with no commit of its own since then), and, for a running specialist branch
  with such a commit, `own_change_from`, the commit that change is taken from, in place of a
  precomputed similarity score and `identical` flag (`similar_to`); the judge compares the branches itself, and two
  branches repeat each other only when both fields are the same, so branches re-rooted onto different commits do not.
  `MB-judge.jsonl` shows the new fields. See
  [Upgrade](reference/upgrade.md#recommended-session-report-fields-and-files-that-changed).

- **The specialist role prompt is about a third of its former length.** It keeps the session's protocol and rules
  and drops the hand-written ROCm, SGLang and aiter tuning experience and the xDiT method section; tool mechanics are
  left to the tool descriptions. To give the specialists such notes, pass them with `--reference NAME=DIR`.
  `hyperloom.specialist.prompt_rules` is removed. See
  [Upgrade](reference/upgrade.md#optional-give-the-specialists-domain-notes-with---reference).

- **Specialists read a test with `wait_test` alone.** **Breaking** for an agent prompt or adapter that calls
  `test_result` or `poll_inbox`, which are removed: `wait_test` returns the same document at once for a test that is
  over, and for one that is not as soon as its result lands, or its progress after `wait_seconds` (1 to 45 s); in an
  AgentX session the first wait on a test returns at once while a test of the branch would start now. The inbox
  reaches a branch only in the block each tool reply carries. The `upstream_pr_search` analysis tool is removed,
  and the session no longer reads `GITHUB_TOKEN` or `GH_TOKEN`; a workspace `.env` that still sets them loads as before,
  without a warning. See [Upgrade](reference/upgrade.md#required-specialists-read-a-test-with-wait_test-alone).

- **A declared correctness fix counts on its repro cases alone.** A fix declared with `fix_case` counts when its repro
  case fails on the parent and passes on the candidate; the LLM review of whether its trigger is reachable under the
  workload is removed, and with it that call's cost (`scheduler_llm_usd` holds the judge's and the patch resolver's
  calls only). `hyperloom.rulegate.critic` is removed. See
  [Upgrade](reference/upgrade.md#recommended-a-declared-correctness-fix-counts-on-its-repro-cases-alone).

- **An autonomous branch's retraction no longer needs the long-context check.** It lands when it carries the
  retraction attachment and its accuracy passes with the rule's speed gates as its only refusals. See
  [Upgrade](reference/upgrade.md#required-the-long-context-check-is-removed).

- **The lesson pool is kept by the specialists and the standings.** CLOSE no longer asks an LLM to merge, rewrite or
  retire pooled lessons and records no curator spend; a lesson sessions keep contradicting is weighed down in retrieval,
  and is no longer proposed for retirement. In a session that reads an RSI archive, every branch is shown the direction
  menu: its control group is gone. See
  [Upgrade](reference/upgrade.md#required-the-offline-rsi-studies-and-the-lessons-command-are-removed).

- **A failed test is classified once, in the runner.** Its class, its reason and its retry policy are unchanged; a
  reason found in the logs still quotes the log line that states the cause, since a specialist in a sandbox cannot
  open the test's logs. A server boot is reported as one `server_boot` phase. See
  [Upgrade](reference/upgrade.md#recommended-session-report-fields-and-files-that-changed).

- **The measure runner reads GPU ECC counts only through `amd-smi`.** On an image whose `amd-smi` cannot report them,
  a test gets no ECC verdict, where the runner read them from `rocm-smi` before. See
  [Upgrade](reference/upgrade.md#recommended-check-that-amd-smi-reports-ecc-counts).

- **`hyperloom quantize` judges each attempt on the files it left.** **Breaking** for a reader of `assessment`: an
  agent's stop is reported as `blocked`, fourteen outcome ids only the agent named are gone, and the notes change. The
  command's options, JSON keys, statuses and exit codes are unchanged. See
  [Upgrade](reference/upgrade.md#required-hyperloom-quantize-reports-an-agents-stop-as-blocked).

- **The `hyperloom enablement` repair task is shorter.** Its methodology ships as a resource file, and the
  hand-written failure-kind to repair-rung table and the guessed offending file and symbol are no longer part of it.
  Classification, the bring-up ladder and the handover are unchanged. `FailureSignature` keeps `kind` and
  `raw_excerpt` only. See [Upgrade](reference/upgrade.md#required-python-names-removed-or-moved).

- **The eval generation bounds are fixed.** The eval always runs with a 4096-token generation ceiling and the
  truncation probe on; `HYPERLOOM_EVAL_MAX_TOKENS`, `HYPERLOOM_EVAL_PROBE`, `HYPERLOOM_EVAL_PROBE_MIN_SAMPLES` and
  `HYPERLOOM_EVAL_PROBE_LENGTH_RATIO`, which no point carried, are no longer read. See
  [Upgrade](reference/upgrade.md#recommended-drop-the-variables-this-release-no-longer-reads).

- **A component agent's branch opens only with the time one iteration needs.** When EXPLORE starts and a component
  agent would have less than `--agent-share-minutes` (63 by default) before its cutoff, with three minutes counted
  for its start, no component agent's branch opens in that run of EXPLORE; nor does a mapping branch whose shares
  would have less than the option asks. One SHARE
  decision, `too little time left for a component agent's branch`, and a WARNING give the minutes, the floor and
  the option, the slots go to the session's other branches, and the next run that takes the session up asks again.
  Before, such a branch opened, held its cards, and its agent ended at once with nothing run. With the option at 0
  nothing is held.

- **A leg does not wait at a review.** A session that reaches the review of a map given with `--agent-directions` in a
  leg that is told its time asks for the review and hands itself over at once (`stop_reason` `review_awaited`, exit 75,
  `outcome.status` `handed_over`); the next leg takes the decision up, and a leg that finds none hands over again.

- **A review's decision on a map stands.** **Breaking** for a launcher that decides the review at every
  resume: over a review that is already decided, `hyperloom review` exits 2.
  For every `run --resume`, a session given `--agent-directions` no
  longer asks again for a review that was decided, while the map and the dossier are what they were when a run of it
  first read the decision, or, for a decision no run has read, when the person decided: before, every resume of
  such a session paused for a person again. A rejection stands too, and the resume ends with `review_rejected`
  again. The same holds for a map the session made and has not handed out: the resume opens its shares on an approved
  one and none on a rejected one.

- **A session taken up again lets each component agent go on from what its last branch left.** Each agent's new
  branch opens from the integration head on the directions its last branch had not closed, with that branch's
  dossier; an agent that closed all it was given gets no branch; an agent whose run was given its directions and
  was cut is given them again; and one that mapped for itself and left none open maps again, from the dossier it
  wrote. When a branch of theirs left a map or a plan to go on from, or a mapping branch had handed the map out, no
  mapping branch and no dossier pass run, and nobody reviews again. Editing the given map or its dossier starts a
  fresh split for all agents, after review when enabled. Each new round also starts fresh and keeps its own branch history.
  Before, a resume opened the agents
  from the settings: a mapping branch and a dossier pass again, or the given map split again whole, closed
  directions included. One PRELUDE decision, `the agents go on from what their last branches left`, names the
  branches and the plans, and `warm/openings.jsonl` under the session's agent plans records which agent each
  branch is for.

- **A session that was killed is given back the time it was down, and at most a minute more.** A resume moves the deadline by
  the time the session was down. While a session runs, its driver now writes its clock each minute to
  `MB-scheduling/MB-alive`, and the time down is reckoned from the later of that and the last decision. Before, a
  killed session was also given back the time between its last decision and the kill, in which it ran. The clock is
  not written while the session pauses for a review before EXPLORE, and that pause is still given back.

- **A merge test an earlier run left with no answer is offered once more on its head.** A run that ends takes its
  merge tests back. Before, each commit whose merge test was running then was not offered again on that
  integration head, and waited for another merge to move the head with its gain never measured, or measured once
  and never landed. A merge test the node failed, or whose regression set did not come back clean, has no answer
  either; for a failure of the node a commit gets two more tests on one head, however often the session is resumed.
  An AgentX session first tests the commits it has ready in one merge, and each of them alone when that merge is not
  kept. The next run now makes those single tests too, where the run ended before they started.

- **An error in one test of the concurrency sweep no longer ends the sweep.** Before, the first test that raised an
  error in the sweep itself, as when the report could not be written, ended the sweep: the tests that had not ended
  were lost, and `MB-reports/conc_sweep_summary.json` named neither them nor the error. Now the other tests run, and
  each point the failed test did not measure reads `failed` with the error. A later `hyperloom conc-sweep` measures
  those points again. Such a sweep ends by what its other tests measured, as a rule `partial`, and
  `hyperloom conc-sweep` exits 0. Before, an error that came ahead of the first pair measured ended it `failed`,
  exit 1; a sweep in which every test fails still ends so.

- **In a source checkout the `hyperloom` package is in `hyperloom/program/`.**
  **Breaking** for a script, image, prompt or document that names a file of the
  package by its path in a checkout: `src/hyperloom/...` is now
  `hyperloom/program/hyperloom/...`, the install scripts
  (`host_setup/assets/install.sh`) among them; the pages of the `hyperloom-setup`
  and `hyperloom-run` skills are in `hyperloom/skills/`; and a checkout is
  installed again after it is updated. The inference suite's package is in
  `hyperloom/tools/bench-config-mgr/`. KernelForge's package is in
  `hyperloom/libs/kernelforge/`, its packaged examples with it (`hyperloom/libs/kernelforge/examples/`), and
  `hyperloom_common` is beside it in `hyperloom/libs/`. The folders that were at the top of `examples/` for a
  session of the program (`custom-workload`, `multibranch-agent-launch` and the three demo skills) are in
  `examples/program/`, and the help that named one of them names its new place. The import names and the commands
  are unchanged, and so is a wheel install, but for a workspace that has a `pyproject.toml` or is directly inside a
  folder that has one. See [Upgrade](reference/upgrade.md).

- **A dossier pass that set its map and then ended, or was stopped at its deadline, gives its map.** Before, a
  pass that ended between setting its map and its agent's next step was read as having made no map, and the map
  it had written was not used. The session's record says which it was. The
  dossier the session carries into a share's checkout now has the name the engine looks its dossier up by, and the
  engine's agent is told where it is and to read it before its first change: before, a share's agent could miss
  the copy it was given.

- **No third-party agent's keep carries `HF_TOKEN` or an evaluation setting of the engine's into a recipe.** A keep of
  an agent given with `--autonomous-agent`, GEAK's among them, is imported without `HF_TOKEN`, whose value is written
  down nowhere, and without `GSM8K_MIN` and `GSM8K_LIMIT`, which the branch log names as left out. Before, an agent
  that reported one of them in its accepted environment had it imported as part of its change.

- **A profile test runs alone.** The toolbox's queue starts a `profile` test only when no test runs and starts nothing
  beside it: from when its turn comes the tests of its priority or a lower one wait for it, and a test of a higher
  priority still goes first. A profiled server keeps what it records in the host's memory until it has written its
  trace, and beside another test's server it took the host to its memory limit. PRELUDE lasts longer by the root
  profile, which runs before or after the baseline tests and not beside them. In EXPLORE every profile a branch asks for
  keeps the other test slots empty for its length, and for as long as the tests running at its turn take to end, so a
  session runs fewer tests the more profiles its branches ask for. The queue is held for a profile only while it is
  expected to end by its branch's deadline when started as those tests end; one that is not is withdrawn at its turn
  as `test_after_deadline`, and the tests behind it start. A profile of a branch with no deadline, the integration
  head's, is held to the latest deadline any branch has, when exploration ends; the head it was withdrawn from stays
  unprofiled, which the decision log records as `integration head not profiled: its profile was withdrawn`. A running
  test is expected to take as long as the longest test of its kind that succeeded so far (of any kind, while none of
  its kind has), from when it started, and one that has run longer than that to take as long again.
  The queue looks again with every tick of EXPLORE, so a hold taken behind a test that then runs longer than any
  before it is given up at the next look. It remains an expectation: after such a test, a queued test that takes
  longer than the profile, by more than the time the profile had to spare, is withdrawn too, and a profile of whose
  kind no test has finished is not checked against the deadline. A test that waits out an infrastructure retry still
  counts as running: a profile whose turn has come waits for that test's last attempt, and the queue with it. While a
  profile runs or waits at its turn `idle_test_slots` and `free_test_slots` read 0; the judge's prompt says so, so the
  `judge_prompt` version in `policy_versions` changes. When EXPLORE ends, the integration head's profile is taken back
  before a merge waiting for its confirm gets its time, so the confirm does not wait behind the profile. A profile whose
  replay client failed while its `/stop_profile` went unanswered for the request's ten minutes now ends as the
  infrastructure failure `profiler_stop_timed_out: /stop_profile: timed out`; it is retried once, in a fresh sandbox,
  and one that fails so again ends `measurement_failed`. Before, it read as an unclear `no_known_signature`, and when
  its rerun failed the same way the profiled commit was recorded `candidate_failed`. A client that failed more than a
  minute after that wait is still left to the logs.

### Removed

- **The hosted run and the E2B sandbox backend are removed.** **Breaking** for a hosting platform and for scripts that
  pass `--measurement`: Hyperloom measures on the cards of the machine it runs on. `hyperloom hosted run`, the campaign
  spec, the hosting layer, the E2B backend, `python -m hyperloom.measure.runner.cache_build` and the host input
  variables are gone, and `run --measurement` is a usage error. The `hosted` extra is removed; `cryptography>=42`, which
  a local session needs to verify its tests' signed results, comes with the `llm` extra, which `install.sh`, the
  installer the `hyperloom-run` skill runs before each launch, installs with the interpreter that runs the session, not
  as a base dependency, so a `pip install --target` workspace holds no copy built for another Python. An install that
  does not run `install.sh` must name `[llm]`. `session_breakdown.json` loses `metadata.hosted_measurement` and
  `metadata.measurement_sandboxes`, which only a hosted run wrote, under the same `schema_version`, `multibranch-2`, an
  explicit exception to its stability guarantee. A session an earlier release measured in a hosting platform's sandboxes
  is refused by `run --resume`, as any session another tree wrote is. The `environment_changed` event of lost
  cards, in `MB-decisions.jsonl` and in what the judge reads, has the reason `cards <ids> of node <node> lost`, where
  it said `node <node> quarantined`. Beyond the above, nothing changes for a local `run`,
  `run --resume`, `final-only`, `conc-sweep` or `enablement`. See
  [Upgrade](reference/upgrade.md#required-the-hosted-run-and-the-e2b-sandbox-backend-are-removed).

- **The Experience KB is removed.** **Breaking** for a workspace that had one on, and for a script that calls its
  commands. A session reads and writes no Experience KB: a specialist's brief no longer lists other sessions' tests (the
  `prior` leads, and the lessons marked `prior` and `to re-verify`) or past sessions' learnings read from it, the
  learnings tool lists none of those, and CLOSE publishes no tests or learnings. The workspace's service, the commands
  `hyperloom-kb`, `hyperloom-kb-serve` and `hyperloom-kb-collect`, `python -m hyperloom.experience_kb_service`, the
  `hyperloom-kb` skill and the Python package `hyperloom_kb` are gone, and `hyperloom-setup` deploys no service. With
  `hyperloom-kb-collect` goes the collection of `kernelforge export-runs` documents into the Experience KB; `kernelforge
  export-runs` itself and Forge's own `--experience-kb` are unaffected. A session keeps the RSI archive, the lesson pool
  with its own learnings, and the Recipe KB (PRELUDE's warm start and CLOSE's write-back). CLOSE's report still names
  the steps `experiences`, `learnings` and `multibranch_experiences`: each says `disabled` with the reason
  `no_experience_kb_configured`, as it did in a session with no Experience KB, and `skipped` where it did before, so a
  reader of the report meets no new name or value; CLOSE no longer writes the receipts
  `MB-reports/experience_kb_experiences.json`, `experience_kb_learnings.json` and
  `experience_kb_multibranch_experiences.json`, which 1.3.0 wrote for a session with no Experience KB configured too.
  Nothing stops the service a 1.3.0 setup or session launch left running detached: stop it by hand (`pgrep -af
  '[h]yperloom_kb --home'`, then `kill <pid>`). `HYPERLOOM_KB_URL`, `HYPERLOOM_KB_TOKEN` and `HYPERLOOM_KB_HOME` are no
  longer read; a session that finds `HYPERLOOM_KB_URL` set logs one WARNING and runs, and the lines can be removed from
  `.env`, with the three `LOCAL_KB_PLANNER_*`, which nothing reads either. A workspace's stored data home is not read
  again. See [Upgrade](reference/upgrade.md#required-the-experience-kb-is-removed).

- **`hyperloom-multibranch` and `--judge-interval-sec` are removed.** **Breaking:** the console script is no longer
  installed (use `hyperloom <command>`, with `--max-branches 4` where `hyperloom-multibranch run` relied on its
  default), and `--judge-interval-sec` is a usage error; the judge is asked every 600 s, the former default. `hyperloom
  check` and the `hyperloom-run` skill's process scan no longer match the session process of a 1.3.0 session started as
  `hyperloom-multibranch`, only its specialists and servers: finish such sessions first. See
  [Upgrade](reference/upgrade.md#required-hyperloom-multibranch-and---judge-interval-sec-are-removed-one-branch-by-default).

- **The scheduling playbook loop is removed.** **Breaking** for scripts that pass `run --playbook`, now a usage error.
  Challenger playbooks, the LLM's playbook authoring at CLOSE, the trials, their replay scoring and
  `MB-reports/scheduling-replay.md` are gone; the `playbooks/` folder beside an RSI archive is no longer read or
  written. See
  [Upgrade](reference/upgrade.md#required-every-session-plays-the-fixed-scheduling-rules-run---playbook-is-removed).

- **The long-context check is removed.** Tests no longer ask a candidate's own server the long synthetic prompts after
  its rounds, and no candidate is refused for a long-context drop (`long_context_dropped`). `HYPERLOOM_LONG_CONTEXT` and
  `python -m hyperloom.measure.long_context.build` are gone; a document that holds `long_context` or
  `long_context_check` still reads. A checked test's output directory no longer holds `long_context/outputs.json`, and
  its phases no longer include `long_context`. See
  [Upgrade](reference/upgrade.md#required-the-long-context-check-is-removed).

- **The offline RSI studies and the lessons command are removed.** **Breaking** for a script that lists, revises,
  retires or purges a pooled lesson. `python -m hyperloom.blackboard.rsi.studies` is gone, with the data collected only
  for the studies (the judge conversation archive, the specialist outcomes, the menu log). `python -m
  hyperloom.blackboard.rsi.lessons` has no command line any more while the module stays, so every command line of it, a
  `purge` included, prints nothing, changes nothing and exits 0. `LessonPool.purge` is gone too: a text that must not
  exist is taken out of the pool by hand, as the upgrade guide describes. `HYPERLOOM_RSI_AS_OF` and
  `HYPERLOOM_RSI_WRITE_ONLY` are no longer read: a session reads the whole archive. See
  [Upgrade](reference/upgrade.md#required-the-offline-rsi-studies-and-the-lessons-command-are-removed).

- **Launch patches keyed on a model name are removed.** **Breaking** for Kimi K2.x, MiMo-V2 and Qwen3.6-35B-A3B
  baselines that relied on them, which now fail at boot on the images that needed them: run `hyperloom enablement`
  for the model first and pass its `base_launch.json` as `--reference-script`, or put the setting in the launch file.
  The rules keyed on the GPU architecture stay. See
  [Upgrade](reference/upgrade.md#required-a-model-that-relied-on-a-launch-patch-keyed-on-its-name-needs-hyperloom-enablement).

- **Setup no longer applies the ROCm 7.2 profiler hotfix.** **Breaking** for a script that passes setup
  `--verify-hotfix`, which is gone. 1.3.0 applied it on bare metal and in a container, there only for an SGLang image;
  setup now applies it in neither. For `torch.profiler` traces on ROCm 7.2, move to a later ROCm release with the
  profiler fix. See
  [Upgrade](reference/upgrade.md#required-setup-no-longer-applies-the-rocm-72-profiler-hotfix).

- **Smaller removals.** `scripts/partition_mode_sweep.py` (compare partition modes with `amd-smi` and a benchmark per
  mode by hand), the `python -m hyperloom.measure.runner.native.prewarm` command line (the module stays, so the command
  now prints nothing, builds nothing and exits 0; before each test the runner still checks aiter's serving modules and
  builds, once per container, what that check moves aside), the four entries of the shipped rule pack no code reads
  (`sglang_cuda_graph_capture_end`, `short_prompt_check`, `short_prompt_touch`, `upstream_pr_repos`; the pack moves from
  version 32 to 33, and a pack of your own that holds them still loads), and the `benchmark.speculative_draft_limits`
  point key, which no shipped recipe declared and is no longer read. See
  [Upgrade](reference/upgrade.md#optional-compare-compute-partition-modes-by-hand),
  [Upgrade](reference/upgrade.md#recommended-the-shipped-rule-pack-is-version-33) and
  [Upgrade](reference/upgrade.md#recommended-remove-benchmarkspeculative_draft_limits-from-point-yamls).

### Resolved Issues

- **`hyperloom run` starts on the vLLM that bare-metal setup installed.** `hyperloom setup -- --install-framework vllm`
  put vLLM and AITER into a virtual environment no session ran on, so setup succeeded and `hyperloom run` was refused at
  its start with `no installed distribution provides aiter (aiter)`. **Breaking:** the flags `--framework-env` and
  `--vllm-venv-root` are unknown options, and `FRAMEWORK_ENV` and `VLLM_INSTALL_METHOD` are not read: the route follows
  from the ROCm stack.
  - On ROCm 10.0, vLLM and AITER are built into the base Python, against the host's ROCm torch and Triton, as SGLang and
    ATOM are: vLLM 0.36.0, or 0.34.0 with torch 2.11, on which no server of 0.35.0 or later starts. ROCm 10.1 takes the
    same route; it was refused. The build now includes the Rust frontend that a launch with
    `VLLM_USE_RUST_FRONTEND=1` needs and that was left out silently. Run as root on Ubuntu 24.04, setup installs the
    build tools that are missing, `rustup` included; otherwise it stops with the command that does.
  - On ROCm 7.2.x, setup installs vLLM 0.33.0, the last release with a ROCm 7.2 wheel, where the default stopped for
    want of a wheel. It keeps a virtual environment of its own, since the wheel pins its own torch, and Hyperloom runs on
    that environment's Python: setup records it in `.env` for `install.sh` and the `hyperloom-run` skill, and names it at
    its end for commands typed by hand, which come after `install.sh`. A newer vLLM needs ROCm 10. On every route `.env`
    also names the Python setup used where `python3` on `PATH` is another one, such as beside an `/opt/venv`.
  - A round's server runs on the Python Hyperloom runs on, never on another that a `vllm` on `PATH` or `/opt/venv` names,
    and the checks of a source change, the modules built for a test and its profiler use that Python too, not the
    `python3` on `PATH`.
  - Setup of SGLang, ATOM and vLLM also installs AITER where the one it finds imports but has no installed distribution,
    which a session refuses.
  - Setup of vLLM ends with the checks a session makes of its Python as it starts, and fails, saying why, where one does
    not hold. `HYPERLOOM_SETUP_COMPLETE=1` in `.env` says it got to its end; `HYPERLOOM_FRAMEWORK_ENV` is gone.
  - What setup refuses, it refuses before it changes anything, a build tool it cannot install and a GPU this account cannot
    open included; without a GPU, `--dry-run` and `--check-only` of a framework install are refused too. An installed
    AITER that does not import is reported and left as it is, unless `AITER_REF` names one. It no longer adds SGLang
    to a Python that serves vLLM, nor vLLM to one that serves SGLang: the two pin different releases of the same
    packages. `VLLM_VERSION` names a wheel only and is refused on ROCm 10, where the version is that of the commit built.
  - Setup installs into the distribution's own Python too, also where it is marked externally managed (PEP 668): give
    `PYTHON` a virtual environment's to keep it as it is.

  See [Upgrade](reference/upgrade.md#required-bare-metal-vllm-is-installed-where-a-session-runs).

- **A test's own server is no longer refused as `foreign_process_on_card` for the memory its queues need.** In a
  container, the kernel lists about 177 MiB more per GPU queue on an MI300X than a server's own files say, the area the
  driver saves the queue's state in. The card guard allowed 512 MiB in all, so a server first seen with three or more
  queues was taken for another process, and the test was ended and retried after 60 s or more. vLLM 0.36.0 opens three
  queues within a second of its start and hit this often. The guard now allows 192 MiB more for each queue.

- **Staging the load tools no longer changes the Python that serves.** `install.sh` and
  `python -m inference_suite.staging stage` installed lm-eval and its whole dependency tree into the interpreter they
  ran under, which moved packages the framework needs: with the vLLM 0.35.0 image, `vllm serve` then exited because
  `transformers` refused the `huggingface-hub` it found. lm-eval is now staged into an environment of its own in the
  tool cache, as the AgentX harness is, and rounds and the engine's GSM8K check run it from there. A tool cache staged
  before is staged again once. See
  [Upgrade](reference/upgrade.md#required-lm-eval-is-staged-into-an-environment-of-its-own).

- **`hyperloom setup`, `check` and the session commands start in a clean Python.** In a workspace where the wheel was
  installed with `pip install ... --target .` into a Python without PyYAML or packaging, `hyperloom setup` and
  `hyperloom check` exited with `ModuleNotFoundError: No module named 'yaml'` before doing anything: setup imports
  `preflight_env` and check imports the KFD topology reader, and both reach the rule pack, which imports `yaml`.
  `hyperloom run`, `final-only`, `review`, `inspect`, `enablement` and `conc-sweep` exited the same way even for
  `--help`, and with PyYAML present on `No module named 'packaging'`, which they import on load to parse versions and
  specifiers. 1.3.0 failed the same way; in 1.2.1, setup and check started, but the session commands failed the same
  way. `PyYAML>=6.0` and `packaging>=23.0` are now base dependencies, so `pip install` brings them along with the wheel.
  `cryptography` is not one: it comes with the `llm` extra, which `install.sh`, the installer the `hyperloom-run` skill
  runs before each launch, installs with the interpreter that runs the session. See
  [Upgrade](reference/upgrade.md#recommended-pyyaml-and-packaging-are-base-dependencies).
- **FINAL breaks ties between AgentX cold starts that disagree on speed guards.** The first test's refusal, such as
  `p90_regressed`, stood after a retest that kept every guard, so a session could end with nothing chosen. FINAL now
  runs a third test and clears the speed refusals if two of the three runs keep every applicable guard. A request
  completion, power or accuracy failure still prevents acceptance. A FINAL cut before the third test ended, or in a
  leg too short for it, runs that test alone when it goes on, on the same node and against the same record.
- **A source change is kept on an image that installs a release.** A release's version names no commit
  (`0.35.0+rocm101`, `0.1.30.post2`), so a session could not label a change to a framework's or aiter's source and
  left aiter out of the specialists' source base. It now takes the `HEAD` of the checkout the package is installed in
  place from, else the commit of the tag `v<version>` in its upstream repository, each only when the source files
  that commit holds of the package, and of aiter's `csrc` and `hsa`, are installed unchanged (aiter's tuned tables,
  the `.csv` files below `aiter/configs`, aside). The tag is read once per component by `git ls-remote` and
  `git fetch` over https, with 30 s allowed for each command. A read that fails at once (a name that does not
  resolve, a refused connection) is made again, up to three reads 2 s apart; one whose command runs into the 30 s is
  not, so a host that does not answer delays the session's start by 30 s, or by up to a minute when only the fetch
  hangs. The read takes a proxy from the environment (`https_proxy` and the like) and checks the server against the
  system's certificate store; git's own configuration (`http.proxy`, `http.sslCAInfo`) and the `GIT_*` variables
  (`GIT_SSL_CAINFO`) are not read. On a host that cannot reach the repository the session goes on as before, and a
  `WARNING`, `<package path> names no upstream commit: ...`, says why. A
  `component_layout` entry of the rule pack may add `repository` and `tuned`, both optional; see
  [Upgrade](reference/upgrade.md#recommended-the-shipped-rule-pack-is-version-33).
- **A server that hits a GPU fault while it boots no longer holds its cards until the boot timeout.** The rank that
  faulted (`HSA_STATUS_ERROR_MEMORY_FAULT`, for example) never answered, the others waited for it with a busy CPU, and
  the round ended about an hour later as `server_boot_timeout`. The server, and every client and eval of a round, now
  runs with `HIP_SKIP_ABORT_ON_GPU_ERROR=0`, whatever the launch sets, so the runtime aborts the rank and the server
  exits; one that is neither ready nor gone 300 s after its log reports a fault is stopped. The round ends as
  `server_gpu_fault`, which quotes the line that reports the fault, and its test is run once more, on another node
  where there is one: a second failure is the candidate's. A rank that faults no longer leaves a Python traceback, and
  a server that logs only `Memory access fault by GPU node` as it dies while serving fails as `hip_runtime_error`.

## Hyperloom 1.3.0 release

### Release notes

The [1.3.0 release](https://github.com/AMD-AGI/Hyperloom/releases/tag/v1.3.0) follows 1.2.1. `hyperloom optimize` and
its single-lineage Coordinator are removed: every session is a multi-branch session, started with `hyperloom run` (one
branch by default) or `hyperloom-multibranch run` (four), continued with `hyperloom run --resume` and finished with
`hyperloom final-only`, while `hyperloom recover` and `hyperloom session` are gone and the `hyperloom_multibranch`
package becomes part of `hyperloom`. A combo whose baseline does not serve is repaired before the session with the new
`hyperloom enablement`, which can install another framework version or a compiled build and hands over a base launch
record for `--reference-script`. Multi-branch sessions gain a GPU power budget, declared GPU settings every test is
held to (with `--apply-gpu-power-settings` to set the power cap and performance level), `--extend-hours` on resume, a
local start without a named image, specialists on the DeepSeek Harness or on Codex with a kept conversation, and the
compiled-code cache on hosted runners. New session targets are xDiT and an operator's own checkout and script
(`--framework custom`), a round can serve an AMD Loom model package (`--framework loom`), and `hyperloom inspect`
serves a read-only view of a session; GEAK runs only on an autonomous branch, and bare-metal source builds go under
`/opt/hyperloom`. TraceLens, the global Experience KB, the short-prompt consistency check and the session dashboard
are removed, as are multi-node optimization and Slurm support; the `INFERENCE_OPTIMIZER_*` variables are renamed
`HYPERLOOM_*`, about 125 unread variables are dropped, and boolean switches, credentials and GPU masks each follow one
rule everywhere. The validated stacks move to SGLang 1.0.0 and vLLM 0.35.0 (ROCm 10.1). A session is resumed only by
the release that wrote it, a session directory `hyperloom optimize` wrote is read by nothing, and many options,
environment variables, module paths and report fields move; see the [upgrade
guide](reference/upgrade.md#upgrading-from-121) for migration steps.

### Added

- **`hyperloom run` starts a multi-branch session, one branch by default.** `hyperloom run` takes the options of
  `hyperloom-multibranch run`, `--resume SESSION_DIR` included, `hyperloom final-only SESSION_DIR` is
  `hyperloom-multibranch final-only`, and `hyperloom review` is `hyperloom-multibranch review`, the command a session
  waiting for a review of its agent map now prints in `REVIEW.md`. Until now no `hyperloom` command started such a
  session on this machine. The one difference is the default of `--max-branches`: 1 under `hyperloom run`, still 4
  under `hyperloom-multibranch run` and for a hosted spec that names none, so the same command line gives a different
  session under each name. With one branch a new branch opens only after the only one is stopped, and
  `--specialist-prompt` and `--autonomous-agent` together may be given once unless `--max-branches` makes room. These
  commands run the session in their own process, so they work in a `pip install --target` workspace, whose console
  scripts are on no `PATH`; `hyperloom run` adds `--max-branches 1` to the command line unless it gives
  `--max-branches` or `--resume`, in any spelling the session command reads as one of them (`--max-b 2`, `--res=DIR`).
  See [Starting a session with `hyperloom run`](how-to/run-multibranch.md#starting-a-session-with-hyperloom-run).

- **`hyperloom run --framework custom` runs a multi-branch session on the operator's own checkout and script.** With
  `--workload scriptable`, `--framework-path DIR` (the top of a clean git checkout with a remote),
  `--benchmark-scripts-dir DIR` (`custom_<gpu-type>.sh`, else its only `.sh`) and optional `--extra-env NAME=VALUE`
  pins, kept as given, a session on this machine's cards snapshots the checkout's tracked files and untracked build
  artifacts once, under the session directory, and runs every test, the baseline included, on its own copy with the
  candidate's change on top. Only Python changes apply; a change to native sources or build files is refused. A test
  is scored only when a Python process of the run opened a file its change writes (any file of the copy, for the
  baseline), else it is refused as `inert_patch`, naming the cause, and a baseline that fails this ends the session in
  PRELUDE. `--max-latency-ms` holds such a session as it does an xDiT one. Refused at start: a scripts or session
  directory or a Python environment inside the checkout, untracked build artifacts over 8 GiB, `--xdit-model-name`,
  and an `--extra-env` that is a credential or an acceptance threshold. `run --resume`, `final-only` and `conc-sweep`
  refuse a session whose snapshot is gone, and `--measurement hosted` refuses `custom`. See [Options of
  `run`](how-to/run-multibranch.md#options-of-run).

- **A multi-branch session optimizes xDiT.** `hyperloom run --framework xdit --workload scriptable --xdit-model-name
  <HF id>` runs a session on the shipped `xdit.sh`: its image-quality gate is the accuracy gate, the baseline makes
  the BF16 reference image every later test is graded against, and the specialists get xDiT guidance.
  `--xdit-model-name` (a hosted spec's `multibranch.xdit_model_name`) is required for `--framework xdit`; the workload
  runs at `--conc 1` and takes no `--reference-script`, and a candidate whose parallel degrees need other than its
  cards is refused as `ranks_not_cards`. `xdit.sh` now reads latency from xDiT's `timings.json` (it took the log's
  average, rounded to 10 ms), rendezvouses on the round's `PORT` (two runs on one host collided on 29500), and
  profiles with `--profile` when a round sets `PROFILE=1` (it ignored it and left no traces). A merge smoke's import
  children get `GPU_ARCHS` set to the session card's arch unless the point sets it, so an xDiT merge smoke is judged
  where it was skipped. See [Run a multi-branch session](how-to/run-multibranch.md).

- **AMD Loom is a serving framework (`--framework loom`).** A round serves a Loom model package (`model.json`, its
  `.loom` programs and GGUF weights) with `loom-serve` from the installed `hrx-loom` SDK, holds its flags to the ones
  `--help=all` lists, passes the package (or its `deployment.json`) as `--model`, and gives the server its cards
  through `HAL_AMD_GPU_ASSIGNMENT`, since HRX does not read `ROCR_VISIBLE_DEVICES`. A fixed round loads it through the
  dataset client on `/v1/chat/completions` with random prompts built as InferenceX builds them, its time to first
  token ending at the first chunk that carries text. A package that fails to prepare stops the round as
  `server_model_failed` instead of waiting out the boot limit, and the model rules that add HF-loader flags
  (`--trust-remote-code`, `--attention-backend`) leave a Loom launch alone. No Loom combination is validated yet. See
  [InferenceSuite reference](reference/inference-suite.md#framework-checks).

- **`hyperloom inspect` serves a read-only view of a `hyperloom run` session, live or finished.** `hyperloom inspect
  --session-dir DIR` reads a session directory (or, below `DIR`, the session whose manifest was written last, up to
  three levels down) through the readers of the modules that write it, and serves it as a JSON API and an event stream
  on `127.0.0.1:8765` (`GET /api/snapshot`, `GET /api/stream`): the manifest and the report, every test with its
  state, the phase, the baseline, the commits and the spend, the decision log, the judge's calls, and every file of
  the session with a viewer and a side-by-side diff. `--replay [--speed N]` replays the session on a virtual clock. It
  needs no LLM credential, no GPU and none of the environment `hyperloom run` checks, and writes nothing to the
  session. Everything it serves is masked, secrets under camel-case keys (`accessToken`, `clientSecret`) included, and
  `.env*` files are never served; it has no authentication, so keep the default bind and reach it with `kubectl
  port-forward`. See [Hyperloom Inspector](inspector/README.md).

- **`hyperloom enablement` repairs a combo whose baseline does not serve, without an optimize session.** The new
  command (`hyperloom-multibranch enablement`) measures the baseline once on this machine's cards and, when the server
  does not serve or its answers fail the accuracy floor, repairs it one round at a time: one specialist session per
  round, whose flags, environment variables, source patches, installs and whole files are tested and kept when the
  combo serves or stops at a deeper failure. It leaves `<out>/handover/verdict.json` on every run and, for an enabled
  combo, `base_launch.json` for `hyperloom run --reference-script` and the accepted patches by component, each
  relative to its component's upstream repository and numbered in the order they apply; it exits 0 only when the combo
  is enabled. A record written after patches, installed files or setup commands were left in place lists them under
  `unexpressed`; a multi-branch session that starts from it marks its recipes incomplete and writes none back to the
  Recipe KB (`incomplete_recipe`). `HF_TOKEN` in the launch is written as its sha256 only. Before, a combo could be
  repaired only inside a `hyperloom optimize` session, and a multi-branch session whose baseline failed ended in
  PRELUDE with nothing to repair it. The command opens no session breakdown and resumes nothing. See [Repairing a
  combo first](how-to/run-multibranch.md#repairing-a-combo-first-hyperloom-enablement).

- **`hyperloom enablement` installs another framework or dependency version, or a compiled build, and hands the combo
  over with what rebuilds its environment.** A round may ask for a version (`needs_runtime`) or for a build of aiter,
  sgl-kernel or vLLM (`needs_targeted_build`). The request is tried in a throwaway venv and, when it resolves, builds
  and imports there, installed into the interpreter the server runs: a ref and a build as wheels, a package at the
  version the trial resolved. The install is not undone: a round whose test then moves nothing ends the run
  (`environment_changed`), and the container must be restarted. An enabled combo's handover names the installs as
  `environment_closure` and holds `environment.json` and `rebuild.sh` with the built wheels, the whole files and the
  patched files, so the environment can be made again after a restart; the script ends with a check that exits
  non-zero when the environment is not the recorded one. Before, a combo that only another version or a compiled build
  enables could be repaired only inside a `hyperloom optimize` session, which kept the runtime in a venv no base
  launch record can name, so it could not be handed to a multi-branch session. The command's specialist is told how to
  ask for either, and that an install is made in place and is not undone.

- **A multi-branch session declares the GPU settings its cards run at, and every test is held to them.**
  `hyperloom-multibranch run` takes `--gpu-power-cap-w`, `--gpu-perf-level`, `--gpu-sclk-max-mhz`,
  `--compute-partition-mode`, `--node-power-management`, `--node-power-limit-w` and `--allow-shared-npm-node`, with
  the names and values `hyperloom optimize` took; a hosted run takes them as the `multibranch` fields of those names,
  and `hyperloom enablement` takes the same options for its tests. Each is an assertion: a session sets no card, but
  for the power cap and the performance level under `--apply-gpu-power-settings`. Before a test measures, its runner
  reads the cards the test holds and their node with `amd-smi`, finding the cards of its visible-device mask through
  `amd-smi list`, and a declared value that differs or cannot be read fails the test with `preflight_mismatch`, naming
  each card (`GPU 3 power cap is 1400.0 W, declared 1000 W`). A session measured on this machine checks all of its
  cards the same way when the command starts, on `run`, `run --resume`, `final-only` and `conc-sweep` alike, and exits
  1 where they differ, with no session directory created and an existing one unchanged. With Node Power Management
  enabled, a test that holds only some of the node's cards is refused unless `--allow-shared-npm-node` is given, which
  the session keeps, so a resume needs no option. Declared or not, a result manifest records what its runner read, per
  card and for the node, as `runner.power_settings`, and the test's record carries it as `sandbox.power_settings`, in
  `session_breakdown.json` too; the manifest's `runner.power_cap_w` and `runner.partition_mode` are unchanged. This
  brings back, now that a session writes them, the comparison 1.2.1 removed because nothing wrote the sheet's fields:
  a measurement sheet's `hardware.power_cap_w` and `hardware.partition_mode` take values again, beside the new
  optional `perf_level`, `sclk_max_mhz`, `npm`, `node_power_limit_w` and `allow_shared_npm_node`. A sheet that
  declares nothing is byte for byte what it was, so spec fingerprints and JIT cache keys do not change. Three things
  change for a session that declares nothing. Cards divided into compute partitions (DPX, QPX, CPX) are refused until
  `--compute-partition-mode` declares their mode, where before the session ran and filed its results as a whole
  card's. On a node with Node Power Management enabled, a test that holds only some of the node's cards is refused
  until `--allow-shared-npm-node` is given, where before it ran. And what a session on whole cards recalls from the
  Experience KB that was recorded on partitioned cards is marked `compute_partition_mode differ`, an Experience as a
  lead to re-verify, where before it read as recorded under the session's conditions. Two more apply to any session:
  its command line must spell `--gpu-type` out to `--gpu-t` or longer, since `--gpu`, `--gp` and `--g` now also begin
  the new `--gpu-` options and are refused as ambiguous (exit 2); and where a setting is not declared and cannot be
  read, as on a machine without `amd-smi`, each test's result carries one more warning, `undeclared settings that
  could not be read: ...`. With DPX, QPX or CPX declared, the session reads and writes the Recipe KB under the GPU
  type with the mode (`mi355x_cpx`), its Experiences and learnings carry `compute_partition_mode` and `partitions`,
  and what it recalls from whole cards, or from another mode, is marked the same way; whole cards are one mode whether
  a record names SPX or none. See [Running a multi-branch session](how-to/run-multibranch.md#declared-gpu-settings)
  and [Upgrade](reference/upgrade.md).

- **A multi-branch session can be held to a GPU power budget.** `hyperloom-multibranch run` takes `--max-power-w W`
  and `--max-per-gpu-power-w W`, and a hosted run the `multibranch` fields of those names: ceilings on the mean power
  a test's serving GPUs draw over its measured rounds, summed and for each card. A candidate whose test breaks one is
  never committed, under the names `hyperloom optimize` refused a round by: `gpu_power_budget_exceeded` for a card,
  `power_budget_exceeded` for the sum, and `power_unmeasured` for a test that reports no valid power. A gain that
  breaks the budget is held back for a retest like one a guard holds back; a merge test that breaks it keeps its
  commit off the integration branch, and a FINAL reproduction that breaks it does not count as reproduced. The root's
  baseline tests must keep the budget or the session ends in PRELUDE (`prelude_baseline_failed`), naming the test,
  what it drew and the budget, and a session measured on this machine does not start (exit 1) where GPU power cannot
  be sampled. `--max-per-gpu-power-w` takes one value that holds for every serving card of every test, where
  `hyperloom optimize` took `GPU_ID W` per card, and a `scriptable` workload takes neither option. Nothing sets a
  card. The budget is kept in `MB-manifest.json`, so a resumed session judges by it. With or without a budget, each
  round of a test's record whose power recording is valid gains two metrics, `gpu_power_total_w` and
  `gpu_power_max_w`, the sum of its serving cards' mean power and the highest card's; and `--max-p` no longer
  abbreviates `--max-parallel-tests` (`--max-pa` does). See [Running a multi-branch
  session](how-to/run-multibranch.md#power-budget) and [Upgrade](reference/upgrade.md).

- **`hyperloom run --no-source-changes` holds a session to server arguments and environment variables.** The toolbox's
  acceptance refuses, as `launch_config_only` and before it queues, every test whose recipe holds a patch, a kernel
  artifact (a tuned table included) or a component its parent lacks, or a setting that names a path under the session
  directory. `knob_tune` is not offered, PRELUDE replays a Recipe KB champion's launch configuration alone, and the
  specialists and the judge are told what the session keeps (the judge stops it, `judge_stopped`, once no op or
  direction is left). A base launch that names something `unexpressed` fails PRELUDE (`prelude_baseline_failed`), and
  CLOSE writes nothing of the session to the RSI archive (`started_with_no_source_changes`). The option is a usage
  error with `--autonomous-agent`, `--dev-leases` above 0, a scriptable workload or `--resume`; a resume keeps the
  setting. A hosted campaign spec asks for it with `options.source_changes: false`. Every new session records
  `settings.source_changes` in `MB-manifest.json` and `source_changes` in its session profile. See [Launch
  configuration only](how-to/run-multibranch.md#launch-configuration-only).

- **`hyperloom run --pin-server-args` holds chosen server flags at the base launch's values.** `--pin-server-args
  FLAG[,FLAG...]` (hosted: `multibranch.pin_server_args`, a list) pins each named long flag at the value the base
  launch gives it, or unset when the base does not set it. A test whose launch changes, removes or negates a pinned
  flag in any spelling, or sets one pinned unset, is refused before its server starts (`pinned_arg_changed`), for
  local and hosted measurement alike, and the specialists are told which flags are pinned. The pins are frozen in
  `MB-toolbox/server_pins.json`, and a resumed session keeps them. A start is refused for a flag the session itself
  adds to every test (SGLang's `--context-length` and `--watchdog-timeout`, the engine seed) unless it is pinned at
  the value every test serves; a scriptable workload refuses the option. Before, a specialist could change
  `--max-model-len` or `--enable-prefix-caching` and the session measured and landed it. See [Options of
  `run`](how-to/run-multibranch.md#options-of-run).

- **`hyperloom run --max-latency-ms N` holds a scriptable session to a latency ceiling.** With `--framework xdit` or
  `custom`, a test whose mean end-to-end latency (the `mean_e2el_ms` its script writes) is over N ms, or that reports
  none, is never kept (`latency_budget_exceeded`, `latency_unmeasured`), in explore and its retest, merges and FINAL
  alike, and root tests over it fail PRELUDE with `baseline_over_latency_budget`. Each measurement is held to the cap,
  so set it with headroom above the baseline's run-to-run spread. The specialists are told the cap, a resumed session
  keeps it, and a serving workload refuses the option. See [Options of
  `run`](how-to/run-multibranch.md#options-of-run).

- **A multi-branch command can set the power cap and the performance level its session declares, and puts them back.**
  `hyperloom-multibranch run`, `run --resume`, `final-only` and `conc-sweep` take `--apply-gpu-power-settings`, the
  option `hyperloom optimize` had. On the cards of the command's integer visible-device mask it sets the declared
  `--gpu-power-cap-w` and `--gpu-perf-level` once, before it holds the cards to the declaration, and puts back what
  they were at when it ends, on SIGINT, SIGTERM or SIGHUP too. It needs root and cards it may write: a container that
  is not privileged has them read-only. Nothing is set, and the command exits 1, without such a mask or on a card that
  is partitioned, holds a resident model, cannot be read or is held by another running command, or when it declares
  neither setting or a fractional cap; `run` given the option with `--measurement hosted` is a usage error (exit 2).
  The clock limit, the partition mode and Node Power Management are never set. The option is the command's, not the
  session's: each command over a session takes it again. A command killed outright leaves the cards as it set them,
  with a record under `/var/tmp/hyperloom/gpu_power_settings/` that the next command given the option puts them back
  from, and its log names the `amd-smi set` commands that do so by hand. A command without the option sets nothing, as
  before, and logs a warning naming the cards a killed command left set. `hyperloom enablement` and a hosted run do
  not take the option. See [Running a multi-branch
  session](how-to/run-multibranch.md#letting-the-command-set-the-cards).

- **A resumed multi-branch session can be given more time.** `hyperloom-multibranch run --resume SESSION_DIR
  --extend-hours N` moves the session's deadline N hours later, on top of the time it was down; `resume` phases in
  `MB-decisions.jsonl` carry `extended_seconds`, and the hours of several resumes add up in the manifest's `deadline`.
  Before, a resume had only the time the session had left when it stopped, so a session whose deadline passed before
  FINAL could not explore again without a new session and a new PRELUDE. Every resume now logs the deadline it runs up
  to and the time that leaves, with a WARNING when that leaves EXPLORE no time. See [Resuming a stopped
  session](how-to/run-multibranch.md#resuming-a-stopped-session).

- **A local multi-branch session starts without a named image.** `hyperloom-multibranch run`, `run --resume`,
  `final-only` and `conc-sweep` on this machine's cards no longer need `HYPERLOOM_ACTIVE_IMAGE_REF` and
  `HYPERLOOM_ACTIVE_IMAGE_DIGEST`; with neither set, the session runs on the identity of its software stack: a
  `sha256` over the Python, ROCm and `hipcc` versions (ROCm's read under the root `hipconfig --rocmpath` prints, so
  ROCm installed as Python wheels is identified too) and the version and `RECORD` hash of the installed torch, Triton,
  aiter and framework distributions, with the git `HEAD`, diff and untracked files of an editable install, under the
  reference `hyperloom-stack/<framework>-<version>`. The session logs which image it runs on and sets both variables
  to it as it starts, and a new session records the stack's facts in `MB-toolbox/stack-identity.json`. Its recipes
  carry that digest as their base image, its compiled-code cache, native builds and regression cases are shared with
  sessions on the same stack, the Recipe KB write-back's provenance says `base_image_source: stack` (`declared` for a
  named image), and an AgentX benchmark it writes names no `docker_image`. A stack fact that cannot be probed, such as
  no `hipcc` or `hipconfig` on `PATH`, no `.info/version` under that root, or an aiter installed by a legacy `setup.py
  develop` (no `RECORD`), refuses the session as one variable without the other always did. The same image named by
  its digest and identified by its stack is two images to the caches and the Recipe KB, so a container should keep
  naming its image. `run --resume`, `final-only` and `conc-sweep` now refuse, exit 1, before any test, a session whose
  root was committed on another image than the one pinned now, named image or stack, naming both and the stack facts
  that changed; such a session used to have every test refused as built on another image. `--measurement hosted` and
  `hosted run` still need both variables. A bare-metal host whose framework lives in a separate venv is still refused
  at its start. See [Run a multi-branch session](how-to/run-multibranch.md).

- **A multi-branch session can run on the DeepSeek Harness.** `hyperloom-multibranch` now reads
  `HYPERLOOM_AGENT_BACKEND`, which it ignored: `claude` or `codex` pins the specialists' CLI instead of the
  credential-ranked choice, and `deepseek` runs them, and the onboarding of an autonomous branch's agent, on the
  harness (the `deepseek` extra, the `OPENAI_BASE_URL` / `OPENAI_API_KEY` gateway, the model `DSH_MODEL` names;
  `HYPERLOOM_DSH_MAX_TOKENS` applies). The judge, the patch resolver, the fix critic and the playbook author of a
  harness session ask the same model at the same gateway, so the session needs the harness's configuration alone. The
  extra now requires `deepseek-harness-sdk` 0.2.2rc2 or later. A harness specialist keeps one conversation across
  turns, is woken with what arrives for its branch, and is resumed after a crash or an idle end, as a `claude` one is;
  its session log is in the branch's `session/.dsh`. Its prompt is cached for as long as a `claude` one's
  (`CLAUDE_CODE_PROMPT_CACHE_TTL`): an hour on an InferenceX workload, where a branch waits for its test past the
  5-minute default. A value that names no backend, `deepseek` without the extra, or the harness without its gateway is
  refused before the session is created. Without the variable nothing changes. See [Run a multi-branch
  session](how-to/run-multibranch.md).

- **A local multi-branch session without the KB Store keeps a local Recipe KB.** A session on this machine (`run`,
  `run --resume`, `final-only`) that sets neither `KB_STORE_URL` nor `KB_STORE_TOKEN` had no Recipe KB: every session
  started cold and its final recipe was thrown away. It now reads and writes one in the `multibranch` sub-directory of
  the local knowledge root (`KNOWLEDGE_LOCAL_ROOT`, else `$USER_DATA_PATH/knowledge`), named on stderr as `Recipe KB:
  the local one in <dir>`: PRELUDE replays the best champion an earlier session on the same identity and scope wrote,
  and CLOSE writes the final recipe back when it beats the scope's champion, with the KB Store's statuses. A directory
  that cannot be made or written fails the command (exit 1) before the session directory exists, naming
  `KNOWLEDGE_LOCAL_ROOT`. This moves what a later session measures: give each leg of a comparison that must start cold
  the new `--degraded-kb` (on `run`, `run --resume` and `final-only`), which reads no Recipe KB, or a
  `KNOWLEDGE_LOCAL_ROOT` of its own. `conc-sweep` reads no Recipe KB, so one `KB_STORE_*` variable alone no longer
  refuses a sweep. Hosted sessions are unchanged. See
  [Upgrade](reference/upgrade.md#recommended-a-multi-branch-session-without-the-kb-store-warm-starts-from-a-local-recipe-kb).

- **Hosted runners are served the compiled-code cache, and hosted tests add to it.** A hosted multi-branch session
  with `HYPERLOOM_JIT_STORE` set now offers the cache to every test in the grant's measurement sandboxes: before the
  test's server starts, its runner asks for the keys it needs and the app writes each kind's proved snapshot into the
  sandbox, where the runner checks every file again; no sandbox reads or mounts the store, and a kind that is not
  served builds cold. Two things change for such a session. A candidate that patches aiter's `csrc` or `hsa`, which a
  hosted runner refused as `preflight_mismatch` until now, is measured with a JIT directory of its own when the app
  offered the cache (even when it had nothing to serve), unless the sheet keeps the aiter cache from being used (it
  sets `AITER_JIT_DIR` itself, say), which is still refused. And a hosted test that succeeds stages what it compiled
  for the kinds its patch lets it add to, which the app publishes after the test's signed result verifies, so the
  store now grows from hosted tests. As it starts, a hosted multi-branch session logs `jit cache: serving runners from
  <store>`, or `jit cache: off (HYPERLOOM_JIT_STORE not set)` when no store is named (a refused store keeps its
  warning), and each test's `sent` line in `hosted/measurements.jsonl` records `jit_offered`, whether its runner was
  offered the cache; journals written before keep loading without the field. After upgrading the app (its runners run
  the same commit, from `HYPERLOOM_SOURCE_SHA`), remove `HYPERLOOM_JIT_CACHE`, and any directory of the store, from
  the `measurement` template. See [Upgrade](reference/upgrade.md).

- **A multi-branch breakdown says how the session ended, in the single-lineage shape.**
  `MB-reports/session_breakdown.json` gains `outcome`: `stop_reason`, `status`, `stage_reached` (the furthest of
  `prelude`, `explore` and `final`), the root's baseline, and FINAL's reproduced value of the chosen commit on the
  session's metric with its `gain_pct` and `graded_on`, null when FINAL chose nothing. `status` is `completed` exactly
  when the session exits 0, `aborted` when it stopped for `signal`, `killed` or `no_measurement_cards`, and `failed`
  otherwise: an unhandled error (stop reason `aborted`), a failed PRELUDE baseline, a FINAL that chose nothing, or a
  stop that left a process or a test behind. The baseline and the final value are laid out as single-lineage ones are,
  the output axis under `output_throughput` and the graded axes under `perf`; FINAL's value is on the session's metric
  alone, so an AgentX session's final `output_throughput` is null and its value is under `perf.<axis>`, the axis
  `graded_on` names. `metadata` gains `task_config`, `grading` and `versions`, and `metadata.session` gains
  `created_at_utc` and `ended_at_utc`, with the single-lineage keys and value formats;
  `task_config.workload_signature` is the digest a single-lineage session of the same workload carries. The
  single-lineage sections a tree of branches has nothing for, such as `timeline` and `outcome.validation`, stay
  absent. `exporter_version` moves to `hyperloom-multibranch-breakdown-3`; `schema_version` stays `multibranch-2`.
  Before, a reader had to open `MB-report.json` and redo the exit rule to learn whether a session completed, and found
  no workload or framework block to group sessions by. A second stop signal can still cut CLOSE short after the
  breakdown is written, so `MB-report.json` stays authoritative for how CLOSE ended.

- **On gfx1201 (R9700 and R9600D) and gfx1100 (W7900), SGLang uses a tuned architecture default when no recipe serves
  the workload:** Triton attention, `--mem-fraction-static 0.9` and `SGLANG_USE_AITER=0`, with the radix cache on. For
  Qwen3.5 hybrid checkpoints on that path, Hyperloom adds `--disable-overlap-schedule` to keep radix cache enabled
  without selecting the unsupported Mamba `extra_buffer` strategy on ROCm. Both ran the bare SGLang fallback before;
  an arch without a tuned row still runs it with a warning (`the default table has no sglang launch tuned for <gfx>,
  so its fallback launch runs it`).

- **`HYPERLOOM_SANDBOX_METADATA` adds the host's metadata to every sandbox create.** An optional host input, a JSON
  object of strings, added as it is to the metadata of every create of a hosted run, test and dev sandboxes alike, for
  a sandbox service that routes a create by a metadata pair (for example `{"agent-sandbox.io/workspace":
  "my-gpu-workspace"}` for a session started by hand on an API key that must name its workspace). A key Hyperloom
  writes (`agent-sandbox.io/idempotency-key`, `pending-timeout`, `priority`, `avoid-nodes`, `async`, the
  platform-written keys, any `hyperloom.` key) is refused at start-up, naming the key; a run with the variable unset
  sends what it sent before. A Claw grant's sandbox key names its own workspace and the service ignores the metadata
  for it, so a hosted run on a grant should leave it unset. See [Environment
  variables](reference/environment-variables.md).

- **A llama.cpp fork can be built against an external dependency.** `python -m hyperloom.toolbox.build_setup` takes
  `--cmake-arg=ARG` (repeatable; the `=` is required) and `--dep-prefix=DIR`, and writes them to `build.env` as
  `HYPERLOOM_BUILD_CMAKE_ARGS` and `HYPERLOOM_BUILD_DEP_PREFIX`. A `--framework llamacpp` session's base and candidate
  builds then configure with the arguments after the runner's own (a repeated `-D` overrides it; the arguments are
  part of the build key), and the directory is bound read-only in the compile sandbox and in the test sandboxes of a
  session measured on this machine. Give both on every `build_setup` run, since `build.env` is rewritten from the
  command line; the files under the prefix are not part of the build key, so use a versioned path when the dependency
  is rebuilt. A prefix that is a credential location (the home, `~/.ssh`, `~/.config`) fails the base build under
  bubblewrap, and a session measured through the sandbox service gets no bind. See [Build against an external
  dependency](how-to/framework-from-checkout.md#build-against-an-external-dependency).

- **An inference-suite config can pin server flags.** `server.pinned_args` names flags that must reach the server
  exactly as given, and `server.pinned_unset` long flags no layer may set, so the server keeps choosing them. A round
  whose layers change, remove or negate a pinned flag, or set one pinned unset, under any spelling the framework reads
  as it (its recorded short forms, a `--x.<key>` sub-key, an abbreviation), is refused before the server starts with
  the new failed step `pinned_arg_changed`, naming the flag and the layer (`--max-num-seqs is pinned unset; the user
  layer sets --max-num-seqs 64`). A config without pins writes no key. See [Launch
  layers](reference/inference-suite.md#launch-layers).

- **On RDNA4, a llama.cpp session can tune four kernel knobs.** The shipped rule pack declares `kernel_knob` entries
  for `gfx1200` and `gfx1201` (Radeon AI PRO R9700 and R9600D): `nwarps` and rows per block in `mmvq.cu`, and
  `nthreads` and the launch-bounds occupancy in `mmq-config-rdna4.cuh`. A llama.cpp specialist on such a card is now
  offered `knob_tune`, which it was not; other architectures and frameworks are unchanged.

### Changed

- **A session is resumed by the release that wrote it.** `hyperloom run --resume`, `hyperloom-multibranch run
  --resume`, `final-only`, a restart of a hosted run and `kernelforge forge-loop --resume` are not supported on a
  session an earlier release wrote: finish it under that release or start a new one. `run --resume` and `final-only`
  refuse a multi-branch session whose `MB-manifest.json` records another package version or commit, exit 2, before
  anything is written (`... A session is resumed only by the tree that wrote it: finish it under that tree, or start a
  new session.`), and a restart of a hosted run that takes such a session over ends the run with that reason in its
  final `exit.json`. See [Upgrade](reference/upgrade.md#required-finish-in-flight-sessions-before-upgrading).

- **The multi-branch modules are part of `hyperloom`; module paths changed.** **Breaking:** the
  `hyperloom_multibranch` package is gone and its modules are `hyperloom`'s (`hyperloom_multibranch.scheduling` is
  `hyperloom.scheduling`, but the modules a session is built from are `hyperloom.session`'s,
  `hyperloom_multibranch.cli` is `hyperloom.cli.session`, the former `hyperloom.cli` module is `hyperloom.cli.main`,
  and `hyperloom_multibranch.scheduling.session_base` is `hyperloom.session.base`, with the frozen base launch in
  `hyperloom.launch.frozen_base`); `hyperloom.inference_optimizer`, `hyperloom.orchestrator` and
  `hyperloom.multibranch_entry` are deleted, and the bubblewrap probe is `python -I -m
  hyperloom.common.isolation.bwrap probe`. No old module path is forwarded: `python -m hyperloom_multibranch` prints
  `No module named hyperloom_multibranch`, and a `rebuild.sh` an earlier `hyperloom enablement` wrote fails at its
  last line. The `hyperloom` and `hyperloom-multibranch` commands, their options and output, the files a session
  writes and the `hyperloom_multibranch.component_agents` entry-point group are unchanged, except that three outputs
  say `hyperloom` where they said `hyperloom-multibranch`, under either command: the usage and usage errors (`usage:
  hyperloom run ...`, `hyperloom: error: ...`), the prefix of the session's own messages (`hyperloom: cannot run a
  session, ...`), and the `component` tag of the session's judge and authoring LLM calls under
  `HYPERLOOM_LLM_ATTRIBUTION`. A hosted campaign spec that says `"flow": "single"` is refused as any unknown flow is,
  and one with neither `flow` nor `multibranch` passes the entry's check and is refused after the installer, naming
  `multibranch.workload`. `hyperloom run`, `final-only`, `review`, `enablement` and `conc-sweep` run the session in
  their own process, so its command line stays `hyperloom run …`; a hosted leg runs `python -m hyperloom.cli.session
  hosted run`. Reinstall (`pip install -e .` or the new wheel) to regenerate the `hyperloom` and
  `hyperloom-multibranch` commands: one an earlier editable install generated fails with `TypeError: 'module' object
  is not callable`. See [Upgrade](reference/upgrade.md#required-the-multi-branch-modules-moved-into-hyperloom). The
  round-library code only `hyperloom optimize` reached is deleted with it (`hyperloom.rounds.accuracy_gate`,
  `.task_progress`, `.benchmark_config`, `.aiter_shape_lookups`, `.workload.agentx_preflight`,
  `.workload.agentx_report`, the subprocess watchdog, the GEAK handoff resolvers and the session reap); see
  [Upgrade](reference/upgrade.md#required-the-modules-only-hyperloom-optimize-ran-are-removed). The detached
  targeted-build driver (`python -m hyperloom.build_runtime.targeted_build`) and the single-branch native-build entry
  (`hyperloom.frameworks.native_builds`, `hyperloom.measure.runner.native.session_engine`,
  `hyperloom.rounds.candidate_builds`) are deleted too; `hyperloom enablement` builds and installs as before.

- **The install scripts are under `hyperloom/host_setup/assets/`, and `hyperloom conc-sweep` sweeps a multi-branch
  session.** **Breaking:** `install.sh`, `install_baremetal.sh`, `runtime_env.sh`, `local_setup.sh` and
  `setup_env.sh.example` moved from `hyperloom/inference_optimizer/assets/` to `hyperloom/host_setup/assets/` (`src/`
  in front in a checkout), and `install_kernel_tools.sh` is `install_agent_tools.sh` there; the old paths are gone, so
  a script or image that names one must name the new one. `hyperloom setup` and `hyperloom check` behave as before.
  `hyperloom conc-sweep SESSION_DIR` is `hyperloom-multibranch conc-sweep`: it sweeps the root of a closed
  multi-branch session and the commit FINAL chose, takes `--conc-sweep-parallel`, `--launch-info-file`,
  `--degraded-kb` and `-v` beside `--conc-sweep-concs`, exits 3 when another run holds the session, and refuses an
  optimize session's directory (exit 2). See
  [Upgrade](reference/upgrade.md#required-the-install-scripts-moved-to-hyperloomhost_setupassets) and
  [Upgrade](reference/upgrade.md#required-hyperloom-conc-sweep-sweeps-a-multi-branch-session).

- **Agents launch sessions through the new `hyperloom-run` skill; the optimize skill and the forge demo are removed.**
  **Breaking** for a prompt or launcher outside this repository: the wheel installs `hyperloom-run` (in
  `.agents/skills/`, `.claude/skills/` and `.cursor/skills/`; `@src/hyperloom/skills/hyperloom-run/SKILL.md` in a
  checkout), which launches and watches a `hyperloom run` session and reports what `MB-reports/MB-report.json` and
  `MB-report.md` say, and `hyperloom/inference_optimizer/SKILL.md` no longer ships: load `hyperloom-run` by name
  instead of that path or `@${HYPERLOOM_SKILL_PATH}`. `HYPERLOOM_SKILL_PATH` is neither written by `hyperloom setup`
  nor read; delete it from `.env`. The demos `hyperloom-qwen3-8b-3h`, `hyperloom-qwen3-14b-fp8-12h` and
  `hyperloom-custom-advanced` start a one-branch `hyperloom run` with no target gain or phase budgets,
  `hyperloom-qwen3-14b-fp8-12h-forge` is removed, and `/hyperloom-setup` no longer asks for a kernel backend. See
  [Upgrade](reference/upgrade.md#required-agents-load-the-hyperloom-run-skill-the-optimize-skill-the-forge-demo-and-optimizes-variables-are-removed).

- **The `INFERENCE_OPTIMIZER_*` environment variables are `HYPERLOOM_*`.** **Breaking:** the eleven variables
  Hyperloom still read under the `INFERENCE_OPTIMIZER_` prefix (`AGENT_BACKEND`, `AITER_JIT_DIR`,
  `BENCHMARK_SILENCE_TIMEOUT_SEC`, `BENCHMARK_TIMEOUT_SEC`, `BOOT_BUDGET_SEC`, `CURRENT_SESSION_DIR`, `EXTRA_ENV`,
  `FORCE_PYTHON`, `FRAMEWORK_SOURCE_ROOTS`, `SKIP_APT_BOOTSTRAP`, `SKIP_TORCH_GATE`) are read only as `HYPERLOOM_*`;
  an old name is ignored and a `.env` no longer loads the prefix. See
  [Upgrade](reference/upgrade.md#required-the-inference_optimizer_-environment-variables-are-renamed-hyperloom_).

- **Multi-branch specialists are dealt no session directions.** A branch opened with no task starts from its brief and
  chooses its work from its head's evidence; a `--specialist-prompt` branch still opens on the text you wrote. While
  EXPLORE has time for a new branch, the opening batch now fills every free branch slot, whatever the judge answers;
  before, it opened one branch for each built-in direction not yet held, within the free slots (5 directions for a
  server built from its checkout or a scriptable session, 11 for an installed framework), and never fewer than tests
  run at once. `--max-branches 8` with `--max-parallel-tests 2` on llama.cpp opened 5 branches and now opens 8;
  `--max-branches 4` on one test at a time opened 4 and still does. With less of EXPLORE left than a new branch needs
  the batch is unchanged: the smaller of `--max-parallel-tests` and `--max-branches`, less the user branches already
  open. After the opening batch a free slot is filled only when the judge asks: a judge that answers `open: 0` leaves
  it empty, where before a slot was also refilled without the judge asking while a built-in direction had not been
  held. What the directions of a server built from its checkout (llama.cpp) said is now told where such a server's
  levers are and in the role's sentences on the knob sweep and the upstream search, not in a separate list; what those
  of a scriptable session (xDiT) said is in its role; the directions of an installed framework reach no specialist.
  The judge's state loses `undealt_directions`, a judge row of `MB-decisions.jsonl` loses `detail.unfocused`, and an
  EXHAUSTED record loses its `direction` key (one that carries it still reads). The warning `an exhausted record of
  <branch> names none of the session's directions` is gone, and the manifest's `prompt_versions.specialist_role`,
  `prompt_versions.specialist_launch` and `policy_versions.judge_prompt` change. In three 8-hour sessions on one
  workload (vLLM serving Qwen3-14B-FP8 on 8x MI300X) dealing directions showed no clear difference in the final gain
  once the arms' different acceptance thresholds are taken into account, and branches converged on the same two
  operators either way; no session on a checkout-built server and no scriptable session was compared. See
  [Upgrade](reference/upgrade.md#required-multi-branch-specialists-are-dealt-no-session-directions).

- **A multi-branch session starts from a fresh workspace with only `--model`, reading `.env` and checking its LLM
  credentials first.** `hyperloom run` (and `hyperloom-multibranch run`) required `--framework`, `--gpu-type`,
  `--workload`, `--tp`, `--conc` and `--precision`; only `--model` is required now, and one INFO line lists every
  value and whether it was passed, a default or detected: the framework and workload a `--reference-script` record
  names, else `inferencex` (`agentx` when `HYPERLOOM_AGENTX` is on) on the framework whose package this machine holds;
  the TP and EP the session's base launch resolves to on this machine's cards; ISL/OSL 1024 and CONC 64 (an AgentX
  workload still requires `--conc`); the precision the checkpoint's `config.json` names; the GPU type of this
  machine's cards (for a card its driver names by its family alone, such as `AMD Radeon Graphics`, the label its gfx
  target is filed under, with a warning). A value that cannot be told exits 2 naming the option to give. Every command
  but `hosted run` and `review` now fills what its shell leaves unset from the checkout's `.env` and the kernel-agent
  env file, so `HYPERLOOM_KB_*`, `KB_STORE_*` and `GITHUB_TOKEN` there take effect. **Breaking:** before it creates
  the session directory, a session (but `conc-sweep`) exits 1 when its LLM credentials pair one provider's key with
  the other's endpoint or leave no usable endpoint and key, and, when its roles run on Claude, when the gateway's
  model catalog cannot be read or does not list `CLAUDE_MODEL`. See
  [Upgrade](reference/upgrade.md#required-hyperloom-multibranch-reads-env-and-checks-the-llm-credentials-and-model).

- **One rule decides which variables are credentials, and children inherit none but `HF_TOKEN`.** **Breaking:**
  records (transcripts, launch records, published recipes, KB collection) and sandboxed children agree: token-count
  knobs (`VLLM_MAX_NUM_BATCHED_TOKENS`, `*_PER_TOKEN`) pass and stay readable; `*_PRIVATE_KEY`, `*PASSWD`, `*AUTH*`,
  `*HEADERS`, `*_KEY` and `HYPERLOOM_SANDBOX_KEY_*` are withheld and masked. A round's server and client, hosted local
  runners, multi-branch lease commands, `knob_tune` and prewarm builds get no credential but `HF_TOKEN` (so gated
  models download in all of them; `GITHUB_TOKEN` no longer reaches a round), and the measure runner's `knob_tune` and
  prewarm builds also lose start-up hooks and the `--extra-env` blob. Forge's generated GEMM tuner, drivers and
  sweeps, and an enablement's replayed setup commands, start without Hyperloom's keys or start-up hooks. See
  [Upgrade](reference/upgrade.md#required-one-rule-decides-which-variables-are-credentials-and-what-a-child-inherits).

- **A launch flag the server would take only as an abbreviation is refused.** **Breaking** for a launch that relied on
  one. SGLang, vLLM and ATOM accept an unambiguous prefix of a long option (`--por` for `--port`), which slipped past
  every check that knows an option by its whole name: the runner-owned and golden-owned refusals, the cross-layer
  de-duplication and the context checks of acceptance (`--context-len 2304` passed where `--context-length 2304` is
  refused). The parser check now refuses such a flag before the server starts as `flag_unknown`, naming the option
  (`the user layer: --por abbreviates --port: spell the option in full`); a candidate's flag fails the candidate, the
  base's or the operator's stops the session. SGLang's `--tp` is the one prefix that passes; write `--dp-size`,
  `--moe-dense-tp-size` and `--speculative-algorithm` for SGLang's `--dp`, `--moe-dense-tp` and `--speculative-algo`.
  Rounds against an external server and llama.cpp are unchanged. See [Framework
  checks](reference/inference-suite.md#framework-checks).

- **A launch's declared environment is recorded as written; a credential is a known name or a recognisable value.**
  **Breaking:** a variable a `--reference-script`, a recipe or a bring-up launch sets whose name only looks like a
  credential (`FOO_TOKEN_LAYOUT=1`, `HIPDNN_TOKEN_MAJOR_GQA_WMMA=1`) is recorded in `base_launch.json` and the sheets
  as written and reaches the server; before, it was frozen as a sha256 and every round failed `config_invalid`.
  `HF_TOKEN` is still frozen as its sha256 and filled from the runner host, and a launch script that exports one of
  Hyperloom's own credentials, or a value `redact_secret_values` recognises under any name, is refused at base
  resolution, by a session and by `inference-suite resolve --user-file`, naming the export. `--extra-env` accepts a
  name that only looks like a credential and refuses a token-shaped value. A literal secret under any other name with
  a value no pattern recognises (`MY_DB_PASSWORD=hunter2`) is recorded, sent to hosted runners and shown to
  specialists: keep secrets in the shell or the workspace `.env`. `hf_` tokens of 30 characters or more are masked
  wherever redaction applies. CLOSE publishes a final recipe's env under a reviewed prefix whatever its name
  (`HIPDNN_` joins the prefixes), and skips the Recipe KB write-back with `env_not_publishable: NAME, ...` when the
  record cannot carry one of the recipe's envs as written, where it published the champion without it and reported
  `written`. An Experience whose `extra_envs` sets a name that only looks like a credential is collected, and a
  component agent's manifest keeps such a `server_env` value.

- **Each LLM provider side reads only its own variables.** **Breaking:** `DEEPSEEK_API_KEY` / `_BASE_URL` / `_MODEL`,
  `HYPERLOOM_LLM_MODE` and `CLAUDE_CODE_USE_VERTEX` are not read: configure DeepSeek with `ANTHROPIC_*` / `OPENAI_*`
  (the DeepSeek Harness child interface and Bedrock are unchanged; `install_baremetal.sh` always infers
  Anthropic-only), and a Vertex-only host no longer picks Claude for every specialist to fail. The OpenAI side (Codex
  in Hyperloom and Forge, one-shot calls, the KB planner, the DeepSeek Harness) no longer falls back to the Anthropic
  key, a derived `/Unified/v1` URL or `ANTHROPIC_CUSTOM_HEADERS`, nor does a Forge relay profile borrow the other
  line: set `OPENAI_*`, including `OPENAI_CUSTOM_HEADERS`. Forge Codex passes gateway headers by variable name. See
  [Upgrade](reference/upgrade.md).

- **Boolean switches share one vocabulary, and malformed values stop the run.** **Breaking:** `1/true/yes/on` is on,
  `0/false/no/off` or blank is off, and anything else is an `EnvValueError` naming the variable
  (`AITER_LOG_TUNED_CONFIG` and `SGLANG_USE_AITER` read it as off). Changed for valid values: blank turns off
  `FORGE_FUSION_SERVING_CHECK`; `HYPERLOOM_QUANT_STRICT_VALIDATION=off` is off; any on word (not only `1`) turns on
  the switches that took only `1`. Malformed Forge budget and KB planner numbers, and an unknown
  `HYPERLOOM_AGENTIC_BACKEND` or `KNOWLEDGE_STORE_MODE`, are refused instead of defaulted.
  `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200.0` no longer crashes AgentX profile setup. The upgrade guide lists every
  variable: see [Upgrade](reference/upgrade.md#required-boolean-variables-read-0-false-and-off-as-off).

- **GPU masks are read the way ROCm reads them.** **Breaking:** the GPU count, the multi-branch scheduler and Forge's
  GEMM tuner and rewrite dispatcher take `HIP_VISIBLE_DEVICES` as positions inside `ROCR_VISIBLE_DEVICES` (`ROCR=0,1`
  + `HIP=1` is card 1, not both); preflight no longer rewrites the HIP mask; a mask naming a card twice, or a blank
  mask, is no card (1.2.1 read every card); `HSA_VISIBLE_DEVICES` / `GPU_DEVICE_ORDINAL` pin nothing; a blank HIP mask
  no longer un-hides a CUDA mask's cards. A GPU specialist leased a card other than 0 now sees it (its masks count
  `0..N-1`). See [Upgrade](reference/upgrade.md).

- **A run's state and caches stay where the environment says.** **Breaking:** a blank `USER_DATA_PATH` counts as
  unset; an absolute `XDG_CACHE_HOME` replaces `~/.cache` for Hyperloom's and Forge's caches (the KB and Forge state
  defaults, the KB spool, the DeepSeek and Codex homes, the GEMM script-probe cache), and a multi-branch sandbox and
  the local hosted runner find the HF hub there (they fetched the model again). A CPU specialist's FlyDSL cache is in
  its workspace; Forge fusion backups and serving-smoke logs move from `/tmp/forge_fusion` to `<forge project
  root>/forge_fusion`. See [Upgrade](reference/upgrade.md#required-workspace-cache-and-install-paths).

- **The installers and shell loaders agree with preflight.** **Breaking:** `install.sh` and the shell recipes keep a
  variable exported empty instead of filling it from `.env` (only `HYPERLOOM_RUN_MODE` is still filled); unset it to
  take the file's value. `HYPERLOOM_DEPS_ROOT` is no longer read: `HYPERLOOM_CACHE_DIR` (default `$REPO_ROOT/.cache`,
  `local_setup.sh --deps-root`) is the one root. A `pip install --target` workspace finds its `.env` without
  `REPO_ROOT` in preflight, `install_baremetal.sh` and `local_setup.sh`. `local_setup.sh --user-data-path` keeps an
  exported `HYPERLOOM_RUNTIME_DIR`. `hyperloom setup` treats `.env` as authoritative as preflight does: not for a
  commented run mode or a `.env` another account can write, and on `HYPERLOOM_SETUP_ENV_AUTHORITATIVE=1`. See
  [Upgrade](reference/upgrade.md#required-workspace-cache-and-install-paths).

- **Bare-metal source builds of SGLang, AITER and ATOM go under `/opt/hyperloom`; `install_baremetal.sh` takes no
  `--deps-root`.** **Breaking:** `SGLANG_ROOT`, `AITER_ROOT` and `ATOM_ROOT` default to `/opt/hyperloom/sglang`,
  `/opt/hyperloom/aiter` and `/opt/hyperloom/atom` instead of the workspace cache, which a multi-branch session
  refused to patch; setup needs write access there unless the three roots are set. `install_baremetal.sh --deps-root`
  is an unknown option and `HYPERLOOM_CACHE_DIR` no longer places these checkouts. `--install-framework vllm` keeps a
  vLLM the image already ships, as it does for SGLang and ATOM, instead of stopping with "cannot route vLLM install
  safely" on a stack it has no install route for, such as ROCm 10.1. See [Upgrade](reference/upgrade.md).

- **Framework and build settings take effect as documented.** **Breaking:** `HYPERLOOM_GFX_ARCH` sets the gfx target
  everywhere (KB identity, enablement builds, quantization; it reached only provenance and native builds) and
  `GFX_ARCH` is not read; a session module reads `FRAMEWORK` through `framework_registry.session_framework()`, which
  refuses it unset instead of assuming SGLang. `--framework-path` (and `--benchmark-scripts-dir`, `--xdit-model-name`)
  beats a stale `<FW>_REPO_PATH` / `<FW>_DIR` on a fresh launch, and a resume keeps the recorded root.
  `FRAMEWORK_VERSION` reaches the provenance fingerprint and `SGLANG_VERSION` / `VLLM_VERSION` reach
  `framework_version`, so they agree. Forge and the targeted vLLM build take the ROCm root as native recipes do: first
  non-blank of `ROCM_HOME`, `CUDA_HOME`, `ROCM_PATH`, `HIP_PATH`, else `/opt/rocm`. `AITER_ROOT_DIR` keeps aiter's
  meaning (its build root) in the Forge GEMM tuner. See
  [Upgrade](reference/upgrade.md#required-framework-version-and-gfx-target-settings).

- **A hosted grant states all four totals or `max_runtime_sec` alone.** **Breaking:** `HYPERLOOM_GRANT_LIMITS` states
  `max_sandboxes`, `max_gpus`, `max_runtime_sec` (each at least 1) and `gpu_hours` (above 0), or `max_runtime_sec`
  alone for a run measured on the app container's own cards; any other set, or a smaller total, stops the run at
  start-up, naming the variable. A session measured in the grant's sandboxes refuses a runtime-only grant. See
  [Upgrade](reference/upgrade.md#required-hyperloom_grant_limits-states-all-four-totals-or-max_runtime_sec-alone).

- **`INFERENCE_OPTIMIZER_SERVER_ARGS` and `HYPERLOOM_PERF_METRIC` are no longer read, and LLM attribution tags drop
  `phase` and `type`.** A stray `INFERENCE_OPTIMIZER_SERVER_ARGS` export was merged into every measured launch's
  server arguments; a launch is now only what the session composes. `HYPERLOOM_PERF_METRIC` is neither read nor
  forwarded to hosted sheets: an AgentX session is graded by `--agentx-objective`. `x-litellm-tags` carries
  `application`, `session`, `component`, `operation` and `task`, without the always-empty `phase` and `type`.
  Variables only the removed optimizer read leave the docs (among them the `INFERENCE_OPTIMIZER_*_TIMEOUT_SEC` and
  `INFERENCE_OPTIMIZER_LLM_RETRY_*` knobs, `KB_DRAFT_DIR`, `KB_WARM_START_DIR`, `HYPERLOOM_PARTITION_GPU` and
  `HYPERLOOM_SKIP_FUSION`), as do the Phase tuning, Reactor budgets, Enablement admission and KERNEL lane variable
  pages.

- **The session reads its own inputs only in the form it writes.** **Breaking** for a writer outside Hyperloom: an
  AgentX benchmark point turns AgentX on only with `agentx: {enabled: true, ...}` (`agentx: true` and enabling words
  no longer do) and is refused when it carries `agentx.concurrency` or `agentx.failed_request_threshold`; the trace
  tool no longer reads `capture_folder` or `graph_capture_path` from a request; a `server_ready_at` stamp counts only
  as `<ready_unix> <boot_sec>`. See
  [Upgrade](reference/upgrade.md#required-the-session-reads-its-own-inputs-only-in-the-form-it-writes).

- **`kernelforge forge-loop --bench-repeat` times the rounds it records.** **Breaking:** above 1, a measurement whose
  driver does not print `bench_repeat: <n>` is refused (`REPEAT NOT CONFIRMED`); before, such a driver timed one round
  and the record said `<n>`. The reference driver template and `dist_harness.py` now run the rounds and print the
  line, as the aiter all-reduce and assembly examples do; the other packaged examples need `--bench-repeat 1`, as does
  a driver prepared earlier unless it is given `--repeat`. A bench now gets 300 s per round instead of 300 s for all
  of them. See [Upgrade](reference/upgrade.md).

- **The validated SGLang stack is 1.0.0.** The recommended images are
  `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi30x-20261206` and `-mi35x-20261206` (docs and examples), and a bare-metal
  install defaults to `SGLANG_REF` at the `v1.0.0` release commit with `SGLANG_PRETEND_VERSION=1.0.0`. SGLang 1.0.0
  rejects `--disable-cuda-graph` and `--enable-dp-attention` at launch, so Hyperloom switches the graphs off with
  `--disable-decode-cuda-graph --disable-prefill-cuda-graph`, which SGLang takes from 0.5.14: the compatibility
  table's SGLang floor moves from 0.5.12 to 0.5.14. Upgrade note: move from `v0.5.23-rocm10-*-20261111` to
  `v1.0.0-rocm10-*-20261206`, and replace `--enable-dp-attention` in the SGLang server args you pass with
  `--attn-dp-size <n>`, a command-line flag from SGLang 0.5.22.

- **The validated vLLM stack is 0.35.0 (ROCm 10.1 docker image and source build).** The recommended image is
  `docker.io/vllm/vllm-openai-rocm:v0.35.0-rocm101` (docs, examples and the installer hint), and the bare-metal
  defaults are `VLLM_VERSION=0.35.0` with `VLLM_SOURCE_REF` at the `v0.35.0` release commit. vLLM 0.35.0 publishes
  only a ROCm 10.1 wheel, so the ROCm 7.2.x wheel route still stops before any change. Upgrade note: move from
  `v0.34.0-rocm100` to `v0.35.0-rocm101`, and drop `--disable-cascade-attn`, `--disable-eagle-block-drop`,
  `--disable-lookahead-block-hashes`, `--indexer-tp-shard-min-rows`, `--log-config-file`, `--mamba-cache-mode` and
  `--simple-cpu-offload-num-blocks` from the vLLM server args you pass: 0.35.0 removed them. The ROCm 10.1 image ships
  `amd-smi` and no `rocm-smi`, so the bare-metal installer's base preflight now accepts either tool as the ROCm marker
  instead of stopping with "base preflight failed".

- **AgentX P50 interactivity also guards decode speed.** A candidate whose P50 decode speed per user, `1000 /
  tpot_p50_ms`, falls more than the guard band (`HYPERLOOM_PERF_NOISE_PCT`, default 5%) below its parent's is refused
  as `decode_speed_regressed`. The objective counts the time to first token, so a faster prefill could pay for slower
  decode and still clear the bar. A multi-branch judgement records `decode_speed_p50` and `tpot_p50_ms`, and a root
  test without `tpot_p50_ms` sets no baseline. Each step holds the band against its parent only, so a candidate is
  also refused as `decode_speed_below_root` when its decode speed falls more than a fixed 5% below the root's
  baseline, however many steps each inside the band led there; the noise band does not widen that 5%.
  `total_token_throughput` sessions are unchanged. See [Upgrade](reference/upgrade.md).

- **A conc sweep with no gaining commit sweeps the root alone.** **Breaking** for a reader of the sweep report or of a
  hosted sweep's `stop_reason`: when FINAL chose the root, chose nothing or chose a commit that did not gain, the
  sweep after CLOSE no longer reports `skipped`/`no_optimization`: it measures the root over the same points, its
  `status` is judged on those points, and the summary's `optimized` arm reads `{"commit": null, "points": [],
  "skip_reason": "no_optimization"}` with no pairs compared. A hosted standalone sweep's `stop_reason` becomes
  `conc_sweep_<status>` (it was `conc_sweep_skipped:no_optimization`), and a sweep whose baseline points all fail
  exits failed where the skip exited 0. A session that closed with no FINAL is still skipped. With the sweep on by
  default, each such session now runs one baseline sweep; `--no-enable-conc-sweep` (hosted `multibranch.conc_sweep:
  false`) turns it off. See
  [Upgrade](reference/upgrade.md#required-a-conc-sweep-with-no-gaining-commit-sweeps-the-root-alone).

- **A specialist branch tests its independent candidates at once; `--max-k-per-branch` defaults to
  `--max-parallel-tests`.** **Breaking:** the default was 2 and a branch opened at K 1. Every branch (a judge's, a
  `--specialist-prompt` one, an `--autonomous-agent` one and a share branch) now opens at `--max-k-per-branch`, and no
  setting brings back the old opening: `--max-k-per-branch 1` opens every branch at 1 and leaves the judge nothing to
  raise; a hosted session always takes the new default. A specialist submits each independent candidate for its head
  as it is ready instead of waiting for a running test's result; K of them run and the rest wait in the queue. A new
  specialist branch keeps the cap until 5 of its explore tests (or the playbook's grace) are judged; after that the
  judge lowers the K of a branch that floods the queue with low-value tests and raises it where tests wait behind K
  while cards idle. The judge's state in `MB-judge.jsonl` carries `idle_test_slots`, `queued_tests` and each branch's
  `tests_running` and `tests_queued` in place of `toolbox_headroom`, the `queue_state` tool reports `idle_test_slots`,
  a judge row of `MB-decisions.jsonl` no longer carries `open_k`, and the manifest records `quota-7`. An agent still
  tests one keep at a time, now taking its queue turn as a specialist's test does. More tests can run per wall hour,
  so `--max-gpu-hours` and a hosted grant can be spent faster. See [Running a multi-branch
  session](how-to/run-multibranch.md#options-of-run).

- **A multi-branch session on this machine's cards starts without an RSI archive or a runner cache named.**
  **Breaking** for the runner cache. `hyperloom-multibranch` refused to start without `HYPERLOOM_RSI_ARCHIVE`, and
  took `/runner-cache` as its runner cache, which an account other than root cannot create and which failed only once
  the session directory existed. Unset, the archive is now `rsi-archive` and the runner cache `runner-cache` in the
  workspace (`USER_DATA_PATH`), each made when missing, logged when the session starts and checked for a write before
  the session directory is created. A host that kept the staging in `/runner-cache` fetches it again into the
  workspace unless it sets `HYPERLOOM_RUNNER_CACHE=/runner-cache`, and a `HYPERLOOM_LONG_CONTEXT` prompt set built
  into `/runner-cache` is then not found and the session stops when it builds its toolbox. A runner cache
  `HYPERLOOM_RUNNER_CACHE` names is made and checked the same way, so a session whose named cache its account cannot
  write is now refused when it starts, where it ran if the cache already held the staging. A workspace's own archive
  is read and written by that workspace's sessions alone: name one directory in `HYPERLOOM_RSI_ARCHIVE` for every
  workspace whose sessions should learn from each other. A session records the archive it uses in `MB-manifest.json`
  (`rsi_archive`), and a `run --resume`, `final-only` or `conc-sweep` of it that leaves the variable unset, which used
  to be refused, takes the recorded one, wherever it is run from; a leg that names another archive takes it and logs a
  warning, and one over a session that recorded none is still refused. A hosted session still requires both variables.
  See
  [Upgrade](reference/upgrade.md#required-a-local-multi-branch-sessions-runner-cache-is-the-workspaces-own-and-must-be-writable)
  and [Upgrade](reference/upgrade.md#recommended-name-the-rsi-archive-a-local-multi-branch-session-should-use).

- **A multi-branch session's Codex specialists keep their conversation.** A `codex` specialist ran `codex exec`: one
  prompt per launch, so it was never woken with what arrived for its branch, never resumed, and its tokens were
  counted only when a launch ended. It now runs Codex's app-server through the Codex SDK and works as a `claude` one
  does: one conversation across turns, woken with what arrives, resumed after a crash or an idle end from the thread
  kept in the branch's `session/.codex`, its spend recorded at each turn's end and a call in flight said in its log
  every minute. It needs the Codex SDK and the `OPENAI_BASE_URL` / `OPENAI_API_KEY` gateway, and no `codex` on `PATH`;
  without the SDK or the gateway the session is refused before it is created. The judge, the patch resolver, the fix
  critic and the playbook author of a Codex session ask the Codex model over the OpenAI side's chat completions, so a
  Codex session needs no Anthropic credential and `--max-llm-usd` prices only the Codex model. The onboarding of an
  autonomous branch's agent, which refused `codex`, now runs on it too: Codex reads the agent's checkout behind its
  bridge, asks before every command, lets only a lone command that prints run, declines every file change, and reads
  none of the checkout's `AGENTS.md`, skills or project configuration. See [Run a multi-branch
  session](how-to/run-multibranch.md).

- **A base launch measured after an in-place install is refused under a named image.** `hyperloom run` and `hyperloom
  enablement` refuse to start on a record that names `environment_closure` while `HYPERLOOM_ACTIVE_IMAGE_REF` or
  `HYPERLOOM_ACTIVE_IMAGE_DIGEST` is set: the image they name is no longer what the environment holds, and the
  session's caches and RSI cases would be kept under it. Unset both to run under the identity of the software stack.

- **A multi-branch sandbox keeps ATOM's installed package read-only, and `upstream_pr_search` searches ROCm/ATOM.**
  Where an agent or dev sandbox runs without bubblewrap, a command can no longer change ATOM's installed package
  (`/app/ATOM/atom` in ATOM's images), as it already could not change SGLang's or vLLM's: the package is mounted
  read-only for the command or, on a host that gives a command no mount namespace of its own, what the command writes
  there is restored and logged with the command. On such a host the package is copied to the temporary directory
  before the first command it protects, which waits for the copy, and that directory needs room for it: over a
  gigabyte in an image that keeps ATOM's Rust build directory (`atom/mesh/target`, which holds the `libmesh.so` ATOM
  loads). Under bubblewrap the package was read-only already. A specialist's `upstream_pr_search` now accepts
  ROCm/ATOM, which it refused before. **Breaking** for a rule pack of your own: the shipped pack names `atom` under
  `upstream_pr_repos` (`ROCm/ATOM`), and a pack `HYPERLOOM_RULE_PACK` names that does not fails every import of
  `hyperloom.common.outside_facts` with `RulePackError`. See
  [Upgrade](reference/upgrade.md#required-a-rule-pack-of-your-own-names-atoms-repository).

- **An autonomous agent of a multi-branch session starts from the launch the gate serves, and what it keeps is
  imported in full, or the branch log says why not.** An `--autonomous-agent` is handed `served_args` / `served_envs`,
  the whole launch a test of its start commit starts its server with (before, only what the start recipe added, so on
  an InferenceX or `--reference-script` base it got empty server arguments and ran its A/B on the framework's
  defaults), `metric_file` / `metric_field`, the file and field of the gate client's result that hold the session's
  metric, and, on AgentX, the trace window as `workload.duration_s`. A whole config it keeps is read as what it
  changes of that launch (a dropped long base flag becomes a removal), and a keep's changes to the worktree's aiter
  are imported as an aiter patch beside the framework's. On an SGLang image, whose servers import the image's
  installed aiter, the rows an agent adds to that aiter's tables for an `AITER_CONFIG_*` variable that neither its
  keep nor the launch it was served sets are imported as a kernel table of their own, read over the image's default
  tables, where they used to be left out. An agent that exits 0 with no keep imported and its keep file, or the launch
  file of its last keep, still unreadable, as GEAK does when its own time budget ends its run before it writes
  `workflow_return.json`, has what it left in its trees imported as its last keep, with the launch it was started
  with, and a WARNING and the branch log name the file, where it used to finish with nothing imported. A variable a
  keep runs with whose value names a path in the agent's checkout or the branch's worktree, and that loads no kernel
  table the import carries, is now left out, keeping the value the branch head has, and named in the branch log. A
  GEAK checkout whose `interface/run_e2e.py` declares result schema 2 is now launched and read by MB itself: the
  onboarding model writes only GEAK's handoff and install, MB seeds the handoff with the served launch and its run
  directory in the checkout, runs `run_e2e.py` with its result at `hyperloom-mb/geak-result.json` and the time left to
  the agent's deadline (at most 20 days), and reads each new `accepted_config` of that result as a keep and, for a
  result of GEAK's own workflow return, as the launch (of a result GEAK salvaged when its budget cut its run, only the
  kernel tables it loads); the model used to pick the keep file and the config source, differently from run to run,
  sometimes one GEAK never wrote. Another schema is onboarded as before, with a WARNING. See [GEAK on an autonomous
  branch](how-to/run-multibranch.md#geak-on-an-autonomous-branch).

- **Radeon vLLM launches from the default table turn AITER on.** The gfx1201, gfx1100 and gfx1151 vLLM rows now set
  `VLLM_ROCM_USE_AITER=1` with `VLLM_ROCM_USE_AITER_RMSNORM=0`, `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` and
  `--attention-backend ROCM_AITER_UNIFIED_ATTN`, in place of AITER off. The rows were validated with vLLM 0.34
  (`vllm/vllm-openai-rocm:v0.34.0-rocm100`) on the R9700, R9600D, W7900 and Radeon 8060S; the image this release
  recommends for Radeon is `v0.35.0-rocm101`. With an older vLLM image, pass the launch you want with
  `--reference-script`.

- **A test whose patch the compiled-code cache key does not cover adds to a key of its own patch tree.** A test that
  carries a patched framework file a kind's key does not cover (an SGLang file that does not touch aiter's build, say,
  or any patched file for Triton and FlyDSL) was read only for that kind: it read the shared key and published
  nothing, so every such test built its aiter modules again, for minutes each on a large model. It now reads the key
  of its own patch tree first, the shared key plus the package, path and blob of each patched or deleted file it does
  not cover, and then the shared key, and publishes what it compiled under its tree's key, which only a test carrying
  the same files reads. A test hitting the shared key today still hits it; a test without such files is unchanged. The
  runner's `/out/jit-want.json` names up to two keys of a kind, its tree's first, and the app serves the first it
  holds a snapshot of, so a session's app and runners must run this release together (as they do). The result's
  `jit_cache` keeps its fields: `key` is the key whose snapshot the test was given, else the shared one. The store
  grows by at most one key per distinct patch tree per kind, which the 14-day idle and 200 GiB size bounds retire and
  remove like any other. A test carrying a directory attachment stays read only for every kind. One narrowing: a test
  that only deletes files a kind's key does not cover (any deletion, for Triton and FlyDSL) published under the shared
  key and now publishes under its tree's own key.

- **The Experience KB SDK publishes a complete Experience in one call.** **Breaking** for Python that uses
  `hyperloom_kb`: the staged write (`RemoteExperienceKB.begin`, `ExperienceStart`, `RemoteExperienceSession`,
  `NoOpExperienceSession`) is replaced by `RemoteExperienceKB.publish(experience, files)`;
  `RemoteExperienceKB.from_env`, the read trace sink, `RetrievalResult`, the `ExperienceStore` and `QueryViewStore`
  protocols and the test-only `to_dict`/`from_dict` methods are removed, and a malformed schema ref is refused. See
  [Upgrade](reference/upgrade.md#required-the-experience-kb-sdk-publishes-a-complete-experience-in-one-call).

- **The agent runtime is part of `hyperloom.specialist`.** **Breaking** for out-of-tree Python: the launch modules of
  `hyperloom.orchestrator.specialists` are `hyperloom.specialist.launch`'s, and each backend's launch code is its own
  module under `hyperloom.specialist.backends` (`base`, `cli_config`, `claude`, `codex`, `dsh`).
  `hyperloom.agents.framework` is removed (`hyperloom.build_runtime.isolation`,
  `hyperloom.toolbox.tools.github_search`), and `hyperloom.sandbox` no longer re-exports `hyperloom.sandbox.socket`.
  Persisted names are unchanged. See
  [Upgrade](reference/upgrade.md#recommended-the-agent-runtime-is-hyperloomspecialistlaunch-and-hyperloomspecialistbackends)
  and
  [Upgrade](reference/upgrade.md#required-session-scheduling-toolbox-sandbox-and-blackboard-names-moved-or-removed).

- **Python names moved to their one owner or removed.** **Breaking** for out-of-tree Python; no command, flag, policy
  key or persisted name changes. `hyperloom.common.round_measurement` and `.agentx_workload` moved to
  `hyperloom.rounds`, `.launch_credentials` to `hyperloom.launch` and `.bringup` to
  `hyperloom.enablement.bringup.boot_observation`; the roofline ceiling is `decode_ceiling_tok_per_sec`;
  `AnthropicCompletionRequest` and `aanthropic_completion` are in `hyperloom_common.llm.claude_oneshot`;
  `hyperloom.orchestrator.actions.stop_attribution` is `hyperloom.rounds.round_stops`; the rejection codes are
  `RejectionCode` members; the `MB_` code constants drop the prefix (the `"MB_*"` policy keys stay); and many internal
  names moved or went. See [Upgrade](reference/upgrade.md#required-hyperloom_common-names-moved-or-removed),
  [Upgrade](reference/upgrade.md#required-hyperloomcommon-enablement-and-roofline-names-moved-or-removed),
  [Upgrade](reference/upgrade.md#required-inference_suite-measure-and-round-names-moved-or-removed) and
  [Upgrade](reference/upgrade.md#required-session-scheduling-toolbox-sandbox-and-blackboard-names-moved-or-removed).

- **Each Python name is imported from the module that defines it.** No command, flag, setting or session file changes.
  `hyperloom.contracts.blackboard.peers` and `hyperloom.contracts.build` are deleted, `hyperloom_kb` keeps thirteen
  names at its top level, `hyperloom.toolbox.tools` exports nothing, and the AgentX workload readers are in
  `hyperloom.common.benchmark_config`; out-of-tree Python that imported a name through a module that only passed it on
  fails. See [Upgrade](reference/upgrade.md#required-each-python-name-is-imported-from-the-module-that-defines-it).

- **The round library is `hyperloom.rounds`.** Its log lines name the logger `hyperloom.rounds.<module>` instead of
  `hyperloom.orchestrator.actions.executors._<module>`, and out-of-tree Python must import its modules from
  `hyperloom.rounds`. See [Upgrade](reference/upgrade.md).

- **A hosted campaign spec's `multibranch` fields are checked with the rest of the spec.** The scalar fields of
  `multibranch` are typed by the spec validator and `contracts/campaign_spec.v1.schema.json`: a malformed one is
  refused at the entry, before the installer, together with every other problem of the spec and in the validator's
  wording. A field set to `null`, or `multibranch: null`, is refused, where it was read as absent. A whole-number
  field may be written `8.0`, and `multibranch.conc_sweep_concs` is passed to `run` sorted and without duplicates. See
  [Upgrade](reference/upgrade.md#recommended-a-hosted-campaign-specs-multibranch-fields-are-checked-with-the-rest-of-the-spec).

- **Credential redaction masks more.** Persisted diagnostics also mask PEM private key blocks, `ASIA` AWS keys,
  presigned-URL signatures, `ocp-apim-subscription-key=` and `x-authorization=` assignments and the value, on the same
  line and not itself a flag, of a flag whose name ends in `api-key`, `token`, `secret`, `password` or `credential`,
  except `--eos/bos/pad/unk-token`; `--secret-key`, `--ssl-key` and `--license-key` are not masked. Experience KB
  collection screens with the same rules and no longer refuses an empty value (`--api-key=`, `?sig=`). The credential
  refusal at start-up (`--extra-env`, a launch's env and exports) does not take up these shapes, so a token id,
  `--stop-token 2` or a signed URL in a value is still accepted; a base launch's arguments are no longer refused for
  the word after a `--flag=value` whose name is not a credential's (`--token-map=x y`). See
  [Upgrade](reference/upgrade.md#recommended-credential-redaction-masks-more).

- **A measured result carries aiperf's diagnostic exports gzipped.** The runner, of a local test as of a hosted one,
  replaces `server_metrics_export.json` and `profile_export_aiperf_timeslices.csv` / `.json` in each round's
  `aiperf_artifacts/` with `<name>.gz` (gzip level 6) after the test, and with it the round's KV telemetry, has ended
  and before the output is listed and signed, so the manifest lists the `.gz` files. Nothing on the host reads these
  exports; they were most of a large hosted result's bytes and the part whose download was cut on a slow link.
  `profile_export.jsonl`, `profile_export_aiperf.json` and `logs/aiperf.log` are unchanged, and results signed before
  this change verify as before. Read a gzipped export with `gzip -dc` or `zcat`.

- **The `.env` loads name the variables they set.** `install.sh` logs the names of the variables its `.env` load set
  (never their values) after the count, once, for the load at its start that sets them, so a `.env` that sets
  `HF_TOKEN`, `ANTHROPIC_BASE_URL` or a proxy shows it in the log; it used to log a count only when its credentials
  preflight found a variable still empty. `hyperloom run` and `hyperloom-multibranch run` print `Preflight: loaded N
  missing var(s) from <.env> (env wins): A, B, C`, the names sorted as `install.sh` sorts them and never their values;
  they printed only the count, so the log did not show which variables a stale `.env` supplied.

- **The `hosted` extra allows `e2b` up to `<3` again.** e2b 2.67 and later read `pausedRetentionSeconds` and
  `expiresAt` from every sandbox detail with no default; the sandbox service now sends both, so the `<2.67` bound
  added earlier is lifted. A sandbox service that omits them fails every lookup with a `KeyError` on those releases.

- **The sealed runner installs from `src/inference_suite/runner.lock`.** The duplicate `requirements/runner.lock` and
  `requirements/runner-cp314.lock` are deleted; each runner cache entry is rebuilt once, on the first session that
  uses it. See [Upgrade](reference/upgrade.md#required-the-sealed-runners-lock-is-srcinference_suiterunnerlock).

- **Session files and messages that changed.** A new session directory has no empty `MB-final/`; the AgentX checkpoint
  tally counts a committed explore test as `COMMITTED` (was `KEEP`); a cancelled round's record says "the session
  cancelled this action ..." (its `error_class` stays `orchestrator_cancelled`); `power.json` names a failed amd-smi
  call in `AmdSmiError`'s words; the disk preflight error says `need=<N>GB`; `--max-latency-ms` help and the
  latency-budget stop explanation say "candidate"; the preflight and `install.sh` warnings no longer name the
  Orchestration agent; and a rule pack naming the kind `arg_value` or `kernel_table` is refused as an unknown kind.
  See [Upgrade](reference/upgrade.md#recommended-session-files-and-messages-that-changed).

- **Docs: pages moved, and the reference matches the code.** `experience-kb-framework.md` is
  `reference/experience-kb-publication.md`, the Local Recipe KB section is in `reference/integrate-kb.md`, the
  KernelForge long-horizon state page is `components/kernelforge/reference/campaign-state.md`, and the KernelForge
  deployment-modes and fusion-lane variable pages are removed. The environment-variable reference no longer lists
  variables nothing reads, and the demo skills leave the Docker container steps to `hyperloom-run` and
  `hyperloom-setup`. See [Upgrade](reference/upgrade.md#optional-documentation-pages-that-moved).

- **The workspace's Experience KB service runs as `python -m hyperloom.experience_kb_service`.** `python -m
  hyperloom.inference_optimizer.experience_kb_service` fails with `No module named ...`; its subcommands but `push`
  and `pull`, which are removed, keep their flags, output and default schema, and the setup skill generates the new
  command, so replace the old module path in a script or tooling of your own. The Recipe KB client is the
  `hyperloom.recipe_kb` package, and both log under their new module names. See
  [Upgrade](reference/upgrade.md#required-the-recipe-kb-client-and-the-workspaces-experience-kb-service-moved-out-of-the-optimizer).

- **The trace analysis package is `hyperloom.trace_analysis`.** Its log lines name the logger
  `hyperloom.trace_analysis.<module>` instead of `hyperloom.orchestrator.trace_analysis.<module>`, and out-of-tree
  Python imports it from the new path. See
  [Upgrade](reference/upgrade.md#required-the-trace-analysis-package-is-hyperloomtrace_analysis).

- **A session records its frozen base's digest in `base_launch.digest`.** Beside `base_launch.json` (in a multi-branch
  session's `MB-toolbox`), `base_launch.digest` holds the digest the file is checked against, where it was the
  `base_launch_digest` field of that directory's `state.json`; `MB-toolbox` no longer holds a `state.json` or a
  `retest_view.json`. A session an earlier release wrote has no digest file and is refused, so `hyperloom-multibranch
  conc-sweep` over one that finished under an earlier release, which ran before, now refuses it before any point is
  measured: sweep it under the release that wrote it. See
  [Upgrade](reference/upgrade.md#required-the-sessions-base-launch-moved-to-hyperloomlaunch-and-its-digest-to-base_launchdigest).

- **`LICENSE` holds the MIT text alone.** GitHub now reports the licence as MIT instead of "Other". The notice on
  third-party tools and agents moves from `LICENSE`, which the wheel ships, to `THIRD_PARTY.md`, the README and the
  documentation's licence page, and names the agents the code runs on: Claude Code, Codex, the DeepSeek Harness and
  Cursor (no longer Visual Studio).

- **A session command prints a launch line, takes `--launch-info-file` and exits 3 for a session another process
  holds.** `run`, `run --resume`, `final-only`, `conc-sweep` and `hosted run` print, after the line with the session
  directory, `HYPERLOOM_LAUNCH event=launch pid=... session_dir=... session_id=... run_log=... manifest=...
  gpu_type=... framework=... model=...` with shell-quoted values, and all but `hosted run` take `--launch-info-file
  PATH`, which writes the same keys as JSON; `conc-sweep` printed neither line before. **Breaking:** `run --resume`,
  `final-only` and `conc-sweep` exit 3, not 2, when another run holds the session's lock (`MB-final-only.lock`), and
  the first two also when the session is still running, without the usage line: a launcher that retried on 2 retries
  on 3, and a script that read the whole of stdout as the session directory reads its first line or `session_dir`. See
  [Launcher contract](how-to/run-multibranch.md#launcher-contract) and
  [Upgrade](reference/upgrade.md#required-hyperloom-multibranch-exits-3-not-2-for-a-session-another-process-holds).

- **`hyperloom check` reports a running multi-branch session.** A session's scheduler holds no VRAM, so between two
  benchmark servers its cards read as free and `hyperloom check` passed, letting a second session start on the same
  cards and spoil the measurements of both. The process scan now matches a session whatever its command (`hyperloom
  run`, `final-only`, `review`, `enablement`, `conc-sweep`, `hyperloom-multibranch`, `python -m
  hyperloom.cli.session`) and its specialists, prints `existing_process <pid>: <command line>` and exits 2. The scan
  is host-wide: two sessions on disjoint cards fail it too, and a command that starts no server, such as `hyperloom
  review`, is reported while it runs.

### Removed

- **`hyperloom optimize` is removed; sessions are started with `hyperloom run`.** **Breaking:** `hyperloom optimize`,
  `hyperloom recover` and `hyperloom session breakdown|events|state` are unknown commands, which print the `hyperloom`
  usage and exit 2, and a session directory `hyperloom optimize` wrote is read by nothing. A session is a multi-branch
  session: `hyperloom run` opens one branch, `hyperloom-multibranch run` four, and `hyperloom run --resume` and
  `hyperloom final-only` continue or finish one that stopped before FINAL. Of the 107 flags of `hyperloom optimize` in
  1.2.1, 32 keep their name, 9 are given another way, and the rest are gone; a session no longer quantizes its model
  (run `hyperloom quantize` first) and has no kernel phase. It ends with `MB-reports/MB-report.json` and exit codes 0
  to 3. See
  [Upgrade](reference/upgrade.md#required-hyperloom-optimize-is-removed-sessions-are-started-with-hyperloom-run).

- **Multi-node optimization is removed.** **Breaking:** a session runs on one node. `--nodes`, `--mn-backend`,
  `--mn-image`, `--cpus-per-node`, `--mem-per-node`, `--pd-mode` and the PD shape flags (`--pd-prefill-*`,
  `--pd-decode-*`, `--pd-transfer-backend`, `--pd-ib-device`) are unrecognized, `hyperloom multi-node` and `python -m
  inference_suite multinode` are unknown commands, the `HYPERLOOM_MN_*` variables are not read, and report tools no
  longer read multi-node archives (`variant_*/mn_warmup/`). See
  [Upgrade](reference/upgrade.md#required-multi-node-optimization-is-removed).

- **Slurm support is removed.** **Breaking:** the Slurm submission bundle (`submit.sh`, `submit-vultr.sh`,
  `run_hyperloom.sbatch`, `_incontainer.sh.in`, `models.tsv`, `proxy.env.template`) and the "Install on a Slurm
  cluster" guide are gone, so a script that calls `submit.sh` or submits `run_hyperloom.sbatch` fails with file not
  found, and the variables only the bundle read (`HL_SHARED_MOUNT`, `HL_CONTAINER_RUNTIME`, `HL_DATA_ROOT` and the
  other `HL_*` of the bundle, `HYPERLOOM_SOURCE_DIR`, `HYPERLOOM_SOURCE_REF`) are ignored. `/hyperloom-setup` in
  docker mode no longer looks for a Slurm allocation or writes `HYPERLOOM_DOCKER_TARGET_HOST`; add that key to `.env`
  yourself to run Docker on another host. To run on a Slurm node, allocate it and follow [Install](install/install.md)
  there. See [Upgrade](reference/upgrade.md#required-slurm-support-is-removed).

- **The modules only `hyperloom optimize` ran are removed.** **Breaking** for out-of-tree Python and two commands: the
  single-lineage Coordinator (`hyperloom.orchestrator.loop`, `phases`, `roles`, `policy`, `bus`, `state`, `prompts`),
  the optimize session's breakdown exporter, store, layout and LLM-call ledger
  (`hyperloom.inference_optimizer.breakdown`, `session`, `trace`, `protocol`), the host fingerprint probe and the
  helpers only they called are gone, and importing one fails with `ModuleNotFoundError`. `python -m
  hyperloom.measure.runner.native.knob_tune` no longer exists (a specialist sweeps a kernel knob through the
  `knob_tune` analysis tool), `hyperloom-kb-collect --mapping hyperloom-sbd-v6` exits 2 because that mapping is no
  longer shipped, and `HYPERLOOM_GPU_POWER_SETTINGS` is no longer read. The wheel no longer ships the breakdown
  `SKILL.md` and its contracts, the Coordinator's prompt fragments or the host evidence probe. Nothing a `hyperloom
  run` session does, reads or writes changes. See
  [Upgrade](reference/upgrade.md#required-the-modules-only-hyperloom-optimize-ran-are-removed).

- **Hyperloom's own trace digest analyses every profile; TraceLens is removed.** **Breaking:** TraceLens is no longer
  installed, run or read, and no profile round patches the framework. The digest reads the profile's trace in process,
  with no model, and writes `digest.md`, `ops.csv` and `trace_digest.json`. The session no longer reads or produces
  `analysis.md`, `analysis.json`, `perf_report.xlsx` or TraceLens's CSVs, and fusion and system findings are gone. The
  multi-branch `tracelens` and `roofline` tools are one tool, `trace`, whose result carries the digest. Efficiencies
  and ceilings are against the card's vendor peaks, so they read lower than TraceLens' achievable-peak figures. The
  TraceLens variables, `HYPERLOOM_ENABLE_PATCH`, `HYPERLOOM_PROFILE_AUTO_COMPUTE_BOUND` and the other patch and
  shape-discovery variables are no longer read. A vLLM profile round now records shapes and detailed step annotations,
  an ATOM profile round records step annotations and shapes, and only the latest framework versions are supported for
  profiling. See [Upgrade](reference/upgrade.md#required-tracelens-is-removed).

- **GEAK is no longer installed or a kernel backend; it runs only on an autonomous branch.** **Breaking:**
  `install.sh` no longer clones or installs GEAK, or Node for it, and writes no `GEAK_*` into `.env` or the
  kernel-agent env file; `--kernel-optimizer` is a usage error, `KERNEL_OPT_BACKEND_ORDER` is neither exported nor
  lent from `.env`, and KernelForge is the only kernel tool. The Recipe KB scope is `tp`, `conc`, `isl` and `osl`:
  records filed under a scope with `kernel_optimizer` are not read, and a new session files under the new one. Of the
  `GEAK_*` variables only `GEAK_CLAUDE_MODEL` is read, for GEAK's own runs on a branch `--autonomous-agent` opens with
  a GEAK checkout, which the session launches and reads through GEAK's `interface/run_e2e.py`; preflight sets it from
  the Claude model in effect where it is unset. A `GEAK@<sha>` or `InferenceX@<sha>` checkout an earlier install left
  under `HYPERLOOM_CACHE_DIR` is no longer pruned, and a rendered MLPerf point no longer carries
  `--served-model-name`. See [Upgrade](reference/upgrade.md#required-geak-is-no-longer-installed-or-a-kernel-backend).

- **The global Experience KB is removed; each workspace keeps its local one.** **Breaking:** none was deployed.
  `HYPERLOOM_GLOBAL_KB_URL` / `_TOKEN` are not read; `experience_kb_service push`/`pull` and `hyperloom-kb`
  `push`/`pull`/`rebind`, with their service routes, export and log fields, are gone. The service is SQLite only
  (`HYPERLOOM_KB_DATABASE_URL` and the `kb-service` extra are removed) and moves its database to version 2 on first
  start, keeping Experiences, labels and exclusions. `kernelforge export-runs` stops writing the empty raw log. See
  [Upgrade](reference/upgrade.md).

- **The inference suite has no golden use setting.** **Breaking:** a suite `config.yaml` has no `server.golden` and a
  `launch.json` no `golden_use`; one an earlier release wrote with the key is refused as an unknown key. A round
  applies the base's golden layer whenever the base has one, as before. See
  [Upgrade](reference/upgrade.md#required-an-inference-suite-config-or-launch-names-no-golden-use).

- **The native build check, the D9 accuracy round and the candidate and runner launch layers are removed.**
  **Breaking:** `python -m hyperloom.measure.runner.native.build_check` and the single-lineage native session path
  behind it, the unused D9 AgentX accuracy round (`run_accuracy_suite_round`, `accuracy_config`), the inference-suite
  candidate and runner launch layers (`RunnerLayer`, `server.candidate`, `server.runner`) and the `CLIENT_SCRIPT` file
  client with `INFERENCE_SUITE_CLIENT_ROOT` had no caller and are gone. A round's launch is base, user, golden, guard,
  metrics flag and profiler, as before for every real config; a `config.yaml` an earlier release wrote is refused for
  its empty `server.candidate` and `server.runner` keys, and a round's `config_sha256` changes. `SECONDS_PER_HOUR` is
  defined once, in `hyperloom_common.timeutil`, and `hyperloom.hosted.toolbox_inputs` is folded into
  `hyperloom.scheduling.hosted_peers`. See
  [Upgrade](reference/upgrade.md#required-the-native-build-check-the-accuracy-round-and-the-candidate-and-runner-launch-layers-are-removed).

- **Command-line options nothing passed are removed.** **Breaking:** these fail with `No such option`: `kernelforge
  forge-loop --agent-precheck` / `--no-agent-precheck`, `--agent-timeout-sec` and `--agent-reasoning-effort`;
  `kernelforge forge-fuse --decode-steps`; `kernelforge forge-rewrite-by-flydsl --supervisor-backend`; `kernelforge
  roofline-ceiling --agent-sandbox-mode`; and `kernelforge gemm-tune run --kb-current-lib` and `--gpu-ids` (set
  `HIP_VISIBLE_DEVICES` instead). `hyperloom quantize --model-id` and `hyperloom-kb-serve --seed-jsonl` fail with
  `unrecognized arguments`. Each run does what it did without the option, except that a `forge-rewrite-by-flydsl`
  OPTIMIZE campaign's supervisor now follows the active Agent profile instead of being pinned to Codex. See
  [Upgrade](reference/upgrade.md).

- **Files and fields nothing read are no longer written.** **Breaking** for an outside reader of one: `kernelforge
  gemm-tune run` writes no `tuning_artifact_manifest.json`; a forge-loop KB kernel record has no `dtypes`; a
  forge-loop experiment record keeps an `iteration_count` instead of `iterations` and drops its unread descriptive
  keys; forge-loop writes no `pr_refs/provenance.json`; a multi-branch session writes no `MB-reports/frontier.jsonl`;
  a measured test's signed output has no `farm_inventory.json`; `report.json` is `inference-suite-report/4` without
  its constant, empty or duplicated keys, and a `/3` report is refused. See [Upgrade](reference/upgrade.md).

- **The short-prompt consistency check is removed; the long-context check is unchanged.** No test plans it, answers
  its prompts or records it any more: a result no longer carries `short_prompt_consistency`, a test's bundle no longer
  holds `short_prompts/outputs.json`, a test's phases no longer include `short_prompts`, and the session directory no
  longer gains `short_prompt_pool.jsonl`. `HYPERLOOM_SHORT_PROMPTS` is no longer read and is silently ignored, `python
  -m hyperloom.measure.short_prompts.build` is gone (it fails with `No module named`), and the local and hosted
  builders no longer take a `short_prompts` option. A test request's `consistency_check` is no longer read: a lead
  adoption's merge test no longer forces anything, and a retraction now counts when its forced long-context check ran
  to the end. An instruction sheet that still carries `procedure.short_prompts` is refused (`unknown key`); a result
  that carries `short_prompt_consistency` and a request that carries `consistency_check` still load, the key ignored.
  The rule pack's `short_prompt_check` and `short_prompt_touch` entries keep their ids and now say when the
  long-context check runs; their `max_new_tokens` and `phase_cap_sec` names are no longer read. See
  [Upgrade](reference/upgrade.md).

- **Langfuse tracing is removed.** **Breaking:** Hyperloom sends nothing to Langfuse. `HYPERLOOM_LANGFUSE_ENABLE`,
  `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_FLUSH_INTERVAL` are not read,
  `install.sh` no longer installs the `langfuse` SDK, the package's `trace` extra is gone, and `hyperloom session
  backfill` is an unknown command. See
  [Upgrade](reference/upgrade.md#required-langfuse-tracing-hyperloom-session-backfill-and-the-trajectory-ledger-are-removed).

- **An AgentX test runs no long-context check; its check server is removed.** The toolbox never planned that check for
  an AgentX campaign, so the real-acceptance server it would have booted never ran. A hand-written sheet that carries
  `procedure.long_context` for an AgentX point now records the check as not held instead of booting a check server. A
  long-context result and `outputs.json` no longer carry `server` (an older `outputs.json` that carries it is
  refused), `run_long_context` takes `served_context` in place of a `CheckServer`, and
  `HYPERLOOM_RUN_PHASE=check_server` no longer boots anything of its own. The InferenceX long-context check is
  unchanged. See [Upgrade](reference/upgrade.md).

- **A multi-branch session no longer writes a dashboard.** EXPLORE no longer rebuilds `MB-dashboard/dashboard.html`
  and `dashboard.json` after each judge call, CLOSE and `final-only` no longer write them, `MB-report.json` drops
  `exports.dashboard` and `MB-report.md` its `Dashboard:` line. Nothing in a session read the page: the judge, the
  open areas and the playbook read the blackboard. `MB-reports/session_breakdown.json` and
  `MB-scheduling/MB-decisions.jsonl` are written as before. See [Upgrade](reference/upgrade.md).

- **The `ast`, `claude` and `runtime` extras are removed.** Nothing imported `libcst`, `patch-ng` or the `claude`
  extra's `claude-agent-sdk` (`[llm]` carries it); `[forge]` stops installing `anthropic` and `[test]` stops
  installing `libcst`, `patch-ng`, `respx` and `requests`, which nothing imports either. `[runtime]` is removed too:
  install `[llm,forge]`, as `install.sh` does. See [Upgrade](reference/upgrade.md).

- **About 125 variables nothing set are no longer read**, each keeping its previous default: among them
  `INFERENCE_OPTIMIZER_CATALOG_PROBE_URL` (it sent a provider key to any URL), the Forge retry and budget knobs,
  `HYPERLOOM_ROOT` / `HYPERLOOM_GEAK_SRC` and `HYPERLOOM_IMAGE` (the breakdown's `image` comes from
  `HYPERLOOM_ACTIVE_IMAGE_REF`). `INFERENCE_OPTIMIZER_STRICT_STOP_REASON` is removed: an unknown stop reason is
  recorded as `unknown` with a warning. `manifest.json` drops `graph_mode` and provenance `model_revision`, both
  always empty. See [Upgrade](reference/upgrade.md#recommended-drop-variables-hyperloom-no-longer-reads) for the full
  list.

- **`HYPERLOOM_RESOLVED_FRAMEWORK` and `HYPERLOOM_RESOLVED_FRAMEWORK_PYTHON` are no longer read.** Framework, aiter
  and torch versions and source roots come from the session's own interpreter, `$VIRTUAL_ENV` and the install-parent
  globs. See [Upgrade](reference/upgrade.md#recommended-drop-variables-hyperloom-no-longer-reads).

- **`XDIT_QUALITY_REF` and `XDIT_QUALITY_REF_WRITE` are no longer read or written.** The quality gate, a round's
  environment and the shipped `xdit.sh` use only `HYPERLOOM_QUALITY_REF` / `HYPERLOOM_QUALITY_REF_WRITE`; switch an
  operator script that reads or exports the `XDIT_` names. See [Upgrade](reference/upgrade.md).

- **The EXPLORE measurement store and InferaSim projection are removed.** The opt-in pre-filters behind
  `HYPERLOOM_MEASUREMENT_STORE` and `HYPERLOOM_EXPLORE_PROJECTION=1` are gone, with the anchor store and harvest and
  the `inferasim` extra. Their 21 `HYPERLOOM_MEASUREMENT_*`, `HYPERLOOM_EXPLORE_PROJECTION*` and
  `HYPERLOOM_INFERASIM_*` settings are no longer read. See [Upgrade](reference/upgrade.md).

- **`INFERENCE_OPTIMIZER_ASSET_ROOT` is no longer read.** A round is rendered from the baseline and profile
  configurations the package ships, now under `hyperloom/rounds/configs/` (were
  `hyperloom/inference_optimizer/assets/configs/`); 1.2.1 read edited copies from
  `$INFERENCE_OPTIMIZER_ASSET_ROOT/assets/configs/` instead, so a run that relied on them now measures the shipped
  configuration, without a warning. The build runtime is `hyperloom.build_runtime` (was
  `hyperloom.orchestrator.enablement.runtime`). See
  [Upgrade](reference/upgrade.md#required-inference_optimizer_asset_root-no-longer-selects-the-baseline-and-profile-configurations).

- **A multi-branch breakdown's `baseline` drops `source` and `wall_seconds`.** Nothing set them, so they were always
  `""` and `null` in `MB-reports/session_breakdown.json`. See [Upgrade](reference/upgrade.md).

- **A campaign spec's `multibranch.make_before_break` is no longer special-cased.** A spec that still carries it
  starts without the warning `multibranch.make_before_break is ignored`; the key is not read, as before. See
  [Upgrade](reference/upgrade.md).

- **The quick-start image build context is removed.** `assets/quick-start/` (`Dockerfile`, `setup_env.sh`,
  `check_env.sh`) never shipped in the wheel and no doc named it. See [Upgrade](reference/upgrade.md).

- **Dead helpers in `hyperloom.common` are removed.** `hyperloom.common.subprocess_bridge` and
  `.agent_runtime_requirements` are deleted, with about fifty names nothing but their tests called;
  `HYPERLOOM_CLAUDE_CLI_PATH`, which pinned the Claude CLI `hyperloom optimize` ran in 1.2.1, is no longer read, so
  the Claude CLI must be on `PATH`; an unconfined agent sandbox logs the same one WARNING an unconfined specialist
  launch does. See [Upgrade](reference/upgrade.md#required-the-modules-only-hyperloom-optimize-ran-are-removed).

- **Python names nothing in Hyperloom called are removed.** No command, flag, setting or session file changes;
  out-of-tree Python that imports one of them fails. Among them: the one-shot `dsh` headless launch of `dsh_launch`
  (now `hyperloom.specialist.backends.dsh`), the codex argv rewrite of `launch_env` (`CODEX_BYPASS_FLAG` is in
  `hyperloom.specialist.backends.codex`; the one-time `codex runs with its own sandbox off` log line is gone), the
  bring-up observation read-back, the framework source-tree resolvers and display accessors, `sandbox.OutputSinks`,
  and the roofline's baseline-config, server-args and diffusion code (`compute_roofline_breakdown_from_state` is gone;
  the ceiling is `decode_ceiling_tok_per_sec` with explicit arguments). See
  [Upgrade](reference/upgrade.md#required-python-names-nothing-in-hyperloom-called-are-removed).

- **Fields and Python names nothing read are removed.** A result manifest no longer carries `runner.ecc_delta` or the
  six `timing` fields besides `phases` (`runner_started_unix`, `spec_received_unix`, `server_ready_unix`,
  `finished_unix`, `jit_compile_sec`, `model_load_sec`); the `measurement_result.v2` schema no longer lists them, and
  a manifest an older runner signed with them is refused (`unknown key`). A `specialist_resources` record drops
  `worktree_disk_bytes` and `selfcheck_venv_disk_bytes`, which were always `null`. The three copies of a ready build's
  name are one, `hyperloom.measure.jit.native.needs.BuildRef` (`laying.NamedBuild` is gone, `spec.BuildRef` is that
  class and loses `parse`), and `hyperloom.measure.jit.session.Contribution` and `KindReport` give way to
  `hyperloom.measure.manifest.JitContribution` and `JitKindFacts`; `manifest.EccDelta`, `resources.dir_usage_bytes`
  and `runner.jit.ColdStart` and `cold_start` are gone too. See [Upgrade](reference/upgrade.md).

- **Multi-branch blackboard names nothing uses are removed.** A session reads the blackboard's snapshot, so
  `LocalBlackboard.lineage`, `manifest_fingerprints`, `learnings` and `current_plan` are gone with their protocol
  members, and so are the helpers of the RSI and knowledge modules that only tests called, such as `TreeBranch.as_of`,
  `DirectionMenu.lines` and `WarmLead.render`. No session file and no scheduling decision changes. See
  [Upgrade](reference/upgrade.md).

- **`phase_report`, `PHASE_ORDER` and `socket_versions` are removed.** `python -m
  hyperloom_multibranch.toolbox.phase_report` is gone with `hyperloom.measure.phases.PHASE_ORDER`, which only it read;
  each test's `phases` and `unaccounted_seconds` stay in `toolbox/submissions.jsonl`.
  `hyperloom.measure.versions.socket_versions` is gone too, so a new multi-branch session's manifest fingerprint keeps
  `sockets` empty and the blackboard's manifest summary no longer counts it. See [Upgrade](reference/upgrade.md).

- **`card_watch.REFUSE_UNOBSERVABLE` is removed.** An enforcing card guard always refuses a result whose cards the
  runner could not look at (`unobservable`) as `cards_unobservable`, before the test starts when the first look is
  refused; the constant, which only tests turned off, is gone with no replacement. Observe mode keeps such a result
  with a warning, as before. See [Upgrade](reference/upgrade.md).

- **A local sandbox's unused account options are removed.** `ProcessUsers` drops `sealed_user` and `unsealed_user`,
  `SandboxRuntime` drops `user`, and `generate_signing_identity` drops `owner`. Nothing inside Hyperloom set them, so
  a local sandbox's processes ran as the provider's own account and still do, in bubblewrap where the session's plan
  and the host allow it; how an agent is isolated is unchanged. `LocalSandboxProvider` no longer refuses a repeated
  template name, and `HostedMeasurementBackend.start()` no longer checks for a `None` archive; no Hyperloom caller
  passed either. See [Upgrade](reference/upgrade.md).

- **The model architecture profile and the specialists' operator MCP configuration are removed.** A `model_arch.json`
  in the workspace or session directory is no longer read and no prompt carries a model architecture profile, and
  specialists are no longer launched with an operator-supplied MCP configuration. An AgentX session is `hyperloom run
  --workload agentx` with `--agentx-duration-sec` and `--agentx-objective`, not an operator's workload YAML. The wheel
  no longer ships `hyperloom/inference_optimizer/README.md`, and the variables only `hyperloom optimize` read
  (`HYPERLOOM_SKIP_FRAMEWORK_CHECK`, `HYPERLOOM_CONTEXT_HEADROOM_TOKENS`, `HYPERLOOM_QUANTIZE_ENABLED`,
  `SANDBOX_USER_ID` and the GEAK budget, GEMM tuning, fusion lane and Coordinator phase knobs) leave the docs and
  `.env.template`: drop them. Out-of-tree Python loses `validate_agentx_benchmark`, `write_specialist_mcp_config` and
  `pr_monitor_mcp_url`. See
  [Upgrade](reference/upgrade.md#required-the-model-architecture-profile---benchmark-config-and---specialist-mcp-config-are-removed).

- **The session artifact package is removed.** No command writes `hyperloom-session-packages/<session id>.zip`, its
  loose copies or `PACKAGE_MANIFEST.json` any more: read the files from the session directory itself.
  `HYPERLOOM_SESSION_PACKAGE_DEST` and `HYPERLOOM_SESSION_PACKAGE_LOOSE` are no longer read. See
  [Upgrade](reference/upgrade.md#required-the-session-package-is-removed).

- **The external GPU comparison is removed.** `--compare-against-gpu`, `--target-advisory` and `--no-target-advisory`
  went with `hyperloom optimize`'s `target_analysis` action, and `INFERENCEX_BASE_URL`, `INFERENCEX_TIMEOUT_SEC` and
  `INFERENCEX_MAX_ATTEMPTS` are no longer read: drop them from `.env`. See
  [Upgrade](reference/upgrade.md#required---compare-against-gpu-and-the-external-gpu-comparison-are-removed).

- **The PrimaTune predictor is removed.** `--primatune-endpoint` and `--primatune-mode` went with `hyperloom
  optimize`, and `HYPERLOOM_PREDICTOR_ENDPOINT`, `HYPERLOOM_PREDICTOR_MODE` and `HYPERLOOM_PREDICTOR_TIMEOUT_SEC` are
  no longer read: drop them from `.env`. See
  [Upgrade](reference/upgrade.md#required-the-primatune-predictor-is-removed).

### Resolved Issues

- **A synthetic InferenceX session refuses a speculative draft that does not force the acceptance InferenceX records
  for it.** A multi-branch InferenceX campaign on random prompts whose base runs no speculative decoding refuses at
  acceptance, as `speculative_acceptance_not_golden_on_synthetic`, a candidate that turns on a model-based draft (MTP,
  EAGLE, a draft model) unless it forces the acceptance length InferenceX records for that draft; the refusal names
  the value to force and the curve it comes from. A draft InferenceX records no value for, Qwen3.8-27B's MTP and any
  llama.cpp draft among them, is refused until one is measured. A session that sends a prompt dataset (`DATASET_PATH`)
  sends real prompts, so it still refuses only a context-copying draft. Such a campaign now also refuses, as
  `speculative_decoding_pinned`, a change of a draft its parent forces or verifies; before, only an AgentX campaign
  did. Both are rows of `FAKE_GAINS`, the gains the specialists are told the toolbox refuses. Before, such a candidate
  was graded on the acceptance it measured, which the synthetic benchmark's greedy repetition loops inflate:
  Qwen3.8-27B with 2 MTP draft tokens accepted 93% of its draft tokens there, 68% under the model's own sampling on
  the same random prompts, and InferenceX records 53% for a comparable model on real prompts. The staged InferenceX
  now also holds `infx/golden_al_distribution/` and `configs/amd-master.yaml`, so a tool cache staged before is staged
  again once, and a shared runner cache publishes a new staging directory beside the old one.

- **A prompt-dataset session's warmups send random prompts, so they prime nothing the measured round sends.**
  **Breaking:** the served model path needs a tokenizer the InferenceX client can load, as a random-prompt session's
  does; without one the baseline's first measured round fails. In a session with `DATASET_PATH`, only a pass that
  saves its result sends the file: the discarded warmup round and the warmup requests before each measured pass send
  InferenceX's random prompts of the workload's ISL and OSL. Before, both sent the file, so a server that keeps what
  it saw across requests (a prefix cache, llama.cpp's `--spec-default` n-gram table) met the measured prompts already
  answered: one llama.cpp session read `--spec-default` at 146.67 tok/s in its measured round against 115.25 in its
  warmup, and at no gain with each prompt sent once to a fresh server. A dataset point's concurrency sweep, in FINAL
  and after CLOSE, now boots a server per level, so it takes longer, and a hosted multi-point test of such a point
  gets one attempt timeout per point. The warmup round's throughput is no longer comparable with the measured round's;
  measured rounds, their counts and their grading are unchanged.

- **A launch that turns remote code off keeps it off, on the server and on the benchmark client.** **Breaking:** a
  model that loads only with its repository's code, launched with the negation, now fails to load; drop the negation
  for such a model. Server args that name `--no-trust-remote-code` (or `--no-trust_remote_code`,
  `--no_trust_remote_code`) no longer get `--trust-remote-code` appended for a model Hyperloom treats as needing
  remote code (a custom `AutoTokenizer` in its `auto_map`, a Kimi K2.5 config, Qwen3.6-35B-A3B); vLLM applied the
  appended switch, so the server ran the repository's code the launch had declined. When the last remote-code switch
  of a point's server args is the negation, its fixed-workload client runs without remote code too:
  `BENCH_TRUST_REMOTE_CODE` and `HF_HUB_TRUST_REMOTE_CODE` default to `0`, the round's `config.yaml` has
  `trust_remote_code: false` and the client argv has no `--trust-remote-code`. A value you set for either variable is
  kept, and the AgentX client is unchanged.

- **A card holder seen for a moment no longer throws away a finished test.** Enforcing, when a look during or after
  the test finds a holder outside the test, the card watch reads the cards again every 0.5 s for up to 6 s from that
  first read, and ends the test and refuses the result only if the holder is still there. The watch's settle is the
  only one on that path (the census reads once per look; the card pool still settles its own reads), so 6 s is the
  whole spare: a holder listed longer is refused. A holder gone by then (such as a process that opened the cards in
  the second the server shut down) is not dropped: the card statement says `clean`, and `status.json` carries the note
  `CARD GUARD DID NOT REFUSE` with what the first read saw, the card, when, and "gone when read again". A holder first
  seen by the look after a test that completed (its measured work done, its server stopped) is kept with the same note
  and a `foreign` card statement; after a test that failed it is refused as `foreign_process_on_card` as before, since
  it may be the failure's cause. Observe mode is unchanged: it does not read again and records every holder the first
  read finds. The toolbox warning of a `foreign` result now reads `foreign_process_on_card, a process outside the test
  was seen on its cards and the result kept: <reason>`.

- **An idle 16 GB card is no longer reported busy.** `hyperloom check` and the runner's hardware check now count a
  card busy when the kernel lists a process with more than 1 GiB resident on it
  (`/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>`), the rule the inference suite's GPU holder check applies. Before,
  they counted a card busy when rocm-smi reported more than 1% of its VRAM used, and the driver's idle reservation
  (519 MiB on a Radeon RX 9070 XT) is above 1% of a 16 GB card, so `hyperloom check` exited BUSY on an idle card.
  Where the kernel's list cannot be read for a card, its used VRAM still decides, now above both 1% of the card and 1
  GiB. Where it can be read, VRAM no listed process holds (the driver's own reservation) no longer makes the runner
  refuse the card at start.

- **A round on a Radeon card that publishes only `power1_average` records GPU power and energy.** amdgpu gives a
  Radeon PRO W7900 (gfx1100) and a Radeon AI PRO R9700 (gfx1201) a `PPT` hwmon channel with `power1_average` and no
  `power1_input`, the only file the 1 s power stream read, so every round on such a card ended with `power_valid: 0`,
  no `power_watts` and no energy or joules-per-token figure. The stream now reads `power1_average` where a card has no
  `power1_input`, and still reads `power1_input` where it has one. Each card's static block in `power.json` names the
  file read as `power_channel`; an `_average` reading is smoothed by the firmware.

- **LLM settings take effect as documented.** `HYPERLOOM_REASONING_EFFORT` sets the effort of Hyperloom's own LLM
  calls and of Codex sessions and specialists; an unrecognized value is refused everywhere. `*_CUSTOM_HEADERS` expand
  only the three allowlisted key references, Hyperloom's own requests included. A `CLAUDE_CODE_USE_BEDROCK`-only host
  passes preflight, and the installers accept every credential shape the CLI does. Forge defaults to the model a known
  gateway serves. `install.sh` no longer persists a derived `GEAK_CLAUDE_MODEL` or overwrites
  `HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV=0`. A `CLAUDE_MODEL` / `CODEX_MODEL` or provider side set only in `.env`
  reaches the session and the specialists. See
  [Upgrade](reference/upgrade.md#required-llm-settings-that-now-take-effect-or-take-effect-differently).

- **Sandboxes get a specialist's LLM variables and no job topology.** A confined or remote multi-branch sandbox now
  receives Bedrock's AWS credentials, `CLAW_SESSION_ID` and the prompt-cache TTL, and honours
  `HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV=0`; a specialist also gets `GEAK_CLAUDE_MODEL`, `CURL_CA_BUNDLE` and
  `GIT_SSL_CAINFO`. A hosted runner and a confined sandbox drop rank and rendezvous variables (`MASTER_ADDR`,
  `LOCAL_RANK`, `NODE_RANK`, ..., `PET_*`) and `SLURM_*`, `OMPI_*`, `PMIX_*`, `PMI_*`, `TORCHELASTIC_*`. See
  [Upgrade](reference/upgrade.md#required-one-rule-decides-which-variables-are-credentials-and-what-a-child-inherits).

- **A published TunableOp GEMM win replays with its tuned results.** A `vllm_dense_tunableop` KEEP loads through
  `PYTORCH_TUNABLEOP_ENABLED=1`, `PYTORCH_TUNABLEOP_TUNING=0` and `PYTORCH_TUNABLEOP_FILENAME`, not a generated
  `sitecustomize` driven by `HL_TUNABLEOP_MODE` / `HL_TUNABLEOP_FILE`. The results file is published with the Recipe
  like the `AITER_CONFIG_*` tables, and warm replay points the variable at the download, also copied to each
  device-ordinal name (`<name>0.csv` … `<name>7.csv`); publishing used to drop it, so a replay served untuned. A
  variant naming a `PYTORCH_TUNABLEOP_FILENAME` not on disk is refused like an `AITER_CONFIG_*` one.

- **A restarted hosted session no longer warns that its runners never found the compiled-code cache warm when earlier
  results did.** The closing warning `jit cache: ... none of the session's N archived test result(s) found the cache
  warm` now judges every result the session's journal accepted, read from the archived manifests' `jit_cache` block,
  instead of only the results the closing process accepted, so a session whose app restarted no longer warns because
  its last process saw only cold tests. The warning states how many archived results it judged; the contribution count
  it names is still the closing process's.

- **An enablement's SGLang wheel build may take 90 minutes.** Provisioning runs its ROCm probes with a 30-second
  timeout and an SGLang checkout's wheel build with a 90-minute limit, instead of 30 minutes for every command, so a
  wheel build of 30 to 90 minutes no longer fails the provision.

- **A local runner's repository named by a `file://` URL with `%` escapes is bound at the decoded path.** A repository
  such as `file:///data/my%20mirrors/inferencex.git` was bound at `my%20mirrors`, not at `my mirrors`, the directory
  its runner fetches from; both sides now decode the URL the same way.

- **The session profile reads more model configs.** The model summary reads experts per token from
  `num_experts_per_token` (Kimi-K3), `top_k_experts` (Gemma-4) and `moe_topk` as well as `num_experts_per_tok`. See
  [Upgrade](reference/upgrade.md#recommended-session-files-and-messages-that-changed).

- **Codex overrides keep characters past ASCII; inherited attribution headers parse as the clients parse them.** Codex
  `-c` provider overrides carry such characters raw instead of `\u`-escaped (one past the Basic Multilingual Plane was
  an escape TOML refuses). Attribution inherited from `*_CUSTOM_HEADERS` reads no header map from a JSON list and
  skips an empty-named key. See
  [Upgrade](reference/upgrade.md#optional-codex-overrides-and-inherited-attribution-headers).

- **A llama.cpp session builds and serves on an image that installs ROCm as Python packages.** On such an image
  (`vllm/vllm-openai-rocm:v0.34.0-rocm100`, say) there is no `/opt/rocm`: the base build stopped with
  `BuildStoreConfigError ... did not build (infra)`, and with the build fixed every test failed at the server's first
  GEMM (`rocBLAS error: Cannot read .../TensileLibrary.dat`). The build child is now passed the ROCm root variables
  (`ROCM_HOME`, `CUDA_HOME`, `ROCM_PATH`, `HIP_PATH`) where they are set, and a session that builds llama.cpp gives
  its runners `ROCBLAS_TENSILE_LIBPATH` and `HIPBLASLT_TENSILE_LIBPATH` from the image's `_rocm_sdk_libraries` when it
  has them; a session that builds no llama.cpp is left alone.

- **A multi-branch candidate that switches the prefix cache against its parent is refused.** A test whose candidate
  runs with a benchmark-harness flag in effect (`--no-enable-prefix-caching`) that its parent runs without, or the
  reverse, is refused when it is submitted, as `harness_flag_changed` naming the flag, on InferenceX and AgentX
  workloads alike, and nothing launches. Each launch is read over the session's base launch, so a candidate that
  appends `--enable-prefix-caching` over a base launched with the cache off is refused, and one that restates the
  base's flag is not. Before, such a candidate was kept or rejected for the switch rather than its own lever, and a
  kept one carried the flag into the integrated recipe. Specialists see the rule among the known fake gains; compare
  prefix caching on and off across two sessions.

- **A llama.cpp accuracy eval is sized to the context each request slot serves.** A `llama-server` launched with
  `-np`/`--parallel N` serves each request `-c / N` of its context unless the last of `-kvu`/`--kv-unified` and
  `-no-kvu`/`--no-kv-unified` turns the unified KV cache on, capped at `--kv-unified-per-slot` when that is positive.
  The eval's `max_length` and `max_tokens_cap` now follow that per-request context, where they assumed the whole `-c`
  and sent requests the server could not hold; a launch whose per-request context leaves no completion budget is
  refused as `eval_context_too_short`. Launches that differ in `-np`, `-kvu` or `--kv-unified-per-slot` get different
  eval definition digests.

- **A card whose SMI product name is unusable is named from PyTorch, MI300A included.** Where SMI describes a card but
  reports `N/A` or a PCI device id as its product name, the local probe asks PyTorch on the same host for the name
  only (up to 120 seconds), such as `AMD Instinct MI300A` for a gfx942 card with 228 compute units, and keeps SMI's
  architecture, memory and compute units. It keeps the original record when the lookup fails or the candidates
  disagree, and does not start PyTorch when every name is usable. A local `hyperloom run` without `--gpu-type` takes
  the recovered model as its label, so a `--framework custom` session on an MI300A selects `custom_mi300a.sh` when it
  is present; an explicit `--gpu-type` still decides.

- **PRELUDE no longer takes a cross-image Recipe KB champion that changes nothing as replayed.** A champion from
  another image whose patches this session's image refuses, and whose launch sets nothing but the variables those
  patches read, left a launch-only replay equal to the root's launch: PRELUDE recorded it as kept ("its change is
  already on the integration head"), replayed no other lead and opened EXPLORE on the root. The `warm start read`
  decision, the startup brief and `blackboard_replay` now name such a champion `not replayable here under rule pack
  <version>: <code> (<reason>)`, and PRELUDE replays the next lead that has a replay.

- **A multi-branch session in a container given some of a node's cards runs on them without a mask.** The GPU count is
  the GPU nodes of the KFD topology the container can read, numbered from 0 as the ROCm runtime numbers them, where it
  was rocm-smi's or amd-smi's count of every card of the node: such a container was refused with `rocm-smi shows N
  cards, more than the M this machine can open` until `ROCR_VISIBLE_DEVICES` was set. KernelForge's GEMM tuning counts
  the same cards.  - **Installing and GPU checks work on an image without rocm-smi (ROCm 10.1 wheels).** `install.sh`
  runs its torch gate on any host whose kernel lists AMD GPUs and refuses a torch whose `device_count()` raises; it no
  longer reads its caller's stdin, so a heredoc that runs it and then `hyperloom check` runs both. After a shape
  faults, `kernelforge gemm-tune run` checks the GPUs by running work on them (up to 180 s), so the remaining shapes
  still run, and `gpu_check.json` rows are `{"card", "busy", "pids"}`, busy meaning a process holds more than 1 GiB.
  The forge-fusion serving smoke stops with `gpu_busy`, naming the holder, on a card an earlier stage still holds.
  `install_baremetal.sh` ends with `install complete` instead of a Cursor launch prompt.  - **The docker-mode
  container trusts the host's CAs.** The `hyperloom-run` skill's `docker run` mounts the host's CA bundle at
  `/etc/hyperloom/host-ca.pem` and points `SSL_CERT_FILE` and `NODE_EXTRA_CA_CERTS` at it, so a gateway signed by a CA
  the host trusts no longer fails the catalog probe with `CERTIFICATE_VERIFY_FAILED`; recreate a container started
  earlier. `hosted/start.sh` also finds the SLES/openSUSE system bundle (`/etc/ssl/ca-bundle.pem`).

- **The runner's GPU checks read the cards a test runs on.** Where the ROCm runtime numbers the cards differently from
  rocm-smi and amd-smi (MI300X-class boards, which the tools order by PCI address), the pre-test free-card check read
  another card: a free card was refused with `GPU N already holds memory: the card is not free`, or a test started on
  a card another process held. A card's memory is now read through its KFD topology node from the driver's sysfs
  counters, the kernel's process list decides whether it is busy wherever it can be read, and the card, power cap,
  partition mode and ECC counts recorded with a result come from the same cards; `GPU N` in the runner's messages and
  `gpu<N>_vram_used` in `hyperloom check` are ROCm (`ROCR_VISIBLE_DEVICES`) numbers. A reading that cannot be tied to
  a card is not made, and the run says so. **Breaking** for a rule pack of your own (`HYPERLOOM_RULE_PACK`): it is
  refused until it carries the new `amdgpu_vram_counters` entry; copy it from the shipped pack. See
  [Upgrade](reference/upgrade.md#required-a-custom-rule-pack-adds-amdgpu_vram_counters-and-component_layout_custom).

- **Server flags that differ only in case are two flags.** llama.cpp's `-c` (context size) and `-C` (CPU mask), or
  `-cb` and `-Cb`, were keyed as one flag, so a launch that set both kept only the last one and a layer adding `-C`
  evicted the base's `-c`: the round measured a launch nobody asked for. A flag is now keyed as written, with `_` read
  as `-`. A flag written in another case than the engine's (`--Port`, `--Ctx-Size`), or as `--c`, is no longer read as
  the flag it resembles: a round carrying one is refused before its server starts as `flag_unknown`. A base flag a
  point drops is recorded in `args.remove` in the base's spelling (`-ngl`, not `--ngl`).

- **A KernelForge Codex session is refused a kill by name before it runs.** A Codex lane whose benchmark hung could
  run `pkill -f driver.py`, which matched forge-loop's own command line and ended the whole campaign (rc 143, every
  lane aborted, no `result.json`); only a Claude session was refused such a command. A Codex session now runs a
  command guard before every tool call that refuses `pkill`, `killall` and a `kill` fed by `pgrep` or `ps`, naming the
  scoped `python -m kernelforge.utils.session_kill '<pattern>'` to use instead, and what a session left running is
  ended when its turn ends. **Breaking:** the `llm` extra requires `openai-codex` 0.173 or later (was 0.144), a Codex
  session can no longer run a command with a TTY, and a session whose Codex does not trust the guard does not start
  (`Codex would not run the command guard: ...`). See [KernelForge autonomous
  loop](components/kernelforge/how-to/autonomous-loop.md).

- **A cut hosted result download is copied again in the same sandbox before the test is rerun.** The host now makes up
  to 8 copies of a listed file, waiting 2, 4, 8, 16, 30, 30 and 30 s between them, within 15 minutes per file, and
  first extends the measurement sandbox's lifetime to cover that wait; a copy that breaks off mid-stream counts as a
  failed copy, like a short one. Before, a short copy was copied again twice with no wait, and one that broke off
  ended the attempt at once as `result_read_failed`, without its logs; either way the test was rerun on a new sandbox,
  about 2 hours for a large model. A file that still does not arrive whole ends the attempt as
  `result_download_incomplete`, with its logs kept, and the test is rerun on another sandbox as before.

- **A process reap whose first look is slow still kills what it found.** When one look for a sandbox's processes took
  longer than both of the reap's windows (over 10 s on a loaded host), the reap gave up without sending SIGKILL and
  reported those processes as outliving it, so their cards were held in quarantine. A pass after the window now
  signals what it found before anything is named unseen; a tree that keeps forking still ends as unseen.

- **A tensor-parallel test is no longer ended as `foreign_process_on_card` for a sibling rank's context on its card.**
  Each rank of a TP server keeps a small context (about 2 MiB) on its peers' cards, and a look that caught one with a
  queue there counted it as a second holder of that card: a vLLM TP4 MiniMax round was ended this way twice, about 21
  minutes into each test. A holder with no more than 32 MiB on a card is no longer counted on that card when the
  kernel lists the same process with more than that on another of the test's cards; it is counted on that card
  instead, where beside another holder it still crowds it. A small holder whose process holds no more on any other
  card of the test, such as the engine process or a foreign process, is still counted, and before the test starts
  every holder is still foreign.

- **A llama.cpp candidate that turns on `--spec-default` is refused as a context-copying draft, and a granted claim
  lists other branches' work.** `--spec-default` turns on llama.cpp's `ngram-mod` self-speculation, whose n-gram table
  persists across requests. It is now read as that draft, and llama-server's speculative types add up across every
  `--spec-type`, `--spec-default` and `LLAMA_ARG_SPEC_TYPE` instead of the last one winning, so an InferenceX
  candidate that adds either, or an `ngram-*` type beside another type, is refused before it runs as
  `speculative_context_copy_on_synthetic`; one session had merged `--spec-default` at +25.7% that a fresh server per
  prompt measured at no gain. The refusal text now also names the prompt-dataset case. A specialist's granted claim
  now lists, before its notes, the other branches' live claims, tests in flight and measured tests ("Other branches'
  work", newest first, at most 15), so a duplicate can be released or a gain replayed; the notes are cut by whole
  notes, and the retrieval log and the lesson standings count only the notes the reply showed.

- **A DSPARK server's checkpoint prefetch stops once its draft is loaded.** A server launched with
  `--speculative-algorithm DSPARK` loads the target and then one draft on every rank, whatever its block size; the
  prefetch now stops when every rank has logged both loads, and `weight_prefetch.json` says
  `stopped_by=weights_loaded`. Before, it read on until the server was ready, up to hundreds of GB per server after
  the weights were loaded, competing with the loader and with co-located servers for the file system and page cache.
  With `--pp-size` above 1 it still reads until ready.

- **Unexpected errors that were logged and skipped now fail what they happened in.** An unexpected error in a
  multi-branch toolbox's housekeeping after a test, in its tick loop or in a test's task now stops the toolbox: every
  later `submit_test` and `queue_state` raises `ToolboxError` naming it, where before it was logged or swallowed and
  the toolbox went on without ticks. An error that stops the runner's card watch fails the test, so a dead watch
  cannot sign the cards clean. In `kernelforge forge-loop` an unexpected error in the analysis refresh, a lesson or
  the supervisor review ends the run, not only the iteration, and a rewrite-controller task that hits one is marked
  FAILED and ends the schedule. A specialist launched while its brief cannot be rebuilt (the Experience KB
  unreachable, say) is told it reads the brief its branch started with, where it read that brief as current, and the
  specialist launch prompt's version changes with it. A broad handler that keeps going now logs the traceback.

- **A Recipe KB record of a Hugging Face cache snapshot is named after the model, not the snapshot hash.** A `--model`
  that points at `models--<org>--<repo>/snapshots/<hash>` gives the record id the repository name (for example
  `qwen3-14b-fp8`), so sessions on the same model share their records and a warm start finds them; the id carried the
  40-character snapshot hash.

- **A base launch a recipe serves gets the platform switches the default table names when the recipe leaves them
  out.** A fixed-workload server whose InferenceX or framework-cookbook recipe sets no `VLLM_ROCM_USE_AITER` now
  starts with the default table's env for its framework and card (`VLLM_ROCM_USE_AITER=1` for vLLM on gfx942 and
  gfx950) for each name that neither the base, the YAML, `--extra-env` nor the session's launch environment sets; an
  aiter switch is filled only where aiter imports. Such a vLLM baseline ran with aiter off, at about half the
  throughput, and every gain was measured against it. A base from `--reference-script` runs as written, and AgentX
  points are not filled.

## Hyperloom 1.2.1 release

### Release notes

The [1.2.1 release](https://github.com/AMD-AGI/Hyperloom/releases/tag/v1.2.1)
follows 1.2.0. `hyperloom optimize` has no Critic agent any more: Orchestration
is the only LLM role, a proposal is queued without a review, and KEEP or REVERT
is decided by the measurement gate as before. The concurrency sweep leaves the
session: the SWEEP phase becomes CYCLE_END, and the sweep runs after CLOSE on
the InferenceX recipe's own points, on by default for `hyperloom optimize`
(native AgentX included) and, new in this release, for `hyperloom-multibranch`.
A session reads its GPU from the machine, so any AMD GPU runs without being
registered. The release adds llama.cpp as a framework built from its checkout,
multi-node prefill-decode sessions on a cluster handed over as a node list,
AgentX on ATOM, prompt datasets for fixed rounds and an optional checkpoint
prefetch, removes the single-node Ray layer, and moves the validated vLLM stack
to 0.34.0 and the TraceLens pin to `a601b9d`. Sessions started by 1.2.0 cannot
be resumed (`coordinator.db` schema 8 to 9), and several options, environment
variables, report fields and defaults move; see the
[upgrade guide](reference/upgrade.md#upgrading-from-120) for migration steps.

### Added

- **llama.cpp is a serving framework (`--framework llamacpp`).** The session
  builds `llama-server` from the llama.cpp checkout that `--framework-path` (or
  `FRAMEWORK_REPO_PATH`) names, with HIP on for the card's architecture, and
  every round runs that build, the baseline included; the base launch is the
  `llama-server` line of a `--reference-script`, as no recipe source knows
  llama.cpp. A round passes the model directory's one `.gguf` file as
  `--model` and refuses a flag the build's `--help` does not list. A candidate
  that changes the source is compiled before its benchmark and reverted when
  it does not compile, and `python -m
  hyperloom.measure.runner.native.build_check --tree <worktree>` compiles a
  tree without measuring it. A single-branch session keeps its builds under
  `<session dir>/native` and the built server's options in
  `<session dir>/server_options.json`, and specialists are shown the options,
  the directories of the model and draft files, and the server's timing lines.
  `python -m hyperloom.measure.runner.native.knob_tune` (and the multi-branch
  `knob_tune` analysis tool) sweeps a compile-time kernel knob the rule pack
  declares and writes `report.json` and `winning.patch`; the multi-branch MCP
  tool `analysis_result` returns a finished analysis job's record. No profile
  or roofline runs for llama.cpp, and the concurrency sweep skips it
  (`checkout_built_server`). See
  [Run a session on a framework built from its checkout](how-to/framework-from-checkout.md).

- **`hyperloom-multibranch run --framework llamacpp` runs a session on a
  server built from its checkout.** The session needs the checkout
  (`FRAMEWORK_REPO_PATH`) and a build store set up with `python -m
  hyperloom_multibranch.toolbox.build_setup` (`HYPERLOOM_BUILD_STORE`);
  without the store it is refused, naming the `build.env` to source. It runs
  the base build's `llama-server --help` once and writes
  `<session>/MB-toolbox/server_options.json`. Specialists work in a worktree
  of the checkout and are served `option_review`: a test that changes server
  arguments is refused as `options_unreviewed` until its branch has a verdict
  on every option the launch leaves unset, and as `option_set_by_env` when it
  sets the environment variable the server reads an option from. Every branch
  can read the session's baseline tests, and `test_result` and `wait_test`
  answer with `timing_lines`. A merge that only respells an option the
  integration head already sets is skipped.

- **A prefill-decode cluster handed over as a node list is launched and
  restarted by Hyperloom over SSH.** `HYPERLOOM_MN_NODE_LIST` is a JSON node
  list: the framework (`sglang` or `atom`), model, `service_url` and optional
  per-role engine URLs, `mode` (`disaggregated` by default, or `aggregated`),
  the router host and each role's hosts, `gpus_per_node`, SSH access, the KV
  transfer backend, the frontend, the operator's topology and args, and the
  launcher (`direct` over SSH, or `in_place`); an unknown key is refused.
  `hyperloom optimize --nodes N` takes it with `--mn-backend atomesh`,
  `sglangrouter` or `infera`; without `--mn-backend` the node list's frontend
  selects the backend, and `atomesh` or `sglangrouter` without a node list
  exits 2. The session resolves its PD launch once, from InferenceX's
  multi-node entries, else a PD default table shipped with Hyperloom, else the
  session's single-node base for an aggregated cluster, freezes it as
  `pd_launch.json` in the session directory, and restarts the router and every
  engine from it each round, the round's args replacing the same flags per
  role (`--pd-prefill-extra-args`, `--pd-decode-extra-args`). Such a session
  refuses `--server-args` at launch and on resume with exit 2, and a benchmark
  round whose engine died fails with `error_class=mn_engine_lost`. Patch,
  revert, finalize, the GPU probe and the GEAK install reach node-list hosts
  over SSH. The same launch runs outside a session with `python -m
  inference_suite multinode resolve`, `start`, `restart` and `stop`. For the
  `infera` backend, `HYPERLOOM_MN_EXT_ROUTER_IPS` (`infera.router_ips` in a
  topology file) names frontend pods on which each restart starts
  `python3 -m infera.server` unless it already runs.

- **A node-list PD session profiles each engine and analyzes all its nodes in
  one TraceLens run.** A profiling round starts and stops torch profiling on
  every engine into `<round trace root>/<role>`.
  `HYPERLOOM_MN_PD_PROFILE_MODE=steps` records a step window per role
  (`HYPERLOOM_MN_PD_PREFILL_PROFILE_STEPS`, default 8, and
  `HYPERLOOM_MN_PD_DECODE_PROFILE_STEPS`, default 40), opened
  `HYPERLOOM_MN_PROFILE_WARMUP_S` (default 60) into the benchmark once every
  engine of the role reports running requests, or after
  `HYPERLOOM_MN_PROFILE_WARMUP_MAX_S` (default 1800) with a warning; the
  default mode `time` records `HYPERLOOM_MN_PROFILE_WINDOW_S` seconds.
  `HYPERLOOM_MN_PROFILE_WITH_STACK` records Python stacks (default off). A PD
  profile with decode nodes and two or more nodes is analyzed in one
  TraceLens `multi_trace` run, and `last_trace_analyze_by_role` holds one entry
  per node. Each node is gated on its own idle and compute shares, recorded in
  the `pd_node_shares` finding: under `HYPERLOOM_MN_PD_GATE_POLICY=worst`
  (default) one failing node empties the session's kernel candidate list,
  under `per_node` only that node's candidates go. A profile whose trace
  directory is not shared with the engine hosts is skipped with
  `error_class=profile_trace_not_shared` and later automatic profiles stop;
  an aggregated node-list session refuses profile rounds
  (`profile_aggregated_node_list`). `tracelens_analysis` gains
  `--clamp-stream-overlaps`.

- **Multi-branch sessions sweep the chosen commit over the recipe's
  concurrencies, on by default.** After CLOSE, `hyperloom-multibranch run`
  sweeps the root and the commit FINAL chose, when it is not the root and its
  reproduction gained, and writes `MB-reports/conc_sweep_summary.json`,
  `conc_sweep_raw.csv` and the curve; `--no-enable-conc-sweep` turns it off,
  and `hyperloom-multibranch conc-sweep SESSION_DIR` runs it on a closed
  session. The sweep spends GPU time after CLOSE: `--conc-sweep-parallel N`
  (default 2) runs up to N sweep tests at once within `--max-parallel-tests`,
  and a hosted run does not start a sweep test that would end past the grant
  (its points read `skipped_budget`). A campaign spec maps
  `multibranch.conc_sweep` (default on), `multibranch.conc_sweep_concs` and
  `multibranch.conc_sweep_parallel`. A spec with `"flow": "conc_sweep"` sweeps
  the closed multi-branch session `conc_sweep.session_dir` (absolute, under
  `USER_DATA_PATH`) over `conc_sweep.concs` with `conc_sweep.parallel` tests
  at once, optimizes nothing, and ends with `stop_reason`
  `conc_sweep_<status>`.

- **`session_breakdown.json` carries the concurrency sweep and where the base
  launch came from.** Each time the sweep rewrites its report it also writes
  it into the session's breakdown as the top-level `conc_sweep_summary`
  (`MB-reports/session_breakdown.json` for a multi-branch session); the
  breakdown CLOSE sent to Langfuse does not carry it, so read the breakdown
  again after the sweep. `metadata.base_launch` holds the `source`, `image`
  and `topology` of the frozen `base_launch.json` (never its args or env): for
  an InferenceX base, the repository and commit read, the recipe path, the
  variant locator and the sha256 of every file read, and the image with its
  digest. See
  [`session_breakdown.json` integration in Hyperloom](reference/session-breakdown.md).

- **A fixed round can send a prompt dataset.** With `DATASET_PATH` set to an
  absolute JSONL file (each line a `prompt` string or a `turns` list whose
  first turn is sent), every fixed round sends that file's prompts instead of
  InferenceX's random tokens: one streamed chat request to
  `/v1/chat/completions` per prompt at temperature 0, `OSL` as `max_tokens`
  with EOS honored, and token counts from the server's `usage`. Every
  measured round sends the whole file once at every concurrency
  (`--extra-env NUM_PROMPTS=` or a config YAML's own value still overrides
  it). A prompt the server answers with a 4xx status fails the round naming
  its line; a file that cannot be read, or a line with no prompt, fails before
  any server starts. `hyperloom optimize` reads `DATASET_PATH` from the
  environment or `.env`, serves the model's native context, keeps the session
  out of the Recipe KB and the Experience KB, marks
  `metadata.grading.prompt_dataset: true` in `session_breakdown.json`, and
  refuses a `--resume-from` with another `DATASET_PATH` (or none) with exit 2.
  A `hyperloom-multibranch run` session records the file exported when it
  starts and sends it on every leg. A base launch or recipe that sets it is
  refused. AgentX, MLPerf and scriptable rounds do not read it.

- **A measured server and native builds can be kept on separate CPUs.**
  `HYPERLOOM_SERVER_CPUS` (a `taskset -c` list such as `32-63`) pins every
  server a benchmark round starts; `hyperloom optimize` reads it, and a
  `hyperloom-multibranch` session that measures on its own cards hands it to
  each test's runner (hosted sandboxes do not get it). A value that is not a
  CPU list, or names a CPU the server cannot run on, fails every round as
  `config_invalid` before its server starts. `HYPERLOOM_BUILD_CPUS` pins every
  native compile the same way and is recorded as `build_cpus` in the build's
  record. Every native compile now runs at `nice -n 19` whether or not it is
  set, so a build host needs `nice` on `PATH`. With neither set, servers and
  builds run on any CPU, as before. See
  [CPU placement](reference/environment-variables/env-vars-cpu-placement.md).

- **An optional checkpoint prefetch while the server boots.** With
  `HYPERLOOM_WEIGHT_PREFETCH=1` (unset, it is off for every kind of run), the
  process that boots a round's server also reads the model's checkpoint into
  the page cache with 8 sequential streams, so the server's page faults hit
  memory instead of a slow network file system. It reads only a local
  checkpoint directory on a network or FUSE file system, in the loader's
  order, within the cgroup's memory headroom. When a loader drops the
  checkpoint's page cache (SGLang's engram host table does), it waits for the
  drop to end and reads the checkpoint again, at most twice. It stops when the
  server log says every rank ended the weight loads the launch runs, else at
  ready, never fails a round, and writes `weight_prefetch.json` to the run
  directory. A hosted deployment sets the switch in its `measurement`
  template; a local multi-branch session passes it from the environment that
  starts the session. See
  [Checkpoint prefetch](reference/environment-variables/env-vars-checkpoint-prefetch.md).

- **AgentX runs on ATOM.** `HYPERLOOM_AGENTX=1 hyperloom optimize --framework
  atom` now starts: the base comes from InferenceX's ATOM agentic entries, with their forced
  acceptance length (`--spec-decode-acceptance-length`) as the golden layer.
  Before, every AgentX entry point refused ATOM. Entries that offload KV cache
  (`extra-kv-connectors`) are still refused as unported. ATOM's own catalog
  still serves fixed workloads only.

- **An ATOM AgentX baseline with its prefix cache on is kept.** The check that
  refuses a cacheless AgentX baseline took ATOM's cache as off unless the launch
  passed `--enable_prefix_caching`; ATOM caches by default. It now refuses only
  a launch whose argv, as the round's `launch.json` records it, turns the cache
  off: its last prefix-cache switch is `--no-enable_prefix_caching` (either
  spelling).

- **A multi-branch session reads and writes the workspace's Experience KB.**
  With `HYPERLOOM_KB_URL` and `HYPERLOOM_KB_TOKEN` exported (the values
  `hyperloom-setup` writes into `.env`), a session's briefs recall past
  sessions' tests and learnings and its learnings tool their learnings, after
  this session's and the RSI lesson pool's; a claim reads none. CLOSE writes the
  session's tests and learnings there, spooling beside the service's data what
  it does not take. An InferenceX session reads both schemas its tests are
  written under, so a kernel change is recalled too. A loopback service is
  started before the session, outside the session's process tree, and left
  serving; one serving with other settings is not restarted
  (`experience_kb_service ensure --no-restart`). Before, a session read and
  wrote no Experience KB, whatever the environment named.

- **A hosted multi-branch run sets the AgentX window and the server boot
  budget.** The campaign spec's `multibranch` block takes
  `agentx_duration_sec` and `agentx_objective` (for `workload: agentx` only),
  forwarded as `--agentx-duration-sec` and `--agentx-objective`; before, a
  hosted AgentX run always replayed the default 3600 s window. A new
  `--boot-budget-sec` on `hyperloom-multibranch run` (`boot_budget_sec` in the
  spec, at most 21600) is how long, at least, a test's server may take to be
  ready; the round raises the framework's own ready timeout to the budget plus
  3600 s when that is above 10800 s. It only lengthens: a test runs for its
  trace window, if any, plus 1800 s plus that budget when that is longer than
  its default timeout, and the boot limit is the budget when that is longer
  than half the test's timeout. The session manifest records it as
  `settings.workload.boot_budget_sec` (null when unset). Without it nothing
  changes.

- **`MB-manifest.json` records the Claw session that hosts a multi-branch
  session.** The session writes `CLAW_SESSION_ID` as the top-level
  `claw_session_id` when it starts (`null` when unset or blank), so a
  collector can find a running session. Each `run --resume` or `final-only`
  given `CLAW_SESSION_ID` records its own id in the manifest and in
  `session_breakdown.json`; a leg given none keeps the recorded id. Before,
  the id reached only `session_breakdown.json`, at CLOSE.

- **A multi-branch session whose specialists run as another account checks at
  start that the account can reach the session directory.** With
  `HYPERLOOM_SPECIALIST_USER` set, a new session and a local `run --resume`
  run a probe as that account that searches every directory from `/` down to
  `MB-branches`, then writes and reads a file there. A failure stops the
  session before PRELUDE, naming the first directory the account cannot
  search, its owner and mode, and the fix (`chmod o+x <dir>`, or give the
  account that directory's group). Before, every specialist failed with
  `EACCES` on its system prompt once EXPLORE began, after PRELUDE had run.

- **`HYPERLOOM_USER_DATA_PATH` names the data root of a hosted app.** When it
  is set and not empty, `app_bootstrap.sh` exports it as `USER_DATA_PATH`
  before its checks and logs one line naming both values, so a host that
  reserves `USER_DATA_PATH` for the submitting user's directory can keep
  hosted sessions under one shared root. A restarted multi-branch run finds
  its session through `$HYPERLOOM_STATE_DIR/session.json`, so changing the
  value moves only sessions started afterwards.

- **KernelForge has architecture profiles for gfx1201 and gfx1151.** A
  campaign on gfx1201 (RDNA 4, Radeon AI PRO R9700) or gfx1151 (RDNA 3.5,
  Radeon 8060S) gets that architecture's wave32/WMMA prompt note, its hardware
  cards and the RDNA occupancy rule, where it got the Instinct defaults. On
  gfx1201 a profiling request has the Implementer profile itself with
  rocprofv3; gfx1151 profiles with rocprof-compute (3.6.0 or later) and admits
  only the `triton`, `hip` and `hipblaslt` backends. The profile is chosen by
  gfx id or by the stored label `radeon8060s`; name an R9700 as `gfx1201`.

- **forge-loop can score by geometric mean and keeps a campaign's lessons
  across sessions.** `--case-aggregate arithmetic|geometric` (default
  `arithmetic`) selects the mean of per-case speedups that every KEEP,
  in-session gate and report is judged on; the result reports it as
  `case_aggregate`. Every Implementer prompt lists what each past iteration
  measured as worse, and `forge_experiments/insights.md` holds up to 12
  campaign insights that each session updates. A session's `pkill` or
  `killall`, or a `kill` fed by `pgrep` or `ps`, is refused, with the scoped
  command to use instead. The search objective is recorded as
  `CANONICAL_GAIN` (was `IMMEDIATE_CANONICAL_GAIN`).

- **TraceLens' system bottlenecks reach the agents.** A dispatched
  specialist's roofline evidence lists TraceLens' system findings, one line
  each, largest share of GPU time first, points at each fix under
  `## System-Level Optimizations` in `analysis.md`, and says which family of
  settings each finding points at. Orchestration's `profiler_digest` gains a
  `system_findings` block, and `last_trace_analyze` in `state.json` a
  `system_findings` list. Before, a specialist got only the path of
  `analysis.md`.

- **AgentX Orchestration can read a serving reference.** In AgentX
  FRAMEWORK_AGENT prompts the on-demand reference index lists `agentx_serving`
  (`read_reference(name='agentx_serving')`): first-order serving models such
  as the decode step, queueing and caps, prefill interference and the KV
  working set, each with the signal that tests it and SGLang, vLLM and ATOM
  notes. A multi-branch session files HiCache, LMCache, KV offload and KV
  transfer changes under the KV cache family.

- **A warm replay that measured far below its recipe's expected gain is
  flagged.** When an adopted replay measures less than half of the recipe's
  `expected_gain_pct`, `state.json`'s `warm_replay_outcome` carries
  `below_expected_gain: true` and the log warns `warm-replay REPRODUCED below
  the expected gain` with both gains. The replay is still adopted and its
  `status` stays `reproduced`.

### Changed

- **A session started by 1.2.0 is not resumed.** The session database loses
  two tables, a column and a kind of lease row, and nothing migrates a
  database: `--resume-from` and `hyperloom recover` refuse such a session at
  once, naming schema version 8 against this build's 9. Finish in-flight
  sessions before upgrading; see the upgrade guide.

- **The concurrency sweep runs after the session closes, on the recipe's own
  points.** Once CLOSE has run, `hyperloom optimize` sweeps the baseline and
  the optimized launch over the concurrencies of the InferenceX arm the base
  was taken from, with `--conc` among them, rewrites
  `reports/conc_sweep_summary.json` and `conc_sweep_raw.csv` after every point,
  draws `conc_sweep_curve.png` when the sweep ends, and points `final.json` at
  them.
  `hyperloom conc-sweep SESSION_DIR` runs the same sweep on a closed session
  (exit 0 when it settled, 1 otherwise, 2 when another process holds the
  session), and a later run measures only the points still missing.
  `--enable-conc-sweep` is on by default, native AgentX included
  (`--no-enable-conc-sweep` turns it off). Each point launches as the recipe
  launches its own concurrency, with the optimization stacked on top.
  `--conc-sweep-concs C1,C2,...` replaces the recipe's points, and is how a
  base no recipe gave (a cookbook, the default table or a
  `--reference-script`) is swept. The sweep is skipped, with a `skip_reason`
  in the report, for a session with no validated gain (`no_optimization`), no
  points (`no_sweep_points`), more than one node (`multi_node`), the MLPerf
  AgentX backend (`mlperf_backend`), a server built from a checkout
  (`checkout_built_server`), a scriptable workload (`non_serving_workload`) or
  an InferenceX base frozen before it recorded per-concurrency launches
  (`no_source_launches`). The SWEEP phase is renamed CYCLE_END and dispatches
  no sweep; its budget share moves to FRAMEWORK_AGENT (0.40) and KERNEL_AGENT
  (0.50), and `--phase-budget-sweep-pct` and `--conc-sweep-total-budget-sec`
  are removed. Before, the sweep ran inside the session as the SWEEP phase,
  off by default for AgentX and refused for native AgentX, over a default
  ladder (`256,128,64,32,16,8,4,2` for a fixed workload) at the session's own
  launch. See [Upgrade](reference/upgrade.md).

- **Orchestration takes a turn only when something it reads has changed, and
  an idle Coordinator waits instead of spinning.** In every phase,
  Orchestration takes an LLM turn when the phase changes, when a task is
  queued, finishes or is cancelled, when its inbox holds a message other
  than a `lanes_busy` deferral, or once 900 s have passed since its last turn. Before, only KERNEL_AGENT was gated,
  and every other phase paid for a full turn on every tick, most of them
  holds. A tick after which no turn is owed waits on running work for at most
  10 s, ended early by a finishing action or a stop, so with
  `--tick-interval-sec` at its default `0` the loop no longer spins;
  `--tick-interval-sec N` is still a wait after each tick, now also ended
  early when a running action finishes, and the optimizer `SKILL.md`, the
  custom-advanced example and the Slurm in-container template no longer pass
  `--tick-interval-sec 30`. FRAMEWORK_AGENT appends a plateau reading to the
  `framework_agent` event's `ext.plateau` rows in `session_breakdown.json`
  only when it differs from that arm's last reading, where it appended one per
  arm on every tick, so a long session's breakdown no longer grows with its
  tick count and stays small enough for Pulse to accept it.

- **`state.json` keeps one copy of each record. Breaking** for anything that
  read the removed keys: `current_best.optimization_stack` (read the top-level
  `optimization_stack`; `reports/final.json`'s `current_best` loses it too),
  `explore_search.accepted` (read the `explore` rows of `optimization_stack`
  or `explore_search.winners_history`), `rejected_kernel_patches` (read
  `kernel_integrate_attempts.<key>.rejected`), five keys of `enablement` that
  only staged the `trigger` block of the enablement event
  (`observed_accuracy`, `observed_task`, `observed_metric`,
  `eval_definition_digest`, `baseline_eval_evidence`),
  `research_scout_seen_pr_ids`, `params_no_promote_streak`,
  `gain_gated_action_count` and `agent_last_active`.
  `storage/coordinator.db` has no `lane_capacity` table: `research_lane` takes
  its capacity from `--research-lane-capacity` and every other lane admits one
  holder, so editing the table mid-session no longer changes a capacity. In
  the Orchestration prompt the Tick block is `tick=N`, `elapsed=` in the Time
  budget block now counts every run of a resumed session (it counted the
  current process only, beside a `remaining` that counted them all), and the
  session-state block loses `params_no_promote_streak=`,
  `gain_gated_action_count=` and the `accepted=N` count. The
  `#explore_plateau` gap is no longer created; FRAMEWORK discovery no longer
  drops a pull request because a research hint or a specialist's evidence
  cited it; a research-scout task carries no `seen_pr_ids` and lists as
  already proven the explore variants on the stack; the enablement trigger
  reports `observed_accuracy: null`, not `0.0`, when the failed eval scored
  nothing; and a queued task that still holds a row on its own lane is
  dispatched instead of waiting on itself. Two tasks that need the same lane
  still never run together. See [Upgrade](reference/upgrade.md).

- **The session database keeps every event and task.** The Coordinator no
  longer deletes rows from `storage/coordinator.db`. Every maintenance pass
  and every macro-cycle start used to delete all `events` but the newest 5,000
  and the proposals not yet reviewed, and all `succeeded` or `cancelled`
  `tasks` but the 2,000 most recently updated. In a session that wrote more
  than 5,000 events this removed the `delegated_result` rows that
  `--resume-from` replayed an interrupted KEEP from and that
  `reports/final.json` counts, and a deleted task row released its
  idempotency key. `events_pruned` and `tasks_pruned` leave the
  `maintenance tick` log line and the `cycle_soft_restart` observation;
  `event_counts_by_topic` and the highlights of the final report cover the
  newest 10,000 events; `get_inbox` without `since_seq` returns the whole
  session's inbox; `hyperloom session events --all` counts the whole session.
  The database now grows with the session (15.7 MB for one of 17 hours, 3,361
  events and 399 tasks, about 20 MB a day). A session package leaves
  `storage/coordinator.db` out once the file is larger than 64 MB, the ceiling
  its must-ship files share, which the two limits used to keep it under: a
  session of about three days or longer is packaged without its database,
  with `reserved_overflow: true` and `complete: false` in
  `PACKAGE_MANIFEST.json`, and the database stays in the session directory.
  The lane warning for a holder that is not a task now ends `the holder has
  no task row, so nothing can attest it ended`.
  See [Upgrade](reference/upgrade.md).

- **A task's result is kept once, on its task row.** The `delegated_result`
  event that announces a finished task now carries `{task_id, kind, state}`;
  `result` and `error` are read from the task's row in `storage/coordinator.db`
  (`tasks.history[].evidence.outcome`), where the runner writes them before
  the event. The inbox, `get_inbox` and `get_recent_outcomes` print the same
  line from the row, without the `kept=` and `tput=` fields no executor ever
  filled. **Breaking** for anything that parsed the event's payload, the
  `payload` of a `delegated_result` highlight in `reports/final.json` (now the
  three keys, with the summary `kind=... state=...`), or one of these
  `state.json` keys, which are removed: `baseline_attempts`,
  `profile_attempts`, `explore_attempts`, `roofline_attempts`, `last_profile`,
  `last_explore`, `last_roofline`, `explore_search.rejected`,
  `gemm_tuning_attempts`, `warm_history_injected` and `failures`.
  `last_baseline` stays as the record
  of the latest baseline and the decision on it (`anchor_held` included), and
  so do `last_action_failures` and `explore_search.last_round`. Failure
  packets live only in `reports/failures/<failure_id>.json`: `get_failure` and
  `get_variant_failures` read those files, so they reach every packet of the
  session and not only the 30 newest, and a packet that cannot be written is
  an error where it was a debug line. An open bring-up round no longer writes
  a `bringup_round` row to `leases`; `bringup_rounds` is its only record, and
  the in-flight line of the task holding it no longer lists that lane. On
  `--resume-from`, an integrate KEEP whose promotion a crash cut off is
  adopted from the task row and the `pending_integrate` sentinel alone; the
  two searches of the event log for `kept` results are gone, and with them
  the `orphaned_keep*` reports, the `pending_integrate_scan_failed` warning
  and the retry on every start of a KEEP the
  promotion gate had refused. A `--reset-state` no longer adopts the
  discarded state's kept patches again: they stay applied to the framework
  tree with no stack row, so the next baseline is measured with them and the
  recipe has no step for them unless the tree is restored before the reset.
  In `session_breakdown.json`, `outcome.stage_reached` of a PRELUDE session
  with no typed timeline event no longer counts a `profile` task that failed.
  The Shared session state block loses
  `last_profile=`, `last_explore=`, `attempts_history=` and the `rejected=N`
  count, and the Acceptance threshold block lists each measured variant once.
  See [Upgrade](reference/upgrade.md).

- **`propose_action` is removed and `delegate` queues every task.
  Breaking** for an Orchestration prompt passed with `--orch-prompt` and for
  anything that matches on the names below. Orchestration had two intents
  that queue an action; since the Critic was removed both created the same
  task, and a `specialist` sent as a `propose_action` skipped the specialist
  contract and held only `research_lane`, so a bench specialist could start
  beside a serving benchmark. `delegate` is now the only one. A
  `propose_action` is refused in the turn that sends it
  (`unknown intent_type 'propose_action'`), `predicted_gain_pct` is no longer
  a payload field (the catalogue asks for it as `params.predicted_gain_pct`
  on `explore` only; the journal rows of that round, their decision-trace
  rows and the Langfuse score still carry it, a `baseline` or
  `target_analysis` journal row no longer does), and an `idempotency_key`
  Orchestration sends is ignored:
  the Coordinator keys every task by its work
  (`integrate_patch:<specialist_task_id>`, a `baseline` by its six launch
  fields, anything else by its params). A `baseline` delegated again on a
  later tick is therefore answered by the one queued, running or measured
  instead of starting a second bring-up, an identical `specialist` delegate
  is refused while its task is queued or running, and identical work whose
  task ended may be sent five more times in a session. A refused repeat is a
  `policy_denied` observation (`duplicate_idempotency_key_running` or
  `duplicate_idempotency_key`) and a denial row of the phase event; the
  `proposal_materialize_skipped`, `proposal_pruned_advisory` and
  `proposal_rejected` observations and the `submitted` outcome of a proposal
  row are no longer written. The specialist wave (`params.tasks`) is removed
  with its rules `specialist_freeform_wave_too_large` and
  `specialist_freeform_wave_invalid_task`: send one `delegate` per task; a
  `tasks` list beside a `task_description`, or beside a `domain` and a
  `gap_canonical_id`, is not read, and neither is `task_summary`, which the
  prompt's free-form example no longer sends. The
  operator-defined specialist is created by the Coordinator itself, so its
  dispatch row has `dispatch_class` `coordinator` instead of `llm`, it writes
  no `task_queued` event, and a refused admission is a
  `custom_specialist_refused` observation and a log line naming the rule
  instead of a `policy_denied` addressed to Orchestration. The prompt's
  `analysis_md=` line before the first TraceLens snapshot says a `delegate`
  of `roofline` or `profile` is denied, where it said a proposal. See
  [Upgrade](reference/upgrade.md).

- **PolicyGate keeps no copy of the session's resources and is not run a
  second time at dispatch.** The bring-up round rule
  (`enablement_round_in_flight`) and the GPU pool rule
  (`specialist_gpu_request_exceeds_capacity`) are answered from the round
  store and from the pool the dispatcher leases from, when the delegate is
  handled: a round opened during the Orchestration turn refuses that turn's
  `baseline`, and a GPU request is judged at the count the dispatcher will
  lease, so one it could never fund is no longer queued to wait for good. A
  queued `baseline` is still cancelled at dispatch while another task's round
  is open (`policy_enablement_round_in_flight`); no other
  `policy_<rule>` cancellation remains. **Removed denial rules:**
  `specialist_gpu_request_invalid` (`gpu_count: 0` means the default),
  `specialist_gpu_pool_disabled` (an empty pool is
  `specialist_gpu_request_exceeds_capacity`, with a reason that says so),
  `specialist_freeform_description_too_long`, the ceiling of 1000 on
  `max_turns` (a larger value is the turn cap; a non-integer or negative one
  is still denied with `specialist_dispatch_source`) and the five
  `warm_replay_*` rules. The trajectory `intent` event of a delegate refused
  by either resource rule now carries `admitted: true`, because both are
  answered after PolicyGate. Two checks run before the work instead of after
  it: a warm-replay kernel item whose files lie outside the session's framework
  checkout is deferred before it is patched, where 1.2.0 patched it and then
  cancelled the replay with the patch still in the tree; and a specialist
  deliverable whose `integrate_patch` names a path outside the session
  directory is not queued (`specialist_patch_integrate_refused`), where
  1.2.0 queued it and cancelled it at dispatch. `resolved_patch_targets` is
  gone from warm-replay plan entries. See [Upgrade](reference/upgrade.md).

- **The gap ledger holds no row derived from the objective, the failure log
  or the research hints, and a gap has no severity.** `gaps` in `state.json`,
  the `=== Current gaps ===` block, `get_gaps` and a published recipe's
  `remaining_gaps` lose the `<workload>#throughput_below_target`,
  `#baseline_unstable` and `#fail:<action>:<error_class>[:<variant>]` rows,
  which the Coordinator re-derived after every baseline, explore round and
  specialist round, and the `gap.research_hint.*` rows it upserted after
  every specialist round that returned findings. The same facts stay in the
  prompt as `target_gap_pct=`, `baseline_failure_streak=`,
  `last_action_failures=` and the `=== Specialist findings ===` block.
  **Breaking** for a specialist delegate that cited one of those rows and
  named no domain: it took the row's domain, symptom and recent attempts,
  and now has to name `domain` or `tags` itself. A gap id is still required
  and any non-empty id is still accepted. The rows that remain carry no
  `severity`, which was `medium` on every one of them: gap rows read
  `[<layer>]`, untested-proposal rows `[<domain>]`, and the untested
  proposals are ordered predictor rows first, then the most recent
  specialist round first, where 1.2.0 put a round that cited a
  higher-severity gap ahead and a round whose gap id the ledger did not hold
  last. The operator-defined specialist is sent at the least-attempted gap,
  and a recipe's `what_worked` row no longer takes a research hint's
  `source`. Two defects go with it: a variant that failed before it measured
  anything is no longer published into the recipe's `what_failed` as
  `reverted` (it stays there under its action and error class), and a
  research scout that returns more than 50 hints no longer pushes the gaps
  that carry explore and specialist outcomes off the 50-row ledger. See
  [Upgrade](reference/upgrade.md).

- **The Coordinator stops writing bus rows for its own agent to read
  back.** The `backend_error`,
  `backend_unhealthy` and `reactor_exception` observations, the
  `phase_transition` event and the `baseline_not_promoted` event are no
  longer written to `storage/coordinator.db`. Each restated something the
  Coordinator already held, as an inbox line that admitted a turn of the one
  agent, and the first three told it that its own call had failed. A
  failed call is read from the `failed` `llm.call` rows of
  `reports/trace/trajectory/*.jsonl` (`error_message`) and, for a provider
  failure, the `status=error` rows of `reports/trace/llm_calls.jsonl`; the
  retry back-off and the `backend_unhealthy` stop after an hour are
  unchanged. The `entered` line of the `=== Phase ===` block carries
  `reason=<reason>` of the transition, and the session-state block carries a
  failed baseline as before. A task the previous process left running is
  charged its failure at the start of the tick, so the first turn after a
  restart already reads it. `INFERENCE_OPTIMIZER_BACKEND_ERROR_STREAK_THRESHOLD`
  is no longer read. A `send_message` is always stored under the topic
  `observation` with the topic it named in its payload, so a message can no
  longer be read back as a `delegated_result` or a `response`; the bus has no
  `decision` topic, and `event_counts_by_topic` and `highlights` in
  `reports/final.json` follow. Inbox lines no longer print `msg_id=`. See
  [Upgrade](reference/upgrade.md).

- **The Claude backend decides an `emit_intent` call once, and a gateway
  that serializes tool inputs to strings is not supported.** **Breaking** for
  a deployment whose gateway delivers the `emit_intent` input, or its
  `payload`, as a JSON string to Orchestration on the Claude backend: every
  such call is answered with an error naming the shape, no intent is routed,
  and the session stops with `stop_reason=backend_unhealthy` after 50 turns
  in a row without an intent (a `no_intent_streak` observation), with no
  action recorded as failed. Use a gateway that passes tool inputs as JSON
  objects, or `INFERENCE_OPTIMIZER_AGENT_BACKEND=codex` or `=deepseek`.
  **Fixed:** a call the tool answered with an error is no longer routed.
  The tool's handler keeps the intent it validated, and those intents are
  what the Coordinator routes after the turn; 1.2.0 read the intents a second
  time out of the message stream, so a string input, a string `payload` and
  an input with an extra top-level key were refused and routed anyway, and
  the intent the model then sent again ran twice. The tool's server is built
  per attempt, so a fault in building it fails the turn as a provider call
  does instead of the launch. See [Upgrade](reference/upgrade.md).

- **A dropped escalate hint is no longer reported back, and `skip_to_sweep`
  is the Coordinator's alone.** `state.json` drops
  `last_discarded_escalate_hint` and `last_discarded_escalate_hint_ts`, and
  the Orchestration prompt has no `=== Discarded escalation hint (advisory)
  ===` section. The section asked Orchestration to send again a hint a phase
  transition had dropped; the session had left the phase by then, so the
  re-sent `skip_to_kernel` was denied, and the section also reported the
  Coordinator's own `skip_to_sweep` as Orchestration's. A phase transition
  still clears a pending hint. `escalate_strategy_change` with
  `next_action_hint='skip_to_sweep'` from Orchestration is now denied
  (`escalate_hint_not_in_vocab`): it was accepted in every phase and ended
  FRAMEWORK_AGENT with no round run. The prompt offered only `skip_to_kernel`,
  which is unchanged, as is the `skip_to_sweep` the Coordinator sets at the
  end of a custom-specialist-only cycle. See [Upgrade](reference/upgrade.md).

- **A malformed timeout or retry variable stops the launch, and intents are
  no longer refused for their shape.** **Breaking:**
  `INFERENCE_OPTIMIZER_CLAUDE_CALL_TIMEOUT_SEC`,
  `INFERENCE_OPTIMIZER_CLAUDE_TURN_TIMEOUT_SEC`,
  `INFERENCE_OPTIMIZER_CODEX_CALL_TIMEOUT_SEC` and
  `INFERENCE_OPTIMIZER_DEEPSEEK_CALL_TIMEOUT_SEC` must be a positive finite
  number, and the five `INFERENCE_OPTIMIZER_LLM_RETRY_*` variables a
  non-negative finite one; anything else ends `hyperloom optimize` at
  start-up with an `EnvValueError` naming the variable, where it used to log
  a warning and run on the default. The denial rules `prune_scope` and
  `extend_lease_task_not_live` are gone, `payload` no longer fires for
  `send_message`, and `execution_order` no longer fires for an action (it
  still does for a kernel request before a baseline). A `send_message` with a
  blank topic is stored as an observation, and one whose `to` names nobody is
  broadcast or addressed as written. A `prune_branch` with an unknown scope
  only cancels the family's queued tasks. An `extend_lease` for a task that
  is not running is an `extend_lease_rejected` observation, and one for a
  task that started during the Orchestration turn is granted instead of
  refused. `explore`, `integrate` and `report` before a baseline are still
  refused, by the phase (`phase_incompatible`). The `stale_stack_revalidation`
  and `current_best_drift` observations are no longer sent; a stale stack
  revalidation is still discarded. The Claude backend keeps every
  `emit_intent` call of a turn that was answered `ok` and no longer drops a
  repeated one that arrived in Claude Code's `__unparsedToolInput` wrapper. See
  [Upgrade](reference/upgrade.md).

- **Orchestration sees a policy denial once, in its inbox, and two denial
  rules are folded into `phase_incompatible`.** `state.json` no longer
  carries `policy_denial_history` or `policy_denial_streak`, the Orchestration
  prompt no longer repeats the newest six denials in a
  `=== Recent policy denials ===` block on every turn, and the `why_denied`
  context tool is removed: a denial reaches the next turn as a
  `policy_denied` event in the inbox, with its rule, hint and reason, and
  stays a `denials` row of the phase event in `session_breakdown.json` and a
  `PolicyGate denied intent` log warning. A delegated Coordinator-managed
  action (`roofline`, `profile`, `replay_warm_recipe`, `targeted_build`,
  `kernel_agent`) or a tool name sent as an action is denied with
  `rule=phase_incompatible` and a hint listing what the phase offers, where
  the rules were `coordinator_managed_action` and `tool_whitelist_role`.
  See [Upgrade](reference/upgrade.md).

- **A specialist dispatch must name its gap, and the cycle directive shows
  no computed focus.** A `delegate` of `specialist` with a domain or tags and
  no `params.gap_canonical_id` is denied (`policy_denied`, rule
  `specialist_dispatch_source`). Before, PolicyGate silently bound it to a gap
  whose hidden domain hint matched the domain, so the task recorded a gap
  Orchestration never chose. `params.gap` is no longer read as an alias of
  `gap_canonical_id`. The `## CYCLE DIRECTIVE` section of the Orchestration
  prompt loses its "Deterministic focus" lines and shows the directive
  Orchestration wrote, or the default arc. `state.json` drops
  `cycle_strategy_log`, and `bottleneck_shift` loses `from_domain` and
  `to_domain`.

- **The Coordinator no longer dispatches a specialist for a stalled domain.**
  In FRAMEWORK_AGENT, Orchestration alone chooses which domain gets a
  specialist. Before, once a knowledge domain had gone 8 specialist rounds
  without a dispatch or 12 without a KEEP, the Coordinator sent a domain
  specialist on its own. A session no longer has `forced-stalled-*` tasks or
  `stalled-domain force:` log lines, and `state.json` drops
  `rounds_since_last_specialist` and `rounds_since_last_keep`. The research
  scout, static recon, candidate discovery and the operator-defined
  specialist are still dispatched by the Coordinator.

- **Explore alone benches a FRAMEWORK round's server-arg and env proposals,
  and a kernel KEEP is no longer judged by grepping the server log.** A
  FRAMEWORK authoring round that returns only server-arg or env proposals
  starts no `integrate_patch`; its progress row ends `handed_to_explore` and
  its proposals join the automatic bench queue, which skips a change the
  session's explore ledger already holds. Before, the same proposal could be
  measured by both lanes, or never: one negative accuracy delta for a config
  in the framework KB's `lessons.jsonl`, from any earlier session or
  workload, skipped it for good. That ledger is no longer written or read. A
  kernel KEEP is no longer downgraded to `NEEDS_REVIEW`
  (`source_not_confirmed_imported`) because the patched module's name is
  missing from `server.log`; instead the round's `launch.json` records
  `framework.import_roots` (where the serving interpreter imports the
  framework, `aiter`, `aiter_meta` and `sgl_kernel` from), and a kernel
  integration that wrote `.py` files into a copy the server does not import
  is reverted as `patch_outside_served_roots`, naming the files.
  `INFERENCE_OPTIMIZER_FA_KB_PATH`, `HL_HONEST_E2E`,
  `HL_CONFIRM_SOURCE_IMPORTED` and `HL_CONFIRM_SOURCE_IMPORTED_STRICT` are no
  longer read. See [Upgrade](reference/upgrade.md).

- **The throughput specialists no longer carry hand-written flag priors.**
  The system prompts of the serving, kernel_switch, comm, compiler and system
  specialists of `hyperloom optimize` lose their "Domain focus" block of files
  to read, flags to try and past REVERTs, which was written for MI300X and
  partly stale. With no KB context, warm-start recipe, lessons or research
  hints, the user prompt shows `(none)` instead of a `COLD-START MODE`
  directive that sent the specialist back to those flags. Every specialist
  that proposes flags is told to take them from the installed framework's
  launch help or source, not to invent them.

- **A server that dies at start names its cause, and explore stops
  relaunching a change the framework refused.** The explore ledger line, the
  inbox failure line and the `baseline_failed` root cause show the first
  fault line of the log, such as `ValueError: Unquantized MoE backend ...`,
  instead of `RuntimeError: Engine core initialization failed. See root cause
  above`. When a variant's server dies at start on a configuration refusal
  (`ValueError`, `NotImplementedError`, `AssertionError`, `TypeError` or
  `ValidationError`; not out of memory, capacity, a host fault or a code
  change), every later variant of the session and workload that carries that
  whole change is skipped as `known_dead_change`, naming the dead variant, its
  round and its cause, unless the stack already runs the change. A grid made
  only of such variants is denied as `explore_grid_already_covered`. vLLM's
  `... is larger than the maximum number of tokens that can be stored in KV
  cache` is now read as `engine_capacity`, like its older KV-cache wording,
  and a multi-branch test that hits it ends at once as the candidate's
  failure instead of being rerun as unclear.

- **The model gate no longer refuses a model by name; the framework decides
  whether it can serve it.** Before any server starts, `hyperloom optimize`
  still refuses what is wrong with its input: a Diffusers pipeline, a corrupt
  `config.json`, an adapter without base weights, a vocabulary larger than
  the weights, no tokenizer files, GGUF-only or MLX weights, the
  quantization-format and dual-chunk attention checks, a context window below
  ISL + OSL, and a checkpoint that is not a text-generation model. It no
  longer refuses model types from hand-kept lists (for example
  `deepseek_v32`, `minimax_m1`, `glm4_moe_lite`, `mimo_v2_flash`) or six
  predicted framework crashes. Such a model now boots, and a framework that
  cannot serve it fails the baseline with its own error, which the enablement
  lane receives where it is on. A multimodal config with a text decoder
  (Llava, Gemma3 or Mistral3 with a `text_config`) now runs degraded on the
  text path. Before, these models were refused in seconds with
  `model_config_incompatible` or `unsupported_model_arch`, whatever the
  installed framework could do. See [Upgrade](reference/upgrade.md).

- **The enablement specialist alone picks an upstream pull request.** The
  Coordinator no longer searches GitHub and the PR monitor before an
  enablement dispatch, so the specialist's prompt has no `CANDIDATE BRIDGING
  PRs / REFS` list, and `integrate_patch` no longer applies an upstream diff
  the specialist did not write: source localization (Rung 4) is gone, a
  merged-PR backport is Rung 2, and no `localization/` directory is written.
  An auto-escalated targeted build builds the kept stack's ref, or names
  none; it never builds a keyword-picked PR. In `session_breakdown.json` the
  enablement attempt rows lose `candidate_refs` and `localization_manifest`,
  and `stack_action` loses `kind`; `state.json` loses
  `enablement.candidate_refs` and `enablement.localization_manifest`.

- **A re-baseline and a baseline launch exactly the args they were given.**
  On vLLM, a kernel, fusion or GEMM integrate re-baseline starts with the
  session's own `--gpu-memory-utilization`. Before, unless the request named
  the flag, it appended `--gpu-memory-utilization 0.9`: the patch was
  measured against a reference run at another value, and a KEEP could carry
  the flag into `current_best` and the recipe. `HL_INTEGRATE_VRAM_GUARD` and
  `HL_INTEGRATE_VRAM_UTIL_CAP` are no longer read. A baseline, warm replay,
  profile or kernel integrate whose server dies because the pinned
  `--moe-runner-backend` has no runner for the checkpoint now fails with that
  error; before, it was silently relaunched without the flag and that launch
  was reported. See [Upgrade](reference/upgrade.md).

- **A stock baseline whose measured round falls more than 25% below its
  warm-up keeps the warm-up as its anchor.** The baseline still succeeds, and
  the higher warm-up throughput becomes the denominator of every later gain.
  The result carries the warning `baseline_downward_drift_anchor`,
  `warmup_round_tput` and `measure_round_rejected`, and both rounds' artifacts
  are kept. Before, the measured round was always the anchor, so a collapsed
  round inflated every later gain. Candidate A/B baselines exempt from the
  quality reference, and actions that are not baselines, keep their measured
  round.

- **`hyperloom optimize --help` lists `--extra-env`.** The flag shows as
  `--extra-env NAME=VALUE`, pinned into every round's benchmark environment
  and repeatable. Before, it worked but was hidden from `--help`. How a pin
  is parsed, merged over the default launch table and recorded is unchanged.

- **`tracelens_analysis` requires `--workspace-path`.**
  `python -m hyperloom.orchestrator.trace_analysis.tracelens_analysis` without
  it exits 2. Before, it wrote under `$USER_DATA_PATH`, else
  `$WORKSPACE_PATH`, else the workspace root. Optimizer sessions always pass
  the flag and are unchanged. See [Upgrade](reference/upgrade.md).

- **SGLang is given the run's `MAX_MODEL_LEN`, and a multi-branch InferenceX
  session settles one.** A `MAX_MODEL_LEN` the run states, set by the operator
  or settled by `hyperloom optimize`, is now SGLang's `--context-length`,
  clamped to the model's native window, where it was only a ceiling on the
  larger of ISL+OSL+2048 and 8192. A fixed-length `hyperloom optimize` run
  with ISL+OSL above 4096 gets ISL+OSL+4096 (8192/1024: 11264 to 13312, the
  `--max-model-len` vLLM was already given), and an explicit `MAX_MODEL_LEN`
  above the old cap is served up to the native window (1024/1024 with
  `MAX_MODEL_LEN=131072` on a model of 32768 positions: 8192 to 32768).
  `hyperloom-multibranch run --workload inferencex` now settles the context as
  optimize does and exports it to every test, where every test took the
  benchmark configuration's 8192: an 8k/1k session no longer needs
  `MAX_MODEL_LEN` set by hand; a session with `DATASET_PATH` serves the
  model's native window; a session with ISL+OSL below 4096 serves less
  (1024/1024: 6144, with a 2048-token completion budget for its accuracy
  evaluation instead of 4096); and on ATOM the settled value replaces
  `baseline_atom.yaml`'s 4096. A session resumed from a manifest an earlier
  build wrote keeps the 8192.

- **Files outside a round's run directory are no longer copied into it.**
  After an explore, integrate, rebench, concurrency-sweep or multi-branch
  round, Hyperloom copied any `server.log`, `gpu_metrics.csv`,
  `profile_*.trace.json.gz`, `inferencex_result*.json` or `results*.json`
  written during the round at the top of `/workspace`, `$INFERENCEX_PATH` and
  `$RESULT_DIR` into the round's run directory, where it could replace the
  round's own server log or be read as its accuracy result. A round on
  InferenceSuite writes all of these inside its run directory, so the copy is
  removed, with `INFERENCE_OPTIMIZER_LEAK_ROOTS` and the
  `harvested_leaked_artifact:<path>` warning. See
  [Upgrade](reference/upgrade.md).

- **A session reads its GPU from the machine; no board table is kept.** Every
  start and resume reads the visible cards and prints the one it runs on (`GPU
  card        : AMD Instinct MI325X (gfx942, 304 CUs, 262128 MiB, 2100 MHz)`).
  Its arch, compute units, memory, bandwidth and top engine clock replace the
  per-board rows, so a card needs no registration. The session asks `amd-smi
  static --json` first, then `rocm-smi`, then torch's device properties
  (`gcnArchName`); the last two give only the name, arch and memory, so such a
  card has no vendor peak or AITER CSV check. A multi-node
  run asks a remote node the same way. Child processes read the card from
  `HYPERLOOM_GPU_CARD` and the manifest archives it as `gpu_card`. A host none
  of the three can describe prints `GPU card        : none read (<reasons>)`
  and runs without arch-specific launch rows or gates. When the visible cards
  are not one kind (arch, compute units, memory) the launch warns, listing each
  kind, and takes the first; a device mask may name cards by ROCm number or
  UUID.

- **`--gpu-type` accepts any name; the card's own name still wins.** The GPU
  type is the label results, recipes and KB rows are filed under. It is the
  model designation in the card's market name (`AMD Instinct MI355X` is
  `mi355x`; `MI300XL` and `R9700S` are labels of their own), and it overrides a
  given name that differs, with a `WARN` naming both, as the detected board
  did. `--gpu-type`, then `TARGET_GPU_TYPE`, then `GPU_TYPE`, name the GPU when
  the driver gives the card no model name or no card was read, and any name is
  accepted there (the closed list of ten boards is gone); with none of them an
  unnamed card is filed under its arch. A session with neither a card nor a
  name exits 2 asking for `--gpu-type`. No framework is refused at launch as
  not validated on a Radeon board (R9700, R9600D, W7900, W7900D).

- **A recipe serves only the board it names.** InferenceX points, SGLang
  cookbook cells and headings, and ATOM catalog runners and headings match the
  session's GPU type by name. Boards sharing an arch and memory size no longer
  borrow each other's recipes: an MI355X session no longer takes ATOM catalog
  entries tuned on `mi350x`, nor MI350X and MI308X sessions the InferenceX
  entries of MI355X and MI300X; they fall through to the next source or the
  default table. A frozen `base_launch.json` serves another board only when
  both queries record the same `gfx` and `memory_mib` (new query fields,
  outside the digest), so one frozen by an earlier release serves its own board
  only. To borrow another board's launch, pass it as `--reference-script`.

- **The default table is keyed by the card's arch and has a fallback row per
  framework** (`--trust-remote-code` only). An arch without a tuned row, or a
  session without a card, runs the fallback with a warning (`the default table
  has no sglang launch tuned for gfx1201, so its fallback launch runs it`)
  instead of exiting with `it has no sglang row for r9700 (gfx1201)`.

- **Arch-dependent behavior follows the card's arch, not the board name.**
  ENABLEMENT attempts targeted builds on every arch (Radeon boards were
  refused). `mxfp4` schemes run on any gfx950 card, so an MI350X can use them.
  `SGLANG_USE_AITER_FP8_PER_TOKEN` is injected on any gfx942 card. The AITER
  model-config check compares CSV rows with the card's arch and compute units,
  and is skipped without a card. KernelForge GEMM tuning is given the card's
  arch (`auto` without one) instead of the GPU type. The GEAK handoff no longer
  writes `expected_target` and `expected_gfx`. Compute partitions are sized by
  what `amd-smi` reports for the partitioned GPU, never by a board table; where
  it reports no compute units a declared `--compute-partition-mode` is refused.

- **Roofline peaks and bandwidth come from the card and TraceLens.** Bandwidth
  is the driver's `vram.max_bandwidth` (6144 GB/s on an MI325X, was 6000). The
  compute peak is the measured `max_achievable_tflops` in TraceLens'
  `<LABEL>.json` when the checkout has one, else the card's vendor peak
  (compute units × top engine clock × the arch's rate); before, only MI300X and
  MI325X had measured peaks. A card that reports no bandwidth, which includes
  the Radeon boards, has no analytic ceiling, where the board table gave one;
  the roofline TraceLens computes from a profile is unaffected. On Radeon the
  driver's top clock level is below the boost clock AMD's published peak uses,
  so the vendor peak computed there is 19% to 30% under the published figure.
  `hyperloom conc-sweep` run on its own reads the card the session archived in
  its manifest, else the machine's. **Upgrade note:** in a `TRACELENS_ROOT`
  checkout you maintain, delete any `<LABEL>.json` an earlier Hyperloom wrote
  with vendor peaks; it is now read as measured.

- **Nothing defaults to MI355X.** `tracelens_analysis --target-platform` is
  required, and a trace analysis with no GPU type fails with
  `gpu_label_missing`. A custom workload no longer looks for `custom_mi355x.sh`
  when nothing names the machine. `MLPERF_AGENTIC_HARDWARE` defaults to the
  session's GPU type. An InferaSim projection with no GPU to price is refused,
  and its HBM capacity defaults to the card's memory.

- **Recipe KB borrows across GPU types only between rows that record the same
  `gfx_arch`** and topology suffix, locally and remotely. Rows written before
  this release match only their own GPU type until a session on it writes them
  again. Remote searches no longer send `hardware_in`.

- **The hosted runner checks the card by its facts.** A measurement sheet's
  `hardware` gains `card` (null when the session read none). The runner
  compares each visible GPU's arch, compute units and memory with it, instead
  of matching the GPU type against a device-id table and the market name.
  **Upgrade note:** a runner from an earlier release refuses the new sheets
  with `spec.hardware: unknown key 'card'`; move the app and its runners
  together.

- **Multi-branch sessions take any `--gpu-type` and read their card**: locally
  from the machine, hosted from the recording of `amd-smi static --json` that
  `HYPERLOOM_RUNNER_GPU_CARD` names on the app host. The session is filed under
  the `--gpu-type` it is given and warns when the card names itself otherwise;
  the list of four boards (`mi300x`, `mi325x`, `mi350x`, `mi355x`) is gone. The session stops before any test when the
  variable is unset or the recording describes no one kind of card. The
  roofline and TraceLens tools default to the session's GPU type. **Upgrade
  note:** set `HYPERLOOM_RUNNER_GPU_CARD` on every hosted app host before
  upgrading.

- **KernelForge maps only gfx ids and its four stored labels** (`mi300x`,
  `mi355x`, `w7900`, `radeon8060s`) to an arch: pass `gfx942` or `gfx1201` for
  an MI308X, MI325X or R9700. Any other name keeps its own spelling as a KB
  key.

- **The bare-metal installer prints the GPU as `amd-smi` reports it** (`GPU:
  AMD Instinct MI325X (gfx942)`) and no longer warns `GPU arch <gfx> untested
  (supported: gfx942/gfx950)`.

- **The validated vLLM stack is 0.34.0.** The recommended image is
  `vllm/vllm-openai-rocm:v0.34.0-rocm100` (docs, examples, `models.tsv` and
  the installer hint), and a bare-metal install defaults to
  `VLLM_VERSION=0.34.0`, with `VLLM_SOURCE_REF` at the `v0.34.0` release
  commit. vLLM 0.34.0 publishes only a ROCm 10 wheel, so on a ROCm 7.2.x host
  the wheel route now stops before any change when the index has no such
  release, instead of failing after the venv is created. Upgrade note: move
  from `v0.33.0-rocm100` to `v0.34.0-rocm100`; on a ROCm 7.2.x bare-metal
  host use Docker, a ROCm 10 host, or
  `VLLM_VERSION=0.33.0 VLLM_ROCM_VARIANT=rocm72`.

- **The runner names an ATOM server's model.** An ATOM round now passes
  `--served-model-name`, as SGLang and vLLM rounds do, so ATOM needs v0.1.6 or
  later: an older server is refused before launch as `flag_unknown`. A layer or
  a frozen ATOM base whose own args set `--served-model-name` is refused as
  setting a runner-owned flag; for a frozen base, start a new session.

- **An ATOM profile round waits 600 s for its trace.** It sets
  `ATOM_PROFILER_TIMEOUT` to the 600 s the round waits on `/stop_profile`, so a long capture is not cut off at ATOM's 300 s
  default. An annotated ATOM AgentX capture turns on ATOM's own light knobs
  (`ATOM_ENABLE_DETAILED_ANNOTATION`, `ATOM_PROFILER_RECORD_SHAPES`) instead of
  SGLang's (v0.1.6 records no tensor shapes). Unless the point sets
  `capture_timeout_seconds`, it records 30 s rather than 300 s: ATOM's profiler
  takes no step bound, and a long capture slows the replay it runs inside.

- **The DeepSeek Harness reaches the gateway through the `llm-pi-ai` route.**
  The `deepseek-official` adapter rejected the `redacted_thinking` blocks a
  gateway returns with `UNSUPPORTED_CONTENT`; the `anthropic-messages` route
  keeps and replays them. With `HYPERLOOM_DSH_MAX_TOKENS` unset, a request's
  output cap is now 128000, the `llm-pi-ai` default; it was 256000. The
  harness speaks Anthropic Messages to the gateway: it drops a trailing `/v1`
  from `OPENAI_BASE_URL` and posts to `<root>/v1/messages`, so a gateway that
  answers only the OpenAI protocol no longer works. See
  [Upgrade](reference/upgrade.md).

- **The installer provides bubblewrap, and a Codex run with no working sandbox
  stops at preflight.** When `bwrap` is missing, `install.sh` installs
  `bubblewrap` with apt; the step never stops the install, and a host without
  `apt-get`, root or a mirror only warns. When the orchestration backend is
  Codex and its sandbox mode is not `bypass`, a host that cannot create the
  sandbox now ends `hyperloom optimize` with exit 2 before model resolution,
  naming the fixes: install bubblewrap, run the container with `--cap-add
  SYS_ADMIN --security-opt apparmor=unconfined`, or set
  `HYPERLOOM_CODEX_SANDBOX_MODE=bypass`. Before, the run started and every
  orchestration turn failed. On a local host where the installer now
  provides `bwrap`, specialists run in the bubblewrap sandbox that 1.2.0
  already used wherever `bwrap` works. `--resume-from` now applies the
  session's recorded `--server-args` and `--extra-env` before preflight. See
  [Upgrade](reference/upgrade.md).

- **TraceLens is pinned at `a601b9d` (1.2.0 pinned `bda57c6`).** Rooflines
  count FLOPs for elementwise, reduction, normalization and gated-activation
  ops from one table, so ops such as `exp`, `div`, `silu`, `softmax` and
  `RMSNorm` are no longer undercounted, and model DeepSeek-V4's MXFP4 indexer
  logits and compress-attention kernels and SGLang's split hyperconnection
  combine. Kernel times and launch counts are unchanged. On a GPU that Origami
  does not model (anything but gfx942 and gfx950), TraceLens skips Origami
  with one message instead of failing every projection. The arch
  microbenchmark measures RDNA boards by one protocol and, on a Radeon 8060S,
  finishes inside its time cap without resetting the GPU.

- **forge-loop runs every round as lanes and has no planning stage.** Every
  iteration is one round: one lane per focus the Analysis Agent divides its
  evidence into (at most `--lanes`, and one lane with no focus when it divides
  nothing or `--lanes` is 1), each lane a self-directed Implementer session,
  then one candidate measured on the canonical tree. A round's only lane works
  in the workspace itself; lanes that run side by side each work in their own
  copy of it. When several lanes changed the kernel, an Implementer session on
  the canonical tree merges them, starting from the lane that scored best. The
  lanes of such a round share the campaign's GPU through a queue: a lane's
  commands reach the device through `forge_device.py` in its copy and wait
  their turn, and its stop check waits in the same queue. `--lanes` above 1 is
  refused on a workspace whose repository is selected through `GIT_DIR` or
  `GIT_WORK_TREE`, which a copy cannot carry. A lane that runs beside others
  may stop on a correct candidate that is no faster overall; a round's only
  lane still has to beat the current best. The search turns to a different mechanism after
  one round without a new best and is reviewed after two, at every `--lanes`.
  **Breaking:** the dispatch, specialist, synthesis and Plan Critic sessions,
  the per-iteration lane queue and the stacking of archived candidates are
  removed, with `--merge-stacking`, `--specialist-probe` and
  `--specialist-probe-{max,budget-sec,scratch-root}`; passing one of these
  options is an error. The `FORGE_SPECIALIST_PROBE*` variables are no longer
  read: one that is still set is ignored, and the run starts normally. A
  campaign created before this change is not resumed: its `run_state.json` carries
  fields the loader rejects. `kernelforge export-runs` no longer emits
  `plan_file`, `plan` from a plan file or `analysis_report`, and writes one
  unit per round at every `--lanes`. The `kernelforge-run-v1` declaration and
  the `kernelforge-v1` mapping drop `rationale.plan`, `rationale.plan_file`,
  `reflection.analysis_report` and the decision label `ORCHESTRATION_ERROR`,
  so Experiences collected from here on carry a new `schema_ref`; those
  already in a KB keep theirs.

- **A forge-loop driver needs no `--profile-run` mode.** Preflight judges a
  driver on its correctness and benchmark modes and graph timing alone, so a
  driver without a profiling mode is no longer handed to the task-preparation
  agent. With profiling on, the Implementer and the Analysis Agent choose the
  command to profile. `rocpc_profile.py --driver` is removed: run
  `rocpc_profile.py [--roofline] [--kernel INDEX] -- <command ...>` from the
  output directory with absolute paths. `FORGE_PREFLIGHT_PROFILE_TIMEOUT` is
  no longer read. See [Upgrade](reference/upgrade.md).

- **A GEAK candidate is promoted only on an InferenceSuite measurement.** A
  candidate that its InferenceSuite rebench could not launch, or did not
  confirm, is no longer replayed through GEAK's own harness and promoted on
  that harness's number. Before, such a replay could write a GEAK-harness
  throughput over an InferenceSuite `current_best` and into the validated
  gain. The rebench now decides: `no_material` when the candidate launches
  nothing beyond `current_best`, `failed` (measured again on the next KERNEL
  entry) when the round returned no measurement, `no_promote` when it
  reverted or did not confirm the candidate, and `validated` when it did.
  Sessions no longer write the `runs/integrate/revalidate_geak*/`
  directories, the `geak_pending` statuses `rebench_declined` and
  `overlay_unloadable`, or the decision reason `geak_same_harness_geak`.
  `SWEEP_VARIANT_TIMEOUT_SEC` is no longer read. See
  [Upgrade](reference/upgrade.md).

- **A result manifest states `runner.rule_pack` and `timing.phases`.** The
  `measurement_result.v2` schema and the reader now require both, with
  `timing.phases` an array (`[]` for none). Every runner that writes a v2
  manifest has written both; a manifest without them is refused as invalid
  instead of being read as one an older runner signed. See
  [Upgrade](reference/upgrade.md).

- **A measurement sheet's `environment.runtime` must be null.** The
  `measurement_spec.v2` schema and the reader no longer accept a runtime
  snapshot, and the runner no longer checks one: no producer, inside
  Hyperloom or out, ever wrote a non-null value. The key stays in every sheet
  as `null`, so spec fingerprints and JIT cache keys are unchanged. See
  [Upgrade](reference/upgrade.md).

- **A measurement sheet's `hardware.power_cap_w` and `hardware.partition_mode`
  must be null, and its `model_hashes` empty.** The `measurement_spec.v2`
  schema and the reader refuse any other value, and the runner no longer
  compares the GPUs' power cap or partition mode with the sheet, nor hashes
  model files: no producer, inside Hyperloom or out, has written a value since
  the consistency tool was removed. The keys stay in every sheet, so spec
  fingerprints and JIT cache keys are unchanged; the result manifest still
  records the power cap and partition mode the runner read. See
  [Upgrade](reference/upgrade.md).

- **A test whose framework files were compiled against another framework
  version is refused before anything is laid.** When the measurement image
  has a different version of a patched framework installed than the compile
  read, the runner refuses the test as an infrastructure failure
  `framework_version_mismatch: <root>: its files were compiled against
  <dist> <A>, but the server's interpreter ... has <dist> <B>` after one
  attempt, with no node reported; the session goes on. A deployment whose
  measurement image differs from the compile host must align the image. A
  root whose distribution has no installed metadata is not compared.

- **The shared compiled-code cache prunes itself, caches FlyDSL launches and
  is shared by profile tests.** A multi-branch session that measures on its
  own cards now prunes its store as it starts: keys unused for 14 days, or the
  least recently used while the live keys hold more than 200 GiB, are retired
  and removed two days later. A new `flydsl` kind redirects
  `FLYDSL_RUNTIME_CACHE_DIR` into the test's directory, with the image's
  prebuilt FlyDSL launches linked in, so a server whose FlyDSL launches took
  minutes to build boots from the cache on the next test. A profile test now
  shares its baseline's aiter key. A store the session refuses no longer
  stops it: the session logs one warning, writes `jit_store.json`, runs
  without the cache, and refuses candidates that patch aiter's `csrc` or
  `hsa`. A judgement whose two sides met a kind in different cache states
  carries `cache_states_differ`; the verdict does not change. The hosted
  toolbox reads `HYPERLOOM_JIT_STORE` and checks and prunes that store, but its
  sandbox runners get no cache yet: keep the `measurement` template free of
  `HYPERLOOM_JIT_CACHE` and of any mount of the store.

- **The app host fills InferenceX into the runner cache; a test only reads
  it.** Building or refreshing the runner cache (`cache_build`, and the hosted
  multi-branch entry's pin of each run's commit) fetches the staging's
  InferenceX commit into `<runner cache>/tools/InferenceX.git`, from
  `INFERENCEX_REPO` or upstream. A measurement test reads its commit from
  there and fetches from `INFERENCEX_REPO` or upstream only when the store
  lacks it, so a sandbox without network egress needs no InferenceX mirror
  and the runner cache can be mounted read-only. Before, each test fetched
  InferenceX into its own scratch. A fill that fails is a warning; tests then
  fetch as before.

- **A failed test is classified by what failed, and a flag no launch can
  carry is refused at submission.** Every process a round starts runs with
  core dumps off (`RLIMIT_CORE` 0 and `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1`),
  and an SGLang launch gets `SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0`, so a GPU
  fault no longer writes `gpucore.*` dumps and a crashed SGLang server exits
  without waiting 60 s. A failed test whose output still exceeds the cap is
  signed with its own verdict, its largest non-log files left out and named
  in the notes; before, it ended `result_rejected: output_too_large`. A
  server that dies on `NameError`, `TypeError`, `AttributeError`,
  `AssertionError`, a TorchDynamo `Unsupported` or a Triton compile error
  raised through a file the candidate patched ends `candidate_failed` with
  `candidate_code_error: <exception line>` after one sandbox, instead of
  `unclear` and a rerun. A request whose server arguments hold a flag no
  launch can carry (such as vLLM's `--flag.key+ value` spelling) is refused at
  submission as `delta_not_applicable`, before it takes cards.

- **An AgentX round builds its replay dataset while the server boots.** A
  round that boots its own server prepares the replay's dataset during the
  boot into `client/aiperf_dataset_cache/`, and the replay restores it from
  there, so requests start minutes sooner after ready; a failed prep only
  means the replay builds the dataset itself, as before. `report.json` is now
  `inference-suite-report/3` (1.2.0 wrote `/2`) and gains
  `agentx.dataset_cache_hit`; `/1` and `/2` reports still read. The run
  directory gains `client/agentx_prep.log`. See [Upgrade](reference/upgrade.md).

- **The session package stays in the session directory unless a destination
  is named.** With `HYPERLOOM_SESSION_PACKAGE_DEST` unset, `hyperloom
  optimize` and `hyperloom recover` write the package to
  `<session dir>/archive/hyperloom-session-packages/<session id>.zip`, with
  the loose copies and `PACKAGE_MANIFEST.json` in `<session dir>/archive/`;
  the `Artifact package` line names that path. Before, both went below
  `/workspace`, and on a host with no writable `/workspace` the CLOSE step
  `artifact_package` failed with `PermissionError`. A deployment that collects
  the package from `/workspace` must now export
  `HYPERLOOM_SESSION_PACKAGE_DEST=/workspace`. See
  [Upgrade](reference/upgrade.md).

- **Multi-branch FINAL ranks candidates on the reproduction the report
  shows.** Each candidate's primary concurrency is measured once, by its
  gate-judged reproduction, which ranks it and gives its gain over the
  baseline. The Final selection table in `MB-report.md` gains a `<metric> at
  conc <N>` column, and the reason lists the values it compared, for example
  `the higher e2e_norm_intvty_p50 at conc 32 (best_branch 173.21, integration
  171.09)`. Before, FINAL also measured the primary concurrency inside each
  candidate's sweep and ranked on that value, so the reason could name a
  candidate the table showed lower. The FINAL sweep now covers only half and
  twice the concurrency: an AgentX candidate runs one cold start instead of
  two and an InferenceX candidate one point fewer, which shrinks FINAL's
  reserve. A candidate whose sweep fails is compared at the primary
  concurrency alone, and the reason says so.

- **A multi-branch session opens its branches wider, merges a round's
  largest gain, and lets the merge of its last confirm land.** The opening
  judge call opens at least `min(--max-parallel-tests, --max-branches)`
  branches, less the user branches already open (before, one unless the judge
  asked for more). Each judge round also opens one unfocused branch for every
  direction no branch has held yet (`undealt_directions` in the judge's
  state), within free slots and while a new branch still has time to show a
  trend. An integrator round waits for all its tests and merges the candidate
  that gained most on the head; before, it took the first that could merge.
  When EXPLORE ends, the specialist branches stop first, and a merge whose
  confirm is queued or running gets the time of one test to land (a WARNING
  names one that does not), so FINAL may start up to one test later. Tests of
  one priority start in turns across branches; the manifest records quota
  policy `quota-6`. An explore whose parent is not its branch's head is
  refused as `parent_not_head`, and a test in flight when its branch is
  stopped is still judged.

- **A multi-branch op is spent by crashed-out branches only at twice the
  limit.** A branch whose specialist gave up after its crash or
  lost-heartbeat restart limit, before any of its tests was judged, now
  counts toward spending its focus op only at twice `failed_op_limit`.
  Before, every such branch counted toward the normal limit, so a session
  whose specialists all crashed (an unreadable system prompt, say) spent its
  largest ops within minutes. The open-areas history shows `crashed out
  before a judged test N` apart from `ended without a commit`, and the
  playbook the judge reads states the rule.

- **A multi-branch AgentX session keeps its test slots busier.** The AgentX
  judge is told that the sum of the branches' K is not a cap on tests: while
  `toolbox_headroom` shows a free slot, it may raise a branch's K by its
  expected gain. AgentX specialists are told whether a test they submit now
  would start: each `wait_test` reply carries `branch_k`,
  `branch_free_slots` and `free_test_slots`, and the first wait on a test
  returns at once with `N free slot(s): prepare and submit your next
  candidate` while one would start. In every session the specialist's
  `queue_state` reply gains `k_by_branch`, `free_slots_by_branch` and
  `free_test_slots`.

- **A multi-branch test that would end past its branch's deadline is
  refused, and branch deadlines follow EXPLORE's end.** A specialist test
  that needs no build is refused as `test_after_deadline` when the median
  wall time of finished tests of its kind would end it past the branch's
  deadline, and is checked again when the queue starts it. When FINAL's
  reserve pulls EXPLORE's end earlier, every branch's deadline moves with it.
  Before, such tests ran and were withdrawn when EXPLORE ended, holding their
  cards for nothing. A kind with no finished test is admitted.

- **A specialist's `upstream_pr_search` searches each keyword as a phrase and
  says how many pull requests matched.** A keyword of several words is sent to
  GitHub quoted, and a qualifier written in one is searched as text; a
  keyword of only quotes or backslashes is refused when the request is
  submitted, where it was dropped silently. The result gains `matched_prs`
  and `not_shown`, and the default `limit` is 10 (was 5). A refusal names how
  long to wait, or says that asking again will not help. The toolbox logs
  whether it asks GitHub with a token (`GITHUB_TOKEN`, else `GH_TOKEN`), with
  a WARNING when it has none. `ggml-org/llama.cpp` joins the searchable
  repositories, so a rule pack named by `HYPERLOOM_RULE_PACK` must list
  `llamacpp` under `upstream_pr_repos`. See [Upgrade](reference/upgrade.md).

- **A hosted multi-branch test no longer quarantines a node for
  `foreign_process_on_card`, and a retry avoids only the last attempt's
  node.** A card held by a process outside the test no longer reports or
  quarantines its node. The next attempt waits (60, 120, 240 s) and may run on
  the same node; it avoids that node only after two refusals there in a row.
  Failures of the image, the platform or a shared service
  (`sandbox_create_failed`, `hub_rate_limited`, `result_download_incomplete`)
  no longer make the retry avoid the node. A
  node-held failure makes only the next attempt avoid its node. Before, every
  earlier failed attempt's node stayed in the avoid list for the rest of the
  test, so where the platform treats avoided nodes as a hard exclusion a
  retry could stay pending for hours.

- **The multibranch `tracelens` tool runs only TraceLens' report.** It no
  longer takes `analysis_route`, a scriptable `framework` or
  `HYPERLOOM_TRACE_ANALYSIS_ROUTE` to start the orchestrator's `agent` or
  `non-llm` analysis instead, and it no longer leases a card for an arch
  microbenchmark. `capture_folder`, `graph_capture_path`,
  `capture_folder_path`, `budget_minutes` and `steady_state_mode` are
  ignored, and a malformed value in one of them is no longer refused: the
  capture folder is found next to the trace, the window is `mixed`, and each
  command gets 3600 s. The report was already the route every request without
  those keys got, and the one the scheduler asks for. The `roofline` tool is
  unchanged.

- **A hosted multi-branch test closes its sandbox when it ends.**
  Make-before-break, which kept a finished test's sandbox until the next
  test's ran where the grant fit at least three tests, is removed. A hosted
  session now runs `min(max_gpus // tp, max_sandboxes)` tests at once, one
  more than before on such a grant, and each test's sandbox queues for a
  node. `hyperloom-multibranch run` no longer takes
  `--[no-]make-before-break`. `multibranch.make_before_break` in a campaign
  spec is accepted and ignored, with a warning in the log.

- **The Experience KB service plans reads through Hyperloom's gateway
  clients.** Its planner calls the Anthropic gateway when it has a key, else
  the OpenAI one, with the clients the rest of Hyperloom uses: their custom
  headers (`ANTHROPIC_CUSTOM_HEADERS`, `OPENAI_CUSTOM_HEADERS`), connect
  retries and usage ledger, and it asks for the plan as JSON text instead of
  forcing a tool call. The model is `LOCAL_KB_PLANNER_MODEL`, else
  `CLAUDE_MODEL` (or `CODEX_MODEL`), else the backend's default;
  `ANTHROPIC_MODEL` no longer names it. Before, every read failed on an AMD
  gateway, which refuses a call without its subscription header and a forced
  tool choice, and an OpenAI-only workspace planned no reads.

- **A hosted app that does not run as root confines its specialists in a user
  namespace.** Where bubblewrap cannot bind the root mount and `unshare
  --mount` needs a capability the app lacks, the probe now tries `unshare
  --user --map-current-user --mount --propagation private`, using a static
  `unshare` at the layer's `bin/unshare` (the hosting layer image build does
  not produce it; a deployment adds it). Before, such an app was refused at
  start. A run measured in the grant's sandboxes starts with its specialists
  confined; one measured on the application container's own cards
  (`placement.measurement: local`) is still refused at start. The sandbox
  probe also checks that `/dev/null` works inside the sandbox.

- **The hosted app bootstrap installs into its own virtual environment when it
  cannot write the image's Python.** When the account the app runs as cannot
  write the framework Python's prefix (a non-root uid, a read-only image),
  `app_bootstrap.sh` makes `${TMPDIR:-/tmp}/hyperloom-venv` on top of the
  framework's packages and installs and runs Hyperloom from there; a restart
  of the same commit reuses it. Before, the install failed with exit 1 and no
  `exit.json`, and the host restarted the run into the same failure.

- **The documentation is reorganized.** The environment-variable reference
  is split into one page per topic under
  `docs/reference/environment-variables/`, with `environment-variables.md` as
  their index, so links to an anchor of the old single page no longer
  resolve. KernelForge's pages move from `docs/kernelforge/` to
  `docs/components/kernelforge/`, and the AgentKernelArena and IntelliKit
  component pages are removed. The migration steps for each release are in
  the [upgrade guide](reference/upgrade.md), and this page keeps the
  unreleased changes and the current releases; earlier releases' notes are in
  `docs/release-notes.md` at their tag.

### Removed

- **`hyperloom optimize` has no Critic agent.** Orchestration is the only LLM
  role that takes turns. A `delegate` that passes PolicyGate and admission is
  queued in the same step, and the Coordinator queues the
  `integrate_patch` of a finished specialist's deliverable itself; KEEP or
  REVERT is decided as before, by the measurement gate. **Breaking:**
  `--critic-mock`, `--critic-agent`, `--critic-protocol` and `--critic-prompt`
  are rejected; `INFERENCE_OPTIMIZER_DEFAULT_CRITIC_BACKEND`,
  `CRITIC_AGENT_ROOT`, `CRITIC_AGENT_PROBE_TIMEOUT_SEC`,
  `CRITIC_AGENT_MAX_COMPLETION_TOKENS`, `CRITIC_AGENT_LLM_CONNECT_TIMEOUT_S`,
  `CRITIC_AGENT_LLM_RW_TIMEOUT_S`, `CRITIC_SESSION_MEMORY_DIR` and
  `CRITIC_WEB_TOOLS_ENABLED` are no longer read, nor are the Critic's
  knowledge-base settings (`CRITIC_KB_CLIENT_MODE`, `KB_BASE_URL`, the other
  `KB_*` and `CRITIC_KB_*` variables and `CRITIC_PRIOR_CACHE_TTL_SECONDS`), so
  an unknown `CRITIC_KB_CLIENT_MODE` no longer exits 2; the `web` packaging extra
  and the `hyperloom.agents.critic` package are gone; the `review_verdict`
  intent, the `proposal`, `review_verdict` and `advice` bus topics, the
  `critic` section of `session_breakdown.json` and its `critic_review` rows
  are no longer written; and resuming a session started before this change
  is not supported. See [Upgrade](reference/upgrade.md).

- **The advisory proposal scorer is removed.** `hyperloom optimize` no longer
  accepts `--proposal-scoring`, `--no-proposal-scoring` or
  `--proposal-scorer-models` (each exits 2 with `unrecognized arguments`), and
  `INFERENCE_OPTIMIZER_PROPOSAL_SCORER_TIMEOUT_SEC` is no longer read. The
  scorer was off by default and never gated anything. Orchestration loses the
  `get_proposal_scores` context tool, Langfuse no longer receives a
  `proposal_score` score, and no specialist action row or Framework run row
  of `session_breakdown.json` carries `ensemble_scores`. See
  [Upgrade](reference/upgrade.md).

- **Two policy denials that could not fire are removed.** With Orchestration
  the only agent that takes turns, the optimizer no longer keeps a registry of
  agent roles or narrows the intent vocabulary to one. This removal changes
  none of what Orchestration is offered (the `emit_intent` schema, the
  output-format block, its tool list), because its set was every intent type;
  the entries below on `propose_action` and the context tools do. A
  `policy_denied` observation no longer carries rule `role` (an unknown
  agent, or an intent type outside the agent's set) or rule
  `custom_specialist_only` (a `specialist`, `explore` or `integrate_patch`
  from Orchestration in FRAMEWORK_AGENT under
  `HYPERLOOM_CUSTOM_SPECIALIST_ONLY=1`): no second agent exists to refuse, and
  Orchestration takes no turn in that mode and phase, so neither rule had an
  intent to deny. `emit_intent` no longer answers `this role cannot emit`; a
  type outside the vocabulary is still refused in the same turn as
  `unknown intent_type`. The hint of rule `tool_whitelist_role` now says
  Orchestration holds WebSearch and WebFetch `directly as tools`. See
  [Upgrade](reference/upgrade.md).

- **Records that nothing produced or read are no longer written.**
  `state.json` drops `baseline_last_failure_signature`, `baseline_eager_fallback` (a one-shot baseline retry with
  CUDA graphs disabled, armed by an error class nothing returns any more) and
  `include_patches` on the rows of `kb_stage_outbox`; `last_baseline` never
  has the decision `discarded`, which could not be reached (the roofline and
  profile rows that could not be `skipped` or `discarded` either are removed
  altogether, see the entry on a task's result below). `storage/coordinator.db`
  has no
  `round_events` table and no `events.in_reply_to` column, a `response` event
  carries no `in_reply_to` key, and an inline kernel step appends no
  `kernel_step_running` observation, so a session with long kernel steps
  counts fewer `observation` events. `mcp_setup.json` drops
  `emit_intent.registered`. The `dispatch audit` warning is gone; a task whose
  kind has no executor still fails with `no_executor`. After a restart the
  reconciler alone fails the tasks the previous process left running, so a
  database error in that pass is retried on the next tick instead of within
  the same one, and the failure charged for such a task ends `task reclaimed
  by the reconciler`. A delegate whose key names a task
  another author created is now answered as a duplicate key instead of raising
  `dispatch_class mismatch`. `get_inbox` shows Orchestration's own `alert`
  text as written. A baseline throughput reported as a numeric string anchors
  as that number instead of being recorded `discarded`. A `claude-agent-sdk`
  without `tool` or `create_sdk_mcp_server` now fails at start-up instead of
  running a session that has no `emit_intent` tool. See
  [Upgrade](reference/upgrade.md).

- **Five Orchestration context tools are removed, and the prompt stops
  describing what a turn does not carry.** **Breaking** for an `--orch-prompt`
  that names one: `get_mission_status`, `get_shared_state`, `get_warm_start`
  and `get_intervention_mix` returned the Mission progress, Shared session
  state, Warm start and Intervention mix blocks that every turn's prompt
  already holds, and `show_analysis_md` returned TraceLens's `analysis.md`,
  whose path the `analysis_md=` line of the session-state block now names.
  `state.json` drops `last_trace_analyze.analysis_md_text`, the copy of that
  report only the tool read; `last_trace_analyze.has_analysis_md` records
  whether the report was there.
  `agents/orchestration/mcp_setup.json` lists the eight context tools that
  remain. The system prompt loses its `PIPELINE & TIME BUDGET` section, which
  advised skipping analysis and adding an explore round before the report
  (the Coordinator schedules both); `PHASE CONTRACT` is section 3. The
  catalogue entry of `roofline` no longer shows a proposal template, and the
  session-state block no longer says `roofline` or `profile` may be proposed
  directly: every phase denies that proposal, as before. Sentences that named
  a block or a key no turn shows (a full inlined `analysis.md`, `=== Phase-allowed
  actions ===`, a working-memory block, `KB hints`,
  `explore_search.winners_history`, `<action>_attempts`,
  `untried_hot_reusable_kernels`) now name what a turn does show, and the
  statement that dispatches wait for a roofline refresh is gone, since they
  do not. See [Upgrade](reference/upgrade.md).

- **The EXPLORE screen pre-filter is removed.** The opt-in reduced-GPU probe
  that 1.2.0 added behind `HYPERLOOM_EXPLORE_SCREEN=1` is gone: on the one grid
  it was measured against, the order of variants did not transfer to fewer
  GPUs, and it was off by default. `HYPERLOOM_EXPLORE_SCREEN` and its
  `_MARGIN_PCT`, `_GPUS`, `_MODEL`, `_LAYERS`, `_ATTENTION_BACKEND` and
  `_TIMEOUT_SEC` settings are no longer read, and no variant is skipped as
  `screen_decisively_slower`. The measurement store and the InferaSim
  projection are unchanged, and so is a run that never set the switch.

- **The plug kernel is removed.** `optimize` drops `--plug-profile`,
  `--manifest`, `--plug` and `--plug-config` (each now exits 2 as an
  unrecognized argument), no longer reads `HYPERLOOM_MANIFEST` or
  `HYPERLOOM_MANIFEST_OVERRIDES`, and no longer writes or reads back
  `plugs.resolved.json`. Its only filled sockets were the progress events,
  whose hosted writer went with the single flow, and the native builds of a
  checkout-built server, which `optimize` now opens directly. See
  [Upgrade](reference/upgrade.md).

- **`hyperloom session report` is removed.** The command rendered a
  `session_breakdown.json` as Markdown (`session_report.md`), optionally with
  an LLM-written summary. It ran only by hand: no session wrote
  `session_report.md` on its own. Read `reports/final.md` for a session's
  summary and `session_breakdown.json` for the recorded facts; neither
  changes. `HYPERLOOM_REPORT_LLM_BACKEND`, `HYPERLOOM_REPORT_MODEL` and
  `HYPERLOOM_REPORT_MAX_TOKENS` are no longer read. See
  [Upgrade](reference/upgrade.md).

- **The hosted single-session flow is retired.** `hyperloom hosted run` now
  only checks the campaign spec, runs the installer and hands the run to
  `hyperloom-multibranch hosted run`. A spec must set `"flow": "multibranch"`
  (or `"conc_sweep"`, which sweeps a closed multi-branch session) or carry a
  `multibranch` section; an unchanged 1.2.0 single spec (neither,
  which ran the single-session flow, measured locally) and a spec that still
  says `"flow": "single"` end the run with a final `exit.json` (return code 2)
  naming the retired flow and what to add. `placement.measurement` now
  defaults to `hosted`, and a single run in flight does not resume. See
  [Upgrade](reference/upgrade.md). The single flow's MCP host tools
  (status, stop request), its progress events and its `hosted-gpu` /
  `hosted-cpu` plug profiles are removed, and with them the
  `hosted/control/stop.json` stop request the Coordinator read.
  `HYPERLOOM_EVENTS_DIR` and `HYPERLOOM_MCP_HOST` / `_PORT` / `_TOKEN` are no
  longer read or checked, and are still removed from the environment of every
  child. `optimize --session-dir` stays. A multi-branch run takes its sweep
  switch from `multibranch.conc_sweep`.

- **The trace analysis drops the outputs of the retired per-kernel dispatch,
  and `trace_analyze` is no longer a kernel request.** `kernel_candidates.json`
  and `tracelens_report.json` lose the harness, GEAK prompt and invocation
  fields that only Hyperloom's own per-kernel selection and dispatch read, the
  trace certificate loses its step annotations, and `state.json` loses the
  matching `last_trace_analyze` keys. mori EP
  dispatch and combine kernels are classified by the source the trace resolved
  for them and no longer hold the KERNEL phase open. Only the roofline executor
  analyzes a trace, so a session run with `--no-enable-roofline` gets no
  analysis unless the block-FP8 GEMM shape capture runs one. A kernel request
  for `trace_analyze`, or for any other kind with no handler, is denied by
  PolicyGate (`rule=request_kind`) and leaves no failure row, where an unknown
  kind was answered with a failed `unknown_kernel_kind` response.
  `HYPERLOOM_MODELS_ROOT` is no longer read, and the wheel no longer ships
  `vendor_operator_playbooks.json`. See [Upgrade](reference/upgrade.md).

- **A single-node session no longer uses Ray.** Serving rounds run in the
  Coordinator's process, one at a time behind the resource lanes, and GPU
  specialists take their cards from the session's GPU pool only. The installer
  and preflight no longer install, certify or start a Ray head, nor raise the
  open-files limit for one; `RAY_VERSION`, `SKIP_RAY_START` and the
  `INFERENCE_OPTIMIZER_RAY_*` settings are no longer read. The failure classes
  `ray_cluster_infeasible`, `ray_actor_error` and `ray_round_unplaced`, the
  return codes -913 and -916, and `serving_lease_held` / `ensure_ray` in
  `session_breakdown.json` are gone. A cancelled GPU specialist now gets 13.5 s
  to stop instead of 23.75 s. Multi-node (RayJob, Infera) is unchanged, except
  that GEAK no longer receives a `RAY_ADDRESS` nothing read. Stop the head an
  older install started with `ray stop --force` once; see
  [Upgrade](reference/upgrade.md).

- **The multi-branch image check is removed.** A multi-branch session no
  longer checks the rule pack's facts against its environment before PRELUDE:
  `HYPERLOOM_IMAGE_CHECK` is no longer read, `python -m
  hyperloom.common.outside_facts.image_check` is gone, `MB-manifest.json` has
  no `image_check` field and CLOSE writes no `MB-reports/image_check.json`.
  Its one failing fact, `aiter_merged_view`, warned on every image with
  aiter 0.1.25 or later and is removed from the shipped rule pack. A rule
  pack named by `HYPERLOOM_RULE_PACK` that keeps an `image_check` block, as
  the 1.2.0 pack does, is refused with `RulePackError`. See
  [Upgrade](reference/upgrade.md).

- **The local-versus-hosted consistency check is removed.**
  `python -m hyperloom.measure.consistency` and
  `python -m hyperloom.measure.consistency_resume` now fail with
  `No module named`. Nothing in Hyperloom ran them; sessions are unchanged.

- **The multi-branch toolbox no longer serves the `kernel_tune` analysis
  tool.** `start_analysis` no longer offers `kernel_tune`, a call naming it is
  refused, and the specialist prompts no longer point at it. Tune GEMM shapes outside the session and put the rows with
  `put_kernel_artifact` (`rows_only=true`) as before. The rule pack drops the
  `sglang_cuda_graph_decode_bs` and `forge_rel_norm_err` entries and the
  `splitk_column` and `asm_libtype` names of `aiter_tuned_row_columns`, which
  only that tool read.

- **The hosted application image's `Dockerfile` and `build.sh` are removed.**
  `scripts/hosted_app_image/` keeps only the hosting layer (`build_layer.sh`
  and `Dockerfile.layer`), which starts a hosted run on any framework image
  unchanged. No CI job built or tested the application image. An image built
  from the old files keeps working; build new deployments on the layer. See
  [Upgrade](reference/upgrade.md).

- **`python -m hyperloom.measure.runner.cache_build` takes the wheel target
  only as `--wheel-target`.** `--python-version`, `--implementation`, `--abi`
  and `--platform` are removed and rejected with `unrecognized arguments`;
  `--wheel-target cpXY-manylinux_2_N_ARCH` names the same target with every
  platform tag the image's glibc accepts. See [Upgrade](reference/upgrade.md).

- **`HYPERLOOM_SANDBOX_TEMPLATES` no longer accepts `runner` for the
  `measurement` role.** A hosted run reads only `measurement` and `dev`; a
  list that gives only `runner` is refused as having no `measurement` role.
  No host sends `runner`. See [Upgrade](reference/upgrade.md).

- **A hosted run no longer checks host inputs it never used.**
  `HYPERLOOM_MCP_PUBLIC_URL`, `HYPERLOOM_SANDBOX_KEY_SUBRUN`,
  `HYPERLOOM_RESULT_ARCHIVE` and the S3 archive's `AWS_ACCESS_KEY_ID`,
  `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_ENDPOINT_URL_S3` and
  `AWS_REGION` are no longer read or validated, so a malformed value no longer
  refuses the run; they are still removed from the environment before any
  child process starts. Results are archived on the shared storage, as
  before: archiving to `s3://` was never implemented.

- **A hosted run no longer reads `HYPERLOOM_SANDBOX_WORKSPACE`.** The hosted
  toolbox no longer names a workspace on its sandbox creates: a Claw grant's
  sandbox key names its own, and no host sets the variable. It is still
  removed from the environment before any child process starts, and a
  malformed value no longer refuses the run. A SaFE key that reaches the
  sandbox service directly is not a supported hosted deployment. See
  [Upgrade](reference/upgrade.md) and
  [Environment variables](reference/environment-variables.md).

- **Python names removed from public packages.** `E2BSandboxProvider` no
  longer takes `workspace=` and `hyperloom.sandbox.socket.WORKSPACE_KEY` is
  gone (the provider no longer adds `agent-sandbox.io/workspace` to a create's
  metadata; a caller whose key must name a workspace puts it there itself);
  the root of `hyperloom.contracts` re-exports nothing (import from
  `hyperloom.contracts.measurement`); `append_nofollow` and `file_identity`
  leave `hyperloom_common.fs_utils`; `compile_environment` gives way to
  `EnvironmentCompiler(...).compile(...)`; `HostedConfig` drops
  `allow_unsigned`, `nodes`, `runner_version` and `should_stop`, and
  `HostedMeasurementBackend` its `events=`; `McpServerConfig` drops
  `host_token=`. Each has its replacement in
  [Upgrade](reference/upgrade.md).

- **The remaining IntelliKit and AgentKernelArena references are gone.** The
  manually dispatched `forge-kernel-bench` workflow and its
  `.github/scripts/forge_ci.py` are removed. In
  `kernelforge.evaluation.correctness.canonical`,
  `ARENA_DEFAULT_COMPILE_TIMEOUT_SEC` and
  `ARENA_DEFAULT_CORRECTNESS_TIMEOUT_SEC` are renamed
  `DEFAULT_COMPILE_TIMEOUT_SEC` and `DEFAULT_CORRECTNESS_TIMEOUT_SEC` (still
  3600 s), the acceptance log line reads `[canonical] Running the acceptance
  suite ...`, and a malformed `compile_command` or `correctness_command` is
  refused with "it must be a list of shell command strings". What the
  acceptance suite runs, its timeouts and the speedup metric are unchanged.

- **The sandbox socket's `Role` is `measurement` or `dev`.** The `subrun`
  role is gone from `hyperloom.sandbox.socket.Role`, so a local template
  declared with it is refused. No Hyperloom code ever created a sub-run
  sandbox; a host may still list a `subrun` role in
  `HYPERLOOM_SANDBOX_TEMPLATES`, which a hosted run ignores as before. See
  [Upgrade](reference/upgrade.md).

- **`campaign_spec.v1` drops fields nothing read.**
  `objective.target_gain_pct`, `options.kernel`, `options.framework_agent`,
  `options.enablement` and `placement.specialist_capacity` are gone from the
  schema and the validator. A spec that still sets them parses as before,
  since unknown fields are ignored, but a malformed value in one of them is no
  longer refused. `options.eval` stays and still refuses `false`.

- **`hyperloom hosted run` no longer checks `HYPERLOOM_LEDGER_DIR`.** A
  hosted run hands the session to `hyperloom-multibranch`, which opens no
  coordinator database, so a relative value no longer ends the run with
  return code 2. `hyperloom optimize`, `recover` and `session events` still
  refuse one.

- **`hyperloom_common.gpu_identity` is removed**, with no alias. **Upgrade
  note:** read `hyperloom_common.gpu_card` instead: `session_card()`,
  `read_cards()`, `cards_of(document)`, `GpuCard` and `board_label(name)`.

- **`INFERENCE_OPTIMIZER_RESCUE_PATHS` and
  `INFERENCE_OPTIMIZER_BASELINE_SERVER_READY_SEC` are no longer read.** Since
  1.2.0 the first has changed nothing, and neither has an integer value of the
  second; a value of the second that was not an integer raised `ValueError`
  before the round ran and is now ignored. The result readers written for the
  harness 1.2.0 removed go with them. See [Upgrade](reference/upgrade.md).

- **`result_dir` is no longer a task parameter.** It named where the benchmark
  script of the harness 1.2.0 removed wrote its results. `baseline`, `explore`
  and `integrate` ignore it: an `integrate` bench's accuracy is always read
  from the bench's own directory (a task carrying `result_dir` had it searched
  in a directory no round writes), a malformed value no longer fails a
  baseline or an explore round as `bad_param`, a baseline result no longer
  carries the key, and the baseline fingerprint is six parameters instead of
  seven. See [Upgrade](reference/upgrade.md).

- **The session package no longer collects `benchmark_report.json` and
  `summary.txt`.** No round writes either file; a round's `report.json`,
  `launch.json`, `config.yaml`, `phase_marks.json` and
  `inferencex_result.json` are collected as before. See
  [Upgrade](reference/upgrade.md).

### Resolved Issues

- **A locally measured multi-branch test starts from the environment
  Hyperloom was launched with, so profiled tests no longer hang.** The runner
  of a `--measurement local` test now gets every variable of the launch
  environment (the image's and the platform's in a container, the shell's on
  a host), less credentials, secrets and start-up hooks, the names the
  sandbox sets itself, platform-reserved names, GPU masks and host-only
  inputs, as a hosted runner and a single-branch server already did. Before,
  the runner got only `LD_LIBRARY_PATH` and variables starting with
  `SGLANG_`, `HIP_`, `HSA_`, `AITER_`, `ROCM`, `PYTORCH_`, `TORCH` or
  `TRITON_`, so an image's `ROCPROFILER_QUEUE_INTERPOSITION=0` (the vLLM ROCm
  10 images set it) was dropped, and a profiled test hung after
  `/start_profile` until a watchdog killed it, with no trace written. A
  variable Hyperloom sets in its own process after it starts no longer
  reaches the test.

- **A multi-node round's server runs with the operator's `--extra-env`
  pins.** Every per-round restart of a multi-node server (baseline, grid,
  profile and integrate re-baseline) now forwards to every rank the session
  base's server env, then the `--extra-env` pins, then the round's own envs,
  and drops the round's unsets, as a single-node round layers them. Before,
  the baseline and grid restarts forwarded the base table's env without the
  pins, and the profile and integrate re-baseline restarts forwarded none of
  the three, so `--extra-env VLLM_ROCM_USE_AITER=0` lost to the default
  table's `1` on the server. A credential among the pins is dropped with a
  warning, as on a single-node round.

- **An InferenceX base resolves again against current InferenceX `main`.**
  The point environment Hyperloom hands InferenceX's `select_recipe` now sets
  `IS_MULTINODE=false`, and leaves out `TOTAL_CPU_DRAM_GB` when the master
  config names no `dram-utilization`. Before, current InferenceX refused every
  variant with `Missing worker resource input: IS_MULTINODE`, and every entry
  with a DRAM-offload arm was unplaceable, so no InferenceX launch resolved
  and the base came from the next source. A session pinned with
  `--inferencex-commit` to an older InferenceX commit resolves as before.

- **A fixed-workload base is resolved at `--conc`.** Before, with the
  concurrency sweep on (the default for a fixed workload), the base launch
  was looked up at the largest concurrency of the sweep ladder (256 by
  default), so an InferenceX recipe whose points stop below it was missed and
  the base came from the cookbook or the default table.

- **Removing a flag by name removes all of its values.** A removal
  (`remove_args`, or a flag a recipe launch lacks) of a flag the launch gives
  several values, such as `--cuda-graph-bs 1 2 4 8`, now drops every value
  after it. Before, it dropped the flag and its first value and left `2 4 8`
  behind, which the server's parser refused.

- **An AgentX KEEP that removes a recipe flag no longer strips the recipe from
  every later round.** Writeback turned such a KEEP (one with `remove_args` or
  `unset_envs`) into `args_mode=replace`, so each later round launched only the
  KEEP's own flags: the recipe's `--tensor-parallel-size` and the rest were
  removed, servers started at TP1 and died in model init with an out-of-memory
  error, and the session ended on that KEEP. The KEEP now stays relative to the
  recipe, as the explore and integrate executors already record it, and stacks
  on what earlier KEEPs accepted: their flags, and their removals and unsets
  too, so a later KEEP no longer silently brings back a flag or variable an
  earlier one took out (unless it sets that flag or variable itself). Outside
  AgentX, and for a KEEP that is itself `replace`, nothing changes.

- **An explore KEEP on a stack in replace mode records the args its round
  launched.** When the winning variant removed a flag and set it again (for
  example moving `--speculative-config` from 2 to 3 MTP tokens), the round
  launched and graded the new value, but `current_best` and its stack entry
  recorded only the removal, so the next cycle searched from a base without
  the setting although `current_setting.sh` was right. The recorded args now
  match the launch, and a later variant is no longer skipped as
  `baseline_noop` because of that flag.

- **A context-copying speculative draft is refused on a synthetic benchmark
  wherever it enters.** Explore already refused a variant that adds or
  changes a vLLM `ngram` / `ngram_gpu` / `suffix` or SGLang `NGRAM` draft, but
  the same draft still reached `current_best` and the final launch through an
  `integrate_patch` bench or a PRELUDE warm replay. The integrate bench now
  applies the same check and reverts such a variant without launching
  (`error_class` `filtered_before_bench`), and a warm replay whose recipe adds
  or changes such a draft over the baseline is skipped. AgentX sessions,
  model-based drafts and a draft the baseline or the kept stack already runs
  are not refused.

- **The enablement revalidation baseline keeps a flag the accepted KEEP set
  again.** When an enablement KEEP in append mode replaced an inherited
  server flag or env (for example `--max-num-seqs 16` for a hybrid model whose
  default exceeds its Mamba cache), the revalidation baseline and the PRELUDE
  roofline of the baseline arm booted without the flag, failed with the
  original launch error, and the lane wrote the same fix again round after
  round. A removal or unset that names what the accepted config itself sets
  is now dropped from these launches, as it already was for `current_best`.

- **A `server.pid` that InferenceSuite did not write no longer aborts the
  KERNEL_AGENT phase.** An agent that recorded a hand-started server with
  `echo $! > server.pid` under the session's `runs/` left a file the orphan
  reaper could not read, and the session moved to the next phase without
  running the kernel optimizer. The reaper now logs `orphan-reaper: skipping
  <dir>, not a server.pid inference_suite wrote`, leaves the file in place
  and reaps the remaining servers.

- **The token ledger books what a DeepSeek Harness turn and a killed Claude
  specialist spent.** A DeepSeek Harness turn books the harness's cache
  writes as `cache_creation_input_tokens` in `reports/trace/llm_calls.jsonl`.
  A Claude specialist killed before the CLI printed its final `result` row,
  for example at its timeout, has its tokens read from the CLI's own session
  record under `CLAUDE_CONFIG_DIR`, else `$HOME/.claude`. Before, the first
  carried `cache_creation_input_tokens: 0` and the second no tokens, so a
  session's recorded spend was understated.

- **A GEAK source candidate is measured instead of reviewed.** In an AgentX
  session, a patch or overlay that GEAK hands back is applied, measured, and
  kept or reverted by the `integrate_patch` step, as a KernelForge patch is.
  Before, the session asked the Critic to approve the candidate before
  measuring it, the Critic could not approve it without that measurement, so
  every such candidate ended `no_promote` and GEAK contributed no gain. A
  candidate the integration could not grade (the patch did not apply, the
  bench failed or the server died) settles as `failed` and is measured again
  on the next KERNEL entry; after its second unmeasured attempt it is given up
  (`geak_result.revalidation_error_class` `unmeasured_attempts_exhausted`) and
  GEAK runs afresh. In a session with a baseline accuracy, a candidate whose
  accuracy round yields no score is reverted with
  `accuracy_unavailable_reject`.

- **Custom workloads keep their roofline, and a wheel-installed ROCm sets
  `ROCM_PATH`.** For a custom workload's profile, trace analysis looks for a
  capture folder only in TraceLens' `inference` mode. Before, it found the
  profile's `capture_traces/` and named it under analysis mode `default`,
  which TraceLens refuses, so every trace analysis failed and the run had no
  roofline. On a ROCm installed from Python wheels, preflight points
  `ROCM_PATH` at the `_rocm_sdk_*` wheel that carries `librocm_smi64.so`, and
  `install_kernel_tools.sh` writes the same root to `.env`, unless `ROCM_PATH`
  is already set. Before, `ROCM_PATH` was unset or
  named a `/opt/rocm` the install never created.

- **A TraceLens analysis whose report step moves to the background
  finishes.** When `TraceLens_generate_perf_report_from_config` outran the
  agent CLI's foreground limit (for example on a 32K-context trace), the CLI
  moved it to the background and ended its turn, and the runner's watchdog
  failed the analysis 300 s later with `stream idle timeout: no SDK message
  for 300s with no tool call in flight`, before `analysis.md` existed. The
  watchdog now keeps the in-flight bound (3600 s) until the background task
  reports that it ended.

- **vLLM GEMM tuning with TunableOp runs, loads and keeps its candidate.** In
  a session on a `ROCR_VISIBLE_DEVICES` subset the tuner aborted within
  seconds (rc=-6, conflicting `HIP_VISIBLE_DEVICES` and
  `CUDA_VISIBLE_DEVICES`) and GEMM tuning was recorded `failed`; every tuner
  subprocess of `kernelforge gemm-tune` now gets one device mask. The
  candidate's loader opened the GPU in every Python process the server
  started, so vLLM decoded about 10% slower whatever the candidate held; it
  now loads the candidate when a process initializes CUDA. A kernel integrate
  after a kept TunableOp candidate, or after any `current_best` that carries
  a `final_overlay`, was served without that overlay and graded against a
  throughput that included it; it now inherits the overlay.

- **A kernel rewrite of an installed framework or kernel library is measured
  and deployed where the server imports it.** In a session that serves its
  framework or AITER from installed packages (as the stock vLLM image does),
  the KERNEL-entry rewrite controller now works on a checkout of the
  session's snapshot of each served package (under
  `<session>/tree_snapshots/`), its campaign measures that checkout, and a
  validated patch is deployed into the installed package before the
  end-to-end measurement. Before, drivers imported the unmodified installed
  copy, and every patch was reverted whatever its merit. A task that names a
  repository the campaign did not seal is refused
  (`skipped_undeclared_repository`), and a driver that loads a campaign
  source from another copy is refused in preflight. The first KERNEL entry
  snapshots each installed package, which adds about 1 GB to the session
  directory for vLLM and AITER. `kernelforge kernel-rewrite-controller
  --handoff-dir` requires `repositories.json`, and `kernelforge forge-loop`
  gains `--import-name`. See [Upgrade](reference/upgrade.md).

- **The vLLM MoE Triton tuner writes the config file the server loads.** The
  sweep now times each rank's share of the expert dimension, names the file
  as the serving vLLM's `get_config_file_name` does, and writes an entry for
  every batch size it timed. Before, on TP above 1, or on a GPU whose vLLM
  device name is not the GPU type, the server never loaded the file and the
  end-to-end check compared the default with itself. A TP size that does not
  divide the expert dimension is refused.

- **vLLM's `--enable-scale-out` start-up hint is no longer read as the
  server's launch command.** vLLM 0.33 and 0.34 log `Restart vllm serve with
  --enable-scale-out to enable them.` whenever a server starts without that
  flag. Hyperloom read the line as the launch command and handed
  `--enable-scale-out to enable them.` to GEAK as `server_launch_flags`, and
  GEAK exited with rc=1 before any kernel work. The hint is now skipped, and
  the launch evidence falls back to the resolved settings vLLM logs.

- **A Recipe KB row's `best_config` holds the whole validated stack.** CLOSE
  stored the last stack entry's own arguments, a KEEP stacked on an earlier
  KEEP stored its own delta, and an `integrate_patch` KEEP stored only its
  environment variables, so a warm start replayed only part of the stack that
  earned the row's `best_throughput`. CLOSE and the KEEP amend now both store
  `current_best`'s cumulative launch, and a row is replaced at equal
  throughput as well as higher, so the next session that reaches a row's
  recorded throughput repairs a row 1.2.0 wrote.

- **A server that dies while its profile window is open is the profiler's
  failure, not the candidate's.** A multi-branch PROFILE test whose server
  died between `/start_profile` and the window's close, with no failure the
  logs pin on the candidate, now ends as an infrastructure failure
  `profiler_died: <detail>`, retried once on another node. Before, the death
  read as an unclear `python_exception`, the profile ran again and died at the
  same point, and the profiled commit was recorded `candidate_failed`.

- **A round whose point names no `PORT` boots on a free port, not 8888.**
  Profile and roofline rounds, integrate benches of AgentX points and
  concurrency-sweep restarts now listen on a port picked free when the point
  names none. Before, on a host where
  another tenant held 8888, they failed at once with `port_in_use`, so such a
  session never captured a profile trace.

- **A hosted attempt the host ends keeps its rounds' logs.** When a hosted
  multi-branch test times out, is stopped or fails without a result, the
  attempt directory now holds the runner's files from the whole round tree
  (server and client logs, phase marks, `launch.json`, boot stamps), each
  with a `hosted-` prefix, plus `hosted-saved-files.json` and
  `hosted-progress.json` with the last phase the runner reported; a file
  keeps at most its last 64 MiB and an attempt at most 256 MiB. Before, only
  the top-level `*.log` files were saved, so such an attempt usually left an
  empty directory.

- **A hosted runner starts on a read-only image run by a non-root account.**
  The runner's start step writes its boot log to `/runner-boot.log` (or the
  template's `boot_log`) when it can, else to `runner-boot.log` in the out
  directory; an in or scratch directory it cannot make or write ends the
  start with `runner_start_failed` and a line saying the platform must bind
  it writable. Before, the start ended with an empty reason or a bare `mkdir`
  error. A sandbox template embeds the step when it is built: rebuild the
  template to get this behavior.

- **A short hosted result download is copied again instead of ending the
  test.** When the bytes copied out of a hosted sandbox do not add up to the
  size the signed manifest lists, the file is copied up to 2 more times; a
  copy that stays short ends the attempt as an infrastructure failure
  `result_download_incomplete`, retried without blaming the node. Before, any
  size mismatch was a final `file_size_mismatch` refusal that ended the test.

- **A test runs when its Hugging Face datasets cache is read-only.** The
  `datasets` library opens lock files even to load a prepared dataset, so a
  cache on a read-only mount or owned by another account failed every AgentX
  trace load and every GSM8K evaluation with `PermissionError`. The
  measurement runner now builds a link tree of the datasets the test needs in
  its scratch and points `HF_DATASETS_CACHE` at it for the test; a writable
  cache is left as it is.

- **Native builds import torch on images that need their library path.** The
  isolated build child and a native recipe's compile now get the image's
  `LD_LIBRARY_PATH`, so on an image whose torch loads a ROCm SDK library only
  that path names, the aiter prewarm no longer fails `host torch is not a ROCm
  build`; a failed torch probe names its return code and stderr tail. The
  aiter coverage check skips the Triton and FlyDSL rows of a tuned GEMM table
  and requires their CK fallback kernel instead, so the serving preflight no
  longer moves the image's own `module_gemm_a4w4_blockscale` aside.

- **Profile rounds capture on SGLang builds that gate the profiler, and a
  refused profiler ends the round at once.** A profile round now sends the
  SGLang server's admin key with `/start_profile` and `/stop_profile`: the
  launch's own `--admin-api-key`, else a fresh key given through
  `SGLANG_ADMIN_API_KEY`. Before, newer SGLang builds answered `403
  Forbidden` and an AgentX profile replayed for about an hour without a
  trace. A `/start_profile` the server refuses now ends the round with
  `failed_step: profile_refused` in `report.json`. AgentX profile servers
  start with the server environment of their framework's shipped
  `profile_<framework>.yaml` under the point's own, so their traces include
  graph replays, and `profile_sglang.yaml` now spells
  `SGLANG_PROFILE_RECORD_SHAPES`.

- **A round no longer finds the GPUs of another server's ranks busy.** The
  pre-boot check reads each process's VRAM per GPU from the kernel
  (`/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>`), counting a GPU held above
  1 GiB. Before, it used `amd-smi process`, which reports one figure for a
  process on every card it opened: while a TP4 vLLM server ran on GPUs 0-3,
  every round on GPUs 4-7 was refused as `host_gpus_unavailable`. When the
  kernel's list cannot be read, the check falls back to `amd-smi` with one
  warning.

- **A multi-branch claim that a test carries lasts as long as the test.** The
  claim on a (commit, intent) that a queued or running test carries is held
  until the test's result completes it, or until its withdrawal or failed
  measurement releases it; nothing renews it on a timer. Before, the judge
  stopping a branch released that claim while its test still ran, the
  toolbox logged a `ClaimLost` warning every 200 s, and a claim whose
  renewals failed for 600 s lapsed, so another branch could claim and test
  the same change while it was being measured. A specialist's
  `blackboard_release` of such a claim is now refused.

- **Op shares of a multi-branch SGLang AgentX session weight prefill by the
  prompt the server computed.** SGLang rounds now record
  `prompt_tokens_total_delta` next to `cached_tokens_total_delta` under
  `prefix_cache` in `kv_metrics.json`, and the baseline lengths read them as
  the lookup/hit pair. Before, only vLLM recorded the pair, so an SGLang
  AgentX point weighted its prefill window by the full mean prompt and
  overstated it by the prefix-cache hit rate.

- **A hosted multi-branch session that lends no dev sandbox no longer needs a
  `dev` template.** A session builds dev leases only when it lends them
  (`--dev-leases` above 0, or an `--autonomous-agent`). Before, a host that
  passed a dev key without a `dev` template of the session's TP made every
  start of the toolbox fail, and the run restarted in a loop. A lending
  session is now refused before it starts (return code 2) when
  `HYPERLOOM_SANDBOX_TEMPLATES` has no `dev` template of its TP, or when the
  grant cannot hold one lease beside one test.

- **The hosted app bootstrap installs on a system Python with pip 23.0.1 or
  later.** `app_bootstrap.sh` passes `--break-system-packages` only to `pip
  install`, after the subcommand. Before, it put the option before the
  subcommand of both `pip wheel` and `pip install`, so pip refused both with
  `no such option` and the app restarted in a loop.

- **The card guard no longer refuses a multi-rank test for its own
  processes.** In a container with its own pid namespace, the guard now pairs
  each holder of a card with a process of the test by the memory that
  process's open DRM files report on that card. Before, it counted holders,
  and a rank plus a spawned child above the 1 GiB launcher allowance on one
  card ended an eight-card round as `foreign_process_on_card`. A foreign
  holder whose memory matches no process of the test is still refused.

- **Multi-branch specialists reach a gateway whose headers reference a
  credential.** `hyperloom-multibranch` (`run`, `--resume`, `final-only`,
  `hosted run`) now expands `${ANTHROPIC_API_KEY}`, `${ANTHROPIC_AUTH_TOKEN}`
  and `${OPENAI_API_KEY}` in the custom gateway headers before it starts, as
  `hyperloom optimize` already did. Before, specialists sent the reference as
  literal text, every turn was answered 401, and the session went on with
  idle cards and no error.

- **A multi-branch session directory on NFS no longer fails every SGLang
  test.** A local test sandbox, and a specialist's dev sandbox, set
  `SGLANG_JIT_CACHE_DIR` to a directory on their own temporary disk unless
  the template or the command names one. Before, SGLang's JIT cache sat below
  the sandbox's home inside the session directory, and NFS refused the
  directory rename that publishes a build.

- **A long brief line keeps its id.** A multi-branch brief line cut to fit
  keeps a trailing `[exp-...]` or `[lsn-...]` id, which the specialist needs
  to cite, revise or retire the entry.

- **A slow whole-tree `git add` no longer ends a multi-branch run before any
  specialist starts.** The specialists' source base runs its `git add` and
  `git commit` of the framework tree again when one exceeds its 300 s bound,
  up to three runs, and removes the lock files a killed run left. Before,
  one timeout (a slow spell on network storage, or two sessions building at
  once) ended the run with a bare `TimeoutExpired`.

- **A resumed specialist conversation's earlier spend is no longer counted
  again.** When a multi-branch specialist resumed its Claude conversation,
  the CLI's restored running totals were recorded as the new launch's own
  spend. The specialist rows of `llm_usage`, `spend.llm_usd` in
  `session_breakdown.json`, the spend the judge is shown and the
  `--max-llm-usd` stop now count each launch's own use. Before, a session
  whose specialists resumed reported more spend than it made, and
  `--max-llm-usd` could stop EXPLORE early.

- **The `hosted` extra keeps `e2b` below 2.67.** e2b 2.67.0 reads
  `pausedRetentionSeconds` and `expiresAt` from every sandbox detail with no
  default, and a sandbox service that does not send them fails every lookup
  with a `KeyError`, which stopped hosted runs whose app installed it.

## Hyperloom 1.2.0 release

### Release notes

The [1.2.0 release](https://github.com/AMD-AGI/Hyperloom/releases/tag/v1.2.0)
follows 1.1.5. Every round now runs through InferenceSuite: Magpie and the
`bypass` backend are removed, and a session resolves its base launch from
InferenceX or the framework's cookbook and freezes it as `base_launch.json`.
The release adds the `hyperloom-multibranch` command, sandboxes specialists
with bubblewrap where the host allows it, records each round's energy in
`power.json`, runs the agent roles on the DeepSeek Harness on request, and
recognizes the MI350X, AMD Radeon AI PRO R9600D graphics, AMD Radeon PRO W7900 and W7900D, and AMD Radeon 8060S. The validated stacks move to SGLang 0.5.23 and vLLM 0.33.0.
Sessions started by 1.1.5 or earlier cannot be resumed, and several options,
environment variables, module paths and report fields move; see the
[upgrade guide](reference/upgrade.md#upgrading-from-115) for migration steps.
The 1.1.5 known issue (a removal KEEP on a Magpie
AgentX recipe that pins golden acceptance) does not apply: that Magpie path is
gone.

### Added

- **A recipe can bound the SGLang draft its deployment runs.** A benchmark YAML
  can declare `speculative_draft_limits` (`draft_length`, `draft_tokens`,
  `topk`, each with `min` and/or `max`). An explore variant outside them is
  dropped before the round with reason `capability_unsupported`, and a launch
  outside them is refused before its server boots. SGLang's
  `--speculative-num-steps`, `--speculative-num-draft-tokens` and
  `--speculative-eagle-topk` are now read for this check, and the
  speculative-decoding specialist is told the bounds.

- **The base launch can be resolved from InferenceX at a given commit.**
  `--inferencex-commit SHA` on `hyperloom optimize`, `hyperloom-multibranch
  run` and `python -m inference_suite resolve`, and
  `multibranch.inferencex_commit` in a hosted run's campaign spec, read
  InferenceX at that commit (a full sha, or a prefix of 7 or more hex digits; a pull request's
  head commit included) instead of the head of `main`, so a session can match
  a CI run; `base_launch.json` records the full sha. The cookbooks, vLLM
  recipes and ATOM catalog are
  still read at `main`, and a resumed session keeps its frozen base. A commit
  InferenceX does not have, or one that lacks the functions the resolver runs
  (such as `acceptance_length`), is refused before the session starts,
  naming what it lacks; resolve that
  base elsewhere and pass the frozen `base_launch.json` as
  `--reference-script`. A hosted run whose spec value is no commit ends for
  good with exit 2, and one whose commit is refused with exit 1, as `run`
  does. While a commit is pinned, a fixed session never falls
  back to the default table: a source that cannot be read (InferenceX, the
  model card, a release list, a cookbook) refuses it, naming the source and its
  error, and so does no recipe serving it, naming why each source missed. See
  [Base launch](reference/inference-suite.md#base-launch).

- **A fixed-workload session resolves its base launch once and freezes it
  as `base_launch.json`.** The base comes from `--reference-script`, else
  InferenceX `main`, else the framework's cookbook `main`, else a default
  table (with a warning); omitted `--tp` or `--ep` follow the base. Resume
  reads the frozen file and never refetches. A `--reference-script` flag set
  from a shell variable, which used to be dropped silently, now exits 2, as
  does a `# hyperloom-launch-controls:` line or a launch file or default row
  that needs more GPUs than the session has; `--host`, `--port`,
  `--served-model-name` and `--result-*` are recorded as stripped. A JSON
  `base_launch.json` from an earlier session is accepted as the launch file.
  Upgrade note: a session whose state predates `base_launch.json`
  cannot be resumed; start a new one. A `current_setting.sh` that records
  launch controls no longer re-feeds as `--reference-script`. See
  [Base launch](reference/inference-suite.md#base-launch).
  A local checkpoint that records no Hugging Face id is looked up by the
  InferenceX model whose `org/repo` ends in its directory name (compared
  without case), and every later recipe source is read by that id.

- **`optimize --session-dir DIR` creates the new session in the directory you
  name.** The directory must be absolute and below `$USER_DATA_PATH`, and the
  flag cannot be combined with `--resume-from`. Without it the session
  directory is generated as before. A hosted run uses it to find its session
  again after a restart. The same change adds the campaign spec
  (`hyperloom.campaign-spec/v1`) a hosted run is given, with its JSON Schema
  and a field-by-field validator, and keeps a hosted session's
  `<session dir>/archive/` out of the session package.

- **`hyperloom hosted run` runs the legacy `optimize` flow for a hosting platform.** It reads the campaign spec and the host's
  inputs, runs `optimize` in a session directory derived from the run (a restart resumes it), and records how it ended in
  `$HYPERLOOM_STATE_DIR/exit.json`; the host restarts the run only when `final` is not true. Host-only inputs, including the
  new `HYPERLOOM_GRANT_LIMITS`, are removed from the environment before `optimize` starts. The entry runs the packaged `install.sh`
  before `optimize` on every leg; a failing installer ends the run finally. `src/hyperloom/hosted/app_bootstrap.sh`
  builds the wheel of a commit once and installs it, alone, into the image's framework Python environment; `install.sh` resolves the dependencies.

- **A single-lineage AgentX decision round that trails its reference at 1800 s is stopped.** Every AgentX measurement now records `e2e_norm_intvty_p50_1800s`, the median interactivity over the requests finished in the first 1800 s of profiling, and writes the ruling to `agentx_checkpoint.json` in the round's slot. Under `HYPERLOOM_AGENTX_EARLY_STOP=enforce`, the single-lineage default, an explore decision round that trails its reference by more than 2% there is stopped and recorded as REVERT; `shadow` only writes the ruling and `off` skips it. Replayed over 808 graded rounds, the rule stopped 196, all of them REVERT or NO_PROMOTE, and saved 99 of 812 measured hours. Before, every decision round measured for its full hour.

- **Hyperloom recognizes the MI350X, the AMD Radeon AI PRO R9600D graphics, and the AMD Radeon PRO W7900 and W7900D.** `--gpu-type mi350x`, `r9600d`, `w7900` and `w7900d` are accepted, and each board is identified from its device id or product name at its own roofline figures; a multi-branch session also takes `mi350x`. R9600D, W7900 and W7900D run with `--framework vllm` only, as R9700 does, and a vLLM session on gfx1100 resolves its base launch from the default table. KernelForge runs forge-loop campaigns on gfx1100 with RDNA 3 hardware notes, refuses `aiter`, `flydsl`, `assembly`, `gluon`, `fusion` and `ave` campaigns there, and files gfx1100 experience-KB records under `w7900`. On gfx1201 the automatic AITER FP4/MXFP4 tuners are skipped.

- **KernelForge has an AveLang backend.** `--kernel-backend ave` selects it and backend inference recognizes AveLang imports after the existing checks, so Hyperloom dispatches Ave tasks through its Forge path.

- **`HYPERLOOM_DSH_MAX_TOKENS` caps the output tokens of each DeepSeek Harness request.** It reaches the harness orchestration role and the headless `dsh` specialists; unset, the harness sends `max_tokens=256000` as before, which a gateway route with a lower output limit (for example 128000) rejected on every request. A value that is not a positive integer fails at start.

- **TraceLens fusion findings reach forge-fuse and the specialists.** When TraceLens reports any, forge-fuse's discovery prompt and the specialist prompts include them, the fusion workspace holds `fusion_hints.json`, and the fusion result records its path as `fusion_hints`. They are advisory: which chains are fused, and whether discovery runs, is decided as before.

- **A report whose validated gain holds ends with a link to the repository.** `reports/final.md` of such a session closes with one sentence asking for a star on https://github.com/AMD-AGI/Hyperloom. `final.json` and every other report are unchanged.

- **EXPLORE can drop variants before benchmarking them, on three opt-in pre-filters.**
  All are off by default. `HYPERLOOM_MEASUREMENT_STORE` names a store of
  reverted launches, and a variant whose exact launch it already reverted on
  the same stack is not measured again. `HYPERLOOM_EXPLORE_SCREEN=1` runs each
  vLLM variant on a cheap offline probe (one GPU by default) and drops one that
  reads well behind the stack. `HYPERLOOM_EXPLORE_PROJECTION=1` asks InferaSim,
  without a GPU, about variants that only move what it models (parallelism,
  concurrency, the running-batch cap, sequence lengths, dtypes) and drops those
  decisively behind. A dropped variant is a `SKIPPED_DEDUP` row naming its
  reason. The projection needs the `inferasim` extra
  (`pip install 'hyperloom-inference-optimizer[inferasim]'`, which pins
  `amd-infera[projection]==0.3.3`) and Origami, installed separately;
  `HYPERLOOM_INFERASIM_ROOT`, an Infera checkout, takes precedence over the
  package.

- **A `custom` workload can declare its own explore levers.** The
  `--benchmark-scripts-dir` can hold `levers.json`, a JSON list of variants
  that EXPLORE seeds ahead of the model's proposals (a model variant of the
  same name wins) and does not seed again once tested. A declaration no
  restart could apply, such as `extra_envs` given as a string, exits `2` at
  launch. Before, a `custom` workload gave EXPLORE nothing to sweep.

- **Orchestration can dispatch a speculative-decoding specialist.**
  `speculative_decoding_specialist` joins the specialist list and takes
  memory-bound decode; it proposes enabling or tuning speculative decoding as
  benchable variants and might download a matching drafter from Hugging Face.
  Specialists now see `HF_HOME`, `HF_HUB_CACHE`, `HF_HUB_OFFLINE` and
  `HF_ENDPOINT` (still not `HF_TOKEN`), so a non-default cache, offline mode or
  mirror applies to them too.

- **The agent roles can run on the DeepSeek Harness.**
  `INFERENCE_OPTIMIZER_AGENT_BACKEND=deepseek` runs orchestration, specialists
  (as `dsh` CLI subprocesses), TraceLens and quantization on the harness, while
  the critic stays on the side the credentials rank first, and Forge takes
  `--agent-backend deepseek` or
  `FORGE_AGENT_BACKEND=deepseek`. It needs the `deepseek` extra and the
  `OPENAI_BASE_URL` and `OPENAI_API_KEY` gateway; `DSH_MODEL` (also read from
  `.env`) picks the model, and the credential ranking never selects the
  harness on its own. With specialists enabled (`--research-lane-capacity`
  above 0), a run refuses to boot when no `dsh` is found.

- **Node power management is recorded and asserted, and a shared NPM node is refused.**
  On ROCm 7.2+ where `amd-smi` has the `node` command, the GPU power record in
  state and in the platform fingerprint gains a `node` block (`npm`,
  `node_power_limit_w`). `--node-power-management enabled|disabled` and
  `--node-power-limit-w W` refuse a launch or resume with exit `2` when the
  node differs or cannot be read; a resume that omits them re-asserts the
  launch's values. On an NPM-enabled node, a session whose visible-device mask
  leaves out some of the node's GPUs exits `2`
  (`node power management is enabled and GPU(s) ... are outside this session`)
  unless `--allow-shared-npm-node` is passed on every launch and resume, which
  records the cards left out as `shared_npm_node`. Each round's `power.json`
  says how much of the measured phase the node was held at its NPM limit, and
  logs it. Upgrade note: a session on part of an NPM-enabled node,
  including one launched under 1.1.5, now refuses on launch and resume until it
  is given every card or passes `--allow-shared-npm-node`.

- **`--gpu-sclk-max-mhz` asserts a graphics-clock limit as the power cap is asserted.**
  The limit is read with `amd-smi metric --clock`, recorded in the platform
  fingerprint, and a mismatch or a failed read refuses the launch like the cap
  and performance-level checks. Before, a clock limit set by hand left no
  trace in the records.

- **`optimize` can select plug implementations.** `--plug-profile NAME`
  (`local`, `hosted-gpu`, `hosted-cpu`), `--manifest PATH` (else
  `HYPERLOOM_MANIFEST`), repeatable `--plug SOCKET=IMPL` (over
  `HYPERLOOM_MANIFEST_OVERRIDES`) and `--plug-config SOCKET.KEY=VALUE` choose
  what fills each plug socket. A run that selects something writes
  `plugs.resolved.json` into the session, and `--resume-from` reads it back; a
  refused selection leaves the session untouched. Without these flags nothing
  changes.

- **Multi-node hand-off reads a topology file.** `TOPOLOGY_HANDOFF_FILE`
  names a `topology-handoff/v1` JSON file (`rayjob` or `infera` backend, nodes,
  GPUs per node, service URL and the active backend's block, with credentials
  as file paths) that is read instead of `INFERENCE_OPTIMIZER_MN_BACKEND` and
  `HYPERLOOM_MN_EXT_*`; when both are set and differ, the file wins with a
  warning. `INFERENCE_OPTIMIZER_NODES` and `INFERENCE_OPTIMIZER_GPUS_PER_NODE`,
  which `optimize` exports from `--nodes` and `--gpus-per-node`, win over the
  file, which fills them only when they are unset. A named file that cannot be
  used fails closed, naming the problem, with no fallback to the variables.

- **Specialists can run as a separate non-root account.**
  `HYPERLOOM_SPECIALIST_USER=<account>` runs the `claude`, `codex` and `dsh`
  specialist CLIs as that account, so they cannot read the app's files or
  credentials. Hyperloom then needs root, or `CAP_SETUID`, `CAP_SETGID` and
  `CAP_KILL`. When the account cannot be used, a specialist runs under
  bubblewrap with a warning where bubblewrap works, and fails with a specific
  error where it does not, instead of running with full access. Unset, nothing
  changes.

- **An xDiT roofline profile works on a stock xDiT image.** The profile
  round lays TraceLens's xDiT patch, chosen by the checkout's version, into the
  xDiT checkout (`/app/xDiT` by default). Before, profiling needed an image
  with the patch baked in, and a stock image only logged a warning.

- **The Radeon 8060S has a board identity.** `--gpu-type` and `GPU_TYPE`
  accept `radeon8060s` (gfx1151), detection names it instead of
  `unknown_gpu`, and its roofline uses the figures AMD publishes.

- **KernelForge runs can be collected into the Experience KB.**
  `kernelforge export-runs` writes forge-loop run logs as one document, and
  `hyperloom-kb-collect --mapping kernelforge-v1 --document <file>` collects it
  against the `kernelforge-run-v1` declaration. Each Experience carries the
  Analysis report its plan was built on (`reflection.analysis_report`; one over
  the 32 KB text limit is left out and flagged as
  `analysis_report_omitted`), and lane iterations write `lessons/iter_NNN.md`.
  Before, a later run could not read what an earlier run tried on the same
  kernel.

- **The Forge Implementer can check whether an upstream PR is already in a tree.**
  With `--pr-kb`, a resolved repository and an MCP-capable provider, the
  Implementer gets the `pr_check_inclusion` tool, answered from local git as
  `included` or `unknown` (never "absent"). The same probe runs as
  `python -m kernelforge.knowledge.pr_knowledge.inclusion --tree PATH --commit SHA --pr N [--merge-commit-sha SHA]`,
  exiting `0` for `included`, `3` for `unknown` and `2` on a usage error.

- **forge-fuse records its LLM spend.** A `forge-fuse` run writes
  `<output dir>/llm_usage.json` with the token counts, call count and cost of
  its discovery and authoring sessions, updated after each call; a nested
  forge-loop keeps its own ledger under `forge_experiments/`.

- **The installer provides Node and Codex for GEAK, and preflight checks them.**
  A GEAK session without either is refused at preflight, naming
  `GEAK_NODE_BIN` or `GEAK_CODEX_BIN`, instead of failing in KERNEL_AGENT hours
  in, and a failed GEAK run shows its error in the runner log. A run without a
  GEAK backend only gets a warning.

- **A hosted run can be stopped and watched by its host, and moved between containers.**
  `hyperloom hosted run` starts an MCP server for the host when given a port
  and `HYPERLOOM_MCP_TOKEN` (at least 16 characters, else the run is refused;
  `HYPERLOOM_MCP_HOST` defaults to `127.0.0.1`). Once `stop.json` exists, the
  coordinator stops at its next tick and every later start of the run ends at
  once with a final `exit.json`. The events plug writes the progress stream the
  host tails, a resume in a new container is confirmed before it proceeds, and
  the session package goes where `HYPERLOOM_SESSION_PACKAGE_DEST` points (the
  archive directory in a hosted run). `src/hyperloom/hosted/start.sh` starts a
  run on any framework image from a layer directory, without an image per
  framework.

`hyperloom-multibranch` is new in 1.2.0; 1.1.5 had neither the command nor
its package. The entries after the first two record how it changed on `main`
before this release, so a "Before" in them describes an earlier `main` build,
not 1.1.5.

- **`hyperloom-multibranch` runs one optimization session as several branches at once.** The new command (also `python -m hyperloom_multibranch`) is installed with Hyperloom. `run` takes a fixed workload (`--workload inferencex` or `agentx`, `--model`, `--framework`, `--gpu-type` of `mi300x`, `mi325x`, `mi350x` or `mi355x`, `--tp`, `--ep`, `--conc`) and runs PRELUDE (baseline and profile), EXPLORE, FINAL and CLOSE. In EXPLORE up to `--max-branches` (default 4) specialist branches each work in a worktree of their own, a judge opens, holds and stops them, and an integration branch merges what they keep; every test is measured through InferenceSuite on cards the session leases (`--measurement local`, or `hosted` in a grant's sandboxes) and kept or refused by a fixed rule. Before a test gets a card, the Python its patches change is compiled and imported on CPU (`merge_smoke`; `HYPERLOOM_MERGE_SMOKE=off` skips it). `--autonomous-agent SOURCE` adds a third-party agent; an adapter package declared under the `hyperloom_multibranch.component_agents` entry-point group makes it a component agent, and Hyperloom ships none. `run --resume SESSION_DIR` continues a session that stopped before FINAL without a second PRELUDE, and `final-only SESSION_DIR` finishes one that cannot be resumed. A session needs `HYPERLOOM_RSI_ARCHIVE`, the shared archive it reads earlier sessions from and archives its search tree into; `python -m hyperloom_multibranch.blackboard.rsi.lessons` lists and edits that archive's lessons. The image check runs before PRELUDE as `HYPERLOOM_IMAGE_CHECK` says (`warn`, the default, `strict` or `off`). The session writes `MB-manifest.json`, `MB-decisions.jsonl` and `MB-report.md`, stops at `--max-hours` (default 2), `--max-gpu-hours` or `--max-llm-usd`, and exits 0, 1 or 2. See [Running a multi-branch session](how-to/run-multibranch.md).

- **A hosting platform can run a multi-branch session.** `hyperloom hosted run` on a multi-branch campaign spec runs the packaged `install.sh` first (`install.log` in `$HYPERLOOM_STATE_DIR`; a failing installer ends the run for good with exit 2) and then hands the run to `hyperloom-multibranch hosted run`, which reads the campaign spec and host inputs and measures in the grant's sandboxes or, with `placement.measurement: local`, on the app container's own cards. `multibranch.reference_script` becomes the session's `--reference-script` and `hardware.ep` its `--ep`. A restart resumes a session past its baseline, up to the deadline its first start set, or finishes it; a restart that finishes a preempted session whose FINAL chose ends with exit 0 and `stop_reason: finished_after_restart`. EXPLORE ends early enough for FINAL's validation to finish inside the grant. The run refuses a spec that sets `launch.server_args` or `launch.extra_env` (exit 2), a host where its specialists cannot be isolated (exit 1, `agents cannot be isolated on this host`), and a leg whose account cannot write the runner cache or the RSI archive. The hosting layer image now ships a static, non-setuid bubblewrap as `/layer/bin/bwrap`.

- **A multi-branch session runs on MI325X.** `hyperloom-multibranch run`
  accepts `--gpu-type mi325x`. Before, it refused MI325X, a limit left from
  Magpie, which had no benchmark script of MI325X's own; InferenceSuite
  measures MI325X as it measures the other boards. A Qwen3-14B-FP8 InferenceX
  session (SGLang, TP1) and a DeepSeek-V4.1-Flash AgentX session (vLLM, TP4)
  each ran its 12 hours to the end on an 8-GPU MI325X node.

- **A multi-branch InferenceX session caches its branches' prompts for an
  hour.** Each branch's Claude CLI now runs with `CLAUDE_CODE_PROMPT_CACHE_TTL`
  and `CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL` at `1h` on an InferenceX
  workload, and at the CLI's default `5m` on an AgentX one. Either variable set
  in the session's environment wins, and now reaches a single-lineage
  specialist too. Before, the specialist allowlist dropped both, so every
  specialist ran at `5m`, and a branch that waited past 5 minutes for its test
  wrote its whole conversation to the cache again. In a 12-hour Qwen3-14B
  InferenceX session on MI325X those rewrites were 74% of the cache writes, and
  the same calls priced at `1h` cost 20% less.

- **A component agent's own commits work in an agent sandbox.** An agent
  sandbox's home, bubblewrap or hosted, has no git config and the sandbox kept
  no git identity, so a component agent that commits its own checkpoints
  failed its first commit with `Author identity unknown`, and its share branch
  never started. The sandbox's commands now carry an agent git identity
  (`hyperloom-agent`), apart from the session's own (`hyperloom-multibranch`).

- **A multi-branch AgentX session with a component agent needs no launch
  flag.** `hyperloom-multibranch run --autonomous-agent` now serves every
  component agent (an agent an installed adapter recognizes) the session's
  frozen base launch, resolved from InferenceX or the framework's cookbook,
  when neither `--agent-launch` nor `--reference-script` is given. Before, an
  AgentX branch without one of those flags was refused before PRELUDE.
  `--agent-launch` still replaces the base. A credential the base exports,
  which the session froze as its sha256, is served from the host's variable of
  the same name; a host that holds no value of it, or another one, refuses the
  agent at preflight.

- **MB records the AgentX checkpoint's ruling on its explores.** In a
  `hyperloom-multibranch` AgentX session graded on `p50_interactivity`, each
  explore test is now held to the single-lineage 1800 s checkpoint against its
  parent commit's median. By default (`HYPERLOOM_AGENTX_EARLY_STOP=shadow` for
  MB) nothing is stopped: the result carries the ruling and `MB-report.md` gets
  an "AgentX checkpoint" section with how many explores it would have stopped
  and how those ended, to decide on `enforce`. With `enforce` a trailing explore
  is stopped, not retried, and judged REGRESSED with the refusal
  `checkpoint_trailed`. Committed candidates now record
  `e2e_norm_intvty_p50_1800s`, the reference of their children. The mode is read
  once at session start and kept in `MB-manifest.json`. Confirm, integration,
  FINAL, baseline, correctness-fix and retraction tests, and sessions on
  `total_token_throughput`, are not judged. Before, an MB explore that trailed
  its parent ran its full 75-90 min with no early signal.

- **MB's AgentX bar drops to 2% and its guards follow the objective.** A
  `hyperloom-multibranch` AgentX session keeps a change on a 2% gain on its
  objective, not 3%. Under `p50_interactivity` the guards are P90 interactivity
  and total token throughput (new refusal `total_regressed`); under
  `total_token_throughput` they are P90 and P50 interactivity
  (`p50_regressed`). Output throughput no longer guards either, so
  `output_regressed` is no longer given; it is still recorded. A resumed
  session judges by the new rule. Before, a real 2-3% gain was refused, and a
  gain was held back when the replayed window's output-length mix lowered
  output throughput.

- **An MB AgentX session can be graded on total token throughput.**
  `hyperloom-multibranch run --workload agentx --agentx-objective
  total_token_throughput` keeps a change on the round's
  `total_token_throughput` instead of `e2e_norm_intvty_p50`; the default,
  `p50_interactivity`, leaves existing sessions as they were. The retest and
  the error-rate threshold are the same under either objective. The objective
  is recorded in the manifest and kept on resume; FINAL, the dashboard and
  `MB-report.md` name it, and the bar's refusal reads
  `total_throughput_gain_below_threshold`. It writes no Recipe KB record
  (`objective_not_partitioned`): the KB files AgentX records by workload, not
  objective, so its record would sit beside the interactivity champions of the
  same workload. `--agentx-objective` with `--workload inferencex` exits 2.
  Before, an operator had to patch the source to grade on total throughput.

- **An MB AgentX session's Recipe KB record carries both total throughputs.**
  The gate now records `total_token_throughput` on each AgentX judgement, so
  `total_throughput` and `baseline_total_throughput` are written beside the
  interactivity gain; before, they were always left out.

- **An autonomous agent on an AgentX session is given the gate's own round to
  measure with.** The client MB gives it is `python -m inference_suite run`
  against its server, on the session's frozen base, trace corpus, seed,
  concurrency and trace window, writing `report.json` per run. A session whose
  base or staged tools cannot run that round now refuses to start, naming why.
  Upgrade note: an `--agent-launch` file no longer takes a `client` key,
  which the gate's client always overrode; a file that names one is refused
  (`keys a launch does not: client`), so remove it.

- **`hyperloom-multibranch run` takes the operator's base launch as
  `--reference-script FILE`, with or without an autonomous agent.** It is the
  file `hyperloom optimize --reference-script` takes: a shell launch script or
  a `base_launch.json` frozen elsewhere, which the session freezes as its base
  without reading any recipe source. Before, only a session with an
  `--autonomous-agent` could take a base, as an `--agent-launch` record. Every
  component agent of such a session is served the frozen base. **Upgrade
  note:** an `--agent-launch` that is a base launch record, or any
  `--agent-launch` beside `--reference-script`, now exits 2; pass the record as
  `--reference-script`. See [Options of
  `run`](how-to/run-multibranch.md#options-of-run).

- **A local `hyperloom-multibranch run`, `run --resume` or `final-only`
  needs its
  model on the machine.** `--model` must be a checkpoint directory, or a hub id
  found under `HL_MODEL_BASE` or in the Hugging Face cache; otherwise `run`
  refuses before the session directory exists, and `run --resume` and `final-only`
  refuse a session recorded with such a model. Before, the local test's server, whose
  home is its sandbox directory, fetched the hub id from the hub.

- **A hosted `hyperloom-multibranch` run publishes its own inference_suite
  staging.** When it pins its runner cache entry, the run now also publishes
  the commit's inference_suite staging into the runner cache; a staging it
  cannot publish ends the run with exit 1 (`CacheBuildError`) before anything
  is measured. Before, a hosted runner found only the staging a `cache_build`
  run had published for the commit.

### Changed

- **A new specialist waits while the untested-proposal queue is full.** In
  FRAMEWORK_AGENT, a `specialist` delegate is refused with `policy_denied`
  rule `specialist_untested_backlog_full` while 8 proposals, twice the
  Coordinator's 4-variant automatic grid, wait for a bench: the
  `untested proposals` count of Orchestration's queued backlog. Proposals in a
  queued or running explore grid, or carried by a finished automatic one, do
  not count. Nothing is refused on the way into the queue: a specialist
  already queued or running still records every proposal it returns. Before,
  Orchestration could keep dispatching specialists faster than the benchmark
  lane benched their proposals, paying a full agent run for each while the
  proposals waited unmeasured until the macro cycle ended. The Coordinator's
  stalled-domain specialist is held back the same way; the operator-defined
  custom specialist is not.

- **Every round runs through InferenceSuite; Magpie and the `bypass` backend
  are removed.** Baseline, explore, grid, KEEP and profile rounds are
  inference_suite run directories with a `report.json`, and `failed_step`
  follows the step it names; a GEAK replay runs its own script and is not one.
  Magpie is no longer installed or imported, and no InferenceX checkout is
  configured any more: `install.sh` fetches the pinned client commit into
  `INFERENCE_SUITE_TOOL_CACHE`, and base-launch resolution reads InferenceX
  itself. `MAGPIE_*`, `HYPERLOOM_BENCHMARK_BACKEND` and
  `INFERENCEX_REF` are no longer read; `MAGPIE_EVAL_LIMIT` is now
  `HYPERLOOM_EVAL_LIMIT`. Upgrade note: hosted measurement sheets and
  result manifests are v2 and nothing reads v1 ones any more: a session
  started before this change cannot be resumed, nor its accepted results
  verified again. Build the runner cache (`cache_build`) for the new commit
  before starting hosted sessions on it; a runner whose published staging
  differs from the sheet's refuses with `preflight_mismatch`.

- **Native AgentX accuracy is a GSM8K round.** The baseline, and each
  candidate that clears the KEEP bar, runs GSM8K on a server of its own,
  graded like any lm-eval score; `--no-agentx-accuracy` turns it off. The
  request error rate is no longer an accuracy score, only the measurement's
  validity. The MLPerf backend still grades on its inline score.

- **A custom workload's quality gate can carry raw scores alone.** A
  `quality_gate` without `passed` is judged against the limits it names, else
  `lpips` 0.15, `ssim` 0.85 and `mse` 0.006; before, such a gate failed. A
  baseline whose report carries no `quality_gate` now stops the run with
  `baseline_accuracy_failed` instead of rejecting every candidate.

- **Each round records its power in one `power.json`, with energy and J per token.**
  An InferenceSuite round (and a GEAK replay) now writes `power.json` in place
  of `gpu_power.json` and `gpu_samples.csv`: every card's sysfs power,
  temperatures, clocks, voltage, busy and memory each second from the start of
  the round to its end; each card's energy accumulator at every phase mark;
  every `amd-smi metric` field every 10 s and at every mark; caps, performance
  level and DPM tables at both ends; and the node's NPM power and the CPU's
  RAPL or `amd_energy` counters where the node has them (`null` with a reason
  where it does not). The measured window's energy is computed as InferenceX
  does: `total_gpu_energy_j`, p75/p90 power, `joules_per_input_token`,
  `joules_per_output_token`, `joules_per_total_token`,
  `joules_per_successful_query`, and `power_valid` with InferenceX's reasons. The
  window now opens at the instant the phase mark carries; on an AgentX round it
  opened up to one sample interval late. `report.json` gains a `power` section,
  and a round's measurement gains `gpu_energy_j`, `gpu_power_p75_w`,
  `gpu_power_p90_w`, the four `joules_per_*` figures and `power_valid` (0/1),
  which MB rounds publish. `gpu_power_avg_w` and `gpu_power_by_gpu_w` are now
  the window's energy over its duration and are `null` when `power_valid` is 0,
  so the power budget refuses such a round as unmeasured. A card `amd-smi`
  reads as `N/A` is measured from sysfs. With configured cards, only those are
  asked whether they hold a model; another server on the node's other cards
  does not invalidate the round. `HYPERLOOM_GPU_POWER_INTERVAL_S` defaults to
  1 s; above 1.5 s it is refused and the round samples nothing. AgentX counts
  gain `input_tokens` and `output_tokens`; a report written before reads them,
  and its `power` section, as `null`.

- **Single-lineage AgentX keeps on MB's rule.** `hyperloom optimize` on an
  AgentX replay now keeps a change on a 2% P50 interactivity gain, not 3%, with
  P90 interactivity and total token throughput inside the noise band
  (`HYPERLOOM_PERF_NOISE_PCT`). An output-throughput drop alone no longer
  refuses: `output_regressed` is no longer given, `total_regressed` is new, and
  a correctness fix's guard refusal names `total_throughput` instead of
  `output_throughput`. The GEAK handoff's `workload_spec.acceptance` carries
  `min_gain_pct` 2 and the P90 guard only, since GEAK records no total-throughput
  guard. The 1800 s checkpoint's 2% early stop is unchanged. A resumed session
  judges by the new rule. Before, a real 2-3% median gain was reverted, and a
  gain was reverted when the window's output-length mix lowered output
  throughput.

- **A serving round's server runs in the interpreter its framework checks
  read.** The server now starts as `<framework_python> -m sglang.launch_server`
  (vLLM: `-m vllm.entrypoints.cli.main serve`; ATOM: `-m
  atom.entrypoints.openai_server`) instead of the base's `python3 -m ...` or
  `vllm serve` through `PATH`, which could run another install than the one the
  version probe and flag parser had validated. `launch.json` records the command
  as `entrypoint` and in `argv`, so launch digests of new rounds differ from
  earlier ones; base digests and earlier `launch.json` files read as before.
  Upgrade note: a frozen base whose entrypoint is not its framework's
  default (for example a hand-edited interpreter path) is refused as
  `config_invalid`; set `framework_python` to that interpreter instead.

- **A `custom` workload's entrypoint is named after the board itself.**
  `--benchmark-scripts-dir` is searched for `custom_<gpu-type>.sh` with the
  board as given, so `mi308x`, `mi325x` and `mi350x` now look for
  `custom_mi308x.sh`, `custom_mi325x.sh` and `custom_mi350x.sh`; they were
  folded into `custom_mi300x.sh` and `custom_mi355x.sh` before. **Upgrade
  note:** on those boards, rename the script, or keep it the only `.sh` in
  the directory; an unresolved entrypoint exits 2 at launch. See
  [Optimize a custom workload](how-to/optimize-custom-workload.md#the-entrypoint).

- **An explore variant that moves a lever its base launch pins is dropped
  before the round spends a slot on it.** When the base launch simulates
  speculative-decoding acceptance (`rejection_sample_method: synthetic`,
  `synthetic_acceptance_length`, `SGLANG_SIMULATE_ACC_LEN`), its draft and its
  simulated acceptance are pinned: a proposal that changes, removes or unsets
  one of them, or that declares an acceptance length on a base that verifies a
  real draft, is now refused by the round's pre-flight filter as a `serve_flag`
  failure naming the golden-owned key and listed in the round's skipped variants,
  where before it was admitted and then failed as the launch was materialized,
  having already taken a variant slot. The refusal at materialization stays as
  the backstop for launches the filter does not compose.

- **Bump validated vLLM stack to 0.33.0 (ROCm 10 docker) and accept the relocated graph-capture marker.**
  Switches the recommended vLLM image to `docker.io/vllm/vllm-openai-rocm:v0.33.0-rocm100`
  (docs, examples, `models.tsv`, installer hint), bumps the bare-metal defaults
  (`VLLM_VERSION=0.33.0`, `VLLM_ROCM_VARIANT=rocm72`, `VLLM_SOURCE_REF` at the `v0.33.0`
  release commit), and clears the image entrypoint in the Slurm `docker run` branch.
  The TraceLens patch check now looks for `capture_traces` in `vllm/profiler/wrapper.py`
  from vLLM 0.32, where the patch writes it, so a correctly patched tree is no longer
  rolled back. Upgrade note: move from
  `rocm/vllm:rocm10.0.0_ubuntu24.04_py3.14_pytorch_2.12.0_vllm_0.27.0` to
  `vllm/vllm-openai-rocm:v0.33.0-rocm100` (or match `VLLM_VERSION` and `VLLM_SOURCE_REF` on bare metal).

- **Bump validated SGLang stack to 0.5.23 (ROCm 10 docker).** Updates
  `SGLANG_REF`, `SGLANG_PRETEND_VERSION`, the recommended
  `lmsysorg/sglang-rocm:v0.5.23-rocm10-*-20261111` image tags, `models.tsv`,
  the quick-start `Dockerfile` and the hosted app image `Dockerfile`. These
  builds ship `fastokens`, which the DeepSeek-V4.1-Flash InferenceX recipes
  pass as their tokenizer backend, and answer `/start_profile` without an
  admin API key, so the roofline profile captures a trace. Upgrade note:
  move from `v0.5.21-rocm10-mi30x|mi35x-20261008` to
  `v0.5.23-rocm10-mi30x|mi35x-20261111` (or match `SGLANG_REF` on bare metal).

- **A Ray install is certified by Ray's own `ray start` parser**, not by the
  version of `click` it is built on. Preflight and the kernel-tools installer
  hand `ray start` a representative argv of the one Hyperloom runs on the head
  and accept the CLI exactly when it parses, so a `click` release that leaves
  the CLI working no longer triggers a reinstall or a downgrade.
  `RAY_CLI_CLICK_MAX_VERSION` is removed, superseding the 1.1.4 entry that
  introduced it; `RAY_VERSION` is still honored verbatim.

- **Code Hyperloom and KernelForge share lives in the `hyperloom_common`
  package.** `aiter_jit_cache`, `checkpoint_quant`, `coerce`, `env`,
  `fs_utils`, `git_safety`, `gpu_identity`, `io`, `jsonio`,
  `pr_monitor_urls`, `proctree`, `timeutil` and `unified_diff` move from `hyperloom.common`
  to `hyperloom_common`; `llm_config`, `llm_headers`, `llm_attribution`,
  `llm_request_hooks`, `llm_stability_env`, `token_usage`,
  `reasoning_effort` and `claude_oneshot` to `hyperloom_common.llm`. `kernelforge.tools.durable_io` is removed:
  `hyperloom_common.io` writes with `options=DURABLE` and provides
  `fsync_directory`, `fsync_tree` and `fsync_tree_directories`. Code that
  imports one of these modules must import it from its new place; no aliases
  are kept. An atomic write that asks for `fsync` or `fsync_dir` now fails
  when the flush fails instead of continuing without it. KernelForge
  recognizes AMD Radeon 8060S graphics (gfx1151) and keys its experience-KB records under
  `radeon8060s`; gfx1201 records stay under the ISA name, which more than one
  board shares.

- **Specialists run in a bubblewrap sandbox where the host allows it.** On such a host a specialist can no longer read the app's home, credentials or state, nor reach anything but the LLM endpoints and MCP servers its launch names; in a multi-branch session agent and dev sandboxes are confined too. A native build that cannot run as user 65534 compiles under bubblewrap (`bwrap+netns`). The start-up log says once how agents are isolated and the session report carries an `agent isolation:` line. Where neither the specialist account nor bubblewrap works, a run logs one WARNING and agents run unconfined, unless isolation is required (a hosted run, or `HYPERLOOM_SPECIALIST_USER` set), which refuses; a hosted container that maps only its root now starts, with its specialists under the layer's bubblewrap. A specialist that swaps its worktree for a link gets no patch collected (`worktree_refused`), and a host whose user namespace does not map the specialist account refuses the switch (`RunAsError`) instead of running it as root. `python -I -m hyperloom_common.bwrap probe` says whether a host can sandbox agents and why not. Upgrade note: a sandboxed `claude` CLI cannot read a login kept only in the app's home: such a launch runs unconfined with a WARNING, or is refused where isolation is required, until its environment carries `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `CLAUDE_CODE_OAUTH_TOKEN` or Bedrock credentials.

- **The kernel-agent env file and a shared `.env` no longer hand out credentials.** `install.sh` writes `kernel-agent.env.sh` to `${TMPDIR:-/tmp}/hyperloom-<uid>-<key>/` instead of `$USER_DATA_PATH/runtime/`, removes a copy left there, and stops when `KERNEL_AGENT_ENV` points into a directory other accounts can write; preflight, the documented source line and the slurm job refuse such a file too. A `.env` that is not private to the account, or that sets `HYPERLOOM_DOTENV_CREDENTIALS=kernel-agent-env`, lends no credential; one that another account can write also exports only listed non-credential settings with listed values. Before, every pod of the user could read the credentials in that file and replace what the next launch sourced. Upgrade note: run `install.sh` in every new container before `optimize`; one that did not now fails preflight with exit 2 instead of sourcing a file another container wrote.

- **A session on shared storage can be continued by another account of its group.** Below a setgid, group-writable directory closed to others (`2775`), the session's state, database, lock, logs, blackboard, git objects and refs, runner cache and archive are written group-writable, so `--resume-from` or a hosted restart as another account of the group reads and continues what an earlier leg left; git's own config, `HEAD` and hooks stay the creating account's. A session whose `--extra-env` or `--server-args` hold a credential keeps `state.json`, `manifest.json` and its journal owner-only, and a resume by another account is refused naming the file. A directory a leg cannot write is named up front with its owner and mode. Elsewhere modes are unchanged. Upgrade note: create the shared directories group-owned with mode `2775` once.

- **The orchestration role no longer stalls inside its own turn.** On the Claude backend an orchestration call can run 32 Claude Code turns instead of 12, so a model that talks between tool calls reaches its intent. On Codex the orchestration session runs without Codex's shell, so it cannot `sleep` in its turn while nothing is dispatched, and a timed-out turn is not retried. On DeepSeek every round opens a fresh conversation, and every DeepSeek Harness runtime compacts at a quarter of the model's window instead of 80%; a 12-hour run had spent about 403M input tokens against 167M on Claude. Codex runs no longer offer the hosted `web_search` tool, whose result a gateway fronting Claude rejected with a 400.

- **An agent backend's launch probe waits up to five minutes.** It waited 60 s, so on a gateway that took most of a minute to answer, a campaign configured for Claude or Codex switched at launch to the fallback provider's default model. A genuinely hung gateway now takes up to 300 s (or the session timeout, if shorter) to fail over; a probe the gateway rejects fails as fast as before.

- **TraceLens is pinned at `bda57c6` (1.1.5 pinned `614c597`).** Analyses gain the speculative-decoding graph merge and perf models for GLM-5.x, DeepSeek-V4-Pro and DeepSeek-V4.1-Flash kernels, and a report whose compute findings lack their Data tables is sent back for repair instead of reaching Hyperloom with no hot kernels. TraceLens's SGLang graph-capture patch now applies to SGLang 0.5.18 through 0.5.21 only: on 0.5.22 and later a profile keeps detailed annotations (before, the patch was reported `unavailable` and annotations were turned off), and the analysis reads SGLang's own `graph_capture_profile/` when `capture_traces/` holds no capture trace.

- **forge-fuse and forge-rewrite name the host's GPU.** On a host other than MI355X, the rewrite controller's operator id and task directory, forge-loop's `--gpu-type` and `--gpu-target`, and the KB identities forge-loop and forge-rewrite file under carry that host's SKU and arch (for example `mi300x`, gfx942) instead of `mi355x`, gfx950, and forge-fuse counts Gemma-style norm kernels toward `launch_bound_share`. Upgrade note: KB records such hosts filed under `mi355x` are no longer read back, and `forge-rewrite-by-flydsl` without `--gpu-target` refuses to start where neither `GPU_TARGET` nor rocminfo names exactly one GPU (it assumed gfx942).

- **A degraded trace analysis says so.** A fallback or poor-quality analysis, one with no located kernel source, a phase split the splitter could not confirm, and a roofline computed on vendor peaks after the arch microbenchmark failed (`gpu_arch_json_vendor_peak`) now appear in `trace_health_warnings`, and the roofline result reads `degraded: true`. Vendor peaks go to the session's own `gpu_arch/` directory instead of the TraceLens checkout, where one failed microbenchmark used to leave them for every later session. The trace certificate now certifies the file the analysis reads: `<trace_dir>.selfcert.json` loses its `production_*` keys, and `session_breakdown.json` v6.1 drops `trace_quality.production_selected_role` and `production_would_analyze_split_chunk`.

- **forge-loop plans each round on the decisions in force.** A round plans under the search mode and the Supervisor ruling its own iteration returned, not the previous ones. A resumed plan revision runs under its synthesis session's prompt, which roughly halves revision spend within the cache TTL and gives Codex and DeepSeek revisions their instructions. A lane candidate the tree moved past is filed under `forge_experiments/unmeasured_lanes/` and listed to later planning as `unmeasured_lane_candidates`. The plan critic answers in one structured object, and a review given only in prose is `NOT_REVIEWED` (the draft stands) instead of being read as `REVISE`. `pydantic>=2.0` is a declared dependency of the `forge` extra.

- **`session_breakdown.json` is schema 6.1, and `kernel_optimization_summary.json` is version 3.**
  `throughput_tok_s_per_gpu` in `outcome.baseline`, `outcome.final` and the
  `baseline` event is now `output_throughput` (the same whole-server value; the
  old key is no longer written), keys no producer populated are removed, and
  two unmeasured figures are `null` instead of `0`. A GEAK candidate is
  recorded at close (`close.geak_candidate`), and a kernel's
  `e2e.e2e_gain_pct` comes from the rebench, with the self-reported figure kept
  as `e2e.self_reported_e2e_gain_pct`. In `kernel_optimization_summary.json`,
  `totals` counts `claimed`, `adopted`, `rejected`, `failed`, `needs_review`
  and `not_dispatched`, `rejection_breakdown` is gone and `by_kernel` has one
  row per candidate. Upgrade note: readers must accept both throughput
  keys, since 6.0 documents and those exported by 1.1.x keep the old one.

- **A candidate whose patches the tree already holds ends as `already_present`, unmeasured.**
  When every patch of a FRAMEWORK upstream-PR candidate, a framework or
  explore specialist patch, or an enablement round is already in the framework
  tree and the round changes nothing else, `integrate_patch` ends with
  `status: already_present` (one `{patch, check}` row per patch) and no
  restart, benchmark or eval runs. It settles as `failed`, counts as a stall in
  the enablement lane, and writes a framework-KB row with
  `outcome: already_present` when the candidate carries a PR identity. Before,
  such a candidate was applied again and benchmarked as if it were new.

- **Preflight stops when the framework probe gives no clean answer.** Only
  a probe that exits `0` passes. A crash, a timeout or any other exit now exits
  `2` with the probe's stderr, the GPU count `rocm-smi` reports beside the
  masks in force, and `To proceed anyway, set HYPERLOOM_SKIP_FRAMEWORK_CHECK=1`.
  Before, those outcomes warned and admitted a baseline the serving stack could
  not run on any GPU.

- **`hyperloom setup` configures the Codex (OpenAI) side.** Setup offers
  Codex and asks for the OpenAI endpoint, key and model, and the bare-metal
  installer keeps a complete OpenAI side (`OPENAI_BASE_URL`, `OPENAI_API_KEY`,
  `OPENAI_CUSTOM_HEADERS`) on another host than the Anthropic side. In
  Anthropic-only mode it still drops an OpenAI side that is incomplete or whose
  URL equals `ANTHROPIC_BASE_URL`. Before, setup wrote only the Anthropic side
  and removed a separate OpenAI side; a `.env` that still holds a complete
  OpenAI route from an earlier trial now keeps it.

- **Orchestration pays for fewer uncached turns.** Session-constant blocks
  stay in the cached prompt context and the per-tick ones move into the turn
  (`tick` and `agent_last_active` now sit in an `=== Tick ===` block), so Claude
  cache reads carry across turns, and a KERNEL_AGENT tick with nothing to
  decide skips the Orchestration turn; a resumed session always gets one turn
  first.

- **The orchestration model can no longer close a run.** An escalate hint
  outside the vocabulary is refused (`policy_denied`,
  `escalate_hint_not_in_vocab`), and the workflow-evaluation v3 schema drops
  the `skip_to_close` hint and the `sweep_closeout_status`,
  `session_remaining_sec`, `cycle_reloop_min_remaining_sec` and
  `baseline_tput` inputs. `install.sh` now pins each dirty framework checkout
  to a detached `Hyperloom image baseline` commit, so `git status` is clean
  before a session patches it; it stops with the tree untouched on unmerged
  paths or more than 256 MiB of untracked files.

- **ENABLEMENT takes authored work only from its lane.** In ENABLEMENT, a
  `specialist` or `integrate_patch` proposal is refused with
  `phase_incompatible` (hint `ENABLEMENT proposes: target_analysis`), and an
  enablement round that reaches the executor after the lane succeeded or the
  phase moved on ends `skipped`
  (`enablement lane takes no rounds in phase <phase>`), applying nothing.
  Before, such proposals were graded as performance work inside ENABLEMENT and
  kept the phase open after the anchor.

- **A failed PRELUDE baseline stops at the optimization reserve, and baseline pricing leaves the eval out.**
  Once the baseline has failed in a leg and PRELUDE has spent everything
  outside the optimization reserve, the retry is refused before ignition
  (`budget_shortfall.reason = retry_past_the_optimization_reserve`) and the
  session closes with `stop_reason = prelude_budget_exhausted`; before, the leg
  stalled. The cold round's accuracy eval is measured once
  (`eval_runtime_sec`) and no longer priced into each hot pass or retry, so a
  run whose cold round had a long eval keeps its hot pass when the budget
  covers the benchmark alone.

- **A phase is bounded only by its share of the time left.**
  FRAMEWORK_AGENT and KERNEL_AGENT lose their cross-cycle absolute cap and the
  `optimize_budget_cap`, `kernel_budget_cap` and `sweep_budget_cap` exits; each
  entry gets its share of what is left of the session, so a first entry can run
  longer than before. With the concurrency sweep off (AgentX by default, or
  `--no-enable-conc-sweep`), SWEEP's share goes to the phases that run. Before,
  a long session's first cycle could spend the cap, and every later cycle left
  the phase on its first tick and closed as `global_converged` with hours
  unused.

- **The concurrency sweep schedules pairs.** Synthetic rungs run `--conc`
  first, then low to high (MLPerf agentic sweeps stay high to low); the
  baseline arm runs first and the optimized arm only the concurrencies the
  baseline reached; a concurrency neither arm could pair is `skipped` /
  `budget_exhausted` on both. `budget_skip_reason` can be
  `first_arm_share_exhausted`, and `insufficient_remaining_for_variant` is no
  longer given. Before, the most expensive rung ran first and could take a
  long-OSL sweep's whole budget.

- **A speculative draft the pinned stack has no kernel for is refused before launch.**
  On vLLM with the `ROCM_AITER_MLA` draft backend and an FP8 KV cache, a
  two-token draft whose head count AITER builds no kernel for (a 16-head MLA
  drafter, say) is dropped from explore, or refused at launch, with reason
  `capability_unsupported`, and the remedy (pin the draft to `TRITON_MLA`) is
  in the speculative-decoding prompt. Before, the engine booted and died in
  memory profiling, spending a variant slot.

- **The trace-analysis fallback is a `non-llm` route.**
  `HYPERLOOM_TRACE_ANALYSIS_ROUTE` and the `trace_analyze` key `analysis_route`
  take `agent` (default) or `non-llm`; any other value, `bypass` included,
  fails with `invalid_analysis_route`. `tracelens_analysis --route {agent,non-llm}`
  replaces `--use-llm-orchestrator` or `--no-llm-orchestrator`, which now exit
  with `unrecognized arguments`. The `non-llm` route needs a TraceLens
  checkout. Upgrade note: the `bypass_trace_analysis` module is gone, and
  `KERNEL_AGENT_USE_LLM_ORCHESTRATOR`, `HYPERLOOM_BYPASS_STEADY_STATE`,
  `HYPERLOOM_BYPASS_CORR_WARN_PCT`, `HYPERLOOM_BYPASS_OTHERS_WARN_PCT`,
  `HYPERLOOM_TRACE_SHAPE_MANIFEST` and
  `HYPERLOOM_TRACE_SHAPE_MANIFEST_MAX_CAPTURES` are ignored.

- **Recipe KB rows key on the framework release, not the build.**
  `0.30.0+rocm723` and `v0.30.0` file under `0.30.0`, and an SGLang nightly
  under its release (`0.5.15.post1`), so a session on a rebuilt image gets an
  exact warm-start hit. Rows written under `+local` ids are reached only
  through the `compatible_framework_version` tier.

- **Install keeps installer-managed paths out of `.env`, and runtime paths follow `USER_DATA_PATH`.**
  After the next install, `.env` no longer holds installer-written
  `TRACELENS_ROOT`, `GEAK_ROOT`, `GEAK_E2E_RUNNER`, `HYPERLOOM_RUNTIME_DIR`,
  `KERNEL_AGENT_ENV` or `HYPERLOOM_ROOT`; sessions read them from the
  kernel-agent env file, so several sessions can install and run from one
  checkout by exporting their own `USER_DATA_PATH`. A
  path the operator set in `.env` is kept, and a `.env` written by
  `hyperloom setup` stays authoritative. `install.sh --check-only` exits
  non-zero with `behind the pinned revisions: <keys>` when a pinned checkout
  is not installed.

- **forge-loop skips the plan critic on rounds that continue a kept route.**
  Upgrade note: `forge-loop --resume` of a campaign whose `run_state.json`
  predates this release fails on the missing
  `round_costs.recent[].review_sec`; finish it under the build that started it.

- **Forge's Claude sessions spend fewer tokens.** Sessions make no title
  request, stream summarized thinking (so long planning turns no longer time
  out behind a gateway that drops silent streams), run the lesson-summary turn
  as a read-only continuation of the Implementer's conversation, and in a
  multi-lane round share the lane prompt prefix, starting the other lanes once
  the first answers.

- **KernelForge modules move to the restructured layout.** Workflows live
  under `kernelforge.workflows` (forge-loop in
  `kernelforge.workflows.forge_loop`, with `run_forge_loop` in its `api`
  module), `python -m kernelforge.assembly` is now
  `python -m kernelforge.kernel_backends.assembly`, and `kernelforge.llm` is
  dissolved into the packages that own its modules. Logger names follow the
  modules, so a log filter on an old name stops matching, and
  `kernelforge.__version__` is gone (use
  `importlib.metadata.version("hyperloom-inference_optimizer")`). No alias is
  kept at the old paths.

- **A profile round no longer writes into the installed vLLM or SGLang.**
  Its server imports a patched copy, so other sessions on the host keep the
  stock framework; where the patch cannot be laid, the round runs without it
  and says so (`profile_patch_not_laid`,
  `HYPERLOOM_TRACELENS_PATCH_STATUS=unavailable`). AgentX profile rounds get
  the same TraceLens patching and SGLang kernel-shape setup as fixed-sequence
  ones, and lm-eval is installed once per environment instead of per test.

- **Failures that used to be swallowed now fail their step.** A run whose
  close sequence fails exits as failed after releasing everything, a defect
  while stopping in-flight actions fails the CLI after the session lock is
  released, a raising compute-bound re-profile fails the roofline action, a
  raising round recorder fails the round, and the vLLM ROCm probe fails when
  vLLM's own platform check raises.

### Removed

- **Environment variables nothing honors any more.**
  `HYPERLOOM_SPECIALIST_PERMISSION_MODE`,
  `INFERENCE_OPTIMIZER_KERNEL_OPT_MAX_FAILURES`,
  `HYPERLOOM_ROCPROF_ROOFLINE_ENRICH`, `HYPERLOOM_ROCPROF_ROOFLINE_TIMEOUT_SEC`
  and `INFERENCE_OPTIMIZER_CLAUDE_KERNEL_EFFORT` are no longer read; a box
  that exports one starts normally and behaves as though it were unset.

- **`python -m hyperloom.inference_optimizer.framework_deps` is removed.**
  `install.sh` no longer runs that step, and the install event loses its
  `framework_deps` row, which was always `skipped`.

- **The Critic's unused request kinds and KB batch path are removed.**
  `request.json`, `judge_bundle.json` and `emit.json` lose `kind`
  (`judge_bundle.json` also `messages`, `decision` and
  `kb_priors_for_decision`), and the critic dead-letter queue no longer writes
  `batch_insert.jsonl`. Upgrade note: a leftover `batch_insert.jsonl` stays
  queued as an unknown endpoint, so clear it before upgrading a live
  critic-KB deployment.

### Resolved Issues

- **The automatic bench moves past a grid that ended without a verdict.**
  When the automatic explore grid of the untested-proposal queue's head ended
  without a verdict for any of its proposals (its round failed or was
  cancelled, or it refused every variant), the Coordinator computed the same
  head on every later tick and enqueued nothing, so every proposal behind it
  waited until a new specialist round reordered the queue or the macro cycle
  ended. The next automatic grid now takes the proposals behind it. The ones
  the ended grid carried are not benched again, and Orchestration's
  untested-proposal section names them on a line of their own instead of
  listing them as waiting.

- **A GEAK or Forge reproduction of the measured launch keeps settings whose
  names contain `TOKEN`.** The GEAK handoff's `baseline_env_spec`, the Forge
  handoff's serving context and the reference launch script now carry launch
  settings such as `SGLANG_SIMULATE_ACC_TOKEN_MODE`,
  `SGLANG_USE_AITER_FP8_PER_TOKEN` and `MAX_NUM_BATCHED_TOKENS`, and GEAK or a
  reference script may unset one. Before, any name containing `TOKEN` was taken
  for a credential: the reproduction ran without the setting the original
  launch had, so its baseline was not the measured configuration, and a GEAK
  result unsetting one was rejected. Credentials (`HF_TOKEN`,
  `AWS_SECRET_ACCESS_KEY`) are still never written into these artifacts.

- **A recipe image whose tag names no framework version holds no minimum
  version.** For an untagged image such as
  `lmsysorg/sglang-rocm:muse-spark-open`, the version InferenceSuite assumes
  (the framework's latest release at resolve time) is recorded but not held
  as a minimum, and `launch.json` reports `version_check: assumed_not_held`
  with the installed version. A version read from the image tag is held.

- **The pre-boot GPU check ignores a card another process only opened.**
  Every ROCm process opens all cards and keeps up to a few MiB on each, so the
  check counts a process as holding a card only above 1 GiB of VRAM there (or
  when `amd-smi` reports none); a scheduler or an idle server elsewhere on the
  host does not block every card. See
  [inference-suite](reference/inference-suite.md).

- **Single-lineage warm start replays a recipe that only removes launch
  options.** `hyperloom optimize` now replays a Recipe KB record whose only
  change is `remove_args`, as an MB branch writes one. Before, such a record
  was dropped as having nothing to replay.

- **A GEAK run no longer leaves processes running after KERNEL_AGENT.** The
  KERNEL phase marks every process its GEAK run starts and stops all of them
  when the run returns, times out or is cancelled, including A/B legs started
  with `setsid nohup`, so SWEEP no longer boots next to a GEAK server.
  `GEAK_TERM_GRACE_S` is removed: the outer kill is now only a backstop, and
  run_e2e's chance to flush `result.json` is the `GEAK_FLUSH_GRACE_S` window
  geak_runner already gives it before that kill.

- **`click` is held below 8.3 only where Ray 2.44.1 needs it.** 1.1.5
  installed `click<8.3.0` with Ray every time. Preflight and the kernel-tools
  installer now leave `click` as installed, and hold `click<8.3` once, then
  certify the CLI again, only when the default Ray 2.44.1 CLI fails to import
  with `click` 8.3 or newer (`ValueError: ... is not a valid Sentinel`). Every
  other failure, and any Ray set through `RAY_VERSION`, leaves `click`
  untouched. There is no setting.

- **A baseline the host has no idle GPUs for stops the run.** It fails with `host_gpus_unavailable`, naming each GPU turned down and why, and the run stops on that first refusal whatever `--enablement` says.

- **Ray no longer freezes the optimizer or tears down a working head.** Before connecting in-process, the optimizer probes the Ray head from a subprocess; a head that does not answer within `HYPERLOOM_RAY_CONNECT_PROBE_TIMEOUT_SEC` (60 s) is logged and serving and GPU work run locally, where the process used to freeze until its hard stop. A `ray status` that times out no longer stops a healthy head: the optimizer waits up to `HYPERLOOM_RAY_READY_TIMEOUT_SEC` (30 s) and restarts only a head that is down. `kill -TERM` on an optimizer that has used Ray now runs the whole CLOSE sequence and reaps the run's processes, instead of leaving servers on the GPUs and no close artifacts.

- **Boots no longer wait on the aiter JIT check.** The coverage check before the baseline server and a GEMM-tuning integrate takes seconds instead of up to 15 minutes, checks only the last tuned row of each dispatch key (on the current MI355X image warmup is back to 60-90 s from about 1100 s), and ignores tuned rows for another GPU target. The launch preflight runs under a lock in `/tmp/hyperloom-aiter-serving`, so the GEMM tuning lane and another session's preflight no longer move the same serving modules at once, and a server whose last log line is aiter's `start build` is not stopped by the silence window while it builds.

- **gemm-tune keeps its work when it runs long.** Shapes are tuned in chunks sized from the measured time per shape, finished chunks are kept, and a cut or failed chunk makes the run `partial_output`; before, a batch killed at its cap lost every finished shape. A run whose timings are all zero or infinite fails as `unmeasured_timings` instead of reporting a speedup, and a tuner uses every card it can see. Fused MoE is tuned at the tokens its lookups missed, dense demand is padded as aiter's lookup does, and a tier-3 result is written in the target table's schema.

- **GEAK reports what happened to its run.** A failed GEAK run logs its `error_class` and error, and the phase transition reads `kernel_geak_failed` instead of `kernel_no_more_leverage`. When Hyperloom's outer deadline kills a run, the result GEAK flushed is kept, and with none the run is recorded as `external_timeout`. On native AgentX the handoff declares the replayed workload (`workload_spec` of kind `agentx_trace_replay`, with the corpus and entry count the accepted round replayed), so GEAK searches on the workload Hyperloom grades.

- **Explore rounds are admitted on what they will measure.** An explore with no grid and no seed source is refused at admission instead of failing later as `empty_grid`. A new grid is queued whatever the model names it, and one that repeats queued, running or measured launches is refused naming them, so the agent no longer loops on `duplicate_idempotency_key_running`. Every turn shows each queued and running round's grid and progress, and a variant the server's argument parser refuses is recorded as `server_argv_invalid` with the parser's line. Token-named and `value: 0` framework switches now reach the bench.

- **Integrate and resume finish what they started.** A patch whose context an earlier KEEP only moved now merges instead of costing a re-author round. A resumed session finishes the KERNEL, integrate and PRELUDE work it was in, and dead specialists are retried. A bench that never reached its server ends `failed/bench_unmeasured` instead of a REVERT, and removal-only config levers are benched. A task seeded from `current_best` launches with the flags and environment the winner was measured with, and a warm-started recipe's `AITER_CONFIG_*` paths point at this run's copies of the tables instead of another session's.

- **FRAMEWORK_AGENT phases no longer stall.** After a harvested discovery round the next one is queued, and three empty or failed rounds retire discovery. A specialist whose straggler sweep runs past 60 s is harvested anyway, a slow LLM turn no longer delays booking finished tasks, and an engine that died while serving is classified `engine_execute_timeout` or `engine_runtime_death` instead of `engine_core_init`. The Critic is admitted only while a proposal awaits its verdict; before, its idle turns grew `session_breakdown.json` to 60-100 MB on a 12-hour leg. AgentX baselines now write `runtime_findings.json`, checklist hints follow the session's framework, and a resume that restores its budget no longer prints the 2.0 h default note.

- **Serving launches what was asked, on the cards it was given.** A benchmark point that sets `ROCR_VISIBLE_DEVICES` launches on those cards (`HYPERLOOM_ROCR_AUTOFILL` marks a filled mask), and a round's server is masked for ROCr as well as HIP, so parallel tests on disjoint cards no longer charge each other's cards. Deduping server arguments keeps a single-dash flag such as ATOM's `-tp 1`, which had broken every ATOM sweep baseline. A vLLM nightly that keeps its serve parser in `entrypoints.common` passes the parser check instead of stopping with `framework_version_unknown`. Applying or reverting a Python kernel patch invalidates vLLM's AOT compile cache, and integration and replay start vLLM with the TunableOp hook that produced the candidate. Servers no longer exit with `EADDRINUSE`, a second SIGTERM during shutdown no longer orphans servers, and install no longer refuses a ROCm pod as CUDA-built.

- **TraceLens analyses reach the gateway and read their report.** On a LiteLLM gateway the model id is resolved against the ids the gateway lists, so `claude-opus-5.5` and non-Claude ids such as `gpt-5.6-sol` are no longer rewritten to a form the gateway rejects. A session whose trace report is an `analysis.json` records its roofline snapshot again instead of raising `KeyError`.

- **forge-fuse and forge-loop keep work that was correct.** A forge_loop candidate whose import made the interpreter write bytecode under a protected directory is no longer rejected as `harness_tampered`, and Forge sessions that import benchmark helpers no longer abort as workspace violations. A timed-out fusion run no longer leaves a fused hook in the serving framework, a short fusion share ends with an exported keeper, and a salvaged fusion KEEP keeps its patch for integrate. FlyDSL assembly campaigns start on FlyDSL 0.3.4.1 and later.

- **A slow boot is not taken for a hung one.** Before ready, a server whose log is silent but whose process tree still uses CPU, grows its resident memory or reads its checkpoint counts as active, so a large-checkpoint boot is not stopped as `server_silent_before_ready` at the 1800 s silence bound. The launch holds the framework's own ready timeout (`VLLM_ENGINE_READY_TIMEOUT_S`, `SGLANG_WARMUP_TIMEOUT`) at the suite's. An AgentX round in which aiperf skipped requests as a context overflow is invalid, and a warmup refused for its length fails the candidate as `agentx_context_overflow`.

- **Smaller fixes.** A Codex session on a host where its sandbox cannot write the working roots fails at start naming them. A dsh session log of any schema version is read, so specialist token spend is not lost. Installer archives unpack as the installing account, so a one-id user namespace can install. An HSA queue abort is classified as a GPU fault (`hip_runtime_error`) instead of a missing kernel, and an `ImportError` quoted inside another message no longer files a crash as the candidate's `import_error`.

- **A resumed session reinstalls the kept source patches on a tree that lost them.**
  Before anything is benched, resume installs each kept `source_patch` layer
  from its snapshot, confirms every file, and on a git tree commits them so no
  candidate stashes the stack away; a layer it cannot install stops the resume
  with `patch_recovery_incomplete`, and one without a snapshot is reported as
  `source_layer_not_reproducible`. A promoted warm replay's overlays and a
  Controller KEEP's rewrite are now snapshotted and committed like an
  `integrate_patch` KEEP, and a refused warm replay whose promotion commit
  cannot be undone stops the session with `warm_replay_rollback_failed`.
  Before, a resume onto a fresh tree (a new sandbox, say) benched every later
  candidate against stock source, and even a live session benched
  `integrate_patch` candidates without the warm replay's overlays.

- **`--force-resume --target-gain <higher>` keeps optimizing.** A resume of
  a session that stopped on `target_reached` with a raised target now walks
  the phase chain until the new target or the budget is reached; before, the
  stale marker sent it from ENABLEMENT straight to SWEEP and CLOSE.

- **Explore judges a variant by what it changes about the running launch.**
  A row or warm recipe that restates the current stack is skipped
  (`baseline_noop` or `restates_baseline`) instead of costing a measurement
  (about 68 minutes under AgentX), a row repeating another row's launch is
  recorded as `round_dup` with `duplicate_of`, stack revalidations run again,
  and the automatic bench moves past restated proposals.

- **The operator's launch settings reach every candidate.** `--server-args`
  and `--extra-env` pins now apply to grid candidates benchmarked before a
  baseline is accepted; a KEEP that declares no `remove_args`, `unset_envs` or
  `args_mode` keeps the stack's replace-mode controls instead of reverting it
  to append mode; and cumulative KEEP args no longer drop a base flag that is a
  character prefix of a candidate flag (`--disable-cuda-graph` beside
  `--disable-cuda-graph-padding`). `workload_signature` now follows the AgentX
  switch, so a session with `HYPERLOOM_AGENTX=0`, or with AgentX selected only
  by `--benchmark-config`, measures its earlier explore rows once more after the
  upgrade.

- **`current_setting.sh` holds the whole launch, and `KB_STORE_TOKEN` stays out of launches.**
  `current_setting.sh` now carries every server arg the current best ran with,
  not only the optimizer's delta. `KB_STORE_TOKEN` and the
  `INFERENCE_OPTIMIZER_EXTRA_ENV` blob no longer reach the benchmark YAML, the
  launch evidence or the server's environment. Existing session directories
  are not rewritten; rotate the token if others could read them.

- **A shared recipe no longer carries the publishing run's `--context-length` and `--watchdog-timeout`.**
  A replay gets both from its own launch guards, sized for its shape; before,
  a replay at a larger shape inherited the publisher's cap and was refused.
  Records already in the KB keep the two flags until they are rewritten.

- **The local Recipe KB keeps what worked.** A CLOSE that does not beat a
  row's `best_throughput` keeps its `what_worked`, and `what_failed`
  accumulates across sessions (one row per name and reason), so the next warm
  start's `do_not_repeat` list grows. Remote mode is unchanged.

- **An AgentX benchmark's time limit grows with its concurrency.** The hard
  limit is a 1800 s boot allowance, plus (11 × `CONC` + 1) × 20 s of warmup,
  plus 3640 s of replay and profiling, plus 300 s, and never below 7800 s.
  Before, a sweep rung at `CONC` 28 was killed at 7800 s and recorded as a
  timeout.

- **Warmup and CLOSE roofline limits follow what the session measured.**
  A discarded warmup stops at the phase deadline as `phase_time_exhausted`
  instead of overrunning the phase, and CLOSE sizes its post-optimization
  roofline from the session's own roofline runtime, recording
  `insufficient_session_time` instead of a timeout on a slow board.

- **Profiles capture what they should.** A profile replays captured graphs
  node by node (`DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` on ROCm 7.1.0–7.2.3, and each
  later runtime's own switch), so the trace holds the kernels of every decode
  replay instead of one in many; a speculative-decoding server's capture
  window is divided by the tokens it emits per step, so it writes rank traces
  instead of none.

- **A vLLM server on the Rust frontend is seen as ready.** With
  `VLLM_USE_RUST_FRONTEND=1`, readiness is read from
  `OpenAI server is ready to accept requests`, which arms the post-ready stall
  gate and moves the power and KV recorders into their ready phase.

- **AITER JIT preflight keeps prewarmed modules.** On an image whose
  prewarm wrote `hyperloom-prewarm.json`, baseline and integrate preflight no
  longer move its modules aside (the skip result gains `kept_image_own`), so
  the next SGLang start does not recompile them into the 300 s watchdog, and
  bpreshuffle cktile rows are checked against their own module.

- **Trace analysis runs on no-GPU and packaged hosts and on MI355X.** A
  no-GPU host can import it, a packaged install finds the dependency checkouts
  `install.sh` made, and TraceLens analysis no longer refuses MI355X.

- **Failures are named from their evidence.** A start that dies because
  the engine's capacity does not fit (vLLM's `max_num_seqs` above what its KV
  cache holds) is `engine_capacity` with its cause line instead of
  `server_init_dead`; a `hipError` other than a missing binary is
  `hip_runtime_error` instead of `hip_kernel_missing`; `worker_crash` is
  reported only on a death marker or a signal exit; and a grid round reaped
  before its server was ready names its `server_log_path`.

- **The session report counts and labels what was recorded.** Report lines
  render each field on the axis and scope it was recorded on; dispatches,
  kernel outcomes and critic passes are counted once each (`critic.iterations`
  is ordered by `ts`); `call_count` is filled, a rebound warm replay closes
  once, and kernel gains carry their `gain_axis`.

- **Leases and processes are released when a task ends.** A task with a
  terminal row gives back its lane and GPU leases even when its teardown is
  unconfirmed. After a specialist ends, nothing it started keeps running and
  `heartbeat.json` stops claiming it runs, and a stuck specialist is reaped as
  stale from the agent CLI's own output instead of running to its deadline.
  Queued work the next phase does not admit is no longer spawned in the tick
  that lifts the exit hold, and an expired framework allocation freezes
  admissions and cancels queued work outside the next phase.

- **ENABLEMENT ends once the session anchors another way.** A session that
  enters ENABLEMENT on a boot failure and then anchors a baseline by another
  route leaves ENABLEMENT when that anchor settles and grades later patches
  against the keep threshold, and the rooflines boot with the anchor's server
  args (and its custom benchmark script). With enablement admitted, a baseline
  failure that settles in PRELUDE enters ENABLEMENT instead of stopping the run
  with `baseline_failed`. Before, the phase lingered and the gain could be
  under-reported.

- **An authored patch that fails to apply is re-authored.** Up to the
  apply-fail cap, counted per PR candidate, with the conflict as feedback; a
  raw upstream-PR diff that does not apply starts an authoring specialist
  (`reauthor:1`). Before, the retry was dropped.

- **Long Anthropic calls finish.** Every Anthropic Messages call is
  streamed, so a reply that takes longer than a gateway's 180 s cut completes
  instead of returning 504 (the critic's long reviews were cut), and a
  connection that never came up is dialled again up to twice. Critic and
  proposal-scorer rows in `llm_calls.jsonl` now report `input_tokens` as the
  uncached share and fill the cache columns, like the other rows.

- **Quantization reruns start clean.** Each `--quantize` run works in
  `runs/<run_id>/` of the model's workspace with its own retry budget and fix
  hypotheses. Before, a rerun inherited an earlier run's exported model,
  thresholds and spent retry, so after an OOM the first failure ended it.

- **A malformed `HYPERLOOM_MN_*` restart setting fails before the restart.**
  The numeric multi-node restart settings are read by one rule, so a value
  such as `HYPERLOOM_MN_HEALTH_POLL_S=10s` is refused naming the variable
  instead of failing wherever it was first read.

- **gemm-tune ships better rows.** a8w8 blockscale bpreshuffle tuning finds
  asm split-K rows on the graph batch sizes, decode rows are re-timed in a CUDA
  graph and the fastest eligible candidate is shipped, a tuned row that beats
  the pre-run config below aiter's update bar is kept, tables gain a
  `relNormErr` column, and aiter's compare directory is found under the system
  temp directory instead of `/tmp`.

- **GPU detection ignores generic ISA names.** `forge-fuse`, `gemm-tune`
  and `roofline-ceiling` no longer take `gfx12-generic` or the first of several
  architectures rocminfo prints; they report none (gemm-tune then asks for
  `--gpu-type`). A probe string naming a longer product no longer resolves to a
  shorter board's target.

- **forge-loop and fusion gates.** A failed allclose verdict rejects a
  candidate whatever its SNR, a stop with no tracked change ends as
  `no_changes`, iteration admission honors absolute deadlines, and the
  workspace guard deletes the `.pyc` an interpreter writes under a protected
  directory instead of failing a forge_fusion author session with
  `protected ignored files changed`.

