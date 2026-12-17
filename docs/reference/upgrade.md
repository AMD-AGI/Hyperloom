---
myst:
    html_meta:
        "description": "What changes for a user of Hyperloom 1.x who moves to Hyperloom 2.0: what stays the same, what a host needs done once, every flag of hyperloom optimize that 2.0 records, only notes or refuses, and the commands 2.0 does not have."
        "keywords": "Hyperloom, Hyperloom 2.0, upgrade, migrate, Hyperloom 1.x, flags, refused, .env, hyperloom optimize"
---
# Upgrade from Hyperloom 1.x

Hyperloom 2.0 takes the command line of Hyperloom 1.x and leaves its files where 1.x left them. Where 2.0 cannot
do what a flag or a command asks, it says so in one line and exits with code 2, before anything is made. It never
takes a flag and does nothing.

Hyperloom 2.0 is in development. This page says what holds today.

## What stays the same

- **The command line of `hyperloom optimize`:** the model, the framework, the sizes, the concurrency, the hours, a
  target throughput, the server's arguments and environment, a reference script, a session to resume.
- **The session directory:** `$USER_DATA_PATH/<model>/<UTC>-<8 characters>/`, or the one `--session-dir` names,
  with `session_breakdown.json`, `reports/final.json`, `reports/final.md`, `current_setting.sh` and
  `patches/landed.patch`.
- **The `HYPERLOOM_LAUNCH` line** a launcher reads, and the exit codes.
- **`hyperloom check`** before a launch, with one `name=value` line for each thing it looked at.
- **`hyperloom session breakdown`, `hyperloom session state`, `hyperloom session events` and `hyperloom recover`.**
- **`hyperloom conc-sweep SESSION`,** with a new meaning: in Hyperloom 1.x it swept a session of several
  branches, and in 2.0 it sweeps a finished campaign's session over concurrencies, or carries on a sweep
  that was cut.
- **`hyperloom quantize`,** carried as it was: a request in plain words, an AMD Quark checkout named by
  `QUARK_ROOT`, and a JSON summary whose status sets the exit code. A campaign does not quantize: `--quantize`
  and `--quantize-scheme` are refused (below).
- **The base launch,** resolved from your own launch file, else from the recipe sources for the model, the
  framework and the card.
- **Every measurement is a round of InferenceSuite,** and an AgentX workload is asked for with the same
  `--benchmark-config` file.
- **`kernelforge` and the three `hyperloom-kb` commands,** carried with their packages.

## What a host needs done once

- **Export what a run needs. No `.env` file is read.** Hyperloom 1.x kept credentials and settings in the
  workspace's `.env`. For a workspace that has one, run this once:

  ```bash
  python3 -m hyperloom setup --migrate-env .env
  ```

  It moves the installer's settings to a file of its own under the workspace, says the line that exports
  `USER_DATA_PATH`, names what 2.0 has no use for, and prints one shell line that loads the credentials from the
  old file into the shell that runs it. No credential is copied or printed, and the old file is not changed.
- **Run `hyperloom setup` once, then `hyperloom check` before a launch.** There is no `install.sh` to run before
  each launch.
- **The agent runs on Claude.** A credential for it is in the environment. Another backend, by
  `INFERENCE_OPTIMIZER_AGENT_BACKEND` or by a flag, is refused.

[Environment variables](environment-variables.md) lists what 2.0 reads.

## What a campaign does differently

- **One exit code is new:** 75, when a campaign is handed over to the next job of a scheduler
  (`HYPERLOOM_JOB_MINUTES`). The next job resumes it with `--resume-from`.
- **The concurrency sweep runs when it is asked for,** with `--enable-conc-sweep` or `--conc-sweep-concs`, or
  afterwards with `hyperloom conc-sweep SESSION`. Hyperloom 1.x swept after every campaign.
- **An AgentX campaign's accuracy is scored after the campaign,** not at each change.
- **`--target-roofline` is one throughput for the whole campaign.** A session works out the roofline's ceiling
  once, at its start, and the target is that share of it. Hyperloom 1.x compared the share at each roofline
  snapshot.
- **A campaign shares its records only when the environment names where to** (`HYPERLOOM_GLOBAL_KB_URL`).
- **It serves `vllm` and `sglang`.** Another framework is refused.
- **A measured round records the power of the server's cards,** wherever `amd-smi` is, and the reports give
  the watts beside the throughput, with the tokens for each joule (`HYPERLOOM_GPU_POWER_SAMPLING=0` turns it
  off).
- **A power budget holds what is kept, and the baseline is judged at the end.** `--max-power-w` and
  `--max-per-gpu-power-w` do what they did in Hyperloom 1.x: no change is kept whose serving cards draw more,
  or whose round reported no power, and the run refuses to start where power cannot be measured. Two things
  differ. A baseline that is over the budget does not stop the run at once: the campaign runs, and its end
  has no result to deliver (`baseline_over_power_budget`, exit code 1). And with a budget a change that buys
  throughput by spending the second metric is reverted, where a campaign with no budget keeps it as a point
  of both.
- **A machine's settings are checked and recorded, and never set.** `--compute-partition-mode`,
  `--gpu-power-cap-w`, `--gpu-perf-level`, `--gpu-sclk-max-mhz`, `--node-power-management`,
  `--node-power-limit-w` and `--allow-shared-npm-node` do what they did in Hyperloom 1.x: the run refuses to
  start when the machine is not at a declared value. A card that is split is recorded, and no memory is
  checked against a partition, since 2.0 places no streams on one.

## The flags of `hyperloom optimize`

Each flag of Hyperloom 1.x is in one of four classes. A flag that is mapped does in 2.0 what it did in 1.x, and
is not listed here. The other three classes are listed whole.

### Flags 2.0 records

They are kept in the session's manifest and have no effect yet.

| Flag | The manifest's key |
| --- | --- |
| `--gpu-type` | `gpu_type` |
| `--precision` | `precision` |
| `--ep` | `ep` |
| `--gpus-per-node` | `gpus_per_node` |
| `--framework-version` | `framework_version` |
| `--inferencex-commit` | `inferencex_commit` |
| `--docker-image` | `docker_image` |

### Flags 2.0 only notes

Each turns off a part of Hyperloom 1.x's own loop. 2.0 runs none of those parts, so there is nothing to turn
off: the flag is taken, and the run says so in one line.

| Flag |
| --- |
| `--no-framework-agent` |
| `--no-framework-local-explore` |
| `--no-research-scout` |
| `--no-static-recon` |
| `--no-recipe-sediment` |
| `--no-warm-replay` |
| `--degraded-kb` |
| `--degraded-pr` |

### Flags 2.0 refuses

A command line that gives one of these ends with exit code 2 and one line for each, before anything is made.

| Flags | Why, and what to do |
| --- | --- |
| `--quantize`, `--quantize-scheme` | A campaign does not quantize. Quantize the model first with `hyperloom quantize`, then pass it as `--model`. |
| `--target-baseline-dir` | 2.0's targets are a throughput (`--target-tput`), a gain over the baseline (`--target-gain`) and a share of the roofline's ceiling (`--target-roofline`). |
| `--streams-per-partition` | 2.0 places no work on a card's partitions: it serves a model on the devices it is given. `--compute-partition-mode` still declares the mode the card is in. |
| `--max-latency-ms` | A latency budget is for a scriptable framework, as in Hyperloom 1.x, and 2.0 serves a model. |
| `--apply-gpu-power-settings` | 2.0 sets nothing on a card. Set the power cap and the performance level with `amd-smi` before the run, and declare them with `--gpu-power-cap-w` and `--gpu-perf-level`. |
| `--benchmark-scripts-dir`, `--xdit-model-name`, `--allow-mm-text-fallback`, `--no-allow-mm-text-fallback`, `--codex-model` | 2.0 runs a served text model on its own client, and its agent on Claude. |
| `--skip-variants`, `--closing-grace-sec`, `--profile-osl`, `--force-resume`, `--model-class`, `--max-ticks`, `--tick-interval-sec`, `--enablement`, `--orch-prompt`, `--custom-specialist-prompt-file`, `--custom-specialist-description`, `--warm-replay-min-confidence`, `--research-lane-capacity`, `--gpu-specialist-capacity`, `--specialist-model`, `--specialist-mcp-config`, `--research-scout`, `--research-scout-interval`, `--static-recon`, `--recipe-sediment`, `--reset-state`, `--plateau-explore-keep-gain`, `--plateau-explore-empty-streak`, `--plateau-explore-lookback`, `--phase-budget-prelude-pct`, `--phase-budget-framework-pct`, `--phase-budget-kernel-pct`, `--phase-budget-close-pct` | Each tunes Hyperloom 1.x's own loop, which 2.0 does not run. Leave it out. |

## A command 2.0 does not have yet

`hyperloom run` runs several branches of work at once. 2.0 will have it, as a flow of its workflow, and it is
not built yet: the command answers with one line that says so and exit code 2. Hyperloom 1.x starts such a run
with `hyperloom-multibranch run`, and the line gives that name and how to get the Hyperloom that has it.

## Commands 2.0 does not have

Each answers with one line and exit code 2, so a script that calls one stops at once. The line names how to get
the Hyperloom that has the command: `pip install "hyperloom-inference-optimizer<2"`. Two of them are commands of
`hyperloom-multibranch` in Hyperloom 1.x, and their line gives that name too.

| Command | In Hyperloom 1.x |
| --- | --- |
| `hyperloom final-only` | the last step of a run of several branches: `hyperloom-multibranch final-only` |
| `hyperloom review` | the review between a run's map and its branches: `hyperloom-multibranch review` |
| `hyperloom hosted` | the hosted entry |
| `hyperloom multi-node` | the commands that operate the cluster of a session on several nodes |
| `hyperloom session backfill` | a session's trace replayed into a tracing service |
| `hyperloom-multibranch` | the console script of the runs with several branches |

## A command 2.0 adds

`hyperloom engine <arguments...>` passes its arguments to the command line of the engine that runs a campaign, so
that `hyperloom` is the one entry point. The arguments, the output and the exit code are the engine's, and
`hyperloom engine --help` shows the engine's own help. A session of Hyperloom's holds the engine's: its directory
is `<session>/engine`, and its config `<session>/engine_config.json`.

## Skills

The package installs five skills into a workspace: `hyperloom-setup`, `hyperloom-optimize`, `hyperloom-kb` and
two demos, the three-hour `hyperloom-qwen3-8b-3h` and the twelve-hour `hyperloom-qwen3-14b-fp8-12h`. The
twelve-hour demo with KernelForge and the demo for a custom workload are not carried yet.
[Run Hyperloom with a coding agent](../how-to/skills.md) says what each skill does.
