---
myst:
    html_meta:
        "description": "Workload environment variables for Hyperloom: the profile step cap, the GPU power sampler, and the prompts and client of a fixed workload. The workload itself is set with hyperloom run flags."
        "keywords": "Hyperloom, environment variables, workload, HYPERLOOM_PROFILE_MAX_STEPS_CAP, HYPERLOOM_GPU_POWER_SAMPLING, HYPERLOOM_GPU_POWER_INTERVAL_S, DATASET_PATH, HYPERLOOM_CLIENT_COMMAND"
---
# Hyperloom Workload configuration

The model, workload shape, base launch, budget, declared GPU settings, phases and branches of a session are set
with `hyperloom run` flags, not variables: a fresh launch takes each value from its flag, else from the default
`hyperloom run --help` states, and variables such as `TP` or `FRAMEWORK` are not read. A resume runs on the settings
the session recorded. The options are described in
[Options of `run`](../../how-to/run-multibranch.md#options-of-run) and
[Resuming a stopped session](../../how-to/run-multibranch.md#resuming-a-stopped-session); the GPU type is covered on
[GPU card](env-vars-gpu-card.md).

These variables bound a profile round and set the GPU power sampler:

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_PROFILE_MAX_STEPS_CAP` | `128` | Most steps a profile round captures; the profile OSL is lowered until its steady state fits. |
| `HYPERLOOM_GPU_POWER_SAMPLING` | On | `0` turns off the sampler that records each round's GPU power over its measured window into `power.json`. The round then falls back to the benchmark report's reading, and a power budget (`--max-power-w`, `--max-per-gpu-power-w`) is refused at launch, since it could not be measured. See [Power budget](../../how-to/run-multibranch.md#power-budget). |
| `HYPERLOOM_GPU_POWER_INTERVAL_S` | `1` | Seconds between the sampler's sysfs reads. Below 0.5 s it is raised to 0.5 s; above 1.5 s it is refused and the round samples nothing, since a late read can put two samples two intervals apart and a gap over 3 s invalidates the window's energy. |

The prompts and the client of a fixed workload have no flag; they are read from the environment of `hyperloom run`, or from a
`.env` only this account can write, into every rendered point:

| Variable | Default | Description |
|---|---|---|
| `DATASET_PATH` | Unset (InferenceX's random prompts of `ISL` tokens) | Absolute path of a JSONL file of real prompts every fixed round sends instead, each line a `prompt` string or a `turns` list whose first turn is sent. Every measured round sends the whole file once, at every concurrency level: its request count is the number of prompts in the file, counted when the point is rendered, and a file that cannot be read there, or a line that holds no prompt, fails the render naming the file, before any round. `NUM_PROMPTS` is not read from the environment. The round reads the file again before it starts its server, and refuses as `config_invalid` a path that is not absolute or a file it cannot read where it runs. A prompt the server answers with a 4xx status fails the round, naming the prompt's line. A session records the value exported when `hyperloom run` starts, and every leg, a `--resume` too, sends that file or none; a session with a dataset is kept out of the Recipe KB's random-prompt identity. The process that runs `hyperloom run` renders every point, so the file must be readable there as well as where the test runs; a session that cannot count it does not start. A test whose runner bubblewrap confines reads it only in a tree its sandbox shows, such as the model directory or the Hugging Face hub cache. See [InferenceSuite benchmark rounds](../inference-suite.md#launch-layers). |
| `HYPERLOOM_CLIENT_COMMAND` | Unset (InferenceX's client, and lm-eval) | A command line whose program, named by its absolute path, measures every fixed round in place of InferenceX's client and scores its accuracy in place of lm-eval; a profile round keeps InferenceX's client. The line is split like a shell's and run without one. The program reads the server and the load from `SUITE_*` variables and writes InferenceX's result schema to the file `SUITE_RESULT_FILE` names (its contract, and the accuracy file beside it, is at the end of [report.json](../inference-suite.md)). `hyperloom run` refuses (exit 2) a program that is no executable file, a line that holds a credential (the session records it as given), a workload other than `inferencex`, and the variable together with `DATASET_PATH`, `--autonomous-agent`, `--dev-leases` or `--conc-sweep-concs`; enablement refuses it too. A session records the line exported when `hyperloom run` starts and every leg measures with it: a `--resume` may leave the variable unset, and one that sets another command is refused. Its numbers compare only with those of the same command, so the session reads and writes no Recipe KB, no RSI archive and none of the pools beside it, holds no draft to InferenceX's golden acceptance, FINAL measures at the one `--conc`, and no sweep follows CLOSE. A confined test shows the program's directory, its `#!` interpreter and each absolute path an argument names, read-only. |
