---
myst:
    html_meta:
        "description": "Workload parameter environment variables for Hyperloom: model shape, budget goals, GPU power settings, and phase toggles."
        "keywords": "Hyperloom, environment variables, workload, ISL, OSL, CONC, TP, EP, GPU power, phase toggles, quantization"
---
# Hyperloom Workload configuration

Set with `hyperloom run` flags. A fresh launch takes each value from its flag,
else from the default `hyperloom run --help` states; variables such as `TP` or
`FRAMEWORK` are not read. A resume (`--resume SESSION_DIR`) runs on the
settings the session recorded and takes no other option but `--extend-hours`,
`-v`, `--launch-info-file` and `--degraded-kb`. The GPU type is the label
results are filed under: `--gpu-type`, else the label of this machine's cards
(see [GPU card](env-vars-gpu-card.md)).

- **Model / workload shape:** `--model`, `--framework`, `--workload`
  (`inferencex`, `agentx` or `scriptable`), `--precision`, `--tp`, `--ep`,
  `--isl`, `--osl`, `--conc`; for an AgentX workload `--agentx-duration-sec`
  and `--agentx-objective`; for a scriptable one `--xdit-model-name`,
  `--framework-path`, `--benchmark-scripts-dir` and, for `--framework custom`
  only, `--extra-env NAME=VALUE`.
- **Base launch:** `--reference-script`, `--inferencex-commit`,
  `--pin-server-args`, `--boot-budget-sec`.
- **Goal / budget:** `--max-hours`, `--max-gpu-hours`, `--max-llm-usd`.
  `--max-latency-ms` is a ceiling on mean end-to-end latency rather than a
  target: the rule gate counts a test over it, or without a latency reading, as
  a defect whatever it gains, and holds the session's baseline to it too. It
  applies to scriptable frameworks (`xdit`, `custom`) only; the CLI refuses it for a
  serving framework. `--max-power-w` is the same kind of constraint on the
  serving GPUs' total mean power, for the serving frameworks (refused on a
  scriptable one, which runs no server to sample), and `--max-per-gpu-power-w W`
  holds every serving card of every test to one ceiling; given both, each
  holds, and the lower binds. That power is sampled
  by Hyperloom over the measured window into each round's `power.json`;
  `HYPERLOOM_GPU_POWER_SAMPLING=0` turns the sampler off (the round then falls
  back to the benchmark report's reading, and either power budget is refused at
  launch, since it could not be measured) and `HYPERLOOM_GPU_POWER_INTERVAL_S`
  sets the cadence of its sysfs reads (default 1 s; below 0.5 s it is raised to
  0.5 s; above 1.5 s it is refused and the round samples nothing, since a late
  read can put two samples two intervals apart and a gap over 3 s invalidates the
  window's energy).
- **GPU power settings:** `--gpu-power-cap-w`, `--gpu-perf-level`,
  `--gpu-sclk-max-mhz`, `--compute-partition-mode`. Asserted by default: set
  them with `amd-smi set` before launch. A session measured on this machine
  does not start, and every test's runner refuses to measure, on a card that
  differs; what each test's cards report is recorded either way.
  `--apply-gpu-power-settings` is the command's, not the session's: `run`,
  `run --resume`, `final-only` and `conc-sweep` each take it again to set the
  declared cap and perf level (never the clock limit or the partition mode) on
  the cards of that command's integer visible-device mask, and put the
  originals back when the command ends; it needs root (records under
  `/var/tmp/hyperloom/gpu_power_settings/`). See
  [Letting the command set the cards](../../how-to/run-multibranch.md#letting-the-command-set-the-cards).
- **Node power management (MI350 series):** `--node-power-management`
  (`enabled` / `disabled`), `--node-power-limit-w`. Asserted like the GPU power
  settings against `amd-smi node -p`, never set by the session: NPM is set on
  the BMC. With NPM enabled, a test that holds only some of the node's GPUs is
  refused; `--allow-shared-npm-node` measures anyway and records the cards
  outside each test. The session keeps it: a resume needs no option.
- **Phases:** `--no-source-changes`, `--stop-after-map`, `--degraded-kb`, and
  the concurrency sweep after CLOSE: `--enable-conc-sweep` /
  `--no-enable-conc-sweep`, `--conc-sweep-concs`, `--conc-sweep-parallel`.
- **Branches and specialists:** `--max-branches`, `--max-parallel-tests`,
  `--max-k-per-branch`, `--dev-leases`, `--specialist-prompt FILE` (a direction
  for one specialist; repeatable), `--reference NAME=DIR`,
  `--kernel-optimizer`, `--judge-interval-sec`, `--playbook`, and for component
  agents `--autonomous-agent`, the `--agent-*` flags and `--no-review-gate`.
- **Where tests run:** `--measurement` (`local` or `hosted`).
- **Session / resume:** `--resume`, `--extend-hours`.
- **Quantization:** run `hyperloom quantize` before the session.

One variable bounds the shape a launch takes:

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_PROFILE_MAX_STEPS_CAP` | `128` | Most steps a profile round captures; the profile OSL is lowered until its steady state fits. |

Run `hyperloom run --help` for the exhaustive flag list.

The prompts of a fixed workload have no flag; they are read from the environment of `hyperloom run` (its shell
alone) into every rendered point:

| Variable | Default | Description |
|---|---|---|
| `DATASET_PATH` | Unset (InferenceX's random prompts of `ISL` tokens) | Absolute path of a JSONL file of real prompts every fixed round sends instead, each line a `prompt` string or a `turns` list whose first turn is sent. Every measured round sends the whole file once, at every concurrency level: its request count is the number of prompts in the file, counted when the point is rendered, and a file that cannot be read there, or a line that holds no prompt, fails the render naming the file, before any round. `NUM_PROMPTS` is not read from the environment. The round reads the file again before it starts its server, and refuses as `config_invalid` a path that is not absolute or a file it cannot read where it runs. A prompt the server answers with a 4xx status fails the round, naming the prompt's line. A session records the value exported when `hyperloom run` starts, and every leg, a `--resume` too, sends that file or none; a session with a dataset is kept out of the Recipe KB and the Experience KB's random-prompt identity. The process that runs `hyperloom run` renders every point, on the hosted backend too, so the file must be readable there as well as where the test runs; a session that cannot count it does not start. A test whose runner bubblewrap confines reads it only in a tree its sandbox shows, such as the model directory or the Hugging Face hub cache. See [InferenceSuite benchmark rounds](../inference-suite.md#launch-layers). |
