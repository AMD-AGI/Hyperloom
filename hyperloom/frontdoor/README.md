# The front door

Hyperloom's commands, in front of the engine. `hyperloom optimize` takes the command line Hyperloom 1.x took, turns
it into the engine's config, runs the engine as a child process, and leaves a session directory in 1.x's place.

```bash
hyperloom optimize --model /models/my-model --framework vllm --tp 1 --conc 64 \
    --server-args "--max-num-seqs 256 --gpu-memory-utilization 0.9" --max-hours 2
```

## What a run does

1. Reads the command line. Each flag of 1.x is in one of four classes (below).
2. Finds the engine: `$HYPERLOOM_ENGINE_ROOT`, else `arbor/` in this tree.
3. Reads the machine's cards, and takes the base launch, which is what the server is started with.
4. Finds the served framework's tree (`--framework-path`; else the repository the installed package is in; else the
   package's own directory), and makes it a git
   repository when it is none: the engine commits what it keeps there.
5. Makes the session directory and writes `manifest.json` and `engine_config.json`.
6. Prints the `HYPERLOOM_LAUNCH` line, in 1.x's format.
7. Runs the engine on the config until it ends, with its output on the terminal and in `optimizer_runs/`.
8. Writes the deliverables from what the engine left, also when it ended badly.

Everything that can refuse a run comes before anything is made.

## The flags

| Class | What happens | Examples |
| --- | --- | --- |
| Mapped | goes into the engine's config or the session | `--model`, `--framework`, `--tp`, `--conc`, `--isl`, `--osl`, `--max-hours`, `--target-tput`, `--server-args`, `--extra-env`, `--reference-script`, `--no-kernel`, `--session-dir`, `--resume-from` |
| Recorded | kept in the manifest, with no effect yet | `--gpu-type`, `--precision`, `--ep`, `--framework-version` |
| Accepted | a switch that turns off a part of 1.x that 2.0 does not run; noted in one line | `--no-research-scout`, `--no-warm-replay` |
| Refused | 2.0 cannot do what it asks: one line that says why, and exit code 2 | `--quantize`, `--target-gain`, `--benchmark-config`, the power flags, 1.x's loop tuning |

`flags.py` has the whole table. A flag 1.x never had is the parser's error.

## The base launch

Every session has one, kept as `base_launch.json` (`hyperloom-base-launch/1`), as in 1.x. It comes from the
first of:

1. `--reference-script <base_launch.json>`: a frozen base launch, as a Hyperloom session writes one. Taken as it
   is.
2. `--reference-script <your own launch file>` (a shell script, say): `inference_suite` reads it.
3. Nothing: `inference_suite` resolves it from the recipe sources for the model, the framework and the card,
   and from its default table when no recipe serves them. This reads the sources over the network.

`--server-args "<flags>"` and `--extra-env NAME=VALUE` are added after the base launch's. The server reads the
last of a flag given twice, so they win.

- **What the engine places itself is taken out:** host, port, model, served name and vLLM's tensor-parallel
  size, with the launch's own runner-owned flags and the GPU masks.
- **The card:** a base launch is resolved for a kind of GPU. The front door reads the machine's cards for their
  label, architecture and memory; `--gpu-type` names the label when no card can be read, and wins when given.
- **The front door imports nothing of `inference_suite`:** it runs `python -m inference_suite resolve`.

## The session directory

`$USER_DATA_PATH/<model>/<UTC>-<8 characters>/`, or `--session-dir`.

| Entry | What it is |
| --- | --- |
| `manifest.json` | the session's id, the campaign's settings, the recorded flags, each start |
| `base_launch.json` | the frozen base launch, when one was given |
| `engine_config.json` | the config the engine runs on |
| `engine/` | the engine's own session |
| `optimizer_runs/` | the engine's output, one log for each start |
| `session_breakdown.json` | the session, its task, its outcome and one timeline event for each iteration (`hyperloom.session_breakdown.v6.1`) |
| `reports/final.json`, `reports/final.md` | the result in short, for a program and for a person |
| `current_setting.sh` | the launch the campaign ended on, as a script |
| `patches/landed.patch` | the source changes it kept |

`hyperloom optimize --resume-from <session>` starts the engine again on the same session. A campaign setting given
differently from the session's is refused.

## The deliverables

They are projected from the engine's records, and nothing is measured again.
`hyperloom session breakdown <session>` writes them again.

- **The throughput is the whole server's,** as in 1.x. The engine's own metric is for each GPU and is kept beside
  it, under `measured`.
- **The final figure is the last kept change's own reading,** which ran with every earlier kept change in place.
  No separate run measures the whole stack again, so `validated_total_gain_pct` is null and the gain is
  `chain_total_gain_pct`. Each reading is one replay.
- **What was not measured is null, never 0.** The engine's bench reports the median and the 90th percentile of
  latency, not the means 1.x published, so `ttft_mean_ms` and `e2el_mean_ms` are null.
- **No secret is written:** a variable whose name says it holds one is kept as a hash in the breakdown and left
  out of `current_setting.sh`, with a line that names it.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | the campaign finished |
| 1 | it failed, or was stopped before its end |
| 2 | the command line was refused, or the engine refused to start |
| 3 | another process holds the session |

## Not here yet

The bench through `inference_suite run`, an AgentX workload, a target given as a gain, and `hyperloom check` and
`setup`.
