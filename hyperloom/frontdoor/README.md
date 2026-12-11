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
3. Takes the base launch, which is what the server is started with.
4. Finds the served framework's tree (`--framework-path`; else the repository the installed package is in; else the
   package's own directory), and makes it a git
   repository when it is none: the engine commits what it keeps there.
5. Makes the session directory and writes `manifest.json` and `engine_config.json`.
6. Prints the `HYPERLOOM_LAUNCH` line, in 1.x's format.
7. Runs the engine on the config until it ends, with its output on the terminal and in `optimizer_runs/`.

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

Give it one of two ways:

- `--reference-script <base_launch.json>`: a frozen base launch (`hyperloom-base-launch/1`), as a Hyperloom session
  writes one. The flags the engine places itself (host, port, model, served name, and vLLM's tensor-parallel size)
  are taken out, with the launch's own runner-owned flags and the GPU masks.
- `--server-args "<flags>"` and `--extra-env NAME=VALUE`: added after the frozen launch's, or the whole launch when
  there is none.

A run that gives neither is refused: resolving a launch from a recipe is not in 2.0 yet.

## The session directory

`$USER_DATA_PATH/<model>/<UTC>-<8 characters>/`, or `--session-dir`.

| Entry | What it is |
| --- | --- |
| `manifest.json` | the session's id, the campaign's settings, the recorded flags, each start |
| `base_launch.json` | the frozen base launch, when one was given |
| `engine_config.json` | the config the engine runs on |
| `engine/` | the engine's own session |
| `optimizer_runs/` | the engine's output, one log for each start |

`hyperloom optimize --resume-from <session>` starts the engine again on the same session. A campaign setting given
differently from the session's is refused.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | the campaign finished |
| 1 | it failed, or was stopped before its end |
| 2 | the command line was refused, or the engine refused to start |
| 3 | another process holds the session |

## Not here yet

The files a finished campaign leaves for 1.x's readers (`session_breakdown.json`, `reports/final.*`,
`current_setting.sh`), a launch resolved from a recipe, an AgentX workload, and `hyperloom check` and `setup`.
