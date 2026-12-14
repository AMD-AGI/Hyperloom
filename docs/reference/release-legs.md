---
myst:
    html_meta:
        "description": "The legs a Hyperloom 2.0 release is tested with: what a leg is, the leg ids the runner takes and the ones it refuses, what the caller provides, how a leg passes or fails, and a rehearsal."
        "keywords": "Hyperloom, Hyperloom 2.0, release, pre-release, leg, run-leg.sh, demo, coding agent, validation"
---
# Release test legs

A leg is one run of Hyperloom as a new user meets it: the package is installed into an empty workspace, a coding
agent is given the setup and then a demo, and the demo's campaign runs to its end. A leg passes when the
session's reports say the campaign completed. Nothing in a leg is done by hand, so a leg shows that the install,
the skills and a campaign work together on one host.

The runner is one script, `.github/pre-release/run-leg.sh`, with the prompts it gives the agent beside it under
`.github/pre-release/prompts/pre-release/`. It keeps the leg ids, the exit codes and the variables of Hyperloom
1.x's runner.

```bash
bash .github/pre-release/run-leg.sh docker-vllm-3h              # run the leg
bash .github/pre-release/run-leg.sh --resolve docker-vllm-3h    # print what the id stands for; needs no environment
```

| Exit code | Meaning |
| --- | --- |
| 0 | the leg passed |
| 1 | the leg failed: setup did not complete, no campaign was launched, or the campaign did not complete |
| 2 | the leg was not run: an id the runner does not take, something required that is missing, or a second runner on the same workspace |

## The legs

A leg id is `(baremetal|docker)-(sglang|vllm|atom)[-forge]-(3h|12h)`: where the framework comes from, the
framework, whether KernelForge takes part, and the demo's hours.

- **`docker`:** the framework's image is the container the runner is started in. The runner starts no
  container.
- **`baremetal`:** a host that has ROCm and a `python3` whose torch is built for ROCm, and no framework. The
  leg's setup installs the framework with `hyperloom setup --install-framework`, as
  [Install](../install/install.md) describes.

### Legs 2.0 runs

| Leg | Demo skill | Model |
| --- | --- | --- |
| `docker-vllm-3h` | `hyperloom-qwen3-8b-3h` | `Qwen3-8B` |
| `docker-sglang-3h` | `hyperloom-qwen3-8b-3h` | `Qwen3-8B` |
| `docker-vllm-12h` | `hyperloom-qwen3-14b-fp8-12h` | `Qwen3-14B-FP8` |
| `docker-sglang-12h` | `hyperloom-qwen3-14b-fp8-12h` | `Qwen3-14B-FP8` |
| `baremetal-vllm-3h` | `hyperloom-qwen3-8b-3h` | `Qwen3-8B` |
| `baremetal-sglang-3h` | `hyperloom-qwen3-8b-3h` | `Qwen3-8B` |
| `baremetal-vllm-12h` | `hyperloom-qwen3-14b-fp8-12h` | `Qwen3-14B-FP8` |
| `baremetal-sglang-12h` | `hyperloom-qwen3-14b-fp8-12h` | `Qwen3-14B-FP8` |

[Run Hyperloom with a coding agent](../how-to/skills.md) has each demo's settings.

- **A 12-hour leg needs an environment that lasts the whole demo.** The runner carries no campaign from one job
  of a scheduler to the next.

### Legs 2.0 does not run yet

Every other id of 1.x's matrix is refused by name, with exit code 2 and one line that says what it waits for.

| Legs | The line says | What it waits for |
| --- | --- | --- |
| every `atom` leg | `Hyperloom 2.0 serves sglang and vllm only` | nothing: 2.0 serves these two frameworks |
| every `-forge` leg | `no demo skill runs KernelForge` | a demo skill whose campaign hands kernel work to KernelForge |

## What the runner needs

The runner has no defaults for a place, a model or a credential: the caller gives each.

**The environment it is started in** is the leg's own, with the leg's GPU and no other.

- **A `docker` leg:** one container of the framework's image, whose `python3` serves the model.
- **A `baremetal` leg:** a host with ROCm and no framework, whose `python3` has a torch built for ROCm and is
  this account's to install into: SGLang is installed into it, and a vLLM install links its command there.
  The account needs no root: what an install writes elsewhere goes under `LEG_FRAMEWORK_DIR`.

| Variable | What it is |
| --- | --- |
| `CI_VERSION` | the id of this attempt, one path segment. It keys the workspace and the agent's session, so a new attempt never resumes an old conversation |
| `LEG_WORK_DIR` | a writable directory, as an absolute path. The leg's workspace is `LEG_WORK_DIR/CI_VERSION/<leg>` |
| `USER_DATA_PATH` | where Hyperloom's sessions go, as an absolute path. It must be this leg's alone: the runner judges the newest session written under it since the leg began |
| `LEG_MODEL_PATH` | the model's directory for this leg; or |
| `LEG_MODELS_DIR` | a directory that holds `Qwen3-8B/` for the 3-hour legs and `Qwen3-14B-FP8/` for the 12-hour legs |
| `CLAUDE_MODEL` | the model of the coding agent and of the campaign's own agent |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` or `CLAUDE_CODE_OAUTH_TOKEN` | a credential for the agent. A gateway also needs `ANTHROPIC_BASE_URL` |

The engine must be there too: the checkout's `arbor/` submodule, checked out, or the directory
`HYPERLOOM_ENGINE_ROOT` names.

| Optional | What it is |
| --- | --- |
| `LEG_WHEEL` | a wheel built before, installed in place of a build of the checkout. It must carry the engine, or `HYPERLOOM_ENGINE_ROOT` must name one |
| `LEG_SRC_DIR` | the tree to build and install, when it is not the one the runner is in |
| `LEG_FRAMEWORK_DIR` | a bare-metal leg: where the framework's install may write, as an absolute path this account owns; `framework/` in the leg's workspace without it. vLLM's own environment, the installer's checkouts and a build of vLLM from source go under it. A build is far quicker on the host's own disk |
| `LEG_PATH_PREFIX` | what is put before `PATH` ahead of everything else: for a scheduler whose container environment replaces the image's own `PATH` |
| `LEG_PIP` | the pip command; `python3 -m pip` without it |
| `CLAUDE_CLI_VERSION` | the version of the agent's command to install, used only when no `claude` is on `PATH` |
| `HF_TOKEN` | reaches the agent's turns when it is set; the runner logs only whether it is |
| `LEG_REHEARSAL_HOURS` | run the demo for this many hours: a rehearsal (below) |

## What a leg does

1. **It resolves the id** to a setup prompt, a demo prompt and a model, and refuses what is missing before
   anything is made.
2. **It makes the workspace** and takes a lock on it: one runner for each workspace.
3. **It installs the package** as a user does, with `pip install --target` into the workspace. Without
   `LEG_WHEEL` it builds the checkout, and the build carries the engine.
4. **Setup.** The agent is given the setup prompt in a session of its own. A turn that ends before setup is done
   is resumed with a reminder, until the agent answers `setup complete:` with the leg's scenario and framework.
   On a bare-metal leg this is where the framework is installed: the agent starts the install detached and
   watches it to its end.
5. **The demo.** The same session is given the demo prompt: follow the leg's demo skill, launch the campaign
   detached, and stop once it is running.
6. **The wait.** The runner finds the session the campaign made and reads its reports until the campaign has
   ended. A launch that left nothing behind is driven again, a bounded number of times.

- **The demo runs with the Python that serves.** A vLLM install goes into an environment of its own. The
  runner asks `hyperloom setup --print-env` which Python that is, and puts its directory first on `PATH` for
  the demo's turns, since the skills take `python3` from `PATH`.
- **Hyperloom reads no `.env`, and the runner writes none.** The credential stays in the runner's environment
  and reaches the agent's turns through it. Nothing the runner writes holds a credential's value.
- **Every turn runs with `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`.** A turn's background shells end with the
  turn, so the skills launch a campaign with `setsid nohup`.

## How a leg is judged

The engine writes a campaign's end first (`engine/exit.json`), and the front door writes the reports after it.
The runner takes `status` from `reports/final.json` once both are there and the report is not the older one. A
report somebody wrote while the campaign ran says nothing of how it ended.

The runner logs to its output and to `run-leg.log` in the workspace. Its last line says how the leg went:

| The line says | What it means |
| --- | --- |
| `PASS: the campaign completed` | the leg passed. The line gives why the campaign ended and after how long |
| `REHEARSAL PASS: the campaign completed` | a rehearsal's campaign completed. It is never the leg's pass |
| `FAIL: the campaign's status is` | the campaign ended and did not complete. `reports/final.md` in the session says why |
| `ERROR: setup stalled` | nothing was written in the workspace for longer than `LEG_SETUP_STALL_S` |
| `ERROR: setup incomplete after` | setup did not complete within its time or its turns |
| `ERROR: no session after` | the agent launched no campaign, also when driven again |
| `ERROR: the campaign had not ended within` | the campaign was still running at the leg's deadline |
| `ERROR: the install failed` | pip could not install the package. `pip-install.log` in the workspace says why |
| `ERROR: another run-leg.sh holds` | a second runner was started on the same workspace |

- **What a leg leaves:** in its workspace `run-leg.log`, the agent's output in `agent.log` and
  `pip-install.log`; under `USER_DATA_PATH` the campaign's session, with its reports.

## A rehearsal

`LEG_REHEARSAL_HOURS` gives the demo a number of hours in place of the leg's own, and changes nothing else. It
shows that a leg's environment works before a host is held for the whole demo. A rehearsal that goes well ends
with `REHEARSAL PASS`, never with `PASS`.

- **Give a rehearsal 40 minutes or more.** A campaign too short to measure its starting accuracy keeps no
  change, as [Troubleshooting](troubleshooting.md) says.

## Timing

Each is a number of seconds, but the two counts.

| Variable | Default | What it bounds |
| --- | --- | --- |
| `LEG_SETUP_DEADLINE_S` | 2700 | setup as a whole; 7200 on a bare-metal leg, whose setup may build the framework from source |
| `LEG_SETUP_STALL_S` | 600 | setup with nothing written in the workspace, under `USER_DATA_PATH` or under `LEG_FRAMEWORK_DIR`; 1800 on a bare-metal leg |
| `LEG_SETUP_MAX_TURNS` | 30 | the turns setup may take |
| `LEG_TURN_GAP_S` | 30 | the pause before a setup turn is resumed |
| `LEG_WAIT_INTERVAL_S` | 45 | the pause between two looks at the session |
| `LEG_STALL_GRACE_S` | 600 | the wait for a session before the launch is driven again |
| `LEG_DEMO_REDRIVES` | 5 | the times a launch is driven again |
| `LEG_DEADLINE_S` | the demo's hours and one more | the wait for the campaign's end |
