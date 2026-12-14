---
myst:
    html_meta:
        "description": "What the lines Hyperloom 2.0 prints mean and what to do: hyperloom setup's NOT READY lines, hyperloom check's answers, the refusals of hyperloom optimize, and a campaign that ends another way than expected."
        "keywords": "Hyperloom, Hyperloom 2.0, troubleshooting, NOT READY, hyperloom setup, hyperloom check, hyperloom optimize, refused, exit code"
---
# Troubleshooting

Hyperloom says what is wrong in one line, and where it can it says so before anything is made. Find the words of
the line in the first column below. A test holds every one of them to the file that prints it.

## `hyperloom setup` says `NOT READY`

Setup exits with code 1 and every line that starts `NOT READY:` names one thing that is left. Mend it and run
setup again.

| The line says | Printed by | What to do |
| --- | --- | --- |
| `imports none of` | `hyperloom/frontdoor/setup.py` | Run setup with the Python that serves the model: the one that imports vLLM or SGLang. On a host that has no framework, see [Install](../install/install.md). |
| `and --require-frameworks asks for each` | `hyperloom/frontdoor/setup.py` | One framework imports and another you asked for does not. Install it, or ask for one alone. |
| `pip could not install` | `hyperloom/frontdoor/setup.py` | pip's own lines above say why. A host with no network needs the packages installed another way. |
| `KernelForge does not start under this Python` | `hyperloom/frontdoor/setup.py` | Run the command the line gives to see its error. A campaign still runs without KernelForge unless it asks for it. |
| `git is not on PATH` | `hyperloom/frontdoor/setup.py` | Install git. A campaign keeps the served framework's tree as a git repository. |
| `cannot be made` | `hyperloom/frontdoor/setup.py` | The workspace cannot be created there. Choose another `USER_DATA_PATH`. |
| `is not writable by this account` | `hyperloom/frontdoor/setup.py` | The same: choose a workspace this account can write. |
| `is not a Python that can be run` | `hyperloom/frontdoor/setup.py` | `HYPERLOOM_STAGE_PYTHON` must name a Python this account can run. Unset it and setup makes a venv of its own. |
| `the bench's tools are not staged at` | `hyperloom/frontdoor/setup.py` | What `--check-only` says before a first setup. Run `hyperloom setup`. |
| `the bench's tools could not be staged at` | `hyperloom/frontdoor/setup.py` | The lines above it say why, most often the network. Staging fetches from github.com, releases.astral.sh and PyPI. Run setup again. |
| `no LLM credential is in the environment` | `hyperloom/frontdoor/setup.py` | Export a credential for the campaign's agent in this shell. The line gives the reason when it is more than none being set. Setup keeps none. |
| `campaign is refused at its start` | `hyperloom/frontdoor/setup.py` | `INFERENCE_OPTIMIZER_AGENT_BACKEND` names a backend other than Claude. Unset it. |
| `the installer did not finish for` | `hyperloom/frontdoor/setup.py` | A framework install (`--install-framework`) stopped. The installer's own lines above say why: a compiler, cmake, ninja or a ROCm header a build needs, a Python its wheel does not have, or a directory this account cannot write. For the last, name places you own; see [Install](../install/install.md). |
| `tensorizer is installed in` | `hyperloom/frontdoor/setup.py` | The `tensorizer` package, which vLLM's requirements install, fails at import under this Python, and a vLLM server may end at its start on that. vLLM serves without it: run the `pip uninstall` the line gives, then setup again. |
| `the installer's host phases did not pass` | `hyperloom/frontdoor/setup.py` | `--apply-hotfix` ran the installer's check of the host and it stopped. Its own lines above say what the host lacks. |
| `names a credential` | `hyperloom/frontdoor/setup.py` | The file setup keeps its findings in holds a credential's name. Take that line out of the file: setup keeps no credential, and a campaign reads none from it. |
| `setup installed the framework into an environment` | `hyperloom/frontdoor/setup.py` | The framework is in an environment of its own, and setup was run with another Python. Run it with the Python the line names. |

## `hyperloom check` exits with code 2

Check prints one `name=value` line for each thing it looked at, and every check runs, so one run says all that is
not ready.

| The line says | Printed by | What to do |
| --- | --- | --- |
| `model_path_missing` | `hyperloom/frontdoor/check.py` | Give the model's directory, the one that holds `config.json`. |
| `model_not_fetched` | `hyperloom/frontdoor/check.py` | The model was named by its hub id, and this host's hub cache holds no whole copy of it. Fetch the model into that cache before a campaign (the line names the cache), or give the model's directory. |
| `framework_missing` | `hyperloom/frontdoor/check.py` | Neither vLLM nor SGLang imports under this Python. Run check with the Python that serves the model. A directory that only bears the framework's name, such as its checkout, does not count. |
| `framework_python` | `hyperloom/frontdoor/check.py` | Setup installed the framework into an environment of its own. Run Hyperloom with the Python this line names. |
| `host_file_not_used` | `hyperloom/frontdoor/check.py` | A note, not a failure. Another account can write the file setup keeps its findings in, or its directory, so a campaign takes nothing from it. The line says which and why. Make both this account's alone, or run setup again in a workspace of your own. |
| `framework_refused` | `hyperloom/frontdoor/check.py` | `FRAMEWORK` names a framework 2.0 does not serve. |
| `engine_missing` | `hyperloom/frontdoor/check.py` | The engine is not found. Set `HYPERLOOM_ENGINE_ROOT` to it. |
| `python_missing` | `hyperloom/frontdoor/check.py` | This Python lacks a package the engine imports. Run `hyperloom setup`. |
| `kernel_forge_missing` | `hyperloom/frontdoor/check.py` | The run asks for KernelForge and it does not import here. Run `hyperloom setup`, or leave `KERNEL_OPT_BACKEND_ORDER` unset. |
| `git_missing` | `hyperloom/frontdoor/check.py` | Install git. |
| `credentials_missing` | `hyperloom/frontdoor/check.py` | Export a credential for the campaign's agent. The line gives the reason when it is more than none being set. |
| `agent_backend_refused` | `hyperloom/frontdoor/check.py` | `INFERENCE_OPTIMIZER_AGENT_BACKEND` names a backend other than Claude. Unset it. |
| `tool_cache_missing` | `hyperloom/frontdoor/check.py` | The benchmark tools are not staged. Run `hyperloom setup`, or name where they are with `HYPERLOOM_TOOL_CACHE`. |
| `BUSY pids` | `hyperloom/frontdoor/check.py` | A process holds memory on that GPU, and the line gives its process ids. End it, or wait for it. |
| `existing_process` | `hyperloom/frontdoor/check.py` | An optimizer, the engine or a server is left from a run before. End it. |
| `gpu_occupancy` | `hyperloom/frontdoor/check.py` | The GPUs cannot be read. The line says why. |

## `hyperloom optimize` refuses to start

A refusal is one line and exit code 2, and nothing has been made: no session, no change to the framework's tree.

| The line says | Printed by | What to do |
| --- | --- | --- |
| `the environment names no credential the campaign's agent can use` | `hyperloom/frontdoor/optimize.py` | Export a credential in this shell. `hyperloom check` says what else a campaign needs. |
| `is refused:` | `hyperloom/frontdoor/flags.py` | The command line gives a flag of Hyperloom 1.x that 2.0 does not take. The line says why; [Upgrade from Hyperloom 1.x](upgrade.md) lists them. |
| `the engine is not found` | `hyperloom/frontdoor/engine.py` | The package was built without the engine. Set `HYPERLOOM_ENGINE_ROOT` to it. |
| `is not the engine's checkout` | `hyperloom/frontdoor/engine.py` | `HYPERLOOM_ENGINE_ROOT` names a directory that is not the engine. |
| `none are staged in` | `hyperloom/frontdoor/bench.py` | The benchmark tools are not staged. Run `hyperloom setup`. |
| `into an environment of its own, and this is another Python` | `hyperloom/frontdoor/optimize.py` | Setup installed the framework into an environment of its own. Start the campaign with the Python the next line names. |
| `is not installed in this Python; give its source tree with --framework-path` | `hyperloom/frontdoor/tree.py` | The framework does not import under this Python. Use the Python that serves the model. |
| `is not writable by this account, and a campaign changes the framework's files there` | `hyperloom/frontdoor/tree.py` | A campaign changes the framework's files and commits what it keeps. Run as the account that owns the framework's tree, or give a tree you own with `--framework-path`. |
| `the cards a run sees are the ones its process sees` | `hyperloom/frontdoor/launch.py` | `--extra-env` sets a mask of the GPUs. Set it in the shell that starts the command. |
| `differs from the launch's tensor-parallel size` | `hyperloom/frontdoor/launch.py` | `--tp` and the base launch disagree. Give the launch's size. |
| `--no-source-changes needs an engine that holds a campaign to its settings` | `hyperloom/frontdoor/optimize.py` | The engine this Hyperloom runs on cannot hold a campaign to server arguments and environment variables alone: it would only ask its agent to. Use a Hyperloom whose engine has the rule, or leave the flag out. |
| `holds no session of Hyperloom 2.0` | `hyperloom/frontdoor/jobs.py` | `--resume-from` names a directory that is not a session of 2.0. |
| `the session's served tree` | `hyperloom/frontdoor/jobs.py` | A session is resumed where the framework is installed on the same path: another container of the same image. |

## A finished campaign has no result to deliver

The campaign ran to its end, and the command still exits with code 1: the reports' status is `failed`, and the
second line of `reports/final.md` says which of the two it was. A launcher that reads the exit code, or the
status, must not take such a session for a result.

| The line says | Printed by | What to do |
| --- | --- | --- |
| `the campaign measured nothing: its baseline was not counted` | `hyperloom/frontdoor/deliver.py` | Every measurement failed, the first among them: a server that does not start, a benchmark that cannot run. The engine's log, under `optimizer_runs/` in the session, has its own words for why. Mend that and start a new campaign. |
| `the launch the campaign kept failed the accuracy check` | `hyperloom/frontdoor/deliver.py` | The kept launch scores below the starting launch by more than the check allows, so it is not delivered. The session's reports and `patches/landed.patch` still say what was kept, for a person to read. |

## A campaign ends another way than expected

These four are not faults.

- **It ends before its hours are spent, with `deadline`.** The engine starts no iteration it estimates would end
  after the deadline, so the last part of the time may go unused. Nothing is wrong.
- **The report shows no gain.** The campaign kept no change: the launch is the one it started from, and
  `current_setting.sh` is that launch.
- **The report says the accuracy was not measured.** The engine measures the starting launch's accuracy only
  when half an hour is left before the deadline once the baseline is done. A campaign too short for it leaves it
  out and says so in its log, and it then keeps no change: a change's own accuracy has nothing to be held to.
  Give a campaign 40 minutes or more. An AgentX campaign is another case: its accuracy is scored once, after
  the campaign.
- **The command exits with code 75.** The campaign was handed over to the next job of a scheduler, not ended:
  resume it with `--resume-from`. The same holds when what follows a finished campaign is handed over, the
  accuracy check or the concurrency sweep, and the same `--resume-from` carries it on. See
  `HYPERLOOM_JOB_MINUTES` in [Environment variables](environment-variables.md).
