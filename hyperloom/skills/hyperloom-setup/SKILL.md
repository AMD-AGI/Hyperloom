---
name: hyperloom-setup
description: Makes a host ready for Hyperloom 2.0 after `pip install --target .`. Runs `hyperloom setup` with the Python that serves the model, works through what it reports as not ready, and hands over to the hyperloom-optimize skill. Use when the user asks to install, set up or configure Hyperloom, or when `hyperloom check` or `hyperloom optimize` says something is missing.
---

# Set up Hyperloom 2.0

`hyperloom setup` makes one host ready to run `hyperloom optimize`. It installs the few packages a campaign's Python
lacks, stages the benchmark tools once, and verifies the rest. It installs no serving framework and keeps no
credential.

## Rules

- **Never ask for a credential in the chat, and never write one to a file.** The user exports it in their own
  shell. You only check that it is set, by name.
- **Run setup with the Python that serves the model:** the one that imports `vllm` or `sglang`. In a container
  that is the image's Python. A different Python gives a campaign that cannot serve.
- **Change nothing outside the workspace** unless the user asked. `--check-only` and `--dry-run` change nothing
  at all; start with one of them.

## Steps

1. **The workspace.** It is the directory the package was installed into:

   ```bash
   export REPO_ROOT="$(pwd -P)"
   export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
   ```

2. **The Python.** Find the one that imports the framework, and check it sees Hyperloom:

   ```bash
   PYTHON="$(command -v python3)"
   "$PYTHON" -c 'import vllm' || "$PYTHON" -c 'import sglang'
   "$PYTHON" -m hyperloom --version        # hyperloom 2.x
   ```

3. **Where sessions go.** Ask the user once where sessions and the staged tools should live, and export it. Without
   it they go to `~/hyperloom-workspace`.

   ```bash
   export USER_DATA_PATH=/path/to/hyperloom-workspace
   ```

4. **The credential.** Ask the user to export it in their shell, then check by name only:

   ```bash
   [ -n "${ANTHROPIC_API_KEY:-}${ANTHROPIC_AUTH_TOKEN:-}${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && echo set || echo missing
   ```

   A gateway also needs `ANTHROPIC_BASE_URL`.

5. **Look first, then set up.**

   ```bash
   "$PYTHON" -m hyperloom setup --check-only      # what is ready, what is not; changes nothing
   "$PYTHON" -m hyperloom setup                   # installs and stages what is missing
   ```

   Staging the benchmark tools needs the network (github.com, releases.astral.sh and PyPI) and takes some minutes
   the first time. It is done once for a workspace.

6. **Read the result.** Exit code 0 and `this host is ready` mean done. Otherwise every line marked `NOT READY`
   names one thing that is left:

   | The line says | What to do |
   | --- | --- |
   | imports none of vllm, sglang | run setup with the serving Python (step 2) |
   | lacks a package, or pip could not install it | show the user pip's output; a host with no network needs the packages installed another way |
   | the engine is not found | the wheel was built without the engine: ask the user where the engine's checkout is, and `export HYPERLOOM_ENGINE_ROOT=<it>` |
   | KernelForge does not start | run the command the line names and show the user its error; a campaign still runs without it unless it asks for KernelForge |
   | git is not on PATH | install git; a campaign keeps the served tree as a git repository |
   | the workspace is not writable | choose another `USER_DATA_PATH` |
   | a venv for staging could not be made | name a Python that has PyYAML and packaging: `export HYPERLOOM_STAGE_PYTHON=<it>` |
   | the tools could not be staged | the lines above it say why, most often the network; run setup again |
   | no LLM credential | step 4 |

7. **Hand over.** When the host is ready, use the `hyperloom-optimize` skill to check the host for a model and
   start a campaign.

## What differs from Hyperloom 1.x

- Setup installs no framework and writes no `.env`. Flags that ask for a framework install are refused by name.
- 2.0 reads no `.env`. In a workspace that has one from 1.x, run `"$PYTHON" -m hyperloom setup --migrate-env .env`
  once: it moves the installer's settings to a file under the workspace, and prints the line that loads the
  credentials from the old file into the shell. Run that line yourself only if the user agrees; never print what
  it loads.
- On a host with ROCm 7.2, `"$PYTHON" -m hyperloom setup --apply-hotfix` also applies the ROCm profiler hotfix,
  as 1.x's setup did. It writes ROCm's library directory, so ask the user before running it, and run it as an
  account that may. `--verify-hotfix` only checks it.
- There is no `install.sh` to run before each launch: `hyperloom setup` once, then `hyperloom check` before a run.
