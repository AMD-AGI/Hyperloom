---
myst:
    html_meta:
        "description": "Install Hyperloom 2.0 into a workspace, make a host ready with hyperloom setup, and check it with hyperloom check before a launch."
        "keywords": "Hyperloom, Hyperloom 2.0, install, pip, hyperloom setup, hyperloom check, workspace, ROCm, vLLM, SGLang"
---
# Install Hyperloom 2.0

Hyperloom 2.0 is in development and is not released. This page describes the install of a release. Two things
about it are not settled yet, and the page marks them: the name and version of the distribution, and where its
wheel is fetched from.

## What a host needs

- **An AMD GPU with ROCm, and a Python that serves the model:** Python 3.10 or later that imports vLLM or SGLang.
  In a container of a framework's image, that is the image's Python.
- **git** on `PATH`. A campaign keeps the served framework's tree as a git repository.
- **The network, once:** setup stages the benchmark tools from github.com, releases.astral.sh and PyPI.
- **A credential for the campaign's agent,** exported in the shell that runs Hyperloom. Hyperloom reads no `.env`
  file and keeps no credential. [Environment variables](../reference/environment-variables.md) names them.

## Install the package into a workspace

The package is installed into an empty directory, the workspace's own, with `--target`:

```bash
mkdir hyperloom && cd hyperloom
python3 -m pip install <the Hyperloom 2.0 wheel> --target .
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -m hyperloom --version
```

- **Not settled yet:** what stands for `<the Hyperloom 2.0 wheel>`, the distribution's name and version, and
  where pip fetches it from.
- **Use the Python that serves the model** for every command on this page.
- **What the directory then holds:** the package, with the engine that runs a campaign inside it, and four skills
  for a coding agent under `.claude/skills/`, `.agents/skills/` and `.cursor/skills/`: `hyperloom-setup`,
  `hyperloom-optimize`, `hyperloom-kb` and the three-hour demo, `hyperloom-qwen3-8b-3h`.

## Make the host ready, once

```bash
export USER_DATA_PATH=/path/to/hyperloom-workspace    # where sessions and the staged tools go
python3 -m hyperloom setup --check-only               # what is ready and what is not; it changes nothing
python3 -m hyperloom setup                            # installs and stages what is missing
```

Without `USER_DATA_PATH`, the workspace is `~/hyperloom-workspace`.

| Step | What setup does |
| --- | --- |
| The framework | verifies that vLLM or SGLang imports. It installs none unless asked |
| The packages | installs with pip what this Python lacks of the few a campaign needs |
| The engine and git | verifies that both are found |
| The workspace | makes it |
| The benchmark tools | stages them once, with a Python of their own. This needs the network and takes some minutes |
| The credential | verifies that one is in the environment. Setup keeps none |

Setup exits with code 0 when the host is ready and 1 when something is left. Every line that starts
`NOT READY:` names one thing that is left. Mend it and run setup again.

## Check before a launch

```bash
python3 -m hyperloom check /models/my-model
```

It prints one `name=value` line for each thing it looked at, changes nothing, and exits with code 0 when all is
ready and 2 when something is not: the model's directory, the GPUs and whether a process holds one, the
framework, the engine, git, the credential by name, and the staged tools.

## With a coding agent

The skills the install puts in the workspace do the steps of this page. Ask the agent to set up Hyperloom, and it
follows `hyperloom-setup`; `hyperloom-optimize` then checks the host for a model and starts a campaign, and
`hyperloom-qwen3-8b-3h` is a three-hour demo. An agent is never given a credential in the chat: export it in the
shell.

## A host with no serving framework

On a host that has ROCm and a torch built for ROCm, and neither vLLM nor SGLang, setup installs one when asked:

```bash
python3 -m hyperloom setup --install-framework sglang --dry-run    # what it would do; it changes nothing
python3 -m hyperloom setup --install-framework sglang
```

It needs the network, git and, for a build from source, a compiler. This part of the page is being written.

## From Hyperloom 1.x

[Upgrade from Hyperloom 1.x](../reference/upgrade.md) says what stays the same, what a host needs done once, and
which flags and commands 2.0 does not take.
