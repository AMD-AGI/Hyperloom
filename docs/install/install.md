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
- **What the directory then holds:** the package, with the engine that runs a campaign inside it, and five skills
  for a coding agent under `.claude/skills/`, `.agents/skills/` and `.cursor/skills/`: `hyperloom-setup`,
  `hyperloom-optimize`, `hyperloom-kb` and two demos, the three-hour `hyperloom-qwen3-8b-3h` and the
  twelve-hour `hyperloom-qwen3-14b-fp8-12h`.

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
`hyperloom-qwen3-8b-3h` is a three-hour demo, a first campaign for a new host. `hyperloom-qwen3-14b-fp8-12h` is
a twelve-hour one. An agent is never given a credential in the chat: export it in the shell.
[Run Hyperloom with a coding agent](../how-to/skills.md) says what each skill does and what a demo is.

## A host with no serving framework

On a host that has ROCm and a torch built for ROCm, and neither vLLM nor SGLang, setup installs one when asked.
A container of a framework's image needs none of this.

Run it with the host's Python that has the ROCm torch:

```bash
python3 -m hyperloom setup --install-framework vllm --dry-run     # the route it would take; it changes nothing
python3 -m hyperloom setup --install-framework vllm
python3 -m hyperloom setup --install-framework sglang
```

**What the host needs for it,** beside what the page's first section lists:

- **The network:** the framework's wheel index or its source on github.com, and PyPI.
- **For a build from source:** gcc and g++ 11.3 or later, cmake 3.26.1 or later, ninja, and ROCm's compiler
  `hipcc` with ROCm's headers. The installer names the first one it lacks and stops before it changes anything.
- **Time:** a wheel takes minutes. A build from source takes far longer, and longer still on shared storage.

**What setup does, in order:**

| Step | What happens |
| --- | --- |
| 1 | A check of the host: ROCm, the GPU, a torch built for ROCm, its libraries and toolchain |
| 2 | The framework's install, by the route that fits the host (below), with AITER matched to the installed torch |
| 3 | The ROCm profiler hotfix, only where the torch was built for ROCm 7.2. It writes ROCm's library directory, so the account must be allowed to |
| 4 | Setup's own steps of [Make the host ready, once](#make-the-host-ready-once), under the Python that serves |

**The route is the installer's choice,** from the host's ROCm and Python:

| Framework | On ROCm 7.2 | On ROCm 10 |
| --- | --- | --- |
| vLLM | its ROCm wheel, which needs Python 3.12 | a build from source at a pinned commit |
| SGLang | its ROCm wheel on Python 3.10, else a build from source | a build from source |

**Where the framework goes:**

- **SGLang** goes into the Python setup was run with.
- **vLLM** goes into an environment of its own, since its wheel pins a torch. The Python that serves is then that
  environment's. Setup carries on under it, and its last line gives the command to run Hyperloom with:

  ```bash
  /opt/hyperloom/vllm-venv/bin/python -m hyperloom check /models/my-model
  ```

  The environment need not be activated. Run with another Python, `hyperloom check` names the right one
  (`framework_python=...`), and `hyperloom optimize` refuses to start and names it too.
- **An account that cannot write `/opt/hyperloom`** names places it owns: `--vllm-venv-root` for vLLM's
  environment, `VLLM_ROOT` for the checkout a build from source is made in, and `--deps-root` for the other
  checkouts, which by default go under the workspace.

  ```bash
  export VLLM_ROOT=/data/hyperloom/vllm
  python3 -m hyperloom setup --install-framework vllm --vllm-venv-root /data/hyperloom/vllm-venv
  ```

**What a campaign then finds by itself.** Setup keeps what it found in a file of the workspace, and a campaign
takes from it the framework, ROCm's place, the framework's switch for its AMD kernels, and the checkout of a
build from source as the tree it changes. Nothing has to be exported between setup and a campaign.
`python3 -m hyperloom setup --print-env` shows what is taken.

**What has been run so far:** vLLM and SGLang, each by a build from source on ROCm 10 and each followed by a
campaign on what was built, in a container of the framework's image whose framework had been taken out. The wheel
routes on ROCm 7.2, the hotfix and a host with no AITER have not been run with Hyperloom 2.0 yet.

**A build from source leaves files of its own in the checkout** (SGLang's kernel sources for ROCm, for one). A
campaign commits what it finds uncommitted there before it starts, so that its own changes are told apart from
them.

**Known on Python 3.14:** vLLM's requirements install the `tensorizer` package, and its version 2.10.1 fails at
import there, after which a vLLM server does not start. Setup looks for it wherever vLLM and the package are both
installed, and says so in a `NOT READY` line that gives the command. vLLM serves without the package:

```bash
/opt/hyperloom/vllm-venv/bin/python -m pip uninstall -y tensorizer
```

A line of setup or of the installer that says what is missing is in
[Troubleshooting](../reference/troubleshooting.md).

## From Hyperloom 1.x

[Upgrade from Hyperloom 1.x](../reference/upgrade.md) says what stays the same, what a host needs done once, and
which flags and commands 2.0 does not take.
