---
myst:
    html_meta:
        "description": "Run Hyperloom inside a Docker container or on bare-metal on an AMD GPU machine. Covers installing Hyperloom, configuring credentials, and running a demo."
        "keywords": "Hyperloom, Docker, container, bare metal, install, AMD GPU, MI300X, MI325X, MI355X, SGLang, vLLM, Claude, Codex, Dev Containers, Install, ROCm"
---
# Install Hyperloom on Docker or bare metal

These instructions allow you to set up and run Hyperloom inside a Docker container
or on bare-metal on an AMD GPU machine. The recommended path is to prepare a
dedicated workspace, open that directory in Claude Code or Codex and
install the wheel into the current directory with `pip install --target .`. The
source-clone path is kept at the end for developers and manual debugging.

## Pip install (recommended)

This is the recommended path to install and get started with Hyperloom. The
current directory is both the install target and the agent workspace. Prepare a
dedicated clean directory first, then open that directory in Claude Code or
Codex before running the install command.

> Recommended run mode: Docker. Running the demos inside the provided
> [ROCm container](https://rocm.docs.amd.com/projects/hyperloom/en/latest/compatibility.html#container-images)
> ships a validated ROCm + framework stack, gives reproducible results,
> and keeps your host untouched. Bare-metal mode is for advanced users: it
> depends on your host's existing ROCm/torch and installs framework components
> into your environment, which can cause environment-specific issues or
> conflicts. Docker is preferred for a validated, reproducible stack.

### Prerequisites

Before installing Hyperloom, ensure the following requirements are met.

- Python 3.10+ and `pip` on the machine where you open the workspace and run
  `pip install --target .`. This covers the Hyperloom wheel only; serving-framework
  Python constraints depend on your setup scenario below.
- Access to the Anthropic LLM provider (Claude) or the OpenAI LLM provider
  (Codex).
- A dedicated workspace directory opened in the user's agent.

### Install Hyperloom

From the agent terminal in that workspace, install the published release wheel:

```bash
pip install hyperloom-inference-optimizer==1.3.0 --target .
```

It is normal for the current directory to contain many Python package directories
after install. Do not use an existing project directory unless it is acceptable
for Hyperloom to create or update `.env` there.

### Set up Hyperloom

With the agent still opened in the same workspace, run:

```text
/hyperloom-setup
```

This command runs the setup skill installed from
[`hyperloom/skills/hyperloom-setup/SKILL.md`](../../hyperloom/skills/hyperloom-setup/SKILL.md).

The setup skill is interactive. It creates or updates `.env` in the current
workspace, records the selected run scenario, and stops before launching an
optimization. Run `/hyperloom-setup` once per workspace; demo skills reuse the
values already written to `.env`.

Setup first asks which backend to configure: `Claude (Anthropic)`,
`Codex (OpenAI)`, or `Both`. It collects the selected backend's endpoint,
credentials and model; Codex configuration does not require an Anthropic key.

For Claude, choose `Anthropic API key` or `Claude subscription (Pro/Max)`.
The subscription path uses `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`
against the official Anthropic endpoint. An existing `ANTHROPIC_API_KEY` or
`ANTHROPIC_AUTH_TOKEN` takes precedence over that token; review the selected
authentication method before launching.

Setup writes placeholders for missing secrets and preserves existing
non-placeholder credentials. Fill in secrets directly in `.env`, never in chat.
It also asks for `USER_DATA_PATH` (recommended: `<workspace>/session`), reuses a
valid run mode from the shell or workspace `.env`, or asks you to choose
`docker` or `baremetal`. Demo skills reuse these settings.

See [Authentication and credentials](../reference/authentication.md) for
credential details.

```{note}
If you are performing the Hyperloom setup inside of a Docker container, select
the "baremetal" option as the run mode during setup.
```

## Setup scenarios

Hyperloom supports two local setup scenarios. Pick the one that matches where your
serving framework will run.

### Scenario A: Bare metal

Use this when the current host is the AMD GPU host where Hyperloom will run
directly.

Requirements:

- Ubuntu 24.04 is the recommended host OS for bare-metal setup.
- ROCm runtime and ROCm torch are already installed. ROCm 7.2.x, 10.0 and 10.1
  are the validated stacks. They get different vLLM releases:
  - **ROCm 10.0 and 10.1**: vLLM 0.36.0, built from source into the base Python.
    With torch 2.11, which ROCm 10.0 also comes with, it is 0.34.0: vLLM needs
    torch 2.12 from 0.35.0 on, and a later release installs on 2.11 but its
    server does not start.
  - **ROCm 7.2.x**: vLLM 0.33.0, the last release with a ROCm 7.2 wheel, in a
    Python environment of its own. A newer vLLM needs ROCm 10. The wheel needs
    glibc 2.39 (Ubuntu 24.04); on Ubuntu 22.04 set
    ``VLLM_VERSION=0.27.1 VLLM_ROCM_VARIANT=rocm723`` or use Docker mode.

  See {doc}`Compatibility </compatibility>` for the combination the release is
  tested against. Other ROCm versions are not validated.
- `git` is available for dependency checkouts.
- The vLLM source build (ROCm 10.0 and 10.1) needs `git`, `gcc` and `g++` 11.3 or
  later, `cmake` 3.26.1 or later, `ninja`, `hipcc`, and `rustup` or `cargo` 1.95 or
  later for vLLM's Rust frontend. Run as root on Ubuntu 24.04, setup installs the
  missing ones with `apt-get`, all but `hipcc`, which comes with ROCm. Under another
  account, first have root run
  `apt-get update && apt-get install -y git gcc g++ cmake ninja-build rustup`. That is
  also for you to run where Ubuntu's `cargo` or `rustc` package is installed: `rustup`
  replaces both, and setup removes no package.
  Elsewhere get `rustup` from <https://rustup.rs>, and put `$HOME/.cargo/bin` on
  `PATH` of the shell that runs setup.
- The account that runs setup can open the GPU: `/dev/kfd` and `/dev/dri/renderD*`,
  usually as a member of the `render` group.
- A serving framework is either already installed, or setup might install one.
- **Base Python on this GPU host** — the interpreter `install_baremetal.sh`
  resolves:
  - Python 3.10+ for SGLang and general operation.
  - For vLLM, exactly Python 3.12 on ROCm 7.2.x, whose wheel is built for 3.12
    only, and Python >= 3.11, < 3.15 on ROCm 10.0 and 10.1.

In this scenario, `/hyperloom-setup` runs the packaged setup backend on the host:

```bash
export REPO_ROOT="$(pwd -P)"
PYTHONPATH="$REPO_ROOT" python3 -m hyperloom setup
```

The backend runs `install_baremetal.sh` in four phases:

1. **Base preflight**: Checks ROCm, GPU arch, ROCm torch, torch/triton alignment,
   and serving framework imports.
2. **Framework install**: Optionally installs the SGLang, vLLM or ATOM framework layer.
3. **Credentials**: Resolves LLM gateway credentials into `.env`.
4. **Runtime env**: Persists bare-metal runtime vars (framework, ROCm/venv roots,
   etc.) into `.env`.

A session (`hyperloom run`) on bare metal needs no image
named: it runs on the identity of the host's software stack (see
[Run a Hyperloom session](../how-to/run-multibranch.md)), which needs `hipcc`
and `hipconfig` on `PATH` and the ROCm version file `.info/version` under the
root `hipconfig --rocmpath` prints. It serves the framework from the Python it
runs under. Setup ends by naming the Python it installed the framework into and the
next command, `PYTHON=<that Python> HYPERLOOM_FORCE_PYTHON=1 <path>/install.sh`.
Run it as printed: it installs what a session needs into that Python, in a source
checkout Hyperloom itself, and without the two variables `install.sh` may pick
another one. Then run every `hyperloom` command on that Python:

- **ROCm 7.2.x with vLLM**: `/opt/hyperloom/vllm-venv/bin/python`, for example
  `/opt/hyperloom/vllm-venv/bin/python -m hyperloom run --model <model directory>`.
  The wheel pins a torch of its own, so it has this environment to itself and
  the host's torch stays as it is. Setup records this Python as `PYTHON` in `.env`,
  with `HYPERLOOM_FORCE_PYTHON=1`, and `install.sh` and the `hyperloom-run` skill
  go by it.
- **Every other case**: the base Python. Setup records it as `PYTHON` in `.env` where
  `python3` on the `PATH` it was started with is another one, or where
  `HYPERLOOM_FORCE_PYTHON=1` pins it; otherwise launch from the same environment.

Setup keeps an SGLang or ATOM that imports and a vLLM that is installed. One Python serves one
framework: setup refuses to add SGLang, vLLM or ATOM to a Python that already
serves another of them.

#### Choose another vLLM release

Set the release in the environment of the setup command. The variable depends on
the ROCm release:

- **ROCm 7.2.x** installs a wheel, of 0.33.0 or earlier. Set `VLLM_VERSION` to the
  version and `VLLM_ROCM_VARIANT` to the ROCm build it was published for, which
  `https://wheels.vllm.ai/rocm/<version>/` lists: `rocm72` for 0.33.0, `rocm723`
  for 0.32.0. Setup stops before any change when
  `https://wheels.vllm.ai/rocm/<version>/<variant>` has no such wheel.

  ```bash
  VLLM_VERSION=0.32.0 VLLM_ROCM_VARIANT=rocm723 \
    python3 -m hyperloom setup -- --install-framework vllm
  ```

- **ROCm 10.0 and 10.1** build from source. Set `VLLM_SOURCE_REF` to the full
  commit id of the release; `VLLM_VERSION` is refused here. With torch 2.11
  use 0.34.0 or earlier.

  ```bash
  export VLLM_SOURCE_REF="$(git ls-remote https://github.com/vllm-project/vllm.git \
    'refs/tags/v0.34.0' 'refs/tags/v0.34.0^{}' | tail -n 1 | cut -f 1)"
  : "${VLLM_SOURCE_REF:?no such release tag}" &&
    python3 -m hyperloom setup -- --install-framework vllm
  ```

To replace a vLLM that is already installed, first run
`<that Python> -m pip uninstall vllm`, with `--break-system-packages` where
pip answers `externally-managed-environment`. Only the default releases are tested.

The installer never installs ROCm itself; the host or image provides the runtime
and a ROCm-built torch. Two framework-install details are worth knowing:

- **vLLM and OpenMPI**: the torch vLLM's ROCm 7.2 wheel pins links `libmpi.so.40`, which most
  container base images do not ship. On ROCm 7.2.x, Phase 2 installs an OpenMPI runtime first,
  best-effort, trying `libopenmpi3t64` (Ubuntu 24.04's 64-bit `time_t` name) and
  `libopenmpi3`. It skips silently when the library already resolves, when `apt`
  is unavailable, or when not running as root.
- **ROCm as pip wheels**: ROCm 7.2.x is validated under a single `/opt/rocm`
  prefix. ROCm 10.0 and 10.1 arrive as TheRock's wheels, split across the
  `_rocm_sdk_core`, `_rocm_sdk_libraries` and `_rocm_sdk_devel` namespace
  packages, which is the layout the `rocm10` images are built from and the one
  the ROCm 10 routes are validated on. Phase 1 probes all three packages,
  including their `rocm_sysdeps` and `host-math` subdirectories, so the gate
  does not report libraries as missing that the loader does resolve at runtime;
  and before a source build, which needs hipBLAS/hipSPARSE/thrust headers, it adds
  `rocm-sdk-devel` pinned to the installed `rocm-sdk-core` version, expands it
  with `rocm-sdk init`, and exports the root `rocm-sdk path --root` reports so
  the compiler and its include tree come from the same package. All of this is a
  no-op on a standard `/opt/rocm` image.

### Scenario B: Bare metal + Docker

Use this when the workload will run inside a ROCm container. This is the
recommended path when the host does not have ROCm torch or a serving framework
installed, or when the serving framework should come from a known container
image.

Requirements:

- Docker with AMD GPU access (`/dev/kfd`, `/dev/dri`) on the selected target
  host.
- A ROCm container image that already ships the serving framework, such as
  SGLang or vLLM.
- Host Python 3.10+ (from [Prerequisites](#prerequisites)) is enough for the
  wheel and agent. Serving-framework Python versions come from the container
  image, not the host.

In this scenario, `/hyperloom-setup` writes `.env` only and does *not* start a
container. The `hyperloom-run` skill's § Docker container starts and owns the
container, and `hyperloom-setup` § Step 4 `docker` gives the setup command to
run inside it.

Setup reads the run mode from `.env`, so keep
`HYPERLOOM_RUN_MODE=docker` for container runs even though the backend itself
runs inside the container.

### Environment written by setup

Setup writes the selected provider configuration to `.env`. Claude API-key
authentication uses `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY` and `CLAUDE_MODEL`;
Claude subscription authentication uses `CLAUDE_CODE_OAUTH_TOKEN` and the
official Anthropic endpoint, with the model selected through `CLAUDE_MODEL`.
Codex uses `OPENAI_BASE_URL`, `OPENAI_API_KEY` and `CODEX_MODEL`. Selecting
`Both` configures each side with its own endpoint and credentials.

See [Authentication and credentials](../reference/authentication.md) for
credential details.

Common keys:

- `USER_DATA_PATH`
- `HYPERLOOM_RUN_MODE`

Bare-metal setup also writes runtime vars such as `FRAMEWORK`, `ROCM_PATH` and
`VIRTUAL_ENV`, and `PYTHON` where `python3` on `PATH` is not the Python it set up. `AITER_REF` pins ROCm/aiter to a released
tag or commit; when unset the installer selects the newest tag compatible with
the already-installed ROCm torch/triton stack. The ROCm wheel index for SGLang
is controlled by `SGLANG_ROCM_EXTRA` and `SGLANG_ROCM_PYPI_VERSION`. Both are
unset by default and derived from the ROCm build of the installed torch: only
ROCm 7.0.x and 7.2.x have a published `amd-sglang` wheel, mapping to `rocm700`
and `rocm724` respectively, and the recommended 7.2.x stack resolves `rocm724`.
An exported value still wins. `rocm700` additionally requires Python 3.10 and
setup fails outright on any other interpreter, because the source install would
pull a mismatched ROCm 7.2 Triton. Any other ROCm stack derives nothing and takes
the source install, which is a fallback rather than a validated path.
Nothing clones
InferenceX into `INFERENCEX_PATH`; an InferenceX checkout of your own exported
there in the shell reaches the runtime through the kernel-agent env file, not
`.env`.
The installer also stages the InferenceX client at the commit
`hyperloom/tools/bench-config-mgr/inference_suite/pins.py` pins, the GSM8K task, the AgentX harness and lm-eval into
`INFERENCE_SUITE_TOOL_CACHE`, which every benchmark round reads without fetching
anything; see [Staging and pins](../reference/inference-suite.md#staging-and-pins).
After a code update that moves a pin, `install.sh --check-only` exits non-zero
and names each stale key (`INFERENCE_SUITE_TOOL_CACHE`); rerun
`install.sh` to update them.

Specialist subprocesses inherit a minimal environment including LLM provider
credentials (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, AWS Bedrock vars, etc.)
by default so the agent CLI can authenticate. Unrelated secrets such as GitHub
and KB tokens are never forwarded. To suppress credential forwarding when the
agent CLI (`claude` or `codex`) is authenticated through its own config, set
`HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV=0`.

To also keep specialists away from the app's own files and `/proc/<pid>/environ`, set
`HYPERLOOM_SPECIALIST_USER` to a non-root account; see
[environment variables](../reference/environment-variables.md).

`.env` in the current workspace is the single source of truth; no extra script
needs sourcing. Setup only needs to run again when changing the LLM provider,
base URL, model, `USER_DATA_PATH`, run mode, or bare-metal
framework setup choice.

## Run a demo

Once setup is finished in `baremetal` mode (and `FRAMEWORK` is set), or when `.env`
has been written in `docker` mode, the setup skill offers a model demo run
and hands off to the matching demo skill. Choose a fixed preset or the advanced
custom run:

- [`3h`](../../examples/program/hyperloom-qwen3-8b-3h/SKILL.md): Qwen3-8B, short run; best for a
  first end-to-end check.
- [`12h`](../../examples/program/hyperloom-qwen3-14b-fp8-12h/SKILL.md): Qwen3-14B-FP8, medium-length FP8 run.
- [`custom advanced`](../../examples/program/hyperloom-custom-advanced/SKILL.md): user-selected
  model, framework, TP/EP, concurrency, ISL/OSL, precision, budget, and advanced
  `hyperloom run` flags.

The preset demos reuse the values already in `.env`, so nothing needs to be
re-entered. The custom advanced run also reuses setup values, then asks for the
workload choices before launch.

## Use a custom model

For a custom model with a preset workload, start from one of the fixed demo
skills above. Pick the demo whose runtime shape is closest to the model and
experiment you want to run, then provide your model path when the skill asks for
it. You can also set it before launching the demo:

```bash
export MODEL_PATH=/path/to/your/model
```

`MODEL_PATH` should point to a model directory that the selected serving
framework can load; a local Hugging Face-style directory should contain
`config.json`. When `MODEL_PATH` is set and valid, the demo skill uses that
directory instead of downloading its default model.

The fixed demo skill is still a preset workload. Replacing the model path does not
automatically retune tensor parallelism, concurrency, input/output lengths,
precision, or the run budget. If the custom model is much larger, smaller, or
uses a different architecture than the preset model, use
[`custom advanced`](../../examples/program/hyperloom-custom-advanced/SKILL.md) to choose
the model, framework, TP/EP, CONC, ISL/OSL, precision, budget, and other
`hyperloom run` flags explicitly.

## What to expect during a demo

Demo optimizations are long-running background jobs. The agent should not stream
every debug log line, but it should make progress visible before and after
launch.

Before launch, expect a short plan that includes the resolved model path, run
mode, framework, TP, concurrency, ISL/OSL, precision, run budget, and
`USER_DATA_PATH`. After launch, expect the session's PID, run log path
(`MB-logs/MB-scheduler.log`), launch-info file path, session directory, and the
initial health check result.

On each status check during the run, the agent reports whether the process is
still alive and the most relevant recent log lines. When the session ends, it
reports the stop reason and the final selection from `MB-reports/MB-report.md`:
the chosen commit and its gain over the root FINAL measured beside it or the
baseline, whichever is higher. Secrets such as API keys, tokens, and custom
headers must never be printed.

## Troubleshooting

- The current workspace contains many package folders after `pip install
  --target .` - this is the expected behavior.
- If `/hyperloom-setup` is not visible, confirm the setup skill exists under
  the current workspace. It is installed to `.claude/skills/hyperloom-setup/`
  (Claude Code) and `.agents/skills/hyperloom-setup/` (Codex); restart the
  agent if needed.
- `ImportError: libamdhip64.so.7` or `libhipblas.so.3` means the installed
  framework torch wheel expects different ROCm user-space libraries; align
  `ROCM_PATH` and `LD_LIBRARY_PATH`.
- `hipDeviceAttributePciChipId` missing during AITER build means `hipcc` is
  using older ROCm headers; put the matching ROCm `bin` first on `PATH`.

## Source checkout and manual installation

These instructions are for advanced users and developers. Use this path only
when developing Hyperloom, testing local source changes, or debugging setup
internals.

Clone the repository:

```bash
git clone https://github.com/AMD-AGI/Hyperloom.git
cd Hyperloom
```

In source mode, the agent workspace is the repository root. Create `.env`
yourself with placeholders and fill in the real values before launching. Never
paste API keys into chat.

```bash
cat > .env <<'EOF'
ANTHROPIC_API_KEY=<PLEASE_FILL_IN>
ANTHROPIC_BASE_URL=https://api.anthropic.com
CLAUDE_MODEL=claude-opus-5-5
# Writable artifact root for runtime files, dependency checkouts, logs,
# sessions, and generated env files. Set an absolute path you own.
USER_DATA_PATH=<PLEASE_FILL_IN>
HYPERLOOM_RUN_MODE=baremetal
EOF
```

### Using an enterprise LLM gateway

`https://api.anthropic.com` above is only the default. `ANTHROPIC_BASE_URL`
accepts any Anthropic-protocol endpoint, so an enterprise LLM gateway is
configured through the same official variables rather than a Hyperloom-specific
one: point the base URL at the gateway and use the key the gateway issues.

```bash
cat > .env <<'EOF'
ANTHROPIC_API_KEY=<PLEASE_FILL_IN>
ANTHROPIC_BASE_URL=https://<your-gateway-host>/api/v1/llm-proxy
# Pin a model id your gateway actually serves. Preflight
# validates it against the gateway's /models catalog and does not silently
# substitute a different model.
CLAUDE_MODEL=<PLEASE_FILL_IN>
USER_DATA_PATH=<PLEASE_FILL_IN>
HYPERLOOM_RUN_MODE=baremetal
EOF
```

Gateways that authenticate on a header of their own need that header in addition
to the bearer key. AMD's gateway is one of them: `llm-api.amd.com` requires the
API key to also travel as an `Ocp-Apim-Subscription-Key` header. Add one more line
to `.env` below `ANTHROPIC_API_KEY` — `${VAR}` references are expanded from the
same file, so the secret stays in one place:

```bash
ANTHROPIC_CUSTOM_HEADERS="Ocp-Apim-Subscription-Key: ${ANTHROPIC_API_KEY}"
```

Keep the double quotes. Setup and the launch scripts might load `.env` with a shell
`source`, and an unquoted value containing a space and a colon is parsed as a
command, failing with exit 127.

If the gateway also serves an OpenAI-compatible route, set `OPENAI_BASE_URL` and
`OPENAI_API_KEY` against it to enable the Codex-side features. On the AMD
network the interactive flow described in [Set up Hyperloom](#set-up-hyperloom)
offers the AMD gateway as a ready-made choice, so you do not need to write any
of this by hand. See
[Authentication and credentials](../reference/authentication.md) for the full
set of accepted shapes, including split entrypoints and self-hosted gateways.

### Use the DeepSeek Harness

The DeepSeek Harness (`dsh`) is a third agent backend beside Claude and Codex.
It needs 1.2.1 or later: the 1.2.0 harness route rejects the
`redacted_thinking` blocks a gateway such as the AMD one returns, so a turn that
receives one fails, while 1.2.1 routes through `llm-pi-ai`, which keeps them.
Hyperloom never picks the harness automatically, and the setup skill does not
configure it. To run on it:

1. Install the `deepseek` extra:
   `pip install 'hyperloom-inference-optimizer[deepseek]==1.3.0' --target .`
   in the workspace, or `pip install -e '.[deepseek]'` from the root of a
   source checkout.
2. Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` to the gateway that serves the
   model. The harness speaks the Anthropic Messages protocol to it: it drops a
   trailing `/v1` from `OPENAI_BASE_URL` and posts to `<root>/v1/messages`, so
   the gateway must answer Anthropic Messages requests there.
3. Set `HYPERLOOM_AGENT_BACKEND=deepseek`, and `DSH_MODEL` to the model
   id the gateway serves.

The backend then runs a session's specialists and its judge, Forge and
quantization; see [Run a Hyperloom session](../how-to/run-multibranch.md).
See [environment variables](../reference/environment-variables.md) for
`HYPERLOOM_AGENT_BACKEND`, `DSH_MODEL` and `HYPERLOOM_DSH_MAX_TOKENS`.

### Bare metal (source)

Make sure the host already provides the required base environment:

- ROCm runtime and a ROCm-built torch.
- A serving framework (SGLang, vLLM or ATOM) importable in the active Python.
- `git` for the dependency checkouts the optimization skill performs.

With that in place, open the repository root in the agent and paste a launch
prompt, filling in your workload and configuration:

```text
Use the hyperloom-run skill (@hyperloom/skills/hyperloom-run/SKILL.md) to run this workload:
- Model: /path/to/your/model
- Framework: sglang
- GPU: MI300X
- TP: 8
- CONC: 64
- ISL: 1024
- OSL: 1024
- Budget: 24 hours

Requirements:
1. Report the session directory, log path, PID, and initial health check result.
2. When the session ends, report its stop reason and final selection.
```

### Docker (source)

It is recommended that you use a ROCm image that already ships the serving
framework, so nothing needs to be installed inside the container beyond
Hyperloom's runtime deps. The following images are recommended:

- `vllm`: `docker.io/vllm/vllm-openai-rocm:v0.36.0-rocm101`
- `sglang` MI300X: `docker.io/lmsysorg/sglang-rocm:v1.0.1-rocm10-mi30x`
- `sglang` MI355X: `docker.io/lmsysorg/sglang-rocm:v1.0.1-rocm10-mi35x`

Start a long-running container from the repo root, mounting it at the same path
so `.env`, logs, and session artifacts stay valid:

```bash
export HYPERLOOM_IMAGE=docker.io/vllm/vllm-openai-rocm:v0.36.0-rocm101
export REPO_ROOT="$(pwd -P)"
HOST_CA_BUNDLE=""
for f in "${SSL_CERT_FILE:-}" /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/ca-bundle.pem /etc/ssl/cert.pem; do
  if [ -f "$f" ]; then HOST_CA_BUNDLE="$(readlink -f "$f")"; break; fi
done
docker run -d \
  --name "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}" \
  --shm-size "${HYPERLOOM_SHM_SIZE:-64g}" \
  --entrypoint tail \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add video \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -v "${HOST_CA_BUNDLE:?no CA bundle found on this host}:/etc/hyperloom/host-ca.pem:ro" \
  -e SSL_CERT_FILE=/etc/hyperloom/host-ca.pem \
  -e NODE_EXTRA_CA_CERTS=/etc/hyperloom/host-ca.pem \
  "$HYPERLOOM_IMAGE" \
  -f /dev/null
```

The container trusts the CAs the host trusts: the host's `SSL_CERT_FILE` if it names a
file, else the system CA bundle, is mounted read-only, `SSL_CERT_FILE` points the
Python clients of the LLM gateway and the KB service at it, and `NODE_EXTRA_CA_CERTS`
the Claude CLI.

Then run all Hyperloom commands inside that container with
`docker exec -w "$REPO_ROOT" "${HYPERLOOM_CONTAINER_NAME:-hyperloom-local}" ...`,
using `PYTHONPATH="$REPO_ROOT/hyperloom/program:$REPO_ROOT/hyperloom/libs:$REPO_ROOT/hyperloom/tools/bench-config-mgr"` so the source checkout is importable. Use the
same launch prompt as bare metal above.
