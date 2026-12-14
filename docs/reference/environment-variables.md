---
myst:
    html_meta:
        "description": "The environment variables Hyperloom 2.0 reads: for a campaign, the agent's credential, a host's settings, setup, a workflow and a build of the package, each with the file that reads it."
        "keywords": "Hyperloom, Hyperloom 2.0, environment variables, USER_DATA_PATH, HYPERLOOM_ENGINE_ROOT, HYPERLOOM_TOOL_CACHE, HYPERLOOM_JOB_MINUTES, credentials"
---
# Environment variables

Hyperloom 2.0 reads its settings from the command line first and from the environment second. It reads no `.env`
file: export a variable in the shell that runs the command. A flag wins over the variable that stands for it.

Every row names the file that reads the variable, and a test holds this page to the code: a variable the code
reads has a row here, and a row here names a file that holds the variable's name.

## A campaign

Read by `hyperloom optimize`.

| Variable | Read in | What it does |
| --- | --- | --- |
| `USER_DATA_PATH` | `hyperloom/frontdoor/session.py` | The workspace: where sessions, the staged benchmark tools and the host file go. Without it, `~/hyperloom-workspace`. |
| `MODEL_PATH` | `hyperloom/frontdoor/flags.py` | The model, when `--model` is not given. |
| `FRAMEWORK` | `hyperloom/frontdoor/flags.py` | The serving framework, `vllm` or `sglang`, when `--framework` is not given. |
| `GPU_TYPE` | `hyperloom/frontdoor/flags.py` | The card's name, for the sources a base launch is resolved from, when `--gpu-type` is not given. |
| `CLAUDE_MODEL` | `hyperloom/frontdoor/flags.py` | The model of the campaign's agent, when `--claude-model` is not given. |
| `FRAMEWORK_REPO_PATH` | `hyperloom/frontdoor/hostenv.py` | The framework's source tree, when `--framework-path` is not given. Without both, the checkout setup built the framework from, if it built one. |
| `HYPERLOOM_ENGINE_ROOT` | `hyperloom/frontdoor/engine.py` | Where the engine is. Without it: `arbor/` in a source tree, else the copy an installed package carries. |
| `HYPERLOOM_BENCH` | `hyperloom/frontdoor/bench.py` | `engine` measures with the engine's own bench. Without it every measurement is a round of InferenceSuite. |
| `HYPERLOOM_TOOL_CACHE` | `hyperloom/frontdoor/bench.py` | Where the benchmark tools are staged. Without it, `runtime/tool-cache` in the workspace. |
| `PORT` | `hyperloom/frontdoor/config.py` | The port the campaign's server listens on, when it is a number. Without it, the engine's own default. |
| `HYPERLOOM_AGENTX` | `hyperloom/frontdoor/agentx.py` | `1` makes the command line's own flags describe an AgentX workload: each measurement is one trace replay. |
| `KERNEL_OPT_BACKEND_ORDER` | `hyperloom/frontdoor/forge.py` | `forge` lets the campaign's kernel work hand stages to KernelForge. Without it a campaign still changes kernels when its agent chooses to. |
| `HYPERLOOM_FORGE_MINUTES` | `hyperloom/frontdoor/forge.py` | The time one forge gets, in minutes. Without it, 120. |
| `HYPERLOOM_GLOBAL_KB_URL` | `hyperloom/frontdoor/config.py` | Names a knowledge base. The campaign shares its records with it at its end, and says so at its start. Without it nothing is shared. |
| `INFERENCE_OPTIMIZER_AGENT_BACKEND` | `hyperloom/frontdoor/flags.py` | Hyperloom 1.x's choice of agent backend. Any value but `claude` is refused before anything is made: 2.0's agents run on Claude. |

## A campaign over several jobs

Read by `hyperloom optimize`, for a campaign longer than one job of a scheduler. The command exits with code 75
when it hands the campaign over, and the next job resumes it. The hand-off time also holds for what follows a
finished campaign: a sweep starts no point, and the accuracy check no round, that would not end before it.

| Variable | Read in | What it does |
| --- | --- | --- |
| `HYPERLOOM_JOB_MINUTES` | `hyperloom/frontdoor/jobs.py` | This job's hand-off time, in minutes from the command's start. The engine starts no iteration that would end after it, saves a checkpoint and ends. |
| `HYPERLOOM_JOB_UNTIL` | `hyperloom/frontdoor/jobs.py` | The same as a time: epoch seconds, or ISO 8601 with a timezone. Give one of the two. |
| `HYPERLOOM_JOB_SUCCESSOR` | `hyperloom/frontdoor/jobs.py` | The command that submits the next job. It is run once, when three quarters of this job have passed. |

## The agent's credential

A campaign's agent signs in with what the environment holds. Hyperloom keeps no credential and writes none to a
file; `hyperloom setup` and `hyperloom check` only say, by name, whether one is set.

| Variable | Read in | What it does |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | `hyperloom/frontdoor/check.py` | A credential for the agent. One of these three is needed; with none, a campaign refuses before anything is made. |
| `ANTHROPIC_AUTH_TOKEN` | `hyperloom/frontdoor/check.py` | A credential for the agent, as a bearer token. |
| `CLAUDE_CODE_OAUTH_TOKEN` | `hyperloom/frontdoor/check.py` | A credential for the agent, as an OAuth token. |
| `ANTHROPIC_BASE_URL` | `hyperloom/frontdoor/credentials.py` | A gateway's address, when the agent does not sign in to Anthropic's own endpoint. |
| `ANTHROPIC_CUSTOM_HEADERS` | `hyperloom/frontdoor/engine.py` | A gateway's extra headers. One that names the key as `${ANTHROPIC_API_KEY}` is given to the engine's agents with the key written out. |
| `OPENAI_BASE_URL` | `hyperloom/frontdoor/credentials.py` | Of Hyperloom 1.x's other backend. Setup and check say that 2.0 does not use it. |
| `CODEX_MODEL` | `hyperloom/frontdoor/credentials.py` | The model of 1.x's other backend: named as not used. |
| `DSH_MODEL` | `hyperloom/frontdoor/credentials.py` | The model of another of 1.x's backends: named as not used. |

## What setup found on the host

`hyperloom setup` keeps what it found in the workspace's host file, and a run takes these from it for every name
its own environment does not set. The environment wins, an empty value included. The session's manifest records
what a run took.

| Variable | Read in | What it does |
| --- | --- | --- |
| `ROCM_PATH` | `hyperloom/frontdoor/hostenv.py` | Where ROCm is. |
| `HIP_PATH` | `hyperloom/frontdoor/hostenv.py` | Where HIP is. |
| `SGLANG_USE_AITER` | `hyperloom/frontdoor/hostenv.py` | SGLang's switch for its AMD kernels. |
| `VLLM_ROCM_USE_AITER` | `hyperloom/frontdoor/hostenv.py` | vLLM's switch for its AMD kernels. |

## The cards a run sees

A run uses the cards its own process sees. Set a mask in the shell that starts the command, never in the launch.

| Variable | Read in | What it does |
| --- | --- | --- |
| `ROCR_VISIBLE_DEVICES` | `hyperloom/frontdoor/launch.py` | A mask of the cards. `--extra-env` that sets one is refused, and one in a base launch is left out. |
| `HIP_VISIBLE_DEVICES` | `hyperloom/frontdoor/launch.py` | The same. |
| `CUDA_VISIBLE_DEVICES` | `hyperloom/frontdoor/launch.py` | The same. |
| `HYPERLOOM_PARTITION_GPU` | `hyperloom/power/checks.py` | The card whose compute-partition state describes the session, when it is not card 0. A run reads that card's mode at its start, records it, and holds it to `--compute-partition-mode`. |
| `HYPERLOOM_GPU_POWER_SAMPLING` | `hyperloom/power/gpu_power_settings.py` | `0` turns the recorder of a measured round's GPU power off. The round still measures; its record then holds no watts and says why. Unset, a round records the power of the server's cards wherever `amd-smi` is. |

## An AgentX workload's corpus

| Variable | Read in | What it does |
| --- | --- | --- |
| `HF_TOKEN` | `hyperloom/frontdoor/bench.py` | The hub's token. It goes to an AgentX round's client by name, since the replay loads its corpus from the hub. |
| `HUGGING_FACE_HUB_TOKEN` | `hyperloom/frontdoor/bench.py` | The same, under the hub's older name. |
| `WEKA_LOADER_OVERRIDE` | `hyperloom/frontdoor/agentx.py` | Not read from the shell: in a base launch's client environment it names the corpus a round replays, when the workload's file names none. |

## A model given by its hub id

`hyperloom check org/name` looks for the model's copy in the hub's cache on this host, where the hub's own client
keeps what it fetched. These say where that cache is, in this order.

| Variable | Read in | What it does |
| --- | --- | --- |
| `HF_HUB_CACHE` | `hyperloom/frontdoor/check.py` | The hub's cache itself. |
| `HUGGINGFACE_HUB_CACHE` | `hyperloom/frontdoor/check.py` | The same, under the hub's older name. |
| `HF_HOME` | `hyperloom/frontdoor/check.py` | The hub's home: the cache is its `hub` folder. |
| `XDG_CACHE_HOME` | `hyperloom/frontdoor/check.py` | The account's cache folder: the hub's cache is `huggingface/hub` below it. Without it, `~/.cache`. |

## A session's commands

| Variable | Read in | What it does |
| --- | --- | --- |
| `INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR` | `hyperloom/frontdoor/deliver.py` | The session `hyperloom session breakdown` and `hyperloom session state` read, when `--session-dir` is not given. Hyperloom 1.x's launcher set it, and a script that still does is served. |

## Quantizing a model

Read by `hyperloom quantize`, beside the agent's credential above.

| Variable | Read in | What it does |
| --- | --- | --- |
| `QUARK_ROOT` | `hyperloom/quantization/driver/retry.py` | The AMD Quark checkout whose skills the quantizer drives, when `--quark-root` is not given. Without both, the command ends as failed before its agent starts. |
| `HYPERLOOM_QUANT_STRICT_VALIDATION` | `hyperloom/quantization/driver/result_collector.py` | `0` lets a run whose validation was skipped end as partial. Without it, such a run fails. |
| `PIP_IGNORE_REQUIRES_PYTHON` | `hyperloom/quantization/driver/runner.py` | Not read from the shell: the quantizer sets it to `1` for the tools its agent starts, so that Quark installs on Python 3.10. |

## Setup

Read by `hyperloom setup`, beside `USER_DATA_PATH`, `HYPERLOOM_BENCH` and `HYPERLOOM_TOOL_CACHE` above.

| Variable | Read in | What it does |
| --- | --- | --- |
| `HYPERLOOM_STAGE_PYTHON` | `hyperloom/frontdoor/setup.py` | The Python that stages the benchmark tools. Without it, a venv setup makes in the workspace. |
| `HYPERLOOM_CACHE_DIR` | `hyperloom/frontdoor/setup.py` | Where a framework install keeps the checkouts it builds from, when `--deps-root` is not given. |
| `SGLANG_ROOT` | `hyperloom/frontdoor/setup.py` | Where a build of SGLang from source is cloned. |
| `VLLM_ROOT` | `hyperloom/frontdoor/setup.py` | Where a build of vLLM from source is cloned. An account that cannot write the default place names one it owns. |

## A workflow

| Variable | Read in | What it does |
| --- | --- | --- |
| `HYPERLOOM_WORKFLOW_PLANNER` | `hyperloom/workflow/planner.py` | The planner of `python -m hyperloom.workflow`, when `--planner` is not given: a module's name, or the path of a Python file. |

## A build of the package

Read when the wheel is built, not when Hyperloom runs.

| Variable | Read in | What it does |
| --- | --- | --- |
| `HYPERLOOM_WHEEL_ENGINE` | `setup.py` | `1` makes the build carry the engine inside the package. Without it the wheel has no engine, and a run names one with `HYPERLOOM_ENGINE_ROOT`. |
| `HYPERLOOM_WHEEL_ENGINE_ROOT` | `setup.py` | The engine's tree for such a build, when it is not at `arbor/`. |

## What Hyperloom sets for what it starts

These are not settings. The front door sets them for the engine, the installer or a round's client, and a value
from the shell is replaced.

| Variable | Read in | What it does |
| --- | --- | --- |
| `ARBOR_ROOT` | `hyperloom/frontdoor/engine.py` | The engine's own root, for the engine's process. |
| `NUM_GPUS` | `hyperloom/frontdoor/config.py` | The cards the served model spans, in the launch the engine is given. |
| `GSM8K_BATCH` | `hyperloom/frontdoor/config.py` | One prompt a request for the accuracy check, on a launch whose frontend refuses several. `--extra-env GSM8K_BATCH=N` stands. |
| `AIPERF_EXPERIMENTAL_FAST` | `hyperloom/frontdoor/agentx.py` | `0`, for an AgentX round's client. |
| `HYPERLOOM_SETUP_HOST_ONLY` | `hyperloom/host_setup/__init__.py` | `1`, for the installer setup runs: it does its host steps and is given no credential. |
| `REPO_ROOT` | `hyperloom/frontdoor/setup.py` | The place under the workspace where the installer keeps what it remembers. |
| `INFERENCE_OPTIMIZER_FORCE_PYTHON` | `hyperloom/frontdoor/setup.py` | `1`, for the installer: it takes the Python setup was run with. |

## Carried with the readers of the machine's settings

`hyperloom/power/` carries Hyperloom 1.x's two readers of a machine's settings as they are. They name variables
1.x published for a benchmark script that spread its work over a card's partitions. 2.0 sets none of them and
nothing in it reads them.

| Variable | Read in | What it does |
| --- | --- | --- |
| `HYPERLOOM_PARTITION_MODE` | `hyperloom/power/gpu_partition.py` | The card's compute-partition mode, as 1.x published it at a launch. Not set by 2.0. |
| `HYPERLOOM_PARTITION_COUNT` | `hyperloom/power/gpu_partition.py` | The partitions a card has in that mode. Not set by 2.0. |
| `HYPERLOOM_PARTITION_CU` | `hyperloom/power/gpu_partition.py` | A partition's compute units. Not set by 2.0. |
| `HYPERLOOM_PARTITION_STREAMS_PER_PARTITION` | `hyperloom/power/gpu_partition.py` | The streams 1.x placed on each partition. 2.0 places none. |
| `HYPERLOOM_PARTITION_TOTAL_STREAMS` | `hyperloom/power/gpu_partition.py` | The streams in all. 2.0 places none. |

## The carried packages

`inference_suite`, `hyperloom_common`, `kernelforge` and `hyperloom_kb` are Hyperloom 1.x's code, and read
variables of their own as they did there. This page lists what 2.0's own code reads. One of theirs a campaign
meets:

| Variable | Read in | What it does |
| --- | --- | --- |
| `HYPERLOOM_WEIGHT_PREFETCH` | `hyperloom_common/weight_prefetch.py` | `1` reads the model's checkpoint into the page cache while a measured server starts, for a checkpoint on a network file system. Off without it. |
