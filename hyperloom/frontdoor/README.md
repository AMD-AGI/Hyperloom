# The front door

Hyperloom's commands, in front of the engine. `hyperloom optimize` takes the command line Hyperloom 1.x took, turns
it into the engine's config, runs the engine as a child process, and leaves a session directory in 1.x's place.

```bash
hyperloom optimize --model /models/my-model --framework vllm --tp 1 --conc 64 \
    --server-args "--max-num-seqs 256 --gpu-memory-utilization 0.9" --max-hours 2
```

## What a run does

1. Reads the command line. Each flag of 1.x is in one of four classes (below).
2. Finds the engine: `$HYPERLOOM_ENGINE_ROOT`, else `arbor/` in this tree, else the copy an installed package
   carries (`hyperloom/_engine/`).
3. Reads the machine's cards, and takes the base launch, which is what the server is started with.
   It also finds the staged tools the bench needs (below).
4. Finds the served framework's tree (`--framework-path`; else the repository the installed package is in; else the
   package's own directory), and makes it a git
   repository when it is none: the engine commits what it keeps there. A tree that is a repository already and
   holds uncommitted changes (a framework installed from a checkout that its image then changed) gets one commit
   of them first, as in 1.x, and the run says so: the campaign begins on a commit of the tree as it stands, so
   its first kept change does not take those changes in and a revert does not take them away. What an import or
   a build writes stays out of that commit; a submodule's own changes stay uncommitted, and the run says how many.
   A tree with a history of its own (a checkout, or a tree an earlier campaign committed in) also has the engine
   told the commit the campaign begins on (`component.root`): the engine measures a campaign's changes against a
   repository's first commit unless it is told another, and every patch, checkpoint and revert would otherwise
   be measured against the framework's whole history. Such a session is carried on only where that tree is: a
   resume on a repository that does not hold the commit is refused.
5. Makes the session directory and writes `manifest.json`, `suite_round.yaml` and `engine_config.json`.
6. Prints the `HYPERLOOM_LAUNCH` line, in 1.x's format.
7. Runs the engine on the config until it ends, with its output on the terminal and in `optimizer_runs/`.
8. Writes the deliverables from what the engine left, also when it ended badly.

Everything that can refuse a run comes before anything is made.

## Before a run: `hyperloom setup` and `hyperloom check`

```bash
python3 -m hyperloom setup                 # once for a host and a workspace
python3 -m hyperloom check /models/my-model   # before each run
```

Both run with the Python that serves the model: the one that imports vLLM or SGLang.

**`hyperloom setup`** makes the host ready, in this order:

| Step | What it does |
| --- | --- |
| The framework | verifies that one 2.0 serves imports. It is installed only when `--install-framework` asks (below) |
| The packages | installs what this Python lacks of PyYAML, `packaging`, `claude-agent-sdk`, `lm_eval`, and what KernelForge imports (`click`, `pydantic`), with pip |
| KernelForge | verifies that its command starts under this Python (below) |
| The engine and git | verifies both are found |
| The workspace | makes `$USER_DATA_PATH` (or `--user-data-path`) |
| The bench's tools | stages them once into `<workspace>/runtime/tool-cache`, with a Python of their own: a venv at `<workspace>/runtime/stage-venv`, or the one `$HYPERLOOM_STAGE_PYTHON` names. It needs the network and takes some minutes |
| The credential | verifies one is in the environment, and that the environment asks for no agent backend but Claude. Setup keeps none. A line that starts `note:` names something set that 2.0 does not use (the OpenAI side, another backend's model) or has not been tried with |

- **`--check-only`** changes nothing and says everything that is missing; **`--dry-run`** says each command it would
  run. Exit code 0 when the host is ready, 1 when something is left: each such line starts `NOT READY:`.
- **Why a Python of their own for the tools:** staging installs the suite's pinned packages into the Python that
  runs it, which would replace versions the serving image ships.
- **Which frameworks it looks for:** the ones `--frameworks vllm,sglang` lists, else the one `$FRAMEWORK` names,
  else either. One of them importing is enough, unless `--require-frameworks` asks for each. A name 2.0 does not
  serve is refused.
- **What 1.x's setup did and 2.0's does not:** write credentials to `.env`. 2.0 reads no `.env`: export what a
  run needs in the shell.

Four flags do one more thing each, with 1.x's own installer, carried as it is in
[`hyperloom/host_setup/`](../host_setup/) (`assets/install_baremetal.sh`, with its tests):

| Flag | What it does |
| --- | --- |
| `--install-framework sglang\|vllm` | before setup's own steps, installs the framework on a host that has ROCm and a ROCm torch and no framework (below) |
| `--apply-hotfix` | after setup's own steps, runs the installer's host phases: its base preflight, then the ROCm profiler hotfix where its own rule applies it (a torch built for ROCm 7.2). The hotfix writes ROCm's library directory, so the account must be allowed to |
| `--verify-hotfix` | only checks that the hotfix is in place; the command's exit code is that answer |
| `--migrate-env FILE` | only brings a 1.x workspace's `.env` over (below) |

**Installing a framework on a bare host.** Run setup with the host's Python that has the ROCm torch:

```bash
python3 -m hyperloom setup --install-framework sglang
python3 -m hyperloom setup --install-framework vllm --vllm-venv-root /data/vllm-venv
```

| Step | What happens |
| --- | --- |
| 1 | the installer's base preflight: ROCm, the GPU, a torch built for ROCm, its libraries and toolchain |
| 2 | the framework install, by the route the installer picks for the host's ROCm and Python: a wheel where one is published, else a build from source at a pinned commit, with AITER matched to the installed torch |
| 3 | the ROCm profiler hotfix, where the installer's own rule applies it (a torch built for ROCm 7.2), and the base preflight again |
| 4 | setup's own steps, in a new process of the Python that serves: a process that was running during the install does not see it |

- **SGLang** goes into the Python setup was run with. **vLLM** goes into an environment of its own unless
  `--framework-env shared` says otherwise, since its wheel pins a torch. After such an install the Python that
  serves is that environment's: setup carries on under it, and its last line gives the command to run Hyperloom
  with, `PYTHONPATH=<this tree> <the environment's Python> -m hyperloom ...`.
- **Where things go:** `--vllm-venv-root PATH` is vLLM's environment (default `/opt/hyperloom/vllm-venv`), and
  `VLLM_ROOT` the checkout of a source build (default `/opt/hyperloom/vllm`): an account that cannot write `/opt`
  names both. `--deps-root PATH` is where the other checkouts go (default
  `<workspace>/runtime/host-setup/.cache`).
- **A build from source is served from its checkout,** and the host file names it (`FRAMEWORK_REPO_PATH`), for
  SGLang as for vLLM: a campaign takes that checkout as its source tree. After an install that is served from the
  Python's own packages (a wheel), a checkout an earlier install left is no longer named.
- **The installer's own settings** are read from the environment as in 1.x: `VLLM_VERSION`, `VLLM_ROCM_VARIANT`,
  `VLLM_INSTALL_METHOD`, `VLLM_SOURCE_REF`, `SGLANG_REF`, `SGLANG_ROCM_EXTRA`, `AITER_REF` and the rest its
  `--help` lists.
- **`--skip-base-check`** leaves the installer's base preflight out, as in 1.x. Without `--install-framework` or
  `--apply-hotfix` no base check runs, and setup says so.
- **Refused by name, before anything is made:** `--install-framework atom` (2.0 serves vLLM and SGLang);
  `--framework-env`, `--vllm-venv-root` and `--deps-root` without an install to place; an isolated environment
  for SGLang; `--verify-hotfix` or `--migrate-env` together with another of setup's actions.
- **`--check-only` and `--dry-run`** run the installer in the same mode: it says what it would install and
  changes nothing.
- **What has been run:** vLLM and SGLang, each by a build from source on ROCm 10 and each followed by a campaign on
  what was built, in a container of the framework's image whose framework had been taken out; for vLLM also the
  hand-over to its environment's Python. The wheel routes on ROCm 7.2, the hotfix and a host with no AITER have
  not been run yet; the install's flags and order are held by tests on stand-ins, one of them with the installer's
  own script. The user's page is `docs/install/install.md`, "A host with no serving framework".

- **The host file.** The installer remembers what it found and chose (the framework, the Python, ROCm's path) in
  `<workspace>/runtime/host-setup/.env`. Only setup writes it, a run takes a few of its settings as defaults
  ("What a run takes from setup", below), and it never holds a credential. In 1.x that memory was the workspace's
  `.env`, beside the credentials.
- **A host file another account can write lends nothing.** The file names the source tree a campaign commits in
  and the Python setup hands over to, so it is followed only when this account alone can write it: the file and
  the directory setup makes for it (`<workspace>/runtime/host-setup/`, mode 0700) are each no link, this
  account's, and not writable by their group or by others. A container's root takes the account that owns the
  directory as its own. The workspace above them may be writable by anyone. A file that fails lends a run no
  setting, no source tree and no Python: the run goes on as one with no host file, `hyperloom check` says
  `host_file_not_used=<why>`, and `hyperloom setup --print-env` says the same.
- **Under a Python that lacks the framework,** `hyperloom setup` and `hyperloom check` name the one an install put
  it under (`framework_python=...` in check's answer), when the host file says there is one.
- **The installer is given no credential.** It runs with `HYPERLOOM_SETUP_HOST_ONLY=1`, which leaves its
  credentials phase out, and its environment has no variable that names one. A host file found to name one makes
  setup say so and end not ready.
- **Migrating from 1.x:** `hyperloom setup --migrate-env <the old .env>` moves the installer's settings into the
  host file, says the `export USER_DATA_PATH=...` line, names what 2.0 has no use for, and for the credentials
  prints one shell line that loads them from the old file into the shell that runs it. No credential is copied or
  printed, and the old file is not changed.
- **There is no `install.sh` to run before each launch.** Setup once, then `check`.

**`hyperloom check MODEL_PATH`** is 1.x's gate before a launch, with its answer: one `name=value` line for each
thing it looked at, exit code 0 when all is ready and 2 when something is not. It changes nothing.

| Line | Not ready when |
| --- | --- |
| `model_path_ok` | the model's directory is missing (`model_path_missing`, on stderr). For a model given by its hub id, `org/name`, the line names its copy in this host's hub cache; with no whole copy there the host is not ready (`model_not_fetched=...`): a model is fetched before a campaign, not by the server inside one |
| `torch_cuda_available`, `torch_cuda_device_count` | torch does not import, or sees no GPU |
| `gpuN=idle` | a process holds memory on a GPU (`gpuN=BUSY pids ...`), or the GPUs cannot be read |
| `existing_process <pid>: ...` | an optimizer, the engine or a server is left from a run before |
| `framework_ok` | no framework 2.0 serves imports, or `$FRAMEWORK` names another |
| `engine_ok`, `python_ok` | the engine is not found, or this Python lacks what it imports |
| `kernel_forge_ok` | the run asks for KernelForge (`KERNEL_OPT_BACKEND_ORDER=forge`) and it does not import here. No line when the run does not ask |
| `git_ok` | git is not on `PATH` |
| `credentials_ok` | no LLM credential is in the environment (`credentials_missing=...`, with the reason when it is more than none being set: a base URL with no key, or the OpenAI side alone). Only names are printed |
| (no line when ready) | `$INFERENCE_OPTIMIZER_AGENT_BACKEND` names a backend a campaign refuses (`agent_backend_refused=...`): 2.0's agents run on Claude |
| `credentials_note` | never: a note names something set that 2.0 does not use, or has not been tried with |
| `tool_cache_ok` | the bench's tools are not staged (with `HYPERLOOM_BENCH=engine` none are needed) |

Every check runs, so one run says all that is not ready.

### What a run takes from setup

Setup keeps what it found on the host in the workspace (`<workspace>/runtime/host-setup/.env`). `hyperloom optimize`
takes these settings from it for every name its own environment does not set, says so in one line, and records
them in the session's manifest (`host_settings`): `FRAMEWORK`, `ROCM_PATH`, `HIP_PATH`, `SGLANG_USE_AITER`,
`VLLM_ROCM_USE_AITER` and `KERNEL_OPT_BACKEND_ORDER`. The environment wins, an empty value there included. The file
holds no credential, and a run reads none from it. The names by which setup chooses a Python are not taken: a run
is under the Python that started it. Where setup installed the framework into an environment of its own, a run
under another Python is refused, with the one to use.

That environment need not be activated: `<its python> -m hyperloom optimize` is enough. What a run starts (the
engine, and a round that starts its own server) gets the directory of the Python that runs it first on its `PATH`,
as 1.x put it at every launch, so the server's command and the eval's (`vllm`, `python3`, `lm_eval`) are the ones
beside that Python (`pathenv.py`).

Without `--framework-path`, the framework's source tree is `$FRAMEWORK_REPO_PATH` (the variable 1.x's flag set),
else the checkout setup built the framework from, else the installed package.

`hyperloom setup --print-env` prints the same settings as `export` lines, and nothing else but comments, for a shell
that wants them or a user who wants to see them: `eval "$(python3 -m hyperloom setup --print-env)"`.

## The install

```bash
pip install hyperloom-inference-optimizer --target .     # into an empty workspace directory
PYTHONPATH="$PWD" python3 -m hyperloom setup
```

- **The skills** land under the workspace's agent folders (`.claude/skills/`, `.agents/skills/`, `.cursor/skills/`),
  as in 1.x: `hyperloom-setup`, `hyperloom-optimize` and `hyperloom-kb`, and two demos, the 3-hour
  `hyperloom-qwen3-8b-3h` and the 12-hour `hyperloom-qwen3-14b-fp8-12h`. 1.x's other two demo skills (the
  12-hour demo with KernelForge, and the custom one) are not carried yet.
- **The engine** is in the wheel only when the build was asked to carry it: `HYPERLOOM_WHEEL_ENGINE=1` copies the
  engine's tree into the package as `hyperloom/_engine/` (`setup.py`; `HYPERLOOM_WHEEL_ENGINE_ROOT` names the tree
  when it is not at `arbor/`). A wheel built without it runs with `HYPERLOOM_ENGINE_ROOT` set to a checkout.
  The copy has no repository, so the build writes the engine's commit into it (`.carried-commit`), and a session's
  manifest names the engine by it.
- **Checked by** `tests/test_wheel.py`: with `HYPERLOOM_TEST_WHEEL=1` it installs the tree into an empty directory
  both ways and runs the commands from there.

## KernelForge in the kernel work

The engine can work a kernel rewrite as a lane of its own inside a campaign: every few iterations some go to a
rewrite the campaign has planned, stage by stage, each stage with its own gate. Two of those stages, making the new
kernel correct and making it fast, it can hand to KernelForge, which this tree carries as the `kernelforge`
package.

- **Off unless the run asks,** with 1.x's own switch: `KERNEL_OPT_BACKEND_ORDER=forge` in the environment of
  `hyperloom optimize`. Another backend the variable names (1.x's own kernel agents) is said in one line and left
  out: 2.0 has none of them.
- **Without the switch a campaign still changes kernels,** when its agent chooses to, as ordinary iterations: a
  node run without the lane spent eight of its 24 iterations on a sampler kernel. No forge runs then. `--no-kernel`
  keeps the lane off; it does not keep the agent from such iterations.
- **What the engine is told:** the kernel lane takes its turns and the forge is on in it (a forge runs only inside
  the lane), the time one forge gets (`HYPERLOOM_FORGE_MINUTES`, 120 without
  it; under 70 is refused, since the engine starts no forge it must tell less than an hour), and an agent phase
  long enough to hold one. The engine's work runs `kernelforge` as a module, so this tree's root goes on its
  module path.
- **`hyperloom setup` prepares a host for it either way:** it installs what `kernelforge` imports and checks that
  the command the engine runs for a forge starts. `hyperloom check` has a line for it when the run asks
  (`kernel_forge_ok`).
- **With `--no-kernel` and the switch together the run is refused:** there is no kernel work to hand over.
- **Checked on stand-ins, and half on a node:** the engine's own start check accepts the config, and on a node
  setup, check and the engine's own import probe pass with the switch on. No forge has run through this path yet:
  the first node run had the forge on and the lane off, and the engine started none.

`forge.py` has the rules.

## The flags

| Class | What happens | Examples |
| --- | --- | --- |
| Mapped | goes into the engine's config or the session | `--model`, `--framework`, `--tp`, `--conc`, `--isl`, `--osl`, `--max-hours`, `--target-tput`, `--target-gain`, `--target-roofline`, `--enable-roofline`, `--server-args`, `--extra-env`, `--reference-script`, `--no-kernel`, `--session-dir`, `--resume-from`, `--start-from`, `--benchmark-config`, `--no-agentx-accuracy`, `--max-rounds`, `--no-source-changes`, the machine's settings (below), `--max-power-w`, `--max-per-gpu-power-w` |
| Recorded | kept in the manifest, with no effect yet | `--gpu-type`, `--precision`, `--ep`, `--framework-version`, `--docker-image` |
| Accepted | a switch that turns off a part of 1.x that 2.0 does not run; noted in one line | `--no-research-scout`, `--no-warm-replay` |
| Refused | 2.0 cannot do what it asks: one line that says why, and exit code 2 | `--quantize`, the power and latency budgets, 1.x's loop tuning |

`flags.py` has the whole table. A flag 1.x never had is the parser's error.

### What a target does

`--target-tput N` gives the campaign a target: the whole server's output throughput. `--target-roofline P` gives
it as a share of the session's roofline ceiling, P percent: the front door turns it into that throughput at the
start, says the figure, and refuses it when the session has no ceiling. `--target-gain P` gives it as a gain:
the figure the campaign is graded on, P percent over the campaign's own baseline, which the engine turns into a
number once it has measured that baseline (for an AgentX campaign the interactivity, where a throughput is no
target). They are three ways to say one target: give one. When the campaign's best
figure reaches it, the campaign ends, as in 1.x, with the hours it has left unspent. The figure is the kept
change's own reading, one replay: nothing measures the pair again at that moment. A sweep after the campaign
does (`--enable-conc-sweep`), and the reports then give the gain measured again.

### How many rounds a campaign works

A campaign plans before it works: it reads the model, the framework and a profile, and writes a list of
directions, each a change it expects to pay. A round ends when every direction is closed, kept or given up.

- **One round by default.** When its plan is worked through the campaign ends, also with hours left: what it has
  to show is one plan, worked to its end. The engine's last line of its end says so, and the reports are written.
- **`--max-rounds N`** lets it work N rounds: after a round it reads what the round found, plans again and goes
  on. `--max-rounds 0` sets no limit, and the campaign plans round after round until its hours are spent. 1.x has
  no such flag: it is 2.0's own.
- **A resume may give another number.** A campaign that ended at its rounds goes on when `--resume-from` comes
  with a greater `--max-rounds`, or 0, and with `--extend-hours` when its hours are spent too. With the same
  number the campaign stays ended, and the command says why.
- **A target and the hours still end a campaign first** when they are reached first.

The manifest keeps the number (`rounds.max`), and the engine's config carries it as its policy's
`map_max_rounds`.

### A campaign that keeps to settings

`--no-source-changes` keeps only server arguments and environment variables, as in 1.x. The engine holds
the campaign to it: a change the agent commits to anything else (the framework's code, a tuned table, a file
the server reads, another tree) is reverted before it is measured, the agent is told so from its first
turn, and no kernel work runs, as with `--no-kernel`. With an engine from before it held a campaign to its
settings the flag is refused, since it would only be a request to the agent. With a KernelForge order in the environment the
flag is refused. What the engine does not see is not held: a package installed outside the served tree.
The flag says which campaign a session is: a resume that gives it differently is refused.

### The machine's settings

How much of a card's throughput is there, and at what power, depends on settings a run does not own. Seven
flags of 1.x declare them, and none sets anything (`machine.py`, on `hyperloom/power/`):

| Flag | What it declares | Read with |
| --- | --- | --- |
| `--compute-partition-mode MODE` | the mode the card is partitioned in: SPX, DPX, QPX or CPX | `amd-smi partition` |
| `--gpu-power-cap-w W` | the cards' power cap | `amd-smi static --limit` |
| `--gpu-perf-level LEVEL` | the cards' performance level | `amd-smi metric --perf-level` |
| `--gpu-sclk-max-mhz MHZ` | the limit of the cards' graphics clock | `amd-smi metric --clock` |
| `--node-power-management STATE` | the node's power management, enabled or disabled | `amd-smi node -p` |
| `--node-power-limit-w W` | the limit firmware enforces under it | `amd-smi node -p` |
| `--allow-shared-npm-node` | a permission, below | |

- **Checked before anything is made.** A new run reads the machine first. For each declared value the
  machine is not at, or that cannot be read, it says one line and exits 2: no session is left behind. An
  operator sets the machine before the run, with `amd-smi`, or on the node's management controller for its
  power management.
- **Recorded with or without a flag.** What was read is kept in the manifest under 1.x's names:
  `compute_partition` (the mode, its partitions, a partition's compute units and memory) and
  `gpu_power_settings` (`declared`, `observed` for each card the session's visible-device mask names, `node`).
  The breakdown carries the shape (`metadata.task_config.compute_partition`), `reports/final.json` carries
  both (`compute_partition`, `platform.gpu.compute_partition`, `platform.gpu.power_settings`), and the report
  for a person says so when the card is split. On a host with no `amd-smi` nothing is read and nothing is
  refused, unless a flag declared something.
- **Checked again at a resume.** A flag the resume leaves out stands as the session holds it: the power
  settings a start declared, and the partition mode the session was measured in, declared or not. A flag
  the resume gives takes the place of the session's, as in 1.x, and the machine is held to it.
- **A node whose power management is on** shares one power budget among its cards, so work on the cards a
  session does not use moves its numbers. When the session's visible-device mask leaves some of the node's
  cards out, the run is refused, with or without a flag, unless `--allow-shared-npm-node` is given; the cards
  left out are then recorded (`shared_npm_node`). The permission is not kept: give it again at a resume.
- **A split card is recorded, and no more.** 2.0 places no work on single partitions, so it checks no memory
  against one and says so in a line; `--streams-per-partition` is refused.
- **Not carried:** `--apply-gpu-power-settings` (2.0 sets nothing), and `--max-latency-ms`, which 1.x takes
  for a scriptable framework only.

### The watts

A measured round records the power of the server's cards over its measured window: the suite's own recorder,
turned on in the round's config (`telemetry.gpu`), for a campaign's rounds, a reading's and a sweep point's,
fixed load and AgentX alike (`bench.measure`, on `hyperloom/power/watts.py`).

- **Where it runs.** Wherever `amd-smi` is, as in 1.x; `HYPERLOOM_GPU_POWER_SAMPLING=0` turns it off. It is
  asked at each measurement, so a session carried to another host follows that host. A start says once when
  no round can be sampled.
- **What `bench.json` holds,** each a number of its own:

  | Name | What it is |
  | --- | --- |
  | `gpu_power_total_w` | the mean power of the server's cards over the window, summed over the cards |
  | `gpu_power_avg_w` | the same for one card on average (1.x's name) |
  | `gpu_power_gpu<N>_w` | card N's own mean power, by its `amd-smi` index; `gpu_power_by_gpu_w` holds them all |
  | `gpu_energy_j` | the window's energy |
  | `joules_per_output_token`, `output_tokens_per_joule` | the energy for each token served, and its inverse |
  | `power_throttle_fraction_max` | the largest share of the window a card spent throttled by its power limit |
  | `power_valid` | 1 when the figures are measured; 0 when not, and then `power_unmeasured` says why |

- **Never made up.** A round whose power could not be measured is still a measurement: it has `power_valid`
  0, the reason, and no watts. A round that failed says nothing of power.
- **In the reports.** The baseline's and the kept launch's readings carry a `power` block
  (`session_breakdown.json`, under `outcome.baseline` and `outcome.final`); `reports/final.json` has `power`
  with both and each one's output throughput for each watt (`output_throughput_per_watt`, which is tokens for
  each joule) and the change between them; `reports/final.md` has a table. A session whose rounds recorded no
  power has none of it.
- **The engine reads the same keys as before,** unless the campaign has a power budget (below). The watts
  are in the file for the reports.
- **Not run through the front door on a GPU yet:** the figures in the tests are stand-ins.

### A power budget

`--max-power-w W` and `--max-per-gpu-power-w GPU_ID W` (repeated, a card each) are limits a kept change
must hold, as in 1.x: the server's cards together draw at most W watts, and card GPU_ID (its `amd-smi`
index) at most its own, each as the mean over a measured round (`hyperloom/power/budget.py`). A serving card
with no limit of its own is bound only by the total.

- **Refused before anything is made:** where no round's power can be measured (no `amd-smi`, the sampler
  turned off, or `HYPERLOOM_BENCH=engine`, whose bench reports no power); when a listed card is not one
  the session can use; when the cards' limits add up to more than `--max-power-w`; and under a
  visible-device mask that puts the server on other cards than the first ones, since a round's recorder
  names the server's cards by their place and would read the wrong ones.
- **How a kept change is held to it.** The budget goes into the engine's objective as caps, absolute and in
  watts: on `gpu_power_total_w`, and on `gpu_power_gpu<N>_w` for each serving card with a limit. A change
  over a cap is reverted. The engine also reads those figures of every measurement (the total, and each
  serving card's), so a round that reported no power is not a measurement: a limit nobody measured is not
  one anybody held.
- **The second metric becomes a guard.** An objective's guards stand in place of the pack's second axis, so
  the front door says that axis again beside the caps, as a band guard with the pack's own metric and band
  (read from the pack's file, `config.pack_objective`). It is stricter than the axis it replaces: with a
  budget, a change that buys throughput by spending the second metric beyond its band is reverted, where a
  campaign with no budget keeps it as a point of both. An AgentX campaign's objective has its guards
  already, and only gains the caps.
- **A campaign with no budget gets the config it always got:** no objective of the front door's for a fixed
  load, and the same keys read.
- **The baseline is judged when the campaign has ended,** where 1.x stops at the baseline: the engine holds
  only a change to a cap. A baseline over the budget, or with a card unread, leaves the session with no
  result to deliver: `hyperloom optimize` exits 1, the reports' status is `failed` and their stop reason is
  1.x's, `baseline_over_power_budget`.
- **The budget says which campaign a session is.** The manifest keeps it (`campaign.max_power_w`,
  `campaign.max_per_gpu_power_w`, and `power_budget` with the cards it is held to); a resume that gives
  another value is refused, and one that gives none keeps the session's. A resume is refused where power
  can no longer be measured.
- **In the reports:** `reports/final.json`'s `power.budget` (the two limits, and for the baseline and the
  kept launch why each does not hold them, empty when it does), and a line under final.md's table.
- **Not run through the front door on a GPU yet:** the figures in the tests are stand-ins.

### The agent's credential and model

- **A campaign needs a credential for its agent** in the environment: `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`
  or `CLAUDE_CODE_OAUTH_TOKEN`. With none, the command refuses before anything is made (exit code 2), as
  `hyperloom check` says.
- **A gateway's headers** (`ANTHROPIC_CUSTOM_HEADERS`) may name the key as `${ANTHROPIC_API_KEY}`: it is written
  out for the engine, as in 1.x. A header may repeat the key, so a header and a gateway's address are kept from
  the measured server and its client, and from the session's records, like any secret.
- **The agent's model** is `--claude-model`, else `$CLAUDE_MODEL`.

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
- **The front door runs `inference_suite` as a command** (`python -m inference_suite resolve`, and `run` for
  the bench). It imports only the suite's public contract, to hold the base launch to it before a run.

## The bench

Every measurement of a campaign is one round of `inference_suite`, as in 1.x: the root baseline, each
candidate, each re-run. The engine starts the server; the round takes it as an external one, sends the load
with the suite's pinned client, and writes a report.

- **How:** the front door gives the engine a bench command,
  `python hyperloom/frontdoor/bench.py --config <session>/suite_round.yaml --port <port> --out <dir>`. It runs
  `python -m inference_suite run`, then writes `<dir>/bench.json` with the names the engine reads: the output
  throughput for each GPU, the whole server's, and the latencies.
- **What it needs staged, once:** the suite's tools, in `$USER_DATA_PATH/runtime/tool-cache` or the directory
  `$HYPERLOOM_TOOL_CACHE` names. `hyperloom setup` stages them. By hand it is
  `python -m inference_suite stage --tool-cache <dir>`, with a Python of its own, not the serving image's:
  staging installs packages into the Python that runs it. It needs the network.
- **With nothing staged the run is refused,** before anything is made, with the stage command in the words.
- **`HYPERLOOM_BENCH=engine`** measures with the engine pack's own bench instead. The manifest's `bench.by` says
  which bench made a session's numbers, and the two are not compared.
- **Accuracy** is still the engine pack's check (GSM8K through `lm_eval`).
  On a launch that serves through vLLM's Rust frontend (`VLLM_USE_RUST_FRONTEND=1`), which refuses a request with
  several prompts, the front door sets the check to one prompt a request (`GSM8K_BATCH=1`) and says so; a
  `--extra-env GSM8K_BATCH=N` stands. Without it every change of such a campaign ended unjudged.

## An AgentX workload

`--benchmark-config <file>` asks for a campaign on the AgentX trace replay, with 1.x's file: one `benchmark:`
mapping that names the framework, the model, the precision and, under `envs`, `TP` and `CONC`.

```yaml
benchmark:
  framework: vllm
  model: org/model            # the name recipes know the model by
  precision: fp8
  agentx: {enabled: true}
  envs: {TP: 4, CONC: 8, MODEL_PATH: /models/model}
```

- **Or the ordinary flags, with 1.x's switch:** `HYPERLOOM_AGENTX=1 hyperloom optimize --model ... --framework
  vllm --precision fp8 --tp 4 --conc 8` is the same campaign with no file. The session keeps the workload as
  `benchmark.yaml`, in the form 1.x writes, and `--benchmark-config` takes that file again. The same flags are
  refused as with a file, and a resume needs neither the switch nor the file.
- **The file binds the campaign.** `--framework`, `--tp`, `--conc`, `--model`, `--precision`, `--ep` and
  `--docker-image` may say the same as the file or nothing. `--isl`, `--osl`, `--max-model-len` and
  `--target-tput` are refused with it: a replay has no sequence shape, and a throughput is no target for it.
- **Optional under `envs`:** `MODEL_PATH` (where the weights are, when `model` is a name), `DURATION` (the trace
  window in seconds, 3,600 without it), `EP_SIZE`, and `WEKA_LOADER_OVERRIDE` (the corpus, when the base
  launch's recipe names none).
- **Refused in the file,** each by name: a framework other than vLLM and SGLang, `agentx.mode` other than
  `canonical`, `agentx.launch_overrides` (give the launch with `--reference-script`, `--server-args` and
  `--extra-env`), any `AIPERF_*`, `AGENTX_*` or `AGENTIC_*` under `envs`, `speculative_draft_limits`, and a
  profiler that is turned on.
- **The base launch is resolved for an AgentX workload,** and one resolved for another workload is refused.
- **Every measurement is one replay,** a round of `inference_suite` with `workload: agentx`: the recipe's corpus,
  11 warmup requests for each lane, the client's fast mode off. The client reads the corpus from the hub, so it
  is given `HF_TOKEN` by name. `HYPERLOOM_BENCH=engine` is refused.
- **A replay counts as a measurement** only when it completed, was not cut by its failed-request threshold, sent
  nothing longer than the server's context, and at most 10 % of its requests failed. Otherwise `bench.json`
  says why and holds no figure.
- **The campaign is graded as in 1.x:** on the p50 of normalized interactivity, which must rise 2 %, with its
  p90, the total token throughput and the decode speed each within 5 %. `reports/final.json` says `graded_on`
  and the figure at both ends; the gain is that figure's.
- **A replay is long.** One may take 130 minutes at concurrency 8 with the full window, and more at a higher
  concurrency; the run says the bound at its start. Give `--max-hours` for the number of measurements wanted:
  the baseline is one, and each candidate at least one more.
- **A reading of an AgentX session** (`api.reading`, `api.pair`) is one replay of the campaign's corpus, for
  the campaign's own window, on a server of its own. It takes a concurrency and no sequence lengths, and its
  graded figure is the interactivity (`Reading.graded`), which a pair's gain is of.
- **Its accuracy is scored after the campaign,** not at each change as in 1.x: the engine checks each change
  with a smoke, and when the campaign has finished the launch it kept is scored against the one it began with
  (GSM8K, each on a server of its own, the acceptance simulation taken out; "The accuracy check" below). The
  reports carry the two scores and the verdict. `--no-agentx-accuracy` turns the check off, at the start or at
  a resume; for a campaign that is not AgentX the switch is refused, as in 1.x.
- **Tested with a stand-in engine and invented figures.** The round's config passes the suite's own contract and
  the campaign's config the engine's own start check. No replay has been run through this path on a GPU.

`agentx.py` has the rules.

## What a campaign shares

Nothing, unless its user asks. The engine can send a campaign's records to a knowledge base at its end; the front
door writes that off in the engine's config (`"kb": false`) whatever the engine's own default is. A run whose
environment names a knowledge base (`HYPERLOOM_GLOBAL_KB_URL`) shares with it, and says so at its start.

## The knowledge base

The package `hyperloom_kb` is carried from Hyperloom 1.x with its three commands: `hyperloom-kb-serve` serves one
knowledge base over HTTP on this host, `hyperloom-kb` is its client, and `hyperloom-kb-collect` reads one JSON
document through a mapping and publishes an Experience for each unit the mapping finds. They need PyYAML, which
the `runner` and `forge` extras bring.

- **A 2.0 campaign reads no knowledge base,** at its start or after. 1.x's flags for its recipe KB are taken and
  noted (`--degraded-kb`, `--no-warm-replay`, `--no-recipe-sediment`); `--warm-replay-min-confidence` and
  `--recipe-sediment` are refused.
- **What shares a 2.0 campaign is the engine,** at the campaign's end, and only when asked (above). It is not
  `hyperloom-kb-collect`.
- **`hyperloom-kb-collect` finds nothing in a 2.0 session.** Its packaged mapping for a breakdown,
  `hyperloom-sbd-v6`, makes one Experience of each attempt of 1.x's framework agent, and a 2.0 breakdown holds
  iterations and no such attempt. Given one, the command exits 0 and collects nothing, with 1.x's reason for a
  session it passes over (`session_not_graded_on_throughput`), which is not true of a 2.0 session graded on
  throughput. `tests/test_kb_and_a_session.py` holds this, so that a change on either side shows.

## The session directory

`$USER_DATA_PATH/<model>/<UTC>-<8 characters>/`, or `--session-dir`.

| Entry | What it is |
| --- | --- |
| `manifest.json` | the session's id, the campaign's settings, the recorded flags, each start |
| `base_launch.json` | the frozen base launch, when one was given |
| `suite_round.yaml` | the config of one measured round, which every bench of the campaign runs |
| `benchmark.yaml` | the AgentX benchmark config the session was started with, when one was given |
| `engine_config.json` | the config the engine runs on |
| `engine/` | the engine's own session |
| `readings/` | each reading made of the session, in a folder of its own |
| `optimizer_runs/` | the engine's output, one log for each start |
| `session_breakdown.json` | the session, its task, its outcome and one timeline event for each iteration (`hyperloom.session_breakdown.v6.1`) |
| `reports/final.json`, `reports/final.md` | the result in short, for a program and for a person |
| `current_setting.sh` | the launch the campaign ended on, as a script |
| `patches/landed.patch` | the source changes it kept |

`hyperloom optimize --resume-from <session>` starts the engine again on the same session. A campaign setting given
differently from the session's is refused.

A session may be resumed where the served tree is as installed: another container of the same image, on the same
path. A session whose campaign never started gets its repository made there. One whose campaign has run gets the
campaign's tree laid in before anything runs on it ("A campaign over several jobs", below).

## A campaign over several jobs

Where a job may run only a few hours, a campaign goes from job to job. The session directory is on storage every
job reads; the served tree is each job's own. Every job runs the same two lines, the first job with the campaign's
command line and each later one with `--resume-from`:

```bash
export HYPERLOOM_JOB_MINUTES=225                      # this job hands the campaign over 225 minutes from now
export HYPERLOOM_JOB_SUCCESSOR="sbatch next-job.sh"   # optional: your scheduler's command for the next job
hyperloom optimize --resume-from "$SESSION_DIR"       # exit code 75: handed over, the next job carries it on
```

| Variable | |
| --- | --- |
| `HYPERLOOM_JOB_MINUTES` | this job's hand-off time, in minutes from the command's start. The engine starts no iteration that would end after it, saves a checkpoint and ends, and the command exits 75 |
| `HYPERLOOM_JOB_UNTIL` | the same as a time: epoch seconds, or ISO 8601 with a timezone (one of the two) |
| `HYPERLOOM_JOB_SUCCESSOR` | the command that submits the next job. It is run once, when three quarters of this job have passed, so the next job is queued and provisioned when this one ends |

- **The campaign's time is the time it runs.** `--max-hours` is summed over the campaign's jobs and resumes,
  as in 1.x: the wait for the next job, or a day between a stop and a resume, is not spent. A job's hand-off
  time ends the job's part, never the campaign.
- **More time for a campaign that has spent its own:** `hyperloom optimize --resume-from <session>
  --extend-hours H`. The manifest keeps each grant.
- **The next job's tree.** In a new container the served tree is as installed. The command makes it a repository
  again and the campaign's tree is laid into it: by the engine at its start, from the checkpoint the last job
  handed over; or, when the last job ended another way or was killed, from the session's latest checkpoint, before
  the engine starts. A campaign with no checkpoint yet goes on from the tree as installed.
- **A start that was cut is made again.** The repository the command makes is marked as unfinished until the
  campaign's tree is in it: until the restore has ended well, or, after a hand-over, until the engine has laid
  the tree in. A job killed in between leaves the mark, and the next `--resume-from` takes that repository apart
  and starts from the tree as installed. A reader of the session (a reading, a sweep, the accuracy check) leaves
  a marked repository alone while the campaign runs.
- **A next job that starts early** waits for the last job's hand-over, up to half an hour past that job's hand-off
  time. A job that was killed is not waited for: a quarter of an hour without a word from it, and the next job
  goes on from the latest checkpoint.
- **It needs the same image.** A checkpoint is laid onto the tree it was made from. Another image's tree is
  refused, the tree is left as it was found, and the command exits 2.
- **A tree that is a git checkout of your own** (`--framework-path` to a clone) is not made again: resume such a
  campaign where its commits are, or keep the clone on storage every job reads.

## The deliverables

They are projected from the engine's records, and nothing is measured again.
`hyperloom session breakdown --session-dir <session>` writes them again, with 1.x's command line: the session is
`--session-dir`, else `$INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR`, or a bare word; `-o FILE` writes the breakdown
alone to another place, `--dry-run` writes nothing, `--print` adds the whole document. It prints `Wrote <path>` and
one line on the session (`session_id=...  stop_reason=...  gain_validated=...`), as 1.x does, then the other files
it wrote. Exit code 0, 1 when a write failed, 2 for a directory that is not there or holds no session.

- **The throughput is the whole server's,** as in 1.x. The engine's own metric is for each GPU and is kept beside
  it, under `measured`.
- **The final figure is the last kept change's own reading,** which ran with every earlier kept change in place.
  No separate run measures the whole stack again, so `validated_total_gain_pct` is null and the gain is
  `chain_total_gain_pct`. Each reading is one replay.
- **What was not measured is null, never 0.** A round of `inference_suite` reports the mean latencies 1.x
  published (`ttft_mean_ms`, `e2el_mean_ms`). The engine pack's own bench reports medians and percentiles only,
  and then those two are null.
- **No secret is written:** a variable whose name says it holds one is kept as a hash in the breakdown and left
  out of `current_setting.sh`, with a line that names it.

## Looking at a session

Two commands read a session and write nothing. Each takes the session directory, and without one the session that
1.x's launcher pinned (`$INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR`), for a script that still sets it.

```bash
hyperloom session state [<session>] [--lifecycle-limit N]
```

It says where a session stands, while it runs or after.

- **The lines are Hyperloom 1.x's:** `session_id`, `session_dir`, `stop_reason`, `baseline_tput`,
  `cumulative_gain_validated`, `current_best`, `last_trace_analyze`, `explore_last_round` and `phase`, one
  `key: value` a line, in that order. A key 2.0 has no fact for is `None`, as 1.x printed a value that was
  missing: 2.0 runs no validation round and no trace analysis of its own.
- **`baseline_tput` and `current_best` are the deliverables' figures:** the whole server's throughput, and the
  reading of the tree the campaign stands on, with its gain over the baseline.
- **`phase`** is what the engine is doing now, and `CLOSED` once it wrote its end.
- **Six lines are 2.0's own:** `run` (the campaign's last job: `running`, `handed over`, `gone` or `ended`),
  `outcome` (how the engine ended), `iteration`, `keeps`, and `hours_run` and `hours_left`: the campaign's
  hours, counted in the time it runs, of its `--max-hours` and what `--extend-hours` gave it since.
- **Then the journal's last events,** under 1.x's heading `--- lifecycle (last N of M) ---`, twelve unless
  `--lifecycle-limit` says another number: `#<seq> <name> [<kind>] <status>`, with a detail and a few facts where
  the entry has them.

Exit code 0; 2 for a directory that holds no session, and when no session is named.

```bash
hyperloom session events [<session>] [--all | --limit N]
```

It counts what the session's journal holds and prints one JSON object, `{category: count}`, with sorted keys.

- **The command, its flags and the form of the output are Hyperloom 1.x's;** the categories are 2.0's own. 1.x
  counted the requests and responses in its coordinator's database, which 2.0 does not have.
- **A category** is `<kind>:<name>` for an entry that only says something happened, such as
  `event:iteration_start` or `event:keep`. It is `<kind>:<name>:<state>` for an entry that says how a thing
  stands: its status, its decision, or how it ended.
- **A run that stands still** shows as it did in 1.x: starts with no end beside them.
- **The window** is the journal's last 500 entries; `--limit N` sets another, and `--all` counts the whole journal.

Exit code 0, also for an empty journal (`{}`); 2 with one line for a session that has no journal, and when no
session is named.

## After a run that ended badly

```bash
hyperloom recover --session-dir <session> [--force]
```

It writes the session's reports again from the engine's records, after a job that was killed or a run that broke
before it wrote them, and says how the campaign stands. Nothing is measured again.

- **The lines are Hyperloom 1.x's:** `recover           : <session>`, then
  `close_sequence_done=... breakdown_exists=...`, then either `-> already complete (...)` or
  `rebuilt breakdown : <path>`.
  - `close_sequence_done` is whether the engine wrote the end of the session's last run.
  - A session is complete when it did and the breakdown is not older than that end. It is left as it is;
    `--force` rebuilds it anyway.
- **What is written** is what `hyperloom session breakdown` writes: the breakdown first, then a `wrote` line for
  each other file.
- **Three lines are 2.0's own.** `campaign` says how the campaign stands: ended and how, handed over, its job
  still runs, its last job is gone, or not started. `its hours` says how many it has run and has left; a
  campaign that can go on and has none left needs `--extend-hours` on its resume, and the line says so.
  `to carry it on` gives the command that carries it on, when it can go on.
- **A session whose job still runs** is left to that job, which writes the reports at its end. `--force` writes
  them as the records stand.
- **`--confirm-stopped`, `--confirm-scope-gone` and `--confirmation-reason` are refused,** each by name, in one
  line, before anything is read. In 1.x they recorded an operator's word that a dead run's processes were gone, so
  that a refused resume could go on. 2.0 keeps no such record and needs no such word: a job that was killed is
  taken as gone after a quarter of an hour without a word from it, and `hyperloom optimize --resume-from` then
  goes on by itself.
- **Without `--session-dir`** it takes the pinned session, as the two commands above do.

Exit code 0. It is 1 when the rebuild failed (`ERROR: <type>: <message>`; the campaign's lines still follow), and
2 for a refused option, for a directory that is not there or holds no session, and when no session is named.

## For code that arranges campaigns

A workflow starts each campaign through one call, and reads a session only through what the call returns:

```python
from hyperloom.frontdoor import api

run = api.campaign(["--model", "/models/my-model", "--framework", "vllm", "--conc", "64", "--max-hours", "2"])
run.exit_code      # hyperloom optimize's exit code
run.session_dir    # the session; None when the run was refused before one was made
run.refused        # why it was refused, one line each
run.result()       # reports/final.json: the baseline, the kept launch's figure and gain, how it stopped
run.breakdown()    # session_breakdown.json
run.lessons()      # each iteration: the change, KEEP or REVERT or PROBE, the reason, the findings, the figure
run.directions()   # the campaign's map at its end: each direction, its state, why it was closed
```

A reading measures and changes nothing: one round of a session's tree, with one of its launches, on a server the
round boots and stops itself. It is the bench that measures a campaign, so its figures compare with a campaign's.

```python
kept = api.reading(run.session_dir)                              # the kept launch, on the tree as it stands
start = api.reading(run.session_dir, launch="start")             # what the campaign began with, on the tree it began on
at_c8 = api.reading(run.session_dir, conc=8)                     # the kept launch at another point
variant = api.reading(run.session_dir, launch="start", server_args="--max-num-seqs 16", extra_env={"X": "1"})
kept.measured, kept.output_throughput, kept.figures, kept.run_dir, kept.refused
both = api.pair(run.session_dir)                                 # start then kept, one after the other
both.base, both.candidate, both.gain_pct
```

`server_args` and `extra_env` put a variant of the caller's own on top of the launch, as `--server-args` and
`--extra-env` do for a campaign; read a control and its variants one after the other on one machine to compare
them. The tree goes with the launch unless it is named: the tree the session began on for `start`, the served tree as it
stands for `kept`. So a reading of `start` made where a campaign has run is of the tree before the campaign, not of
what it left there. `tree="first"` and `tree="standing"` name the two, and `tree` may be any commit of the served
tree; a commit is checked out for the reading and put back after. Where the tree is as installed and in no
repository (another container of the same image), a reading of any tree but the first has the campaign's tree
laid in before it, as a resume there does; a session with no checkpoint yet is read on the tree as it is, and
what cannot be laid in (a campaign that still runs, another image's tree) refuses the reading. One container
may hold one framework tree and several sessions: a reading of the kept launch that names no tree is refused
where the served tree is not the one its session's campaign last kept, and `tree="standing"` reads the tree
as it stands all the same.

A reading reads a session. Before any campaign, `api.prepare(argv)` makes the session a campaign would run in and
runs none: the base launch resolved, the served tree taken. Readings of its start launch and of variants of it
follow, and `api.campaign(["--resume-from", session])` starts a campaign on it later. A reading of `kept` on a
session that kept nothing is a reading of its start launch. A reading needs
the suite's tools staged, as a campaign's bench does, and the served tree on this machine. Its files are in
`<session>/readings/`.

The arguments are `hyperloom optimize`'s. A refused run is a result, never an exception or an exit. A resume is the
same call with `--resume-from <session>`; `api.has_session(directory)` says whether a directory holds a session to
resume. `--session-dir` is taken only below `$USER_DATA_PATH`. The files inside a session are the front door's own and may change; the
call's result is the edge to build on.

## What a campaign kept, for another campaign

A flow may merge what two campaigns kept, and may start a campaign from what another left. Three things serve
it. Each rests on a command of the engine's (`export`, `lay`, `merge`): with an engine that lacks one, an export
is said not to be written, and a start or a merge ends with the engine's refusal.

- **The export at a campaign's close** (`export.py`). Straight after the engine's end, a campaign that finished
  with a result is asked for the export of what it kept: its kept tree and its kept launch, as something that
  travels to another container. The front door reads nothing of it.
  - The manifest's `export` keeps whether it was written, the engine's exit code, the time, and the commit the
    campaign had kept then.
  - An export that is not written takes nothing from the campaign: one line says so, and the command exits as
    it would have.
  - A resume that starts the engine again takes the mark away, and the campaign's next finished end asks again.
- **`--start-from DIR`** begins a new campaign on what the session in `DIR` kept (`begin.py`). The engine lays
  that session's kept tree into the served tree before the campaign's first start, and the launch it kept is
  the launch the campaign begins with, with `--server-args` and `--extra-env` after it. **`--start-from
  installed`** begins it on the tree as it was installed, whatever an earlier campaign in the same place left
  of it. A campaign that is given no start begins on the tree as it stands.
  - The manifest keeps the start under `started_from`, and the tree the campaign began on by its commit
    (`tree_commit`) and by its hash (`tree`), which is the same wherever the same files are.
  - Refused before anything is made: a session with no current export; one of another model, framework,
    workload or tensor-parallel size; the flag with `--resume-from`; a session given with `--reference-script`.
  - A lay the engine refuses, or one that fails with the tree put back, leaves no session. One that could not
    put the tree back leaves the session, marked, and nothing is begun or resumed there.
- **`api.merge(onto, add, session_dir=...)`** merges what the campaign of the session `add` kept onto what the
  campaign of `onto` kept, in a session of its own (`merge.py`):

  ```python
  got = api.merge("/sessions/c8", "/sessions/c64", session_dir="/sessions/merge-1")
  got.exit_code      # 0 done, whatever became of the addition; 1 failed; 2 refused; 3 held; 4 unsafe; 75 cut
  got.outcome        # what became of the addition, as the engine booked it, with the comparison's figures
  got.session_dir    # the merge's session, which reads as a campaign's at its end
  ```

  - The engine lays the base, adds the other campaign's kept work, measures the result against the base on this
    machine, and keeps it or puts the base back. The addition is measured at the point its own campaign ran at
    unless `conc`, `isl` or `osl` is given. `start` names the session both campaigns started from.
  - The merge's session begins with the launch the base kept, and its kept launch is the merged one. A reading,
    a sweep and an accuracy check read it, a campaign starts from it, and a later merge takes it as its base.
  - Refused before anything is made: a session with no current export; the base and the addition the same; two
    campaigns that differ in the model, the framework or its path, the tensor-parallel size, the precision, the
    workload, the bench or the served tree's place; two campaigns that began on different trees.
  - `4` is the merge's own code: the served tree could not be put back, and nothing may be served from that
    container (`Merge.unsafe`). A merge cut at its job's hand-off time exits 75, and the same call takes it up.

## The concurrency sweep

A campaign works at one concurrency. A sweep changes nothing and reads two arms at each concurrency of a ladder:
the launch the campaign began with on the tree it began on, and the launch it kept on the tree it kept
(`sweep.py`). `hyperloom optimize` runs it after a campaign that asks for it; it is also a function,
`api.sweep(session_dir, concs=[...])`, and a command for a session whose campaign has ended. Both commands run
the sweep as steps of the flow that follows a campaign (`hyperloom/workflow/after.py`): its first step, a step
for each point, a step that stops each arm's server and a last one that settles it, each a job that the
workflow's runner starts once, behind the accuracy check when the session asks for both. The session keeps
that run's record under `flows/`:

```bash
hyperloom conc-sweep <session> --conc-sweep-concs 4,16,32
```

- **The ladder:** the concurrencies given, else the ones the base launch's recipe publishes, each time with the
  campaign's own: the campaign's first, then ascending.
- **Each point is a reading,** one round, and an arm's points share a server: the baseline arm is booted once
  and read at every concurrency, then the optimized one (`api.readings` is that for one launch). A round that
  does not measure ends its server, and the next point boots one.
- **An arm's server is held in the session** from the arm's first point to its stop
  (`readings/sweep-<launch>-held-<arm>/`, with the suite's record of the server and `held.json`), and the
  served tree stays at the arm's commit for as long. So a point may be read by another process than the one
  before it. A sweep that is cut stops the server and puts the tree back; a point that finds its arm's server
  gone boots one.
- **A sweep is steps:** `sweep.begin` (which arms can be read here, a skip, the summary begun with what an
  earlier sweep left), `sweep.point` (one arm at one concurrency), `sweep.arm_stop` and `sweep.end` (the
  status and the curve). `sweep.steps(session_dir, concs)` lists them in their order. What one step leaves
  for the next is in the session, in the summary. `api.sweep` runs them in one process.
- **A point's launch** is the one the recipe publishes for its concurrency, with the arm's changes on top;
  where the recipe publishes none at that concurrency, the nearest higher one. A point whose launch is not
  the one before it boots a server of its own. A base that is no recipe's (a launch file of yours) is swept
  with the session's own launch at every point. The summary's `point_launches` says which: `source` or
  `session`. `api.reading(..., point_launch="source")` reads one point that way.
- **What it leaves** in `<session>/reports/`, written again after every point: `conc_sweep_summary.json` and
  `conc_sweep_raw.csv`, with Hyperloom 1.x's keys (schema 2.1). A point's `output_throughput` is the whole
  server's.
- **An AgentX session** is swept by replays: each point replays the campaign's corpus for the campaign's own
  window, on a server of its own, a concurrency's two arms one after the other, and the comparison is on the
  figure the campaign is graded on (the p50 of normalized interactivity). A point is as long as the window
  and more, so a ladder of seven concurrencies is fourteen such replays.
- **Skipped, with a reason,** when the campaign kept no change, when there is no concurrency to sweep, and
  when the campaign kept a source change and its tree is not here. In another container of the same image the sweep has the campaign's tree laid in first, as a
  resume there does; the kept tree is not here when that is refused, and `skip_detail` says why. Nor is it
  here after another session's campaign has run on the same tree.
- **Refused** while the session's campaign still runs.
- **A sweep that was cut is carried on:** the same call measures only the points that are missing, as long as
  each arm's launch and tree are what they were. SIGINT or SIGTERM cancels it between two points; a signal
  sent to the whole process group stops the round in flight too, and that point leaves no row and is read
  when the sweep is carried on. With a hand-off time in the environment it ends before a point that would
  not fit, with exit code 75.
- **Its exit codes:** 0 when it ended `succeeded`, `partial` or `skipped`; 1 when `failed` or `cancelled`; 2
  refused; 3 another sweep holds the session; 75 handed over.
- **The curve:** at its end the sweep draws `reports/conc_sweep_curve.png`, both arms, a point a concurrency,
  on the axes its comparison is read on (`sweep_plot.py`, Hyperloom 1.x's chart). It needs matplotlib, which
  this tree does not install; without it there is no curve, and the sweep says so.
- **After a campaign:** `hyperloom optimize --enable-conc-sweep`, or `--conc-sweep-concs C1,C2,...` (which
  asks for it too), sweeps a campaign that has finished, apart from its hours. 1.x swept by default; 2.0 does
  when it is asked to, and `--no-enable-conc-sweep` says no. A campaign that did not finish is not swept, and
  a sweep that fails takes nothing from one that did: the command's exit code is the campaign's.
- **The gain, measured again:** the sweep's pair at the campaign's own concurrency is the whole stack measured
  again, the launch the campaign began with and then the one it kept. The reports give it as the validated
  gain (`cumulative_gain_validated` in `final.json`, `validated_total_gain_pct` in the breakdown, a line in
  `final.md`); without a sweep there is none, and the gain is the last kept change's own reading.
- **In the reports:** `reports/final.json` points at the summary and the curve (`conc_sweep_summary`,
  `conc_sweep_curve_png`), `session_breakdown.json` holds the summary as it is, and `reports/final.md` has a
  table, a row a concurrency.
- **Over several jobs:** a sweep that a job's hand-off time cuts makes the command exit 75, and the next job's
  `--resume-from` carries the sweep on without starting the engine again.

## The accuracy check

A campaign is graded on speed, and its own checks do not always score the model's text: an AgentX campaign's
launch simulates the acceptance of a draft, and the engine checks each of its changes with a smoke. The
accuracy check scores a session after its campaign: the launch the campaign began with on the tree it began
on, then the launch it kept on the tree it kept (`hyperloom/frontdoor/accuracy.py`, `api.accuracy`). It
changes nothing.

```bash
python -m hyperloom.frontdoor.accuracy <session> [--limit 400]
```

- **Each score is an accuracy reading:** a round of the bench with no load and its eval alone (GSM8K, five
  shots, at the campaign's concurrency), on a server of its own. Every acceptance simulation is taken out of
  the launch, so the eval scores the model's own text: the base launch's golden layer is left out, and what
  the launch itself sets of one is removed. A draft stays as the launch names it. `--limit` is how many of the
  task's questions a round scores; without it, all.
- **The verdict** is Hyperloom 1.x's rule: the kept launch passes when its score is at most 0.05 below the
  baseline's. Two scores compare only when the suite defined both evals alike; else there is no verdict.
- **What it leaves:** `<session>/reports/accuracy.json`: `status` (`passed`, `dropped`, `not_scored`,
  `skipped`, `cancelled`), `passed`, the `tolerance`, the `drop`, and for `baseline` and `optimized` each its
  `accuracy`, its round's status, its folder and how long it took (`seconds`).
- **A campaign that kept no change** has the launch it began with scored and no verdict (`skipped`,
  `no_optimization`). A session whose kept tree is not here is skipped as a sweep of it is.
- **Carried on, one reader at a time, and a stop:** as the sweep. A round that scored is not run again; the
  check holds the sweep's lock; with a hand-off time in the environment it ends before a round that would not
  fit, with exit code 75. A round is taken to last as long as the one before it.
- **A check is steps,** as a sweep is: `accuracy.begin`, `accuracy.arm_round` for each arm and `accuracy.end`,
  which gives the verdict; `accuracy.steps` lists them, and what one leaves for the next is in the report.
  `api.accuracy` runs them in one process, and the flow that follows a campaign runs each as a job.
- **Its exit codes:** 0 when it ended `passed`, `dropped` or `skipped` (a verdict against the kept launch is
  a result, not a failure of the check); 1 when `not_scored` or `cancelled`; 2 refused; 3 the session is held;
  75 handed over.
- **After a campaign:** `hyperloom optimize` runs the check for an AgentX campaign that has finished, before
  the sweep when one is asked for, apart from the campaign's hours; `--no-agentx-accuracy` says no. A campaign
  that did not finish is not checked. A check that fails or is refused takes nothing from the command's exit
  code. **A check that finds a drop fails the command** (exit 1): Hyperloom 1.x never delivers a launch that lost
  accuracy, and 2.0, which scores once after the campaign, says so then. The reports' status is `failed`, and
  the sweep, when one was asked for, still runs.
- **In the reports:** `reports/final.json` points at the report and gives the verdict (`accuracy_check`), and
  its `baseline_accuracy` and `current_best.accuracy` are the check's two scores when the campaign scored none
  of its own; `session_breakdown.json` has the same two scores and the verdict as a note of its validation
  (1.x's schema has no block for the check); `reports/final.md` says the two scores and the verdict under its
  table, and says so plainly when the kept launch dropped.
- **Over several jobs:** a check that a job's hand-off time cuts makes the command exit 75, and the next job's
  `--resume-from` carries it on, and the sweep after it, without starting the engine again.

## The roofline's ceiling

A new session works out a ceiling on its output throughput, once, at its start, and keeps it in its manifest
(`roofline`). It is Hyperloom 1.x's ceiling, carried (`hyperloom/roofline/`): each operator of a decode step takes
at least its FLOPs over the card's peak rate and at least its bytes over the card's memory bandwidth, and the
step takes their sum. It is a bound from a model of the operators, not a measurement, and it costs no GPU time.

- **Its inputs:** the model's `config.json` and the size of its weights; the session's own point (the launch's
  tensor-parallel size, the concurrency, the sequence lengths); the precision the launch names
  (`--quantization`, `--dtype`), else the checkpoint's; and what the card reports of itself (compute units,
  clock, memory bandwidth).
- **The record** has the names 1.x's roofline snapshot gives the same figures: `theoretical_peak_tok_per_sec`
  (the ceiling, for the whole server), its memory and compute sides, `roofline_bound_kind`,
  `roofline_provenance` (what it was computed from) and `perfmodel_breakdown` (each operator's share).
- **No ceiling** is a record too, with its reason (`available: false`, `why`), and refuses nothing: a card whose
  memory bandwidth cannot be read (only `amd-smi` reports it) or whose kind has no peak rate in the table, a
  model whose files are not on this machine, an AgentX workload, which names no sequence lengths, and
  `--no-enable-roofline`.
- **In the reports,** under 1.x's names: `reports/final.json` has `roofline_comparison` (the baseline's throughput
  and the kept launch's, each as a share of the ceiling, and the difference), `reports/final.md` has
  `## Roofline Comparison` with 1.x's table, and the breakdown's `close.roofline_progress` has the ceiling, 0.70
  of it as the target, and the session's throughput curve (the baseline, then each kept change). A session
  with no ceiling has no comparison, and a progress block without one.
- **A kept launch that names another precision** than the one the campaign began with (`--quantization`,
  `--dtype`) has a ceiling of its own, worked out when the report is written from the card the record holds
  and the model's files; the two shares are then not compared.
- **A target as a share of it:** `--target-roofline P` (above). 1.x compares the share at each roofline
  snapshot; 2.0 has one ceiling, so the target is one throughput for the whole campaign.
- **`--no-enable-roofline`** leaves the ceiling out, and `--enable-roofline` says what is so already.
- **Not yet:** 1.x's shares of the GPU's time, its top kernel and its kernel table need a trace, which 2.0
  does not take: those rows of the table show no figure, and the section says so.

## The engine's own commands

`hyperloom engine <arguments...>` passes its arguments to the engine's own command line, so that Hyperloom is the one
entry point (`passthrough.py`). It adds no meaning: the engine is found as `hyperloom optimize` finds it and is
given the environment a campaign gives it; the arguments, the output and the exit code are the engine's, and
`hyperloom engine --help` shows the engine's help under four lines of its own.

A session of Hyperloom's holds the engine's: its session directory is `<session>/engine`, its config
`<session>/engine_config.json`.

```bash
hyperloom engine status --session <session>/engine        # where the session is, as one line of JSON
hyperloom engine check --config <session>/engine_config.json
```

What the engine's commands do is the engine's to say. A command that changes a session (a pause, a restore, a
message) acts on the engine's records directly: the front door reads them again at its next `--resume-from`.

## For a launcher

A launcher is a script that starts `hyperloom optimize` detached, reads which process it started and which session
that process serves, and acts on the exit code. It can rely on three things, which are Hyperloom 1.x's.

- **The launch line.** Once the session directory is made, and before the engine starts, stdout carries one line:

  ```text
  HYPERLOOM_LAUNCH event=launch pid=... session_dir=... session_id=... run_log=... manifest=... gpu_type=... framework=... model=...
  ```

  - The keys and their order are 1.x's. Each value is shell-quoted, so `eval` of what follows `HYPERLOOM_LAUNCH`
    restores it, whatever it holds.
  - `run_log` names the file this start's engine output is in. In 1.x it was empty.
  - A resume prints the line again: the same session, and this start's log.
  - A run that is refused prints no line: nothing was made.
- **`--launch-info-file PATH`** writes the same keys as JSON, makes the file's folder, and prints
  `Launch info file: PATH`.
- **The exit codes** below. 0 to 3 mean what they meant in 1.x. 1.x's 4, a failed quantization before the run, is
  gone: `--quantize` is refused on the command line, with a 2. 75 is 2.0's own, and it is no failure: a launcher
  that takes every code but 0 for one must learn it.

`tests/test_launcher_contract.py` holds all three, against 1.x's reference and this page.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | the campaign finished, and has a result |
| 1 | it failed, or was stopped before its end; or it finished with no result to deliver: nothing was measured (the engine counted no baseline), or the launch it kept failed the accuracy check. The reports' status is `failed`, and `final.md` says which |
| 2 | the command line was refused, or the engine refused to start |
| 3 | another process holds the session |
| 75 | the campaign was handed over at this job's hand-off time (`HYPERLOOM_JOB_MINUTES`): not ended, the next job carries it on with `--resume-from` |

## Not here yet

A GSM8K round at each change of an AgentX campaign: its accuracy is scored once, when the campaign has finished.
