---
myst:
    html_meta:
        "description": "Run a Hyperloom session with hyperloom run: the environment it needs, its options grouped by what they control, resuming and finishing a session, the concurrency sweep, and the launcher contract."
        "keywords": "Hyperloom, hyperloom run, session, multi-branch, RSI archive, runner cache, Recipe KB, AgentX"
---
# Run a Hyperloom session

`hyperloom run` starts one session: PRELUDE, EXPLORE, FINAL and CLOSE (see
[Hyperloom optimization loop](../conceptual/optimization-loop.md)). `hyperloom run --resume SESSION_DIR` continues
one that stopped before FINAL (see [Resuming a stopped session](#resuming-a-stopped-session)), and
`hyperloom final-only SESSION_DIR` runs FINAL and CLOSE alone over a session that ended before FINAL.

```bash
hyperloom run --model /models/Llama-3-8B --framework vllm --tp 2 --conc 16 --isl 1024 --osl 512
```

Only `--model` is required: each workload option not given takes its default or is read from the checkpoint or the
machine's cards (see [Options of `run`](#options-of-run)), and the session logs one line naming every value and
whether it was passed, a default or detected. Environment variables such as `TP` or `FRAMEWORK` are not read.
The session directory is created under `USER_DATA_PATH` and its path is printed when it starts, followed by the
launch line a launcher reads (see [Launcher contract](#launcher-contract)).

To have an agent launch and watch the session, give it the `hyperloom-run` skill with the workload:
`.agents/skills/hyperloom-run/SKILL.md`, `.claude/skills/hyperloom-run/SKILL.md` or
`.cursor/skills/hyperloom-run/SKILL.md` in a `pip install --target .` workspace,
[`hyperloom/skills/hyperloom-run/SKILL.md`](https://github.com/AMD-AGI/Hyperloom/blob/main/hyperloom/skills/hyperloom-run/SKILL.md)
in a source checkout. The skill runs `install.sh` in the agent's own shell before every launch, as that shell does
not inherit the environment sourced during installation.

## Starting a session with `hyperloom run`

`hyperloom run` (also `python -m hyperloom run`) opens one branch unless `--max-branches N` gives more. The other
session commands are `review` (see [Review the agent map](multibranch-review-gate.md)), `final-only`,
and `conc-sweep SESSION_DIR` (see [Concurrency sweep after CLOSE](#concurrency-sweep-after-close)).

```bash
hyperloom run --model /models/Llama-3-8B --framework vllm --gpu-type mi355x \
  --workload inferencex --tp 2 --conc 16 --isl 1024 --osl 512 --precision fp8 --max-hours 6
```

- **One branch:** the only branch runs as many tests at once as fit at TP. A new branch opens only after it is
  stopped, so there is rarely a second branch to fork from or to repair. `--specialist-prompt` and
  `--autonomous-agent` each take a branch: more than one of them in total is a usage error unless `--max-branches`
  makes room.
- **Resume, finish and sweep:** `hyperloom run --resume SESSION_DIR`, `hyperloom final-only SESSION_DIR` and
  `hyperloom conc-sweep SESSION_DIR` run on the branch count the session's manifest holds.
- **The command behind it:** `hyperloom run`, `hyperloom final-only`, `hyperloom conc-sweep`, `hyperloom review`,
  `hyperloom inspect` and `hyperloom enablement` run the session command (`hyperloom.cli.session`) in their own process,
  with the running interpreter's `bin` directory first on `PATH`, so the process an operator started is the session's
  and no console script needs to be on `PATH` (a `pip install --target` workspace has its scripts in a `bin` no `PATH` names). Its
  help and usage, the prefix of its messages and the `component` tag of its judge and patch resolver LLM calls all
  say `hyperloom`. Each command hands its command line over as given.
- **Several commands as one flow:** `hyperloom workflow run FLOW` runs the steps a JSON file lists, each one
  Hyperloom command (an enablement, a quantization, a session, a sweep), in their order, keeps a record of how
  each ended, and carries the flow on when it is started again; see
  [Run several Hyperloom commands as one flow](run-a-flow-of-commands.md).
- **A branch for the engine:** `--autonomous-agent engine` gives a branch to the engine, an optimizer with a loop
  of its own, which is a checkout of its own; see [Run a session with an engine branch](engine-branch.md).

## Environment

Every command but `review` first takes each variable its shell leaves unset from the checkout's
`.env` (`$REPO_ROOT/.env`, else the `.env` of the checkout or `pip install --target` workspace it runs from) and
from the kernel-agent env file `install.sh` wrote in this container, when there is one: the shell wins, a `.env`
another account can write lends no credential, and a variable outside the `.env` allow list is named on stderr and
skipped (see
[Credential precedence](../reference/authentication.md#credential-precedence)). What these loaders report goes to
stderr; stdout carries the session directory alone. A test's runner on this machine starts from the environment the
command was launched with (credentials other than `HF_TOKEN` removed), plus the Hugging Face cache variables: a
server setting that only `.env` names does not reach it, so export it in the shell.

The LLM credentials are then checked: one provider's key is never paired with the other's endpoint, and at least one
usable endpoint and key must be set (see [Authentication and credentials](../reference/authentication.md)). When the
session's roles run on Claude, the
Anthropic gateway's model catalog must list the model they run on; a catalog that cannot be read refuses the session
too. Either failure exits 1 with the reason on stderr, before anything is created. `conc-sweep`, which calls no LLM,
checks neither.

Every variable below is checked before the session directory is created: a missing or malformed one fails the command
with no session directory left behind. A session may by then have made the two directories it
takes where `HYPERLOOM_RSI_ARCHIVE` and `HYPERLOOM_RUNNER_CACHE` are unset, and they stay in the workspace.
Two steps run later, in the new session before PRELUDE: the read of
the session's card from the machine, which fails the command (exit 1) with the session directory left behind when the
cards cannot be described or are not one kind; and the publish of the inference_suite staging into the runner cache, which
fails it the same way when the staging cannot be fetched or built. Once its session directory is made, a
`--framework custom` or `--framework loom` session takes its snapshot of the checkout or package and pins its image,
or its stack when no image is named, and the command removes the directory when either fails. Its framework source is
read from that snapshot after the launch line, and a failure there leaves the session directory behind.

A session logs, when it starts, the RSI archive and the runner cache it uses. The archive's
line says where it comes from: the variable, the workspace, or for a command over an existing session, that session's
record; the runner cache's says when the variable names it. A variable the loaders skipped counts as unset: a `.env`
another account can write lends neither of the two, so a session that names them only there takes the workspace's own
directories, where it used to be refused for want of an archive. The loaders name each skipped key on stderr; export
the variables in the shell there.

| Variable | Required | Meaning |
| --- | --- | --- |
| `HYPERLOOM_RSI_ARCHIVE` | no | Writable directory the session reads its predecessors from and archives its search tree in. A directory named here that does not exist is refused. `rsi-archive` in the workspace (`USER_DATA_PATH`) when unset, made when missing; then only the sessions of that workspace learn from each other, so name one directory for every workspace that should share what its sessions learn. A session records the archive it uses, and a `run --resume`, `final-only` or `conc-sweep` over it takes the recorded one when this is unset (see [Resuming a stopped session](#resuming-a-stopped-session)). |
| `HYPERLOOM_RUNNER_CACHE` | no | This host's runner cache directory, which holds the inference_suite staging every test runs, and which must be writable. `runner-cache` in the workspace when unset; made when missing, named or not, and the command fails naming the variable when it cannot be made or written. |
| `HYPERLOOM_JIT_STORE` | no | Directory of the shared compiled-code cache: the aiter modules tests compiled, kept as verified snapshots that later tests on the same image read before their server starts instead of building them again. A relative path is made absolute against the command's working directory. The session's tests read it, and the session publishes into it what each accepted test compiled; a test that carries patched code the shared key does not cover reads and publishes under a key of its own patch tree. Unset, `hyperloom-jit-store-<uid>` below this host's temporary directory (`TMPDIR` honoured), not under the session root, whose shared storage a module build crawls on. The tests load what it holds as compiled code, so it must be a directory of this account's that only it can write (made `0700` when missing), not a link, with no directory above it that another account can change unless it is sticky. A store that fails this, or cannot be made or checked, is not used: the session logs one warning (`jit cache: the session runs without the compiled-code cache ...`), every test builds cold, nothing is published, and candidates that patch aiter's `csrc` or `hsa` are refused for the whole session. As a session starts it prunes keys no test has used for 14 days, or the least recently used ones while the live keys list more than 200 GiB; a pruned key's files are removed two days later, so a running test never loses what it reads. A prune takes at most 60 s of a start, and the next start goes on where it stopped (`prune-cursor.json` in the store). These bounds are fixed: put the store on a disk with room for more than 200 GiB. |
| `INFERENCE_SUITE_TOOL_CACHE` | no | The tool cache `install.sh` staged the pinned InferenceX client in, which every test runs. Default `inference-suite-tools` under the dependency cache. Without a staging there that verifies, the command fails, naming `python -m inference_suite stage --tool-cache <dir>`. |
| `KB_STORE_URL`, `KB_STORE_TOKEN` | no | The Recipe KB PRELUDE reads warm-start leads from and CLOSE writes the final recipe back to: both set, the KB Store's; neither set, the local Recipe KB under `KNOWLEDGE_LOCAL_ROOT`. Only one set is refused. See [Integrate Recipe knowledge base in Hyperloom](../reference/integrate-kb.md). |
| `KNOWLEDGE_LOCAL_ROOT` | no | The local knowledge root ([knowledge base variables](../reference/environment-variables/env-vars-knowledge-base.md)), whose `multibranch` sub-directory holds the local Recipe KB (see [Local Recipe KB](../reference/integrate-kb.md#local-recipe-kb)). The command makes that directory when it is missing and fails naming the variable when it cannot be made or written. |
| `HYPERLOOM_AGENTX_EARLY_STOP` | no | AgentX checkpoint mode: `shadow` (default here), `enforce` or `off`. Read once when the session starts and kept in `MB-manifest.json`, so a resumed session keeps it. Any other value is a usage error. |

The AgentX checkpoint judges only explore tests of a session graded on `p50_interactivity`: each one's median
interactivity over the first 1800 s of profiling against the median its parent commit recorded. In `shadow` the test runs to its end and its result carries the ruling (`agentx_checkpoint`: both medians, the
drop, and `trails`, whether `enforce` would have stopped it); `MB-report.md` says how many explores it judged, how many
it would have stopped and how those ended (COMMITTED, REGRESSED, FLAT, ...), and how many ran unjudged for want of a parent
median. In `enforce` a test that trails by more than 2% is stopped, never retried, and judged REGRESSED with the
refusal `checkpoint_trailed`; its gain covers the first 1800 s only and it records no value. The stop is charged to the candidate before any log
is read, so a node that slows down within those 1800 s, or a parent median taken on other cards, can make a sound
candidate trail with no retry; that is why `shadow` is the default here. Confirm, integration,
FINAL and baseline tests, correctness fixes and retractions are never judged, nor is any test under
`total_token_throughput`, where P50 is only a guard within a 5% band and nothing shows the first half hour predicts a
throughput verdict.

`HYPERLOOM_ACTIVE_IMAGE_REF` and `HYPERLOOM_ACTIVE_IMAGE_DIGEST` name the image the session runs on. A session on
this machine's cards whose launcher sets neither runs on the identity of its software stack instead: a `sha256` over
the Python and ROCm versions, the `hipcc` version, and the version and `RECORD` hash of the installed torch, Triton,
aiter and framework distributions, with the git `HEAD`, diff and untracked files of any of them installed editable. Its
reference reads `hyperloom-stack/<framework>-<version>`, which no registry serves. The session logs which it runs on
and pins it once as it starts: every recipe carries it as its base image, the compiled-code cache, the native build
store and the regression cases are shared with sessions on the same stack, and the Recipe KB records it with
`base_image_source: stack`. The ROCm version is read from `.info/version` under the root `hipconfig --rocmpath`
prints, with the `hipconfig` on `PATH`, so an image that installs ROCm as Python wheels and puts their `hipcc` and
`hipconfig` entry-point scripts first on `PATH` (`/opt/venv/bin` in the SGLang ROCm 10 MI300X image) is identified
too. A fact that cannot be probed, `hipcc` or `hipconfig` not on `PATH` say, a root without `.info/version`, or one of
those distributions installed without a `RECORD` (a legacy `setup.py develop` or egg install), refuses the session, as
one of the two variables without the other does. Git reads an editable tree with none of the account's git
configuration or `GIT_*` variables. The same image named by its digest and identified by its stack is two images to
the caches and the KB, which replays the other's champion without its kernels: in a container, set both variables.
`run --resume`, `final-only` and `conc-sweep` are refused, before any test, when the image pinned now is not the one the
session's root was committed on, naming both and, between two stacks, the facts that changed. The
agent CLI the specialists run must be installed: `claude` on `PATH` or in `~/.local/bin`, where `install.sh`
puts it (only a shell that sourced the kernel-agent env file has that on `PATH`), and for `codex` the Codex SDK
(`openai-codex`).

The specialists run on `claude` or `codex`, whichever the credentials pick, unless `HYPERLOOM_AGENT_BACKEND`
names one. `HYPERLOOM_AGENT_BACKEND=deepseek` runs them, and the
onboarding of an autonomous branch's agent, on the DeepSeek Harness: it needs the `deepseek` extra and the
`OPENAI_BASE_URL` / `OPENAI_API_KEY` gateway, runs the model `DSH_MODEL` names, and needs no `dsh` on `PATH`, since a
specialist's harness runtime is the one the extra installs. A harness specialist works as a `claude` one does: one
conversation across turns, woken with what arrives for its branch, resumed after a crash or an idle end from the
session log its runtime keeps in the branch's `session/.dsh`, with the session's tools as its MCP server and its token
spend priced at the harness model's rates. It runs with the harness's own sandbox off, in the sandbox its launch is
given, and without the harness tools that ask a person, install plugins or schedule reminders. Onboarding reads the
agent's checkout with file reading and search only: no shell at all, and no instructions or skills taken from the
checkout. The judge and the patch resolver of a harness session ask the same model
at the same gateway, so the session needs the harness's configuration alone; a session on `claude` asks them on the
Anthropic line (`CLAUDE_MODEL`), and one on `codex` asks `CODEX_MODEL` over the OpenAI gateway's chat completions, so
it needs only the OpenAI side's credentials. A harness or `codex` session whose gateway is not configured is refused
before anything is created.

A `codex` specialist runs Codex's app-server through the Codex SDK, which ships the `codex` binary, so it needs no
`codex` on `PATH`; it needs the `OPENAI_BASE_URL` / `OPENAI_API_KEY` gateway and runs the model `CODEX_MODEL` names.
It keeps one conversation across turns, is woken with what arrives for its branch, and is resumed after a crash or an
idle end from the thread Codex keeps in the branch's `session/.codex`, as a `claude` one is. The session's tools are
its MCP server, and its token spend is priced at the model's rates. It asks for no approval and runs with Codex's own
sandbox off, in the sandbox its launch is given. Onboarding an autonomous branch's agent on `codex` reads the agent's
checkout with commands that only print: Codex asks before every command, and only a lone `ls`, `cat`, `head`, `tail`,
`wc`, `grep`, `pwd`, `sed -n` of a line range, `rg` that runs no other program, or `git ls-files` is let run; every
other command and every file change is declined. The checkout's `AGENTS.md`, skills and project configuration are not
read, and no MCP server, web search or sub-agent is used.

Before a test that carries patches is given a sandbox or cards, its toolbox byte-compiles every Python file the patch
stack changes and imports each patched component on CPU, with no GPU visible (the merge smoke). A file that does not
compile, or an import that fails on a name or attribute a patched module lacks (one patch removing a name another
patched file imports), fails the test as the candidate's (`merge_smoke`), whatever the reason the name is missing: a
patched module that defines a name only under a device check is judged too, since such a stack fails on any other
device as well. Every other import failure (a device probe that finds no GPU, a name an unpatched module defines only
where a GPU is seen, a missing module, a `NameError`) is logged and not judged, and the test is measured. A smoke that cannot run is an infrastructure failure
(`smoke_not_run`), retried once. `HYPERLOOM_MERGE_SMOKE=off` in the session's environment turns it off; any
value but `on`, `off` or empty is refused when the toolbox is built.

## Options of `run`

`hyperloom run --help` has the full text of each option.

- **Workload:** `--model`, the one option `run` requires; `--framework` (default the one a base launch record given
  as `--reference-script` was resolved for, else the one whose package this machine holds; a machine holding none or
  several is a usage error asking for it), `--gpu-type`, `--workload` (`inferencex`, `agentx` or `scriptable`; default
  the record's, else `inferencex`; a `--framework` or `--workload` that
  contradicts the record is a usage error), `--tp` (default the TP the session's base launch resolves to on this
  machine's cards: `--reference-script`'s, else the recipe's, else the default table's 1;
  a model no source serves, as an `agentx` one with no recipe, is refused before anything is created; 1 for
  `scriptable`) and `--ep` (default the base launch's when `--tp` is not given or `--reference-script` is, else 1),
  `--conc` (default 64 for `inferencex` and 1 for `scriptable`; an `agentx` workload must give it), `--precision`
  (default the precision the checkpoint's `config.json` names: its quantization method, else `torch_dtype` or `dtype`;
  a checkpoint whose config this machine cannot read, or that names none, is a usage error asking for it; one given
  that the checkpoint contradicts is kept, with a warning); `--isl`/`--osl` for `inferencex` only (default 1024
  each),
  `--agentx-duration-sec` (the trace window each test replays, the harness's default when not given) and
  `--agentx-objective` for `agentx` only;
  `--xdit-model-name` (the model's Hugging Face id, e.g. `black-forest-labs/FLUX.2-dev`) for a `scriptable` workload
  of `--framework xdit` only, which it requires; `--framework custom` refuses it.
  A `scriptable` workload runs a script: `--framework xdit`'s shipped `xdit.sh`, graded on images per second with
  its image-quality gate against the BF16 reference image the baseline makes as the accuracy check, or, with
  `--framework custom`, the operator's own script on the operator's own checkout (see
  [Optimize your own workload](optimize-custom-workload.md)); it needs one of the two given as `--framework`, takes
  `--conc 1` and refuses `--isl`/`--osl`, `--reference-script`, `--conc-sweep-concs` and `--autonomous-agent`;
  `--max-latency-ms N` for `scriptable` only (`xdit` or `custom`), a ceiling on the mean end-to-end latency of every
  test: a test
  whose mean end-to-end latency (the `mean_e2el_ms` its script writes) is over N ms, or that reports none, is refused
  (`latency_budget_exceeded`, `latency_unmeasured`) whatever it gains, and root tests over it fail PRELUDE with
  `baseline_over_latency_budget`. Each measurement is held to the cap, so set it with headroom above the baseline's
  run-to-run spread: a cap hugging the baseline can refuse the root's own re-measurement;
  `--boot-budget-sec` (see **Boot budget** below);
  `--inferencex-commit SHA` to resolve the session's base launch from InferenceX at that commit instead of `main`
  (see [Base launch](../reference/inference-suite.md#base-launch)).
- **`--framework custom`:** three more options, each refused for any other framework; the session runs only on this
  machine's cards.
  - `--framework-path DIR` (required): the checkout to optimize, snapshotted once at start; every test, the baseline
    included, runs its own copy of the snapshot. Refused at start: a directory that is not the top of a git checkout
    with a remote, changes to its tracked files, the session directory, `--benchmark-scripts-dir` or a Python
    environment (the session's own, or the first `python` on `PATH`) inside it, and untracked build artifacts over
    8 GiB.
  - `--benchmark-scripts-dir DIR` (required): the directory holding the script, `custom_<gpu-type>.sh`, else its only
    `.sh`. Refused at start: a directory holding neither.
  - `--extra-env NAME=VALUE` (repeatable): a variable every test gives the script, kept as given. Refused at start: a
    name the round, the measurement or these options set, one that reads as an acceptance threshold, a credential
    (`HF_TOKEN`, one of Hyperloom's own, or a value that is recognisably a token; keep those in the shell or `.env`),
    and a path inside the checkout the snapshot does not hold, or one no confined test can read.
- **GPU type and card:** `--gpu-type` is the label the session files its results under (recipes and the Recipe KB),
  in any case; any name is accepted. Not given, it is the label of this machine's cards (`mi355x` for an AMD Instinct
  MI355X), and a machine whose cards cannot be described is a usage error asking for it. A run reads the card
  through `amd-smi`, then `rocm-smi`, then PyTorch until one supplies its measurements. If SMI describes the card
  but gives no usable product name, the probe asks PyTorch for the name only (up to 120 seconds), keeping SMI's
  measurements. A recovered name supplies the workload label when `--gpu-type` is omitted. Each test's base launch, roofline and measurement sheet
  follow the card's arch, compute units, memory and clocks. Cards of more than one kind, or cards no probe describes, refuse the
  session before PRELUDE (exit 1), naming each kind. A `--gpu-type` other than the card's own label (`mi355x` for an
  AMD Instinct MI355X) is kept and logged as a warning that names both.
- **Declared GPU settings:** `--gpu-power-cap-w`, `--gpu-perf-level`, `--gpu-sclk-max-mhz`,
  `--compute-partition-mode`, `--node-power-management`, `--node-power-limit-w` and `--allow-shared-npm-node` say
  what the session's cards run at; every test is held to them, and nothing sets them but
  `--apply-gpu-power-settings`, which lets the command set the power cap and the performance level and put them
  back when it ends (see [Declared GPU settings](#declared-gpu-settings)).
- **Power budget:** `--max-power-w W` and `--max-per-gpu-power-w W` are ceilings on the mean power a test's serving
  GPUs draw, together and each; a candidate whose test breaks one is never committed, and nothing sets a card (see
  [Power budget](#power-budget)).
- **AgentX objective:** `--agentx-objective p50_interactivity|total_token_throughput` (default
  `p50_interactivity`) names the round metric an AgentX session keeps on: `e2e_norm_intvty_p50`, or
  `total_token_throughput` (per server; a session's TP is fixed, so it ranks changes as the per-GPU figure does). A
  change is kept on a 2% gain on that metric in one measurement, while P90 interactivity and the other axis hold
  within the noise band (`HYPERLOOM_PERF_NOISE_PCT`, default 5%): total token throughput under `p50_interactivity`
  (refusal `total_regressed`), P50 interactivity under `total_token_throughput` (`p50_regressed`); P90 refuses as
  `p90_regressed`. `p50_interactivity` also holds each user's P50 decode speed, `1000 / tpot_p50_ms` in tokens per
  second, in the same band (`decode_speed_regressed`): its objective counts the time to first token, so a faster
  prefill could otherwise pay for slower decode. A judgement records the decode speed and the `tpot_p50_ms` it was
  derived from, and a root test without a `tpot_p50_ms` sets no baseline. Each step holds that band against its parent
  only, so a chain of steps could end further below the root: every candidate but the root itself is also refused when
  its decode speed falls more than a fixed 5% below the root's PRELUDE baseline (`decode_speed_below_root`), a child of
  the root included. That 5% is a bound on the whole chain, not the noise band, and `HYPERLOOM_PERF_NOISE_PCT` does
  not move it; like a guard it holds a gain back for a retest and refuses a candidate short of the bar outright, and a
  candidate that reports no decode speed is refused by it. Output throughput is recorded but guards neither, as it
  follows the trace window's output-length mix. A gain a guard holds back is retested once; the error-rate threshold holds under both. `total_token_throughput`
  suits a high `--conc` only: at a low one the trace's tool and think time paces the lanes, so a server gain barely
  moves it (the same stack on GLM-5.3 TP4/EP4 gained +1.8% total per GPU at conc 4 and +7–14% at conc 8–16). The
  bar and guards are read from the code, so a resumed session judges by the current rule. The manifest records the
  objective, so a resumed session keeps it; the frontier, FINAL and `MB-report.md` all read that metric. A
  `total_token_throughput` session writes no Recipe KB record: the KB partitions by workload, not objective.
- **Boot budget:** `--boot-budget-sec SECONDS` (a positive whole number, at most 21600, 6 h) is how long, at least, the
  server of a test may take to be ready, for a model whose checkpoint takes long to load. Without it, a test's timeout
  is 3600 s for `inferencex` and the trace window plus 3600 s for `agentx`, and a boot may take half of it. A budget
  only lengthens both: a test runs for its trace window (`agentx`) plus 1800 s for the warmup, the measured rounds, the
  accuracy evaluation and the drain, plus the budget, when that is longer than its default timeout; and the boot limit
  (`server_boot_timeout`) is the budget when that is longer than half of the timeout. A budget of 1800 s or less
  changes nothing. The server's own start timeout follows the budget: every round sets the framework's ready timeout
  (`VLLM_ENGINE_READY_TIMEOUT_S`, `SGLANG_WARMUP_TIMEOUT`) to 10800 s, or to the budget plus 3600 s when that is
  longer, so the server never gives up on a start the budget still allows.
- **Base launch:** `--reference-script FILE`, a local file: a shell launch script or a base launch record frozen
  elsewhere (a URL is not taken); the session freezes it as its base, a record without reading any recipe source.
  Without it the base comes from the recipe sources, InferenceX, then the framework's cookbook, then, for an
  `inferencex` workload, the default table (see [Base launch](../reference/inference-suite.md#base-launch) for the order and what each source serves).
  Every component agent is served the frozen base unless `--agent-launch` gives a launch file. To start from a combo
  `hyperloom enablement` repaired, give the record it wrote, `<out>/handover/base_launch.json`, in the environment
  the enablement ran in (see [Repairing a combo first](#repairing-a-combo-first-hyperloom-enablement)). When that
  record names something as `unexpressed` (patches, installed files or setup commands the enablement left in place),
  the session's recipes name it too, and CLOSE writes none back to the Recipe KB (`incomplete_recipe`).
- **Pinned server flags:** `--pin-server-args FLAG[,FLAG...]` names long flags without their dashes, such as
  `max-model-len,enable-prefix-caching,max-num-seqs`, that every test of the session holds as the base launch has them.
  A flag the base sets stays at its value; one it does not set stays unset, so the engine keeps choosing it. A test
  whose launch changes, removes or negates a pinned flag in any spelling the server accepts, or sets one pinned unset,
  is refused before its server starts (`pinned_arg_changed`), and the specialists are told which flags are pinned. The session freezes the pins
  beside its base launch in `MB-toolbox/server_pins.json`, and a resumed session keeps them; every test's instruction
  sheet carries them to its runner, which freezes them in the test's own session. A concurrency sweep
  level seeded with the source's own launch at its concurrency holds the pinned flags as the base launch has them. The
  option is refused for a
  scriptable workload. A start is refused when two names are one option, a name
  abbreviates a flag the base sets, or the session itself serves every test with the flag: the launcher passes the
  context length on every round on vLLM and ATOM, an InferenceX test's SGLang launch adds `--context-length` and
  `--watchdog-timeout`, and every test's launch adds the engine seed. Such a flag can be pinned only at a value the
  base gives, and only where every test serves that value. A name pinned unset that the installed server has no option
  for, such as a misspelt one, refuses the session's first test before its server starts (`pinned_arg_changed`).
- **Limits:** `--max-hours` (default 2, 0 for none), `--max-gpu-hours` and `--max-llm-usd` (0 for none),
  `--max-branches` (default 1). A negative or non-finite limit is a usage error.
- **Concurrency:** `--max-parallel-tests` (default: as many as fit at TP), `--max-k-per-branch` (default:
  `--max-parallel-tests`; the tests a specialist's branch runs at once when it opens, which the judge then lowers and
  raises branch by branch; the integration branch's K is bounded by `--max-parallel-tests`),
  `--dev-leases`. The judge is asked every 600 s, and at once when an event changes what the branches are worth.
- **Concurrency sweep:** `--[no-]enable-conc-sweep` (on by default), `--conc-sweep-concs C1,C2,...` and
  `--conc-sweep-parallel N` (see [Concurrency sweep after CLOSE](#concurrency-sweep-after-close)).
- **Directions:** `--specialist-prompt FILE` and `--reference NAME=DIR`, each repeatable.
- **Third-party agents:** `--autonomous-agent SOURCE` (repeatable; a git URL, a local path, or the word `engine` for
  the engine; a URL carrying credentials is refused),
  `--agent-directions`, `--agent-dossier-minutes`, `--agent-share-minutes`, `--agent-pack`, `--agent-launch`,
  `--agent-port`, `--stop-after-map`, `--agent-dossier`, `--no-review-gate`, `--max-rounds N`; for GEAK see
  [GEAK on an autonomous branch](#geak-on-an-autonomous-branch).
  An agent's keep imports the server arguments and environment it accepted, the kernel tables that environment loads
  from the agent's own files (`AITER_CONFIG_*`, `PYTORCH_TUNABLEOP_FILENAME`), and any change it left in the branch's
  worktree to the framework or to aiter. An agent that tunes aiter's tables in place tunes the aiter its processes
  import: on a vLLM image that is the worktree's, so the tables go in as an aiter patch; on an SGLang image it is the
  image's installed aiter (`/sgl-workspace/aiter`), outside the worktree, and for each `AITER_CONFIG_*` variable that
  neither the keep nor the launch it was served sets, the rows it added to the tables aiter then reads go in as a
  kernel table of their own, read over the image's default tables as at the session's start. Any other accepted
  variable whose value names a path in the agent's checkout or the branch's worktree is not imported, since a recipe
  does not carry that file: the branch keeps the value its head has, if any, and the branch log names each one.
  Each agent measures with the gate's own client: on `agentx`, the gate's replay run by
  `python -m inference_suite run` against the agent's server, so an agent needs no bench variables in its launch.
  Its spec names where that client's result holds the session's metric (`metric_file` and the dotted `metric_field`:
  on `agentx`, `report.json` and for example `agentx.throughput.total_tokens_per_second`; on `inferencex`,
  `inferencex_result.json` and `output_throughput`), and on `agentx` the trace window each test replays
  (`workload.duration_s`), which the onboarding hands the agent as its workload's length.
  A component agent is a source whose checkout an adapter recognises. An adapter is declared under the entry-point
  group `hyperloom_multibranch.component_agents`, by Hyperloom or by a package installed beside it; Hyperloom
  declares one, for the engine (see [Run a session with an engine branch](engine-branch.md)). A source no adapter
  recognises is onboarded by a model, and the map, pack, launch and dossier options act on component agents only.
  `--max-rounds N` (default 1) gives the component agents N map rounds. One map round is one map, split into a share for
  each agent, each share a branch that runs until its agent ends. A further round opens once every agent's branch has
  ended, that of an agent that is no component agent included: a mapping branch maps again from the integration head as
  it stands then, and its shares open from the same commit, as branches the way the first round's did. That head may not
  yet hold the keeps of the round before: a keep is merged after tests of the merged head, and the round does not wait
  for them, so a keep still in those tests is not in what the round maps and works from. Every round is inside the one
  EXPLORE. A further round opens only while EXPLORE has time left for a dossier pass (`--agent-dossier-minutes`), a
  share (`--agent-share-minutes`) and the tests that judge what it keeps, two of the longest so far; with less left, the
  session ends EXPLORE as a session of one round does. While a further round is still to come, a slot an agent's branch
  leaves is kept for that round and opens to no other branch. With the review on, each round's map waits for a person
  (see [Review the agent map](multibranch-review-gate.md)), so an unattended session of several rounds takes
  `--no-review-gate`. Without a map of a dossier pass, a round splits one generated from the root's profile, which gives
  every round the same directions. A resumed session carries its count of rounds on and goes on with the round it was
  in: its agents go on from what their branches of that round left (see [Resuming a stopped
  session](#resuming-a-stopped-session)), and a further round whose map was not handed out is mapped, also where
  `--agent-directions` gave the first round its map. A count below 1 is a usage error, and so is more than one round
  with no `--autonomous-agent`.
- **Recipe KB:** `--degraded-kb` runs the session with no Recipe KB, whatever `KB_STORE_*` and `KNOWLEDGE_LOCAL_ROOT`
  say (see [Running without a Recipe KB](../reference/integrate-kb.md#running-without-a-recipe-kb)); `run --resume`
  and `final-only` take it too, each leg its own, and `conc-sweep` accepts it, reading no Recipe KB either way.
- **What the session keeps:** `--no-source-changes` holds it to launch configuration; see
  [Launch configuration only](#launch-configuration-only).

## GEAK on an autonomous branch

[GEAK](https://github.com/AMD-AGI/GEAK) runs in a session only as a third-party agent:
`--autonomous-agent https://github.com/AMD-AGI/GEAK` (`URL@ref` for a ref, or a local checkout) opens one branch
whose agent is GEAK's end-to-end workflow. The scheduler never opens a GEAK branch of its own accord, and there is no
other GEAK switch for a session.

- **How it runs:** the session recognises a GEAK checkout by its `interface/run_e2e.py`, whose `SCHEMA_VERSION` must
  declare the result schema 2. The onboarding model writes GEAK's handoff for the branch's spec, and the install; the
  session writes that handoff to `hyperloom-mb/geak-handoff.json` in the checkout, with `accepted_flags` and
  `accepted_env` set to the launch the gate serves the branch's start commit with, `exp_root` set to `hyperloom-mb/geak`
  in the checkout, and any `baseline_env_spec`, `launch_recipe`, `max_model_len` or `mem_fraction` left out: the first
  two lay a launch of their own under that seed, and GEAK folds the other two into it as flags. It runs `python3
  interface/run_e2e.py hyperloom-mb/geak-handoff.json hyperloom-mb/geak-result.json --timeout-s SECONDS`, `SECONDS`
  being the time left, when GEAK starts (a restart after a crash included), to the agent's deadline: the branch's
  EXPLORE end less the margin the import of its last keep needs to be measured and judged in EXPLORE, or the EXPLORE end
  itself when the branch starts inside that margin. It is at least 1, as GEAK reads 0 or less as no budget and runs for
  its own default of 12 hours, and at most 20 days, as GEAK's timers fire at once past about 24.8 days. Each new
  `accepted_config` in `geak-result.json` is a keep: GEAK writes the result when its run ends, and may write it up to
  twice more to add its knowledge-base receipts, which is the same keep. The `accepted_config` (`flags`, and `env_map`)
  of a result of GEAK's own workflow return (`result_source` `workflow_return`) is read as GEAK's whole launch, which
  grows from that seed, so only what it changes of the served launch is imported; a variable GEAK could not split, which
  its `env_unparsed` lists, keeps the value it was served. A checkout whose `run_e2e.py` declares another schema, or
  none, is onboarded by the model alone, as any other source, with a WARNING naming what it declares.
- **Concurrency:** the agent's branch is one of `--max-branches`. With two or more slots GEAK runs while the
  specialists fill the others; with `--max-branches 1` only GEAK runs.
- **Prerequisites:** at least twice `--tp` GPUs on the host, as GEAK's sandbox leases `--tp` cards for its own
  servers and the gate measures each import on another `--tp`; the onboarding CLI (`claude`, see
  [Environment](#environment)); and the gateway credentials GEAK's own Claude runs need (`ANTHROPIC_*`), with
  `GEAK_CLAUDE_MODEL` naming a model the gateway serves, since GEAK's default may not be one. These are forwarded into
  the agent's sandbox.
- **What is imported:** GEAK writes its result once, when its run ends, so its run is one keep, imported as any
  agent's keep is (see the third-party agent options under [Options of `run`](#options-of-run)). GEAK tunes aiter's
  tables in place, in the aiter its processes import: on a vLLM image they go in as an aiter patch, on an SGLang image
  as the rows it added to the image's tables. A variable GEAK accepted that names a file of its own which is no kernel
  table (as `GEAK_A8W8_BS_TUNED_JSON`, which GEAK's agent set for a file it wrote in one run) is not imported.
- **A run cut by its time budget:** GEAK then writes its result with status `timeout`, salvaged from its run directory
  when its own recovery finds an accepted result there. Of a salvaged result (any `result_source` but
  `workflow_return`, which the branch log's import line names) only the kernel tables its `env_map` loads, other than
  one at the value GEAK was served, are imported, as additions, with the launch GEAK was started with: its
  `accepted_config` holds what the recovery could find, often only what tuning added, which read as a whole launch
  would remove every served flag. What GEAK left in its worktree and in the image's aiter tables goes in with it. A
  `timeout` result with nothing salvaged holds no `accepted_config`; GEAK exits 0 with it, and those trees are taken
  as its last keep, on the launch it was started with, the branch log naming the file. An `error` result makes GEAK
  exit 1, a crash of the branch's agent, which is restarted as any agent's crash is.

## An AgentX session

`--workload agentx` replays InferenceX's AgentX trace corpus against the session's server in place of fixed-length
requests:

```bash
hyperloom run --model /models/DeepSeek-V4-Pro --framework sglang --precision fp4 \
  --workload agentx --tp 8 --ep 8 --conc 32 --max-hours 12
```

Run it inside the serving image. Request lengths come from the trace, so `--isl` and `--osl` are refused and the
server serves the model's own context window. `--conc` is required and fixed for the session: start another session
for another concurrency. A test replays the trace window `--agentx-duration-sec` names and is graded on
`--agentx-objective` (see [Options of `run`](#options-of-run)); only an accuracy test, of the root in PRELUDE and of a
candidate in FINAL, runs GSM8K instead (see [FINAL](../conceptual/optimization-loop.md#final)). The base launch is
`--reference-script`'s, else an AgentX recipe's (see
[Base launch](../reference/inference-suite.md#base-launch)); a model no source serves is refused
before anything is created. Quantize a checkpoint before the session (see
[Quantize a model with AMD Quark](quantization-quark.md)).

## Repairing a combo first: `hyperloom enablement`

A session whose baseline does not serve ends in PRELUDE (`prelude_baseline_failed`); it repairs nothing.
`hyperloom enablement` is the command that does, on this machine's cards, before
the session:

```bash
hyperloom enablement --model /models/NewModel --framework sglang --out /runs/newmodel-enablement
hyperloom run --model /models/NewModel --framework sglang \
    --reference-script /runs/newmodel-enablement/handover/base_launch.json
```

It measures the baseline once. A baseline that serves and meets the accuracy floor is handed over as it is. Otherwise
it repairs one round at a time: it classifies where the boot stopped,
gives one specialist session the mandate for that failure, takes what the session delivers, tests it and keeps the
change when the combo then serves and meets the floor (the repair ends) or stops at a deeper failure (the next round
starts there). A round that does neither is dropped, and eight dropped rounds in a row end the repair. The specialist
has no GPU: the round's test is what tries its change.

The floor is the score a session's PRELUDE holds its own baseline to (0.5). On AgentX enablement runs no GSM8K, and the
floor is a request error rate of at most 10%: it hands an AgentX root whose GSM8K score is below the one a session
asks over as it is, and does not help it.

- **What a round can deliver:** server flags and environment variables, source patches to the framework and aiter as
  installed, package or tool installs (`setup_commands`, run for the specialist before the test, each held to an
  install-only allowlist), whole files written into a source tree, and one install: another version of the framework
  or of a dependency (`needs_runtime`) or a compiled build of aiter, sgl-kernel or vLLM (`needs_targeted_build`).
- **An install changes the environment, and is not undone.** A request is first tried in a throwaway venv laid over
  the installed packages and held to the image's ROCm builds: a version is installed there, a component is built
  there in its own tree. A request that does not resolve, build or import there, or that would replace amd-aiter or
  sglang-kernel with an index's build, is dropped with the environment as it was. One that does is installed into
  the interpreter the server runs: a framework ref and a build as the wheels built from their trees, each requested
  package at the version the trial resolved. No test is measured on the venv, since a test's server runs in the
  interpreter its files were compiled over; the round's test runs after the install. When that test passes or stops
  deeper, the repair goes on from the new environment. When it does neither, or the install breaks off part-way, the
  run ends (`environment_changed`): restart the container to get the image's packages back. From the first install
  on, the tests are measured under the identity of the software stack this machine then runs, whatever image the
  launcher named. A round that asks for an install delivers no patch, and an install that replaces a component an
  earlier kept patch is cut against is dropped. SGLang takes a ref and packages, vLLM packages only (a vLLM ref is
  a build), and the other frameworks neither; a request a framework cannot carry out is dropped and listed in
  `verdict.json`. Nothing but this command should be using the environment while it runs: a session measuring in
  the same container would have its packages replaced under it.
- **Options:** the workload and base launch options of `run` (`--model`, `--framework`, `--gpu-type`, `--workload`,
  `--tp`, `--ep`, `--conc`, `--isl`, `--osl`, the `--agentx-*` options, `--precision`, `--boot-budget-sec`,
  `--reference-script`, `--inferencex-commit`), with the same defaults; the options that
  declare what the cards and their node run at (see [Declared GPU settings](#declared-gpu-settings)); `--max-hours`
  (default 2, 0 for none); `--out DIR` (default a new `enablement-<UTC>` directory under the workspace's directory of
  the model); `-v` and `--launch-info-file`. It takes no other option of `run`, and a scriptable workload, which
  launches no server, is a usage error. The specialist runs the agent backend and model the environment names, as a
  session's specialists do.
- **What it leaves:** `DIR/handover/` is the contract; the rest of `DIR` is the run's working files (the tests'
  output, the specialists' sessions, the boot observations, `enablement.log`) and may change.

  | File | When | Holds |
  |---|---|---|
  | `verdict.json` | always | `enabled`; `origin` (`none`: the baseline passed, `boot`: its server did not serve, `eval`: it served below the floor); `rounds`; the baseline's `metric`, `value` and `accuracy` with the `accuracy_floor`; `stop_reason` and `detail` when not enabled; `unsupported`, the install requests the framework could not carry out; `left_in_place`, what the run left in the environment that no launch carries |
  | `base_launch.json` | enabled | The launch the passing baseline was measured with, a `hyperloom-base-launch/1` record for `--reference-script`; its `unexpressed` names what `left_in_place` names |
  | `patches/<component>/NNNN-<sha256>.patch` | enabled, with patches | The accepted patches, relative to the component's upstream repository, in the order they apply |
  | `environment.json` | enabled, with anything left in place | A `hyperloom-enablement-environment/1` record: the `installs` made, each with its request and what it resolved to; `distributions`, the version of every distribution they changed; `stack`, the facts of the software stack afterwards (empty when the launcher named the image and no install was made) |
  | `rebuild.sh`, `installs/NN/*.whl`, `files/` | enabled, with anything left in place | The script that makes the changes again on the image the run started on, and the wheels and files it installs |

- **What it changes in the environment:** the installs of every round that ran them, kept or not; the whole files of
  the kept rounds, put back when the run ends not enabled; and, when the run ends enabled, the accepted patches,
  laid over the installed packages, since a session started from the record measures the installed packages. The
  record names these as `unexpressed` (`setup_commands`, `kept_artifacts`, `patch`), and the installs of a
  `needs_runtime` or `needs_targeted_build` request as `environment_closure`. A setup command that replaces a
  component of the stack the tests are measured on (torch, Triton, aiter or the framework) ends the run
  (`stack_changed`): another framework version is asked for as an install, not run as a setup command.
- **After a container restart, run `DIR/handover/rebuild.sh` before the session.** What the run left in the
  environment is gone with the container. The script makes the changes again in the order the run made them: the
  setup commands, the installs (the built wheels from `installs/`, by name and from no index, then every other
  distribution an install changed, at the version it left), the whole files and the patched files. A setup command
  that held a credential is not in the script; it names the command without the credential and says so when it
  runs. It ends with `python -m hyperloom.enablement.environment environment.json`, which compares the
  versions and the stack facts with the record and exits 1 when they differ, 2 when they cannot be read; `PYTHON`
  names another interpreter than the one the run used. A session whose launcher names no image is identified by
  those stack facts, so one that was not rebuilt is refused on resume as running on another image.
- **A base launch that names `environment_closure` is refused under a named image.** The installs replaced
  packages of the image, so `HYPERLOOM_ACTIVE_IMAGE_REF` and `HYPERLOOM_ACTIVE_IMAGE_DIGEST` no longer name the
  environment, and the compiled-code cache, the native builds and the RSI cases of a session would be kept under
  the wrong image. `hyperloom run` and `hyperloom enablement` refuse to start on such a record while either
  variable is set; unset both, and the session runs under the identity of the software stack this machine runs.
- **Stop reasons:** `enablement_attempts_exhausted` (eight dropped rounds in a row), `environment_fault` (the model
  path does not exist; nothing was tested), `measurement_failed` (a test failed for the machine, or the baseline
  could not be tested), `stack_changed`, `environment_changed` (an install was made, and its test moved nothing, it
  broke off, or no test could be measured on what it left), `time_exhausted` (`--max-hours`), `signal`, and `not_handed_over` (the combo
  passes, but its launch sets a variable no record may carry, such as `PYTHONPATH`, or its patches could not be laid
  over the installed packages).
- **Exit codes:** 0 the combo is enabled and `base_launch.json` is written; 1 it is not, or this machine cannot run
  the command; 2 a usage error; 3 another run holds `DIR` (`DIR/enablement.lock`, which holds that run's pid).
- **Launch line:** as [a session's](#launch-line), with `session_dir` the run's `DIR`, `run_log`
  `DIR/enablement.log` and `manifest` `DIR/handover/verdict.json`, which appears when the run ends.

A run that is stopped starts over: nothing is resumed, and the installs it ran stay installed. A run that ends not
enabled after a `needs_runtime` or `needs_targeted_build` install says so in `detail` and writes no `rebuild.sh`:
restart the container before the next run.

## Declared GPU settings

A session can be told what its cards and their node run at (see
[Compute partitioning](../reference/environment-variables/env-vars-compute-partitioning.md)); what each round records
of its cards' power is in [Power](../reference/inference-suite.md#power). Each option is an assertion. Set the cards
with `amd-smi set`, and Node Power Management on the BMC, before the run; or let the command set the power cap and
the performance level itself, which is all it ever sets (see
[Letting the command set the cards](#letting-the-command-set-the-cards)).

| Option | What it declares |
| --- | --- |
| `--gpu-power-cap-w WATTS` | Each card's power cap, a positive number of watts. |
| `--gpu-perf-level LEVEL` | Each card's DPM performance level: `auto`, `low`, `high`, `manual`, `stable_std`, `stable_peak`, `stable_min_mclk`, `stable_min_sclk` or `determinism`. |
| `--gpu-sclk-max-mhz MHZ` | The graphics clock (sclk) maximum each card is limited to, a positive whole number of MHz. |
| `--compute-partition-mode MODE` | Each card's compute-partition mode: `SPX` (the whole card), `DPX` (2 partitions), `QPX` (4) or `CPX` (8). |
| `--node-power-management STATE` | Node Power Management (MI350 series) on the node: `enabled` or `disabled`. |
| `--node-power-limit-w WATTS` | The node power limit firmware enforces under Node Power Management, a positive number of watts. |
| `--allow-shared-npm-node` | That a test may hold only some of the cards of a node whose Node Power Management is enabled. |

A level, a state or a mode is taken in any case. A value the table does not allow is a usage error (exit 2).

- **Every test:** before a test measures, its runner reads the cards the test holds and their node with `amd-smi`
  and holds them to the declaration: a power cap or a node limit within 0.5 W, a clock limit within 0.5 MHz, a
  level, a state or a mode exactly. A declared value that differs, or one that cannot be read, fails the test with
  `preflight_mismatch`, naming each card with what it read and what was declared (`GPU 3 power cap is 1400.0 W,
  declared 1000 W`); the test measures nothing and writes no result manifest. That is an infrastructure failure, not
  the candidate's: the test is tried again, up to three times.
- **Which cards:** the ones the test's visible-device mask (`ROCR_VISIBLE_DEVICES`) names. A mask numbers the cards
  as ROCm does, which is not always the order `amd-smi` lists them in, so the runner finds them through
  `amd-smi list` and names each card, in its messages and in what it records, by its `amd-smi` index. A test with no
  mask is held to every card `amd-smi` lists.
- **A session measured on this machine** holds all of its cards to the declaration the same way when the command
  starts, before `run` creates the session directory and before `run --resume`, `final-only` or `conc-sweep` change
  anything in theirs: where a card differs the command exits 1, naming what differs, since every test would fail on
  the same cards.
- **`hyperloom enablement`** takes the same options, and its tests' runners hold their cards to the declaration as
  a session's do: on partitioned cards it needs `--compute-partition-mode`, and on part of a node with Node Power
  Management enabled `--allow-shared-npm-node`. It checks nothing when the command starts, so cards that differ
  fail its first test with `preflight_mismatch` and the run ends `measurement_failed`.
- **Compute partitions:** cards divided into partitions (DPX, QPX or CPX) are refused, by the same two checks,
  unless `--compute-partition-mode` declares their mode: a partition does not measure what a whole card does, and a
  session files its results under the mode it declares. A session that declares no mode runs as before on whole
  cards, and also where the cards' mode cannot be read.
- **Node Power Management:** with it enabled, firmware shares one power budget across every card of the node, so a
  test that holds only some of them is refused, whatever the session declares, unless `--allow-shared-npm-node` is
  given: a session on such a node needs it whenever `--tp` is less than the node's cards. With it, each result
  manifest lists the cards outside the test (`shared_npm_node`). The permission is kept with the session, so a
  resume needs no option. Where `amd-smi` reports no Node Power Management state, declare neither node option: a
  declared state that cannot be read is refused.
- **What is recorded:** the declaration is kept in `MB-manifest.json` (`settings.workload.declared`), so a resumed
  session, a `final-only` and a `conc-sweep` hold their tests to it, and every measurement sheet's `hardware`
  carries it. Declared or not, each result manifest carries what its runner read (`runner.power_settings`: per card
  the power cap, performance level, clock limit and partition mode, and the node's state and limit where `amd-smi`
  reports them), and so does the test's record, on the blackboard and in `session_breakdown.json`, as
  `sandbox.power_settings` of its result. A reading `amd-smi` does not give is recorded as `null`; a runner that
  could read nothing writes no `runner.power_settings`, and the record's is `null`. Where a setting that is not
  declared cannot be read, the test runs and its result says so among its warnings, so a machine without `amd-smi`
  runs a session that declares nothing as before.
- **What the results are filed under:** with DPX, QPX or CPX declared, the session reads and writes the Recipe KB
  under the GPU type with the mode (`mi355x_cpx`). Whole cards are one mode,
  whether a record names SPX or no mode at all. With SPX or no mode declared, everything is filed as before.

### Letting the command set the cards

With `--apply-gpu-power-settings`, `run`, `run --resume`, `final-only` and `conc-sweep` set the declared power cap
and performance level themselves, once, before they hold the cards to the declaration, and put back what the cards
were at when they end. Nothing else is set: the clock limit, the partition mode and Node Power Management stay
assertions.

- **Which cards:** the ones the command's own visible-device mask names (`ROCR_VISIBLE_DEVICES`, and
  `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` within it), which are the cards the session measures on. The mask
  must be a plain list of card numbers. With no mask the command is refused, since it would set every card it can
  see: a privileged container sees every card of its node, whatever it was allocated, so name only its own.
- **What it needs:** root, as `amd-smi set` does. In a container root is not enough: the cards' power attributes
  are read-only unless the container is privileged.
- **Refusals (exit 1, nothing set):** the command is not root or has no such mask; or one of its cards is
  partitioned (a cap is per socket, and would cap the sibling partitions), holds a resident model (by the rule each
  test's runner applies: a process the kernel lists with more than 1 GiB resident on it, or, where that list cannot
  be read, used VRAM above 1% of the card and 1 GiB; a cap is card-wide), is at the `manual` or `determinism`
  performance level when the level is to change (a restore could not bring its clock limits back), cannot be read,
  or has its settings held by another running command. Where a set fails, what was set before it is put back.
- **Nothing to set:** the option sets a power cap that is a whole number of watts, which is all `amd-smi set`
  takes, and a performance level. A command given it with neither `--gpu-power-cap-w` nor `--gpu-perf-level`, or with
  a fractional cap, is refused (exit 1).
- **Not taken:** by `hyperloom enablement`.
- **A setting a card is already at** is neither set nor put back.
- **When the command ends**, the cards are put back however it ends short of SIGKILL: a session that ran its
  course, a refusal, an error, SIGINT, SIGTERM or SIGHUP. Its log says `GPU power settings restored to the values
  the session found`, or warns of each card that does not read back as recorded; its exit code is the session's
  either way.
- **Each command takes the option again:** it is not kept with the session. A command that set its cards put them
  back when it ended, so a `run --resume`, a `final-only` or a `conc-sweep` over that session needs the option, or
  cards set by hand: without either it is refused like any command whose cards differ from the declaration.
- **A command killed outright** (SIGKILL, or a container deleted under it) puts nothing back. Before it sets
  anything it records what each card is at under `/var/tmp/hyperloom/gpu_power_settings/` and logs the `amd-smi
  set` commands that put the cards back by hand. The next command given the option with those cards in its mask
  puts back first what still reads as the killed one set it; a command without the option logs a warning naming
  each such card. The records are the host's and do not outlive a reboot, which resets the cards. In a container
  mount that directory from the host: otherwise the records go with the container, and only its launch log says
  what the cards were at.
- **What is recorded:** what a session without the option records, each test's runner's reading of its cards. The
  command's log says what it set and put back; the session's records do not say who set the cards.

## Power budget

A session can be held to a power budget: ceilings on the mean power the GPUs a test serves on draw over its measured
rounds, as each round's power recording gives it (see [Power](../reference/inference-suite.md#power)). A budget is
held to what was measured and sets no card. To measure at a lower hardware cap instead, set the cap with `amd-smi
set`, or let the command set it with `--apply-gpu-power-settings`, and declare it with `--gpu-power-cap-w` (see
[Declared GPU settings](#declared-gpu-settings)).

| Option | What it bounds |
| --- | --- |
| `--max-power-w W` | The serving cards' mean power, summed: a positive number of watts (for example 2800 for a TP of 4 budgeted at 700 W a card). |
| `--max-per-gpu-power-w W` | Each serving card's mean power: a positive number of watts. |

Either option may be given without the other, and with both each holds: they are not checked against each other. A
value that is not a positive number is a usage error (exit 2), and so is either option for a `scriptable` workload,
whose power is recorded over its whole script, model load and warmup included, and so says nothing of the runs it
times.

- **A test, not the machine:** a session runs several tests at once, each on its own cards. The budget bounds every
  test by itself: with eight cards and `--tp 2`, four tests run side by side and `--max-power-w` is a ceiling on the
  two cards of each. Cards outside a test are sampled but never counted in it.
- **One ceiling for every card:** a test serves on whichever cards it is given, so `--max-per-gpu-power-w` takes one
  value that holds for each of them; the per-card form `--max-per-gpu-power-w 0 700` is a usage error.
- **The reading:** every warmup and measured round whose power recording is valid reports two metrics beside the
  ones it had: `gpu_power_total_w`, the sum of its serving cards' mean power over the round's measured window, and
  `gpu_power_max_w`, the highest card's. A test's reading is the mean of each over its measured rounds at the
  session's `--conc` (over every measured round of an `agentx` test). A round that was not sampled, or whose
  recording is not valid (`power_valid` 0 in the `power` section of its `report.json`, with the `reasons`), reports
  neither, and a test with such a round among those has no reading.
- **What breaks it:** a test with no reading is `power_unmeasured`: a ceiling nobody measured is not one anybody
  kept. Otherwise a highest card over `--max-per-gpu-power-w` is `gpu_power_budget_exceeded`, and a sum over
  `--max-power-w` is `power_budget_exceeded`; a test is named by the first of the three that applies, and a reading
  exactly at a ceiling keeps it.
- **How a candidate is judged:** breaking the budget is a defect of the candidate, as requests it did not complete
  are, and a candidate with a defect is never committed. A gain past the bar is measured again, as any `inferencex`
  gain is and as an `agentx` gain a guard holds back is. When the gain holds and both measurements break the budget
  (an `inferencex` gain in the same way on both), the candidate is blocked, for its specialist to diagnose and then
  repair or decline; a gain that holds otherwise is recorded as inconclusive. A candidate short of the bar that
  breaks the budget is regressed. The specialists' role names the ceilings and the three refusals.
- **Merges and FINAL:** a merge test that breaks the budget keeps its commit off the integration branch, a
  foundation fix included, and a retraction that breaks it does not land. A FINAL reproduction that breaks it does
  not count as reproduced, the root's included: only the refusals that say a commit is not faster are waived, for the
  root, and for a candidate whose value was recorded on another node than FINAL's those of them that compare its
  cold start with that value.
- **The baseline:** PRELUDE holds the root to the budget first. Every root test the baseline is read from must
  report its power and keep the budget, one the bar leaves out as far off the others included; otherwise the session
  ends in PRELUDE (`stop_reason` `prelude_baseline_failed`, exit 1), since every candidate is compared with a root
  that breaks the budget. Its report's `error` names the test, what it drew and the budget: `the baseline anchors
  nothing: the root test <id> is gpu_power_budget_exceeded: its serving cards drew 3400.0 W in total and 860.0 W on
  the highest card, under a power budget of 859.5 W per GPU (--max-per-gpu-power-w)`. A root test that reports no
  power is refused as `power_unmeasured`, and the message points at the `reasons` in its rounds' `report.json`.
- **A session measured on this machine** does not start where GPU power cannot be sampled, with
  `HYPERLOOM_GPU_POWER_SAMPLING=0` or without `amd-smi` on `PATH`: the command exits 1 when it starts, saying which,
  before `run` creates the session directory and before `run --resume`, `final-only` or `conc-sweep` change anything
  in theirs.
- **Not held to the budget:** the concurrency sweeps (FINAL's around `--conc` and the one after CLOSE), profile and
  repro tests, AgentX accuracy tests, warmup rounds, and an `agentx` candidate its checkpoint stopped, which is
  regressed without a full measurement. A `conc-sweep` of a session that sets a budget is still refused where power
  cannot be sampled.
- **What is recorded:** the budget is kept in `MB-manifest.json` (`settings.workload.power_budget`: `total_w` and
  `per_gpu_w`, `null` for a ceiling not set), so a resumed session and a `final-only` judge by it, and `run
  --resume` takes neither option. The two round metrics are in every test's record, on the blackboard and in
  `session_breakdown.json`, whether or not a budget is set; each card's own figure stays in the round's
  `report.json` and `power.json`. A judgement names what refused it (`refused_by`), which `MB-report.md` lists for
  FINAL's candidates.
- **Averages, not peaks:** a reading is a mean over the measured window, so a budget bounds what the cards draw on
  average at the cap they are deployed with, not a card's instantaneous peak.

## Launch configuration only

`hyperloom run --no-source-changes` gives a result that holds only
server arguments and environment variables: one that fits where no patch and no kernel file can be carried along.

- **What is refused:** the toolbox's acceptance refuses, as `launch_config_only`, every test whose recipe holds a
  patch or a kernel artifact (a tuned table included), or a component its parent's recipe lacks. Every test of a
  session passes acceptance and every commit is the recipe of a test it accepted, so no branch, merge, replay or FINAL
  hands such a recipe on, whoever submits the test. A refused test queues nothing and holds no card.
- **A file carried in by name:** a server argument or an environment variable whose value names a path under the
  session's directory (a table a specialist wrote, an entry on `PYTHONPATH`, a template) is refused the same way:
  the file is what such a setting would keep, and the recipe cannot hold it.
- **Tuners:** `knob_tune` is not offered. What it returns is a patch, and it holds a card while it runs.
- **Warm start:** a Recipe KB champion whose recipe holds patches or kernel artifacts replays its launch configuration
  alone, on the root and for the specialists, without the variables only its patches read; its lead names the files
  left out. A champion whose launch configuration, so reduced, the root carries already has nothing to replay: its
  lead offers no replay and lists no files, and PRELUDE replays the best lead that has one.
- **Specialists:** their role ends by saying that only server arguments and environment variables are kept and that
  this overrides its guidance on source work, and their brief has no "Source and kernel changes" list. They still read
  the framework's source, the logs and the profiles to find the settings an operator's path reads.
- **A session that runs out of settings** is meant to end early. A specialist records a direction with no setting left
  as exhausted, and its branch stops once it finds nothing to test. The judge is told that such a branch is replaced
  only for an op or a direction no branch worked on, and to stop the session when none is left, whatever time
  remains; that stop is `judge_stopped`, as any early stop of the judge's. FINAL then validates the integration head,
  or the root when nothing was kept, and the session counts as one that ran its course (exit 0). There is no stop
  reason of its own: nothing in a session needs a source change to go on.
- **Autonomous agents:** not taken with the option (a usage error): an agent works by its own logic on cards of its
  own, and nothing keeps it from spending them on source work that cannot land.
- **Dev leases:** `--dev-leases` is not taken with the option either (a usage error): a dev sandbox takes cards from
  the tests for kernel work, and no test of the session carries what that work makes.
- **Scriptable workloads:** not taken with the option either (a usage error): it keeps a server's launch, and a
  scriptable workload launches none.
- **A base launch that names something unexpressed** (patches, files, setup commands or installs that
  [`hyperloom enablement`](#repairing-a-combo-first-hyperloom-enablement) left in place, see
  [Base launch](../reference/inference-suite.md#base-launch)) is refused: PRELUDE fails before any test, naming
  the entries, since the environment would hold what no recipe of the session carries.
- **Resume:** the manifest records the setting, so `run --resume` continues the session held to it; `--resume` takes no
  `--no-source-changes` beside it.
- **RSI archive:** the session reads the archive as any other, and CLOSE leaves nothing of it there: no search tree
  or lesson, each step reported `skipped` with the reason
  `started_with_no_source_changes`. The archive's readers pool sessions by workload kind, and such a session's gains,
  stalls and stops are those of settings alone, so sessions that keep source changes would read it as a peer. The Recipe KB is written as for any session.
- **Not covered:** the file rule asks about this session's directory alone. A setting that names a file anywhere
  else passes as launch configuration: the image's own files are such, and so is a file a specialist wrote elsewhere
  that a test can read (on a host that cannot confine its specialists or its tests, or in a store its tests share),
  and a file of another session's directory that the launch of a replayed Recipe KB champion names.

## A session on several nodes

A session allocates no node. Whoever starts it may start the session's container on other nodes too, with the
session's directory at the path it has at home, and name those nodes in a file. The branch of an
`--autonomous-agent` may then run on one of them, on that node's cards, where the agent measures inside its lease.
Every test the session runs itself (the baseline, every gate and integration test, FINAL) stays on the cards of the
node the session runs on, and so do a specialist's branch and the mapping branch.

```bash
export HYPERLOOM_NODES=/runs/nodes.json
hyperloom run ... --autonomous-agent engine --autonomous-agent engine --max-branches 3
```

```json
{"nodes": [
  {"name": "node-b", "cards": [0, 1, 2, 3], "launch": ["ssh", "node-b", "docker", "exec", "-i", "session"]}
]}
```

- **`name`** is the name the node answers to: `NODE_NAME` in that container's environment when it is set, else the
  container's hostname. A container's hostname is its own unless it was started with the host's, so set `NODE_NAME`
  when you start the container there. The session's records name the node by it, and a node that answers to another
  name is left out.
- **`cards`** are numbered as that node numbers them. A node may be given with some of its cards only.
- **`launch`** is a list of words that runs a command in the session's container on that node. It is run as it is,
  with `bash -s` added and no shell on this machine reading it, and it must pass its standard input on: a command
  and its environment reach the node that way. The line is opened again for every command, several times a minute
  while a branch runs there, so let an `ssh` share a connection that is open already (`ControlMaster` in the
  account's `ssh` configuration) where signing in is slow or counted.
- **The container names its image itself:** when `HYPERLOOM_ACTIVE_IMAGE_REF` and `HYPERLOOM_ACTIVE_IMAGE_DIGEST`
  name the session's image at home, start the node's container with both as well. Without them a node is identified
  by its software stack, which is never the image named at home, and it is left out.
- **A credential that can be told for one stays at home:** a variable with a credential's name (`HF_TOKEN`,
  `ANTHROPIC_API_KEY`), or whose value reads as one (a URL with a password in it, as a proxy's address may be, a
  key of a known form, a JSON document with a `password`), is named to the node and its value is not sent. The node's
  container must hold it in its own environment, given by whoever starts the container there; a command that names one
  the node lacks is refused there, with the missing names. Any other value is sent, and so is the text of a command:
  give a command its credentials in variables named as such.
  `HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV=0` does not withhold a credential on a node: a command there has what the
  node's container was given.
- **The line's own program is started without those variables too.** Some programs hand their environment on to
  what they start on the node (a scheduler's step does, unless it is told otherwise), so the first word of
  `launch` is started with this machine's environment less every such variable, whatever the line is. One is
  kept without being named: `SSH_AUTH_SOCK`, the path of the socket an `ssh` asks its agent through.
- **`client_env`**, which a node need not have, names what else that program itself needs of those variables, as
  a list: `"client_env": ["AWS_PROFILE"]` for a cloud's client that signs in by a named profile. A variable named
  there is the program's, and goes where the program takes it. A node whose line cannot sign in for want of such
  a variable fails its proof when the session starts, with the program's own words, and is left out.
- **An agent on another node runs unconfined in the node's container.** The bubblewrap sandbox an agent has at home
  is not made there, so the container is what separates it from the node, and from the other branches placed in it.
  The session says so as it starts, and `agent_isolation` in `MB-manifest.json` and `MB-report.json` lists the nodes.
- **A command on a node finds what a command at home finds.** It is given this machine's `PATH` before the node's
  container's own, so `python3` in a branch's command there is the session's interpreter, and the session's tools
  and the agent's CLI are found where a command at home finds them. The node's container must have them at the
  same paths, which it has when it is what the home's is: the same image and the same install.
- **The home node** is not in the file: its cards are the session's own.
- **Where an agent's branch is placed:** on another node first, while that node has the lease's cards free (a lease
  is `--tp` cards); then at home, when home's cards can take the lease and still leave one test's cards; else it
  waits. With the file above, at `--tp 1` both engine branches go to `node-b`; at `--tp 4` the first goes to
  `node-b`, and the second runs at home when home has eight cards, or waits.
- **A branch on another node keeps its home and its caches on that node,** in a directory of its own below `/tmp`
  in that node's container and not in the session's directory: what its commands compile there (a framework's
  kernels, a compiled model) is thousands of files and no part of the session's record. They go with the
  container, and the container's `/tmp` needs room for them, which a small one or one kept in memory has not. The
  branch's logs and the agent's transcripts stay in the session's directory.
- **Each node is proved once,** when the session starts, before a branch is placed on it, and before that what an
  earlier run of the session left running on the node is ended. The proof: the node answers to its name, runs
  commands as the session's account, runs the session's image, sees the session's directory with what the session
  just wrote there, was given at least `--tp` cards, has no process on them, and those cards are of the kind of the session's
  own and read as the session declares them. It also holds each credential the session names, and `HF_TOKEN` when
  this environment holds it for a measured server; it can read the model where that is a path, and what the gate's
  client reads (the staged tools, a dataset's prompts, an AgentX round's trace corpus, the packages its command runs
  with); it has the programs a branch's commands run by name, the session's `python3` and the agent's CLI, at the
  paths this machine's `PATH` finds them; and its clock is within 30 s of the home's. A node with a problem is left
  out, with the problem in the log and in `MB-toolbox/nodes/nodes.json`, which also says what each node was asked
  (`asked`) and what none was (`not_asked`: paths the session names that are not there at home). With no node that
  passes, the log says so once and every branch runs at home.
- **A branch is stopped on its node too:** what it runs there is ended with every process that started, by SIGTERM and
  then SIGKILL, and the node is asked whether anything is left. An end the node does not confirm is a failed step of
  that stop. The session asks once more as it stops, and one still not confirmed is named among the `failures` of the
  report's `stop`: the stop was not clean, and the command exits 1. What an agent leaves by killing every `python3` on
  its node, the program that holds its own commands with them, may escape that and is left to the container.
- **A node that stops answering** takes no further branch until the session is started or resumed again: one that
  answers no call for ten minutes, one on which a branch's processes could not be confirmed ended, or one where an
  agent's install or launch failed. A branch that runs there goes on through a shorter silence; one whose node was
  silent for ten minutes is given up, and stopped as above.
- **`hyperloom run --resume` reads the file again,** so it names the nodes it has. Give it the nodes of the run before
  it: what a killed run left on a node is ended there as the resume starts. A branch left on a node the resume is not
  given is not known to have ended, which the report says as above. Without the variable a resume runs on one node.
- **What a node needs and the session does not prove:** its own way out to the LLM gateway and, unless the image
  has them, to the package index; and the ports of a branch's block free, since a branch's ports are the session's
  numbering (`--agent-port`), used on the node it runs on.
- **Not after an enablement that installed into the environment:** give no other nodes to a session whose
  environment `hyperloom enablement` installed into. The proof compares the image as it was built, so what the
  enablement installed at home afterwards is not on the node, and nothing refuses such a session.
- **The session's directory must be this account's alone** (mode 700, on it or on a directory above it): a node
  executes scripts the session writes there.
- **Three refusals, before any node is asked,** in this order: the file cannot be read as a nodes file; the
  session's tests run elsewhere than on this machine's cards; another account can reach the session's directory.
  Each ends the command at its start, a `--resume` too, before PRELUDE measures anything, with
  `hyperloom: cannot run a session, <why>` on standard error and exit code 1.

## Resuming a stopped session

`hyperloom run --resume SESSION_DIR` continues a session that stopped before FINAL (signal, kill, crash,
lost machine) from where it stood, on the settings its manifest holds: with EXPLORE, FINAL and CLOSE, or with FINAL
and CLOSE alone when its EXPLORE had ended and its FINAL was cut. It runs no PRELUDE. The baseline,
the profile and the root commit are the ones the first PRELUDE recorded. A FINAL that was cut goes on from the steps
of its validation that had ended, which `MB-final/` holds.

- **What it continues:** the earlier run's unfinished tests are withdrawn and the branches it left open are stopped.
  The roster and the integration branch open again (a `reopen` lineage event), and EXPLORE opens new branches, new
  ids and worktrees, on the integration head. A specialist's branch starts fresh; a component agent's goes on
  warm (below).
- **Component agents go on warm:** each component agent goes on from its last branch in this round that left a map.
  Its new branch opens from the integration head on the directions that branch had not closed, with that branch's
  dossier; no mapping branch and no dossier pass run, and no person reviews again. The agent's own session is not
  taken up: it is a new branch and a new agent, started warm. One PRELUDE row of `MB-scheduling/MB-decisions.jsonl`
  records it, `the agents go on from what their last branches left`, with the branch each agent goes on from
  (`branches`), the plan each opens on (`plans`) and the agents opened as at the session's start
  (`opened_as_at_the_start`); which agent each branch is for is kept in `warm/openings.jsonl` under the session's
  agent plans. The judge and the specialists see the new branch as the holder of its open directions.
  - **An agent that was given its directions and closed them all** gets no new branch, and its slot is free for
    another branch. A further map round, when the session was given one (`--max-rounds`), is the session's own to
    open.
  - **An agent whose last run was cut, or whose map cannot be read,** goes on with the plan it was given: the
    directions it had closed are dealt to it again, and none is lost.
  - **An agent that mapped its own directions and left none open** opens again with no plan and maps again,
    starting from the dossier its branch wrote. A leg shorter than the time an agent needs to map never gets such
    an agent to its first iteration: give a session with one self-mapping agent legs longer than that.
  - **An agent whose branch never got as far as its checkout** is opened as at the session's start: on its share
    of the directions the session was given, or, where a mapping branch made the map, on the share that branch's
    split wrote for it, which `warm/openings.jsonl` keeps with the share's branch. Nobody reviews again and the
    agent maps nothing, also when no branch of any agent left a map or a plan.
  - **If you edit the map given with `--agent-directions` or its `--agent-dossier`,** the session asks for a new
    review, then splits the map again for all agents, directions they had closed included (at once with
    `--no-review-gate`). Only branches opened on this split count on later resumes.
  - **When no agent has a branch or a share to go on with,** all of them are opened as at the session's start.
    Where that start is a mapping branch and the dossier pass of an earlier run ended with its map still to hand
    out, the branch runs no pass again: it hands that map out, and reads a review of it that was decided since
    (`warm/pass.json` under the session's agent plans keeps how the pass ended).
  - **A session whose last round was over,** as one whose FINAL chose nothing and that `--extend-hours` takes on, starts a
    new round: its agents are opened as at the session's start, not warm. If the new round is interrupted,
    only that round's branches and shares are used to resume it.
  - **A direction a run closed in its last iteration** may be dealt again at the take-up; the notes every agent's
    branch is given say what the session has merged.
- **Claw session:** a session started with `CLAW_SESSION_ID` records it as the top-level `claw_session_id` of
  `MB-manifest.json` (`null` without it), so a collector of running sessions can tell whose a directory is before
  CLOSE writes `session_breakdown.json`. The id follows the leg that runs: a `run --resume` or a `final-only` given
  `CLAW_SESSION_ID` writes that id to the manifest and the breakdown, as the LLM attribution header carries it, and
  logs the old and the new id when it changes; a leg given none keeps the recorded id. The manifest is the one record
  of the id.
- **Deadline:** the session's deadline moves by its downtime, the time between the last decision the earlier run
  recorded and the resume, and by `--extend-hours N` when it is given: N more hours, a positive number. A session
  that was killed decided nothing as it died, so its downtime is reckoned from the later of its last decision and
  its driver's last sign of life, which the driver writes each minute to `MB-scheduling/MB-alive`: the session is
  given back the time it was down, and at most a minute more. It writes none while the session pauses for a review
  before EXPLORE, so a session killed in that pause gets the pause back too. The new
  deadline is written to the manifest and recorded as a `resume` phase in `MB-decisions.jsonl` with `ended`,
  `downtime_seconds`, `extended_seconds` (0 without `--extend-hours`) and `deadline`. A later resume starts from the
  deadline the manifest then holds, so the hours of several resumes add up. `settings.max_hours` in the manifest
  stays what the session was started with: the frontier policy and the budget the RSI archive records still follow
  it, and the time the session has is `deadline` less `started_at`. GPU hours and LLM dollars are not given back: the
  session reads what it spent, before the stop included, from its blackboard, and `--extend-hours` extends neither
  `--max-gpu-hours` nor `--max-llm-usd`. A session that ended with the GPU hours EXPLORE has all spent is refused
  a resume that would explore again (exit 2, naming the hours): finish it with `final-only`. It is not refused
  where the resume runs no EXPLORE, FINAL alone over a session whose EXPLORE had ended, nor where a leg handed the
  session over (see [A session across several legs](#a-session-across-several-legs)).
- **Node:** on another node than the one that measured the baseline, a session on this machine's cards measures its
  root and its integration head again before anything else, which takes GPU time. A node is known by `NODE_NAME`, or
  by the hostname when that is not set. A container has a hostname of its own, so a resume in a new container on the
  same machine counts as another node. To keep the baseline there, give the session's first run and its resume the
  same `NODE_NAME`, or the containers the same hostname. On any node, the baseline's own included, a resume in another
  image, on another count of cards or from another base launch is refused (exit 1) and leaves the session as it was. A
  test of the integration head that dropped requests, or that the gate refuses for anything else but speed, is no
  value to hold later tests to: that resume ends with exit 1 too, and the next one measures again. A run that has only
  FINAL left goes on without that value: FINAL starts the head itself, and can choose another candidate.
- **Time left:** the resume logs one line with the deadline it had, the downtime and the extension that moved it, the
  new deadline and the time that leaves. Without `--extend-hours` a resume has only what the session had left when it
  stopped, and a WARNING says what that costs: with no more than FINAL keeps for its validation (the longest root
  test and the CLOSE grace) the leg has no EXPLORE and goes straight to FINAL, and once the deadline has passed, as
  for a session that ended `time_exhausted` before FINAL, the leg ends at once as `time_exhausted` again with no
  FINAL. Give `--extend-hours`, or finish the session with `final-only`. A session whose EXPLORE had ended and whose
  FINAL was cut gets no such WARNING, whatever time it has left: its resume enters at FINAL, which the deadline does
  not cut, and the log says that the run goes on with FINAL alone. Hours added to such a resume buy it nothing, and a
  WARNING says that it uses none of them. Otherwise the resumed leg starts on the integration
  head with fresh branches, so the hours buy new exploration, not a continuation of the branches that were open.
- **Knowledge steps:** a CLOSE of a session whose search tree the RSI archive already holds runs none of the knowledge
  steps: no RSI archive. Each is reported `skipped` with the reason
  `an earlier CLOSE of this session archived its search tree`. This holds for every later CLOSE of that session, a
  second `--resume` or a `final-only` included, and also when the earlier CLOSE's exports failed after it archived.
- **RSI archive:** a session records the archive it uses as the top-level `rsi_archive` of `MB-manifest.json`, an
  absolute path. A `--resume`, a `final-only` or a `conc-sweep` run with `HYPERLOOM_RSI_ARCHIVE` unset takes the
  recorded archive, whatever its own `USER_DATA_PATH`, and logs that it does. A recorded archive that is no longer
  there is refused (exit 1) before the session directory is touched, and none is made in its place: name the archive
  to use in the variable. A session an earlier build wrote records none, having named its archive in the variable. A
  `--resume` and a `final-only` do not run over a session another tree wrote (see the refusals below), so this is
  the case of a `conc-sweep`, or of two builds the manifest cannot tell apart: a leg that leaves the variable unset
  is refused the same way, naming the variable, so name that archive again. A leg given `HYPERLOOM_RSI_ARCHIVE`
  takes the archive it names, and a `--resume` or a `final-only` records it. When that is not the recorded one the
  leg logs a warning: it reads the named archive's predecessors, and unless that archive already holds the session's
  search tree, as the recorded archive moved to another place does once a CLOSE archived it, its CLOSE archives the
  tree there and runs the knowledge steps, again when an earlier CLOSE ran them on the recorded one.
- **Runner cache:** each leg takes it from its own environment, not from the session's records: the directory
  `HYPERLOOM_RUNNER_CACHE` names, else `runner-cache` in the leg's own `USER_DATA_PATH`.
- **Refusals (exit 2, nothing changed):** `SESSION_DIR` is not a directory or holds no session that ran; the session
  was written by another tree than this one (the package version and commit `MB-manifest.json` records),
  already chose in FINAL (unless its concurrency sweep is still to run, which a resume then runs alone; see
  [A session across several legs](#a-session-across-several-legs)), failed in PRELUDE or recorded no baseline, was to
  stop once its map was made, or already spent the GPU hours EXPLORE has under `--max-gpu-hours` (all of it less FINAL's share), which would send it straight to FINAL,
  unless its EXPLORE had ended and its FINAL was cut: that session is taken up at FINAL;
  `--extend-hours` is given to a session started with `--max-hours 0`, which has no time limit to extend, is not a
  positive number, or is given without `--resume`; or any `run` option other than `--extend-hours`, `-v`,
  `--launch-info-file`, `--degraded-kb` and `--apply-gpu-power-settings` is given beside `--resume`,
  `--no-source-changes` included: the session keeps the setting it started with.
- **Busy (exit 3, nothing changed):** the session is still running, or another run over it holds its lock; see
  [Launcher contract](#launcher-contract).

A session that cannot be resumed but stopped before FINAL can still be finished with `final-only SESSION_DIR`, by the
tree that wrote it. On another node than the one that measured the session's latest baseline, a session on this
machine's cards measures its root and its integration head again there before FINAL, as a resume there does before
it explores.

## A session across several legs

Where a machine is held for a few hours at a time, one session runs as a chain of legs, a scheduler job each: the
first leg is `hyperloom run ...`, every later one `hyperloom run --resume SESSION_DIR`. A leg is told when it is over,
hands the session over before that time, and says so with exit code 75.

```bash
export HYPERLOOM_LEG_UNTIL=$(( $(date +%s) + 3*3600 ))   # this job ends in 3 h 10 min; 10 min are the job's own
export HYPERLOOM_LEG="$JOB_ID"                           # this leg's name
export HYPERLOOM_LEG_BEFORE="$JOB_ID_BEFORE"             # the name of the leg before it; the first leg sets none
hyperloom run --resume "$SESSION_DIR"
case $? in
  75) echo "handed over: submit the next leg" ;;
  0)  echo "the session ended" ;;
  *)  echo "stop the chain and read MB-reports/MB-report.json" ;;
esac
```

- **`HYPERLOOM_LEG_UNTIL`** is the Unix seconds at which the leg is over: when the job ends, less what the job itself
  needs after the session. It is read from the environment and is not an option of `run`. A value that is no time
  (words, `inf`, `nan`, 0, a negative number) is a usage error, exit 2, before anything runs:
  `HYPERLOOM_LEG_UNTIL='in an hour' is no time: give the Unix seconds at which the leg is over`. An empty value is
  no leg. A session told no time runs as one without legs.
- **`HYPERLOOM_LEG` and `HYPERLOOM_LEG_BEFORE`** name the leg a process runs in and the leg before it. What starts
  the legs chooses the names (a scheduler's job id is the natural one), and the first leg has no leg before it. A
  name is letters, digits, dots, dashes and underscores, starting with a letter or a digit; anything else is a usage
  error, exit 2: `HYPERLOOM_LEG='a leg' is no leg's name: letters, digits, dots, dashes and underscores`. A job the
  scheduler starts again under its id is another leg: add its restart count to the name (`4711.1` after `4711`).
- **The lock a killed leg leaves:** a run over a session holds the session's lock file `MB-final-only.lock` while it
  works, and a named leg writes its name into it. With `HYPERLOOM_LEG` set, a session's first leg holds the lock too
  while it runs, so a resume started on another node while the first leg still runs is refused. A leg that ends by
  itself, a hand-over included, leaves no lock. A leg that was killed (the scheduler's kill, a lost node) leaves it,
  and the next leg, told that leg's name in `HYPERLOOM_LEG_BEFORE`, takes the lock over; the old one is kept beside
  it as `MB-final-only.lock.left-by-<name>.<time>`. Without the names, or with another name, the next leg is refused
  as any run over a held session: exit 3, with a message that names the leg that holds the lock and says what takes it
  over. A leg killed before it held a lock of its own leaves the one before it to a person, who deletes the file.
- **The hand-over:** one CLOSE grace before that time the session hands itself over. EXPLORE ends for the leg's
  time, with no merge waited for: a keep whose merge the hand-over cut is merged by the next leg. An EXPLORE that
  ended sooner of itself (its own time, a stop of the judge) gives a merge the time of one test only where that test
  ends by that same moment, and gives up a merge still in its regression set five seconds before it: FINAL then
  reads the integration head without that merge. FINAL starts no step of its validation that would end later than that
  moment. A step is priced in tests as long as the session's longest root test: the reproduction is one, the cold start
  of the root one, the sweep one for each of its concurrencies, the regression set one for every run it has still to
  make; an AgentX candidate's accuracy test is priced as long as the root's took in PRELUDE. An AgentX reproduction
  that needs a third test checks the window again before starting it. If it does not fit, FINAL keeps the first two
  and leaves the third: the next leg on the same node, against the same record, runs that test alone. The steps
  share the toolbox's queue, so a step starts only when it and every step started before it would have ended by then,
  on as many tests at once as the toolbox runs. With steps left FINAL has chosen nothing, records which are left, and the session
  is handed over; a step that overruns its price is cut at that moment. CLOSE runs inside the grace, and the process
  exits 75, and nothing of the session runs past the time the leg was told.
- **What it leaves:** `MB-reports/MB-report.json` with `stop_reason` `leg_time_exhausted` and `final` null, and
  `outcome.status` `handed_over` in `MB-reports/session_breakdown.json`. The session has not ended: a report and no
  process no longer mean an ended session when the status is `handed_over`. Its search tree is not archived yet: each
  knowledge step is `skipped` with the reason
  `the session has not ended: its leg handed it over, and the leg that ends it archives`. No concurrency sweep follows
  a hand-over; the sweep runs after the leg that ends the session.
- **A leg a stop signal ends** (a scheduler that takes the job back, a person's Ctrl-C) ends as any session a signal
  stopped: `stop_reason` `signal`, `outcome.status` `aborted`, exit 1. In a leg that is told its time, once PRELUDE
  recorded the baseline, its CLOSE runs none of the knowledge steps and reports each `skipped` with the reason
  `a signal stopped the session in a leg: the close that ends the session archives`: the leg that takes the session
  up and ends it, or a `final-only`, archives what every leg found. Such a session that nobody takes up is never
  archived; `final-only SESSION_DIR` ends it and archives.
- **The sweep goes on across legs too.** In a session that is to be swept, the concurrency sweep is the last block
  of the session's flow, after `final`. In a leg that is told its time it starts no point that would end later
  than one CLOSE grace before that time. With points left for want of time the command exits 75 when the session
  ran its course: the session has ended, with its report and status as FINAL left them, and its sweep has not.
  - **The next leg** is the same `hyperloom run --resume DIR`: over a session that closed after FINAL and whose sweep
    is left it is admitted though FINAL chose. It runs the sweep alone, which carries on from its own report, and exits
    0 once no point is left for want of time and 75 when points are left again.
  - **A leg that measures no point more** exits with the session's own code and logs a WARNING: a point takes longer
    than such a leg has. Take the session up in a longer leg, or run `hyperloom conc-sweep DIR`.
  - **A session that failed** exits with its own code, 1, though its sweep left points, and so does a resume that runs
    its sweep alone: no leg carries it on for its sweep.
  - **A sweep a stop signal cut** is left too, and the command exits with the session's own code, not 75.
  - **A point that was measured and failed,** or that the toolbox refused, is not left: such a report, whose status
    may be `partial` or `failed`, hands nothing over, and `hyperloom conc-sweep DIR` tries a failed point again.
  - **A session that was killed inside CLOSE** did not close, whatever report an earlier run left beside it, and is
    not swept alone. Its resume goes on with a round of its own in the time the session has left, and the sweep is
    then that round's. A session a `final-only` left handed over with nothing chosen is not swept alone either: its
    resume explores again.
  - **A session whose FINAL chose nothing** is swept too, its root alone. With that sweep left, a plain `run --resume`
    runs the sweep and explores nothing. `--extend-hours` goes on with the session instead: the sweep that round left
    is not run, and the round it then runs ends with a sweep of its own. A session started with `--max-hours 0` does
    not take that option: let the sweep end first, with `run --resume` or `hyperloom conc-sweep DIR`, and the
    `run --resume` after it explores again. With `--extend-hours` a session that chose is refused.
  - **`hyperloom conc-sweep DIR`** over a session whose sweep is left runs that sweep: once it has settled, a
    `run --resume` of a session that chose is refused.
- **A review in a leg:** a leg does not wait for a person. A session that reaches the review of its agent map
  before EXPLORE (a map given with `--agent-directions`, the review on) in a leg that is told its time writes
  `MB-review/REVIEW.md` and a pending `MB-review/review.json` and hands itself over at once: `stop_reason`
  `review_awaited`, `outcome.status` `handed_over`, exit 75, with no branch opened in that leg and no card held. Read
  the page (`hyperloom review --session DIR show`), decide (`approve` or `reject`, see
  [Review the agent map](multibranch-review-gate.md)), then start the next leg. Approved, that leg opens the
  agents' branches on the map as it now reads; rejected, it ends the session with `review_rejected` (exit 0). A leg
  that finds the review still pending hands over again, on another node after it measured the baseline there and else
  at once, so a chain starts no next leg while the reason is `review_awaited` and `review.json` says `pending`.
  Neither the wait for the decision nor the time between legs counts against `--max-hours`. The review of a map a mapping branch made inside EXPLORE is not such a stop: only
  that branch waits.
- **A map made in an earlier leg:** where the dossier pass of an earlier run ended with its map still to hand out, the
  mapping branch runs no pass again. It hands that map out, reads a review of it that was decided since, and records
  `agent map: the dossier pass of an earlier run is used`. A leg that holds the pass and too little time for a share
  after it so leaves the map to the next leg. A share that opens in any later leg is given the dossier the pass
  wrote. `warm/pass.json` under the session's agent plans keeps how the pass ended. A pass that the end of its leg
  cut short before it set a map is not kept, and the next leg runs it again.
- **The next leg** is a `run --resume` with its own `HYPERLOOM_LEG_UNTIL` and names. It goes on where the session
  stood: EXPLORE again when the hand-over was in EXPLORE, with new branches from the integration head, FINAL alone when
  EXPLORE had ended. That FINAL carries the same validation on from the steps that ended, on the same node, and runs
  only the third test of an AgentX reproduction whose first two disagreed; on another node the tests are run again,
  except an AgentX accuracy test.
  The deadline moves by the time the session was down, as at any resume, so the wait between two legs is not spent:
  `--extend-hours` is allowed and is only for giving the session more time than
  `--max-hours` gave it. A session has as many legs as its time takes. The GPU hours EXPLORE has under
  `--max-gpu-hours` keep no leg from taking the session up: where they are spent, FINAL alone needs none, and an
  EXPLORE that goes on ends for them at its first look and FINAL runs. A session that was to stop once its map was made
  (`--stop-after-map`) and was handed over before that is taken up too: the next leg makes the map and ends the
  session, where a resume of such a session that ended any other way is refused.
- **Exit 75 means the next leg and nothing else:** submit the next job, with the same command for every later
  job, until the command exits with another code (with the reason `review_awaited`, get the decision first). That
  holds for a chain to the end of its sweep. A leg that failed, or whose stop left a process or a test behind, exits
  1: stop the chain.
- **The first leg must be long enough for PRELUDE**, on AgentX with the root's accuracy test. The next leg takes the
  session up from the baseline PRELUDE recorded. A leg whose time is over before the baseline is recorded, a time
  already past included, hands nothing over: the command exits 1 and not 75, with `stop_reason` `leg_time_exhausted`,
  `outcome.status` `failed`, and a report whose `error` says that the leg's time was over before PRELUDE recorded the
  baseline. Start a new session with a longer first leg. A resume of this one is refused, exit 2: `recorded no baseline
  to resume from; start a new session`, or, when the leg was over before PRELUDE had committed the root, `committed no
  root, so FINAL has nothing to validate`.
- **A leg must have more time than its start and CLOSE take.** In a leg told a time already past, or one no longer than
  the CLOSE grace, no phase runs, and the next leg like it would run none either. It exits 1 and not 75, with
  `stop_reason` `leg_time_exhausted` and `outcome.status` `failed`, and the report's `error` says how many minutes a leg
  needs. `run --resume` in a longer leg goes on with the session.
- **A leg on another node needs time for more than the baseline.** Measuring the baseline there takes the root's tests
  and, once a merge moved the integration head, a test of the head and the retest that may have to confirm it. A leg
  too short for them starts none. One that measured them and ended no other test of EXPLORE exits 1 as well, and not
  75: when every leg runs on a node of its own, the next one would do the same. The `error` says how many minutes a
  leg needs. Legs in new containers on one machine keep the baseline with a fixed `NODE_NAME`.
- **A leg of FINAL alone must be long enough for one step of it.** A leg that has nothing but FINAL to run, a
  `final-only` or a resume of a session whose EXPLORE had ended, and in which no step that runs a test ended with an
  answer and no reproduction was left with only its third test to run, does not hand over: the next leg of its
  length would end the same way. The command exits 1, with
  `stop_reason` `leg_time_exhausted` and `outcome.status` `failed`, and the report's `error` names the longest step left
  and how many minutes a leg needs for it, counted from the start of the command, or says that a test that ran outlasted
  the leg. Nothing is lost: `run --resume` in a longer leg goes on with FINAL, and the session is archived by the leg
  that ends it.
- **Legs of FINAL alone on different nodes:** a reproduction, a sweep or the root's cold start is a node's, so a leg on another node measures
  again what the leg before had ended, and that alone is no step forward: such a leg exits 1 too, and the `error` says
  how many minutes a leg needs to hold all of FINAL's tests. Give the legs that time, or keep them on one node. A
  container has a hostname of its own, so legs in new containers on one machine count as legs on different nodes
  unless each is given the same `NODE_NAME`. The same holds on one node while the test of the integration head fails
  there: each leg then measures the baseline again, and the `error` says so.
- **`final-only` in a leg** starts no step it cannot end either. With steps left it exits 75, and the next leg's
  `run --resume` ends that FINAL, also where the session had not reached FINAL when it was stopped: it runs no EXPLORE.

### An engine branch in every leg

With an engine branch, every leg must be long enough for the engine's first iteration: at least
`--agent-share-minutes` plus the session's baseline and three tests of the workload, or the engine's branch is not
opened in that leg, and the session says why; see
[Run a session with an engine branch](engine-branch.md#the-steps-of-such-a-session).

### `final-only` on a handed-over session

`final-only` runs FINAL and CLOSE as on any session stopped before FINAL, and so ends it. The report keeps
`stop_reason` `leg_time_exhausted`. When FINAL chose a commit the exit code is 1 and `outcome.status` is `failed`, as
for a session a signal stopped and a `final-only` finished: it did not run its course, and the commit is chosen and
reported. When FINAL chose nothing the session stays handed over (exit 75), and a later `run --resume` explores again.

## Concurrency sweep after CLOSE

`run` (on by default; `--no-enable-conc-sweep` turns it off) sweeps the closed session's root and the commit
FINAL chose once CLOSE has run, apart from `--max-hours` and `--max-gpu-hours`; `conc-sweep SESSION_DIR` runs the same
sweep by hand, measured on this machine, and takes `--conc-sweep-concs` and `--conc-sweep-parallel` in place of the
session's own. The commit FINAL chose is swept only when it is not the root and its reproduction gained over the
higher of the root FINAL measured beside it and the baseline (over the baseline where the root gave no value); when FINAL chose the root, chose nothing or chose a commit that did not gain, the root alone is swept, and
the summary's `optimized` arm reads `{"commit": null, "points": [], "skip_reason": "no_optimization"}` with an
empty `comparison`. A session that closed with no FINAL (no baseline) is not swept (`skipped`, `no_optimization`).
The points are `--conc-sweep-concs C1,C2,...` when given, else every
concurrency the InferenceX recipe of the frozen base publishes for the workload, with `--conc` among them; a
`--reference-script` base needs them given, and without them the sweep is `skipped` (`no_sweep_points`). Each point is seeded with the recipe's own launch at its concurrency
(the nearest higher one the recipe publishes, else its highest), under what the commit changes of the session's
launch, its request cap
included even below its concurrency, as InferenceX measures it. The tests run a concurrency's baseline and commit point together (where both arms run), `--conc-sweep-parallel N` of them at
once (2 by default, 1 for one at a time), within `--max-parallel-tests`.
An AgentX point is a test of its own; an InferenceX arm is one sweep test over the points that launch alike, whose
timeout scales with them. The tests are session measurements of the commits as they are: no accuracy and no checks.

The sweep logs its estimated length (each point priced as the session's longest root test). It writes
`MB-reports/conc_sweep_summary.json`, `conc_sweep_raw.csv` and `conc_sweep_curve.png`, the summary after every test,
with `status` `in_progress` until the sweep ends, then `succeeded`, `partial`, `failed`, `skipped` or `cancelled` (a
stop signal; the measured points stay; a root-only sweep is judged on its baseline points), and
carries the summary each time as `conc_sweep_summary` in `MB-reports/session_breakdown.json`; its header adds the image the tests ran (`run_image`) beside the base's. The header also names the framework,
precision, GPU type and count, TP and EP, the recipe the base came from, where the points' launches come from
(`point_launches`: `source` or `session`), and the host and process writing it with `updated_at`, so a summary still
`in_progress` whose process is gone reads as cut short. The summary is the schema `2.1` report: the `baseline` and
`optimized` arms, `comparison` and `summary` (the pairs of points both arms measured), `concs`, `concs_source`,
`estimated_sec`, `elapsed_sec` and `cancel_reason`. Each arm holds the `commit` it measured and points that name the
test they came from in `request_id`: an AgentX arm runs one test per point, an InferenceX arm one test over all its
points, which then share one `request_id`. A base frozen before it recorded its per-concurrency
launches (`point.source_launches` in `base_launch.json`) is skipped (`no_source_launches`) until they are backfilled:
rerun `python -m inference_suite resolve` with
the base's own `query`, `--inferencex-commit <source.commit>` and its cards as `--gpus`, check the new file's `digest`
is the base's, and copy its `point.source_concs` and `point.source_launches` into the base. A base so backfilled is
read only by a Hyperloom that knows those fields. A frozen base that cannot be read writes no summary: the sweep
ends with a usage error. A later run measures only the points not yet measured (a summary an earlier schema wrote is set aside as
`conc_sweep_summary.<version>.json` and its points measured again). The latency columns follow InferenceX's own
reports: for an AgentX workload its client computes `itl` and `tpot` from the same per-request inter-token latency
(`infx/results/agentic/request_metrics.py`), so `tpot_p90_ms` is the ITL p90.

## Launcher contract

A launcher that starts a session detached (`setsid nohup ... &`) is not its parent. `run`, `run --resume`,
`final-only` and `conc-sweep` tell it which process serves which session with the launch line below.

### Launch line

stdout carries the session directory on a line of its own, then one line

```text
HYPERLOOM_LAUNCH event=launch pid=... session_dir=... session_id=... run_log=... manifest=... gpu_type=... framework=... model=...
```

with shell-quoted values. `--launch-info-file PATH` writes the same keys to `PATH` as JSON, creates its parent
directory and adds a stdout line `Launch info file: PATH`.

| Key | Value |
|---|---|
| `event` | `launch`, for a new session and for a run over an existing one alike |
| `pid` | The scheduler process: the one that printed the line |
| `session_dir` | The session directory, `MB-<UTC>-<id>` |
| `session_id` | The name of that directory |
| `run_log` | `MB-logs/MB-scheduler.log` in the session directory, the scheduler's own log |
| `manifest` | `MB-manifest.json` in the session directory |
| `gpu_type`, `framework`, `model` | The session's workload: `--gpu-type`, `--framework` and `--model`, from the manifest for a run over an existing session |

- **When:** a new session prints the line as soon as its directory exists, before anything is measured and before
  the scheduler writes `MB-manifest.json`, so the file `manifest` names appears a moment later. A run over an
  existing session prints it once it holds the session's lock; a run that is refused prints none and leaves
  `PATH` untouched.
- **How it ended:** the line says where the session is, not how it went. Read the stop reason from
  `MB-reports/MB-report.json` in `session_dir`; a session with no report whose `pid` is gone was killed.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | The session ran its course, a spent budget included |
| 1 | The session failed or was stopped, or the environment kept it from starting |
| 2 | A usage error |
| 3 | Another process holds the session |
| 75 | The leg's time was used up, or the leg reached a review, before the work was over: the session handed itself over and has not ended, or it ran its course and its concurrency sweep has points left. The next leg carries it on with `hyperloom run --resume` (see [A session across several legs](#a-session-across-several-legs)) |

Exit 3 is what `run --resume`, `final-only` and `conc-sweep` return, having changed nothing, when another run holds
the session's lock file `MB-final-only.lock`: a `run --resume`, a `final-only`, a `conc-sweep`, or the sweep a
session runs after its CLOSE. `run --resume` and `final-only` return it too when a process the session recorded is
still running on this machine. stderr names the lock file or the processes. Stop that run or wait for it to end,
then start the command again.

A lock file outlives a holder that was killed, so exit 3 does not prove that something is still running: the file
holds the pid of the process that took it, and when that process is gone, delete the file. A session that ran on a
machine that is gone records processes of another environment, which do not keep it busy.
