---
myst:
    html_meta:
        "description": "Run a multi-branch Hyperloom session with hyperloom-multibranch run: the environment it needs, its options grouped by what they control, and its exit codes."
        "keywords": "Hyperloom, multi-branch, MB, hyperloom-multibranch, run, RSI archive, runner cache, Recipe KB"
---
# Running a Hyperloom multi-branch session

`hyperloom-multibranch` (also `python -m hyperloom_multibranch`) is installed with Hyperloom. `run` starts one
session: PRELUDE, EXPLORE, FINAL and CLOSE; `run --resume SESSION_DIR` continues one that stopped before FINAL (see
[Resuming a stopped session](#resuming-a-stopped-session)). The other subcommands are `review` (see
[Review the agent map](multibranch-review-gate.md)), `final-only SESSION_DIR` (emergency FINAL and CLOSE over a
session that ended before FINAL) and `hosted run` (a session a host injects, measured in the grant's sandboxes or, when
its spec says `placement.measurement: local`, on the app container's own cards; see
[Run hosted multi-branch on a new cluster](hosted-multibranch-new-cluster.md)).

```bash
hyperloom-multibranch run --model /models/Llama-3-8B --framework vllm --tp 2 --conc 16 --isl 1024 --osl 512
```

Only `--model` is required: each workload option not given takes its default or is read from the checkpoint or the
machine's cards (see [Options of `run`](#options-of-run)), and the session logs one line naming every value and
whether it was passed, a default or detected. Environment variables such as `TP` or `FRAMEWORK` are not read.
The session directory is created under `USER_DATA_PATH` and its path is printed when it starts, followed by the
launch line a launcher reads (see [Launcher contract](#launcher-contract)).

## Starting a session with `hyperloom run`

`hyperloom run` starts the same session with the same options, with one default changed: **it opens one branch, where
`hyperloom-multibranch run` opens four.** The same command line therefore gives a different session under each
name; pass `--max-branches N` to either for the same one.

```bash
hyperloom run --model /models/Llama-3-8B --framework vllm --gpu-type mi355x \
  --workload inferencex --tp 2 --conc 16 --isl 1024 --osl 512 --precision fp8 --max-hours 6
```

- **One branch:** the only branch runs as many tests at once as fit at TP. A new branch opens only after it is
  stopped, so there is rarely a second branch to fork from or to repair. `--specialist-prompt` and
  `--autonomous-agent` each take a branch: more than one of them in total is a usage error unless `--max-branches`
  makes room.
- **Resume and finish:** `hyperloom run --resume SESSION_DIR` and `hyperloom final-only SESSION_DIR` are
  `hyperloom-multibranch run --resume` and `final-only`. Either name continues or finishes a session the other
  started, on the branch count its manifest holds.
- **The command behind it:** `hyperloom run`, `hyperloom final-only` and `hyperloom review` replace themselves with
  `python -m hyperloom_multibranch` on the running interpreter, so the process an operator started is the command's,
  help and error messages are `hyperloom-multibranch`'s, and no console script needs to be on `PATH` (a
  `pip install --target` workspace has its scripts in a `bin` no `PATH` names). `hyperloom run` adds
  `--max-branches 1` to the command line it hands over unless that line gives `--max-branches` or `--resume`, in any
  spelling `hyperloom-multibranch` reads as one of them (`--max-b 2`, `--res=DIR`); `final-only` and `review` are
  handed over as given.

`hyperloom optimize` is unchanged and is not a multi-branch session.

## Environment

Every command but `hosted run` and `review` first takes each variable its shell leaves unset from the checkout's
`.env` (`$REPO_ROOT/.env`, else the `.env` of the checkout or `pip install --target` workspace it runs from) and
from the kernel-agent env file `install.sh` wrote in this container, when there is one, by the rules
`hyperloom optimize` uses: the shell wins, a `.env` another account can write lends no credential, and a variable
outside the `.env` allow list is named on stderr and skipped (see
[Credential precedence](../reference/authentication.md#credential-precedence)). What these loaders report goes to
stderr; stdout carries the session directory alone. A test's runner on this machine starts from the environment the
command was launched with, plus the image's own variables (`SGLANG_*`, `AITER_*`, `HIP_*`, `HSA_*`, `ROCM*`,
`PYTORCH_*`, `TORCH*`, `TRITON_*`, `LD_LIBRARY_PATH`) and the Hugging Face cache variables: another server setting
that only `.env` names does not reach it, so export it in the shell.

The LLM credentials are then held to the rule `hyperloom optimize` holds them to (one provider's key never paired with
the other's endpoint, and at least one usable endpoint and key), and when the session's roles run on Claude, the
Anthropic gateway's model catalog must list the model they run on; a catalog that cannot be read refuses the session
too. Either failure exits 1 with the reason on stderr, before anything is created. `conc-sweep`, which calls no LLM,
checks neither.

Every variable below is checked before the session directory is created: a missing or malformed one fails the command
with no session directory left behind. A session on this machine's cards may by then have made the two directories it
takes where `HYPERLOOM_RSI_ARCHIVE` and `HYPERLOOM_RUNNER_CACHE` are unset, and they stay in the workspace.
Two steps run later, in the new session before PRELUDE: the read of
the session's card (from the machine, or the recording `HYPERLOOM_RUNNER_GPU_CARD` names with `--measurement
hosted`), which fails the command (exit 1) with the session directory left behind when the cards cannot be described
or are not one kind; and on a local session the publish of the inference_suite staging into the runner cache, which
fails it the same way when the staging cannot be fetched or built.

A session on this machine's cards logs, when it starts, the RSI archive and the runner cache it uses. The archive's
line says where it comes from: the variable, the workspace, or for a command over an existing session, that session's
record; the runner cache's says when the variable names it. A variable the loaders skipped counts as unset: a `.env`
another account can write lends neither of the two, so a session that names them only there takes the workspace's own
directories, where it used to be refused for want of an archive. The loaders name each skipped key on stderr; export
the variables in the shell there.

| Variable | Required | Meaning |
| --- | --- | --- |
| `HYPERLOOM_RSI_ARCHIVE` | with `--measurement hosted` | Writable directory the session reads its predecessors from and archives its search tree in. A directory named here that does not exist is refused. Hosted: no default. Local: `rsi-archive` in the workspace (`USER_DATA_PATH`) when unset, made when missing; then only the sessions of that workspace learn from each other, so name one directory for every workspace that should share what its sessions learn. A session records the archive it uses, and a `run --resume`, `final-only` or `conc-sweep` over it takes the recorded one when this is unset (see [Resuming a stopped session](#resuming-a-stopped-session)). |
| `HYPERLOOM_RUNNER_CACHE` | with `--measurement hosted` | This host's runner cache directory, which holds the inference_suite staging every test runs, and which must be writable. Hosted: an absolute path on storage the measurement sandboxes mount, no default. Local: `runner-cache` in the workspace when unset; made when missing, named or not, and the command fails naming the variable when it cannot be made or written. |
| `HYPERLOOM_RUNNER_GPU_CARD` | with `--measurement hosted` | A recording of `amd-smi static --json` on a node the measurement sandboxes run on, which the session takes its card from (see `--gpu-type` below and [Run hosted multi-branch on a new cluster](hosted-multibranch-new-cluster.md#app-host)). Read in the new session, as said above. A local session reads its own cards and ignores it. |
| `INFERENCE_SUITE_TOOL_CACHE` | no | The tool cache `install.sh` staged the pinned InferenceX client in, which every test runs. Default `inference-suite-tools` under the dependency cache. Without a staging there that verifies, the command fails, naming `python -m inference_suite stage --tool-cache <dir>`. |
| `KB_STORE_URL`, `KB_STORE_TOKEN` | no | The Recipe KB PRELUDE reads warm-start leads from and CLOSE writes the final recipe back to. Both set: the KB Store's. Neither set: the local Recipe KB in `multibranch` under `KNOWLEDGE_LOCAL_ROOT` (see below); with `--measurement hosted` or `hosted run`, no Recipe KB. Only one set is refused. Each leg of a session (`run`, `run --resume`, `final-only`) takes the Recipe KB its own environment names; `conc-sweep`, which runs no PRELUDE or CLOSE, reads no Recipe KB and neither variable. A leg given `--degraded-kb` has no Recipe KB and reads neither these nor `KNOWLEDGE_LOCAL_ROOT`. |
| `KNOWLEDGE_LOCAL_ROOT` | no | The local knowledge root ([knowledge base variables](../reference/environment-variables/env-vars-knowledge-base.md)); a session without `KB_STORE_*` reads and writes its local Recipe KB in its `multibranch` sub-directory. Not read by a hosted session or by `conc-sweep`. The command makes that directory when it is missing and fails naming the variable when it cannot be made or written. A session made with another directory, an empty one included, starts cold. Not read with `--degraded-kb`. See [Local Recipe KB](#local-recipe-kb). |
| `HYPERLOOM_KB_URL`, `HYPERLOOM_KB_TOKEN` | no | The Experience KB: the workspace's loopback service, whose URL and token `hyperloom-setup` writes into the workspace `.env`, where the session reads them. Set: the briefs and the learnings tool recall past sessions' tests and learnings from it, and CLOSE writes this session's there; what the service does not take waits in the spool beside its data. A loopback service that is not serving is started before the session and left serving after it; one serving with other settings is not restarted. A service that cannot start, or a URL without its token, logs a warning and the session runs without it. Unset: no Experience KB. |
| `HYPERLOOM_AGENTX_EARLY_STOP` | no | AgentX checkpoint mode: `shadow` (default here), `enforce` or `off`. Read once when the session starts and kept in `MB-manifest.json`, so a resumed session keeps it. Any other value is a usage error. |
| `GITHUB_TOKEN` | no | Not checked when the session starts. The GitHub token this process asks GitHub with when a specialist searches an upstream repository's pull requests. `GH_TOKEN` is read when it is unset. Without either the session runs, logs one WARNING when its toolbox is built and asks GitHub anonymously, which GitHub refuses once the address's small quota is spent. See [Upstream pull-request search](#upstream-pull-request-search). |

The long-context check is on by default and, when a test runs it, runs on its own server, reading a prompt set staged
in this host's runner cache (`HYPERLOOM_RUNNER_CACHE`). `HYPERLOOM_LONG_CONTEXT` names the set's key; `off` turns the
check off. Unset, it uses the session model's own set: the local measurement stages it when it is missing, `--measurement
hosted` runs the check only when it is already staged. A named set that is not staged refuses the measurement before
any test starts.

The AgentX checkpoint judges only explore tests of a session graded on `p50_interactivity`: each one's median
interactivity over the first 1800 s of profiling against the median its parent commit recorded, as single-lineage
does. In `shadow` the test runs to its end and its result carries the ruling (`agentx_checkpoint`: both medians, the
drop, and `trails`, whether `enforce` would have stopped it); `MB-report.md` says how many explores it judged, how many
it would have stopped and how those ended (KEEP, REGRESSED, FLAT, ...), and how many ran unjudged for want of a parent
median. In `enforce` a test that trails by more than 2% is stopped, never retried, and judged REGRESSED with the
refusal `checkpoint_trailed`; its gain covers the first 1800 s only and it records no value. The stop is charged to the candidate before any log
is read, so a node that slows down within those 1800 s, or a parent median taken on another node, can make a sound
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
session's root was committed on, naming both and, between two stacks, the facts that changed. `--measurement hosted` and
`hosted run` still need both variables. The
agent CLI the specialists run must be installed: `claude` on `PATH` or in `~/.local/bin`, where `install.sh`
puts it (only a shell that sourced the kernel-agent env file has that on `PATH`), and for `codex` the Codex SDK
(`openai-codex`). `--measurement hosted` also needs the grant variables its help lists
(see [Hosted run inputs](../reference/environment-variables/env-vars-hosted-inputs.md)).

The specialists run on `claude` or `codex`, whichever the credentials pick, unless `INFERENCE_OPTIMIZER_AGENT_BACKEND`
names one, as it does for `hyperloom optimize`. `INFERENCE_OPTIMIZER_AGENT_BACKEND=deepseek` runs them, and the
onboarding of an autonomous branch's agent, on the DeepSeek Harness: it needs the `deepseek` extra and the
`OPENAI_BASE_URL` / `OPENAI_API_KEY` gateway, runs the model `DSH_MODEL` names, and needs no `dsh` on `PATH`, since a
specialist's harness runtime is the one the extra installs. A harness specialist works as a `claude` one does: one
conversation across turns, woken with what arrives for its branch, resumed after a crash or an idle end from the
session log its runtime keeps in the branch's `session/.dsh`, with the session's tools as its MCP server and its token
spend priced at the harness model's rates. It runs with the harness's own sandbox off, in the sandbox its launch is
given, and without the harness tools that ask a person, install plugins or schedule reminders. Onboarding reads the
agent's checkout with file reading and search only: no shell at all, and no instructions or skills taken from the
checkout. The judge, the patch resolver, the fix critic and the playbook author of a harness session ask the same model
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

## Local Recipe KB

A session run on this machine without `KB_STORE_URL` and `KB_STORE_TOKEN` keeps its Recipe KB in the `multibranch`
sub-directory of the local knowledge root, `KNOWLEDGE_LOCAL_ROOT`. The command names it on standard error when it starts,
before the session's own log is opened (`Recipe KB: the local one in ...`). It answers what the KB Store would:
PRELUDE reads the champions of the session's identity and scope as warm-start leads and replays the best one's launch
config, patches and kernel files; CLOSE writes the final recipe and its files back when it beats the scope's champion
(`close.kb_write_back` in `session_breakdown.json` is `written`, `skipped` with `not_better_than_champion`, or
`failed`, as for the KB Store). The command makes the directory when it starts, if it is missing.

- It is not `hyperloom optimize`'s local Recipe KB: the two hold different records and neither reads the other's.
  Both live under one `KNOWLEDGE_LOCAL_ROOT`; the multi-branch records sit in its `multibranch` sub-directory.
- The layout is one directory per part of the canonical id
  (`multibranch/<scheme>/<model>/<hardware>/<framework>/<model type>/<architectures>/<framework version>/<precision>/`),
  holding the identity's sessions (knowledge, file manifest and files) and one champion file per scope
  (`champions/conc=64,isl=1024,kernel_optimizer=forge,osl=1024,tp=8.json`).
- Several sessions, and several accounts of one group, can share the directory: a write holds the identity's lock and
  replaces each file by rename, and a directory set up to be shared (`chmod 2775`) keeps what is written in it
  group-writable.
- Nothing expires. To retire an identity's records, for example after an image update whose champion no longer
  applies, remove its directory; to retire one scope's champion, remove its file under `champions/`.
- A comparison that must start cold, or must not be steered by another session's champion, runs each leg with
  `--degraded-kb`: no Recipe KB at all, as `hyperloom optimize --degraded-kb`. PRELUDE reads no warm-start leads,
  CLOSE writes nothing back (`close.kb_write_back` is `disabled`), and neither `KB_STORE_*` nor
  `KNOWLEDGE_LOCAL_ROOT` is read; the command logs `Recipe KB: disabled (--degraded-kb)` when it starts. Each leg
  takes its own: a `run --resume` or `final-only` without it has the Recipe KB its environment names (`final-only`
  runs CLOSE only). `conc-sweep` accepts the flag and reads no Recipe KB with or without it.
- Back it up as you would the KB Store's data: it is the only copy.

## Upstream pull-request search

A specialist of a session measured on this machine's cards (`--measurement local`) can search the pull requests of
its component's upstream repository (`upstream_pr_search`), to learn of a change upstream already has before it
writes one. The repositories are the ones the rule pack names: sgl-project/sglang,
vllm-project/vllm, ROCm/aiter, pytorch/pytorch, ggml-org/llama.cpp and ROCm/ATOM. The session's own process asks GitHub, with
the token in its environment.

The token is not in the environment of a specialist's CLI or of a measurement, and no result or error of the search
and no line the session logs about it carries it. A dev sandbox or an agent sandbox that runs without bubblewrap
starts from the session's environment, this token included. Where the session log says at its start that agents run
unconfined on this host, an agent runs as this account and can read what the account can. That is why the token must
be the one of step 1.

To give the session a token:

1. Create a token that can read public repositories and nothing else: a fine-grained personal access token with
   repository access "Public repositories" (read-only) and no permission added, or a classic token with no scope
   selected. Give it an expiry. Do not use the GitHub CLI's own token (`gh auth token`) or any token that reads a
   private repository.
2. Put it in the workspace `.env`, which git ignores, as `GITHUB_TOKEN=<token>`, on one line. Never commit it, and
   never write it into a command: a command line is readable by every account of the machine.
3. `hyperloom-multibranch` reads it from `.env` when the shell does not set it (see [Environment](#environment)). A
   `.env` another account can write lends no token, and the session names the variable it refused. Read the token
   into the shell there, without echo: `read -rs GITHUB_TOKEN && export GITHUB_TOKEN`.
4. Check it before a long run, in the shell that will start the session; the check reads `.env` as the session
   does. This prints `5000` with a token GitHub accepts and `60` with none, and ends in `HTTP Error 401` for one
   GitHub rejects; the token is in no command line and is not printed:

   ```bash
   python3 - <<'EOF'
   import json, os, urllib.request
   from hyperloom.common.preflight.preflight_env import load_dotenv
   load_dotenv()
   token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
   ask = urllib.request.Request(
       "https://api.github.com/rate_limit", headers={"Authorization": f"Bearer {token}"} if token else {}
   )
   print(json.load(urllib.request.urlopen(ask))["resources"]["core"]["limit"])
   EOF
   ```

   The session's log then says `upstream PR search asks GitHub with this host's token` when its toolbox is built.

With a token GitHub allows 30 searches a minute, for all the tokens of one account together; a search is one
request. A search looks for the agent's keywords, words or phrases, of which only the first six are used, and finds
the pull requests whose title, body or comments hold any one of them, open ones unless the agent names other states;
it does not look at the paths a pull request changes.
The search keeps up to `limit` candidates (10 by default, 20 at most), each with its number, title and URL, in the
job's result record, with how many pull requests matched in all (`matched_prs`) and how many of them the limit left
out (`not_shown`). The specialist is shown the job's summary: how many candidates were kept, of how many that matched
when the limit left some out ("10 of 266"), and the number and title of the first. A GitHub that cannot be reached,
a rejected token, a request the token is not allowed and a spent rate limit each fail the request with that reason,
never with an empty list; a spent rate limit says how long to wait, and a request the token is not allowed says that
asking again will not help.

Without a token the requests are anonymous: GitHub allows an address 10 searches a minute, which a shared
address has usually spent. A refused request then fails saying how long to wait and that the
host has no token. The session logs one WARNING when its toolbox is built. Everything else runs as before.

## Options of `run`

`hyperloom-multibranch run --help` has the full text of each option.

- **Workload:** `--model`, the one option `run` requires; `--framework` (default the one a base launch record given
  as `--reference-script` was resolved for, else the one whose package this machine holds; a machine holding none or
  several is a usage error asking for it), `--gpu-type`, `--workload` (`inferencex`, `agentx` or `scriptable`; default
  the record's, else `inferencex`, or `agentx` when `HYPERLOOM_AGENTX` is on; a `--framework` or `--workload` that
  contradicts the record is a usage error), `--tp` (default the TP the session's base launch resolves to on this
  machine's cards, as for `hyperloom optimize`: `--reference-script`'s, else the recipe's, else the default table's 1;
  a model no source serves, as an `agentx` one with no recipe, is refused before anything is created; 1 for
  `scriptable`) and `--ep` (default the base launch's when `--tp` is not given or `--reference-script` is, else 1),
  `--conc` (default 64 for `inferencex` and 1 for `scriptable`; an `agentx` workload must give it), `--precision`
  (default the precision the checkpoint's `config.json` names: its quantization method, else `torch_dtype` or `dtype`;
  a checkpoint whose config this machine cannot read, or that names none, is a usage error asking for it; one given
  that the checkpoint contradicts is kept, with a warning); `--isl`/`--osl` for `inferencex` only (default 1024
  each),
  `--agentx-duration-sec` (the trace window each test replays, the harness's default when not given) and
  `--agentx-objective` for `agentx` only; `--kernel-optimizer`;
  `--xdit-model-name` (the model's Hugging Face id, e.g. `black-forest-labs/FLUX.2-dev`) for `scriptable` only, which
  it requires. A `scriptable` workload runs `--framework xdit`'s shipped `xdit.sh`, graded on images per second with
  its image-quality gate against the BF16 reference image the baseline makes as the accuracy check; it needs
  `--framework xdit` given, takes `--conc 1` and refuses `--isl`/`--osl`, `--reference-script`, `--conc-sweep-concs`
  and `--autonomous-agent`;
  `--boot-budget-sec` (see **Boot budget** below);
  `--inferencex-commit SHA` to resolve the session's base launch from InferenceX at that commit instead of `main`
  (see [Base launch](../reference/inference-suite.md#base-launch)).
- **GPU type and card:** `--gpu-type` is the label the session files its results under (recipes and the Recipe KB),
  in any case; any name is accepted. Not given, it is the label of this machine's cards (`mi355x` for an AMD Instinct
  MI355X), and a machine whose cards cannot be described is a usage error asking for it; `--measurement hosted` must
  give it and `--tp`, and `--framework` where no `--reference-script` record names it. The facts come from the card itself: when
  the session starts it reads the cards it measures on (`amd-smi`, else `rocm-smi`, else torch; in a hosted session,
  the recording `HYPERLOOM_RUNNER_GPU_CARD` names) and every test's base launch, roofline and measurement sheet follow
  that card's arch, compute units, memory and clocks. Cards of more than one kind, or cards no probe describes, refuse the
  session before PRELUDE (exit 1), naming each kind. A `--gpu-type` other than the card's own label (`mi355x` for an
  AMD Instinct MI355X) is kept and logged as a warning that names both.
- **Declared GPU settings:** `--gpu-power-cap-w`, `--gpu-perf-level`, `--gpu-sclk-max-mhz`,
  `--compute-partition-mode`, `--node-power-management`, `--node-power-limit-w` and `--allow-shared-npm-node` say
  what the session's cards run at; every test is held to them and nothing sets them (see
  [Declared GPU settings](#declared-gpu-settings)).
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
- **Base launch:** `--reference-script FILE`, a shell launch script or a base launch record frozen elsewhere, as for
  `hyperloom optimize`; the session freezes it as its base, a record without reading any recipe source. Without it
  the base comes from the recipe sources. Every component agent is served the frozen base unless `--agent-launch`
  gives a launch file. To start from a combo an enablement repaired, give the record it wrote,
  `<session>/reports/enablement/handover/base_launch.json`, in the environment the enablement ran in; an enablement
  whose repair runs on a provisioned runtime or an overlay writes none. When that
  record names something as `unexpressed` (patches, installed files or setup commands the enablement left in place),
  the session's recipes name it too, and CLOSE writes none back to the Recipe KB (`incomplete_recipe`).
- **Limits:** `--max-hours` (default 2, 0 for none), `--max-gpu-hours` and `--max-llm-usd` (0 for none),
  `--max-branches` (default 4; 1 under `hyperloom run`). A negative or non-finite limit is a usage error.
- **Concurrency:** `--max-parallel-tests` (default: as many as fit at TP), `--max-k-per-branch` (default:
  `--max-parallel-tests`; the tests a specialist's branch runs at once when it opens, which the judge then lowers and
  raises branch by branch; the integration branch's K is bounded by `--max-parallel-tests`),
  `--dev-leases`, `--judge-interval-sec` (default 600, must be positive), `--measurement local|hosted`.
- **Concurrency sweep:** `--[no-]enable-conc-sweep` (on by default), `--conc-sweep-concs C1,C2,...` and
  `--conc-sweep-parallel N` (see [Concurrency sweep after CLOSE](#concurrency-sweep-after-close)).
- **Directions:** `--specialist-prompt FILE` and `--reference NAME=DIR`, each repeatable.
- **Third-party agents:** `--autonomous-agent SOURCE` (repeatable; a URL carrying credentials is refused),
  `--agent-directions`, `--agent-dossier-minutes`, `--agent-share-minutes`, `--agent-pack`, `--agent-launch`,
  `--agent-port`, `--stop-after-map`, `--agent-dossier`, `--no-review-gate`; for GEAK see
  [GEAK on an autonomous branch](#geak-on-an-autonomous-branch).
  Each agent measures with the gate's own client: on `agentx`, the gate's replay run by
  `python -m inference_suite run` against the agent's server, so an agent needs no bench variables in its launch.
  Its spec names where that client's result holds the session's metric (`metric_file` and the dotted `metric_field`:
  on `agentx`, `report.json` and for example `agentx.throughput.total_tokens_per_second`; on `inferencex`,
  `inferencex_result.json` and `output_throughput`), and on `agentx` the trace window each test replays
  (`workload.duration_s`), which the onboarding hands the agent as its workload's length.
  A component agent is a source whose checkout an adapter recognises. An adapter is a package of its own, installed
  beside Hyperloom and declared under the entry-point group `hyperloom_multibranch.component_agents`; Hyperloom ships
  none. With none installed, every source is onboarded by a model, and the map, pack, launch and dossier options have
  no agent to act on.
- **Scheduling playbook:** `--playbook auto|champion|challenger` (default `auto`).
- **Recipe KB:** `--degraded-kb` runs the session with no Recipe KB, whatever `KB_STORE_*` and `KNOWLEDGE_LOCAL_ROOT`
  say (see [Local Recipe KB](#local-recipe-kb)); `run --resume` and `final-only` take it too, each leg its own, and
  `conc-sweep` accepts it, reading no Recipe KB either way. With `--measurement hosted` it means the same.

## GEAK on an autonomous branch

[GEAK](../components/geak.md) runs in a multi-branch session only as a third-party agent:
`--autonomous-agent https://github.com/AMD-AGI/GEAK` (`URL@ref` for a ref, or a local checkout) opens one branch
whose agent is GEAK's end-to-end workflow. The scheduler never opens a GEAK branch of its own accord, and there is no
other GEAK switch for a session.

- **How it runs:** MB recognises a GEAK checkout by its `interface/run_e2e.py`, whose `SCHEMA_VERSION` must declare
  the result schema 2. The onboarding model writes GEAK's handoff for the branch's spec, and the install; MB writes
  that handoff to `hyperloom-mb/geak-handoff.json` in the checkout, with `accepted_flags` and `accepted_env` set to the
  launch the gate serves the branch's start commit with, `exp_root` set to `hyperloom-mb/geak` in the checkout, and
  any `baseline_env_spec`, `launch_recipe`, `max_model_len` or `mem_fraction` left out: the first two lay a launch of
  their own under that seed, and GEAK folds the other two into it as flags. It runs
  `python3 interface/run_e2e.py hyperloom-mb/geak-handoff.json hyperloom-mb/geak-result.json --timeout-s SECONDS`,
  `SECONDS` being the time left, when GEAK starts (a restart after a crash included), to the agent's deadline: the
  branch's EXPLORE end less the margin the import of its last keep needs to be measured and judged in EXPLORE, or the
  EXPLORE end itself when the branch starts inside that margin. It is at least 1, as GEAK reads 0 or less as no budget
  and runs for its own default of 12 hours, and at most 20 days, as GEAK's timers fire at once past about 24.8 days.
  Each new `accepted_config` in `geak-result.json` is a keep: GEAK writes the result when its run ends, and may write
  it up to twice more to add its knowledge-base receipts, which is the same keep. The `accepted_config` (`flags`, and
  `env_map`) of a result of GEAK's own workflow return (`result_source` `workflow_return`) is read as GEAK's whole
  launch, which grows from that seed, so only what it changes of the served launch is imported; a variable GEAK could
  not split, which its `env_unparsed` lists, keeps the value it was served. A checkout whose `run_e2e.py` declares
  another schema, or none, is onboarded by the model alone, as any other source, with a WARNING naming what it
  declares.
- **Concurrency:** the agent's branch is one of `--max-branches`. With two or more slots GEAK runs while the
  specialists fill the others; with `--max-branches 1` only GEAK runs.
- **Prerequisites:** at least twice `--tp` GPUs on the host, as GEAK's sandbox leases `--tp` cards for its own
  servers and the gate measures each import on another `--tp`; the onboarding CLI (`claude`, see
  [Environment](#environment)); and the gateway credentials GEAK's own Claude runs need (`ANTHROPIC_*`), with
  `GEAK_CLAUDE_MODEL` naming a model the gateway serves, since GEAK's default may not be one. These are forwarded into
  the agent's sandbox.
- **What is imported:** GEAK writes its result once, when its run ends, so its run is one keep. The import carries
  the server arguments and environment GEAK accepted, the kernel tables that environment loads from GEAK's own files
  (`AITER_CONFIG_*`, `PYTORCH_TUNABLEOP_FILENAME`), and any change GEAK left in the branch's worktree to the
  framework or to aiter. GEAK tunes aiter's tables in place, in the aiter its processes import. On a vLLM image that
  is the worktree's, so the tables go in as an aiter patch. On an SGLang image it is the image's installed aiter
  (`/sgl-workspace/aiter`), outside the worktree: for each `AITER_CONFIG_*` variable that neither GEAK's keep nor
  the launch it was served sets (the session's base launch and the branch's start commit, its tables included), the
  rows GEAK added to the tables aiter then reads for it go in as a kernel table of their own, read over the image's
  default tables as at the session's start. A variable that launch sets is left out, as GEAK's servers read the table
  it names, not the image's. Any other variable GEAK accepted whose value names a path in its checkout or the
  branch's worktree (as `GEAK_A8W8_BS_TUNED_JSON`, which GEAK's agent set for a file it wrote in one run) is not
  imported, since a recipe does not carry that file and a test runs where it is not: the branch keeps the value its
  head has, if any, and the branch log names each one.
- **A run cut by its time budget:** GEAK then writes its result with status `timeout`, salvaged from its run directory
  when its own recovery finds an accepted result there. Of a salvaged result (any `result_source` but
  `workflow_return`, which the branch log's import line names) only the kernel tables its `env_map` loads, other than
  one at the value GEAK was served, are imported, as additions, with the launch GEAK was started with: its
  `accepted_config` holds what the recovery could find, often only what tuning added, which read as a whole launch
  would remove every served flag. What GEAK left in its worktree and in the image's aiter tables goes in with it. A
  `timeout` result with nothing salvaged holds no `accepted_config`; GEAK exits 0 with it, and those trees are taken
  as its last keep, on the launch it was started with, the branch log naming the file. An `error` result makes GEAK
  exit 1, a crash of the branch's agent, which is restarted as any agent's crash is.

## Declared GPU settings

A session can be told what its cards and their node run at, with the options `hyperloom optimize` takes for it (see
[GPU power: measured and asserted](../conceptual/optimization-loop.md#gpu-power-measured-and-asserted) and
[Compute partitioning](../reference/environment-variables/env-vars-compute-partitioning.md)). Each option is an
assertion: a session sets none of them and takes no `--apply-gpu-power-settings`. Set the cards with `amd-smi set`,
and Node Power Management on the BMC, before the run.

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
  the candidate's: the test is tried again, up to three times, and where the tests run in a grant's sandboxes the
  node is reported and the next attempt avoids it.
- **Which cards:** the ones the test's visible-device mask (`ROCR_VISIBLE_DEVICES`) names. A mask numbers the cards
  as ROCm does, which is not always the order `amd-smi` lists them in, so the runner finds them through
  `amd-smi list` and names each card, in its messages and in what it records, by its `amd-smi` index. A test with no
  mask is held to every card `amd-smi` lists.
- **A session measured on this machine** holds all of its cards to the declaration the same way when the command
  starts, before `run` creates the session directory and before `run --resume`, `final-only` or `conc-sweep` change
  anything in theirs: where a card differs the command exits 1, naming what differs, since every test would fail on
  the same cards. With `--measurement hosted` the session starts where it has no cards to read, so only its tests
  are held to the declaration.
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
  under the GPU type with the mode (`mi355x_cpx`, as `hyperloom optimize` does), and its Experiences and learnings
  carry `compute_partition_mode` and `partitions`. What a session recalls from the Experience KB that was recorded
  on cards in another mode is marked `compute_partition_mode differ`: such an Experience is a lead to re-verify,
  never a prior, and such a learning was not learnt under the session's conditions. Whole cards are one mode,
  whether a record names SPX or no mode at all. With SPX or no mode declared, everything is filed as before.

## Resuming a stopped session

`hyperloom-multibranch run --resume SESSION_DIR` continues a session that stopped before FINAL (signal, kill, crash,
lost machine) with EXPLORE, FINAL and CLOSE, on the settings its manifest holds. It runs no PRELUDE. The baseline,
the profile and the root commit are the ones the first PRELUDE recorded.

- **What it continues:** the earlier run's unfinished tests are withdrawn and the branches it left open are stopped.
  The roster and the integration branch open again (a `reopen` lineage event), and EXPLORE opens new branches, new
  ids and worktrees, on the integration head. Specialist and agent branches alike start fresh.
- **Claw session:** a session started with `CLAW_SESSION_ID` records it as the top-level `claw_session_id` of
  `MB-manifest.json` (`null` without it), so a collector of running sessions can tell whose a directory is before
  CLOSE writes `session_breakdown.json`. The id follows the leg that runs: a `run --resume` or a `final-only` given
  `CLAW_SESSION_ID` writes that id to the manifest and the breakdown, as the LLM attribution header carries it, and
  logs the old and the new id when it changes; a leg given none keeps the recorded id. The manifest is the one record
  of the id: the toolbox's `state.json` and `retest_view.json` do not carry it.
- **Deadline:** the session's deadline moves by its downtime, the time between the last decision the earlier run
  recorded and the resume, and by `--extend-hours N` when it is given: N more hours, a positive number. The new
  deadline is written to the manifest and recorded as a `resume` phase in `MB-decisions.jsonl` with `ended`,
  `downtime_seconds`, `extended_seconds` (0 without `--extend-hours`) and `deadline`. A later resume starts from the
  deadline the manifest then holds, so the hours of several resumes add up. `settings.max_hours` in the manifest
  stays what the session was started with: the frontier policy and the budget the RSI archive records still follow
  it, and the time the session has is `deadline` less `started_at`. GPU hours and LLM dollars are not given back: the
  session reads what it spent, before the stop included, from its blackboard, and `--extend-hours` extends neither
  `--max-gpu-hours` nor `--max-llm-usd`.
- **Time left:** the resume logs one line with the deadline it had, the downtime and the extension that moved it, the
  new deadline and the time that leaves. Without `--extend-hours` a resume has only what the session had left when it
  stopped, and a WARNING says what that costs: with no more than FINAL keeps for its validation (the longest root
  test and the CLOSE grace) the leg has no EXPLORE and goes straight to FINAL, and once the deadline has passed, as
  for a session that ended `time_exhausted` before FINAL, the leg ends at once as `time_exhausted` again with no
  FINAL. Give `--extend-hours`, or finish the session with `final-only`. The resumed leg starts on the integration
  head with fresh branches, so the hours buy new exploration, not a continuation of the branches that were open.
- **Hosted:** a session measured in a grant's sandboxes is resumed by a restart of its hosted run, not by
  `run --resume`. Its budget counts from the original start, for `--max-hours` as for `--max-gpu-hours`: the deadline
  stays the one the first start set and the `resume` phase records it with the downtime. Such a resume is refused when
  the session recorded no baseline, was to stop once its map was made, already spent the GPU hours EXPLORE has under
  `--max-gpu-hours`, or is past that deadline; the restart then finishes it with `final-only`. It is refused too,
  with one warning naming the field, when the baseline was measured on another image, base launch or runner template
  card count than the restart would measure on, as recorded in
  `MB-toolbox/baseline-environment.json` when the first baseline test was accepted. The application's node and account
  are not compared: a reschedule changes them by design, and the tests run in the grant. The restart ends the
  measurement sandboxes the earlier start left running in the grant before it measures anything, and EXPLORE ends by
  the grant's cap as in a started session. A session file this account may not read finishes the session too.
- **Knowledge steps:** a CLOSE of a session whose search tree the RSI archive already holds runs none of the knowledge
  steps: no RSI archive, playbook proposal or lesson curation. Each is reported `skipped` with the reason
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
  already chose in FINAL, failed in PRELUDE or recorded no baseline, was
  measured in a grant's sandboxes (`--measurement hosted`), was to stop once its map was made, or already spent the GPU
  hours EXPLORE has under `--max-gpu-hours` (all of it less FINAL's share), which would send it straight to FINAL;
  `--extend-hours` is given to a session started with `--max-hours 0`, which has no time limit to extend, is not a
  positive number, or is given without `--resume`; or any `run` option other than `--extend-hours`, `-v`,
  `--launch-info-file` and `--degraded-kb` is given beside `--resume`.
- **Busy (exit 3, nothing changed):** the session is still running, or another run over it holds its lock; see
  [Launcher contract](#launcher-contract).

A session that cannot be resumed but stopped before FINAL can still be finished with `final-only SESSION_DIR`, by the
tree that wrote it.

## Concurrency sweep after CLOSE

`run` (on by default; `--no-enable-conc-sweep`, hosted `multibranch.conc_sweep: false`, turns it off) sweeps the closed session's root and the commit
FINAL chose once CLOSE has run, apart from `--max-hours` and `--max-gpu-hours`; `conc-sweep SESSION_DIR` runs the same
sweep by hand, measured on this machine, and takes `--conc-sweep-concs` and `--conc-sweep-parallel` in place of the
session's own. The commit FINAL chose is swept only when it is not the root and its reproduction gained over the
baseline; when FINAL chose the root, chose nothing or chose a commit that did not gain, the root alone is swept, and
the summary's `optimized` arm reads `{"commit": null, "points": [], "skip_reason": "no_optimization"}` with an
empty `comparison`. A session that closed with no FINAL (no baseline) is not swept (`skipped`, `no_optimization`).
The points are `--conc-sweep-concs C1,C2,...` when given (hosted: `multibranch.conc_sweep_concs`), else every
concurrency the InferenceX recipe of the frozen base publishes for the workload, with `--conc` among them; a
`--reference-script` base needs them given. Each point is seeded with the recipe's own launch at its concurrency
(the nearest higher one the recipe publishes, else its highest), under what the commit changes of the session's
launch, its request cap
included even below its concurrency, as InferenceX measures it. The tests run a concurrency's baseline and commit point together (where both arms run), `--conc-sweep-parallel N` of them at
once (hosted: `multibranch.conc_sweep_parallel`; 2 by default, 1 for one at a time), within `--max-parallel-tests`.
An AgentX point is a test of its own; an InferenceX arm is one sweep test over the points that launch alike, whose
timeout scales with them. The tests are session measurements of the commits as they are: no accuracy and no checks.

The sweep logs its estimated length (each point priced as the session's longest root test) and, hosted, how long it
has: a point that would end past the grant's tests' end is not started and reads `skipped_budget`. It writes
`MB-reports/conc_sweep_summary.json`, `conc_sweep_raw.csv` and `conc_sweep_curve.png`, the summary after every test,
with `status` `succeeded`, `partial`, `failed`, `skipped` or `cancelled` (a stop signal; the measured points stay;
a root-only sweep is judged on its baseline points), and
carries the summary each time as `conc_sweep_summary` in `MB-reports/session_breakdown.json`; its header adds the image the tests ran (`run_image`) beside the base's. A base frozen before it recorded its per-concurrency
launches is skipped (`no_source_launches`) until they are backfilled (see the single-lineage
[optimize guide](optimize.md#sweep-concurrency-after-the-session)). A
later run measures only the points not yet measured, and a hosted restart of a session that closed before its sweep
finished sweeps it again before it writes `exit.json`.

A hosted run sweeps a closed session with a campaign spec of `flow: "conc_sweep"`: `conc_sweep.session_dir` names the
session (an absolute path that resolves below the run's `USER_DATA_PATH`, read and written as the directory it resolves
to; the report is written back into it), `conc_sweep.concs` its points in place of the recipe's and
`conc_sweep.parallel` its tests at once. `hardware.tp`, `hardware.gpu_type` and `framework.name` must be the
session's; `placement.measurement` says where the tests run, as for flow `multibranch`. The run optimizes nothing and
ends `final: true` however the sweep ends, with `stop_reason` `conc_sweep_<status>` (`conc_sweep_skipped:<reason>` for
a skipped sweep); a frozen base that no longer loads ends it `final: true` too. To finish a `partial` or `cancelled`
sweep, start another such run on the same session, which measures only the points not yet measured; a restart of the
same run takes over the lock its earlier start left in the session. The runner source is cloned per commit
(`MB-runner-source/<sha>`), so a run of newer code than the session's measures with its own.

## Launcher contract

A launcher that starts a session detached (`setsid nohup ... &`) is not its parent. `run`, `run --resume`,
`final-only` and `conc-sweep` tell it which process serves which session, with the keys `hyperloom optimize` uses
(see [Launcher contract](../reference/operations.md#launcher-contract) in the operations reference).

### Launch line

stdout carries the session directory on a line of its own, then one line

```text
HYPERLOOM_LAUNCH event=launch pid=... session_dir=... session_id=... run_log=... manifest=... gpu_type=... framework=... model=...
```

with shell-quoted values. `--launch-info-file PATH` writes the same keys to `PATH` as JSON, creates its parent
directory and adds a stdout line `Launch info file: PATH`. `hosted run` takes no options, so it prints the launch
line only, once for each session it runs: a restart that closes an earlier session before starting a new one prints
two.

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

Exit 3 is what `run --resume`, `final-only` and `conc-sweep` return, having changed nothing, when another run holds
the session's lock file `MB-final-only.lock`: a `run --resume`, a `final-only`, a `conc-sweep`, or the sweep a
session runs after its CLOSE. `run --resume` and `final-only` return it too when a process the session recorded is
still running on this machine. stderr names the lock file or the processes. Stop that run or wait for it to end,
then start the command again.

A lock file outlives a holder that was killed, so exit 3 does not prove that something is still running: the file
holds the pid of the process that took it, and when that process is gone, delete the file. A session that ran on a
machine that is gone records processes of another environment, which do not keep it busy.
