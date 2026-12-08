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
session that ended before FINAL), `rebuild-reports --session-dir SESSION_DIR` (the breakdown and the report of a
session killed before CLOSE ended, rebuilt without a GPU; see
[Rebuilding the reports of a killed session](#rebuilding-the-reports-of-a-killed-session)) and `hosted run` (a session a host injects, measured in the grant's sandboxes or, when
its spec says `placement.measurement: local`, on the app container's own cards; see
[Run hosted multi-branch on a new cluster](hosted-multibranch-new-cluster.md)).

```bash
export HYPERLOOM_RSI_ARCHIVE=/mnt/shared/hyperloom/rsi-archive
hyperloom-multibranch run --model /models/Llama-3-8B --framework vllm --gpu-type mi355x \
  --workload inferencex --tp 2 --conc 16 --isl 1024 --osl 512 --precision fp8 --max-hours 6
```

The session directory is created under `USER_DATA_PATH` and its path is printed when it starts, followed by the
launch line a launcher reads (see [Launcher contract](#launcher-contract)).

## Environment

Every variable below is checked before anything is created: a missing or malformed one fails the command with no
session directory left behind. Two steps run later, in the new session before PRELUDE: the read of
the session's card (from the machine, or the recording `HYPERLOOM_RUNNER_GPU_CARD` names with `--measurement
hosted`), which fails the command (exit 1) with the session directory left behind when the cards cannot be described
or are not one kind; and on a local session the publish of the inference_suite staging into the runner cache, which
fails it the same way when that directory cannot be written.

| Variable | Required | Meaning |
| --- | --- | --- |
| `HYPERLOOM_RSI_ARCHIVE` | yes | Writable shared directory the session reads its predecessors from and archives its search tree in. No default. |
| `HYPERLOOM_RUNNER_CACHE` | with `--measurement hosted` | This host's runner cache directory, which holds the inference_suite staging every test runs. Hosted: an absolute path on storage the measurement sandboxes mount, no default. Local: `/runner-cache` when unset, and it must be writable. |
| `HYPERLOOM_RUNNER_GPU_CARD` | with `--measurement hosted` | A recording of `amd-smi static --json` on a node the measurement sandboxes run on, which the session takes its card from (see `--gpu-type` below and [Run hosted multi-branch on a new cluster](hosted-multibranch-new-cluster.md#app-host)). Read in the new session, as said above. A local session reads its own cards and ignores it. |
| `INFERENCE_SUITE_TOOL_CACHE` | no | The tool cache `install.sh` staged the pinned InferenceX client in, which every test runs. Default `inference-suite-tools` under the dependency cache. Without a staging there that verifies, the command fails, naming `python -m inference_suite stage --tool-cache <dir>`. |
| `KB_STORE_URL`, `KB_STORE_TOKEN` | no | Both set: PRELUDE reads warm-start leads from the Recipe KB and CLOSE writes the final recipe back. Neither set: no Recipe KB. Only one set is refused. |
| `HYPERLOOM_KB_URL`, `HYPERLOOM_KB_TOKEN` | no | The Experience KB: the workspace's loopback service, whose URL and token `hyperloom-setup` writes into the workspace `.env`. Export them as the other variables here: `hyperloom-multibranch` reads no `.env`. Set: the briefs and the learnings tool recall past sessions' tests and learnings from it, and CLOSE writes this session's there; what the service does not take waits in the spool beside its data. A loopback service that is not serving is started before the session and left serving after it; one serving with other settings is not restarted. A service that cannot start, or a URL without its token, logs a warning and the session runs without it. Unset: no Experience KB. |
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

`HYPERLOOM_ACTIVE_IMAGE_REF` and `HYPERLOOM_ACTIVE_IMAGE_DIGEST` must name the image the session runs on, and the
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

## Upstream pull-request search

A specialist of a session measured on this machine's cards (`--measurement local`) can search the pull requests of
its component's upstream repository (`upstream_pr_search`), to learn of a change upstream already has before it
writes one. The repositories are the ones the rule pack names: sgl-project/sglang,
vllm-project/vllm, ROCm/aiter, pytorch/pytorch and ggml-org/llama.cpp. The session's own process asks GitHub, with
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
3. `hyperloom-multibranch` reads its process environment, not `.env`. Load `.env` into the shell that starts the
   session:

   ```bash
   export REPO_ROOT="${REPO_ROOT:-$(pwd -P)}"
   INSTALL_SH="$REPO_ROOT/hyperloom/inference_optimizer/assets/install.sh"
   [ -f "$INSTALL_SH" ] || INSTALL_SH="$REPO_ROOT/src/hyperloom/inference_optimizer/assets/install.sh"
   . "${INSTALL_SH%/*}/runtime_env.sh"
   load_dotenv_no_clobber
   ```

   A `.env` another account can write lends no token, and the loader names the variable it refused. Read the token
   into the shell there, without echo: `read -rs GITHUB_TOKEN && export GITHUB_TOKEN`.
4. Check it before a long run, in the shell that will start the session. This prints `5000` with a token GitHub
   accepts and `60` with none, and ends in `HTTP Error 401` for one GitHub rejects; the token is in no command line
   and is not printed:

   ```bash
   python3 - <<'EOF'
   import json, os, urllib.request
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

- **Workload:** `--model`, `--framework`, `--gpu-type`, `--workload` (`inferencex`, `agentx` or `scriptable`), `--tp`,
  `--ep` (expert-parallel size, default 1), `--conc`, `--precision`; `--isl`/`--osl` for `inferencex` only,
  `--agentx-duration-sec` (the trace window each test replays, the harness's default when not given) and
  `--agentx-objective` for `agentx` only; `--kernel-optimizer`;
  `--xdit-model-name` (the model's Hugging Face id, e.g. `black-forest-labs/FLUX.2-dev`) for `scriptable` only, which
  it requires. A `scriptable` workload runs `--framework xdit`'s shipped `xdit.sh`, graded on images per second with
  its image-quality gate against the BF16 reference image the baseline makes as the accuracy check; it takes
  `--conc 1` and refuses `--isl`/`--osl`, `--reference-script`, `--conc-sweep-concs` and `--autonomous-agent`;
  `--boot-budget-sec` (see **Boot budget** below);
  `--inferencex-commit SHA` to resolve the session's base launch from InferenceX at that commit instead of `main`
  (see [Base launch](../reference/inference-suite.md#base-launch)).
- **GPU type and card:** `--gpu-type` is the label the session files its results under (recipes and the Recipe KB),
  in any case; any name is accepted. The facts come from the card itself: when
  the session starts it reads the cards it measures on (`amd-smi`, else `rocm-smi`, else torch; in a hosted session,
  the recording `HYPERLOOM_RUNNER_GPU_CARD` names) and every test's base launch, roofline and measurement sheet follow
  that card's arch, compute units, memory and clocks. Cards of more than one kind, or cards no probe describes, refuse the
  session before PRELUDE (exit 1), naming each kind. A `--gpu-type` other than the card's own label (`mi355x` for an
  AMD Instinct MI355X) is kept and logged as a warning that names both.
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
  gives a launch file.
- **Limits:** `--max-hours` (default 2, 0 for none), `--max-gpu-hours` and `--max-llm-usd` (0 for none),
  `--max-branches` (default 4). A negative or non-finite limit is a usage error.
- **Concurrency:** `--max-parallel-tests` (default: as many as fit at TP), `--max-k-per-branch` (default:
  `--max-parallel-tests`; the tests a specialist's branch runs at once when it opens, which the judge then lowers and
  raises branch by branch; the integration branch's K is bounded by `--max-parallel-tests`),
  `--dev-leases`, `--judge-interval-sec` (default 600, must be positive), `--measurement local|hosted`.
- **Concurrency sweep:** `--[no-]enable-conc-sweep` (on by default), `--conc-sweep-concs C1,C2,...` and
  `--conc-sweep-parallel N` (see [Concurrency sweep after CLOSE](#concurrency-sweep-after-close)).
- **Directions:** `--specialist-prompt FILE` and `--reference NAME=DIR`, each repeatable.
- **Third-party agents:** `--autonomous-agent SOURCE` (repeatable; a URL carrying credentials is refused),
  `--agent-directions`, `--agent-dossier-minutes`, `--agent-share-minutes`, `--agent-pack`, `--agent-launch`,
  `--agent-port`, `--stop-after-map`, `--agent-dossier`, `--no-review-gate`.
  Each agent measures with the gate's own client: on `agentx`, the gate's replay run by
  `python -m inference_suite run` against the agent's server, so an agent needs no bench variables in its launch.
  A component agent is a source whose checkout an adapter recognises. An adapter is a package of its own, installed
  beside Hyperloom and declared under the entry-point group `hyperloom_multibranch.component_agents`; Hyperloom ships
  none. With none installed, every source is onboarded by a model, and the map, pack, launch and dossier options have
  no agent to act on.
- **Scheduling playbook:** `--playbook auto|champion|challenger` (default `auto`).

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
  recorded and the resume. The new deadline is written to the manifest and recorded as a `resume` phase in
  `MB-decisions.jsonl` with `ended`, `downtime_seconds` and `deadline`. GPU hours are not given back: the session
  reads what it spent, before the stop included, from its blackboard.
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
- **The report of a stopped session:** CLOSE writes `MB-reports/MB-report.json` and `MB-report.md` twice. The first
  is written as soon as the orderly stop ended and before any export: it has the stop reason, the error, FINAL's
  choice and what outlived the stop, with `exports_status` `pending` and `exports` `null`. The second replaces it when
  the exports ended, with `exports_status` `finished`, or `failed` when an export raised, overran the hard stop or was
  cut short by a second stop signal (`exports` is then `null` too). A session killed while it exported, as when a host
  allows less time between its stop signal and its kill than the exports take, therefore leaves the `pending` report
  and no `session_breakdown.json`; one killed before its stop ended leaves no report. A `pending` report says why the
  session stopped, not that it closed: `run --resume`, `final-only` and a hosted restart carry such a session on for
  the stop reason it records, where a session with no report is carried on as `killed`, and run FINAL again even
  where the report records a choice, as nothing exported that choice. A hosted session stopped before its baseline
  that left a report, `pending` included, is not started again: the run ends with exit code 1 and that stop reason.
  The earlier report stays in the directory while a resume or a `final-only` runs, until that leg's own CLOSE
  replaces it, so a reader that finds a report must also check that the session is not running (`MB-pids.jsonl`)
  before it takes the session to be over.
- **Refusals (exit 2, nothing changed):** `SESSION_DIR` is not a directory or holds no session that ran; the session
  was written by another tree than this one (the package version and commit `MB-manifest.json` records),
  already chose in FINAL and closed (its report is not `pending`), failed in PRELUDE or recorded no baseline, was
  measured in a grant's sandboxes (`--measurement hosted`), was to stop once its map was made, or already spent the GPU
  hours EXPLORE has under `--max-gpu-hours` (all of it less FINAL's share), which would send it straight to FINAL; or
  any `run` option other than `-v` and `--launch-info-file` is given beside `--resume`.
- **Busy (exit 3, nothing changed):** the session is still running, or another run over it holds its lock; see
  [Launcher contract](#launcher-contract).

A session that cannot be resumed but stopped before FINAL can still be finished with `final-only SESSION_DIR`, by the
tree that wrote it.

## The launch script of the final choice

When FINAL chose a commit, CLOSE writes its launch as a shell script, `MB-final/launch.sh`, before the Recipe KB
write-back and the exports after it. `MB-report.json` records it as `exports.launch_script` (`status`, `reason`, `path`,
`reference_caveat`) and `MB-report.md` as the `Launch script:` line. The step never stops CLOSE: `status` is
`finished` with the `path`, `skipped` when FINAL chose nothing or never ran, or `failed` with the `reason` (the frozen
base cannot be read, the launch cannot be stated as a script, the file cannot be written). A CLOSE that writes no
script removes the one an earlier CLOSE of the session left, and a later CLOSE that writes one replaces it. The script
is written before the other exports, so a report whose `exports_status` is `failed` or `pending` may stand beside a
script it does not name.

The script runs the frozen base's entrypoint on the session's model, as a literal path, with the flags and exports of
the chosen commit at the session's `--conc`. The layers, lowest first: the base's own launch at that concurrency
(the source's launch there when it publishes one per concurrency), which holds whatever the session folded into its
base before it froze it; then what the commit's recipe changes of it, an option the recipe removes left out. FINAL
choosing the root gives the base's own launch. Its head names the session, the commit, the base, recipe and image
digests, and what the recipe holds that a script cannot: its patches, kernel artifacts and unexpressed changes, with
the line that the script alone does not rebuild the measured environment.

- **Run it** in the environment the session measured in: `bash MB-final/launch.sh`. It sets no address, port, served
  model name or GPU mask, which every round sets itself, so the server listens on its framework's default port on the
  GPUs the shell sees.
- **Start the next session from it:** pass it as `--reference-script` to `hyperloom-multibranch run` (or
  `hyperloom optimize`) for the same model, framework and TP; the session freezes the script's flags and exports as
  its base. The script states the base's TP and EP as flags, since a launch file is read for its topology, and exports
  none of the names a session fixes itself.
- **What it leaves out:** the recipe's patches and kernel artifacts; the base's golden acceptance layer, which only a
  `base_launch.json` carries, so the script of an AgentX session starts a server without the simulated acceptance the
  session measured under, and names that layer at its head; the engine seed a measurement pins and the flags and
  variables a test's harness adds; the value of a credential, written as a commented `# export NAME=` line to set in
  the environment; and the launches of the other concurrencies of a base whose source publishes one per concurrency.
- **`reference_caveat`:** a launch file reads one value after a flag and refuses a `$` in a flag's value, and a
  session freezes no base launch that sets a variable it or the runner owns (`TMPDIR`, `HOME`, a proxy or CA
  variable, a GPU mask) or one of the runner's own flags. A launch that holds any of these is still written and
  still runs as it stands; `reference_caveat` and a `Not a --reference-script as written` line at the script's head
  say what the next session would not freeze. Otherwise `reference_caveat` is empty and the head says a session of
  the same model, framework and topology takes the script.

## Rebuilding the reports of a killed session

A session killed before CLOSE ended leaves no `session_breakdown.json`, and one killed before its stop ended no
`MB-report.json` either, although its baseline, its tests and its branches are all on disk.
`rebuild-reports --session-dir SESSION_DIR` builds both from what the directory holds: the blackboard, read as an
observer, `MB-manifest.json`, the decision log, the merge log and the report, if there is one.

```bash
hyperloom-multibranch rebuild-reports --session-dir /mnt/shared/hyperloom/model/MB-20260101T000000Z-0a1b2c3d
hyperloom session breakdown --session-dir /mnt/shared/hyperloom/model/MB-20260101T000000Z-0a1b2c3d   # the same
```

It differs from `final-only`, which is still the way to finish such a session:

| | `final-only SESSION_DIR` | `rebuild-reports --session-dir SESSION_DIR` |
|---|---|---|
| Needs | the session's environment, its cards and the tree that wrote it | the directory; no GPU, no image or knowledge-base variable |
| Runs | FINAL's validation tests, then CLOSE and its exports | nothing: no toolbox, no test, no LLM call |
| Writes outside the directory | the Recipe KB write-back, the Experience KB, the RSI archive | nothing |
| Leaves the session | closed | as unclosed as it was |
| A session another tree wrote | refused | read, and the report names both builds |

- **What it writes.** By default `MB-reports/session_breakdown.json`, and for a session whose CLOSE did not end
  `MB-reports/MB-report.json` and `MB-report.md`, under the session's lock file. `--output FILE` writes the breakdown
  to `FILE` and nothing into the session directory; `--dry-run` writes nothing; `--print` also prints the breakdown.
  The command prints the file it wrote and a one-line summary.
- **The breakdown** is the document CLOSE builds, from the same builder, with these differences: `exported_at_utc` is
  when it was rebuilt; `close.kb_write_back` and every step of `close.knowledge` have status `skipped` and the reason
  `rebuilt offline from the session directory: the outcome of CLOSE's exports was not recorded`, which is how a reader tells a rebuilt
  breakdown from CLOSE's; `metadata.session.image` and `node_name` are `null`, as only the process that ran the
  session was given them (`claw_session_id` and `code_revision` come from the manifest). `conc_sweep_summary` is
  carried when the session's sweep left its summary.
- **The report** of a session that left none says `stop_reason: killed`, `final: null`, `exports_status: pending` and
  `exports: null`, which is what `final-only`, `run --resume` and a hosted restart already take such a session for,
  so they treat the directory as they did before the rebuild. A report CLOSE wrote before its exports (`pending`) keeps
  its stop reason, error, final choice and stop outcome. Either gains a `rebuilt` object, which only a rebuilt report
  has: `at`, `by` and `session_written_by` (the package version and commit of the rebuilding build and of the one
  that wrote the session), `breakdown`, `ending_source` (the record the ending was read from: `report`, or for a session that left no report
  `close_phase`, `session_stop` or `none`), `recorded` (the stop reason and the error, when the decision log holds
  the stop a session with no report had begun, else `null`) and
  `unreported_final_choice` (the candidate FINAL chose when the session was killed before any report recorded its
  checks, else `null`; `final` stays `null` because the concurrency sweep reads a choice with its checks, and
  `final-only` chooses again). Running the command again rebuilds the same report: one rebuilt for a session that
  left none is read from the decision log again. The report of a session whose CLOSE ended (`finished` or `failed`) is left as it is.
- **The launch script.** A rebuild writes no `MB-final/launch.sh` and removes none: the script is one of CLOSE's
  exports, and the rebuilt report's `exports` is `null`, so it names no `launch_script`. A session killed while
  CLOSE exported may hold the script CLOSE wrote first; it stays as CLOSE left it, beside a report that does not name
  it, and `final-only` writes it again when it finishes the session.
- **Refusals (exit 2, nothing written):** `SESSION_DIR` is not a directory or holds no `MB-manifest.json` that
  reads; its report or decision log does not say how it ended; and, when writing into the session directory, a
  process the session recorded still runs on this machine, its CLOSE ended and wrote a breakdown (which records a
  write-back and knowledge steps a rebuild would lose; use `--output`), or the session's lock file is held. Exit 1
  when the blackboard or the chosen commit's recipe cannot be read.
- **Limits.** Whether a session still runs is known only on the machine it runs on: on shared storage, rebuilding
  into the directory of a session that runs on another machine writes a `killed` report beside it, which its own
  CLOSE later replaces; use `--output` when unsure. The blackboard and the manifest are a session's own resume data,
  with no compatibility promise across builds: a row this build cannot read is skipped with a warning, so a session
  another build wrote may rebuild with less than it recorded, and a manifest this build cannot read is refused.
  Nothing is published: the final recipe of a rebuilt session is not in the Recipe KB and its search tree is not in
  the RSI archive until `final-only` finishes it.

## Concurrency sweep after CLOSE

`run` (on by default; `--no-enable-conc-sweep`, hosted `multibranch.conc_sweep: false`, turns it off) sweeps the closed session's root and the commit
FINAL chose once CLOSE has run, apart from `--max-hours` and `--max-gpu-hours`; `conc-sweep SESSION_DIR` runs the same
sweep by hand, measured on this machine, is refused with exit code 2 over a session that left no report or a
`pending` one (see [Resuming a stopped session](#resuming-a-stopped-session); finish it with `final-only` first), and takes `--conc-sweep-concs` and `--conc-sweep-parallel` in place of the
session's own. It runs only when FINAL chose a commit other than the root whose reproduction gained over the baseline.
The points are `--conc-sweep-concs C1,C2,...` when given (hosted: `multibranch.conc_sweep_concs`), else every
concurrency the InferenceX recipe of the frozen base publishes for the workload, with `--conc` among them; a
`--reference-script` base needs them given. Each point is seeded with the recipe's own launch at its concurrency
(the nearest higher one the recipe publishes, else its highest), under what the commit changes of the session's
launch, its request cap
included even below its concurrency, as InferenceX measures it. The tests run a concurrency's baseline and commit point together, `--conc-sweep-parallel N` of them at
once (hosted: `multibranch.conc_sweep_parallel`; 2 by default, 1 for one at a time), within `--max-parallel-tests`.
An AgentX point is a test of its own; an InferenceX arm is one sweep test over the points that launch alike, whose
timeout scales with them. The tests are session measurements of the commits as they are: no accuracy and no checks.

The sweep logs its estimated length (each point priced as the session's longest root test) and, hosted, how long it
has: a point that would end past the grant's tests' end is not started and reads `skipped_budget`. It writes
`MB-reports/conc_sweep_summary.json`, `conc_sweep_raw.csv` and `conc_sweep_curve.png`, the summary after every test,
with `status` `succeeded`, `partial`, `failed`, `skipped` or `cancelled` (a stop signal; the measured points stay), and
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
