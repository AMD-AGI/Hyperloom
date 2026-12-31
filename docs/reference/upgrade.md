---
myst:
    html_meta:
        "description": "Step-by-step migration guide for upgrading Hyperloom. Covers the required, recommended and optional changes for each release and the generic upgrade procedure."
        "keywords": "Hyperloom, upgrade, migration, version, release notes, USER_DATA_PATH, GEAK, TraceLens, Ray, AMD GPU, ROCm, session, inference optimizer"
---
# Upgrade Hyperloom version

Per-version migration steps. This page is a companion to
[Releases](https://github.com/AMD-AGI/Hyperloom/releases): a release answers *what
changed*, this page answers *what you have to do about it*.

If you are starting fresh, skip this page and follow the
[installation instructions](../install/install.md).

---

## Conventions

These labels are used throughout this page to indicate urgency:

* **Required**: Your run will fail or behave incorrectly until you do
  this.
* **Recommended**: Your run will still work, but you will get a
  deprecation warning or suboptimal behavior.
* **Optional**: Strictly improves UX or unlocks new features.

Hyperloom does not mutate your `.env` on upgrade; all migrations
below are explicit.

```{note}
Shell paths on this page follow the recommended `pip install --target .` layout.
In a source checkout, replace the `hyperloom/` prefix with `hyperloom/program/hyperloom/`.
The command blocks assume `REPO_ROOT` points at that workspace. No installer
exports it for you, so run `export REPO_ROOT="$(pwd -P)"` from the workspace
first — it does not survive a new shell.

The `${USER_DATA_PATH:-/workspace/hyperloom}` fallback below is the last resort
in the chain and only correct where `/workspace` is writable; on a bare-metal
host the CLI defaults to `session/` under the current directory instead. Prefer
`KERNEL_AGENT_ENV`, which the installer writes for you.
```

---

## Upgrading from 1.3.0

This release removes features no session needs and narrows a few interfaces. A session is still resumed only by the
release that wrote it, so finish in-flight sessions under 1.3.0 first (see
[finish in-flight sessions before upgrading](#required-finish-in-flight-sessions-before-upgrading)).

### Required: the hosted run and the E2B sandbox backend are removed

Hyperloom measures on the cards of the machine it runs on. `hyperloom hosted run`, the campaign spec
(`hyperloom.campaign-spec/v1`), the hosting layer (`start.sh`, `app_bootstrap.sh`, `scripts/hosted_app_image`), the
E2B sandbox backend and the sealed runner's start-up are gone. Run sessions with `hyperloom run` on the machine whose
cards they measure on.

* `run --measurement` is no longer an option: its other value, `hosted`, went with the hosted run, and every session
  measures as `local` did. Drop `--measurement local` from scripts; `run --measurement ...` is a usage error (exit 2).
* A session an earlier release wrote, one it measured in a hosting platform's sandboxes included, has no hosted
  restart to resume it, and `run --resume` refuses it, exit 2, as it refuses any session another tree wrote (`A
  session is resumed only by the tree that wrote it`). Start a new session.
* The `hosted` package extra is removed. `cryptography>=42`, which it carried and which a local session needs to
  verify its tests' signed results, is not a dependency of the package itself: it comes with the `llm` extra, which
  `install.sh`, the installer the `hyperloom-run` skill runs before each launch, installs with the interpreter that
  runs the session. An install that does not run it must name `[llm]`. Its compiled binding is built for one Python,
  so a copy in a `pip install --target` workspace filled by another Python's pip (the Docker route) would shadow the
  session interpreter's own and fail to load.
* `python -m hyperloom.measure.runner.cache_build` is removed.
* The host input variables are no longer read: `HYPERLOOM_INPUT_FILE`, `HYPERLOOM_RUN_ID`, `HYPERLOOM_RUN_CREATED_AT`,
  `HYPERLOOM_STATE_DIR`, `HYPERLOOM_EVENTS_DIR`, `HYPERLOOM_MCP_HOST`, `HYPERLOOM_MCP_PORT`, `HYPERLOOM_MCP_TOKEN`,
  `HYPERLOOM_SANDBOX_TEMPLATES`, `E2B_API_URL`, `E2B_SANDBOX_URL`, `HYPERLOOM_SANDBOX_KEY_MEASUREMENT`,
  `HYPERLOOM_SANDBOX_KEY_DEV`, `HYPERLOOM_SANDBOX_KEY_SUBRUN`, `HYPERLOOM_SANDBOX_METADATA`, `HYPERLOOM_GRANT_LIMITS`,
  `HYPERLOOM_SOURCE_REPO`, `HYPERLOOM_SOURCE_SHA`, `HYPERLOOM_HOST_LAYER`, `HYPERLOOM_RUNNER_GPU_CARD`,
  `HYPERLOOM_RUNNER_WHEEL_TARGET`, `HYPERLOOM_RUNNER_CACHE_MANIFEST_SHA256`, `HYPERLOOM_BOOTSTRAP_STARTED_UNIX` and
  `HYPERLOOM_BOOTSTRAP_ENDED_UNIX`. A local session's runner is still started without each of them up to
  `HYPERLOOM_SOURCE_SHA`; the last six reach it from the session's environment, and nothing reads them.
* `session_breakdown.json` no longer carries `metadata.measurement_sandboxes` or `metadata.hosted_measurement`, which
  only a hosted run wrote, and its `schema_version` stays `multibranch-2`: an explicit exception to the breakdown's
  [stability guarantee](session-breakdown.md#stability-guarantee), which otherwise removes no documented field without a
  new `schema_version`. The journal's `sent` line no longer carries `jit_offered`. A runner refused for a `csrc` patch
  without `HYPERLOOM_JIT_CACHE` now says only that the variable is not set.

Beyond the above and the reason of the `environment_changed` event of lost cards (see
[Lost cards](#recommended-session-report-fields-and-files-that-changed)), nothing changes for a local `hyperloom run`,
`run --resume`, `final-only`, `conc-sweep` or `enablement`. The Python
modules that leave are listed in [Python names removed or moved](#required-python-names-removed-or-moved).

### Required: the Experience KB is removed

A session reads and writes no Experience KB, and the workspace's service and its commands are gone.

A workspace that had the Experience KB on no longer has:

* **In a specialist's brief:** the tests of other sessions (the `prior` leads, and the lessons marked `prior` and
  `to re-verify`) and past sessions' learnings read from the Experience KB. The learnings tool lists none of those
  either.
* **At CLOSE:** the publication of the session's tests and learnings.
* **The service and its commands:** the workspace's own service, which `hyperloom-setup` deployed and a session
  started; the commands `hyperloom-kb`, `hyperloom-kb-serve` and `hyperloom-kb-collect`;
  `python -m hyperloom.experience_kb_service`; and the `hyperloom-kb` skill. A script that calls one of them fails
  (`command not found`, `No module named`), and Python that imports `hyperloom_kb` fails with `ImportError`.
* **KernelForge's documents in it:** `hyperloom-kb-collect` with the `kernelforge-v1` mapping no longer collects
  `kernelforge export-runs` documents. `kernelforge export-runs` itself, and Forge's own `--experience-kb`
  (`KNOWLEDGE_STORE_MODE`), are unaffected.

It keeps the RSI archive, the lesson pool with the session's own learnings, which the briefs and the learnings tool
read as before, and the Recipe KB: PRELUDE's warm start and CLOSE's write-back.

A reader of CLOSE's report meets no new name or value. The steps `experiences`, `learnings` and
`multibranch_experiences` are still named, under `close.knowledge` in `MB-reports/session_breakdown.json` and
`exports.knowledge` in `MB-reports/MB-report.json`, and in `MB-reports/MB-report.md`. Each says `disabled` with the
reason `no_experience_kb_configured`, as it did in a session with no Experience KB, and `skipped` where it did before.
CLOSE no longer writes the three receipts beside them, `MB-reports/experience_kb_experiences.json`,
`MB-reports/experience_kb_learnings.json` and `MB-reports/experience_kb_multibranch_experiences.json`, which 1.3.0 wrote
for a session with no Experience KB configured too: a collector that reads them finds none.

`HYPERLOOM_KB_URL`, `HYPERLOOM_KB_TOKEN` and `HYPERLOOM_KB_HOME` are no longer read. A session that finds
`HYPERLOOM_KB_URL` set logs one WARNING, `HYPERLOOM_KB_URL is set and is no longer read`, and runs. Remove the three
lines from `.env` and from launchers, and with them `LOCAL_KB_PLANNER_MODEL`, `LOCAL_KB_PLANNER_TIMEOUT_SECONDS` and
`LOCAL_KB_PLANNER_MAX_OUTPUT_TOKENS`, which only the Experience KB read. The data home a workspace stored
(`$HYPERLOOM_KB_HOME`, or `experience-kb` under `USER_DATA_PATH`) is not read again. No option of a command changes.

**Stop the service 1.3.0 left running.** In bare-metal mode `hyperloom-setup` started the workspace's service, and
every 1.3.0 session launch started it when nothing served `HYPERLOOM_KB_URL` (in docker mode, inside the container, at
the first launch). It runs detached from what started it, so it outlives the session and the upgrade, and nothing in
this release stops it. Once no 1.3.0 session runs, on each host or container where sessions ran, find it with
`pgrep -af '[h]yperloom_kb --home'`: its command line is `<python> -m hyperloom_kb --home <data home> --host 127.0.0.1
--port <port>`, the port that of `HYPERLOOM_KB_URL`. Stop it with `kill <pid>`; on SIGTERM it finishes the requests
in flight and exits. A removed container takes its service with it. The data home can be deleted once the service is
stopped.

### Required: `hyperloom-multibranch` and `--judge-interval-sec` are removed; one branch by default

* **`hyperloom-multibranch` is no longer installed.** Replace `hyperloom-multibranch <command>` with
  `hyperloom <command>`; a script that calls it fails with `command not found`. `hyperloom-multibranch run` opened four
  branches by default: pass `--max-branches 4` to keep that.
* **A session started as `hyperloom-multibranch` is no longer found.** `hyperloom check` and the process scan of the
  `hyperloom-run` skill no longer match the session process of a 1.3.0 install started as `hyperloom-multibranch`;
  they still match its specialist modules and its servers, so between two of its servers the check can pass while
  the session runs. Finish or stop such sessions before running this release's `hyperloom check` on the machine.
* **`--max-branches` defaults to 1 everywhere.** `hyperloom run` already opened one branch; `python -m
  hyperloom.cli.session run` without `--max-branches` now opens one too, where it opened four. `hyperloom run` no
  longer adds `--max-branches 1` to the command line it hands over: the session command's own default is 1.
* **`--judge-interval-sec` is removed.** `run --judge-interval-sec ...` is a usage error (exit 2). The judge is asked
  every 600 s, the former default, and at once when an event changes what the branches are worth. The interval is part
  of the scheduling policy (`MB_JUDGE_INTERVAL_SECONDS`), so the `scheduling` version in a new session's
  `policy_versions` changes.
* **`--workload` alone chooses the workload kind.** `HYPERLOOM_AGENTX=1` no longer makes `agentx` the default of
  `--workload`: the default is the kind a base launch record given as `--reference-script` was resolved for, else
  `inferencex`. Give `--workload agentx`, and remove `HYPERLOOM_AGENTX` from the launching shell and from the
  workspace `.env`, which the session loads before it checks. An environment whose `HYPERLOOM_AGENTX` contradicts the
  workload is still refused (exit 2, `HYPERLOOM_AGENTX='1' contradicts --workload
  inferencex, which alone chooses the workload kind`); `HYPERLOOM_AGENTX=1` beside `--workload agentx` still runs.

### Required: every session plays the fixed scheduling rules; `run --playbook` is removed

The self-improving scheduling playbook loop is gone: challenger playbooks, the LLM's playbook authoring at CLOSE, the
trials and their scoring, and the scheduling replay. Every session plays the rules the H0 playbook held, fixed as
constants, whether or not an RSI archive is configured.

* `run --playbook auto|champion|challenger` is a usage error (exit 2): drop it from scripts and launchers.
* A session that would have drawn a challenger (about half of those under the default `--playbook auto` while the pool
  held a playbook on trial), and a session whose archive had crowned a champion other than H0, now plays H0. A session
  that played H0 plays the same rules; their wording and placement in the judge's prompt change, so the `judge_prompt`
  version in `policy_versions` changes, and the numbers the playbook held join the scheduling policy
  (`MB_FAILED_OP_LIMIT`, `MB_CRASHED_OUT_FACTOR`, `MB_PROBATION_SHARE` and `MB_PROBATION_TESTS`), so the `scheduling`
  version changes.
* CLOSE makes no LLM call for a playbook and writes no playbook, nor a playbook's trial or standing. The `playbooks/`
  folder beside an
  RSI archive is no longer read or written and may be deleted.
* `MB-reports/scheduling-replay.md` is no longer written; `session_breakdown.json` and `MB-report.json` no longer list
  the `close.knowledge` steps `playbook`, `playbook_trial` and `scheduling_replay`; `policy_versions` no longer carries
  `playbook`, `playbook_champion` or `playbook_fallback`.
* A refill the rules cut is recorded as `the scheduling rules open no more branches now`, without the `max_open`
  detail.

A manifest that records `settings.playbook` or a playbook in `policy_versions` still decodes for `inspect` and the RSI
archive.

### Required: a model that relied on a launch patch keyed on its name needs `hyperloom enablement`

The point renderer no longer patches a launch by the model's directory name. A baseline that relied on one of these
patches now fails at boot on the images that needed it:

| Model | Patch no longer applied | Fails where |
|---|---|---|
| Kimi K2.x (SGLang) | `SGLANG_ROCM_FUSED_DECODE_MLA=0` | TP8 on a gfx942 image whose fused decode-MLA RoPE kernel aborts in CUDA-graph capture |
| MiMo-V2 | SGLang `--attention-backend triton`; vLLM `TRITON_ATTN` and `--hf-overrides {"architectures":["MiMoV2FlashForCausalLM"]}` | a gfx942 image whose default aiter attention aborts in CUDA-graph capture; a vLLM build that refuses the `MiMoV2ForCausalLM` architecture |
| Qwen3.6-35B-A3B | `--trust-remote-code` | a recipe or `--reference-script` that omits the flag (the default table rows carry it) |
| Kimi K2 with an unreadable `config.json` | `--trust-remote-code` | a recipe or launch file without the flag (the default table rows carry it) |

Run `hyperloom enablement` for the model and image first and pass its `base_launch.json` as `--reference-script`, or
put the setting in your launch file. The rules keyed on the GPU architecture (`SGLANG_USE_AITER_FP8_PER_TOKEN` for an
SGLang FP8 per-channel checkpoint on gfx942, `--disable-overlap-schedule` for a Qwen3.5 hybrid on gfx1100/gfx1201)
and the Kimi K2.5 remote-code check stay.

### Required: the long-context check is removed

No test runs the long-context check (long synthetic prompts asked of a candidate's own server after its rounds), and
no candidate is refused or blocked for a long-context drop (`long_context_dropped`).

* `HYPERLOOM_LONG_CONTEXT` is no longer read, and `python -m hyperloom.measure.long_context.build` no longer exists.
  Prompt sets staged under the runner cache's `evalsets` directory can be deleted.
* A test result no longer carries `long_context`, and a test request no longer takes `long_context_check`; a document
  that holds either still reads.
* A checked test's output directory no longer holds `long_context/outputs.json`, and its phases (`phases` of a test
  result) no longer include `long_context`.
* An autonomous branch's retraction lands when it carries the retraction attachment and its accuracy passes with the
  rule's speed gates as its only refusals. It no longer has to force the long-context check, nor, under InferenceX,
  run it to the end.
* A published rule pack that still holds `short_prompt_check` and `short_prompt_touch` loads; the entries are not read.

### Required: specialists read a test with `wait_test` alone

The specialist MCP tools `poll_inbox` and `test_result` and the `upstream_pr_search` analysis tool are removed. A call
to either tool is an unknown tool. A `start_analysis` call that names `upstream_pr_search` is refused before it runs,
with a JSON-RPC invalid-params error that lists the analysis tools the session serves (`invalid arguments:
arguments.tool must be one of ['trace', 'knob_tune']`, or `['trace']` where `knob_tune` is not served);
`tool_not_allowed` comes only from a direct `toolbox.submit_analysis` call. An agent prompt or adapter of your own
that calls them moves to:

* **`wait_test`** for a test's state and result: it returns the document `test_result` returned (state, result,
  judgement, conclusion) at once for a test that is over; for an unfinished one it returns that document as soon as
  the result lands, or the test's progress after `wait_seconds` (held to 1 to 45 s, 45 s when omitted). In an AgentX
  session the first wait on a test returns at once while a test of the branch would start now.
* **The reply inbox block** every tool reply carries for what reaches the branch's inbox. A block lists at most 20
  items and ends `... N more, listed in your next tool reply`; the next tool reply lists those first, before what
  arrived since, again at most 20 with the rest counted, so nothing is lost.
  It no longer points at `poll_inbox`.

The session no longer reads `GITHUB_TOKEN` or `GH_TOKEN` and no longer logs whether it has one. A workspace `.env`
that still sets either loads as before, without a warning; drop them from it unless something else there reads them.
A test's runner and what it starts (the server, the benchmark, a native build) start without them, as without every
variable named like a credential but `HF_TOKEN`. The commands of a confined agent sandbox start without them too; of
the other credentials they get `HF_TOKEN`, and the agent CLI's and the LLM gateway's (`CLAUDE_CODE_OAUTH_TOKEN`,
Bedrock's AWS ones and those named `ANTHROPIC_*` or `OPENAI_*`) unless `HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV=0`.
Processes the session starts from its own environment, such as the commands of an agent sandbox that runs
unconfined, still get them. A published rule pack that still holds `upstream_pr_repos` loads; the entry is not read.

### Required: the offline RSI studies and the lessons command are removed

* `python -m hyperloom.blackboard.rsi.studies` (all its subcommands) is removed and fails with `No module named`.
* `python -m hyperloom.blackboard.rsi.lessons` (`list`, `show`, `revise`, `merge`, `retire`, `purge`) has no command
  line any more, but the module stays: any command line of it, a `purge` with `--yes` included, prints nothing,
  changes nothing and exits 0, where 1.3.0 ran the command or exited 2 on a usage error. A script that calls it
  reports success while the pool stays as it was: remove the call. No command edits the lesson pool any more; to take
  a lesson's text out of the pool, see
  [Removing a pooled lesson's text by hand](#removing-a-pooled-lessons-text-by-hand).
* `HYPERLOOM_RSI_AS_OF` and `HYPERLOOM_RSI_WRITE_ONLY` are no longer read: a session reads the whole archive
  `HYPERLOOM_RSI_ARCHIVE` names. Remove them from `.env` and launchers.
* In a session that reads an RSI archive, every branch is shown the direction menu: the control group (about a
  quarter of the branches) that was shown none is gone.
* CLOSE no longer asks an LLM to merge, rewrite or retire pooled lessons, and records no curator spend. The lesson
  pool is kept by the specialists' own revisions and retirements and by the lessons' standings; a lesson sessions
  keep contradicting is weighed down in retrieval and no longer proposed for retirement. A lesson purged earlier stays
  gone.
* CLOSE no longer writes `specialist-outcomes.md`, `<archive>/outcomes` or `<archive>/decisions`, a session no longer
  logs the direction menus it shows to `menus.jsonl`, and `close.knowledge` in `session_breakdown.json` and the CLOSE
  report no longer list `specialist_outcomes`, `judge_decisions` or `lesson_curation`.

#### Removing a pooled lesson's text by hand

`LessonPool.purge` went with the command, so a text that must not exist is taken out of the pool by hand: find the
lesson's id, then do what the purge did, in its order. The pool is the `lessons` folder of the RSI archive
(`HYPERLOOM_RSI_ARCHIVE`, else `rsi-archive` in the workspace). Do it while no session that names this archive runs, on
any workspace that shares it: a session reads the pool as it runs and CLOSE writes to it.

1. Find the lesson's id (`lsn-` and 12 hex digits). Each file under `lessons/revisions/` is one version of a lesson,
   one line of JSON whose `record` holds `lesson_id` and `content`; `grep -l '<words of the text>'
   lessons/revisions/*.json` finds the files that hold the text (non-ASCII characters are written as `\uXXXX`
   escapes), and `lesson_id` in them names the lesson.
2. Write the purge record first, as `lessons/purged/<lesson_id>.json`, one line:

   ```text
   {"format":"multibranch.rsi.lesson-purge.v1","record":{"author":"human:<your name>","lesson_id":"<lesson_id>","purged_at":<unix seconds>,"reason":"<why, without the text>"}}
   ```

   Make it readable by every account whose sessions read the archive. With it the pool holds the lesson as gone and
   refuses any later revision of it. A session stopped before its CLOSE whose learning repeats the text still
   publishes it, as a new lesson, when it is finished (`final-only`) or resumed: purge that lesson the same way.
3. Delete every file under `lessons/revisions/` whose `lesson_id` is the lesson's (`grep -l
   '"lesson_id":"<lesson_id>"' lessons/revisions/*.json`), and `lessons/retired/<lesson_id>.json` when it is there.

The standings under `lessons/standings/` name the lesson by its id only and stay. As with the removed `purge`, this
takes the text out of the pool only: the blackboard of the session the lesson came from keeps the learning it was
made from.

### Required: setup no longer applies the ROCm 7.2 profiler hotfix

`hyperloom setup` leaves `/opt/rocm/lib` and `torch/lib` untouched, on bare metal and in a container alike: 1.3.0
applied the hotfix in both, in a container only for an SGLang image. `hyperloom setup -- --verify-hotfix` is gone, and
`HYPERLOOM_WHEEL_REPO`, `HYPERLOOM_WHEEL_TAG` and the `ROCM_PROFILER_HOTFIX_*` variables are no longer read. For working
`torch.profiler` traces on ROCm 7.2, move to a later ROCm release with the profiler fix. Libraries an earlier setup
installed (`*-hotfix` files, `.profiler_hotfix_backup*` directories) stay where they are. The bare-metal ATOM install
and `install.sh`'s `rocprof-compute` step are unchanged.

### Required: `hyperloom quantize` reports an agent's stop as `blocked`

The command's options, its JSON keys (`status`, `quantized_model_dir`, `run_dir`, `assessment`), its statuses and its
exit codes are unchanged. Each attempt is judged on the files it left, and the agent says how it ended in `blocked.md`
or its eval result. What a reader of `assessment` sees changes:

* `assessment.final` and `assessment.attempts` name an agent's stop `blocked`, and an unfinished attempt the old
  classifier read by phase `unclassified_failure`. These outcome ids are no longer reported: `exec_oom`,
  `export_crashed`, `checkpoint_aborted`, `upstream_change_required`, `exec_model_load_failed`,
  `exec_calibration_data_missing`, `model_path_unreachable`, `validator_self_test_failed`, `intent_parse_failed`,
  `quark_skill_unavailable`, `workspace_unwritable`, `analysis_artifact_invalid_or_missing`,
  `plan_artifact_invalid_or_missing` and `nice_to_have_skipped`.
* `assessment.notes` gains `attempt_<n>_raised:<error>`, `blocked:<reason>` and `not_retryable:<id>`; the
  `auto_fail:*`, `auto_recover_unresolved:*` and `checkpoint_aborted_needs_prompt_change` notes are gone.
* The agent no longer writes `last_phase.txt`, and `blocked.md` no longer carries an `outcome_id` line.
* An agent that stops on a hard stop and still writes a fix hypothesis is now given another attempt.

### Required: lm-eval is staged into an environment of its own

Staging installed lm-eval into the Python that ran it, over packages the serving framework needs. It is now in the tool
cache, beside the AgentX harness.

* Run `install.sh` again: a tool cache an earlier release staged has no lm-eval, so `python -m inference_suite.staging
  check` and every round refuse it with `staging_missing`. The new environment takes about 1 GB.
* An environment an earlier staging changed is not repaired. Start from a fresh container of the framework image, or
  install the framework's own versions again.
* `python -m inference_suite.staging stage` needs `--source`; without it, it only installed lm-eval.
* The `runner` extra is removed, and `runner.lock` and `runner-cp314.lock` are deleted:
  `hyperloom/tools/bench-config-mgr/inference_suite/lm-eval.lock` pins lm-eval's tree. PyYAML comes with the base
  install and `cryptography` with the `llm` extra. Install lm-eval yourself where a script of yours imports it.
* `hyperloom quantize` on a host without Docker needs lm-eval in the host's Python, where `install.sh` no longer puts
  it. Without it the run ends `partial`, with no score for the quantized model. Install it there with
  `python3 -m pip install "lm_eval[api]==0.4.13"`; see
  [Evaluation without Docker](../how-to/quantization-quark.md#evaluation-without-docker).
* The engine's `serving` and `serving-qwen` packs run their GSM8K check under the interpreter `LM_EVAL_PYTHON` names,
  which a session sets to the staged one for the pack it runs. A campaign started by hand that does not set it runs
  `python3`.

### Required: Python names removed or moved

Out-of-tree Python that imports one of these fails with `ImportError` or `ModuleNotFoundError`; one that passes a
removed argument fails with `TypeError`, and one that reads a removed attribute with `AttributeError`:

| Old | New |
|---|---|
| `hyperloom.hosted.mcp_server`, `hyperloom.hosted.schema_check` | `hyperloom.mcp.server`, `hyperloom.mcp.schema_check`; the names in them are unchanged, and the session's MCP service logs as `hyperloom.mcp.server` |
| `hyperloom.hosted`, `hyperloom.sandbox.e2b`, `hyperloom.scheduling.hosted_run`, `.hosted_peers`, `hyperloom.toolbox.hosted_toolbox`, `.hosted_leases`, `hyperloom.measure.runner.bootstrap`, `.cache_build`, `hyperloom.measure.jit.serve` | removed |
| `Session.run`, `Session.resume`, `Session.finish` with an explore cap or a restart flag; `cli.options.settings_from` with more than the parsed arguments | they take neither |
| `hyperloom_kb`, `hyperloom.experience_kb_service`, `hyperloom.session.experience_kb`, `hyperloom.blackboard.knowledge.recall` | removed |
| `hyperloom.contracts.long_context`, `hyperloom.measure.long_context`, `hyperloom.toolbox.long_context`, `hyperloom.toolbox.check_triggers` | removed |
| `hyperloom.blackboard.rsi.playbook`, `.authoring`, `.ladder`, `.replay`, `.studies`, `.lesson_curation`, `.decisions`, `.outcomes`, `.generations`, `.learning_eval` | removed; `hyperloom.blackboard.rsi.lessons` stays, without its command line (`main`), `LessonPool.purge`, `LessonPool.live`, `LessonPool`'s `as_of`, `Lesson.revisions`, `human_author`, `curator_author`, `retirement_proposals` and `CONTRADICTING_SESSIONS` |
| `hyperloom.scheduling.similarity`: `BranchSimilarity`, `similar_pairs`, `SimilarBranch`, `BranchChange`, `SIMILARITY_THRESHOLD` | removed; `OwnChanges.of_running` gives each running branch's own change |
| `hyperloom.rulegate.critic`; a `critic` of `SessionServices` or `PeerSetup` | removed |
| `hyperloom.toolbox.tools.upstream_pr`, `hyperloom.toolbox.tools.github_search` | removed |
| `hyperloom.specialist.prompt_rules` | `BASH_KILL_SAFETY_PREAMBLE`, `LONG_LEASE` and `SHARED_LEASE` are in `hyperloom.specialist.prompts` |
| `FailureSignature.confidence`, `.bridge_layer`, `.secondary_kinds`, `.offending_file`, `.offending_symbol`, `.to_dict()`, `.from_dict()` (`hyperloom.common.failure_signature`) | removed; `kind` and `raw_excerpt` stay |
| `ENABLEMENT_*` constants and `build_enablement_ladder_book` of `hyperloom.enablement.bringup.mandate`; `build_mandate(source_context=...)` | removed; the methodology ships as `mandate.md` |
| `AUTO_RECOVER`, `AUTO_FAIL`, `ASK`, `ASK_RETRYABLE`, `MUST_HAVE_RECOVERS_THAT_FAIL_WITHOUT_ARTIFACT`, `classify_attempt`, `classify_unfinished_attempt`, `derive_status`, `runner.attempt_ended` (`hyperloom.agents.quantization`) | removed |
| `RunSettings.judge_interval_seconds`, `RunSettings.playbook`, `PlaybookMode` | removed |
| `env` of `hyperloom_common.env.env_int` and `env_float` | removed; both read `os.environ` |
| `ids` of `hyperloom.blackboard.learning_search.first_shown` | removed; it reads the past sessions' ids (`PAST`). A call without `ids`, which read this session's ids (`HERE`) in 1.3.0, now reads the past ones, with no error |
| `what` of `hyperloom.blackboard.rsi.lessons.published_records` | removed; a record that cannot be read is skipped with a warning that names it a lesson record |
| `share` of `hyperloom.blackboard.rsi.frontier.drawn_for_probation` | removed; the draw's chance is `PROBATION_SHARE` |
| `get_openai_client`, `get_anthropic_client`, `chat_completion`, `anthropic_messages` (`hyperloom_common.llm.llm_config`) | removed; `get_async_openai_client`, `get_async_anthropic_client`, `achat_completion` and `aanthropic_messages` stay |
| `hyperloom_common.secret_values.find_secret_value` | removed; `is_secret_value` and `redact_secret_values` stay |
| `StopRule`, `StallBar` (`hyperloom.blackboard.rsi.frontier`) | removed; `stall_evidence` and `score_branch` take the round's stop bar as an `int`, `probation_event` takes no rule, and the probation share and length are the constants `PROBATION_SHARE` and `PROBATION_TESTS` |
| `hyperloom.rounds.suite.held_test`; `GridLaunch.held`, `.port`, `.ready_server_log`, `.measured_cold`, `.caller_holds_server`, `.discards_a_warmup` (`hyperloom.rounds.grid.grid_runner`); `GridRound.held`, `.port` and `WARMUP_ROUND_DIR` (`hyperloom.rounds.grid.grid_base`); `SuiteRound.evaluates`, `.port` (`hyperloom.rounds.suite.rounds`); the `slot` argument of `hyperloom.rounds.workload.launch_evidence.build_launch_evidence` | removed; `run_grid` runs a variant as one round. A test's warm-up stays a round of its own, in the slot `variant_00_warmup` |
| `ensure_inferencex`, `fill_inferencex_store`, `INFERENCEX_STORE`, `TOOL_CHECKOUTS_DIR` (`hyperloom.measure.runner.tools`); `host_tool_repos`, `HOST_TOOL_REPO_ENVS` (`hyperloom.toolbox.local_hosted`); `inference_suite.staged_inferencex_commit` | removed; `inference_suite.inferencex_root` is the InferenceX of a staging |
| `hyperloom.measure.runner.inventory`, `.trace_fit`, `.aiperf_gzip` | `hyperloom.measure.runner.output` holds `inventory`, `OutputRejected`, `drop_agentx_runtime`, `AGENTX_RUNTIME_DIR`, `fit_traces`, `fit_failed_output`, `TRACE_FIT_FILE`, `gzip_aiperf_diagnostics`, `gzip_in_place` and `AIPERF_DIAGNOSTICS`; `GZIP_SUFFIX` is removed |
| `hyperloom.measure.hosted_copy` | `copy_listed`, `DownloadIncomplete` and `DOWNLOAD_BUDGET_SEC` are in `hyperloom.measure.hosted`; `backoff`, `RECOPIES`, `BACKOFF_FIRST_SEC` and `BACKOFF_MAX_SEC` are removed |
| `hyperloom.toolbox.leased_toolbox` | `LeasedToolbox` is folded into `LocalHostedToolbox`; `capped_policy`, `session_archive`, `session_stores`, `session_tools` and `started_backend` are in `hyperloom.toolbox.local_hosted` |
| `hyperloom.toolbox.reverify`, `hyperloom.toolbox.store_builds` | removed; `hyperloom.toolbox.evidence.first_difference` says why a recorded result does not follow from its bundle, and `StoreBuildDriver` is in `hyperloom.toolbox.native_builds` |
| `hyperloom.measure.runner.cache_build_lock`, `hyperloom.measure.runner.native.harvest` | removed |
| `ended` (`hyperloom.measure.local_outcome`); `where` (`hyperloom.measure.hosted_log`); `SeenProgress` (`hyperloom.measure.hosted_logs`); `ChangedFile` (`hyperloom.measure.jit.native.key`); `build_session` (`hyperloom.measure.runner.jit`); `Planned`, `PlannedBuild` (`hyperloom.measure.runner.native.planning`); `point_configs`, `stale_entries` (`hyperloom.measure.runner.own_jit`); `AttemptTag`, `sandbox_priority`, `REQUEST_ID_KEY`, `BRANCH_ID_KEY`, `PURPOSE_KEY` (`hyperloom.measure.sandboxes`) | removed; `server_environments` of `hyperloom.measure.runner.own_jit` is in `hyperloom.measure.runner.jit` |
| `check_kind` (`hyperloom.toolbox.acceptance`); `SPLIT_HINT_PARAMS`, `TRACE_INPUT_PARAM`, `point_split_hints` (`hyperloom.toolbox.analysis`); `NodeFailure` and the `on_node_failure` argument of `AttemptRunner` (`hyperloom.toolbox.attempts`); `Quarantine.count_failure` (`hyperloom.toolbox.quarantine`); `refuse_unfit_cards` (`hyperloom.toolbox.branch_leases`); `SPECIALIST_KINDS`, `SPECIALIST_PURPOSES` (`hyperloom.toolbox.mcp_tools`); `HOSTED_COMPARED`, `MeasurementEnvironment` (`hyperloom.toolbox.resume_guard`); `degraded_reason` (`hyperloom.toolbox.tools.op_shares`) | removed |
| `sync_agentx_phase_wait` (`hyperloom.rounds.subprocess_kill`); `flydsl_extra_source_dirs`, `ENV_FLYDSL_EXTRA_SOURCE_DIRS` (`hyperloom.frameworks.framework_paths`) | removed |

`python -m hyperloom.measure.runner.native.prewarm` has no command line any more, and the module stays: the command
prints nothing, builds nothing and exits 0 whatever it is given, where 1.3.0 printed its JSON report, exited 1 without a
GPU architecture, or exited 2 on another usage error. Drop it from scripts; before each test the runner still checks
aiter's serving modules against the image's tables and builds, once per container, what that check moves aside.

### Required: in a source checkout the `hyperloom` package is in `hyperloom/program/`

A wheel install keeps every path it had, but for one kind of workspace: see
[a workspace directly inside another project](#required-a-workspace-directly-inside-another-project-keeps-its-own-env).
The rest of this section is for a source checkout. The package's folder moved from `src/hyperloom/` to
`hyperloom/program/hyperloom/` with every file below it but the pages of the two
skills, `hyperloom-setup` and `hyperloom-run`, which are in `hyperloom/skills/`.
Its import name is still `hyperloom`, and the commands, their options, output
and exit codes are unchanged. A script, image, prompt or document that names a
file of the package by its path in a checkout has to name the new one:

| Before | Now |
|---|---|
| `src/hyperloom/host_setup/assets/install.sh`, and the scripts beside it | `hyperloom/program/hyperloom/host_setup/assets/install.sh` |
| `@src/hyperloom/skills/hyperloom-run/SKILL.md` | `@hyperloom/skills/hyperloom-run/SKILL.md` |
| `src/hyperloom/skills/hyperloom-setup/SKILL.md` | `hyperloom/skills/hyperloom-setup/SKILL.md` |
| any other `src/hyperloom/...` | `hyperloom/program/hyperloom/...` |
| `src/kernelforge/...`, the packaged examples (`src/kernelforge/examples/<task>/run_example.sh`) among them | `hyperloom/libs/kernelforge/...` |
| `src/hyperloom_common/...` | `hyperloom/libs/hyperloom_common/...` |
| `src/inference_suite/tests/fixtures/...` | `examples/agentx/recorded/...` |
| any other `src/inference_suite/...` | `hyperloom/tools/bench-config-mgr/inference_suite/...` |
| `examples/custom-workload/...`, `examples/multibranch-agent-launch/...`, `examples/hyperloom-qwen3-8b-3h/`, `examples/hyperloom-qwen3-14b-fp8-12h/` and `examples/hyperloom-custom-advanced/` | the same folders below `examples/program/` |

The four rows before the last are the other packages of a checkout, which moved
with it: their import names (`kernelforge`, `hyperloom_common`, `inference_suite`)
and KernelForge's commands are unchanged too. The last row is the folders a
session of the program is started with: a wheel install puts the three demo
skills where it did, and the help that named `examples/multibranch-agent-launch`
names `examples/program/multibranch-agent-launch`. KernelForge's three example
folders at the top of `examples/` (`flydsl2asm-vector-add`,
`triton2asm-vector-add`, `triton-softmax-forge-loop`) and
`examples/skills/` stay where they were.

The old paths are gone, not forwarded: `bash` reports `No such file or
directory`. Install the checkout again after updating it (`pip install -e .`, or
the installer): an editable install made from the earlier tree does not find the
packages. After `pip install -e .` alone, `import hyperloom` in Python started at
the root of the checkout gives the folder `hyperloom/`, which is no package, and
`install.sh --check-only` fails and says so; the `hyperloom` command works. The
installer puts the packages' folders on Python's path. A checkout that is used
without it names them itself:
`PYTHONPATH=hyperloom/program:hyperloom/libs:hyperloom/tools/bench-config-mgr`.

`install.sh` ends with an error that names the file when `import hyperloom` gives another copy of the package than this
checkout's; 1.3.0 went on with that code. After `--check-only` or `--dry-run`, run it without the option: it replaces what
is installed. If the error stays, look for the copy in two places. It can be on `PYTHONPATH`: take it out of the shell's,
and out of the `PYTHONPATH` line in the checkout's `.env`, which `install.sh` loads. Or a wheel was once installed into the
checkout itself: `git status` then shows its files as untracked, `hyperloom/__init__.py` among them. Delete the ones that
are not yours, in `hyperloom/` and at the root (`hyperloom_common/`, `inference_suite/`, `kernelforge/`,
`hyperloom_inference_optimizer-*.dist-info/`).

`git` leaves behind what it did not track in `src/`: caches, the egg-info of an earlier install and, if you built the
Inspector's page, `src/hyperloom/inspector/static/`, which it no longer ignores. Delete `src/` when nothing of your own is
in it, and build the page again (`npm run build` in `frontend/inspector`): it is served from its new folder.

Do not run `pip install --upgrade --target .` at the root of a checkout: the wheel's `hyperloom/` replaces the
checkout's folder of that name, and its sources are deleted. Install the wheel in a directory of its own.

### Required: a launcher that tells a session its job's end handles exit code 75

Nothing changes for a session that is told no time. A launcher that runs a session as a chain of scheduler jobs
sets `HYPERLOOM_LEG_UNTIL` (Unix seconds) in each job, and must then read three new things (see
[A session across several legs](../how-to/run-multibranch.md#a-session-across-several-legs)):

* **Exit code 75** from `hyperloom run`, `hyperloom run --resume` and `hyperloom final-only`: the work is not over,
  and `hyperloom run --resume SESSION_DIR` in the next job carries it on. A launcher that treats every non-zero
  code as a failure would end the chain there. 0 still means the session ended in that job, its sweep included,
  and 1 that it failed or left something behind.
* **`stop_reason` `leg_time_exhausted` or `review_awaited`** in `MB-reports/MB-report.json`, with `final` null, and
  **`outcome.status` `handed_over`** in `MB-reports/session_breakdown.json`, a fourth value beside `completed`,
  `failed` and `aborted`. A reader that takes a report and no process for an ended session must look at the reason:
  with these two, no FINAL and an empty `error`, the session has not ended. A leg whose time was over before
  PRELUDE recorded the baseline, one with no time to run anything, and a leg of FINAL alone that was too short for a
  step of it, hand nothing over: they exit 1 with `leg_time_exhausted`, an `error` that says so and the status `failed`. With `review_awaited` a person
  decides the review before the next job starts. The breakdown's `schema_version` stays `multibranch-2` and no key is
  added: a consumer that takes the three values for all of them meets the fourth only where a launcher sets
  `HYPERLOOM_LEG_UNTIL`.
* **Exit code 75 with a chosen commit:** a session that ended and chose in a leg whose time ran out before its
  concurrency sweep was over exits 75 with its report as FINAL left it. The same resume runs the sweep alone.
  A session that failed exits 1 there, with the points left, and the resume that runs its sweep alone exits 1 too.

Name the legs too (`HYPERLOOM_LEG`, and from the second job on `HYPERLOOM_LEG_BEFORE`): the next leg then takes
over the lock a killed leg left, where an unnamed one is refused with exit 3 until the lock file is deleted.

### Required: a workspace directly inside another project keeps its own `.env`

This concerns a `pip install --target` workspace whose parent directory has a `pyproject.toml`, used without `REPO_ROOT`.
1.3.0 took the parent for the root and used the `.env` and `.cache` there; now the workspace is the root. Do one of two
things:

* Keep the parent: `export REPO_ROOT=<parent directory>` in each shell that runs `install.sh` or Hyperloom.
* Move to the workspace: copy the parent's `.env` into it, or add what is missing to the one it has, and run `install.sh`
  there again, which stages the tools in the workspace's `.cache`.

`install.sh` no longer runs `pip install -e` on a project at `REPO_ROOT` that is not a checkout of Hyperloom. Install that
project yourself if you relied on it.

### Required: a rule pack of your own adds `component_layout_loom`

`hyperloom run --framework loom` takes a Loom model package as `--model` through the shipped pack's new
`component_layout_loom` entry, which every session command reads as it starts, whatever its framework. A rule pack
named by `HYPERLOOM_RULE_PACK` without it fails every session command:

```text
hyperloom.common.outside_facts.rule_pack.RulePackError: rule pack PATH: has no entry 'component_layout_loom', which the code reads
```

Copy the entry from the shipped pack, `hyperloom/common/outside_facts/packs/default.yaml`, into yours, or start again
from the shipped pack.

### Required: uninstall an adapter package for the engine

If an adapter package for the engine is installed beside Hyperloom, uninstall it. Hyperloom now declares the
engine's adapter itself, under the entry-point group `hyperloom_multibranch.component_agents`, and with two adapters
for one agent the one that runs is whichever sorts first by its name, not the newer. An installation with no such
package has nothing to do.

### Required: a session given an Arbor checkout waits for a review of its map

This concerns a session started with `--autonomous-agent` and the path or URL of a checkout of the engine,
[Arbor](https://arxiv.org/abs/2606.12563), without an adapter package installed. 1.3.0 had a model onboard it, and its
branch started by itself. Hyperloom now recognises the checkout and runs it through its own adapter, so the session
first makes a map of directions and then waits for a person to approve it, also with a single agent. When
nobody decides, EXPLORE ends with no change of the engine's. Do one of two things:

* Pass `--no-review-gate`, for a session nobody watches. With one engine branch the engine then starts at once, as
  before; with two or more the session still makes one map first and splits it among them, and nobody is asked.
* Decide on the review: `hyperloom review --session SESSION_DIR show`, then `approve` or `reject` (see
  [Review the agent map](../how-to/multibranch-review-gate.md)).

A checkout of Hyperloom used without an install declares no adapter: there a model onboards the engine as before.

### Required: a second tracer declared as an entry point is no longer asked

Profiles of vLLM and SGLang are now taken with ruppell, which ships with Hyperloom and names the module of a replayed
kernel too, and with the PyTorch profiler where ruppell cannot be used; the result's warnings say which it was and why.

* A package that declares a tracer under the entry-point group `hyperloom.measure.second_tracers` is no longer asked,
  and nothing says so: uninstall it. `hyperloom.measure.second_tracer` is removed.
* The `trace` tool's result no longer has `module_shares_path`, `tracer_status`, `tracer_check_ok` and
  `tracer_decode_attributed_share`. Each row of `ops.csv` names its kernel's module.
* The default profile of an AgentX replay holds a sample of its steps, so its digest gives no timeline, and its coverage
  phase by phase: `coverage` in the tool's result and `timeline` and `coverage` in `trace_digest.json` are null, and each
  of that file's `phases` has a `coverage` of its own.
* Under the PyTorch profiler a replayed kernel with no capture trace, as every one of vLLM's, no longer gets the module
  and op of an eager kernel of its name: it has its name only.

To profile with the PyTorch profiler as before, set `HYPERLOOM_PROFILER=pytorch` (see
[Workload variables](environment-variables/env-vars-workload.md)).

### Required: an agent in a folder named `engine` is given as `./engine`

After `--autonomous-agent` the word `engine` now stands for the engine. An agent of your own in a folder of that name in
the working directory, which `--autonomous-agent engine` started before, is given as `--autonomous-agent ./engine`.

### Required: a reader of the report's FINAL table reads the renamed column

In `MB-reports/MB-report.md`, the column `waived for the root` of FINAL's table is
`waived (the root, or a record of another node)`: FINAL holds the root to none of the speed refusals, and a
candidate whose value was recorded on another node to none of those that compare its cold start with that value.
A tool that finds the column by its heading must look for the new one. `MB-report.json` keeps its keys and gains
two for this, in every session whose FINAL runs: each FINAL candidate (`final.chosen` and `final.checks[].candidate`) has
`node`, the node its value was recorded on, and `carried`, what its record is worth on the node FINAL ran on: the
value the judgement that made the commit recorded, times that node's baseline over the baseline the value was read
against. Both are null unless the session's baseline was measured more than once. In such a session the column
`vs its record %` (`reproduction_pct`) is read against `carried`, and a cold start more than 5 % below it does
not reproduce the commit, on whichever node its value was recorded or measured again. A reader that refuses
unknown keys must accept both, and those of **AgentX accuracy** under
[session report fields and files that changed](#recommended-session-report-fields-and-files-that-changed).

### Required: a reader of a session's final gain reads it over the higher of two root values

FINAL measures the root again beside its candidates, and the gain it reports is over that value or the session's
baseline, whichever is higher, and no longer over the baseline alone:

* `gain_pct` is that gain in `outcome.final` and in `close.selection.checks[]` of `MB-reports/session_breakdown.json`,
  and in `final.checks[]` of `MB-report.json`. When the root could not be measured in FINAL, it is null.
* `outcome.final` gains `root_value`, what the root measured there. `close.selection` and `final` of `MB-report.json`
  gain `root`: the baseline, that value, the higher of the two (`reference`), and in `error` why the root was not
  measured. A reader that refuses unknown keys must accept these.
* The column `gain over baseline %` of FINAL's table in `MB-report.md` is now `gain %`, and the line above the table
  gives both root values.
* The gain CLOSE writes to the Recipe KB is that gain, and an AgentX record's `candidate_interactivity` and
  `baseline_interactivity` are the two values it compares. When the root could not be measured, an InferenceX
  record is written without `validated_e2e_gain`, and an AgentX one is not written (`root_not_measured`):
  `close.kb_write_back` and the `Recipe KB write-back` line of `MB-report.md` carry the reason.

FINAL takes one test of the root longer. In a session that runs in legs, that test is a step of its own, which a leg
that has no time for it leaves to the next.

### Recommended: a declared correctness fix counts on its repro cases alone

The rule gate no longer asks an LLM whether the defect a `fix_case` declares is reachable under the session's
workload. A fix counts once its repro case reproduces the defect on the candidate's parent and runs clean on the
candidate: a proven fix that the review would have refused, or could not answer for, now commits on FLAT and asks for
its fork on REGRESSED. The session records no `critic` LLM spend, so `scheduler_llm_usd` holds the judge's and the
patch resolver's calls only. Blackboards that hold `critic` usage records still read.

### Recommended: session report fields and files that changed

Besides the steps and files named in the entries above:

* **`MB-flow/`:** every session's directory now has this folder, the record of the session as a flow of its phases and,
  in a session that is to be swept, of its concurrency sweep; its `closed.json` says how the session last closed.
  A session an earlier version wrote has none, and `run --resume` and `final-only` refuse such a session as before; see
  [Required: finish in-flight sessions before upgrading](#required-finish-in-flight-sessions-before-upgrading).
* **The judge's view:** each branch row in `MB-judge.jsonl` shows `own_change`, what the branch changed since the
  commit it last followed, filled for running specialist branches only (empty for a stopped branch, the integration
  branch and a branch with no commit of its own since then), and, for a running specialist
  branch with such a commit, `own_change_from`, the commit that change is taken from, where it showed `similar_to`
  with a similarity score and an `identical` flag. Two branches repeat each other only when both `own_change` and
  `own_change_from` are the same; a branch re-rooted onto another commit does not repeat one with the same
  `own_change` on a different base. `MB_SIMILARITY_THRESHOLD` leaves the scheduling policy.
* **AgentX accuracy:** an AgentX session runs GSM8K on the root in PRELUDE, and ends there (`prelude_baseline_failed`)
  below the score InferenceX asks of the model (0.90 for most, 0.5 for one it does not name) or without a score, a
  combo `hyperloom enablement` handed over included; FINAL runs it for each other candidate, which must also stay
  within 5 percentage points of the root. In `final` of `MB-report.json` and the same document in `session_breakdown.json`, `close.selection`,
  `accuracy_passed` of an AgentX check is that test's verdict, `null` beside an `error`; the request error rate gate it
  held before is `error_rate_passed`. That key, `accuracy_score`, `accuracy_reason` and, beside the checks,
  `root_accuracy` are new in every session whose FINAL runs, whatever its workload: outside AgentX `accuracy_reason` is
  empty and the other three are `null`.
* **Phases:** a server boot is one `server_boot` phase; `server_boot.other`, `server_boot.weights_load`,
  `server_boot.compile` and `server_boot.graph_capture` are no longer emitted, and the default rule pack drops
  `sglang_cuda_graph_capture_end`.
* **Lost cards:** the `environment_changed` event of cards a test's sandbox kept, in `MB-decisions.jsonl` and in what
  the judge reads, has the reason `cards <ids> of node <node> lost`, where it said `node <node> quarantined`.
* **Versions:** the prompt and policy versions a new session's manifest records (`judge_prompt`, `scheduling`,
  `specialist_role`) change.
* **Logger name:** the session's MCP service logs as `hyperloom.mcp.server`, where it logged as
  `hyperloom.hosted.mcp_server`. Update a log filter or handler keyed on the old name.

### Recommended: the shipped rule pack is version 33

The shipped pack, `hyperloom/common/outside_facts/packs/default.yaml`, moves from version 32, the version 1.3.0 shipped,
to 33. It drops four entries no code reads any more, `sglang_cuda_graph_capture_end`, `short_prompt_check`,
`short_prompt_touch` and `upstream_pr_repos`, and the `node_gpu_id` name of its KFD topology entry, and it adds
`component_layout_loom`. A pack of your own named by `HYPERLOOM_RULE_PACK` that still holds the dropped entries loads,
and they are not read; it must add the new one
([Required: a rule pack of your own adds `component_layout_loom`](#required-a-rule-pack-of-your-own-adds-component_layout_loom)).
A `component_layout` entry may now add two fields, both optional, which the shipped `component_layout_aiter` states:
`repository`, the `https://` URL of the component's upstream repository, for a component whose wheel declares none,
and `tuned`, the patterns of the files an image rewrites in place (aiter's tuned tables, `aiter/configs/*.csv`), which
the comparison of an install with its upstream commit leaves out. A pack of your own loads without them; aiter from a
release wheel then names no upstream commit and stays out of the specialists' source base, as in 1.3.0.
A pack's `version` is recorded with what a session measures, so a new session records 33.

### Recommended: drop the variables this release no longer reads

Nothing reads these. Drop them from launchers, `.env` and `kernel-agent.env`:

* Hosted run: the host input variables listed in
  [the hosted run and the E2B sandbox backend are removed](#required-the-hosted-run-and-the-e2b-sandbox-backend-are-removed).
* Experience KB: `HYPERLOOM_KB_URL` (a session warns once when it is set), `HYPERLOOM_KB_TOKEN`, `HYPERLOOM_KB_HOME`,
  `LOCAL_KB_PLANNER_MODEL`, `LOCAL_KB_PLANNER_TIMEOUT_SECONDS`, `LOCAL_KB_PLANNER_MAX_OUTPUT_TOKENS`.
* RSI: `HYPERLOOM_RSI_AS_OF`, `HYPERLOOM_RSI_WRITE_ONLY`.
* Measurement: `HYPERLOOM_LONG_CONTEXT`; `HYPERLOOM_EVAL_MAX_TOKENS`, `HYPERLOOM_EVAL_PROBE`,
  `HYPERLOOM_EVAL_PROBE_MIN_SAMPLES` and `HYPERLOOM_EVAL_PROBE_LENGTH_RATIO`, which no point carried: the eval always
  runs with the former defaults, a 4096-token generation ceiling (16384 in an AgentX accuracy test) and the truncation
  probe on, tripping at 75% truncated after 128 samples. A hand-written point that sets one no longer changes the eval,
  and the name reaches the server's environment like any other unknown variable. `HYPERLOOM_EVAL_LIMIT`,
  `HYPERLOOM_EVAL_TASKS` and `HYPERLOOM_EVAL_TOKENIZED_REQUESTS` stay.
* Setup: `HYPERLOOM_WHEEL_REPO`, `HYPERLOOM_WHEEL_TAG`, `ROCM_PROFILER_HOTFIX_*`.
* Session: `GITHUB_TOKEN` and `GH_TOKEN`, unless something else in the workspace reads them. A `.env` that still sets
  them loads as before, without a warning.
* Partition sweep: `HYPERLOOM_PARTITION_MODE`, `HYPERLOOM_PARTITION_COUNT`, `HYPERLOOM_PARTITION_CU`,
  `HYPERLOOM_PARTITION_STREAMS_PER_PARTITION` and `HYPERLOOM_PARTITION_TOTAL_STREAMS`, which only the removed sweep
  script set.

`HYPERLOOM_AGENTX` is still read, but no longer chooses the workload; see
[`hyperloom-multibranch` and `--judge-interval-sec` are removed](#required-hyperloom-multibranch-and---judge-interval-sec-are-removed-one-branch-by-default).

### Recommended: a test fetches no InferenceX, and `INFERENCEX_REPO` is read by `install.sh` alone

1.3.0 checked the InferenceX commit of each test's sheet out into the test's own scratch, from
`<runner cache>/tools/InferenceX.git` when the session had filled it and from `INFERENCEX_REPO` or upstream otherwise.
No round ran that checkout: a round runs the InferenceX client of the inference_suite staging the session publishes
into the runner cache. The checkout and the store are gone.

* No test reads `INFERENCEX_REPO`, and a test no longer ends as `runner_start_failed: git fetch failed` where the
  repository cannot be reached. `install.sh` still fetches the pinned commit from it when it stages the client, so
  keep it where the installer needs a mirror. The session's publish of the staging into the runner cache is
  unchanged.
* `<runner cache>/tools/` is no longer written or read: delete it. The WARNING `the runner cache's InferenceX store
  was not filled` at a session's start is gone.
* Inside a test, `INFERENCEX_PATH`, and `benchmark.inferencex_path` in the point YAML a round writes into its run
  directory, name the InferenceX of that staging, `<runner cache>/inference-suite/<key>/inferencex/<commit>/`, where
  they named the test's checkout. It holds what a round runs, not the repository: the `infx` package's client, eval
  task, result aggregation and recorded acceptance lengths, `configs/amd-master.yaml` and the AgentX client
  environment, laid out as the repository's `inferencex-e2e/` is. An operator's benchmark script
  (`--benchmark-scripts-dir`) that reads another file below `$INFERENCEX_PATH`, such as
  `inferencex-e2e/benchmarks/*.sh`, no longer finds it: read it from a checkout of your own.
* A confined test no longer reads the directory `INFERENCEX_REPO` names.

A test's sheet still names the InferenceX commit (`tools.inferencex.commit`) and its signed result still records it
(`runner.inferencex_commit`), so a sheet's fingerprint is the one 1.3.0 computed.

### Recommended: check that `amd-smi` reports ECC counts

The measure runner reads GPU ECC counts only through `amd-smi`; the `rocm-smi` fallback is gone. On an image whose
`amd-smi` cannot report them for every visible card, the runner records `ECC counts could not be read ... there is no
ECC verdict` and no longer fails a test on new uncorrectable errors. Use an image whose `amd-smi` reports ECC counts
to keep that check.

### Recommended: remove `benchmark.speculative_draft_limits` from point YAMLs

The key is no longer validated or enforced; no shipped recipe declared it. A composition that damages a JSON flag
value no longer logs a `CORRUPTED` error.

### Recommended: PyYAML and packaging are base dependencies

`PyYAML>=6.0` and `packaging>=23.0` are now dependencies of the package itself, so `pip
install hyperloom-inference_optimizer` installs them and a `pip install --target` workspace gains them. The `[forge]`
extra no longer lists PyYAML. Before, a workspace installed with `pip install ... --target .` into a Python without
them could not run `hyperloom setup` or `hyperloom check`: both exited with `ModuleNotFoundError: No module named
'yaml'`, because they import the rule pack, which imports `yaml`, before installing anything. `hyperloom run`,
`final-only`, `review`, `inspect`, `enablement` and `conc-sweep` exited the same way even for `--help`, and with PyYAML
present on `No module named 'packaging'`, which they import on load to parse versions and specifiers (1.3.0 failed the
same way). An install that passes `--no-deps` must now provide PyYAML and packaging itself. Both import under a
Python other than the one whose pip filled the workspace: PyYAML falls back to pure Python where its compiled
extension does not load, and packaging is pure Python.

### Recommended: `run --resume` goes on from where the session stood

`hyperloom run --resume SESSION_DIR` takes the same arguments. What it does with a session changed:

* **It enters at FINAL alone** when the session's EXPLORE had ended and its FINAL was cut. Before, it ran EXPLORE
  again first, and ended at once with no FINAL when the deadline had passed; `final-only` was the way to finish
  such a session, and still works. A resume that enters at FINAL explores nothing: hours given to it with
  `--extend-hours` are not used, and a WARNING says so. FINAL then reads back the steps of its validation that had
  ended, from `MB-final/`, and runs the rest; under `final-only` too.
* **It is admitted over a session that closed after FINAL chose, when its concurrency sweep is still to run,** and runs
  the sweep alone. Before, it was refused with exit 2 ("already chose in FINAL"), which a session that chose and whose
  sweep is over, by a `conc-sweep` run by hand too, still gets.
* **Over a session whose FINAL chose nothing and whose sweep was cut, it runs the sweep alone.** Before, it explored
  again. Give `--extend-hours` to go on with the session. One started with `--max-hours 0` does not take that option:
  the `run --resume` after the sweep has ended explores again.
* **It does not ask again for a decided review,** of a map given with `--agent-directions` or of one the session made
  and has not handed out, while the map and the dossier are unchanged. A launcher that approved the same review at every resume must stop doing so, or take
  exit 2 from `hyperloom review`: with no review pending, it answers `the review is already approved`. To have a
  rejected map reviewed again, edit it before the resume: unchanged, the session ends with `review_rejected` again,
  or, for a map the session made, opens no share branch.
  A decision given on a machine that does not read the map and the dossier at the session's paths cannot be held to
  them: until a run has read it, it stands for the files as they are, edited since or not.
* **Component agents go on from what their last branches left,** with no second mapping when a branch of theirs
  left a map or a plan to go on from, or when their shares of the session's map were handed out; an agent that
  closed all it was given gets no branch. Before, the agents were mapped again from the settings, as they still are
  in a session whose last round was over, which starts a new one.
* **A killed session gets back the time it was down, and at most a minute more:** its driver writes its clock a
  minute apart. Before, it also got back the time between its last decision and the kill. A session that was
  stopped is as before.
* **A merge test an earlier run left with no answer is offered once more on its head.** A run that ends takes its
  merge tests back. Before, each commit whose merge test was running then was not offered again on that
  integration head, and waited for another merge to move the head with its gain never measured, or measured once
  and never landed. An AgentX session first tests the commits it has ready in one merge, and each of them alone
  when that merge is not kept. The next run now makes those single tests too, where the run ended before they
  started.

A resume on another node than the one that measured the baseline measures the root and the integration head again
there first. A resume in another image, on another count of cards or from another base launch is refused (exit 1),
on the node that measured the baseline too, where such a resume ran before.
A node is known by `NODE_NAME`, or by the hostname when that is not set, and a container has a hostname of its own: a
resume in a new container on the same machine measures again too. To keep the baseline there, give the first run and
the resume the same `NODE_NAME`, or the containers the same hostname.
The session's deadline does not cut these tests, as it does not cut FINAL: where they leave EXPLORE no time, the
resume goes on to FINAL. A leg that is told its time (`HYPERLOOM_LEG_UNTIL`) and has too little of it for them starts
none of them and exits 1: its `error` says how many minutes a leg needs, and the session can still be resumed. A
leg that measured them and then ended no other test exits 1 in the same way, and not 75.
What CLOSE hands on after such a move (the record it writes to the Recipe KB and the search tree)
reads each recorded value over the baseline of the leg that recorded it, never over another node's.
A branch's lead over the integration head, and how far a branch lies behind it, are read after such a move from
the two as a pair: both as the session held them when the later of the two was made, carried to the latest
baseline. So a branch an earlier leg recorded stands beside the head as that leg recorded it, and a branch of the
later leg, one that has not committed yet included, reads against values of the later node; a head an earlier leg
recorded does not lead a head measured again on the later node by what the two nodes differ by. That is how the
stranded leads the judge is told and the integrator tests once more are read, what a specialist that asks for its
branch to follow the head is told, and the stranded leads of the session breakdown. The frontier score reads a
branch's head as the session holds it now, carried to the latest baseline.

A `final-only` on another node than the one that measured the session's latest baseline measures the root and the
integration head again there too, before FINAL, so the gains it reports are over a baseline of its own node. This
includes the node the session started on, once a resume measured the baseline elsewhere. A baseline that cannot be
measured there ends the command with no FINAL and exit 1, and the session can still be finished or resumed. On
another count of cards or from another base launch a `final-only` is not refused: FINAL reads its candidates
against the baseline as it is recorded, and a WARNING says so.

### Recommended: give a session with component agents the time one iteration needs

A component agent's branch now opens only when the agent would have `--agent-share-minutes` (63 by default) before
its cutoff, with three minutes counted for its start. In a shorter run of EXPLORE no component agent's branch
opens, and the session says why (a SHARE decision, `too little time left for a component agent's branch`, and a
WARNING). A mapping branch does not open either where its shares would have less than that option asks. Before,
the branch opened and the agent ended at once with nothing run, so the outcome of such a session
is the same and its record is plainer. Give the session, or each leg of it, that time plus its baseline and three
tests of the workload, or set `--agent-share-minutes 0` to open the branches whatever the time.

### Optional: give the specialists domain notes with `--reference`

The specialist role prompt keeps the session's protocol and rules and no longer carries built-in ROCm, SGLang and
aiter tuning experience or the xDiT method section; it is about a third of its former length. To give the specialists
such notes, pass them as reference material with `--reference NAME=DIR`.

### Optional: compare compute-partition modes by hand

`scripts/partition_mode_sweep.py` is removed. To compare partition modes, set each mode with `amd-smi` and run the
benchmark per mode by hand. The session's `--compute-partition-mode` check is unchanged.

### Optional: new commands, options, variables and files

A session that uses none of these runs as before. Two of them every session on this machine's cards now writes:
`MB-toolbox/baseline-environment.json` and the key `node` in `MB-report.json`.

* **A command:** `hyperloom workflow run|status FLOW` (several Hyperloom commands as one flow).
* **Options of `run`:** `--max-rounds N`, and the word `engine` after `--autonomous-agent`.
* **Variables:** `HYPERLOOM_ENGINE_ROOT` (a checkout of the engine for that word to stand for, in place of the
  clone's or the installed wheel's own),
  `HYPERLOOM_LEG_UNTIL` (when the leg a session runs in is over), `HYPERLOOM_LEG` and `HYPERLOOM_LEG_BEFORE` (the
  names of that leg and of the leg before it), and `HYPERLOOM_NODES` (a file of a session's other nodes).
  * **A node's own program signs in with what its entry names:** the program a node's line starts with is
    started without the session's credentials. A variable it needs that reads as a credential, other than the
    socket of an `ssh`'s agent, is named in that node's `client_env`; a node whose line cannot sign in fails its
    proof when the session starts, with the program's own words (see
    [A session on several nodes](../how-to/run-multibranch.md#a-session-on-several-nodes)).
* **Files in a session's directory:** `MB-scheduling/MB-alive` (the driver's sign of life), `MB-final/` (FINAL's
  steps, made when FINAL has one to keep: a new session's directory has no empty one),
  `MB-toolbox/nodes/nodes.json` (a session's other nodes and their proofs),
  `MB-toolbox/baseline-environment.json` (what the baseline was measured on, the node among it; a session on this
  machine's own cards writes it, and a resume and a `final-only` read it) and, under the agent plans, `warm/pass.json`
  (how the dossier pass of a mapping branch ended) and `warm/openings.jsonl` (which agent each branch is for).
  A session an earlier version wrote has none of them, and `run
  --resume` and `final-only` refuse such a session as before; see [Required: finish in-flight sessions before
  upgrading](#required-finish-in-flight-sessions-before-upgrading).
* **In reports:** the session's flow record says how many points of the concurrency sweep were left for want of time,
  which the sweep's report marks `skipped_budget`; a point's row names the node its test ran on; and each FINAL
  candidate in `MB-report.json` has `node` and `carried`.

---

## Upgrading from 1.2.1

### Required: `hyperloom optimize` is removed; sessions are started with `hyperloom run`

`hyperloom run` is the one command that starts a session. `hyperloom optimize`,
`hyperloom recover`, `hyperloom session breakdown`, `hyperloom session events`
and `hyperloom session state` are unknown commands: `hyperloom` prints its usage
on stderr and exits 2. A session directory `hyperloom optimize` wrote is not read
by this release: no command continues it, recovers it, finishes it, rebuilds its
breakdown or reads its state, so finish such a session under the release that
started it (see
[finish in-flight sessions before upgrading](#required-finish-in-flight-sessions-before-upgrading)).

A script or launcher that ran `hyperloom optimize` moves to `hyperloom run` with
the tables below. The options of `run`, their defaults and the session's
environment are in [Run a Hyperloom session](../how-to/run-multibranch.md).

#### Commands

| Before | Now |
|---|---|
| `hyperloom optimize --model M ...` | `hyperloom run --model M ...`. It opens one branch; `hyperloom-multibranch run` is the same command with four (`--max-branches`). |
| `hyperloom optimize --resume-from DIR` | `hyperloom run --resume DIR`, for a session that stopped before FINAL. Beside `--resume` it takes only `--extend-hours`, `-v`, `--launch-info-file`, `--degraded-kb` and `--apply-gpu-power-settings`; the session keeps the settings its manifest holds. |
| `hyperloom recover --session-dir DIR` | Removed. `hyperloom final-only DIR` runs FINAL and CLOSE over a session that ended before FINAL, a killed one included, and writes its report and breakdown. |
| `hyperloom recover --confirm-scope-gone`, `--confirm-stopped` | Removed. A run over a session that another process holds exits 3 and names the lock file `MB-final-only.lock` or the processes; a lock file whose pid is gone is deleted by hand. |
| `hyperloom session breakdown` | Removed. CLOSE writes `MB-reports/session_breakdown.json`, and `final-only` writes it again. |
| `hyperloom session events`, `hyperloom session state` | Removed. Read `MB-logs/MB-scheduler.log`, `MB-scheduling/MB-decisions.jsonl` and, once CLOSE has run, `MB-reports/MB-report.json`. |
| `hyperloom conc-sweep SESSION_DIR` | Kept as a command; it is `hyperloom-multibranch conc-sweep` and sweeps a closed session's root and the commit FINAL chose over concurrency, refusing an optimize session's directory (exit 2). A session `hyperloom run` started is swept after its CLOSE by itself; by hand the command takes `--conc-sweep-concs`, `--conc-sweep-parallel`, `-v`, `--launch-info-file` and `--degraded-kb` (see [below](#required-hyperloom-conc-sweep-sweeps-a-multi-branch-session)). |
| `hyperloom optimize --enablement ...` | `hyperloom enablement --model M ... --out DIR` repairs a combo whose baseline does not serve, before the session; give `DIR/handover/base_launch.json` to `hyperloom run --reference-script`. A session repairs nothing: a baseline that does not serve ends it in PRELUDE (`prelude_baseline_failed`). |
| `hyperloom optimize --quantize ...` | `hyperloom quantize`, then `hyperloom run` on the model it writes; see *Quantization* below. |

#### Flags of `hyperloom optimize`

Each of the 107 flags `hyperloom optimize` took in 1.2.1 is in exactly one of the
three tables below, but for the 20 that went with
[multi-node optimization](#required-multi-node-optimization-is-removed),
[the PrimaTune predictor](#required-the-primatune-predictor-is-removed) and
[the external GPU comparison](#required---compare-against-gpu-and-the-external-gpu-comparison-are-removed).
Given to `hyperloom run`, a flag of the last table, or one of the second in its
old form, is a usage error (exit 2).

**Kept under the same name (32).** Only `--model` is required: every other
workload option `run` is not given takes its default or is detected from the
checkpoint and the machine's cards, and the session logs each value with where it
came from.

| Flag | In `hyperloom run` |
|---|---|
| `--model` | Required. The short form `-m` is not taken. A path, or an id found under `HL_MODEL_BASE` or in the Hugging Face cache. |
| `--framework` | Default: the one a base launch record given as `--reference-script` was resolved for, else the one whose package this machine holds. |
| `--gpu-type` | Default: the label of this machine's cards. Any name is accepted, in any case. |
| `--tp` | Default: the TP the session's base launch resolves to on this machine's cards. |
| `--ep` | Default: the base launch's when `--tp` is not given or `--reference-script` is, else 1. |
| `--conc` | Default 64 for `--workload inferencex`; an `agentx` workload must give it. |
| `--isl`, `--osl` | `--workload inferencex` only; default 1024 each. |
| `--precision` | Default: the precision the checkpoint's `config.json` names; required when it names none. |
| `--max-hours` | Default 2, 0 for no limit. |
| `--extend-hours` | Beside `--resume` only: moves the deadline N hours later, a positive number. |
| `--reference-script` | A local file only, a shell launch script or a base launch record; a URL is not taken. |
| `--inferencex-commit` | Unchanged. |
| `--launch-info-file` | The same keys; `manifest` names `MB-manifest.json` and `run_log` names `MB-logs/MB-scheduler.log`. |
| `--degraded-kb` | No Recipe KB: `KB_STORE_URL`, `KB_STORE_TOKEN` and `KNOWLEDGE_LOCAL_ROOT` are not read. |
| `--enable-conc-sweep`, `--no-enable-conc-sweep` | On by default: the sweep runs after CLOSE. |
| `--conc-sweep-concs` | Unchanged. |
| `--xdit-model-name` | Required by, and only taken by, `--workload scriptable` with `--framework xdit`. |
| `--max-latency-ms` | `--workload scriptable` only: a test whose mean end-to-end latency is over N ms, or that reports none, is refused whatever it gains, and root tests over it fail PRELUDE (`baseline_over_latency_budget`). |
| `-v`, `--verbose` | A switch for debug logging; `-vv` is the same as `-v`. |
| `--framework-path` | `--framework custom` only, which requires it: the operator's checkout, snapshotted once at start, that every test runs a copy of; only a session measured on this machine's cards takes it. For any other framework it is refused; pin the session's root to a checkout with `FRAMEWORK_REPO_PATH=DIR` in the environment instead, at its `HEAD` (unset, the installed package is the root). |
| `--benchmark-scripts-dir` | `--framework custom` only, which requires it: the directory of the operator's script, `custom_<gpu-type>.sh`, else its only `.sh`. Refused for any other framework. |
| `--extra-env` | `--framework custom` only: a variable every test gives the operator's script, repeatable. Refused for any other framework, where the server's environment is fixed in a launch script given as `--reference-script`. |
| `--max-power-w` | The serving cards' mean power, summed over the GPUs one test serves on, not the machine: a test over it, or that reports no power, is refused. Not taken by a `scriptable` workload. See [Power budget](../how-to/run-multibranch.md#power-budget). |
| `--gpu-power-cap-w`, `--gpu-perf-level`, `--gpu-sclk-max-mhz`, `--compute-partition-mode`, `--node-power-management`, `--node-power-limit-w`, `--allow-shared-npm-node` | Declarations: every test's runner refuses to measure on cards that differ, and a session sets none of them but the power cap and the performance level under `--apply-gpu-power-settings`. Set the cards with `amd-smi set`, and Node Power Management on the BMC, before the run. See [Declared GPU settings](../how-to/run-multibranch.md#declared-gpu-settings). |
| `--apply-gpu-power-settings` | Sets the declared power cap and performance level on the cards of the command's integer visible-device mask, and puts back what they were at when the command ends. It is the command's, not the session's: `run --resume`, `final-only` and `conc-sweep` each take it again. Not taken with `--measurement hosted` or by `hyperloom enablement`. See [Letting the command set the cards](../how-to/run-multibranch.md#letting-the-command-set-the-cards). |

**Renamed, or given another way (9).**

| Flag | Now |
|---|---|
| `--resume-from DIR` | `hyperloom run --resume DIR`. |
| `--claude-model NAME` | `CLAUDE_MODEL` in the environment. |
| `--codex-model NAME` | `CODEX_MODEL` in the environment. |
| `--specialist-model NAME` | The model variable of the specialists' backend: `CLAUDE_MODEL`, `CODEX_MODEL`, or `DSH_MODEL` under `HYPERLOOM_AGENT_BACKEND=deepseek`. |
| `--max-per-gpu-power-w GPU_ID W` | `--max-per-gpu-power-w W`, given once: one ceiling on the mean power of each card a test serves on, whichever cards it is given. The two-value form is a usage error. |
| `--framework-version V` | `FRAMEWORK_VERSION=V` in the environment, the version the session's Recipe KB identity records; unset, the installed package's. |
| `--max-model-len N` | `MAX_MODEL_LEN=N` in the environment (`--workload inferencex`). |
| `--custom-specialist-prompt-file FILE` | `--specialist-prompt FILE`, repeatable. Each file is the direction of one branch, which opens where EXPLORE starts, within `--max-branches`; the judge does not stop it before its first judged tests. It registers no specialist type and takes no `--custom-specialist-description`. |
| `--enablement {off,launch,eval,all}` | `hyperloom enablement` before the session (see the table above). It repairs boot and accuracy failures alike; `off` is what a session does by itself. |

**Removed (46).** Nothing in `hyperloom run` takes their place unless the table
says so.

| Flag | What to do instead |
|---|---|
| `--target-gain`, `--target-tput`, `--target-baseline-dir`, `--target-roofline` | Nothing: a session runs until its budget is spent or the judge stops it (`judge_stopped`). |
| `--quantize`, `--quantize-scheme` | Run `hyperloom quantize` first; see *Quantization* below. |
| `--no-kernel` | Nothing: there is no kernel phase (see *Kernel optimization* below). |
| `--no-framework-agent`, `--no-framework-local-explore` | Nothing: specialists change server arguments, environment variables and source alike, unless the session is started with `--no-source-changes`. |
| `--allow-mm-text-fallback` | Nothing. |
| `--phase-budget-prelude-pct`, `--phase-budget-framework-pct`, `--phase-budget-kernel-pct`, `--phase-budget-close-pct` | Nothing: EXPLORE runs until the time FINAL and CLOSE need is all that is left. |
| `--plateau-explore-keep-gain`, `--plateau-explore-empty-streak`, `--plateau-explore-lookback` | Nothing: the judge stops branches that stall. |
| `--max-ticks`, `--tick-interval-sec`, `--closing-grace-sec` | Nothing. `--judge-interval-sec` sets how often the judge is asked. |
| `--skip-variants` | Nothing. |
| `--force-resume`, `--reset-state` | Nothing. |
| `--session-dir` | Nothing: the session directory is created under `USER_DATA_PATH` and named on the launch line. |
| `--server-args` | Fix the server's arguments in a launch script given as `--reference-script`. |
| `--gpus-per-node` | Nothing: the session reads this machine's cards. |
| `--profile-osl` | Nothing. |
| `--model-class` | Nothing. |
| `--enable-roofline`, `--research-scout`, `--research-scout-interval`, `--static-recon`, `--recipe-sediment` | Nothing: PRELUDE profiles the root, and its trace digest briefs the specialists. |
| `--research-lane-capacity`, `--gpu-specialist-capacity` | `--max-branches` caps the specialist branches, `--max-parallel-tests` the tests at once and `--dev-leases` the dev sandboxes lent to specialists. |
| `--no-warm-replay`, `--warm-replay-min-confidence` | `--degraded-kb` turns the Recipe KB off, its warm start included. |
| `--degraded-pr` | Nothing. |
| `--orch-prompt` | Nothing: there is no Orchestration role. |
| `--custom-specialist-description`, `--specialist-mcp-config` | Nothing. |
| `--specialist-max-turns` | Nothing: no limit counts a specialist's turns. |
| `--benchmark-config` | `--workload agentx` with `--agentx-duration-sec` and `--agentx-objective`. |
| `--docker-image` | Name the image the session runs on in `HYPERLOOM_ACTIVE_IMAGE_REF` and `HYPERLOOM_ACTIVE_IMAGE_DIGEST`. |
| `--no-agentx-accuracy` | Nothing. |
| `--streams-per-partition` | Nothing. |

#### Quantization

A session no longer quantizes its model. Quantize first, then optimize the
quantized model:

```bash
hyperloom quantize --prompt "fp8 global scheme, fp8 kv_cache, exclude lm_head" \
  --workspace /data/quantize/my-model --quark-root /opt/amd/Quark
hyperloom run --model <quantized_model_dir> --precision fp8
```

`hyperloom quantize` prints a JSON summary on stdout when it ends;
`quantized_model_dir` is the model to give `hyperloom run`. When its `status` is
`failed` the command exits 1 and there is no model, so no session is started. A
`--quantize-scheme` name (`fp8`, `ptpc_fp8`, `mxfp4`, `mxfp4_fp8`) is written into
the prompt instead. Exit code 4 and the `QUANTIZATION_SKIPPED:` line no longer
exist, and `HYPERLOOM_QUANTIZE_ENABLED` is not read: drop it. See
[Quantize a model with AMD Quark](../how-to/quantization-quark.md).

#### Kernel optimization

A session has no kernel phase. A kernel-level change is a specialist's, made on
its branch as a source patch or as a `knob_tune` sweep of a compile-time kernel
parameter, and measured end to end like any other change. GEMM row tuning is
removed. KernelForge (`forge-fuse`, `forge-loop`) is offered to the specialists
only when `--dev-leases N` lends them dev sandboxes to run it in. GEAK is no
longer a kernel backend (see
[Required: GEAK is no longer installed or a kernel backend](#required-geak-is-no-longer-installed-or-a-kernel-backend)).

#### Session files and exit codes

| `hyperloom optimize` | `hyperloom run` |
|---|---|
| `$USER_DATA_PATH/<model>/<UTC>/` | `$USER_DATA_PATH/<model>/MB-<UTC>-<id>/` |
| `manifest.json` | `MB-manifest.json` |
| `stop_reason` in `state.json` | `stop_reason` in `MB-reports/MB-report.json`, with the commit FINAL chose (`final`) and any `error` |
| `reports/` | `MB-reports/`: `MB-report.md`, `MB-report.json`, `session_breakdown.json` and the concurrency sweep's files |
| `session_breakdown.json` | `MB-reports/session_breakdown.json`: its `outcome` (`status`, `stop_reason`, `stage_reached`, the baseline and the final value) and `metadata` are laid out as a single-lineage breakdown's; the sections a tree of branches has nothing for, such as `timeline`, are absent |
| The run log `run_log` named | `MB-logs/MB-scheduler.log` |
| Exit codes 0 to 4 | Exit codes 0 to 3: 0 the session ran its course, 1 it failed or was stopped, 2 a usage error, 3 another process holds the session. There is no 4. |

### Required: the `INFERENCE_OPTIMIZER_*` environment variables are renamed `HYPERLOOM_*`

Every environment variable Hyperloom still reads under the `INFERENCE_OPTIMIZER_` prefix is now spelled with
`HYPERLOOM_`, with the same meaning and default. The old names are not read: a variable set under its old name is
ignored, and a `.env` line with the prefix is no longer loaded. Rename each one in your shell profile, `.env`,
launcher, container spec or CI job. The distribution name `hyperloom-inference_optimizer` is unchanged.
`install.sh` writes the new name into the kernel-agent env file but leaves the old line there: re-run `install.sh`,
then delete the `INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS` line from that file.

| 1.2.1 name | New name |
|---|---|
| `INFERENCE_OPTIMIZER_AGENT_BACKEND` | `HYPERLOOM_AGENT_BACKEND` |
| `INFERENCE_OPTIMIZER_AITER_JIT_DIR` | `HYPERLOOM_AITER_JIT_DIR` |
| `INFERENCE_OPTIMIZER_BENCHMARK_SILENCE_TIMEOUT_SEC` | `HYPERLOOM_BENCHMARK_SILENCE_TIMEOUT_SEC` |
| `INFERENCE_OPTIMIZER_BENCHMARK_TIMEOUT_SEC` | `HYPERLOOM_BENCHMARK_TIMEOUT_SEC` |
| `INFERENCE_OPTIMIZER_BOOT_BUDGET_SEC` | `HYPERLOOM_BOOT_BUDGET_SEC` |
| `INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR` | `HYPERLOOM_CURRENT_SESSION_DIR` |
| `INFERENCE_OPTIMIZER_EXTRA_ENV` | `HYPERLOOM_EXTRA_ENV` |
| `INFERENCE_OPTIMIZER_FORCE_PYTHON` | `HYPERLOOM_FORCE_PYTHON` |
| `INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS` | `HYPERLOOM_FRAMEWORK_SOURCE_ROOTS` |
| `INFERENCE_OPTIMIZER_SKIP_APT_BOOTSTRAP` | `HYPERLOOM_SKIP_APT_BOOTSTRAP` |
| `INFERENCE_OPTIMIZER_SKIP_TORCH_GATE` | `HYPERLOOM_SKIP_TORCH_GATE` |

`HYPERLOOM_CURRENT_SESSION_DIR`, `HYPERLOOM_BOOT_BUDGET_SEC` and `HYPERLOOM_EXTRA_ENV` are set by the session for
the rounds it starts; a tool outside Hyperloom that read them from a round's environment reads the new names. Other
`INFERENCE_OPTIMIZER_*` names this guide lists as no longer read stay unread under either spelling.

### Required: finish in-flight sessions before upgrading

A session is resumed by the release that wrote it. `hyperloom run --resume`,
`final-only`, a restart of a hosted run and `kernelforge forge-loop --resume`
are not supported on a session an earlier release wrote: finish it under that
release, or start a new one. A session `hyperloom optimize` wrote is not read by
any command of this release (see
[`hyperloom optimize` is removed](#required-hyperloom-optimize-is-removed-sessions-are-started-with-hyperloom-run)).

`run --resume` and `final-only` refuse a multi-branch session whose
`MB-manifest.json` records another tree (`code_version`: the package version
and the commit), 1.2.1's included, before anything is written to it, exit 2:

```text
hyperloom: error: the session in SESSION_DIR was written by Hyperloom 1.2.1 at commit 'COMMIT' and this is VERSION at commit 'COMMIT'. A session is resumed only by the tree that wrote it: finish it under that tree, or start a new session.
```

A manifest this release cannot read at all is refused, exit 2, with
`SESSION_DIR is no multi-branch session that ran: ...` instead. A restart of a
hosted run that takes such a session over ends the run with the same reason in a
final `exit.json`, exit 2. The commit is compared because the package version
alone does not tell two trees apart: it is the same at a release tag and after
it. Nothing else of the manifest is compared. `conc-sweep` does not compare the
tree: it refuses such a session by the base launch it froze (see
[the session's base launch](#required-the-sessions-base-launch-moved-to-hyperloomlaunch-and-its-digest-to-base_launchdigest)).

### Required: the modules only `hyperloom optimize` ran are removed

With `hyperloom optimize` gone, so are the modules only it ran: the Coordinator
loop with its phases, roles, policies, message bus, state and prompts
(`hyperloom.orchestrator.loop`, `phases`, `roles`, `policy`, `bus`, `state`,
`prompts`), its kernel, enablement, executor, knowledge and specialist modules,
the optimize session's breakdown exporter, workflow contract, session layout and
SQLite store, LLM-call ledger and action surfaces
(`hyperloom.inference_optimizer.breakdown`, `session`, `trace`, `protocol`), the
host fingerprint probe (`hyperloom.common.platform_probe`), which was the last
reader of `HYPERLOOM_GPU_POWER_SETTINGS`, and the helpers only those modules
called (`hyperloom.common.framework_arm`, `profile_args`, `url_safety`,
`hyperloom.rounds.git`, `hyperloom.trace_analysis.trace_selfcert`,
`hyperloom_common.patch_apply`). No `hyperloom` command, flag, operator setting
or multi-branch artifact changes; out-of-tree Python that imports one of these
modules fails with `ModuleNotFoundError`.

* `python -m hyperloom.measure.runner.native.knob_tune`, the knob sweep the
  Coordinator's agents ran, is removed; a multi-branch specialist sweeps a
  compile-time kernel knob through the `knob_tune` analysis tool.

* `hyperloom-kb-collect --mapping hyperloom-sbd-v6` exits 2 with
  `hyperloom-kb-collect: cannot read collection mapping hyperloom-sbd-v6: ...`:
  the mapping read an optimize session's `session_breakdown.json` and is no
  longer shipped. A multi-branch session publishes its Experiences itself,
  through a mapping that fingerprints a config change exactly as
  `hyperloom-sbd-v6` did, so a change an optimize session already measured
  lands in the same Repeat Group.
* `workload_signature` moved from
  `hyperloom.inference_optimizer.breakdown.session_facts` to
  `hyperloom.blackboard.knowledge.breakdown`.
* The wheel no longer ships the breakdown skill
  (`hyperloom/inference_optimizer/breakdown/SKILL.md`) and its JSON contracts,
  the Coordinator's prompt fragments (`hyperloom/orchestrator/prompts/`), or the
  host-side evidence probe (`hyperloom/inference_optimizer/assets/host_probe/`).
* The round-library code only the Coordinator reached is removed too: the
  modules `hyperloom.rounds.accuracy_gate`, `.task_progress`,
  `.benchmark_config`, `.aiter_shape_lookups`, `.workload.agentx_preflight` and
  `.workload.agentx_report`; the subprocess watchdog of
  `hyperloom.rounds.subprocess_kill` (`run_with_session_kill`,
  `kill_my_spawned_server`, `RoundWatch`); the GEAK handoff resolvers of
  `hyperloom.rounds.gpu.gpu_pin` (`resolve_gpu_pin`, `resolve_handoff_*`,
  `coerce_tp`, `resolve_serving_fidelity`); the session reap and GPU handoff of
  `hyperloom.rounds.serving.server_lifecycle` (`reap_orphaned_servers`,
  `free_gpus_for_handoff`) and the config readers of `.server_argv`
  (`config_point`, `config_server_argv`, `config_launch_env`); the cache probe,
  baton scan and registry-mismatch recovery of `hyperloom.rounds.aiter_jit`, and
  `prepare_serving_so_once` and `under_host_lock` of `.aiter_serving_once`; the
  failure attribution of `.failure_evidence`; the readers and correctness-fix
  rules of `.runtime_findings`, whose `runtime_findings.json` a round still
  writes as before; `is_valid_measurement` of `.benchmark_result`;
  `prepare_grid_benchmark_config` of `.workload.workload_envs`; and the grid's
  progress notes. `SCRIPTABLE_QUALITY_LIMITS` and `quality_gate_passed` are in
  `hyperloom.measure.accuracy` (`quality_gate_passed` takes the gate alone and
  fails a missing one) and `composed_benchmark_timeout_sec` in
  `hyperloom.rounds.subprocess_kill`; `run_suite_round` and
  `run_grid_suite_round` take no `on_poll`. The wheel no longer ships `hyperloom/rounds/configs/agentx_sglang.yaml`,
  an AgentX sample nothing read.
* Names in `hyperloom.common` that nothing but their tests called are removed:
  the modules `hyperloom.common.subprocess_bridge` and
  `.agent_runtime_requirements`; `agent_cli.resolve_claude_executable`;
  `deadline.seconds_until`, `.stop_was_asked_for` and `Deadline.tightened_to`;
  `dep_checkouts.resolve_e2e_runner`; `gain_math.graded_gate_row`,
  `.gain_pct_or_zero` and `.incremental_gain_pct`;
  `failure_signature.runnable_decision`, `.is_targeted_build_candidate` and
  `.DEVICE_MEMORY_SHORTFALL_LINE`; `env_safety.is_allowed_external_env_key` and
  `.redact_file_in_place`; `codex_session.resolve_codex_sandbox_mode` and
  `.probe_codex_sandbox_capability`; `gpu_partition.PartitionModel`,
  `.read_partition_mode` and `.observe_partition`;
  `model_paths.model_identity_candidates`, `.model_identities_match` and
  `.resolve_session_model_path`; `perf_metric.agentx_active`,
  `.output_tput_of`, `.total_tput_of`, `.stamp_output_per_gpu`,
  `.with_output_per_gpu`, `.power_veto_reason`, `GradedComparison`,
  `GradingAnchor`, `VERDICT_KEEP` and `VERDICT_REVERT`;
  `provenance.build_provenance`, `.detect_stack_fingerprint`, `.detect_image`,
  `.server_args_hash`, `.detect_kineto_backend` and `PROVENANCE_VERSION`;
  `launch_log_evidence.split_launch_flags`, `.launch_flag_setting_name` and
  `.settings_the_engine_rewrote`; `overlay.overlay_is_loadable` and
  `.validate_overlay_pythonpath`; `workload_defaults.DEFAULT_PRECISION`;
  `DeclaredPowerSettings.as_record`; and the session-report half of
  `hyperloom.common.isolation.agent_isolation` (`IsolationReport`,
  `agent_isolation_report`, `announce_agent_isolation`,
  `session_isolation_lines`). `HYPERLOOM_CLAUDE_CLI_PATH` pinned the Claude CLI
  `hyperloom optimize` ran in 1.2.1 and is no longer read: put the Claude CLI on
  `PATH` and drop the variable from `.env`. An agent sandbox that runs unconfined now logs the same one
  WARNING per process an unconfined specialist launch does (`agents run
  unconfined on this host, as before: ... (<reasons>)`), in place of a line
  naming specialists and sandboxes apart; the session's own start-up WARNING
  and its `agent_isolation` record are unchanged.

* The detached targeted-build driver and the single-branch native-build entry
  are removed: `python -m hyperloom.build_runtime.targeted_build` (and its
  `plan.json`/`result.json` attempt files), `BuildHandle`, `spawn_build`,
  `classify_build_exit`, `ensure_build_dead`, `kill_build_pgroup`,
  `load_result_json` and `run_aiter_build`, `run_sgl_kernel_build` and
  `run_vllm_source_build` of `hyperloom.build_runtime.targeted_build` (run
  `AiterBuild`, `SglKernelBuild` or `VllmBuild` with `.run()`, or
  `build_wheels`); `FrameworkRuntime`, `build_novelty_key`,
  `normalize_failure_class`, `COMPONENTS`, `FAILURE_CLASSES`, every
  `to_state`/`from_state` of `hyperloom.build_runtime.build_actions` and
  `.stack_actions`, and `BuildResult.runtime` (`ProvisionResult.runtime` and
  `.installed_versions` are replaced by `ProvisionResult.python_path`); the
  `AtomAdapter`, `LlamacppAdapter` and `LoomAdapter` of
  `hyperloom.build_runtime.adapters` (`get_adapter` gives those frameworks
  the `NullAdapter`), and `source_import_root`; the modules
  `hyperloom.frameworks.native_builds`,
  `hyperloom.measure.runner.native.session_engine` and
  `hyperloom.rounds.candidate_builds`, and `tune_native_builds` of
  `hyperloom.measure.runner.native.session_builds`. `TreeBuild` is in
  `hyperloom.measure.runner.native.session_builds`; `TreeBuildStatus` is
  removed, and a build's status is
  `hyperloom.measure.runner.native.session.BuildStatus`, which has the same
  three values. `OptionVerdict` is in
  `hyperloom.toolbox.option_reviews`. A runtime trial no longer refuses a
  venv whose interpreter reports no `site-packages` directory.

### Required: agents load the `hyperloom-run` skill; the optimize skill, the forge demo and optimize's variables are removed

The agent instructions `hyperloom/inference_optimizer/SKILL.md` and that
package's `README.md` are no longer shipped, and `HYPERLOOM_SKILL_PATH` is no
longer written by `hyperloom setup` or read: delete the line from `.env`. A
prompt or launcher that names the old file, or `@${HYPERLOOM_SKILL_PATH}`, loads
the `hyperloom-run` skill by name instead. A wheel install puts it in
`.agents/skills/`, `.claude/skills/` and `.cursor/skills/`; a source checkout
loads `@src/hyperloom/skills/hyperloom-run/SKILL.md`. The demo skill
`hyperloom-qwen3-14b-fp8-12h-forge` is removed; `hyperloom-qwen3-8b-3h`,
`hyperloom-qwen3-14b-fp8-12h` and `hyperloom-custom-advanced` launch
`hyperloom run` through `hyperloom-run`.

These variables are no longer documented or listed in `.env.template`: only
`hyperloom optimize` read them, and a `hyperloom run` session ignores them, so
drop them:

* the kernel phase's GEAK budget: `GEAK_E2E_TIMEOUT_S`, `GEAK_BUDGET_MARGIN_S`,
  `GEAK_MIN_RUN_S` and `GEAK_FLUSH_GRACE_S`;
* its GEMM tuning: `HYPERLOOM_GEMM_SHAPE_CAPTURE`,
  `HYPERLOOM_GEMM_SHAPE_CAPTURE_TIMEOUT_SEC` and `HYPERLOOM_GEMM_PAIRED_PAIRS`;
* its fusion lane: `HYPERLOOM_SKIP_FUSION`, `FORGE_FUSION_TIMEOUT`,
  `FORGE_FUSION_MAX_TURNS` and `HYPERLOOM_FUSION_KEEP_PCT`;
* the Coordinator's phases: `INFERENCE_OPTIMIZER_CYCLE_HOURS`,
  `INFERENCE_OPTIMIZER_KERNEL_IDLE_MAX_TICKS`,
  `INFERENCE_OPTIMIZER_KERNEL_IDLE_MIN_SECONDS`,
  `INFERENCE_OPTIMIZER_REQUIRE_KERNEL_ACCURACY`, `HYPERLOOM_KERNEL_OPT_GATE_TOP_N`
  and `HYPERLOOM_ENABLEMENT_DISABLE_TARGETED_BUILD` (`hyperloom enablement` does
  not read it);
* the `optimize` command itself: `HYPERLOOM_SKIP_FRAMEWORK_CHECK`,
  `HYPERLOOM_CONTEXT_HEADROOM_TOKENS`, `HYPERLOOM_QUANTIZE_ENABLED` and
  `SANDBOX_USER_ID`.

### Required: the model architecture profile, `--benchmark-config` and `--specialist-mcp-config` are removed

These went with `hyperloom optimize` and have no replacement. A
`model_arch.json` in the workspace or session directory is no longer read, and
no prompt carries a model architecture profile. Specialists are no longer
launched with an operator-supplied MCP configuration. An AgentX session is started with
`hyperloom run --workload agentx` and its `--agentx-*` options
(`--agentx-duration-sec`, `--agentx-objective`), not from a workload YAML.

Out-of-tree Python that imports one of these fails with `ImportError` or
`ModuleNotFoundError`; none has a replacement: `validate_agentx_benchmark` from
`hyperloom.launch.agentx_benchmark`, the module
`hyperloom.orchestrator.specialists.mcp_config` (`write_specialist_mcp_config`), and
`pr_monitor_mcp_url` from `hyperloom_common.pr_monitor_urls`.

### Required: the install scripts moved to `hyperloom/host_setup/assets/`

`hyperloom setup`, `hyperloom check` and the install scripts no longer live in
the `hyperloom.inference_optimizer` package. The two commands, their options,
output and exit codes are unchanged. A script, image or document that names an
install script by path has to name the new one, in a wheel install and in a
source checkout (`src/` in front) alike:

| Before | Now |
|---|---|
| `hyperloom/inference_optimizer/assets/install.sh` | `hyperloom/host_setup/assets/install.sh` |
| `hyperloom/inference_optimizer/assets/install_baremetal.sh` | `hyperloom/host_setup/assets/install_baremetal.sh` |
| `hyperloom/inference_optimizer/assets/install_kernel_tools.sh` | `hyperloom/host_setup/assets/install_agent_tools.sh` |
| `hyperloom/inference_optimizer/assets/runtime_env.sh` | `hyperloom/host_setup/assets/runtime_env.sh` |
| `hyperloom/inference_optimizer/assets/local_setup.sh` | `hyperloom/host_setup/assets/local_setup.sh` |
| `hyperloom/inference_optimizer/assets/setup_env.sh.example` | `hyperloom/host_setup/assets/setup_env.sh.example` |

The old paths are gone, not forwarded: `bash` reports `No such file or
directory`. The modules behind the two commands are `hyperloom.host_setup.setup`
and `hyperloom.host_setup.check`.

### Required: the multi-branch modules moved into `hyperloom`

The `hyperloom_multibranch` package is gone: its modules are `hyperloom`'s, and the
single-branch packages `hyperloom.inference_optimizer` and `hyperloom.orchestrator`,
which held only tests by then, are deleted. The `hyperloom` and
`hyperloom-multibranch` commands, their options, output and exit codes, the files a
session writes and the `hyperloom_multibranch.component_agents` entry-point group
are unchanged, except for three outputs that said `hyperloom-multibranch` and now say
`hyperloom`, under either command: the usage and usage errors (`usage: hyperloom run ...`
and `hyperloom: error: ...`); the prefix of the session's own messages (`hyperloom: cannot
run a session, ...`, `hyperloom: hosted run: ...`, `hyperloom: conc sweep ...`); and the
`component` tag the session's judge and authoring LLM calls carry to the gateway under
`HYPERLOOM_LLM_ATTRIBUTION` (in LiteLLM's `request_tags`). A filter or spend report that
matches `hyperloom-multibranch` in those needs `hyperloom`. What changed is every module path a script, a launcher or out-of-tree
code names. The old paths are gone, not forwarded: `python -m hyperloom_multibranch`
prints `No module named hyperloom_multibranch`, and an import of an old path raises
`ModuleNotFoundError`.

Reinstall after upgrading a checkout (`pip install -e .`, or install the new wheel):
the `hyperloom` command an earlier install generated still calls `hyperloom.cli:main`,
which is now a package, and fails with `TypeError: 'module' object is not callable`.
The reinstall regenerates the `hyperloom` and `hyperloom-multibranch` commands.

Stop running sessions before upgrading in place: `hyperloom check` and the
hyperloom-run skill's process scan no longer recognise the session module or the
specialist children of a session a previous release started, whose command lines name
`hyperloom_multibranch`.

| Before | Now |
|---|---|
| `python -m hyperloom_multibranch <command>` | `python -m hyperloom.cli.session <command>`, the `hyperloom-multibranch` command; `python -m hyperloom <command>` is `hyperloom <command>`, whose `run` opens one branch |
| `python -m hyperloom_multibranch hosted run` | `python -m hyperloom.cli.session hosted run` |
| `python -m hyperloom_multibranch.blackboard.rsi.lessons`, `.studies` | `python -m hyperloom.blackboard.rsi.lessons`, `.studies` |
| `python -m hyperloom_multibranch.enablement.environment` | `python -m hyperloom.enablement.environment` |
| `python -m hyperloom_multibranch.toolbox.build_setup` | `python -m hyperloom.toolbox.build_setup` |
| `python -I -m hyperloom_common.bwrap probe` | `python -I -m hyperloom.common.isolation.bwrap probe` |
| `hyperloom_multibranch.blackboard`, `.repo`, `.rulegate`, `.toolbox`, `.specialist`, `.enablement`, `.scheduling` | `hyperloom.blackboard`, `.repo`, `.rulegate`, `.toolbox`, `.specialist`, `.enablement`, `.scheduling` |
| `hyperloom_multibranch.scheduling.settings`, `.reference`, `.layout`, `.clock`, `.manifest`, `.processes`, `.launch_isolation`, `.specialist_reach`, `.peers`, `.local_peers`, `.llm`, `.experience_kb`, `.prelude_reader`, `.requests` | `hyperloom.session.settings` and the same module names under `hyperloom.session` |
| `hyperloom_multibranch.scheduling.session_base`, `.session_image`, `.session_environment` | `hyperloom.session.base`, `.image`, `.environment`; the frozen `base_launch.json` is owned by `hyperloom.launch.frozen_base`, and `hyperloom.session.base` freezes it |
| `hyperloom_multibranch.scheduling.roster.RosterCaps`, `.BranchKind` | `hyperloom.session.settings.RosterCaps`, `.BranchKind` |
| `hyperloom_multibranch.cli` | `hyperloom.cli.session` |
| `hyperloom_multibranch.cli_options`, `.cli_pin_options`, `.cli_power_options` | `hyperloom.cli.options`, `.pin_options`, `.power_options` |
| `hyperloom_multibranch.operator_options`, `.run_defaults`, `.gpu_power_apply` | `hyperloom.cli.operator_options`, `.run_defaults`, `.gpu_power_apply` |
| `hyperloom_multibranch.contracts` and its modules | `hyperloom.contracts` and the same module names; the names of `contracts.toolbox` are imported from `hyperloom.contracts.toolbox` |
| `hyperloom_multibranch.frameworks` and its modules | `hyperloom.frameworks.traits` and the same module names |
| `hyperloom.cli` | `hyperloom.cli.main` |
| `hyperloom.multibranch_entry` | removed: `hyperloom run` calls `hyperloom.cli.session` in its own process |
| `hyperloom.bringup` | `hyperloom.enablement.bringup` |
| `hyperloom.specialist_prompts.native_discovery`, `.prompt_rules` | `hyperloom.specialist.native_discovery`, `.prompt_rules` |
| `hyperloom.common.agent_isolation`, `.confinement` | `hyperloom.common.isolation.agent_isolation`, `.confinement` |
| `hyperloom_common.bwrap` | `hyperloom.common.isolation.bwrap` |
| `hyperloom_common.hf_cache`, `.proxy_names` | `hyperloom.common.hf_cache`, `.proxy_names` |
| `hyperloom_common.llm.token_usage` | `hyperloom.common.token_usage` |
| `hyperloom_common.kb_store_local` | `hyperloom.recipe_kb.kb_store_local` |
| `hyperloom.sandbox.local_sandbox.SGLANG_JIT_CACHE_ENV` | `hyperloom.common.outside_facts.SGLANG_JIT_CACHE_ENV` |
| `hyperloom.inference_optimizer`, `hyperloom.orchestrator` | removed |

`hyperloom run`, `final-only`, `review`, `enablement` and `conc-sweep` now run the
session in their own process instead of replacing it with
`python -m hyperloom_multibranch`. A session's command line is therefore the one it
was started with, `…/hyperloom run …` or `python -m hyperloom run …`; a hosted leg's
is `python -m hyperloom.cli.session hosted run`, and the specialist processes it
starts are `python -m hyperloom.specialist.…`. A watcher that finds a session by
its command line matches these; `hyperloom check` already does.

A `rebuild.sh` that `hyperloom enablement` wrote before this release ends with
`python -m hyperloom_multibranch.enablement.environment` and fails there. Run
`hyperloom enablement` again under this release for a new one.

### Recommended: a campaign spec written for the single flow is refused later, with another error

`hyperloom hosted run` no longer names the retired single flow when it refuses a
spec. A spec that says `"flow": "single"` still ends the run before the installer,
with `campaign spec refused: flow must be one of 'multibranch', 'conc_sweep', got 'single'`.
A spec with neither `flow` nor `multibranch` passes the entry's check as
`"flow": "multibranch"`: the installer runs, and the session command then ends the run
with a final `exit.json` (return code 2) and `a multibranch run needs multibranch.workload`
(and each other field it lacks). A host that
matched the old errors needs the new ones; the fix to such a spec is unchanged.

### Required: Python names nothing in Hyperloom called are removed

No command, flag, setting or session file changes, and the roofline ceiling a
session records is the same: these names had no caller left in Hyperloom.
Out-of-tree Python that imports one fails with `ImportError`, and one that
passes or reads a removed parameter or attribute fails with `TypeError` or
`AttributeError`.

- The agent launch modules of `hyperloom.orchestrator.specialists` (now
  under `hyperloom.specialist.launch` and `hyperloom.specialist.backends`; see
  [the agent runtime](#recommended-the-agent-runtime-is-hyperloomspecialistlaunch-and-hyperloomspecialistbackends)):
  `dsh_launch`'s one-shot headless launch
  (`DshLaunchRequest`, `DshLaunch`, `build_dsh_launch`,
  `resolve_dsh_executable`, `prepare_home`, `remove_dsh_profiles`) and
  `agent_cli_config.codex_provider_resolver_overlay`; a specialist's `DSH_HOME`
  is written by `hyperloom.specialist.backends.dsh.prepare_session_home`.
  `launch_env.SpecialistLaunch`,
  `compose_launch_env`, `apply_gpu_env`, `STRAGGLER_SWEEP_BOUND_SEC`,
  `PreparedLaunch.sweep_marked` (`reap_marked` remains), `codex_sandbox_off`,
  `without_codex_sandbox` and `CODEX_SANDBOX_OFF`. `CODEX_BYPASS_FLAG` is in
  `hyperloom.specialist.backends.codex`. The codex bridge already runs with its
  own sandbox off, so a codex launch in a bubblewrap sandbox no longer logs
  `codex runs with its own sandbox off in the agent's bubblewrap sandbox`.
- `hyperloom.specialist.agent_session.AgentCommand` takes no `extra_args`.
- `hyperloom.enablement.bringup`: the module `argv_refusal`, `recorded_verdict`,
  `verdict_of`, `round_outcome_unchanged`, `session_root`,
  `load_boot_observation`, `LoadedObservation` and `DEGRADED_NO_PATH`; read a
  written observation with
  `hyperloom.enablement.bringup.boot_observation.BootObservation.from_dict`.
  `ENV_FAULT` is imported from `hyperloom.enablement.bringup.boot_observation`, and
  `DEGRADED_UNREADABLE` is in `bringup.log_reader` (still in the package).
- `hyperloom.contracts.measurement` no longer re-exports the
  `hyperloom.contracts.long_context` names; `contracts.toolbox.SCOPE_HOST` is
  gone.
- `hyperloom.frameworks.framework_paths`: `resolve_framework_tree`,
  `resolve_session_framework_root`, `framework_apply_tree`, `FrameworkTree`,
  `served_source_trees`, `head_import_roots`, `enclosing_checkout` and
  `resolved_within`. `framework_registry`: `ProfilerBackend`,
  `profiler_backend`, `is_profiled`, `served_model`, `native_server`,
  `serves_framework_source`, `throughput_unit`, `SERVING`,
  `primary_metric_unit`, `primary_metric_value`, `format_primary_metric`, and
  the `throughput_unit` and `serves_framework_source` fields of
  `FrameworkSpec`.
- `hyperloom.launch`: `server_args.strip_benchmark_harness_flags`,
  `without_runner_owned`, `removals_absent_from_args`,
  `validate_warm_replay_context_length`, `merge_cumulative_extra_server_args`;
  `session_base.session_runner_owned`; `speculative.speculative_capability_lines`.
- `hyperloom.measure`: `accuracy.RESULT_METRICS` (use
  `hyperloom.common.gain_math.ACCURACY_METRICS`),
  `compile.CompiledEnvironment.is_base`, `jit_kinds.CacheKind.keyed_by`,
  `long_context.staging.stage_file` and `long_context.prompts.parse_lines`;
  `long_context.staging.entry_key` takes the inputs alone.
- `hyperloom.model_facts.model_config_utils.model_supports_aiter_ck_fused_moe`
  and `infer_model_class`; `hyperloom.recipe_kb.identity.resolve_kb_topology`
  and `recipe_kb.client.deactivate_destination`.
- `hyperloom.roofline.roofline_ceiling.compute_roofline_breakdown_from_state` is
  gone: the ceiling is `decode_ceiling_tok_per_sec(model_path, *, card,
  precision, tp, shape)`, which returns the decode tokens per second (see
  [the common and roofline names](#required-hyperloomcommon-enablement-and-roofline-names-moved-or-removed)), and
  the baseline-config and server-args readers (`resolve_runtime_workload`,
  `read_baseline_server_args`, `RuntimeWorkload`, `RuntimeDtype`,
  `resolve_runtime_dtype`), the diffusion ceiling
  (`compute_diffusion_mem_img_per_sec`, `compute_diffusion_compute_img_per_sec`,
  `DitGeometry`) and `resolve_compute_peak_provenance` are gone;
  `apply_runtime_dtype` takes the bytes per weight.
- `hyperloom.sandbox`: `OutputSinks` and the `sinks` parameter of
  `Sandbox.run`; a command's output is in its `CommandResult`.
- `hyperloom.trace_analysis.hl_trace.digest`: `workload_summary` and
  `DEGRADING_WARNINGS`.
- `hyperloom.repo.isolated_git.pinned_git`,
  `hyperloom.rounds.profile_setup.profile_writes_graph_captures` and
  `hyperloom.rounds.spec_decode_golden.synthetic_draft_refusal` (the toolbox
  applies `context_copy_refusal` and `golden_acceptance_refusal`).

### Required: each Python name is imported from the module that defines it

No command, flag, setting or session file changes. Modules that only passed
another module's names on are gone or no longer list them, so out-of-tree
Python that imported a name through one fails with `ImportError`; import it
from the module that defines it.

- `hyperloom.contracts.blackboard.peers` is deleted: its names are in
  `hyperloom.contracts.measurement`, `.intent`, `.judgement` and `.branch_log`.
  `hyperloom.contracts.build` is deleted: `CodeVersion` and `code_version` are
  in `hyperloom.session.manifest`.
- `hyperloom_kb` keeps at the top level only `PACKAGED_DECLARATION`,
  `load_declaration`, `LocalService`, `LocalServiceError`,
  `ensure_local_service`, `ReadStatus`, `NoOpExperienceKB`, `RemoteClient`,
  `RemoteClientError`, `RemoteConfig`, `RemoteExperienceKB`,
  `RemoteReadResult` and `is_loopback`; every other name is imported from its
  submodule (`hyperloom_kb.schema`, `.storage`, `.retrieval`, `.remote`, ...).
- `hyperloom.toolbox.tools` exports nothing: import from `tools.base`,
  `tools.trace`, `tools.knob_tune` and `tools.upstream_pr`.
- `agentx_enabled`, `prompt_dataset`, `request_lengths_from_data`,
  `is_agentx_mode` and `DATASET_PATH_ENV` are in
  `hyperloom.common.benchmark_config`, not `common.perf_metric`.
- Also no longer passed on: `hyperloom.specialist.launch.agent_runner`'s
  backend names (`McpEndpoint`, `AgentLaunchSpec`, ...;
  `hyperloom.specialist.backends.base`);
  `common.env_safety.redact_secret_values`
  (`hyperloom_common.secret_values`); `measure.compile.EnvEntry`/`EnvRoot`
  (`measure.jit.native.needs`); `measure.runner.cache_build`'s
  `CacheBuildError`, `build_lock` and `exclusive`
  (`measure.runner.cache_build_lock`); `contracts.toolbox`'s `NodeHealth` and
  `TestRecordSink` (`contracts.blackboard.interfaces`); `rulegate.agentx`'s
  `hyperloom.common.agentx_objective` names; `specialist.agent_onboarding`'s
  `AgentSpec` (`specialist.agent_spec`); `specialist.agent_session`'s
  `AgentLaunchSpec`; `toolbox.toolbox.AcceptanceSetup`
  (`toolbox.acceptance`).

### Required: `HYPERLOOM_GRANT_LIMITS` states all four totals or `max_runtime_sec` alone

A hosted run reads `HYPERLOOM_GRANT_LIMITS` once, at start-up. A grant states
either all four totals, `max_sandboxes`, `max_gpus` and `max_runtime_sec`
(whole numbers, each at least 1) and `gpu_hours` (a number above 0), or
`max_runtime_sec` alone. Any other set of totals, or a total below those
bounds, stops the run before it starts with the host-inputs error, for example
`host inputs: invalid HYPERLOOM_GRANT_LIMITS (states no max_gpus, gpu_hours; a
grant states all of max_sandboxes, max_gpus, max_runtime_sec, gpu_hours, or
max_runtime_sec alone)`. In 1.2.1 each total was optional and could be 0.

- A host that sends a partial grant sends all four totals, or `max_runtime_sec`
  alone for a run measured on the app container's own cards
  (`placement.measurement: local`).
- A session measured in the grant's sandboxes refuses a grant of
  `max_runtime_sec` alone.
- Out-of-tree Python: `hyperloom.hosted.host_info.GrantLimits` holds the four
  totals, each required, `hyperloom.hosted.host_info.GrantRuntime` the runtime
  alone, and `HostInfo.sandbox_grant()` returns the grant a session that runs a
  sandbox reads. `hyperloom.toolbox.hosted_leases.GrantLimits` and
  `hyperloom.scheduling.hosted_run.toolbox_grant` are removed.

### Required: an inference-suite config or launch names no golden use

The inference suite's golden use setting is removed: a `config.yaml` has no
`server.golden` and a `launch.json` has no `golden_use`. A round applies the
base's golden layer (`Launch.base.golden_al`) whenever the base has one, as
before. A `config.yaml` or `launch.json` an earlier release wrote carries the
key and is refused as an unknown key when it is read back: delete the key to
run that round again. `Launch.forced_acceptance` stays.

| Old | New |
|---|---|
| `inference_suite.contracts.GoldenUse` | removed |
| `ServerConfig.golden`, `Launch.golden_use`, `Launch.golden` | removed; `Launch.base.golden_al` is the golden layer |

### Required: the sealed runner's lock is `src/inference_suite/runner.lock`

`requirements/runner.lock` and `requirements/runner-cp314.lock` are deleted.
The sealed measurement runner installs the suite's own lock,
`src/inference_suite/runner.lock` (`runner-cpXY.lock` for a Python version that
has its own), which lm-eval already installed from. A script or image build
that installed from a `requirements/` copy names the `src/inference_suite/`
file. The lock's path is part of what a runner cache entry is built from, so
each existing runner cache entry is rebuilt once, on the first session that
uses it after the upgrade; that first start is slower.

### Recommended: a hosted campaign spec's `multibranch` fields are checked with the rest of the spec

`hyperloom hosted run` checks the scalar fields of a campaign spec's
`multibranch` section (its numbers, strings, switches, `agentx_objective` and
`conc_sweep_concs`) at the entry, before the installer, with every other field
of the spec; `contracts/campaign_spec.v1.schema.json` types them. A malformed
field is reported with every other problem of the spec in one refusal, in the
validator's wording (`multibranch.<field> must be ...`), where the session
command reported it after the installer. A whole-number field may be written
`8.0`, and `multibranch.conc_sweep_concs` is passed to `run` sorted and without
duplicates. A host that matched the old errors needs the new ones; the fix to
such a spec is unchanged.

### Required: the session reads its own inputs only in the form it writes

- An AgentX benchmark point is read only in the form the session writes,
  `agentx: {enabled: true, mode: canonical, launch_overrides: ...}`:
  `agentx: true`, `agentx: "yes"`, `"enable"` and the other enabling words no
  longer turn AgentX on, and a point carrying `agentx.concurrency` or
  `agentx.failed_request_threshold` is refused as an unknown key. An operator's
  `HYPERLOOM_BENCHMARK_CONFIG` is already refused at session start, so only a
  point written outside Hyperloom is affected.
- A trace analysis request's `capture_folder` and `graph_capture_path` are not
  read: the trace tool always uses the capture folder beside the trace, and
  `hyperloom.trace_analysis.hl_trace.digest.analyse` takes no `capture`.
- A ready stamp (`server_ready_at`) counts only in the form the suite writes,
  `<ready_unix> <boot_sec>`; a one-field stamp no longer counts as a ready
  server. `hyperloom.measure.boot_watch.read_ready_stamp` returns an
  `inference_suite.contracts.ReadyStamp` or `None`, not a
  `(ready_unix, boot_seconds)` tuple.

### Recommended: session files and messages that changed

A filter, dashboard or test that matched one of these needs the new form:

- A new session directory has no empty `MB-final/` directory;
  `MB-final-only.lock` is unchanged.
- The AgentX checkpoint tally in the session export counts a committed explore
  test as `COMMITTED`, not `KEEP`.
- A round the session cancels is recorded with `the session cancelled this
  action while this round was running` (or `before this round ran`) instead of
  `the orchestrator cancelled ...`; its `error_class` stays
  `orchestrator_cancelled`.
- In `power.json`, `errors.<source>.last` for a failed amd-smi call reads
  `amd-smi metric could not run: ...` or `... exited N: ...` instead of the raw
  exception text.
- The disk preflight's error says `need=<N>GB` instead of
  `n_candidates=1, per_cand=<N>GB`.
- `hyperloom run --help` for `--max-latency-ms`, and the stop explanation for a
  baseline over the latency budget, say "candidate" instead of "KEEP". The
  preflight warning for an OAuth token beside an OpenAI-only setup and
  `install.sh`'s bubblewrap warnings no longer name the Orchestration agent.
- The session profile's model summary reads experts per token from
  `num_experts_per_token`, `top_k_experts` and `moe_topk` as well as
  `num_experts_per_tok`, so a Kimi-K3 or Gemma-4 config shows it.
- A rule pack that names the kind `arg_value` or `kernel_table` is refused as
  an unknown kind (`not one of [...]`) instead of as a reserved one.
- `hyperloom enablement`'s provisioning runs its ROCm probes with a 30-second
  timeout and an SGLang checkout's wheel build with a 90-minute limit, instead
  of 30 minutes for every command, so a wheel build that takes 30 to 90
  minutes completes.

### Recommended: credential redaction masks more

The redaction of persisted diagnostics (bring-up logs, run-as and environment
diagnostics, credential summaries) also masks PEM private key blocks, `ASIA`
AWS access keys, presigned-URL signatures (`X-Amz-Signature=`, `Signature=`,
`sig=`), `ocp-apim-subscription-key=` and `x-authorization=` assignments, and
the value of a flag whose name ends in `api-key` (or `apikey`, `api_key`),
`token`, `secret`, `password` or `credential` (`--api-key X`, `--hf-token=X`).
That value must be on the flag's own line and must not itself be a flag
(`--use-auth-token --model /m` keeps `--model`), and `--eos-token`,
`--bos-token`, `--pad-token` and `--unk-token` carry none. No other `--*-key`
flag is matched: the value after `--secret-key`, `--ssl-key` or
`--license-key` is written as given. An already-masked `sk-...` value after a
matched flag shows as `[REDACTED]`.

Experience KB collection screens with the same rule table. It refuses nothing
it accepted before but an Experience holding a Hugging Face token (below), and
no longer refuses a credential flag or a signature with no value (`--api-key=`,
`--api-key` at a line end or before another flag, `?sig=`), a special-token
flag's value (`--eos-token </s>`) or an empty `*_CUSTOM_HEADERS=""`.

The credential refusal at start-up does not use these new shapes: in an
`--extra-env` pin, a base launch's env and a launch file's exports, an env value
holding a token id (`GEN_ARGS='--pad-token-id 0 --image-token 32000'`),
`--stop-token 2` or a signed URL is still accepted. One shape is new to all three: a Hugging
Face token (`hf_` and 30 or more letters and digits) is masked, refused by
collection and refused as a declared value. What that refusal does refuse is in
[a launch's declared environment is recorded as written](#required-a-launchs-declared-environment-is-recorded-as-written).
A base launch's arguments are no longer refused for the word after a
`--flag=value` whose name before the `=` is not a credential's (`--token-map=x y`).

### Optional: Codex overrides and inherited attribution headers

- Codex `-c` provider overrides carry characters past ASCII as they are, not
  `\u`-escaped; a character past the Basic Multilingual Plane was an escape
  TOML refuses.
- Attribution inherited from `*_CUSTOM_HEADERS` is parsed as the LLM clients
  parse those headers: a JSON list is not a header map, a JSON key with an empty
  name is skipped, and a line without a colon logs a warning.

### Required: the Experience KB SDK publishes a complete Experience in one call

The staged write of `hyperloom_kb` (`begin`, `decide`, `complete`, then
`publish()`) is replaced by one call that takes a complete Experience and the
local file of each `FileRef` it names. Out-of-tree Python that used a removed
name fails with `ImportError` or `AttributeError`:

| Old | New |
|---|---|
| `RemoteExperienceKB(...).begin(ExperienceStart(...))`, then `decide`, `complete` and `publish()` | build the complete `Experience` (with `FileRef`s, for example `hyperloom_kb.files.file_ref(path)`) and call `RemoteExperienceKB.publish(experience, {sha256: path})` |
| `RemoteExperienceSession`, `SessionValue`, `hyperloom_kb.runtime.NoOpExperienceSession`, `NoOpExperienceKB.begin` | removed; `NoOpExperienceKB.publish` answers status `disabled` |
| `RemoteExperienceKB.from_env(declaration, env)` | `RemoteExperienceKB(RemoteClient(RemoteConfig.from_env(env)), declaration)` or `hyperloom_kb.runtime.experience_kb_from_env` |
| `RemoteExperienceKB.degraded`, `.reason`; `NoOpExperienceKB.degraded` | removed |
| `CollectionTarget` | `enabled`, `schema_ref` and `publish(experience, files)` |
| `KnowledgeReadService(..., trace_sink=...)`, `knowledge_read.ReadTrace` | `ReadResult.groups` |
| `LocalRetrievalService.query(...)`, `.result(...)`, `retrieval.RetrievalResult` | `LocalRetrievalService.exact(...)`; the others are removed |
| `storage.ExperienceStore`, `query_view.QueryViewStore` | `InMemoryExperienceStore`, `InMemoryQueryViewStore` |
| `QueryView.to_dict`/`from_dict`, `QueryViewRef.to_dict`/`from_dict`, `RepeatGroup.from_dict`, `RepeatAnnotations.from_dict`, `RetrievalConfiguration.to_dict`/`from_dict` | removed |

`QueryViewRef`, the read planner's `ReadRequest` and `QueryPlan`, and
`RetrievalConfiguration` refuse a schema ref that is not `schema:sha256:`
followed by 64 lowercase hex digits; `hyperloom_kb.schema.is_schema_ref` is the
rule. A ref from `derive_schema_ref` passes.

### Required: `hyperloom_common` names moved or removed

| Old | New |
|---|---|
| `hyperloom_common.llm.llm_config.AnthropicCompletionRequest`, `aanthropic_completion` | `hyperloom_common.llm.claude_oneshot` |
| `hyperloom_common.unified_diff.parse_unified_diff`, `FileChange` | `touched_paths` |
| `hyperloom_common.fs_utils.relative_posix` | removed |
| `hyperloom_common.gpu_telemetry.GpuMonitorBlock`, `gpu_monitor` and its `MetricStats` re-export | removed; the report's `inference_suite.contracts.GpuMonitorBlock` is the one type |
| `hyperloom_common.power_sources.amd_smi_query` | `hyperloom_common.amd_smi.read_amd_smi_json` |
| `shared_storage.publish_shared_bytes(..., make_parents=True)` | drop the argument: it always makes the parents |

These parameters are removed: `fs_utils.append_text_nofollow(mode)`,
`gpu_card.session_gfx(environ)`, `llm_attribution.gateway_selected(env)`,
`llm_config.credential_shape_conflict(env)`,
`llm_config.explicit_agent_backend(env_name)`,
`llm_config.has_usable_provider_side(env)`,
`pr_monitor_urls.pr_monitor_base_url(value)`, `shared_storage.open_shared(mode)`,
`shared_storage.open_shared_replacement(mode)` and
`shared_storage.share_new_directory(mode)`. New:
`hyperloom_common.jsonio.canonical_json`, the one canonical JSON encoding
(sorted keys, compact separators, characters past ASCII as they are, no NaN),
and `hyperloom_common.llm.codex_provider.toml_string` and
`PRIVATE_HEADER_ENV_PREFIX`.

### Required: `hyperloom.common`, enablement and roofline names moved or removed

No command, flag or session file changes. Out-of-tree Python that imports an
old path fails with `ImportError` or `ModuleNotFoundError`:

| Old | New |
|---|---|
| `hyperloom.common.round_measurement` | `hyperloom.rounds.round_measurement` |
| `hyperloom.common.agentx_workload` | `hyperloom.rounds.agentx_workload` |
| `hyperloom.common.launch_credentials` | `hyperloom.launch.launch_credentials` |
| `hyperloom.common.bringup` (`BootObservation`, `ENV_FAULT`, `LadderStage`, ...) | `hyperloom.enablement.bringup.boot_observation` |
| `hyperloom.common.preflight.preflight_env.{PROVIDER_FALLBACK_KEYS, ANTHROPIC_FALLBACK_KEYS, apply_gateway_model_defaults, restore_provider_only_mode}` | private; call `load_operator_env_files()`. `load_dotenv()` and `load_kernel_agent_env_if_written()` return `None` instead of a `{status, skip_reason, detail}` dict |
| `hyperloom.enablement.bringup.EnvVerdict`, `check_environment`; `env_preflight.OK`, `FAULT`, `CHECKPOINT_UNRESOLVED` | `hyperloom.enablement.bringup.env_preflight.missing_checkpoint(model)`, which returns `""` when the checkpoint resolves |
| `hyperloom.common.url_userinfo.strip_url_userinfo`, `hyperloom.enablement.bringup.credentials.url_userinfo` | `hyperloom.common.url_userinfo.split_url_userinfo(url)`, which returns `SplitUrl(userinfo, url)` |
| `hyperloom.roofline.roofline_ceiling.compute_roofline_breakdown_from_state`, `RooflineBreakdown`, `PerfModelBreakdown`, `OpBreakdown`, `compute_roofline_from_perfmodel`, `select_peak_and_bound` | `decode_ceiling_tok_per_sec(model_path, *, card, precision, tp, shape)`, which returns a float; `perfmodel_decode_tok_per_sec` returns the PerfModel float |
| `hyperloom.roofline.roofline_model_meta.config_int`, `HIDDEN_SIZE_KEY`, `NUM_HIDDEN_LAYERS_KEY` | removed; read the config through `hyperloom.model_facts.model_config_utils.first_config_int`, `routed_experts`, `experts_per_token`, `kv_heads` and `head_dim` |
| `hyperloom.common.outside_facts.HIP_GRAPH_PACKET_CAPTURE_ENV`, `HIP_GRAPH_PACKET_CAPTURE_NODE_BY_NODE`, `TORCH_SYMBOLIZE_MODE_ENV`, `TORCH_SYMBOLIZE_BY_LOADER` | removed; read `default_pack().env_default("hip_graph_packet_capture")` or `("torch_symbolize_mode")` |
| `rule_pack.Kind.ARG_VALUE`, `Kind.KERNEL_TABLE` | removed |
| `hyperloom.common.token_usage.TOKEN_KEYS` | removed |
| `hyperloom.enablement.bringup.ladder.WRAPPER_STDOUT`, `BootStreams.wrapper_stdout`, `observe_bringup(wrapper_stdout=)` | removed |
| `probe_environment_closure(..., packages=)`, which returned `(closure, assertions)` | returns the closure alone |

### Required: `inference_suite`, measure and round names moved or removed

No command, flag or file a round writes changes; `report.json` and
`gpu_metrics.json` keep their shapes and values. Out-of-tree Python that uses
an old name fails with `ImportError`, `AttributeError` or `TypeError`:

| Old | New |
|---|---|
| `hyperloom.rounds.gpu.gpu_metrics.gpu_metrics_from_report(report_dict)`, `write_gpu_metrics_from_report(dir, report_dict, source=)` | `gpu_metrics(blocks)`, `write_gpu_metrics(dir, blocks, source=)`; the older `gpu_monitor` key spellings (`power_w`, `power`, `temp_c`, ...) are not read |
| `inference_suite.GPU_MASK_ENV`, `inference_suite.compose.GPU_MASK_ENV` | removed; the name is `hyperloom_common.visible_devices.ROCR_LEVEL_VARS[0]`, `ROCR_VISIBLE_DEVICES` |
| `inference_suite.RunDirError`, `inference_suite.SGLANG_PROFILER_DIR_ENV` | `inference_suite.contracts.RunDirError`, `inference_suite.frameworks.SGLANG_PROFILER_DIR_ENV` |
| `inference_suite.contracts.RunLayout.server_pid` | removed; an own round's pidfile is `RunLayout.root / SERVER_PID` |
| `hyperloom.measure.boot_watch.building_module`; `hyperloom.measure.jit.modules.MODULE_BUILD_LIMIT_SEC`, `CKTILE_MODULE_BUILD_LIMIT_SEC`, `module_build_limit_sec`, `is_cktile_module` | `inference_suite.server_log.aiter_build_module` and the same names in `inference_suite.server_log` |
| `inference_suite.load.inherited_env` | `inference_suite.runtime.server.inherited_env` |
| `hyperloom.measure.docs.canonical_json` | `hyperloom_common.jsonio.canonical_json` (same bytes) |
| `hyperloom.orchestrator.actions.stop_attribution` | `hyperloom.rounds.round_stops`, which also holds `SESSION_TIME_EXHAUSTED_RETURNCODE`, `AGENTX_EARLY_STOP_RETURNCODE` and `AGENTX_EARLY_STOP_ERROR_CLASS` (were in `hyperloom.orchestrator.actions.executors._subprocess_kill`) |
| `ORCHESTRATOR_CANCELLED_CLASS`, `ORCHESTRATOR_CANCELLED_RETURNCODE` | `round_stops.RUN_CANCELLED_CLASS`, `RUN_CANCELLED_RETURNCODE` (values `orchestrator_cancelled` and -917 unchanged) |
| `hyperloom.measure.hosted.STOPPED_RETURNCODE` | `round_stops.RUN_CANCELLED_RETURNCODE` |
| `hyperloom.measure.failures.AGENTX_EARLY_STOP`, `HOST_GPUS_UNAVAILABLE_REASON` | `round_stops.AGENTX_EARLY_STOP_ERROR_CLASS`, `hyperloom.common.failure_signature.HOST_GPUS_UNAVAILABLE` |
| `hyperloom.toolbox.attempts.RUNNER_START_FAILED`, `RUNNER_LOST`, `SANDBOX_CREATE_FAILED`; `hyperloom.measure.hosted.RUNNER_LOST`, `SANDBOX_CREATE_FAILED` | `hyperloom.measure.failures`, with `NO_SPEC`, `SPEC_REJECTED`, `PREFLIGHT_MISMATCH`, `NODE_FAULT`, `RESULT_READ_FAILED` and `RESULT_REJECTED` |
| `hyperloom.measure.runner.rounds.WARMUP_DIR`, `ACCURACY_PHASE`; `hyperloom.measure.socket.Phase`; `hyperloom.measure.local_outcome.ACCURACY` | `hyperloom.rounds.grid.grid_base.WARMUP_ROUND_DIR`; `hyperloom.contracts.measurement.RoundPhase` (`RoundPhase.ACCURACY`) |
| `hyperloom.measure.compile.ComponentLayout` | `hyperloom.common.outside_facts.component_layout.ComponentLayoutSpec` (with `upstream_prefix` and `single()`); `COMPONENT_LAYOUTS` maps to specs |
| `hyperloom.measure.compile.ATTACH_PLACEHOLDER`, `attachment_placeholder` | `hyperloom.measure.attachments.attachment_placeholder(id)` and `placeholder_ids` |
| `hyperloom.measure.archive.ResultArchive` | `DirResultArchive` |
| `hyperloom.measure.socket.EnvironmentRef`, `RoundPlan.from_env` | removed; `TestCall.environment` is a `CompiledEnvironment` or `None` |
| `hyperloom.measure.jit.store.Published` | removed; `DirJitStore.publish` returns `None` |
| `hyperloom.measure.jit.store`'s private aliases | `copy_blob`, `file_sha256`, `read_bounded`, `store_blob`, `MAX_MANIFEST_BYTES` and `INCOMING_PREFIX` |
| `hyperloom.measure.returncodes.HOSTED_RETURNCODES` | removed |
| `hyperloom.session.local_peers.AGENTX_ENV`, `RENDERED_CANONICAL` | `hyperloom.common.benchmark_config.AGENTX_ENV`, `hyperloom.measure.points.CANONICAL_FILE` |
| `hyperloom.toolbox.hosted_toolbox.SOURCE_SHA_ENV` | `hyperloom.hosted.host_info.Var.SOURCE_SHA` |
| `hyperloom.measure.repro.CASE_SCRIPT`, `hyperloom.rulegate.fix_case.CASE_SCRIPT` | `hyperloom.contracts.measurement.REPRO_CASE_SCRIPT` |
| `hyperloom.measure.runner.jit.FRAMEWORK_PYTHON_ENV` | `hyperloom.rounds.runtime_environment.FRAMEWORK_PYTHON_ENV` |
| `hyperloom.sandbox.card_occupancy.SANDBOX_TAG_ENV` | `hyperloom.sandbox.socket.SANDBOX_TAG_ENV`, with `NODE_NAME_ENV`, `SANDBOX_ROOT_ENV` and `SIGNING_KEY_FILE_ENV` |
| `hyperloom.frameworks.framework_registry.SEED_FLAGS` | `FrameworkSpec.seed_flag` |
| `hyperloom.measure.farm.server_python(config, default=...)` | `server_python(config)`; `farm.load_point` reads a point |
| `hyperloom.measure.local_templates.local_runner_template(envs=None, spec_wait_sec=...)`, `local_runner_command(spec_wait_sec=...)` | `envs` is required and neither takes `spec_wait_sec` |

New: `inference_suite.RequestRecord`, `find_profile_export` and
`parse_profile_export`; `inference_suite.contracts.base_launch.document_digest`
and `DIGEST`; `hyperloom_common.contract_fields.ContractFields.commit` and
`.port`; `inference_suite.golden.REJECTION_SAMPLER_KEY`, `SYNTHETIC_SAMPLER` and
`SYNTHETIC_LENGTH_KEY`; `inference_suite.frameworks.DEVICE_MASK_ENVS`;
`inference_suite.recipe.model.strip_runner_owned`.

### Required: session, scheduling, toolbox, sandbox and blackboard names moved or removed

No command, flag, policy key or persisted name changes: the `"MB_*"` keys of a
scheduling policy and every `MB-` file and directory name stay. Out-of-tree
Python that uses an old name fails with `ImportError`, `AttributeError` or
`TypeError`:

| Old | New |
|---|---|
| The `MB_` code constants (`MB_CLOSE_GRACE_CAP_SECONDS`, `MB_CLOSE_GRACE_FRACTION`, `MB_DEFAULT_MAX_HOURS`, `MB_UNLIMITED_HOURS`, `MB_EXPLORE_SHARE`, `MB_FINAL_SHARE`, `MB_BIG_GAIN_BARS`, `MB_LLM_CONNECT_TIMEOUT_SECONDS`, `MB_RESOLVER_MAX_TOKENS`, `MB_FRAMEWORK_VERSION_ENV`, ...) | the same names without `MB_` |
| `hyperloom.session.prelude_reader.MB_FRAMEWORK_REPO_ENV` | `hyperloom.frameworks.framework_paths.GENERIC_FRAMEWORK_ROOT_ENV` |
| `hyperloom.agents.framework` | removed: `isolation` is `hyperloom.build_runtime.isolation`, `sources.github` is `hyperloom.toolbox.tools.github_search`, `models.Candidate` is `hyperloom.toolbox.tools.upstream_pr.Candidate`; `hyperloom.agents.quantization` stays |
| `hyperloom.common.github_urls.repo_slug` | `hyperloom.toolbox.tools.github_search.repo_slug` |
| `disk_preflight(work_dir, n_candidates, per_candidate_gb=...)` | `hyperloom.build_runtime.isolation.disk_preflight(work_dir, need_gb)` |
| `from hyperloom.sandbox import <Name>` | `from hyperloom.sandbox.socket import <Name>` |
| `hyperloom.hosted.mcp_server.McpServerConfig`, `SPECIALIST_KIND`, `TOKEN_KINDS` | removed; `McpServer(campaign=...)` listens on loopback at a port the system picks |
| `McpServer.register(..., scopes=)`, `McpServer.issue_token(specialist, branch, scopes)` | `register(...)` (every token may call every tool), `issue_token(specialist, branch)` |
| `McpPrincipal(kind, subject, branch, campaign, scopes)` | `McpPrincipal(subject, branch, campaign)` |
| `hyperloom.contracts.toolbox.SCOPE_SPECIALIST`; `SpecialistTokens.issue(branch, scopes)` | removed; `issue(branch)` |
| `hyperloom.contracts.toolbox.REJECTION_CODES`, `LAUNCH_CONFIG_ONLY_CODE` and the per-module `*_CODE` and `CODE_*` rejection constants | the members of `hyperloom.contracts.toolbox.RejectionCode` (same values); `RequestRejected(reason, code)` takes a member |
| `hyperloom.toolbox.tools.executor_tool.ScratchHandlerTool` | removed; `hyperloom.toolbox.tools.trace.TraceTool` |
| `hyperloom.scheduling.hosted_run.stop_before_grant_ends` | removed |
| `hyperloom.sandbox.confined.local_test_isolation` | removed; `hyperloom.session.launch_isolation.launch_isolation(local=True).tests` |
| `hyperloom.repo.merge.kernel_occupant` | `hyperloom.measure.compile.kernel_occupant` |
| `hyperloom.session.layout.FINAL_DIR`, `SessionLayout.final` | removed |
| `FinalRecipe(commit_id, recipe, files_root, metric, base_image_source, blobs=None)`; `stage_files(recipe, files_root, staging, blobs)` | `FinalRecipe(commit_id, recipe, metric, base_image_source, blobs)`; `stage_files(recipe, staging, blobs)` |
| `hyperloom.enablement.bringup.launch.BASE_LAUNCH_FILE` | `hyperloom.launch.frozen_base.BASE_LAUNCH_FILE` |
| `hyperloom.cli.options.LOCAL_MEASUREMENT`, `HOSTED_MEASUREMENT` | `hyperloom.hosted.campaign.MEASUREMENT_LOCAL`, `MEASUREMENT_HOSTED` |
| `hyperloom.toolbox.native_builds.compiled_needs(request, environment)` | `compiled_needs(accepted)` |
| `hyperloom.trace_analysis.hl_trace.digest.analyse(..., capture=)` | `analyse(trace_input, workload=, card=)` |
| `hyperloom.scheduling.lifecycle`'s judge-prompt table | `hyperloom.scheduling.judge.judge_prompt_version(kind, playbook=)` |
| `hyperloom.blackboard.knowledge.learning_recall.LearningRecall`, `PAST_HEADING` | `hyperloom.blackboard.rsi.lesson_recall.LessonRecall` |
| `hyperloom.blackboard.rsi.session` | `hyperloom.blackboard.rsi.knowledge_close`; `archived_history` is in `rsi.archive`, `session_menus` in `rsi.menu`, `judge_history` in `rsi.history`, `judge_open_areas` in `rsi.open_areas` |
| `hyperloom.scheduling.roster.StopCause`; `contracts.blackboard.vocab.GAVE_UP_CAUSE`; `blackboard.rsi.stops.JUDGE_CAUSE` | `hyperloom.contracts.blackboard.vocab.StopCause`, with `split_stop_reason` |
| `hyperloom.blackboard.knowledge.warm_start.delta_layer` | `hyperloom.blackboard.changes.delta_layer` |
| `hyperloom.blackboard.rsi.menu.record_family(snapshot, record)` | `hyperloom.blackboard.families.record_family(record, intents)` |
| `hyperloom.blackboard.rsi.learning_eval.first_shown`, `rediscoveries`, `HERE`, `PAST`, `REDISCOVERY_OVERLAP` | the same names in `hyperloom.blackboard.learning_search` |
| `RecipeDiff.shared_patches`, `MeasurementNoise.noise_band_pct`, `blackboard.rsi.similarity.SCRIPTABLE` | removed |

### Optional: documentation pages that moved

Update a bookmark or a link to one of these pages:

| Old | New |
|---|---|
| `docs/experience-kb-framework.md` | removed: it became Experience publication, which went with the Experience KB after 1.3.0 |
| "Local Recipe KB" in `how-to/run-multibranch.md` | [Integrate Recipe knowledge base](integrate-kb.md#local-recipe-kb) |
| `components/kernelforge/forge_long_horizon_state.md` | [KernelForge campaign state](../components/kernelforge/reference/campaign-state.md) |
| `components/kernelforge/reference/deployment-modes.md` | removed: it described an in-session mode that does not exist |
| `reference/environment-variables/env-vars-fusion-lane.md` | removed: `FORGE_FUSION_CALIBRATION` is in [kernel optimization variables](environment-variables/env-vars-kernel-backend.md) |

### Required: the native build check, the accuracy round and the candidate and runner launch layers are removed

None of these had a caller in Hyperloom; out-of-tree Python that imports one
fails with `ImportError` or `ModuleNotFoundError`.

- `python -m hyperloom.measure.runner.native.build_check` is removed, with no
  replacement: a native candidate's compile check is the toolbox build of the
  test it submits. A session directory no longer gets `native/base.json`,
  `native/trust.json` or `native/checks/` from it.
- An inference-suite `config.yaml` has no `server.candidate` or
  `server.runner`; put the launch change in `server.user`. A `config.yaml` an
  earlier release wrote carries both keys, empty, and is refused as an unknown
  key when it is read back: delete the two keys to re-run that round. A
  round's `config_sha256` differs from the same round under an earlier
  release.
- `INFERENCE_SUITE_CLIENT_ROOT` is no longer read. A harness outside Hyperloom
  that ran the load client as a file runs
  `python -m infx.bench_serving.benchmark_serving` from the staged root.
- A `HYPERLOOM_GRANT_LIMITS` of `max_runtime_sec` alone met mid-run by a
  session measured in the grant's sandboxes, on a resume or a restart leg
  whose grant changed, writes `HYPERLOOM_GRANT_LIMITS states only
  max_runtime_sec; a session that runs a sandbox needs all of max_sandboxes,
  max_gpus, max_runtime_sec, gpu_hours` as the `error` of `exit.json`; the
  return code and the document are unchanged. Any other partial grant stops
  the run at start-up (see
  [`HYPERLOOM_GRANT_LIMITS`](#required-hyperloom_grant_limits-states-all-four-totals-or-max_runtime_sec-alone)).

| Old | New |
|---|---|
| `hyperloom.measure.runner.native.build_check` | removed |
| `hyperloom.measure.runner.native.session_builds`: `NativeBuildsRefused`, `check_native_tree`, `open_native_builds`, `start_native_builds` | removed |
| `SessionNativeBuilds(root, component, checkout, session)` and its `build_tree`, `check_tree`, `accept`, `current`, `checkout` | `SessionNativeBuilds(root, component, session)`; the methods are removed |
| `hyperloom.measure.runner.native.session.component_checkout` | private; use `pinned_checkouts` |
| `hyperloom.rounds.suite.rounds`: `run_accuracy_suite_round`, `AccuracyRound`, `ACCURACY_DIR`; `hyperloom.rounds.suite.config.accuracy_config` | removed |
| `inference_suite.RunnerLayer`, `inference_suite.contracts.RunnerLayer` | removed |
| `ServerConfig.candidate`, `ServerConfig.runner` (`server.candidate`, `server.runner` in `config.yaml`) | removed; use `server.user` |
| `inference_suite.CLIENT_SCRIPT`, `inference_suite.CLIENT_ROOT_ENV`, `inference_suite/load/client_script.py` | removed |
| `hyperloom.common.perf_metric.guard_holds` | removed; the KEEP gate's rule is in `hyperloom.rulegate.agentx` |
| `hyperloom.scheduling.budget.MB_SECONDS_PER_HOUR`, `hyperloom.contracts.blackboard.records.SECONDS_PER_HOUR` | `hyperloom_common.timeutil.SECONDS_PER_HOUR` |
| `hyperloom.hosted.toolbox_inputs.ToolboxInputsError` | `hyperloom.scheduling.hosted_peers.ToolboxInputsError` |
| `hyperloom.hosted.toolbox_inputs.hosted_toolbox_inputs(host, session_dir=, tp=)`, which returned a dict | `hyperloom.scheduling.hosted_peers.hosted_toolbox_inputs(host, layout, tp)`, which returns `HostedToolboxInputs` |
| `hyperloom.hosted.toolbox_inputs.grant_limits_totals` | removed; use `hyperloom.hosted.host_info.HostInfo.sandbox_grant()` |
| `hyperloom.scheduling.hosted_run.EXIT_FILE` | `hyperloom.hosted.entry.EXIT_FILE` |

### Required: `hyperloom conc-sweep` sweeps a multi-branch session

`hyperloom conc-sweep SESSION_DIR` is now `hyperloom-multibranch conc-sweep
SESSION_DIR`: it sweeps the root of a closed multi-branch session and the commit
FINAL chose (see [Concurrency sweep after CLOSE](../how-to/run-multibranch.md#concurrency-sweep-after-close)).
Before, it swept a finished `hyperloom optimize` session.

- The directory of an optimize session is refused, exit 2:
  `hyperloom: error: SESSION_DIR is no multi-branch session that ran: ...`.
- `--conc-sweep-concs` means what it did. `--conc-sweep-parallel`,
  `--launch-info-file`, `--degraded-kb` and `-v` are accepted as well.
- A session another run holds exits 3; it exited 2.
- `hyperloom-multibranch conc-sweep` on a directory without a session manifest
  ended in a `FileNotFoundError` traceback; it now exits 2 with the line above.

### Required: multi-node optimization is removed

A session runs on one node. These are unrecognized arguments or unknown
commands, so drop them:

* `--nodes`, `--mn-backend`, `--mn-image`, `--cpus-per-node` and `--mem-per-node`.
* `--pd-mode` and the PD shape flags (`--pd-prefill-*`, `--pd-decode-*`,
  `--pd-transfer-backend`, `--pd-ib-device`).
* `hyperloom multi-node` and `python -m inference_suite multinode`.

`HYPERLOOM_MN_*` variables are no longer read. Multi-node archives, including
`variant_*/mn_warmup/` directories, are no longer read by report tools.

### Required: multi-branch specialists are dealt no session directions

A multi-branch session no longer hands its branches a direction from a built-in
list, and its scheduler no longer opens a branch for each direction no branch
has held. `--specialist-prompt` is unchanged. Nothing inside Hyperloom reads
what is removed; importing a removed name fails with `ImportError`, and passing
or reading a removed attribute fails with `TypeError` or `AttributeError`.

- `hyperloom_multibranch.specialist.directions` is gone, with `DIRECTIONS`,
  `CHECKOUT_DIRECTIONS`, `SCRIPTABLE_DIRECTIONS`, `session_directions`,
  `session_direction` and `direction_name`, and `SpecialistRuntime` no longer
  takes `directions=`.
- `hyperloom_multibranch.scheduling.judge.coverage_floor`, `JudgeView.undealt`,
  `JudgeDecision.unfocused`, `SpecialistLifecycle.undealt_directions` and
  `BranchTask.focus` are gone. The judge's state no longer carries
  `undealt_directions`, and a judge row of `MB-scheduling/MB-decisions.jsonl`
  no longer carries `detail.unfocused`.
- An EXHAUSTED branch-log record no longer has a `direction` key:
  `Exhausted.direction` is gone, and a record written with the key still
  reads, the key ignored. `exhausted_records` is gone: use `latest_exhausted`.
- While EXPLORE has time for a new branch, the opening batch fills every free
  branch slot; before, it opened one branch for each built-in direction not
  yet held, within the free slots (5 directions for a server built from its
  checkout or a scriptable session, 11 for an installed framework), and never
  fewer than tests run at once. A session with more slots than that and fewer
  tests at once than slots starts more branches: `--max-branches 8` with
  `--max-parallel-tests 2` on llama.cpp opened 5 and now opens 8. The default
  4 branches on one test at a time opened 4 and still do. After the opening
  batch a free slot is filled only when the judge asks for a branch: a judge
  that answers `open: 0` leaves it empty, where before the scheduler also
  refilled it while a built-in direction had not been held.

### Required: `--max-k-per-branch` defaults to `--max-parallel-tests`, and every branch opens at it

`--max-k-per-branch`, the most tests a specialist branch runs at once, defaults to `--max-parallel-tests` instead of
2, and every branch opens at it: a specialist branch the judge opens or `--specialist-prompt` gives, and an
`--autonomous-agent` branch or a component agent's share branch, which opened at 1. A specialist submits each
independent candidate for its head as it is ready, and the judge lowers or raises a branch's K from there; it cannot
lower a new branch's K before the branch's grace period ends. An agent still runs one test at a time.

* More tests can run per wall hour, so `--max-gpu-hours` and a hosted grant can be spent faster. Pass
  `--max-k-per-branch N` to lower the cap. No setting brings back the old opening of K 1 under a cap of 2:
  `--max-k-per-branch 1` opens every branch at 1 and leaves the judge nothing to raise. A hosted session passes no
  `--max-k-per-branch`, so it runs at the new default.
* The judge's state in `MB-scheduling/MB-judge.jsonl` carries `idle_test_slots`, `queued_tests` and each branch's
  `tests_running` and `tests_queued` instead of `toolbox_headroom`. In `MB-scheduling/MB-decisions.jsonl` a judge
  row no longer carries `open_k`, an `open` row's `k` is the K the branch opens at, and a `set_k` row records each
  change the judge makes. `MB-manifest.json` records `quota-7` under `policy_versions`.

### Required: a session that sends a prompt file needs a tokenizer the benchmark client can load

In a session whose workload sends a prompt file (`DATASET_PATH`), the warmup round and the warmup requests before each
measured pass send random prompts of the session's ISL and OSL instead of the file, so a server that keeps what it
saw across requests (a prefix cache, a draft model's n-gram table) no longer meets the measured prompts already
answered. The measured rounds, their counts and their grading are unchanged.

* The random prompts are made with the served model's tokenizer. A model path that holds no tokenizer the client can
  load, which such a session ran with before, now fails the baseline's first measured round, before any candidate
  runs. Give the model its tokenizer, as a session on random prompts needs.
* A warmup round's throughput is no longer comparable with the measured round's.
* Each concurrency level of such a session's sweep, after CLOSE and in FINAL, boots a server of its own, so the
  sweeps take longer; on a hosted runner such a test's attempt timeout is the test timeout times its points.

### Required: `--no-trust-remote-code` in a launch is honoured

A launch whose server arguments end with `--no-trust-remote-code` (or `--no-trust_remote_code`,
`--no_trust_remote_code`) no longer gets `--trust-remote-code` appended for a model Hyperloom treats as needing the
model repository's code (a `config.json` whose `auto_map` names a custom `AutoTokenizer`, a Kimi K2.5 config, or
Qwen3.6-35B-A3B), and its benchmark client loads the tokenizer without that code too: `BENCH_TRUST_REMOTE_CODE` and
`HF_HUB_TRUST_REMOTE_CODE` default to `0`, the round's `config.yaml` has `trust_remote_code: false` and the client's
argv in `launch.json` has no `--trust-remote-code`. Before, the server and the client ran the repository's code
although the launch had turned it off.

* A model that loads only with its repository's code, launched with the negation, now fails when its server or
  client loads it. Drop the negation for such a model.
* The last of the switch and its negation decides; `--trust-remote-code=false` is neither. A value you set for either
  client variable is kept. Launches without the negation, and the AgentX replay, are unchanged.

### Required: GEAK is no longer installed or a kernel backend

Hyperloom no longer installs GEAK, and nothing selects a kernel backend:
KernelForge is the only one. GEAK runs only as a third-party agent, on a
branch `--autonomous-agent` opens with a GEAK checkout, which the session
launches and reads through GEAK's `interface/run_e2e.py` (see
[GEAK on an autonomous branch](../how-to/run-multibranch.md#geak-on-an-autonomous-branch)).

- `install.sh` no longer clones or pip-installs GEAK, fetches Node for it, or
  writes `GEAK_*` into the kernel-agent env file or `.env`. Drop `GEAK_REPO`,
  `GEAK_REF`, `GEAK_ROOT`, `GEAK_E2E_RUNNER`, `GEAK_CLAUDE_BIN`,
  `GEAK_NODE_BIN`, `GEAK_CODEX_BIN`, `GEAK_AGENT_BACKEND`,
  `GEAK_AGENT_PROFILE`, `GEAK_AGENT_AUTO`, `GEAK_BASE_URL` and `GEAK_API_KEY`
  from `.env` and your shell: nothing reads them, and `GEAK_API_KEY` is no
  longer treated as a retired credential. `GEAK_CLAUDE_MODEL` is the one
  `GEAK_*` name still read, and the only one a `.env` lends: it names the
  Claude model GEAK's own runs use on an autonomous branch, preflight sets it
  from the Claude model in effect where it is unset, and the installer no
  longer writes it. A `GEAK@<sha>` or `InferenceX@<sha>` checkout an earlier
  install left under `HYPERLOOM_CACHE_DIR` is no longer pruned; delete it by
  hand.
- `HYPERLOOM_CLAUDE_CLI_PATH` is not read: put the Claude CLI on `PATH` and drop it.
- No command takes `--kernel-optimizer`; passing it is a usage error.
  `KERNEL_OPT_BACKEND_ORDER` is neither exported nor lent from `.env`: drop it.
- The Recipe KB scope is `tp`, `conc`, `isl` and `osl`; `kernel_optimizer` is
  gone from the scope and from a record's provenance. Records filed under the
  old scope (a local champion file such as
  `champions/conc=64,isl=1024,kernel_optimizer=forge,osl=1024,tp=8.json`) are
  not read; a new session files its records under the new scope.
- A rendered MLPerf point no longer carries `--served-model-name kimi-k3` in
  its server arguments, which only GEAK's handoff launched from; the round
  still serves the name `MLPERF_AGENTIC_MODEL` gives.
- **Removed modules.** `hyperloom.common.agent_cli` is removed, and with it
  these names: `KernelOptimizer` in `hyperloom_multibranch.scheduling.settings`;
  `forge_explicitly_enabled` in `hyperloom_common.env`; `is_rocr_level` in
  `hyperloom_common.visible_devices`; `resolve_e2e_runner` in
  `hyperloom.common.dep_checkouts`; `overlay_is_loadable` and
  `validate_overlay_pythonpath` in `hyperloom.common.overlay`;
  `resolve_gpu_pin`, `coerce_tp`, `resolve_handoff_gpu_ids`,
  `resolve_handoff_gpu_ids_space`, `resolve_handoff_physical_gpus`,
  `resolve_handoff_tp` and `resolve_serving_fidelity` in
  `hyperloom.rounds.gpu.gpu_pin`; `GpuHandoff`, `free_gpus_for_handoff` and
  `reap_orphaned_servers` in `hyperloom.rounds.serving.server_lifecycle`;
  `MLPERF_CORPUS` in `hyperloom.common.agentx_workload`; `replayed_trace` in
  `hyperloom.rounds.workload.agentx_report`; and `GEAK_METRIC_INTVTY`,
  `GEAK_METRIC_OUTPUT`, `build_agentx_workload_spec`, `geak_acceptance`,
  `geak_grading_fields` and `geak_metric_axis` in
  `hyperloom.rounds.workload.agentx_switch`. The fields
  `Workload.kernel_optimizer`, `SessionProfile.kernel_optimizer`,
  `MaterializeOptions.grading` and `BenchmarkPoint.workload_spec` are gone too.
  Out-of-tree Python that imports any of them fails with `ImportError`, and
  passing or reading a removed field fails with `TypeError` or
  `AttributeError`.

### Required: unread result-manifest and resource fields and duplicate Python contracts are removed

Nothing inside Hyperloom read any of these. A removed document field is no
longer written; importing a removed name fails with `ImportError`, and passing
or reading a removed attribute fails with `TypeError` or `AttributeError`.

- The result manifest (`measurement_result.v2`) no longer carries
  `runner.ecc_delta` or `timing.runner_started_unix`,
  `timing.spec_received_unix`, `timing.server_ready_unix`,
  `timing.finished_unix`, `timing.jit_compile_sec` and
  `timing.model_load_sec`; `timing` holds only `phases`. The schema keeps its
  version and no longer lists these keys, and a manifest an older runner
  signed with them is refused (`unknown key`). For the time a test spent,
  read `timing.phases`; for its compile seconds, read
  `jit_cache.jit_compile_sec`. In Python, `hyperloom.measure.manifest.EccDelta`,
  `RunnerFacts.ecc_delta` and those six `Timing` attributes are gone.
- A `specialist_resources` record in the session's `agents/resources.jsonl`
  (and in the breakdown's `specialist_resources`) no longer carries
  `worktree_disk_bytes` or `selfcheck_venv_disk_bytes`: the agent runner
  measured paths under the agent's workspace that no launch creates, so both
  were always `null`. Records written before still carry them.
  `hyperloom.orchestrator.specialists.resources.dir_usage_bytes`, which only
  they used, is gone, with no replacement.
- `hyperloom.measure.jit.native.laying.NamedBuild` is gone, and
  `hyperloom.measure.spec` no longer defines a `BuildRef` of its own: use
  `hyperloom.measure.jit.native.needs.BuildRef` (the same three fields,
  `root_id`, `key` and `manifest_sha256`), which `spec.Environment.builds`,
  `CompiledEnvironment.build_refs` and `sheet_builds` now hold and take.
  `spec.BuildRef` still imports, as that same class, but `BuildRef.parse` is
  gone; parse a sheet with `MeasurementSpec` or `Environment.parse`.
- `hyperloom.measure.jit.session.Contribution` and `KindReport` are gone:
  `JitCacheReport.kinds` holds `hyperloom.measure.manifest.JitKindFacts`,
  whose `contribution` is a `JitContribution`, with the same fields;
  `KindReport.document()` is `JitKindFacts.to_document()`.
- `hyperloom.measure.runner.jit.ColdStart` and `cold_start` are gone: use
  `server_builds(files)`, which returns the `BuildLog` that was
  `ColdStart.builds`.
- `hyperloom.orchestrator.knowledge.config` is gone: import `KnowledgeConfig`
  and `KnowledgeStoreMode` from `kernelforge.config`, whose `local_root` is a
  `Path`. Its `from_env` no longer takes `local_root`, `kb_store_url` or
  `kb_store_token`; put `KNOWLEDGE_LOCAL_ROOT`, `KB_STORE_URL` and
  `KB_STORE_TOKEN` in the mapping it reads.

### Required: files and fields nothing read are no longer written

Nothing inside Hyperloom, nor any tool we know of, read these. A reader of one
finds it missing.

- `kernelforge gemm-tune run` no longer writes `tuning_artifact_manifest.json`.
- A forge-loop KB Store kernel record's value no longer carries `dtypes`, and
  its `experience.md` no longer lists "Input dtypes".
- A forge-loop experiment record (`forge_experiments/<experiment_id>.json`)
  no longer carries `task_id`, `backend`, `kernel_backend`, `description`,
  `target_wall_ms`, `created_at`, `ended_at`, `changes_reverted` or
  `iterations`; an `iteration_count` counts the iterations instead.
- forge-loop no longer writes `forge_experiments/pr_refs/provenance.json`.
- A multi-branch session no longer writes `MB-reports/frontier.jsonl`; the
  frontier scores the judge read stay in its prompts in
  `MB-scheduling/MB-judge.jsonl`. In Python, `FrontierScoring` no longer takes
  `log`, and `FRONTIER_LOG`, `FRONTIER_LOG_FORMAT` and `frontier_log_line` are
  gone.
- A measured test's signed output no longer contains `farm_inventory.json`.
- `report.json` is `inference-suite-report/4` and drops `base_digest` and
  `launch_digest` (read them from `launch.json`), `agentx.error_rate_definition`,
  `agentx.request_export`, `agentx.pairing_key`, `scriptable.result_file`,
  `mlperf.result_file`, `power.file`, `power.window_s` and, from `profile`,
  `has_step_traces`, `window_open_unix`, `window_close_unix` and
  `running_requests_in_window`; `profile/capture.json` drops `window_open_unix`
  and `running_requests_in_window`, and an AgentX profile round no longer
  scrapes `/metrics` when its window opens. A `/3` report is refused.

### Required: `phase_report`, `PHASE_ORDER` and `socket_versions` are removed

Importing a removed name fails with `ImportError`.

- `python -m hyperloom_multibranch.toolbox.phase_report <session_dir>
  [--json]`: the command now fails with `No module named
  hyperloom_multibranch.toolbox.phase_report`. Each measured test's `phases`
  and `unaccounted_seconds` stay in the session's
  `toolbox/submissions.jsonl`; sum them from there.
- `hyperloom.measure.phases.PHASE_ORDER`: no replacement; the phase names are
  the ones each test's `phases` carries.
- `hyperloom.measure.versions.socket_versions`: no replacement. A new
  multi-branch session no longer hashes the measurement and sandbox sources,
  and its manifest fingerprint's `sockets` (in `session_breakdown.json`) is
  always empty.

### Required: `hyperloom-multibranch` reads `.env` and checks the LLM credentials and model

Every `hyperloom-multibranch` command but `hosted run` and `review` now takes
what its shell leaves unset from the checkout's `.env` and from the
kernel-agent env file `install.sh` wrote, when there is one, as `hyperloom
optimize` did; the shell still wins. A variable that was only in `.env` now
takes effect: `HYPERLOOM_KB_URL` and `HYPERLOOM_KB_TOKEN` there start the
Experience KB, `KB_STORE_URL` and `KB_STORE_TOKEN` the Recipe KB; a
`HYPERLOOM_AGENTX` there must agree with `--workload` and a
`HYPERLOOM_BENCHMARK_CONFIG` there is refused, as either is from the shell. Drop the `load_dotenv_no_clobber` step from launch scripts, or
keep it: it changes nothing.

Before it creates the session directory, a session (every command but
`conc-sweep`, which calls no LLM) now exits 1 when the LLM
credentials are ones `hyperloom optimize` refused (no usable endpoint and key,
or one provider's key with the other's endpoint), so a CLI logged in by other
means with no credential in the environment no longer starts one; and, when
its roles run on Claude, when the gateway's model catalog does not list
`CLAUDE_MODEL` or cannot be read. Set the credentials in the shell or `.env`,
and `CLAUDE_MODEL` to a model the gateway lists.

### Recommended: name the RSI archive a local multi-branch session should use

A `hyperloom-multibranch` session measured on the host's own cards no longer
refuses to start without `HYPERLOOM_RSI_ARCHIVE`: unset, it uses `rsi-archive`
in the workspace (`USER_DATA_PATH`), made when missing, so its sessions learn
only from the sessions of that workspace. Keep exporting it to share one
archive across workspaces; a named directory that does not exist is still
refused, and a hosted session still requires it.

A session now records the archive it uses in `MB-manifest.json`
(`rsi_archive`). A `run --resume`, `final-only` or `conc-sweep` of it that
leaves the variable unset was refused and now takes the recorded archive,
wherever it is run from; a recorded archive that was moved or removed is
refused, so name the archive in the variable then. A leg that names another
archive than the recorded one takes it and logs a warning: unless that archive
already holds the session's tree, its CLOSE archives the tree there and runs
the knowledge steps, again when an earlier CLOSE ran them on the recorded
one. A session an earlier release wrote records none. `run --resume` and
`final-only` are refused over it whatever is named
([finish in-flight sessions before upgrading](#required-finish-in-flight-sessions-before-upgrading)),
and so is a `conc-sweep` over it: its base launch records no digest this
release reads (see the base launch entry below).

### Required: a local multi-branch session's runner cache is the workspace's own, and must be writable

Unset, the runner cache of a `hyperloom-multibranch` session measured on the
host's own cards is now `runner-cache` in the workspace (`USER_DATA_PATH`)
rather than `/runner-cache`. A host that kept the staging in `/runner-cache`
sets `HYPERLOOM_RUNNER_CACHE=/runner-cache`, or lets the next session publish
it again in the workspace. That fetches it once more: a session that cannot
fetch it fails when it publishes. The model's own long-context prompt set is
staged again in the workspace's cache as well. A set `HYPERLOOM_LONG_CONTEXT`
names is only read: one built into `/runner-cache` is not found in the
workspace's cache, and the session stops when it builds its toolbox, saying
that the set is not staged. Set `HYPERLOOM_RUNNER_CACHE=/runner-cache` for
such a set, or build it into the new cache.

Named or not, the directory is made when missing and checked for a write, by
creating and removing a file in it, before the session directory is created;
the command exits 1 naming the variable when it cannot be made, with the
error the make met, or written. Before, the cache was not checked when the
session started: a session whose named cache already held the staging ran
even where its account could not write the cache. Give the account write
access to the cache, or leave the variable unset.

### Required: the preflight modules moved out of `hyperloom.inference_optimizer.cli`

`hyperloom.inference_optimizer.cli.preflight_env`, `.credentials` and
`.model_catalog` are now `hyperloom.common.preflight.preflight_env`,
`.credentials` and `.model_catalog`, the checks `hyperloom-multibranch` runs.
The old paths fail with `ImportError`. `preflight_env.provider_only_mode` and
`credentials.resolve_llm_endpoints` are public; load the operator's `.env` and
kernel-agent env file with `preflight_env.load_operator_env_files()`.

### Required: the session's base launch moved to `hyperloom.launch`, and its digest to `base_launch.digest`

`hyperloom.orchestrator.state.base_launch` and
`hyperloom.inference_optimizer.session.base_launch` are now one module,
`hyperloom.launch.frozen_base`. `SessionLaunch`, `BaseLaunchUnresolved` and
`resolve_server_base` moved from `hyperloom.inference_optimizer.cli.base_launch`
to `hyperloom.launch.resolve`, `resolve_run_max_model_len` from
`hyperloom.inference_optimizer.cli.launch_shape` to
`hyperloom.launch.context_length`, and `AgentXWorkload` and
`write_agentx_benchmark` from `hyperloom.inference_optimizer.cli.benchmark_config`
to `hyperloom.launch.agentx_benchmark`; `_validate_agentx_benchmark` is
removed, since only an operator's `--benchmark-config` file needed it. The old
paths fail with `ImportError`.
`write_base_launch` and `shared_state_fields` are removed: `freeze_base` is the
one writer of a session's base.

The digest of the base a session froze is now recorded in
`base_launch.digest`, beside `base_launch.json` in the session directory (a
multi-branch session's `MB-toolbox`). Before, it was the `base_launch_digest`
field of that directory's `state.json`, so reading a multi-branch session's base
loaded the optimize Coordinator's state. A `base_launch.json` that is not the
base the digest names, or that is gone, is refused with the same message as
before. Freezing a base no longer creates or rewrites `state.json`: a
multi-branch session's `MB-toolbox` holds no `state.json` and no
`retest_view.json` any more.

A session an earlier release wrote has no `base_launch.digest`, and this
release does not read the digest from its `state.json`. `run --resume` and
`final-only` already refuse such a session when they admit it
([finish in-flight sessions before upgrading](#required-finish-in-flight-sessions-before-upgrading)).
A concurrency sweep over one that finished under the earlier release, which
was not refused before, now is, before any point is measured:
`hyperloom-multibranch conc-sweep` refuses the sweep, naming the reason:

```text
<session>/MB-toolbox/base_launch.json has digest sha256:… but the session recorded (none) in base_launch.digest: another Hyperloom release or tree wrote this session, or the file was removed. A session is continued only by the tree that wrote it: finish it under that tree, or start a new one
```

Sweep such a session under the release that wrote it.

### Required: the Recipe KB client and the workspace's Experience KB service moved out of the optimizer

The workspace's Experience KB service is now run as
`python -m hyperloom.experience_kb_service`; `python -m
hyperloom.inference_optimizer.experience_kb_service` fails with `No module named
hyperloom.inference_optimizer.experience_kb_service`. Its subcommands
(`init-env`, `ensure`, `health`, `label`, `labels`, `restore`, `exclude`,
`export`, ...), their flags and their output are unchanged, and `label` and
`labels` still default to the `inference-recipe-v1` schema, now read from the
packaged declaration instead of by loading the `hyperloom-sbd-v6` mapping. The setup skill
generates the new command; replace the old module path in any script or `.env`
tooling of your own. `mapping_schema_ref` is now `declaration_schema_ref`, and
`MAPPING` is removed.

The Recipe KB client is now the `hyperloom.recipe_kb` package:
`hyperloom.orchestrator.knowledge.remote_recipe.client`, `.models` and
`.sanitize` are `hyperloom.recipe_kb.client`, `.models` and `.sanitize`;
`CURRENT_KNOWLEDGE_SCHEMA_VERSION`, `RECORD_KIND_HYPERLOOM_RECIPE`,
`has_replay_material` and `knowledge_to_warm_recipe` moved from
`remote_recipe.values` to `hyperloom.recipe_kb.document`; and
`hyperloom.inference_optimizer.recipe_snapshot_constants` is
`hyperloom.recipe_kb.identity`. `RecipeScope.from_state` and
`KBSelectionProfile.from_state` are removed with
`hyperloom.orchestrator.knowledge.remote_recipe`; import `KBStoreError` from
`hyperloom_common.kb_store`. The old paths fail with `ImportError`. What is
written to and read from the KB Store is unchanged. Their log records now come
from the `hyperloom.recipe_kb.client` and `hyperloom.recipe_kb.identity`
loggers instead of `hyperloom.orchestrator.knowledge.remote_recipe.client` and
`hyperloom.inference_optimizer.recipe_snapshot_constants`, and the service's
from `hyperloom.experience_kb_service`: update a logging filter that names the
old ones.

### Required: the trace analysis package is `hyperloom.trace_analysis`

`hyperloom.orchestrator.trace_analysis` (the trace readers and the `hl_trace`
digest) moved to `hyperloom.trace_analysis`, with the same modules beneath it.
No flag, environment variable or artifact changes.

* A log line of these modules names the logger
  `hyperloom.trace_analysis.<module>` instead of
  `hyperloom.orchestrator.trace_analysis.<module>`: change a log filter that
  matches the old names.
* Out-of-tree Python that imports the old path fails with
  `ModuleNotFoundError`.

### Optional: repair a combo with `hyperloom enablement` before a multi-branch session

`hyperloom enablement` is a new command that tries a combo's baseline and, when its server does not serve or its
answers fail the accuracy floor, repairs it one round at a time, without a `hyperloom optimize` session. It leaves
`<out>/handover/base_launch.json` for `hyperloom run --reference-script`, with `verdict.json` beside it, and exits 0
only when the combo is enabled. See
[Repairing a combo first](../how-to/run-multibranch.md#repairing-a-combo-first-hyperloom-enablement).

What `hyperloom optimize --enablement` did that the command does not:

| `hyperloom optimize --enablement` | `hyperloom enablement` |
|---|---|
| Installs another framework or dependency version for a round into a venv of the session (`needs_runtime`) | Tries it in a throwaway venv, then installs it into the interpreter the server runs; not undone |
| Builds aiter, sgl-kernel or vLLM from source into a tree of the session (`needs_targeted_build`), on a specialist's request or by itself after a compiled-code failure | Builds it in an isolated venv on a specialist's request only, then installs the wheels of what it built into the interpreter the server runs; `HYPERLOOM_ENABLEMENT_DISABLE_TARGETED_BUILD` is not read |
| `--enablement launch` or `eval` repairs boot failures only, or accuracy failures only | One behaviour: both are repaired |
| Goes on to optimize in the same session once the combo serves | Ends; start `hyperloom run --reference-script <out>/handover/base_launch.json` |
| `--resume-from` continues the lane | A stopped run starts over |
| Records the lane as the `enablement` event of `session_breakdown.json` | Writes no session breakdown; read `handover/verdict.json` |
| Writes the handover under `<session>/reports/enablement/handover/` when the lane ends on a combo that boots | Writes `<out>/handover/` on every run, a passing baseline and a failed repair included |

### Required: `hyperloom enablement` installs another version or a compiled build into the environment

A round of `hyperloom enablement` may ask for another version of the framework or of a dependency
(`needs_runtime`) or for a compiled build of aiter, sgl-kernel or vLLM (`needs_targeted_build`). The request is
tried in a throwaway venv first and, when it resolves, builds and imports there, installed into the interpreter the
server runs, where nothing undoes it. `hyperloom optimize --enablement` kept such a runtime in a venv or a tree of
its session and reached it through `PATH` and `PYTHONPATH`, which no base launch record carries, so a combo repaired
that way could not be handed to a multi-branch session.

What to do:

- Run the command where nothing else measures: it replaces packages of the container it runs in.
- When the run ends not enabled after an install (`environment_changed`, or any stop reason whose `detail` says
  packages are still installed), restart the container before the next run.
- After a container restart, run `<out>/handover/rebuild.sh` before `hyperloom run --reference-script
  <out>/handover/base_launch.json`. It exits non-zero when the environment is not the recorded one.
- A handover that made such an install names `environment_closure` in `base_launch.json`. Start the session with
  `HYPERLOOM_ACTIVE_IMAGE_REF` and `HYPERLOOM_ACTIVE_IMAGE_DIGEST` unset: with either set, `hyperloom run` and
  `hyperloom enablement` refuse the record, since the image they name is no longer what the environment holds. A
  session started from it writes no recipe back to the Recipe KB (`incomplete_recipe`), as for any `unexpressed`
  entry.

The enablement mandate tells the specialist how to ask for either; that an install is made in place and is not undone
is told to the specialist in the command's own instructions.

### Required: TraceLens is removed

Hyperloom's own trace digest reads the profile's trace in process, with no
model; see [Trace analysis](kernel-execution-path.md#trace-analysis).
[TraceLens](https://github.com/AMD-AGI/TraceLens) is no longer installed, run
or read, and there is no switch that brings it back.

* **Install.** `install.sh` no longer clones or installs TraceLens or
  TraceLens-internal, pins `pandas<3` for them, or checks for TraceLens's perf
  report CLI. It no longer writes `TRACELENS_ROOT`, `TRACELENS_INTERNAL_ROOT`
  or `TL_EXTENSION` into `.env` or the kernel-agent env file, and no longer
  prunes `TraceLens@<sha>` checkouts under `$HYPERLOOM_CACHE_DIR`: delete one an
  earlier install left there by hand.
* **No TraceLens report.** A profile no longer produces TraceLens's
  `perf_report.xlsx`, its `perf_report_csvs/*.csv`, `analysis.md` or
  `kernel_candidates.json`, and the multi-branch `tracelens` tool's result no
  longer names a `trace_report_path`. A reader of any of them reads the
  digest's `digest.md`, `ops.csv` and `trace_digest.json` instead; the kernel
  rewrite opportunity analysis no longer looks for `kernel_candidates.json`.
* **Removed modules.** `hyperloom.trace_analysis.tracelens` is removed
  (`python -m hyperloom.trace_analysis.tracelens.tracelens_analysis` fails with
  `No module named`), and with it the helpers only it used:
  `hyperloom.trace_analysis._trace_reader`,
  `hyperloom.trace_analysis.count_gpu_kernel_events` (with `is_kernel_event`,
  `open_json` and `UNREADABLE_TRACE_ERRORS` in
  `hyperloom.trace_analysis._trace_inputs`), `first_str` in
  `hyperloom_common.coerce`,
  `tracelens_root` and `tracelens_arch_json` in
  `hyperloom.common.dep_checkouts`, `tracelens_analysis_mode` in
  `hyperloom.frameworks.framework_registry`, `resolve_known_source_prefixes` in
  `hyperloom.frameworks.framework_paths`, and `PEAK_PRECISIONS` in
  `hyperloom_common.gpu_card`. `hyperloom.common.codex_session` keeps only the
  Codex SDK loader and gateway settings the multi-branch Codex specialists use:
  `CodexSession`, `CodexSessionConfig`, `CodexTurnRequest`, `run_codex_turn`,
  `codex_sandbox`, `resolve_codex_sandbox_mode`,
  `probe_codex_sandbox_capability`, `normalize_codex_result`,
  `normalize_codex_usage`, `CodexSessionResult`, `CodexSessionError`,
  `CodexSessionTimeoutError`, `CodexHomeCleanupError`, `CODEX_SANDBOX_MODES`,
  `CODEX_SANDBOX_MODE_ENV`, `DEFAULT_CODEX_SANDBOX_MODE` and
  `HYPERLOOM_RUNTIME_DIR_ENV` are removed.
  `hyperloom.trace_analysis.rocprofv3_analysis`, which nothing called, is
  removed too. Out-of-tree Python that imports any of them fails with
  `ImportError`.
* **Environment variables no longer read.** Drop `TRACELENS_ROOT`,
  `TRACELENS_INTERNAL_ROOT`, `TL_EXTENSION`, `TRACELENS_MIRROR_DIR`,
  `HYPERLOOM_TRACE_ANALYSIS_ROUTE`,
  `HYPERLOOM_TRACELENS_STREAM_IDLE_TIMEOUT_SEC`,
  `HYPERLOOM_TRACELENS_TOOL_IDLE_TIMEOUT_SEC`,
  `HYPERLOOM_STRICT_GATEWAY_MARKERS`,
  `HYPERLOOM_COLLECTIVE_ALLOW_INFERRED_SHAPES`, `HYPERLOOM_CODEX_SANDBOX_MODE`,
  `HYPERLOOM_MN_PD_GATE_POLICY`, `HYPERLOOM_ENABLE_PATCH`,
  `HYPERLOOM_SGLANG_PATCH_EXACT_VERSIONS`,
  `HYPERLOOM_SGLANG_PATCH_ALLOWED_MINORS`,
  `HYPERLOOM_VLLM_PATCH_EXACT_VERSIONS`, `HYPERLOOM_SGLANG_VERSION_PIN`,
  `HYPERLOOM_PROFILE_SHAPE_DISCOVERY`,
  `HYPERLOOM_PROFILE_SHAPE_DISCOVERY_FORCE`,
  `HYPERLOOM_PROFILE_AUTO_COMPUTE_BOUND` and
  `HYPERLOOM_MN_PROFILE_COMPUTE_BOUND` from `.env` and your launchers. The
  TraceLens split, capture-folder, benchmark-timeout, threshold and repository
  variables are not read either (see
  [Recommended: drop variables Hyperloom no longer reads](#recommended-drop-variables-hyperloom-no-longer-reads)).
* **No runtime patches.** No profile round patches vLLM, SGLang or xDiT, and
  the multi-node `apply-tracelens-patch` command is gone. A rendered point YAML
  no longer carries `HYPERLOOM_TRACELENS_PATCH_STATUS`,
  `TRACELENS_SHAPE_DISCOVERY` or `--enable-shape-discovery-for-cuda-graph-profile`,
  and a test record no longer gets the `profile_patch_not_laid` note.
* **Only the latest framework versions are supported for profiling**: those the
  [compatibility matrix](https://rocm.docs.amd.com/projects/hyperloom/en/latest/compatibility.html)
  recommends (SGLang 1.0.0, vLLM 0.35.0, ATOM at its pinned commit). On an
  older version that lacks the step annotations or capture traces the digest
  reads, the digest covers less of the trace and warns.
* **xDiT profiles are digested in one window.** xDiT annotates no serving
  step, so its trace is one `whole` window with no prefill/decode split, and
  the digest warns `no_step_annotations`, which marks the roofline degraded
  (kernel work still dispatches on it, labelled). An xDiT profile round no
  longer adds `--profile_capture_phase --profile_with_stack`, which only the
  TraceLens patch of a known xDiT commit made available, so the trace carries
  no Python stack and few kernels get a module.
* **Profile rounds.** A vLLM profile round now passes
  `--profiler-config.torch_profiler_record_shapes True` and, on vLLM 0.26 or
  later (whose profiler config has the field; an older one refuses it),
  `detailed_trace_annotation True`, so its trace carries shapes and detailed
  step annotations; on an older vLLM the digest reads the plain annotation.
  An ATOM profile round sets `ATOM_ENABLE_DETAILED_ANNOTATION=1`
  and `ATOM_PROFILER_MORE=1` for step annotations and shapes, but not
  `--mark-trace`: on gfx942 it faults the first warmup forward of a dense FP8
  model, so ATOM graph replays are labelled by kernel name only. A multi-node roofline whose
  trace is GPU-idle is no longer profiled again with DP attention stripped.
* **No fusion hints.** forge-fuse is no longer given fusion hints.
* **Lower efficiencies.** A GEMM's efficiency, and every roofline ceiling, is
  computed against the card's vendor peak, not TraceLens' measured achievable
  peak, so the same kernel reads a lower efficiency than before. A
  multi-branch session's `roofline_ceiling` rests on vendor peaks. The
  `gpu_arch_json_vendor_peak` warning no longer occurs.
* **Warnings.** The digest's warnings reach `trace_health_warnings` under
  their own codes: `no_step_annotations`, `no_graph_captures`, `speculative_decoding` and
  `low_<coverage>` (`low_stepped`, `low_graph_labelled`, `low_with_shapes`,
  `low_with_module`).
* **Warnings no longer written.** `steady_state_chunk_missing`, `steady_state_chunk_low_quality`,
  `trace_split_phase_unconfirmed`, `trace_split_manifest_missing`,
  `high_gpu_idle_pct`, `kernel_source_unresolved` and
  `tracelens_analysis_failed` no longer occur, and a roofline is no longer
  retried for a missing steady-state chunk.
* **Multi-branch tools.** The `tracelens` and `roofline` tools are one tool,
  `trace`; a `start_analysis` that names either old tool is refused. Its result
  names `digest_md_path`, `ops_csv_path`, `trace_digest_path` and, when the
  graded wave is not degraded, `kernel_shares_path`, and its pointer still
  carries the op shares.
* **`session_breakdown.json`.** The schema stays `v6.1`; see
  [the dispositions](session-breakdown.md) for the analysis keys it no longer
  writes.

### Recommended: drop the EXPLORE pre-filter settings

The opt-in EXPLORE pre-filters of `hyperloom optimize` are removed: the
cross-session measurement store, the InferaSim projection, the recording of
measured anchors and the anchor harvest. These variables are no longer read and
are silently ignored, so drop them:

* `HYPERLOOM_MEASUREMENT_STORE` and `HYPERLOOM_MEASUREMENT_MAX_AGE_DAYS`;
* `HYPERLOOM_EXPLORE_PROJECTION`, `HYPERLOOM_EXPLORE_PROJECTION_MARGIN_PCT`,
  `HYPERLOOM_EXPLORE_PROJECTION_CALIBRATED_MARGIN_PCT` and
  `HYPERLOOM_EXPLORE_PROJECTION_TOP_K`;
* `HYPERLOOM_INFERASIM_ROOT`, `HYPERLOOM_INFERASIM_MODE`,
  `HYPERLOOM_INFERASIM_ESTIMATOR`, `HYPERLOOM_INFERASIM_MODEL`,
  `HYPERLOOM_INFERASIM_WORKLOAD`, `HYPERLOOM_INFERASIM_GPU_ARCH`,
  `HYPERLOOM_INFERASIM_HBM_GB` and `HYPERLOOM_INFERASIM_SERVING_MODEL`;
* `HYPERLOOM_INFERASIM_ANCHOR_STORE`, `HYPERLOOM_INFERASIM_ANCHOR`,
  `HYPERLOOM_INFERASIM_ANCHOR_SCALING`, `HYPERLOOM_INFERASIM_HARVEST`,
  `HYPERLOOM_INFERASIM_HARVEST_PYTHON`, `HYPERLOOM_INFERASIM_HARVEST_GPUS` and
  `HYPERLOOM_INFERASIM_HARVEST_TIMEOUT_SEC`.

A round writes no `_projection/` or `_anchor_spec/` directory, and the
measurement-store and anchor-store directories are no longer read or written;
what they hold can be deleted.

Drop the `inferasim` extra from install commands. The wheel no longer ships
`hyperloom/inference_optimizer/assets/inferasim/inferasim_workload.yaml`.

### Recommended: the round library is `hyperloom.rounds`

The modules that run one benchmark round moved from
`hyperloom.orchestrator.actions` to `hyperloom.rounds`. No flag, environment
variable, artifact, persisted key or log message changes.

* A log line of one of these modules names the logger
  `hyperloom.rounds.<module>` instead of
  `hyperloom.orchestrator.actions.executors._<module>`: change a log filter
  that matches the old names.
* Out-of-tree Python that imports one of these modules fails with
  `ModuleNotFoundError`, and `hyperloom.orchestrator.actions.executors` no
  longer re-exports their names. Import each name from its module:

  | 1.2.0 module under `hyperloom.orchestrator.actions` | Now under `hyperloom.rounds` |
  |---|---|
  | `cancel_channel` | `hyperloom.common.deadline` |
  | `stop_attribution` | `round_stops` |
  | `executors.agentx_point`, `executors.benchmark_result` | same names |
  | `executors._aiter_jit`, `_aiter_serving_once`, `_benchmark_interpreter`, `_failed_step`, `_profile_setup`, `_round_folder`, `_spec_decode_context_copy`, `_spec_decode_pin`, `_subprocess_kill` | same names without the underscore |
  | `executors._gpu_metrics`, `_gpu_pin`, `_gpu_power` | `gpu.gpu_metrics`, `gpu.gpu_pin`, `gpu.gpu_power` |
  | `executors._grid_base`, `_grid_runner` | `grid.grid_base`, `grid.grid_runner` |
  | `executors._server_argv`, `_server_lifecycle` | `serving.server_argv`, `serving.server_lifecycle` |
  | `executors._agentx_checkpoint`, `_agentx_prefix_cache`, `_benchmark_runtime`, `_launch_evidence`, `_workload_envs` | `workload.` and the same names without the underscore |
  | `executors._suite.config`, `executors._suite.rounds` | `suite.config`, `suite.rounds` |
  | `executors.explore_prefilter.spec_decode_golden` | `spec_decode_golden`; its `session_golden_lookup` is in `golden_lookup` |
  | `failure_evidence` (was under `hyperloom.orchestrator.state`) | same name |
  | `runtime_findings` (was under `hyperloom.orchestrator.measurement`) | same name |
  | `runtime_environment` (was under `hyperloom.inference_optimizer`) | same name |
  | `executors.benchmark_config`, `executors._accuracy_gate`, `executors._git`; `parse_aiter_shape_lookups`, `parse_aiter_shape_lookups_for_tables`, `parse_aiter_consulted_tables` (were in `hyperloom.orchestrator.kernel.gemm_shape_coverage`); `agentx.preflight`, `agentx.report` and `trace.task_progress` (were under `hyperloom.inference_optimizer`) | removed, with no replacement (see [the modules only `hyperloom optimize` ran](#required-the-modules-only-hyperloom-optimize-ran-are-removed)) |

* `ARGV_INVALID` and `HOST_GPUS_UNAVAILABLE` are defined in
  `hyperloom.common.failure_signature`.
* The build runtime `hyperloom.orchestrator.enablement.runtime` (`adapters`,
  `build_actions`, `build_utils`, `stack_actions`, `targeted_build`) is
  `hyperloom.build_runtime`, with the same module names. Its log lines name
  the logger `hyperloom.build_runtime.<module>`: change a log filter that
  names the old path.
* The shipped baseline and profile configurations moved from
  `hyperloom/inference_optimizer/assets/configs/` to `hyperloom/rounds/configs/`,
  in the wheel as in a source checkout, with the same file names. Change a
  script or a document that names one by path;
  `hyperloom.rounds.shipped_configs.shipped_config(kind, framework)` returns
  the path of one.

* The renderers of a point (`materialize_config_with_envs` and
  `materialize_benchmark_config` in
  `hyperloom.rounds.workload.workload_envs`) no longer read the workload shape
  from the session's `state.json`: `options` is required and names it
  (`MaterializeOptions(shape=WorkloadShape(...))`), and
  `hyperloom.measure.points.default_canonical` is passed `shape` with its other
  rendering arguments.

### Required: `INFERENCE_OPTIMIZER_ASSET_ROOT` no longer selects the baseline and profile configurations

A round is rendered from the configurations the package ships
(`hyperloom/rounds/configs/baseline_<framework>.yaml` and
`profile_<framework>.yaml`). With `INFERENCE_OPTIMIZER_ASSET_ROOT` set, 1.2.1
read them from `$INFERENCE_OPTIMIZER_ASSET_ROOT/assets/configs/` instead; the
variable is no longer read, under this name or as `HYPERLOOM_ASSET_ROOT`, so a
run that relied on edited copies there measures the shipped configuration
without a warning. The agent prompts and the host probe it also selected are
removed with `hyperloom optimize`. Drop the variable and the asset root.

To measure a launch of your own, give it to `hyperloom run --reference-script`;
the workload comes from `run`'s options (`--workload`, `--conc`, `--isl`,
`--osl`, `--agentx-*`). See [Run a Hyperloom session](../how-to/run-multibranch.md).

### Recommended: the agent runtime is `hyperloom.specialist.launch` and `hyperloom.specialist.backends`

The modules that start an agent CLI in its isolation, watch it and reap it
moved from `hyperloom.orchestrator.specialists` to `hyperloom.specialist.launch`,
and each agent backend's launch code (Claude, Codex, the DeepSeek Harness)
moved to its own module under `hyperloom.specialist.backends`. The prompt text
both specialist prompt builders share (the native discovery section and the
shell-kill rule) moved to `hyperloom.specialist`. No flag, environment
variable, artifact, persisted key, exit code or log message changes:
`agent_runtime.json`, `agents/resources.jsonl` and its record kinds, and the
`# >>> hyperloom agent_runner mcp` markers in a task's Codex `config.toml`
keep their names.

* A log line of one of these modules names the logger
  `hyperloom.specialist.launch.<module>` instead of
  `hyperloom.orchestrator.specialists.<module>`: change a log filter that
  matches the old names.
* Out-of-tree Python that imports one of these modules fails with
  `ModuleNotFoundError`. Import each name from its new module:

  | 1.2.1 module | Now |
  |---|---|
  | `hyperloom.orchestrator.specialists.agent_runner`, `launch_env`, `model_dirs`, `reap_watch`, `resources`, `sandbox_network` | the same names under `hyperloom.specialist.launch` |
  | `AgentLaunchSpec`, `McpEndpoint`, `AgentConfigError` and `ISOLATED` in `hyperloom.orchestrator.specialists.agent_runner` | `hyperloom.specialist.backends.base`, with `AgentBackend`, `Wiring`, `Beat`, `HeartbeatSink` and `MCP_CONFIG_FLAG` |
  | `hyperloom.orchestrator.specialists.agent_cli_config` | `hyperloom.specialist.backends.cli_config` (`SpecialistAgentUnavailableError`, `build_specialist_env`, `McpServer`, `load_mcp_servers`); `codex_mcp_config` and `write_private_codex_config` are in `hyperloom.specialist.backends.codex` |
  | `hyperloom.orchestrator.specialists.dsh_launch` | `hyperloom.specialist.backends.dsh` |
  | `claude_login_isolation`, `bedrock_files`, `CLAUDE_LOGIN_UNCONFINED`, `CLAUDE_LOGIN_REFUSAL` and `BEDROCK_FILE_VARIABLES` in `launch_env` | `hyperloom.specialist.backends.claude` |
  | `CODEX_BYPASS_FLAG` in `launch_env` | `hyperloom.specialist.backends.codex` |
  | `hyperloom.orchestrator.specialists.mcp_config` | removed: `write_specialist_mcp_config` has no replacement; `SPECIALIST_MCP_CONFIG_FILENAME` is in `hyperloom.specialist.launch.launch_env` |
  | `hyperloom.orchestrator.prompts.native_discovery` | `hyperloom.specialist.native_discovery` |
  | `BASH_KILL_SAFETY_PREAMBLE` in `hyperloom.orchestrator.prompts.specialist_prompt_builder` | `hyperloom.specialist.prompt_rules` |
  | `ReapKillUnconfirmed` in `hyperloom.orchestrator.specialists.subprocess_`, `ExecutionCleanupUnconfirmed` in `hyperloom.orchestrator.loop.sub_agent_runner`, `UNBOUNDED_REAP_CAP_SEC` in `hyperloom.orchestrator.specialists.subprocess_types` | `hyperloom.specialist.launch.reap` |
  | `RESOURCES_RELATIVE_PATH`, `SPECIALIST_RECORD_KIND`, `CONTAINER_RECORD_KIND` in `hyperloom.inference_optimizer.session.session_paths` | `hyperloom.contracts.blackboard.records` |
  | `session_reads` in `hyperloom.orchestrator.specialists.model_dirs` | None: removed |

* The names other packages used lost their leading underscore:
  `build_specialist_env` (no longer re-exported by `agent_runner`),
  `codex_mcp_config`, `write_private_codex_config` and
  `launch_env.point_into_sandbox`. The reap loop and the tree kill are
  `hyperloom.specialist.launch.reap.reap` and `kill_tree_of`, with the poll
  interval and quiet window in a `ReapPolicy`.

### Recommended: drop `HYPERLOOM_SHORT_PROMPTS`; the short-prompt consistency check is removed

No test runs the short-prompt check any more. What it wrote is gone, and
what asked for it is ignored or refused; a consumer of yours that reads the
removed outputs should stop.

* `HYPERLOOM_SHORT_PROMPTS` is no longer read and is silently ignored, so drop
  it. `HYPERLOOM_LONG_CONTEXT` and the long-context check are unchanged.
* `python -m hyperloom.measure.short_prompts.build` is removed and fails with
  `No module named`; drop it from a cluster's setup. Prompt sets it staged in
  the runner cache (`evalsets/short-prompts-*`) are no longer read and may be
  deleted.
* A test result no longer carries `short_prompt_consistency`, its bundle no
  longer holds `short_prompts/outputs.json`, its phases no longer include
  `short_prompts`, and the session directory no longer gains
  `short_prompt_pool.jsonl`. A result an earlier build wrote still loads, the
  key ignored.
* An instruction sheet that carries `procedure.short_prompts` is refused
  (`unknown key`); a test request's `consistency_check` is not read. The local
  and hosted toolbox builders no longer take a `short_prompts` option.
* A retraction (an autonomous branch's import that undoes a change) now
  counts when its forced long-context check ran to the end; it no longer
  needs a short-prompt check too.
* A rule pack named by `HYPERLOOM_RULE_PACK` still loads: the
  `short_prompt_check` and `short_prompt_touch` entries keep their ids and
  now say when the long-context check runs. Their `max_new_tokens` and
  `phase_cap_sec` names are no longer read and may be dropped.

### Required: an AgentX test runs no long-context check; the check server is removed

The local backend no longer runs a long-context check on an AgentX test. An
instruction sheet that carries `procedure.long_context` for an AgentX point
now records the check as not held (its prompts `not_run`), as before the
check server was added, instead of asking the measured server or booting a
real-acceptance check server. The toolbox never planned that check for an
AgentX campaign, so only a hand-written sheet changes; the InferenceX
long-context check is unchanged.

These names are removed:

| Removed | Replacement |
| --- | --- |
| `LongContextResult.server`, and `server` in a test's `long_context/outputs.json` | None: the only check that still runs, the InferenceX one, always asks the test's held server. A file an earlier build wrote with `server` is refused. |
| `hyperloom.contracts.long_context.LONG_CONTEXT_HELD`, `LONG_CONTEXT_REAL_ACCEPTANCE`, `LONG_CONTEXT_SERVERS` | None. |
| `hyperloom.measure.long_context.rounds.CheckServer`, and `run_long_context(..., server=CheckServer(served_context, kind))` | `run_long_context(..., served_context=...)`, the context the point's launch serves (`None` when it states none). |
| InferenceSuite `GoldenUse.REAL_ACCEPTANCE` (`golden: real_acceptance` in a config) | None: a config has no golden use (see [the golden use](#required-an-inference-suite-config-or-launch-names-no-golden-use)). To launch without the acceptance simulation, pass the args and env through `inference_suite.golden.real_acceptance`, which stays. |
| `hyperloom.orchestrator.actions.executors.CHECK_SERVER_ENVS`, and `HYPERLOOM_RUN_PHASE=check_server` as a check-server boot | None: an AgentX test boots no check server. |

### Required: LLM configuration: retired inputs, and each provider side reads only its own variables

`DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL`, `HYPERLOOM_LLM_MODE` and `CLAUDE_CODE_USE_VERTEX` are no
longer read: a setup configured only through them has no LLM credential and preflight stops. The OpenAI side (Codex in
Hyperloom and Forge, one-shot OpenAI calls, the KB planner, the DeepSeek Harness) no longer borrows the Anthropic key,
a `/Unified/v1` URL derived from `ANTHROPIC_BASE_URL` or `ANTHROPIC_CUSTOM_HEADERS`, and a Forge relay profile uses only
its own provider's line.

* DeepSeek: replace the `DEEPSEEK_*` lines with the standard ones (the Harness child interface is unchanged;
  `deepseek-v4-pro` is still implied on `api.deepseek.com`):

  ```bash
  ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic
  ANTHROPIC_API_KEY=<key>
  OPENAI_BASE_URL=https://api.deepseek.com/v1
  OPENAI_API_KEY=<key>
  ```

* Anthropic-only setups that used the OpenAI side (derived URL, or the DeepSeek Harness): set `OPENAI_BASE_URL`,
  `OPENAI_API_KEY` and, for a gateway that needs a subscription header, `OPENAI_CUSTOM_HEADERS` (the same header as
  `ANTHROPIC_CUSTOM_HEADERS`).
* `HYPERLOOM_LLM_MODE`: delete it; `install_baremetal.sh` always infers Anthropic-only, as when it was unset (to drop an
  OpenAI route, delete its `OPENAI_*` lines).
* `CLAUDE_CODE_USE_VERTEX`: Vertex is unsupported (a Vertex-only host picked Claude and every specialist failed); set
  `ANTHROPIC_BASE_URL` and a key. `CLAUDE_CODE_USE_BEDROCK` is unchanged.
* Forge's `--agent-options-json` no longer takes `gateway`; Codex takes its gateway from `OPENAI_*`.
* `customApiUrl` in `~/.claude/config.json` and the Anthropic one-shot client drop a trailing `/v1` or `/v1/messages`
  from `ANTHROPIC_BASE_URL`.

### Required: rename `XDIT_QUALITY_REF` to `HYPERLOOM_QUALITY_REF`

`XDIT_QUALITY_REF` / `XDIT_QUALITY_REF_WRITE` are neither read nor set; the quality gate, a round's environment and the
shipped `xdit.sh` use only `HYPERLOOM_QUALITY_REF` / `HYPERLOOM_QUALITY_REF_WRITE`. Rename them in your launchers and
scripts.

### Required: boolean variables read `0`, `false` and `off` as off

`1`, `true`, `yes`, `on` mean on; `0`, `false`, `no`, `off` and blank (`NAME=`) mean off, case-insensitive; unset keeps
the default.

| Variable | Default | 1.2.1 | Now |
| --- | --- | --- | --- |
| `FORGE_FUSION_SERVING_CHECK` | on | only `0` turned it off | any off value, blank included, turns it off |
| `HYPERLOOM_RSI_WRITE_ONLY` | off | only `1` turned it on | any on value turns it on |
| `HYPERLOOM_WEIGHT_PREFETCH` | off | an unrecognised value meant off | an unrecognised value is refused |
| `AITER_LOG_TUNED_CONFIG` (Forge GEMM-tune demand parse) | off | any value but blank and `0` meant on | any off value means off; an unrecognised one too |
| `HYPERLOOM_VLLM_IMAGE_SOURCE` | off | only `1` turned it on | any on value turns it on; an unrecognised value is refused |
| `HYPERLOOM_QUANT_STRICT_VALIDATION` | on | `off` and any unrecognised value meant on | `off` turns it off; an unrecognised value is refused |
| `HYPERLOOM_GPU_POWER_SAMPLING` | on | an unrecognised value meant on | an unrecognised value is refused |

A refused value raises an `EnvValueError` naming the variable (`FORGE_FUSION_SERVING_CHECK='y' is not a boolean;
expected 1/true/yes/on or 0/false/no/off (or blank for off)`) in the step that reads it (fusion serving check, RSI
archive, server boot, ...). Check launchers and `.env` for a blanked default-on switch.

### Required: malformed numeric and choice values stop the run

These now refuse, with an `EnvValueError` naming the variable, a value they used to ignore or replace with the default;
a blank number means the default. Check the launchers and environment files that set them:

* `HYPERLOOM_AGENTIC_BACKEND`: `mlperf`, `inferencex`, or unset/blank (`inferencex`); 1.2.1 ran InferenceX for any
  other value. The `aiperf` value that releases before #2614 recorded in session state is refused too.
* `KNOWLEDGE_STORE_MODE`: `local` or `remote`, case-insensitive, in every reader (Hyperloom, Forge, the PR-monitor URL,
  the keep column; some treated another value as `local`). A blank `KNOWLEDGE_LOCAL_ROOT=` now means unset (in 1.2.1
  every Forge controller exited 1).
* `LOCAL_KB_PLANNER_TIMEOUT_SECONDS` (`nan` and `inf` refused too) and `LOCAL_KB_PLANNER_MAX_OUTPUT_TOKENS`.
* `FORGE_PREPARE_{MAX_ATTEMPTS,MAX_WALL,ATTEMPT_CAP,MIN_RETRY}` and
  `FORGE_PREFLIGHT_{CORRECTNESS_TIMEOUT,BENCH_TIMEOUT,GRAPH_TIMEOUT,DIAG_CHARS}` (read when the Forge module loads, so
  a bad value stops the command at start).
* `TP`, `EP`, `CONC`, `ISL`, `OSL`, `MAX_MODEL_LEN` and `RANDOM_RANGE_RATIO` wherever the launch shape or a fallback
  reads them (a negative pin is refused; `0` still means unset).
* `CU_NUM` (prewarm).

### Required: a session's workload, topology and model come from its flags and state

* An exported `RANDOM_RANGE_RATIO` or `PORT` no longer reaches the rendered rounds. The measurement fixes
  `RANDOM_RANGE_RATIO`: `--extra-env` refuses it.
* `PROFILE_OSL` is not read, and `TARGET_GPU_TYPE` is neither read nor exported: use `--gpu-type`.
* A hosted app no longer copies `HYPERLOOM_EXTRA_ENV` / `INFERENCE_OPTIMIZER_SERVER_ARGS` into the
  measurement spec.

### Required: workspace, cache and install paths

* A blank `USER_DATA_PATH` counts as unset everywhere.
* An absolute `XDG_CACHE_HOME` replaces `~/.cache` for the KB and Forge state defaults, the KB spool, the DeepSeek and
  Codex homes and the GEMM script-probe cache.
* Forge fusion source backups and serving-smoke logs move from `$USER_DATA_PATH/forge_fusion` (or `/tmp/forge_fusion`)
  to `<forge project root>/forge_fusion` (`KERNELFORGE_PROJECT_ROOT`).
* Forge's assembly and HIP compiles and a targeted vLLM build take the ROCm root from the first non-blank of
  `ROCM_HOME`, `CUDA_HOME`, `ROCM_PATH`, `HIP_PATH` (else `/opt/rocm`), as native recipes do; Forge read only
  `ROCM_PATH`, and the targeted build let a blank `ROCM_HOME` hide `ROCM_PATH`.
* Without `REPO_ROOT`, preflight, `install_baremetal.sh` and `local_setup.sh` in a `pip install --target` workspace use
  its own `.env`, as `install.sh` does (they looked one directory up).
* `install.sh` and the shell recipes keep a variable exported empty (`NAME=`), as preflight does, instead of filling it
  from `.env` or the kernel-agent env file (only an empty `HYPERLOOM_RUN_MODE` is still filled): unset it to take the
  file's value.
* `local_setup.sh --user-data-path` keeps an exported `HYPERLOOM_RUNTIME_DIR` and `LOCAL_SETUP_ENV`.
* `hyperloom setup` treats `.env` as authoritative (dropping the shell's LLM and workspace variables) only when it is
  this account's alone and a line starts `HYPERLOOM_RUN_MODE=` or `HYPERLOOM_SETUP_ENV_AUTHORITATIVE=1` is set, as
  preflight and `install.sh` do; a commented-out run mode no longer counts.

### Required: bare-metal source builds go under `/opt/hyperloom`; `install_baremetal.sh` takes no `--deps-root`

`hyperloom setup` on bare metal builds SGLang, AITER and ATOM from source at `SGLANG_ROOT`, `AITER_ROOT` and
`ATOM_ROOT`, which now default to `/opt/hyperloom/sglang`, `/opt/hyperloom/aiter` and `/opt/hyperloom/atom` instead of
the workspace cache. A multi-branch session patches a framework only in an editable tree under `/opt`, `/app`, `/usr` or
`/sgl-workspace`, and refused a build in the workspace cache.

* Give the setup account write access to `/opt/hyperloom`, or set the three roots to a writable directory under one of
  those trees.
* An engine an earlier setup installed from the workspace cache stays importable from there, and a multi-branch session
  still refuses it: uninstall it and run setup again.
* `install_baremetal.sh --deps-root` is an unknown option, and `HYPERLOOM_CACHE_DIR` no longer places these checkouts:
  set the three roots instead. `local_setup.sh --deps-root` is unchanged.
* `--install-framework vllm` keeps a vLLM the base Python already imports (unless ATOM imports there too): it creates no
  venv, records `HYPERLOOM_FRAMEWORK_ENV=shared` and does not apply `VLLM_VERSION`, `VLLM_SOURCE_REF` or
  `VLLM_INSTALL_METHOD`.

### Required: LLM settings that now take effect, or take effect differently

* `HYPERLOOM_REASONING_EFFORT` sets the effort of the session's own LLM calls and of Codex sessions and specialists;
  an unrecognized value is refused everywhere (it was ignored).
  `INFERENCE_OPTIMIZER_CLAUDE_{EFFORT,ORCHESTRATION_EFFORT,THINKING}` and `OPENAI_REASONING_EFFORT` are gone.
* `INFERENCE_OPTIMIZER_STRICT_STOP_REASON` is gone: drop it.
* `${VAR}` in `ANTHROPIC_CUSTOM_HEADERS` / `OPENAI_CUSTOM_HEADERS` expands only `ANTHROPIC_API_KEY`,
  `ANTHROPIC_AUTH_TOKEN` and `OPENAI_API_KEY`, on every path including Forge.
* A `CLAUDE_CODE_USE_BEDROCK`-only host passes the credential preflight (it exited 2). `install.sh` and
  `install_baremetal.sh` apply the CLI's credential rules, so a key for the provider's own endpoint, or Bedrock, needs no
  `*_BASE_URL` there either; `install.sh` checks once it has found Python.
* Forge runs the model a known gateway host serves (`deepseek-v4-pro` on `api.deepseek.com`) when
  `CLAUDE_MODEL` / `CODEX_MODEL` is unset.
* `HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV=0` in `kernel-agent.env` is honoured (`install.sh` no longer resets it).
* A `CLAUDE_MODEL` / `CODEX_MODEL` or provider side set only in `.env` reaches orchestration and the specialists (they
  read only the shell's).
* `AITER_ROOT_DIR` is only aiter's build/cache root; Forge finds the aiter source where `aiter` imports from.

### Required: one rule decides which variables are credentials, and what a child inherits

* A name is a credential when Hyperloom names it (its gateway, sandbox and signing keys) or it contains `SECRET`,
  `PASSWORD`, `PASSWD`, `CREDENTIAL`, `API_KEY`, `ACCESS_KEY`, `PRIVATE_KEY`, `AUTH`, `HEADERS` or `SIGNATURE`, ends in
  a `KEY` segment, or has a word ending in `TOKEN`. Token-count knobs (`*_TOKENS`, `*_PER_TOKEN`) are not: they now
  reach multi-branch lease commands, `knob_tune` and prewarm builds. A name
  only another rule matched before is now withheld and masked: rename a knob that collides.
* A benchmark server and client, a hosted runner, a multi-branch lease command, `knob_tune`, a prewarm build and an
  enablement's KEEP probe inherit no credential but `HF_TOKEN`, no start-up hook (`LD_PRELOAD`, `BASH_ENV`, ...) and no
  `HYPERLOOM_EXTRA_ENV`: a launch that read `GITHUB_TOKEN` or a reference script's
  `VLLM_API_KEY` export from the host no longer gets it.
* KernelForge's generated GEMM tuner, benchmark and correctness drivers and sweep runs, and an enablement's replayed
  setup commands, run without Hyperloom's own credentials (gateway, provider, KB, sandbox and signing keys), start-up
  hooks or `HYPERLOOM_EXTRA_ENV`.
* A confined or remote multi-branch sandbox gets the specialist's names: now also the AWS credentials and profile,
  `CLAW_SESSION_ID` and `CLAUDE_CODE_*PROMPT_CACHE_TTL`, and `HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV=0` withholds every
  provider and gateway credential from it; a confined one still gets `HF_TOKEN` from its lease, as a measured child
  does. A specialist also gets `GEAK_CLAUDE_MODEL`, `CURL_CA_BUNDLE` and `GIT_SSL_CAINFO`.
* A hosted runner no longer passes `LOCAL_RANK`, `LOCAL_WORLD_SIZE`, `NODE_RANK`, `GROUP_RANK`, `ROLE_RANK`, `SLURM_*`,
  `OMPI_*`, `PMIX_*`, `PMI_*` or `TORCHELASTIC_*` to its benchmark children; a confined sandbox drops the scheduler
  prefixes too.
* An enablement runtime override's `runtime_env` drops, with a warning, what a variant may not set (`NODE_OPTIONS`,
  `PYTHONHOME`, `PYTHONUSERBASE`, `PERL5OPT`, `GIT_SSH_COMMAND`, `CDPATH`, `IFS`, Hyperloom's credentials).

### Required: a launch's declared environment is recorded as written

A variable a `--reference-script`, a recipe or a bring-up launch sets is recorded in the session's base launch and
given to the server as written, whatever its name. Only `HF_TOKEN`, Hyperloom's own credentials (its gateway,
provider, KB, sandbox and signing keys) and a value that reads as a token are kept out. A knob whose name only looks
like a credential (`HIPDNN_TOKEN_MAJOR_GQA_WMMA=1`), which 1.2.1 recorded as its sha256 so that every round failed
`config_invalid`, now runs. The name rule above still decides what a child inherits from the shell.

* A launch script that exports one of Hyperloom's own credentials, or a value that reads as a token under any name,
  is refused once, when the session resolves its base, naming the export and never its value. Keep the credential in
  the shell or the workspace `.env`. `export HF_TOKEN=...` is still recorded as its sha256 and filled from the
  runner host. `inference-suite resolve --user-file` refuses such a script the same way and writes no
  `base_launch.json`.
* A literal secret under any other name, with a value no pattern recognises (`MY_DB_PASSWORD=hunter2`), is recorded
  in `base_launch.json` and every sheet, sent to a hosted runner and shown to the specialists: keep secrets out of
  launch sources.
* `--extra-env` accepts a name that only looks like a credential, still refuses `HF_TOKEN` and Hyperloom's own
  names, and now refuses a value that reads as a token.
* CLOSE no longer writes a final recipe back to the Recipe KB when the record would not carry one of the recipe's
  variables as written (a name outside the published prefixes, a GPU mask, a host path, a credential):
  `close.kb_write_back` and the `Recipe KB write-back` line of `MB-report.md` carry `env_not_publishable: NAME, ...`.
  1.2.1 published the champion without that variable and reported `written`.
* An Experience whose configuration change sets such a knob in `extra_envs` is collected into the Experience KB; it
  was skipped as a `credential-shaped key`.

### Required: GPU masks are read the way ROCm reads them

`ROCR_VISIBLE_DEVICES` slices the cards and `HIP_VISIBLE_DEVICES` (else `CUDA_VISIBLE_DEVICES`) picks positions inside
that slice, in every reader:

* `ROCR_VISIBLE_DEVICES=0,1` + `HIP_VISIBLE_DEVICES=1` is card 1 for the GPU count, the specialist pool, the card a
  round's server runs on and the multi-branch scheduler (1.2.1: cards 0 and 1).
* Preflight no longer rewrites `HIP_VISIBLE_DEVICES` to `0..N-1`. A HIP mask naming physical cards beside a ROCr mask
  (`ROCR=3` + `HIP=3`) leaves no GPU and the launch refuses: set HIP to positions inside the ROCr mask, or unset it.
* A mask naming a card twice (`1,1`) is no card. A blank mask (`ROCR_VISIBLE_DEVICES=`) leaves the session no card
  (`GPU card        : none (...)`, identified by `--gpu-type`; 1.2.1 read every card).
* A child pinned to cards (GPU specialist, multi-branch sandbox, a round's server or script, a partition-sweep
  process) gets only `ROCR_VISIBLE_DEVICES` (its cards) and `HIP_VISIBLE_DEVICES` (`0..N-1`); other masks are dropped.
* Preflight no longer warns about `$TP` against `rocm-smi`'s count, and `check_gpu_visibility` is gone from the install
  record; the base launch refuses a base the visible cards cannot hold, now also when a mask leaves none.
* `HSA_VISIBLE_DEVICES` and `GPU_DEVICE_ORDINAL` select no card on current ROCm.
* Forge's `gemm-tune --mp 0`, rewrite-dispatcher rank check and split-K trial compose the same way: a blank HIP mask is
  no card (it fell through to `CUDA_VISIBLE_DEVICES`, which the tuner copied into HIP), and a generated tuner script
  pins its own card only when it inherits no HIP or CUDA mask.

### Required: framework, version and gfx-target settings

* A session module run by hand stops with `RuntimeError: FRAMEWORK is not set: ...` instead of assuming SGLang (or
  none): export `FRAMEWORK` first. A session exports its own to the processes it starts.
* `FRAMEWORK_VERSION` names the framework version a session records (its Recipe KB identity), and `SGLANG_VERSION` /
  `SGL_VERSION` / `VLLM_VERSION` do when it is unset; drop a stale `<FW>_VERSION` export naming another version.
* `GFX_ARCH` is not read: rename it to `HYPERLOOM_GFX_ARCH`, which now stands in for the card's arch everywhere (recipe
  KB identity, enablement builds, quantization's scheme check, Forge tuning keys), not only provenance, the platform
  fingerprint and native builds. A value naming no gfx target is ignored. The native prewarm's `--gfx` /
  `HYPERLOOM_BUILD_GFX` / `GPU_ARCHS` are reduced to one target (`gfx942:sramecc+` and `gfx942;gfx950` are `gfx942`).

### Required: `card_watch.REFUSE_UNOBSERVABLE` is removed

`hyperloom.measure.runner.card_watch.REFUSE_UNOBSERVABLE` is gone, with no
replacement; importing it fails with `ImportError`. It was a module constant,
always `True` outside tests. An enforcing card guard now always refuses a
result whose cards the runner's view of the machine refused it a look at
(`unobservable`), as the infrastructure failure `cards_unobservable`: before
the test starts when the first look is refused, once it ends when a later one
is. There is no way left to keep such a result while enforcing.
With `HYPERLOOM_CARD_GUARD=observe` the result is kept, says `unobservable`
and why, and carries a warning, as before.

### Required: `kernelforge forge-loop --bench-repeat` above 1 needs a driver that confirms its rounds

With `--bench-repeat <n>` above 1, a measurement whose driver does not print `bench_repeat: <n>` fails with
`REPEAT NOT CONFIRMED`, so a new campaign stops at its baseline. In 1.2.1 such a driver timed one round and the record
still said `bench_repeat: <n>`; drivers from the reference template and those built on `dist_harness.py` were among
them.

* A driver prepared from now on follows the updated template and contract, and `dist_harness.py` runs the rounds
  itself.
* A driver prepared earlier keeps its own template code and its own copy of `dist_harness.py`. Give it `--repeat <n>`
  (time the whole suite `<n>` times in-process, print each case's `case_ms` once as the median of its rounds, and print
  `bench_repeat: <n>`), or run with `--bench-repeat 1`. A resumed campaign keeps the `bench_repeat` it started with.
* Of the packaged examples, only the aiter all-reduce and the two assembly vector-add drivers take `--repeat`; run
  the others with `--bench-repeat 1`.
* A bench now has 300 s per round, so `--bench-repeat <n>` gives it `<n>` × 300 s; in 1.2.1 it had 300 s whatever
  `<n>` was. The in-session gate's budget and how long a lane may hold its GPU grow with it.
* `--bench-repeat 1`, the default, is unchanged: the driver gets no `--repeat` and no line is required.

### Required: a custom rule pack adds `amdgpu_vram_counters` and `component_layout_custom`

The shipped pack, `hyperloom/common/outside_facts/packs/default.yaml`, is
version 32; 1.2.1 shipped version 29. A pack's `version` is recorded with what
a session measures, not checked, so a pack named by `HYPERLOOM_RULE_PACK` may
state any version, but it must hold every entry the code reads. Besides `atom`
under `upstream_pr_repos` (see
[a rule pack of your own names ATOM's repository](#required-a-rule-pack-of-your-own-names-atoms-repository)),
copy these two entries from the shipped pack, with their `project`, `reason`
and `examples`:

* `amdgpu_vram_counters` (`kind: names`): the runner reads a card's memory from
  the amdgpu driver's sysfs counters, through the card's node of the KFD
  topology, with the names `root` (`/sys/class/drm`), `device` (`device`),
  `vram_used` (`mem_info_vram_used`) and `vram_total` (`mem_info_vram_total`).
  A pack that lacks it fails every import of `hyperloom.common.outside_facts`
  with `RulePackError`.
* `component_layout_custom` (`kind: component_layout`): the layout of the
  checkout `--framework custom` runs. A pack that lacks it fails the import of
  `hyperloom.measure.compile`, which compiles a test's recipe into the
  environment it runs in, with `RulePackError`.

The shipped pack also gains four `kernel_knob_llamacpp_*_rdna4` entries, the
`knob_tune` knobs of llama.cpp on RDNA4 cards; a pack without them offers no
such knob.

### Required: the global Experience KB is removed

Each workspace keeps only its local Experience KB. Drop `HYPERLOOM_GLOBAL_KB_URL`, `HYPERLOOM_GLOBAL_KB_TOKEN` and
`HYPERLOOM_KB_DATABASE_URL` (the service is SQLite only; the `kb-service` extra that installed `psycopg` is gone).

* `experience_kb_service push`/`pull` and `hyperloom-kb push`/`pull`/`rebind` exit 2 (`invalid choice`); the service
  answers 404 to `POST /v1/push`, `/v1/pull`, `/v1/rebind` and `GET /v1/files/{sha256}`.
* Export pages drop `after_id`, `next_cursor_id` and `state`; log lines drop `client_kb_id` and `client_name`;
  `hyperloom_kb_sync_batches_total` is gone.
* The first start migrates the database to version 2, dropping the push/pull tables and `writes` and keeping every
  Experience, label and exclusion; Experiences pulled earlier now show in `list` and `export`. An earlier release
  refuses the migrated database (`newer than this code's 1`).
* `include` of an Experience a restore already let back answers `not_excluded` and adds no history entry.
* `kernelforge export-runs` no longer writes the empty `raw-logs-not-collected.log` or a top-level `raw_logs`, and the
  `kernelforge-v1` mapping links no raw log. Re-collecting a KernelForge Experience collected under 1.2.1 (which holds
  that empty log) conflicts with HTTP 409 and leaves the stored one as it is.
### Required: a local sandbox's account options are removed

A local sandbox's processes always run as the provider's own account: nothing
inside Hyperloom ever named another, so nothing a session does changes.
Passing a removed keyword fails with `TypeError`; reading a removed attribute
fails with `AttributeError`.

- `hyperloom.sandbox.local.ProcessUsers` options `sealed_user` and
  `unsealed_user`: no replacement. To keep one sandbox's processes from
  another's files and signing key, give the provider a plan
  (`ProcessUsers(plan=...)`), which runs them in bubblewrap where the host
  allows it. `ProcessUsers` keeps `launcher_python` and `plan`; pass them by
  keyword, since `plan` is now its second field.
- `hyperloom.sandbox.local_sandbox.SandboxRuntime.user`: no replacement.
  `SandboxRuntime` takes `on_end`, `launcher_python` and `confiner`.
- `hyperloom.sandbox.identity.generate_signing_identity(owner=)`: no
  replacement; the key file and its directory stay with the calling account.

Two checks that no Hyperloom caller could fail are gone too:
`LocalSandboxProvider` no longer refuses two templates of the same name (the
later one is kept), and `hyperloom.measure.hosted.HostedMeasurementBackend.start()`
no longer checks that `HostedConfig.archive`, a required field, is not `None`.
Give each template its own name, and an archive.

### Required: removed command-line options

These options are rejected, the `kernelforge` ones with `No such option` and the others with
`unrecognized arguments`:

* `kernelforge forge-loop --agent-precheck` and `--no-agent-precheck`: drop them. The sessions that read them run
  the provider preflight, as they did by default, and no option skips it.
* `kernelforge forge-loop --agent-timeout-sec` and `--agent-reasoning-effort`: drop them. The first bounded only the
  supervisor and the provider checks, never an implementer or Analysis session (those have `--session-timeout-sec`
  and `--profile-timeout-sec`), and they keep its 1800 s default. For the second, set `FORGE_AGENT_REASONING_EFFORT`,
  which every Forge session reads.
* `kernelforge forge-fuse --decode-steps`: drop it. It only divided the `kernels_per_step` the diagnosis reports, and
  no verdict reads that figure; it is the trace's kernel count, as it was whenever the option was left at `0`.
* `kernelforge forge-rewrite-by-flydsl --supervisor-backend`: drop it. The OPTIMIZE campaign a rewrite starts no longer gets
  `--supervisor-backend codex`: its supervisor follows the active Agent profile, as a forge-loop campaign's does, so
  on a box without Codex it runs on the provider the campaign runs on.
* `kernelforge roofline-ceiling --agent-sandbox-mode`: drop it, and set `FORGE_AGENT_SANDBOX_MODE`, which the analyst
  ran in whenever the option was not given. A campaign's own ceiling keeps following forge-loop's
  `--agent-sandbox-mode`.
* `kernelforge gemm-tune run --kb-current-lib`: drop it. Nothing has passed it since Hyperloom's GEMM lane stopped
  forwarding `FORGE_GEMM_TUNE_KB_CURRENT_LIB`, and it has done nothing since the run stopped writing
  `tuning_artifact_manifest.json` (see
  [files and fields nothing read are no longer written](#required-files-and-fields-nothing-read-are-no-longer-written)).
  The aiter a run tuned against is recorded as `aiter_commit` in its `aiter_preflight.json`: `AITER_COMMIT`, else
  the installed aiter version.
* `kernelforge gemm-tune run --gpu-ids`: drop it, and set `HIP_VISIBLE_DEVICES` to the cards the run may use. The
  option counted the cards for `--mp 0` and chose the card the in-process split-K checks ran on, but left the aiter
  tuner subprocesses on whatever the process could see; the mask confines them as well.
* `hyperloom quantize --model-id`: drop it. The session runs on the Claude Agent SDK's default model, as it did
  without the option; a Python caller still names one with `QuantSkillRunOptions(model=...)`.
* `hyperloom-kb-serve --seed-jsonl`: drop it, and write Experiences to the running service, for example with
  `hyperloom-kb-collect`. The service imports nothing before it starts serving.

### Recommended: a `p50_interactivity` session also guards decode speed

An AgentX session graded on P50 interactivity now also refuses a candidate
whose P50 decode speed, `1000 / tpot_p50_ms` in tokens per second per user,
falls more than the guard band (`HYPERLOOM_PERF_NOISE_PCT`, default 5%) below
its parent's. The refusal is `decode_speed_regressed`; like the other guards it
holds a gain back for a retest and refuses a candidate short of the bar
outright. A judgement's `recorded_value` gains `decode_speed_p50` and
`tpot_p50_ms`, and a root test that reports no `tpot_p50_ms` sets no baseline.
The session also refuses a candidate whose P50 decode speed falls more than a
fixed 5% below the PRELUDE baseline as `decode_speed_below_root`, a bound on
the whole chain of commits that the guard band does not move, for every
candidate but the root itself. Match both new refusals wherever you match
`p90_regressed` or `total_regressed`. A `total_token_throughput` session is
unchanged.

### Recommended: records nothing wrote or read are removed

`baseline.source` and `baseline.wall_seconds` in a multi-branch
`MB-reports/session_breakdown.json`, always `""` and `null`, are no longer
written. Stop reading them.

### Recommended: a multi-branch session no longer writes a dashboard

A multi-branch session no longer writes `MB-dashboard/`: EXPLORE no longer
rebuilds `dashboard.json` and `dashboard.html` after each judge call, and CLOSE
and `final-only` no longer write them. `MB-report.json` drops
`exports.dashboard`, and `MB-report.md` drops its `Dashboard:` line. Stop
reading the directory and the field; `MB-reports/session_breakdown.json` and
`MB-scheduling/MB-decisions.jsonl` are written as before. The
`hyperloom_multibranch.blackboard.dashboard` package and
`hyperloom_multibranch.scheduling.dashboard` are removed, with
`SessionLayout.dashboard`, `ExportSources.dashboard`, `CloseExports.dashboard`
and the helpers only the dashboard called: `direction_occupancy` and
`hypothesis_ledger` in `hyperloom_multibranch.blackboard.rsi.analysis`, and
`PENDING_CONFIRM_HOLD` in `hyperloom_multibranch.blackboard.rsi.frontier`.

### Required: multi-branch blackboard names nothing uses are removed

Nothing inside Hyperloom uses any of these any more, and no session file
changes. Reading a removed attribute fails with `AttributeError`, importing a
removed name with `ImportError`, and passing a removed field with
`TypeError`. Every name is under `hyperloom_multibranch`.

- `blackboard.LocalBlackboard.lineage()`, `manifest_fingerprints()` and
  `learnings()`, with `ProgressQuery.lineage`,
  `SessionRecords.manifest_fingerprints` and `LearningStore.learnings` in
  `contracts.blackboard.interfaces`: read `lineage`, `fingerprints` and
  `learnings` off `await blackboard.snapshot()`. `learnings` there holds
  every branch's; `learnings(branch=...)` kept one branch's, so filter on
  `record.learning.branch`.
- `LocalBlackboard.current_plan()` and `BranchLogStore.current_plan`: read
  `branch_log(branch)` and take the last `PLAN` entry no other entry
  supersedes.
- `blackboard.rsi.frontier.FrontierScoring.lineage()`: read the lineage off
  the blackboard's snapshot.
- In `blackboard.rsi.archive`, `TreeBranch.as_of`, `tests_by`,
  `final_gain_pct`, `spent_times`, `judged_by`, `ended_by` and `settled_by`,
  and `SearchTree.as_of`: read the branch's `commits` and its `test_times`,
  `measured_times`, `judged_times`, `ended_times` and `settled_times`.
  `final_gain_pct` was `gain_at(math.inf)`; `tests_by(t)`, `judged_by(t)`,
  `ended_by(t)` and `settled_by(t)` counted the entries of `test_times`,
  `judged_times`, `ended_times` and `settled_times` no later than `t`, the
  last three giving `None` for a tuple that is `None`; `spent_times` was
  `measured_times`, else `test_times`; and `as_of(t)` gave the branch, or the
  tree's branches opened by then, with the commits and tests no later than
  `t`.
  `blackboard.rsi.frontier.is_young` counts `settled_times` alone: for a tree
  archived before they were kept it counts none, where it used to fall back
  to the ended tests, the judged tests and the window. The `tests` component
  of `trend_estimate` and `score_at` counts `measured_times` alone, where it
  fell back to `test_times`. A session scores only its own tree, which has
  both.
- `blackboard.rsi.menu.DirectionMenu.items` and `lines`: read `settings` and
  `code`, or `lists`, and each item's `lines()`. `lines` gave a menu whose
  `control` is set no line, so check `control` first.
- `blackboard.rsi.session.KnowledgeClose.document()`: encode each step of
  `steps()` with `blackboard.codec.encode`.
- `blackboard.rsi.family_stats.Discrimination.tells_apart`: it was true when
  `family_auc` and `layer_auc` are both set and the first is the larger.
- `blackboard.rsi.playbook.PlaybookChoice.render()`: use
  `PlaybookPlay(choice).render()`.
- `blackboard.rsi.learning_eval.BranchTest.intent` and `ended`: a
  `BranchTest` is `(at, committed, change, families)`.
- `blackboard.rsi.stranded.FAILED`: use
  `contracts.blackboard.vocab.FAILED_MERGES`.
- `blackboard.learning_search.learning_family(record, snapshot)`: call
  `family_of_learning(record.learning, snapshot.records, snapshot.intents)`.
- `blackboard.knowledge.warm_start.WarmLead.render()` and
  `blackboard.knowledge.reference_leads.ReferenceLead.render()`: use
  `describe()`, the same text without the leading `- `.

### Recommended: hosted runners are served the compiled-code cache

A hosted multi-branch session with `HYPERLOOM_JIT_STORE` set now serves the
cache to its runners in the grant's measurement sandboxes, and publishes into
the store what those tests compiled when they succeed, so the store grows from
hosted tests. A candidate that patches aiter's `csrc` or `hsa`, refused as
`preflight_mismatch` on a hosted runner until now, is measured when the app
offered the cache, unless its sheet keeps the aiter cache from being used (it
sets `AITER_JIT_DIR` itself, say). To deploy:

1. Upgrade the app, so that the `HYPERLOOM_SOURCE_SHA` it passes on every
   create names this release, with that commit's runner-cache entry built. A
   hosted runner runs that commit from that entry, so a session's app and its
   runners always run the same release.
2. Then remove `HYPERLOOM_JIT_CACHE` from the `measurement` template, with any
   directory of the store (or an interim path) it mounted or named. A runner
   with the variable set reads that directory and does not ask the app, and a
   store a sandbox can write is one a candidate can poison. Do it only after
   step 1: a runner on the previous release that loses the variable builds
   cold and refuses `csrc` patches.

### Required: a rule pack of your own names ATOM's repository

`upstream_pr_search` now also searches the pull requests of ROCm/ATOM. The
shipped rule pack names `atom` under `upstream_pr_repos`, mapped to
`ROCm/ATOM`. A rule pack named by `HYPERLOOM_RULE_PACK` that does not name it
fails every import of `hyperloom.common.outside_facts`:

```text
hyperloom.common.outside_facts.rule_pack.RulePackError: rule pack PATH: entry 'upstream_pr_repos': has no name for the role(s) ['atom'], which the code reads
```

Add `atom: ROCm/ATOM` under `upstream_pr_repos` in your pack, or start again
from the shipped one.

### Recommended: drop variables Hyperloom no longer reads

Nothing reads these; each setting keeps its unset default. Drop them from launchers, `.env` and `kernel-agent.env`:

* Optimizer and preflight: `INFERENCE_OPTIMIZER_{CATALOG_PROBE_URL,CATALOG_PROBE_TIMEOUT_SEC,EXPECTED_FRAMEWORK,RUN_LOG,SATURATION_WITHIN_PCT}`,
  `EXPECTED_FRAMEWORK`, `MN_BACKEND`, `HYPERLOOM_DUAL_CHUNK_BACKEND`, `SGLANG_WATCHDOG_TIMEOUT`, `SGLANG_CONTEXT_*`,
  `HYPERLOOM_RESOLVED_FRAMEWORK` and `HYPERLOOM_RESOLVED_FRAMEWORK_PYTHON` (the framework, aiter and torch versions and
  source roots are read from the session's own interpreter, `$VIRTUAL_ENV` and the install-parent globs),
  `INFERENCEX_{BASE_URL,TIMEOUT_SEC,MAX_ATTEMPTS}`, `GEAK_CONFIG`, `GEAK_BASE_URL`, `FRAMEWORK_EXPLORER_DISK_MIN_GB`,
  `GEAK_{RUN_MODE,SCORE_TARGET,SKIP_PROFILE,MAX_BENCHMARK_SHAPES}`.
* Profiling and TraceLens: `HYPERLOOM_PROFILE_{MAX_ITERS,DELAY_ITERS,DISABLE_CUDA_GRAPH}`, `HYPERLOOM_RECIPE_SITES`,
  `HYPERLOOM_HOST_PROBE_{MAX_SITES,ARG_SAMPLES}`,
  `TRACELENS_SPLIT_*`, `TRACELENS_{CAPTURE_FOLDER,ARCH_BENCHMARK_TIMEOUT_SEC,REPO,REF}`, `HYPERLOOM_TRACELENS_*_THRESHOLD`,
  `INFERENCE_OPTIMIZER_{KV_METRICS,KV_SCRAPE_INTERVAL_SEC,RUN_GRID_WARMUP,STEADY_STATE_MODE,CHUNK_QUALITY_MIN_BUSY_RATIO,AITER_CONFIG_CACHE_DIR,TRAJECTORY_LLM_REVIEW,SPECIALIST_AUTO_RETRY*}`,
  `DSL2_ROOT`, and `GPU_MEMORY_UTILIZATION` / `ENABLE_TORCH_COMPILE` as fallbacks.
* GEMM kernel lane: `FORGE_GEMM_TUNE_{MP,KB_CURRENT_LIB}`, `HYPERLOOM_GEMM_{TUNING_TIMEOUT_SEC,ALIGN_*,TUNE_SEC_PER_SHAPE}`,
  `HL_KERNEL_PATCH_BUDGET`.
* KernelForge: `FORGE_AGENT_API_*`, `FORGE_AGENT_{TIMEOUT_SEC,PRECHECK,FALLBACK_PROVIDER,OPTIONS_JSON}`,
  `FORGE_FUSION_{AGENT_TIMEOUT_SEC,AUTHOR_ATTEMPTS,DISCOVERY_TURNS,LLM_ATTEMPTS,LLM_RETRY_BASE_SEC,LLM_RETRY_MAX_SEC,VENDOR}`, `FORGE_LLM_RETRY_DEADLINE_SEC`, `FORGE_KB_WARMSTART_*`,
  `PR_KB_{CANDIDATE_CAP,FALLBACK_MIN_WORTH,MAX_BYTES,MIN_WORTH,TIMEOUT_SEC,TOP_K}`,
  `FORGE_TIER3_{ALLOW,DISABLE,MIN_MISSES}` (`FORGE_TIER3_TRUSTED` stays), `FORGE_PERMISSION_MODE`, `FORGE_KERNEL_BACKEND`
  (use `--kernel-backend`), `FORGE_PROFILE_TIMEOUT_SEC` (use `--profile-timeout-sec`), `KERNEL_WORKSPACE` (use
  `--workspace`), `KERNELFORGE_DEFER_KNOWLEDGE_MAPS`, and `FORGE_{FINALIZE_RESERVE_SEC,SALVAGE_RESERVE,TUNE_TASK_TIMEOUT,FAULTED_BLOCKLIST,MOE_DEMAND_DISABLE,MOE_TRITON_MAX_CONFIGS,SCRIPT_PROBE_CACHE,SPLITK_TRIAL,MAX_SPLITK,LOCAL_KNOWLEDGE,MAX_FUSIONS,FUSION_VENDOR,HARNESS_ALIGN_ATTEMPTS}`,
  `HL_TUNABLEOP_*`.
* Knowledge base, hosted and provenance: `HYPERLOOM_KB_AUTO_PUSH`,
  `HYPERLOOM_PR_MONITOR_ENABLED` (always on), `HYPERLOOM_{GRAPH_MODE,SERVER_ARGS,GIT_SHA,IMAGE}`, `GRAPH_MODE`,
  `SERVER_ARGS`, `MODEL_REVISION`, `CONTAINER_IMAGE` (the breakdown `image` now comes from `HYPERLOOM_ACTIVE_IMAGE_REF`).
* Install and Slurm: `HYPERLOOM_DEPS_ROOT` (`local_setup.sh` takes `HYPERLOOM_CACHE_DIR` or `--deps-root`, and a
  bare-metal setup the source roots, see
  [bare-metal source builds](#required-bare-metal-source-builds-go-under-opthyperloom-install_baremetalsh-takes-no---deps-root);
  `local-setup.env.sh` no longer exports it), `HYPERLOOM_ROOT`, `HYPERLOOM_GEAK_SRC`,
  `HYPERLOOM_{CACHE_KEEP,CLAUDE_CODE_VERSION,GEAK_NODE_VERSION}`, `HL_EXTRA_MOUNTS`, `HL_CODEX_WIRE_API` (codex
  speaks only `responses`), and `LLM_MODEL`, `CURSOR_DEFAULT_MODEL`, `GBRAIN_*` in the Slurm `proxy.env`.

Hyperloom also stops writing `LLM_API_BASE`, `VLLM_IMAGE_{UPSTREAM,BASELINE}_SHA`, `HYPERLOOM_SETUP_LLM_MODE`,
`HYPERLOOM_WHEEL_{REPO,TAG}` (to `.env`) and `HYPERLOOM_QUANTIZATION_SKIPPED` (a session no longer quantizes; read the
`status` of `hyperloom quantize`'s JSON summary instead).

### Required: a conc sweep with no gaining commit sweeps the root alone

The concurrency sweep after CLOSE (`--enable-conc-sweep`, `conc-sweep
SESSION_DIR`, a hosted `flow: "conc_sweep"`) no longer skips a session whose
FINAL chose the root, chose nothing, or chose a commit whose reproduction did
not gain over the baseline: it sweeps the root alone. Such a
`conc_sweep_summary.json` (and the breakdown's `conc_sweep_summary`) has a
`status` judged on the baseline points (`succeeded`, `partial`, `failed` or
`cancelled`), its measured `baseline` arm, an `optimized` arm of
`{"commit": null, "points": [], "skip_reason": "no_optimization"}`, an empty
`comparison` and `summary` pairs of 0; `schema_version` stays `2.1`. Only a
session that closed with no FINAL still reports `status` `skipped` with
`skip_reason` `no_optimization`. A reader that took top-level
`skip_reason == "no_optimization"` to mean "no gain to report" reads
`optimized.skip_reason` instead. A hosted standalone sweep's `stop_reason` in
`exit.json` becomes `conc_sweep_<status>` where it was
`conc_sweep_skipped:no_optimization`, and a sweep whose baseline points all
fail now exits failed where the skip exited 0, as does a hosted restart that
sweeps such a session again. Each such session now spends one baseline sweep
after CLOSE; turn the sweep off (`--no-enable-conc-sweep`, hosted
`multibranch.conc_sweep: false`) where that time is not wanted.

### Required: `hyperloom-multibranch` exits 3, not 2, for a session another process holds

`hyperloom-multibranch run --resume`, `final-only` and `conc-sweep` now exit 3 when another run holds the session's
lock file `MB-final-only.lock`, and the first two also when the session is still running. They exited 2, the usage-error code, until now,
and printed the usage line for a session still running. A launcher that retried on 2 to wait for a session to be
free must retry on 3 instead, and can now treat 2 as an error to fix. See
[Launcher contract](../how-to/run-multibranch.md#launcher-contract).

### Optional: `hyperloom-multibranch` prints a launch line and takes `--launch-info-file`

`hyperloom-multibranch run`, `run --resume`, `final-only`, `conc-sweep` and `hosted run` now print a
`HYPERLOOM_LAUNCH` line with the keys `hyperloom optimize` printed, after the line that carries the session directory,
and all but `hosted run` take `--launch-info-file PATH`. `conc-sweep` did not print the session directory before. A
script that reads the whole of stdout as the session directory must read its first line, or `session_dir` of the
launch line.

### Recommended: a multi-branch session without the KB Store warm-starts from a local Recipe KB

A `hyperloom-multibranch` session on this machine (`run`, `run --resume`,
`final-only`) that sets neither `KB_STORE_URL` nor
`KB_STORE_TOKEN` used to run with no Recipe KB: PRELUDE logged `no Recipe KB is
configured` and CLOSE recorded `kb_write_back` as `disabled`. It now reads and
writes a local Recipe KB in the `multibranch` sub-directory of the local
knowledge root, `KNOWLEDGE_LOCAL_ROOT`: PRELUDE reads the
champions an earlier session on the same identity and scope wrote as warm-start
leads and replays the best one, and CLOSE writes the final recipe back when it
beats the scope's champion. A session with both variables set uses the KB Store
as before, one with only one set is still refused, and a hosted session
(`--measurement hosted`, `hosted run`) without them still has no Recipe KB.

- A session whose local Recipe KB directory cannot be made or written now
  fails before a session directory is created, naming `KNOWLEDGE_LOCAL_ROOT`.
- The second session on an identity and scope now starts from the first one's
  champion, which moves what it measures. A comparison that must start cold, or
  must not be steered by sessions it does not control, runs each leg with
  `--degraded-kb`, which `run`, `run --resume` and `final-only` now take with
  the meaning `hyperloom optimize` gave it: no Recipe KB, and neither
  `KB_STORE_*` nor `KNOWLEDGE_LOCAL_ROOT` read. `conc-sweep` accepts it too.
- `conc-sweep`, and the conc sweep of a hosted run, run no PRELUDE or CLOSE and
  no longer read `KB_STORE_*`: only one of them set no longer refuses a sweep.
- Nothing in the directory expires: remove an identity's directory to retire
  its records. See
  [Integrate the Recipe KB](integrate-kb.md#local-recipe-kb).
- `hyperloom_multibranch.blackboard.knowledge.warm_start` no longer exports
  `IDENTITY_LABELS`, `MODEL_LABEL`, `MODEL_TYPE_LABEL`,
  `FRAMEWORK_VERSION_LABEL` and `labels_of`; import them from
  `hyperloom_common.kb_store`.

### Required: the PrimaTune predictor is removed

Nothing asks a PrimaTune service for launch proposals.

* `--primatune-endpoint` and `--primatune-mode` are rejected with
  `unrecognized arguments`: drop them.
* `HYPERLOOM_PREDICTOR_ENDPOINT`, `HYPERLOOM_PREDICTOR_MODE` and
  `HYPERLOOM_PREDICTOR_TIMEOUT_SEC` are no longer read and are silently
  ignored, so drop them from scripts and `.env`.
* `hyperloom.orchestrator.predictor` and `hyperloom.common.predictor_config`
  are removed; importing them fails with `No module named`.

### Recommended: the `ast`, `claude` and `runtime` extras are removed

Nothing imported what they installed (`libcst`, `patch-ng`; `claude-agent-sdk`, which `[llm]` carries). Drop them from
`pip install` lines; pip only warns about an extra the package does not provide. `[forge]` no longer installs
`anthropic`, and `[test]` no longer installs `libcst`, `patch-ng`, `respx` or `requests`. Replace `[runtime]` with
`[llm,forge]`, what `install.sh` installs; the PyYAML `[runtime]` added comes with the package itself.

### Optional: the quick-start image build context is removed

`src/hyperloom/inference_optimizer/assets/quick-start/` (`Dockerfile`, `setup_env.sh`, `check_env.sh`) is gone. Build
from a supported framework image and install Hyperloom as [Install](../install/install.md) describes.

### Optional: drop `multibranch.make_before_break` from a campaign spec

It is no longer read, like any other key `run` has no option for: a spec that
keeps it starts without the warning it used to log.

### Required: Slurm support is removed

The Slurm submission bundle under
`src/hyperloom/inference_optimizer/assets/slurm/` (`submit.sh`,
`submit-vultr.sh`, `run_hyperloom.sbatch`, `_incontainer.sh.in`, `models.tsv`,
`proxy.env.template`) is removed, no longer ships in the wheel, and the
"Install on a Slurm cluster" guide is gone. A script that calls `submit.sh` or
submits `run_hyperloom.sbatch` now fails with file not found. The variables only
that bundle read are ignored: `HL_ALLOW_DANGEROUS_AGENT_PERMISSIONS`,
`HL_CONF_DIR`, `HL_CONTAINER_RUNTIME`, `HL_SHARED_MOUNT`, `HL_DATA_ROOT`,
`HL_GPU_TYPE_OVERRIDE`, `HL_PROXY_ENABLED`, `HL_CA_BUNDLE_HOST`,
`HL_CA_BUNDLE_CONTAINER`, `HL_SHM_SIZE`, `HL_ORPHAN_MIN_AGE_S`,
`HL_HOST_ALIAS_IP`, `HL_HOST_ALIAS_NAME`, `HL_CI_E2E`,
`HYPERLOOM_SOURCE_DIR` and `HYPERLOOM_SOURCE_REF`; drop them from scripts and
`.env`. `/hyperloom-setup` in docker mode no longer looks for a
Slurm allocation and no longer writes `HYPERLOOM_DOCKER_TARGET_HOST`; the demo
skills run Docker on the current host. To run Docker on another host, add
`HYPERLOOM_DOCKER_TARGET_HOST=<host>` to `.env` yourself: setup keeps keys it
does not write. To run on a Slurm node,
allocate it yourself and follow [Install](../install/install.md) on that node.

### Required: `--compare-against-gpu` and the external GPU comparison are removed

Nothing compares a session with an InferenceX reference GPU.
`--compare-against-gpu`, `--target-advisory` and `--no-target-advisory` are
gone, and passing any of them fails with `unrecognized arguments`: drop them
from your launchers. `INFERENCEX_BASE_URL`, `INFERENCEX_TIMEOUT_SEC` and
`INFERENCEX_MAX_ATTEMPTS` are no longer read; drop them from `.env`.
`hyperloom.inference_optimizer.baseline_comparison` and
`hyperloom.orchestrator.actions.executors.TargetAnalysisExecutor` are removed,
and so is the research scout that wrote `research_hints.md` and
`research_hints.json`.

### Required: the session package is removed

No command writes the session package: no
`hyperloom-session-packages/<session id>.zip`, no loose copies and no
`PACKAGE_MANIFEST.json` / `PACKAGE_MANIFEST.txt`. Read the files from the
session directory itself.

* `HYPERLOOM_SESSION_PACKAGE_DEST` and `HYPERLOOM_SESSION_PACKAGE_LOOSE` are no
  longer read and are silently ignored; drop them from scripts and `.env`.
* `hyperloom.inference_optimizer.breakdown.package_session_artifacts` and the
  `session_package` module are removed, with `ARCHIVE_DIRNAME`,
  `PRIVATE_SESSION_SUBDIRS` and `archive_root` in
  `hyperloom.inference_optimizer.session.paths`; importing them fails with
  `ImportError`.

### Required: Langfuse tracing, `hyperloom session backfill` and the trajectory ledger are removed

Hyperloom no longer sends a session's trace to Langfuse, live or after the
fact, and no longer writes the trajectory ledger that only Langfuse read.

* `hyperloom session backfill` is removed: it now prints the `hyperloom` usage
  and exits 2, and `python -m hyperloom.inference_optimizer.tools.backfill_langfuse`
  fails with `No module named`. Drop it from your scripts.
* `HYPERLOOM_LANGFUSE_ENABLE`, `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY` and `LANGFUSE_FLUSH_INTERVAL` are no longer read and
  are silently ignored; drop them from `.env` and your launchers. `install.sh`
  no longer installs the `langfuse` SDK, and the package's `trace` extra is
  gone.
* In Python, `hyperloom.inference_optimizer.trace.langfuse_emitter`,
  `langfuse_mapping`, `trace_env` and `trajectory_projection`,
  `hyperloom.inference_optimizer.breakdown.patch_breakdown_langfuse`,
  `breakdown.collectors.collect_langfuse` and `langfuse_block`,
  `breakdown.recorder.record_metadata_langfuse` and
  `breakdown.schema.V6MetadataLangfuse` are gone, with no replacement.
* In Python, `hyperloom.inference_optimizer.trace.trajectory_trace`,
  `tool_events`, `context_events` and `request_events`,
  `hyperloom.orchestrator.roles.claude_requests`,
  `hyperloom.inference_optimizer.session.session_paths.trajectory_dir`,
  `hyperloom_common.llm.llm_request_hooks` (its `AnthropicStream` now lives in
  `hyperloom_common.llm.llm_config`, without an observation argument) and
  `hyperloom_common.llm.token_usage.anthropic_usage_counts` are gone, with no
  replacement.
* The audit of Recipe KB reads and remote KB Store publish attempts is gone
  with them: in Python,
  `hyperloom.inference_optimizer.session.session_paths.recipe_snapshot_audit_jsonl`,
  `hyperloom.orchestrator.knowledge.remote_publish.record_remote_recipe_audit`
  and `RemoteRecipeAudit`, `hyperloom.orchestrator.knowledge.remote_recipe.audit`
  and `hyperloom_common.timeutil.elapsed_ms` are gone, with no replacement.

### Required: a multi-branch session on partitioned cards declares their mode

A multi-branch session whose cards are divided into compute partitions (DPX,
QPX or CPX) no longer measures unless it declares their mode. Until now it ran
and filed its results as a whole card's. Pass `--compute-partition-mode` with
the mode the cards are in (hosted: `multibranch.compute_partition_mode`):

* Without it, a session measured on its own machine exits 1 before anything is
  created, naming the cards, and in a hosted run every test on such cards fails
  with `preflight_mismatch` (`GPU(s) 0, 1 are split into compute partitions
  (CPX) and the sheet declares no compute-partition mode`). Cards whose mode
  `amd-smi` cannot report are not refused.
* With it, the session reads and writes the Recipe KB under the GPU type with
  the mode (`mi355x_cpx`), so recipes an earlier session on the same cards
  filed under the bare GPU type are no longer among its warm-start leads, and
  its Experiences and learnings carry `compute_partition_mode` and
  `partitions`.

`hyperloom enablement` measures through the same runners: on partitioned cards
its tests fail with the same `preflight_mismatch` until it is given
`--compute-partition-mode`, which it takes as `run` does.

Sessions on whole cards need no option. For them one thing changes in what
they recall from the Experience KB: an Experience or a learning recorded on
partitioned cards is marked `compute_partition_mode differ`, the Experience as
a lead to re-verify, where both read as recorded under the session's
conditions before. Whole cards are one mode, whether a record names SPX or no
mode.

### Required: a multi-branch test on part of a node with Node Power Management enabled needs `--allow-shared-npm-node`

Where `amd-smi` reports Node Power Management enabled (MI350 series), a
multi-branch test whose visible-device mask leaves out any of the node's cards
no longer measures, whether or not the session declares anything: firmware
moves power between all of the node's cards, those of the session's other
tests among them. Until now such a test ran. Pass `--allow-shared-npm-node`
(hosted: `multibranch.allow_shared_npm_node: true`) to measure anyway; each
result manifest then lists the cards outside the test as `shared_npm_node`,
and the session keeps the permission, so a resume needs no option.

* Without it, a session measured on its own machine exits 1 before anything is
  created when it holds only some of the node's cards, or runs tests of fewer
  cards than it holds (`--tp` below its card count).
* In a hosted run every such test fails with `preflight_mismatch` (`node power
  management is enabled and GPU(s) 4, 5, 6, 7 are outside the test`).
* The tests of `hyperloom enablement` fail the same way until it is given
  `--allow-shared-npm-node`, which it takes as `run` does.

A node with Node Power Management disabled, or one `amd-smi` reports no state
for, is not checked, and neither is a test that holds every card of its node.

### Optional: declare the GPU settings a multi-branch session's cards run at

`hyperloom-multibranch run` takes `--gpu-power-cap-w`, `--gpu-perf-level`,
`--gpu-sclk-max-mhz`, `--compute-partition-mode`, `--node-power-management`,
`--node-power-limit-w` and `--allow-shared-npm-node`, and a hosted campaign
spec the `multibranch` fields of those names. Every test is held to what is
declared, and nothing sets a card but `--apply-gpu-power-settings`, which lets
the command it is given to set the power cap and the performance level; see
[Declared GPU settings](../how-to/run-multibranch.md#declared-gpu-settings).
A session that declares nothing measures as before, but for the two refusals
above. Its command line must spell `--gpu-type` out, or no shorter than
`--gpu-t`: `--gpu`, `--gp` and `--g` now also begin the three `--gpu-`
options above, so `hyperloom-multibranch run` and `hyperloom run` refuse them
as ambiguous (exit 2). What changes in its records, and for tools outside
Hyperloom:

* `measurement_spec.v2` keeps its version, and `hardware.power_cap_w` (a
  positive number) and `hardware.partition_mode` (`SPX`, `DPX`, `QPX` or
  `CPX`) may carry a value again, where 1.2.1 required `null`, beside the
  optional keys `perf_level`, `sclk_max_mhz`, `npm`, `node_power_limit_w` and
  `allow_shared_npm_node`. A value is an assertion: the runner compares the
  test's cards with it and refuses the test with `preflight_mismatch` when
  they differ or cannot be read. A sheet that declares nothing is byte for
  byte what it was, so spec fingerprints and JIT cache keys do not change. A
  tool that writes sheets may keep writing `null`.
* `measurement_result.v2` keeps its version and gains the optional
  `runner.power_settings`: under `observed`, by `amd-smi` index, each of the
  test's cards with its `power_cap_w`, `perf_level`, `sclk_max_mhz` and
  `partition_mode` (`null` for one that cannot be read); `node` with `npm` and
  `node_power_limit_w` where `amd-smi` reports them; and `shared_npm_node`,
  the cards outside the test on a node the session may share. A manifest
  without the key still reads. A tool that validates manifests against a copy
  of the schema must take the new one.
* A test's record carries the same readings as `sandbox.power_settings` of its
  result (`null` when there are none), on the blackboard and in
  `session_breakdown.json`, and a session profile carries `partition_mode`
  (empty when none is declared). Records written before read as before.
* `MB-manifest.json` keeps the declaration under `settings.workload.declared`;
  a manifest without it declares nothing.
* Where a setting is not declared and cannot be read, the test's result
  carries one more warning, `undeclared settings that could not be read: ...`,
  on every test of a machine without `amd-smi`.

### Optional: hold a multi-branch session to a GPU power budget

`hyperloom-multibranch run` takes `--max-power-w W` and `--max-per-gpu-power-w W`, and a hosted campaign spec
`multibranch.max_power_w` and `multibranch.max_per_gpu_power_w`: ceilings on the mean power a test's serving GPUs
draw over its measured rounds, summed and for each card. A candidate whose test breaks one is never committed, and
nothing sets a card; see [Power budget](../how-to/run-multibranch.md#power-budget). A session that sets neither is
judged as before. What changes for it, and for tools outside Hyperloom:

* Its command line must spell `--max-parallel-tests` out, or no shorter than `--max-pa`: `--max-p` now also begins
  the two options above, so `hyperloom-multibranch run` and `hyperloom run` refuse it as ambiguous (exit 2).
* Each round of a test's record whose power recording is valid carries two more metrics: `gpu_power_total_w`, the
  sum of its serving cards' mean power over the round's measured window, and `gpu_power_max_w`, the highest card's.
  They appear beside the round's other metrics on the blackboard and in `session_breakdown.json`, among the values
  of an AgentX baseline record, and in the points of `conc_sweep_summary.json`; `conc_sweep_raw.csv` keeps its
  columns.
* `MB-manifest.json` keeps the budget under `settings.workload.power_budget` (`total_w` and `per_gpu_w`, `null` for
  a ceiling not set); a manifest without it sets none.

Moving a command line from `hyperloom optimize`: `--max-power-w` reads the same, for the serving cards of one test
rather than of the session. `--max-per-gpu-power-w GPU_ID W`, given once per card there, becomes one
`--max-per-gpu-power-w W` that holds for every serving card of every test; the two-value form is a usage error
(exit 2). Unlike there, the per-card ceiling is not checked against the total, and resuming takes neither option:
`run --resume` keeps the budget the session started with.

## Upgrading from 1.2.0

### Required: finish sessions started by 1.2.0 before upgrading

The session database loses the `lane_capacity` and `round_events` tables, the
`in_reply_to` column of `events` and the `bringup_round` rows of `leases` (the
entries below say what replaces each), and there are no in-place migrations.
`--resume-from` refuses a session an earlier release wrote before anything is
read from its state or written to it, exit 2, naming the first table that
differs:

```text
ERROR: --resume-from coordinator.db was written by another Hyperloom release (table events: columns in_reply_to differ). A session is resumed only by the release that wrote it: finish it under that release, or start a new session.
```

`hyperloom recover` refuses such a session with the same reason. No version is
recorded in the database; see *Required: finish in-flight sessions before
upgrading* under *Upgrading from 1.2.1* above.

### Required: removed flags

These flags are rejected with `unrecognized arguments`:

* `--proposal-scoring`, `--no-proposal-scoring` and `--proposal-scorer-models`
  (the advisory proposal scorer is removed; while it was off they changed
  nothing): drop them.
* `--critic-mock`, `--critic-agent`, `--critic-protocol` and `--critic-prompt`
  (the Critic agent is removed): drop them. See
  [the Critic agent is removed](#required-the-critic-agent-is-removed).
* `hyperloom-multibranch run --make-before-break` and `--no-make-before-break`
  (a hosted test now closes its sandbox when it ends): drop them.
* `--specialist-max-turns` (nothing counted a specialist's turns; the value
  only reached its prompt and `heartbeat.json`): drop it.
* `python -m hyperloom.measure.runner.cache_build --python-version`,
  `--implementation`, `--abi` and `--platform`: name the image's interpreter
  and platform with `--wheel-target` instead, for example
  `--wheel-target cp314-manylinux_2_28_x86_64`.
* `--phase-budget-sweep-pct` and `--conc-sweep-total-budget-sec` (the SWEEP
  phase is gone): drop them. See
  [`SWEEP` is renamed `CYCLE_END`](#required-sweep-is-renamed-cycle_end-and-runs-no-concurrency-sweep).
* `--plug-profile`, `--manifest`, `--plug` and `--plug-config` (the plug
  kernel is removed): drop them.

`python -m hyperloom.measure.consistency` and
`python -m hyperloom.measure.consistency_resume`, the local-versus-hosted
consistency check, are removed and fail with `No module named`; nothing in
Hyperloom runs them, so drop any script that does.

A campaign spec may keep `multibranch.make_before_break`, which is ignored with a
warning. Where the grant fits three or more tests, a hosted session now runs one more
test at once than the default did, and each test's sandbox queues for a node.

`INFERENCE_OPTIMIZER_PROPOSAL_SCORER_TIMEOUT_SEC` is no longer read and is
silently ignored, so drop it.

### Required: `HYPERLOOM_SANDBOX_TEMPLATES` names the `measurement` role

A hosted run no longer reads `runner` as the older name of the `measurement`
role. A template list that gives only `runner` is refused with "the template
list has no 'measurement' role": rename the key to `measurement`. Hosts that
build the list from the grant's roles already send `measurement`.

### Required: `session_breakdown.json` drops `ensemble_scores`

The schema stays `v6.1`, but neither a specialist round's action row nor a
Framework run row carries `ensemble_scores` any more. Only a run launched with
`--proposal-scoring` wrote it. The action row is closed to other properties, so
a breakdown whose action row holds the key no longer validates against the
packaged schema. Consumers that read it should stop.

### Required: the integrate re-baseline starts with the session's memory budget

`HL_INTEGRATE_VRAM_GUARD` and `HL_INTEGRATE_VRAM_UTIL_CAP` are no longer read
and are silently ignored, so drop them. On vLLM, an integrate re-baseline now
starts its server with the session's own `--gpu-memory-utilization`, where it
appended `--gpu-memory-utilization 0.9` unless the integrate request set the
flag itself. To keep a 0.9 budget, pass `--gpu-memory-utilization 0.9` in
`--server-args`.

A launch that pins `--moe-runner-backend` on a checkpoint that has no runner
for that backend now fails its round with the server's error, where the round
was relaunched without the flag. Fix the pin where it was set.

### Required: the hosted single-session flow is retired

`hyperloom hosted run` now only runs the multi-branch flow, handing every run
to `hyperloom-multibranch hosted run`. In 1.2.0 a campaign spec with no `flow`
ran the single-session flow; that default is gone.

* A spec must now set `"flow": "multibranch"` or carry a `multibranch`
  section, and a multi-branch run needs `multibranch.workload`,
  `workload.conc` and `workload.precision`. An unchanged 1.2.0 single spec
  (neither `flow` nor `multibranch`) ends the run with a final `exit.json`
  (`"final": true`, return code 2) and the error
  `campaign spec refused: a spec with neither flow nor multibranch ran the single flow, which is retired; set flow to 'multibranch' and add a multibranch section with workload, and give workload.conc and workload.precision`.
* A spec that still says `"flow": "single"` ends the same way with
  `campaign spec refused: flow 'single' is retired; leave flow out or set it to 'multibranch'`.
* `placement.measurement` now defaults to `hosted` for every spec; the single
  flow defaulted it to `local`. Set `"measurement": "local"` (with
  `placement.profile` `hosted-gpu`) to measure on the application container's
  own cards.
* A single-flow run in flight does not resume on this release: restarted, its
  spec is judged as a multi-branch one and refused as above, and the single
  flow's session files are ignored. Let such runs finish on 1.2.0 before
  upgrading the host.
* `optimize` no longer selects plug implementations: `--plug-profile`,
  `--manifest`, `--plug` and `--plug-config` are removed and, like any
  unknown argument, exit 2 with `unrecognized arguments`. Drop them.
  `HYPERLOOM_MANIFEST` and `HYPERLOOM_MANIFEST_OVERRIDES` are no longer read,
  and a session's `plugs.resolved.json` is no longer written or read back on
  `--resume-from`.
* `HYPERLOOM_EVENTS_DIR`, `HYPERLOOM_MCP_HOST`, `HYPERLOOM_MCP_PORT` and
  `HYPERLOOM_MCP_TOKEN` are no longer read or checked; a host may stop
  setting them (any value is accepted and removed from the environment of
  every child). The single flow's MCP host tools and progress events are gone,
  and the Coordinator no longer reads `hosted/control/stop.json`; stop a run
  with a signal.
* A hosted multi-branch run sweeps after CLOSE unless its spec turns the
  sweep off with `"multibranch": {"conc_sweep": false}`.

### Required: `session_breakdown.json` drops the held Critic verdict

The schema stays `v6.1`, but a Critic ruling no longer carries `held_to_rule`,
`effective_verdict` or `failure_reason_code`: not in `critic_review` on a phase
or framework proposal, not on its `critic_review.variants[]` rows, and
`critic.iterations[].framework_reviews[]` no longer carries `effective_verdict`
or `failure_reason_code`. Consumers that read `effective_verdict` read
`verdict` instead: the loop no longer downgrades a ruling, so `verdict` is the
one it acted on.

### Required: `session_breakdown.json` drops `critic_review.variants`

The schema stays `v6.1`, but `critic_review` on a phase or framework proposal
no longer carries `variants`. A `review_verdict` rules on a proposal with one
`verdict`; its per-variant `verdict_map` form had no producer and is now
rejected as a `review_verdict` with no `verdict`. 1.2.0 wrote `variants` as an
empty list on every reviewed phase proposal. Consumers that read it should stop.

### Required: `state.json` drops the policy denial log

`state.json` no longer carries `policy_denial_history` or
`policy_denial_streak`, the Orchestration prompt no longer has a
`=== Recent policy denials ===` block, and the `why_denied` context tool is
removed. A denial is still recorded where it was read from before:
as a `policy_denied` observation in the denied agent's inbox, as a `denials`
row on the phase event in `session_breakdown.json`, and as a
`PolicyGate denied intent` warning in the log. Anything that read the two
`state.json` keys reads the `denials` rows instead.

### Required: the Critic agent is removed

`hyperloom optimize` no longer runs a Critic. Orchestration is the only LLM
role that takes turns, and an admitted proposal is queued without a review.
KEEP or REVERT is decided as before, by the measurement gate (apply, benchmark,
accuracy) and the Coordinator's promotion.

Do these first:

* Drop `--critic-mock`, `--critic-agent`, `--critic-protocol` and
  `--critic-prompt` from every launcher: each is rejected with
  `unrecognized arguments` (exit 2). Nothing replaces `--critic-mock`: a
  session without a reviewer is now the only kind. `--orch-prompt` stays.
* Drop `INFERENCE_OPTIMIZER_DEFAULT_CRITIC_BACKEND`, `CRITIC_AGENT_ROOT`,
  `CRITIC_AGENT_PROBE_TIMEOUT_SEC`, `CRITIC_AGENT_MAX_COMPLETION_TOKENS`,
  `CRITIC_AGENT_LLM_CONNECT_TIMEOUT_S`, `CRITIC_AGENT_LLM_RW_TIMEOUT_S` and
  `CRITIC_SESSION_MEMORY_DIR`: they are no longer read. `install.sh` no longer
  reads `CRITIC_WEB_TOOLS_ENABLED`, and the `web` packaging extra
  (`markdownify`, `cachetools`) is removed, so drop `web` from any install
  command that names it.
* Drop the Critic's knowledge-base settings, which are no longer read:
  `CRITIC_KB_CLIENT_MODE`, `KB_BASE_URL`, `KB_READ_ENABLED`,
  `KB_WRITE_ENABLED`, `KB_TIMEOUT_MS`, `KB_RETRY_MAX`, `KB_DEAD_LETTER_DIR`,
  `KB_SERVICE_TOKEN`, `CRITIC_PRIOR_CACHE_TTL_SECONDS`,
  `CRITIC_KB_PRIOR_LIMIT`, `CRITIC_KB_BREAKER_THRESHOLD` and
  `CRITIC_KB_BREAKER_COOLDOWN_SECONDS`. `optimize` no longer exits 2 on an
  unknown `CRITIC_KB_CLIENT_MODE`, or on `live` without `KB_BASE_URL`.
* Stop calling `python -m hyperloom.agents.critic.runtime.cli`: the
  `hyperloom.agents.critic` package is deleted.
* Finish in-flight sessions under the build that started them: resuming a
  session started before this change is not supported.

Preflight no longer sends the review model a probe request, so the exit 2
ending `critic model ... did not answer ... Refusing to start` cannot occur,
and it no longer runs the critic runtime `--help` check. The launch banner
reads `Backends        : orchestration=<...>, kernel=<...>`. The stop reason
`backend_unhealthy` now only comes from the Orchestration backend, and its hint
no longer names `--critic-mock`. While the Orchestration backend is backing off
after a failed call (2 s, doubling to 5 minutes), the run loop wakes at least
every 10 s, the dispatcher's poll, so queued tasks are still dispatched and
finished ones booked between retries. Before, the loop slept until the first
retry when both LLM backends were failing, and ticked without a pause while the
Critic was idle or healthy.

What a proposal and a specialist deliverable now do:

* Nothing waits for a review. Orchestration queues every action with a
  `delegate`, which passes PolicyGate and the admission chain and is queued in
  the same step, announced by a `task_queued` event. The `propose_action`
  intent, which 1.2.0 held until the Critic ruled, is removed: see
  [`propose_action` is removed](#required-propose_action-is-removed-and-delegate-queues-every-task).
* When a specialist finishes with a patch or a routable artifact, or an
  ENABLEMENT round finishes with a config-only deliverable, the Coordinator
  queues the `integrate_patch` for that deliverable itself. A deliverable has
  one idempotency key, `integrate_patch:<specialist_task_id>`, whoever asks.
* An `integrate_patch` that Orchestration asks for is that same task: it
  carries the deliverable's own params
  (its patch name, companion flags and environment, ENABLEMENT round context
  and owner), with anything else Orchestration sent beside them. It is denied
  with `policy_denied` rule `integrate_patch_no_specialist` when it names no
  specialist, with `integrate_patch_specialist_unfinished` while the
  specialist it names has not ended with a result (or is no task of the
  session), and with `integrate_patch_no_deliverable` when that specialist
  left no patch or artifact on disk and is not an ENABLEMENT round. A
  `delegate` naming a deliverable whose `integrate_patch` is queued or running
  is denied with rule `duplicate_idempotency_key_running`; one whose
  `integrate_patch` already benchmarked the deliverable is denied with
  `duplicate_idempotency_key`; one whose earlier `integrate_patch` ended
  without a benchmark starts a new task. The same rule now answers every
  `delegate`: one that repeats a `baseline` that already measured is denied
  with `duplicate_idempotency_key` where it started a second baseline.
* Orchestration cannot queue an `integrate_patch` with
  `patch_source=upstream_pr`: it is denied with rule
  `integrate_patch_upstream_pr`. Only the FRAMEWORK_AGENT phase lands the
  upstream PRs it discovered.
* `integrate_patch` applies only the patches named by `params.patches` or by
  `specialist_done.patches_written`, and no longer scans the specialist
  workspace's `patches/` directories.
* The Coordinator routes each upstream-PR candidate that
  `candidate_discovery_specialist` found by the route discovery named, with no
  pre-screen: the apply track (`integrate_patch` with
  `patch_source=upstream_pr`), the author track (an authoring specialist), or
  both.

Update anything that matches on the following, which no longer occur:

* The intent type `review_verdict`; the bus topics `proposal`,
  `review_verdict` and `advice`; `critic:*` bus rows. The Orchestration inbox
  carries no `review_verdict` or `advice` message, and the context tool
  `get_recent_outcomes` returns `delegated_result` rows only.
* The `policy_denied` rule `integrate_patch_requires_critic_verdict`, the
  integrate result `status=rejected_by_critic`, and the 30-minute review
  timeout with its coordinator-authored reject.
* The `needs_review` re-author loop and its observations
  `specialist_reauthor_dispatched` and `reauthor_cap_reached`, and the
  framework candidate progress statuses `critic_denied`,
  `needs_review_no_evidence`, `repeated_review_abort` and `reauthor_cap`.
* The observations `framework_agent_candidate_submitted_for_review`,
  `framework_agent_verdict_received` and `verdict_for_unknown_proposal`, and
  the decision row `approved_proposal`: read the `task_queued` event instead.

Three observations are renamed:

| 1.2.0 | Now |
|---|---|
| `specialist_patch_autosubmitted_for_review` | `specialist_patch_integrate_queued` |
| `framework_config_autosubmitted_for_review` | `enablement_config_integrate_queued` |
| `specialist_patch_autosubmit_skipped_no_files` | `specialist_patch_integrate_skipped_no_files` |

`state.json` no longer carries `specialist_patch_verdicts`,
`framework_agent_review_counts` or `specialist_reauthor_attempts`.

`session_breakdown.json` keeps schema `v6.1`; the packaged schema required none
of the keys that go:

* the top-level `critic` section;
* `timeline[type=phase].ext.proposals`, with its `count`, `reviewed` and
  `materialized` counters and its `rows`, including each row's `critic_review`
  and `outcome`;
* `critic_review` on the proposal rows of a `framework_agent` event, whose
  `lifecycle` no longer has a `reviewed` step. Every grid Orchestration sends
  has the lifecycle a delegated grid had, `proposed` then `attempted`, without
  the `routed` step a reviewed proposal had in between.

A consumer reads the task a proposal became from the dispatch row in
`ext.actions.rows[]` of the phase event, and a refused intent from a row in
`ext.denials.rows[]`. `ext.denials.rows[].proposal_msg_id` is still written,
because the packaged schema requires it; no intent type names a proposal any
more, so it is `null`. The two
`session_breakdown.json` entries above name keys inside the removed sections,
so a consumer that stops reading those sections has nothing left to do for
them. `hyperloom session report` has no "Review" section.

A session no longer writes `critic-workdir/`, `critic-session-memory/`,
`agents/critic/` or `reports/trace/proposal_task_map.jsonl`.
`reports/trace/llm_calls.jsonl` has no `component=critic` rows and no
`reviewed_msg_ids` key, and the trajectory ledger has no `proposal` event type.

### Required: pass `--workspace-path` to `tracelens_analysis`

`python -m hyperloom.orchestrator.trace_analysis.tracelens_analysis` now
requires `--workspace-path` and exits 2 without it; it no longer falls back to
`$USER_DATA_PATH`, `$WORKSPACE_PATH` or the workspace root. Scripts that run
the tool directly must pass the root its output lands under
(`<workspace_path>/kernel-agent/runs/<session_id>/`); the optimizer's
`trace_analyze` step already passes the session directory.

### Required: the multi-branch image check is removed

A multi-branch session no longer checks the rule pack's facts against its
environment before PRELUDE.

`HYPERLOOM_IMAGE_CHECK` is no longer read and is silently ignored, so drop it:
`strict` no longer stops a session before PRELUDE, and a value that is no mode
is no longer refused as a usage error.

`python -m hyperloom.common.outside_facts.image_check` is removed. A session no
longer writes the `image_check` field of `MB-manifest.json` or
`MB-reports/image_check.json`; consumers that read them should stop. A manifest
an earlier session wrote with the field still reads.

A rule pack named by `HYPERLOOM_RULE_PACK` must drop the `image_check` block of
every entry: a pack that keeps one fails every import of
`hyperloom.common.outside_facts` with `RulePackError`. The shipped pack
no longer holds `aiter_merged_view`; see
[a rule pack of your own](#required-a-rule-pack-of-your-own-follows-the-shipped-pack).

### Required: a rule pack of your own follows the shipped pack

A rule pack named by `HYPERLOOM_RULE_PACK` is checked when
`hyperloom.common.outside_facts` is imported, so a pack that misses an entry
the code reads fails every command. The shipped pack moves from version 24 to
29. Start again from it, or make these changes to your own:

* Drop the `image_check` block of every entry (see above).
* Name `llamacpp` under `upstream_pr_repos` (the shipped pack maps it to
  `ggml-org/llama.cpp`).
* Add `component_layout_llamacpp`, `llamacpp_backend_ops_bench`,
  `native_serving_llamacpp`, `native_request_timing_llamacpp` and
  `native_speculative_stats_llamacpp`: without one, the import fails with
  `has no entry '<name>', which the code reads`.
* `kernel_knob` entries are optional. `sglang_cuda_graph_decode_bs`,
  `forge_rel_norm_err` and the `kernel_tune` entries are no longer read.

### Required: stop the local Ray head and end running sessions

A single-node `hyperloom optimize` no longer uses Ray: serving rounds and GPU
specialists run as local subprocesses, and GPU specialists get their GPUs from
the session's GPU pool. The installer no longer installs Ray or starts a Ray
head, and preflight no longer checks Ray. A head that an earlier installer
started keeps running until you stop it, so run this once on each host or
container that ran an earlier version:

```bash
ray stop --force
```

There is no migration for a session in flight: end running `optimize` sessions
before upgrading. These environment variables are no longer read and can be
removed from `.env` and launchers: `INFERENCE_OPTIMIZER_RAY_EXEC`,
`INFERENCE_OPTIMIZER_RAY_GPU_PENDING_LIMIT`,
`INFERENCE_OPTIMIZER_RAY_SERVING_PRIORITY`,
`INFERENCE_OPTIMIZER_RAY_ROUND_WAIT_SEC`, `INFERENCE_OPTIMIZER_RAY_NUM_GPUS`,
`INFERENCE_OPTIMIZER_RAY_SPECIALIST_SCHED_TIMEOUT_SEC`,
`HYPERLOOM_RAY_{CONNECT_PROBE,READY,STATUS,STOP,INIT}_TIMEOUT_SEC`,
`HL_RAY_HEAD_PORT`, `RAY_MIN_NOFILE`, `RAY_VERSION`, `RAY_NUM_GPUS` and
`SKIP_RAY_START`. The failure classes `ray_round_unplaced`,
`ray_cluster_infeasible` and `ray_actor_error` and the return codes -913 and
-916 no longer occur, and `session_breakdown.json` no longer reports the
conc-sweep arm strategy `serving_lease_held` or the `ensure_ray` install step.

### Required: name the session package destination if you collect it from `/workspace`

The session package is removed; see *Upgrading from 1.2.1* above.

### Required: set `HYPERLOOM_RUNNER_GPU_CARD` on a hosted multi-branch app host

A hosted multi-branch session reads its card from the recording of
`amd-smi static --json` that `HYPERLOOM_RUNNER_GPU_CARD` names on the app host,
and stops before any test when the variable is unset or the recording
describes no one kind of card. Upgrade the app and its runners together: a
runner of an earlier build refuses the new measurement sheet with
`spec.hardware: unknown key 'card'`.

### Required: the DeepSeek Harness gateway answers Anthropic Messages

The DeepSeek Harness now reaches its gateway through the `llm-pi-ai` route. It
drops a trailing `/v1` from `OPENAI_BASE_URL` and posts to
`<root>/v1/messages`, so the gateway must answer Anthropic Messages requests
there; a gateway that answers only the OpenAI protocol no longer works. With
`HYPERLOOM_DSH_MAX_TOKENS` unset, a request's output cap is 128000.

### Required: forge-loop options and campaigns from 1.2.0

* `kernelforge forge-loop --merge-stacking`, `--specialist-probe` and
  `--specialist-probe-{max,budget-sec,scratch-root}` are removed; passing one
  is an error. `FORGE_SPECIALIST_PROBE*` and `FORGE_PREFLIGHT_PROFILE_TIMEOUT`
  are no longer read.
* `--resume` does not resume a campaign started by 1.2.0: its
  `run_state.json` carries fields the loader rejects. Finish the campaign on
  the build that started it.
* A driver needs no `--profile-run` mode. `rocpc_profile.py --driver` is
  removed: pass the command to profile after `--`.
* `kernelforge export-runs` no longer emits `plan_file`, `plan` or
  `analysis_report`, and writes one unit per round. Experiences collected
  from now on carry a new `schema_ref`.

### Required: a kernel-rewrite-controller handoff names its repositories

`kernelforge kernel-rewrite-controller --handoff-dir DIR` now requires
`DIR/repositories.json`: `{"repositories": ["<absolute Git top-level>", ...]}`
with at least one entry, and optionally `"served_trees": {"<repository>":
"<installed package directory>"}`. The controller edits only those
repositories and refuses a task that names any other. Hyperloom writes the
file itself; add it to a handoff you build by hand.

### Recommended: expect specialists under bubblewrap after reinstalling

`install.sh` now installs `bubblewrap` with apt when `bwrap` is missing and
the install runs as root. On a local host that had no `bwrap`, specialists then
run in the bubblewrap sandbox, as they already do wherever `bwrap` works: each
reaches only the LLM endpoints and MCP servers its launch names. A Codex
orchestration run on a host where `bwrap` cannot create the sandbox now stops
at preflight with exit 2: install bubblewrap, run the container with
`--cap-add SYS_ADMIN --security-opt apparmor=unconfined`, or set
`HYPERLOOM_CODEX_SANDBOX_MODE=bypass`.

### Recommended: drop variables the optimizer no longer reads

These are no longer read and are silently ignored, so drop them:

* `SWEEP_VARIANT_TIMEOUT_SEC`: it bounded the replay of a GEAK candidate on
  GEAK's own harness, which is removed; only an InferenceSuite round can
  promote a GEAK candidate.
* `INFERENCE_OPTIMIZER_FA_KB_PATH`, `HL_HONEST_E2E`,
  `HL_CONFIRM_SOURCE_IMPORTED` and `HL_CONFIRM_SOURCE_IMPORTED_STRICT`. The
  framework lessons ledger (`lessons.jsonl` under the framework KB) is neither
  written nor read; no KEEP is downgraded with `source_not_confirmed_imported`,
  so match `error_class` `patch_outside_served_roots` instead.

### Recommended: the model gate no longer refuses models by name

`hyperloom optimize` still refuses a model whose input is broken (a corrupt
`config.json`, missing tokenizer files, an adapter without base weights and the
like) and a checkpoint that is not a text-generation model
(`unsupported_model_arch`, exit 2), but no longer refuses model types from
hand-kept lists. Such a model now boots, and the baseline fails with the
framework's own error if it cannot serve it. A launcher that relied on the
gate to skip a listed model type skips it itself.

### Recommended: accept `inference-suite-report/3`

`report.json` is written as `inference-suite-report/3`, with
`agentx.dataset_cache_hit`. A script that checks the schema string must accept
it; `/1` and `/2` reports still read.

### Required: `SWEEP` is renamed `CYCLE_END` and runs no concurrency sweep

The phase between `KERNEL_AGENT` and `CLOSE` is now `CYCLE_END`. It integrates
pending KEEPs and validates the stack, then loops back or closes; it no longer
dispatches a `conc_sweep` task. Update anything that matches on the old names:

* The phase is `CYCLE_END` in `state.json`, `phase_history` and
  `session_breakdown.json`.
* It has no phase budget and no budget flag: the session budget alone gates it.
  `--phase-budget-sweep-pct` is rejected with `unrecognized arguments`, and so
  is `--conc-sweep-total-budget-sec`. The share SWEEP held moves to the
  optimization phases: `FRAMEWORK_AGENT` defaults to 0.40 and `KERNEL_AGENT` to
  0.50, what a session with the sweep off already ran with.
* Its exit is `cycle_end_done` (also the stop reason when no further cycle
  runs); the SWEEP stop reasons no longer occur.
* Its predicate input is `cycle_end_result` (`settled`, `reloop`) instead of
  `sweep_result`.
* A session that reached it reports `outcome.stage_reached` `cycle_end` where it
  reported `conc_sweep`.
* The workflow-evaluation contract is `hyperloom.workflow_evaluation.v4`
  (`workflow_contract.v4.json`); a consumer that matches the version string or
  the SWEEP vocabulary moves to it.

The concurrency sweep runs after CLOSE instead of inside the session.
`--enable-conc-sweep` is on by default (`--no-enable-conc-sweep` turns it off),
and `hyperloom conc-sweep SESSION_DIR` runs it by hand. It writes the same files:
`reports/conc_sweep_summary.json`, `reports/conc_sweep_raw.csv`,
`reports/conc_sweep_curve.png` and the `conc_sweep_summary` /
`conc_sweep_curve_png` keys of `final.json`, and packages the session again so
the package carries them. The `conc_sweep` timeline event of
`session_breakdown.json` and the sweep's result in `state.json` are gone. A
session recorded in `SWEEP` does not resume: finish it under the build that
started it.

The sweep also adds its report to `session_breakdown.json` as the top-level
`conc_sweep_summary`, rewritten after every point. A consumer that read the
sweep from the `conc_sweep` timeline event reads it there instead, and has to
read the breakdown again after CLOSE to see it. The key is the one breakdowns
carried the sweep under before #1455, but the section is the schema `2.1`
report: its point rows, `comparison` and `summary` keep their fields, while its
header names the ladder `concs`, drops the budget keys, `was_skipped` and the
report paths, and adds `partial`, `in_progress` and `cancelled` to `status`.
Both lineages' shapes are in
[`session_breakdown.json` integration in Hyperloom](session-breakdown.md).

The sweep's points are no longer a fixed ladder. In 1.2.0 a fixed workload
swept `256,128,64,32,16,8,4,2` (an MLPerf one `1,4,8,10,14,20,28`) unless
`--conc-sweep-concs` named others; now the points are those of the InferenceX
arm the base came from, each launched as the recipe launches that
concurrency, and a session whose base is a cookbook, the default table or a
`--reference-script` is skipped as `no_sweep_points` unless
`--conc-sweep-concs` names them. `--conc-sweep-concs` replaces the recipe's
points. The sweep is now on by default for native AgentX sessions, and is
skipped for the MLPerf AgentX backend
(`mlperf_backend`). A session whose frozen InferenceX base predates
per-concurrency launches is skipped as `no_source_launches`. A
`conc_sweep_summary.json` of an earlier schema is set aside as
`conc_sweep_summary.<version>.json` and its points are measured again.

### Required: the hosted application image's `Dockerfile` and `build.sh` are removed

`scripts/hosted_app_image/Dockerfile` and `scripts/hosted_app_image/build.sh`
no longer exist. An application image built from them keeps working. To build a
new deployment, run `scripts/hosted_app_image/build_layer.sh` and
`Dockerfile.layer` (see the hosted entry in
[Environment variables](environment-variables.md)): the layer starts a hosted
run on any framework image as it is.

### Required: a hosted run no longer reads `HYPERLOOM_SANDBOX_WORKSPACE`

The hosted toolbox no longer names a workspace on its sandbox creates, and
`HYPERLOOM_SANDBOX_WORKSPACE` is no longer read (it is still removed from the
environment before any child process starts). A Claw grant's sandbox key names
its own workspace, so hosts that hand the run a grant need no change. Handing
the run a SaFE key that reaches the sandbox service directly is not a supported
hosted deployment: such a key's creates now fail with `workspace_required`.
Hand the run a Claw grant instead, and drop the variable.

### Required: Python names removed from public packages

Each name below is gone. Passing a removed keyword fails with `TypeError`;
importing a removed name fails with `ImportError`. Nothing inside Hyperloom
uses any of them any more.

- `hyperloom.sandbox.e2b.E2BSandboxProvider(workspace=)` and
  `hyperloom.sandbox.socket.WORKSPACE_KEY`: the provider no longer adds
  `agent-sandbox.io/workspace` to a create's metadata, and a
  `workspace_required` refusal is raised as the service's own
  `SandboxDenied`. A caller whose key must name a workspace puts
  `agent-sandbox.io/workspace` in its own create metadata.
- The re-exports at the root of `hyperloom.contracts` (`AccuracyValue`,
  `AttachmentRef`, `Attempt`, `FailureClass`, `MeasurementError`, `Purpose`,
  `RoundValue`, `SandboxFacts`, `TestKind`, `TestRequest`, `TestResult`,
  `Validity`): import them from `hyperloom.contracts.measurement`.
- `hyperloom_common.fs_utils.append_nofollow` and `file_identity`: no
  replacement; keep writing to the handle `create_nofollow` returned instead
  of reopening the file.
- `hyperloom.measure.compile.compile_environment(recipe, delta, blobs=...,
  active_image_digest=..., locator=...)`: use
  `EnvironmentCompiler(blobs, active_image_digest, locator=...).compile(recipe, delta)`.
- `hyperloom.measure.hosted.HostedConfig` options `allow_unsigned`, `nodes`,
  `runner_version` and `should_stop`, and `HostedMeasurementBackend(events=)`:
  drop them. A result is never accepted without a verified signature (the
  option only ever refused `True`); the other options and the events sink
  were read by nothing.
- `hyperloom.hosted.mcp_server.McpServerConfig(host_token=)`: there is no host
  token any more; issue a token per specialist with
  `McpServer.issue_token(specialist, branch)`.

### Required: the sandbox socket's `Role` drops `subrun`

`hyperloom.sandbox.socket.Role` is `measurement` or `dev`. A local template
declared with the `subrun` role is refused: drop it, since no Hyperloom code
ever created a sub-run sandbox. A host may still list `subrun` in
`HYPERLOOM_SANDBOX_TEMPLATES`, which a hosted run ignores as before.

### Required: `measurement_spec.v2` narrows the sheet fields nothing wrote

The schema keeps its version, but `environment.runtime`,
`hardware.power_cap_w` and `hardware.partition_mode` must be `null` and
`model_hashes` an empty object. The reader and the packaged schema refuse any
other value, and the runner no longer checks a runtime snapshot, compares the
GPUs' power cap or partition mode with the sheet, or hashes model files. Every
sheet Hyperloom writes already carries exactly these values, so spec
fingerprints and JIT cache keys do not change. A tool outside Hyperloom that
writes sheets must write these values, and must not rely on the runner to
enforce them.

### Required: `measurement_result.v2` requires `runner.rule_pack` and `timing.phases`

The schema keeps its version, but a result manifest must state
`runner.rule_pack` and `timing.phases`, the latter an array (`[]` for none).
Every runner that writes a v2 manifest already writes both; a manifest without
them is now refused as invalid instead of being read as one an older runner
signed. A tool that writes result manifests must write both fields.

### Required: `hyperloom session report` is removed

`hyperloom session report` (and `python -m
hyperloom.inference_optimizer.tools.dump_session_report`) no longer exists:
the command prints the `hyperloom` usage and exits 2, and the module fails
with `No module named`. Nothing writes `session_report.md`,
`session_report_prompt.json` or `session_report_llm_raw.txt` any more; a
session never wrote them on its own, only this command did. Drop the command
from scripts, and read `reports/final.md` for the session's own summary and
`session_breakdown.json` for the recorded facts. Neither file changes.

`HYPERLOOM_REPORT_LLM_BACKEND`, `HYPERLOOM_REPORT_MODEL` and
`HYPERLOOM_REPORT_MAX_TOKENS` are no longer read and are silently ignored, so
drop them.

### Required: files outside a round's run directory are no longer copied into it

Since 1.2.0 a round on InferenceSuite writes its server log, results and
traces inside its own run directory. Hyperloom still looked for them elsewhere
after every explore, integrate, rebench, concurrency-sweep and multi-branch
round, and that search is removed:

* `server.log`, `gpu_metrics.csv`, `profile_*.trace.json.gz`,
  `inferencex_result*.json` and `results*.json` files written during the round
  at the top of `/workspace`, `$INFERENCEX_PATH` and `$RESULT_DIR` are no
  longer copied into the round's run directory, and a round's
  `nonfatal_warnings` no longer carry `harvested_leaked_artifact:<path>`. A
  file another process wrote under one of those names could replace the
  round's own `server.log` or be read as its accuracy result.
* `INFERENCE_OPTIMIZER_LEAK_ROOTS`, which named other directories to search, is
  no longer read and is silently ignored, so drop it.
* The multi-branch measurement runner no longer copies those names from the top
  of its work directory into the files it signs. On a host that reports itself
  multi-node it also no longer writes a merged `gpu_metrics.csv` at the top of
  those files; each round's run directory still gets its own.

### Recommended: drop `INFERENCE_OPTIMIZER_RESCUE_PATHS` and `INFERENCE_OPTIMIZER_BASELINE_SERVER_READY_SEC`

Both are no longer read and are silently ignored. Since 1.2.0 the first has
had no effect, because a round's results are read from its run directory
alone, and an integer value of the second has had none, because every round
already held its server boot to the round's own time limit. A value of the
second that was not an integer raised `ValueError` when the configuration of a
round that keeps its server across rounds was written, before that round ran;
it is now ignored like any other. The readers that went with them could not
run either, so the warnings
`rescued_from_leaked_path:<path>`, `rescued_copy_into_workspace_failed`,
`raw_inferencex_result_used` and `benchmark_report_success_false`, and the
error classes `no_benchmark_workspace` and `benchmark_report_invalid_metric`,
no longer occur.

### Recommended: `result_dir` is no longer a task parameter

`result_dir` told the benchmark script of the harness before 1.2.0 where to
write. No round has been handed it since 1.2.0, and the `baseline`, `explore`
and `integrate` tasks now ignore it, whatever its value:

* `integrate` still read it: a task that carried `result_dir` had its bench's
  accuracy searched in that directory, where no round writes, and its accuracy
  round written below it. The accuracy of a bench is now always read from, and
  its accuracy round always written into, the bench's own directory.
* A `result_dir` with whitespace or a shell metacharacter failed a `baseline`
  attempt and an `explore` round as `bad_param`; it no longer does.
* A baseline result no longer carries `result_dir`. On a succeeded round it
  repeated `workspace`, which still names the round's run directory.
* The baseline fingerprint, which decides whether a proposed baseline repeats
  one already queued or measured, is six parameters instead of seven. Two
  proposals that differ only in `result_dir` are now the same baseline.

Custom workload scripts are not affected: a script is still run with
`RESULT_DIR` in its environment and writes its result there.

### Recommended: the session package no longer collects `benchmark_report.json` and `summary.txt`

The package collected every `runs/**/benchmark_report.json` and
`runs/**/summary.txt`, the report and summary of a round before 1.2.0. No
round writes either. A 1.2.0 session that replayed a GEAK candidate on GEAK's
own harness has a `benchmark_report.json` per replayed point under
`runs/integrate/`; packaged again by this build, the package leaves those
files out. They stay in the session directory. A round's `report.json`,
`launch.json`, `config.yaml`, `phase_marks.json` and
`inferencex_result.json` are collected as before.

### Required: the `trace_analyze` kernel request is removed

Orchestration can no longer ask the kernel agent to analyse a trace. A
`request` with `kind: trace_analyze` is refused like any kind with no handler:
PolicyGate denies it with `rule=request_kind` and a hint naming the kinds that
have one, `apply_patch` and `integrate`. The
analysis is produced only by the roofline executor: by the Coordinator's
`roofline` action at PRELUDE, at each +10% watermark and on the KERNEL entry
re-profile, and by the Forge GEMM lane's vLLM block-FP8 shape capture, which
runs the same executor inline whatever `--enable-roofline` says. Read it in
`last_trace_analyze`.

* A session run with `--no-enable-roofline` profiles but gets no analysis
  unless the block-FP8 GEMM shape capture runs one: without it there is no
  `last_trace_analyze`, no `analysis.md` and no hot-kernel list. Drop the flag
  if the session needs them.
* `session_breakdown.json`: a `kernel_agent` event's `ext.forge` no longer has
  `trace_analyze_runs`, and no `discovered_kernels` row has the provenance
  `trace_analyze_run`. The schema stays `v6.1`. Read an analysis on the
  `roofline` event of the action that ran it, or under `ext.forge.reprofile.run`
  when the KERNEL entry re-profile ran it.
* `state.json`: `analysis_failures` gains no `trace:<trace_input>` records;
  the ones an earlier release wrote are ignored.
* The `trace_analyze_done` response, its `cache_hit` lifecycle line and the
  failure class `trace_analysis_failure_remembered` no longer occur.
* A request for any other kind with no handler, such as `run_optimization`, is
  denied the same way. Before, it was answered with a failed
  `unknown_kernel_kind` response, which left a `last_action_failures` row and
  reached the recipe's `what_failed`; that error class no longer occurs.

### Required: the trace analysis drops the outputs of the retired per-kernel dispatch

The trace analysis still wrote fields that only Hyperloom's own per-kernel
selection and dispatch read, a chain earlier releases removed. The fields are
gone. Nothing in Hyperloom reads them; a consumer of yours that does should
stop.

`HYPERLOOM_MODELS_ROOT` is no longer read and is silently ignored, so drop it.
It named a directory searched for the model's `config.json`, which was read
only to fill the removed `kernel_params` and `kernel_contract`.

* `kernel_candidates.json` and `tracelens_report.json`: a row no longer
  carries `benchmark_files`, `kernel_params`, `runtime_flags`,
  `num_gpus_recommended`, `kernel_contract`, `e2e_transferable`,
  `e2e_transfer_note`, `env_vars`, `runtime_args`, `trace_report_path`,
  `invocation_cases`, `raw_arg_spec`, `output_shapes`, `output_dtypes`,
  `patch_strategy`, `kernel_repo`, `vendor_operator_playbook`,
  `source_file_superseded_by_playbook` or a `vendor_playbook_*` key, and a
  `task_groups[]` entry no longer carries `shape_cases` or
  `legacy_task_group_keys`. `kernel_candidates.json` no longer gains a
  top-level `trace_report_path` or `artifact_paths`; the analysis result still
  names the report in `trace_report_path`. The per-invocation rows those fields
  were built from are in `tracelens/perf_report_csvs/ops_unique_args.csv`
  beside `analysis.md`.
* The trace certificate (`<trace_dir>.selfcert.json`, and `trace_validate` in
  a profile result) no longer carries `rank_level[].annotations`, and its
  `verdict.thresholds_effective` has no `min_repeats`. In
  `session_breakdown.json` the same key leaves `validate.thresholds_effective`
  on a `roofline` event's profile runs; the schema stays `v6.1`.
* `state.json`: `last_trace_analyze` no longer has `task_groups` or
  `skipped_kernels_top`, its hot-kernel rows drop `kernel_contract`,
  `patch_strategy` and the `vendor_playbook_*` fields, and a queued kernel
  integration drops `legacy_task_group_keys`.
* mori EP dispatch and combine kernels are classified like any other row, by
  the source the trace resolved for them. They are compiled bindings, so they
  come out `reusable_native_kernel: false` and no longer hold
  `kernel_work_pending` true. `HYPERLOOM_KERNEL_OPT_MIN_GPU_PCT` is compared
  with each row's own `gpu_pct`; the group sum and its 10% floor are gone.
* The wheel no longer ships
  `hyperloom/orchestrator/trace_analysis/vendor_operator_playbooks.json`.

### Recommended: stop matching the `role` and `custom_specialist_only` denial rules

A `policy_denied` observation, and the `denials` row it becomes on a phase
event in `session_breakdown.json`, no longer carries rule `role` or rule
`custom_specialist_only`. Neither could fire in 1.2.0 once Orchestration was
the only agent taking turns: `role` refused an unknown agent or an intent type
outside an agent's set, and Orchestration's set was every intent type;
`custom_specialist_only` refused Orchestration's `specialist`, `explore` and
`integrate_patch` in FRAMEWORK_AGENT under `HYPERLOOM_CUSTOM_SPECIALIST_ONLY=1`,
where Orchestration takes no turn. Anything that counts or alerts on those two
rule ids can drop them; every other rule id is unchanged.

The `emit_intent` tool no longer refuses a call with `this role cannot emit`.
An intent type outside the vocabulary is refused as before, by the tool schema
and with `unknown intent_type`. Removing the role registry changes none of the
tool's schema, the output-format block and Orchestration's tool list; the
sections below on `propose_action` and on the context tools do.

### Recommended: stop reading the records that nothing produced or read

`hyperloom optimize` no longer writes a set of fields, rows and log lines that
had a writer and no reader, or a reader and no writer. A session behaves as it
did; what changes is what is left behind for anything that inspects a session
by hand.

In `state.json`:

* `baseline_eager_fallback` is gone. It armed a one-shot retry of the baseline
  with CUDA graphs disabled after a `cuda_graph_capture_failed` baseline, and
  nothing returns that error class, so the flag was always `false`. A baseline
  whose server needs CUDA graphs off takes the flag in `extra_server_args`, as
  before.
* A row of `kb_stage_outbox` or `kb_stage_dead_letter` no longer carries
  `include_patches`; it was `true` on every row. A row names a realized diff
  by its canonical path, as it already named a delivered patch, and the
  `host_origin.sources` of the staged provenance row carries the same path.
* `last_baseline` never has the decision `discarded`, and its
  `anchor_held.reason` is never `no_measurement`. Neither could be written: a
  baseline is promoted only with a positive throughput. (The roofline and
  profile rows that could not be `skipped` or `discarded` either are removed
  altogether; see the section on a task's result below.) A failed roofline is
  still counted in `roofline_failure_streak`.

In `storage/coordinator.db`:

* The `round_events` table and its index are gone. It recorded every open,
  renew, handoff and settle of a bring-up round and nothing read it. A refused
  attempt is still answered to its caller with the reason, and
  `bringup_rounds` still holds each round's state and outcome.
* `events` has no `in_reply_to` column, and the payload of a `response` event
  has no `in_reply_to` key. Neither was read; a reply still names what it
  answers in `kind` (`<request kind>_done`). Orchestration's inbox line for a
  `response` is shorter by that key.
* A kernel step that runs inline no longer appends a `kernel_step_running`
  observation every 150 seconds, so `hyperloom session events` and the
  `event_counts_by_topic` of the final report count fewer `observation` rows
  for a session with long kernel steps. The step's liveness stamp is unchanged.

In `agents/orchestration/mcp_setup.json`, `emit_intent.registered` is gone.
It was `false` only for a backend that had started without the tool's server,
which now does not start (see below). `emit_intent.offered` still says whether
Claude Code offered the tool to the model.

In the log, three lines no longer appear: `dispatch audit: ... has no
registered executor` (the task still ends `failed` with `no_executor`),
`dispatcher: reclaimed N running task(s) with dead holders`, and `patch kb:
KEEP at stack index N references missing patch members` (a KEEP whose patch
files are gone is still dropped to `kb_stage_dead_letter` with a warning).

Five behaviours change at the edges:

* After a restart, the tasks the previous process left `running` are failed by
  the reconciler at the start of the tick, as before; the dispatcher no longer
  repeats the same query later in that tick. If the reconciler's query fails
  on a database error, the reclaim is retried on the next tick instead of
  later in the same one. The failure charged for such a task (`error_class`
  `dead_holder_reaped`) ends `task reclaimed by the reconciler`; 1.2.0 ended
  it `task reclaimed by dead_holder_pump`.
* A delegate whose key names a task another author created is answered like
  any other repeated key: with `duplicate_idempotency_key` or
  `duplicate_idempotency_key_running`, or with a new task under
  `<key>-retry<n>` when the earlier one ended unmeasured. 1.2.0 raised
  `idempotent task dispatch_class mismatch`, recorded as a
  `handle_intent_exception` observation. The existing task keeps the dispatch
  class it was created with.
* `get_inbox` shows the text of Orchestration's own `alert` as it was written;
  1.2.0 rewrote prompt-structure markers in it. Orchestration is the only
  author of an `alert`, and its own rows are not part of the inbox it is sent
  each turn.
* A baseline result whose `output_throughput` is a numeric string anchors as
  the number it spells. 1.2.0 admitted such a result to promotion and then
  recorded it `discarded`, neither anchoring it nor counting a failure. The
  optimizer's own executors report the throughput as a number.
* A `claude-agent-sdk` that lacks `tool` or `create_sdk_mcp_server` ends
  `hyperloom optimize` at start-up with `claude_agent_sdk loaded but missing
  ...`. 1.2.0 started the session without the `emit_intent` tool, and it ended
  later on turns that emitted no intent. Every SDK the `llm` extra allows
  (`>=0.2.110`) has both.

### Required: `state.json` drops its second copies and its prompt-only counters

`hyperloom optimize` kept several facts twice, and a few counters only to
print one line of the Orchestration prompt. Each fact now has one copy.
Anything that reads the removed copy reads the one that stays.

In `state.json`:

| Removed key | Read instead |
|---|---|
| `current_best.optimization_stack` | `optimization_stack` at the top level. Every KEEP appended to it and rewrote `current_best` in the same step, so the two were equal. |
| `explore_search.accepted` | The rows of `optimization_stack` with `action` `explore` for the variants the session adopted; `explore_search.winners_history` for every variant a round measured KEEP. The removed list also held winners the KEEP gate went on to refuse. |
| `rejected_kernel_patches` | `kernel_integrate_attempts.<key>.rejected`, the same record under the patch's key. |
| `enablement.observed_accuracy`, `observed_task`, `observed_metric`, `eval_definition_digest`, `baseline_eval_evidence` | The `trigger` block of the enablement event in `session_breakdown.json`, which is where they were copied to. `enablement.baseline_eval_kind`, `probe_config_path` and `accuracy_floor` stay. |
| `research_scout_seen_pr_ids` | Nothing; see the discovery change below. |
| `params_no_promote_streak` | `explore_search.winners_history` and `attempts`. |
| `gain_gated_action_count` | Nothing read it. |
| `agent_last_active` | Nothing read it. |

`reports/final.json` copies `current_best` from `state.json`, so its
`current_best` no longer carries `optimization_stack` either, in the full
report and in the crash-safe one. `optimization_stack_len` stays.

`storage/coordinator.db` no longer has a `lane_capacity` table. The capacity of
`research_lane` is the session's `--research-lane-capacity`, held in
`state.json` as `research_lane_capacity`; every other lane admits one holder.
Editing the table during a session, which 1.2.0 read on every lease, no longer
changes a capacity.

The Orchestration prompt changes with them:

* The `=== Tick ===` block is `tick=N`. The `agent_last_active=` line under it
  is gone.
* `elapsed=` in the `=== Time budget ===` block is the time the session has
  been charged across every run of it, so `elapsed` plus `remaining` is the
  budget on a resumed session. 1.2.0 printed the time since the current
  process started next to a `remaining` that already counted earlier runs.
* The `=== Shared session state ===` block has no `params_no_promote_streak=`
  or `gain_gated_action_count=` line, and the first line under
  `explore_search=` has no `accepted=N`. `rejected_kernel_patches=` prints the
  same five most recent rejections as before.

Six behaviours change:

* No `<workload>#explore_plateau` gap is created. 1.2.0 added it to
  `state.json` `gaps`, the `=== Current gaps ===` block, `get_gaps` and the
  `remaining_gaps` of a published recipe after three explore tasks in a row
  set no new `current_best` and none of the last five recorded winners had a
  gain. Whether the configuration search has run dry is still judged from
  `attempts`, and the plateau advisory still reports it.
* A research-scout task's `params` have no `seen_pr_ids`; the specialist was
  never shown them. Its `already_proven` list names the warm recipe's proven
  items and the explore variants on `optimization_stack`; 1.2.0 listed every
  winner an explore round reported, adopted or not.
* FRAMEWORK candidate discovery drops a proposed pull request as already known
  only when an earlier discovery batch holds it. 1.2.0 also dropped one whose
  URL a research hint gave as its `source`, a specialist proposal cited in
  `pr_evidence` or `source_evidence`, or a specialist listed in the `research`
  block of its result (`prs_fetched`, `pr_diffs_read`, `nvidia_refs`), so a
  pull request a specialist had only read could never become a candidate. The
  `research` block is no longer read, and the research scout's prompt no
  longer says the Coordinator de-duplicates by pull-request id.
* The `trigger` block of the enablement event in `session_breakdown.json`
  reports `observed_accuracy: null` when the failed baseline eval scored
  nothing (an `eval_runtime_failure`, for example). 1.2.0 reported `0.0`.
* A queued task that still holds a row on a lane it needs is dispatched; the
  lease refreshes its row. 1.2.0 counted the task's own row against the lane
  and left it queued on every pass. Two tasks that need the same lane, or
  lanes that exclude each other, still never run together.
* `explore_search.rejected` is removed as well (see the section on a task's
  result below), so a variant that a later round measures KEEP has one row,
  its `tested` row, and that row says KEEP. In 1.2.0 its `rejected` row
  stayed behind whenever the KEEP came from a stack-revalidation round.

The log no longer prints `depth: aggregated N new research reference(s) into
seen-set`, and `specialist findings harvested` reports `hints_added` only.

### Recommended: stop reading the discarded-hint record, and stop sending `skip_to_sweep`

`escalate_strategy_change` has one hint Orchestration may send,
`next_action_hint='skip_to_kernel'`, accepted in FRAMEWORK_AGENT. The
Orchestration prompt already offered only that one. The hint is checked once,
when the intent arrives, and a phase transition clears a pending hint without
keeping a record of it.

* `state.json` no longer has `last_discarded_escalate_hint` or
  `last_discarded_escalate_hint_ts`. `pending_escalate_hint` stays, and is
  empty after every phase transition, as before.
* The Orchestration prompt has no `=== Discarded escalation hint (advisory)
  ===` section. 1.2.0 showed it for one turn after a phase transition dropped
  a pending hint, and asked for the hint to be sent again. By then the session
  had left the phase the hint was about, so a re-sent `skip_to_kernel` was
  denied (`escalate_hint_phase`); and the section also reported a
  `skip_to_sweep` the Coordinator had set itself as Orchestration's own. The
  Phase block reports the transition.
* `escalate_strategy_change{next_action_hint='skip_to_sweep'}` from
  Orchestration is denied with rule `escalate_hint_not_in_vocab`. 1.2.0
  accepted it in every phase, and in FRAMEWORK_AGENT it ended the phase with
  no round run, which `skip_to_kernel` does not. The Coordinator still sets
  `skip_to_sweep` itself when a custom-specialist-only cycle
  (`HYPERLOOM_CUSTOM_SPECIALIST_ONLY=1`) has run all its work; the exit
  evidence and the `hint` of `predicate_inputs` in `session_breakdown.json`
  record it as before, and the values `hint` can take do not change.
* The `hint` of an `escalate_hint_not_in_vocab` denial reads `skip_to_kernel,
  sent in FRAMEWORK_AGENT, is the one hint; the run closes itself.` Rule ids
  `escalate_hint_not_in_vocab` and `escalate_hint_phase` are unchanged.
* The log no longer prints `phase_machine: discarded stale
  pending_escalate_hint=...`.

### Required: a malformed timeout or retry variable stops the launch

`INFERENCE_OPTIMIZER_CLAUDE_CALL_TIMEOUT_SEC`,
`INFERENCE_OPTIMIZER_CLAUDE_TURN_TIMEOUT_SEC`,
`INFERENCE_OPTIMIZER_CODEX_CALL_TIMEOUT_SEC` and
`INFERENCE_OPTIMIZER_DEEPSEEK_CALL_TIMEOUT_SEC` must be a positive finite
number of seconds. `INFERENCE_OPTIMIZER_LLM_RETRY_ATTEMPTS`, `_BASE_S`,
`_MAX_S`, `_MULT` and `_JITTER_S` must be a non-negative finite number. Any
other value ends `hyperloom optimize` with an `EnvValueError` that names the
variable, when the Orchestration backend is built at start-up. 1.2.0 logged a
warning and ran on the default, so a session could run to its end on a
timeout its operator had not set. Unset and blank still mean the default, and
`INFERENCE_OPTIMIZER_LLM_RETRY_ATTEMPTS=0` still means one attempt.

Check the launchers and environment files that set any of the nine, and remove
or correct a value such as `0`, `-1`, `inf` or `30s`.

### Required: the Claude backend needs tool inputs delivered as JSON objects

A gateway that serialises a tool's input to a string is not supported for
Orchestration on the Claude backend. This covers an OpenAI-compatible proxy
in front of the Anthropic side that delivers the whole `emit_intent` input as
a JSON string, or its `payload` as one.

An `emit_intent` call is now decided once. The tool validates the input,
keeps the intent it validated, and answers `ok`; the Coordinator routes
exactly those intents after the turn. 1.2.0 answered the call from the tool
and then read the intents a second time out of the message stream with a
looser rule, so three inputs were answered with an error and routed anyway: a
whole input sent as a JSON string, a `payload` sent as a JSON string, and an
input with a key beside `intent_type` and `payload`. Orchestration, told the
call had failed, sent the intent again and both copies ran. A call the tool
answers with an error is no longer routed.

What a deployment behind such a gateway sees after upgrading:

* Every `emit_intent` call is answered with an error and leaves no intent.
  The error names the shape: `Input validation error: ... is not of type
  'object'` when the tool schema refuses the call, or `validation_error:
  emit_intent input must be an object, got str` and `validation_error:
  emit_intent: 'payload' must be an object, got str` from the tool itself,
  which also logs `emit_intent rejected: ...`.
* Each such turn is a turn without an intent: one `no_intent_emitted`
  observation, and the next turn starts on the next tick. No task is queued,
  so nothing is recorded as a failed action and no back-off applies.
* The 50th turn in a row without an intent writes one high-severity
  `no_intent_streak` observation and stops the session with
  `stop_reason=backend_unhealthy`. There is no time limit of its own: the
  session ends after the time those 50 turns take. 1.2.0 ran every intent of
  such a session, some of them twice.

What to do: route the Anthropic side (`ANTHROPIC_BASE_URL`) through a gateway
that passes tool inputs as JSON objects, as the Anthropic Messages API does,
or run the agentic roles on another backend with
`INFERENCE_OPTIMIZER_AGENT_BACKEND=codex` or `=deepseek` (see
[Environment variables](environment-variables.md)). Those backends take the
turn's intents from a JSON reply, not from a tool call, and still decode a
`payload` their model returned as a string. The variable moves the
specialists, Forge and TraceLens to that backend as well.

Also on the Claude backend:

* Claude Code's `__unparsedToolInput` wrapper is still accepted, as the tool
  schema says: Claude Code itself produces it when its streaming parser did
  not promote a tool's JSON to an object. A wrapper whose `raw` does not
  decode to one JSON object is answered with an error.
* A tool-use block that Claude Code streamed but did not run, one under the
  bare name `emit_intent` among them, was read as an intent and no longer is.
* The tool's server is built for each attempt of a turn, not when the backend
  is constructed. An attempt that fails takes the intents it had acknowledged
  with it, as before; a call that arrives from an abandoned attempt cannot
  reach a later one. An SDK that lacks `tool` or `create_sdk_mcp_server`
  still ends the launch, and so does one that cannot build an in-process
  server at all, because the context tools' server is still built at
  start-up. A fault only the `emit_intent` server hits no longer ends the
  launch: every turn fails as a provider call does, with a `status=error`
  row in `reports/trace/llm_calls.jsonl` and the back-off, and the session
  stops with `stop_reason=backend_unhealthy` after an hour.
* Intents are still routed after the turn has ended.

### Recommended: stop matching the denials the Coordinator no longer issues

Checks that refused an intent for its shape, or that repeated a decision
another component owns, are removed. Each input is now handled by the code
that acts on it, and none of them is recorded as a failed action.

* A delegated Coordinator-managed action (`roofline`, `profile`,
  `replay_warm_recipe`, `targeted_build`, `kernel_agent`), or a tool name sent
  as an action, is denied with rule `phase_incompatible` and a hint listing
  what the phase offers. Match that instead of `coordinator_managed_action`,
  or `tool_whitelist_role` for an action (a kernel request still gets
  `tool_whitelist_role`). `request_role` no longer occurs.
* `send_message` is never denied with rule `payload`. A blank `topic` is
  stored under `observation`, as an unknown topic already was. A `to` that is
  an empty string or an empty list broadcasts. Any other `to` is addressed as
  written: one message per list entry, each name converted to a string. 1.2.0
  denied a blank topic, and a `to` that was neither a non-empty string nor a
  non-empty list of them.
* `prune_branch` is never denied with rule `prune_scope`. `scope='family'`,
  or no scope, retires the family as before. Every other value cancels the
  family's queued tasks and leaves the family usable, as `scope='queued'`
  does. A blank `family` is still denied (`payload`).
* `extend_lease` is never denied with rule `extend_lease_task_not_live`. An
  extension for a task that is not running is refused by the task registry
  and reported as an `extend_lease_rejected` observation, with the task's
  state in `error`; that was already the outcome when the task finished
  between the check and the extension. It has no row in the `denials` of a
  phase event in `session_breakdown.json`. The removed check read the running
  tasks at the start of the tick, so it also refused a task that had started
  during the Orchestration turn; that extension is now granted.
* A `delegate` is never denied with rule `execution_order`, which also
  refused the removed `propose_action`. The rule refused `explore`,
  `integrate` and `report`
  before a baseline, and the phase table already does (`phase_incompatible`):
  a session with no baseline is in PRELUDE or ENABLEMENT, which offer none of
  the three, or in CLOSE, where the rule did not apply. A kernel `request`
  before a baseline is still denied with `execution_order`.
* The Coordinator no longer broadcasts the observations
  `stale_stack_revalidation` and `current_best_drift`. A stack revalidation
  that measured an older recipe generation is still discarded, with the same
  `not validating` warning in the log. A current one still restamps
  `cumulative_gain_validated`, which is where a lower re-measurement shows.
* The Claude backend keeps every `emit_intent` call of a turn that was
  answered `ok`. 1.2.0 dropped a call whose input arrived in Claude Code's
  `__unparsedToolInput` wrapper when the turn had already carried the same
  intent, and logged `claude fallback intent deduped`. The wrapper is still
  accepted when it holds one JSON object.

### Required: five Orchestration context tools are removed

Orchestration's read-only context server no longer mounts five tools. Four
returned a block every turn's prompt already carries, and the fifth returned a
file the prompt now names. A model that calls one gets a tool error inside its
turn; no session state changes.

`get_proposal_scores` (with the advisory proposal scorer) and `why_denied`
(with the policy denial log) are removed as well, so an `--orch-prompt` that
names either needs the same change.

| Removed tool (`mcp__inference_optimizer_context__...`) | Where the same content is |
|---|---|
| `get_mission_status` | The `=== Mission progress ===` block of every turn. |
| `get_shared_state` | The `=== Shared session state ===` block of every turn. |
| `get_warm_start` | The `=== Warm start (Recipe KB T0) ===` block of the session context. |
| `get_intervention_mix` | The `=== Intervention mix (telemetry) ===` block of the session context. |
| `show_analysis_md` | The file on the `analysis_md=` line of the session-state block, which is `last_trace_analyze.analysis_md_path` in `state.json`. |

* If you pass your own Orchestration prompt with `--orch-prompt` and it names
  one of the five, remove the name: the tool is neither mounted nor allowed.
* `agents/orchestration/mcp_setup.json` lists eight context tools in
  `allowed_tools` and `mcp_tools`: `get_gaps`, `get_runtime_findings`,
  `get_inbox`, `get_recent_outcomes`, `get_running_tasks`, `read_reference`,
  `get_failure` and `get_variant_failures`. Those eight and their arguments
  are unchanged; the section on a task's result below lists what four of them
  answer differently.
* `show_analysis_md` replaced each embedded base64 image of `analysis.md` with
  a placeholder. The file itself holds the images as TraceLens wrote them.
* `last_trace_analyze` in `state.json` no longer has `analysis_md_text`, the
  whole text of `analysis.md`, embedded images included, which only
  `show_analysis_md` returned and every save rewrote. Read the file at
  `last_trace_analyze.analysis_md_path`. The new
  `last_trace_analyze.has_analysis_md` is `true` when that file held anything
  at the time the roofline was recorded, and `false` for a report that was
  missing or empty, which 1.2.0 stored as an empty `analysis_md_text`.
* In the session-state block, the `analysis_md=` line of a session with a
  TraceLens snapshot ends `Report file: <path>` where it named the tool.
  Before the first snapshot the line said that `roofline` and `profile` could
  also be proposed directly; no phase admits that proposal
  (`phase_incompatible`), and the line now says it is denied.

The built-in Orchestration system prompt changes with them. None of this
changes what the Coordinator admits or dispatches:

* The `## 3. PIPELINE & TIME BUDGET` section is gone, and `## 3a. PHASE
  CONTRACT` is `## 3. PHASE CONTRACT`. The section summed a typical runtime per
  action group against the session budget (`--max-hours`) and advised skipping
  analysis or adding an explore round before the report, both of which the
  Coordinator schedules.
  The Phase block of every turn carries the remaining budget, and each
  catalogue entry its own typical cost.
* The catalogue entry of `roofline` shows no proposal template; it showed
  `propose_action{action_name='roofline', ...}` beside the rule that forbids
  proposing it.
* The prompt no longer says that the session-state block carries the full
  `analysis.md`, that dispatches are deferred while a roofline refresh runs,
  or that a `=== Phase-allowed actions ===` block, a working-memory block or a
  `KB hints` block exists. It names `untried_hot_kernels` and the `tested:`
  rows of `explore_search`, which are what a turn shows, where it named
  `untried_hot_reusable_kernels`, `explore_search.winners_history`,
  `explore_search.rejected` and `<action>_attempts`.

### Recommended: stop reading the pruning counts; the session database keeps every row

The Coordinator no longer deletes anything from `storage/coordinator.db`.
1.2.0 deleted rows on every maintenance pass (every 30 minutes) and at the
start of each macro-cycle: the rows of `events` older than the newest 5,000,
except a `proposal` the Critic had not ruled on yet, and every `succeeded` or
`cancelled` row of `tasks` but the 2,000 most recently updated.

The 5,000 counted events of every topic, so in a session that wrote more, the
deleted rows included `delegated_result`, the record of what each task
returned. In 1.2.0 `--resume-from` read those rows to replay a KEEP whose
promotion a crash interrupted, and `reports/final.json` counts them: such a
session resumed without its earlier results and reported only its newest
events.
Deleting a finished task row also released its idempotency key, so the same
action could have been queued a second time.

* The `events` and `tasks` tables now hold the whole session, and the database
  grows with it: a session of 17 hours, 3,361 events and 399 tasks left a
  database of 15.7 MB, about 20 MB a day. Nothing needs to be configured: no
  flag or environment variable set the two limits.
* A session that runs for about three days or longer is packaged without its
  database. The must-ship files of a session package share a ceiling of 64 MB,
  and `storage/coordinator.db` is left out once it is larger than that. In
  1.2.0 the two limits kept the file under the ceiling (it levelled off near
  54 MB at the row sizes of one recorded session); at 20 MB a day it now
  passes 64 MB on the fourth day. The package says so: `PACKAGE_MANIFEST.json`
  has `complete: false`, `truncated: true` and `reserved_overflow: true` and
  names the file in `dropped_files`, `PACKAGE_MANIFEST.txt` carries the line
  `!! RESERVED PARTITION OVERFLOWED`, and the log has an error that starts
  `session package: MUST-SHIP artifact storage/coordinator.db`. Shortly before
  that, a must-ship file listed after the database (`state.json`,
  `manifest.json`, `session_breakdown.json`, `reports/final.json`) is the one
  left out when it no longer fits under the ceiling beside it. Nothing is
  removed from the session directory: read the database and those files there
  when a package reports the overflow.
* `events_pruned` and `tasks_pruned` are gone from the `maintenance tick N:
  {...}` line of the log and from the payload of the `cycle_soft_restart`
  observation. Stop parsing them; the other keys are unchanged.
* `event_counts_by_topic` and the highlights of `reports/final.json` and
  `reports/final.md` are taken from the newest 10,000 events. In 1.2.0 they
  covered what the last pass had left: the newest 5,000 events and those
  written since.
* `hyperloom session events --all` counts every event of the session, where it
  counted what the last pass had left. Without `--all` it still reads the
  newest 500.
* `get_inbox` called without `since_seq` returns every event of the session
  that is addressed to Orchestration or broadcast, where it returned what the
  last pass had left. Pass `since_seq` to page.
* The `resource_lock` warning for a lane held under an id that is no task (a
  kernel request holds its lanes under its message id) ends `the holder has no
  task row, so nothing can attest it ended`. It ended `the holder's task row
  no longer exists, ...`, which described a row the pruning had deleted.

### Required: a task's result is kept once, on its task row

`hyperloom optimize` wrote what a finished task returned to several places:
the task's row, the `delegated_result` event that announces it, and for some
actions one or two lists in `state.json`. It now writes it to the task row,
and each of the other places either goes or keeps only what the row does not
hold. Anything that read a removed copy reads the row.

In `storage/coordinator.db`:

* The payload of a `delegated_result` row of `events` is
  `{"task_id", "kind", "state"}`. It no longer carries `result` or `error`.
  Both are in the task's row, in the newest entry of `tasks.history` that has
  `evidence.outcome`: `outcome.result`, `outcome.error` and
  `outcome.error_class`, written before the event:

  ```bash
  sqlite3 "$SESSION_DIR/storage/coordinator.db" "
    SELECT e.seq, json_extract(e.payload, '\$.kind'), json_extract(h.value, '\$.evidence.outcome.result')
    FROM events e JOIN tasks t ON t.task_id = json_extract(e.payload, '\$.task_id'), json_each(t.history) h
    WHERE e.topic = 'delegated_result' AND json_extract(h.value, '\$.evidence.outcome') IS NOT NULL
    ORDER BY e.seq"
  ```

  The event is still written once per booked result, in the same order, and a
  task whose attempt was retried instead of booked still has no event.
  `hyperloom session events` prints the same `delegated:<kind>:<state>` counts.
* The event's copy of an authored patch's result carried `reauthor_attempt`.
  Read `params.reauthor_attempt` of the task row.
* The database grows more slowly: in one recorded session of 21 hours the
  result copies were 3.5 MB of a 19.2 MB database.
* An open bring-up round no longer holds a row of `leases` under the lane
  `bringup_round`. The round, its holder and its expiry are in
  `bringup_rounds`, as before.

In `state.json`:

| Removed key | Read instead |
|---|---|
| `baseline_attempts` | `last_baseline` for the latest attempt and the decision on it; the rows of `tasks` with `kind = 'baseline'` for every attempt and what it returned; the baseline rows of `session_breakdown.json` for each attempt's decision. |
| `last_profile`, `profile_attempts` | `last_profile_trace`, `last_profile_status` and `last_profile_args` for what the latest profile left; the `profile` rows of `tasks` for every attempt. |
| `last_roofline`, `roofline_attempts` | `last_trace_analyze` and `roofline_snapshots` for what each roofline produced, `roofline_failure_streak` for failures in a row; the `roofline` rows of `tasks`. |
| `last_explore`, `explore_attempts` | `explore_search.last_round` and `explore_search.tested` for what the rounds measured; the `explore` rows of `tasks`. |
| `explore_search.rejected` | The rows of `explore_search.tested` whose `outcome` is not `KEEP`. Each rejected row was a shorter copy of its `tested` row. |
| `gemm_tuning_attempts` | `last_gemm_tuning` for the latest GEMM tuning result and its end-to-end verdict; the `result.json` in the workspace of each earlier tuning run. Nothing read the list. |
| `warm_history_injected` | Nothing read it but the copy below. |
| `failures` | The files `reports/failures/<failure_id>.json`, one per failed explore variant, which were written beside it. |

`last_baseline` stays as it was, `extras.anchor_held` included: a result is
announced before the write-back decides on it, so this is the only record of a
re-baseline that measured and did not move the anchor. `last_action_failures`,
`explore_search.last_round`, `gain_per_stack_entry` and `last_gemm_tuning`
stay too.

The rows of a warm recipe's `what_failed` are no longer copied into
`explore_search.rejected` after the first baseline. They are still in
`warm_start_context.do_not_repeat` and in the `avoid` line of the warm-start
block. No check read the copies: a variant is answered without a launch from
its `tested` row only.

In `reports/`:

* Each `delegated_result` entry of `highlights` in `final.json` has the
  three-key payload above, and its `summary` is `kind=<kind> state=<state>`.
  1.2.0 embedded the whole result in `payload` and ended the summary with
  `tput=` and `decision=`.
* The stop report of a `baseline_failed` session (`failure_summary` in
  `final.json`) is built from `last_baseline`, which holds the same fields as
  the last row of the removed list.
* The emergency `final.md`, written when CLOSE did not finish, has a `## Last
  baseline attempt` section with the `last_baseline` bullet. It was `## Last
  action attempts` with three bullets.
* A failure packet that cannot be written to `reports/failures/` is now an
  error, and the booking of that explore round stops there. When the tick
  itself was booking the round, it records the exception in `state.json`
  `last_tick_exception` (stage `tick_body`) and counts it in `crash_count`.
  When the round was booked while an Orchestration turn was running, the
  exception is only the log line `turn_pump: the dispatcher pump beside a
  reactor turn raised; paused until the turn ends`, with its traceback, and
  nothing is written to `state.json`. 1.2.0 logged it at debug level and
  kept the copy in `state.json`.

In `session_breakdown.json`, `outcome.stage_reached` of a session that ended in
PRELUDE with no typed timeline event no longer counts a `profile` task that
failed, which PRELUDE runs in place of the roofline under
`--no-enable-roofline`: a session whose only profile failed reports the stage
before it (`warm_replay` or `baseline`), where 1.2.0 reported `profile` from
the failed attempt's row. A roofline that failed is still reported as
`roofline`, from `roofline_failure_streak`.

What Orchestration reads changes with them:

* A `delegated_result` line of the inbox, of `get_inbox` and of
  `get_recent_outcomes` no longer prints `kept=` or `tput=`, and `status=` and
  `gain=` are taken from `status` / `runner_status` and `gain_pct` /
  `delta_pct` only. No executor writes the other names the line looked for
  (`verdict`, `outcome`, `validated_gain_pct`, `predicted_gain_pct`,
  `tokens_per_s`, `tput`, `throughput`, `tput_tok_s`, `kept`), so no recorded
  line carried them. The rest of the line, and the failure and skip rows
  under it, are the same text, read from the task row.
* The `=== Shared session state ===` block has no `last_profile=`,
  `last_explore=` or `attempts_history=` line. `last_baseline=` and
  `last_gemm_tuning=` stay. The first line under `explore_search=` has no
  `rejected=N`.
* The `=== Acceptance threshold (advisory) ===` block lists each measured
  variant once. 1.2.0 listed every variant that was not a KEEP twice, and
  listed the warm recipe's failed rows that carried a gain.
* `get_failure` returns any packet of the session. 1.2.0 answered `not in
  memory` for all but the 30 newest and named the file to read.
  `get_variant_failures` lists from the same files, newest first, up to
  `top_k` (50 at most), so it also reaches past the 30 newest.
* In a `=== Tasks in flight ===` line, `lanes=[...]` no longer lists
  `bringup_round` for the task that holds an open round, and
  `lease_expires_in_sec` counts down to the expiry of the task's own lanes.
  The lanes an `extend_lease` observation reports as refreshed no longer
  include it.
* The failure-recovery reference (`read_reference('failure_recovery')`) and
  the FAILURE RECOVERY block name `last_baseline` and `last_action_failures`,
  where they named `last_<action>` and `<action>_attempts`.

Four behaviours change on `--resume-from`:

* A KEEP whose promotion a crash interrupted is adopted from the task row and
  the `pending_integrate` sentinel alone. This is where 1.2.0 looked second;
  it first searched every `delegated_result` event for a `kept` result. The
  row is written before the event and holds the same result, so the same
  KEEPs are adopted, and one whose event was never written is too. The
  `resume_consistency` warning `pending_integrate_scan_failed`, which
  reported that the event search could not read the log and left the
  sentinel for the next start, is no longer written.
* The resume no longer searches the events for a `kept` result that is not on
  `optimization_stack`. That search re-tried on every start a KEEP the
  promotion gate had refused, and after `--reset-state` replayed the KEEPs of
  the discarded state onto the new one. The `resume_consistency` observation
  therefore never carries `replayed_orphaned_keep`, `orphaned_keep`,
  `orphaned_keep_discarded` or `orphaned_keep_replay_noop`, and no
  `orphaned_keep` observation is sent.

  With `--reset-state` this leaves the patches the discarded state had kept
  on the framework tree (in a git tree, as the commits whose subject starts
  `hyperloom KEEP`), and nothing in the new state records them:
  `optimization_stack` starts empty, no stack rebench is queued, the next
  baseline is measured on a tree that carries them, and the recipe the
  session publishes has no step for them. 1.2.0 adopted them again from the
  event log and queued a rebench of the stack. Put the framework tree back
  to what it was before the session before you pass `--reset-state`; the
  `optimization_stack` of the backup `state.json.preReset.<unix time>` lists
  what was kept. Otherwise the new baseline includes those patches.
* A database error while the open integrate window is read ends the start-up
  with that error, and no stop reason is set. 1.2.0 ended it with `pending
  integrate recovery is incomplete; refusing resume before measurement` and
  `stop_reason=patch_recovery_incomplete`. Either way the window is left as
  it was.
* An authored patch whose outcome was booked while its phase had moved on is
  recovered from the task rows of the booked results, not from the events'
  copies; the same rows are recovered.

### Required: `propose_action` is removed and `delegate` queues every task

Orchestration had two intents that queue an action. `propose_action` waited
for the Critic in 1.2.0; with the Critic gone it created the same task as
`delegate`, seeded and keyed a little differently, and for a `specialist` it
skipped the specialist contract and took only `research_lane`, so a bench
specialist sent that way could start beside a serving benchmark. `delegate` is
now the only one, and a delegate names its task by the work it asks for.

Do these first:

* In an Orchestration prompt you pass with `--orch-prompt`, replace every
  `propose_action{action_name=..., predicted_gain_pct=...}` with
  `delegate{action_name=..., params={...}}`. A `propose_action` is refused in
  the turn that sends it: the `emit_intent` tool answers
  `emit_intent: unknown intent_type 'propose_action'`, a JSON envelope fails
  with `intents[<i>].intent_type 'propose_action' not in allowed set`, and
  the tool's schema no longer lists the type.
* Move the estimate from the top-level `predicted_gain_pct` to
  `params.predicted_gain_pct`: no intent requires the top-level field and
  nothing reads it there. The action catalogue asks for the estimate on an
  `explore` delegate only. From `params` it is recorded as before: as
  `predicted_gain_pct` on each row the task writes to
  `optimization_journal.json`, on the KEEP and REVERT decisions of
  `reports/trace/decision_trace.jsonl`, and as the Langfuse score
  `predicted_gain_pct`. 1.2.0 required the estimate on every `propose_action`,
  so the rows of a proposed `baseline` or `target_analysis` carried one too;
  those rows now carry none, and neither do an `explore` round's when its
  delegate sends no estimate. A prompt that wants it on another action asks
  Orchestration for `params.predicted_gain_pct` on that delegate.
* Stop sending `idempotency_key`, at the top level or under `params`: both
  are ignored, and the one under `params` is removed before the task is
  created. To run identical work again, send it again after its task ended.
* Stop sending a specialist wave (`params.tasks=[...]`). Send one `delegate`
  per task; a turn carries as many intents as you emit. A `scope=freeform`
  delegate that carries `tasks` and no `task_description` is denied with rule
  `specialist_freeform_empty_description`; beside a `task_description` the
  list is not read. A delegate that names a `domain` and a
  `gap_canonical_id` and carries `tasks` was a wave of freeform tasks in
  1.2.0 too: it is now one specialist of that domain on that gap, the list
  is not read, and nothing is denied. `task_summary` is not read on any
  delegate: only the wave read it, and the prompt's free-form example no
  longer sends it.

The key of a task (`tasks.idempotency_key` in `storage/coordinator.db`, shown
in the `=== Tasks in flight ===` block of the prompt) is now always derived by
the Coordinator:

| Delegate | Key | What it is taken over |
|---|---|---|
| `integrate_patch` naming a specialist | `integrate_patch:<specialist_task_id>` | The deliverable, as before. |
| `baseline` | `baseline:<16 hex>` | The six launch fields: `benchmark_script`, `extra_server_args`, `extra_envs`, `model_path`, `gpu_type`, `config_path`. |
| `explore` | `explore:<16 hex>` (1.2.0: `explore:<10 hex>`) | The grid with the stack, KEEP bar and round cursor the Coordinator seeds it with, as before. |
| `specialist` | `specialist:<16 hex>` | The params as delegated, with its owner resolved, before the dispatch is warmed with session context. |
| any other action | `<action>:<16 hex>` | Its `params`. |

For a `delegate` other than an `explore`, 1.2.0 took the `idempotency_key`
Orchestration sent, and without one used
`orchestration:<action>:t<tick>:<10 hex>`, which changed every tick. What
that changes:

* A `delegate` that repeats work whose task is still queued or running is
  denied with rule `duplicate_idempotency_key_running`. In 1.2.0 a `baseline`
  delegated again on a later tick was a second bring-up, and a specialist
  delegated again with the same params was a second task. A refused
  specialist is not warmed: it reads no Experience KB and adds no row to
  `experience_kb_injections` in `state.json`.
* A `delegate` that repeats a `baseline` that measured, or an
  `integrate_patch` that benchmarked its deliverable, is denied with rule
  `duplicate_idempotency_key`; the hint names the task that holds the answer.
* A `delegate` that repeats work whose task ended any other way starts a new
  task under `<key>-retry<n>`, five times at most. The seventh identical
  delegate of a session is denied with rule `duplicate_idempotency_key` and
  the reason `idempotency_key exhausted retries`. That limit now also holds
  for a `specialist` and a `target_analysis` delegated with unchanged params;
  change the params to ask for different work.
* Each of these refusals is a `policy_denied` observation in Orchestration's
  inbox and a row in `ext.denials.rows[]` of the phase event in
  `session_breakdown.json`.

Update anything that matches on the following, which no longer occur:

* The observation `proposal_materialize_skipped` and its reasons. A refused
  repeat is a `policy_denied` observation instead:

  | 1.2.0 reason | Now, rule of the `policy_denied` |
  |---|---|
  | `duplicate_proposal_content` | `duplicate_idempotency_key_running` |
  | `baseline_already_succeeded` | `duplicate_idempotency_key` |
  | `idempotency_key_exhausted` | `duplicate_idempotency_key`, reason `... idempotency_key exhausted retries for '<key>'` |

* The observations `proposal_pruned_advisory` and `proposal_rejected`; a
  delegate in a pruned family or for a patch no phase owns is reported as
  `delegate_pruned_advisory` and `delegate_rejected`, as it already was.
* The outcome `submitted` of the `proposed` step in the `lifecycle` of a
  `framework_agent` proposal row; a grid Orchestration sends has `delegated`.
* The `policy_denied` rules `specialist_freeform_wave_too_large` and
  `specialist_freeform_wave_invalid_task`, and task keys ending `-w<index>`.
* An `intent` event whose `name` is `propose_action` in the trajectory
  ledger.

The operator-defined specialist (`--custom-specialist-prompt-file`) is no
longer sent through Orchestration's intent path; the Coordinator creates its
task itself. The task, its key, its lanes and its owner are what they were.
What you can see change:

* Its dispatch row in `ext.actions.rows[]` has `dispatch_class` `coordinator`;
  1.2.0 recorded `llm`.
* No `task_queued` event and no `delegate_pruned_advisory` observation is
  written for it.
* When the admission chain refuses it, the log line
  `custom specialist: dispatch <key> refused (<rule>); not retried this cycle`
  names the rule and one `custom_specialist_refused` observation carries
  `rule` and `reason`. 1.2.0 recorded that refusal as a `policy_denied`
  observation addressed to Orchestration, for an intent it had not sent, and
  as a `denials` row of the phase event with actor `orchestration`; neither
  is written now.

Two smaller changes:

* A patch-mode specialist refused because no git source tree backs it leaves
  a row in `last_action_failures` whose `task_id` is empty. No task exists for
  it; 1.2.0 copied the `idempotency_key` Orchestration had sent into that
  field.
* The Orchestration prompt shows `EMIT: delegate{action_name='<action>',
  params?={...}}` for `baseline`, `target_analysis`, `explore`, `report` and
  `session_breakdown`, its free-form specialist example is one delegate with a
  `task_description`, and its hard rules say that the Coordinator keys every
  delegate. The hint of rule `specialist_freeform_empty_description` reads
  `A freeform specialist needs a natural-language task_description (the whole
  mandate).` Before the first TraceLens snapshot, the `analysis_md=` line of
  the session-state block ends `a delegate for either is denied` where it
  said `a proposal`.

### Required: the gap ledger holds no row derived from the objective, the failure log or the research hints

The gap ledger (`gaps` in `state.json`, the `=== Current gaps ===` block of
the Orchestration prompt, the `get_gaps` tool, and `remaining_gaps` of a
published recipe) restated four facts the prompt already shows. 1.2.0
re-derived the first three rows below after every baseline, explore round and
specialist round, and upserted one row per research hint after every
specialist round that returned findings; it no longer does either:

| Removed row (`canonical_id`) | Read instead |
|---|---|
| `<workload>#throughput_below_target` | `target_gap_pct=` under `=== Shared session state ===`. |
| `<workload>#baseline_unstable` | `baseline_failure_streak=` in the same block. |
| `<workload>#fail:<action>:<error_class>[:<variant>]` | The `last_action_failures=` rows in the same block (`last_action_failures` in `state.json`). |
| `gap.research_hint.<hash>` | The finding in the `=== Specialist findings ===` block (`research_hints.json` and `research_hints.md` in the session directory). |

The ledger keeps one row per static-recon bridge candidate
(`gap.static_recon.*`), one per FRAMEWORK local-exploration candidate, and
the row that collects each explore round's per-variant outcomes (named after
the workload, or after the gap the explore delegate names). No row has
`layer` `kernel_agent`, `system` or `research_hint` any more.

A gap row has no `severity`. The removed objective and failure rows were the
only ones that set anything but `medium`, so the field said nothing. It is
gone from the rows of `gaps` in `state.json`; from the rows of the
`=== Current gaps ===` block and of `get_gaps`, which read
`<canonical_id> [<layer>] <symptom>` where 1.2.0 wrote
`[<layer>/<severity>]`; from the `gap_evidence` the Coordinator fills for a
specialist from a ledger row, which is `{"recent_attempts": [...]}`; and
from the rows of `=== Untested proposals (current cycle) ===`, which start
`• <name> [<domain>]` where 1.2.0 wrote `[<domain>·<severity>]`.

What changes for a session:

* A specialist `delegate` no longer needs a `gap_canonical_id`, and any id
  is accepted. `params.gap` is no longer read as an alias of
  `gap_canonical_id`: send `gap_canonical_id`. An id the ledger does not hold gives the dispatch nothing: name the
  `domain` (or `tags`) on the delegate, and pass `gap_symptom`, `gap_layer`
  and `gap_evidence` when the specialist should see them. In 1.2.0 a delegate
  that cited one of the removed rows and no domain took the row's domain
  (`system_specialist` for `#baseline_unstable` and a failed baseline,
  `kernel_switch_specialist` for a failed kernel, profile or roofline action,
  a research hint's first domain tag, the framework's authoring specialist
  otherwise), its symptom and its last five attempts. Now such a delegate
  with `scope='domain'` ends `empty_synthesised` with `unknown_domain`, and
  one with no `scope` runs as a freeform specialist on its
  `task_description`. The round's outcome is recorded as a gap attempt only
  when the ledger holds the id.
* `=== Untested proposals (current cycle) ===` lists the proposals of the
  most recent specialist round first. 1.2.0 ranked
  specialist rounds by the severity of the gap each cited before it looked
  at recency: a round that cited the `high` `#throughput_below_target` row
  first, a round whose gap id the ledger did not hold last. The Coordinator
  benches the head of this list, so the order it benches specialist
  proposals in changes with it.
* The operator-defined specialist (`--custom-specialist-prompt-file`) is sent
  at the least-attempted, then oldest, gap on the ledger; 1.2.0 put the
  highest severity first, so it went to the `high` target row when there was
  one. With an empty ledger it still takes the session gap, which is now
  also the case for a session whose ledger held research-hint rows only.
* A published recipe's `what_failed` no longer lists a variant as
  `{"name": "<variant>", "reason": "reverted"}` when it failed before it
  measured anything. 1.2.0 labelled every `last_action_failures` row
  `REVERT` on its `#fail:` gap and published each one that named a variant
  that way. The failure still reaches `what_failed` as
  `{"name": "<action>", "reason": "<error_class>"}` from the ten most recent
  `last_action_failures` rows, and a variant an explore round measured below
  the KEEP bar is still listed as `reverted`. The next session's warm start
  counts fewer `avoid` rows.
* A published recipe's `what_worked` row no longer takes a research hint's
  `source`. 1.2.0 copied it from the hint's gap row when a KEEP was recorded
  against that row. A KEEP recorded against a static-recon gap still gives
  the row that gap's predicate file as its `source`. The help of
  `--recipe-sediment` says so, and the help of `--research-scout` no longer
  says the scout seeds gaps.
* The ledger still holds at most 50 rows and still drops the least recently
  updated one. In 1.2.0 a research scout that returned more than 50 hints
  filled it and pushed out the rows carrying explore and specialist
  outcomes, because every harvest re-stamped every hint as the newest row;
  with no hint rows that no longer happens.

The Orchestration prompt changes with it:

* Step 5b of the decision framework says what the block lists, points at
  `target_gap_pct=`, `last_action_failures` and
  `=== Specialist findings ===` for the facts that left it, no longer lists
  `severity` as a column, and no longer says that a missing block means the
  baseline has not completed.
* Step 5d, the `=== Untested proposals (current cycle) ===` header and the
  OPTIMIZE phase goal say specialist proposals come most recent round first
  where they said `ranked by gap severity`, and the phase goal names the
  static-recon rows `[static_recon]` where it said `[static_recon/...]`.
* The description of `get_gaps` no longer lists `severity`.
* The kernel request reference no longer says that a `layer='kernel_agent'`
  gap names the target.
* The hint of rule `specialist_dispatch_source` reads `Pass the canonical_id
  of the gap to work on: one the '=== Current gaps ===' block lists, or a
  stable id of your own for a problem it does not list. Or dispatch
  scope='freeform' with a task_description.`

The debug log line `gaps refresh (reason=...)` is no longer written.

### Recommended: stop matching the denials PolicyGate no longer issues; the two resource rules read live state

PolicyGate judged three things from a copy of the session's resources taken
at the start of each tick, judged them again when a queued task was
dispatched, and repeated a few checks another component owns. The copy and
the second pass are removed. What is left is decided once, where the resource
is held.

Rules that are gone:

* `specialist_gpu_request_invalid`. A `gpu_count` of `0` now means the
  default count, as it already did for the lease. A negative count is denied
  with `specialist_gpu_request_exceeds_capacity`.
* `specialist_gpu_pool_disabled`. A request against an empty pool is denied
  with `specialist_gpu_request_exceeds_capacity`; its reason reads `the
  <pool> holds no card (configured capacity=<n>, serving_tp=<n>)` and its
  hint says that no `gpu_count` fits.
* `specialist_freeform_description_too_long`. A free-form `task_description`
  longer than 8000 characters is accepted. An empty one is still denied
  (`specialist_freeform_empty_description`).
* The `max_turns` arm of `specialist_dispatch_source`. A dispatch's
  `max_turns` is not checked and not read: `--specialist-max-turns` is
  removed (see the removed flags above), and the wall-clock budget still
  ends a specialist.
* `warm_replay_patch_missing`, `warm_replay_patch_outside_kb_download`,
  `warm_replay_plan_invalid`, `warm_replay_target_outside_framework_roots`
  and `warm_replay_patch_target_mismatch`. They were only ever the
  `error_class` of a cancelled `replay_warm_recipe` task; see the warm-replay
  item below.

Rules that stay and read live state:

* `enablement_round_in_flight` asks the round store when the `baseline`
  delegate is handled and again when a queued `baseline` is dispatched. A
  round opened during the Orchestration turn now refuses the baseline of that
  turn, and a round settled during the turn no longer refuses it; 1.2.0
  answered both from the rounds open at the start of the tick.
* `specialist_gpu_request_exceeds_capacity` compares the count the
  dispatcher will lease with the size of the pool it will lease from. 1.2.0
  sized the request a second time with different defaults, so a request could
  be admitted and then wait for cards for good: a `needs_gpu` research
  specialist with `bench=true` was judged at its own `gpu_count` and leased
  at serving TP. The reason now reads `effective gpu_count=<n> cannot be
  leased from the <pool> size=<n> (configured capacity=<n>, serving_tp=<n>)`.
  The hint is `Pass a gpu_count between <least> and <pool size>.`, where
  `<least>` is serving TP for a dispatch with `bench=true` and `1` for any
  other. When serving TP is itself larger than the pool the hint says so
  instead of giving a range: `No gpu_count fits: a bench specialist takes at
  least serving TP cards (<n>) and the pool holds <n>. Dispatch the work
  without bench=true.` The rule is judged after the gate's other checks; an
  intent that also names a path outside the session directory is denied for
  the path.

Both rules are now answered after PolicyGate has admitted the intent, as the
phase and time-budget rules already were. The `policy_denied` observation
and the denial row in `session_breakdown.json` are unchanged, but the
`intent` event in the trajectory ledger (`trajectory/*.jsonl`) of a `baseline`
refused by `enablement_round_in_flight`, or of a `specialist` refused by
`specialist_gpu_request_exceeds_capacity`, now carries `admitted: true` and
no `denied` attribute; 1.2.0 wrote `admitted: false` with the reason.
`admitted` on that event says only that PolicyGate passed the intent.

One `policy_<rule>` cancellation remains at dispatch. `error_class`
`policy_enablement_round_in_flight` and terminal evidence
`{"reason": "policy_denied", "rule": "enablement_round_in_flight"}` are still
written for a `baseline` that was queued before a bring-up round opened. No
task ends with `policy_path_outside_session_dir`, `policy_payload`,
`policy_specialist_*` or `policy_warm_replay_*`: those came from running the
intent checks a second time on the stored row. A queued task the remaining
time budget no longer covers is still cancelled at dispatch as before, with
the time-budget rule as its evidence `reason`.

What moved in front of the work it guards:

* **Warm replay.** A kernel item of the warm-start Recipe is applied only
  when every file it patches lies inside the session's framework checkout.
  An item that does not is left out before anything is snapshotted or
  patched: its plan entry is `DEFERRED` with `apply_result`
  `{"status": "skipped", "reason": "target is outside the Session framework
  root ...: <path>"}`, the warm-replay event in `session_breakdown.json`
  lists it as not applied with that reason, and the replay runs with the
  remaining items. 1.2.0 applied the patch first and refused the replay task
  afterwards, which left the patch in the tree and `warm_replay_outcome` at
  `in_flight`. In a session that names no framework checkout
  (`--framework-path`) every kernel patch is left out this way.
* **Specialist deliverables.** The `integrate_patch` the Coordinator queues
  for a finished specialist is checked for paths outside the session
  directory before its task exists. A refused deliverable is one
  `specialist_patch_integrate_refused` observation carrying
  `specialist_task_id`, `rule` (`path_outside_session_dir`) and `error`, and
  a `deliverable not queued` warning in the log; an `integrate_patch`
  delegate that names that specialist is denied with
  `path_outside_session_dir`. 1.2.0 queued the task and cancelled it at
  dispatch.

Smaller changes:

* The `warm_kernel_plan` entries of a `replay_warm_recipe` task, and the
  copies in `state.json` (`warm_kernel_kb_plan`,
  `warm_replay_pending.kernel_plan`, `warm_replay_outcome.kernel.pending`),
  no longer carry `resolved_patch_targets`. Nothing read it but the removed
  dispatch check, and an intent that carries a key of that name is no longer
  walked for it.
* A kernel item whose recorded checkout is a directory inside the session's
  framework checkout is replayed. 1.2.0 applied it and then cancelled the
  replay as `warm_replay_patch_target_mismatch`.
* `serving_disjoint_gpu_pool=` and `whole_machine_gpu_pool=` in the
  `=== Resource pools ===` block of the Orchestration prompt print the size
  of the two pools carved at launch, which are the pools a request is
  admitted against. 1.2.0 recomputed both from the environment on every
  turn.
* The `specialist` line of the prompt's action list no longer names
  `max_turns`; 1.2.0 wrote `max_turns?=<int<=1000 or 0=unbounded>`.
* The log line that reports a bench specialist floored to serving TP starts
  `specialist: bench=true with gpu_count=` (1.2.0 named the task id) and is
  also written when the delegate is admitted. `specialist dispatch
  gpu_count=... not an integer` is no longer logged; such a value takes the
  default count.

### Recommended: stop reading the bus rows the Coordinator wrote for its own agent

The Coordinator told Orchestration several things it already held as state by
writing a row to the `events` table of `storage/coordinator.db`, which the
next turn's inbox rendered: a failed LLM call, a phase boundary, a failed
baseline. Those rows are gone.

Rows that are no longer written:

* `backend_error` (one per failed Orchestration call), `backend_unhealthy`
  (once, when a run of failed calls reached a threshold) and
  `reactor_exception`, all `observation` rows. 1.2.0 put them in the inbox of
  the agent whose call had failed, where each counted as something for it to
  act on. The `failed` `llm.call` row of `reports/trace/trajectory/*.jsonl`
  that recorded a failed call is removed; see *Upgrading from 1.2.1* above. A
  provider failure is a `status=error` row of
  `reports/trace/llm_calls.jsonl`, and an unexpected exception is
  `last_tick_exception` (stage `reactor_pass`) in `state.json` and counts in
  `crash_count`, both as before. The call is asked again exactly as it was:
  after a back-off of 2 s doubling to 5 minutes, and the session still stops
  with `stop_reason=backend_unhealthy` after an hour without a successful
  turn. `stop_reason_explanation` in `reports/final.json` names the two
  files instead of the observations.
* `INFERENCE_OPTIMIZER_BACKEND_ERROR_STREAK_THRESHOLD` is no longer read. It
  only set after how many failed calls the `backend_unhealthy` row was
  written.
* `phase_transition`, an `event` row written at every phase change with the
  transition's whole evidence. The `entered` line of the `=== Phase ===`
  block now ends with ` reason=<reason>`, the reason of the transition into
  the phase. `phase_history` in `state.json` and the phase rows of
  `session_breakdown.json`, `predicate_inputs` included, are unchanged, and
  the `tasks_cancelled_on_phase_transition` observation is still written
  when the transition dropped queued or running work.
* `baseline_not_promoted`, an `event` row written after a failed baseline was
  charged. `baseline_failure_streak=`, `last_baseline=`,
  `last_action_failures=` and `stop_reason=` of the session-state block
  carry the same facts on every turn, as before. A baseline the previous
  process left running books no result, so in 1.2.0 this event was what
  admitted a turn able to read its failure. The failure of a task the
  previous process left running, of any kind, is now charged at the start of
  the tick, before Orchestration's turn is composed: the first turn after a
  restart already carries it, where 1.2.0 charged it after that turn. It is
  also charged on a tick that is already stopping, where 1.2.0 did not
  charge it at all.

Rows that change:

* A `send_message` from Orchestration is always stored under the topic
  `observation`, and the topic it named stays in the row's payload as
  `topic`. 1.2.0 stored it under the named topic when that was a bus topic
  (`event`, `decision`, `alert`, `delegated_result`, `request`, `response`,
  `strategy_change`), so a message that named `delegated_result` or
  `response` was read back as a booked result or a kernel reply by
  everything that reads those rows, `hyperloom session events` and the
  final report among them. `event_counts_by_topic` in `reports/final.json`
  counts every such message under `observation`, `highlights` no longer
  lists a message that named `decision`, and no row has the topic
  `decision`: only Orchestration's own choice of topic ever produced one.
* An inbox line (the `=== Inbox for orchestration ===` block, `get_inbox`,
  `get_recent_outcomes`) starts `seq=<n> from=<agent> topic=<topic>`. 1.2.0
  printed `msg_id=<32 hex>` after `seq`, an id nothing Orchestration can send
  refers to.

Log lines that change:

* `context_tool pull:` and `context tool handler ... raised` name the tool
  (`get_inbox`) where they named an internal method (`inbox`).

## Upgrading from 1.1.5

Finish in-flight sessions under the build that started them. Every session's
`storage/coordinator.db` now records schema version 8 and there are no
in-place migrations, so `optimize --resume-from` on a session started by 1.1.5
or earlier exits `2` before it touches the session, with
`coordinator.db is at schema version 7, older than this build's 8: sessions created before this release cannot be resumed`.
`kernelforge forge-loop --resume` likewise refuses a 1.1.5 checkpoint that has
finished a round, with
`run state round_costs.recent[0] missing fields: review_sec`.

Recipe KB rows that 1.1.5 filed under a framework build with a local label,
`v` prefix or `.dev` segment (for example `0.30.0+rocm723`) are no longer exact
warm-start hits: identities now key on the release (`0.30.0`), and those rows
are reached only through the `compatible_framework_version` tier (confidence
0.72). Nothing migrates them; the next CLOSE writes the release row.

### Removed options and module paths

Options and module paths 1.1.5 accepted are removed or refused. The parsers
are strict, so a command that still carries one exits with
`unrecognized arguments` or `No module named` before it runs.

| Removed | What to do |
|---|---|
| TraceLens kernel tool `--use-llm-orchestrator` or `--no-llm-orchestrator` | Use `--route agent` or `--route non-llm`. |
| TraceLens kernel tool `--num-denoise-steps`, `--model-path`, `--precision` | Delete them; they fed the diffusion latency roofline, which is removed. |
| `python -m hyperloom.orchestrator.trace_analysis.bypass_trace_analysis` | Use `tracelens_analysis --route non-llm`. |
| `python -m hyperloom.inference_optimizer.framework_deps` | Nothing replaces it; its installer assets were already gone, so it did nothing. |
| A `--benchmark-config` YAML whose `profiler.torch_profiler.num_profiles` is not `1` | Refused at launch: a profile round captures one window. Drop the key. |
| Imports of `hyperloom.common.{aiter_jit_cache, checkpoint_quant, coerce, env, fs_utils, git_safety, gpu_identity, io, jsonio, pr_monitor_urls, proctree, timeutil, unified_diff}` and of `hyperloom.common.{llm_config, llm_headers, llm_attribution, llm_request_hooks, llm_stability_env, token_usage, reasoning_effort, claude_oneshot}` | Import them from `hyperloom_common` and `hyperloom_common.llm`; no aliases are kept. `llm_request_hooks` is removed; see *Upgrading from 1.2.1* above. `kernelforge.tools.durable_io` is removed: use `hyperloom_common.io`. |
| KernelForge modules under `kernelforge.loop`, `kernelforge.gemm_tune`, `kernelforge.fusion`, `kernelforge.orchestrator`, `kernelforge.assembly`, `kernelforge.llm`, `kernelforge.tracker`, `kernelforge.tools`, `kernelforge.kernel_rewrite_controller` and `kernelforge.rewrite_by_flydsl` | They move under `kernelforge.workflows`, `kernelforge.kernel_backends`, `kernelforge.agent_backends`, `kernelforge.utils` and `kernelforge.config`, with no compatibility modules. A hand-written MCP configuration that runs `python -m kernelforge.orchestrator.specialist_probe_server`, the path 1.1.5 named, needs `kernelforge.workflows.forge_loop.roles.specialist_probe_server`; `kernelforge.evaluation.benchmark.runner` and `kernelforge.knowledge.pr_knowledge.mcp_server` keep their paths. No `kernelforge` subcommand is removed. |

### Removed and changed environment variables

Environment variables fail differently: nothing refuses most of them, so a box
that still exports one starts normally and behaves as though it were unset.
Find them by reading launch scripts, `.env` and the kernel-agent env file. The
settings that do stop the run are marked below.

| Removed or changed variable | What to do |
|---|---|
| `MAGPIE_EVAL_LIMIT`, `MAGPIE_EVAL_TASKS`, `MAGPIE_EVAL_TOKENIZED_REQUESTS` | Rename them to `HYPERLOOM_EVAL_LIMIT`, `HYPERLOOM_EVAL_TASKS` and `HYPERLOOM_EVAL_TOKENIZED_REQUESTS`. The old names are ignored, so a smoke box that capped the eval with `MAGPIE_EVAL_LIMIT` now runs the full GSM8K. |
| `MAGPIE_PATH`, `MAGPIE_REF`, `MAGPIE_REPO`, `MAGPIE_PACKAGE_SPEC`, `MAGPIE_INFERENCEX_PATH`, `MAGPIE_EVAL_FLAG_STRICT`, `PATCH_MAGPIE` and every other `MAGPIE_*` name | Delete them; Magpie is no longer installed or imported (see *Installation prerequisites*). |
| `HYPERLOOM_BENCHMARK_BACKEND` | Delete it; every round runs through InferenceSuite. `--framework custom` no longer needs `HYPERLOOM_BENCHMARK_BACKEND=bypass`; `--benchmark-scripts-dir` (`HYPERLOOM_BYPASS_SCRIPTS_DIR`) still names the script directory. |
| `INFERENCEX_REF`, `INFERENCEX_DEFAULT_DIR` | Delete them; no InferenceX checkout is configured any more. The client is staged at the commit `inference_suite.pins` pins, and the base launch is read from InferenceX `main` unless `--inferencex-commit` names one. `INFERENCEX_PATH` is optional and no longer set by `install.sh`; the research scout reads reference launch scripts under it. |
| `HYPERLOOM_EVAL_DERIVE_STOP`, `HYPERLOOM_EVAL_STOP_STRINGS` | Delete them; nothing reads them. `HYPERLOOM_EVAL_MAX_TOKENS` is still read. |
| `HYPERLOOM_TRACE_ANALYSIS_ROUTE=bypass`, or `analysis_route: bypass` in a `trace_analyze` request | Fails the request with `invalid_analysis_route`. Set `non-llm`, which needs a TraceLens checkout and writes `analysis.json` instead of `analysis.md`. `HYPERLOOM_BYPASS_STEADY_STATE`, `HYPERLOOM_BYPASS_CORR_WARN_PCT`, `HYPERLOOM_BYPASS_OTHERS_WARN_PCT`, `HYPERLOOM_TRACE_SHAPE_MANIFEST`, `HYPERLOOM_TRACE_SHAPE_MANIFEST_MAX_CAPTURES`, `HYPERLOOM_NUM_DENOISE_STEPS` and `KERNEL_AGENT_USE_LLM_ORCHESTRATOR` are ignored. |
| `HYPERLOOM_SPECIALIST_PERMISSION_MODE` | Delete it; a Claude specialist always runs with `--permission-mode bypassPermissions`. |
| `INFERENCE_OPTIMIZER_KERNEL_OPT_MAX_FAILURES`, `HYPERLOOM_ROCPROF_ROOFLINE_ENRICH`, `HYPERLOOM_ROCPROF_ROOFLINE_TIMEOUT_SEC` | Delete them; nothing reads them. |
| `GEAK_TERM_GRACE_S` | Delete it; the KERNEL phase stops every process its GEAK run started, and `GEAK_FLUSH_GRACE_S` is the window GEAK gets to flush its result. |
| `RAY_CLI_CLICK_MAX_VERSION` | Delete it; the Ray CLI is certified by its own `ray start` parser. `RAY_VERSION` is still honored. |
| `HYPERLOOM_GPU_POWER_INTERVAL_S` | The default drops from 2 s to 1 s. A value above 1.5 s is refused: the round samples nothing, so a power budget refuses it as unmeasured. |
| `KERNEL_AGENT_ENV` naming `$USER_DATA_PATH/runtime/kernel-agent.env.sh` (a 1.1.5 `.env` or shell) | Ignored and derived again; the file now lives at `${TMPDIR:-/tmp}/hyperloom-<uid>-<key>/kernel-agent.env.sh` on the container's own disk, and install removes the old copy. A value in a directory that the group or others can write **is refused** by `install.sh` and by preflight. |
| `TRACELENS_ROOT` naming an earlier install's `TraceLens@<sha>` | Exits 2 at preflight (`is an earlier install's checkout`). Delete the line and rerun `install.sh`. |
| A malformed numeric `HYPERLOOM_MN_*` setting (for example `HYPERLOOM_MN_HEALTH_POLL_S=10s`) | Fails the first multi-node restart (`invalid multi-node restart setting`) and makes a `hyperloom multi-node` subcommand exit 3, where 1.1.5 fell back to a default on some paths. |

### Changed defaults and gates

The same command behaves differently with these defaults and gates:

- **The base launch comes from a recipe, not from Magpie's scripts.** Without
  `--reference-script`, a new session resolves its server launch from InferenceX
  `main`, then the framework's cookbook, then (for a fixed workload only) a
  default table, and freezes it as `base_launch.json`. The sources are read from
  GitHub at launch; a fixed session that cannot read one takes the default
  table, and `--inferencex-commit SHA` pins the InferenceX read. An omitted
  `--tp` or `--ep` (and no `$TP` or `$EP`) now follows the recipe. A native AgentX
  session that no recipe serves, or a single-node base that needs more GPUs than
  the host sees, exits `2`.
- **`--reference-script` is the session's base launch.** It wins over every
  recipe source and is now accepted under native AgentX. A script that sets a
  flag from a shell variable (1.1.5 dropped it silently), carries a
  `# hyperloom-launch-controls:` line, cannot be read or does not launch the
  session's framework exits `2`, and a base whose server command is not the
  framework's default entrypoint (for example a hand-written interpreter path)
  is refused as `config_invalid` at its first round.
- **Native AgentX accuracy is a GSM8K round.** The baseline, and each
  candidate that clears the KEEP bar, runs GSM8K on a server of its own;
  `--no-agentx-accuracy` turns it off. The request error rate no longer grades
  accuracy, only the measurement's validity.
- **AgentX keeps on a 2% P50 interactivity gain, not 3%.** The guards are P90
  interactivity and total token throughput inside `HYPERLOOM_PERF_NOISE_PCT`;
  an output-throughput drop alone no longer refuses, `output_regressed` is no
  longer given and `total_regressed` is new.
- **A `custom` workload's script is named after the board and its gate is
  read on raw scores.** `GPU_TYPE` is exported as the board, so
  `--benchmark-scripts-dir` is searched for `custom_mi308x.sh`,
  `custom_mi325x.sh` or `custom_r9700.sh` where 1.1.5 looked for
  `custom_mi300x.sh` or `custom_gfx12.sh`; keep the script the only `.sh` in
  the directory or rename it. A baseline whose report carries no
  `quality_gate` stops the run with `baseline_accuracy_failed`, and a gate
  without `passed` is judged against the limits it names, else `lpips` 0.15,
  `ssim` 0.85 and `mse` 0.006.
- **Specialists run sandboxed where bubblewrap works.** With a usable,
  non-setuid `bwrap` on `PATH`, every specialist runs in a bubblewrap sandbox,
  with no switch to turn it off: it reaches only the LLM endpoints and MCP
  servers its launch names, downloads no model or package (a Hugging Face model
  must already be in the cache), and `codex` ignores
  `HYPERLOOM_CODEX_SANDBOX_MODE`. A `claude` CLI whose login exists only in the
  app's home cannot read it there: it runs unconfined with a WARNING until the
  environment holds `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` or
  `CLAUDE_CODE_OAUTH_TOKEN`, and is refused where isolation is required (a
  hosted run, or `HYPERLOOM_SPECIALIST_USER` set). Claude specialists also stop
  loading the operator's `~/.claude` settings (`--setting-sources=`).
- **A session on part of an NPM-enabled node is refused.** With node power
  management enabled, a launch or resume whose visible-device mask leaves out
  any GPU on the node exits `2`; pass `--allow-shared-npm-node` on every launch
  and resume to measure anyway.
- **`ROCR_VISIBLE_DEVICES` must hold GPU indices.** A round names its GPUs by
  index, so a UUID mask, which Magpie passed through, fails the baseline with
  `the round's ROCR_VISIBLE_DEVICES is not a list of GPU indices`.
- **A launch needs `install.sh` in its own container.** The kernel-agent env
  file is container-local, so `optimize` in a new container that skipped
  `install.sh` exits `2` at preflight. Source the kernel-agent env file with
  the line given in the [Generic upgrade procedure](#generic-upgrade-procedure).
- **A session that holds a credential keeps its database outside the session
  directory.** When `--extra-env` or `--server-args` carry a credential, the
  coordinator database lives below `${TMPDIR:-/tmp}/hyperloom-ledger-<uid>/`,
  so resuming it in a new container is refused unless `HYPERLOOM_LEDGER_DIR`
  names a persistent private directory that holds it.

### Installation prerequisites

- Magpie is no longer installed and no InferenceX checkout is configured. `install.sh`
  stages the InferenceX client at the pinned commit, the GSM8K task and the
  AgentX harness into `INFERENCE_SUITE_TOOL_CACHE` (default
  `${HYPERLOOM_CACHE_DIR:-$REPO_ROOT/.cache}/inference-suite-tools`) and
  installs `lm-eval` 0.4.13, hash-locked from PyPI, into `$PYTHON`; preflight
  no longer installs `lm_eval`. A round fetches nothing and refuses with
  `staging_missing` when the cache or `$PYTHON` lacks a pinned tool, and
  `install.sh --check-only` fails with `behind the pinned revisions`. Rerun
  `install.sh` after upgrading, on every node and container that runs rounds.
- TraceLens is pinned to `bda57c6d97cb0ec6810d41f9eba8bb10a0315d52` (was
  `614c597bc0c66cabf6a15152037324acc7386090`); rerun `install.sh`.
- A GEAK run that selects an agent backend (`GEAK_AGENT_BACKEND`,
  `GEAK_AGENT_PROFILE`, or the Codex backend an OpenAI-only configuration
  implies) needs Node 20 or newer and that agent's CLI. `install.sh` reuses a
  Node on `PATH` or fetches Node 22.23.3 from nodejs.org, and pins
  `GEAK_NODE_BIN` and `GEAK_CODEX_BIN`; preflight exits `2` when a binary GEAK
  will run is not runnable. Forge runs and `--no-kernel` skip the check.
- The validated SGLang stack moves from 0.5.21 to 0.5.23 (`SGLANG_REF`
  `297e54fd105e`): use `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi30x-20261111` or
  `-mi35x-20261111`. The 20261118 builds answer `/start_profile` with
  `403 Forbidden` because Hyperloom starts SGLang without an admin API key, so
  their sessions get no roofline profile.
- The validated vLLM stack moves from 0.29.0 to 0.33.0: the image is
  `vllm/vllm-openai-rocm:v0.33.0-rocm100` (was
  `rocm/vllm:rocm10.0.0_ubuntu24.04_py3.14_pytorch_2.12.0_vllm_0.27.0`), and on
  bare metal `VLLM_ROCM_VARIANT` defaults to `rocm72` (was `rocm723`) and
  `VLLM_SOURCE_REF` to `4ba787ec9959`. An Ubuntu 22.04 host that pins
  `VLLM_VERSION=0.27.1` must now also set `VLLM_ROCM_VARIANT=rocm723`.
- `install.sh` commits the served state of each framework checkout an image
  ships (SGLang, aiter), uncommitted and untracked files included, as
  `Hyperloom image baseline` under `refs/hyperloom/image-baseline`, and stops
  on a checkout with unmerged paths or more than 256 MiB of untracked files.
- `install.sh` stops writing `TRACELENS_ROOT`, `GEAK_ROOT`, `GEAK_E2E_RUNNER`,
  `KERNEL_AGENT_ENV`, `HYPERLOOM_RUNTIME_DIR` and `HYPERLOOM_ROOT` into `.env`,
  removes the installer-written copies, and removes `INFERENCEX_PATH` even
  when written by hand; export them in the shell to keep an override. On a checkout another account can write, it keeps the
  Anthropic-side credentials out of `.env`, rebuilds the file (mode `0600`,
  comments dropped) from the assignments such a file can lend, and leaves
  `HYPERLOOM_DOTENV_CREDENTIALS=kernel-agent-env`; export credentials in the
  shell that runs `install.sh`.
- New optional extras: `deepseek`, `hosted`, `runner` and `inferasim`; `forge`
  adds `pydantic>=2.0`. No console script is removed; `hyperloom-multibranch`
  is new.

### Recommended: clean up what earlier releases installed for Magpie

Nothing has to be uninstalled before upgrading. Releases 1.0.0 through 1.1.5
pip-installed `magpie-eval` into `$PYTHON` and wrote `MAGPIE_PATH` into
`.env`; Hyperloom no longer imports Magpie or reads any `MAGPIE_*` variable,
so what is left is unused and harmless. To clean up, delete the `MAGPIE_*`
lines from `.env` and, optionally, run
`"$PYTHON" -m pip uninstall magpie-eval`.

When upgrading from 1.0.x or 1.1.x, install into a new workspace and follow
this page's sections for each release in between; sessions started by an
earlier release cannot be resumed.

### Session and report consumer changes

- Each round directory is an InferenceSuite run directory with `report.json`,
  `launch.json` and `power.json`; Magpie's result files are gone, `failed_step`
  names the step `report.json` names, and grid results no longer carry
  `benchmark_backend`. `power.json` replaces `gpu_power.json` and
  `gpu_samples.csv`, `report.json` gains a `power` section, and
  `gpu_power_avg_w` and `gpu_power_by_gpu_w` are `null` when `power_valid` is 0.
- `session_breakdown.json` moves from v6.0 to v6.1: `throughput_tok_s_per_gpu`
  in `outcome.baseline`, `outcome.final` and the `baseline` event's
  `measurement` is renamed `output_throughput` (same value; the old key is not
  written), and re-exporting a 6.0 session yields a null
  `outcome.baseline.output_throughput`. Keys no producer populated, keys that
  only carried a constant, and keys only the diffusion latency roofline or the
  `bypass` route wrote are removed (read `ceiling_available` instead of
  `close.roofline_progress.ceiling_kind`, and `selected_role` instead of the
  trace certificate's `production_*` keys); `attributed_gain_pct`,
  `unattributed_gain_pct` and run `empty` are `null` when unmeasured. A GEAK
  candidate that got no rebench verdict now reports `gain_pct` `null` and
  verdict `no_improvement` instead of GEAK's own figure. The full list is
  under Versioning in
  [`session_breakdown.json` integration](session-breakdown.md).
- The workflow-evaluation contract moves from v2 to v3, so new sessions stamp
  `e0d44b1ababa0febbcf0bf1b416b11f62dd52d4ff3a8877cfc8f8c709e774516`. Its stop
  reasons drop `no_kernel_skipped` and gain `host_gpus_unavailable` and
  `prelude_budget_exhausted`; `global` drops `baseline_tput`,
  `cycle_reloop_min_remaining_sec`, `session_remaining_sec` and
  `sweep_closeout_status`; predicate inputs drop `phase_budget_pct` and the
  `skip_to_close` hint; `sweep_reloop` drops `max_cycles`; and ENABLEMENT's
  `integrate_patch` and `specialist` move from LLM-proposable to
  Coordinator-reserved.
- `manifest.json` drops `dependencies.magpie`, `research_lane_capacity` and
  `gpu_specialist_capacity`. `state.json` drops `benchmark_backend`,
  `active_inferencex_path`, `reference_server_args`, `reference_envs`,
  `reference_launch_controls`, `reference_model`, `agentx_epoch`,
  `kernel_opt_task_attempts` and `last_kernel_opt`, among others, and gains
  `base_launch_digest`, `measurement_epoch`, `agentx_accuracy`,
  `baseline_accuracy_definition_digest` and `roofline_runtime_sec`.
- `kernel_optimization_summary.json` moves to `schema_version` 3: `totals`
  counts `claimed`, `adopted`, `rejected`, `failed`, `needs_review` and
  `not_dispatched`, `rejection_breakdown` is replaced by
  `failure_reason_breakdown`, and `by_kernel` has one row per candidate.
- Failure records gain `engine_execute_timeout` and `engine_runtime_death`, so
  a death after the server was ready is no longer filed as `engine_core_init`.

```{note}
Steps for upgrading from earlier 1.1.x versions are in that release's
`docs/release-notes.md` under its **Before upgrading** section:
[v1.1.5](https://github.com/AMD-AGI/Hyperloom/blob/v1.1.5/docs/release-notes.md) (from 1.1.4),
[v1.1.4](https://github.com/AMD-AGI/Hyperloom/blob/v1.1.4/docs/release-notes.md) (from 1.1.3),
[v1.1.2](https://github.com/AMD-AGI/Hyperloom/blob/v1.1.2/docs/release-notes.md) (from 1.1.1),
[v1.1.1](https://github.com/AMD-AGI/Hyperloom/blob/v1.1.1/docs/release-notes.md) (from 1.1.0).
```

---

## Upgrading from 1.1.x

### Required: launch through `hyperloom <command>`

Every command now runs under one entry point, `hyperloom <command>`, or
`python -m hyperloom <command>` where no console script is installed. Update
launchers, skills and scripts:

| Before | After |
|---|---|
| `python -m hyperloom.inference_optimizer.cli --verbose optimize ...` | `python -m hyperloom optimize --verbose ...` |
| `inference_optimizer optimize ...` | `hyperloom optimize ...` |
| `... recover-session --session-dir S` | `hyperloom recover --session-dir S` |
| `python -m hyperloom.inference_optimizer.setup ...` / `hyperloom --check-only` | `hyperloom setup ...` / `hyperloom setup --check-only` |
| `quantization-agent ...` | `hyperloom quantize ...` |
| `python -m hyperloom.inference_optimizer.multi_node SUB ...` | removed; see *Upgrading from 1.2.1* above |
| `python -m hyperloom.inference_optimizer.tools.dump_session_breakdown` | `hyperloom session breakdown` |
| `python -m hyperloom.inference_optimizer.tools.dump_session_report` | removed; see *Upgrading from 1.2.0* above |
| `python -m hyperloom.inference_optimizer.tools.backfill_langfuse` | removed; see *Upgrading from 1.2.1* above |
| `.../tools/event_counts.py` | `hyperloom session events` |
| `.../tools/read_optimizer_state.py` | `hyperloom session state` |
| `.../tools/preflight_optimizer.py MODEL_PATH` | `hyperloom check MODEL_PATH` |

`--verbose` now follows the command name. `hyperloom` without a command prints
its usage and exits 2 instead of running setup.

### Required: removed flags

These flags are rejected with `unrecognized arguments`:

* `--kernel-codex`, `--kernel-claude`, `--kernel-prompt` (no-ops since the
  kernel LLM role was retired): drop them.
* `--max-minutes-{prelude,framework,explore,kernel,sweep,close}-pct` and
  `--phase-budget-explore-pct`: use `--phase-budget-<phase>-pct`
  (`--phase-budget-framework-pct` covers what the explore spelling set).
* `recover --backfill-trace`: removed; see *Upgrading from 1.2.1* above.
* On the rayjob backend, `--pd-prefill-ep`, `--pd-decode-ep` and
  `--pd-*-extra-args` now fail the server restart instead of being ignored;
  they are supported on infera only.
* `--pr-feed-window-days` and `--local-kb-root` (no reader left): drop them;
  select the knowledge root with `KNOWLEDGE_LOCAL_ROOT`.
* `kernelforge forge-loop --return-after-read-kb`, and the TraceLens kernel tool's
  `--skip-split` / `--source-root` (with `TRACELENS_SOURCE_ROOT`): drop them.
* `hyperloom multi-node kernel-bench` is removed; nothing in the optimizer calls it.
* The TraceLens kernel tool's `--use-llm-orchestrator` / `--no-llm-orchestrator`:
  use `--route {agent,non-llm}`. Its `--num-denoise-steps`, `--model-path` and
  `--precision` fed the removed diffusion latency roofline: drop them.
* `python -m hyperloom.orchestrator.trace_analysis.bypass_trace_analysis` is
  removed and fails with `No module named`; use `tracelens_analysis --route non-llm`.

### Required: the `bypass` trace-analysis route is replaced by `non-llm`

`HYPERLOOM_TRACE_ANALYSIS_ROUTE=bypass`, or `analysis_route: bypass` in a
`trace_analyze` request, now fails the request with `invalid_analysis_route`.
Set `non-llm` instead; it needs a TraceLens checkout and writes `analysis.json`
rather than `analysis.md`.

These are no longer read and are silently ignored, so drop them:

* `HYPERLOOM_BYPASS_STEADY_STATE`, `HYPERLOOM_BYPASS_CORR_WARN_PCT`,
  `HYPERLOOM_BYPASS_OTHERS_WARN_PCT`, `HYPERLOOM_TRACE_SHAPE_MANIFEST` and
  `HYPERLOOM_TRACE_SHAPE_MANIFEST_MAX_CAPTURES` (the bypass route).
* `HYPERLOOM_NUM_DENOISE_STEPS` and the `trace_analyze` keys `num_denoise_steps`,
  `model_path`, `precision` and `analysis_mode`.
* `KERNEL_AGENT_USE_LLM_ORCHESTRATOR`; the agent route always runs unless
  `--route non-llm` is given.

### Required: sessions created before this release do not resume

The layout of a session's `storage/coordinator.db` changed and there are no
in-place migrations, so `optimize --resume-from` is not supported on a session
started by 1.1.5 or earlier. The legacy shapes the old migrations handled
(`events.priority`, a `leases` table without `owner_scope`, `state.json`
without `elapsed_charged_sec` or `phase_elapsed_totals`, manifests without
`workflow_contract_version`) are no longer read. Finish in-flight sessions
before upgrading.

### Required: `session_breakdown.json` drops `robustness`

The top-level `robustness` key, `close.robustness` and the
`robustness_escalated` stop reason are gone; they were always empty since the
robustness agent was retired. Consumers that read them should stop.

### Required: `session_breakdown.json` drops the latency roofline and `bypass` keys

The schema stays `v6.1` but drops the keys only the diffusion latency roofline
or the `bypass` route produced; read `ceiling_available` instead of
`close.roofline_progress.ceiling_kind`. Each key and its disposition is under
Versioning in [`session_breakdown.json` integration in Hyperloom](session-breakdown.md).
The trace certificate's `production_*` keys go with them; read `selected_role`.

### Required: quantization failure exits 4

A failed `--quantize` prelude now exits 4 instead of 3; exit 3 means only
that another optimizer holds the session lock. Launchers that branch on the
exit code should treat 4 as a non-retryable failure. See also
[operations.md](operations.md) for the full exit-code table.

### Recommended: commands that stay outside `hyperloom.cli`

`hyperloom <command>` covers setup, check, optimize, recover, quantize,
multi-node, and `session {breakdown,backfill,events,state}`. These
entry points are **intentionally separate** (same as before the unification,
only the optimizer-family commands moved under `hyperloom`):

| Entry | Typical use |
|---|---|
| `kernelforge` / `python -m kernelforge.cli` | KernelForge campaigns (orchestrator dispatches `-m kernelforge.cli`) |
| `hyperloom-kb-serve`, `hyperloom-kb-collect`, `python -m hyperloom_kb` | Experience KB service and collect CLI |
| `hyperloom-kb` / `python -m hyperloom_kb.cli` | Operate an Experience KB service: health, labels, restore, exclusions, list, export |
| `python -m hyperloom.inference_optimizer.experience_kb_service {init-env,ensure,...}` | Per-workspace Experience KB sidecar, with every `hyperloom-kb` command (setup skill, optimizer SKILL) |
| Kernel agent tool modules (`tracelens_analysis`, …) | Orchestrator subprocess scripts with their own `__main__` |
| `multi_node/scripts/*.py` on remote pods | Payload scripts SSH'd by `hyperloom multi-node`, not local `-m` entry points |

There is no `hyperloom kb` subcommand in 1.1.x; keep using
`experience_kb_service`, `hyperloom-kb`, or the `hyperloom-kb-*` console scripts above.

---

## Required: migrate to exclusive KnowledgePlane modes

KnowledgePlane now selects exactly one Recipe backend. This is a breaking
change for deployments that previously got remote-first reads merely by
exporting GBrain credentials:

```diff
  GBRAIN_BASE_URL=https://gbrain.example
  GBRAIN_TOKEN=...
+ KNOWLEDGE_STORE_MODE=remote
```

Without the explicit mode, local/default ignores both credentials. Set
`KNOWLEDGE_STORE_MODE=local` (or leave it unset) for local-only operation.

The implicit local root changed from `$USER_DATA_PATH/kb` (or
`/workspace/hyperloom/kb`) to `$USER_DATA_PATH/knowledge` (or
`~/.cache/hyperloom/knowledge`). Data under the old root is neither read nor
migrated; `--local-kb-root` and `HYPERLOOM_LOCAL_KB_ROOT` are removed, so use
`KNOWLEDGE_LOCAL_ROOT` to select a root.

---

## Generic upgrade procedure

For any minor or patch upgrade:

1. Pull the new Hyperloom revision into `$REPO_ROOT`.
2. Re-run `bash "$REPO_ROOT/hyperloom/host_setup/assets/install.sh"`. The
   installer is idempotent: it picks up new GEAK / TraceLens versions,
   refreshes generated LLM gateway aliases, and regenerates `kernel-agent.env.sh`.
3. Re-source the env file. `runtime_env.sh` prints it only when `install.sh` wrote it in this
   container and no other account could have changed it; otherwise it says why and nothing is sourced:
   ```bash
   kernel_agent_env_file="$(. "$REPO_ROOT/hyperloom/host_setup/assets/runtime_env.sh"; runtime_env_kernel_agent_env_path)" && . "$kernel_agent_env_file"
   ```
4. Finish ongoing sessions before the upgrade: a session is resumed by the
   release that wrote it, and resuming one an earlier release wrote is not
   supported.

Upgrades do not move storage or rewrite historical sessions.

---

## Related guides

Use these resources for related reference information:

* [Releases](https://github.com/AMD-AGI/Hyperloom/releases): Full per-release notes.
* [Hyperloom authentication and credentials](authentication.md): Credential and path env reference.
* [Environment variables](environment-variables.md): Every
  environment variable read by the runtime.
* [Hyperloom self-hosting and operations guide](operations.md): Self-host runbook.
