---
myst:
    html_meta:
        "description": "Understand how Hyperloom dispatches kernel optimization requests. Covers the request dispatch flow, registered request kinds, KERNEL phase entry, backend selection, and artifact layout."
        "keywords": "Hyperloom, kernel optimization, GEAK, Forge, request dispatch, kernel execution, AMD GPU, ROCm, KERNEL phase, trace digest, rewrite controller, multi-node"
---

# Hyperloom kernel optimization execution path

Kernel work in Hyperloom is not handled by an LLM agent. Every kernel
`REQUEST` emitted by orchestration is intercepted inline by the Coordinator
and routed to a registered Python handler. No LLM turn is consumed.

## Request dispatch

Orchestration emits a `request{target_agent: "kernel_agent", kind: "<kind>"}` intent.
PolicyGate admits it only when `kind` is a registered request kind (see
[Registered request kinds](#registered-request-kinds)); any other kind is
policy-denied with `rule="request_kind"` and a hint naming the registered
kinds: one `policy_denied` observation, no request or response on the bus
and no `last_action_failures` row.
`IntentRouter._handle_request` (`orchestrator/loop/intent_router.py`) intercepts
an admitted request before any agent backend runs:

1. `admission_denial_for_request` checks the baseline prerequisite and the
   time budget, and a request that fails either is policy-denied immediately
   (no bus record): any registered kind while
   `baseline_tput == 0`, or an `integrate` / `apply_patch` whose expected
   cost — the `integrate` action's estimate, or one measured baseline round
   when longer — does not fit the time left in the session
   (`rule=time_budget`) or, in FRAMEWORK_AGENT and KERNEL_AGENT, in the phase
   (`rule=phase_time_budget`).
2. Records the request on the message bus (`source: "orchestration"`).
3. Checks `shared_state.kernel_enabled`; auto-rejects with `agent_disabled` when
   `False` (that is, `--no-kernel`).
4. Takes the handler from `KERNEL_REQUEST_HANDLERS`.
5. Runs the handler inline: `result = await handler(payload, session_dir=...)`.
6. Posts a `response{source: "programmatic_handler"}` directly to the bus.
7. Appends any failure to `last_action_failures`.

The requester reads the response from its inbox on its next turn.

No PolicyGate path runs for the RESPONSE because it's written directly through
`bus.append_and_seq`, not emitted by an LLM.

## Registered request kinds

| Request kind | Handler | Entry point |
|---|---|---|
| `integrate` | `integrate_handler` | patch → re-baseline → KEEP/REVERT |
| `apply_patch` | `integrate_handler` (alias) | same as `integrate` |

PolicyGate denies any kind outside this table, including the action-name
`kernel_opt`, as `rule="request_kind"`. The table's kinds are
`AGENT_REQUESTABLE_KERNEL_REQUEST_KINDS` in
`inference_optimizer/protocol/action_surfaces.py`, which the gate reads.

`run_gemm_tuning_handler` and `run_fusion_handler` are absent from the table on
purpose: `KernelPhase` awaits them directly. Both are Coordinator-owned lanes,
and PolicyGate rejects an orchestration-issued REQUEST for either
(`COORDINATOR_OWNED_KERNEL_REQUEST_KINDS` in
`inference_optimizer/protocol/action_surfaces.py`, raised as
`rule="request_kind"`) because they run once at phase entry from a lane
budget. PolicyGate validates the REQUEST payload from orchestration
(path-sandbox) but never sees the RESPONSE.

A request whose kind maps to a catalogued action runs under that action's
lanes: `integrate` takes `server_lifecycle`, `workspace_mutation` and
`benchmark_lane`, and is answered `deferred` (not failed) while another holder,
typically the `kernel_agent` task, has them.

## KERNEL phase entry: Coordinator-direct calls

When the Coordinator enters the KERNEL phase (`phases/kernel.py::on_enter_kernel`, dispatched by `phases/machine.py::_on_phase_entered`),
it opens the kernel timeline and enqueues one `kernel_agent` task. The
dispatcher admits it under `server_lifecycle`, `workspace_mutation` and
`benchmark_lane` without joining it, so ticks keep running while it works. Its
executor, `run_agent`, calls the handlers directly in Python — not
through the REQUEST bus — and every step it runs (reprofile, GEMM tuning,
fusion, the rewrite controller, GEAK and its revalidation) is covered by those
lanes. Which calls it makes depends on the backend:

```python
# 1. GEAK branch — the SGLang/vLLM default. One whole-pipeline e2e run, then
#    the phase winds down to CYCLE_END. Nothing below this line executes.
if geak_enabled:                      # KernelPhase.geak_enabled(): kernel_optimizer == "geak"
    await self._run_geak_kernel_phase(from_phase=from_phase)
    return

# 2. Forge branch — only with KERNEL_OPT_BACKEND_ORDER=forge. Two routes into
#    one shared tail, chosen by whether GEMM tuning is due.
if not self._gemm_tuning_required_before_kernel_opt():
    await self._finish_kernel_entry()
    return
result = await run_gemm_tuning_handler({...}, session_dir=session_dir)
...                                    # handle result, post the bus response
await self._finish_kernel_entry()
```

Both routes end in `_finish_kernel_entry()`, and that is where the rest of the
phase's own work happens:

```python
async def _finish_kernel_entry(self) -> None:
    await self._maybe_reprofile_for_kernel()
    await self._maybe_run_forge_fusion_before_kernel_opt()
    handoff_dir = write_forge_handoff(...)
    await self._run_kernel_rewrite_controller(handoff_dir, attempt_dir)
```

**The rewrite controller is not downstream of GEMM tuning.** Tuning GEMM shape
tables and rewriting kernel source are unrelated jobs, so each stage in the
shared tail consults only its own switch and each skip is a return inside its
own helper rather than out of `run_agent`.
`INFERENCE_OPTIMIZER_SKIP_GEMM_TUNING=1` therefore leaves the rewrite controller
alone.

The controller runs last and unconditionally — no trace, candidate count or
source-resolution verdict gates it, because choosing operators is its job rather
than Hyperloom's. Hyperloom writes it a Markdown handoff (`workload.md`,
`serving-context.md`, `trace-evidence.md`) and `repositories.json`, runs
`python -m kernelforge.cli kernel-rewrite-controller` as a bounded subprocess,
and integrates whatever patches it publishes through
`integrate_controller_patches`.

The repositories are the trees the server imports (`served_source_trees`),
each sealed at a base commit before the controller starts
(`seal_campaign_baseline`). A served checkout is rewritten in place; an
installed package is rewritten in a worktree of the session's snapshot of it,
the history its specialists branch off. `repositories.json` names the installed
package each such snapshot is served from (`served_trees`), and the controller
creates its checkout of the snapshot under that package's name with the other
served trees linked beside it, so what a campaign imports and times by the
package's name is the checkout it edits; forge-loop's driver preflight refuses
a driver that loaded a source file of the campaign from any other copy.
Integration refuses a publication
naming any other repository and deploys a validated patch onto the served tree,
so the E2E measurement runs the patched code. Communication operators ride
this path like any other operator; a task declares its rank count and the
controller passes `--nproc-per-node` down to forge-loop.

Results are synthesized as `kernel_agent → orchestration` response messages with
`source="kernel_entry_auto"` so orchestration's inbox looks the same as if the
request had come through the bus.

The fusion lane (`_maybe_run_forge_fusion_before_kernel_opt` →
`run_fusion_handler`, integrated by `_integrate_fusion`) gates on
`_fusion_required_before_kernel_opt()`: `HYPERLOOM_SKIP_FUSION` not truthy, a
framework in `{sglang, vllm, vllm-aiter}`, a `last_profile_trace` to discover
from, and no `last_fusion` whose status is already `ok` / `complete` / `kept`
(idempotent re-entry). It is forge-only — under the default `geak` backend
`run_agent` returns before the lane is reached.

A fusion result is written to the `last_fusion` SharedState field and posted as
a `run_fusion_done` response with `source="kernel_entry_auto"`. A result that is
`kept` and `requires_e2e_validation` is handed to `integrate_handler`, which
applies the fused-kernel source patch, sets the fusion env flags on the
re-baseline server, and KEEPs only when measured e2e throughput clears the
threshold.

## Where the former Iron Rules are enforced

The seven rules from the retired `kernel_agent.md` live in executable Python:

| Former rule | Real enforcer |
|---|---|
| IR-1 submit all candidates in parallel | None in Hyperloom: #1408 moved kernel selection into KernelForge |
| IR-2 never modify source before GEAK submission | `_is_runtime_generated_kernel` gate in `request_handlers.py` |
| IR-3 integration is mandatory after every KEEP | `phases/kernel_stack.py::KernelStackPhase.drain_pending_keep_integrates` (called by `intent_router.py`) |
| IR-4 kill stale servers before restart | `_multi_node_server_lifecycle.py::restart_server_for_round` |
| IR-5 safe process management | `orchestrator/actions/executors/_subprocess_kill.py` |
| IR-6 apply patches through `apply_kernel_patch()` | `actions/executors/_kernel_agent_tool.py::_maybe_apply_kernel_patch` → `orchestrator/kernel/apply_kernel_patch.py::apply_kernel_patch` |
| IR-7 never modify GEAK config | GEAK invocation wrappers in `request_handlers.py` / `geak_runner.py` |

## Backend selection

GEAK owns the KERNEL phase by default for every framework, ATOM included, and
decides kernel strategy internally:

- **Framework default**: an unset or blank `KERNEL_OPT_BACKEND_ORDER` resolves
  to `geak`. No framework overrides it at CLI launch; ATOM's former `forge`
  fill-in is gone, because GEAK extracts candidates from ATOM's own
  `prefill`/`decode` annotation spans.
- **Read once per session**: a fresh launch reads the variable once and records
  the backend as `kernel_optimizer` in the session state
  (`cli/bootstrap.py`). Every later decision, including a resumed run, reads
  that record, so a resume keeps the backend the session started on whatever
  the variable says in the new process.
- **Bare-metal setup**: preserves nonempty choices with process env > `.env`
  precedence, but does not fill or persist a backend default. Existing `.env`
  assignments, including `KERNEL_OPT_BACKEND_ORDER=geak`, are not automatically
  migrated. To use the framework default, remove that assignment and unset the
  shell variable. `.env.template` ships the line commented out.
- **Slurm launchers**: still export `${KERNEL_OPT_BACKEND_ORDER:-geak}` into
  the job / container environment; their behavior is unchanged.
- **Explicit selection**: only an exact, case-insensitive `forge` enables
  per-kernel Forge. Other nonblank values, including `forge,geak`, retain GEAK;
  `--backends` CLI flags and payload `backends` hints do not override this
  choice.

`run_gemm_tuning_handler` runs the Forge GEMM tuner only, and only `KernelPhase`
calls it. Under `geak` the KERNEL-entry GEMM tuning never fires, because
`run_agent` hands the phase to `_run_geak_kernel_phase` and returns before
reaching it. An orchestration-issued `run_gemm_tuning` REQUEST is rejected, as
described above.

FlyDSL kernels (`source_type=flydsl`) are handled by Forge when it is enabled.

### Communication operators

Collectives are ordinary rewrite targets. The trace digest lists a collective
kernel in `kernel_candidates.json` like any other op row, in the
`Communication` category. A vendor RCCL/NCCL kernel carries
`reusable_native_kernel: false`, because the library is an opaque binary with no
rewritable source. The controller's opportunity analysis reads the other rows
like any candidate, locates their source itself, and decides whether to publish
a task for them.

What separates such a task is only its measurement harness: it declares
`world_size`, the controller forwards `--nproc-per-node` to forge-loop, and the
task preparer authors a driver that launches its own ranks, checks correctness
against the matching `torch.distributed` collective, and reduces latency and SNR
across ranks before reporting.

## Trace analysis

The `roofline` action profiles the server and hands the trace to
`trace_analyze_handler` (`orchestrator/actions/executors/trace_analyze.py`),
which digests it in process with no LLM
(`orchestrator/trace_analysis/hl_trace/digest.py`). The multi-branch `trace` tool runs
the same digest. `orchestrator/trace_analysis/` holds the trace-file reading
both analyses share, with `hl_trace/` (the digest) and `tracelens/` (the
optional TraceLens report) beneath it.

- **What it reads.** One rank trace: the first trace of the profile that holds
  GPU kernels, never a graph-capture sidecar. Beside it, the framework's
  graph-capture traces (SGLang `graph_capture_profile/`, ATOM
  `capture_traces/`). Kernels are split by the phase of the step annotation
  they fall in (SGLang `step[...]`, vLLM `execute_*`, ATOM `prefill[...]` /
  `decode[...]`); a trace with no step annotations, such as xDiT's, is one
  `whole` window, and the analysis is marked degraded. Each
  kernel is labelled with the module and host op that launched it: an eager
  kernel from its own launch, a graph replay from the capture. vLLM records no
  capture, so a replayed kernel there gets a label only when every eager launch
  of that kernel name ran under one module and host op.
- **What it writes.** `trace_digest.json` (phases with their steps, tokens and
  batch sizes; the GPU timeline of busy, idle, exposed communication and
  exposed copies; coverage; warnings; GEMM shapes), `ops.csv` (each phase's op
  table: kernel, label, module, host op, shapes, count, time, share, category,
  and a GEMM's roofline against the card's vendor peaks) and `digest.md` (an
  Executive Summary and the top of each table, for a model to read). The
  handler adds `kernel_candidates.json`, one row per op row ranked by its share
  of all stepped kernel time, and `reports/kernel_roofline*.json`. No row names
  a source file; the agent that rewrites a kernel locates its source.
- **Coverage warnings.** The digest measures the share of kernel time it could
  place in a step (`stepped`), of the graph-replayed time it could label from
  a capture or an unambiguous kernel name (`graph_labelled`), give shapes
  (`with_shapes`) and give a module (`with_module`), and warns as
  `low_<name>` when one falls below its floor (0.9, 0.9, 0.5 and 0.5). It also
  warns `no_step_annotations` when the trace marks no serving step and
  `no_graph_captures` when graph replays have no capture trace beside them.
  Each warning reaches `trace_health_warnings` under its code;
  `no_step_annotations` and `low_stepped` mark the roofline degraded.
- **Raw-trace fallback.** Every output names the raw trace it read. When the
  digest warns, or lacks what a reader needs, the model reading it
  (orchestration, a specialist or Forge) reads the raw trace itself.
- **Optional TraceLens report.** With `HYPERLOOM_TRACELENS_REPORT` on, each
  digest also starts TraceLens's analysis of the same trace in the background,
  into `tracelens/` beside the digest's files: on its `agent` route for a
  single-branch session, unless `HYPERLOOM_TRACE_ANALYSIS_ROUTE` says
  `non-llm`, so GEAK's profiler finds the `analysis.md` it reads. No Hyperloom
  decision reads the report, and its `status.json` records a timeout or
  failure without affecting the digest. See
  [Optional TraceLens report](environment-variables/env-vars-tracelens-report.md).

## Toolkit installation

Shell paths in this section follow the recommended `pip install --target .` layout.
In a source checkout, replace the `hyperloom/` prefix with `src/hyperloom/`.

The kernel tools are modules of the `hyperloom.orchestrator.trace_analysis` and
`hyperloom.orchestrator.kernel` packages; the ones that run as subprocesses are
started with `python -m <module>`. Install everything using:

```bash
export REPO_ROOT="$(pwd -P)"    # workspace holding the hyperloom package
# Pin the artifact root so the env file below has a known path. Left unset, the
# CLI picks /workspace/hyperloom when writable and session/ under $PWD otherwise.
export USER_DATA_PATH="${USER_DATA_PATH:-$REPO_ROOT/session}"
bash "$REPO_ROOT/hyperloom/inference_optimizer/assets/install.sh"
```

`install.sh` is idempotent. It sets up GEAK and writes the
env file. Optimizer preflight loads that file in process; do not source it over
the launching shell's selections. Re-run installation after a venv rebuild or
when the prepared runtime is no longer valid.

Required env vars:

| Variable | Set by | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | operator | Anthropic-side key; GEAK runs Claude Code |
| `ANTHROPIC_BASE_URL` | operator | Anthropic-side endpoint (point it at your gateway) |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | operator | OpenAI-side key and endpoint; with only this side configured, Forge runs on Codex and GEAK cannot start. The DeepSeek Harness (`INFERENCE_OPTIMIZER_AGENT_BACKEND=deepseek`) authenticates on this side too |
| `INFERENCE_OPTIMIZER_AGENT_BACKEND` | operator | `claude`, `codex` or `deepseek`: the agent CLI orchestration, specialists and Forge run on, instead of the credential-ranked choice. Quantization honours only `deepseek`. With `deepseek`, specialists run on the `dsh` CLI with `DSH_PERMISSION_MODE=danger-full-access` |
| `KERNEL_OPT_BACKEND_ORDER` | Unset/blank resolves to `geak` for every framework, ATOM included; the CLI fills in nothing. Bare-metal setup only persists nonempty choices; Slurm launchers still export `${KERNEL_OPT_BACKEND_ORDER:-geak}` | Exact, case-insensitive `forge` enables per-kernel Forge; existing `.env` choices are retained |

Forge needs no path variable. It ships inside the Hyperloom wheel, so the
`FORGE_PATH` that used to be required here is removed and nothing reads it. The
optional dev override is `KERNELFORGE_PROJECT_ROOT` (a writable root whose
resource subtrees take precedence over the packaged copies); see
[environment variables](environment-variables.md).

Fusion lane:

| Variable | Purpose |
|---|---|
| `HYPERLOOM_SKIP_FUSION` | Truthy disables the fusion lane before any other gate is evaluated |
| `FORGE_FUSION_TIMEOUT` | Wrapper timeout in seconds; unset, the fusion lane's share of the phase, else 7200 (2h) |
| `FORGE_FUSION_MAX_TURNS` | Agent turn cap for one fusion run (default 100) |

## Artifact layout

All kernel tool output lands under
`$SESSION_DIR/kernel-agent/runs/<session_id>/`:

```
runs/<session_id>/
  optimization_attempts.jsonl
  prompts/<attempt_id>.md
  optimized/<attempt_id>_stdout.log
  verification/<kernel_id>.json
  results/<kernel_id>.json
  logs/<tool>/<run_id>.log
  status/<tool>/<run_id>.json
```

A trace analysis writes under the workspace of the roofline that ran it
(`$SESSION_DIR` unless the run names another):

```
kernel-agent/runs/trace_digest/<timestamp>_<id>/
  digest.md
  ops.csv
  trace_digest.json
  kernel_candidates.json
  kernel_shares.csv             # only when the graded wave's shares are not degraded
reports/kernel_roofline*.json
```

Cross-task GEAK artifacts keyed by `kernel_id` live at
`$USER_DATA_PATH/kernel-agent-workspace/<kernel_id>/`.

### Per-attempt stdout file naming

GEAK and Forge attempt logs land under `runs/<session_id>/optimized/` as
`<attempt_id>_stdout.log` (conversation / subprocess stdout). A dry-run may
instead write `<attempt_id>_optimized<source_suffix>` as a placeholder.

**Backward compatibility**: Prior to 2026-05 the real-backend file shared the
`<attempt_id>_optimized<suffix>` name and contained subprocess stdout. The breakdown
collector uses `glob("<attempt_id>*")` so it discovers both naming schemes
transparently.

## Multi-node mode

When `--nodes >= 2`, the optimization sandbox has no GPU. Handlers adapt:

- **Applying patches**: `apply_kernel_patch.py` detects multi-node and fans the
  patch to every pod using `python3 -m hyperloom multi-node apply-patch`.
  Revert uses `manifest.multinode.host_backup_map` to hit the same pods.
- **Integration**: `integrate_handler` forces a full server restart after a
  successful apply so the re-baseline measures the patched modules.
- **Resuming a run**: once the resume pass has put the kept source layers back
  on the sandbox's tree, `restore_kept_patches_on_pods` sends every file a kept
  (finalized) kernel patch changed, as the sandbox holds it, to every pod,
  before the first measurement; the resume halts with
  `patch_recovery_incomplete` if a file cannot be restored. A cluster without
  server control (benchmark-only) is left as it is, since no restart would
  load the files. Pods recreated mid-run are not re-patched.
