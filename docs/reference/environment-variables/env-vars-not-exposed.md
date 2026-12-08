---
myst:
    html_meta:
        "description": "Variables intentionally not exposed in Hyperloom: internal-only environment variables, such as host-stall probe and process handoffs, that should not be set by hand."
        "keywords": "Hyperloom, environment variables, internal variables, handoff, HYPERLOOM_HOST_PROBE, not exposed, diagnostic"
---
# Hyperloom Variables intentionally not exposed

These are read by `os.environ` somewhere in the codebase but are
internal-only — do not set them by hand:

* `HYPERLOOM_HOST_PROBE`, `HYPERLOOM_HOST_PROBE_DEEP`,
  `HYPERLOOM_HOST_PROBE_DIR`, `HYPERLOOM_HOST_PROBE_ROOTS` (and the
  `..._MAX_SITES` / `..._ARG_SAMPLES` caps): internal handoff to the host-stall
  evidence probe, armed by the profile leg that collects the evidence. The deep
  tier inflates host time by design, so setting it by hand distorts any trace
  collected alongside it.

Hyperloom also sets these for a process it starts, which reads them back:

* KernelForge: `FORGE_AITER_CACHE_OWNER_PID`, `FORGE_AITER_CACHE_ROOT`,
  `FORGE_CAMPAIGN_OWNER`, `FORGE_SESSION_OWNER`,
  `FORGE_FUSION_FRAMEWORK_ROOT`, `FORGE_NPROC_PER_NODE`,
  `FORGE_NUMERICAL_REQUEST`, `KERNELFORGE_REWRITE_BUILDER_SYMBOL`,
  `KERNELFORGE_REWRITE_CANDIDATE_KERNEL`, `KERNELFORGE_REWRITE_LOGICAL_OP`,
  `KERNELFORGE_REWRITE_SOURCE_KERNEL`: set by the forge loop for its
  workers, harnesses and rewrite drivers.
* Multi-node serving: `HL_ACTION`, `HL_IB_DEVICE`, `HL_LAUNCH_MODE`,
  `HL_LAUNCH_PATH`, `HL_NEEDLE`, `HL_PIDFILE`: set by the launcher for the
  script it runs on each host.
* Multi-branch remote sandbox: `HL_COMMAND`, `HL_PATH_PREFIX`,
  `HL_PYTHONPATH`, `HL_ROOT`, `HL_UMASK`: set for the sandbox's launch
  script, which unsets them before it runs the command.
* Repro cases: `HL_BASE_URL`, `HL_MODEL`: the server a case script runs
  against.
* Measurement runner: `HYPERLOOM_IN_DIR`, `HYPERLOOM_OUT_DIR`,
  `HYPERLOOM_SCRATCH_DIR` (set by the sandbox template that starts the
  runner), `HYPERLOOM_BOOTSTRAP_STARTED_UNIX`,
  `HYPERLOOM_BOOTSTRAP_ENDED_UNIX`, `HYPERLOOM_SANDBOX_ROOT`,
  `HYPERLOOM_SIGNING_KEY_FILE`, `HYPERLOOM_AITER_MERGE_DIR`,
  `HYPERLOOM_BUILD_GFX`, `HYPERLOOM_BUILD_PYTHON` (written to `build.env`):
  set by the sandbox, the bootstrap script or the application for the
  runner and its server.
* Sessions and agents: `HYPERLOOM_BENCHMARK_CONFIG` (from
  `--benchmark-config`), `HYPERLOOM_RESOLVED_FRAMEWORK`,
  `HYPERLOOM_RESOLVED_FRAMEWORK_PYTHON`, `HYPERLOOM_SETUP_ENV_AUTHORITATIVE`,
  `HYPERLOOM_CLIENT_TOKENIZER_MODE`, `HYPERLOOM_CLAUDE_TURN_ID`,
  `HYPERLOOM_REAP_MARK`, `HYPERLOOM_SPECIALIST_MCP_TOKEN`,
  `INFERENCE_SUITE_CLIENT_ROOT`, `AGENTX_PHASE_WAIT_TIMEOUT_S` (held to the
  benchmark cap for the AgentX client): set by the CLI or orchestrator for
  the processes it starts.
* InferaSim: `INFERASIM_MODEL`, `INFERASIM_TP`, `INFERASIM_PP`,
  `INFERASIM_EP`: set by the InferaSim bridge for the bundled workload
  template.
* Slurm: `HL_CONF_DIR`, `HYPERLOOM_SOURCE_DIR`, `HYPERLOOM_SOURCE_REF`: set
  by `submit.sh` or the launcher that submits the job, for the job script.

If you find one of these in a log message, treat it as diagnostic
detail rather than something you should tune.
