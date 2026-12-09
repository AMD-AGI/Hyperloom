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
  `HYPERLOOM_HOST_PROBE_DIR`, `HYPERLOOM_HOST_PROBE_ROOTS`: internal handoff to the host-stall
  evidence probe, armed by the profile leg that collects the evidence. The deep
  tier inflates host time by design, so setting it by hand distorts any trace
  collected alongside it.

Hyperloom also sets these for a process it starts (a KernelForge worker or rewrite driver, a multi-node host script,
the multi-branch remote sandbox's launch script, a repro case, the measurement runner and its server, a session's
agents and tools, the InferaSim workload template, a Slurm job script), which reads them back:
`FORGE_AITER_CACHE_{OWNER_PID,ROOT}`, `FORGE_{CAMPAIGN,SESSION}_OWNER`, `FORGE_FUSION_FRAMEWORK_ROOT`,
`FORGE_NPROC_PER_NODE`, `FORGE_NUMERICAL_REQUEST`,
`KERNELFORGE_REWRITE_{BUILDER_SYMBOL,CANDIDATE_KERNEL,LOGICAL_OP,SOURCE_KERNEL}`,
`HL_{ACTION,IB_DEVICE,LAUNCH_MODE,LAUNCH_PATH,NEEDLE,PIDFILE}`, `HL_{COMMAND,PATH_PREFIX,PYTHONPATH,ROOT,UMASK}`,
`HL_{BASE_URL,MODEL}`, `HYPERLOOM_{IN,OUT,SCRATCH}_DIR`, `HYPERLOOM_BOOTSTRAP_{STARTED,ENDED}_UNIX`,
`HYPERLOOM_SANDBOX_ROOT`, `HYPERLOOM_SIGNING_KEY_FILE`, `HYPERLOOM_AITER_MERGE_DIR`, `HYPERLOOM_BUILD_{GFX,PYTHON}`,
`HYPERLOOM_BENCHMARK_CONFIG` (from `--benchmark-config`), `HYPERLOOM_RESOLVED_FRAMEWORK{,_PYTHON}`,
`HYPERLOOM_SETUP_ENV_AUTHORITATIVE`, `HYPERLOOM_CLIENT_TOKENIZER_MODE`, `HYPERLOOM_CLAUDE_TURN_ID`,
`HYPERLOOM_REAP_MARK`, `HYPERLOOM_SPECIALIST_MCP_TOKEN`, `INFERENCE_SUITE_CLIENT_ROOT`, `AGENTX_PHASE_WAIT_TIMEOUT_S`
(held to the benchmark cap), `INFERASIM_{MODEL,TP,PP,EP}`, `HL_CONF_DIR`, `HYPERLOOM_SOURCE_{DIR,REF}`.

If you find one of these in a log message, treat it as diagnostic
detail rather than something you should tune.
