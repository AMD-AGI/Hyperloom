---
myst:
    html_meta:
        "description": "Variables intentionally not exposed in Hyperloom: internal-only environment variables that Hyperloom sets for the processes it starts, and that should not be set by hand."
        "keywords": "Hyperloom, environment variables, internal variables, handoff, not exposed, diagnostic, HYPERLOOM_GPU_CARD, INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR"
---
# Hyperloom Variables intentionally not exposed

Hyperloom sets these for a process it starts (a KernelForge worker or rewrite driver,
the remote sandbox's launch script, a repro case, the measurement runner and its server, a session's
agents and tools), which reads them back. Do not set them by hand:
`FORGE_AITER_CACHE_{OWNER_PID,ROOT}`, `FORGE_{CAMPAIGN,SESSION}_OWNER`, `FORGE_FUSION_FRAMEWORK_ROOT`,
`FORGE_NPROC_PER_NODE`, `FORGE_NUMERICAL_REQUEST`,
`KERNELFORGE_REWRITE_{BUILDER_SYMBOL,CANDIDATE_KERNEL,LOGICAL_OP,SOURCE_KERNEL}`,
`HL_{COMMAND,PATH_PREFIX,PYTHONPATH,ROOT,UMASK}`,
`HL_{BASE_URL,MODEL}`, `HYPERLOOM_{IN,OUT,SCRATCH}_DIR`, `HYPERLOOM_BOOTSTRAP_{STARTED,ENDED}_UNIX`,
`HYPERLOOM_SANDBOX_ROOT`, `HYPERLOOM_SIGNING_KEY_FILE`, `HYPERLOOM_AITER_MERGE_DIR`, `HYPERLOOM_BUILD_{GFX,PYTHON}`,
`HYPERLOOM_BENCHMARK_CONFIG` (set by the session for an AgentX workload), `HYPERLOOM_RESOLVED_FRAMEWORK{,_PYTHON}`,
`HYPERLOOM_SETUP_ENV_AUTHORITATIVE`, `HYPERLOOM_CLIENT_TOKENIZER_MODE`,
`HYPERLOOM_REAP_MARK`, `HYPERLOOM_SPECIALIST_MCP_TOKEN`, `HYPERLOOM_AGENT_PROCESS`, `HYPERLOOM_USER_TREE`,
`HYPERLOOM_ROCR_AUTOFILL`, `HYPERLOOM_RUN_PHASE`, `HYPERLOOM_VLLM_IMAGE_SOURCE` (set by `install.sh`), `DSH_HOME`,
`DSH_SYSTEM_PROMPT`, `AGENTX_PHASE_WAIT_TIMEOUT_S` (held to the benchmark cap).

Three of them carry state a session or its measurement backend owns:

* `INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR`: the session directory a test's rounds read. The measurement backend
  sets it for each test to a fresh directory holding only that test's base launch and server pins, and session-path
  resolution prefers it over `USER_DATA_PATH`.
* `HYPERLOOM_GPU_CARD`: the card the session read, as JSON (`name`, `device_id`, `gfx`, `compute_units`,
  `memory_mib`, `memory_bandwidth_gbps`, `engine_clock_mhz`). Every process the session starts on its own host reads
  the card from it instead of probing the GPU again; each start and resume overwrites or clears it. See
  [GPU card](env-vars-gpu-card.md).
* `HYPERLOOM_FRAMEWORK_PYTHON`: a point's `benchmark.envs` key naming the interpreter that launches the server of a
  from-source build, set from a runtime override's `runtime_python_exe`. The measurement runner starts the server
  with it.

If you find one of these in a log message, treat it as diagnostic
detail rather than something you should tune.
