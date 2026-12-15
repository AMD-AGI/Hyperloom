---
myst:
    html_meta:
        "description": "Variables intentionally not exposed in Hyperloom: internal-only environment variables that Hyperloom sets for the processes it starts, and that should not be set by hand."
        "keywords": "Hyperloom, environment variables, internal variables, handoff, not exposed, diagnostic"
---
# Hyperloom Variables intentionally not exposed

Hyperloom sets these for a process it starts (a KernelForge worker or rewrite driver,
the multi-branch remote sandbox's launch script, a repro case, the measurement runner and its server, a session's
agents and tools), which reads them back. Do not set them by hand:
`FORGE_AITER_CACHE_{OWNER_PID,ROOT}`, `FORGE_{CAMPAIGN,SESSION}_OWNER`, `FORGE_FUSION_FRAMEWORK_ROOT`,
`FORGE_NPROC_PER_NODE`, `FORGE_NUMERICAL_REQUEST`,
`KERNELFORGE_REWRITE_{BUILDER_SYMBOL,CANDIDATE_KERNEL,LOGICAL_OP,SOURCE_KERNEL}`,
`HL_{COMMAND,PATH_PREFIX,PYTHONPATH,ROOT,UMASK}`,
`HL_{BASE_URL,MODEL}`, `HYPERLOOM_{IN,OUT,SCRATCH}_DIR`, `HYPERLOOM_BOOTSTRAP_{STARTED,ENDED}_UNIX`,
`HYPERLOOM_SANDBOX_ROOT`, `HYPERLOOM_SIGNING_KEY_FILE`, `HYPERLOOM_AITER_MERGE_DIR`, `HYPERLOOM_BUILD_{GFX,PYTHON}`,
`HYPERLOOM_BENCHMARK_CONFIG` (from `--benchmark-config`), `HYPERLOOM_RESOLVED_FRAMEWORK{,_PYTHON}`,
`HYPERLOOM_SETUP_ENV_AUTHORITATIVE`, `HYPERLOOM_CLIENT_TOKENIZER_MODE`,
`HYPERLOOM_REAP_MARK`, `HYPERLOOM_SPECIALIST_MCP_TOKEN`, `AGENTX_PHASE_WAIT_TIMEOUT_S`
(held to the benchmark cap).

If you find one of these in a log message, treat it as diagnostic
detail rather than something you should tune.
