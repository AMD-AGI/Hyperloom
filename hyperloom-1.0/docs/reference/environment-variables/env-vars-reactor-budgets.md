---
myst:
    html_meta:
        "description": "Reactor budget variables for Hyperloom: total wall-clock limit per reactor stage, Claude Agent SDK turn and idle timeouts, Codex turn timeout, DeepSeek Harness turn timeout, and transient-failure retry backoff."
        "keywords": "Hyperloom, environment variables, reactor budgets, INFERENCE_OPTIMIZER_REACTOR_TURN_TIMEOUT_SEC, INFERENCE_OPTIMIZER_CLAUDE_TURN_TIMEOUT_SEC, INFERENCE_OPTIMIZER_CLAUDE_CALL_TIMEOUT_SEC, INFERENCE_OPTIMIZER_CODEX_CALL_TIMEOUT_SEC, INFERENCE_OPTIMIZER_DEEPSEEK_CALL_TIMEOUT_SEC, INFERENCE_OPTIMIZER_LLM_RETRY_ATTEMPTS"
---
# Hyperloom Reactor budgets

| Variable | Default | Description |
|---|---|---|
| `INFERENCE_OPTIMIZER_REACTOR_TURN_TIMEOUT_SEC` | `1800` | Total wall-clock limit for each reactor stage, including backend startup, streamed output, retries, backoff, and cleanup. This is independent of backend `*_CALL_TIMEOUT_SEC` settings: for streamed Claude turns those settings bound idle time between SDK messages, and activity resets that idle timer. Reaching this total limit cancels the stage and records a crash; a shorter remaining session bound still ends the stage without recording a crash. A malformed value raises `EnvValueError`; a non-positive or non-finite value falls back to the default. |
| `INFERENCE_OPTIMIZER_CLAUDE_TURN_TIMEOUT_SEC` | `1500` | Total wall-clock limit for one Claude Agent SDK call made by the orchestration backend (reactor turns, including the CYCLE_END cycle-directive handoff), covering every retry and the backoff between them; tearing the CLI down afterwards adds at most 30 s. Unlike the idle bound of `INFERENCE_OPTIMIZER_CLAUDE_CALL_TIMEOUT_SEC`, the CLI's own API-retry messages do not extend it. Past it the call is cancelled, the CLI and every process it started are killed, and the turn fails as a backend error the loop retries on its next tick. A value that is not a positive finite number raises `EnvValueError` at start-up. |
| `INFERENCE_OPTIMIZER_DEEPSEEK_CALL_TIMEOUT_SEC` | `300` | Wall-clock limit for one DeepSeek Harness turn made by the orchestration backend. Past it the harness runtime is closed and the next turn starts a new runtime and a new conversation. A value that is not a positive finite number raises `EnvValueError` at start-up. |
| `INFERENCE_OPTIMIZER_CLAUDE_CALL_TIMEOUT_SEC` | `120` | Idle limit for one Claude Agent SDK call made by the orchestration backend: the longest gap allowed between two streamed SDK messages. Past it the attempt is aborted and retried under the `INFERENCE_OPTIMIZER_LLM_RETRY_*` policy, each retry with twice the idle limit of the attempt before it. A value that is not a positive finite number raises `EnvValueError` at start-up. |
| `INFERENCE_OPTIMIZER_CODEX_CALL_TIMEOUT_SEC` | `300` | Wall-clock limit for one Codex turn made by the orchestration backend. Past it the turn fails as a backend error and is not retried within the call. A value that is not a positive finite number raises `EnvValueError` at start-up. |
| `INFERENCE_OPTIMIZER_LLM_RETRY_ATTEMPTS` | `3` | Attempts the orchestration backend (Claude, Codex or DeepSeek) makes for one call that fails transiently, the first included. The value is truncated to a whole number, and `0` means one attempt. A value that is not a non-negative finite number raises `EnvValueError` at start-up; the same holds for the four `INFERENCE_OPTIMIZER_LLM_RETRY_*` variables below. |
| `INFERENCE_OPTIMIZER_LLM_RETRY_BASE_S` | `1.0` | Delay in seconds before the first retry. |
| `INFERENCE_OPTIMIZER_LLM_RETRY_MULT` | `2.0` | Factor the delay grows by with each further retry. |
| `INFERENCE_OPTIMIZER_LLM_RETRY_MAX_S` | `30.0` | Ceiling in seconds of the delay between two attempts, before jitter. |
| `INFERENCE_OPTIMIZER_LLM_RETRY_JITTER_S` | `0.5` | Upper bound in seconds of the random extra delay added before each retry; `0` adds none. |
