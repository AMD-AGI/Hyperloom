---
myst:
    html_meta:
        "description": "Session and observability hand-off variables for Hyperloom: the Claw session ID, and gateway attribution for per-call spend reconciliation."
        "keywords": "Hyperloom, environment variables, session, HYPERLOOM_LLM_ATTRIBUTION, CLAW_SESSION_ID, HYPERLOOM_NODES, observability, LiteLLM"
---
# Hyperloom session and observability

These variables tie a session's records to the hosted platform and to the LLM
gateway's account of its spend, and name the other nodes a session is given.

| Variable          | Description                                                                                |
|-------------------|--------------------------------------------------------------------------------------------|
| `CLAW_SESSION_ID` | Hosted SaFE / Claw session id, written to `session.claw_session_id` in `session_breakdown.json`. A session also records it at start as the top-level `claw_session_id` of `MB-manifest.json` (`null` when unset); the id follows the leg that runs: each `run --resume` or `final-only` given an id records it there and in the breakdown, and a leg given none keeps the recorded one. Set by the Primus-Claw sandbox; unset for local runs. |
| `HYPERLOOM_LLM_ATTRIBUTION` | Names the gateway whose attribution headers every LLM call should carry (default unset, emitting none). See details below. |
| `HYPERLOOM_NODES` | The path of a JSON file that names the other nodes a session is given (default unset: the session runs on one node), each with its `name`, its `cards` and the `launch` words that run a command in the session's container there. Read each time a session starts or is resumed; the branch of an `--autonomous-agent` may then run on one of those nodes. For a session whose tests run on this machine's cards. See [A session on several nodes](../../how-to/run-multibranch.md#a-session-on-several-nodes). |

## Gateway attribution (`HYPERLOOM_LLM_ATTRIBUTION`)

The gateway keeps an account of the calls it metered. This variable makes that
account readable by who made each call, by tagging every outbound call.

Set it to the name of the gateway in front of the deployment; `litellm` is the
only preset today. Leave it unset (the default) and nothing is emitted.

```bash
export HYPERLOOM_LLM_ATTRIBUTION=litellm
```

Each call then carries, on headers that gateway understands:

| Field | Value |
|-------|-------|
| `application` | Always `hyperloom`, to separate this product's spend on a shared gateway. |
| `session` | `CLAW_SESSION_ID`, the same id `session_breakdown.json` records — this is what joins the two accounts. |
| `component` | The producer, e.g. `hyperloom` (the session's judge and patch resolver calls), `quantization`. |
| `operation` | What the individual call was for, e.g. `judge`, `patch_resolve`, `quantize_attempt`. |

For LiteLLM these arrive as `x-litellm-tags` (a comma-separated list landing in
the `request_tags` column of `LiteLLM_SpendLogs`) and `x-litellm-trace-id` (the
session id, which sets the `session_id` column and propagates to nested calls).
A spend report can then be grouped by component, or by session.

Fields with per-call cardinality (a task or kernel id) are deliberately not in
the tag list: one tag per task would give the rollup as many buckets as there
are tasks. Supporting another gateway means adding a preset in
`hyperloom/libs/hyperloom_common/llm/llm_attribution.py`, not setting a different string here.
