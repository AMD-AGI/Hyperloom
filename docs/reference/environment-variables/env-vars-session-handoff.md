---
myst:
    html_meta:
        "description": "Session and observability hand-off variables for Hyperloom: Claw session and user IDs, and gateway attribution for per-call spend reconciliation."
        "keywords": "Hyperloom, environment variables, session, HYPERLOOM_LLM_ATTRIBUTION, CLAW_SESSION_ID, observability, LiteLLM"
---
# Hyperloom session and observability

These are read by `src/hyperloom/inference_optimizer/session/manifest.py` and the `src/hyperloom/inference_optimizer/breakdown/collectors/`
package to populate `session_breakdown.json` for downstream consumers.

| Variable          | Description                                                                                |
|-------------------|--------------------------------------------------------------------------------------------|
| `CLAW_SESSION_ID` | Hosted SaFE / Claw session id, written to `session.claw_session_id` in `session_breakdown.json`. A multi-branch session also records it at start as the top-level `claw_session_id` of `MB-manifest.json` (`null` when unset); the id follows the leg that runs: each `run --resume` or `final-only` given an id records it there and in the breakdown, and a leg given none keeps the recorded one. Set by the Primus-Claw sandbox; unset for local runs. |
| `SANDBOX_USER_ID` | Hosted SaFE / Claw user id, written to `session.sandbox_user_id`. Set by Primus-Claw; unset for local runs.                                            |
| `HYPERLOOM_LLM_ATTRIBUTION` | Names the gateway whose attribution headers every LLM call should carry (default unset, emitting none). See details below. |
| `HYPERLOOM_BREAKDOWN_TRACE` | Debugging aid (default off): truthy logs every Session Breakdown recorder write, with its call site, at the `TRACE` level. |

## Trace ledgers — security

* **Sensitive data surface**: `conversations.jsonl` carries full
  prompt/response text. `redact_secret_values`
  scrubs common token shapes (Bearer, `sk-`/`pk-`, GitHub tokens, some
  `KEY=value`) but is not a complete data loss prevention (DLP) filter — bare keys without a
  recognizable prefix (for example, raw AWS `AKIA…`) can slip through. If a session might
  contain customer code or secrets, define an explicit retention + access-control
  policy for the session directory.

## Gateway attribution (`HYPERLOOM_LLM_ATTRIBUTION`)

The per-call ledger (`reports/trace/llm_calls.jsonl`) is Hyperloom's own account
of its spend, assembled from calls that report themselves. The gateway keeps a second account,
from the calls it actually metered, and the two disagree whenever a component
spends without a ledger producer. This variable makes the gateway's account
readable along the same axes, by tagging every outbound call with who made it.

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
| `component` | The producer, e.g. `orchestration`, `kernel`, `specialist`. |
| `phase` | The phase the run had reached. |
| `type` | The action executing inside that phase, e.g. `kernel_opt`. |
| `operation` | What the individual call was for, e.g. `generate_candidate`. |

For LiteLLM these arrive as `x-litellm-tags` (a comma-separated list landing in
the `request_tags` column of `LiteLLM_SpendLogs`) and `x-litellm-trace-id` (the
session id, which sets the `session_id` column and propagates to nested calls).
A spend report can then be grouped by component or phase, or reconciled against
the call ledger for one session.

Fields with per-call cardinality (a task or kernel id) are deliberately not in
the tag list: one tag per task would give the rollup as many buckets as there
are tasks. Supporting another gateway means adding a preset in
`src/hyperloom_common/llm/llm_attribution.py`, not setting a different string here.
