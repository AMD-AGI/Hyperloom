---
myst:
    html_meta:
        "description": "Session and observability hand-off variables for Hyperloom: the Claw session ID, and gateway attribution for per-call spend reconciliation."
        "keywords": "Hyperloom, environment variables, session, HYPERLOOM_LLM_ATTRIBUTION, CLAW_SESSION_ID, HYPERLOOM_LEG_UNTIL, HYPERLOOM_LEG, HYPERLOOM_LEG_BEFORE, HYPERLOOM_NODES, observability, LiteLLM"
---
# Hyperloom session and observability

These variables tie a session's records to the hosted platform and to the LLM
gateway's account of its spend, and tell a session that runs as a chain of jobs
when the job it runs in is over, what that job is called, and which other nodes
it is given.

| Variable          | Description                                                                                |
|-------------------|--------------------------------------------------------------------------------------------|
| `CLAW_SESSION_ID` | Hosted SaFE / Claw session id, written to `session.claw_session_id` in `session_breakdown.json`. A multi-branch session also records it at start as the top-level `claw_session_id` of `MB-manifest.json` (`null` when unset); the id follows the leg that runs: each `run --resume` or `final-only` given an id records it there and in the breakdown, and a leg given none keeps the recorded one. Set by the Primus-Claw sandbox; unset for local runs. |
| `HYPERLOOM_LLM_ATTRIBUTION` | Names the gateway whose attribution headers every LLM call should carry (default unset, emitting none). See details below. |
| `HYPERLOOM_LEG_UNTIL` | The Unix seconds at which the leg a session runs in is over (default unset: the session runs with no legs). One CLOSE grace before that time the session hands itself over and exits 75, to be carried on by `hyperloom run --resume` in the next job. A value that is no time is a usage error (exit 2); a hosted run ignores it. See [A session across several legs](../../how-to/run-multibranch.md#a-session-across-several-legs). |
| `HYPERLOOM_LEG` | The name of the leg this process runs in, chosen by what starts the legs (a scheduler's job id, for example): letters, digits, dots, dashes and underscores, starting with a letter or a digit. A named leg writes its name into the session's lock file `MB-final-only.lock`, and a named first leg holds that lock while it runs. For a session run as a chain of jobs on this machine's cards, not for a hosted run. |
| `HYPERLOOM_LEG_BEFORE` | The name of the leg before this one; the first leg sets none. A leg that names the leg a killed leg ran as takes over the lock that leg left; without it, the leg is refused as any run over a held session (exit 3). |
| `HYPERLOOM_NODES` | The path of a JSON file that names the other nodes a leg of a session is given (default unset: the leg runs on one node), each with its `name`, its `cards` and the `launch` words that run a command in the session's container there. Read each time a session starts or is carried on; the branch of an `--autonomous-agent` may then run on one of those nodes. For a session whose tests run on this machine's cards. See [A session on several nodes](../../how-to/run-multibranch.md#a-session-on-several-nodes). |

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
| `component` | The producer, e.g. `hyperloom` (the session's judge and authoring calls), `quantization`, `notebook-studies`, `experience_kb`. |
| `operation` | What the individual call was for, e.g. `judge`, `rsi_authoring`, `quantize_attempt`. |

For LiteLLM these arrive as `x-litellm-tags` (a comma-separated list landing in
the `request_tags` column of `LiteLLM_SpendLogs`) and `x-litellm-trace-id` (the
session id, which sets the `session_id` column and propagates to nested calls).
A spend report can then be grouped by component, or by session.

Fields with per-call cardinality (a task or kernel id) are deliberately not in
the tag list: one tag per task would give the rollup as many buckets as there
are tasks. Supporting another gateway means adding a preset in
`src/hyperloom_common/llm/llm_attribution.py`, not setting a different string here.
