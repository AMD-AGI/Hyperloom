---
myst:
    html_meta:
        "description": "Knowledge base variables for Hyperloom: Recipe backend mode, local and remote KB roots, KB Store endpoint and token, and remote-mode draft and warm-start handoffs."
        "keywords": "Hyperloom, environment variables, knowledge base, KB_STORE_URL, KB_STORE_TOKEN, KNOWLEDGE_STORE_MODE, KNOWLEDGE_LOCAL_ROOT, recipe KB"
---
# Hyperloom knowledge base

The following variables configure the knowledge base components.

| Variable                              | Default                | Description                                                                                                                          |
|---------------------------------------|------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `KNOWLEDGE_STORE_MODE`                | `local`                | Exclusive Recipe backend: `local` or `remote`. Ambient KB Store or GBrain credentials do not select remote mode. |
| `KNOWLEDGE_LOCAL_ROOT`                | `$USER_DATA_PATH/knowledge`, otherwise `${XDG_CACHE_HOME:-~/.cache}/hyperloom/knowledge` | Local Recipe/KG root. It is not used for Recipe data in remote mode. |
| `KB_STORE_URL`                        | Local Recipe mode: `https://global.primus-safe.amd.com/knowledge-base`; remote mode: unset | Unified KB Service endpoint. Local Recipe mode uses the default only for co-hosted PR Monitor access; IR-3 disables PR Monitor without disabling local Recipe storage when the endpoint is unreachable. Remote Recipe mode requires an explicit value, selects the current Recipe View, replays its Config, Patch, and Kernel columns, then writes one final session at CLOSE. PR Monitor is available at `${KB_STORE_URL}/pr-monitor/v1` (REST/IR-3/Framework/KernelForge) and `${KB_STORE_URL}/pr-monitor/mcp/` (specialist MCP). |
| `KB_STORE_TOKEN`                      | Unset                  | KB Store bearer token. Required when `KNOWLEDGE_STORE_MODE=remote`; transport failures during the final write are non-fatal. |
| `KB_DRAFT_DIR`                        | Runtime-generated      | Internal remote-mode handoff where each Recipe column (`config`, `patch`, `kernel`) stages its knowledge and files before CLOSE merges them. Hyperloom creates and exports it; operators must not set it. A Recipe cannot be built without it. |
| `KB_WARM_START_DIR`                   | Runtime-generated      | Internal remote-mode handoff pointing agents at the downloaded `recipe.json + files/` selected Recipe View. Hyperloom creates and exports it; operators must not set it. |

`hyperloom-multibranch` does not read `KNOWLEDGE_STORE_MODE`. A multi-branch session on this machine uses the KB Store
when both `KB_STORE_URL` and `KB_STORE_TOKEN` are set, refuses to start when only one is, and otherwise reads and writes
its local Recipe KB in the `multibranch` sub-directory of `KNOWLEDGE_LOCAL_ROOT`. A hosted
multi-branch session without both variables has no Recipe KB. The multi-branch local Recipe KB holds the KB Store's
record shape (sessions, files, one champion per scope) and is not the optimizer's local store; see
[Run multi-branch sessions](../../how-to/run-multibranch.md#local-recipe-kb).
