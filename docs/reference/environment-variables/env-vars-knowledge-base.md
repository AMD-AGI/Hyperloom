---
myst:
    html_meta:
        "description": "Knowledge base variables for Hyperloom: KernelForge's knowledge store mode, the local knowledge root, and the KB Store endpoint and token the session's Recipe KB and PR Monitor use."
        "keywords": "Hyperloom, environment variables, knowledge base, KB_STORE_URL, KB_STORE_TOKEN, KNOWLEDGE_STORE_MODE, KNOWLEDGE_LOCAL_ROOT, recipe KB"
---
# Hyperloom knowledge base

The following variables configure the session's Recipe KB, KernelForge's knowledge store and PR Monitor.

| Variable                              | Default                | Description                                                                                                                          |
|---------------------------------------|------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `KNOWLEDGE_STORE_MODE`                | `local`                | KernelForge's knowledge store: `local` keeps it under `KNOWLEDGE_LOCAL_ROOT`; `remote` uses the KB Store at `KB_STORE_URL` and refuses to start without both `KB_STORE_URL` and `KB_STORE_TOKEN`. Any other value is refused. Ambient KB Store or GBrain credentials do not select remote mode. It also decides PR Monitor's default endpoint (see `KB_STORE_URL`). A session does not read it. See [KernelForge experience store](../../components/kernelforge/reference/experience-store.md). |
| `KNOWLEDGE_LOCAL_ROOT`                | `$USER_DATA_PATH/knowledge`, otherwise `${XDG_CACHE_HOME:-~/.cache}/hyperloom/knowledge` | Local knowledge root: KernelForge's local knowledge store, and the session's local Recipe KB in its `multibranch` sub-directory. |
| `KB_STORE_URL`                        | Unset; PR Monitor in local mode: `https://global.primus-safe.amd.com/knowledge-base` | KB Store endpoint. With `KB_STORE_TOKEN` it holds the session's Recipe KB, and KernelForge's knowledge store in remote mode. KernelForge reaches PR Monitor at `${KB_STORE_URL}/pr-monitor`; when the variable is unset in local mode, it uses the default endpoint. |
| `KB_STORE_TOKEN`                      | Unset                  | KB Store bearer token. Required together with `KB_STORE_URL` for the session's KB Store Recipe KB and for `KNOWLEDGE_STORE_MODE=remote`. |

A session on this machine uses the KB Store as its Recipe KB
when both `KB_STORE_URL` and `KB_STORE_TOKEN` are set, refuses to start when only one is, and otherwise reads and writes
its local Recipe KB in the `multibranch` sub-directory of `KNOWLEDGE_LOCAL_ROOT`. A hosted
session without both variables has no Recipe KB. The local Recipe KB holds the KB Store's
record shape (sessions, files, one champion per scope); see
[Run a Hyperloom session](../../how-to/run-multibranch.md#local-recipe-kb).
