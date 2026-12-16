---
myst:
    html_meta:
        "description": "Knowledge base variables for Hyperloom: the local knowledge root, and the KB Store endpoint and token the session's Recipe KB uses."
        "keywords": "Hyperloom, environment variables, knowledge base, KB_STORE_URL, KB_STORE_TOKEN, KNOWLEDGE_LOCAL_ROOT, recipe KB"
---
# Hyperloom knowledge base

The following variables configure the session's Recipe KB.

| Variable                              | Default                | Description                                                                                                                          |
|---------------------------------------|------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `KNOWLEDGE_LOCAL_ROOT`                | `$USER_DATA_PATH/knowledge`, otherwise `${XDG_CACHE_HOME:-~/.cache}/hyperloom/knowledge` | Local knowledge root: the session's local Recipe KB is in its `multibranch` sub-directory. |
| `KB_STORE_URL`                        | Unset | KB Store endpoint. With `KB_STORE_TOKEN` it holds the session's Recipe KB. |
| `KB_STORE_TOKEN`                      | Unset                  | KB Store bearer token. Required together with `KB_STORE_URL` for the session's KB Store Recipe KB. |

A session on this machine uses the KB Store as its Recipe KB
when both `KB_STORE_URL` and `KB_STORE_TOKEN` are set, refuses to start when only one is, and otherwise reads and writes
its local Recipe KB in the `multibranch` sub-directory of `KNOWLEDGE_LOCAL_ROOT`. A hosted
session without both variables has no Recipe KB. The local Recipe KB holds the KB Store's
record shape (sessions, files, one champion per scope); see
[Local Recipe KB](../integrate-kb.md#local-recipe-kb).
