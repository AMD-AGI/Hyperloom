---
myst:
  html_meta:
    "description": "Configure KernelForge experience storage with local files or the remote KB Store. Covers KNOWLEDGE_STORE_MODE, KB_STORE_URL, and local directory layout."
    "keywords": "KernelForge, experience store, knowledge store, KB Store, KNOWLEDGE_STORE_MODE, KB_STORE_URL, KB_STORE_TOKEN, KNOWLEDGE_LOCAL_ROOT, forge-loop"
---

# KernelForge knowledge stores

KernelForge records what a campaign found -- the solution's files and a knowledge
record of its speedup -- as a rewrite record under the kernel's identity, through
one local/remote store contract. A later campaign on the same identity reads the
records back to warm-start from them. This store is separate from the packaged
`local_knowledge` prompt tree; `local_knowledge` stays read-only in its existing
location and is never copied into the experience store.

`kernelforge gemm-tune` has no knowledge base: every run tunes or
authors from scratch and writes only its own output directory.

## Environment contract

The following environment variables control where KernelForge stores and retrieves experience data.

| Variable | Default | Meaning |
|:--|:--|:--|
| `KNOWLEDGE_STORE_MODE` | `local` | Exactly `local` or `remote`. Other values fail validation. |
| `KNOWLEDGE_LOCAL_ROOT` | See below | Shared root for local knowledge data. |
| `KB_STORE_URL` | none | KB Store base URL; required in `remote` mode. |
| `KB_STORE_TOKEN` | none | KB Store bearer token; required in `remote` mode. |

When `KNOWLEDGE_LOCAL_ROOT` is unset, its default is
`$USER_DATA_PATH/knowledge` if `USER_DATA_PATH` is present, otherwise
`~/.cache/hyperloom/knowledge`.

`local` mode never constructs a remote client and ignores ambient
`KB_STORE_URL` and `KB_STORE_TOKEN` values. In `remote` mode, both KB Store values
must be non-empty; validation happens before `forge-loop` starts.
`GBRAIN_BASE_URL` and `GBRAIN_TOKEN` do not configure this store in either mode.

## Local layout

Local mode keeps one directory per kernel identity: the scheme (`kernel`), then the
six identity dimensions in order.

```text
$KNOWLEDGE_LOCAL_ROOT/
└── kernelforge/
    └── rewrite/
        └── <scheme>/<producer>/<kernel_name>/<framework>/<framework_version>/<backend>/<gpu>/
            ├── .lock
            ├── champion.json          # the identity's best session
            └── sessions/
                └── <session-id>/
                    ├── knowledge.json # the session's record, its speedup included
                    └── files/         # the solution's source files
```

`<producer>` is `forge-loop`, `fusion` or `flydsl`. Local mode reads only the exact
identity; finding records of similar identities needs the remote KB Store. Writes
stage beside their target, fsync and replace it atomically under the identity's
lock, so a persistent root is safe to reuse across runs and processes.
