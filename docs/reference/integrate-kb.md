---
myst:
    html_meta:
        "description": "Learn how to configure the optional knowledge base integration in Hyperloom. Covers local Recipe KB setup, KB Store remote writes, resolver order, and degraded-mode behavior."
        "keywords": "Hyperloom, knowledge base, KB, recipe KB, gbrain, local KB, LLM inference, AMD GPU, ROCm, optimization, warm-start, session, configuration"
---
# Integrate Recipe knowledge base in Hyperloom

This topic explains the optional recipe knowledge-base (KB) integration used by Hyperloom, how local and remote stores are selected, and
how the runtime behaves when KB sources are unavailable. The KB is optional;
Hyperloom can run in local-only or degraded mode.

Hyperloom uses a recipe-snapshot KB and selects exactly one store:

| KB path | Owner / process | Purpose |
|---------|-----------------|---------|
| Local recipe KB | `inference_optimizer` | Selected by local/default mode; reads and writes durable Recipe JSON and history. |
| Remote Recipe KB | KB Store | Selected only by `KNOWLEDGE_STORE_MODE=remote`; reads the current Recipe View for warm replay and writes one final session at CLOSE. |

Ambient KB Store or GBrain credentials do not select remote mode.

These are `hyperloom optimize`'s rules. `hyperloom-multibranch` selects its Recipe KB by the KB Store variables alone:
both set, the KB Store; neither set, a local Recipe KB of its own in the `multibranch` sub-directory of
`KNOWLEDGE_LOCAL_ROOT`, which keeps the KB Store's record shape and is not the store this page describes; see
[Run multi-branch sessions](../how-to/run-multibranch.md#local-recipe-kb).

---

## Start a run

You don't need to configure a remote KB to start. By default, Hyperloom writes a
local recipe KB under:

```text
$USER_DATA_PATH/knowledge
```

`hyperloom optimize` exports the workspace it defaults to when `USER_DATA_PATH`
is unset, so its runs use `<that workspace>/knowledge`. Elsewhere, an unset or
blank `USER_DATA_PATH` means `$XDG_CACHE_HOME/hyperloom/knowledge` (an absolute
`XDG_CACHE_HOME`), else `~/.cache/hyperloom/knowledge`.

To choose an explicit local path:

```bash
export KNOWLEDGE_LOCAL_ROOT=/path/to/hyperloom-knowledge
```

To force a run without KB hooks:

```bash
python3 -m hyperloom optimize --degraded-kb ...
```

---

## Local recipe KB

Local/default mode uses this resolver order:

1. `KNOWLEDGE_LOCAL_ROOT` when set
2. `$USER_DATA_PATH/knowledge`, otherwise `$XDG_CACHE_HOME/hyperloom/knowledge`
   or `~/.cache/hyperloom/knowledge`

The store uses a nested on-disk layout keyed by recipe canonical-id components.
Treat the directory as Hyperloom-owned; use the CLI/runtime APIs rather than
editing files manually.

Recommended locations:

| Setup | Suggested path |
|-------|----------------|
| Single-user pod | `$USER_DATA_PATH/knowledge` |
| Shared persistent mount | `/shared/hyperloom/knowledge` |
| Hosted Primus-Claw sandbox | Platform-managed; don't override unless instructed. |

---

## Remote Recipe KB (KB Store)

Remote mode writes the final session to KB Store:

```bash
export KNOWLEDGE_STORE_MODE=remote
export KB_STORE_URL=https://your-kb-store
export KB_STORE_TOKEN=...
```

Both credentials are required; missing credentials fail at startup. Remote mode
selects metadata through
`GET /v1/kb/{canonical_id}/views/hyperloom-recipe`. The scope depends on the
canonical identity scheme:

- `inference:` uses `kernel_optimizer` (`forge` or `geak`), `tp`, `conc`,
  `isl`, and `osl`.
- `agentx:` uses `kernel_optimizer`, `tp`, and `conc`; fixed-length ISL/OSL
  placeholders are neither queried nor persisted in `workload_shape`.

For example:

```text
# InferenceX
/v1/kb/{canonical_id}/views/hyperloom-recipe?kernel_optimizer=forge&tp=8&conc=64&isl=1024&osl=256

# AgentX
/v1/kb/{canonical_id}/views/hyperloom-recipe?kernel_optimizer=forge&tp=8&conc=64
```

The same scope is required for scoped session rollup reads and is included in
Recipe writes and champion updates. Hyperloom derives it from the current
session state. If the optimizer is unsupported, `tp`/`conc` are non-positive,
or an InferenceX `isl`/`osl` is absent or non-positive, warm start is disabled
with `recipe_scope_invalid` and CLOSE publication records
`invalid_recipe_scope` instead of failing the optimization run. A session whose
fixed rounds send a `DATASET_PATH` file has no scope, in either store mode: its
requests are not described by `isl`/`osl`, so it is not warm-started and CLOSE
records `prompt_dataset_identity_unsupported`.

Remote mode uses `/v1/kb/search` for bounded seven-tuple fallback. It downloads
the selected session's exact file manifest and replays one combined Recipe:
the Config column, the ordered Patch column overlays, and the Kernel column's
GEMM/Fusion/Rewrite content. Remote mode does not construct the local Recipe
dispatcher or fall back to local Recipe data. Runtime amendments are skipped
and CLOSE performs one best-effort final write.

CLOSE writes only a Recipe whose validated gain was measured on it, in both
modes. When `current_best` changed after the last validation, CLOSE first runs
one full-stack rebench; if the stack is still unvalidated afterwards, it
records `unvalidated_recipe_stack` and writes nothing.

Configuration replay requires an exact precision match. A bf16 run does not
select an fp16 record, or vice versa, during degraded warm-start search. If an
accepted owner patch disappears before staging, that owner section moves to
the durable dead letter and CLOSE still publishes the final config, other
owner sections, and Kernel knowledge.

Records written before the unified Recipe contract are not rewritten in place.
An incompatible record is skipped during View validation; a later successful
CLOSE publishes the current document and artifacts.

Graceful teardown and Ctrl-C retry an unfinished CLOSE write through the T4
fallback. No in-process hook can run after SIGKILL, container force-deletion,
host loss, or interpreter failure; preserving CLOSE-only knowledge across those
failures requires the platform to resume the durable session and finalize it.

---

## Runtime behavior

When KB enrichment is unavailable, Hyperloom continues the optimization loop.
The warm-start context might be empty and cross-run priors might be weaker, but
baseline, profile/roofline, explore, kernel optimization, sweep, and report
still run.

The runtime records KB state in session artifacts so downstream consumers can
tell whether a run used local, remote, or degraded KB mode.

---

## FAQ

These questions cover common knowledge base configuration scenarios.

**Q: Should I set `INFERENCE_OPTIMIZER_KB_ROOT=skip`?**

No. That variable belongs to the retired JSONL KB path and isn't read by the
current runtime. Use `--degraded-kb` to skip KB hooks, or leave KB flags unset to
use the default local store.

**Q: Does a missing remote KB fail the run?**

In local/default mode GBrain is not consulted. In remote mode missing
credentials fail configuration and write failures are surfaced; select local
mode or `--degraded-kb` rather than relying on an implicit fallback.

**Q: Can I back up the KB?**

Yes. Back up the directory selected by `KNOWLEDGE_LOCAL_ROOT`, or the
default `$USER_DATA_PATH/knowledge`. It holds the local Recipe KB of multi-branch
sessions without the KB Store too, in its `multibranch` sub-directory.

**Q: Do I need the KB for a first run?**

No. First-run correctness is unaffected. You might see less reuse of historical
optimization knowledge until the local store accumulates data.
