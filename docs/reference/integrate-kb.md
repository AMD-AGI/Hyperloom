---
myst:
    html_meta:
        "description": "Learn how a Hyperloom session uses the Recipe knowledge base: which store it selects, the local Recipe KB, the KB Store, what PRELUDE reads and what CLOSE writes, and running without one."
        "keywords": "Hyperloom, knowledge base, KB, Recipe KB, KB Store, local KB, LLM inference, AMD GPU, ROCm, optimization, warm-start, session, configuration"
---
# Integrate Recipe knowledge base in Hyperloom

This topic explains how a Hyperloom session uses the Recipe knowledge base (KB),
how it selects the store it reads and writes, and how it runs without one. The KB
is optional: a session runs the same without it, with no warm start.

## Which Recipe KB a session uses

A session selects one store when it starts, by the KB Store variables alone:

| Environment | Recipe KB |
|---|---|
| `KB_STORE_URL` and `KB_STORE_TOKEN` both set | The KB Store. |
| Neither set | The local Recipe KB in the `multibranch` sub-directory of `KNOWLEDGE_LOCAL_ROOT` (default `$USER_DATA_PATH/knowledge`). |
| Only one of them set | Refused before anything is created. |
| `--degraded-kb` given | None, and none of these variables is read. |

The command names the store it uses on stderr when it starts, before the session's own log is opened
(`Recipe KB: the local one in ...`, or `Recipe KB: disabled (--degraded-kb)`). Each leg of a session
(`hyperloom run`, `run --resume`, `final-only`) takes the Recipe KB its own environment names; `conc-sweep`, which
runs no PRELUDE or CLOSE, reads none.

## Local Recipe KB

A session run on this machine's cards without `KB_STORE_URL` and `KB_STORE_TOKEN` keeps its Recipe KB in the
`multibranch` sub-directory of `KNOWLEDGE_LOCAL_ROOT`. It answers what the KB Store would, with the same record
shape. The command makes the directory when it starts, if it is missing, and refuses the session, naming
`KNOWLEDGE_LOCAL_ROOT`, when it cannot be made or written.

- Only the `multibranch` sub-directory is read and written; nothing else under `KNOWLEDGE_LOCAL_ROOT` is read.
- The layout is one directory per part of the canonical id
  (`multibranch/<scheme>/<model>/<hardware>/<framework>/<model type>/<architectures>/<framework version>/<precision>/`),
  holding the identity's sessions (knowledge, file manifest and files) and one champion file per scope
  (`champions/conc=64,isl=1024,osl=1024,tp=8.json`).
- Several sessions, and several accounts of one group, can share the directory: a write holds the identity's lock and
  replaces each file by rename, and a directory set up to be shared (`chmod 2775`) keeps what is written in it
  group-writable.
- Nothing expires. To retire an identity's records, for example after an image update whose champion no longer
  applies, remove its directory; to retire one scope's champion, remove its file under `champions/`.
- Back it up as you would the KB Store's data: it is the only copy.

To choose an explicit local root:

```bash
export KNOWLEDGE_LOCAL_ROOT=/path/to/hyperloom-knowledge
```

| Setup | Suggested path |
|-------|----------------|
| Single-user pod | `$USER_DATA_PATH/knowledge` |
| Shared persistent mount | `/shared/hyperloom/knowledge` (set up with `chmod 2775` for a group) |

## Running without a Recipe KB

A comparison that must start cold, or must not be steered by another session's champion, runs each leg with
`--degraded-kb`:

```bash
hyperloom run --degraded-kb --model ...
```

PRELUDE reads no warm-start leads, CLOSE writes nothing back (`close.kb_write_back` is `disabled`), and neither
`KB_STORE_*` nor `KNOWLEDGE_LOCAL_ROOT` is read. Each leg takes its own: a
`run --resume` or `final-only` without it has the Recipe KB its environment names (`final-only` runs CLOSE only).
`conc-sweep` accepts the flag and reads no Recipe KB with or without it.

## What a session reads and writes

PRELUDE reads the champions of the session's identity, matched on six of its
seven serving dimensions (model, hardware, framework, model type,
architectures and precision; the framework version is left free, so a recipe
measured on the previous release still counts), each in exactly this session's
scope. They are warm-start leads for the specialists, and the best is replayed on
the root beside the baseline; EXPLORE opens on it when it beats the baseline.

The scope is the workload's shape. For an InferenceX
workload a local champion file is named, for example,
`champions/conc=64,isl=1024,osl=1024,tp=8.json`.

CLOSE writes the recipe FINAL chose, and its patch and kernel files, back when it
beats the scope's champion. `close.kb_write_back` in
`MB-reports/session_breakdown.json` records the outcome: `written`, `skipped`
with its reason, `failed`, or `disabled` under `--degraded-kb`. The gain it
writes is over the root FINAL measured beside the commit (over the baseline when
the root was FINAL's only candidate), and an AgentX recipe meets the champion on
that gain. A recipe is
skipped when it does not beat the champion (`not_better_than_champion`), when FINAL could not measure the root
beside it, or its gate refused the root (`root_not_measured`), when no two tests
of the root agree, or its only one does not agree with the baseline (`root_not_confirmed`), when it names anything as unexpressed (`incomplete_recipe`), when it is
not the recipe the blackboard recorded for the chosen commit
(`recipe_digest_mismatch`), when the record would not carry one of its launch
envs as the recipe has it (`env_not_publishable: NAME, ...`: a name outside
the reviewed runtime and framework prefixes, a GPU mask, a host path, or a
credential, which is `HF_TOKEN`, one of Hyperloom's own or a value that is
recognisably a token, never a guess at the name), and for an AgentX session graded on
`total_token_throughput` (`objective_not_partitioned`), since the KB partitions by
workload, not objective. A session that sends a `DATASET_PATH` file is neither
warm-started nor written back: `ISL` and `OSL` do not describe its requests.

---

## FAQ

These questions cover common knowledge base configuration scenarios.

**Q: Does a missing KB Store fail the run?**

Only one of `KB_STORE_URL` and `KB_STORE_TOKEN` set is refused at start. With
neither, a session on this machine's cards uses the local Recipe KB.

**Q: Can I back up the KB?**

Yes. Back up the directory selected by `KNOWLEDGE_LOCAL_ROOT`, or the default
`$USER_DATA_PATH/knowledge`: it is the only copy.

**Q: Do I need the KB for a first run?**

No. First-run correctness is unaffected. You might see less reuse of historical
optimization knowledge until the local store accumulates data.
