---
name: navigate
description: "Navigate codebases using pre-built knowledge graphs (graphify): semantic search, call chain tracing, reverse dependencies, architectural hubs. Faster than grep for structural questions. Available when the pack declares `graphs:` and the container has `graphify` installed."
metadata:
  arbor:
    modes: [run, use]
    chapter: iterate
---

# Navigating with graphify

You have pre-built code knowledge graphs for the codebases you work in. USE THEM
HEAVILY — graphify lets you answer in one query what would take dozens of greps.
The harness keeps them current after each commit, so they always reflect the latest code.

## Code access

The sglang and aiter codebases live INSIDE the container. ALL commands must use
`docker exec $CONTAINER bash -c '...'`. Direct file paths like `/sgl-workspace/...`
do not exist on the host.

The graph paths are in the pack's `graphs:` section.

## Discipline

**ACT FAST:** Each iteration you must ship ONE concrete change. Pick the
highest-payoff direction and go deep on that ONE thing. Do not survey every
subsystem — breadth comes from running many focused iterations, not from one
exhaustive scan. Spend your budget implementing, not cataloguing. Do not write
dossiers, comparison tables, or summaries. Just pick, dig, fix, ship.

**NO CIRCLING:** Once you start investigating a subsystem, you MUST finish it
before looking at anything else. "Finish" means: (a) found a bug, fixed it, and
left the edit unstaged for the harness, or (b) confirmed DEAD END and wrote why.
You are FORBIDDEN from starting on subsystem A, switching to B, then C. That
wastes the iteration. Pick ONE. Fix or kill.

**CHECK BEHAVIOR, NOT JUST CODE:** Before optimizing a feature, confirm it is
actually WORKING correctly on this platform. Code that LOOKS correct can be wrong
for THIS workload's actual parameters (temperature, top_p, etc). Read the server
logs from prior iterations at `<session_root>/iter_<N>/server.log` to learn what
is happening in practice — KV cache hit rates, speculative decoding accept
lengths, kernel fallbacks, memory pressure, NCCL warnings. Grep for: "accept",
"fallback", "warning", "error", "cache", "evict", "hicache", "kv", "draft",
"spec". A feature that runs without crashing but produces degenerate output (e.g.
accept_len near 1.0 means every draft token is rejected) is a bigger opportunity
than one that works but is slightly slow.

## Commands

```
graphify query "<question>" --graph <path>     (semantic search — BFS traversal)
    Options: --depth N (default 2, try 3-6 for deeper exploration),
    --dfs (depth-first instead of BFS), --seed "<node>" (start from
    a known symbol), --budget N (output token cap), --context C

graphify path "<A>" "<B>" --graph <path>       (shortest call chain between two symbols)
    Options: --directed (default), --undirected (ignore edge direction)

graphify explain "<symbol>" --graph <path>      (single node + all its neighbors)
    Options: --all (show every connection, not just top 20)

graphify affected "<symbol>" --graph <path>     (reverse: what calls or depends on X)
    Options: --depth N (reverse traversal depth, default 2),
    --relation R (filter to specific edge relation, repeatable)

graphify god-nodes --graph <path>               (most-connected architectural hubs)
    Options: --top N (how many to show, default 10)
```

## When to use each

| You want to know | Use |
| --- | --- |
| "How does X work?" | `graphify query` or `graphify explain` |
| "How does A call B?" / "Is this code on the serving path?" | `graphify path` |
| "What breaks if I change X?" | `graphify affected` |
| "Where are the main entry points?" | `graphify god-nodes` |
| "Does this exact string appear?" | `grep` (graphify is semantic, not literal) |

Use graphify to move fast through unfamiliar code. Combine with grep for exact
string matches (especially `_is_hip`, `_is_cuda` guards, shape checks).

## Verify before you edit

Graphify and grep return results for ALL models and code paths — most are
irrelevant to your current campaign. Before you edit code, confirm the finding
actually applies to THIS model at THIS config (TP, EP, dtype, shapes).

Use `graphify path` to quickly trace whether the code is on this model's serving
path. Quick targeted checks, not a full audit.

## Patterns that produce wins

These are the patterns where a single-line fix has paid most. Use graphify to
hunt for them efficiently:

1. **Features gated by `is_cuda`/`_is_hip`** that silently disable on ROCm —
   `grep -rn "_is_hip\|_is_cuda\|is_cuda"` finds the gates, `graphify path`
   confirms they're on the serving path.
2. **Fast kernels that fall back** because shapes/dtypes don't match — `graphify
   affected "<kernel>"` shows all callers, then check the dispatch conditions.
3. **Commented-out or flag-gated optimizations** safe to enable — `graphify query
   "disabled optimization"` or `grep -rn "# TODO\|FIXME\|ifdef"`.
4. **Missing tuned kernel configs** for this model's MoE/attention shapes —
   `graphify explain "<config_registry>"` shows what's registered.
5. **Speculative decoding bugs on HIP** (EAGLE/MTP) — `graphify path "eagle_verify"
   "accept_length"` traces the verify path; check `accept_len` in server logs.
