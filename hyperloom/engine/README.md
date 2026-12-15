# engine

What searches for a better recipe.

| Here | What it is | Today |
| --- | --- | --- |
| [`arbor/`](arbor/README.md) | The engine a session can give a branch to (`--autonomous-agent engine`): an optimizer with a loop of its own, whose keeps the session measures and merges | not in this tree: a session is told where a checkout of it is |
| `kernelforge/` | The kernel agent: it writes and tunes one kernel at a time, with its own knowledge pages and benches | `src/kernelforge` |

A session does not need the engine to run: a branch of its own specialist is opened without one. The kernel agent
is another matter: the session's package uses it, and it depends on nothing of the session.

Not settled: whether the kernel agent sits here, as a second engine, or under `tools/`.
