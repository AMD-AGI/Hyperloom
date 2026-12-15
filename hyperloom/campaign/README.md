# campaign

What searches for a better recipe. A campaign is one such search: an optimizer with a loop of its own, whose
keeps the session measures and merges.

| Here | What it is | Today |
| --- | --- | --- |
| [`arbor/`](arbor/README.md) | The code of the engine a session can give a branch to (`--autonomous-agent engine`) | not in this tree: a session is told where a checkout of it is |

What the engine needs beside its code has its place here too, next to `arbor/`: the packs it optimizes with and
the pages its commands read.

A session that asks for the engine finds a checkout of it through `HYPERLOOM_ENGINE_ROOT`, or in a folder
`arbor/` at the root of a clone; [`docs/how-to/engine-branch.md`](../../docs/how-to/engine-branch.md) says how.
When the layout is in use, this folder is where a session finds it.

A session does not need the engine to run: a branch of its own specialist is opened without one.
