# campaign

What searches for a better recipe. A campaign is one such search: an optimizer with a loop of its own, whose
keeps the session measures and merges.

There is one engine, so this folder is the engine's own place: its code has its place here directly, with no
folder of its name between, beside what it needs with its code (the packs it optimizes with and the pages
its commands read).

| Here | What it is | Today |
| --- | --- | --- |
| this folder | The code of the engine a session can give a branch to (`--autonomous-agent engine`), and what it needs beside its code | not in this tree: a session is told where a checkout of it is |

A session that asks for the engine finds a checkout of it through `HYPERLOOM_ENGINE_ROOT`, or in a folder
`arbor/` at the root of a clone; [`docs/how-to/engine-branch.md`](../../docs/how-to/engine-branch.md) says how.
When the layout is in use, this folder is where a session finds it.

A session does not need the engine to run: a branch of its own specialist is opened without one.
