# arbor

The place of the engine a session can give a branch to.

It is empty today. A session that asks for the engine finds a checkout of it through `HYPERLOOM_ENGINE_ROOT`, or
in a folder `arbor/` at the root of a clone; [`docs/how-to/engine-branch.md`](../../../docs/how-to/engine-branch.md)
says how. When the layout is in use, this folder is the second of those two places.

The engine's skills have their place in [`../../skills/arbor/`](../../skills/arbor/README.md).
