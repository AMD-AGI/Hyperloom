# The Hyperloom tree

This directory holds what the program that runs a session builds on, what tells an agent how to use it, and the
places of what works beside it.
Each folder below has a page that says what belongs in it. The shared helpers are here, in `libs/`, the bench is
here, in `workload/agentx/`, and Hyperloom's own skills are here, in `skills/`. The program itself is not below
this directory: it is in [`examples/multi-run/`](../examples/multi-run/README.md).

## The map

The repository's top level is `docs/`, `examples/`, `scripts/` and this directory.

| Folder | What belongs in it | Where that is today |
| --- | --- | --- |
| [`campaign/`](campaign/README.md) | What searches for a better recipe: the engine a session can give a branch to, and what it needs beside its code | not in this tree |
| [`workload/`](workload/README.md) | What a session measures on: the bench, the contracts a launch and a result are written in, and the recipes | here |
| [`tools/`](tools/README.md) | What a session and an engine look with: a tracer | not in this tree |
| [`libs/`](libs/README.md) | What the others build on, and that depends on none of them: the shared helpers | here |
| [`skills/`](skills/README.md) | What tells an agent how to use the rest | here: Hyperloom's own two; the engine's are not in this tree |

Beside this directory, in `examples/`:

| Folder | What it holds |
| --- | --- |
| [`examples/multi-run/`](../examples/multi-run/README.md) | What runs a session: the package `hyperloom`, with its commands |
| [`examples/workflow-defs/`](../examples/workflow-defs/README.md) | Workflow definitions: flow files for `hyperloom workflow run` |

## What does not change

- The commands, the names a program imports, and the one package that is built and installed.
- `docs/` and `scripts/`, which stay where they are.

## How a package moves

One package moves at a time, as a rename of its files and nothing else, so the history of a file follows it.
What names its path follows in the next change: the build's settings, the workflows, the pages. A move is done
when the package that is built is the same, file for file, as before it.
