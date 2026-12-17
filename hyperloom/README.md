# The Hyperloom tree

This directory holds the program that runs a session, what it builds on, what tells an agent how to use it, and
the places of what works beside it.
Each folder below has a page that says what belongs in it. The program is here, in `program/`, the shared helpers
are here, in `libs/`, and Hyperloom's own skills are here, in `skills/`. The bench a session measures on is not
below this directory: it is in [`examples/agentx/`](../examples/agentx/README.md).

## The map

The repository's top level is `docs/`, `examples/`, `scripts/` and this directory.

| Folder | What belongs in it | Where that is today |
| --- | --- | --- |
| [`campaign/`](campaign/README.md) | What searches for a better recipe: the engine a session can give a branch to, and what it needs beside its code | not in this tree |
| [`program/`](program/README.md) | What runs a session: its phases, its branches, its tests and its cards, on one node or several, in one job or a chain of them | here |
| [`tools/`](tools/README.md) | What a session and an engine look with: a tracer | not in this tree |
| [`libs/`](libs/README.md) | What the others build on, and that depends on none of them: the shared helpers | here |
| [`skills/`](skills/README.md) | What tells an agent how to use the rest | here: Hyperloom's own two; the engine's are not in this tree |

Beside this directory, in `examples/`:

| Folder | What it holds |
| --- | --- |
| [`examples/agentx/`](../examples/agentx/README.md) | An example of a provider of recipes: the bench (the package `inference_suite`), the contracts a launch and a result are written in, and the recipes |
| [`examples/workflow-defs/`](../examples/workflow-defs/README.md) | Workflow definitions: flow files for `hyperloom workflow run` |

## What does not change

- The commands, the names a program imports, and the one package that is built and installed.
- `docs/` and `scripts/`, which stay where they are.

## How a package moves

One package moves at a time, as a rename of its files and nothing else, so the history of a file follows it.
What names its path follows in the next change: the build's settings, the workflows, the pages. A move is done
when the package that is built is the same, file for file, as before it.
