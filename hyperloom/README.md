# The Hyperloom tree

This directory holds the program that runs a session, what it builds on, what tells an agent how to use it, and
the places of what works beside it.
Each folder below has a page that says what belongs in it. The program is here, in `program/`, the shared helpers
are here, in `libs/`, Hyperloom's own skills are here, in `skills/`, and the bench a session measures on is here,
in `tools/bench-config-mgr/`.

## The map

The repository's top level is `docs/`, `examples/`, `scripts/` and this directory.

| Folder | What belongs in it | Where that is today |
| --- | --- | --- |
| [`campaign/`](VENDOR.md) | What searches for a better recipe: the engine a session can give a branch to, and what it needs beside its code | a copy of the engine at one commit, which [`VENDOR.md`](VENDOR.md) names; nothing here edits it |
| [`program/`](program/README.md) | What runs a session: its phases, its branches, its tests and its cards, on one node or several, in one job or a chain of them | here |
| [`tools/`](tools/README.md) | What a session and an engine measure and look with: the bench, and a tracer | here: the bench, and a copy of the tracer at one commit ([`VENDOR.md`](VENDOR.md)) |
| [`libs/`](libs/README.md) | What the others build on, and that depends on none of them: the shared helpers | here |
| [`skills/`](skills/README.md) | What tells an agent how to use the rest | here: Hyperloom's own two; the engine's are not in this tree |

Beside this directory, in `examples/`:

| Folder | What it holds |
| --- | --- |
| [`examples/agentx/`](../examples/agentx/README.md) | The data and the launch files the bench is used with: the recorded answers its tests read, and an example of an operator's launch file |
| [`examples/workflow-defs/`](../examples/workflow-defs/README.md) | Workflow definitions: flow files for `hyperloom workflow run` |
| [`examples/program/`](../examples/program/README.md) | What a session of the program is started with: the demo skills the package installs, a workload of your own to copy, and a launch file for a component agent |
| [`examples/skills/`](../examples/skills/hyperloom-workload-optimizer/SKILL.md) | The example skill a catalog reads from this repository |

## What does not change

- The commands, the names a program imports, and the one package that is built and installed.
- `docs/` and `scripts/`, which stay where they are.

## How a package moves

One package moves at a time, as a rename of its files and nothing else, so the history of a file follows it.
What names its path follows in the next change: the build's settings, the workflows, the pages. A move is done
when the package that is built is the same, file for file, as before it.
