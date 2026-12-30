# The Hyperloom tree

This directory holds the program that runs a session, what it builds on, what tells an agent how to use it, and
the engine and the tracer that work beside it.
Each folder below but `campaign/` has a page that says what belongs in it. The program is here, in `program/`, the shared helpers
and KernelForge are here, in `libs/`, Hyperloom's own skills are here, in `skills/`, and the bench a session
measures on is here, in `tools/bench-config-mgr/`.

## The map

The repository's top level is this directory, `docs/`, `examples/`, `scripts/`, `frontend/`, which has the source
of the Inspector's page, and `build_backend/`, which builds that page into the package.

| Folder | What belongs in it | Where that is today |
| --- | --- | --- |
| [`campaign/`](campaign) | What searches for a better recipe: the engine, and what it needs beside its code | here. A session runs the engine with `--autonomous-agent engine` |
| [`program/`](program/README.md) | What runs a session: its phases, its branches, its tests and its cards, on one node or several, in one job or a chain of them | here |
| [`tools/`](tools/README.md) | What a session and an engine measure and look with: the bench, and a tracer | here: the bench, and the tracer, which takes a session's profiles of vLLM and SGLang |
| [`libs/`](libs/README.md) | What the others build on, and that depends on none of them: the shared helpers, and KernelForge | here |
| [`skills/`](skills/README.md) | What tells an agent how to use the rest | here: Hyperloom's own two; the engine's are with it, in [`campaign/.claude/skills/`](campaign/.claude/skills) |

Beside this directory, in `examples/`:

| Folder | What it holds |
| --- | --- |
| [`examples/agentx/`](../examples/agentx/README.md) | The data and the launch files the bench is used with: the recorded answers its tests read, and an example of an operator's launch file |
| [`examples/program/`](../examples/program/README.md) | What a session of the program is started with: the demo skills the package installs, a workload of your own to copy, and a launch file for a component agent |
| [`examples/skills/`](../examples/skills/hyperloom-workload-optimizer/SKILL.md) | The example skill a catalog reads from this repository |
| [`examples/workflow-defs/`](../examples/workflow-defs/README.md) | Workflow definitions: flow files for `hyperloom workflow run` |

## What does not change

- The commands, the names a program imports, and the one package that is built and installed.
- `docs/` and `scripts/`, which stay where they are.

## How a package moves

A package moves as a rename of its files and nothing else, in a commit of its own, so the history of a file
follows it. What names its path follows in the next commit: the build's settings, the workflows, the pages. A
move is done when the package that is built holds the same files as before it.
