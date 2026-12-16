# The Hyperloom tree

This directory is the new shape of the repository's code. **It is filling:** each folder below has a page that
says what belongs in it, and the code moves here one package at a time. The recipe knowledge base is here, in
`libs/`; the rest is still under `src/`.

## The map

The repository's top level is `docs/`, `examples/`, `scripts/` and this directory.

| Folder | What belongs in it | Where that is today |
| --- | --- | --- |
| [`campaign/`](campaign/README.md) | What searches for a better recipe: the engine a session can give a branch to, and what it needs beside its code | not in this tree |
| [`program/`](program/README.md) | What runs a session: its phases, its branches, its tests and its cards, on one node or several, in one job or a chain of them | `src/hyperloom` |
| [`workload/`](workload/README.md) | What a session measures on: the bench, the contracts a launch and a result are written in, and the recipes | `src/inference_suite` |
| [`tools/`](tools/README.md) | What a session and an engine look with: a tracer | not in this tree |
| [`libs/`](libs/README.md) | What the others build on, and that depends on none of them: the shared helpers and the recipe knowledge base | `src/hyperloom_common`; the knowledge base is here |
| [`skills/`](skills/README.md) | What tells an agent how to use the rest | `src/hyperloom/skills`, `hyperloom/libs/hyperloom_kb/skills` |

## What does not change

- The commands, the names a program imports, and the one package that is built and installed.
- `docs/`, `examples/` and `scripts/`, which stay where they are.

## How it fills

One package moves at a time, as a rename of its files and nothing else, so the history of a file follows it.
What names its path follows in the next change: the build's settings, the workflows, the pages. A move is done
when the package that is built is the same, file for file, as before it.
