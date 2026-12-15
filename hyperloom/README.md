# The Hyperloom tree

This directory is the new shape of the repository's code. **It is a frame for now:** each folder below has a page
that says what belongs in it, and the code itself is still under `src/`. The folders fill as the code moves here.

## The map

The repository's top level is `docs/`, `examples/`, `scripts/` and this directory.

| Folder | What belongs in it | Where that is today |
| --- | --- | --- |
| [`engine/`](engine/README.md) | What searches for a better recipe: the engine a session can give a branch to | not in this tree |
| [`scheduler/`](scheduler/README.md) | What runs a session: its phases, its branches, its tests and its cards, on one node or several, in one job or a chain of them | `src/hyperloom` |
| [`tools/`](tools/README.md) | What a session and an engine measure and look with: the bench, and a tracer | `src/inference_suite`; the tracer is not in this tree |
| [`libs/`](libs/README.md) | What the others build on, and that depends on none of them: the shared helpers, and the kernel agent | `src/hyperloom_common`, `src/kernelforge` |
| [`knowledge/`](knowledge/README.md) | What is known and kept: recipes, and pages an agent reads | `src/hyperloom_kb` |
| [`skills/`](skills/README.md) | What tells an agent how to use the rest | `src/hyperloom/skills`, `src/hyperloom_kb/skills` |

## What does not change

- The commands, the names a program imports, and the one package that is built and installed.
- `docs/`, `examples/` and `scripts/`, which stay where they are.

## How it fills

One package moves at a time, as a rename of its files and nothing else, so the history of a file follows it.
What names its path follows in the next change: the build's settings, the workflows, the pages. A move is done
when the package that is built is the same, file for file, as before it.
