# libs

What the others build on. Nothing here depends on the scheduler, the engine or the tools, so each of them may
depend on what is here.

| Here | What it is | Today |
| --- | --- | --- |
| `hyperloom_common/` | Names, paths and small helpers that the others all use. It imports nothing else from the project | `src/hyperloom_common` |
| `kernelforge/` | The kernel agent: it writes and tunes one kernel at a time, with its own knowledge pages and benches. Of the project it imports `hyperloom_common` alone | `src/kernelforge` |
