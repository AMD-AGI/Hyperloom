# libs

What the others build on. Nothing here depends on the program, the engine, a workload or the tools, so each of
them may depend on what is here.

| Here | What it is | Today |
| --- | --- | --- |
| `hyperloom_common/` | Names, paths and small helpers that the others all use. It imports nothing else from the project | `src/hyperloom_common` |
| `hyperloom_kb/` | The recipe knowledge base: what earlier sessions found for a model and a card, its service and its commands (`hyperloom-kb`, `hyperloom-kb-serve`, `hyperloom-kb-collect`). Of the project it imports `hyperloom_common` alone | `src/hyperloom_kb` |
