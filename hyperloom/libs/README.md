# libs

What the others build on. Nothing here depends on the program or the tools, so each of them may depend on
what is here.

| Here | What it is | Today |
| --- | --- | --- |
| `hyperloom_common/` | Names, paths and small helpers that the others all use. It imports nothing else from the project | here |
| `kernelforge/` | [KernelForge](../../docs/components/kernelforge/what-is-kernelforge.md): it develops and optimizes a GPU kernel, and a session's specialists run it as a tool. It builds on `hyperloom_common` alone | here |
