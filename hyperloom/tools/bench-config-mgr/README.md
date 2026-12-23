# bench-config-mgr

The bench: what resolves the launch a session starts from, and what runs every round a session measures.

It reads the recipe sources for a base launch, checks a launch against the server's own flags, starts the server,
sends it a workload and reports what it measured. A session measures on it, and it can be used alone, with no
session. It builds on the shared helpers in [`libs/`](../../libs/README.md) and on nothing else of this tree.

| Here | What it is |
| --- | --- |
| `inference_suite/` | The package `inference_suite`, with its tests: the recipe sources and the default table, the launch layers, the server's lifecycle, the load, the report, and the locks a runner installs from |

The wheel carries it at the path it always had, under the name a program imports. A source checkout finds it here
by one rule, in `hyperloom_common.checkout`, which the installer and the tools follow.

What its tests read is not here. The recorded answers of the recipe sources, of two servers' help and of one
smoke test are in [`examples/agentx/recorded/`](../../../examples/agentx/recorded/README.md), and no wheel
carries them. [The reference page](../../../docs/reference/inference-suite.md) says how the bench works.
