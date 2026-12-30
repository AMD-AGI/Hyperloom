# tools

What a session and an engine measure and look with. A tool here can be used alone, with no session.

| Here | What it is | Today |
| --- | --- | --- |
| [`bench-config-mgr/`](bench-config-mgr/README.md) | The bench: it resolves a launch, starts a server from it, sends it a workload and reports what it measured | here: the package `inference_suite` |
| [`ruppell/`](ruppell/README.md) | A tracer: what a model's kernels do on the GPU, and when | here: the package `ruppell`, with its native library, its tests and its own pages. A session builds it for each profile test of vLLM and SGLang and starts their server under it |
