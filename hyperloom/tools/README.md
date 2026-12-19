# tools

What a session and an engine measure and look with. A tool here can be used alone, with no session.

| Here | What it is | Today |
| --- | --- | --- |
| [`bench-config-mgr/`](bench-config-mgr/README.md) | The bench: it resolves a launch, starts a server from it, sends it a workload and reports what it measured | here: the package `inference_suite` |
| [`ruppell/`](ruppell/README.md) | A tracer: what a model's kernels do on the GPU, and when | here: a copy of its source at one commit, which [`VENDOR.md`](../VENDOR.md) records. Its tests run with this tree's; no session builds or starts it yet |
