# agentx

The data and the launch files the bench is used with. No code of the app is here.

The bench is the package `inference_suite`, in
[`hyperloom/tools/bench-config-mgr/`](../../hyperloom/tools/bench-config-mgr/README.md). It starts a server
from a launch, sends it a workload and reports what it measured.

| Here | What it is |
| --- | --- |
| [`recorded/`](recorded/README.md) | The recorded answers the bench's tests read: of the recipe sources, of two servers' help, and one smoke test's result. No wheel carries it |
| [`launch/`](launch/README.md) | An example of an operator's launch file: a reference launch script for a llama.cpp session, read by the bench and never run. No wheel carries it |
