# viewers: does a trace open where people will open it?

`tests/check_trace.py` covers the Trace Event Format structure and Perfetto's
trace processor (the importer ui.perfetto.dev runs). This directory covers
`chrome://tracing`, the legacy Catapult viewer, by loading the trace into its
own importer in headless Chrome over the DevTools protocol.

On Windows, with Google Chrome installed:

```powershell
powershell -ExecutionPolicy Bypass -File tests\viewers\chrome_tracing_check.ps1 -Probe import -Trace C:\path\to\trace.json
```

It starts headless Chrome with a throwaway profile, switches on internal
debugging pages (`chrome://tracing` is off by default in recent Chrome), opens
`chrome://tracing`, runs `tr.importer.Import` on the file, and prints the
processes, threads, slices by category, flows and import warnings. Chrome is
closed afterwards.

On the traces of `graph_probe` and `examples/torch_graph_demo.py`: 24,034 slices and 10,002 flows, and
18,182 slices and 2,246 flows, with zero import warnings.

For `ruppell view` itself:
- `view_check_run.py RUN` checks a real run's viewer bundle (`ruppell index`) against its census
  (`ruppell census`), step by step on every rank, and times the server's endpoints on it.
- `view_shots.mjs URL OUT_DIR` drives the viewer's page in headless Edge or Chrome, saves its screens and
  fails on any page error.
- `view_agent_check.mjs URL OUT_DIR` drives the Ask panel against `view_agent_fake.py RUN PORT`, which serves a run
  with the agent's stand-in (no key, no cost): chips, a streamed answer, the picture round trip, links.
- `view_markers_check.mjs URL OUT_DIR` opens one run in two browsers. One marks a step and a kernel; the
  other sees both, one on load and one by polling. Then an edit, a stale save and a delete pass between
  them.
