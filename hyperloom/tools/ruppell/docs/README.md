# docs

| File | What |
| --- | --- |
| [../QUICKSTART.md](../QUICKSTART.md) | Build, trace a program, instrument PyTorch or vLLM, view a whole run, read the results, check against an independent collector |
| [../.claude/skills/ruppell-profile/SKILL.md](../.claude/skills/ruppell-profile/SKILL.md) | For an agent (or a person) asked to profile a server: the modes that passed their gates, what to check before reading a trace, how to reconcile its limitations and rank sites |
| [features.md](features.md) | The short list: features, limitations, and what ruppell is built on (the ROCm profiler SDK, its own pieces) |
| [limitations.md](limitations.md) | What the traces and the census cannot be trusted for yet, and why |
| [hosts.md](hosts.md) | Running ruppell inside a host that owns the launch: the source and build without network, `ruppell env`, failing safe (`supported`, `RUPPELL_FAIL_OPEN`), `ruppell check`, and the output fields a host may rely on |
| [workarounds.md](workarounds.md) | The workarounds for other software's bugs: switches, the versions each is known for, what `run.json` records |
| [analysing-a-run.md](analysing-a-run.md) | Which command answers which question, a window of the run (the steady state after a ramp), a large capture (measured memory and time, a small machine), per-rank and cross-rank tables, kernel time weighted by step kind |
| [refusals.md](refusals.md) | When a command refuses: every message as it prints, what it means and what to do; what a failed `ruppell check` and a warning are instead |
| [birdeye.md](birdeye.md) | birdeye, ruppell's basic built-in report: its sources, its tables, and which carry TraceLens's names |
| [run-db.md](run-db.md) | The run database (`ruppell db`, `ruppell sql`): a run or another profiler's trace as DuckDB tables, built on first use; its tables, views and rebuild rules |
| [background.md](background.md) | Why PyTorch traces mislead on graph-replayed serving: eight defects, measured, with root causes |
| [design.md](design.md) | The three layers, what "owning the runtime" means, the cost of owning it, open questions (design of record) |
| [adapting-frameworks.md](adapting-frameworks.md) | Adapting ruppell to another framework: what an adapter provides, the process, and what the vLLM, SGLang and DLRMv4 adapters needed |
| [gray-parrot/README.md](gray-parrot/README.md) | gray-parrot, the hardware-counter module (off by default): per kernel on counter steps, per step, and device activity over the run; its design |
| [gray-parrot/records.md](gray-parrot/records.md) | gray-parrot's records: `counters.bin`, `device_counters.bin`, `counters.tsv`, `meta.json`'s `counters`, the counter step's field |
| [related-tools.md](related-tools.md) | TraceLens: what it is, what ruppell's files give it, what its models read that the export does not carry yet; and phase coverage |
| [tracelens.md](tracelens.md) | Reading ruppell traces with AMD TraceLens, the analysis recommended in production (`tracelens`, `export --format torch`): what to know when reading its reports |
| [cpu-ops.md](cpu-ops.md) | The CPU op tree (`RUPPELL_CPU_OPS`): aten ops and module scopes on host threads, every kernel to its op; cost |
| [upstream.md](upstream.md) | What of ruppell can go to PyTorch and the ROCm profiler SDK, and what cannot: the SDK's new graph ids, Kineto #1567, PyTorch's capture-time annotations, and where the rest belongs |
