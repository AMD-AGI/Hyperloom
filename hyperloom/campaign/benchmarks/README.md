# Benchmarks: each studied once, for every campaign on it

One directory per benchmark a campaign is judged on: `benchmarks/<benchmark>-<workload>/`, written by the `benchmark`
family's `study` skill (`.claude/skills/benchmark/`) and reviewed by the benchmark's owners.

| File | What it holds |
| --- | --- |
| `README.md` | the index: the benchmark, its documents and revision, who reviewed the study, each file's status, the open asks |
| `rules.yaml` | the rules a change could break: what each fixes, forbids or requires, its source, and who checks it (a host's gate, Arbor's gate, a validator, or nobody) |
| `reference.md` | the reference configuration and its published number, and how to measure it on a campaign's node |
| `metric.md` | the official metric, the secondary ones, the operating points, how many runs a claim needs, and what makes a run valid |

- **Checking a study:** `python3 -m arbor.benchmarks check benchmarks/<name>`.
- **How a campaign uses it:**
  - a pack lists `benchmark:study` as a `run` skill of the `benchmark` chapter (`docs/packs.md`);
  - its config names the study with `"benchmark": "<name>"`, else the pack's name is used;
  - the dossier's part 4 copies the rules in.
- **Why one study:** a benchmark's rules do not change with the campaign, so every campaign on it reads the same study,
  and its owners correct it in one place.
