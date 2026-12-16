# Backbone tier table

Consulted from Step 3 of [`../SKILL.md`](../SKILL.md). Tiers are assigned by blast radius and by how
a failure surfaces, not by file size or churn.

| Tier | File | Blast radius / failure mode |
|---|---|---|
| 1 | `scheduling/lifecycle.py`, `scheduling/stops.py`, `scheduling/close.py`, `scheduling/final.py` | The session's phases, why it stops, the commit FINAL hands on and what CLOSE exports. A fault ends every session, or hands on the wrong commit while the run looks green |
| 1 | `rulegate/service.py`, `rulegate/baseline.py`, `rulegate/rules.py` | The bar PRELUDE sets, the accuracy gate and the commit-or-refuse decision every gain is read from. A wrong answer is silent: the session finishes and its conclusion is inverted |
| 1 | `session/layout.py` | The one source of every path in a session directory, which resume, `final-only` and readers outside the repo open |
| 1 | `hyperloom/cli/main.py`, `hyperloom/cli/options.py`, `hyperloom/cli/session.py` | The `hyperloom` entry point, the options of `run` and their checks, and the session command. A fault stops every session before its directory exists |
| 2 | `rounds/workload/workload_envs.py`, `workload/agentx_switch.py`, `workload/framework_runtime.py` | Single source of the rendered point YAML that `rounds/suite/config.py` turns into the round's inference_suite launch (`launch.json`, layered on the session's frozen `base_launch.json`); `seal_server_argv` settles the arg string. Divergence invalidates the A/B while both runs look healthy |
| 2 | `rounds/grid/grid_runner.py`, `grid/capability_probe.py`, `grid/round_report.py`, `grid/variant_rows.py` | Shared by explore and sweep |
| 2 | `hyperloom_common/llm/llm_config.py`, `common/perf_metric.py` | Gateway env resolution and client construction for every role; `graded_axes_of` is what the gain math and the session breakdown grade against |
| 2 | `hyperloom/frameworks/framework_paths.py` | Three non-interchangeable resolvers. Patches land in the wrong tree, or the session optimizes a tree it is not measuring |
| 2 | `kernelforge/cli/`, `kernelforge/config/` | Dispatched as `python -m kernelforge.cli` — a subprocess contract |
| 3 | everything else | one round helper, one agent tool, one KB view |

## Tiering a file not in the table

Applies to new files too.

```
Q1 — If this file raises at import time, does `hyperloom run`
     still reach the point of creating a session directory?
                                                      → NO  → Tier 1

Q1b — Is it reached not by import but by NAME at runtime — an entry in
     a registry or catalogue a session resolves while it runs?
     Name-resolved wiring fails mid-session, not at startup, so it is
     Tier 1 even though nothing imports it.
                                                      → YES → Tier 1

Q2 — Does it decide, persist, or read the number the rule gate commits
     or refuses a candidate on, or FINAL chooses by — the baseline anchor,
     the graded comparison, or the record that stores the outcome?
     → YES → Tier 1 (a wrong answer here is silent: the run finishes
        green and the conclusion is inverted)

Q3 — Is it a contract with more than one owner: a schema written to disk
     and read by a different module (session_breakdown.json, the session
     manifest), a constant set duplicated across a layer boundary, or a
     subprocess command line one package builds and another parses
     (python -m kernelforge.cli, install.sh)?
     → YES → Tier 2 (both sides must move in the same PR; a one-sided
        change type-checks and imports fine)

Q4 — Does it touch a live framework tree, a GPU lane, or a server
     process — i.e. does its failure survive the round that caused it?
     → YES → Tier 2 minimum, regardless of size

Otherwise → Tier 3 (one round helper, one agent tool, one KB view).
```

Q1b is the one that bites here. A renamed class or a wrong factory argument behind a name-resolved
entry fails hours into a session, when that entry is first reached. Grep the class name, not just
the symbol.

## Risk of a pull request

[`../risk.py`](../risk.py) grades the changed paths, both ends of a rename, into `risk.txt`, the floor of the card's
`Risk:`. A Tier 1
file above is `high`, a Tier 2 file `medium`. A test (under a `tests/` directory, `test_*.py`,
`conftest.py`) is `low` wherever it sits. Any other path takes the highest risk among the rows below
whose glob matches it (`*` crosses `/`); a path no row matches is `medium`.

| Risk | Globs | Why |
|---|---|---|
| high | `.github/*` | CI workflows, CODEOWNERS and the review bot: the checks every later PR is judged by |
| high | `.claude/*` | the reviewer's own instructions and its sibling skills |
| high | `scripts/code_metrics*.py`, `scripts/pr_hygiene.py`, `scripts/ci_code_changed.py`, `.importlinter`, `.pre-commit-config.yaml`, `.gitleaks.toml` | the gates, and what decides which of them run |
| high | `pyproject.toml`, `docs/compatibility.rst` | dependency pins and gate limits (rule X7) |
| high | `*install*.sh`, `*local_setup.sh` | install and launch scripts: they run only on GPU hosts, and pr-hygiene sizes them at zero |
| high | `*rounds/configs/baseline_*` | the baseline benchmark configs every gain is measured against |
| medium | `AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`, `docs/contributing/*` | the authoring contract agents load |
| medium | `docs/reference/*` | the flag, variable and artifact references operators and agents look up while running a session |
| medium | `.env.template`, `examples/skills/*`, `examples/*/SKILL.md` | copied to `.env` at install; agent skills amd/skills federates or the wheel installs (`pyproject.toml`) |
| medium | `src/*`, `hyperloom/*` | runtime code, and the prompts and skills agents load at runtime |
| low | `docs/*`, `examples/*`, `*.md`, `LICENSE*`, `LICENSES/*`, `REUSE.toml`, `.gitignore`, `.editorconfig` | prose and metadata nothing executes |
