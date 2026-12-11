# Hyperloom 2.0

This branch is where Hyperloom 2.0 is built. It is in development and is not a release: for a released Hyperloom,
use the `main` branch (1.x).

## Layout

| Path | What it holds |
| --- | --- |
| [`hyperloom/`](hyperloom/) | Hyperloom 2.0's own code, a reference design: workflows across campaigns, plugins, and CPU/GPU orchestration |
| `arbor/` | the engine, a git submodule |
| [`hyperloom-1.0/`](hyperloom-1.0/) | Hyperloom 1.x as it was on `main` at `fb59120e6`, kept as a reference to read and to copy from |

- **`hyperloom/`** has the front door and three parts, each a Python package with a page of its own:
  - [`hyperloom/frontdoor/`](hyperloom/frontdoor/): the `hyperloom` command, which runs a campaign on the engine from
    the command line Hyperloom 1.x took;
  - [`hyperloom/workflow/`](hyperloom/workflow/): arranges campaigns into a workflow;
  - [`hyperloom/plugins/`](hyperloom/plugins/): code that plugs in to a campaign at the engine's named places;
  - [`hyperloom/orchestration/`](hyperloom/orchestration/): keeps work that needs a GPU apart from work that does not.
- **`arbor/`** runs one campaign. It is a submodule while both are developed, and it follows the engine's own
  `hyperloom-2.0` branch: `git submodule update --remote arbor` moves it to that branch's tip.
- **`hyperloom-1.0/`** is not built or run from this branch. Change 1.x on `main`, not here. When 2.0 takes code
  from it, the code is copied into `hyperloom/` and changed there.

## Status

In development.

- **The front door runs a campaign:** `hyperloom optimize` reads 1.x's command line, writes the engine's config,
  runs the engine, keeps 1.x's exit codes and launch line, and leaves the files 1.x's readers look for
  (`session_breakdown.json`, `reports/final.*`, `current_setting.sh`). It is tested on a stand-in engine, and the
  engine's own start check accepts the config it writes.
- **Not there yet:** a launch resolved from a recipe, an AgentX workload, `hyperloom check` and `setup`, and the
  other five commands of 1.x, which answer with one line that says so.
  [`hyperloom/frontdoor/`](hyperloom/frontdoor/) has the list.
- **The three parts** are empty packages, each with a page that says what belongs in it.

## Working here

```bash
git clone --branch hyperloom-2.0 https://github.com/AMD-AGI/Hyperloom.git
cd Hyperloom
git submodule update --init arbor      # needs access to the engine's repository
python3 -m pip install -e .
python3 -m pytest tests
```

## Licence

MIT, as Hyperloom 1.x: [`LICENSE`](LICENSE). Every source file carries the two SPDX lines; files that cannot are
listed in [`REUSE.toml`](REUSE.toml). `hyperloom-1.0/` keeps its own `REUSE.toml` and licence files.
