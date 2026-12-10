# Hyperloom 2.0

This branch is where Hyperloom 2.0 is built. It is in development and is not a release: for a released Hyperloom,
use the `main` branch (1.x).

## Layout

| Path | What it holds |
| --- | --- |
| [`hyperloom/`](hyperloom/) | Hyperloom 2.0's own code, a reference design: workflows across campaigns, plugins, and CPU/GPU orchestration |
| `arbor/` | the engine, a git submodule |
| [`hyperloom-1.0/`](hyperloom-1.0/) | Hyperloom 1.x as it was on `main` at `fb59120e6`, kept as a reference to read and to copy from |

- **`hyperloom/`** has three parts, each a Python package with a page of its own:
  - [`hyperloom/workflow/`](hyperloom/workflow/): arranges campaigns into a workflow;
  - [`hyperloom/plugins/`](hyperloom/plugins/): code that plugs in to a campaign at the engine's named places;
  - [`hyperloom/orchestration/`](hyperloom/orchestration/): keeps work that needs a GPU apart from work that does not.
- **`arbor/`** runs one campaign. It is a submodule while both are developed, and it follows the engine's own
  `hyperloom-2.0` branch: `git submodule update --remote arbor` moves it to that branch's tip.
- **`hyperloom-1.0/`** is not built or run from this branch. Change 1.x on `main`, not here. When 2.0 takes code
  from it, the code is copied into `hyperloom/` and changed there.

## Status

A scaffold: the layout, an empty package for each part, and one test that the packages import. Nothing is built yet.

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
