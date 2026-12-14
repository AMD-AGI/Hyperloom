# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A workflow's planner: the code that knows what the work is.

The runner in this package starts jobs, keeps the record of a run and carries on after a stop. It decides nothing
about the work itself. Every such decision is a call into a planner: which jobs a block has, the command of a job,
what a job left behind, how a result is booked, whether a merge is accepted, what a block taught, and how far the
whole run is.

A planner is a module with the functions in ``REQUIRED``. Each takes the spec, and most take the state too, as
plain dictionaries the planner itself defines. The runner reads these keys of them, and no others:

- **of the spec:** ``_workdir``, ``_flow`` (each block's ``id``, ``block``, ``round``), ``_state`` (the planner's own
  state file, when it keeps one), ``nodes``, ``launch``, ``launch_by_node``, ``measure.job_hours``, ``until``,
  ``name``; and the runner's own three, ``go_ahead``, ``reattach`` and ``handover``;
- **of a job:** ``id`` (it starts with ``s<block number>-``), ``kind``, ``node``, ``of`` (the job it closes),
  ``after: prepare``, ``point`` and ``recipe`` (two jobs with the same pair are repeats of one another);
- **of the state:** ``step``, ``log``, ``jobs``, ``candidate``, ``ended_early``;
- **of a status:** ``beaten_or_on_par``, ``of``.

A planner is named by a module name (``package.module``, importable from ``sys.path``) or by the path of a
``.py`` file. The name comes from the command line, else from ``HYPERLOOM_WORKFLOW_PLANNER``.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

ENV = "HYPERLOOM_WORKFLOW_PLANNER"

#: What the runner calls, and in which step.
REQUIRED = (
    "load_spec",  # every step: the spec file as a dictionary, with "_workdir" and "_flow"
    "new_state",  # init: the state before the first block
    "plan_block",  # plan: the jobs of a block, from the state before it
    "block_hash",  # plan: what a block is, so that a block changed after it started is refused
    "job_dir",  # job: the folder of a job
    "note_file",  # job: what a job is handed before it starts
    "command_of",  # job: the command a job runs on its node
    "collect",  # job: what a job's folder says once the job has ended
    "book",  # book: one ended job into the state
    "accept_merge",  # book: whether a merge block's tree is taken, and why not
    "learn",  # book: what the block taught
    "write_lists",  # book: what was learned, as files
    "notes",  # book: what the next jobs are told
    "status",  # gate, book, status: how far the run is
    "render",  # status: the same, as text
)

#: What a planner may have beside them: a fixed list of steps, for a spec that names no blocks of its own.
OPTIONAL = (
    "steps",  # the names of the fixed steps; the last one is the end, and no step
    "plan",  # plan: the jobs of a fixed step, as plan_block gives a block's
    "check_steps",  # a run that began under one list of steps goes on under it
    "ROUND",  # the round of each fixed step, by its name
)

#: The names a planner may give, and what the runner takes when it gives none.
DEFAULTS = {
    "PENDING": "pending",  # a job's state before it is started
    "RUNNING": "running",  # while it runs
    "ENDED": "ended",  # when it ended well
    "FAILED": "failed",  # and when it did not
    "JOB_HOURS": {},  # the bound of each kind of job, in hours
    "UNTIL": ("all_beaten_or_on_par", "none"),  # when a run ends early; the first is the default
}


class NoPlanner(SystemExit):
    """No planner was named, or the one named cannot be used."""


def load(name: str | None = None) -> ModuleType:
    """The planner ``name`` says, checked: a module name or a ``.py`` path; without one, what the environment names."""
    name = name or os.environ.get(ENV)
    if not name:
        raise NoPlanner(f"no planner: name one with --planner, or in {ENV} (a module name, or the path of a .py file)")
    try:
        module = _from_file(Path(name)) if name.endswith(".py") else importlib.import_module(name)
    except (ImportError, OSError) as exc:
        raise NoPlanner(f"the planner {name} does not load: {exc}") from exc
    missing = [x for x in REQUIRED if not callable(getattr(module, x, None))]
    if missing:
        raise NoPlanner(f"{name} is no planner: it has no {', '.join(missing)} (hyperloom/workflow/planner.py)")
    return module


def _from_file(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"hyperloom_workflow_planner_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"{path} is no Python module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


def constant(module: ModuleType, name: str):
    """A name the planner may give (``DEFAULTS``): its own, else the runner's."""
    return getattr(module, name, DEFAULTS[name])


__all__ = ["DEFAULTS", "ENV", "OPTIONAL", "REQUIRED", "NoPlanner", "constant", "load"]
