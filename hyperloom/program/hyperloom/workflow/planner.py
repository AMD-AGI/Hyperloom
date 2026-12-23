# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A workflow's planner: the code that knows what the work is.

The runner in this package starts jobs, keeps the record of a run and carries on after a stop. It decides nothing
about the work itself. Every such decision is a call into a planner: which jobs a block has, the command of a job,
what a job left behind, how a result is booked, whether a merge is accepted, what a block taught, and how far the
whole run is.

A planner is a module with the functions in ``REQUIRED``. Each takes the spec, and most take the state too, as
plain dictionaries the planner itself defines. The runner reads these keys of them, and no others:

- **of the spec:** ``_workdir``, ``_flow`` (each block's ``id`` and ``block``), ``nodes``, ``launch``,
  ``launch_by_node``, ``measure.job_hours``, ``until``, ``name``; and the runner's own, ``handover``;
- **of a job:** ``id`` (it starts with ``s<block number>-``) and ``kind``. A job that names a ``node``, or
  another job by ``of`` or ``after``, is refused: the runner places no job and chains none;
- **of the state:** ``step``, ``log``, ``jobs``, ``ended_early``;
- **of a status:** ``booked`` and ``of``: how much of the run is done, of how much, as the planner counts it.

A planner is named by a module name (``package.module``, importable from ``sys.path``). The name comes from the
command line, else from ``HYPERLOOM_WORKFLOW_PLANNER``.
"""

from __future__ import annotations

import importlib
import os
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
    "status",  # book, status: how far the run is
    "render",  # status: the same, as text
)

#: The names a planner may give, and what the runner takes when it gives none.
DEFAULTS = {
    "ENDED": "ended",  # a job's state when it ended well
    "FAILED": "failed",  # and when it did not
    "JOB_HOURS": {},  # the bound of each kind of job, in hours
    "UNTIL": ("all_booked", "none"),  # when a run ends early; the first is the default
    "AWAITED": False,  # whether the process that drives the flow runs its jobs itself, and no launch line can
}


class NoPlanner(SystemExit):
    """No planner was named, or the one named cannot be used."""


def load(name: str | None = None) -> ModuleType:
    """The planner ``name`` says, checked: a module name; without one, what the environment names."""
    name = name or os.environ.get(ENV)
    if not name:
        raise NoPlanner(f"no planner: name one with --planner, or in {ENV} (a module name)")
    try:
        module = importlib.import_module(name)
    except (ImportError, TypeError, ValueError) as exc:  # no such module, or a name that is no module's
        raise NoPlanner(f"the planner {name} does not load: {exc}") from exc
    missing = [x for x in REQUIRED if not callable(getattr(module, x, None))]
    if missing:
        raise NoPlanner(f"{name} is no planner: it has no {', '.join(missing)} (hyperloom/workflow/planner.py)")
    return module


def constant(module: ModuleType, name: str):
    """A name the planner may give (``DEFAULTS``): its own, else the runner's."""
    return getattr(module, name, DEFAULTS[name])


__all__ = ["DEFAULTS", "ENV", "REQUIRED", "NoPlanner", "constant", "load"]
