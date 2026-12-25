# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A way to run a flow of fixed steps in a test's own process: ``driver.run(flow, spawn_fn=inline)``.

A flow's step is a command of its own, which the spec's launch line starts. A test that stands in for what a step
calls (a session, a sweep) needs the step in its own process, where its stand-ins are.
"""

from __future__ import annotations

import shlex
import types
from pathlib import Path

from hyperloom.cli.workflow import fixed
from hyperloom.workflow import awaited, planner, steps


def awaited_steps() -> types.ModuleType:
    """The planner of fixed steps, whose jobs the caller awaits."""
    module = types.ModuleType("fixed_steps_awaited")
    for name in (*planner.REQUIRED, "ENDED", "FAILED"):
        setattr(module, name, getattr(fixed, name))
    module.command_of = lambda spec, state, job: awaited.command(job["kind"], fixed.job_dir(spec, job))
    return module


class _Ran:
    """The handle of a step that ran in this process: it is over."""

    pid = None

    def poll(self) -> int:
        return 0


def inline(spec: dict, node: str, command: str) -> _Ran:
    """Run a step in this process, in place of the spec's launch line. The step is over when this returns, and its
    exit code is in its ``rc``, as the launch line leaves it."""
    out = Path(shlex.split(command)[-1]).parent
    (job,) = steps.plan_of(steps.flow_of(fixed, spec), steps.block_of(out.name))["jobs"]
    try:
        code = fixed.main(fixed.argv_of(spec, job))
    except SystemExit as stopped:
        code = stopped.code if isinstance(stopped.code, int) else 1
    steps.write_text(out / "rc", f"{code}\n")
    return _Ran()
