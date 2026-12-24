# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A way to run a flow of fixed steps in a test's own process: ``driver.run(flow, spawn_fn=inline)``.

A flow's step is a command of its own, which the spec's launch line starts. A test that stands in for what a step
calls (a session, a sweep) needs the step in its own process, where its stand-ins are.
"""

from __future__ import annotations

import shlex
from pathlib import Path

from hyperloom.workflow import fixed
from hyperloom.workflow.steps import make_dirs, write_text


class _Ran:
    """The handle of a step that ran in this process: it is over."""

    pid = None

    def poll(self) -> int:
        return 0


def step_argv(spec: dict, command: str) -> list[str]:
    """The arguments of the step that ``command`` runs (``fixed.argv_of``): the command names the step's script,
    whose folder is the step's."""
    out = Path(shlex.split(command)[-1]).parent
    kinds = {f"s{k}-{block['id']}": block["block"] for k, block in enumerate(spec["_flow"])}
    return fixed.argv_of(spec, {"id": out.name, "kind": kinds[out.name]})


def inline(spec: dict, node: str, command: str) -> _Ran:
    """Run a step in this process, in place of the spec's launch line. The step is over when this returns, and its
    exit code is in its ``rc``, as the launch line leaves it."""
    argv = step_argv(spec, command)
    out = Path(argv[-1])
    make_dirs(out)
    try:
        code = fixed.main(argv)
    except SystemExit as stopped:
        code = stopped.code if isinstance(stopped.code, int) else 1
    write_text(out / "rc", f"{code}\n")
    return _Ran()
