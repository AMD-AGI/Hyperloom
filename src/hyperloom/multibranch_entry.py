# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hand a command line to the multi-branch package, which this package runs by name and never imports.

``hyperloom run``, ``hyperloom final-only``, ``hyperloom conc-sweep``, ``hyperloom review``, ``hyperloom inspect`` and
``hyperloom enablement`` are that package's commands of those names, with one default of ``run`` stated on the command
line handed over: one branch, unless ``--max-branches`` or ``--resume`` is given.  The process is replaced, not
wrapped: its pid and its signals are the command's.
"""

from __future__ import annotations

import sys

from hyperloom.common.python_module import PythonModuleError, exec_python_module, put_interpreter_first_on_path

MULTIBRANCH_MODULE = "hyperloom_multibranch"
_RUN = "run"
#: The options of ``run`` that settle the branch count: the count itself, and the session whose manifest holds one.
_BRANCH_COUNT_OPTIONS = ("--max-branches", "--resume")


def main(argv: list[str]) -> int:
    """Replace this process with the multi-branch command run with ``argv``; 2 when that command cannot be started."""
    if argv[0] == _RUN and not any(_gives_branch_count(arg) for arg in argv[1:]):
        argv = [*argv, "--max-branches", "1"]
    put_interpreter_first_on_path()
    try:
        exec_python_module(MULTIBRANCH_MODULE, argv)
    except PythonModuleError as exc:
        print(f"hyperloom: {exc}", file=sys.stderr)
        return 2
    return 0


def _gives_branch_count(arg: str) -> bool:
    """Whether ``arg`` is ``--max-branches`` or ``--resume`` as that command reads them: abbreviated, or ``--opt=value``.

    A prefix another option shares is refused by that command whatever is added to the command line.
    """
    name = arg.split("=", 1)[0]
    return len(name) > len("--") and any(option.startswith(name) for option in _BRANCH_COUNT_OPTIONS)
