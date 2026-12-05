# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hand a command line to the multi-branch package, which this package runs by name and never imports.

``hyperloom run`` and ``hyperloom final-only`` are that package's ``run`` and ``final-only``.  The process is replaced,
not wrapped: its pid and its signals are the session's.
"""

from __future__ import annotations

import sys

from hyperloom.common.console_script import ConsoleScriptError, exec_console_script, put_interpreter_first_on_path

#: ``hyperloom-multibranch`` whose ``run`` defaults to one branch.
MULTIBRANCH_COMMAND = "hyperloom-multibranch-solo"


def main(argv: list[str]) -> int:
    """Replace this process with the multi-branch command run with ``argv``; 2 when that command cannot be started."""
    put_interpreter_first_on_path()
    try:
        exec_console_script(MULTIBRANCH_COMMAND, argv)
    except ConsoleScriptError as exc:
        print(f"hyperloom: {exc}", file=sys.stderr)
        return 2
    return 0
