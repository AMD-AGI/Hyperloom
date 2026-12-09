# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Replace this process with a console script of the environment the running interpreter belongs to."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


class ConsoleScriptError(Exception):
    """The console script is not installed, or could not be started."""


def put_interpreter_first_on_path() -> None:
    """Make the directory of the running interpreter the first entry of ``PATH``, so a console script resolves to the
    one installed beside it."""
    bin_dir = str(Path(sys.executable).parent)
    entries = [item for item in os.environ.get("PATH", "").split(os.pathsep) if item and item != bin_dir]
    os.environ["PATH"] = os.pathsep.join([bin_dir, *entries])


def exec_console_script(command: str, argv: list[str]) -> None:
    """Replace this process with ``command argv``, found on ``PATH``; raises :class:`ConsoleScriptError` when it is
    not installed or cannot start, and otherwise does not return."""
    if shutil.which(command) is None:
        raise ConsoleScriptError(f"the {command} command is not installed")
    try:
        os.execvp(command, [command, *argv])
    except OSError as exc:
        raise ConsoleScriptError(f"could not start {command}: {exc.strerror or type(exc).__name__}") from None
