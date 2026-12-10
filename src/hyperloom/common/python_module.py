# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Replace this process with a Python module run by the running interpreter."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


class PythonModuleError(Exception):
    """The module is not installed, or the interpreter could not be started."""


def put_interpreter_first_on_path() -> None:
    """Make the directory of the running interpreter the first entry of ``PATH``, so a command a child starts by name
    resolves to the one installed beside it."""
    bin_dir = str(Path(sys.executable).parent)
    entries = [item for item in os.environ.get("PATH", "").split(os.pathsep) if item and item != bin_dir]
    os.environ["PATH"] = os.pathsep.join([bin_dir, *entries])


def exec_python_module(module: str, argv: list[str]) -> None:
    """Replace this process with ``python -m module argv`` on the running interpreter; raises
    :class:`PythonModuleError` when the module is not installed or the interpreter cannot start, and otherwise does not
    return.

    The module is looked up on ``sys.path``, not as a console script on ``PATH``: a ``pip install --target`` workspace
    puts its console scripts in a ``bin`` directory that no ``PATH`` names.  A missing module is refused here, before
    the exec, so a caller that must end with its own refusal (the hosted entry's final ``exit.json``) can.
    """
    if importlib.util.find_spec(module) is None:
        raise PythonModuleError(f"the {module} package is not installed")
    try:
        os.execv(sys.executable, [sys.executable, "-m", module, *argv])
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise PythonModuleError(f"could not start {sys.executable} -m {module}: {reason}") from None
