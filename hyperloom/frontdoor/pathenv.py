# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The command path of what a run starts.

A server is started by its command's name (``vllm``, ``python3``), and the engine's scripts call the eval's command
by name too. Those are the console scripts of the Python the framework is installed in, which is the Python that
runs ``hyperloom optimize``: the front door refuses any other. They sit in that Python's own directory, which is on
``PATH`` only when its environment was activated, and a run may be started by the Python's full path with no
activation. So what a run starts gets that directory first on its ``PATH``, as Hyperloom 1.x put it at every
launch.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def with_this_python(path: str, executable: str | None = None) -> str:
    """``path``, a ``PATH`` value, with the directory of the Python that runs this command first. The directory is
    the one the Python was started from, not where a link leads: an environment's commands are beside its own
    ``python``. A ``path`` that begins with it already is returned as it is."""
    here = str(Path(executable or sys.executable).parent)
    parts = [part for part in path.split(os.pathsep) if part]
    if parts and parts[0] == here:
        return path
    return os.pathsep.join([here, *parts])


__all__ = ["with_this_python"]
