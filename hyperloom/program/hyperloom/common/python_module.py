# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Put the running interpreter's directory first on ``PATH``."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def put_interpreter_first_on_path() -> None:
    """Make the directory of the running interpreter the first entry of ``PATH``, so a command a child starts by name
    resolves to the one installed beside it."""
    bin_dir = str(Path(sys.executable).parent)
    entries = [item for item in os.environ.get("PATH", "").split(os.pathsep) if item and item != bin_dir]
    os.environ["PATH"] = os.pathsep.join([bin_dir, *entries])
