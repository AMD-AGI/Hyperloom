# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where PyTorch's TunableOp reads the results file ``PYTORCH_TUNABLEOP_FILENAME`` names, and putting a table there.

Named through the variable, the file is read once per process with the process's device ordinal put into the name
(``TuningContext::SetFilename(name, insert_device_ordinal=true)``): in place of ``%d``, else before the last dot of the
whole path, else at the end. ``t.csv`` is read as ``t0.csv`` on device 0 and ``t7.csv`` on device 7 (measured on
PyTorch 2.9.1), so a table a server loads has to be on disk under the name of every ordinal its processes may hold.
"""

from __future__ import annotations

import shutil
from pathlib import Path

#: The ordinals a process on one node may hold: the ordinal counts the devices the process sees, so a server on N cards
#: reads 0..N-1.
DEVICE_ORDINALS = range(8)


def device_table_path(value: str, ordinal: int) -> Path:
    """The file TunableOp reads for ``PYTORCH_TUNABLEOP_FILENAME=value`` on device ``ordinal``."""
    if "%d" in value:
        return Path(value.replace("%d", str(ordinal), 1))
    dot = value.rfind(".")
    return Path(f"{value}{ordinal}" if dot < 0 else f"{value[:dot]}{ordinal}{value[dot:]}")


def place_device_tables(table: Path) -> list[Path]:
    """Copy ``table`` to the name each device ordinal reads it under, so the variable can name ``table`` itself."""
    placed = [device_table_path(str(table), ordinal) for ordinal in DEVICE_ORDINALS]
    for target in placed:
        shutil.copyfile(table, target)
    return placed
