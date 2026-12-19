# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""AMD compute-partition modes (SPX/DPX/QPX/CPX) as an observed session property."""

from __future__ import annotations

import json
import subprocess
from typing import Sequence


#: Compute-partition mode -> partitions per card. Both gfx942 and gfx950 boards
#: carry eight XCDs, so the ladder is the same width on each. Used to interpret a
#: mode name; the per-partition CU count and memory are the partitioned device's.
MODE_PARTITION_COUNTS: dict[str, int] = {
    "SPX": 1,
    "DPX": 2,
    "QPX": 4,
    "CPX": 8,
}

_READ_TIMEOUT_S = 30.0


class PartitionError(RuntimeError):
    """Raised when the compute-partition modes cannot be read."""


def _amd_smi_json(args: Sequence[str]) -> object:
    """Run a read-only ``amd-smi`` subcommand with ``--json`` and parse it."""
    cmd = ["amd-smi", *args, "--json"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_READ_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise PartitionError("amd-smi not found; reading compute partitioning needs it on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise PartitionError(f"amd-smi {' '.join(args)} timed out after {_READ_TIMEOUT_S}s") from exc
    if proc.returncode != 0:
        raise PartitionError(f"amd-smi {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()}")
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:
        raise PartitionError(f"amd-smi {' '.join(args)} returned unparseable JSON") from exc


def read_partition_modes() -> dict[int, str]:
    """Read the live compute-partition mode of every GPU."""
    payload = _amd_smi_json(["partition"])
    rows: list[dict] = []
    if isinstance(payload, dict):
        raw_rows = payload.get("current_partition")
        if isinstance(raw_rows, list):
            rows = [r for r in raw_rows if isinstance(r, dict)]
    modes: dict[int, str] = {}
    for row in rows:
        try:
            gpu_id = int(row.get("gpu_id"))
        except (TypeError, ValueError):
            continue
        mode = str(row.get("accelerator_type") or "").strip().upper()
        if mode:
            modes[gpu_id] = mode
    if not modes:
        raise PartitionError("amd-smi partition reported no compute-partition state")
    return modes


__all__ = [
    "MODE_PARTITION_COUNTS",
    "PartitionError",
    "read_partition_modes",
]
