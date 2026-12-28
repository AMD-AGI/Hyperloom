# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""AMD compute-partition modes (SPX/DPX/QPX/CPX) as an observed session property."""

from __future__ import annotations

from hyperloom_common.amd_smi import AmdSmiError, read_amd_smi_json


#: Compute-partition mode -> partitions per card. Both gfx942 and gfx950 boards
#: carry eight XCDs, so the ladder is the same width on each. Used to interpret a
#: mode name; the per-partition CU count and memory are the partitioned device's.
MODE_PARTITION_COUNTS: dict[str, int] = {
    "SPX": 1,
    "DPX": 2,
    "QPX": 4,
    "CPX": 8,
}


class PartitionError(RuntimeError):
    """Raised when the compute-partition modes cannot be read."""


def read_partition_modes() -> dict[int, str]:
    """Read the live compute-partition mode of every GPU."""
    try:
        payload = read_amd_smi_json("partition")
    except AmdSmiError as exc:
        raise PartitionError(str(exc)) from exc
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
