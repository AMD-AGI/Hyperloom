# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Reading what a grid round left on disk: its measurement and its server log."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inference_suite.contracts.layout import SERVER_LOG

from ..round_folder import RoundFolder
from ..benchmark_result import extract_benchmark_measurement
from .grid_base import WARMUP_ROUND_DIR


def record_round(run_dir: Path) -> dict[str, Any]:
    """Write what the host derives from the round in ``run_dir`` and return the round's measurement.

    ``gpu_metrics.json`` goes into the round directory holding the run_dir.
    """
    RoundFolder.read(run_dir).write_gpu_metrics(run_dir.parent)
    return extract_benchmark_measurement(run_dir)


def _existing_log_path(path: Path) -> str | None:
    """Return ``path`` as a string when it exists, else ``None``."""
    return str(path) if path.exists() else None


def measurement_server_log_path(
    server_log: Path,
    workspace: Path | None = None,
    *,
    slot: Path | None = None,
) -> str | None:
    """Return the server log attributable to this variant's measurement."""
    owning_slot = slot or server_log.parent
    direct = _existing_log_path(server_log)
    if not direct and workspace is not None:
        direct = _existing_log_path(workspace / SERVER_LOG)
    if direct:
        return direct
    warmup_dir = owning_slot / WARMUP_ROUND_DIR
    try:
        candidates = [p for d in (owning_slot, warmup_dir) for p in d.glob("*/server.log") if p.is_file()]
    except OSError:
        candidates = []
    if not candidates:
        return None
    try:
        return str(max(candidates, key=lambda path: path.stat().st_mtime))
    except OSError:
        return None
