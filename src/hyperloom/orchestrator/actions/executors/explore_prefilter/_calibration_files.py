# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a session's InferaSim calibration is, and whether it passed its check.

The projection reads it (``inferasim_bridge``, ``inferasim_anchors``); ``inferasim_calibration`` writes it.
"""

from __future__ import annotations

import json
from pathlib import Path

DIRNAME = "inferasim_calibration"


def calibration_dir(session_dir: Path) -> Path:
    return Path(session_dir) / DIRNAME


def trusted_calibration(session_dir: Path | None = None) -> str | None:
    """The fitted calibration of the session's stack, or ``None`` when there is none that passed its check."""
    if session_dir is None:
        from hyperloom.inference_optimizer.session.session_binding import bound_session_or_none

        session_dir = bound_session_or_none()
    if session_dir is None:
        return None
    d = calibration_dir(session_dir)
    try:
        report = json.loads((d / "preflight.json").read_text())
    except (OSError, ValueError):
        return None
    path = d / "calibration.json"
    return str(path) if report.get("trusted") and path.is_file() else None
