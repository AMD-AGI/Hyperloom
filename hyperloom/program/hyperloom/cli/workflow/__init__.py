# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The fixed-step planner and jobs of ``hyperloom workflow``, and the records they exchange."""

from __future__ import annotations

from pathlib import Path

from hyperloom_common.jsonio import read_json

RESULT = "result.json"
NEEDS = "_needs"


def read_artifact(path: Path) -> dict | None:
    """Optional results that are not UTF-8 JSON objects add nothing to a step's exit code."""
    try:
        return read_json(path, require_dict=True)
    except UnicodeDecodeError:
        return None
