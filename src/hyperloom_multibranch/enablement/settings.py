# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What one ``enablement`` run was asked for."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hyperloom_multibranch.scheduling.settings import Workload


@dataclass(frozen=True)
class EnablementSettings:
    """The combo to enable and where its base launch comes from (``reference_script`` and ``inferencex_commit`` as a
    session's ``RunSettings`` names them), how many hours the run may take (0 for no limit), and the directory it is
    left in, ``None`` for a new one under the workspace."""

    workload: Workload
    max_hours: float
    out: Path | None
    reference_script: str = ""
    inferencex_commit: str = ""


__all__ = ["EnablementSettings"]
