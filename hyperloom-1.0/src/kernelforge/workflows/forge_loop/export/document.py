# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kernel Forge's run logs as one document, ``{"runs": [...]}``, for the ``kernelforge-v1`` mapping.

A log root may hold any number of plain ``kernelforge forge-loop`` runs (``forge_loop``). Each run yields one unit
per candidate it archived, in iteration order: seq N for the candidate iteration N measured, which is the one
candidate of that round whatever the round's width. A run, or a candidate, whose logs cannot be read yields one unit
holding ``read_error``, which the mapping skips with that reason.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kernelforge.workflows.forge_loop.export.forge_loop import forge_loop_runs


def normalize(roots: Sequence[Path]) -> dict[str, list[Any]]:
    """Return ``{"runs": [...]}``: every unit of every run under each root, roots in the order given."""

    return {"runs": [unit for root in roots for unit in forge_loop_runs(root)]}


def write_document(document: dict[str, list[Any]], output: Path) -> None:
    """Write ``document`` to ``output``."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
