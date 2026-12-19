# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Markdown for the RSI reports CLOSE writes: a table, and the mark of a missing value."""

from __future__ import annotations

from collections.abc import Sequence

NOT_AVAILABLE = "n/a"


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    """``headers`` and ``rows`` as the lines of a markdown table."""

    def line(cells: Sequence[object]) -> str:
        return "| " + " | ".join(str(cell) for cell in cells) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)]


__all__ = ["NOT_AVAILABLE", "table"]
