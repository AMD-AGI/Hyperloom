# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the sections of birdeye's report share: how a number, a percentage and a table are written, and
what a section reads."""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional

from ruppell.birdeye.tables import Sheet

CELL_BREAK = " | "


def _f(v, nd=3) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        if abs(v) >= 1e5:
            return f"{v:,.0f}"
        return f"{v:.{nd}f}"
    return str(v)


def _pct(v, nd=1) -> str:
    return "" if v is None else f"{v:.{nd}f}%"


class Num(str):
    """A column's header whose cells are numbers: _md_table sets the column to the right."""


def _md_table(cols: List[str], rows: List[list], align_right: Optional[set] = None) -> List[str]:
    """A table in markdown. A column is set to the right when its header is a Num, or its place is in
    ``align_right``."""

    def esc(x):
        return str(x).replace("|", "\\|").replace("\n", " ")

    out = [
        "| " + CELL_BREAK.join(cols) + " |",
        "| "
        + CELL_BREAK.join(
            "---:" if (align_right and i in align_right) or isinstance(c, Num) else "---" for i, c in enumerate(cols)
        )
        + " |",
    ]
    out += ["| " + CELL_BREAK.join(esc(x) for x in r) + " |" for r in rows]
    return out


def _recs(sheet: Sheet, n: Optional[int] = None) -> List[dict]:
    """A sheet's rows by column name (its first ``n``): the report reads a cell by what it is called, so a
    column added to a table, or moved in it, changes nothing here."""
    return [dict(zip(sheet.columns, r)) for r in (sheet.rows if n is None else sheet.rows[:n])]


def _trunc(s: str, n: int = 90) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 3] + "..."


@dataclasses.dataclass(frozen=True)
class Doc:
    """What a section of the report reads: where the numbers come from, birdeye's result, and what was asked."""

    info: dict
    res: dict
    opts: dict
    analysis_commit: Optional[str]

    @property
    def sheets(self) -> Dict[str, Sheet]:
        return self.res["sheets"]

    @property
    def summary(self) -> dict:
        return self.res["summary"]

    @property
    def top(self) -> int:
        """How many rows a table of the report shows."""
        return int(self.opts.get("top", 30))
