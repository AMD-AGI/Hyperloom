# SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tuned-config lookups aiter reports in a server log: the GEMM shapes it missed and hit, and the tables it read."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

Shape = tuple[int, int, int]

# Emitted by aiter on every tuned-config lookup miss, naming the table consulted.
_AITER_SHAPE_MISS_RE = re.compile(
    r"shape is M:(\d+), N:(\d+), K:(\d+)(?:[^\n]*?)not found tuned config in (\S+?),",
)
# Emitted by aiter (only under AITER_LOG_TUNED_CONFIG) on a lookup hit.
_AITER_SHAPE_HIT_RE = re.compile(
    r"shape is M:(\d+), N:(\d+), K:(\d+)[^\n]*?found padded_M: (\d+)",
)
# The table-qualified form is used only when attributing hits to one candidate, so it has to reach the table name;
# everything between stays unconstrained.
_AITER_SHAPE_HIT_TABLE_RE = re.compile(
    r"shape is M:(\d+), N:(\d+), K:(\d+)[^\n]*?found padded_M: (\d+)[^\n]*? in (\S+?)\s*,",
)


def parse_aiter_shape_lookups(log_text: str) -> tuple[set[Shape], set[Shape]]:
    """Return the ``(missed, hit)`` GEMM shapes aiter reported in a server log."""
    missed = {(int(m), int(n), int(k)) for m, n, k, _table in _AITER_SHAPE_MISS_RE.findall(log_text or "")}
    hit = {(int(m), int(n), int(k)) for m, n, k, _padded in _AITER_SHAPE_HIT_RE.findall(log_text or "")}
    return missed, hit


def parse_aiter_shape_lookups_for_tables(
    log_text: str,
    table_names: Iterable[str | Path],
) -> tuple[set[Shape], set[Shape]]:
    """Return lookups attributed to the named tuned-config tables."""
    wanted = {Path(name).name for name in table_names if str(name).strip()}
    missed = {
        (int(m), int(n), int(k))
        for m, n, k, table in _AITER_SHAPE_MISS_RE.findall(log_text or "")
        if Path(table).name in wanted
    }
    hit = {
        (int(m), int(n), int(k))
        for m, n, k, _padded, table in _AITER_SHAPE_HIT_TABLE_RE.findall(log_text or "")
        if Path(table).name in wanted
    }
    return missed, hit


def parse_aiter_consulted_tables(log_text: str) -> set[str]:
    """Return the tuned-config files the runtime actually looked in."""
    missed = {table for _m, _n, _k, table in _AITER_SHAPE_MISS_RE.findall(log_text or "")}
    hit = {table for _m, _n, _k, _padded, table in _AITER_SHAPE_HIT_TABLE_RE.findall(log_text or "")}
    return missed | hit
