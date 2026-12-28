# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which of the root's measured tests the baseline is read from, and whether two of them agree."""

from __future__ import annotations

from collections.abc import Sequence

from hyperloom.common.gain_math import gain_pct
from hyperloom.contracts.blackboard.records import TestRecord

__all__ = ["agree", "without_warm_up"]

_HIT = "hit"


def without_warm_up(measured: Sequence[TestRecord]) -> tuple[TestRecord, ...]:
    """``measured`` without its first test when that one warmed the compiled-code cache up for the others: it lacked a
    kind one of them found there, so it compiled while it was measured what no later test of the session compiles. A
    cache no test found filled is the same for every test, and leaves none out."""

    if not measured:
        return ()
    first, *later = measured
    found = frozenset[str]().union(*(_kinds_found(record) for record in later))
    stated = first.result is not None and bool(first.result.jit_cache)
    return tuple(later) if stated and found - _kinds_found(first) else tuple(measured)


def agree(values: Sequence[float], within_pct: float) -> bool:
    """Whether the highest of ``values`` is at most ``within_pct`` above the lowest."""

    apart = gain_pct(max(values), min(values))
    return apart is not None and apart <= within_pct


def _kinds_found(record: TestRecord) -> frozenset[str]:
    states = () if record.result is None else record.result.jit_cache
    return frozenset(state.kind for state in states if state.state == _HIT)
