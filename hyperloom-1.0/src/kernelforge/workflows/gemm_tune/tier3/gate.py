# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Decide whether a generated tuner may run.

The gate requires an uncovered result, sufficient demand, and describable
keys. It returns reasons so callers can distinguish routing,
coverage, and configuration failures.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any


from .coverage import CoverageGap

log = logging.getLogger(__name__)

DEFAULT_MIN_MISSES = 25


@dataclass
class GateDecision:
    """Whether to attempt a generated tuner, and what decided it."""

    allowed: bool
    gap: CoverageGap | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "table": self.gap.table if self.gap else None,
            "reasons": list(self.reasons),
        }


def should_generate(gaps: list[CoverageGap]) -> GateDecision:
    """Pick the one gap worth generating a tuner for, if any."""
    reasons: list[str] = []
    for gap in sorted(gaps, key=lambda g: -g.miss_count):
        if not gap.warrants_generated_tuner:
            reasons.append(
                f"{gap.table}: {gap.kind} -- a tuner for this exists and was not "
                f"routed to, so the fix is there and not a generated one"
            )
            continue
        if gap.miss_count < DEFAULT_MIN_MISSES:
            reasons.append(f"{gap.table}: {gap.miss_count} misses is below the floor of {DEFAULT_MIN_MISSES}")
            continue
        if not gap.key_schema:
            reasons.append(f"{gap.table}: no key schema to write a tuner against")
            continue
        log.warning(
            "tier3: generating a tuner for %s (%d misses over %d keys) -- %s",
            gap.table,
            gap.miss_count,
            gap.distinct_keys,
            gap.reason,
        )
        return GateDecision(True, gap, [f"{gap.table}: {gap.reason}"])

    if not gaps:
        reasons.append("no coverage gaps in this run")
    return GateDecision(False, None, reasons)
