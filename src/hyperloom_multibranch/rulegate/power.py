# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's power budget: what a test's serving cards drew over its measured rounds, and why a budget refuses it.

A budget is a ceiling on what was measured. Nothing here sets a card.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The round metrics a budget reads: the sum of the serving cards' mean power over the round's measured window, and the
#: highest card's.
GPU_POWER_TOTAL_W = "gpu_power_total_w"
GPU_POWER_MAX_W = "gpu_power_max_w"

#: Why a budget refuses a test, by the names :func:`hyperloom.common.perf_metric.power_veto_reason` gives them: no
#: usable reading, a card over the per-card ceiling, the cards' sum over the total one.
POWER_UNMEASURED = "power_unmeasured"
GPU_POWER_BUDGET_EXCEEDED = "gpu_power_budget_exceeded"
POWER_BUDGET_EXCEEDED = "power_budget_exceeded"
#: Every reason a power budget refuses a test for.
POWER_REFUSALS = frozenset({POWER_UNMEASURED, GPU_POWER_BUDGET_EXCEEDED, POWER_BUDGET_EXCEEDED})

#: The field of a round's measurement that holds each serving card's mean power, by card.
_BY_GPU = "gpu_power_by_gpu_w"


def _is_watts(value: object) -> bool:
    """Whether ``value`` is a power a card can draw or be held to: a positive finite number."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def round_power_metrics(measurement: Mapping[str, Any]) -> dict[str, float]:
    """The two round metrics of a round's ``measurement``; neither unless it holds the mean power of every serving
    card, so a round whose power was not measured reports no figure a budget could pass."""
    by_gpu = measurement.get(_BY_GPU)
    if not isinstance(by_gpu, Mapping) or not by_gpu:
        return {}
    watts = list(by_gpu.values())
    if not all(_is_watts(value) for value in watts):
        return {}
    return {GPU_POWER_TOTAL_W: float(sum(watts)), GPU_POWER_MAX_W: float(max(watts))}


@dataclass(frozen=True)
class PowerReading:
    """What a test's serving cards drew over its measured rounds: the cards' sum and the highest card, each the mean
    over the rounds."""

    total_w: float
    max_w: float

    def __post_init__(self) -> None:
        if not (_is_watts(self.total_w) and _is_watts(self.max_w)):
            raise ValueError(f"a power reading is two positive numbers of watts, got {self!r}")

    @classmethod
    def of(cls, metrics: Mapping[str, float]) -> PowerReading | None:
        """The reading ``metrics`` hold, a round's or the mean of a test's rounds; ``None`` without both figures."""
        total, highest = metrics.get(GPU_POWER_TOTAL_W), metrics.get(GPU_POWER_MAX_W)
        if not (_is_watts(total) and _is_watts(highest)):
            return None
        return cls(total, highest)


@dataclass(frozen=True)
class PowerBudget:
    """The ceilings a session sets on the mean power of a test's serving cards over its measured rounds: ``total_w`` on
    their sum and ``per_gpu_w`` on each card. ``None`` sets no ceiling, and a budget with neither refuses nothing."""

    total_w: float | None = None
    per_gpu_w: float | None = None

    def __post_init__(self) -> None:
        for name, watts in (("total", self.total_w), ("per-GPU", self.per_gpu_w)):
            if watts is not None and not _is_watts(watts):
                raise ValueError(f"a {name} power budget is a positive number of watts, got {watts!r}")

    def __bool__(self) -> bool:
        """Whether the budget sets a ceiling."""
        return self.total_w is not None or self.per_gpu_w is not None

    def defect(self, reading: PowerReading | None) -> str:
        """Why the budget refuses a test with ``reading``, or "" when it does not. Without a reading the test is
        unmeasured: a ceiling nobody measured is not one anybody kept. A card over the per-card ceiling is named before
        a sum over the total one, and a reading at a ceiling keeps it."""
        if not self:
            return ""
        if reading is None:
            return POWER_UNMEASURED
        if self.per_gpu_w is not None and reading.max_w > self.per_gpu_w:
            return GPU_POWER_BUDGET_EXCEEDED
        if self.total_w is not None and reading.total_w > self.total_w:
            return POWER_BUDGET_EXCEEDED
        return ""


__all__ = [
    "GPU_POWER_BUDGET_EXCEEDED",
    "GPU_POWER_MAX_W",
    "GPU_POWER_TOTAL_W",
    "POWER_BUDGET_EXCEEDED",
    "POWER_REFUSALS",
    "POWER_UNMEASURED",
    "PowerBudget",
    "PowerReading",
    "round_power_metrics",
]
