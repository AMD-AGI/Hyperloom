# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A campaign's power budgets: ``--max-power-w`` and ``--max-per-gpu-power-w``, as in Hyperloom 1.x.

A budget is a limit a kept change must hold, not a target: it says which changes may be kept.

- ``--max-power-w W``: the server's cards together draw at most W watts, as their mean power over a measured
  round, summed over the cards.
- ``--max-per-gpu-power-w ID W``: card ID (its ``amd-smi`` index) draws at most W watts, as its mean power over a
  measured round. A serving card with no limit of its own is bound only by the total.

What is read of a round is what ``hyperloom.power.watts`` puts into ``bench.json``: ``gpu_power_total_w`` and
each card's ``gpu_power_gpu<N>_w``. The engine holds every kept change to the budget by a cap of its objective
(``guards``), and reads those figures of every measurement (``read_keys``), so that a round whose power was not
measured is not measured at all: a limit nobody measured is not one anybody held. The baseline is judged here
(``veto``, Hyperloom 1.x's own rule), since the engine holds only a change to a cap.

Which cards: a round's recorder names the server's cards by their place in the runtime's order (the first
``tp`` of them), and a visible-device mask is not part of that. So a budget is refused under a mask that puts the
server on other cards than those (``serving``): it would be held to cards the server does not run on.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from hyperloom.power import gpu_power_settings, watts
from hyperloom_common.amd_smi import AmdSmiError
from hyperloom_common.visible_devices import effective_devices

#: The campaign's keys for the two budgets, as Hyperloom 1.x's command line names them.
MAX_POWER_W, MAX_PER_GPU_POWER_W = "max_power_w", "max_per_gpu_power_w"
#: The two flags, as a refusal names them together.
FLAGS = "--max-power-w / --max-per-gpu-power-w"
#: Hyperloom 1.x's stop reason for a baseline that is over a power budget, or whose power was not measured.
BASELINE_OVER = "baseline_over_power_budget"
#: Why a measurement does not hold the budgets, in Hyperloom 1.x's words.
UNMEASURED, TOTAL_OVER, CARD_OVER = "power_unmeasured", "power_budget_exceeded", "gpu_power_budget_exceeded"


@dataclass(frozen=True)
class Budget:
    """A campaign's power budgets: the server's cards together, and a card each (by its ``amd-smi`` index, as
    text). Neither given is no budget."""

    total_w: float | None = None
    per_gpu_w: Mapping[str, float] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.total_w) or bool(self.per_gpu_w)

    def document(self) -> dict[str, Any]:
        """The budgets as a report holds them."""
        return {MAX_POWER_W: self.total_w, MAX_PER_GPU_POWER_W: dict(self.per_gpu_w)}


def _watts(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def of(campaign: Mapping[str, Any] | None) -> Budget:
    """The budgets a campaign's record holds (the manifest's ``campaign``); no budget for a record without them."""
    held = campaign if isinstance(campaign, Mapping) else {}
    per_gpu = held.get(MAX_PER_GPU_POWER_W)
    limits = {
        str(card): limit
        for card, value in (per_gpu.items() if isinstance(per_gpu, Mapping) else ())
        if (limit := _watts(value)) is not None
    }
    return Budget(total_w=_watts(held.get(MAX_POWER_W)), per_gpu_w=limits)


def over_the_total(budget: Budget) -> str:
    """Why the two budgets do not fit each other, or ``""``: the cards' limits may not add up to more than the
    total. Hyperloom 1.x's rule and line."""
    if budget.total_w is None or not budget.per_gpu_w:
        return ""
    summed = sum(budget.per_gpu_w.values())
    if summed > budget.total_w:
        return f"the --max-per-gpu-power-w limits add up to {summed:g} W, more than --max-power-w {budget.total_w:g} W"
    return ""


def unmeasurable(budget: Budget, *, by_suite: bool = True) -> str:
    """Why a budget could never be measured on this session, or ``""``; asked at a start and at a resume. Every
    round would be unmeasured, and the campaign would spend a baseline only to end as if it were over budget."""
    if not budget:
        return ""
    if not by_suite:
        return f"{FLAGS} cannot be measured: the engine's own bench reports no power; the suite's rounds do"
    reason = watts.unavailable()
    return f"{FLAGS} cannot be measured: {reason}" if reason else ""


def serving(tp: int, environ: Mapping[str, str]) -> tuple[tuple[int, ...], set[int] | None, str]:
    """The cards a server at ``tp`` runs on, as a round's recorder names them (``amd-smi`` indices, in the
    runtime's order); the cards the session can use (its visible-device mask's, else every card; ``None`` when
    they cannot be told); and why a budget cannot be held to them, or ``""``."""
    try:
        order = list(gpu_power_settings.gpus_in_rocm_order())
    except AmdSmiError as error:
        return (), None, f"{FLAGS} cannot be checked: the cards cannot be read ({error})"
    if tp > len(order):
        return (
            (),
            set(order),
            f"{FLAGS} cannot be checked: the server needs {tp} card(s) and amd-smi lists {len(order)}",
        )
    recorded = tuple(order[:tp])
    tokens = effective_devices(environ)
    if tokens is None:
        return recorded, set(order), ""
    if not all(token.isdigit() and int(token) < len(order) for token in tokens) or len(tokens) < tp:
        return (
            recorded,
            None,
            f"{FLAGS} cannot be checked: the visible-device mask does not name {tp} card(s) by their numbers",
        )
    served = tuple(order[int(token)] for token in tokens[:tp])
    available = {order[int(token)] for token in tokens}
    if served != recorded:
        return (
            recorded,
            available,
            f"{FLAGS} cannot be held under this visible-device mask: the server runs on GPU(s) "
            f"{', '.join(map(str, served))}, and a round's recorder reads GPU(s) {', '.join(map(str, recorded))}; "
            "leave the mask out, or let it begin with the cards the server uses",
        )
    return recorded, available, ""


def not_usable(budget: Budget, available: set[int] | None) -> str:
    """Why the cards' limits cannot be used, or ``""``: a listed card must be one the session can use. Hyperloom
    1.x's rule and lines."""
    if not budget.per_gpu_w:
        return ""
    if available is None:
        return "--max-per-gpu-power-w cannot be checked: the cards this session can use cannot be told"
    missing = sorted(int(card) for card in budget.per_gpu_w if int(card) not in available)
    if missing:
        return (
            f"--max-per-gpu-power-w names GPU(s) {', '.join(map(str, missing))}, which this session cannot use "
            f"(available: {', '.join(map(str, sorted(available))) or 'none'})"
        )
    return ""


def guards(budget: Budget, cards: tuple[int, ...] | list[int]) -> list[dict[str, Any]]:
    """The budgets as caps of the engine's objective: each an absolute bound in watts on a figure of a round. A
    card with a limit that does not serve is not judged, as in Hyperloom 1.x."""
    out: list[dict[str, Any]] = []
    if budget.total_w is not None:
        out.append({"metric": watts.TOTAL_W, "direction": "min", "max_pct": budget.total_w, "unit": "W"})
    for card in cards:
        limit = budget.per_gpu_w.get(str(card))
        if limit is not None:
            out.append({"metric": watts.card_key(card), "direction": "min", "max_pct": limit, "unit": "W"})
    return out


def read_keys(cards: tuple[int, ...] | list[int]) -> list[str]:
    """What the engine reads of every measurement under a budget: the server's total, and each serving card's own
    figure. Hyperloom 1.x holds the total to the sum of the cards' figures, so a round with a card unread is no
    measurement."""
    return [watts.TOTAL_W, *(watts.card_key(card) for card in cards)]


def veto(by_gpu_w: object, budget: Budget) -> str:
    """Why a measurement does not hold the budgets, or ``""``: Hyperloom 1.x's rule (``power_veto_reason``).
    ``by_gpu_w`` is each serving card's mean power, by its ``amd-smi`` index. A measurement with no reading for
    its cards holds nothing; a card over its own limit, then the cards' sum over the total."""
    if not budget:
        return ""
    if not isinstance(by_gpu_w, Mapping) or not by_gpu_w:
        return UNMEASURED
    readings: dict[str, float] = {}
    for card, value in by_gpu_w.items():
        measured = _watts(value)
        if measured is None:
            return UNMEASURED
        readings[str(card)] = measured
    if any(card in readings and readings[card] > limit for card, limit in budget.per_gpu_w.items()):
        return CARD_OVER
    if budget.total_w is not None and sum(readings.values()) > budget.total_w:
        return TOTAL_OVER
    return ""


def said(by_gpu_w: object, budget: Budget) -> str:
    """One sentence on a measurement that does not hold the budgets: what it drew, against what; ``""`` when it
    holds them."""
    why = veto(by_gpu_w, budget)
    if not why:
        return ""
    if why == UNMEASURED:
        return "its power was not measured, and a budget nobody measured is not held"
    readings = {str(card): float(value) for card, value in by_gpu_w.items()}  # type: ignore[union-attr]
    if why == CARD_OVER:
        over = [
            f"GPU {card} drew {readings[card]:.0f} W against its {limit:g} W"
            for card, limit in sorted(budget.per_gpu_w.items())
            if card in readings and readings[card] > limit
        ]
        return "; ".join(over)
    return f"{sum(readings.values()):.0f} W against {budget.total_w:g} W"


__all__ = [
    "BASELINE_OVER",
    "Budget",
    "CARD_OVER",
    "FLAGS",
    "MAX_PER_GPU_POWER_W",
    "MAX_POWER_W",
    "TOTAL_OVER",
    "UNMEASURED",
    "guards",
    "not_usable",
    "of",
    "over_the_total",
    "read_keys",
    "said",
    "serving",
    "unmeasurable",
    "veto",
]
