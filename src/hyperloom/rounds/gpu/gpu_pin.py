# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU pins: the ROCR mask a benchmark point launches on."""

from __future__ import annotations


import logging
import os
from collections.abc import Mapping
from typing import Any

from hyperloom.common.outside_facts import ROCR_VISIBLE_DEVICES_ENV
from hyperloom_common.visible_devices import (
    effective_devices,
    mask_tokens,
)

log = logging.getLogger(__name__)

#: Records the ROCR mask the materializer filled in, so a later pass tells it from a point's own pin.
ROCR_AUTOFILL_ENV = "HYPERLOOM_ROCR_AUTOFILL"


def _session_cards() -> list[str]:
    """The session's cards: the ones the process's ROCR and HIP masks leave it, ``[]`` when no mask narrows them."""
    return effective_devices(os.environ) or []


def session_cards_mask(cards: int) -> list[str]:
    """The ``cards`` a launch whose point names no mask runs on: the front of the session's cards.

    With no mask, ``0..cards-1``. The result is narrower than ``cards`` only when the session's cards are.
    """
    return (_session_cards() or [str(i) for i in range(cards)])[:cards]


def pin_rocr_visible_devices(envs: dict[str, Any], *, cards: int) -> None:
    """Set the ROCR mask a benchmark point launches on, at least the ``cards`` its launch occupies wide.

    The point's own mask wins; the process's (the session's cards) fills it only when the
    point names none, and a mask this function filled before (:func:`_is_autofilled_rocr`)
    is not the point's, so a config re-run in another process lands on that process's
    cards. ROCR ids are physical, so a point id outside the session's mask would land on
    another session's card and is refused. A mask narrower than ``cards`` is widened from the
    session's cards, or from ``0..cards-1`` when the process has no mask. No HIP-level mask is
    written: the round starts its server on these ids as absolute cards and drops the masks it
    inherits (``suite.rounds``).

    Raises:
        ValueError: The point's mask names a card outside the process's mask.
    """
    value = _mask_value(envs.get(ROCR_VISIBLE_DEVICES_ENV))
    point = [] if _is_autofilled_rocr(value=value, recipe_envs=envs) else mask_tokens(value)
    session = _session_cards()
    outside = _cards_outside(point, session)
    if outside:
        raise ValueError(
            f"benchmark.envs.{ROCR_VISIBLE_DEVICES_ENV}={value!r} names card(s) {','.join(outside)} "
            f"outside this process's cards {','.join(session)!r}; pin the point to cards "
            f"inside the session's mask or drop its mask. A config materialized before {ROCR_AUTOFILL_ENV} "
            "existed carries the mask of the process that wrote it and is read here as a pin: re-materialize "
            "it from its source config instead of re-running the materialized copy."
        )
    mask = point or session
    if len(mask) < cards:
        widened = session_cards_mask(cards)
        if mask and widened != mask:
            log.warning(
                "ROCR_VISIBLE_DEVICES=%r has %d devices but the launch needs %d; expanding to %r.",
                ",".join(mask),
                len(mask),
                cards,
                ",".join(widened),
            )
        mask = widened
    envs[ROCR_VISIBLE_DEVICES_ENV] = ",".join(mask)
    if mask == point:
        envs.pop(ROCR_AUTOFILL_ENV, None)
    else:
        envs[ROCR_AUTOFILL_ENV] = envs[ROCR_VISIBLE_DEVICES_ENV]


def _cards_outside(point: list[str], session: list[str]) -> list[str]:
    """The ``point`` cards a non-empty ``session`` mask does not hold."""
    session_ids = {_device_key(d) for d in session}
    return [d for d in point if session and _device_key(d) not in session_ids]


def _device_key(token: str) -> str:
    return str(int(token)) if token.isdigit() else token


def _is_autofilled_rocr(*, value: str, recipe_envs: Mapping[str, Any]) -> bool:
    """Is this recipe's ROCR mask the materializer's autofill rather than a pin?

    :func:`pin_rocr_visible_devices` writes a mask into every materialized recipe and records
    the ones it filled under ``ROCR_AUTOFILL_ENV``; a fill carries no information about where
    the point asked to run, so a re-materialization refills it.

    A recipe an older materializer wrote carries its autofill, ``0..tp-1``, with no record, so
    that value is treated as a fill too. A hand-authored
    ``ROCR_VISIBLE_DEVICES: "0,1"`` at ``TP=2`` is indistinguishable from it; that is
    harmless, because it lands on the same cards with no process mask and on the session's
    with one. With no usable ``TP`` the test falls back to the ``0..n-1`` shape of the mask.

    Args:
        value: The recipe's ROCR mask, already stripped.
        recipe_envs: The recipe's ``benchmark.envs`` (read for the record and its TP).

    Returns:
        ``True`` when the value is the recorded fill or the ``0..tp-1`` default.
    """
    if value and _mask_value(recipe_envs.get(ROCR_AUTOFILL_ENV)) == value:
        return True
    tokens = mask_tokens(value)
    if not tokens:
        return False
    try:
        tp = int(str(recipe_envs.get("TP") or 0))
    except (TypeError, ValueError):
        tp = 0
    if tp <= 0:
        tp = len(tokens)
    return tokens == [str(i) for i in range(tp)]


def _mask_value(raw: Any) -> str:
    """Normalize a raw mask (string or YAML sequence) to its string form.

    A YAML ``ROCR_VISIBLE_DEVICES: [4, 5]`` reaches us as a list, and
    ``str([4, 5])`` would produce ``"[4, 5]"`` — a value no consumer can export.

    Args:
        raw: The value as read from the env mapping or the recipe.

    Returns:
        The comma-joined, stripped mask; ``""`` for an empty or blank one.
    """
    if isinstance(raw, (list, tuple)):
        return ",".join(str(p).strip() for p in raw if str(p).strip())
    return str(raw if raw is not None else "").strip()
