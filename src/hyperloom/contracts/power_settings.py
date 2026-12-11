# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The GPU settings a test ran under, as the runner that ran it read them.

Before a test a runner reads, with ``amd-smi``, each of its cards' power cap, performance level, clock limit and
compute-partition mode, and the node's power management where the node reports it. Its signed result states the
reading and the test's record keeps it. Nothing here says what the settings should be: a session declares that in the
test's instruction sheet, and a runner whose cards are not as declared runs no test.

Like the rest of the measurement contract the types are frozen dataclasses that validate on construction and
round-trip through ``to_document()`` and ``from_document()``; a document with a key they do not know is refused.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from hyperloom_common.amd_smi import NPM_STATES

from hyperloom.contracts._validate import (
    _FIELDS,
    MeasurementError,
    _int,
    _items,
    _mapping,
    _optional_number,
    _optional_text,
)

__all__ = ["CardSettings", "ObservedSettings"]

_known = _FIELDS.known
#: An ``amd-smi`` index as a document key: decimal, unsigned, no leading zero, and no longer than a node's cards need.
_INDEX = re.compile(r"0|[1-9][0-9]{0,3}")
_CARD_KEYS = ("power_cap_w", "perf_level", "sclk_max_mhz", "partition_mode")
_NODE_KEYS = ("npm", "node_power_limit_w")
_OBSERVED = "observed"
_NODE = "node"
_SHARED_NPM_NODE = "shared_npm_node"


def _not_negative(value: object, what: str) -> None:
    """A numeric reading is ``None`` when it could not be made, and never negative."""
    number = _optional_number(value, what)
    if number is not None and number < 0:
        raise MeasurementError(f"{what} must not be negative, got {value!r}")


def _ascending(indices: Sequence[int], what: str) -> None:
    """``indices`` name each card once, in ``amd-smi`` index order."""
    if any(after <= before for before, after in zip(indices, indices[1:])):
        raise MeasurementError(f"{what} must be in ascending amd-smi index order, each once, got {list(indices)}")


@dataclass(frozen=True)
class CardSettings:
    """What one card read as; ``gpu`` is its ``amd-smi`` index, and ``None`` a setting that could not be read."""

    gpu: int
    power_cap_w: float | None = None
    perf_level: str | None = None
    sclk_max_mhz: float | None = None
    partition_mode: str | None = None

    def __post_init__(self) -> None:
        _int(self.gpu, "gpu", minimum=0)
        _not_negative(self.power_cap_w, "power_cap_w")
        _not_negative(self.sclk_max_mhz, "sclk_max_mhz")
        _optional_text(self.perf_level, "perf_level")
        _optional_text(self.partition_mode, "partition_mode")

    def to_document(self) -> dict[str, object]:
        """The card's settings, without its index: ``observed`` keys them by it."""
        return {key: getattr(self, key) for key in _CARD_KEYS}

    @classmethod
    def from_document(cls, index: object, document: object) -> CardSettings:
        """The settings ``observed`` holds under the key ``index``."""
        if not isinstance(index, str) or not _INDEX.fullmatch(index):
            raise MeasurementError(f"a card's settings are keyed by its amd-smi index, got {index!r}")
        f = _known(document, _CARD_KEYS, f"the settings of GPU {index}")
        return cls(int(index), **{key: f.get(key) for key in _CARD_KEYS})  # type: ignore[arg-type]


@dataclass(frozen=True)
class ObservedSettings:
    """What a runner read before its test: the settings of each of the test's cards, in ``amd-smi`` index order, the
    node's power management state and the power limit its firmware enforces (``None`` where the node reports none),
    and the cards a node with power management enabled has outside the test, which share the node's power budget."""

    cards: tuple[CardSettings, ...] = ()
    npm: str | None = None
    node_power_limit_w: float | None = None
    shared_npm_node: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for card in self.cards:
            if not isinstance(card, CardSettings):
                raise MeasurementError(f"a card's settings must be CardSettings, got {card!r}")
        _ascending([card.gpu for card in self.cards], "the cards")
        if self.npm is not None and self.npm not in NPM_STATES:
            raise MeasurementError(f"npm must be one of {', '.join(NPM_STATES)}, got {self.npm!r}")
        _not_negative(self.node_power_limit_w, "node_power_limit_w")
        for gpu in self.shared_npm_node:
            _int(gpu, "a card outside the test", minimum=0)
        _ascending(self.shared_npm_node, _SHARED_NPM_NODE)

    def to_document(self) -> dict[str, object]:
        """``observed`` always; ``node`` when the node reports its power management, ``shared_npm_node`` when the node
        has cards outside the test."""
        document: dict[str, object] = {_OBSERVED: {str(card.gpu): card.to_document() for card in self.cards}}
        if self.npm is not None or self.node_power_limit_w is not None:
            document[_NODE] = {key: getattr(self, key) for key in _NODE_KEYS}
        if self.shared_npm_node:
            document[_SHARED_NPM_NODE] = list(self.shared_npm_node)
        return document

    @classmethod
    def from_document(cls, document: object) -> ObservedSettings:
        """The reading a document states, its cards and the cards outside the test put in index order."""
        f = _known(document, (_OBSERVED, _NODE, _SHARED_NPM_NODE), "power settings")
        observed = _mapping(f.get(_OBSERVED), _OBSERVED)
        node = _known({} if f.get(_NODE) is None else f.get(_NODE), _NODE_KEYS, _NODE)
        outside = _items(f.get(_SHARED_NPM_NODE, ()), _SHARED_NPM_NODE)
        cards = [CardSettings.from_document(index, settings) for index, settings in observed.items()]
        return cls(
            cards=tuple(sorted(cards, key=lambda card: card.gpu)),
            shared_npm_node=tuple(sorted(_int(gpu, _SHARED_NPM_NODE, minimum=0) for gpu in outside)),
            **{key: node.get(key) for key in _NODE_KEYS},  # type: ignore[arg-type]
        )
