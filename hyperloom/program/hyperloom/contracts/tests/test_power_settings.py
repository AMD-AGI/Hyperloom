# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from hyperloom.contracts.measurement import MeasurementError
from hyperloom.contracts.power_settings import CardSettings, ObservedSettings

CARD = CardSettings(0, 1400.0, "auto", 2400.0, "SPX")
READ = ObservedSettings(
    (CARD, CardSettings(3, partition_mode="CPX")), npm="enabled", node_power_limit_w=8000.0, shared_npm_node=(1, 2)
)


def test_a_reading_round_trips_through_its_document() -> None:
    document = READ.to_document()

    assert document == {
        "observed": {
            "0": {"power_cap_w": 1400.0, "perf_level": "auto", "sclk_max_mhz": 2400.0, "partition_mode": "SPX"},
            "3": {"power_cap_w": None, "perf_level": None, "sclk_max_mhz": None, "partition_mode": "CPX"},
        },
        "node": {"npm": "enabled", "node_power_limit_w": 8000.0},
        "shared_npm_node": [1, 2],
    }
    assert ObservedSettings.from_document(json.loads(json.dumps(document, sort_keys=True))) == READ


def test_a_document_says_nothing_of_a_node_that_reports_no_power_management_and_has_no_card_outside_the_test() -> None:
    cards_only = ObservedSettings((CARD,))

    assert cards_only.to_document() == {"observed": {"0": CARD.to_document()}}
    assert ObservedSettings.from_document(cards_only.to_document()) == cards_only
    assert ObservedSettings.from_document({"observed": {}, "node": None}) == ObservedSettings()
    assert ObservedSettings(npm="disabled").to_document()["node"] == {"npm": "disabled", "node_power_limit_w": None}


def test_cards_are_read_in_index_order_whatever_order_the_document_keys_them_in() -> None:
    read = ObservedSettings.from_document({"observed": {"10": {}, "2": {}, "0": {}}, "shared_npm_node": [7, 5]})

    assert [card.gpu for card in read.cards] == [0, 2, 10]
    assert read.shared_npm_node == (5, 7)


NO_READING: dict[str, Callable[[], object]] = {
    "a negative index": lambda: CardSettings(-1),
    "an index that is a flag": lambda: CardSettings(True),
    "a negative power cap": lambda: CardSettings(0, power_cap_w=-1.0),
    "a power cap that is a flag": lambda: CardSettings(0, power_cap_w=True),
    "a clock limit that is no number": lambda: CardSettings(0, sclk_max_mhz=float("nan")),
    "an empty perf level": lambda: CardSettings(0, perf_level=""),
    "a padded partition mode": lambda: CardSettings(0, partition_mode=" SPX"),
    "cards out of index order": lambda: ObservedSettings((CardSettings(1), CardSettings(0))),
    "a card twice": lambda: ObservedSettings((CARD, CARD)),
    "a card as a document": lambda: ObservedSettings((CARD.to_document(),)),  # type: ignore[arg-type]
    "a node in no state": lambda: ObservedSettings(npm="on"),
    "a negative node limit": lambda: ObservedSettings(node_power_limit_w=-1.0),
    "shared cards out of index order": lambda: ObservedSettings(shared_npm_node=(2, 1)),
    "a negative shared card": lambda: ObservedSettings(shared_npm_node=(-1,)),
}


@pytest.mark.parametrize("name", sorted(NO_READING))
def test_a_reading_no_runner_can_have_made_is_refused(name: str) -> None:
    with pytest.raises(MeasurementError):
        NO_READING[name]()


BAD_DOCUMENTS: dict[str, Any] = {
    "no object": [],
    "an unknown key": {"observed": {}, "declared": {}},
    "no cards": {"node": {"npm": "enabled"}},
    "cards as a list": {"observed": [{}]},
    "a card keyed by a name": {"observed": {"gpu0": {}}},
    "a card keyed with a leading zero": {"observed": {"01": {}}},
    "a card keyed by a negative index": {"observed": {"-1": {}}},
    "a card keyed by an index no node has": {"observed": {"12345": {}}},
    "a card that is no object": {"observed": {"0": 1400}},
    "a card with an unknown key": {"observed": {"0": {"fan": 1}}},
    "a node with an unknown key": {"observed": {}, "node": {"threshold": 1}},
    "a node that is no object": {"observed": {}, "node": "enabled"},
    "shared cards that are no list": {"observed": {}, "shared_npm_node": "1"},
    "a shared card that is no index": {"observed": {}, "shared_npm_node": ["1"]},
    "a shared card named twice": {"observed": {}, "shared_npm_node": [1, 1]},
}


@pytest.mark.parametrize("name", sorted(BAD_DOCUMENTS))
def test_a_document_that_breaks_the_contract_is_refused_whatever_it_holds(name: str) -> None:
    with pytest.raises(MeasurementError):
        ObservedSettings.from_document(BAD_DOCUMENTS[name])
