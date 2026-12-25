# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's account of its other nodes' cards: where the next agent's branch is placed, and what a lease takes."""

import pytest

from hyperloom.contracts.lifecycle import HOME
from hyperloom.sandbox.socket import SandboxUnavailable
from hyperloom.toolbox.node_cards import PLACE_HOLD_SEC, NodeCards


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _Home:
    """The home node's leases, as far as the account asks them: whether leases of so many cards still fit."""

    def __init__(self, room: int) -> None:
        self.room = room
        self.asked: list[int] = []

    def __call__(self, cards: int) -> bool:
        self.asked.append(cards)
        return cards <= self.room


def _account(nodes, cards_per_agent=1, room=0, **kw) -> NodeCards:
    return NodeCards(nodes, cards_per_agent, _Home(room), **kw)


async def test_another_node_with_room_is_answered_before_the_home_node():
    """The home cards are the ones every branch's tests wait for."""
    account = _account({"node-b": (0, 1)}, room=8)

    assert await account.node_for_agent() == "node-b"


async def test_nodes_are_tried_in_the_order_they_were_given_and_then_the_home_node():
    account = _account({"node-c": (4,), "node-b": (0,)}, room=1)

    assert [await account.node_for_agent() for _ in range(4)] == ["node-c", "node-b", HOME, None]


async def test_asking_takes_no_card_and_two_asks_are_not_sent_to_the_same_cards():
    account = _account({"node-b": (0, 1, 2)}, cards_per_agent=2)

    first, second = await account.node_for_agent(), await account.node_for_agent()

    assert (first, second) == ("node-b", None)
    assert account.free("node-b") == (0, 1, 2)


async def test_a_lease_taken_ends_its_answers_note_and_holds_the_cards_until_they_are_given_back():
    account = _account({"node-b": (0, 1, 2, 3)}, cards_per_agent=2)

    assert await account.node_for_agent() == "node-b"
    assert account.take("b01", "node-b", 2) == (0, 1)
    assert await account.node_for_agent() == "node-b"
    assert account.take("b02", "node-b", 2) == (2, 3)
    assert await account.node_for_agent() is None
    account.give_back("node-b", (0, 1))

    assert account.free("node-b") == (0, 1)
    assert await account.node_for_agent() == "node-b"


async def test_a_branch_that_leases_again_or_is_refused_ends_no_other_branch_s_note():
    """The first branch's sandbox ended and it leases again while a second one, placed there, has not leased yet; and
    a third asks for more cards than are free. The answer given to the second still counts."""
    account = _account({"node-b": (0, 1)})
    assert await account.node_for_agent() == "node-b"
    account.give_back("node-b", account.take("b01", "node-b", 1))
    assert await account.node_for_agent() == "node-b"

    held = account.take("b01", "node-b", 1)
    with pytest.raises(SandboxUnavailable):
        account.take("b03", "node-b", 2)

    assert await account.node_for_agent() is None, "the free card is the second branch's"
    account.take("b02", "node-b", 1)
    account.give_back("node-b", held)
    assert await account.node_for_agent() == "node-b", "and its lease ended its note"


async def test_a_branch_refused_its_first_lease_keeps_its_note_for_the_next_ask():
    account = _account({"node-b": (0,)})
    account.take("b01", "node-b", 1)
    account.give_back("node-b", (0,))
    assert await account.node_for_agent() == "node-b"

    with pytest.raises(SandboxUnavailable):
        account.take("b02", "node-b", 2)

    assert await account.node_for_agent() is None


async def test_an_answer_no_lease_was_taken_for_is_forgotten_after_a_branchs_start_limit():
    clock = _Clock()
    account = _account({"node-b": (0,)}, clock=clock)

    assert await account.node_for_agent() == "node-b"
    clock.now = PLACE_HOLD_SEC - 1
    assert await account.node_for_agent() is None
    clock.now = PLACE_HOLD_SEC
    assert await account.node_for_agent() == "node-b"


async def test_the_home_node_is_answered_only_while_another_lease_still_fits_there():
    home = _Home(room=2)
    account = NodeCards({}, 1, home)

    answers = [await account.node_for_agent() for _ in range(3)]

    assert answers == [HOME, HOME, None] and home.asked == [1, 2, 3]
    account.taken_at_home("b01")
    home.room = 1
    assert await account.node_for_agent() is None
    account.taken_at_home("b02")
    assert await account.node_for_agent() == HOME


async def test_a_node_left_out_is_answered_no_more_and_gives_no_lease():
    account = _account({"node-b": (0,), "node-c": (0,)})
    held = account.take("b01", "node-b", 1)

    account.leave_out("node-b", "another process holds card 0")

    assert [await account.node_for_agent() for _ in range(2)] == ["node-c", None]
    account.give_back("node-b", held)
    account.leave_out("node-b", "a later reason")
    with pytest.raises(ValueError, match="node-b was left out of the session: another process holds card 0"):
        account.take("b01", "node-b", 1)


def test_a_lease_of_cards_the_node_has_not_free_is_refused():
    account = _account({"node-b": (0, 1)})
    account.take("b01", "node-b", 2)

    with pytest.raises(SandboxUnavailable):
        account.take("b01", "node-b", 1)
    with pytest.raises(SandboxUnavailable):
        _account({"node-b": (0,)}).take("b01", "node-b", 2)


def test_a_node_the_session_was_not_given_and_a_card_it_did_not_give_out_are_refused():
    account = _account({"node-b": (0, 1)})

    for call in (
        lambda: account.take("b01", "node-z", 1),
        lambda: account.give_back("node-z", (0,)),
        lambda: account.leave_out("node-z", "why"),
        lambda: account.free("node-z"),
        lambda: account.give_back("node-b", (1,)),
    ):
        with pytest.raises(ValueError):
            call()
