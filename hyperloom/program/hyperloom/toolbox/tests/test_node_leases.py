# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A lease on the cards of another node of the session: taken from the session's account of that node, recorded as a
lease at home is, and never from the cards tests run on. The toolbox is the real local one of ``test_branch_leases``."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from hyperloom.blackboard import LocalBlackboard
from hyperloom.contracts.blackboard import Role, Writer
from hyperloom.contracts.blackboard.records import CardHold
from hyperloom.contracts.blackboard.vocab import LeaseEndReason, LeaseKind
from hyperloom.contracts.toolbox import LeaseCharge, MeasurementCapacity, RequestRejected
from hyperloom.sandbox.socket import SandboxUnavailable
from hyperloom.toolbox.node_cards import HOME, NodeCards
from hyperloom.toolbox.node_leases import NodeBranchLease, NodeLeases
from hyperloom.toolbox.tests import test_branch_leases
from hyperloom.toolbox.tests.test_branch_leases import Make

#: The real local toolbox of ``test_branch_leases``, which these tests take as a fixture.
local = test_branch_leases.local
Holds = tuple[CardHold, ...]


async def _holds(tmp_path: Path, until: Callable[[Holds], bool]) -> Holds:
    """The blackboard's holds once ``until`` says they are what the test waits for: ends are written on the toolbox's
    loop after the cards went back."""

    reader = LocalBlackboard(tmp_path / "session-0" / "blackboard", Writer(Role.SCHEDULER, "scheduler"))
    deadline = time.monotonic() + 10.0
    while True:
        holds = await reader.card_holds()
        if until(holds):
            return holds
        assert time.monotonic() < deadline, f"the holds never got there: {holds}"
        await asyncio.sleep(0.02)


async def test_a_lease_on_another_node_takes_that_nodes_cards_and_none_that_tests_run_on(
    local: Make, tmp_path: Path
) -> None:
    box = await local(cards=2)
    account = box.attach_nodes({"node-b": (4, 5)}, 1)

    lease = await box.lease_placed_sandbox("agent", "node-b", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))

    assert isinstance(lease, NodeBranchLease)
    assert (lease.node, lease.branch_id, lease.gpu_ids, dict(lease.env)) == ("node-b", "agent", (4,), {})
    assert lease.root.is_dir() and lease.root.parent == tmp_path / "session-0" / "branch-sandboxes" / "agent"
    assert account.free("node-b") == (5,)
    assert lease.remaining_cards == 2 and box.provider.pool.free_cards() == (0, 1)
    assert await box.measurement_capacity() == MeasurementCapacity(2, 2, leased_cards=0)


async def test_its_release_gives_the_cards_back_to_the_nodes_account_and_is_idempotent(local: Make) -> None:
    box = await local(cards=2)
    account = box.attach_nodes({"node-b": (4, 5)}, 2)
    lease = await box.lease_placed_sandbox("agent", "node-b", 2, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))
    home = await box.lease_branch_sandbox("b02", 1)

    await box.release_branch_sandbox(lease.lease_id)
    await box.release_branch_sandbox(lease.lease_id)

    assert account.free("node-b") == (4, 5)
    assert await box.measurement_capacity() == MeasurementCapacity(2, 2, leased_cards=1), (
        "the lease at home is still out"
    )
    await box.release_branch_sandbox(home.lease_id)
    assert await box.measurement_capacity() == MeasurementCapacity(2, 2, leased_cards=0)


async def test_the_blackboard_records_it_by_its_node_and_charges_its_branch_until_the_release(
    local: Make, tmp_path: Path
) -> None:
    box = await local(cards=2)
    box.attach_nodes({"node-b": (4, 5)}, 2)
    asked = time.time()

    lease = await box.lease_placed_sandbox("agent", "node-b", 2, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))
    (held,) = await _holds(tmp_path, bool)
    await box.release_branch_sandbox(lease.lease_id)
    (hold,) = await _holds(tmp_path, lambda holds: holds[0].closed)

    start = hold.start
    assert (start.lease_id, start.holder, start.branch_id, start.kind) == (
        lease.lease_id,
        "agent",
        "agent",
        LeaseKind.AUTONOMOUS,
    )
    assert (start.cards, start.gpu_ids, start.sandbox_id) == (2, (), "node:node-b")
    assert asked <= start.started_at and not held.closed and hold.end_reason is LeaseEndReason.RELEASED


async def test_a_branch_holds_one_lease_on_a_node_and_only_cards_that_are_free_there(local: Make) -> None:
    box = await local(cards=2)
    box.attach_nodes({"node-b": (4,)}, 1)
    await box.lease_placed_sandbox("agent", "node-b", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))

    with pytest.raises(RequestRejected) as twice:
        await box.lease_placed_sandbox("agent", "node-b", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))
    with pytest.raises(SandboxUnavailable):
        await box.lease_placed_sandbox("b02", "node-b", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "b02"))
    with pytest.raises(RequestRejected) as unknown:
        await box.lease_placed_sandbox("b02", "node-z", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "b02"))

    assert (twice.value.code, unknown.value.code) == ("lease_exists", "invalid_request")


async def test_a_session_on_one_node_refuses_a_lease_for_another(local: Make) -> None:
    box = await local(cards=2)

    with pytest.raises(RequestRejected) as refused:
        await box.lease_placed_sandbox("agent", "node-b", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))

    assert refused.value.code == "invalid_request" and "no cards on node-b" in str(refused.value)
    assert (
        await box.lease_placed_sandbox("agent", HOME, 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))
    ).gpu_ids == (0,)


async def test_a_lease_at_home_for_a_placed_branch_ends_the_note_of_its_answer(local: Make) -> None:
    """Until the lease is taken, the answer counts against the home node, so a second branch is not sent there too."""
    box = await local(cards=3)
    account = box.attach_nodes({}, 1)

    assert await account.node_for_agent() == HOME
    await box.lease_placed_sandbox("agent", HOME, 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))

    assert await account.node_for_agent() == HOME, "one more lease fits beside the one taken"
    assert await account.node_for_agent() is None, "and no third: one test's card stays"


async def test_a_lease_for_a_holder_that_was_not_placed_ends_no_note(local: Make) -> None:
    box = await local(cards=3)
    account = box.attach_nodes({}, 1)

    assert await account.node_for_agent() == HOME
    await box.lease_branch_sandbox("b02", 1)

    assert await account.node_for_agent() is None, "the answer is still noted, and one lease is out"


async def test_the_close_releases_the_leases_on_other_nodes_too(local: Make) -> None:
    box = await local(cards=2)
    account = box.attach_nodes({"node-b": (4, 5)}, 1)
    await box.lease_placed_sandbox("agent", "node-b", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))

    await box.withdraw_all()
    await box.close()

    assert account.free("node-b") == (4, 5)
    assert box.node_leases is not None and box.node_leases.granted() == ()
    with pytest.raises(SandboxUnavailable, match="closing"):
        await box.node_leases.lease("b02", "node-b", 1, charge=LeaseCharge(LeaseKind.DEV, "b02"))


class _Refusing:
    """A ledger whose blackboard does not record a grant."""

    def clock(self) -> float:
        return 0.0

    async def started(self, start: object) -> None:
        raise RequestRejected("the lineage has not opened the branch", "invalid_request")

    def returned(self, lease_id: str, gpu_ids: tuple[int, ...] = ()) -> None:
        raise AssertionError("a lease that was never granted has no end to record")


async def test_a_grant_the_blackboard_could_not_record_is_refused_and_its_cards_go_back(tmp_path: Path) -> None:
    account = NodeCards({"node-b": (4, 5)}, 1, lambda cards: False)
    leases = NodeLeases(account, tmp_path, lambda: 2)
    leases.ledger = _Refusing()  # type: ignore[assignment]

    with pytest.raises(RequestRejected, match="the lineage has not opened"):
        await leases.lease("agent", "node-b", 1, charge=LeaseCharge(LeaseKind.DEV, "agent"))

    assert account.free("node-b") == (4, 5) and leases.granted() == ()
    assert leases.release("lease-unknown") is False


async def test_the_home_nodes_cards_are_not_leased_here(tmp_path: Path) -> None:
    leases = NodeLeases(NodeCards({"node-b": (4,)}, 1, lambda cards: True), tmp_path, lambda: 2)

    with pytest.raises(RequestRejected, match="the toolbox's own pool"):
        await leases.lease("agent", HOME, 1, charge=LeaseCharge(LeaseKind.DEV, "agent"))


async def test_a_node_that_takes_no_branch_refuses_a_lease_at_once_and_not_as_cards_that_will_come_free(
    local: Make,
) -> None:
    """A branch's preflight asks again for cards that are busy, for as long as its agent would still run; a node that
    was left out never gives them."""
    box = await local(cards=2)
    account = box.attach_nodes({"node-b": (4,)}, 1)
    account.leave_out("node-b", "what a1 ran there is not known to have ended")

    with pytest.raises(RequestRejected) as refused:
        await box.lease_placed_sandbox("agent", "node-b", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "agent"))

    assert refused.value.code == "invalid_request" and "node-b was left out of the session" in str(refused.value)
