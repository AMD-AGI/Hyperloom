# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a lease says and leaves, word for word: each refusal's text and code, the lease's id, directory and
environment, the record a branch keeps of it, and what the ledger logs of the leases it ends."""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from hyperloom.common.path_segment import fs_safe_id
from hyperloom.contracts.blackboard.records import CardHold, LeaseEnd, LeaseStart
from hyperloom.contracts.blackboard.vocab import LeaseEndReason, LeaseKind
from hyperloom.contracts.toolbox import BranchLease, LeaseCharge, RequestRejected
from hyperloom.sandbox.card_occupancy import CardReading
from hyperloom.sandbox.gpu_pool import GpuPool
from hyperloom.sandbox.socket import SandboxUnavailable
from hyperloom.toolbox.branch_leases import BranchLeases, CardDrain
from hyperloom.toolbox.lease_ledger import LeaseLedger
from hyperloom.toolbox.node_cards import NodeCards
from hyperloom.toolbox.node_leases import NodeBranchLease, NodeLeases, lease_of, lease_record

DEV = LeaseCharge(LeaseKind.DEV, "b1")


def _leases(tmp_path: Path, cards: int = 2, cards_per_test: int = 1) -> BranchLeases:
    provider = SimpleNamespace(pool=GpuPool(range(cards)), quarantined=set(), lost_cards=frozenset)
    env = {"SGLANG_USE_AITER": "1", "HIP_VISIBLE_DEVICES": "7", "ANTHROPIC_API_KEY": "sk-secret"}
    return BranchLeases(provider, tmp_path / "leases", cards_per_test, env, CardDrain(lambda cards: CardReading()))  # type: ignore[arg-type]


async def _refused(leases: BranchLeases, holder: str, cards: int, **how: object) -> tuple[str, str]:
    with pytest.raises(RequestRejected) as refused:
        await leases.lease(holder, cards, charge=DEV, **how)  # type: ignore[arg-type]
    return refused.value.reason, str(refused.value.code.value)


async def test_a_lease_names_its_id_its_directory_below_its_holders_area_and_its_cards_in_its_environment(
    tmp_path: Path,
) -> None:
    leases = _leases(tmp_path, cards=3)

    lease = await leases.lease("tool:job/1", 2, charge=DEV, wait_sec=0)

    assert re.fullmatch(r"lease-[0-9a-f]{12}", lease.lease_id)
    assert (lease.branch_id, lease.gpu_ids, lease.remaining_cards) == ("tool:job/1", (0, 1), 1)
    assert lease.root == leases.holder_area("tool:job/1") / lease.lease_id and lease.root.is_dir()
    assert lease.root.parent == tmp_path / "leases" / fs_safe_id("tool:job/1")
    assert dict(lease.env) == {"SGLANG_USE_AITER": "1", "HIP_VISIBLE_DEVICES": "0,1"}
    leases.close()


async def test_a_lease_given_a_root_works_there_and_makes_it(tmp_path: Path) -> None:
    leases = _leases(tmp_path)
    root = tmp_path / "given" / "root"

    lease = await leases.lease("b1", 1, root, charge=DEV, wait_sec=0)
    leases.release(lease.lease_id)
    again = await leases.lease("b1", 1, root, charge=DEV, wait_sec=0)

    assert lease.root == again.root == root and root.is_dir(), "a root that is there already is taken as it is"
    assert not (tmp_path / "leases").exists(), "nothing is made in the area for a lease with a root of its own"
    leases.close()


async def test_each_refusal_of_a_lease_says_why_in_these_words(tmp_path: Path) -> None:
    leases = _leases(tmp_path)

    assert await _refused(leases, "b1", 0) == ("a lease needs at least one card, not 0", "invalid_request")
    assert await _refused(leases, "b1", 2) == (
        "leasing 2 of the 2 cards tests run on would leave fewer than the 1 one test needs",
        "lease_leaves_no_measurement",
    )
    assert await _refused(leases, "b1", 1, wait_sec=-1.5) == (
        "wait_sec is a finite number of seconds, not negative: -1.5",
        "invalid_request",
    )
    with pytest.raises(RequestRejected) as checked:
        leases.check(2)
    assert checked.value.reason.startswith("leasing 2 of the 2 cards") and not leases.can_lease(2)
    leases.check(1)
    assert leases.can_lease(1)
    await leases.lease("b1", 1, charge=DEV, wait_sec=0)
    assert await _refused(leases, "b1", 1) == ("'b1' already holds a lease", "lease_exists")
    assert await _refused(leases, "b2", 1) == (
        "leasing 1 of the 1 cards tests run on would leave fewer than the 1 one test needs",
        "lease_leaves_no_measurement",
    )
    leases.close()


async def test_a_lease_that_gets_no_card_says_how_long_it_waited_or_that_the_toolbox_closes(tmp_path: Path) -> None:
    leases = _leases(tmp_path)
    measuring = leases._provider.pool.acquire(2, 0.0)  # both cards run tests

    with pytest.raises(SandboxUnavailable) as waited:
        await leases.lease("b1", 1, charge=DEV, wait_sec=0)
    assert str(waited.value) == "no 1 cards for the branch sandbox lease: not freed within 0 s"
    waiting = asyncio.ensure_future(leases.lease("b1", 1, charge=DEV, wait_sec=30))
    await asyncio.sleep(0.05)
    leases.close()
    with pytest.raises(SandboxUnavailable) as closing:
        await waiting
    assert str(closing.value) == "no 1 cards for the branch sandbox lease: the toolbox is closing"
    assert leases.capacity().leased_cards == 0, "neither refusal left a promise"
    leases._provider.pool.release(measuring)
    with pytest.raises(SandboxUnavailable) as closed:
        await leases.lease("b1", 1, charge=DEV, wait_sec=0)
    assert str(closed.value) == "no 1 cards for the branch sandbox lease: the toolbox is closing"
    assert leases._provider.pool.free_cards() == (0, 1)


def test_the_record_a_branch_keeps_of_its_lease_is_its_fields_in_order_and_reads_back_as_the_lease(
    tmp_path: Path,
) -> None:
    home = BranchLease("lease-0a", "b1", (0, 1), tmp_path / "b1" / "lease-0a", MappingProxyType({"A": "1"}), 3)
    away = NodeBranchLease("lease-0b", "b2", (4,), tmp_path / "b2" / "lease-0b", MappingProxyType({}), 2, node="node-b")

    assert list(lease_record(home).items()) == [
        ("lease_id", "lease-0a"),
        ("branch_id", "b1"),
        ("gpu_ids", [0, 1]),
        ("root", str(tmp_path / "b1" / "lease-0a")),
        ("env", {"A": "1"}),
        ("remaining_cards", 3),
    ]
    assert list(lease_record(away).items()) == [
        ("lease_id", "lease-0b"),
        ("branch_id", "b2"),
        ("gpu_ids", [4]),
        ("root", str(tmp_path / "b2" / "lease-0b")),
        ("env", {}),
        ("remaining_cards", 2),
        ("node", "node-b"),
    ]
    assert lease_of(lease_record(home)) == home and type(lease_of(lease_record(home))) is BranchLease
    assert lease_of(lease_record(away)) == away and type(lease_of(lease_record(away))) is NodeBranchLease


async def test_each_refusal_of_a_lease_on_another_node_says_why_in_these_words(tmp_path: Path) -> None:
    account = NodeCards({"node-b": (4, 5), "node-c": (6,)}, 1, lambda cards: True)
    leases = NodeLeases(account, tmp_path / "area", lambda: 2)
    account.leave_out("node-c", "its image differs")

    async def refused(holder: str, node: str) -> tuple[str, str]:
        with pytest.raises(RequestRejected) as error:
            await leases.lease(holder, node, 1, charge=DEV)
        return error.value.reason, str(error.value.code.value)

    lease = await leases.lease("b1", "node-b", 1, charge=DEV)
    assert re.fullmatch(r"lease-[0-9a-f]{12}", lease.lease_id)
    assert lease.root == tmp_path / "area" / "b1" / lease.lease_id and lease.root.is_dir()
    assert (lease.gpu_ids, dict(lease.env), lease.remaining_cards, lease.node) == ((4,), {}, 2, "node-b")
    assert await refused("b1", "node-b") == ("'b1' already holds a lease", "lease_exists")
    assert await refused("b2", "node-z") == ("'node-z' is not a node the session was given", "invalid_request")
    assert await refused("b2", "node-c") == (
        "node-c was left out of the session: its image differs",
        "invalid_request",
    )
    leases.close()
    with pytest.raises(SandboxUnavailable) as closing:
        await leases.lease("b2", "node-b", 1, charge=DEV)
    assert str(closing.value) == "the toolbox is closing" and account.free("node-b") == (4, 5)


class _Sink:
    """A blackboard's lease records in memory: one lease an earlier toolbox left open, last seen at 50."""

    def __init__(self) -> None:
        self.open = LeaseStart(
            lease_id="lease-old", holder="b1", branch_id="b1", kind=LeaseKind.DEV, cards=1, started_at=10.0
        )
        self.ends: list[LeaseEnd] = []
        self.starts: list[LeaseStart] = []

    async def card_holds(self) -> tuple[CardHold, ...]:
        return (CardHold(self.open),)

    async def toolbox_seen_at(self) -> float:
        return 50.0

    async def record_lease_start(self, start: LeaseStart) -> None:
        self.starts.append(start)

    async def record_lease_end(self, end: LeaseEnd) -> None:
        self.ends.append(end)


async def test_the_ledger_writes_each_end_with_its_reason_and_says_what_it_ended_for_an_earlier_toolbox(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sink = _Sink()
    ledger = LeaseLedger(sink, lambda: 100.0)  # type: ignore[arg-type]
    ledger.bind(asyncio.get_running_loop())

    with caplog.at_level(logging.WARNING, logger="hyperloom.toolbox.lease_ledger"):
        assert await ledger.recover() == 1
    assert caplog.messages == ["ended 1 leases an earlier toolbox left open, as toolbox_lost"]
    await ledger.started(LeaseStart("lease-a", "b1", "b1", LeaseKind.DEV, 2, 100.0, gpu_ids=(0, 1)))
    await ledger.started(LeaseStart("lease-b", "b2", "b2", LeaseKind.DEV, 1, 100.0, gpu_ids=(2,)))
    ledger.returned("lease-a", (1,))
    ledger.returned("lease-never-started")
    await ledger.close()
    await ledger.started(LeaseStart("lease-c", "b3", "b3", LeaseKind.DEV, 1, 100.0, gpu_ids=(3,)))
    ledger.returned("lease-c")
    await asyncio.sleep(0.05)  # a return written after the close would have reached the sink by now

    assert sink.ends == [
        LeaseEnd(lease_id="lease-old", ended_at=50.0, end_reason=LeaseEndReason.TOOLBOX_LOST),
        LeaseEnd(lease_id="lease-a", ended_at=100.0, end_reason=LeaseEndReason.RELEASED, gpu_ids=(1,)),
        LeaseEnd(lease_id="lease-a", ended_at=100.0, end_reason=LeaseEndReason.SESSION_CLOSE),
        LeaseEnd(lease_id="lease-b", ended_at=100.0, end_reason=LeaseEndReason.SESSION_CLOSE),
    ]


async def test_a_return_before_the_toolbox_started_is_logged_and_ended_by_the_close(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sink = _Sink()
    ledger = LeaseLedger(sink, lambda: 100.0)  # type: ignore[arg-type]
    await ledger.started(LeaseStart("lease-a", "b1", "b1", LeaseKind.DEV, 1, 100.0, gpu_ids=(0,)))

    with caplog.at_level(logging.ERROR, logger="hyperloom.toolbox.lease_ledger"):
        ledger.returned("lease-a")
    await ledger.close()

    assert caplog.messages == ["the return of lease lease-a could not be recorded: the toolbox has not started"]
    assert sink.ends == [LeaseEnd(lease_id="lease-a", ended_at=100.0, end_reason=LeaseEndReason.SESSION_CLOSE)]
