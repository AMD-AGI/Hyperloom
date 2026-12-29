# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A branch's sandbox lease on the local backend: cards out of the measurement pool, back on release or close.

The toolbox is the real local one (``build_local_toolbox``: the real queue, hosted backend, sandbox provider and card
pool) with the fake runner as the sandbox's command, on a two-card pool unless a test says otherwise.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from hyperloom_common import proctree
from hyperloom.measure import local_templates
from hyperloom.measure.tests.hosted_fixtures import freeze_session_base, point_yaml, runner_template, spec_context
from hyperloom.sandbox import local_sandbox, reaper
from hyperloom.sandbox.card_occupancy import CardGuard, CardReading, Holder, read_holders, read_listed
from hyperloom.sandbox.local import WITHHELD_CARDS_SEC
from hyperloom.sandbox.socket import SandboxUnavailable
from hyperloom.contracts.toolbox import (
    LeaseCharge,
    MeasurementCapacity,
    RejectionCode,
    RequestRejected,
    WorkloadKind,
)
from hyperloom.contracts.blackboard.vocab import LeaseKind
from hyperloom.toolbox import branch_leases, local_hosted
from hyperloom.toolbox.local_hosted import LocalHostedToolbox, LocalOptions, LocalSession
from hyperloom.contracts.blackboard import Role, Writer
from hyperloom.blackboard import LocalBlackboard
from hyperloom.toolbox.tests.helpers import IMAGE, FakeRepo, build, lineage_blackboard, req
from hyperloom.toolbox.tests.card_list import INTRUDER, CardList
from hyperloom.toolbox.tests.test_card_placement import (
    FAST,
    HANG,
    SLOW,
    _behaviour,
    _PointPerBranch,
    _until,
)
from hyperloom.toolbox.toolbox import TICK_SECONDS, RealToolbox
from hyperloom.toolbox.acceptance import AcceptanceSetup
from hyperloom.toolbox.branch_leases import BranchLeases
from hyperloom.toolbox.tests.fake import FakeToolbox
from hyperloom.toolbox.leased_toolbox import LeasedToolbox

#: Every code a refusal may carry.
_CODES = {code.value for code in RejectionCode}

Make = Callable[..., Any]
_TOOLBOX = Writer(Role.TOOLBOX, "toolbox")


@pytest_asyncio.fixture
async def local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """``make(cards=2, tp=1, runner_envs=None, **branches)``: a started local toolbox whose test of branch ``name``
    behaves as ``branches[name]`` (``SLOW``, ``HANG`` or ``FAST``); ``card_memory`` is what a released lease's cards are
    read for, ``blackboard`` the directory of an earlier toolbox's blackboard to start on (a restart)."""

    def fake_runner(name: str, *, gpus: int, python: str, envs: Any) -> Any:
        from dataclasses import replace

        return replace(runner_template(name, gpus=gpus), envs=dict(envs or {}))

    monkeypatch.setattr(local_hosted, "local_runner_template", fake_runner)
    # The launch environment is this process's own: a test's toolbox starts from an empty one and ``runner_envs``, so
    # what a test asserts does not depend on the machine it runs on.
    launched = tmp_path / "launched-environ"
    launched.write_bytes(b"")
    monkeypatch.setattr(local_templates, "_LAUNCH_ENVIRON", launched)
    monkeypatch.setattr(local_hosted, "host_hf_env", dict)
    # The same for the host's tool repositories, which a local runner's template carries when the host sets them.
    for name in local_hosted.HOST_TOOL_REPO_ENVS:
        monkeypatch.delenv(name, raising=False)
    made: list[LocalHostedToolbox] = []

    async def make(
        cards: int = 2,
        tp: int = 1,
        runner_envs: dict[str, str] | None = None,
        card_holders: Callable[..., Any] = read_holders,
        card_guard: CardGuard | None = None,
        card_memory: Callable[..., Any] = read_listed,
        blackboard: Path | None = None,
        share: bool | None = False,
        **branches: str,
    ) -> Any:
        session = tmp_path / f"session-{len(made)}"
        if share is not None:
            monkeypatch.setenv(local_hosted.SHARE_CARDS_ENV, "1" if share else "0")
        freeze_session_base(session)
        points = {
            branch: point_yaml(session, f"{branch}.yaml", tp=tp, **_behaviour(behaviour))
            for branch, behaviour in branches.items()
        }
        toolbox = local_hosted.build_local_toolbox(
            LocalSession(session, f"run-{len(made)}", range(cards), tp=tp),
            lineage_blackboard(session / "blackboard") if blackboard is None else LocalBlackboard(blackboard, _TOOLBOX),
            AcceptanceSetup(FakeRepo(), _PointPerBranch(points), IMAGE, WorkloadKind.AGENTX),
            spec_context(session, blob_root=str(session / "hosted" / "blobs")),
            options=LocalOptions(
                poll_interval_sec=0.05,
                infra_backoff_seconds=(),
                runner_envs=runner_envs,
                card_holders=card_holders,
                card_guard=card_guard,
                card_memory=card_memory,
            ),
        )
        made.append(toolbox)
        await toolbox.start()
        return toolbox

    yield make
    for toolbox in made:
        if not toolbox._closed:
            await toolbox.withdraw_all()
            await toolbox.close()


def _running(box: LocalHostedToolbox) -> int:
    return len(box.provider.find({}, role="measurement"))


async def _cards_of(box: LocalHostedToolbox, request_id: str) -> tuple[int, ...]:
    result = await asyncio.wait_for(box.outcome(request_id), 60)
    assert result.sandbox is not None, result
    return result.sandbox.gpu_ids


async def test_a_lease_holds_cards_out_of_measurement_and_no_test_ever_runs_on_them(local: Make) -> None:
    box = await local(slow=SLOW, fast=FAST)
    lease = await box.lease_branch_sandbox("agent", 1)
    (card,) = lease.gpu_ids
    assert await box.measurement_capacity() == MeasurementCapacity(2, 2, leased_cards=1)
    assert box.provider.pool.free_cards() == (1 - card,)
    assert (await box.queue_state()).free_test_slots == 1, "the leased card runs no test"
    first, second = await box.submit_test(req("slow")), await box.submit_test(req("fast"))
    await _until(lambda: _running(box) == 1, "the first test on the one card left")
    state = await box.queue_state()
    assert (state.running, state.queued) == (1, 1), "the second test waits for the card instead of starting on none"
    assert [await _cards_of(box, first), await _cards_of(box, second)] == [(1 - card,), (1 - card,)]
    assert await box.measurement_capacity() == MeasurementCapacity(2, 2, leased_cards=1)


async def test_the_lease_names_its_cards_its_directory_and_what_is_left(local: Make, tmp_path: Path) -> None:
    box = await local(cards=4)
    lease = await box.lease_branch_sandbox("b02", 2)
    assert (lease.branch_id, len(lease.gpu_ids), lease.remaining_cards) == ("b02", 2, 2)
    assert lease.env["HIP_VISIBLE_DEVICES"] == ",".join(map(str, lease.gpu_ids))
    assert lease.root.is_dir() and lease.root.parent == tmp_path / "session-0" / "branch-sandboxes" / "b02"
    assert lease.root.parent == box.leases.holder_area("b02")
    other = await box.lease_branch_sandbox("b03", 1)
    assert other.remaining_cards == 1 and other.root != lease.root and not set(other.gpu_ids) & set(lease.gpu_ids)
    assert other.root.parent == tmp_path / "session-0" / "branch-sandboxes" / "b03"
    assert await box.measurement_capacity() == MeasurementCapacity(4, 4, leased_cards=3)


async def test_release_returns_the_cards_to_measurement_and_is_idempotent(local: Make) -> None:
    box = await local(a=HANG, b=HANG)
    lease = await box.lease_branch_sandbox("agent", 1)
    await box.release_branch_sandbox(lease.lease_id)
    await box.release_branch_sandbox(lease.lease_id)
    await box.release_branch_sandbox("a lease that never was")
    assert await box.measurement_capacity() == MeasurementCapacity(2, 2)
    assert box.provider.pool.free_cards() == (0, 1) and lease.root.is_dir()
    await box.submit_test(req("a"))
    await box.submit_test(req("b"))
    await _until(lambda: _running(box) == 2, "both cards measuring again")


async def test_two_releases_at_once_return_the_cards_once(local: Make) -> None:
    box = await local(cards=4)
    lease = await box.lease_branch_sandbox("agent", 2)
    await asyncio.gather(box.release_branch_sandbox(lease.lease_id), box.release_branch_sandbox(lease.lease_id))
    assert box.provider.pool.free_cards() == (0, 1, 2, 3)
    assert await box.measurement_capacity() == MeasurementCapacity(4, 4)


async def test_two_threads_releasing_one_lease_return_its_cards_exactly_once(local: Make) -> None:
    """The scheduler's stop path and the session-close backstop may release the same lease at the same moment."""
    box = await local(cards=4)
    lease = await box.lease_branch_sandbox("agent", 2)
    pool, returned = box.provider.pool, []
    give_back = pool.release

    def slow_release(cards: Any) -> None:
        returned.append(tuple(cards))
        time.sleep(0.2)
        give_back(cards)

    pool.release = slow_release  # type: ignore[method-assign]
    barrier = threading.Barrier(2)

    def release() -> None:
        barrier.wait()
        box.leases.release(lease.lease_id)

    await asyncio.gather(asyncio.to_thread(release), asyncio.to_thread(release))
    assert returned == [lease.gpu_ids], "the cards went back to the pool more than once"
    assert pool.free_cards() == (0, 1, 2, 3) and await box.measurement_capacity() == MeasurementCapacity(4, 4)


async def test_close_releases_every_lease(local: Make) -> None:
    box = await local(cards=4)
    await box.lease_branch_sandbox("b02", 1)
    await box.lease_branch_sandbox("b03", 2)
    assert (await box.measurement_capacity()).leased_cards == 3
    await box.close()
    assert box.provider.pool.free_cards() == (0, 1, 2, 3)
    assert await box.measurement_capacity() == MeasurementCapacity(4, 4)


async def test_a_branch_that_holds_a_lease_cannot_take_a_second(local: Make) -> None:
    box = await local(cards=4)
    await box.lease_branch_sandbox("b02", 1)
    with pytest.raises(RequestRejected) as refused:
        await box.lease_branch_sandbox("b02", 1)
    assert refused.value.code == "lease_exists" and "lease_exists" in _CODES
    assert await box.measurement_capacity() == MeasurementCapacity(4, 4, leased_cards=1)


@pytest.mark.parametrize(("cards", "tp", "asked", "left"), [(2, 1, 2, 2), (4, 2, 3, 4), (4, 1, 4, 4)])
async def test_a_lease_that_would_leave_less_than_one_test_needs_is_refused(
    local: Make, cards: int, tp: int, asked: int, left: int
) -> None:
    box = await local(cards=cards, tp=tp)
    with pytest.raises(RequestRejected) as refused:
        await box.lease_branch_sandbox("b02", asked)
    assert refused.value.code == "lease_leaves_no_measurement" and "lease_leaves_no_measurement" in _CODES
    assert (
        box.provider.pool.free_cards() == tuple(range(cards)) and (await box.measurement_capacity()).leased_cards == 0
    )


@pytest.mark.parametrize("kind", [LeaseKind.DEV, LeaseKind.AUTONOMOUS])
async def test_a_holder_that_cannot_yield_never_borrows_the_last_card(local: Make, kind: LeaseKind) -> None:
    box = await local(cards=1, share=True, card_memory=CardList())
    with pytest.raises(RequestRejected) as refused:
        await box.lease_branch_sandbox("agent", 1, charge=LeaseCharge(kind, "agent"))
    assert refused.value.code == "lease_leaves_no_measurement"
    assert (await box.measurement_capacity()).leased_cards == 0


@pytest.mark.parametrize("kind", [LeaseKind.DEV, LeaseKind.AUTONOMOUS])
async def test_a_shared_lease_never_reserves_a_running_tests_card(local: Make, kind: LeaseKind) -> None:
    box = await local(cards=1, share=True, card_memory=CardList(), a=HANG)
    await box.submit_test(req("a"))
    # The queue already counts the test as running, before its sandbox has even acquired the card.
    assert (await box.queue_state()).running == 1
    assert box.provider.pool.free_cards() == (0,)
    with pytest.raises(SandboxUnavailable, match="measurement"):
        await box.lease_branch_sandbox("agent", 1, charge=LeaseCharge(kind, "agent", interruptible=True), wait_sec=3600)
    assert (await box.measurement_capacity()).leased_cards == 0
    await _until(lambda: _running(box) == 1, "the measurement got the card")


async def test_a_test_being_published_has_priority_over_a_shared_lease(
    local: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = await local(cards=1, share=True, card_memory=CardList(), a=FAST)
    publish = box._publish
    publishing, proceed = asyncio.Event(), asyncio.Event()

    async def paused(*args: Any) -> None:
        publishing.set()
        await proceed.wait()
        await publish(*args)

    monkeypatch.setattr(box, "_publish", paused)
    submitting = asyncio.create_task(box.submit_test(req("a")))
    try:
        await asyncio.wait_for(publishing.wait(), 5)
        with pytest.raises(SandboxUnavailable, match="measurement"):
            await box.lease_branch_sandbox("agent", 1, charge=LeaseCharge(LeaseKind.DEV, "agent", interruptible=True))
    finally:
        proceed.set()
    assert await _cards_of(box, await submitting) == (0,)


async def test_a_queued_test_beats_a_second_lease_before_the_release_callback_runs(local: Make) -> None:
    box = await local(cards=1, share=True, card_memory=CardList(), c=FAST)
    assert box.lease_shares()
    lease = await box.lease_branch_sandbox("agent", 1, charge=LeaseCharge(LeaseKind.DEV, "agent", interruptible=True))
    queued = await box.submit_test(req("c"))
    assert box.leases.tests_at_once() == 0, "a test that started now would wait for the card inside its own timeout"
    assert (await box.queue_state()).queued_by_branch == {"c": 1}, "no test started on the shared card"
    await box.release_branch_sandbox(lease.lease_id)
    assert box.provider.pool.free_cards() == (0,)
    with pytest.raises(SandboxUnavailable, match="measurement"):
        await box.lease_branch_sandbox("b02", 1, charge=LeaseCharge(LeaseKind.DEV, "b02", interruptible=True))
    assert await _cards_of(box, queued) == (0,)
    assert box.leases.tests_at_once() == 1


@pytest.mark.parametrize("held", [CardReading(unavailable="unreadable"), CardReading((Holder(0, 123, "", queues=1),))])
async def test_the_shared_card_must_be_confirmed_free_in_both_directions(local: Make, held: CardReading) -> None:
    reading = held
    box = await local(cards=1, share=True, card_memory=lambda _: reading, a=FAST)
    charge = LeaseCharge(LeaseKind.DEV, "agent", interruptible=True)
    with pytest.raises(SandboxUnavailable, match="confirm"):
        await box.lease_branch_sandbox("agent", 1, charge=charge)
    assert box.leases.tests_at_once() == 1
    reading = CardReading()
    lease = await box.lease_branch_sandbox("agent", 1, charge=charge)
    queued = await box.submit_test(req("a"))
    reading = held
    await box.release_branch_sandbox(lease.lease_id)
    assert box.provider.pool.free_cards() == ()
    assert box.leases.tests_at_once() == 0
    assert (await box.queue_state()).queued == 1
    reading = CardReading()
    assert await _cards_of(box, queued) == (0,)


async def test_on_a_pool_of_one_test_a_tool_job_does_not_share(local: Make) -> None:
    box = await local(cards=1, share=True)
    with pytest.raises(RequestRejected) as refused:
        await box.lease_branch_sandbox(
            "b02", 1, charge=LeaseCharge(LeaseKind.TOOL_JOB, "b02", "knob_tune", interruptible=True)
        )
    assert refused.value.code == "lease_leaves_no_measurement"
    assert (await box.measurement_capacity()).leased_cards == 0 and box.leases.tests_at_once() == 1


async def test_on_a_pool_of_one_test_an_autonomous_branch_shares_like_a_dev_sandbox(local: Make) -> None:
    box = await local(cards=1, share=True, card_memory=CardList())
    lease = await box.lease_branch_sandbox(
        "b02", 1, charge=LeaseCharge(LeaseKind.AUTONOMOUS, "b02", interruptible=True)
    )
    assert box.lease_shares() and (lease.gpu_ids, lease.remaining_cards) == ((0,), 0)
    assert box.leases.tests_at_once() == 0
    with pytest.raises(RequestRejected) as refused:
        await box.lease_branch_sandbox("b03", 1, charge=LeaseCharge(LeaseKind.DEV, "b03", interruptible=True))
    assert refused.value.code == "lease_leaves_no_measurement", "one shared lease at a time"
    await box.release_branch_sandbox(lease.lease_id)
    await _until(lambda: box.leases.tests_at_once() == 1, "the shared card back for the tests")


@pytest.mark.parametrize("share", [False, True])
async def test_lost_capacity_never_parks_a_nonsharing_pool(local: Make, share: bool) -> None:
    box = await local(cards=3, tp=2, share=share)
    await box.lease_branch_sandbox("agent", 1)
    box.provider.quarantined.add(1)
    assert (await box.measurement_capacity()).measurement_cards == 1
    assert box.leases.tests_at_once() == 1


@pytest.mark.parametrize(("cards", "tp", "quarantined"), [(2, 1, ()), (4, 2, ()), (2, 2, ()), (8, 8, ()), (1, 1, (0,))])
async def test_only_a_single_usable_card_at_tp_one_can_share(
    local: Make, cards: int, tp: int, quarantined: tuple[int, ...]
) -> None:
    box = await local(cards=cards, tp=tp, share=True)
    box.provider.quarantined.update(quarantined)
    assert not box.lease_shares()
    with pytest.raises(RequestRejected, match="fewer"):
        await box.lease_branch_sandbox("agent", cards, charge=LeaseCharge(LeaseKind.DEV, "agent", interruptible=True))


async def test_the_environment_opts_in(local: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(local_hosted.SHARE_CARDS_ENV, "1")
    assert (await local(cards=1, share=None)).lease_shares()


@pytest.mark.parametrize(("cards", "tp"), [(1, 1), (8, 8)])
async def test_without_the_opt_in_a_pool_of_one_test_shares_nothing_and_refuses_as_before(
    local: Make, monkeypatch: pytest.MonkeyPatch, cards: int, tp: int
) -> None:
    monkeypatch.delenv(local_hosted.SHARE_CARDS_ENV, raising=False)
    box = await local(cards=cards, tp=tp, share=None)
    assert not box.lease_shares()
    with pytest.raises(RequestRejected) as refused:
        await box.lease_branch_sandbox("b02", 1, charge=LeaseCharge(LeaseKind.DEV, "b02", interruptible=True))
    assert refused.value.code == "lease_leaves_no_measurement"
    assert box.leases.tests_at_once() == 1


async def test_the_leases_together_may_not_take_the_last_test_either(local: Make) -> None:
    box = await local(cards=4, tp=2)
    await box.lease_branch_sandbox("b02", 2)
    with pytest.raises(RequestRejected) as refused:
        await box.lease_branch_sandbox("b03", 1)
    assert refused.value.code == "lease_leaves_no_measurement" and "lease_leaves_no_measurement" in _CODES
    assert (await box.measurement_capacity()).leased_cards == 2


async def test_cards_lost_for_good_count_against_what_a_lease_may_take(local: Make) -> None:
    box = await local(cards=2)
    box.provider.quarantined.add(0)
    capacity = await box.measurement_capacity()
    assert (capacity.usable_cards, capacity.leased_cards) == (1, 0)
    with pytest.raises(RequestRejected) as refused:
        await box.lease_branch_sandbox("b02", 1)
    assert refused.value.code == "lease_leaves_no_measurement" and "lease_leaves_no_measurement" in _CODES


@contextlib.asynccontextmanager
async def _withheld(box: LocalHostedToolbox, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """A running test of branch ``a`` is withdrawn and a process outlives its reap, as a server's ranks do while the
    driver tears them down; the process ends with the block."""
    survivor = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    identity = proctree.proc_identity(survivor.pid)
    assert identity is not None
    left = reaper.Leftovers(((survivor.pid, identity[1]),))
    reap = local_sandbox.reap_sandbox_processes
    monkeypatch.setattr(
        local_sandbox, "reap_sandbox_processes", lambda procs, sandbox_id: reap(procs, sandbox_id) | left
    )
    try:
        await box.submit_test(req("a"))
        await _until(lambda: _running(box) == 1, "the test running")
        await box.withdraw_branch("a")
        await _until(lambda: box.provider.quarantined == {0}, "the card withheld")
        yield
    finally:
        survivor.kill()
        survivor.wait()


async def test_the_cards_of_a_withdrawn_test_whose_server_outlives_the_reap_are_busy_not_lost(
    local: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such cards are on their way back: a session must not stop for lack of them, nor its judge be told of a loss."""
    box = await local(cards=1, card_memory=CardList(), a=HANG)
    async with _withheld(box, monkeypatch):
        await box.tick()
        assert box.provider.pool.free_cards() == (), "not handed out while the survivor runs"
        assert await box.measurement_capacity() == MeasurementCapacity(1, 1, leased_cards=1)
        assert await box._quarantine.cards() == ()
    await box.tick()
    assert box.provider.pool.free_cards() == (0,)
    assert await box.measurement_capacity() == MeasurementCapacity(1, 1)


async def test_a_withheld_card_is_promised_to_no_lease_and_no_test(
    local: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other card of a pool of two tests goes on measuring: a lease of it would leave the tests only the withheld
    one, which nobody can use yet."""
    box = await local(cards=2, card_memory=CardList(), a=HANG)
    async with _withheld(box, monkeypatch):
        assert await box.measurement_capacity() == MeasurementCapacity(2, 2, leased_cards=1)
        assert box.leases.tests_at_once() == 1
        with pytest.raises(RequestRejected) as refused:
            await box.lease_branch_sandbox("b02", 1)
        assert refused.value.code == "lease_leaves_no_measurement"


async def test_cards_still_withheld_when_the_toolbox_closes_are_recorded_as_lost(
    local: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restart cannot tell when their holders end, so a toolbox that closes leaves them recorded."""
    box = await local(cards=1, card_memory=CardList(), a=HANG)
    async with _withheld(box, monkeypatch):
        await box.close()
        assert [event.gpu_ids for event in await box._quarantine.cards()] == [(0,)]


def test_withheld_cards_are_counted_on_for_more_than_two_of_the_ticks_that_take_them_back() -> None:
    """A withheld card is given back only on a tick: one whose processes went soon after it was withheld must be back
    before it would count as lost."""
    assert WITHHELD_CARDS_SEC > 2 * TICK_SECONDS


async def test_a_lease_asks_for_at_least_one_card(local: Make) -> None:
    box = await local(cards=4)
    with pytest.raises(RequestRejected) as refused:
        await box.lease_branch_sandbox("b02", 0)
    assert refused.value.code == "invalid_request"


async def test_usable_cards_keep_their_meaning_while_cards_are_leased(local: Make) -> None:
    box = await local(cards=4)
    await box.lease_branch_sandbox("b02", 3)
    capacity = await box.measurement_capacity()
    assert (capacity.total_cards, capacity.usable_cards, capacity.leased_cards) == (4, 4, 3)
    assert capacity.measurement_cards == 1


async def test_a_lease_waits_for_a_running_test_and_the_queue_keeps_the_card_for_it(local: Make) -> None:
    box = await local(a=HANG, b=HANG, c=FAST)
    first, _ = await box.submit_test(req("a")), await box.submit_test(req("b"))
    await _until(lambda: _running(box) == 2 and box.provider.pool.free_cards() == (), "both cards measuring")
    queued = await box.submit_test(req("c"))
    waiting = asyncio.ensure_future(box.lease_branch_sandbox("agent", 1))
    await _until(lambda: box.leases.capacity().leased_cards == 1, "the lease promised its card")
    assert not waiting.done()
    await box.cancel(first)
    lease = await asyncio.wait_for(waiting, 30)
    assert lease.remaining_cards == 1
    assert (await box.queue_state()).queued_by_branch == {"c": 1}, "the freed card went to the lease, not to a test"
    assert box.provider.pool.free_cards() == ()
    await box.release_branch_sandbox(lease.lease_id)
    assert await _cards_of(box, queued) == lease.gpu_ids


async def test_a_lease_that_stops_waiting_gives_its_promise_back(local: Make) -> None:
    box = await local(a=HANG, b=HANG)
    await box.submit_test(req("a"))
    await box.submit_test(req("b"))
    await _until(lambda: _running(box) == 2 and box.provider.pool.free_cards() == (), "both cards measuring")
    waiting = asyncio.ensure_future(box.lease_branch_sandbox("agent", 1))
    await _until(lambda: box.leases.capacity().leased_cards == 1, "the lease promised its card")
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)
    assert (await box.measurement_capacity()).leased_cards == 0
    await box.withdraw_all()
    await _until(lambda: box.provider.pool.free_cards() == (0, 1), "the withdrawn tests' cards back")


async def test_a_lease_still_waiting_when_the_toolbox_closes_is_refused_its_cards(local: Make) -> None:
    box = await local(a=HANG, b=HANG)
    await box.submit_test(req("a"))
    await box.submit_test(req("b"))
    await _until(lambda: _running(box) == 2 and box.provider.pool.free_cards() == (), "both cards measuring")
    waiting = asyncio.ensure_future(box.lease_branch_sandbox("agent", 1))
    await _until(lambda: box.leases.capacity().leased_cards == 1, "the lease promised its card")
    await box.withdraw_all()
    box.leases.close()
    with pytest.raises(SandboxUnavailable, match="closing"):
        await asyncio.wait_for(waiting, 30)


async def test_the_lease_env_is_the_runner_env_without_secrets_but_hf_token_or_a_mask_of_other_cards(
    local: Make,
) -> None:
    image = {
        "SGLANG_USE_AITER": "1",
        "PYTORCH_TUNABLEOP_ENABLED": "0",
        "HIP_VISIBLE_DEVICES": "0,1",
        "HSA_VISIBLE_DEVICES": "0",
        "CUDA_VISIBLE_DEVICES": "1",
        "ANTHROPIC_API_KEY": "sk-secret",
        "HF_TOKEN": "hf_secret",
        "SOME_PASSWORD": "hunter2",
        "LD_PRELOAD": "/tmp/hook.so",
    }
    box = await local(cards=4, runner_envs=image)
    lease = await box.lease_branch_sandbox("b02", 2)
    assert dict(lease.env) == {
        "SGLANG_USE_AITER": "1",
        "PYTORCH_TUNABLEOP_ENABLED": "0",
        "HF_TOKEN": "hf_secret",
        "HIP_VISIBLE_DEVICES": ",".join(map(str, lease.gpu_ids)),
        "HYPERLOOM_ACTIVE_IMAGE_REF": "registry.invalid/fw@sha256:" + "22" * 32,
        "HYPERLOOM_ACTIVE_IMAGE_DIGEST": "sha256:" + "22" * 32,
    }, "the runner's own environment, the image the session pinned included"


async def test_the_runner_and_a_lease_start_from_the_launch_environment(
    local: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The measurement runner and an agent's lease carry what the process was launched with, whatever its name:
    ``ROCPROFILER_QUEUE_INTERPOSITION=0`` is what keeps the vLLM ROCm image's torch profile from hanging, in a test and
    in what an agent tries on its cards alike."""
    launched = tmp_path / "environ"
    launched.write_bytes(b"ROCPROFILER_QUEUE_INTERPOSITION=0\0")
    monkeypatch.setattr(local_templates, "_LAUNCH_ENVIRON", launched)
    box = await local(cards=2)
    [runner] = [template for template in box.provider._templates.values() if template.role == "measurement"]
    lease = await box.lease_branch_sandbox("b02", 1)
    assert runner.envs["ROCPROFILER_QUEUE_INTERPOSITION"] == "0"
    assert lease.env["ROCPROFILER_QUEUE_INTERPOSITION"] == "0"


async def test_a_toolbox_without_cards_of_its_own_refuses_a_lease(tmp_path: Path) -> None:
    toolbox = build(tmp_path).toolbox
    with pytest.raises(RequestRejected) as refused:
        await toolbox.lease_branch_sandbox("b02", 1)
    assert refused.value.code == "unsupported_kind" and "unsupported_kind" in _CODES
    await toolbox.release_branch_sandbox("a lease that never was")


# -- how long a lease waits ------------------------------------------------------------------------------------------


async def _both_cards_measuring(local: Make) -> LocalHostedToolbox:
    box = await local(a=HANG, b=HANG)
    await box.submit_test(req("a"))
    await box.submit_test(req("b"))
    await _until(lambda: _running(box) == 2 and box.provider.pool.free_cards() == (), "both cards measuring")
    return box


async def test_a_lease_that_waits_for_nothing_is_refused_at_once_when_no_card_is_free(
    local: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = await _both_cards_measuring(local)
    monkeypatch.setattr(branch_leases, "_POLL_SECONDS", 30.0)  # a lease that sleeps at all takes half a minute
    started = time.monotonic()
    with pytest.raises(SandboxUnavailable, match="not freed within 0 s"):
        await asyncio.wait_for(box.lease_branch_sandbox("agent", 1, wait_sec=0), 10)
    assert time.monotonic() - started < 5, "a lease that waits for nothing waited"
    assert (await box.measurement_capacity()).leased_cards == 0, "the refused lease gave its promise back"
    assert box.provider.pool.free_cards() == ()


async def test_a_lease_that_waits_for_nothing_takes_a_card_that_is_free(local: Make) -> None:
    box = await local(a=HANG, b=HANG)
    lease = await asyncio.wait_for(box.lease_branch_sandbox("agent", 1, wait_sec=0), 10)
    assert len(lease.gpu_ids) == 1 and (await box.measurement_capacity()).leased_cards == 1


async def test_a_positive_wait_bounds_how_long_a_lease_waits(local: Make) -> None:
    box = await _both_cards_measuring(local)
    started = time.monotonic()
    with pytest.raises(SandboxUnavailable, match="not freed within 0.5 s"):
        await asyncio.wait_for(box.lease_branch_sandbox("agent", 1, wait_sec=0.5), 20)
    waited = time.monotonic() - started
    assert 0.4 <= waited < 10, f"waited {waited:.2f} s for a wait of 0.5 s"
    assert (await box.measurement_capacity()).leased_cards == 0


async def test_a_positive_wait_takes_the_cards_a_running_test_gives_back_within_it(local: Make) -> None:
    box = await local(a=HANG, b=HANG)
    first, _ = await box.submit_test(req("a")), await box.submit_test(req("b"))
    await _until(lambda: _running(box) == 2 and box.provider.pool.free_cards() == (), "both cards measuring")
    waiting = asyncio.ensure_future(box.lease_branch_sandbox("agent", 1, wait_sec=30))
    await _until(lambda: box.leases.capacity().leased_cards == 1, "the lease promised its card")
    await box.cancel(first)
    assert len((await asyncio.wait_for(waiting, 30)).gpu_ids) == 1


async def test_no_wait_given_waits_as_long_as_a_measurement_sandbox_does(
    local: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = await _both_cards_measuring(local)
    monkeypatch.setattr(branch_leases, "LEASE_WAIT_SECONDS", 0.6)
    started = time.monotonic()
    with pytest.raises(SandboxUnavailable, match="not freed within 0.6 s"):
        await asyncio.wait_for(box.lease_branch_sandbox("agent", 1), 20)
    assert time.monotonic() - started >= 0.5, "a lease with no wait given did not wait"


@pytest.mark.parametrize("wait", [-1.0, -0.001, math.nan, math.inf])
async def test_a_wait_that_is_not_a_number_of_seconds_is_refused_before_anything_is_promised(
    local: Make, wait: float
) -> None:
    box = await local(cards=2)
    with pytest.raises(RequestRejected) as refused:
        await box.lease_branch_sandbox("agent", 1, wait_sec=wait)
    assert refused.value.code == "invalid_request" and "wait_sec" in refused.value.reason
    assert (await box.measurement_capacity()).leased_cards == 0 and box.provider.pool.free_cards() == (0, 1)
    assert len((await box.lease_branch_sandbox("agent", 1)).gpu_ids) == 1, "the refusal left no lease behind"


@pytest.mark.parametrize("wait", [None, 0, 0.0, 12.5])
def test_the_wait_a_lease_takes_is_the_default_for_none_and_the_given_number_otherwise(wait: float | None) -> None:
    expected = branch_leases.LEASE_WAIT_SECONDS if wait is None else wait
    assert branch_leases.lease_wait(wait) == expected


# -- a card some process holds is not leased ---------------------------------------------------------------------------


async def _watching_the_cards(
    local: Make, cards: int = 3, guard: CardGuard = CardGuard.ENFORCE
) -> tuple[LocalHostedToolbox, CardList]:
    holders = CardList()
    return await local(cards=cards, card_holders=holders, card_guard=guard), holders


async def test_a_lease_skips_a_card_a_process_holds(local: Make) -> None:
    box, holders = await _watching_the_cards(local)
    holders.holders = (INTRUDER,)

    lease = await box.lease_branch_sandbox("agent", 1, wait_sec=0)

    assert lease.gpu_ids == (1,)
    assert box.provider.pool.free_cards() == (0, 2), "the held card stays in the pool, un-leased"


async def test_a_lease_is_refused_at_once_when_every_free_card_is_held_and_names_who_holds_it(local: Make) -> None:
    box, holders = await _watching_the_cards(local)
    holders.holders = tuple(Holder(card=card, pid=4242 + card, command="python3 -c import torch") for card in range(3))
    started = time.monotonic()

    with pytest.raises(
        SandboxUnavailable, match=r"not freed within 0 s: .*card 0 by pid 4242 \(python3 -c import torch\)"
    ):
        await asyncio.wait_for(box.lease_branch_sandbox("agent", 1, wait_sec=0), 10)

    assert time.monotonic() - started < 5, "a lease that waits for nothing waited"
    assert (await box.measurement_capacity()).leased_cards == 0, "the refused lease gave its promise back"
    assert box.provider.pool.free_cards() == (0, 1, 2)


async def test_a_lease_that_waits_takes_the_card_when_the_process_lets_go(local: Make) -> None:
    box, holders = await _watching_the_cards(local)
    held = tuple(Holder(card=card, pid=4242 + card, command="python3 x.py") for card in range(3))
    holders.holders = held
    waiting = asyncio.ensure_future(box.lease_branch_sandbox("agent", 1, wait_sec=30))
    await asyncio.sleep(0.3)
    assert not waiting.done(), "the lease waits while every card is held"

    holders.holders = held[:2]

    assert (await asyncio.wait_for(waiting, 30)).gpu_ids == (2,)


async def test_a_lease_that_waits_gives_up_at_its_wait_and_says_who_held_the_cards(local: Make) -> None:
    box, holders = await _watching_the_cards(local)
    holders.holders = tuple(Holder(card=card, pid=4242 + card, command="") for card in range(3))

    with pytest.raises(SandboxUnavailable, match=r"not freed within 0.4 s: .*card 0 by pid 4242; card 1 by pid 4243"):
        await asyncio.wait_for(box.lease_branch_sandbox("agent", 1, wait_sec=0.4), 20)


async def test_a_lease_under_a_guard_that_only_observes_takes_a_card_a_process_holds_and_logs_it(
    local: Make, caplog: pytest.LogCaptureFixture
) -> None:
    box, holders = await _watching_the_cards(local, guard=CardGuard.OBSERVE)
    holders.holders = (INTRUDER,)

    with caplog.at_level("WARNING", logger="hyperloom.sandbox.gated_pool"):
        lease = await box.lease_branch_sandbox("agent", 1, wait_sec=0)

    assert lease.gpu_ids == (0,), "the held card was handed out as a plain pool would"
    assert [r.getMessage() for r in caplog.records if r.name == "hyperloom.sandbox.gated_pool"] == [
        "cards a process holds were handed out (the card guard observes only): "
        "held card 0 by pid 4242 (python3 -c import torch)"
    ]


async def test_a_lease_with_no_guard_named_enforces(local: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HYPERLOOM_CARD_GUARD", raising=False)
    holders = CardList()
    holders.holders = tuple(Holder(card=card, pid=4242 + card, command="x") for card in range(3))
    box = await local(cards=3, card_holders=holders)

    with pytest.raises(SandboxUnavailable, match=r"card 0 by pid 4242 \(x\); card 1 by pid 4243"):
        await box.lease_branch_sandbox("agent", 1, wait_sec=0)


# -- lease_branch_sandbox(..., wait_sec=) on every implementation: one keyword with one meaning, and a toolbox with no
# cards to lease refuses with its own refusal whatever the wait.


_LEASES = (
    RealToolbox.lease_branch_sandbox,
    LeasedToolbox.lease_branch_sandbox,
    LocalHostedToolbox.lease_branch_sandbox,
    FakeToolbox.lease_branch_sandbox,
    BranchLeases.lease,
)


@pytest.mark.parametrize("lease", _LEASES, ids=lambda lease: lease.__qualname__)
def test_every_lease_takes_wait_sec_as_a_keyword_that_defaults_to_the_bounded_wait(lease: Callable[..., Any]) -> None:
    parameter = inspect.signature(lease).parameters["wait_sec"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is None


@pytest.mark.parametrize("lease", _LEASES, ids=lambda lease: lease.__qualname__)
def test_every_lease_takes_what_it_is_charged_as_as_a_keyword(lease: Callable[..., Any]) -> None:
    """A lease class is told what to record; the toolbox's entry point records the holder's own dev lease unless told."""
    parameter = inspect.signature(lease).parameters["charge"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    default = None if lease.__name__ == "lease_branch_sandbox" else inspect.Parameter.empty
    assert parameter.default is default


def _real_without_cards(tmp_path: Path) -> RealToolbox:
    return build(tmp_path).toolbox


@pytest.mark.parametrize("make", [_real_without_cards, lambda _tmp: FakeToolbox()], ids=["real", "fake"])
@pytest.mark.parametrize("wait", [None, 0, 5.0])
async def test_a_toolbox_with_no_cards_to_lease_refuses_whatever_the_wait(
    tmp_path: Path, make: Callable[[Path], RealToolbox], wait: float | None
) -> None:
    with pytest.raises(RequestRejected) as refused:
        await make(tmp_path).lease_branch_sandbox("b02", 1, wait_sec=wait)
    assert refused.value.code == "unsupported_kind"
