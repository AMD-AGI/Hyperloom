# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The runner's watch on its cards in a pod, whose pid namespace is its own: it counts what holds them and says in the
signed result how it told a foreign holder from the test's own."""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import CARD_CLEAN, CARD_FOREIGN, CARD_UNKNOWN
from hyperloom.measure.runner.card_watch import AFTER_TEST, BEFORE_TEST, DURING_TEST, GONE_ON_REREAD, CardWatch
from hyperloom.measure.runner.tests.conftest import SettleClock
from hyperloom.measure.runner.service import RunnerFailure
from hyperloom.sandbox import card_occupancy
from hyperloom.sandbox.card_occupancy import (
    EXCESS_SETTLE_SEC,
    METHOD_CENSUS,
    METHOD_CENSUS_FDINFO,
    CardGuard,
    OwnProcesses,
)
from hyperloom.sandbox.card_occupancy import read_holders as read_the_machine
from hyperloom.sandbox.tests.kernel_tree import KernelTree

CARD = 5
SERVER_VRAM = 200 << 30
FOREIGN_VRAM = 3 << 30


@pytest.fixture
def pod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> KernelTree:
    machine = KernelTree(tmp_path, pid_namespace="pid:[4026540000]")
    machine.opened_only(1_600_000)
    monkeypatch.setattr(
        card_occupancy, "read_holders", lambda cards: read_the_machine(cards, kfd=machine.kfd, procfs=machine.procfs)
    )
    return machine


def _watch(pod: KernelTree, guard: CardGuard) -> CardWatch:
    return CardWatch((CARD,), OwnProcesses(frozenset({100}), procfs=pod.procfs), guard)


def _server(pod: KernelTree) -> None:
    pod.holds(1_700_000, CARD, vram=SERVER_VRAM, queues=6)
    pod.process(6_000)
    pod.renders(6_000, CARD, kib=SERVER_VRAM >> 10)


def test_a_pod_whose_card_only_the_server_holds_is_clean_and_the_result_says_how_that_was_told(pod: KernelTree) -> None:
    watch = _watch(pod, CardGuard.ENFORCE)
    watch.check(BEFORE_TEST)
    _server(pod)
    watch.check(DURING_TEST)
    watch.check(AFTER_TEST)
    watch.enforce_guard()

    statement = watch.statement()
    assert statement is not None and (statement.state, statement.reason, statement.checks) == (CARD_CLEAN, None, 3)
    assert statement.method == METHOD_CENSUS_FDINFO
    assert statement.to_document()["method"] == "census+fdinfo"


def test_a_holder_of_the_card_before_the_test_starts_refuses_it_under_enforce_and_is_only_noted_under_observe(
    pod: KernelTree,
) -> None:
    pod.holds(1_900_000, CARD, vram=FOREIGN_VRAM, queues=2)
    enforcing, observing = _watch(pod, CardGuard.ENFORCE), _watch(pod, CardGuard.OBSERVE)
    for watch in (enforcing, observing):
        watch.check(BEFORE_TEST)

    with pytest.raises(RunnerFailure) as refused:
        enforcing.enforce_guard()
    assert refused.value.error_class == "foreign_process_on_card"
    assert "host pid 1900000 on card 5 (3.0 GiB resident, 2 queues), first seen" in str(refused.value)
    observing.enforce_guard()
    assert observing.observation() is not None and "CARD GUARD OBSERVES ONLY" in observing.observation()  # type: ignore[operator]
    statement = observing.statement()
    assert statement is not None and statement.state == CARD_FOREIGN and statement.method == METHOD_CENSUS_FDINFO


def test_a_second_holder_that_appears_while_the_test_runs_is_caught_and_one_that_has_gone_again_stays_on_record(
    pod: KernelTree,
) -> None:
    _server(pod)
    watch = _watch(pod, CardGuard.ENFORCE)
    watch.check(DURING_TEST)
    pod.holds(1_900_000, CARD, vram=FOREIGN_VRAM, queues=2)
    watch.check(DURING_TEST)
    shutil.rmtree(pod.kfd / "proc" / "1900000")
    watch.check(AFTER_TEST)

    with pytest.raises(RunnerFailure) as refused:
        watch.enforce_guard()
    assert "2 processes with memory on card 5 at once" in str(refused.value) and "during the test" in str(refused.value)


def test_memory_no_process_of_the_pod_accounts_for_is_caught_while_the_server_is_between_two_starts(
    pod: KernelTree,
) -> None:
    pod.holds(1_900_000, CARD, vram=FOREIGN_VRAM, queues=2)
    watch = _watch(pod, CardGuard.ENFORCE)

    watch.check(DURING_TEST)

    with pytest.raises(RunnerFailure) as refused:
        watch.enforce_guard()
    assert "3.0 GiB on card 5 that no process this container sees accounts for" in str(refused.value)


@pytest.mark.parametrize("own_mib", [0, 2])
def test_a_foreign_server_first_seen_while_it_is_small_is_not_remembered_as_the_tests_own(
    pod: KernelTree, own_mib: int
) -> None:
    """Another container's vLLM 0.36.0 server takes the card while the test's own is still starting, with no memory on
    the card yet or the few MiB of a process that only opened it: the first look finds the foreign one within what its
    queues are allowed, and the next one, with its weights loaded, reports it."""
    pod.process(6_000)
    pod.renders(6_000, CARD, kib=own_mib << 10)
    pod.holds(1_900_000, CARD, vram=905 << 20, queues=3)
    watch = _watch(pod, CardGuard.ENFORCE)
    watch.check(DURING_TEST)
    pod.holds(1_900_000, CARD, vram=170 << 30, queues=3)
    watch.check(DURING_TEST)

    with pytest.raises(RunnerFailure, match="that no process this container sees accounts for") as refused:
        watch.enforce_guard()
    assert refused.value.error_class == "foreign_process_on_card"


def test_the_tests_own_server_first_seen_with_three_queues_is_remembered_once_it_has_stopped(pod: KernelTree) -> None:
    """Its descriptors are closed and the kernel still lists its memory past the settle time."""
    pod.process(6_000)
    pod.renders(6_000, CARD, kib=373 << 10)
    pod.holds(1_700_000, CARD, vram=905 << 20, queues=3)
    watch = _watch(pod, CardGuard.ENFORCE)
    watch.check(DURING_TEST)
    shutil.rmtree(pod.procfs / "6000")
    pod.holds(1_700_000, CARD, vram=SERVER_VRAM, queues=0)
    watch.check(DURING_TEST)
    watch.enforce_guard()

    statement = watch.statement()
    assert statement is not None and statement.state == CARD_CLEAN


def test_a_look_that_could_not_set_the_memory_against_the_pods_processes_says_the_weaker_method(
    pod: KernelTree,
) -> None:
    _server(pod)
    (pod.procfs / "6000" / "fdinfo" / "3").write_text("drm-memory-vram: 1 furlongs\n")
    watch = _watch(pod, CardGuard.ENFORCE)

    watch.check(DURING_TEST)

    statement = watch.statement()
    assert statement is not None and statement.state == CARD_CLEAN and statement.method == METHOD_CENSUS


def test_a_look_the_probe_cannot_make_leaves_the_result_unknown_with_no_method(pod: KernelTree) -> None:
    shutil.rmtree(pod.kfd / "proc")
    watch = _watch(pod, CardGuard.ENFORCE)

    watch.check(BEFORE_TEST)

    statement = watch.statement()
    assert statement is not None and statement.state == CARD_UNKNOWN and statement.method is None
    assert statement.reason is not None and "no AMD GPU driver" in statement.reason


def test_the_previous_tests_server_still_listed_before_the_test_is_not_foreign_once_it_has_gone(
    pod: KernelTree, monkeypatch: pytest.MonkeyPatch, settle_clock: SettleClock
) -> None:
    """In a pod the census cannot name a holder, so before the test any holder counts; the previous test's exiting server
    (its memory already freed, a queue still listed) is gone from the kernel's list within the settle time."""
    pod.holds(1_700_000, CARD, vram=0, queues=1)
    read_pod = card_occupancy.read_holders

    def read(cards):
        if settle_clock.now >= 1.0 and (pod.kfd / "proc" / "1700000").exists():
            shutil.rmtree(pod.kfd / "proc" / "1700000")
        return read_pod(cards)

    monkeypatch.setattr(card_occupancy, "read_holders", read)
    watch = _watch(pod, CardGuard.ENFORCE)

    watch.check(BEFORE_TEST)
    watch.enforce_guard()

    statement = watch.statement()
    assert statement is not None and (statement.state, statement.checks) == (CARD_CLEAN, 1)
    assert settle_clock.sleeps == [0.5, 0.5]


def _checks(watch: CardWatch) -> int:
    statement = watch.statement()
    return 0 if statement is None else statement.checks


def _a_holder_for(
    pod: KernelTree, monkeypatch: pytest.MonkeyPatch, settle_clock: SettleClock, seconds: float, vram: int = 100 << 20
) -> None:
    """A process outside the pod's view opens the card beside the server with ``vram``, and is gone from the kernel's
    list ``seconds`` after it is first read there."""
    pod.holds(1_900_000, CARD, vram=vram, queues=1)
    read_pod = card_occupancy.read_holders
    first: list[float] = []

    def read(cards):
        if not first:
            first.append(settle_clock.now)
        if settle_clock.now - first[0] >= seconds and (pod.kfd / "proc" / "1900000").exists():
            shutil.rmtree(pod.kfd / "proc" / "1900000")
        return read_pod(cards)

    monkeypatch.setattr(card_occupancy, "read_holders", read)


def test_a_second_holder_gone_when_the_look_reads_again_neither_ends_the_test_nor_refuses_it_and_is_noted(
    pod: KernelTree, monkeypatch: pytest.MonkeyPatch, settle_clock: SettleClock
) -> None:
    """A short-lived process that opened each card for a moment, gone before the look has read the card again: the result
    is kept and signed clean, and the runner's note names what the first read saw, the card and when."""
    _server(pod)
    _a_holder_for(pod, monkeypatch, settle_clock, 1.0)
    watch = CardWatch((CARD,), OwnProcesses(frozenset({100}), procfs=pod.procfs), CardGuard.ENFORCE, poll_sec=0.01)
    ended = threading.Event()

    with watch.watching(ended.set):
        deadline = time.monotonic() + 5.0
        while _checks(watch) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    watch.enforce_guard()

    assert not ended.is_set() and _checks(watch) >= 3
    statement = watch.statement()
    assert statement is not None and (statement.state, statement.reason) == (CARD_CLEAN, None)
    note = watch.observation()
    assert note is not None and note.startswith("CARD GUARD DID NOT REFUSE: this result was kept although")
    assert "2 processes with memory on card 5 at once" in note and "host pid 1900000 with 0.1 GiB" in note
    assert f"during the test, {GONE_ON_REREAD}" in note


@pytest.mark.parametrize("stay_sec", [7.0, 9.5, 12.0])
def test_a_holder_above_the_tolerance_listed_longer_than_the_settle_is_refused(
    pod: KernelTree, monkeypatch: pytest.MonkeyPatch, settle_clock: SettleClock, stay_sec: float
) -> None:
    """One look, one budget: the census reads once, the watch reads again for ``EXCESS_SETTLE_SEC`` from the first read,
    so a holder of more than 512 MiB listed 7 to 12 s is not spared (it was for up to about 12.5 s with two settles)."""
    _server(pod)
    _a_holder_for(pod, monkeypatch, settle_clock, stay_sec, vram=FOREIGN_VRAM)
    watch = _watch(pod, CardGuard.ENFORCE)

    watch.check(DURING_TEST)

    assert sum(settle_clock.sleeps) == pytest.approx(EXCESS_SETTLE_SEC)
    with pytest.raises(RunnerFailure, match="during the test"):
        watch.enforce_guard()


def test_a_holder_above_the_tolerance_gone_within_the_settle_is_spared_after_one_budget(
    pod: KernelTree, monkeypatch: pytest.MonkeyPatch, settle_clock: SettleClock
) -> None:
    _server(pod)
    _a_holder_for(pod, monkeypatch, settle_clock, 3.0, vram=FOREIGN_VRAM)
    watch = _watch(pod, CardGuard.ENFORCE)

    watch.check(DURING_TEST)
    watch.enforce_guard()

    assert sum(settle_clock.sleeps) == pytest.approx(3.0)
    assert watch.observation() is not None


def test_an_observing_guard_records_what_the_first_read_saw_and_does_not_read_again(
    pod: KernelTree, monkeypatch: pytest.MonkeyPatch, settle_clock: SettleClock
) -> None:
    _server(pod)
    _a_holder_for(pod, monkeypatch, settle_clock, 0.3)
    watch = _watch(pod, CardGuard.OBSERVE)

    watch.check(DURING_TEST)

    assert settle_clock.sleeps == []
    statement = watch.statement()
    assert statement is not None and statement.state == CARD_FOREIGN
    assert GONE_ON_REREAD not in (statement.reason or "")
    note = watch.observation()
    assert note is not None and note.startswith("CARD GUARD OBSERVES ONLY")


def test_a_second_holder_still_there_when_the_look_reads_again_ends_the_test_and_refuses_it(
    pod: KernelTree, monkeypatch: pytest.MonkeyPatch, settle_clock: SettleClock
) -> None:
    _server(pod)
    _a_holder_for(pod, monkeypatch, settle_clock, float("inf"))
    watch = CardWatch((CARD,), OwnProcesses(frozenset({100}), procfs=pod.procfs), CardGuard.ENFORCE, poll_sec=0.01)
    ended = threading.Event()

    with watch.watching(ended.set):
        assert ended.wait(5.0), "the watch ended the test at the look that read the card again"
    with pytest.raises(RunnerFailure) as refused:
        watch.enforce_guard()

    assert "2 processes with memory on card 5 at once" in str(refused.value) and "during the test" in str(refused.value)
    assert GONE_ON_REREAD not in str(refused.value)


def test_a_holder_first_seen_once_a_completed_test_has_ended_is_kept_with_a_note_and_named_in_the_result(
    pod: KernelTree,
) -> None:
    """The test completed, its measured work done and its server stopped: no look found the holder while it measured."""
    _server(pod)
    watch = _watch(pod, CardGuard.ENFORCE)
    watch.check(DURING_TEST)
    pod.holds(1_900_000, CARD, vram=FOREIGN_VRAM, queues=2)
    watch.check(AFTER_TEST)

    watch.enforce_guard()

    note = watch.observation()
    assert note is not None and note.startswith("CARD GUARD DID NOT REFUSE: this result was kept")
    assert "card 5" in note and "after the test" in note
    statement = watch.statement()
    assert statement is not None and statement.state == CARD_FOREIGN and "after the test" in (statement.reason or "")


def test_a_holder_first_seen_once_a_failed_test_has_ended_refuses_it(pod: KernelTree) -> None:
    """It may be why the test failed (an out-of-memory beside it), so the failure is not signed as the candidate's."""
    _server(pod)
    watch = _watch(pod, CardGuard.ENFORCE)
    watch.check(DURING_TEST)
    pod.holds(1_900_000, CARD, vram=FOREIGN_VRAM, queues=2)
    watch.check(AFTER_TEST)

    with pytest.raises(RunnerFailure, match="after the test"):
        watch.enforce_guard(test_failed=True)


def test_a_holder_seen_while_the_test_ran_still_refuses_however_long_it_stays_after(pod: KernelTree) -> None:
    _server(pod)
    watch = _watch(pod, CardGuard.ENFORCE)
    pod.holds(1_900_000, CARD, vram=FOREIGN_VRAM, queues=2)
    watch.check(DURING_TEST)
    watch.check(AFTER_TEST)

    with pytest.raises(RunnerFailure, match="during the test"):
        watch.enforce_guard()
    assert watch.observation() is None
