# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests that wait for native builds: the ``pending_build`` state, its notices, its charges and its refusal."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.contracts.toolbox import RejectionCode
from hyperloom.contracts.measurement import (
    BuildCharge,
    BuildPayment,
    FailureClass,
    Purpose,
    TestKind,
    TestRequest,
    TestResult,
    Validity,
)
from hyperloom.contracts.recipe import ConfigDelta, RecipeDelta
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import BuildNotice
from hyperloom.contracts.blackboard.vocab import BuildOutcome
from hyperloom.contracts.toolbox import (
    RejectionCode,
    Backpressure,
    BuildState,
    BuildStatus,
    CancelOutcome,
    RequestRejected,
    TestProgress,
)
from hyperloom.toolbox.tests.fake import FakeToolbox, FakeWiring, MemoryBlackboard
from hyperloom.toolbox.tests.fake_builds import FakeBuild, FakeBuildDriver, FakeBuildEnd
from hyperloom.toolbox.attempts import TestJob
from hyperloom.toolbox.tests.fake_model import FakeToolboxConfig, Fate
from hyperloom.toolbox.queue import QueuePolicy

#: Every code a refusal may carry.
_CODES = {code.value for code in RejectionCode}

KERNEL = "sgl_kernel"
ETA = 34.0
CPU = 120.0
START = FakeToolboxConfig().start_time


def _request(branch: str = "b1", server_args: str = "--max-num-seqs 256", **overrides: object) -> TestRequest:
    fields: dict[str, object] = {
        "kind": TestKind.TEST,
        "purpose": Purpose.EXPLORE,
        "branch_id": branch,
        "parent_commit": "c0",
        "delta": RecipeDelta(config=ConfigDelta(server_args=server_args)),
    }
    return TestRequest(**{**fields, **overrides})


def _native(request: TestRequest) -> bool:
    return request.delta.config.server_args.startswith("--native")


def _rig(*, autorun: bool = True, **config: object) -> tuple[FakeToolbox, FakeBuildDriver, MemoryBlackboard]:
    driver, blackboard = FakeBuildDriver(eta=ETA), MemoryBlackboard()
    driver.need(_native, KERNEL, source="stack-a")
    box = FakeToolbox(
        FakeToolboxConfig(**config), blackboard=blackboard, autorun=autorun, wiring=FakeWiring(builds=driver)
    )
    return box, driver, blackboard


def _notices(blackboard: MemoryBlackboard) -> list[BuildNotice]:
    return [item for kind, item in blackboard.log if kind == "build"]  # type: ignore[misc]


def _kinds(blackboard: MemoryBlackboard) -> list[str]:
    return [kind for kind, _ in blackboard.log]


async def _let_builds_start() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def _submit_held(box: FakeToolbox, driver: FakeBuildDriver, *requests: TestRequest) -> list[str]:
    driver.gate.clear()
    ids = [await box.submit_test(request) for request in requests]
    await _let_builds_start()
    return ids


async def _release(box: FakeToolbox, driver: FakeBuildDriver) -> None:
    driver.gate.set()
    await box.drain()


async def test_a_test_whose_stack_needs_a_build_waits_as_pending_build_holding_no_card() -> None:
    box, driver, _ = _rig()
    (request_id,) = await _submit_held(box, driver, _request(server_args="--native a"))
    progress = await box.progress(request_id)
    key = driver.needs(_request(server_args="--native a"), None)[0].key
    assert progress == TestProgress("pending_build", builds=(BuildStatus(key, KERNEL, BuildState.BUILDING, ETA),))
    state = await box.queue_state()
    assert (state.pending_build_by_branch, state.queued, state.running) == ({"b1": 1}, 0, 0)
    assert state.builds == (BuildStatus(key, KERNEL, BuildState.BUILDING, ETA),)
    await _release(box, driver)
    assert (await box.queue_state()).builds == (BuildStatus(key, KERNEL, BuildState.READY, 0.0, CPU),)


async def test_a_stack_that_needs_no_build_never_waits_and_no_notice_is_sent() -> None:
    box, driver, blackboard = _rig(autorun=False)
    request_id = await box.submit_test(_request())
    assert (await box.progress(request_id)).state == "running"  # type: ignore[union-attr]
    await box.drain()
    assert driver.ensured == [] and _notices(blackboard) == []
    assert box.results[request_id].builds == ()


async def test_ready_builds_queue_the_test_and_card_time_starts_then_charged_to_the_starter() -> None:
    box, driver, blackboard = _rig()
    (request_id,) = await _submit_held(box, driver, _request(server_args="--native a"))
    box.executor.now += 500.0  # the build took 500 s of the toolbox's clock
    await _release(box, driver)
    result = box.results[request_id]
    key = driver.ensured[0]
    assert result.validity is Validity.SUCCEEDED
    assert result.queued_at == START + 500.0
    assert result.builds == (BuildCharge(key, KERNEL, CPU, BuildPayment.PAID),)
    assert _notices(blackboard) == [BuildNotice(request_id, key, KERNEL, BuildOutcome.READY)]


async def test_equal_keys_of_two_branches_build_once_paid_by_the_first_and_each_is_told() -> None:
    box, driver, blackboard = _rig()
    first, second = await _submit_held(
        box, driver, _request("b1", server_args="--native a"), _request("b2", server_args="--native a")
    )
    await _release(box, driver)
    key = driver.ensured[0]
    assert driver.ensured == [key]
    assert box.results[first].builds == (BuildCharge(key, KERNEL, CPU, BuildPayment.PAID),)
    assert box.results[second].builds == (BuildCharge(key, KERNEL, 0.0, BuildPayment.REUSED),)
    assert {notice.request_id for notice in _notices(blackboard)} == {first, second}
    assert len(_notices(blackboard)) == 2


async def test_a_key_already_in_the_store_never_waits_and_is_charged_as_reused() -> None:
    box, driver, blackboard = _rig()
    await box.submit_test(_request("b1", server_args="--native a"))
    await box.drain()
    notices = len(_notices(blackboard))
    later = await box.submit_test(_request("b2", server_args="--native a"))
    assert (await box.progress(later)).state == "running"  # type: ignore[union-attr]
    await box.drain()
    assert len(_notices(blackboard)) == notices
    assert box.results[later].builds == (BuildCharge(driver.ensured[0], KERNEL, 0.0, BuildPayment.REUSED),)


async def test_a_candidate_compile_error_ends_the_test_with_a_result_and_no_notice() -> None:
    box, driver, blackboard = _rig()
    driver.script(KERNEL, FakeBuild(FakeBuildEnd.COMPILE_ERROR, "kernel.cu:3: error: no member named 'foo'"))
    request_id = await box.submit_test(_request(server_args="--native a"))
    await box.drain()
    result = box.results[request_id]
    key = driver.ensured[0]
    assert (result.validity, result.failure_class) == (Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE)
    assert result.failure_reason == f"compile_error: {KERNEL} {key[:12]}: kernel.cu:3: error: no member named 'foo'"
    assert result.sandbox is None and result.gpu_seconds == 0.0 and result.queued_at is None
    assert result.builds == (BuildCharge(key, KERNEL, CPU, BuildPayment.PAID),)
    assert _notices(blackboard) == []
    assert _kinds(blackboard) == ["request", "result"]


async def test_a_machine_failure_is_told_to_the_waiting_test_and_the_build_is_retried() -> None:
    box, driver, blackboard = _rig()
    driver.script(KERNEL, FakeBuild(FakeBuildEnd.INFRA, "the build runner was evicted"))
    request_id = await box.submit_test(_request(server_args="--native a"))
    await box.drain()
    key = driver.ensured[0]
    assert driver.ensured == [key, key]
    assert _notices(blackboard) == [
        BuildNotice(request_id, key, KERNEL, BuildOutcome.FAILED, "BuildInfraError: the build runner was evicted"),
        BuildNotice(request_id, key, KERNEL, BuildOutcome.READY),
    ]
    assert box.results[request_id].validity is Validity.SUCCEEDED


async def test_machine_failures_past_the_retries_end_the_test_as_a_measurement_failure() -> None:
    box, driver, _ = _rig(max_infra_retries=1)
    driver.script(KERNEL, FakeBuild(FakeBuildEnd.INFRA), FakeBuild(FakeBuildEnd.INFRA))
    request_id = await box.submit_test(_request(server_args="--native a"))
    await box.drain()
    result = box.results[request_id]
    assert (result.validity, result.failure_class) == (Validity.MEASUREMENT_FAILED, FailureClass.INFRA)
    assert result.failure_reason is not None and "failed 2 times for the machine" in result.failure_reason
    assert len(driver.ensured) == 2


async def test_a_withdrawn_pending_test_gets_neither_notice_nor_result_when_its_build_ends() -> None:
    box, driver, blackboard = _rig()
    (request_id,) = await _submit_held(box, driver, _request(server_args="--native a"))
    assert await box.cancel(request_id) is CancelOutcome.WITHDRAWN
    assert (await box.queue_state()).pending_build_by_branch == {}
    await _release(box, driver)
    assert _notices(blackboard) == [] and request_id not in box.results
    assert _kinds(blackboard) == ["request", "withdrawal"]


async def test_a_pending_build_counts_against_the_branch_backlog() -> None:
    box, driver, blackboard = _rig(branch_queue_limit=1)
    await _submit_held(box, driver, _request(server_args="--native a"))
    with pytest.raises(Backpressure) as refused:
        await box.submit_test(_request(server_args="--native b"))
    assert (refused.value.queued, refused.value.limit) == (1, 1)
    await _release(box, driver)


def _deadline(box: FakeToolbox, seconds_from_now: float) -> QueuePolicy:
    return QueuePolicy(
        per_branch_k=2,
        global_concurrency=box.config.max_parallel_tests,
        max_queued_per_branch=box.config.branch_queue_limit,
        branch_deadline={"b1": box.now + seconds_from_now},
    )


async def test_a_build_that_would_end_past_the_deadline_is_refused_and_nothing_is_written() -> None:
    box, driver, blackboard = _rig()
    await box.set_policy(_deadline(box, ETA - 1))
    with pytest.raises(RequestRejected) as refused:
        await box.submit_test(_request(server_args="--native a"))
    assert refused.value.code == RejectionCode.BUILD_AFTER_DEADLINE
    assert KERNEL in refused.value.reason and "eta 34 s" in refused.value.reason
    assert blackboard.log == [] and box.requests == {} and driver.ensured == []


async def test_the_deadline_counts_the_median_test_of_the_kind_after_the_build() -> None:
    box, driver, _ = _rig(attempt_seconds=600.0)
    await box.submit_test(_request(branch="b2"))
    await box.drain()
    await box.set_policy(_deadline(box, ETA + 300))
    with pytest.raises(RequestRejected) as refused:
        await box.submit_test(_request(server_args="--native a"))
    assert refused.value.code == RejectionCode.BUILD_AFTER_DEADLINE and "one test (600 s)" in refused.value.reason
    await box.set_policy(_deadline(box, ETA + 700))
    await box.submit_test(_request(server_args="--native a"))
    await box.drain()


async def test_a_deadline_does_not_count_the_eta_of_builds_that_are_ready() -> None:
    box, driver, _ = _rig(attempt_seconds=600.0)
    await box.submit_test(_request("b2", server_args="--native a"))
    await box.drain()
    await box.set_policy(_deadline(box, 600 + ETA - 1))
    request_id = await box.submit_test(_request(server_args="--native a"))
    await box.drain()
    assert box.results[request_id].builds[0].payment is BuildPayment.REUSED


async def test_a_test_without_builds_that_would_end_past_the_deadline_is_refused_and_nothing_is_written() -> None:
    box, _, blackboard = _rig(attempt_seconds=1800.0)
    await box.submit_test(_request(branch="b2"))
    await box.drain()
    written = list(blackboard.log)
    await box.set_policy(_deadline(box, 300))
    with pytest.raises(RequestRejected) as refused:
        await box.submit_test(_request())
    assert refused.value.code == RejectionCode.TEST_AFTER_DEADLINE and "one test (1800 s)" in refused.value.reason
    assert RejectionCode.TEST_AFTER_DEADLINE in _CODES
    assert blackboard.log == written and len(box.requests) == 1


async def test_a_test_without_builds_is_admitted_when_one_test_ends_before_the_deadline() -> None:
    box, _, _ = _rig(attempt_seconds=1800.0)
    await box.submit_test(_request(branch="b2"))
    await box.drain()
    await box.set_policy(_deadline(box, 1900))
    request_id = await box.submit_test(_request())
    await box.drain()
    assert box.results[request_id].validity is Validity.SUCCEEDED


async def test_a_test_without_builds_is_admitted_while_no_test_of_its_kind_has_finished() -> None:
    box, _, _ = _rig()
    await box.set_policy(_deadline(box, 1.0))
    request_id = await box.submit_test(_request())
    await box.drain()
    assert box.results[request_id].validity is Validity.SUCCEEDED


async def _queued_behind_a_running_test(seconds_to_deadline: float) -> tuple[FakeToolbox, MemoryBlackboard, str]:
    """A test of b1 admitted with its deadline ``seconds_to_deadline`` away, queued behind a test of b2 that holds the
    only card; a test takes 1800 s."""
    box, _, blackboard = _rig(autorun=False, attempt_seconds=1800.0, max_parallel_tests=1)
    box.executor.gate.set()
    await box.submit_test(_request(branch="b2"))
    await box.drain()
    box.executor.gate.clear()
    await box.submit_test(_request(branch="b2"))
    await box.set_policy(_deadline(box, seconds_to_deadline))
    request_id = await box.submit_test(_request())
    assert (await box.progress(request_id)).state == "queued"  # type: ignore[union-attr]
    return box, blackboard, request_id


def _withdrawals(blackboard: MemoryBlackboard) -> dict[str, str]:
    return {item.request_id: item.reason for kind, item in blackboard.log if kind == "withdrawal"}  # type: ignore[union-attr]


async def test_a_test_queued_until_it_would_end_past_the_deadline_is_withdrawn_unstarted_and_the_next_runs() -> None:
    box, blackboard, request_id = await _queued_behind_a_running_test(1900)
    behind = await box.submit_test(_request(branch="b3"))
    box.executor.gate.set()
    await box.drain()
    assert _withdrawals(blackboard)[request_id].startswith(f"{RejectionCode.TEST_AFTER_DEADLINE}: one test (1800 s)")
    assert request_id not in box.results
    assert box.results[behind].validity is Validity.SUCCEEDED and box.now == START + 3 * 1800


async def test_a_queued_test_whose_deadline_comes_forward_is_withdrawn_unstarted_when_it_no_longer_fits() -> None:
    box, blackboard, request_id = await _queued_behind_a_running_test(10_000)
    await box.set_policy(_deadline(box, 3000))
    box.executor.gate.set()
    await box.drain()
    assert _withdrawals(blackboard)[request_id].startswith(RejectionCode.TEST_AFTER_DEADLINE)
    assert request_id not in box.results and box.now == START + 2 * 1800


async def test_a_queued_test_that_still_fits_when_its_turn_comes_starts() -> None:
    box, blackboard, request_id = await _queued_behind_a_running_test(3700)
    box.executor.gate.set()
    await box.drain()
    assert box.results[request_id].validity is Validity.SUCCEEDED and _withdrawals(blackboard) == {}


MINUTE = 60.0
_ACCURACY = {"kind": TestKind.ACCURACY, "purpose": Purpose.ACCURACY, "accuracy": True}
_PROFILE = {"kind": TestKind.PROFILE, "purpose": Purpose.PROFILE}


async def _finished(box: FakeToolbox, minutes: float, **request: object) -> None:
    """A test of ``request`` that took ``minutes`` and has ended, in the log ``box`` reads how long a test takes from."""
    box.executor.config = replace(box.config, attempt_seconds=minutes * MINUTE)
    await box.submit_test(_request(**request))
    await box.drain()


async def _eight_slots(*test_minutes: float) -> tuple[FakeToolbox, MemoryBlackboard]:
    """A toolbox of eight slots in which a profile took 20 min and one test each of ``test_minutes``; it holds every
    attempt from here on."""
    box, _, blackboard = _rig(autorun=False, max_parallel_tests=8)
    await _finished(box, 20, **_PROFILE)
    for minutes in test_minutes:
        await _finished(box, minutes)
    box.executor.gate.clear()
    return box, blackboard


def _b1_ends_in(box: FakeToolbox, minutes: float) -> QueuePolicy:
    """Eight tests of a branch at once, and b1's deadline ``minutes`` from now."""
    return QueuePolicy(per_branch_k=8, global_concurrency=8, branch_deadline={"b1": box.now + minutes * MINUTE})


async def _profile_and_seven_tests(box: FakeToolbox, profiled: str = "b1") -> tuple[str, list[str]]:
    """Submit a profile of the branch ``profiled``, whose turn comes at once, and seven tests of b1 behind it; their
    ids."""
    profile = await box.submit_test(_request(profiled, **_PROFILE, server_args="--next"))
    return profile, [await box.submit_test(_request(server_args=f"--behind {index}")) for index in range(7)]


async def _withdrawn_for_its_deadline(box: FakeToolbox, blackboard: MemoryBlackboard, profile: str) -> str:
    """Why ``profile`` was withdrawn, once the eight tests that run beside each other have ended measured."""
    assert (await box.queue_state()).running_by_branch == {"b1": 8}, "the seven tests start beside the running one"
    await box.drain()
    assert profile not in box.results and len(box.withdrawn) == 1
    assert all(result.validity is Validity.SUCCEEDED for result in box.results.values())
    return _withdrawals(blackboard)[profile]


@pytest.mark.parametrize(
    ("test_minutes", "running", "minutes_to_deadline", "expected"),
    [((20, 20, 25), {}, 40, 1500), ((20,), _ACCURACY, 39, 1200)],
    ids=["a_test_as_the_longest_of_its_kind", "a_test_of_a_kind_without_history_as_the_longest_test"],
)
async def test_a_profile_that_would_end_past_its_deadline_after_the_running_tests_is_withdrawn_and_holds_no_slot(
    test_minutes: tuple[float, ...], running: dict[str, object], minutes_to_deadline: float, expected: int
) -> None:
    """A profile takes 20 min. The test that has just started is expected to take as long as the longest finished test
    of its kind, not the median one, which half the tests outrun; of a kind no test of which has finished, as long as
    the longest test of any kind. Begun at that end, the profile would end past its branch's deadline: the queue is not
    held for it, so the seven tests behind it start beside the running one."""
    box, blackboard = await _eight_slots(*test_minutes)
    await box.submit_test(_request(**running, server_args="--running"))
    await box.set_policy(_b1_ends_in(box, minutes_to_deadline))
    profile, _ = await _profile_and_seven_tests(box)

    withdrawn = await _withdrawn_for_its_deadline(box, blackboard, profile)

    assert withdrawn.startswith(f"{RejectionCode.TEST_AFTER_DEADLINE}: one test (1200 s) would end")
    assert withdrawn.endswith(f"begun once the running tests have ended (expected to end in {expected} s)")


async def test_a_test_in_an_infrastructure_retry_is_expected_to_end_a_whole_test_after_its_retry_began(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first attempt failed for the infrastructure after 5 min and the retry has just begun: it is expected to take
    the 20 min a test takes from there, not the 15 min left of a test begun with the first attempt."""
    box, blackboard = await _eight_slots(20)
    run, retried = box.executor.run, asyncio.Event()

    async def held_at_its_retry(job: TestJob) -> TestResult:
        if job.attempt > 1:
            box.executor.gate.clear()
            retried.set()
        return await run(job)

    monkeypatch.setattr(box.executor, "run", held_at_its_retry)
    box.script(lambda request: "--retried" in request.delta.config.server_args, [Fate.INFRA])
    box.executor.config = replace(box.config, attempt_seconds=5 * MINUTE)
    box.executor.gate.set()
    await box.submit_test(_request(server_args="--retried"))
    await asyncio.wait_for(retried.wait(), 5)
    await box.set_policy(_b1_ends_in(box, 39))
    profile, _ = await _profile_and_seven_tests(box)

    withdrawn = await _withdrawn_for_its_deadline(box, blackboard, profile)

    assert withdrawn.endswith("(expected to end in 1200 s)")


async def test_a_hold_is_given_up_once_a_running_test_has_outrun_every_test_of_its_kind() -> None:
    """Tests and profiles took 20 min, so a profile 41 min before its deadline holds the queue behind a test that has
    just started. That test still runs when the scheduler next sets the policy 20 min later: nothing says when it ends,
    so it is expected to take as long again, the profile is withdrawn, and the seven tests behind it start in time."""
    box, blackboard = await _eight_slots(20)
    await box.submit_test(_request(server_args="--running"))
    policy = _b1_ends_in(box, 41)
    await box.set_policy(policy)
    profile, _ = await _profile_and_seven_tests(box)
    assert (await box.queue_state()).running_by_branch == {"b1": 1}, "the queue is held for the profile"

    box.executor.now += 20 * MINUTE + 5
    await box.set_policy(policy)

    withdrawn = await _withdrawn_for_its_deadline(box, blackboard, profile)
    assert withdrawn.endswith("(expected to end in 1200 s)")


async def test_a_profile_of_a_branch_without_a_deadline_is_held_to_the_latest_deadline_of_any_branch() -> None:
    """The integration branch has no deadline, and its profile keeps the tests of every branch from starting. Begun as
    the running test ends, in 20 min, it would end 10 min after b1's exploration does: it is withdrawn at its turn."""
    box, blackboard = await _eight_slots(20)
    await box.submit_test(_request(server_args="--running"))
    await box.set_policy(_b1_ends_in(box, 30))
    profile, _ = await _profile_and_seven_tests(box, INTEGRATION_BRANCH)

    withdrawn = await _withdrawn_for_its_deadline(box, blackboard, profile)

    assert withdrawn.endswith("(expected to end in 1200 s)")


async def test_a_test_that_failed_does_not_say_how_long_the_running_tests_take() -> None:
    """One test stalled and ended after 90 min as the candidate's failure; the tests that succeeded took 20 min. A
    profile 100 min before its deadline holds the queue behind a test that has just started, and runs."""
    box, blackboard = await _eight_slots(20)
    box.script(lambda request: "--stalled" in request.delta.config.server_args, [Fate.CANDIDATE])
    await _finished(box, 90, server_args="--stalled")
    await _finished(box, 20)
    box.executor.gate.clear()
    await box.submit_test(_request(server_args="--running"))
    await box.set_policy(_b1_ends_in(box, 100))
    profile = await box.submit_test(_request(**_PROFILE, server_args="--next"))

    state = await box.queue_state()
    assert (state.running_by_branch, state.queued_by_branch) == ({"b1": 1}, {"b1": 1}), "held, not withdrawn"
    await box.drain()
    assert box.results[profile].validity is Validity.SUCCEEDED and box.withdrawn == {}


async def test_a_test_that_has_ended_and_whose_result_is_being_written_is_expected_to_take_no_more_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The queue is looked at while the running test's result is written: the test still holds its slot, and the
    profile behind it, 41 min before its deadline, starts as soon as it leaves."""
    box, blackboard = await _eight_slots(20)
    write, writing, written = blackboard.write_result, asyncio.Event(), asyncio.Event()

    async def held_write(result: object) -> None:
        writing.set()
        await written.wait()
        await write(result)

    await box.submit_test(_request(server_args="--running"))
    policy = _b1_ends_in(box, 41)
    await box.set_policy(policy)
    profile = await box.submit_test(_request(**_PROFILE, server_args="--next"))
    monkeypatch.setattr(blackboard, "write_result", held_write)
    box.executor.gate.set()
    await asyncio.wait_for(writing.wait(), 5)

    await box.set_policy(policy)

    assert (await box.queue_state()).queued_by_branch == {"b1": 1}, "the profile is still held, not withdrawn"
    written.set()
    await box.drain()
    assert box.results[profile].validity is Validity.SUCCEEDED and box.withdrawn == {}


async def test_a_profile_that_ends_by_its_deadline_after_the_running_tests_holds_the_queue_and_runs() -> None:
    box, blackboard = await _eight_slots(20, 20, 25)
    await box.submit_test(_request(server_args="--running"))
    await box.set_policy(_b1_ends_in(box, 45))
    profile = await box.submit_test(_request(**_PROFILE, server_args="--next"))

    state = await box.queue_state()
    assert (state.running_by_branch, state.queued_by_branch, state.idle_test_slots) == ({"b1": 1}, {"b1": 1}, 0)
    await box.drain()
    assert box.results[profile].validity is Validity.SUCCEEDED and _withdrawals(blackboard) == {}


# --- a restart while a test waits for its build ------------------------------------------------------------------------


def _restartable(log: Path, driver: FakeBuildDriver, blackboard: MemoryBlackboard) -> FakeToolbox:
    """A toolbox over ``log``; a second one over the same log, driver (the shared store) and blackboard is a restart."""
    return FakeToolbox(FakeToolboxConfig(), blackboard=blackboard, wiring=FakeWiring(builds=driver, log_path=log))


async def _died_waiting(tmp_path: Path) -> tuple[FakeBuildDriver, MemoryBlackboard, str, str]:
    """A test accepted and waiting for its build when the toolbox dies; the build never got past the gate."""
    driver, blackboard = FakeBuildDriver(eta=ETA), MemoryBlackboard()
    driver.need(_native, KERNEL, source="stack-a")
    box = _restartable(tmp_path / "submissions.jsonl", driver, blackboard)
    (request_id,) = await _submit_held(box, driver, _request(server_args="--native a"))
    await box.close()
    assert driver.ensured == [] and box.results == {}
    return driver, blackboard, request_id, driver.needs(_request(server_args="--native a"), None)[0].key


async def _restart(tmp_path: Path, driver: FakeBuildDriver, blackboard: MemoryBlackboard) -> FakeToolbox:
    again = _restartable(tmp_path / "submissions.jsonl", driver, blackboard)
    await again.check_test(_request())  # the fake toolbox starts, and recovers its log, on first use
    await _let_builds_start()
    return again


async def test_a_test_waiting_for_a_build_nobody_ran_builds_it_after_a_restart(tmp_path: Path) -> None:
    driver, blackboard, request_id, key = await _died_waiting(tmp_path)
    driver.gate.set()  # nothing builds the key while the toolbox is down

    again = await _restart(tmp_path, driver, blackboard)
    await again.drain()

    assert driver.ensured == [key], "planned again from the logged request and built once"
    result = again.results[request_id]
    assert result.validity is Validity.SUCCEEDED
    assert result.builds == (BuildCharge(key, KERNEL, CPU, BuildPayment.PAID),)


async def test_a_test_whose_build_is_still_running_waits_for_it_after_a_restart(tmp_path: Path) -> None:
    driver, blackboard, request_id, key = await _died_waiting(tmp_path)

    again = await _restart(tmp_path, driver, blackboard)  # the gate is still closed: the key is being built
    progress = await again.progress(request_id)
    assert progress == TestProgress("pending_build", builds=(BuildStatus(key, KERNEL, BuildState.BUILDING, ETA),))
    assert again.results == {}

    await _release(again, driver)
    assert again.results[request_id].validity is Validity.SUCCEEDED
    assert driver.ensured == [key]


async def test_a_test_whose_build_landed_while_the_toolbox_was_down_is_queued_at_once(tmp_path: Path) -> None:
    driver, blackboard, request_id, key = await _died_waiting(tmp_path)
    driver.gate.set()
    (inputs,) = driver.needs(_request(server_args="--native a"), None)
    await driver.ensure(inputs)  # another toolbox on the store finished the key meanwhile
    ensured = list(driver.ensured)

    again = await _restart(tmp_path, driver, blackboard)
    await again.drain()

    assert driver.ensured == ensured, "a ready key is read from the store, not built again"
    result = again.results[request_id]
    assert result.validity is Validity.SUCCEEDED
    assert result.builds == (BuildCharge(key, KERNEL, 0.0, BuildPayment.REUSED),)
