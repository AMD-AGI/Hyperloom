# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which infrastructure failures :class:`AttemptRunner` retries."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from hyperloom.contracts.measurement import (
    FailureClass,
    Purpose,
    SandboxFacts,
    TestKind,
    TestRequest,
    TestResult,
    Validity,
)
from hyperloom.contracts.recipe import ConfigDelta, RecipeDelta
from hyperloom.measure.boot_watch import HUNG_BEFORE_READY
from hyperloom.measure.failures import (
    FOREIGN_PROCESS_ON_CARD,
    FRAMEWORK_VERSION_MISMATCH,
    HF_CACHE_PERMISSION,
    HUB_RATE_LIMITED,
    INFRA_ERROR_CLASSES,
    JIT_BUILD_TIMEOUT,
    OUTPUT_TOO_LARGE,
    PROFILER_DIED,
    PROFILER_HUNG,
    PROFILER_STOP_TIMED_OUT,
    PROFILE_REFUSED,
    PROFILER_SNAPSHOT_FAILED,
    RESULT_DOWNLOAD_INCOMPLETE,
    TEST_TIMEOUT_REASON,
    FailureEvidence,
    StepFailure,
    classify_test_failure,
)
from hyperloom.measure.runner.import_outcome import INERT_PATCH
from inference_suite.contracts import FailedStep
from hyperloom.toolbox.attempts import (
    NODE_BLAMELESS_INFRA_REASONS,
    RUNNER_START_TIMEOUT,
    WAITED_INFRA_REASONS,
    UNAVOIDED_INFRA_REASONS,
    RUNNER_LOST,
    RUNNER_START_FAILED,
    SANDBOX_CREATE_FAILED,
    INFRA_BACKOFF_SECONDS,
    AttemptRunner,
    InfraBackoff,
    TestJob,
)

INERT_REASON = f"{INERT_PATCH}: process 1 imported aiter from /sgl-workspace/aiter/aiter/__init__.py, not from the farm"
PORT_REASON = "port_in_use: [Errno 98] address already in use"
DISK_FULL_REASON = "disk_full: OSError: [Errno 122] Disk quota exceeded: '/work/.cache/triton/k.json'"
HUNG_REASON = f"{HUNG_BEFORE_READY}: no output for 600s before the server was ready"
#: Failures that are not the node's: cards a process outside the test held, no sandbox from the platform in time.
FOREIGN_REASON = f"{FOREIGN_PROCESS_ON_CARD}: card 3 held by pid 4242 (python)"
START_TIMEOUT_REASON = RUNNER_START_TIMEOUT


class _FakeTime:
    """A clock that only a wait moves, and the waits it was asked for."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.waits: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


class _ScriptedExecutor:
    """Fails every attempt with ``reason`` as an infrastructure failure, each on its own node; ``started`` is the clock
    at each attempt. A sequence of reasons gives one per attempt, the last for every later one."""

    def __init__(self, reason: str | tuple[str, ...], clock: _FakeTime | None = None) -> None:
        self.reasons = (reason,) if isinstance(reason, str) else reason
        self.reason = self.reasons[0]
        self.jobs: list[TestJob] = []
        self.clock = clock or _FakeTime()
        self.started: list[float] = []

    async def run(self, job: TestJob) -> TestResult:
        self.jobs.append(job)
        self.started.append(self.clock())
        return TestResult(
            request_id="r1",
            validity=Validity.MEASUREMENT_FAILED,
            failure_class=FailureClass.INFRA,
            failure_reason=self.reasons[min(job.attempt, len(self.reasons)) - 1],
            sandbox=SandboxFacts(sandbox_id=f"s{job.attempt}", node_name=f"n{job.attempt}"),
        )

    async def reverify(self, result: TestResult) -> None:
        return None

    def withdraw(self, request_id: str) -> None:
        return None


def _job() -> TestJob:
    request = TestRequest(
        kind=TestKind.TEST,
        purpose=Purpose.EXPLORE,
        branch_id="b1",
        parent_commit="c0",
        delta=RecipeDelta(config=ConfigDelta(server_args="--max-num-seqs 256")),
    )
    return TestJob(request=request, attempt=1, avoid_nodes=(), priority=0)


def _backoff(time: _FakeTime, latest: float | None = None) -> InfraBackoff:
    return InfraBackoff(INFRA_BACKOFF_SECONDS, lambda _request: latest, clock=time, sleep=time.sleep)


def _runner(executor: Any, **options: Any) -> tuple[AttemptRunner, list[str]]:
    """A runner over ``executor`` that avoids no node of its own (``options`` are the runner's), and the nodes it
    reports failed, in order."""
    reported: list[str] = []

    async def on_node_failure(node: str, _reason: str) -> None:
        reported.append(node)

    return AttemptRunner(executor, on_node_failure=on_node_failure, **options), reported


async def _run(
    reason: str | tuple[str, ...], latest: float | None = None
) -> tuple[TestResult, _ScriptedExecutor, list[str]]:
    executor = _ScriptedExecutor(reason)
    runner, reported = _runner(executor, max_infra_retries=3, backoff=_backoff(executor.clock, latest))
    return await runner.run(_job()), executor, reported


@pytest.mark.parametrize(
    "reason",
    [FOREIGN_REASON, START_TIMEOUT_REASON, f"{RUNNER_LOST}: the sandbox is gone"],
    ids=["busy_cards", "no_sandbox_in_time", "node_blameless"],
)
async def test_retries_after_a_failure_that_is_not_the_node_s_wait_longer_each_time_before_they_start(reason) -> None:
    result, executor, _ = await _run(reason)
    assert len(executor.jobs) == 4 and result.validity is Validity.MEASUREMENT_FAILED
    assert executor.clock.waits == [60.0, 120.0, 240.0]
    gaps = [later - earlier for earlier, later in zip(executor.started, executor.started[1:])]
    assert gaps == [60.0, 120.0, 240.0], "each retry starts only after its wait"


@pytest.mark.parametrize(
    "reason", [PORT_REASON, DISK_FULL_REASON, HUNG_REASON, "pull failed"], ids=["port", "disk", "hung", "unnamed"]
)
async def test_a_retry_after_a_failure_held_against_its_node_goes_at_once_elsewhere(reason) -> None:
    result, executor, reported = await _run(reason)
    assert len(executor.jobs) == 4 and result.validity is Validity.MEASUREMENT_FAILED
    assert executor.clock.waits == [], "the avoid set already moves the retry; a wait would only idle its slot"
    assert executor.started == [1000.0] * 4
    assert reported == ["n1", "n2", "n3", "n4"], "each node was held to its failure"
    assert [job.avoid_nodes for job in executor.jobs][1:] == [("n1",), ("n2",), ("n3",)], "the previous node only"


async def test_in_a_mixed_run_only_the_retries_after_a_failure_that_is_not_the_node_s_wait() -> None:
    result, executor, reported = await _run((FOREIGN_REASON, PORT_REASON, START_TIMEOUT_REASON, PORT_REASON))
    assert len(executor.jobs) == 4 and result.validity is Validity.MEASUREMENT_FAILED
    assert executor.clock.waits == [60.0, 120.0], "the waits count the waiting retries only"
    assert executor.started == [1000.0, 1060.0, 1060.0, 1180.0]
    assert "n1" not in reported and "n2" in reported and "n4" in reported
    assert [job.avoid_nodes for job in executor.jobs] == [(), (), ("n2",), ("n3",)], "busy cards do not avoid"


async def test_cards_a_process_outside_the_test_held_neither_avoid_nor_report_their_node() -> None:
    result, executor, reported = await _run(FOREIGN_REASON)
    assert len(executor.jobs) == 4 and result.validity is Validity.MEASUREMENT_FAILED
    assert result.failure_reason == f"4 attempts failed for infrastructure reasons: {FOREIGN_REASON}"
    assert [job.avoid_nodes for job in executor.jobs] == [()] * 4, "the retry waits and may land on the same node"
    assert reported == [], "the card guard refuses the foreign holder; its node is not quarantined"
    assert executor.clock.waits == [60.0, 120.0, 240.0]


class _SucceedsAfter(_ScriptedExecutor):
    """Fails the first attempts with the scripted reasons, each on its own node, then succeeds on the next node."""

    async def run(self, job: TestJob) -> TestResult:
        if job.attempt <= len(self.reasons):
            return await super().run(job)
        self.jobs.append(job)
        return TestResult(
            request_id="r1",
            validity=Validity.SUCCEEDED,
            sandbox=SandboxFacts(sandbox_id=f"s{job.attempt}", node_name=f"n{job.attempt}"),
        )


async def test_a_retry_after_cards_a_process_outside_the_test_held_waits_and_carries_no_avoid_for_that_node() -> None:
    executor = _SucceedsAfter((FOREIGN_REASON,))
    runner, reported = _runner(executor, backoff=_backoff(executor.clock))
    result = await runner.run(_job())
    assert result.validity is Validity.SUCCEEDED
    assert [job.avoid_nodes for job in executor.jobs] == [(), ()]
    assert reported == [] and executor.clock.waits == [60.0]


class _AsksTheRunner(_SucceedsAfter):
    """Notes in ``began``, as each attempt begins, when ``runner`` says the attempt under way began."""

    runner: AttemptRunner
    began: list[float | None]

    async def run(self, job: TestJob) -> TestResult:
        self.began.append(self.runner.attempt_start(""))
        return await super().run(job)


async def test_the_runner_says_when_the_attempt_under_way_began_and_when_the_retry_it_waits_for_begins() -> None:
    executor, waited = _AsksTheRunner((FOREIGN_REASON,)), []
    executor.began = []

    async def waiting(seconds: float) -> None:
        waited.append(runner.attempt_start(""))
        await executor.clock.sleep(seconds)

    backoff = InfraBackoff(INFRA_BACKOFF_SECONDS, clock=executor.clock, sleep=waiting)
    runner, _ = _runner(executor, backoff=backoff)
    executor.runner = runner

    await runner.run(_job())

    assert executor.began == [1000.0, 1060.0], "each attempt from when it began"
    assert waited == [1060.0], "a retry that waits from when its wait ends"
    assert runner.attempt_start("") is None, "nothing once the attempts have ended"


async def test_a_success_after_a_node_held_failure_ran_away_from_that_node() -> None:
    executor = _SucceedsAfter((PORT_REASON,))
    runner, reported = _runner(executor, backoff=_backoff(executor.clock))
    result = await runner.run(_job())
    assert result.validity is Validity.SUCCEEDED and len(result.attempts) == 2
    assert [job.avoid_nodes for job in executor.jobs] == [(), ("n1",)]
    assert reported == ["n1"] and executor.clock.waits == []


async def test_two_node_held_failures_in_a_row_avoid_only_the_second_node() -> None:
    result, executor, reported = await _run((PORT_REASON, DISK_FULL_REASON, PORT_REASON))
    assert [job.avoid_nodes for job in executor.jobs][2] == ("n2",), "n1 is not carried on to the third attempt"
    assert reported[:2] == ["n1", "n2"], "both nodes are reported, so the quarantine keeps them out for the session"


async def test_a_waited_failure_after_a_node_held_one_leaves_the_next_attempt_no_node_to_avoid() -> None:
    """The attempt just before the third failed for a reason that is not its node's, so the third avoids nothing: the
    first node's failure is not carried past the attempt right after it (its report quarantines it instead)."""
    result, executor, reported = await _run((PORT_REASON, FOREIGN_REASON, PORT_REASON, START_TIMEOUT_REASON))
    assert [job.avoid_nodes for job in executor.jobs] == [(), ("n1",), (), ("n3",)]
    assert reported == ["n1", "n3", "n4"], "the busy cards of n2 do not report their node"


async def test_the_runner_still_adds_the_request_s_own_avoid_to_every_attempt() -> None:
    executor = _ScriptedExecutor((PORT_REASON, DISK_FULL_REASON, PORT_REASON))
    request = replace(_job().request, avoid_nodes=("confirmed-on",))

    async def on_node_failure(_node: str, _reason: str) -> None:
        return None

    runner = AttemptRunner(
        executor,
        on_node_failure=on_node_failure,
        max_infra_retries=2,
        backoff=_backoff(executor.clock),
    )
    await runner.run(replace(_job(), request=request))
    assert [job.avoid_nodes for job in executor.jobs] == [
        ("confirmed-on",),
        ("confirmed-on", "n1"),
        ("confirmed-on", "n2"),
    ]


@pytest.mark.parametrize(
    "reason",
    [FOREIGN_REASON, f"{HUB_RATE_LIMITED}: 429 Too Many Requests"],
    ids=["busy_cards_on_other_nodes", "hub_rate_limited"],
)
async def test_a_failure_that_says_nothing_about_the_node_puts_no_node_in_the_avoid_set(reason) -> None:
    _, executor, _ = await _run(reason)
    assert [job.avoid_nodes for job in executor.jobs] == [()] * 4, "the retry may land on the same node"


@pytest.mark.parametrize(
    "reason",
    [f"{RUNNER_LOST}: the sandbox is gone", f"{RUNNER_START_FAILED}: exec format error"],
    ids=["runner_lost", "runner_start_failed"],
)
async def test_a_lost_or_unstarted_runner_still_avoids_its_node(reason) -> None:
    _, executor, _ = await _run(reason)
    assert [job.avoid_nodes for job in executor.jobs][1:] == [("n1",), ("n2",), ("n3",)]


class _PlacingExecutor(_ScriptedExecutor):
    """Places each attempt on the first of ``nodes`` its avoid set leaves and fails it with the next reason scripted for
    that node; a node with no reason left succeeds."""

    def __init__(self, nodes: tuple[str, ...], failures: dict[str, list[str]]) -> None:
        super().__init__(PORT_REASON)
        self.nodes = nodes
        self.failures = failures

    async def run(self, job: TestJob) -> TestResult:
        self.jobs.append(job)
        self.started.append(self.clock())
        node = next(node for node in self.nodes if node not in job.avoid_nodes)
        sandbox = SandboxFacts(sandbox_id=f"s{job.attempt}", node_name=node)
        left = self.failures.get(node, [])
        if not left:
            return TestResult(request_id="r1", validity=Validity.SUCCEEDED, sandbox=sandbox)
        return TestResult(
            request_id="r1",
            validity=Validity.MEASUREMENT_FAILED,
            failure_class=FailureClass.INFRA,
            failure_reason=left.pop(0),
            sandbox=sandbox,
        )


async def _place(failures: dict[str, list[str]]) -> tuple[TestResult, _PlacingExecutor, list[str]]:
    executor = _PlacingExecutor(("n1", "n2"), failures)
    runner, reported = _runner(executor, max_infra_retries=3, backoff=_backoff(executor.clock))
    return await runner.run(_job()), executor, reported


class _UnclearOnExecutor(_PlacingExecutor):
    """A :class:`_PlacingExecutor` whose ``unclear`` node fails every attempt it carries as an unclear failure."""

    def __init__(self, nodes: tuple[str, ...], failures: dict[str, list[str]], unclear: str) -> None:
        super().__init__(nodes, failures)
        self.unclear = unclear

    async def run(self, job: TestJob) -> TestResult:
        node = next(node for node in self.nodes if node not in job.avoid_nodes)
        if node != self.unclear:
            return await super().run(job)
        self.jobs.append(job)
        self.started.append(self.clock())
        return TestResult(
            request_id="r1",
            validity=Validity.CANDIDATE_FAILED,
            failure_class=FailureClass.UNCLEAR,
            failure_reason="server_stalled",
            sandbox=SandboxFacts(sandbox_id=f"s{job.attempt}", node_name=node),
        )


@pytest.mark.parametrize(
    "reason, third_avoids, node, reported",
    [
        (PORT_REASON, ("n1", "n2"), "n3", ["n2", "n1"]),
        (f"{RUNNER_LOST}: the sandbox is gone", ("n1", "n2"), "n3", ["n1"]),
        (FOREIGN_REASON, ("n1",), "n2", ["n1"]),
    ],
    ids=["port_in_use", "runner_lost", "busy_cards"],
)
async def test_an_infrastructure_failure_of_an_unclear_rerun_does_not_send_the_retry_back_to_the_first_node(
    reason, third_avoids, node, reported
) -> None:
    """n1 fails every test unclear, the rerun on n2 fails once for an infrastructure reason, n3 is healthy: the attempt
    after the rerun still avoids n1, so a second unclear failure on n1 never charges the test to the candidate."""
    executor = _UnclearOnExecutor(("n1", "n2", "n3"), {"n2": [reason]}, unclear="n1")
    heard: list[str] = []

    async def on_node_failure(failed: str, _reason: str) -> None:
        heard.append(failed)

    runner = AttemptRunner(executor, on_node_failure=on_node_failure, backoff=_backoff(executor.clock))
    result = await runner.run(_job())
    assert [job.avoid_nodes for job in executor.jobs] == [(), ("n1",), third_avoids]
    assert result.validity is Validity.SUCCEEDED and result.sandbox.node_name == node
    assert heard == reported
    assert result.attempts[0].failure_class is FailureClass.INFRA, "the unclear failure did not reproduce"


async def test_the_node_of_an_unclear_failure_stays_avoided_but_the_list_does_not_grow() -> None:
    """After the unclear failure on n1, each later attempt avoids n1 and only the node just before it: the fourth avoids
    n1 and n3, not n2, and runs on n2 again, whose one failure is spent."""
    executor = _UnclearOnExecutor(("n1", "n2", "n3", "n4"), {"n2": [PORT_REASON], "n3": [PORT_REASON]}, unclear="n1")
    runner, _ = _runner(executor, backoff=_backoff(executor.clock))
    result = await runner.run(_job())
    assert [job.avoid_nodes for job in executor.jobs] == [(), ("n1",), ("n1", "n2"), ("n1", "n3")]
    assert result.validity is Validity.SUCCEEDED and result.sandbox.node_name == "n2"


@pytest.mark.parametrize(
    "reason",
    [f"{RUNNER_LOST}: the sandbox is gone", f"{RUNNER_START_FAILED}: exec format error"],
    ids=["runner_lost", "runner_start_failed"],
)
async def test_a_node_that_loses_every_runner_sends_the_retry_to_the_free_node(reason) -> None:
    result, executor, reported = await _place({"n1": [reason] * 10})
    assert result.validity is Validity.SUCCEEDED
    assert [job.avoid_nodes for job in executor.jobs] == [(), ("n1",)]
    assert reported == [], "a lost runner is still not held against its node"


async def test_a_process_that_stays_on_the_cards_of_a_node_is_avoided_after_two_refusals_there() -> None:
    result, executor, reported = await _place({"n1": [FOREIGN_REASON] * 10})
    assert result.validity is Validity.SUCCEEDED and result.sandbox.node_name == "n2"
    assert [job.avoid_nodes for job in executor.jobs] == [(), (), ("n1",)]
    assert reported == [] and executor.clock.waits == [60.0, 120.0], "still no report and no quarantine"


async def test_a_single_refusal_for_busy_cards_puts_no_node_in_the_avoid_set() -> None:
    result, executor, reported = await _place({"n1": [FOREIGN_REASON]})
    assert result.validity is Validity.SUCCEEDED and result.sandbox.node_name == "n1"
    assert [job.avoid_nodes for job in executor.jobs] == [(), ()]
    assert reported == []


async def test_the_avoid_after_two_refusals_for_busy_cards_lasts_one_attempt() -> None:
    result, executor, reported = await _place({"n1": [FOREIGN_REASON] * 10, "n2": [FOREIGN_REASON] * 10})
    assert result.validity is Validity.MEASUREMENT_FAILED
    assert [attempt.node for attempt in result.attempts] == ["n1", "n1", "n2", "n1"]
    assert [job.avoid_nodes for job in executor.jobs] == [(), (), ("n1",), ()]
    assert reported == []


async def test_a_runner_start_timeout_waits_and_still_puts_its_node_in_the_next_attempt_s_avoid_set() -> None:
    _, executor, _ = await _run(START_TIMEOUT_REASON)
    assert executor.clock.waits == [60.0, 120.0, 240.0]
    assert [job.avoid_nodes for job in executor.jobs][1:] == [("n1",), ("n2",), ("n3",)], (
        "a slow or faulty node (an image pull, a GPU that does not come up) is one way a runner does not start in time"
    )


def test_the_unavoided_names_are_the_busy_cards_and_the_blameless_ones_less_a_lost_or_unstarted_runner() -> None:
    assert UNAVOIDED_INFRA_REASONS == (NODE_BLAMELESS_INFRA_REASONS - {"runner_lost", "runner_start_failed"}) | {
        "foreign_process_on_card"
    }
    assert WAITED_INFRA_REASONS - UNAVOIDED_INFRA_REASONS == {
        "runner_start_timeout",
        "runner_lost",
        "runner_start_failed",
    }


async def test_an_infrastructure_retry_never_waits_past_the_latest_start_and_goes_at_once_after_it() -> None:
    result, executor, _ = await _run(FOREIGN_REASON, latest=1000.0 + 100.0)
    assert len(executor.jobs) == 4, "a retry that cannot wait still goes"
    assert executor.clock.waits == [60.0, 40.0], "the second wait ends at the latest start, the third is none"
    assert executor.started == [1000.0, 1060.0, 1100.0, 1100.0]


def test_the_default_backoff_is_minutes_and_bounded() -> None:
    backoff = InfraBackoff()
    request = _job().request
    assert [backoff.before(retry, request) for retry in (0, 1, 2, 3, 4)] == [0.0, 60.0, 120.0, 240.0, 240.0]
    assert InfraBackoff(()).before(1, request) == 0.0


async def test_an_inert_patch_is_not_retried_and_stays_an_infrastructure_failure() -> None:
    result, executor, reported = await _run(INERT_REASON)
    assert len(executor.jobs) == 1 and len(result.attempts) == 1
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == INERT_REASON
    # the patch, not the node, is at fault: the node stays usable
    assert reported == []


@pytest.mark.parametrize(
    "reason", [PORT_REASON, DISK_FULL_REASON, HUNG_REASON], ids=["port_in_use", "disk_full", "hung_before_ready"]
)
async def test_another_infrastructure_failure_is_still_retried_on_other_nodes(reason) -> None:
    result, executor, reported = await _run(reason)
    assert len(executor.jobs) == 4
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == f"4 attempts failed for infrastructure reasons: {reason}"
    assert reported == ["n1", "n2", "n3", "n4"]


async def test_a_dataset_cache_lock_the_sandbox_may_not_take_is_not_retried_and_not_held_against_the_node() -> None:
    lock = "/x/hf/datasets/_x_hf_datasets_openai___gsm8k_main_0.0.0_e53f048.lock"
    log = f"PermissionError: [Errno 13] Permission denied: '{lock}'"
    reason = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(log,))).failure_reason
    assert reason is not None and reason.startswith(f"{HF_CACHE_PERMISSION}: ")
    result, executor, reported = await _run(reason)
    assert len(executor.jobs) == 1 and len(result.attempts) == 1, "every sandbox shares the cache and is refused alike"
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == reason
    assert reported == [], "the shared cache's permissions, not the node, refused the lock"


async def test_a_framework_of_another_version_than_the_patch_was_compiled_against_ends_the_test_at_once() -> None:
    verdict = classify_test_failure(returncode=1, error_class=FRAMEWORK_VERSION_MISMATCH)
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.INFRA, FRAMEWORK_VERSION_MISMATCH)
    result, executor, reported = await _run(FRAMEWORK_VERSION_MISMATCH)
    assert len(executor.jobs) == 1 and len(result.attempts) == 1, "every sandbox of the image has the same version"
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == FRAMEWORK_VERSION_MISMATCH
    assert reported == [], "the image, not the node, carries the other version"
    assert executor.clock.waits == []


async def test_an_output_larger_than_the_result_may_carry_ends_the_test_at_once() -> None:
    verdict = classify_test_failure(returncode=1, error_class=OUTPUT_TOO_LARGE)
    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.INFRA, OUTPUT_TOO_LARGE)
    result, executor, reported = await _run(OUTPUT_TOO_LARGE)
    assert len(executor.jobs) == 1 and len(result.attempts) == 1, "the next sandbox writes the same output"
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == OUTPUT_TOO_LARGE
    assert reported == [], "the test's output, not the node, was too large"


JIT_REASON = f"{JIT_BUILD_TIMEOUT}: [TP0] Scheduler watchdog timeout (self.watchdog_timeout=300)"


async def test_a_jit_build_timeout_is_retried_once_and_not_held_against_the_node() -> None:
    result, executor, reported = await _run(JIT_REASON)
    assert len(executor.jobs) == 2 and len(result.attempts) == 2
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == JIT_REASON
    assert reported == [], "the tables, not the node, made the server build past its watchdog"


@pytest.mark.parametrize("reason", [INERT_REASON, JIT_REASON], ids=["unretried", "retried_once"])
async def test_an_unretried_failure_or_a_jit_build_timeout_does_not_wait(reason) -> None:
    _, executor, _ = await _run(reason)
    assert executor.clock.waits == []


def test_the_waited_names_are_the_blameless_ones_and_the_busy_cards_and_no_sandbox_ones_the_backend_reports() -> None:
    assert WAITED_INFRA_REASONS == NODE_BLAMELESS_INFRA_REASONS | {
        "foreign_process_on_card",
        "runner_start_timeout",
    }
    assert {FOREIGN_PROCESS_ON_CARD, RUNNER_START_TIMEOUT} <= INFRA_ERROR_CLASSES


#: Reasons a hosted runner can report on a failed start.
KEY_READ_ONLY_REASON = f"{RUNNER_START_FAILED}: signing key file cannot be removed: OSError"
CACHE_REASON = (
    f"{RUNNER_START_FAILED}: runner bootstrap, step cache, exit 1: the source in /cache/abc123/source is not what "
    "the manifest recorded: 100 files and 1000000 bytes, the manifest has 90 and 900000"
)
LOST_REASON = f"{RUNNER_LOST}: the sandbox could not be read"
#: What a runner reports when the Hub refused the replay client's download for its rate limit.
HUB_REFUSED_REASON = f"{HUB_RATE_LIMITED}: 429 Too Many Requests: you have reached your 'api' rate limit."
#: What the hosted backend reports when the sandbox service answers a create with an error.
CREATE_FAILED_REASON = (
    f"{SANDBOX_CREATE_FAILED}: 500: sandbox_create_failed: workload sbx-0123456789abcdef0123456789abcdef phase Failed"
)


@pytest.mark.parametrize(
    "reason",
    [KEY_READ_ONLY_REASON, CACHE_REASON, LOST_REASON, HUB_REFUSED_REASON],
    ids=["signing_key", "runner_cache", "runner_lost", "hub_rate_limited"],
)
async def test_a_runner_that_could_not_start_or_was_lost_is_retried_and_not_held_against_the_node(reason) -> None:
    result, executor, reported = await _run(reason)
    assert len(executor.jobs) == 4, "retried in fresh sandboxes like any infrastructure failure"
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == f"4 attempts failed for infrastructure reasons: {reason}"
    assert reported == [], "the sandbox's delivery or the platform's reclaim, not the node, ended the attempt"


async def test_a_sandbox_that_failed_before_it_ran_is_retried_once_with_a_new_key_and_not_held_against_the_node() -> (
    None
):
    result, executor, reported = await _run(CREATE_FAILED_REASON)
    assert [job.attempt for job in executor.jobs] == [1, 2], "one more sandbox, under the next attempt's key, then stop"
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == CREATE_FAILED_REASON
    assert reported == [], "the template or the platform, not a node, failed the sandbox"


#: What the hosted backend reports when a result file's every copy out of the sandbox came back short.
DOWNLOAD_REASON = f"{RESULT_DOWNLOAD_INCOMPLETE}: report.json: 4194301 bytes received, the manifest lists 4194304"


async def test_a_result_download_that_came_back_short_is_retried_after_waits_and_not_held_against_the_node() -> None:
    result, executor, reported = await _run(DOWNLOAD_REASON)
    assert len(executor.jobs) == 4, "a new attempt downloads the result again, up to the infrastructure retries"
    assert executor.clock.waits == [60.0, 120.0, 240.0]
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == f"4 attempts failed for infrastructure reasons: {DOWNLOAD_REASON}"
    assert reported == [], "the platform's file API, not the node, cut the download short"
    assert (
        classify_test_failure(returncode=0, error_class=RESULT_DOWNLOAD_INCOMPLETE).failure_class is FailureClass.INFRA
    )


def test_the_blameless_names_are_the_ones_the_runner_and_the_backend_report() -> None:
    assert NODE_BLAMELESS_INFRA_REASONS == {
        "runner_start_failed",
        "runner_lost",
        "sandbox_create_failed",
        "hub_rate_limited",
        "sandbox_acquire_timeout",
        "hf_cache_permission",
        "framework_version_mismatch",
        "result_download_incomplete",
    }
    assert NODE_BLAMELESS_INFRA_REASONS - {HUB_RATE_LIMITED} <= INFRA_ERROR_CLASSES, (
        "the ones a log, not a status, names"
    )


class _TimedOutExecutor(_ScriptedExecutor):
    """Runs every attempt past the test's timeout, each on its own node."""

    async def run(self, job: TestJob) -> TestResult:
        self.jobs.append(job)
        return TestResult(
            request_id="r1",
            validity=Validity.CANDIDATE_FAILED,
            failure_class=FailureClass.UNCLEAR,
            failure_reason=TEST_TIMEOUT_REASON,
            sandbox=SandboxFacts(sandbox_id=f"s{job.attempt}", node_name=f"n{job.attempt}"),
        )


@pytest.mark.parametrize(
    "kind, runs, validity",
    [(TestKind.SWEEP, 1, Validity.MEASUREMENT_FAILED), (TestKind.TEST, 2, Validity.CANDIDATE_FAILED)],
    ids=["sweep", "test"],
)
async def test_a_sweep_that_ran_out_of_time_is_not_rerun(kind, runs, validity) -> None:
    executor = _TimedOutExecutor(TEST_TIMEOUT_REASON)
    time = _FakeTime()
    runner, reported = _runner(executor, backoff=_backoff(time))
    job = _job()
    concs = (4, 8, 16) if kind is TestKind.SWEEP else ()
    job = replace(job, request=replace(job.request, kind=kind, concurrency=concs))
    result = await runner.run(job)
    assert len(executor.jobs) == runs and len(result.attempts) == runs
    assert time.waits == [], "an unclear rerun does not wait"
    assert result.validity is validity and result.failure_class is FailureClass.UNCLEAR
    assert result.failure_reason == TEST_TIMEOUT_REASON
    assert reported == [], "a timeout is held against neither node"


class _ClassifyingExecutor(_ScriptedExecutor):
    """Ends every attempt with what :func:`classify_test_failure` makes of ``log`` and the step ``step`` names, as the
    executors record it."""

    def __init__(self, log: str, step: StepFailure | None = None) -> None:
        super().__init__("unused")
        self.log = log
        self.step = step

    async def run(self, job: TestJob) -> TestResult:
        self.jobs.append(job)
        verdict = classify_test_failure(
            returncode=1, evidence=FailureEvidence(logs=(self.log,), step_failure=self.step)
        )
        infra = verdict.failure_class is FailureClass.INFRA
        return TestResult(
            request_id="r1",
            validity=Validity.MEASUREMENT_FAILED if infra else Validity.CANDIDATE_FAILED,
            failure_class=verdict.failure_class,
            failure_reason=verdict.failure_reason,
            sandbox=SandboxFacts(sandbox_id=f"s{job.attempt}", node_name=f"n{job.attempt}"),
        )


async def _profile(log: str, step: StepFailure | None = None) -> tuple[TestResult, _ClassifyingExecutor, list[str]]:
    executor = _ClassifyingExecutor(log, step)
    runner, reported = _runner(executor, max_infra_retries=3)
    job = _job()
    job = replace(job, request=replace(job.request, kind=TestKind.PROFILE, purpose=Purpose.PROFILE))
    return await runner.run(job), executor, reported


#: A profile's server that died in the profiler's memory-snapshot dump after the capture wrote its traces.
_SNAPSHOT_LOG = (
    '  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", line 872, '
    "in _post_process_after_profile\n"
    '    torch.cuda.memory._dump_snapshot("cuda_graph_runner_memory_usage.pickle")\n'
    '  File "/opt/venv/lib/python3.10/site-packages/torch/cuda/memory.py", line 1059, in _dump_snapshot\n'
    "    s = _snapshot()\n"
    '  File "/opt/venv/lib/python3.10/site-packages/torch/cuda/memory.py", line 1043, in _snapshot\n'
    "    return _C._cuda_memorySnapshot(None)\n"
    "RuntimeError: stoi\n"
    "Exception: Capture cuda graph failed: stoi\n"
)


async def test_a_profile_that_died_in_the_profilers_snapshot_dump_ends_unmeasured_not_against_the_candidate() -> None:
    result, executor, reported = await _profile(_SNAPSHOT_LOG)

    assert len(executor.jobs) == 1, "every sandbox of the image dies in the same dump"
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == f"{PROFILER_SNAPSHOT_FAILED}: RuntimeError: stoi"
    assert reported == [], "the image's profiler, not the node, failed"


_TRACER_HANG = "queue_interposition.cpp:412 Async signal handler still waiting"
_SILENT = "no server log or client output for 600.4s"


async def test_a_profile_whose_server_stalled_inside_its_window_is_not_retried_and_ends_unmeasured() -> None:
    """The tracer hangs the server at the same point in every sandbox of the image; a retry only holds the cards again."""
    stall = StepFailure(FailedStep.SERVER_STALLED, _SILENT, profile_stall=_TRACER_HANG)

    result, executor, reported = await _profile("", stall)

    assert len(executor.jobs) == 1, "a hang in the profile window is not retried"
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == f"{PROFILER_HUNG}: {_TRACER_HANG}"
    assert reported == [], "the image's profiler, not the node, hung the server"


async def test_a_profile_whose_client_failed_under_a_stop_that_timed_out_is_retried_once_then_ends_unmeasured() -> None:
    """A host short of memory keeps the server busy with its trace for longer than the replay bears, and the next
    sandbox may not meet it: one retry on another node, as such a profile was run again while it read as unclear."""
    stop = StepFailure(FailedStep.CLIENT_FAILED, profile_stall="/stop_profile: timed out")

    result, executor, reported = await _profile("", stop)

    assert len(executor.jobs) == 2, "retried once, and only once"
    assert "n1" in executor.jobs[1].avoid_nodes, "the retry goes to a node other than the first"
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == f"{PROFILER_STOP_TIMED_OUT}: /stop_profile: timed out"
    assert reported == [], "the profiler, not the node, kept the server busy"


async def test_a_profile_whose_server_refused_to_start_profiling_is_not_retried_and_names_the_refusal() -> None:
    """A gating image (403 without an admin key) refuses every sandbox the same way; the reason quotes the refusal."""
    refused = StepFailure(FailedStep.PROFILE_REFUSED, "/start_profile: HTTP Error 403: Forbidden")

    result, executor, reported = await _profile("", refused)

    assert len(executor.jobs) == 1, "every server of the image refuses it"
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == f"{PROFILE_REFUSED}: /start_profile: HTTP Error 403: Forbidden"
    assert reported == [], "the image's server, not the node, refused"


async def test_a_profile_whose_server_stalled_outside_its_window_is_still_rerun_once() -> None:
    result, executor, _ = await _profile("", StepFailure(FailedStep.SERVER_STALLED, _SILENT))

    assert len(executor.jobs) == 2, "a stall the profiler did not start is unclear: one rerun"
    assert result.failure_class is FailureClass.UNCLEAR and result.failure_reason == "server_stalled"


_ENGINE_DIED = "RuntimeError: Engine core process EngineCore died unexpectedly.\n"
_FATAL = "EngineCore encountered a fatal error.\nRuntimeError: cancelled"


async def test_a_profile_whose_server_died_inside_its_window_is_retried_once_elsewhere_then_ends_unmeasured() -> None:
    """The tracer kills a worker when it starts on live serving steps, most often in every sandbox of the image; one
    retry on another node separates that from a fault of the first node."""
    death = StepFailure(FailedStep.SERVER_DIED, _FATAL, profile_death=True)

    result, executor, reported = await _profile(_ENGINE_DIED, death)

    assert len(executor.jobs) == 2, "a death in the profile window is retried once, and only once"
    assert "n1" in executor.jobs[1].avoid_nodes, "the retry goes to a node other than the first"
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert result.failure_reason == f"{PROFILER_DIED}: EngineCore encountered a fatal error. RuntimeError: cancelled"
    assert reported == [], "the image's profiler, not the node, killed the server"


async def test_a_profile_whose_server_died_outside_its_window_is_still_rerun_once() -> None:
    result, executor, _ = await _profile(_ENGINE_DIED, StepFailure(FailedStep.SERVER_DIED, _FATAL))

    assert len(executor.jobs) == 2, "a death the profiler did not cause is unclear: one rerun"
    assert result.failure_class is FailureClass.UNCLEAR and result.failure_reason.startswith("python_exception: ")


async def test_a_profile_whose_candidate_crashed_is_still_a_candidate_failure() -> None:
    crash = (
        "torch.AcceleratorError: HIP error: an illegal memory access was encountered\n"
        "Search for `hipErrorIllegalAddress' for more information.\n"
    )

    result, executor, _ = await _profile(_SNAPSHOT_LOG + crash)

    assert len(executor.jobs) == 1
    assert result.validity is Validity.CANDIDATE_FAILED and result.failure_class is FailureClass.CANDIDATE
