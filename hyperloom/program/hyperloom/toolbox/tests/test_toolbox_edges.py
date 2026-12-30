# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The real toolbox where something it depends on is missing, refuses or fails: a blackboard that cannot take a
request or already holds a final state, a logged request that no longer passes acceptance, a toolbox built with no
blob store, no tool registry and no cards, and a tick that cannot read the host."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.blackboard import LocalBlackboard
from hyperloom.blackboard.tests.factories import FakeClock
from hyperloom.contracts.blackboard import Role, Writer
from hyperloom.contracts.blackboard.interfaces import ConflictingWrite
from hyperloom.contracts.blackboard.records import Withdrawal
from hyperloom.contracts.measurement import Purpose, TestKind
from hyperloom.contracts.recipe import KernelKind, RecipeDelta
from hyperloom.contracts.toolbox import (
    LeaseCharge,
    MeasurementCapacity,
    RejectionCode,
    RequestRejected,
    TestWithdrawn,
    ToolboxError,
    UnknownTestRequest,
)
from hyperloom.contracts.blackboard.vocab import LeaseKind
from hyperloom.toolbox.acceptance import AcceptanceSetup
from hyperloom.toolbox.submission_log import LogEntry, SubmissionLog
from hyperloom.toolbox.toolbox import RealToolbox, ToolboxStores, ToolboxTuning
from hyperloom.toolbox.tools.base import ToolRequest
from hyperloom.toolbox.tests.helpers import IMAGE, FakePlanner, FakeRepo, ScriptedExecutor, build, req, settle


class _Sink:
    """The blackboard's test record sink, failing the writes named in ``failing`` with the error given for each."""

    def __init__(self, inner: LocalBlackboard, **failing: BaseException) -> None:
        self._inner, self.failing = inner, failing
        self.results = 0

    async def write_request(self, request):  # type: ignore[no-untyped-def]
        if "request" in self.failing:
            raise self.failing["request"]
        return await self._inner.write_request(request)

    async def write_result(self, result):  # type: ignore[no-untyped-def]
        self.results += 1
        if "result" in self.failing:
            raise self.failing["result"]
        return await self._inner.write_result(result)

    async def write_withdrawal(self, withdrawal):  # type: ignore[no-untyped-def]
        return await self._inner.write_withdrawal(withdrawal)


async def test_a_request_the_blackboard_cannot_take_is_aborted_and_its_number_is_not_handed_out_again(
    tmp_path: Path,
) -> None:
    sinks: list[_Sink] = []

    def wrap(blackboard: LocalBlackboard) -> _Sink:
        sinks.append(_Sink(blackboard, request=ConnectionError("blackboard unavailable")))
        return sinks[0]

    rig = build(tmp_path, wrap_sink=wrap)

    with pytest.raises(ConnectionError, match="blackboard unavailable"):
        await rig.toolbox.submit_test(req())

    lost = SubmissionLog(tmp_path / "unused.jsonl", "campaign-1").request_id("b1", 1)
    (entry,) = SubmissionLog(tmp_path / "toolbox" / "submissions.jsonl", "campaign-1").entries()
    assert (entry.request_id, entry.aborted, entry.outcome) == (lost, True, None)
    assert rig.executor.started == [] and (await rig.toolbox.queue_state()).queued == 0
    for ask in (rig.toolbox.cancel, rig.toolbox.outcome):
        with pytest.raises(UnknownTestRequest):
            await ask(lost)
    sinks[0].failing.clear()
    retest = req(purpose=Purpose.CONFIRM, retest_of=lost, server_args="--again")
    with pytest.raises(RequestRejected) as unknown:
        await rig.toolbox.submit_test(retest)
    assert unknown.value.code == RejectionCode.UNKNOWN_RETEST
    assert await rig.toolbox.submit_test(req()) == SubmissionLog(tmp_path / "unused.jsonl", "campaign-1").request_id(
        "b1", 2
    ), "the aborted request used the first number, the refused retest none"


async def test_a_logged_request_that_no_longer_passes_acceptance_is_withdrawn_at_the_next_start(
    tmp_path: Path,
) -> None:
    log = SubmissionLog(tmp_path / "toolbox" / "submissions.jsonl", "campaign-1")
    request = replace(req(), parent_commit="gone").accepted(log.request_id("b1", 1))
    log.accept(LogEntry(request.request_id or "", "b1", log.next_sequence("b1"), request.to_document(), 4, 1.0))

    rig = build(tmp_path)
    await rig.toolbox.start()
    await rig.toolbox.drain()

    with pytest.raises(TestWithdrawn) as withdrawn:
        await rig.toolbox.outcome(request.request_id or "")
    assert withdrawn.value.reason == (
        "not recoverable: unknown_parent: parent commit 'gone' is not in the experiment repository"
    )
    assert rig.executor.started == []
    entry = SubmissionLog(tmp_path / "toolbox" / "submissions.jsonl", "campaign-1").get(request.request_id or "")
    assert entry is not None and entry.unwritten, "the blackboard, which never got the request, refuses its withdrawal"
    await rig.toolbox.close()


async def test_a_waiting_test_the_blackboard_already_holds_as_final_is_settled_and_not_run_again(
    tmp_path: Path,
) -> None:
    executor = ScriptedExecutor()
    executor.gate = asyncio.Event()
    first = build(tmp_path, executor=executor)
    request_id = await first.toolbox.submit_test(req())
    await settle()
    await first.toolbox.close()
    await first.blackboard.write_withdrawal(Withdrawal(request_id, "taken back by another toolbox"))

    again = build(tmp_path)
    await again.toolbox.start()
    await again.toolbox.drain()

    entry = SubmissionLog(tmp_path / "toolbox" / "submissions.jsonl", "campaign-1").get(request_id)
    assert entry is not None and entry.settled and entry.outcome is None
    assert again.executor.started == []
    await again.toolbox.close()


async def test_an_outcome_the_blackboard_holds_another_final_state_for_is_settled_without_a_retry(
    tmp_path: Path,
) -> None:
    sinks: list[_Sink] = []

    def wrap(blackboard: LocalBlackboard) -> _Sink:
        sinks.append(_Sink(blackboard, result=ConflictingWrite("the request is withdrawn")))
        return sinks[0]

    rig = build(tmp_path, wrap_sink=wrap)

    request_id = await rig.submit_drain(req())
    await rig.toolbox.tick()

    entry = SubmissionLog(tmp_path / "toolbox" / "submissions.jsonl", "campaign-1").get(request_id)
    assert entry is not None and entry.settled and sinks[0].results == 1


async def test_a_toolbox_with_no_blob_store_refuses_attachments_and_kernel_tables(tmp_path: Path) -> None:
    toolbox = build(tmp_path).toolbox

    with pytest.raises(RequestRejected) as attachment:
        await toolbox.put_attachment("case", "file", b"data")
    with pytest.raises(RequestRejected) as table:
        await toolbox.put_kernel_artifact(KernelKind.GEMM, "gemm", "AITER_CONFIG_GEMM_BF16", b"M,N,K\n1,2,3\n")

    assert (attachment.value.reason, attachment.value.code) == (
        "this toolbox has no blob store for attachments",
        RejectionCode.ATTACHMENTS_UNSUPPORTED,
    )
    assert (table.value.reason, table.value.code) == (
        "this toolbox has no blob store for kernel artifacts",
        RejectionCode.ATTACHMENTS_UNSUPPORTED,
    )


async def test_a_toolbox_with_no_tool_registry_serves_no_tool_and_knows_no_job(tmp_path: Path) -> None:
    toolbox = build(tmp_path).toolbox

    with pytest.raises(RequestRejected) as refused:
        toolbox.submit_tool(ToolRequest("trace", "b1", {}))
    with pytest.raises(RequestRejected) as analysis:
        await toolbox.submit_analysis("b1", "trace", {})

    for error in (refused.value, analysis.value):
        assert (error.reason, error.code) == (
            "this toolbox serves no asynchronous tools",
            RejectionCode.NO_TOOL_EXECUTOR,
        )
    assert toolbox.analysis_tools == () and toolbox.cancel_tool_jobs("b1") == 0
    for ask in (toolbox.tool_status, toolbox.tool_result):
        with pytest.raises(UnknownTestRequest):
            ask("job-1")
    with pytest.raises(UnknownTestRequest):
        await toolbox.analysis_result("b1", "job-1")
    assert await toolbox.withdraw_all() == () and await toolbox.cancel_branch("b1") == 0


async def test_a_toolbox_with_no_cards_of_its_own_leases_none_and_reports_its_capacity_unknown(tmp_path: Path) -> None:
    toolbox = build(tmp_path).toolbox
    charge = LeaseCharge(LeaseKind.DEV, "b1")

    with pytest.raises(RequestRejected) as home:
        await toolbox.lease_branch_sandbox("b1", 1)
    with pytest.raises(RequestRejected) as placed_home:
        await toolbox.lease_placed_sandbox("b1", "", 1, charge=charge)
    with pytest.raises(RequestRejected) as placed:
        await toolbox.lease_placed_sandbox("b1", "node-b", 1, charge=charge)

    for error in (home.value, placed_home.value):
        assert (error.reason, error.code) == (
            "this toolbox's backend has no cards to lease",
            RejectionCode.UNSUPPORTED_KIND,
        )
    assert (placed.value.reason, placed.value.code) == (
        "this toolbox has no cards on node-b to lease",
        RejectionCode.INVALID_REQUEST,
    )
    assert toolbox.lease_shares() is False
    assert await toolbox.measurement_capacity() == MeasurementCapacity.unknown()
    assert await toolbox.release_branch_sandbox("no-such-lease") is None
    assert await toolbox.progress("never-accepted") is None


class _Housekeeper(RealToolbox):
    """A toolbox whose housekeeping fails with the errors of ``failures``, one a call, then does nothing."""

    failures: list[BaseException] = []
    rounds = 0

    async def _housekeeping(self) -> None:
        self.rounds += 1
        if self.failures:
            raise self.failures.pop(0)


def _ticking(tmp_path: Path, *failures: BaseException) -> _Housekeeper:
    blackboard = LocalBlackboard(tmp_path / "blackboard", Writer(Role.TOOLBOX, "toolbox"), clock=FakeClock())
    stores = ToolboxStores(
        SubmissionLog(tmp_path / "toolbox" / "submissions.jsonl", "campaign-1"), blackboard, blackboard
    )
    acceptance = AcceptanceSetup(FakeRepo(), FakePlanner(), IMAGE)
    toolbox = _Housekeeper(stores, ScriptedExecutor(), acceptance, tuning=ToolboxTuning(tick_seconds=0.01))
    toolbox.failures = list(failures)
    return toolbox


async def _ticked(toolbox: _Housekeeper, rounds: int) -> None:
    for _ in range(500):
        if toolbox.rounds >= rounds:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"the toolbox ticked {toolbox.rounds} times")


async def test_a_tick_that_cannot_read_the_host_is_logged_and_the_next_one_runs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    toolbox = _ticking(tmp_path, OSError("the host cannot be read"))
    with caplog.at_level(logging.WARNING):
        await toolbox.start()
        await _ticked(toolbox, 3)

    assert "a tick failed; the next one runs in 0 s" in caplog.text
    assert (await toolbox.queue_state()).queued == 0, "the toolbox still answers"
    await toolbox.close()


async def test_a_tick_that_ends_on_any_other_error_stops_the_toolbox_which_then_refuses_every_call(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    toolbox = _ticking(tmp_path, RuntimeError("a bug"))
    await toolbox.start()
    await _ticked(toolbox, 1)
    await settle()

    assert "a toolbox task ended on an error; the toolbox now refuses every call" in caplog.text
    for call in (toolbox.queue_state(), toolbox.submit_test(req())):
        with pytest.raises(ToolboxError) as stopped:
            await call
        assert str(stopped.value) == "the toolbox stopped: RuntimeError: a bug"
    assert toolbox.rounds == 1, "the loop ended with the error"
    await toolbox.close()


async def test_housekeeping_that_cannot_read_the_host_after_a_test_leaves_its_result_standing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    toolbox = _ticking(tmp_path, OSError("the host cannot be read"))

    request_id = await toolbox.submit_test(req())
    await toolbox.drain()

    assert (await toolbox.outcome(request_id)).validity.value == "succeeded"
    assert f"housekeeping after test {request_id} ended failed; its result stands" in caplog.text
    assert (await toolbox.queue_state()).running == 0


async def test_a_profile_whose_submit_was_aborted_covers_nothing_and_the_next_one_of_its_recipe_is_accepted(
    tmp_path: Path,
) -> None:
    sinks: list[_Sink] = []

    def wrap(blackboard: LocalBlackboard) -> _Sink:
        sinks.append(_Sink(blackboard, request=ConnectionError("blackboard unavailable")))
        return sinks[0]

    rig = build(tmp_path, wrap_sink=wrap)
    profile = req(purpose=Purpose.PROFILE, kind=TestKind.PROFILE, change=RecipeDelta())
    with pytest.raises(ConnectionError):
        await rig.toolbox.submit_test(profile)
    sinks[0].failing.clear()

    accepted = await rig.toolbox.submit_test(profile)
    with pytest.raises(RequestRejected) as repeated:
        await rig.toolbox.submit_test(profile)

    assert (repeated.value.code, repeated.value.existing_request_id) == (RejectionCode.PROFILE_EXISTS, accepted)
    await rig.toolbox.drain()
