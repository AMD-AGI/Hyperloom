# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import asyncio
import logging
import itertools
import json
import time

import pytest

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.contracts.recipe import LaunchConfig, Recipe
from hyperloom.contracts.branch_log import BranchLogEntry, BranchLogType
from hyperloom.contracts.fork import AdmissionStatus, RepairRequest
from hyperloom.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom.contracts.lifecycle import BranchTask, SpecialistStatus
from hyperloom.contracts.blackboard import Role, Writer
from hyperloom.contracts.blackboard.records import LineageEvent
from hyperloom.contracts.blackboard.vocab import INTEGRATION_BRANCH, ClaimStatus, Conclusion, LineageKind
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.blackboard import LocalBlackboard
from hyperloom.blackboard.tests.factories import delta, intent
from hyperloom.rulegate.baseline import write_inferencex_baseline
from hyperloom.rulegate.gate import RuleGate
from hyperloom.rulegate.rules import InferenceXRule
from hyperloom.contracts.blackboard.exhausted import EXHAUSTED_PREFIX
from hyperloom.sandbox.launch_line import NodeUnreached
from hyperloom.specialist.judging import NOTICE, Judging
import hyperloom.specialist.runtime as runtime_module
from hyperloom.specialist.runtime import (
    MAX_LOSS_RESTARTS,
    MAX_RESTARTS,
    RESTART_WINDOW_S,
    RuntimePacing,
    SessionCrashed,
    SessionFinished,
    PreflightFailed,
    SessionIdle,
    SessionStart,
    SpecialistRuntime,
    restart_notice,
)
from hyperloom.tests.fakes import InMemoryRepo, RecordingScheduler, RecordingVerifier
from hyperloom.tests.scripted import ScriptedSession, ScriptedSetup
from hyperloom.toolbox.tests.fake import FakeToolbox
from hyperloom.toolbox.tests.fake_model import FakeToolboxConfig, NoiseModel

BRANCH = "s1"
RECIPE = Recipe("rocm/vllm@sha256:" + "c" * 64, LaunchConfig(server_args="--max-num-seqs 128"))
SCRIPT = tuple(delta(f"--max-num-seqs {n}") for n in (256, 384, 512))


class _Runs:
    """Every run the runtime starts: the first ones raise ``errors`` in turn, the next ``crashes`` crash, the others
    idle until stopped."""

    def __init__(
        self, crashes: int = 0, errors: tuple[Exception, ...] = (), preflight: PreflightFailed | None = None
    ) -> None:
        self.crashes, self.errors, self.preflight = crashes, list(errors), preflight
        self.started: list[_Run] = []
        self.preflights = 0
        self.released: list[str] = []
        #: Set, a run's stop waits for it.
        self.stops_after: asyncio.Event | None = None
        #: Set, a run's stop raises it and stops nothing.
        self.stop_fails: Exception | None = None

    def __call__(self, start: SessionStart) -> "_Run":
        run = _Run(self, start)
        self.started.append(run)
        return run


class _Run:
    def __init__(self, runs: _Runs, start: SessionStart) -> None:
        self._runs, self.start, self.stopped = runs, start, asyncio.Event()
        self.k = start.k

    async def preflight(self) -> None:
        self._runs.preflights += 1
        if self._runs.preflight is not None:
            raise self._runs.preflight

    async def run(self) -> None:
        if self._runs.errors:
            raise self._runs.errors.pop(0)
        if self._runs.crashes:
            self._runs.crashes -= 1
            raise RuntimeError("the agent CLI exited 1")
        await self.stopped.wait()

    async def set_k(self, k: int) -> None:
        self.k = k

    async def stop(self) -> None:
        if self._runs.stops_after is not None:
            await self._runs.stops_after.wait()
        if self._runs.stop_fails is not None:
            raise self._runs.stop_fails
        self.stopped.set()

    async def release(self) -> None:
        self._runs.released.append(self.start.branch)


class _JudgeFails(LocalBlackboard):
    async def poll(self, branch: str, cursor: str = ""):
        raise RuntimeError("the inbox is corrupt")


class _Session:
    """The branch ``s1`` opened at the root, on the fake toolbox, which measures nothing until it is drained."""

    def __init__(self, root) -> None:
        self.root = root
        self.toolbox = FakeToolbox(
            FakeToolboxConfig(), blackboard=LocalBlackboard(root, Writer(Role.TOOLBOX, "toolbox")), autorun=False
        )
        self.repo = InMemoryRepo(RECIPE)
        self.reader = LocalBlackboard(root, Writer(Role.OBSERVER, "observer"))
        self.gate = RuleGate(
            LocalBlackboard(root, Writer(Role.GATE, "gate")),
            self.repo,
            RecordingScheduler(AdmissionStatus.ACCEPTED),
            RecordingVerifier(),
        )

    async def open(self) -> str:
        scheduler = LocalBlackboard(self.root, Writer(Role.SCHEDULER, "scheduler"))
        start = await self.repo.head(INTEGRATION_BRANCH)
        await scheduler.record_lineage(
            LineageEvent(LineageKind.ROOT, INTEGRATION_BRANCH, commit_id=start, recipe_digest=RECIPE.digest())
        )
        await self.repo.create_branch(BRANCH, start)
        await scheduler.record_lineage(LineageEvent(LineageKind.OPEN, BRANCH, from_commit=start))
        return start

    def runtime(self, runs, *, blackboard=LocalBlackboard, clock=lambda: 0.0, claim_ttl=600.0) -> SpecialistRuntime:
        def blackboard_for(branch: str) -> LocalBlackboard:
            return blackboard(self.root, Writer(Role.SPECIALIST_RUNTIME, branch, branch))

        judging = Judging(
            self.gate, self.toolbox, InferenceXRule(self.reader, 64), LocalBlobStore(self.root.parent / "blobs")
        )
        pacing = RuntimePacing(poll_seconds=0.01, claim_ttl_seconds=claim_ttl, clock=clock)
        return SpecialistRuntime(blackboard_for, judging, runs, pacing=pacing)

    async def claim(self, key) -> ClaimStatus:
        (found,) = [claim for claim in (await self.reader.snapshot()).claims if claim.key == key]
        return found.status

    def scripted(self, k: int) -> ScriptedSession:
        setup = ScriptedSetup(SCRIPT, self.toolbox, self.repo, self.reader, poll_seconds=0.01)
        return ScriptedSession(SessionStart(BRANCH, start_commit="", k=k), setup)

    async def notices(self) -> list[str]:
        return [
            record.entry.content
            for record in await self.reader.branch_log(BRANCH)
            if record.entry.content.startswith(NOTICE)
        ]

    async def explored(self) -> int:
        return len([record for record in (await self.reader.snapshot()).records if record.request.branch_id == BRANCH])


async def _until(condition, what: str) -> None:
    for _ in range(500):
        if await condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture
async def session(tmp_path):
    session = _Session(tmp_path / "blackboard")
    await session.open()
    yield session
    await session.toolbox.close()


async def test_a_started_branch_runs_its_specialist_with_the_k_it_is_given(session):
    runs = _Runs()
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _true(runs.started), "the specialist to start")
    await runtime.set_k(BRANCH, 3)
    await runtime.stop(BRANCH)

    (run,) = runs.started
    assert (run.k, run.stopped.is_set()) == (3, True)
    with pytest.raises(KeyError):
        await runtime.set_k(BRANCH, 2)


async def test_a_branch_starts_at_the_k_of_its_task_with_no_notice(session):
    runs = _Runs()
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH), BranchTask(k=4))
    await _until(lambda: _true(runs.started), "the specialist to start")

    (run,) = runs.started
    assert run.k == 4
    assert not [
        record for record in await session.reader.branch_log(BRANCH) if "tests running at once" in record.entry.content
    ]
    await runtime.stop(BRANCH)


async def test_a_crashed_specialist_is_restarted_with_its_task_and_a_notice_each_time(session):
    runs = _Runs(crashes=2)
    runtime = session.runtime(runs)
    blocked = Judgement(
        Verdict.BLOCKED, 3.0, 2.0, ("s0-4", "s0-5"), {"output_throughput": 1030.0}, AccuracyVerdict.FAILED
    )
    repair = RepairRequest(intent("s0", "c0"), delta(), blocked, "per-tensor KV scales; scale per head")
    task = BranchTask("leads: fp8 kv cache", repair, "try a larger max_num_seqs first")

    await runtime.start(BRANCH, await session.repo.head(BRANCH), task)
    await _until(lambda: _true(len(runs.started) == 3), "two restarts")

    assert all(run.stopped.is_set() for run in runs.started[:2])
    assert [run.start.task for run in runs.started] == [task] * 3
    assert len([notice for notice in await session.notices() if "is restarted" in notice]) == 2
    await runtime.stop(BRANCH)


async def test_past_the_restarts_a_window_allows_the_specialist_stays_down(session):
    runs = _Runs(crashes=10)
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _any_notice(session, "not restarted"), "the runtime to give up")

    assert len(runs.started) == 1 + MAX_RESTARTS
    assert await runtime.status(BRANCH) == SpecialistStatus(False, 1 + MAX_RESTARTS, 0, True, False, crashed_out=True)
    await runtime.set_k(BRANCH, 2)
    await runtime.stop(BRANCH)


def _lost(*, worked: bool = False) -> SessionCrashed:
    return SessionCrashed("the session was lost (no heartbeat for more than 300s)", lost=True, worked=worked)


async def test_losses_in_a_row_stop_the_restarts_however_far_apart_they_are(session):
    losses = MAX_LOSS_RESTARTS + 1
    runs = _Runs(errors=tuple(_lost() for _ in range(losses + 2)))
    ticks = itertools.count(step=RESTART_WINDOW_S + 1)
    runtime = session.runtime(runs, clock=lambda: next(ticks))

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _any_notice(session, "not restarted"), "the runtime to give up")

    assert len(runs.started) == losses == 3
    assert any(f"lost {losses} sessions in a row" in notice for notice in await session.notices())
    assert await runtime.status(BRANCH) == SpecialistStatus(False, losses, losses, True, False, crashed_out=True)
    await runtime.stop(BRANCH)


async def test_losses_while_waiting_on_a_long_dev_lease_never_give_the_specialist_up(session):
    waiting = SessionCrashed("the session was lost (heartbeat stale for 601s)", lost=True, waiting=True)
    runs = _Runs(errors=(*(waiting for _ in range(MAX_LOSS_RESTARTS + 2)), _lost(), _lost()))
    ticks = itertools.count(step=RESTART_WINDOW_S + 1)
    runtime = session.runtime(runs, clock=lambda: next(ticks))

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _true(len(runs.started) == MAX_LOSS_RESTARTS + 5), "every loss to be restarted")

    assert not any("not restarted" in notice for notice in await session.notices())
    assert (await runtime.status(BRANCH)).gave_up is False
    await runtime.stop(BRANCH)


async def test_a_session_that_worked_between_losses_counts_them_again_from_its_own(session):
    runs = _Runs(errors=(_lost(), _lost(), _lost(worked=True), _lost()))
    ticks = itertools.count(step=RESTART_WINDOW_S + 1)
    runtime = session.runtime(runs, clock=lambda: next(ticks))

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _true(len(runs.started) == 5), "every loss to be restarted")

    assert not any("not restarted" in notice for notice in await session.notices())
    assert await runtime.status(BRANCH) == SpecialistStatus(True, 4, 4, False, False)
    await runtime.stop(BRANCH)


async def test_a_branch_preflights_once_before_its_first_run_and_not_on_a_restart(session):
    runs = _Runs(crashes=1)
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _true(len(runs.started) == 2), "the crashed run to be restarted")

    assert runs.preflights == 1
    await runtime.stop(BRANCH)


async def test_a_failed_preflight_gives_up_the_specialist_with_every_reason_and_runs_nothing(session):
    reasons = ("attempt 1: launch exited 127", "attempt 2: no keep file", "attempt 3: no server")
    runs = _Runs(preflight=PreflightFailed(reasons))
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _any_notice(session, "not started"), "the runtime to give up")

    assert len(runs.started) == 1 and runs.started[0].stopped.is_set()
    [notice] = [notice for notice in await session.notices() if "preflight failed" in notice]
    assert all(reason in notice for reason in reasons)
    assert await runtime.status(BRANCH) == SpecialistStatus(False, 0, 0, True, False, unready=str(runs.preflight))
    await runtime.stop(BRANCH)


async def test_a_preflight_that_failed_in_the_branch_s_sandbox_is_said_in_the_specialist_s_status(session):
    reasons = ("attempt 1: install `pip install agent` exited 1: no matching distribution",)
    runs = _Runs(preflight=PreflightFailed(reasons, in_sandbox=True))
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _any_notice(session, "not started"), "the runtime to give up")

    status = await runtime.status(BRANCH)
    assert status is not None and (status.gave_up, status.unready) == (True, reasons[0])
    assert status.failed_in_sandbox is True
    await runtime.stop(BRANCH)


async def test_a_finished_session_ends_its_specialist_with_no_restart_and_no_crash(session):
    runs = _Runs(errors=(SessionFinished("the agent finished its run: deadline"),))
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH), BranchTask(agent="https://example.com/agent.git"))
    await _until(lambda: _any_notice(session, "not restarted"), "the runtime to end the specialist")

    assert len(runs.started) == 1 and runs.started[0].stopped.is_set()
    assert any("the agent finished its run" in notice for notice in await session.notices())
    expected = SpecialistStatus(False, 0, 0, True, False, finished="the agent finished its run: deadline")
    assert await runtime.status(BRANCH) == expected
    await runtime.stop(BRANCH)


@pytest.mark.parametrize("where", ["factory", "preflight"])
async def test_a_session_that_cannot_be_built_or_made_ready_gives_its_specialist_up_with_the_reason(session, where):
    runs = _Runs(preflight=OSError("no space left on device"))

    def factory(start: SessionStart) -> _Run:
        if where == "factory":
            raise ValueError("branch s1 runs the agent a, which no specialist stands for")
        return runs(start)

    runtime = session.runtime(factory)

    await runtime.start(BRANCH, await session.repo.head(BRANCH), BranchTask(agent="https://example.com/agent.git"))
    await _until(lambda: _any_notice(session, "not started"), "the runtime to give up")

    why = "no specialist stands for" if where == "factory" else "no space left"
    assert any(why in notice for notice in await session.notices())
    status = await runtime.status(BRANCH)
    assert (status.gave_up, status.crashes) == (True, 0) and why in status.unready
    await runtime.stop(BRANCH)


@pytest.mark.parametrize("crashes", [0, 2])
async def test_what_a_branch_s_runs_hold_is_given_back_once_when_the_branch_stops(session, crashes):
    runs = _Runs(crashes=crashes)
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH), BranchTask(agent="https://example.com/agent.git"))
    await _until(lambda: _true(len(runs.started) == crashes + 1), "the last run")
    assert runs.released == []
    await runtime.stop(BRANCH)

    assert runs.released == [BRANCH]


async def test_a_stop_its_caller_gave_up_waiting_for_is_confirmed_by_the_next_stop(session):
    runs = _Runs()
    runs.stops_after = asyncio.Event()
    runtime = session.runtime(runs)
    await runtime.start(BRANCH, await session.repo.head(BRANCH), BranchTask(agent="https://example.com/agent.git"))
    await _until(lambda: _true(len(runs.started) == 1), "the run")

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(runtime.stop(BRANCH), 0.2)
    runs.stops_after.set()
    await asyncio.wait_for(runtime.stop(BRANCH), 5)
    await runtime.stop(BRANCH)

    assert runs.started[0].stopped.is_set() and runs.released == [BRANCH]


async def test_a_slow_stop_is_logged_with_the_time_each_of_its_steps_took(session, monkeypatch, caplog):
    monkeypatch.setattr(runtime_module, "SLOW_STOP_SECONDS", 0.05)
    runs = _Runs()
    runs.stops_after = asyncio.Event()
    runtime = session.runtime(runs)
    await runtime.start(BRANCH, await session.repo.head(BRANCH), BranchTask(agent="https://example.com/agent.git"))
    await _until(lambda: _true(len(runs.started) == 1), "the run")

    asyncio.get_running_loop().call_later(0.2, runs.stops_after.set)
    with caplog.at_level(logging.WARNING, logger=runtime_module.__name__):
        await runtime.stop(BRANCH)

    [slow] = [record.getMessage() for record in caplog.records if "stop of s1 took" in record.getMessage()]
    assert "session stop" in slow and "supervisor" in slow and "release" in slow


async def test_a_branch_whose_preflight_failed_gives_back_what_it_holds_when_it_stops(session):
    runs = _Runs(preflight=PreflightFailed(("no card is left",)))
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH), BranchTask(agent="https://example.com/agent.git"))
    await _until(lambda: _any_notice(session, "not started"), "the runtime to give up")
    await runtime.stop(BRANCH)

    assert runs.released == [BRANCH]


def _idle(tested: bool = False, resumable: bool = False) -> SessionIdle:
    return SessionIdle("its model ended 3 turns in a row with nothing to test", tested=tested, resumable=resumable)


#: What the stop of a session says on a node whose launch line no longer answers.
UNREACHED = "what ran in /s1/sandbox is not known to have ended on node:node-b: node-b was not reached"
#: How a session's run may end, each with the runs that end so and the status its specialist is then left with.
ENDED_AND_NOT_STOPPED = {
    "crashed": (lambda: _Runs(crashes=1), SpecialistStatus(False, 1, 0, True, False, crashed_out=True)),
    "finished": (
        lambda: _Runs(errors=(SessionFinished("the agent finished its run: deadline"),)),
        SpecialistStatus(False, 0, 0, True, False, finished="the agent finished its run: deadline"),
    ),
    "idle": (lambda: _Runs(errors=(_idle(),)), SpecialistStatus(False, 0, 0, True, False)),
    "not ready": (
        lambda: _Runs(preflight=PreflightFailed(("its install failed",))),
        SpecialistStatus(False, 0, 0, True, False, unready="its install failed"),
    ),
}


@pytest.mark.parametrize("how", list(ENDED_AND_NOT_STOPPED))
async def test_a_session_that_cannot_be_stopped_once_it_ended_gives_its_specialist_up_and_stays_the_branch_s(
    session, how
):
    """A stop that failed is no stop, as on a node whose launch line no longer answers. The crash is counted and
    the notice written all the same, and no session is started beside one that may still run: the specialist is
    given up, so the scheduler stops the branch. That stop asks the session again, and gives back nothing the
    branch holds until the session is stopped."""
    make, expected = ENDED_AND_NOT_STOPPED[how]
    runs = make()
    runs.stop_fails = NodeUnreached(UNREACHED)
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH), BranchTask(agent="https://example.com/agent.git"))
    await _until(lambda: _any_notice(session, UNREACHED), "the notice of the session that ended and was not stopped")

    assert await runtime.status(BRANCH) == expected
    assert len(runs.started) == 1 and not runs.started[0].stopped.is_set()
    with pytest.raises(NodeUnreached):
        await runtime.stop(BRANCH)
    assert runs.released == []

    runs.stop_fails = None  # the node answers again
    await runtime.stop(BRANCH)

    assert runs.started[0].stopped.is_set() and runs.released == [BRANCH]


async def test_a_first_crash_whose_session_was_not_stopped_is_given_up_with_both_reasons_and_no_restart(session):
    runs = _Runs(crashes=1)
    runs.stop_fails = NodeUnreached(UNREACHED)
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _any_notice(session, "not restarted"), "the runtime to give up")

    notices = await session.notices()
    [given_up] = [notice for notice in notices if "not restarted" in notice]
    assert "crashed with a session that could not be stopped (RuntimeError('the agent CLI exited 1'))" in given_up
    assert UNREACHED in given_up and not restart_notice(given_up)
    assert not any("is restarted" in notice for notice in notices), "inside the restart limits, and not restarted"
    runs.stop_fails = None
    await runtime.stop(BRANCH)


def _left_of(branch: str) -> list[str]:
    """The tasks of ``branch`` that still run."""
    names = (f"specialist of {branch}", f"judge of {branch}", f"claim renewal of {branch}")
    return [task.get_name() for task in asyncio.all_tasks() if task.get_name() in names and not task.done()]


async def test_a_stop_that_fails_ends_the_branch_s_judge_and_its_claims_renewal_and_gives_nothing_back(session):
    """Nothing may ask for the stop again while the node does not answer: a judge left running would go on taking
    tests for a stopped branch, and a renewal would keep its claims from every other one."""
    runs = _Runs()
    runs.stop_fails = NodeUnreached(UNREACHED)
    runtime = session.runtime(runs)
    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _true(runs.started), "the first run")

    with pytest.raises(NodeUnreached):
        await runtime.stop(BRANCH)

    assert _left_of(BRANCH) == [] and runs.released == []
    runs.stop_fails = None
    await runtime.stop(BRANCH)
    assert runs.started[0].stopped.is_set() and runs.released == [BRANCH]


async def test_a_failed_judge_is_said_though_the_session_it_stops_cannot_be_stopped(session):
    runs = _Runs()
    runs.stop_fails = NodeUnreached(UNREACHED)
    runtime = session.runtime(runs, blackboard=_JudgeFails)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _any_notice(session, "judging this branch failed"), "the judge to fail")

    [failed] = [notice for notice in await session.notices() if "judging this branch failed" in notice]
    assert "the inbox is corrupt" in failed and UNREACHED in failed
    runs.stop_fails = None
    await runtime.stop(BRANCH)
    assert runs.started[0].stopped.is_set(), "the branch's stop asked the session again"


@pytest.mark.parametrize("kind", ["", "direction", "repair"])
async def test_two_idle_sessions_in_a_row_end_the_specialist_after_one_fresh_session_and_no_crash(session, kind):
    blocked = Judgement(
        Verdict.BLOCKED, 3.0, 2.0, ("s0-4", "s0-5"), {"output_throughput": 1030.0}, AccuracyVerdict.FAILED
    )
    repair = RepairRequest(intent("s0", "c0"), delta(), blocked, "per-tensor KV scales; scale per head")
    tasks = {"": BranchTask(), "direction": BranchTask(direction="the user's own"), "repair": BranchTask(repair=repair)}
    runs = _Runs(errors=(_idle(), _idle()))
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH), tasks[kind])
    await _until(lambda: _any_notice(session, "not restarted"), "the runtime to give up")

    assert len(runs.started) == 2
    notices = await session.notices()
    assert any("starts a fresh session" in notice for notice in notices)
    assert any("found nothing to test" in notice and "not restarted" in notice for notice in notices)
    assert await runtime.status(BRANCH) == SpecialistStatus(False, 0, 0, True, False)
    await runtime.stop(BRANCH)


async def test_idle_sessions_after_a_crash_give_up_as_idle_not_as_crashed_out(session):
    runs = _Runs(errors=(RuntimeError("the agent CLI exited 1"), _idle(), _idle()))
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _any_notice(session, "not restarted"), "the runtime to give up")

    assert len(runs.started) == 3
    assert await runtime.status(BRANCH) == SpecialistStatus(False, 1, 0, True, False)
    await runtime.stop(BRANCH)


async def test_a_specialist_s_last_exhausted_record_is_in_its_give_up_notice_and_its_status(session):
    runs = _Runs(errors=(_idle(), _idle()))
    runtime = session.runtime(runs)
    head = await session.repo.head(BRANCH)
    record = {"head": head, "tried": ["r1"], "why": "blocked_by_tool"}
    record |= {"detail": "start_analysis refused the head's profile", "reopen_if": "the analysis is allowed"}
    entry = BranchLogEntry(BRANCH, BranchLogType.RESULT, EXHAUSTED_PREFIX + json.dumps(record))
    await LocalBlackboard(session.root, Writer(Role.SPECIALIST_RUNTIME, BRANCH, BRANCH)).append_branch_log(entry)

    await runtime.start(BRANCH, head)
    await _until(lambda: _any_notice(session, "not restarted"), "the specialist to give up")
    status = await runtime.status(BRANCH)
    await runtime.stop(BRANCH)

    (given_up,) = [notice for notice in await session.notices() if "not restarted" in notice]
    assert "blocked_by_tool: start_analysis refused the head's profile" in given_up
    summary = "blocked_by_tool: start_analysis refused the head's profile; worth again if the analysis is allowed"
    assert status.exhausted == summary


async def test_an_idle_session_whose_conversation_is_resumed_says_so_and_still_counts_as_idle(session):
    runs = _Runs(errors=(_idle(resumable=True), _idle(resumable=True)))
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _any_notice(session, "not restarted"), "the runtime to give up")
    await runtime.stop(BRANCH)

    assert len(runs.started) == 2
    notices = await session.notices()
    assert any("found nothing to test" in n and "resumes its conversation" in n for n in notices)
    assert not any("starts a fresh session" in n for n in notices)


async def test_an_idle_session_that_submitted_a_test_starts_the_count_again(session):
    runs = _Runs(errors=(_idle(), _idle(tested=True), _idle()))
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _true(len(runs.started) == 4), "a fresh session after each idle one")
    status = await runtime.status(BRANCH)
    await runtime.stop(BRANCH)

    assert not status.gave_up


async def test_the_status_is_known_only_while_the_runtime_runs_the_branch(session):
    runs = _Runs(crashes=1)
    runtime = session.runtime(runs)
    assert await runtime.status(BRANCH) is None

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _true(len(runs.started) == 2), "the restart")

    assert await runtime.status(BRANCH) == SpecialistStatus(True, 1, 0, False, False)
    await runtime.stop(BRANCH)
    assert await runtime.status(BRANCH) is None


async def test_crashes_further_apart_than_the_window_do_not_add_up(session):
    runs = _Runs(crashes=MAX_RESTARTS + 2)
    ticks = itertools.count(step=RESTART_WINDOW_S + 1)
    runtime = session.runtime(runs, clock=lambda: next(ticks))

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _true(len(runs.started) == MAX_RESTARTS + 3), "every crash to be restarted")

    assert not any("not restarted" in notice for notice in await session.notices())
    await runtime.stop(BRANCH)


async def test_a_failed_judge_stops_the_specialist_and_is_not_restarted(session):
    runs = _Runs()
    runtime = session.runtime(runs, blackboard=_JudgeFails)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _any_notice(session, "judging this branch failed"), "the judge to fail")

    (run,) = runs.started
    assert run.stopped.is_set()
    assert await runtime.status(BRANCH) == SpecialistStatus(False, 0, 0, False, True)
    await runtime.stop(BRANCH)


async def test_a_branch_has_one_specialist_and_keeps_room_for_a_test(session):
    runtime = session.runtime(_Runs())
    await runtime.start(BRANCH, await session.repo.head(BRANCH))

    with pytest.raises(ValueError, match="already has a specialist"):
        await runtime.start(BRANCH, await session.repo.head(BRANCH))
    with pytest.raises(ValueError, match="stop the branch"):
        await runtime.set_k(BRANCH, 0)
    await runtime.stop(BRANCH)
    await runtime.stop(BRANCH)
    assert await runtime.status(BRANCH) is None


async def test_the_claims_a_specialist_holds_are_renewed_until_its_branch_stops(session):
    ttl = 1.2
    runtime = session.runtime(_Runs(), claim_ttl=ttl)
    start = await session.repo.head(BRANCH)
    await runtime.start(BRANCH, start)
    holder = LocalBlackboard(session.root, Writer(Role.SPECIALIST_RUNTIME, BRANCH, BRANCH))
    claim = await holder.acquire(intent(BRANCH, start), SCRIPT[0].fingerprint(), ttl_seconds=ttl)

    # More than two TTLs pass, with the loop stalled as on a starved CI runner, so only renewals keep the claim.
    await asyncio.sleep(1.0)
    time.sleep(0.5)
    await asyncio.sleep(1.0)
    assert await session.claim(claim.key) is ClaimStatus.HELD
    await runtime.stop(BRANCH)
    await _until(lambda: _equal(session.claim(claim.key), ClaimStatus.EXPIRED), "the claim's expiry")


async def test_a_new_k_is_noted_once_in_the_branch_log(session):
    runtime = session.runtime(_Runs())
    await runtime.start(BRANCH, await session.repo.head(BRANCH))

    await runtime.set_k(BRANCH, 3)
    await runtime.set_k(BRANCH, 3)

    assert [notice for notice in await session.notices() if "at once" in notice] == [
        f"{NOTICE} you may now have 3 tests running at once"
    ]
    await runtime.stop(BRANCH)


async def test_a_scripted_specialist_keeps_k_of_its_tests_running(session):
    scripted = session.scripted(k=2)
    running = asyncio.create_task(scripted.run())

    await _until(lambda: _equal(session.explored(), 2), "two tests")
    await asyncio.sleep(0.05)
    assert await session.explored() == 2
    await scripted.set_k(3)
    await _until(lambda: _equal(session.explored(), 3), "the third test")

    await scripted.stop()
    await asyncio.wait_for(running, 1)


async def test_a_restarted_scripted_specialist_measures_no_change_twice(session):
    first = session.scripted(k=2)
    running = asyncio.create_task(first.run())
    await _until(lambda: _equal(session.explored(), 2), "two tests")
    await first.stop()
    await asyncio.wait_for(running, 1)

    second = session.scripted(k=3)
    running = asyncio.create_task(second.run())
    await _until(lambda: _equal(session.explored(), 3), "the last change")
    await asyncio.sleep(0.05)

    deltas = [record.request.delta for record in (await session.reader.snapshot()).records]
    assert sorted(change.fingerprint() for change in deltas) == sorted(change.fingerprint() for change in SCRIPT)
    await second.stop()
    await asyncio.wait_for(running, 1)


async def _true(value: object) -> bool:
    return bool(value)


async def _equal(count, expected: int) -> bool:
    return await count == expected


async def _any_notice(session: _Session, text: str) -> bool:
    return any(text in notice for notice in await session.notices())


async def test_a_crash_notice_says_whether_the_conversation_is_resumed(session):
    runs = _Runs(errors=(SessionCrashed("the agent CLI exited 1", resumable=True), RuntimeError("boom")))
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _true(len(runs.started) == 3), "both restarts")

    restarted = [notice for notice in await session.notices() if "is restarted" in notice]
    assert ["resuming its conversation" in n for n in restarted] == [True, False]
    assert "with a fresh session" in restarted[1]
    await runtime.stop(BRANCH)


async def test_the_notices_of_a_restart_are_told_apart_from_the_branch_s_other_notices(session):
    errors = (_idle(resumable=True), SessionCrashed("the agent CLI exited 1", resumable=True), _idle(tested=True))
    runs = _Runs(errors=errors)
    runtime = session.runtime(runs)

    await runtime.start(BRANCH, await session.repo.head(BRANCH))
    await _until(lambda: _true(len(runs.started) == 4), "every restart")
    await runtime.set_k(BRANCH, 3)
    await runtime.stop(BRANCH)

    notices = await session.notices()
    restarts = [notice for notice in notices if "is restarted" in notice or "the branch" in notice]
    assert len(restarts) == 3 and all(restart_notice(notice) for notice in restarts)
    assert [restart_notice(notice) for notice in notices if notice not in restarts] == [False]


FAST = delta("--max-num-seqs 256")


class _Judged(_Session):
    """``_Session`` with its baseline measured and a quiet toolbox on which ``FAST`` gains 5%."""

    def __init__(self, root) -> None:
        super().__init__(root)
        quiet = NoiseModel(node_bias_median=0.0, node_bias_p90=0.0, test_noise_sigma=0.0)
        config = FakeToolboxConfig(noise=quiet, accuracy_metric=ACCURACY_METRICS[0], effects={FAST.fingerprint(): 0.05})
        self.toolbox = FakeToolbox(
            config, blackboard=LocalBlackboard(root, Writer(Role.TOOLBOX, "toolbox")), autorun=False
        )

    async def open(self) -> str:
        start = await super().open()
        baseline = TestRequest(
            kind=TestKind.TEST, purpose=Purpose.BASELINE, branch_id=INTEGRATION_BRANCH, parent_commit=start
        )
        ids = [await self.toolbox.submit_test(baseline) for _ in range(3)]
        await self.toolbox.drain()
        gate = LocalBlackboard(self.root, Writer(Role.GATE, "gate"))
        await write_inferencex_baseline(gate, start, [await gate.record(request_id) for request_id in ids], 64)
        return start

    async def explore(self, change) -> str:
        request = TestRequest(
            kind=TestKind.TEST,
            purpose=Purpose.EXPLORE,
            branch_id=BRANCH,
            parent_commit=await self.repo.head(BRANCH),
            delta=change,
        )
        return await self.toolbox.submit_test(request)


@pytest.fixture
async def judged(tmp_path):
    session = _Judged(tmp_path / "blackboard")
    await session.open()
    yield session
    await session.toolbox.close()


def _judges() -> list[asyncio.Task]:
    return [task for task in asyncio.all_tasks() if task.get_name() == f"judge of {BRANCH}" and not task.done()]


async def test_a_branch_stopped_to_finish_its_tests_still_commits_the_one_that_wins_then_stops_judging(judged):
    runs = _Runs()
    runtime = judged.runtime(runs)
    start = await judged.repo.head(BRANCH)
    await runtime.start(BRANCH, start)
    first = await judged.explore(FAST)

    await runtime.stop(BRANCH, finish_tests=True)
    assert runs.started[0].stopped.is_set() and runs.released == [BRANCH]
    assert await runtime.status(BRANCH) is None
    with pytest.raises(ValueError, match="already has a specialist"):
        await runtime.start(BRANCH, start)
    await judged.toolbox.drain()
    await _until(lambda: _true(not _judges()), "the judge to end once no test of the branch is in flight")

    record = await judged.reader.record(first)
    assert (record.conclusion, record.commit_id) == (Conclusion.COMMITTED, await judged.repo.head(BRANCH))
    assert record.commit_id != start and len(record.judgement.request_ids) == 2


async def test_a_plain_stop_ends_the_judge_at_once_and_ends_one_left_finishing_tests(judged):
    runtime = judged.runtime(_Runs())
    start = await judged.repo.head(BRANCH)
    await runtime.start(BRANCH, start)
    first = await judged.explore(FAST)
    await runtime.stop(BRANCH)
    assert not _judges()

    await runtime.start("s2", start)
    await runtime.stop("s2", finish_tests=True)
    await runtime.stop("s2")
    assert not [task for task in asyncio.all_tasks() if task.get_name() == "judge of s2" and not task.done()]

    await judged.toolbox.drain()
    await asyncio.sleep(0.1)
    assert (await judged.reader.record(first)).judgement is None


async def test_a_stop_that_fails_leaves_the_judge_to_finish_the_tests_it_was_asked_to_finish(judged):
    runs = _Runs()
    runs.stop_fails = NodeUnreached(UNREACHED)
    runtime = judged.runtime(runs)
    await runtime.start(BRANCH, await judged.repo.head(BRANCH))
    await _until(lambda: _true(runs.started), "the first run")
    first = await judged.explore(FAST)

    with pytest.raises(NodeUnreached):
        await runtime.stop(BRANCH, finish_tests=True)
    assert set(_left_of(BRANCH)) <= {f"judge of {BRANCH}"}, "its last test may be judged by now"
    await judged.toolbox.drain()
    await _until(lambda: _true(not _judges()), "the judge to end once no test of the branch is in flight")

    assert (await judged.reader.record(first)).conclusion is Conclusion.COMMITTED
    runs.stop_fails = None
    await runtime.stop(BRANCH)
    assert runs.released == [BRANCH]


async def test_a_refused_retest_of_a_finishing_branch_is_noted_and_its_judge_ends_without_failing(judged):
    runtime = judged.runtime(_Runs())
    await runtime.start(BRANCH, await judged.repo.head(BRANCH))
    first = await judged.explore(FAST)
    stopped = RequestRejected(f"branch {BRANCH!r} has no quota", code="branch_stopped")
    judged.toolbox.reject_if(lambda request: stopped if request.purpose is Purpose.CONFIRM else None)

    await runtime.stop(BRANCH, finish_tests=True)
    await judged.toolbox.drain()
    await _until(lambda: _true(not _judges()), "the judge to end")

    assert (await judged.reader.record(first)).judgement is None
    notices = await judged.notices()
    assert f"{NOTICE} the retest of {first} was refused ({stopped}); nothing was judged" in notices
    assert not any("judging this branch failed" in notice for notice in notices)
