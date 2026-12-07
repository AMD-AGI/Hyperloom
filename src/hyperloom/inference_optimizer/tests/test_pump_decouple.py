# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract tests for the pump returning on the first completion while dispatched work keeps running."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from hyperloom.orchestrator.loop.coordinator import RunOptions
from hyperloom.orchestrator.state.task_registry import TaskSpec
from ._dispatch_helpers import wait_for_running_action
from ._lease_helpers import lane_holders


class _Gated:
    """Executor that runs until its gate opens."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.gate = asyncio.Event()
        self.entered = asyncio.Event()

    async def __call__(self, ctx) -> dict:
        self.calls.append(ctx.task.task_id)
        self.entered.set()
        await self.gate.wait()
        return {"runner_status": "succeeded"}


class _Instant(_Gated):
    """Executor that finishes immediately."""

    def __init__(self) -> None:
        super().__init__()
        self.gate.set()


@pytest.fixture
def coord(tmp_path: Path):
    from hyperloom.orchestrator.loop.coordinator import AdvisoryServices, Coordinator
    from hyperloom.orchestrator.state.shared_state import SharedState
    from hyperloom.orchestrator.tests.mock_backend import MockBackend, MockTurn, ScriptedPlan

    state = SharedState(session_id="decouple-test")
    # Room for a patch specialist's 60-minute admission floor.
    state.max_minutes = 120
    state.save(tmp_path)
    idle = ScriptedPlan(turns=[MockTurn(intents=[])])
    coordinator = Coordinator(
        session_dir=tmp_path,
        backends={"orchestration": MockBackend(idle)},
        advisory=AdvisoryServices(knowledge_plane=None),
    )
    coordinator.orch_prompt.set("orchestration", "SYSTEM PROMPT")
    return coordinator


async def _enqueue(coord, kind: str, key: str, lanes: list[str] | None = None, params: dict | None = None):
    await coord.tasks.create_or_return_existing(
        TaskSpec(kind=kind, params=params or {}, idempotency_key=key, requires_lanes=lanes or [], lease_ttl_sec=600)
    )


def _in_flight_kinds(coord) -> list[str]:
    return [entry.kind for entry in coord.dispatcher._inflight_actions.values()]


async def _settle(coord) -> None:
    await asyncio.wait_for(wait_for_running_action(coord.dispatcher, timeout=5), timeout=5)


async def test_pump_returns_while_its_only_task_keeps_running(coord):
    slow = _Gated()
    coord.sub.register_executor("slow_action", slow)
    await _enqueue(coord, "slow_action", "slow")

    started = time.monotonic()
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)

    assert time.monotonic() - started < 2
    assert _in_flight_kinds(coord) == ["slow_action"]
    slow.gate.set()
    await _settle(coord)
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    assert slow.calls and _in_flight_kinds(coord) == []


async def test_a_pump_that_books_a_completion_spawns_the_task_it_unblocked(coord):
    first, second = _Instant(), _Instant()
    coord.sub.register_executor("first_action", first)
    coord.sub.register_executor("second_action", second)
    await _enqueue(coord, "first_action", "first", ["benchmark_lane"])
    await _enqueue(coord, "second_action", "second", ["benchmark_lane"])
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await _settle(coord)
    assert first.calls and not second.calls

    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await _settle(coord)

    assert second.calls


async def test_a_running_task_is_not_dispatched_again_by_a_later_pump(coord):
    slow = _Gated()
    coord.sub.register_executor("slow_action", slow)
    await _enqueue(coord, "slow_action", "slow")
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)

    slow.gate.set()
    await _settle(coord)
    assert len(slow.calls) == 1


async def test_gpu_specialist_stays_exclusive_with_a_running_explore_across_pumps(coord):
    explore, specialist = _Gated(), _Instant()
    coord.sub.register_executor("explore", explore)
    coord.sub.register_executor("specialist", specialist)
    await _enqueue(coord, "explore", "explore", ["benchmark_lane"])
    await _enqueue(
        coord,
        "specialist",
        "gpu-spec",
        ["gpu_research_lane"],
        {"domain": "serving_specialist", "gap_canonical_id": "gap.test"},
    )

    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await asyncio.wait_for(explore.entered.wait(), timeout=5)
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    assert not specialist.calls

    explore.gate.set()
    await _settle(coord)
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await _settle(coord)
    assert specialist.calls


@pytest.mark.parametrize("second_lanes", [["benchmark_lane"], ["profile_lane"]], ids=["same-lane", "conflicting-lane"])
async def test_two_queued_tasks_that_want_one_lane_never_run_together(coord, second_lanes):
    """The lease store alone decides admission: one pass over two queued rivals starts exactly one of them."""
    first, second = _Gated(), _Gated()
    coord.sub.register_executor("first_action", first)
    coord.sub.register_executor("second_action", second)
    await _enqueue(coord, "first_action", "first", ["benchmark_lane"])
    await _enqueue(coord, "second_action", "second", second_lanes)

    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await asyncio.wait_for(first.entered.wait(), timeout=5)
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)

    assert _in_flight_kinds(coord) == ["first_action"]
    assert not second.calls
    assert [task.kind for task in await coord.tasks.queued()] == ["second_action"]
    leases = coord.locks.lanes_by_task_sync()
    assert list(leases) == first.calls
    assert await lane_holders(coord.locks) == dict.fromkeys(leases[first.calls[0]][0], 1)

    first.gate.set()
    await _settle(coord)
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await asyncio.wait_for(second.entered.wait(), timeout=5)
    assert list(coord.locks.lanes_by_task_sync()) == second.calls
    second.gate.set()
    await _settle(coord)


async def test_a_queued_task_holding_a_row_on_a_lane_it_needs_is_dispatched_and_refreshes_it(coord):
    """A holder's own row is a refresh to the lease store, so it never keeps its task queued."""
    slow = _Gated()
    coord.sub.register_executor("slow_action", slow)
    task, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(kind="slow_action", params={}, idempotency_key="own-row", requires_lanes=["benchmark_lane"])
    )
    stale = "2000-01-01T00:00:00+00:00"
    coord.db.raw.execute(
        "INSERT INTO leases(lane, holder_id, task_id, action, pid, expires_at) VALUES (?,?,?,?,?,?)",
        ("benchmark_lane", task.task_id, task.task_id, "slow_action", 0, stale),
    )
    coord.db.raw.commit()

    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await asyncio.wait_for(slow.entered.wait(), timeout=5)

    assert slow.calls == [task.task_id]
    lanes, soonest_expiry = coord.locks.lanes_by_task_sync()[task.task_id]
    assert "benchmark_lane" in lanes
    assert soonest_expiry > stale
    assert (await lane_holders(coord.locks))["benchmark_lane"] == 1

    slow.gate.set()
    await _settle(coord)


async def test_a_queued_task_naming_an_unknown_lane_is_skipped_and_the_pass_goes_on(coord, caplog):
    stuck, fast = _Instant(), _Instant()
    coord.sub.register_executor("stuck_action", stuck)
    coord.sub.register_executor("fast_action", fast)
    await _enqueue(coord, "stuck_action", "stuck", ["no_such_lane"])
    await _enqueue(coord, "fast_action", "fast", ["benchmark_lane"])

    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await _settle(coord)

    assert fast.calls and not stuck.calls
    assert [task.kind for task in await coord.tasks.queued()] == ["stuck_action"]
    assert "has unknown lane in ['no_such_lane']" in caplog.text


async def test_frozen_admission_spawns_nothing(coord):
    fast = _Instant()
    coord.sub.register_executor("fast_action", fast)
    await _enqueue(coord, "fast_action", "fast")

    coord.dispatcher.admission_frozen = True
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await _settle(coord)
    assert not fast.calls

    coord.dispatcher.admission_frozen = False
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await _settle(coord)
    assert fast.calls


async def test_waiting_for_running_work_returns_when_an_action_finishes(coord):
    slow = _Gated()
    coord.sub.register_executor("slow_action", slow)
    await _enqueue(coord, "slow_action", "slow")
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)

    started = time.monotonic()
    await coord.dispatcher.wait_for_running_work_or_stop(asyncio.Event(), timeout=0.2)
    assert _in_flight_kinds(coord) == ["slow_action"]
    assert time.monotonic() - started >= 0.2

    asyncio.get_running_loop().call_later(0.1, slow.gate.set)
    await asyncio.wait_for(coord.dispatcher.wait_for_running_work_or_stop(asyncio.Event(), timeout=60), timeout=5)
    assert slow.calls


async def test_waiting_for_running_work_holds_when_none_runs_and_ends_on_a_stop(coord):
    stop = asyncio.Event()
    started = time.monotonic()
    await coord.dispatcher.wait_for_running_work_or_stop(stop, timeout=0.2)
    assert time.monotonic() - started >= 0.2

    asyncio.get_running_loop().call_later(0.05, stop.set)
    await asyncio.wait_for(coord.dispatcher.wait_for_running_work_or_stop(stop, timeout=60), timeout=5)


async def test_an_unbooked_completion_holds_the_phase_transition(coord):
    coord.dispatcher._completion_queue.append((SimpleNamespace(task_id="t", kind="specialist", params={}), object()))
    coord.shared_state.phase = "PRELUDE"
    coord.shared_state.baseline_tput = 1.0

    await coord.phase_machine.advance_phase_if_needed()

    assert coord.shared_state.phase == "PRELUDE"
    assert coord.dispatcher.admission_frozen


async def test_refresh_admission_freeze_uses_current_phase_machine_api(coord):
    coord.dispatcher._completion_queue.append((SimpleNamespace(task_id="t", kind="specialist", params={}), object()))
    coord.shared_state.phase = "PRELUDE"
    coord.shared_state.baseline_tput = 1.0

    await coord.phase_machine.refresh_admission_freeze()

    assert coord.dispatcher.admission_frozen


async def test_keep_booked_before_an_unbooked_roofline_does_not_enqueue_another(coord):
    from hyperloom.orchestrator.loop.sub_agent_runner import SubAgentResult

    state = coord.shared_state
    state.baseline_tput = 100.0
    state.baseline_perf = {"output_throughput": 100.0}
    state.cumulative_gain_validated = 0.0
    state.last_roofline_tput = 100.0
    roofline, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(kind="roofline", params={}, idempotency_key="roofline-pending", requires_lanes=[], lease_ttl_sec=600)
    )
    state.auto_roofline_pending_task_id = roofline.task_id
    keep, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(kind="integrate_patch", params={}, idempotency_key="keep", requires_lanes=[], lease_ttl_sec=600)
    )
    roofline = await coord.tasks.transition(roofline.task_id, "running")
    roofline = await coord.tasks.transition(roofline.task_id, "succeeded")
    keep = await coord.tasks.transition(keep.task_id, "running")
    keep = await coord.tasks.transition(keep.task_id, "succeeded")
    coord.dispatcher._completion_queue.extend(
        [
            (
                keep,
                SubAgentResult(
                    task_id=keep.task_id,
                    state="succeeded",
                    result={"status": "kept", "output_throughput": 120.0, "kernel_id": "keep"},
                ),
            ),
            (
                roofline,
                SubAgentResult(
                    task_id=roofline.task_id,
                    state="succeeded",
                    result={"status": "succeeded", "output_throughput": 100.0},
                ),
            ),
        ]
    )
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)

    roofline_tasks = await coord.tasks.db.fetchall("SELECT task_id FROM tasks WHERE kind='roofline'")
    assert len(roofline_tasks) == 1
    assert roofline_tasks[0]["task_id"] == roofline.task_id
    assert state.auto_roofline_pending_task_id == ""


async def _prelude_held_by_a_running_roofline(coord):
    coord.shared_state.phase = "PRELUDE"
    coord.shared_state.baseline_tput = 1.0
    roofline, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(kind="roofline", params={}, idempotency_key="roofline", requires_lanes=[], lease_ttl_sec=600)
    )
    await coord.tasks.transition(roofline.task_id, "running")
    coord.shared_state.auto_roofline_pending_task_id = roofline.task_id
    return roofline


async def test_work_queued_while_the_exit_hold_lifts_is_not_spawned_by_the_same_tick(coord):
    baseline = _Gated()
    coord.sub.register_executor("baseline", baseline)
    roofline = await _prelude_held_by_a_running_roofline(coord)
    fired: list[str] = []

    async def reactor_pass_that_outlasts_the_hold() -> None:
        if fired:
            return
        fired.append("orchestration")
        await _enqueue(coord, "baseline", "baseline-retry")
        await coord.tasks.transition(roofline.task_id, "succeeded")

    coord.reactor_pass = reactor_pass_that_outlasts_the_hold

    await coord._tick_once()
    await asyncio.sleep(0.05)

    assert not baseline.entered.is_set()
    assert _in_flight_kinds(coord) == []
    baseline.gate.set()


async def test_a_roofline_finished_but_not_booked_does_not_let_the_same_tick_spawn_work(coord):
    roofline_run, baseline = _Gated(), _Gated()
    coord.sub.register_executor("roofline", roofline_run)
    coord.sub.register_executor("baseline", baseline)
    coord.shared_state.phase = "PRELUDE"
    coord.shared_state.baseline_tput = 1.0
    roofline, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(kind="roofline", params={}, idempotency_key="roofline", requires_lanes=[], lease_ttl_sec=600)
    )
    coord.shared_state.auto_roofline_pending_task_id = roofline.task_id
    await asyncio.wait_for(coord.dispatcher.pump_dispatcher_once(), timeout=5)
    await asyncio.wait_for(roofline_run.entered.wait(), timeout=5)
    await _enqueue(coord, "baseline", "baseline-retry")
    roofline_run.gate.set()
    await _settle(coord)
    assert coord.dispatcher.owes_result(roofline.task_id) and coord.dispatcher.has_unbooked_completions()

    async def idle_reactor_pass() -> None:
        return None

    coord.reactor_pass = idle_reactor_pass

    await coord._tick_once()
    await asyncio.sleep(0.05)

    assert not baseline.entered.is_set()
    assert _in_flight_kinds(coord) == []
    assert coord.shared_state.auto_roofline_pending_task_id == ""
    baseline.gate.set()


async def test_the_freeze_refresh_the_pump_runs_is_skipped_while_closing(coord):
    refreshes: list[bool] = []

    async def refresh() -> None:
        refreshes.append(bool(coord.shared_state.closing_phase))

    coord.phase_machine.refresh_admission_freeze = refresh

    await coord._refresh_admission_freeze_unless_closing()
    coord.shared_state.closing_phase = True
    await coord._refresh_admission_freeze_unless_closing()

    assert refreshes == [False]


async def test_work_queued_while_the_exit_hold_still_holds_is_spawned(coord):
    baseline = _Gated()
    coord.sub.register_executor("baseline", baseline)
    await _prelude_held_by_a_running_roofline(coord)

    async def reactor_pass() -> None:
        if not baseline.calls:
            await _enqueue(coord, "baseline", "baseline-retry")

    coord.reactor_pass = reactor_pass

    await coord._tick_once()
    await asyncio.wait_for(baseline.entered.wait(), timeout=5)

    assert _in_flight_kinds(coord) == ["baseline"]
    assert coord.shared_state.phase == "PRELUDE"
    baseline.gate.set()


class _StalledTurn:
    """Orchestration backend whose LLM call hangs until released, then answers with no intents."""

    def __init__(self, backend) -> None:
        self._backend = backend
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    def __getattr__(self, name: str):
        return getattr(self._backend, name)

    async def run(self, prompt: str, **kwargs):
        self.entered.set()
        await self.release.wait()
        return await self._backend.run(prompt, **kwargs)


def _stall_orchestration(coord) -> _StalledTurn:
    stalled = _StalledTurn(coord.backends["orchestration"])
    coord.backends["orchestration"] = stalled
    coord.dispatcher.poll_sec = 0.01
    return stalled


def _settled_turns(coord) -> list[bool]:
    """Grows by one each time a routed turn is settled."""
    settled: list[bool] = []
    real_settle = coord.conversation.settle_turn

    async def settle_turn() -> None:
        settled.append(True)
        await real_settle()

    coord.conversation.settle_turn = settle_turn
    return settled


async def _until(condition, *, timeout: float = 5.0) -> None:
    async def _poll() -> None:
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(_poll(), timeout=timeout)


async def test_a_stalled_turn_does_not_hold_back_booking_or_dispatch(coord):
    stalled = _stall_orchestration(coord)
    finished, waiting = _Instant(), _Instant()
    coord.sub.register_executor("finished_action", finished)
    coord.sub.register_executor("waiting_action", waiting)
    await _enqueue(coord, "finished_action", "finished", ["benchmark_lane"])
    await _enqueue(coord, "waiting_action", "waiting", ["benchmark_lane"])

    tick = asyncio.create_task(coord._tick_once())
    await asyncio.wait_for(stalled.entered.wait(), timeout=5)
    await _until(
        lambda: (
            finished.calls
            and waiting.calls
            and not coord.dispatcher.has_unbooked_completions()
            and not coord.dispatcher.owes_result(waiting.calls[0])
        )
    )

    assert not coord.dispatcher.owes_result(finished.calls[0])
    assert not coord.dispatcher.owes_result(waiting.calls[0])
    assert not tick.done()
    stalled.release.set()
    await asyncio.wait_for(tick, timeout=5)


async def test_the_turn_routes_only_after_the_pump_beside_it_finishes(coord):
    stalled = _stall_orchestration(coord)
    settled = _settled_turns(coord)
    real_pump = coord.dispatcher.pump_dispatcher_once
    pumping, pump_gate = asyncio.Event(), asyncio.Event()

    async def gated_pump() -> None:
        pumping.set()
        await pump_gate.wait()
        await real_pump()

    coord.dispatcher.pump_dispatcher_once = gated_pump
    tick = asyncio.create_task(coord._tick_once())
    await asyncio.wait_for(pumping.wait(), timeout=5)
    stalled.release.set()
    await asyncio.sleep(0.05)

    assert not settled
    pump_gate.set()
    await asyncio.wait_for(tick, timeout=5)
    assert settled


async def test_a_pump_that_raises_beside_a_turn_pauses_and_raises_to_the_tick_once_the_reply_is_routed(coord):
    stalled = _stall_orchestration(coord)
    settled = _settled_turns(coord)
    real_pump = coord.dispatcher.pump_dispatcher_once
    calls: list[str] = []

    async def failing_pump() -> None:
        calls.append("pump")
        if len(calls) == 1:
            raise RuntimeError("pump broke beside the turn")
        await real_pump()

    coord.dispatcher.pump_dispatcher_once = failing_pump
    tick = asyncio.create_task(coord._tick_once())
    await _until(lambda: calls)
    await asyncio.sleep(0.05)

    assert calls == ["pump"]
    stalled.release.set()
    with pytest.raises(RuntimeError, match="pump broke beside the turn"):
        await asyncio.wait_for(tick, timeout=5)
    assert settled


async def test_a_reactor_pass_returns_its_reply_when_the_pump_beside_it_raises(coord):
    """CYCLE_END keeps the reply ``reactor_pass`` returns: the pump's error waits for the tick."""
    stalled = _stall_orchestration(coord)
    calls: list[str] = []

    async def failing_pump() -> None:
        calls.append("pump")
        raise RuntimeError("pump broke beside the turn")

    coord.dispatcher.pump_dispatcher_once = failing_pump
    turn = asyncio.create_task(coord.reactor_pass())
    await _until(lambda: calls)
    stalled.release.set()

    assert await asyncio.wait_for(turn, timeout=5) is not None


async def test_the_closing_transition_releases_a_held_barrier(coord):
    async def _close_sequence(*, reason: str) -> bool:
        return True

    coord.phase_close.ensure_close_sequence = _close_sequence
    coord.dispatcher.admission_frozen = True
    coord.shared_state.closing_phase = True
    coord.shared_state.phase = "CLOSE"

    await coord.phase_machine.advance_phase_if_needed()

    assert not coord.dispatcher.admission_frozen


async def test_the_closing_grace_waits_on_a_report_that_outlived_the_close_sequence(coord):
    report = _Gated()
    coord.sub.register_executor("report", report)
    real_enter = coord.phase_close.enter_closing_phase
    closing_tick: list[int] = []

    async def _enter(*, grace_sec: float):
        closing_tick.append(int(coord.shared_state.tick))
        asyncio.get_running_loop().call_later(0.5, report.gate.set)
        return await real_enter(grace_sec=grace_sec)

    async def _close_sequence(*, reason: str) -> bool:
        coord.shared_state.close_sequence_done = True
        return True

    coord.phase_close.enter_closing_phase = _enter
    coord.phase_close.ensure_close_sequence = _close_sequence

    await asyncio.wait_for(
        coord.run(options=RunOptions(max_minutes=0.001, tick_interval_sec=0.0, closing_grace_sec=30.0)), timeout=20
    )

    assert report.calls
    assert int(coord.shared_state.tick) - closing_tick[0] < 20
