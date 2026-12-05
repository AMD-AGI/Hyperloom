# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The enablement lane leaves its handover when it ends, and its verdict stands when the handover cannot be written."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.contracts.enablement_handover import read_base_launch, read_handover
from hyperloom.inference_optimizer.session.base_launch import base_launch_path
from hyperloom.inference_optimizer.session.session_binding import session_scope
from hyperloom.orchestrator.actions.executors._accuracy_gate import ENABLEMENT_REVALIDATION_REASON
from hyperloom.orchestrator.enablement.handover import writer
from hyperloom.orchestrator.enablement.tests._handover_session import measured_baseline
from hyperloom.orchestrator.phases.machine_state import ENABLEMENT_MAX_ATTEMPTS, PHASE_ENABLEMENT
from hyperloom.orchestrator.state.round_store import FAILED
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.task_registry import Task
from hyperloom.orchestrator.state.tests._session_base import freeze_session_base
from inference_suite.contracts.launch import LaunchArg, LayerSource

from .conftest import make_coordinator

CLOSURE = {"interpreter": "/usr/bin/python3", "interpreter_tag": "3.12.3", "distributions": {"sglang": "0.5.21"}}


@pytest.fixture(autouse=True)
def _bound_session(tmp_path):
    with session_scope(tmp_path):
        yield tmp_path


@pytest.fixture(autouse=True)
def _single_node(monkeypatch):
    from hyperloom.orchestrator.actions.executors import _multi_node_env as mne

    monkeypatch.setattr(mne, "is_multi_node", lambda: False)


def _coordinator(session: Path, *, frozen: bool = True, **enablement):
    """A coordinator in ENABLEMENT, on a session that froze its base unless ``frozen`` says otherwise."""
    if frozen:
        freeze_session_base(session, args=("--attention-backend", "triton"))
    state = SharedState.load_or_init(session)
    state.session_id, state.framework, state.phase = "session-1", "sglang", PHASE_ENABLEMENT
    state.enablement_mode = "all"
    state.save(session)
    coord = make_coordinator(session)
    coord.shared_state.enablement.environment_closure = dict(CLOSURE)
    for name, value in enablement.items():
        setattr(coord.shared_state.enablement, name, value)
    return coord


def _revalidation_result(session: Path) -> dict:
    """The result of a baseline that ran the repaired flag, as the revalidation promotes it."""
    measured = measured_baseline(
        session,
        read_base_launch(session),
        args=[LaunchArg("--attention-backend", ("fa3",), LayerSource.USER, (LayerSource.BASE,))],
        env=[],
    )
    return {"output_throughput": measured.throughput, "accuracy": 0.72, "workspace": measured.run_dir}


def _saved(session: Path):
    return SharedState.load_or_init(session).enablement


async def _exhaust(coord) -> None:
    for i in range(ENABLEMENT_MAX_ATTEMPTS):
        await coord.rounds.open(f"stalled-{i}", now_unix=float(i), holder_task_id=f"holder-{i}", lease_sec=3600.0)
        await coord.rounds.settle(await coord.rounds.get(f"stalled-{i}"), now_unix=float(i) + 1.0, outcome=FAILED)
    coord.enablement_lane._environment_verdict = lambda: None
    assert await coord.enablement_lane._maybe_enqueue_enablement_specialist() == ""


async def test_a_promoted_revalidation_leaves_the_handover_of_the_measured_launch(_bound_session):
    coord = _coordinator(
        _bound_session, origin="eval", accuracy_floor=0.6, validation_pending=True, revalidation_task_id="t-reval"
    )
    task = Task(
        task_id="t-reval",
        kind="baseline",
        state="running",
        params={"reason": ENABLEMENT_REVALIDATION_REASON},
        idempotency_key="idem-reval",
    )

    await coord.writeback.promote_to_shared_state("baseline", _revalidation_result(_bound_session), task=task)

    saved = _saved(_bound_session)
    assert saved.succeeded and saved.handover_error == ""
    assert saved.handover_dir == "reports/enablement/handover"
    handover = read_handover(_bound_session / saved.handover_dir)
    assert handover.verdict.enabled and handover.verdict.origin == "eval"
    assert (handover.verdict.baseline_throughput, handover.verdict.accuracy, handover.verdict.accuracy_floor) == (
        1500.0,
        0.72,
        0.6,
    )
    assert read_base_launch(_bound_session / saved.handover_dir).args == ("--attention-backend", "fa3")


async def test_a_baseline_that_anchors_a_boot_origin_lane_leaves_its_handover(_bound_session):
    coord = _coordinator(_bound_session)
    task = Task(task_id="t-base", kind="baseline", state="running", params={}, idempotency_key="idem-base")

    await coord.writeback.promote_to_shared_state("baseline", _revalidation_result(_bound_session), task=task)

    saved = _saved(_bound_session)
    assert saved.succeeded and saved.handover_dir == "reports/enablement/handover"
    assert read_handover(_bound_session / saved.handover_dir).verdict.origin == "boot"


async def test_a_handover_that_cannot_be_written_leaves_the_lane_succeeded_and_says_why(_bound_session):
    coord = _coordinator(_bound_session)
    result = {"output_throughput": 1500.0, "workspace": str(_bound_session / "runs" / "no-launch")}
    task = Task(task_id="t-base", kind="baseline", state="running", params={}, idempotency_key="idem-base")

    await coord.writeback.promote_to_shared_state("baseline", result, task=task)

    saved = _saved(_bound_session)
    assert saved.succeeded and coord.shared_state.baseline_tput == 1500.0
    assert saved.handover_dir == ""
    assert saved.handover_error.startswith("HandoverNotWritten: ") and "launch.json" in saved.handover_error
    assert not (writer.handover_dir(_bound_session) / "handover.json").exists()


async def test_a_combo_without_a_keep_whose_config_is_gone_is_handed_over_without_an_inventory(_bound_session):
    coord = _coordinator(_bound_session, environment_closure={}, accepted_config_path=str(_bound_session / "gone.yaml"))
    task = Task(task_id="t-base", kind="baseline", state="running", params={}, idempotency_key="idem-base")

    await coord.writeback.promote_to_shared_state("baseline", _revalidation_result(_bound_session), task=task)

    saved = _saved(_bound_session)
    assert saved.succeeded and coord.shared_state.baseline_tput == 1500.0
    assert saved.handover_error == ""
    handover = read_handover(_bound_session / saved.handover_dir)
    assert handover.environment.inventory is None and handover.unexpressed == ("environment_closure",)


async def test_the_attempt_cap_leaves_a_handover_of_the_verdict_alone(_bound_session):
    coord = _coordinator(_bound_session)

    await _exhaust(coord)

    saved = _saved(_bound_session)
    assert coord.shared_state.stop_reason == "enablement_attempts_exhausted"
    handover = read_handover(_bound_session / saved.handover_dir)
    assert not handover.verdict.enabled and handover.launch is None
    assert handover.verdict.stop_reason == "enablement_attempts_exhausted"


async def test_a_host_fault_leaves_a_handover_of_the_verdict_alone(_bound_session):
    from hyperloom.orchestrator.bringup import ENV_FAULT, EnvVerdict

    coord = _coordinator(_bound_session)
    coord.enablement_lane._environment_verdict = lambda: EnvVerdict("fault", "checkpoint_unresolved", "no such path")

    assert await coord.enablement_lane._maybe_enqueue_enablement_specialist() == ""
    written = (writer.handover_dir(_bound_session) / "handover.json").stat().st_mtime_ns
    assert await coord.enablement_lane._maybe_enqueue_enablement_specialist() == ""

    assert read_handover(_bound_session / _saved(_bound_session).handover_dir).verdict.stop_reason == ENV_FAULT
    assert (writer.handover_dir(_bound_session) / "handover.json").stat().st_mtime_ns == written


async def test_a_stopped_lane_whose_handover_cannot_be_written_keeps_its_stop_reason(_bound_session):
    coord = _coordinator(_bound_session, frozen=False)

    await _exhaust(coord)

    saved = _saved(_bound_session)
    assert coord.shared_state.stop_reason == "enablement_attempts_exhausted"
    assert saved.handover_dir == "" and "froze no base launch" in saved.handover_error


async def test_a_stopped_lane_whose_base_launch_changed_keeps_its_stop_reason(_bound_session):
    coord = _coordinator(_bound_session)
    base_launch_path(_bound_session).unlink()

    await _exhaust(coord)

    saved = _saved(_bound_session)
    assert coord.shared_state.stop_reason == "enablement_attempts_exhausted"
    assert saved.handover_dir == "" and saved.handover_error.startswith("HandoverNotWritten: ")
    assert "changed after it was frozen" in saved.handover_error
