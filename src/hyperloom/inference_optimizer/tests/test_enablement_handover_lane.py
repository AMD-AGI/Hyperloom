# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The enablement lane writes what it hands over when it ends on a combo that boots, and its verdict stands when that
cannot be written."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.inference_optimizer.session.session_binding import session_scope
from hyperloom.rounds.accuracy_gate import ENABLEMENT_REVALIDATION_REASON
from hyperloom.bringup.launch import BASE_LAUNCH_FILE
from hyperloom.orchestrator.enablement.handover.writer import handover_dir
from hyperloom.orchestrator.enablement.tests._handover_session import baseline_run_dir
from hyperloom.orchestrator.phases.machine_state import PHASE_ENABLEMENT
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.task_registry import Task
from hyperloom.orchestrator.state.tests._session_base import freeze_session_base
from inference_suite.contracts import BaseLaunch
from inference_suite.contracts.launch import LaunchArg, LayerSource
from hyperloom_common.jsonio import read_json_strict

from .conftest import make_coordinator


@pytest.fixture(autouse=True)
def _bound_session(tmp_path):
    with session_scope(tmp_path):
        yield tmp_path


def _coordinator(session: Path, **enablement):
    """A coordinator in ENABLEMENT on a session that froze its base, and the result of a baseline that ran the
    repaired flag."""
    base = freeze_session_base(session, args=("--attention-backend", "triton"))
    state = SharedState.load_or_init(session)
    state.framework, state.phase, state.enablement_mode = "sglang", PHASE_ENABLEMENT, "all"
    state.save(session)
    coord = make_coordinator(session)
    for name, value in enablement.items():
        setattr(coord.shared_state.enablement, name, value)
    repaired = [LaunchArg("--attention-backend", ("fa3",), LayerSource.USER, (LayerSource.BASE,))]
    result = {"output_throughput": 1500.0, "accuracy": 0.72, "workspace": baseline_run_dir(session, base, repaired, [])}
    return coord, result


def _handed_args(session: Path) -> tuple[str, ...]:
    return BaseLaunch.from_document(read_json_strict(handover_dir(session) / BASE_LAUNCH_FILE)).args


async def test_a_promoted_revalidation_writes_the_measured_launch(_bound_session):
    coord, result = _coordinator(
        _bound_session, origin="eval", accuracy_floor=0.6, validation_pending=True, revalidation_task_id="t-reval"
    )
    task = Task(
        task_id="t-reval",
        kind="baseline",
        state="running",
        params={"reason": ENABLEMENT_REVALIDATION_REASON},
        idempotency_key="idem-reval",
    )

    await coord.writeback.promote_to_shared_state("baseline", result, task=task)

    assert coord.shared_state.enablement.succeeded
    assert _handed_args(_bound_session) == ("--attention-backend", "fa3")


async def test_a_baseline_that_anchors_a_boot_origin_lane_writes_the_measured_launch(_bound_session):
    coord, result = _coordinator(_bound_session)
    task = Task(task_id="t-base", kind="baseline", state="running", params={}, idempotency_key="idem-base")

    await coord.writeback.promote_to_shared_state("baseline", result, task=task)

    assert coord.shared_state.enablement.succeeded
    assert _handed_args(_bound_session) == ("--attention-backend", "fa3")


async def test_a_baseline_that_left_no_launch_leaves_the_lane_succeeded_and_nothing_handed_over(_bound_session):
    coord, _ = _coordinator(_bound_session)
    result = {"output_throughput": 1500.0, "workspace": str(_bound_session / "runs" / "no-launch")}
    task = Task(task_id="t-base", kind="baseline", state="running", params={}, idempotency_key="idem-base")

    await coord.writeback.promote_to_shared_state("baseline", result, task=task)

    assert coord.shared_state.enablement.succeeded and coord.shared_state.baseline_tput == 1500.0
    assert not handover_dir(_bound_session).exists()
