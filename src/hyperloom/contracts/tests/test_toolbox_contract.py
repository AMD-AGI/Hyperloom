# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json

from hyperloom.contracts import toolbox
from hyperloom.contracts.toolbox import (
    RejectionCode,
    Backpressure,
    CancelOutcome,
    QueueState,
    RequestRejected,
    ToolboxError,
    UnknownTestRequest,
)


def test_rejection_carries_the_reason_and_a_stable_code() -> None:
    error = RequestRejected("patch patch/vllm/0001 does not apply on c0", RejectionCode.DELTA_NOT_APPLICABLE)
    assert isinstance(error, ToolboxError)
    assert error.reason == "patch patch/vllm/0001 does not apply on c0"
    assert error.code == "delta_not_applicable"
    assert str(error) == "delta_not_applicable: patch patch/vllm/0001 does not apply on c0"
    assert json.dumps({"code": error.code}) == '{"code": "delta_not_applicable"}', "the code crosses MCP as its name"
    assert RequestRejected("bad").code is RejectionCode.INVALID_REQUEST


def test_backpressure_is_not_a_rejection() -> None:
    error = Backpressure("b1", queued=9, limit=8)
    assert isinstance(error, ToolboxError)
    assert not isinstance(error, RequestRejected)
    assert (error.branch_id, error.queued, error.limit) == ("b1", 9, 8)


def test_unknown_request_is_a_lookup_error() -> None:
    assert issubclass(UnknownTestRequest, LookupError)
    assert issubclass(UnknownTestRequest, ToolboxError)


def test_empty_queue_state_lists_every_priority() -> None:
    state = QueueState()
    assert dict(state.queued_by_priority) == {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    assert (state.queued, state.running, state.cold_start_seconds) == (0, 0, None)


def test_queue_state_totals() -> None:
    state = QueueState({0: 1, 1: 0, 2: 0, 3: 2, 4: 3}, {"b1": 2, "b2": 1}, {"b1": 4, "b2": 2})
    assert (state.queued, state.running) == (6, 3)


def test_the_toolbox_protocol_is_its_seven_calls() -> None:
    names = {name for name in vars(toolbox.Toolbox) if not name.startswith("_")}
    assert names == {
        "submit_test",
        "cancel",
        "queue_state",
        "progress",
        "measurement_capacity",
        "put_attachment",
        "put_kernel_artifact",
    }
    assert {o.value for o in CancelOutcome} == {"withdrawn", "finished"}
