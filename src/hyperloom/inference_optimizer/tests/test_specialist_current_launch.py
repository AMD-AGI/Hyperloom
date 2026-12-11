# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The launch args a specialist is warmed with are the ones the current best's round recorded."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hyperloom.inference_optimizer.tests.test_shared_state_persistence import (
    _BEST_EVIDENCE,
    _EXPLORE_EVIDENCE,
    _MEASURED_ARGS,
    _measured_in,
)
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.state.shared_state import SharedState


async def _warmed(tmp_path: Path, state: SharedState) -> dict[str, Any]:
    coord = Coordinator.__new__(Coordinator)
    coord.session_dir = tmp_path
    coord.shared_state = state
    coord.knowledge_plane = None
    params: dict[str, Any] = {"domain": "kernel_switch_specialist"}
    await coord.specialist_dispatch.warm_specialist_params(params)
    return params


@_BEST_EVIDENCE
@pytest.mark.asyncio
async def test_a_specialist_is_warmed_with_the_launch_the_best_was_measured_in(tmp_path, evidence):
    """The same args ``current_setting.sh`` serves, the launcher's context flag and the session base included."""
    params = await _warmed(tmp_path, _measured_in(tmp_path / "suite_run_0", evidence))

    assert params["current_launch_args"] == _MEASURED_ARGS


@pytest.mark.asyncio
async def test_a_launch_json_off_contract_dispatches_the_specialist_without_launch_args(tmp_path, caplog):
    """Args the round did not run are not handed on in place of a record that cannot be read."""
    state = _measured_in(tmp_path / "suite_run_0", _EXPLORE_EVIDENCE)
    (tmp_path / "suite_run_0" / "launch.json").write_text('{"schema": "not-a-launch"}', encoding="utf-8")

    params = await _warmed(tmp_path, state)

    assert "current_launch_args" not in params
    assert params["framework"] == "vllm"
    assert "current best launch.json unreadable" in caplog.text
