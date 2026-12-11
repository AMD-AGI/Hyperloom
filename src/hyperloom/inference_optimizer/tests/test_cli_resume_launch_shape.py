# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Launch-shape persistence across ``--resume``."""

from __future__ import annotations

from hyperloom.orchestrator.state.shared_state import SharedState


def test_launch_shape_survives_a_state_roundtrip():
    """The fields reach disk, which is what a resume reads them back from."""
    state = SharedState(
        session_id="s",
        operator_server_args="--max-num-seqs 512",
        operator_extra_env={"SGLANG_USE_AITER": "0"},
        warm_replay_enabled=False,
        warm_replay_min_confidence=0.55,
        bypass_scripts_dir="/scripts",
        framework_repo_path="/fw",
    )

    restored = SharedState.from_dict(state.to_dict())

    assert restored.operator_server_args == "--max-num-seqs 512"
    assert restored.operator_extra_env == {"SGLANG_USE_AITER": "0"}
    assert restored.warm_replay_enabled is False
    assert restored.warm_replay_min_confidence == 0.55
    assert restored.bypass_scripts_dir == "/scripts"
    assert restored.framework_repo_path == "/fw"


def test_pre_existing_state_without_the_fields_loads_defaults():
    """Sessions created before these fields existed resume on the documented defaults, not a crash."""
    restored = SharedState.from_dict({"session_id": "old"})

    assert restored.operator_server_args == ""
    assert restored.operator_extra_env == {}
    assert restored.warm_replay_enabled is True
    assert restored.warm_replay_min_confidence == 0.7
    assert restored.bypass_scripts_dir == ""
    assert restored.framework_repo_path == ""


def test_state_archived_with_the_retired_backend_field_still_loads():
    """A state.json that recorded the retired benchmark_backend field loads; the field is dropped, not restored."""
    restored = SharedState.from_dict({"session_id": "old", "benchmark_backend": "bypass", "framework_repo_path": "/fw"})

    assert restored.framework_repo_path == "/fw"
    assert "benchmark_backend" not in restored.to_dict()
