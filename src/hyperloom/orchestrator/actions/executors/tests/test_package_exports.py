# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``executors`` package exports: callers outside the package reach the executors through these names."""

from __future__ import annotations

from hyperloom.orchestrator.actions import executors
from hyperloom.orchestrator.actions.executors.grid import _grid_runner
from hyperloom.rounds import profile_setup, server_patcher


def test_every_exported_name_resolves():
    missing = [name for name in executors.__all__ if not hasattr(executors, name)]
    assert missing == []
    assert len(executors.__all__) == len(set(executors.__all__))


def test_the_exports_are_the_owning_modules_objects_not_copies():
    assert executors.run_grid is _grid_runner.run_grid
    assert executors.ensure_vllm_patched_for_tracelens is server_patcher.ensure_vllm_patched_for_tracelens
    assert executors.VLLM_PATCH_PROFILER_FIELDS is profile_setup.VLLM_PATCH_PROFILER_FIELDS
