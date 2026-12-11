# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Session_dir layout regression tests (per-model/ts default)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hyperloom.inference_optimizer.session import paths
from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR, ENV_USER_DATA_PATH, session_dir, workspace_root
from hyperloom.inference_optimizer.session.session_paths import (
    agent_prompt_snapshot,
    patches_dir,
    runs_dir,
)














# manifest "dependencies" block records each upstream's SHA/remote.


def test_runs_dir_layout(tmp_path):
    p = runs_dir(tmp_path, "baseline", "task-abcdef01")
    assert p == tmp_path / "runs" / "baseline" / "task-abcdef01"


def test_runs_dir_rejects_unknown_action(tmp_path):
    with pytest.raises(ValueError):
        runs_dir(tmp_path, "this_is_not_an_action", "x")


def test_patches_path(tmp_path):
    assert patches_dir(tmp_path, "k001") == tmp_path / "patches" / "k001"


def test_agent_prompt_snapshot_path(tmp_path):
    assert agent_prompt_snapshot(tmp_path, "orchestration", macro_cycle=0) == (
        tmp_path / "agents" / "orchestration" / "system_prompt.c0.snapshot.md"
    )
