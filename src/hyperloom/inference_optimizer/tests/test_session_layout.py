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


def test_make_session_dir_creates_full_skeleton(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
    sd = paths.make_session_dir()
    # No model_name -> session_dir == workspace_root.
    assert sd == tmp_path
    for sub in paths._SESSION_SKELETON:
        assert (sd / sub).is_dir(), f"missing per-session skeleton subdir: {sub}"
    for sub in paths._WORKSPACE_SKELETON:
        assert (workspace_root() / sub).is_dir(), f"missing workspace skeleton subdir: {sub}"
    # Re-running must be idempotent.
    sd2 = paths.make_session_dir()
    assert sd2 == sd


def test_make_session_dir_per_model_ts_layout(tmp_path, monkeypatch):
    """Default: per-model/per-launch subdir + pin propagation."""
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
    sd = paths.make_session_dir(model_name="/path/models/DeepSeek-R1-0528")
    # Layout: <ws>/DeepSeek-R1-0528/<UTC ts>-<rand8>/
    assert sd.parent.parent == tmp_path
    assert sd.parent.name == "DeepSeek-R1-0528"
    # Name shape: YYYYMMDDTHHMMSSZ-<8 hex>
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", sd.name), sd.name
    import os as _os

    assert _os.environ[ENV_CURRENT_SESSION_DIR] == str(sd)
    assert session_dir() == sd
    for sub in paths._SESSION_SKELETON:
        assert (sd / sub).is_dir()
    # Workspace skeleton landed under ws, not under sd.
    for sub in paths._WORKSPACE_SKELETON:
        assert (tmp_path / sub).is_dir()
        assert not (sd / sub).exists()


def test_make_session_dir_same_second_launches_get_distinct_dirs(tmp_path, monkeypatch):
    """Two launches of one model inside the same UTC second must not share a dir.

    ``session_dir.name`` is also the de-facto session id (KB fact writes,
    per-session sinks), so a shared dir merges two runs' identity as well.
    """
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
    monkeypatch.setattr(paths, "utc_now_compact", lambda: "20260814T073026Z")
    first = paths.make_session_dir(model_name="DeepSeek-R1-0528")
    second = paths.make_session_dir(model_name="DeepSeek-R1-0528")
    assert first != second
    assert first.name[:16] == second.name[:16] == "20260814T073026Z"


def test_make_session_dir_sanitises_model_basename(tmp_path, monkeypatch):
    """HF ids, absolute paths, and unsafe chars all reduce to a filename-safe basename."""
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
    sd = paths.make_session_dir(model_name="meta-llama/Llama-3.1-70B-Instruct")
    assert sd.parent.name == "Llama-3.1-70B-Instruct"


def test_make_session_dir_accepts_path_object(tmp_path, monkeypatch):
    """The helper must accept any os.PathLike (args.model is a Path in the CLI), not just str."""
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
    sd = paths.make_session_dir(
        model_name=Path("/path/models/DeepSeek-R1-0528"),
    )
    assert sd.parent.name == "DeepSeek-R1-0528"


def test_make_session_dir_overwrites_stale_pin(tmp_path, monkeypatch):
    """A subsequent make_session_dir() overwrites the pin (no cross-test pollution)."""
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
    sd1 = paths.make_session_dir(model_name="A")
    sd2 = paths.make_session_dir(model_name="B")
    assert sd1 != sd2
    import os as _os

    assert _os.environ[ENV_CURRENT_SESSION_DIR] == str(sd2)
    assert session_dir() == sd2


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
