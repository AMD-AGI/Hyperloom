# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The workspace root follows ``USER_DATA_PATH``, else a default that suits the host; the session directory is the
pinned one, else the workspace root."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from hyperloom.common import workspace
from hyperloom.common.workspace import (
    ENV_CURRENT_SESSION_DIR,
    ENV_USER_DATA_PATH,
    default_workspace_root,
    session_dir,
    workspace_root,
)


def test_falls_back_to_the_caller_directory_without_a_writable_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "access", lambda _path, _mode: False)
    monkeypatch.chdir(tmp_path)

    assert default_workspace_root() == tmp_path / "session"


def test_keeps_the_pod_local_path_when_workspace_is_writable(monkeypatch):
    """Container behaviour must not change: the image provides /workspace."""
    monkeypatch.setattr(os, "access", lambda _path, _mode: True)

    assert default_workspace_root() == Path("/workspace/hyperloom")


def test_a_creatable_workspace_is_still_used(monkeypatch):
    """``/workspace`` absent but creatable must not divert the run."""
    monkeypatch.setattr(Path, "exists", lambda self: str(self) == "/")
    monkeypatch.setattr(os, "access", lambda path, _mode: str(path) == "/")

    assert default_workspace_root() == Path("/workspace/hyperloom")


def test_an_explicit_user_data_path_still_wins(monkeypatch, tmp_path):
    """The adaptive default must not shadow an operator's choice."""
    chosen = tmp_path / "chosen"
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(chosen))
    monkeypatch.setattr(os, "access", lambda _path, _mode: False)

    assert workspace_root() == chosen


def test_workspace_root_warns_once_when_unset(monkeypatch, caplog):
    monkeypatch.delenv(ENV_USER_DATA_PATH, raising=False)
    monkeypatch.setattr(workspace, "_WARNED_NO_USER_DATA", False)
    expected = default_workspace_root()

    with caplog.at_level(logging.WARNING, logger="hyperloom.common.workspace"):
        assert workspace_root() == expected
        assert workspace_root() == expected

    warnings = [r for r in caplog.records if "USER_DATA_PATH" in r.message]
    assert len(warnings) == 1


def test_workspace_root_independent_of_session_pin(tmp_path, monkeypatch):
    """workspace_root() never consults the session pin (runtime/ etc. are workspace-scoped)."""
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
    monkeypatch.setenv(ENV_CURRENT_SESSION_DIR, str(tmp_path / "x/y/z"))
    assert workspace_root() == tmp_path


def test_session_dir_default_follows_the_host(monkeypatch, tmp_path):
    """/workspace is a container convention, absent on bare metal off root."""
    monkeypatch.delenv(ENV_USER_DATA_PATH, raising=False)
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)

    monkeypatch.setattr(os, "access", lambda _p, _m: True)
    assert session_dir() == Path("/workspace/hyperloom")

    monkeypatch.setattr(os, "access", lambda _p, _m: False)
    monkeypatch.chdir(tmp_path)
    assert session_dir() == tmp_path / "session"


def test_session_dir_user_data_path_overrides_default(tmp_path, monkeypatch):
    """USER_DATA_PATH overrides the /workspace/hyperloom default."""
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path / "ud"))
    assert session_dir() == tmp_path / "ud"


def test_session_dir_is_the_pinned_directory(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
    monkeypatch.setenv(ENV_CURRENT_SESSION_DIR, str(tmp_path / "model" / "run"))
    assert session_dir() == tmp_path / "model" / "run"
