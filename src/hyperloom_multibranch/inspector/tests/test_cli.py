# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hyperloom_multibranch.inspector.cli import resolve_session_dir
from hyperloom_multibranch.scheduling.layout import SessionLayout


def _session(path: Path, written: float) -> Path:
    path.mkdir(parents=True)
    manifest = SessionLayout(path).manifest
    manifest.write_text("{}", encoding="utf-8")
    os.utime(manifest, (written, written))
    return path


def test_a_run_session_is_found_by_its_manifest_at_or_below_the_directory_given(ran_session):
    workspace = ran_session.parent.parent
    assert resolve_session_dir(ran_session) == ran_session
    assert resolve_session_dir(ran_session.parent) == resolve_session_dir(workspace) == ran_session


def test_the_session_whose_manifest_was_written_last_is_used(tmp_path):
    _session(tmp_path / "model" / "MB-old", 1000)
    newer = _session(tmp_path / "model" / "MB-new", 2000)
    _session(tmp_path / "model" / ".hidden" / "MB-x", 3000)
    (tmp_path / "model" / "MB-started").mkdir()
    assert resolve_session_dir(tmp_path) == newer


def test_no_session_is_an_error_naming_the_manifest(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="MB-manifest.json"):
        resolve_session_dir(tmp_path / "empty")
    with pytest.raises(FileNotFoundError):
        resolve_session_dir(tmp_path / "missing")
