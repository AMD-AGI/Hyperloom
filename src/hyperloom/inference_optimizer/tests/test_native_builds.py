# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The entry point opens the builds of a framework whose server is built from source and hands them to integration,
and keeps the options that server prints."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.frameworks import native_builds


def test_the_builds_and_the_options_are_the_ones_the_engine_gives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builds, kept = SimpleNamespace(checkout=tmp_path), SimpleNamespace(file=tmp_path / "options.json")
    opened = {(tmp_path, "llamacpp"): builds}
    engine = SimpleNamespace(
        open_builds=lambda session_dir, framework: opened[session_dir, framework],
        record_options=lambda session_dir, framework: opened[session_dir, framework] and kept.file,
        options={tmp_path: kept}.get,
    )

    monkeypatch.setattr(native_builds, "_engine", lambda: engine)

    assert native_builds.start_candidate_builds(tmp_path, "llamacpp") is builds
    assert native_builds.start_candidate_builds(tmp_path, "sglang") is None
    assert native_builds.record_server_options(tmp_path, "llamacpp") == kept.file
    assert native_builds.record_server_options(tmp_path, "sglang") is None
    assert native_builds.server_options(tmp_path, "llamacpp") is kept


def test_the_engine_entry_is_the_session_engine() -> None:
    from hyperloom.measure.runner.native.session_engine import SessionNativeEngine

    assert isinstance(native_builds._engine(), SessionNativeEngine)
