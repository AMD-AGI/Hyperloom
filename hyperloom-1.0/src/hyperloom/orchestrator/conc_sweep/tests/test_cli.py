# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``sweep_session`` runs the sweep with its session pinned for the rounds."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest

from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR
from hyperloom.orchestrator.actions.executors.grid._grid_inputs import _resolve_session_dir
from hyperloom.orchestrator.conc_sweep import cli
from hyperloom.orchestrator.state.shared_state import SharedState


@pytest.fixture
def session_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(ENV_CURRENT_SESSION_DIR, "")
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR)
    path = tmp_path / "workspace" / "model" / "20261124T000000Z-abcd1234"
    (path / "reports").mkdir(parents=True)
    SharedState(session_id="abcd1234").save(path)
    return path


def test_a_standalone_sweep_resolves_its_rounds_to_its_own_session(
    session_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved: list[Path] = []

    async def run_conc_sweep(path: Path, **_: Any) -> dict[str, Any]:
        resolved.append(_resolve_session_dir())
        return {"status": "succeeded"}

    monkeypatch.setattr(cli, "run_conc_sweep", run_conc_sweep)

    asyncio.run(cli.sweep_session(session_dir))

    assert [path.resolve() for path in resolved] == [session_dir.resolve()]


def test_a_relative_session_dir_is_pinned_as_an_absolute_one(
    session_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run_conc_sweep(path: Path, **_: Any) -> dict[str, Any]:
        return {"status": "succeeded"}

    monkeypatch.setattr(cli, "run_conc_sweep", run_conc_sweep)
    monkeypatch.chdir(session_dir.parent)

    asyncio.run(cli.sweep_session(Path(session_dir.name)))

    assert os.environ[ENV_CURRENT_SESSION_DIR] == str(session_dir.resolve())
