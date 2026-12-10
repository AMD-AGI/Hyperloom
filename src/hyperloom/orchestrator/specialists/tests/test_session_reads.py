# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a single-branch specialist reads in its session: its task's model and what the frozen base launch names."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.launch.session_base import freeze_base
from hyperloom.measure.tests.bundle_factory import base_launch
from hyperloom.orchestrator.specialists import session_reads as session_reads_module
from hyperloom.orchestrator.specialists.session_reads import session_reads
from hyperloom.orchestrator.specialists.tests.test_model_dirs import Models


def _session(root: Path, args: tuple[str, ...]) -> Path:
    session = root / "session"
    session.mkdir()
    freeze_base(session, replace(base_launch(), args=args))
    return session


def test_a_session_s_specialist_reads_its_model_and_what_its_frozen_base_launch_names(tmp_path: Path) -> None:
    models = Models(tmp_path)
    session = _session(tmp_path, ("-ngl", "99", "-md", str(models.draft)))
    bare = tmp_path / "bare"
    bare.mkdir()

    task = {"framework": "llamacpp", "model_path": str(models.served)}

    assert session_reads(session, task) == (models.served, models.store, models.drafts)
    for no_base in (bare, None):
        assert session_reads(no_base, task) == (models.served, models.store)
    assert session_reads(session, {**task, "framework": "sglang"}) == (models.served,)
    assert session_reads(None, None) == (Path(""),), "a task that names no model"


def test_only_a_checkout_built_server_s_specialist_has_the_frozen_base_launch_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = Models(tmp_path)
    session = _session(tmp_path, ("-ngl", "99", "-md", str(models.draft)))
    read: list[Path] = []
    monkeypatch.setattr(session_reads_module, "frozen_base", lambda at: read.append(at))

    for framework in ("sglang", "vllm", "custom", ""):
        assert session_reads(session, {"framework": framework, "model_path": str(models.served)}) == (models.served,)
    assert read == []
    session_reads(session, {"framework": "llamacpp", "model_path": str(models.served)})
    assert read == [session]
