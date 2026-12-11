# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from hyperloom.inference_optimizer.session.session_paths import (
    forge_cycle_dir,
    next_forge_attempt_dir,
)
from hyperloom.orchestrator.kernel.campaign_baseline import RepoBaseline
from hyperloom.orchestrator.kernel.forge_handoff import build_workload_md, write_forge_handoff
from kernelforge.workflows.rewrite_controller import read_handoff


































def test_each_kernel_entry_gets_its_own_attempt_directory(tmp_path: Path) -> None:
    """A second KERNEL entry needs an output root the controller has not used."""
    session = tmp_path / "session"

    first = next_forge_attempt_dir(session, 3)
    first.mkdir(parents=True)
    second = next_forge_attempt_dir(session, 3)

    assert first == forge_cycle_dir(session, 3) / "attempt-0"
    assert second == forge_cycle_dir(session, 3) / "attempt-1"
    assert next_forge_attempt_dir(session, 4) == forge_cycle_dir(session, 4) / "attempt-0"


def test_a_foreign_directory_does_not_disturb_attempt_numbering(tmp_path: Path) -> None:
    session = tmp_path / "session"
    cycle = forge_cycle_dir(session, 0)
    (cycle / "attempt-0").mkdir(parents=True)
    (cycle / "handoff").mkdir()
    (cycle / "attempt-not-a-number").mkdir()

    assert next_forge_attempt_dir(session, 0) == cycle / "attempt-1"


