# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the MB- session directory: its name, its entries and its single-use creation."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from hyperloom.session.clock import Clock
from hyperloom.session.layout import SessionLayout, create_session
from hyperloom.session.settings import InferenceXShape, Workload

_NOW = datetime(2030, 1, 2, 3, 4, 5, tzinfo=timezone.utc).timestamp()
_CLOCK = Clock(now=lambda: _NOW)

_DIRS = (
    "MB-scheduling",
    "MB-flow",
    "MB-prelude",
    "MB-blackboard",
    "MB-reference",
    "MB-blobs",
    "MB-branches",
    "MB-toolbox",
    "MB-integration",
    "MB-reports",
    "MB-logs",
)


def test_session_dir_is_named_by_model_utc_time_and_random_suffix(tmp_path: Path) -> None:
    layout = create_session(tmp_path, "Llama-3.1 70B/Instruct", _CLOCK)

    assert layout.root.parent == tmp_path / "Llama-3.1-70B-Instruct"
    assert re.fullmatch(r"MB-20300102T030405Z-[0-9a-f]{8}", layout.session_id)
    assert layout.session_id == layout.root.name


def test_a_session_created_through_a_link_or_a_relative_path_is_held_by_its_real_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    monkeypatch.chdir(tmp_path)

    for named in (tmp_path / "link", Path("real")):
        assert create_session(named, "model", _CLOCK).root.parent == real / "model"


def test_a_session_on_a_cache_snapshot_is_filed_under_the_repo_name_not_the_commit(tmp_path: Path) -> None:
    workload = Workload(
        model="/mnt/hf_cache/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7da0ab6c3e5a1f2b9d4c8e7a6b5c4d3",
        framework="sglang",
        tp=1,
        conc=16,
        precision="bf16",
        gpu_type="mi355x",
        inferencex=InferenceXShape(isl=1024, osl=1024),
    )

    layout = create_session(tmp_path, workload.model_basename, _CLOCK)

    assert layout.root.parent == tmp_path / "DeepSeek-V4.1-Flash"


def test_create_session_makes_every_directory_and_no_file(tmp_path: Path) -> None:
    layout = create_session(tmp_path, "m", _CLOCK)

    assert sorted(p.name for p in layout.root.iterdir()) == sorted(_DIRS)
    assert all((layout.root / name).is_dir() for name in _DIRS)


def test_two_sessions_in_the_same_second_get_distinct_directories(tmp_path: Path) -> None:
    first = create_session(tmp_path, "m", _CLOCK)
    second = create_session(tmp_path, "m", _CLOCK)

    assert first.root != second.root


def test_an_existing_session_directory_is_never_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("secrets.token_hex", lambda _n: "deadbeef")
    create_session(tmp_path, "m", _CLOCK)

    with pytest.raises(FileExistsError):
        create_session(tmp_path, "m", _CLOCK)


def test_layout_paths() -> None:
    layout = SessionLayout(Path("/s/MB-x"))
    expected = {
        layout.manifest: "MB-manifest.json",
        layout.pids: "MB-pids.jsonl",
        layout.roster: "MB-scheduling/MB-roster.json",
        layout.decisions: "MB-scheduling/MB-decisions.jsonl",
        layout.judge: "MB-scheduling/MB-judge.jsonl",
        layout.root_recipe: "MB-prelude/MB-root-recipe.json",
        layout.merges: "MB-integration/MB-merges.jsonl",
        layout.report: "MB-reports/MB-report.json",
        layout.report_markdown: "MB-reports/MB-report.md",
        layout.scheduler_log: "MB-logs/MB-scheduler.log",
        layout.blackboard: "MB-blackboard",
        layout.flow: "MB-flow",
        layout.repo: "MB-repo",
        layout.blobs: "MB-blobs",
        layout.toolbox: "MB-toolbox",
        layout.integration: "MB-integration",
    }

    assert {path: str(path.relative_to(layout.root)) for path in expected} == expected


def test_branch_dir_is_one_safe_segment_under_branches() -> None:
    layout = SessionLayout(Path("/s/MB-x"))

    assert layout.branch_dir("b01") == layout.branches / "b01"
    assert layout.branch_dir("../evil/b") == layout.branches / "evil-b"
