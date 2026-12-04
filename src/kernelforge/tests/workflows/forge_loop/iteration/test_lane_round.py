# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One round: its lanes work in copies of the workspace, and what they leave is merged into the one candidate measured."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from kernelforge.utils.device_queue import RUNNER_CONFIG_NAME, RUNNER_NAME
from kernelforge.workflows.forge_loop.campaign.experiments_layout import ExperimentsLayout
from kernelforge.workflows.forge_loop.campaign.run_state import LoopStateStore
from kernelforge.workflows.forge_loop.iteration.fanout import (
    LANE_ROOT_PREFIX,
    LaneAssignment,
    LaneRound,
    campaign_device_queue_path,
    lane_diff,
)
from kernelforge.tests.workflows.forge_loop.iteration._iteration_loop import (
    _initialize_workspace,
    _make_loop,
    _stub_measurement,
    _unused_supervisor,
    lane_agents,
)

MERGE_HEADING = "## Direction: merge this round's lanes"


def _decisions(workspace: Path) -> list[str]:
    return [
        event["decision"]
        for event in LoopStateStore(str(workspace)).read_events()
        if event.get("type") == "iteration_result"
    ]


def _lane_copies(workspace: Path) -> list[Path]:
    return [path for path in workspace.parent.iterdir() if path.name.startswith(LANE_ROOT_PREFIX)]


def _verified(session_sink: dict, score: float, case_ms: float) -> None:
    """What a lane's own stop check leaves when it found the candidate correct and measured it."""
    session_sink.update(
        gate_passed=True,
        mean_case_speedup=score,
        benchmark_measurement={"success": True, "case_times": {"case": case_ms}},
    )


# ── the workspace copies ──────────────────────────────────────────────────────


async def test_a_lane_copy_leaves_the_analysis_evidence_behind_and_carries_its_device_runner(tmp_path, monkeypatch):
    workspace, _kernel, _driver = _initialize_workspace(tmp_path, monkeypatch)
    layout = ExperimentsLayout.of(workspace)
    (layout.analysis / "abc123").mkdir(parents=True)
    (layout.analysis / "abc123" / "report.md").write_text("gigabytes of profiles stand behind this\n")
    layout.lessons.mkdir(parents=True)
    (layout.lessons / "iter_001.md").write_text("a record\n")
    (workspace / "build.cache").write_text("untracked build state\n")
    lanes = LaneRound(
        workspace_dir=str(workspace),
        parent_dir=str(tmp_path),
        lanes=[LaneAssignment("1"), LaneAssignment("2", "b")],
        hold_limit_sec=90,
    )

    seats = await lanes.open()
    try:
        for seat in seats:
            copy = ExperimentsLayout.of(seat.lane_dir)
            assert (seat.lane_dir / "kernel.py").read_text() == (workspace / "kernel.py").read_text()
            assert (seat.lane_dir / "build.cache").is_file()
            assert (copy.lessons / "iter_001.md").is_file()
            assert not copy.analysis.exists()
            # The runner and its configuration are the lane's, and no lane's diff carries them.
            config = json.loads((seat.lane_dir / RUNNER_CONFIG_NAME).read_text())
            assert seat.device_runner == seat.lane_dir / RUNNER_NAME and seat.device_runner.is_file()
            assert config["queue_root"] == str(campaign_device_queue_path(workspace))
            assert config["lane"] == seat.assignment.lane_id
            assert config["hold_limit_sec"] == 90
            status = subprocess.run(
                ["git", "status", "--porcelain"], cwd=seat.lane_dir, capture_output=True, text=True, check=True
            )
            assert RUNNER_NAME not in status.stdout
        assert seats[0].lane_dir != seats[1].lane_dir
    finally:
        lanes.close()

    assert _lane_copies(workspace) == []


def _worktree_workspace(tmp_path: Path) -> Path:
    """A workspace that is a git worktree: its ``.git`` is a file pointing into another repository."""
    main = tmp_path / "main"
    main.mkdir()
    (main / "kernel.py").write_text("VALUE = 0\n")
    (main / "forge_driver.py").write_text("pass\n")
    for command in (
        ["git", "init"],
        ["git", "config", "user.email", "tests@example.com"],
        ["git", "config", "user.name", "KernelForge Tests"],
        ["git", "add", "kernel.py", "forge_driver.py"],
        ["git", "commit", "-m", "initial"],
    ):
        subprocess.run(command, cwd=main, check=True, capture_output=True)
    workspace = tmp_path / "workspace"
    subprocess.run(
        ["git", "worktree", "add", "-b", "campaign", str(workspace)], cwd=main, check=True, capture_output=True
    )
    (workspace / "build").mkdir()
    (workspace / "build" / "cached.o").write_text("untracked build output\n")
    return workspace


def _git_output(workspace: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=workspace, check=True, capture_output=True, text=True).stdout


async def test_a_lane_of_a_worktree_workspace_gets_its_own_index(tmp_path):
    """`cp -a` copies the .git pointer file, so a lane would share the workspace's index."""
    workspace = _worktree_workspace(tmp_path)
    lanes = LaneRound(
        workspace_dir=str(workspace), parent_dir=str(tmp_path), lanes=[LaneAssignment("1")], hold_limit_sec=90
    )

    (seat,) = await lanes.open()
    try:
        (seat.lane_dir / "kernel.py").write_text("VALUE = 1\n")
        subprocess.run(["git", "add", "kernel.py"], cwd=seat.lane_dir, check=True, capture_output=True)
        diff = lane_diff(seat.lane_dir)
    finally:
        lanes.close()

    assert "VALUE = 1" in diff
    assert _git_output(workspace, "status", "--porcelain") == "?? build/\n"
    assert _git_output(workspace, "diff", "HEAD", "--", ".") == ""
    assert (workspace / "kernel.py").read_text() == "VALUE = 0\n"


async def test_lanes_refuse_to_copy_a_workspace_that_will_not_fit(tmp_path, monkeypatch):
    """A full filesystem must be a refusal with numbers, not a half-copied lane."""
    workspace, _kernel, _driver = _initialize_workspace(tmp_path, monkeypatch)
    before = set(tmp_path.iterdir())
    room = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda _directory: room._replace(free=4096))
    lanes = LaneRound(
        workspace_dir=str(workspace),
        parent_dir=str(tmp_path),
        lanes=[LaneAssignment("1", "a"), LaneAssignment("2", "b")],
        hold_limit_sec=90,
    )

    with pytest.raises(RuntimeError) as error:
        await lanes.open()

    assert lanes.seats == []
    assert "4096" in str(error.value)
    assert set(tmp_path.iterdir()) == before


# ── a round of one lane ───────────────────────────────────────────────────────


def _move_the_repository_out(workspace: Path, monkeypatch) -> Path:
    """Keep the workspace's repository elsewhere and select it through the environment, as forge-fuse does."""
    repository = workspace.parent / "shadow.git"
    (workspace / ".git").rename(repository)
    monkeypatch.setenv("GIT_DIR", str(repository))
    monkeypatch.setenv("GIT_WORK_TREE", str(workspace))
    return repository


async def test_lanes_side_by_side_are_refused_on_a_workspace_whose_repository_is_kept_elsewhere(tmp_path, monkeypatch):
    """Refused with the reason rather than run: every lane's diff would be read from the workspace, and be empty."""
    workspace, _kernel, _driver = _initialize_workspace(tmp_path, monkeypatch)
    _move_the_repository_out(workspace, monkeypatch)
    before = set(tmp_path.iterdir())
    lanes = LaneRound(
        workspace_dir=str(workspace),
        parent_dir=str(tmp_path),
        lanes=[LaneAssignment("1", "a"), LaneAssignment("2", "b")],
        hold_limit_sec=90,
    )

    with pytest.raises(RuntimeError, match="GIT_DIR and GIT_WORK_TREE"):
        await lanes.open()

    assert lanes.seats == []
    assert set(tmp_path.iterdir()) == before


# ── a round of several lanes ──────────────────────────────────────────────────


def _two_lane_loop(tmp_path, monkeypatch):
    loop, workspace = _make_loop(tmp_path, monkeypatch)
    loop.ic.lanes = 2
    monkeypatch.setattr(loop, "_lane_focuses", lambda: ["the small cases", "the large cases"])
    return loop, workspace


def test_lanes_that_did_not_beat_the_base_are_merged_onto_the_base(tmp_path, monkeypatch):
    """A lane that is correct but no faster overall may still be faster on some cases, so it still reaches the merge."""
    loop, workspace = _two_lane_loop(tmp_path, monkeypatch)
    _stub_measurement(monkeypatch, walls=[0.8])
    merges: list[dict] = []

    async def agent(kernel_path, history, session_sink, gate_scoring):
        if MERGE_HEADING in history:
            merges.append({"history": history, "tree": Path(kernel_path).read_text(), "scoring": gate_scoring})
            Path(kernel_path).write_text("def kernel():\n    return 30\n")
            return "took each lane for the cases it won"
        lane = 2 if "Yours is lane 2" in history else 1
        Path(kernel_path).write_text(f"def kernel():\n    return {10 * lane}\n")
        if lane == 1:
            _verified(session_sink, score=0.9, case_ms=1.1)
        return f"lane {lane}"

    asyncio.run(loop.run(lane_agents(agent, supervisor_fn=_unused_supervisor)))

    (merge,) = merges
    assert merge["tree"] == "def kernel():\n    return 1\n"
    # The workspace holds no lane's result, so whatever the merge leaves is its own candidate.
    assert merge["scoring"].best_mean_case_speedup == 1.0
    assert merge["scoring"].starts_on_measured_candidate is False
    assert "This workspace holds the round's starting point" in merge["history"]
    assert "- lane 1: stop check passed, score 0.9" in merge["history"]
    assert "- lane 2: unverified." in merge["history"]
    assert _decisions(workspace) == ["KEEP"]


def test_a_new_file_the_campaign_may_commit_travels_with_the_lanes_change(tmp_path, monkeypatch):
    loop, workspace = _two_lane_loop(tmp_path, monkeypatch)
    loop.ic = replace(loop.ic, commit_new_paths=["configs/*.json"])
    _stub_measurement(monkeypatch, walls=[0.5])

    async def agent(kernel_path, history, session_sink):
        assert MERGE_HEADING not in history
        if "Yours is lane 1" in history:
            return "lane 1 found nothing to change"
        root = Path(kernel_path).parent
        Path(kernel_path).write_text("def kernel():\n    return 2\n")
        (root / "configs").mkdir()
        (root / "configs" / "small.json").write_text('{"tile": 64}\n')
        (root / "notes.txt").write_text("not on the allowlist\n")
        return "tuned and wrote the table it reads"

    asyncio.run(loop.run(lane_agents(agent, supervisor_fn=_unused_supervisor)))

    assert _decisions(workspace) == ["KEEP"]
    committed = subprocess.run(
        ["git", "show", "--name-only", "--format=", "HEAD"], cwd=workspace, capture_output=True, text=True, check=True
    )
    assert sorted(committed.stdout.split()) == ["configs/small.json", "kernel.py"]
    assert not (workspace / "notes.txt").exists()
