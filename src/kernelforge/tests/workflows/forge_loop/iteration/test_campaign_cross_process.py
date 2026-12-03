"""Restart-style acceptance tests for a multi-session forge campaign."""

from __future__ import annotations

from kernelforge.tests.workflows.forge_loop.iteration._iteration_loop import lane_agents

import asyncio
import json
from pathlib import Path


from kernelforge.workflows.forge_loop.campaign.run_state import LoopStateStore
from kernelforge.workflows.forge_loop.iteration.runner import IterationLoop
from kernelforge.workflows.forge_loop.campaign.experiment import ExperimentTracker
from kernelforge.tests.workflows.forge_loop.iteration._cross_process_campaign import _make_loop, _successful_iteration
from kernelforge.tests.workflows.forge_loop.iteration._iteration_loop import _initialize_workspace


def test_resume_repairs_best_views_from_run_state_before_agent(tmp_path, monkeypatch):
    workspace, kernel, driver = _initialize_workspace(tmp_path, monkeypatch)
    tracker = ExperimentTracker(workspace / "forge_experiments")
    monkeypatch.setattr(IterationLoop, "run_one_iteration", _successful_iteration)

    async def editing_agent(kernel_path, _history, session_sink):
        session_sink["plan"] = "durable state candidate"
        path = Path(kernel_path)
        path.write_text(path.read_text() + "\n# durable state candidate\n")
        return "durable state candidate"

    first = _make_loop(
        workspace,
        kernel,
        driver,
        tracker,
        session_count=1,
    )
    asyncio.run(first.run(lane_agents(editing_agent)))

    root = workspace / "forge_experiments"
    (root / "best" / "manifest.json").unlink()
    (root / "best_result.json").unlink()
    (root / "optimization_report.md").unlink()
    agent_started = False

    async def forbidden_agent(*_args, **_kwargs):
        nonlocal agent_started
        agent_started = True
        raise AssertionError("resume started an agent before repairing best views")

    resumed = _make_loop(
        workspace,
        kernel,
        driver,
        tracker,
        session_count=0,
        resume=True,
    )
    asyncio.run(resumed.run(lane_agents(forbidden_agent)))

    state = LoopStateStore(str(workspace)).load()
    manifest = json.loads((root / "best" / "manifest.json").read_text())
    assert agent_started is False
    assert manifest["iteration"] == state.best.iteration
    assert manifest["commit_hash"] == state.best.commit_hash
    assert json.loads((root / "best_result.json").read_text()) == manifest
    assert "durable state candidate" in (root / "optimization_report.md").read_text()
