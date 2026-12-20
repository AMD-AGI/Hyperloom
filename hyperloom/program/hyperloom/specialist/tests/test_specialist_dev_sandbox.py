# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import asyncio
import functools
import json
import math
import os
import shlex
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY

import pytest

from hyperloom.common.isolation.agent_isolation import BwrapIsolation
from hyperloom.contracts.recipe import ComponentPatches, LaunchConfig, Recipe
from hyperloom.hosted.mcp_server import InvalidParamsError, ToolError
from hyperloom.measure.compile import PackageBase
from hyperloom.measure.user_tree import UserTree
from hyperloom.common.ports import DEV_SANDBOX_PORTS
from hyperloom.sandbox.socket import SandboxUnavailable
from hyperloom.common.isolation.bwrap import BwrapProbe
from hyperloom_common.child_env import OPERATOR_EXTRA_ENV_VAR
from hyperloom.contracts.lifecycle import BranchTask
from hyperloom.contracts.blackboard.vocab import LeaseKind, UsageSource
from hyperloom.contracts.toolbox import BranchLease, LeaseCharge, QueueState, RequestRejected
from hyperloom.specialist.agent_onboarding import CommandResult
from hyperloom.specialist.agent_session import AgentCommand, AgentSession, AgentSetup, BranchPlace
from hyperloom.specialist import dev_sandbox
from hyperloom.specialist.agent_sandbox import UNCONFINED, FrameworkProtection
from hyperloom.specialist.agent_watch import GRACE_SECONDS
from hyperloom.specialist.dev_sandbox import (
    CACHE_DIRS,
    DevLeases,
    DevLimits,
    LeaseTerm,
    forge_spend,
    hosted_dev_sandboxes,
    local_dev_sandboxes,
    register_dev_sandbox_tools,
)
from hyperloom.specialist.framework_guard import FrameworkGuard, GuardedPackage
from hyperloom.specialist.judging import NOTICE
from hyperloom.specialist.prompts import RoleWorkload, role_prompt
from hyperloom.specialist.runtime import SessionCrashed, SessionStart
from hyperloom.specialist import worktree as worktree_module
from hyperloom.specialist.worktree import BranchWorktree, SourceBase
from hyperloom.tests.branch_rig import branch_rig
from hyperloom.tests.subprocess_sandbox import SubprocessSandbox
from hyperloom.toolbox.hosted_leases import HostedBranchLease
from kernelforge.cli.forge_loop_command import forge_loop
from kernelforge.workflows.forge_loop.campaign import run_state
from kernelforge.workflows.forge_loop.campaign.campaign_config import CampaignConfig, CampaignConfigStore

B1, B2 = "s1", "s2"
MINUTE = 60.0
LIMITS = DevLimits(read_poll_s=0.01)
#: The limits of a session whose only cards are the ones a test needs.
SHARED = replace(LIMITS, shared=True)
WORKLOAD = RoleWorkload("qwen3-8b on sglang, TP 1, ISL 1024, OSL 1024, concurrency 64")


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _Toolbox:
    """Leases cards one after another; ``queued`` tests wait; ``refusal`` is raised by the next lease."""

    def __init__(self, root: Path) -> None:
        self.root, self.queued, self.refusal = root, 0, None
        self.state = QueueState(idle_test_slots=1)
        self.leased: list[tuple[str, int]] = []
        self.charges: list[LeaseCharge | None] = []
        self.lifetimes: list[float | None] = []
        self.waits: list[float | None] = []
        self.released: list[str] = []

    async def queue_state(self) -> QueueState:
        return replace(self.state, queued_by_priority={2: self.queued})

    async def lease_branch_sandbox(
        self,
        branch_id: str,
        cards: int,
        *,
        wait_sec: float | None = None,
        charge: LeaseCharge | None = None,
        lifetime_sec: float | None = None,
    ) -> BranchLease:
        if self.refusal is not None:
            raise self.refusal
        self.leased.append((branch_id, cards))
        self.lifetimes.append(lifetime_sec)
        self.waits.append(wait_sec)
        self.charges.append(charge)
        lease_id = f"lease-{len(self.leased)}"
        root = self.root / lease_id
        root.mkdir(parents=True)
        return BranchLease(lease_id, branch_id, tuple(range(cards)), root, {"HIP_VISIBLE_DEVICES": "0"}, 7)

    async def release_branch_sandbox(self, lease_id: str) -> None:
        self.released.append(lease_id)


class _Process:
    def __init__(self, command: str) -> None:
        self.command, self.text, self.code = command, "", None

    @property
    def returncode(self) -> int | None:
        return self.code

    async def output(self) -> str:
        return self.text

    async def kill(self) -> None:
        self.code = -15


class _Sandbox:
    def __init__(self, lease: BranchLease, lifetime_s: float = math.inf) -> None:
        self.lease, self.runs, self.processes, self.stopped = lease, [], [], False
        self.root, self.lifetime_s = lease.root, lifetime_s
        self.cache_root = Path(lease.root) / "host-cache"

    async def run(self, command, cwd, env, timeout) -> CommandResult:
        self.runs.append((command, cwd, dict(env), timeout))
        return CommandResult(3, "\n".join(f"line {n}" for n in range(500)))

    async def start(self, command, cwd, env) -> _Process:
        process = _Process(command)
        self.processes.append(process)
        return process

    def alive(self) -> bool:
        return any(process.code is None for process in self.processes)

    async def stop(self) -> None:
        self.stopped = True
        for process in self.processes:
            await process.kill()


class _Logs:
    """A branch log and nothing else: the dev sandbox writes no test, claim or judgement."""

    def __init__(self) -> None:
        self.entries, self.usage = [], []

    async def append_branch_log(self, entry):
        self.entries.append(entry)

    async def record_llm_usage(self, usage):
        self.usage.append(usage)


class _Server:
    def __init__(self) -> None:
        self.handlers = {}
        self.schemas = {}

    def register(self, name, *, description, schema, handler):
        self.handlers[name] = handler
        self.schemas[name] = schema

    async def call(self, name: str, branch: str = B1, **arguments):
        return await self.handlers[name](arguments, SimpleNamespace(principal=SimpleNamespace(branch=branch)))


@pytest.fixture
def rig(tmp_path):
    clock, toolbox, logs, sandboxes = _Clock(), _Toolbox(tmp_path / "leases"), _Logs(), {}

    def sandbox_for(branch: str, lease: BranchLease) -> _Sandbox:
        sandboxes[branch] = _Sandbox(lease)
        return sandboxes[branch]

    def build(cap: int = 1, limits: DevLimits = LIMITS) -> SimpleNamespace:
        leases = DevLeases(toolbox, sandbox_for, lambda _branch: logs, limits=replace(limits, cap=cap), clock=clock)
        server = _Server()
        register_dev_sandbox_tools(server, leases=leases)
        return SimpleNamespace(leases=leases, server=server)

    return SimpleNamespace(clock=clock, toolbox=toolbox, logs=logs, sandboxes=sandboxes, build=build)


async def _refused(call, code: str) -> str:
    with pytest.raises(ToolError) as refused:
        await call
    assert str(refused.value).startswith(f"{code}:"), str(refused.value)
    return str(refused.value)


async def _managed(rig, limits=SHARED):
    built = rig.build(limits=limits)
    grant = await built.server.call("dev_sandbox_lease", term="long", minutes=60)
    workspace = Path(grant["root"]) / "my forge workspace"
    workspace.mkdir()
    args = [
        "--workspace",
        str(workspace),
        "--kernel=kernel.py",
        "--driver",
        "bench.py",
        "--source-files",
        "one.py,two.py",
        "--operator-name",
        "prefix; no shell",
        "--program-md-file",
        "plan.md",
        "--model",
        "my model",
        "--no-profiling",
    ]
    assert await built.server.call("dev_sandbox_start", forge_loop_args=args) == {"process": 1}
    return built, workspace


def _write_pause(workspace, **overrides):
    directory = workspace / "forge_experiments"
    directory.mkdir(exist_ok=True)
    state = dict(campaign_id="first", session_index=1, session_status="paused", termination_reason="force_stop")
    (directory / "run_state.json").write_text(json.dumps({**state, **overrides}))
    (directory / "campaign_config.json").write_text("{}")


async def _paused(rig):
    built, workspace = await _managed(rig)
    rig.toolbox.queued = 1
    await built.leases.sweep()
    assert (workspace / ".stop").exists()
    _write_pause(workspace)
    rig.sandboxes[B1].processes[0].code = 0
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"]
    assert not (workspace / ".stop").exists()
    return built, workspace


async def test_managed_forge_yields_then_resumes_only_the_campaign_after_measurement(rig):
    built, workspace = await _paused(rig)
    first = rig.sandboxes[B1]
    before = shlex.split(first.processes[0].command)
    assert first.stopped and "--resume" not in before and "--operator-name=prefix; no shell" in before
    read = await built.server.call("dev_sandbox_read", process=1)
    assert read["running"] and "automatically" in read["notice"] and built.leases.busy(B1)
    await _refused(built.server.call("dev_sandbox_start", command="echo unsafe"), "forge_managed")
    await built.leases.sweep()
    assert len(rig.toolbox.leased) == 1
    rig.toolbox.queued = 0
    rig.toolbox.refusal = SandboxUnavailable("the test got the GPU before the poll returned")
    await built.leases.sweep()
    assert rig.sandboxes[B1] is first
    rig.toolbox.refusal = None
    rig.clock.now += 900
    await built.leases.sweep()
    resumed = rig.sandboxes[B1]
    assert resumed is first and len(resumed.processes) == 2
    assert rig.toolbox.lifetimes[-1] == 2700 and rig.toolbox.waits == [0, 0]
    assert shlex.split(resumed.processes[1].command) == [*before[:8], "--resume", "--model=my model", "--no-profiling"]
    resumed.processes[1].text = "resumed output"
    assert (await built.server.call("dev_sandbox_read", process=1))["output"] == "resumed output"
    rig.toolbox.queued = 1
    await built.leases.sweep()
    assert (workspace / ".stop").exists()
    _write_pause(workspace, session_index=2)
    resumed.processes[1].code = 0
    await built.leases.sweep()
    rig.toolbox.queued = 0
    rig.clock.now += 2700
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1", "lease-2"] and len(rig.toolbox.leased) == 2
    assert not built.leases.busy(B1)


async def test_an_operator_stop_during_reacquisition_returns_the_new_card_without_restarting(rig):
    built, workspace = await _paused(rig)
    original = rig.toolbox.lease_branch_sandbox

    async def grant(*args, **kwargs):
        lease = await original(*args, **kwargs)
        (workspace / ".stop").write_text("stop")
        return lease

    rig.toolbox.lease_branch_sandbox = grant
    rig.toolbox.queued = 0
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1", "lease-2"]
    assert len(rig.sandboxes[B1].processes) == 1
    assert (workspace / ".stop").read_text() == "stop"


async def test_resume_launch_failure_returns_the_new_card_and_does_not_loop(rig):
    built, _ = await _paused(rig)

    async def failed(*args):
        raise OSError("no executable")

    rig.sandboxes[B1].start = failed
    rig.toolbox.queued = 0
    await built.leases.sweep()
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1", "lease-2"] and not built.leases.busy(B1)
    assert any("no executable" in entry.content for entry in rig.logs.entries)


async def test_forge_can_parse_the_resume_after_its_own_store_writes_the_pause(rig):
    built, workspace = await _managed(rig)
    store = run_state.LoopStateStore(str(workspace))
    state = run_state.start_session(store.load())
    config = CampaignConfig(kernel_path="kernel.py", driver_path="bench.py")
    CampaignConfigStore(str(workspace)).save(config)
    rig.toolbox.queued = 1
    await built.leases.sweep()
    assert (workspace / ".stop").exists()
    store.save(run_state.finish_session(state, status=run_state.SESSION_PAUSED, reason="force_stop"))
    processes = rig.sandboxes[B1].processes
    processes[0].code = 0
    await built.leases.sweep()
    rig.toolbox.queued = 0
    await built.leases.sweep()
    with forge_loop.make_context("forge-loop", shlex.split(processes[1].command)[4:]) as ctx:
        assert ctx.params["resume"] and Path(ctx.params["workspace_dir"]) == workspace


async def test_resume_timeout_returns_the_card_and_frees_the_parked_slot(rig):
    built, _ = await _paused(rig)
    cancelled = asyncio.Event()

    async def stalled(*args):
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    rig.sandboxes[B1].start = stalled
    rig.clock.now += 60 * MINUTE - 0.05
    rig.toolbox.queued = 0
    await asyncio.wait_for(built.leases.sweep(), 2)
    assert cancelled.is_set()
    assert rig.toolbox.released == ["lease-1", "lease-2"]
    assert "startup timed out" in await _refused(built.server.call("dev_sandbox_read", process=1), "no_lease")
    await built.server.call("dev_sandbox_lease", branch=B2)


async def test_release_during_a_resume_cancels_the_launch_and_returns_both_leases_once(rig):
    built, _ = await _paused(rig)
    checking = asyncio.Event()

    async def slow(*args):
        checking.set()
        await asyncio.Future()

    rig.sandboxes[B1].start = slow
    rig.toolbox.queued = 0
    sweep = asyncio.create_task(built.leases.sweep())
    await asyncio.wait_for(checking.wait(), 1)
    await asyncio.wait_for(built.leases.release(B1), 1)
    await sweep
    assert rig.toolbox.released == ["lease-1", "lease-2"]
    assert len(rig.sandboxes[B1].processes) == 1 and not built.leases.busy(B1)


@pytest.mark.parametrize(
    "mode", ["branch_stop", "release", "changed", "config", "operator_stop", "replaced", "expired"]
)
async def test_no_restart_of_a_cancelled_or_replaced_campaign(rig, mode):
    built, workspace = await _paused(rig)
    if mode == "branch_stop":
        await built.leases.reclaim(B1, "branch stopped")
    elif mode == "release":
        await built.server.call("dev_sandbox_release")
    elif mode == "changed":
        _write_pause(workspace, campaign_id="different")
    elif mode == "config":
        (workspace / "forge_experiments" / "campaign_config.json").write_text('{"kernel_path":"another.py"}')
    elif mode == "operator_stop":
        (workspace / ".stop").write_text("operator")
    elif mode == "replaced":
        workspace.rename(workspace.with_suffix(".old"))
        workspace.mkdir()
        _write_pause(workspace)
    else:
        rig.clock.now += 3600
    rig.toolbox.queued = 0
    await built.leases.sweep()
    assert not built.leases.busy(B1)
    assert len(rig.toolbox.leased) == 1 and rig.toolbox.released == ["lease-1"]
    if mode == "operator_stop":
        assert (workspace / ".stop").read_text() == "operator"


@pytest.mark.parametrize("mode", ["forced", "completed", "budget_exhausted", "replaced", "already_stopped", "broken"])
async def test_only_a_confirmed_forge_pause_can_resume(rig, mode):
    built, workspace = await _managed(rig)
    stop = workspace / ".stop"
    if mode == "already_stopped":
        stop.write_text("operator")
    rig.toolbox.queued = 1
    await built.leases.sweep()
    if mode == "replaced":
        stop.unlink()
        stop.write_text("operator")
        _write_pause(workspace)
    elif mode == "completed":
        _write_pause(workspace, session_status="completed", termination_reason="gate_met")
    elif mode == "budget_exhausted":
        _write_pause(workspace, termination_reason="budget_exhausted")
    elif mode == "broken":
        _write_pause(workspace)
        (workspace / "forge_experiments" / "run_state.json").write_text("{")
    rig.clock.now += SHARED.shared_grace_s
    await built.leases.sweep()
    rig.toolbox.queued = 0
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"] and len(rig.toolbox.leased) == 1
    assert not built.leases.busy(B1)
    if mode in {"replaced", "already_stopped"}:
        assert stop.read_text() == "operator"
    else:
        assert not stop.exists()


async def test_managed_forge_accepts_only_a_workspace_below_its_own_shared_lease(rig, tmp_path, monkeypatch):
    regular = rig.build()
    assert "forge_loop_args" not in regular.server.schemas["dev_sandbox_start"]["properties"]
    built = rig.build(limits=SHARED)
    grant = await built.server.call("dev_sandbox_lease", term="long")
    root = Path(grant["root"])
    workspace = root / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(root)
    link = root / "escape"
    link.symlink_to(tmp_path, target_is_directory=True)

    def forge_args(path):
        return ["--workspace", str(path), "--kernel", "kernel.py", "--driver", "bench.py"]

    for path in [tmp_path, link, workspace.name, root]:
        with pytest.raises(InvalidParamsError, match="below the lease root"):
            await built.server.call("dev_sandbox_start", forge_loop_args=forge_args(path))
    for extra in [{"command": "echo unexpected"}, {"cwd": str(root)}]:
        with pytest.raises(InvalidParamsError, match="replaces command and cwd"):
            await built.server.call("dev_sandbox_start", forge_loop_args=forge_args(workspace), **extra)
    assert not rig.sandboxes[B1].alive()
    assert await built.server.call("dev_sandbox_start", forge_loop_args=forge_args(workspace)) == {"process": 1}
    await built.server.call("dev_sandbox_release")


async def test_the_tools_are_the_specialists_own(rig):
    server = rig.build().server
    assert set(server.handlers) == {
        "dev_sandbox_lease",
        "dev_sandbox_run",
        "dev_sandbox_start",
        "dev_sandbox_read",
        "dev_sandbox_release",
    }


async def test_a_session_without_dev_leases_refuses_every_lease(rig):
    server = rig.build(cap=0).server
    await _refused(server.call("dev_sandbox_lease"), "disabled")
    assert rig.toolbox.leased == []


@pytest.mark.parametrize("limits", [LIMITS, SHARED])
async def test_a_lease_is_refused_while_tests_wait_for_cards(rig, limits):
    server = rig.build(limits=limits).server
    rig.toolbox.queued = 1
    await _refused(server.call("dev_sandbox_lease"), "tests_waiting")
    assert rig.toolbox.leased == []


async def test_shared_waiter_gets_one_offer_after_integration_without_polling_the_tool(rig):
    built = rig.build(limits=replace(SHARED, poll_s=0.01))
    rig.toolbox.state = QueueState(running_by_branch={"integration": 1})
    rig.toolbox.refusal = SandboxUnavailable("integration owns the card")
    for _ in range(3):
        await _refused(built.server.call("dev_sandbox_lease"), "cards_busy")
    assert built.leases.waiting() == {B1}
    rig.clock.now += SHARED.hold_s + 1
    await built.leases.sweep()
    assert not rig.logs.entries

    rig.toolbox.state = QueueState(idle_test_slots=1)
    for _ in range(200):
        if rig.logs.entries:
            break
        await asyncio.sleep(0.01)
    assert len(rig.logs.entries) == 1 and "held for you" in rig.logs.entries[0].content
    # A race with the actual grant must not restart the notification loop.
    await _refused(built.server.call("dev_sandbox_lease"), "cards_busy")
    await built.leases.sweep()
    assert len(rig.logs.entries) == 1
    rig.toolbox.refusal = None
    await built.server.call("dev_sandbox_lease")
    assert rig.toolbox.leased == [(B1, 1)]


async def test_shared_handoff_keeps_fifo_through_queue_build_and_drain(rig):
    built = rig.build(cap=2, limits=SHARED)
    await built.server.call("dev_sandbox_lease")
    for branch in (B2, B3):
        await _refused(built.server.call("dev_sandbox_lease", branch=branch), "cap_reached")
    rig.toolbox.queued = 1
    await built.leases.sweep()
    rig.toolbox.queued = 0
    rig.toolbox.state = QueueState(idle_test_slots=1, pending_build_by_branch={"integration": 1})
    await built.leases.sweep()
    rig.toolbox.state = QueueState(idle_test_slots=0)
    await built.leases.sweep()
    assert not any("held for you" in entry.content for entry in rig.logs.entries)
    rig.toolbox.state = QueueState(idle_test_slots=1)
    await built.leases.sweep()
    assert [entry.branch for entry in rig.logs.entries if "held for you" in entry.content] == [B2]
    await built.server.call("dev_sandbox_lease", branch=B2)


async def test_measurement_preempts_a_shared_offer_without_costing_the_waiter_its_turn(rig):
    built = rig.build(limits=SHARED)
    await built.server.call("dev_sandbox_lease")
    await _refused(built.server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    await built.server.call("dev_sandbox_release")
    rig.toolbox.state = QueueState(running_by_branch={"integration": 1})
    await built.leases.sweep()
    rig.clock.now += SHARED.hold_s + 1
    assert built.leases.waiting() == {B2}
    rig.toolbox.state = QueueState(idle_test_slots=1)
    await built.leases.sweep()
    assert [entry.branch for entry in rig.logs.entries if "held for you" in entry.content] == [B2, B2]
    await built.server.call("dev_sandbox_lease", branch=B2)


async def test_a_lease_is_granted_with_its_cards_ports_and_deadline(rig):
    server = rig.build(cap=2).server
    granted = await server.call("dev_sandbox_lease", cards=1, minutes=90)
    assert rig.toolbox.leased == [(B1, 1)]
    assert rig.toolbox.charges == [LeaseCharge(LeaseKind.DEV, B1)]
    assert granted["cards"] == 1 and granted["expires_in_s"] == 30 * MINUTE
    assert granted["root"] == str(rig.toolbox.root / "lease-1")
    assert tuple(granted["ports"]) == (LIMITS.port, LIMITS.port + LIMITS.ports - 1)
    second = await server.call("dev_sandbox_lease", branch=B2, cards=1, minutes=5)
    assert second["ports"][0] == LIMITS.port + LIMITS.ports and second["expires_in_s"] == 5 * MINUTE
    assert [entry.content.startswith(NOTICE) for entry in rig.logs.entries] == [True, True]


async def test_one_lease_a_branch_and_cap_leases_a_session(rig):
    server = rig.build(cap=1).server
    await server.call("dev_sandbox_lease")
    await _refused(server.call("dev_sandbox_lease"), "lease_exists")
    await _refused(server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    assert rig.toolbox.leased == [(B1, 1)]


B3 = "s3"


async def test_a_branch_refused_for_capacity_is_told_its_place_and_a_released_lease_is_held_for_the_first(rig):
    server = rig.build(cap=1).server
    await server.call("dev_sandbox_lease")
    assert "1st in line" in await _refused(server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    assert "2nd in line" in await _refused(server.call("dev_sandbox_lease", branch=B3), "cap_reached")
    assert "1st in line" in await _refused(server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    await server.call("dev_sandbox_release")
    assert any(entry.branch == B2 and "held for you" in entry.content for entry in rig.logs.entries)
    assert "2nd in line" in await _refused(server.call("dev_sandbox_lease", branch=B3), "cap_reached")
    rig.clock.now += LIMITS.hold_s - 1
    await server.call("dev_sandbox_lease", branch=B2)
    assert rig.toolbox.leased == [(B1, 1), (B2, 1)]


async def test_a_held_lease_the_first_in_line_does_not_take_passes_to_the_next(rig):
    server = rig.build(cap=1).server
    await server.call("dev_sandbox_lease")
    await _refused(server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    await _refused(server.call("dev_sandbox_lease", branch=B3), "cap_reached")
    await server.call("dev_sandbox_release")
    rig.clock.now += LIMITS.hold_s + 1
    await server.call("dev_sandbox_lease", branch=B3)
    assert rig.toolbox.leased == [(B1, 1), (B3, 1)]
    assert "1st in line" in await _refused(server.call("dev_sandbox_lease", branch=B2), "cap_reached")


async def test_a_stopped_branch_leaves_the_line(rig):
    built = rig.build(cap=1)
    await built.server.call("dev_sandbox_lease")
    await _refused(built.server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    await _refused(built.server.call("dev_sandbox_lease", branch=B3), "cap_reached")
    await built.leases.reclaim(B2, "its branch stopped")
    assert "1st in line" in await _refused(built.server.call("dev_sandbox_lease", branch=B3), "cap_reached")
    await built.server.call("dev_sandbox_release")
    await built.server.call("dev_sandbox_lease", branch=B3)


async def test_the_branches_waiting_are_those_in_line_until_granted_or_stopped(rig):
    built = rig.build(cap=1)
    await built.server.call("dev_sandbox_lease")
    await _refused(built.server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    await _refused(built.server.call("dev_sandbox_lease", branch=B3), "cap_reached")
    assert built.leases.waiting() == {B2, B3}
    await built.leases.reclaim(B3, "its branch stopped")
    await built.server.call("dev_sandbox_release")
    assert built.leases.waiting() == {B2}
    await built.server.call("dev_sandbox_lease", branch=B2)
    assert built.leases.waiting() == frozenset()


async def test_a_branch_whose_held_slot_lapsed_is_no_longer_waiting(rig):
    built = rig.build(cap=1)
    await built.server.call("dev_sandbox_lease")
    await _refused(built.server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    await built.server.call("dev_sandbox_release")
    assert built.leases.waiting() == {B2}
    rig.clock.now += LIMITS.hold_s + 1
    assert built.leases.waiting() == frozenset()


async def test_a_branch_the_toolbox_has_no_cards_for_is_put_in_line(rig):
    server = rig.build(cap=2).server
    rig.toolbox.refusal = SandboxUnavailable("no card is free")
    assert "1st in line" in await _refused(server.call("dev_sandbox_lease"), "cards_busy")
    assert "2nd in line" in await _refused(server.call("dev_sandbox_lease", branch=B2), "cards_busy")
    rig.toolbox.refusal = None
    await server.call("dev_sandbox_lease")
    assert rig.toolbox.leased == [(B1, 1)]


def _free(toolbox: _Toolbox, free: int, refusal: Exception | None = None):
    """Lease at most ``free`` cards; more is refused with ``refusal`` (no card free, by default)."""
    asked: list[int] = []
    lease = _Toolbox.lease_branch_sandbox.__get__(toolbox)

    async def lease_free(branch_id, cards, **kwargs):
        asked.append(cards)
        if cards > free:
            raise refusal or SandboxUnavailable(f"{cards} cards are not free")
        return await lease(branch_id, cards, **kwargs)

    toolbox.lease_branch_sandbox = lease_free
    return asked


async def test_asking_for_more_cards_than_are_free_gets_those_that_are(rig):
    server = rig.build().server
    asked = _free(rig.toolbox, 2)
    granted = await server.call("dev_sandbox_lease", cards=4, term="long")
    assert asked == [4, 3, 2]
    assert rig.toolbox.leased == [(B1, 2)]
    assert granted["cards"] == 2 and granted["asked"] == 4
    assert "2 of the 4 card(s) asked for" in rig.logs.entries[-1].content


async def test_free_cards_are_all_given(rig):
    server = rig.build().server
    asked = _free(rig.toolbox, 8)
    granted = await server.call("dev_sandbox_lease", cards=8)
    assert asked == [8] and granted["cards"] == granted["asked"] == 8


async def test_a_partial_grant_is_at_most_four_cards(rig):
    server = rig.build().server
    asked = _free(rig.toolbox, 6)
    granted = await server.call("dev_sandbox_lease", cards=8)
    assert asked == [8, 4] and granted["cards"] == 4


async def test_a_lease_that_would_leave_no_test_its_cards_takes_fewer(rig):
    server = rig.build().server
    _free(rig.toolbox, 3, RequestRejected("too few cards left", "lease_leaves_no_measurement"))
    assert (await server.call("dev_sandbox_lease", cards=4))["cards"] == 3


async def test_no_card_free_is_still_refused_and_put_in_line(rig):
    server = rig.build().server
    asked = _free(rig.toolbox, 0)
    assert "1st in line" in await _refused(server.call("dev_sandbox_lease", cards=3), "cards_busy")
    assert asked == [3, 2, 1] and rig.toolbox.leased == []


async def test_a_toolbox_taking_one_card_count_only_is_refused_as_before(rig):
    # The hosted backend leases the session's TP and refuses any other count.
    server = rig.build().server
    asked = []

    async def tp_only(branch_id, cards, **kwargs):
        asked.append(cards)
        if cards != 4:
            raise RequestRejected("a dev sandbox has the session's 4 cards", "invalid_request")
        raise SandboxUnavailable("the grant has no room")

    rig.toolbox.lease_branch_sandbox = tp_only
    await _refused(server.call("dev_sandbox_lease", cards=4), "cards_busy")
    assert asked == [4, 3]


async def test_the_lease_tool_tells_a_queued_branch_to_keep_working_and_ask_again(rig):
    server = rig.build(cap=1).server
    await server.call("dev_sandbox_lease")
    refusal = await _refused(server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    assert "keep working" in refusal and "dev_sandbox_lease again" in refusal


async def test_the_toolboxs_refusal_reaches_the_specialist_and_frees_the_slot(rig):
    server = rig.build(cap=1).server
    rig.toolbox.refusal = RequestRejected("too few cards", "lease_leaves_no_measurement")
    await _refused(server.call("dev_sandbox_lease"), "lease_leaves_no_measurement")
    rig.toolbox.refusal = None
    await server.call("dev_sandbox_lease", branch=B2)
    assert rig.toolbox.leased == [(B2, 1)]


@pytest.mark.parametrize("limits", [LIMITS, SHARED])
async def test_a_lease_asks_the_toolbox_not_to_wait_and_is_refused_when_no_card_is_free(rig, limits):
    server = rig.build(limits=limits).server
    waits = []

    async def busy(branch_id, cards, *, wait_sec=None, charge=None, lifetime_sec=None):
        waits.append(wait_sec)
        raise SandboxUnavailable("no card is free")

    rig.toolbox.lease_branch_sandbox = busy
    await _refused(server.call("dev_sandbox_lease"), "cards_busy")
    assert waits == [0] and not rig.toolbox.charges
    rig.toolbox.lease_branch_sandbox = _Toolbox.lease_branch_sandbox.__get__(rig.toolbox)
    await server.call("dev_sandbox_lease")


def test_the_dev_sandbox_ports_are_the_range_the_measurement_keeps_free():
    assert DevLimits().port == DEV_SANDBOX_PORTS.start


async def test_a_released_branch_cools_down_before_it_leases_again(rig):
    server = rig.build().server
    await server.call("dev_sandbox_lease")
    rig.clock.now += 2 * MINUTE
    released = await server.call("dev_sandbox_release")
    assert released["seconds"] == 2 * MINUTE
    assert rig.toolbox.released == ["lease-1"] and rig.sandboxes[B1].stopped
    rig.clock.now += 9 * MINUTE
    await _refused(server.call("dev_sandbox_lease"), "cooldown")
    rig.clock.now += MINUTE
    await server.call("dev_sandbox_lease")
    assert len(rig.toolbox.leased) == 2


async def test_the_runtime_takes_back_an_expired_lease_and_says_why(rig):
    built = rig.build()
    await built.server.call("dev_sandbox_lease", minutes=10)
    rig.clock.now += 9 * MINUTE
    await built.server.call("dev_sandbox_run", command="true")
    await built.leases.sweep()
    assert rig.toolbox.released == []
    rig.clock.now += MINUTE
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"] and rig.sandboxes[B1].stopped
    assert "expired" in rig.logs.entries[-1].content and rig.logs.entries[-1].content.startswith(NOTICE)
    refused = await _refused(built.server.call("dev_sandbox_run", command="true"), "no_lease")
    assert "expired" in refused


async def test_a_sweep_skips_a_lease_released_while_it_ended_another(tmp_path):
    stopping, stop = asyncio.Event(), asyncio.Event()

    class _SlowStop(_Sandbox):
        async def stop(self) -> None:
            stopping.set()
            await stop.wait()
            await super().stop()

    clock, toolbox = _Clock(), _Toolbox(tmp_path / "leases")
    leases = DevLeases(
        toolbox, lambda _b, lease: _SlowStop(lease), lambda _b: _Logs(), limits=replace(LIMITS, cap=2), clock=clock
    )
    await leases.lease(B1, 1, 30)
    await leases.lease(B2, 1, 30)
    clock.now += 31 * MINUTE
    sweep = asyncio.create_task(leases.sweep())
    await stopping.wait()
    released = asyncio.create_task(leases.release(B2))
    stop.set()
    await asyncio.gather(sweep, released)

    assert sorted(toolbox.released) == ["lease-1", "lease-2"]


async def test_the_runtime_takes_back_an_idle_lease(rig):
    built = rig.build()
    await built.server.call("dev_sandbox_lease")
    rig.clock.now += LIMITS.idle_s
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"]


async def test_a_lease_running_a_process_is_idle_only_later(rig):
    built = rig.build()
    await built.server.call("dev_sandbox_lease")
    await built.server.call("dev_sandbox_start", command="python -m sglang.launch_server")
    rig.clock.now += LIMITS.idle_s
    await built.leases.sweep()
    assert rig.toolbox.released == []
    rig.clock.now += LIMITS.idle_running_s - LIMITS.idle_s
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"]
    assert rig.sandboxes[B1].processes[0].returncode is not None


async def test_the_runtime_takes_back_a_lease_once_tests_queued_long_enough(rig):
    built = rig.build()
    await built.server.call("dev_sandbox_lease")
    rig.toolbox.queued = 1
    await built.leases.sweep()
    rig.clock.now += 4 * MINUTE
    await built.server.call("dev_sandbox_run", command="true")
    await built.leases.sweep()
    assert rig.toolbox.released == []
    rig.toolbox.queued = 0
    await built.leases.sweep()
    rig.toolbox.queued = 1
    rig.clock.now += MINUTE
    await built.leases.sweep()
    assert rig.toolbox.released == [], "the queue emptied in between, so the wait starts again"
    rig.clock.now += 5 * MINUTE
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"]
    refused = await _refused(built.server.call("dev_sandbox_read", process=1), "no_lease")
    assert "tests" in refused


@pytest.mark.parametrize("minutes", [2, 12, 600])
async def test_shared_forge_renews_while_running_but_never_past_its_original_deadline(rig, minutes):
    built = rig.build(limits=SHARED)
    granted = await built.server.call("dev_sandbox_lease", term="long", minutes=minutes)
    lifetime = min(minutes * MINUTE, SHARED.long_max_s)
    assert granted["interruptible"] and "renew automatically" in granted["notice"]
    assert "interruptible" in built.server.schemas["dev_sandbox_lease"]["properties"]["term"]["description"]
    assert granted["expires_in_s"] == min(lifetime, 5 * MINUTE)
    assert granted["max_lifetime_s"] == lifetime
    assert "(long)" in rig.logs.entries[-1].content
    await built.server.call("dev_sandbox_start", command="forge-loop")
    await built.leases.reclaim_unless_busy(B1, "its specialist's run ended")
    end = rig.clock.now + lifetime
    while rig.clock.now < end - 1:
        rig.clock.now = min(end - 1, rig.clock.now + SHARED.shared_slice_s)
        await built.leases.sweep()
        assert built.leases.busy(B1) and not rig.toolbox.released
    rig.clock.now = end
    await built.leases.sweep()
    assert rig.toolbox.waits == [0] and rig.toolbox.released == ["lease-1"]
    assert rig.sandboxes[B1].stopped


@pytest.mark.parametrize("term", ["short", "long"])
async def test_neither_a_running_short_lease_nor_an_idle_long_lease_renews(rig, term):
    built = rig.build(limits=SHARED)
    granted = await built.server.call("dev_sandbox_lease", term=term)
    assert granted["expires_in_s"] == SHARED.shared_slice_s
    if term == "short":
        assert granted["max_lifetime_s"] == SHARED.shared_slice_s
        await built.server.call("dev_sandbox_start", command="bench")
    rig.clock.now += SHARED.shared_slice_s
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"]


@pytest.mark.parametrize("term", ["short", "long"])
async def test_a_queued_test_reclaims_an_idle_shared_card_on_the_first_poll(rig, term):
    built = rig.build(limits=SHARED)
    await built.server.call("dev_sandbox_lease", term=term)
    rig.toolbox.queued = 1
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"]


async def test_a_queued_test_interrupts_long_work_and_takes_the_card_as_soon_as_it_finishes(rig):
    built = rig.build(limits=SHARED)
    await built.server.call("dev_sandbox_lease", term="long")
    await built.server.call("dev_sandbox_start", command="forge-loop")
    rig.toolbox.queued = 1
    await _refused(built.server.call("dev_sandbox_start", command="another"), "tests_waiting")
    await _refused(built.server.call("dev_sandbox_run", command="bench"), "tests_waiting")
    await built.leases.sweep()
    assert len([entry for entry in rig.logs.entries if "yield" in entry.content]) == 1
    read = await built.server.call("dev_sandbox_read", process=1)
    assert read["running"] and "dev_sandbox_release" in read["notice"]
    assert not rig.toolbox.released and not rig.sandboxes[B1].runs
    (process,) = rig.sandboxes[B1].processes
    process.code = 0
    rig.clock.now += SHARED.poll_s
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"]


@pytest.mark.parametrize("term", ["short", "long"])
async def test_a_queued_test_forces_shutdown_within_the_grace_including_detection_and_sigterm(rig, term):
    built = rig.build(limits=SHARED)
    await built.server.call("dev_sandbox_lease", term=term)
    await built.server.call("dev_sandbox_start", command="bench")
    rig.toolbox.queued = 1
    rig.clock.now += SHARED.poll_s
    await built.leases.sweep()
    assert not rig.toolbox.released
    rig.clock.now += MINUTE - GRACE_SECONDS - SHARED.poll_s
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"] and rig.sandboxes[B1].stopped
    refused = await _refused(built.server.call("dev_sandbox_read", process=1), "no_lease")
    assert "test was waiting" in refused


async def test_waiting_measurement_prevents_renewal_even_before_the_grace_ends(rig):
    built = rig.build(limits=SHARED)
    await built.server.call("dev_sandbox_lease", term="long")
    await built.server.call("dev_sandbox_start", command="forge-loop")
    rig.clock.now += SHARED.shared_slice_s - 1
    rig.toolbox.queued = 1
    await built.leases.sweep()
    assert not rig.toolbox.released
    rig.clock.now += 1
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"]


async def test_a_cancelled_measurement_no_longer_prevents_a_shared_renewal(rig):
    built = rig.build(limits=SHARED)
    await built.server.call("dev_sandbox_lease", term="long")
    await built.server.call("dev_sandbox_start", command="forge-loop")
    rig.clock.now += SHARED.shared_slice_s - 1
    rig.toolbox.queued = 1
    await built.leases.sweep()
    rig.toolbox.queued = 0
    rig.clock.now += 1
    await built.leases.sweep()
    assert "notice" not in await built.server.call("dev_sandbox_read", process=1)
    assert built.leases.busy(B1)


async def test_a_command_cannot_revive_an_expired_shared_lease_between_polls(rig):
    built = rig.build(limits=SHARED)
    await built.server.call("dev_sandbox_lease", term="long", minutes=1)
    rig.clock.now += MINUTE
    await _refused(built.server.call("dev_sandbox_start", command="forge-loop"), "no_lease")
    assert rig.toolbox.released == ["lease-1"] and not rig.sandboxes[B1].processes


async def test_a_shared_command_cannot_launch_after_handback(rig):
    built = rig.build(limits=SHARED)
    await built.server.call("dev_sandbox_lease", term="long")
    sandbox = rig.sandboxes[B1]
    checking, ready = asyncio.Event(), asyncio.Event()
    start = sandbox.start

    async def slow(*args):
        checking.set()
        await ready.wait()
        return await start(*args)

    sandbox.start = slow
    launching = asyncio.create_task(built.server.call("dev_sandbox_start", command="forge-loop"))
    await checking.wait()
    rig.toolbox.queued = 1
    await built.leases.sweep()
    ready.set()
    await _refused(launching, "no_lease")
    assert rig.toolbox.released == ["lease-1"] and not sandbox.processes


async def test_a_long_lease_lasts_up_to_six_hours(rig):
    server = rig.build().server
    granted = await server.call("dev_sandbox_lease", term="long", minutes=10 * 60)
    assert granted["expires_in_s"] == LIMITS.long_max_s == 6 * 60 * MINUTE
    assert "interruptible" not in granted and "max_lifetime_s" not in granted
    assert "interruptible" not in server.schemas["dev_sandbox_lease"]["properties"]["term"]["description"]


async def test_a_long_lease_running_a_process_outlasts_queued_tests_and_quiet_calls(rig):
    built = rig.build()
    await built.server.call("dev_sandbox_lease", term="long", minutes=6 * 60)
    await built.server.call("dev_sandbox_start", command="forge-fuse --trace t.json")
    rig.toolbox.queued = 1
    await built.leases.sweep()
    rig.clock.now += 3 * 60 * MINUTE
    await built.leases.sweep()
    assert rig.toolbox.released == [], "a long lease with its process running stays while tests queue and it is quiet"
    rig.sandboxes[B1].processes[0].code = 0
    rig.clock.now += LIMITS.idle_s
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"], "with nothing left running it is idle and taken back"


async def test_a_long_lease_still_ends_when_it_expires(rig):
    built = rig.build()
    await built.server.call("dev_sandbox_lease", term="long", minutes=60)
    await built.server.call("dev_sandbox_start", command="forge-loop")
    rig.clock.now += 60 * MINUTE
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"]


async def test_a_lease_term_is_short_or_long(rig):
    server = rig.build().server
    with pytest.raises(Exception, match="term"):
        await server.call("dev_sandbox_lease", term="forever")


async def test_the_llm_spend_forge_ledgers_under_a_lease_is_the_branchs_once_it_ends(rig):
    built = rig.build()
    granted = await built.server.call("dev_sandbox_lease", term="long", minutes=60)
    root = Path(granted["root"])
    for run, cost in (("fuse-1", 1.25), ("loop-2/nested", 0.5)):
        (root / run).mkdir(parents=True)
        ledger = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 7, "total_cost_usd": cost}
        (root / run / "llm_usage.json").write_text(json.dumps(ledger))
    await built.server.call("dev_sandbox_release")
    (usage,) = rig.logs.usage
    assert (usage.branch, usage.source, usage.cost_usd) == (B1, UsageSource.SPECIALIST, 1.75)
    assert (usage.tokens.input, usage.tokens.output, usage.tokens.cache_read) == (200, 40, 14)
    assert usage.launch == "forge:lease-1"


async def test_a_running_lease_charges_its_forge_spend_as_it_grows_and_counts_each_dollar_once(rig):
    built = rig.build()
    granted = await built.server.call("dev_sandbox_lease", term="long", minutes=6 * 60)
    ledger = Path(granted["root"]) / "fuse" / "llm_usage.json"
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"input_tokens": 100, "total_cost_usd": 1.0}))
    rig.clock.now += LIMITS.spend_s
    await built.leases.sweep()
    assert [usage.cost_usd for usage in rig.logs.usage] == [1.0], "the budget sees the spend within one sweep"
    rig.clock.now += 1
    await built.leases.sweep()
    assert len(rig.logs.usage) == 1, "nothing new, nothing charged"
    ledger.write_text(json.dumps({"input_tokens": 300, "total_cost_usd": 2.5}))
    await built.server.call("dev_sandbox_release")
    assert [usage.cost_usd for usage in rig.logs.usage] == [1.0, 1.5]
    assert [usage.tokens.input for usage in rig.logs.usage] == [100, 200]


async def test_a_forge_rerun_that_restarts_its_ledger_charges_its_new_spend_and_keeps_the_old(rig):
    built = rig.build()
    granted = await built.server.call("dev_sandbox_lease", term="long", minutes=6 * 60)
    ledger = Path(granted["root"]) / "ff" / "llm_usage.json"
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"output_tokens": 290, "total_cost_usd": 5.0}))
    rig.clock.now += LIMITS.spend_s
    await built.leases.sweep()
    ledger.write_text(json.dumps({"output_tokens": 30, "total_cost_usd": 0.5}))
    rig.clock.now += LIMITS.spend_s
    await built.leases.sweep()
    ledger.write_text(json.dumps({"output_tokens": 50, "total_cost_usd": 0.75}))
    await built.server.call("dev_sandbox_release")
    assert [usage.cost_usd for usage in rig.logs.usage] == [5.0, 0.5, 0.25]
    assert [usage.tokens.output for usage in rig.logs.usage] == [290, 30, 20]


def test_spend_skips_forge_lane_copies_without_entering_them(tmp_path, monkeypatch):
    experiments = tmp_path / "forge_pa" / "forge_experiments"
    lane = tmp_path / "forge_pa" / "forge-lanes-df56e2d3" / "1" / "forge_experiments"
    for directory in (experiments, lane):
        directory.mkdir(parents=True)
        (directory / "llm_usage.json").write_text(json.dumps({"output_tokens": 40, "total_cost_usd": 2.0}))
    scan, visited = os.scandir, set()

    def check(path):
        visited.add(str(path))
        return scan(path)

    monkeypatch.setattr(os, "scandir", check)
    assert list(forge_spend(tmp_path)) == [experiments / "llm_usage.json"]
    assert str(experiments) in visited
    assert str(lane.parents[1]) not in visited, "Forge may remove this entire tree during the walk"


def test_a_ledger_removed_while_the_spend_is_read_is_skipped(tmp_path, monkeypatch):
    gone = tmp_path / "llm_usage.json"
    gone.touch()
    read = Path.read_text

    def remove_then_read(path, **kwargs):
        if path == gone:
            gone.unlink()
        return read(path, **kwargs)

    monkeypatch.setattr(Path, "read_text", remove_then_read)
    assert forge_spend(tmp_path) == {}
    assert not gone.exists()


async def test_a_lease_whose_tools_kept_no_ledger_records_no_spend(rig):
    built = rig.build()
    await built.server.call("dev_sandbox_lease")
    await built.server.call("dev_sandbox_release")
    assert rig.logs.usage == []


async def test_the_watch_reclaims_without_a_call(rig):
    built = rig.build(limits=replace(LIMITS, poll_s=0.01))
    await built.server.call("dev_sandbox_lease", minutes=1)
    rig.clock.now += MINUTE
    for _ in range(300):
        if rig.toolbox.released:
            break
        await asyncio.sleep(0.01)
    assert rig.toolbox.released == ["lease-1"]


async def test_failed_watch_stops_managed_forge_and_returns_the_only_card(rig, caplog):
    built, _ = await _managed(rig, replace(SHARED, poll_s=0.01))

    async def broken_queue():
        raise RuntimeError("queue unavailable")

    rig.toolbox.queue_state = broken_queue
    for _ in range(300):
        if "dev sandbox watch failed" in caplog.text:
            break
        await asyncio.sleep(0.01)
    assert "queue unavailable" in caplog.text
    assert rig.sandboxes[B1].stopped and not built.leases.busy(B1)
    assert rig.toolbox.released == ["lease-1"]
    assert "watch failed" in await _refused(built.server.call("dev_sandbox_read", process=1), "no_lease")


async def test_run_start_and_read_work_in_the_branchs_own_sandbox(rig):
    server = rig.build(cap=2).server
    await server.call("dev_sandbox_lease")
    ran = await server.call("dev_sandbox_run", command="python bench.py", timeout_s=600, lines=5)
    command, cwd, env, timeout = rig.sandboxes[B1].runs[0]
    assert (command, cwd, timeout) == ("python bench.py", rig.toolbox.root / "lease-1", LIMITS.run_s)
    assert {name: env[name] for name in CACHE_DIRS} == {
        name: str(rig.toolbox.root / "lease-1" / "host-cache" / sub) for name, sub in CACHE_DIRS.items()
    }
    assert ran == {"returncode": 3, "output": "\n".join(f"line {n}" for n in range(495, 500))}

    started = await server.call("dev_sandbox_start", command="serve", cwd="/abs/dir")
    process = rig.sandboxes[B1].processes[0]
    assert started == {"process": 1} and rig.sandboxes[B1].processes[0].command == "serve"

    async def fired_up():
        await asyncio.sleep(0.05)
        process.text = "loading\nThe server is fired up and ready to roll!\n"

    task = asyncio.create_task(fired_up())
    read = await server.call("dev_sandbox_read", process=1, wait_s=5, until="fired up")
    await task
    assert read["running"] and read["matched"] and read["returncode"] is None
    process.code = 0
    read = await server.call("dev_sandbox_read", process=1, wait_s=5)
    assert not read["running"] and read["returncode"] == 0 and not read["matched"]
    await _refused(server.call("dev_sandbox_run", branch=B2, command="pkill -f sglang"), "no_lease")
    with pytest.raises(InvalidParamsError):
        await server.call("dev_sandbox_read", process=7)
    with pytest.raises(InvalidParamsError):
        await server.call("dev_sandbox_run", command="ls", cwd="relative")


async def test_the_dev_sandbox_writes_only_branch_log_notices(rig):
    server = rig.build().server
    await server.call("dev_sandbox_lease")
    await server.call("dev_sandbox_run", command="true")
    await server.call("dev_sandbox_release")
    assert all(entry.branch == B1 and entry.content.startswith(NOTICE) for entry in rig.logs.entries)
    assert len(rig.logs.entries) == 2


async def test_reclaim_by_the_runtime_releases_and_is_idempotent(rig):
    built = rig.build()
    await built.leases.reclaim(B1, "nothing held")
    await built.server.call("dev_sandbox_lease")
    await built.leases.reclaim(B1, "its specialist's session stopped")
    await built.leases.reclaim(B1, "again")
    assert rig.toolbox.released == ["lease-1"]


async def test_a_run_end_keeps_a_long_lease_running_a_process_until_its_own_rules_end_it(rig):
    built = rig.build()
    granted = await built.server.call("dev_sandbox_lease", term="long", minutes=6 * 60)
    await built.server.call("dev_sandbox_start", command="forge-loop")
    await built.leases.reclaim_unless_busy(B1, "its specialist's run ended")
    await built.leases.reclaim_unless_busy(B1, "its specialist was stopped")
    assert rig.toolbox.released == [] and not rig.sandboxes[B1].stopped and built.leases.busy(B1)
    (kept,) = [entry.content for entry in rig.logs.entries if "kept" in entry.content]
    assert "its specialist's run ended" in kept and "process 1" in kept and "dev_sandbox_read" in kept

    ledger = Path(granted["root"]) / "loop" / "llm_usage.json"
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"input_tokens": 100, "total_cost_usd": 1.0}))
    rig.clock.now += LIMITS.spend_s
    await built.leases.sweep()
    assert [usage.cost_usd for usage in rig.logs.usage] == [1.0], "the kept lease's Forge spend is still charged"

    rig.sandboxes[B1].processes[0].code = 0
    assert not built.leases.busy(B1)
    rig.clock.now += LIMITS.idle_s
    await built.leases.sweep()
    assert rig.toolbox.released == ["lease-1"], "once its process ended it sat idle and is taken back"


async def test_a_run_end_takes_back_a_short_lease_and_a_long_one_with_nothing_running(rig):
    built = rig.build(cap=2)
    await built.server.call("dev_sandbox_lease", branch=B1)
    await built.server.call("dev_sandbox_start", branch=B1, command="python -m sglang.launch_server")
    await built.server.call("dev_sandbox_lease", branch=B2, term="long", minutes=60)
    assert not built.leases.busy(B1) and not built.leases.busy(B2)
    await built.leases.reclaim_unless_busy(B1, "its specialist's run ended")
    await built.leases.reclaim_unless_busy(B2, "its specialist's run ended")
    assert rig.toolbox.released == ["lease-1", "lease-2"] and rig.sandboxes[B1].stopped


async def test_a_branch_stop_takes_back_a_long_lease_while_its_process_runs(rig):
    built = rig.build()
    await built.server.call("dev_sandbox_lease", term="long", minutes=6 * 60)
    await built.server.call("dev_sandbox_start", command="forge-loop")
    await built.leases.reclaim(B1, "its branch stopped")
    assert rig.toolbox.released == ["lease-1"] and rig.sandboxes[B1].stopped


def test_the_role_prompt_is_unchanged_without_dev_leases():
    default = role_prompt(WORKLOAD)
    assert role_prompt(WORKLOAD, dev_leases=0) == default
    assert "You have no GPU of your own" in default and "dev_sandbox" not in default


def test_the_role_prompt_teaches_the_dev_sandbox_when_the_session_has_one():
    role = role_prompt(WORKLOAD, dev_leases=1)
    assert "You have no GPU of your own" not in role
    for said in ("dev_sandbox_lease", "never enter the gate", "dev_sandbox_release", "HIP_VISIBLE_DEVICES"):
        assert said in role
    for said in ("term=long", "forge-fuse", "forge-loop", "git worktree add", "git apply"):
        assert said in role, "a session with dev sandboxes teaches Forge on a long lease"


# -- the real sandbox against a real worktree ---------------------------------------------------------------------


@pytest.fixture
def _local_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "local-tmp"))
    (tmp_path / "local-tmp").mkdir()


# What a JIT or cache writes when its directory variable is unset: beside the package it compiles for.
CACHE_WRITER = """
import os, vllm
package = os.path.dirname(vllm.__file__)
for name in ("TRITON_CACHE_DIR", "AITER_JIT_DIR", "TORCH_EXTENSIONS_DIR"):
    where = os.environ.get(name) or os.path.join(package, name.lower())
    os.makedirs(os.path.join(where, "build"), exist_ok=True)
    with open(os.path.join(where, "build", "module.cpp"), "w") as out:
        out.write("generated")
print("imported", vllm.__file__)
"""


def _worktree(tmp_path, monkeypatch):
    """A worktree of an installed vllm whose ``__init__`` the branch changed."""
    package = tmp_path / "site-packages" / "vllm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_bytes(b"")
    installed = PackageBase("vllm", package, None, None)
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: installed)
    base = SourceBase(tmp_path / "source")
    base.build(["vllm"])
    worktree = base.worktree(B1, tmp_path / "worktrees" / B1)
    (worktree.path / "vllm" / "__init__.py").write_text("CHANGED = True\n")
    return worktree


async def test_a_sandbox_run_leaves_the_worktrees_diff_unchanged(tmp_path, _local_temp, monkeypatch):
    monkeypatch.setattr(dev_sandbox, "framework_protection", FrameworkProtection)
    worktree = _worktree(tmp_path, monkeypatch)
    before = worktree.diff("vllm")
    script = tmp_path / "writer.py"
    script.write_text(CACHE_WRITER)

    sandboxes = local_dev_sandboxes(lambda branch: worktree, processes=None, limits=LIMITS, choose=lambda: UNCONFINED)
    leases = DevLeases(_Toolbox(tmp_path / "leases"), sandboxes, lambda _branch: _Logs(), limits=replace(LIMITS, cap=1))
    await leases.lease(B1, 1, 5)
    ran = await leases.run(B1, f"python {script}", None, 30)
    await leases.release(B1)

    assert ran.returncode == 0, ran.output
    assert f"imported {worktree.path / 'vllm' / '__init__.py'}" in ran.output
    assert worktree.diff("vllm") == before
    local = sandboxes(B1, BranchLease("lease-1", B1, (0,), tmp_path / "leases" / "lease-1", {}, 0))
    assert (local.cache_root / "aiter-jit" / "build" / "module.cpp").exists()
    assert not (tmp_path / "leases" / "lease-1" / "cache").exists(), "JIT caches stay off the session's shared storage"


async def test_a_host_whose_frameworks_cannot_be_protected_refuses_dev_commands(tmp_path, _local_temp, monkeypatch):
    guard = FrameworkGuard((GuardedPackage("vllm", _worktree(tmp_path, monkeypatch).path / "missing"),))
    monkeypatch.setattr(dev_sandbox, "framework_protection", lambda: FrameworkProtection(guard=guard))
    sandboxes = local_dev_sandboxes(
        lambda branch: _worktree(tmp_path / "other", monkeypatch),
        processes=None,
        limits=LIMITS,
        choose=lambda: UNCONFINED,
    )
    leases = DevLeases(_Toolbox(tmp_path / "leases"), sandboxes, lambda _branch: _Logs(), limits=replace(LIMITS, cap=1))
    await leases.lease(B1, 1, 5)
    try:
        why = await _refused(leases.run(B1, f"touch {tmp_path}/ran", None, 30), "frameworks_unguarded")
        await _refused(leases.start(B1, f"touch {tmp_path}/ran", None), "frameworks_unguarded")
    finally:
        await leases.release(B1)
    assert "cannot be copied" in why and not (tmp_path / "ran").exists()


async def test_a_lease_asks_the_toolbox_for_its_term_and_a_shorter_lived_sandbox_bounds_it(rig):
    server = rig.build(cap=2).server
    await server.call("dev_sandbox_lease", minutes=10)
    await server.call("dev_sandbox_lease", branch=B2, minutes=600, term="long")
    assert rig.toolbox.lifetimes == [10 * MINUTE, LIMITS.long_max_s]

    leases = DevLeases(
        rig.toolbox,
        lambda branch, lease: _Sandbox(lease, lifetime_s=20 * MINUTE),
        lambda _: rig.logs,
        limits=replace(LIMITS, cap=1),
        clock=rig.clock,
    )
    granted = await leases.lease("s3", 1, 600, LeaseTerm.LONG)
    assert granted.expires_in_s == 20 * MINUTE


async def test_a_lease_whose_sandbox_is_slow_answers_starting_and_refuses_commands_until_it_is_up(rig):
    server = rig.build(limits=replace(LIMITS, lease_wait_s=0.05)).server
    up = asyncio.Event()
    leasing = rig.toolbox.lease_branch_sandbox

    async def slow(*args, **kwargs):
        await up.wait()
        return await leasing(*args, **kwargs)

    rig.toolbox.lease_branch_sandbox = slow
    assert await server.call("dev_sandbox_lease") == {"state": "starting", "detail": ANY}
    await _refused(server.call("dev_sandbox_run", command="true"), "lease_not_ready")
    assert (await server.call("dev_sandbox_lease"))["state"] == "starting"
    up.set()
    granted = await server.call("dev_sandbox_lease")
    assert granted["lease_id"] == "lease-1" and rig.toolbox.leased == [(B1, 1)]
    assert (await server.call("dev_sandbox_run", command="true"))["returncode"] == 3


async def test_a_starting_lease_the_runtime_takes_back_is_abandoned_and_frees_its_slot(rig):
    built = rig.build(limits=replace(LIMITS, lease_wait_s=0.05))
    never = asyncio.Event()

    async def hung(*args, **kwargs):
        await never.wait()

    rig.toolbox.lease_branch_sandbox = hung
    assert (await built.server.call("dev_sandbox_lease"))["state"] == "starting"
    await built.leases.reclaim(B1, "the branch stopped")

    rig.toolbox.lease_branch_sandbox = _Toolbox.lease_branch_sandbox.__get__(rig.toolbox)
    assert (await built.server.call("dev_sandbox_lease", branch=B2))["lease_id"] == "lease-1"


async def _granted_after_starting(rig, built) -> None:
    up = asyncio.Event()
    leasing = rig.toolbox.lease_branch_sandbox

    async def slow(*args, **kwargs):
        await up.wait()
        return await leasing(*args, **kwargs)

    rig.toolbox.lease_branch_sandbox = slow
    assert (await built.server.call("dev_sandbox_lease", term="long", minutes=6 * 60))["state"] == "starting"
    up.set()
    await asyncio.sleep(0.01)


async def test_a_run_end_keeps_a_busy_long_lease_granted_after_it_answered_starting(rig):
    built = rig.build(limits=replace(LIMITS, lease_wait_s=0.05))
    await _granted_after_starting(rig, built)
    await built.server.call("dev_sandbox_start", command="forge-loop")
    await built.leases.reclaim_unless_busy(B1, "its specialist's run ended")
    assert rig.toolbox.released == [] and not rig.sandboxes[B1].stopped and built.leases.busy(B1)


async def test_a_lease_granted_after_it_answered_starting_and_released_is_not_granted_again(rig):
    built = rig.build(limits=replace(LIMITS, lease_wait_s=0.05, cooldown_s=0))
    await _granted_after_starting(rig, built)
    await built.server.call("dev_sandbox_release")
    assert (await built.server.call("dev_sandbox_lease"))["lease_id"] == "lease-2"


def _slow_toolbox(rig) -> asyncio.Event:
    """Hold every lease until the event is set."""
    up = asyncio.Event()
    leasing = rig.toolbox.lease_branch_sandbox

    async def slow(*args, **kwargs):
        await up.wait()
        return await leasing(*args, **kwargs)

    rig.toolbox.lease_branch_sandbox = slow
    return up


async def _second_in_line_then_held(built) -> None:
    await built.server.call("dev_sandbox_lease")
    await _refused(built.server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    await built.server.call("dev_sandbox_release")


async def test_a_branch_granted_after_it_answered_starting_is_no_longer_waiting_without_asking_again(rig):
    built = rig.build(cap=1, limits=replace(LIMITS, lease_wait_s=0.05))
    await _second_in_line_then_held(built)
    up = _slow_toolbox(rig)
    assert (await built.server.call("dev_sandbox_lease", branch=B2))["state"] == "starting"
    up.set()
    await asyncio.sleep(0.01)
    await built.server.call("dev_sandbox_run", branch=B2, command="true")
    assert built.leases.waiting() == frozenset()


async def test_a_branch_whose_start_was_abandoned_is_held_its_slot_again_and_leaves_the_line_once_it_lapses(rig):
    built = rig.build(cap=1, limits=replace(LIMITS, lease_wait_s=0.05))
    await _second_in_line_then_held(built)
    _slow_toolbox(rig)
    assert (await built.server.call("dev_sandbox_lease", branch=B2))["state"] == "starting"
    await built.leases.reclaim_unless_busy(B2, "its specialist's run ended")
    assert built.leases.waiting() == {B2}
    rig.clock.now += LIMITS.hold_s + 1
    assert built.leases.waiting() == frozenset()


async def test_a_slot_an_abandoned_start_frees_is_held_for_the_first_in_line(rig):
    built = rig.build(cap=1, limits=replace(LIMITS, lease_wait_s=0.05))
    _slow_toolbox(rig)
    assert (await built.server.call("dev_sandbox_lease"))["state"] == "starting"
    await _refused(built.server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    await built.leases.reclaim_unless_busy(B1, "its specialist's run ended")
    assert any(entry.branch == B2 and "held for you" in entry.content for entry in rig.logs.entries)


async def test_a_slot_a_start_cancelled_before_it_ran_frees_is_held_for_the_first_in_line(rig):
    built = rig.build(cap=1)
    await built.server.call("dev_sandbox_lease")
    await _refused(built.server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    await built.server.call("dev_sandbox_release")
    leasing = asyncio.create_task(built.server.call("dev_sandbox_lease", branch=B2))
    # One step runs the call up to its wait, leaving the start it made scheduled but not yet run.
    await asyncio.sleep(0)
    await built.leases.reclaim(B2, "its branch stopped")
    await asyncio.gather(leasing, return_exceptions=True)
    await built.server.call("dev_sandbox_lease", branch=B3)
    assert rig.toolbox.leased == [(B1, 1), (B3, 1)]


async def test_a_slot_a_start_that_failed_after_it_answered_starting_frees_is_held_for_the_first_in_line(rig):
    built = rig.build(cap=1, limits=replace(LIMITS, lease_wait_s=0.05))
    up = _slow_toolbox(rig)
    assert (await built.server.call("dev_sandbox_lease"))["state"] == "starting"
    await _refused(built.server.call("dev_sandbox_lease", branch=B2), "cap_reached")
    rig.toolbox.refusal = RequestRejected("bad_request", "no such image")
    up.set()
    await asyncio.sleep(0.01)
    assert any(entry.branch == B2 and "held for you" in entry.content for entry in rig.logs.entries)


class _HostedToolbox(_Toolbox):
    """Leases the ``dev`` sandbox of the hosted backend, a sandbox whose commands run on this host."""

    async def lease_branch_sandbox(self, branch_id, cards, *, wait_sec=None, charge=None, lifetime_sec=None):
        self.leased.append((branch_id, cards))
        return HostedBranchLease(
            "lease-1", branch_id, (0,), Path("/app/work"), {}, 7, "dev-1", 3600, SubprocessSandbox()
        )


async def test_a_hosted_lease_runs_in_its_sandbox_rooted_below_the_branch_importing_the_worktree(tmp_path, monkeypatch):
    worktree = _worktree(tmp_path, monkeypatch)
    before = worktree.diff("vllm")
    script = tmp_path / "writer.py"
    script.write_text(CACHE_WRITER)
    sandboxes = hosted_dev_sandboxes(lambda branch: worktree, lambda branch: tmp_path / "branches" / branch)
    leases = DevLeases(_HostedToolbox(tmp_path), sandboxes, lambda _branch: _Logs(), limits=replace(LIMITS, cap=1))

    granted = await leases.lease(B1, 1, 5)
    ran = await leases.run(B1, f"python {script}", None, 30)
    await leases.release(B1)

    root = tmp_path / "branches" / B1 / "dev" / "lease-1"
    assert granted.root == str(root) and ran.returncode == 0, ran.output
    assert f"imported {worktree.path / 'vllm' / '__init__.py'}" in ran.output
    assert worktree.diff("vllm") == before
    assert (root / "cache" / "aiter-jit" / "build" / "module.cpp").exists()


def test_a_hosted_sandbox_needs_a_hosted_lease(tmp_path):
    sandboxes = hosted_dev_sandboxes(lambda branch: None, lambda branch: tmp_path)
    with pytest.raises(TypeError, match="no hosted sandbox"):
        sandboxes(B1, BranchLease("lease-1", B1, (0,), tmp_path, {}, 7))


# -- the specialist's session gives its lease back ---------------------------------------------------------------

ROOT = Recipe(
    "rocm/vllm@sha256:" + "c" * 64,
    LaunchConfig(server_args="--max-num-seqs 128"),
    components=(ComponentPatches("vllm", "https://github.com/vllm-project/vllm", "1" * 40),),
)


class _Held:
    def __init__(self) -> None:
        self.reclaimed: list[tuple[str, str]] = []

    def busy(self, branch: str) -> bool:
        return False

    async def reclaim(self, branch: str, reason: str) -> None:
        self.reclaimed.append(("all", branch))

    async def reclaim_unless_busy(self, branch: str, reason: str) -> None:
        self.reclaimed.append(("unless busy", branch))


class _CrashingRunner:
    async def launch(self, spec):
        raise SessionCrashed("the CLI could not start")


class _Tokens:
    def issue(self, branch):
        from hyperloom.contracts.toolbox import SpecialistGrant

        return SpecialistGrant("http://127.0.0.1:9/mcp", "TOKEN", "token")

    def revoke(self, branch):
        pass


@pytest.fixture
async def session_rig(tmp_path):
    built = await branch_rig(tmp_path, ROOT, B1)
    held = _Held()
    setup = AgentSetup(
        command=AgentCommand("claude", "claude"),
        role="role",
        env={},
        runner=_CrashingRunner(),
        tokens=_Tokens(),
        processes=SimpleNamespace(adopt=lambda *args, **kwargs: None, forget=lambda pid: None),
        repo=built.repo,
        dev_leases=held,
    )
    place = BranchPlace(built.base.worktree(B1, tmp_path / "wt"), built.blackboard, tmp_path / "session")
    session = AgentSession(SessionStart(B1, built.root, 1, BranchTask("")), setup, place)
    return SimpleNamespace(session=session, held=held)


async def test_a_crashed_session_gives_back_its_dev_lease_unless_busy(session_rig):
    with pytest.raises(SessionCrashed):
        await session_rig.session.run()
    assert session_rig.held.reclaimed == [("unless busy", B1)]


async def test_a_stopped_session_keeps_a_busy_dev_lease_and_a_released_one_gives_back_every_lease(session_rig):
    await session_rig.session.stop()
    await session_rig.session.release()
    assert session_rig.held.reclaimed == [("unless busy", B1), ("all", B1)]


def test_a_confined_lease_s_commands_start_from_the_lease_s_environment_and_the_forwarded_not_the_app_s(
    tmp_path, monkeypatch
):
    """The image's settings reach a confined command whatever their name, as they reach a test's runner, but not the
    Pod's job topology, XDG directories or git settings; of the app's own environment only its search paths and what
    the sandbox forwards (the LLM gateway's key): neither another credential nor what the app set for itself."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "forwarded-key")
    monkeypatch.setenv("GH_TOKEN", "app-secret")
    monkeypatch.setenv("HYPERLOOM_SET_BY_THE_APP", "1")
    worktree = SimpleNamespace(path=tmp_path / "worktree", linked=(), admin=None, holds=lambda _c: False)
    worktree.path.mkdir()
    isolation = BwrapIsolation(BwrapProbe("/usr/bin/bwrap", (0, 13, 1), ()))
    dropped = {
        "MASTER_ADDR": "10.0.0.2",
        "PET_NNODES": "2",
        "GIT_DIR": "/app/.git",
        "XDG_CONFIG_HOME": "/root/.config",
    }
    lease = BranchLease(
        "lease-1", B1, (0,), tmp_path / "lease-1", {"ROCPROFILER_QUEUE_INTERPOSITION": "0", **dropped}, 0
    )

    sandbox = local_dev_sandboxes(lambda branch: worktree, processes=None, limits=LIMITS, choose=lambda: isolation)(
        B1, lease
    )
    try:
        env = sandbox.env({})
    finally:
        asyncio.run(sandbox.stop())

    assert sandbox.isolation is isolation
    assert env["ROCPROFILER_QUEUE_INTERPOSITION"] == "0"
    assert not set(dropped) & set(env)
    assert env["ANTHROPIC_API_KEY"] == "forwarded-key" and env["PATH"].endswith(os.environ["PATH"])
    assert "GH_TOKEN" not in env and "HYPERLOOM_SET_BY_THE_APP" not in env


def test_where_bubblewrap_sandboxes_an_agent_a_lease_writes_its_root_and_reads_its_worktree_links_and_git(tmp_path):
    asked = []
    isolation = BwrapIsolation(BwrapProbe("/usr/bin/bwrap", (0, 13, 1), ()))
    git_dir = tmp_path / "base" / ".git"
    worktree = SimpleNamespace(
        path=tmp_path / "worktree",
        linked=(tmp_path / "base" / "3rdparty",),
        admin=git_dir / "worktrees" / "worktree",
        holds=lambda _c: False,
    )
    for path in (worktree.path, *worktree.linked, worktree.admin):
        path.mkdir(parents=True)
    sandboxes = local_dev_sandboxes(
        lambda branch: worktree, processes=None, limits=LIMITS, choose=lambda: asked.append(1) or isolation
    )

    made = [sandboxes(B1, BranchLease(f"lease-{n}", B1, (0,), tmp_path / f"lease-{n}", {}, 0)) for n in (1, 2)]
    try:
        assert all(sandbox.isolation is isolation for sandbox in made)
        assert made[0].paths.writable == ()
        assert made[0].paths.readable == (worktree.path, *worktree.linked, git_dir), "git reads the worktree's repo"
        assert made[0].niceness == LIMITS.niceness and made[0].tmp == Path("/tmp")
    finally:
        for sandbox in made:
            asyncio.run(sandbox.stop())
    assert asked == [1], "the session asks once how its leases' sandboxes run"


@pytest.mark.parametrize("framework", ["custom", "vllm"])
def test_a_lease_of_a_worktree_holding_the_operators_checkout_reads_its_paths_and_pins_in_the_worktree(
    tmp_path, monkeypatch, framework
):
    origin, snapshot = tmp_path / "checkout", tmp_path / "MB-toolbox" / "user-tree" / "tree"
    worktree = SimpleNamespace(
        path=tmp_path / "worktree", linked=(), admin=tmp_path / "admin", holds=lambda component: component == framework
    )
    worktree.source_dir = functools.partial(BranchWorktree.source_dir, worktree)
    tree = UserTree(snapshot.parent, origin, "https://example.invalid/t.git", "0" * 40, "0" * 64, (), ())
    monkeypatch.setattr(dev_sandbox, "session_tree", lambda: tree)
    pins = {"PYTHONPATH": f"{origin}/src:/opt/lib", "DATA": f"{snapshot}/data", "STEPS": "4"}
    monkeypatch.setenv(OPERATOR_EXTRA_ENV_VAR, json.dumps(pins))
    for name, value in {"CUSTOM_DIR": str(origin), "FRAMEWORK_REPO_PATH": str(origin)}.items():
        monkeypatch.setenv(name, value)
    isolation = BwrapIsolation(BwrapProbe("/usr/bin/bwrap", (0, 13, 1), ()))
    lease = BranchLease("lease-1", B1, (0,), tmp_path / "lease-1", {"SEED": "1"}, 0)

    sandbox = local_dev_sandboxes(lambda branch: worktree, processes=None, limits=LIMITS, choose=lambda: isolation)(
        B1, lease
    )
    try:
        assert sandbox.base_env is not None and sandbox.lease_env is not None
        if framework == "vllm":
            assert sandbox.lease_env is lease.env and sandbox.base_env["CUSTOM_DIR"] == str(origin)
            return
        moved = {
            "PYTHONPATH": f"{worktree.path}/src:/opt/lib",
            "DATA": f"{worktree.path}/data",
            "STEPS": "4",
            "CUSTOM_DIR": str(worktree.path),
            "FRAMEWORK_REPO_PATH": str(worktree.path),
        }
        assert {name: sandbox.lease_env[name] for name in moved} == moved and sandbox.lease_env["SEED"] == "1"
        assert {name: sandbox.base_env[name] for name in moved} == moved
        assert sandbox.python_path == (worktree.path,), "the worktree's top is the custom tree's source"
    finally:
        asyncio.run(sandbox.stop())
