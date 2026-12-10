# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The bench of an enablement on this machine: the measuring half of a session and one specialist CLI at a time.

It is the smallest session a test can run in. The toolbox's executor is built only together with its queue and
stores, and acceptance, the one path from a recipe to a measurement, reads the parent recipe from the experiment
repository; so the bench keeps a session directory with a blackboard store, a repository and a toolbox, and submits
its tests as the session's own, on the integration branch: the accepted recipe as PRELUDE submits its baseline, a
change to it as the integrator submits a merge. There is no scheduler, roster, branch, rule gate or MCP service.

An install that replaces packages the tests are measured on ends that session: the bench is given the measuring half
of a new one (:data:`Restage`), on the stack this machine runs after the install, and carries its kept changes onto
its root.

A specialist session is one launch of the agent CLI through the AI work socket, in a worktree of the installed
packages with the accepted recipe's patches applied. It is given no card and no tool of the session: the round's test
is what tries its change. What it delivers is the worktree's change, as a patch per component, and the
``specialist_done.json`` it leaves in its workspace.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from hyperloom.common.agentx_early_stop import EarlyStopMode
from hyperloom.contracts.measurement import Purpose, TestKind
from hyperloom.contracts.recipe import ComponentChange, Recipe, RecipeDelta, RecipeError, apply
from hyperloom.measure.compile import (
    COMPONENT_LAYOUTS,
    BlobStore,
    EnvironmentCompiler,
    locate_source,
    root_directory,
)
from hyperloom_common.fs_utils import write_text_nofollow
from hyperloom_common.shared_storage import make_shared_dirs
from hyperloom_multibranch.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.enablement.deliverable import Deliverable, DeliverableError, read_deliverable
from hyperloom_multibranch.enablement.grading import TestRun
from hyperloom_multibranch.enablement.in_place import FileChange, Replaced, change_in_place
from hyperloom_multibranch.scheduling.clock import Clock
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.local_peers import (
    MeasuredSession,
    MeasurementHost,
    measured_session,
    specialist_env,
    specialist_readable,
)
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from hyperloom_multibranch.scheduling.prelude_reader import PreludeReadError, launched_root
from hyperloom_multibranch.scheduling.requests import SessionTests, integration_test_request
from hyperloom_multibranch.scheduling.settings import Workload
from hyperloom_multibranch.specialist.agent_session import (
    DONE_FILE,
    HEARTBEAT_FILE,
    PROMPT_FILE,
    ROLE_FILE,
    SPECIALIST_LOST_AFTER_S,
    AgentCommand,
)
from hyperloom_multibranch.specialist.model_sessions import SESSION_DIR, WORKTREE_DIR
from hyperloom_multibranch.specialist.tools import sync_to_commit
from hyperloom_multibranch.specialist.worktree import (
    BranchWorktree,
    SourceBase,
    component_upstream,
    with_optional_aiter,
)
from hyperloom_multibranch.toolbox.hosted_executor import OUTPUTS_DIR
from inference_suite.contracts import BaseLaunch

log = logging.getLogger(__name__)

#: How long one specialist session may take to write its repair.
AUTHORING_SECONDS = 3600.0
POLL_SECONDS = 5.0
_RUNNING, _EXITED = "running", "exited"
_SHARED_MODE = 0o644
_ROLE = """You repair one model so that it serves, and answers correctly, under one inference framework on AMD GPUs:
{workload}.

Your message is the mandate for the failure the last test hit. How you work here:

- Your working directory is a git worktree of the source the server imports ({components}), with every repair kept
  so far applied. Edit the files there. The difference between the worktree and its head is taken as your patch,
  one per component; write no patch file, and never edit the installed packages. The source roots the mandate
  lists are those installed packages: read them, and make the change in the worktree.
- You have no GPU and start no server. When your session ends, your change is tested on the real server, and the
  next session is told what that test hit.
- Nothing you install here reaches that test. Record an install in `setup_commands`; it is run for you before the
  test.
- The output of the tests so far is under {tests}: each test's directory holds its server logs and `launch.json`,
  the command line and environment its server ran with.

When you are done, write `{done}` as one JSON object and end your session:

  "summary": what you changed and which failure it clears.
  "proposal_set": a list of launch changes, each an object with any of "extra_server_args" (a string of flags to
    add), "remove_server_args" (a list of flags to drop), "extra_envs" (an object of variables to set) and
    "unset_envs" (a list of variables to drop). Leave it empty for a change that is a patch only.
  "setup_commands": a list of package or tool installs, each one shell command.
  "artifacts_written": a list of whole files to install, each an object with "source" (a path in your worktree or in
    {workspace}) and "target" (the absolute path it is written to, inside a source tree the mandate lists).
  "needs_runtime" or "needs_targeted_build": one install, as the mandate describes each request.

An install here is NOT UNDONE. A request that resolves, builds and imports in its throwaway venv is installed into
the environment the server runs in (a ref and a build as wheels, a package at the version the venv resolved), where
it replaces packages every later round, and every session started from this repair, runs on. Your change is tested
AFTER the install: if that test does not pass or stop at a deeper failure than before, the whole repair ENDS there,
with the environment changed. So:

- Ask for an install only when no lower rung can clear the failure, and only for a version or ref you have evidence
  carries the fix. A request that would bring in an index's build of amd-aiter or sglang-kernel is refused.
- A session that asks for an install delivers NO source patch: your worktree holds the packages the install
  replaces. Patch what was installed in the next session, whose worktree holds it. An install that replaces a
  component an earlier kept patch is cut against is refused, so when both are needed, ask for the install first.
- Launch changes ("proposal_set") and whole files may accompany an install.
"""


@dataclass(frozen=True)
class BenchSetup:
    """What the bench's session is built on: its directory, its workload, its blob store and where its base launch
    comes from. It lends no dev sandbox and runs no third-party agent."""

    layout: SessionLayout
    workload: Workload
    blobs: BlobStore
    reference_script: str
    inferencex_commit: str
    agentx_early_stop: EarlyStopMode
    dev_leases: int = 0
    agents: tuple[str, ...] = ()
    test_points: int = 1


@dataclass(frozen=True)
class Stage:
    """The measuring half of a session, what it was built on, and the digest of the image it measures on."""

    measured: MeasuredSession
    setup: BenchSetup
    image: str


def stage_on(host: MeasurementHost, setup: BenchSetup, base: BaseLaunch | None = None) -> Stage:
    """The stage of a session measured on ``host``. ``base`` is the base launch the stage before it froze, which this
    one runs on too; ``None`` resolves one. Raises what :func:`measured_session` raises."""
    from hyperloom.orchestrator.state.base_launch import freeze_base

    if base is not None:
        freeze_base(setup.layout.toolbox, base)
    return Stage(measured_session(host, setup), setup, host.image.digest)


#: Pins the stack this machine runs now and returns the measuring half of a new session on it; raises
#: :class:`PeersUnavailable` when none can be built.
Restage = Callable[[], Awaitable[Stage]]


class LocalBench:
    """The :class:`~hyperloom_multibranch.enablement.driver.Bench` of one run; :meth:`on` builds it, and
    :meth:`close` releases its sandboxes."""

    def __init__(self, command: AgentCommand, restage: Restage) -> None:
        self._command, self._restage = command, restage
        self._kept: list[RecipeDelta] = []

    @classmethod
    async def on(cls, stage: Stage, command: AgentCommand, restage: Restage) -> LocalBench:
        """The bench on ``stage``, its toolbox started and its repository rooted on the framework this machine runs;
        ``restage`` gives the stage it moves to after an install. Raises :class:`PeersUnavailable` when that
        framework's checkout cannot be read."""
        bench = cls(command, restage)
        await bench._stand_on(stage)
        return bench

    async def _stand_on(self, stage: Stage) -> None:
        from hyperloom.orchestrator.specialists.agent_runner import Liveness, LocalAgentRunner
        from hyperloom.orchestrator.state.base_launch import server_base

        setup, measured = stage.setup, stage.measured
        layout, launch = setup.layout, measured.frozen.launch
        try:
            root = await asyncio.to_thread(
                launched_root, setup.workload.framework, os.environ, stage.image, launch.unexpressed
            )
        except PreludeReadError as exc:
            raise PeersUnavailable(f"the framework checkout this machine runs cannot be read: {exc}") from exc
        self._setup, self._measured = setup, measured
        self._tests = SessionTests(measured.toolbox, Clock())
        self._source = SourceBase(layout.source, native=measured.native)
        self._compiler = EnvironmentCompiler(setup.blobs, root.base_image_digest, locate_source)
        self._runner = LocalAgentRunner(
            session_dir=layout.logs, liveness=Liveness(lost_after_seconds=SPECIALIST_LOST_AFTER_S)
        )
        self._readable = (
            *specialist_readable({}, setup.workload, server_base(launch), layout.root),
            layout.toolbox / OUTPUTS_DIR,
        )
        await measured.toolbox.start()
        self._accepted, self._head = root, await measured.repo.init_root(root)
        for change in self._kept:
            self._accepted = apply(self._accepted, change)
        if self._kept:
            self._head = await measured.repo.commit(INTEGRATION_BRANCH, self._head, self._accepted, "kept rounds")

    async def restack(self) -> None:
        await self._measured.toolbox.close()
        await self._stand_on(await self._restage())

    async def close(self) -> None:
        await self._measured.toolbox.close()

    @property
    def accepted(self) -> Recipe:
        return self._accepted

    async def test(self, change: RecipeDelta) -> TestRun:
        # A baseline measures its parent as it is; a change is measured as the integrator measures a merge.
        purpose = Purpose.BASELINE if change == RecipeDelta() else Purpose.INTEGRATION
        request = integration_test_request(TestKind.TEST, purpose, self._head, change)
        try:
            result = await self._tests.result(request)
        except RequestRejected as refused:
            return TestRun(None, refusal=str(refused))
        landed = self._setup.layout.toolbox / result.output_dir if result.output_dir else None
        return TestRun(result, landed)

    async def keep(self, change: RecipeDelta) -> None:
        self._kept.append(change)
        self._accepted = apply(self._accepted, change)
        self._head = await self._measured.repo.commit(INTEGRATION_BRANCH, self._head, self._accepted, "kept round")

    def source_changed(self) -> None:
        if self._source.path.exists():
            shutil.rmtree(self._source.path)
        self._source = SourceBase(self._source.path, native=self._measured.native)
        self._compiler = EnvironmentCompiler(self._setup.blobs, self._accepted.base_image_digest, locate_source)

    def land(self, backups: Path) -> Sequence[Replaced]:
        environment = self._compiler.compile(self._accepted, RecipeDelta())
        blobs = self._setup.blobs
        changes = [
            FileChange(
                root_directory(root, locate_source) / entry.path,
                None if entry.blob is None else blobs.get(entry.blob),
                None if entry.mode is None else int(entry.mode, 8),
            )
            for root in environment.roots
            for entry in root.entries
        ]
        return change_in_place(changes, backups)

    async def author(self, round_number: int, task: str) -> Deliverable:
        place = self._setup.layout.branch_dir(f"round-{round_number:03d}")
        worktree = await asyncio.to_thread(self._worktree, place / WORKTREE_DIR)
        await sync_to_commit(self._measured.repo, self._head, worktree)
        workspace = make_shared_dirs(place / SESSION_DIR)
        await self._session(round_number, workspace, worktree, task)
        try:
            delivered = read_deliverable(json.loads((workspace / DONE_FILE).read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            reason = exc if isinstance(exc, DeliverableError) else f"its {DONE_FILE} cannot be read ({exc})"
            return Deliverable(refusal=f"the session's result was not taken: {reason}")
        return await self._with_patches(replace(delivered, sources=(worktree.path, workspace)), worktree)

    def _worktree(self, path: Path) -> BranchWorktree:
        """The worktree at ``path``, the source base laid out first when the bench holds none."""
        workload = self._setup.workload
        if not self._source.path.exists():
            native = tuple(name for name in self._measured.native if name != workload.framework)
            with_optional_aiter(self._source.build, self._source.path, workload.framework, native)
        return self._source.worktree(path.parent.name, path)

    async def _session(self, number: int, workspace: Path, worktree: BranchWorktree, task: str) -> None:
        """Run the agent CLI on ``task`` in ``worktree`` until it ends, is lost, or outruns
        :data:`AUTHORING_SECONDS`; a caller that stops waiting ends it."""
        from hyperloom.orchestrator.specialists.agent_runner import AgentLaunchSpec

        command, done = self._command, workspace / DONE_FILE
        done.unlink(missing_ok=True)
        role_file = write_text_nofollow(workspace, (ROLE_FILE,), self._role(workspace, worktree), mode=_SHARED_MODE)
        write_text_nofollow(workspace, (PROMPT_FILE,), command.message(task), mode=_SHARED_MODE)
        spec = AgentLaunchSpec(
            task_id=f"enablement-round-{number:03d}",
            workspace=workspace,
            argv=command.argv(role_file, worktree.path),
            env=command.cli.launch_env(specialist_env(self._setup.workload, command.cli)),
            cwd=worktree.path,
            gpus=0,
            deadline_unix=time.time() + AUTHORING_SECONDS,
            done_paths=(done,),
            heartbeat_path=workspace / HEARTBEAT_FILE,
            backend=command.cli,
            readable=(*self._readable, *worktree.linked),
            git_admin=worktree.admin,
        )
        handle = await self._runner.launch(spec)
        state = _RUNNING
        try:
            while state == _RUNNING:
                await asyncio.sleep(POLL_SECONDS)
                state = (await self._runner.poll(handle)).state
        finally:
            if state != _EXITED:
                await asyncio.shield(self._runner.cancel(handle))
            await asyncio.shield(self._runner.collect(handle))
        log.info("enablement round %d: the specialist session ended (%s)", number, state)

    def _role(self, workspace: Path, worktree: BranchWorktree) -> str:
        workload = self._setup.workload
        held = ", ".join(name for name in COMPONENT_LAYOUTS if worktree.holds(name))
        named = f"{workload.model_basename} on {workload.framework}, {workload.precision}, TP {workload.tp}"
        tests = self._setup.layout.toolbox / OUTPUTS_DIR
        return _ROLE.format(
            workload=named, components=held, tests=tests, done=workspace / DONE_FILE, workspace=workspace
        )

    async def _with_patches(self, delivered: Deliverable, worktree: BranchWorktree) -> Deliverable:
        """``delivered`` with the worktree's change as a patch per component, checked to lay over the installed
        packages as they are; a change that cannot be carried so is the deliverable's refusal."""
        changes = []
        for component in (name for name in COMPONENT_LAYOUTS if worktree.holds(name)):
            patch = await asyncio.to_thread(_diff, worktree, component)
            if not patch:
                continue
            ref = await self._measured.repo.store_patch(component, patch)
            change = ComponentChange(component, add_patches=(ref,))
            if self._accepted.component(component) is None:
                upstream = worktree.native_upstream(component) or await asyncio.to_thread(component_upstream, component)
                if upstream is None:
                    why = f"the installed {component} names no upstream commit, so a patch to it cannot be carried"
                    return replace(delivered, refusal=why)
                change = replace(change, upstream_repo=upstream.repo, upstream_ref=upstream.commit)
            changes.append(change)
        patched = replace(delivered, patches=tuple(changes))
        try:
            await asyncio.to_thread(self._compiler.compile, self._accepted, patched.change)
        except RecipeError as exc:
            return replace(delivered, refusal=f"the change does not lay over the installed packages: {exc}")
        return patched


def _diff(worktree: BranchWorktree, component: str) -> str:
    with worktree.lock:
        return worktree.diff(component)


__all__ = ["AUTHORING_SECONDS", "BenchSetup", "LocalBench", "Restage", "Stage", "stage_on"]
