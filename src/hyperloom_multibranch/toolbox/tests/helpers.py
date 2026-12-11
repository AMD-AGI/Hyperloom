# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fakes and builders for the toolbox tests: a repository, a compiler, a surface guard and a scripted executor."""

from __future__ import annotations

import asyncio
import os
import shlex
import stat
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import (
    AccuracyValue,
    FailureClass,
    Purpose,
    RoundValue,
    SandboxFacts,
    TestKind,
    TestRequest,
    TestResult,
    Validity,
)
from hyperloom.measure.surface import SurfaceViolation
from hyperloom.measure.runner.cache_layout import CACHE_ENV
from hyperloom.measure.tests.bundle_factory import base_launch, lm_eval_at_its_pin, stage_into
from hyperloom.measure.tests.gpu_free_host import IDLE_CARDS_PYTHON
from hyperloom.launch import session_base as launch_session_base
from hyperloom.launch.session_base import ServerBase, freeze_base
from hyperloom.rounds.spec_decode_golden import GoldenLookup
from hyperloom.contracts.recipe import ConfigDelta, Recipe, RecipeDelta, RecipeError
from hyperloom_multibranch.contracts.gate import ResultUnverified
from hyperloom_multibranch.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom_multibranch.contracts.blackboard.records import LineageEvent
from hyperloom_multibranch.contracts.blackboard.vocab import LineageKind
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from hyperloom_multibranch.toolbox.attempts import MeasurementRefused, TestJob
from hyperloom_multibranch.toolbox.pending_builds import BuildDriver
from hyperloom_multibranch.toolbox.queue import QueuePolicy
from hyperloom_multibranch.toolbox.submission_log import SubmissionLog
from hyperloom_multibranch.toolbox.toolbox import AcceptanceSetup, RealToolbox, ToolboxStores, ToolboxTuning

IMAGE = "sha256:" + "a" * 64
OTHER_IMAGE = "sha256:" + "b" * 64
PARENT = "c0"
BAD_DELTA = RecipeDelta(config=ConfigDelta(server_args="--does-not-compile"))


async def settled_result(toolbox: RealToolbox, request_id: str, timeout_sec: float = 60) -> TestResult:
    """The result ``toolbox`` recorded for ``request_id``, read once its queue has drained."""
    await asyncio.wait_for(toolbox.drain(), timeout_sec)
    entry = toolbox._log.get(request_id)
    assert entry is not None and entry.outcome is not None and "result" in entry.outcome, entry
    return TestResult.from_document(entry.outcome["result"])


def delta(server_args: str = "--max-num-seqs 256") -> RecipeDelta:
    return RecipeDelta(config=ConfigDelta(server_args=server_args))


def req(
    branch: str = "b1",
    *,
    purpose: Purpose = Purpose.EXPLORE,
    kind: TestKind = TestKind.TEST,
    change: RecipeDelta | None = None,
    server_args: str = "--max-num-seqs 256",
    intent: str | None = None,
    **fields: object,
) -> TestRequest:
    if purpose in (Purpose.BASELINE, Purpose.HEALTH):
        change = RecipeDelta()
    return TestRequest(
        kind=kind,
        purpose=purpose,
        branch_id=branch,
        parent_commit=PARENT,
        delta=change if change is not None else delta(server_args),
        intent_fingerprint=intent,
        **fields,  # type: ignore[arg-type]
    )


class FakeRepo:
    """Holds ``recipe`` at ``PARENT``, which is also the root commit until a test names another (``root_commit``)."""

    def __init__(self, recipe: Recipe | None = None) -> None:
        self.recipes = {PARENT: recipe or Recipe(base_image_digest=IMAGE)}
        self.heads: dict[str, str] = {}
        self.root_commit = PARENT

    async def head(self, branch: str) -> str:
        return self.heads.get(branch, PARENT)

    async def root(self) -> str:
        return self.root_commit

    async def read_recipe(self, commit: str) -> Recipe:
        return self.recipes[commit]


class FakePlanner:
    """Refuses the deltas that ask for ``--does-not-compile``, as a patch that does not apply would, and a request
    whose ``surface_error`` is set, as a changed workload would."""

    blobs = None

    def __init__(self) -> None:
        self.calls: list[RecipeDelta] = []
        self.mismatch: str | None = None

    def plan(self, request: TestRequest, parent: Recipe) -> object:
        self.calls.append(request.delta)
        if "--does-not-compile" in request.delta.config.server_args:
            raise RecipeError("patch patch/vllm/0001 does not apply")
        if self.mismatch:
            raise SurfaceViolation(self.mismatch)
        return {"env": parent.digest()}


def ok(job: TestJob, node: str = "n1", **fields: object) -> TestResult:
    return TestResult(
        request_id=job.request.request_id or "",
        validity=Validity.SUCCEEDED,
        rounds=(RoundValue("measure", 64, {"output_tps": 1000.0}),),
        accuracy=(AccuracyValue("gsm8k", "exact_match", 0.9),),
        sandbox=SandboxFacts(f"sb-{job.attempt}", node_name=node),
        started_at=1.0,
        finished_at=2.0,
        **fields,  # type: ignore[arg-type]
    )


def failed(job: TestJob, failure: FailureClass, node: str = "n1", reason: str = "boom") -> TestResult:
    validity = Validity.MEASUREMENT_FAILED if failure is FailureClass.INFRA else Validity.CANDIDATE_FAILED
    return TestResult(
        request_id=job.request.request_id or "",
        validity=validity,
        failure_class=failure,
        failure_reason=reason,
        sandbox=SandboxFacts(f"sb-{job.attempt}", node_name=node),
        started_at=1.0,
        finished_at=2.0,
    )


Behaviour = Callable[[TestJob], TestResult]


@dataclass
class ScriptedExecutor:
    """Runs attempts as ``script`` says (one behaviour per attempt, the last one repeats); can block on a gate."""

    script: list[Behaviour] = field(default_factory=list)
    jobs: list[TestJob] = field(default_factory=list)
    started: list[str] = field(default_factory=list)
    gate: asyncio.Event | None = None
    refuse: str | None = None
    unverified: str | None = None
    verified: list[TestResult] = field(default_factory=list)
    withdrawn: list[str] = field(default_factory=list)

    def withdraw(self, request_id: str) -> None:
        self.withdrawn.append(request_id)

    async def reverify(self, result: TestResult) -> None:
        self.verified.append(result)
        if self.unverified:
            raise ResultUnverified(result.request_id, self.unverified)

    async def run(self, job: TestJob) -> TestResult:
        self.jobs.append(job)
        self.started.append(job.request.request_id or "")
        if self.gate is not None:
            await self.gate.wait()
        if self.refuse:
            raise MeasurementRefused(self.refuse)
        index = min(len([j for j in self.jobs if j.request is job.request]) - 1, len(self.script) - 1)
        return self.script[index](job) if self.script else ok(job)


@dataclass
class Rig:
    toolbox: RealToolbox
    executor: ScriptedExecutor
    planner: FakePlanner
    repo: FakeRepo
    blackboard: LocalBlackboard
    root: Path
    clock: Callable[[], float]

    async def submit_drain(self, request: TestRequest) -> str:
        """Submits ``request`` and waits until the toolbox has nothing left to run; the id of the request."""
        request_id = await self.toolbox.submit_test(request)
        await self.toolbox.drain()
        return request_id

    def open_blackboard(self, role: Role, branch: str = "", name: str = "") -> LocalBlackboard:
        return LocalBlackboard(
            self.root / "blackboard", Writer(role, name or branch or role.value, branch), clock=self.clock
        )


def build(
    tmp_path: Path,
    *,
    executor: ScriptedExecutor | None = None,
    policy: QueuePolicy | None = None,
    repo: FakeRepo | None = None,
    active_image: str | None = IMAGE,
    clock: Callable[[], float] | None = None,
    wrap_sink: Callable[[LocalBlackboard], object] | None = None,
    planner: object | None = None,
    tools: Callable[[LocalBlackboard], object] | None = None,
    workload_kind: WorkloadKind = WorkloadKind.INFERENCEX,
    builds: BuildDriver | None = None,
    aiter_builds_missing: str | None = None,
    infra_backoff: tuple[float, ...] = (),
    sleep: Callable[[float], Awaitable[None]] | None = None,
    tests_end_by: float | None = None,
    kind: type[RealToolbox] = RealToolbox,
    golden: GoldenLookup | None = None,
    source_changes: bool = True,
    served_base: ServerBase | None = None,
) -> Rig:
    """A toolbox of class ``kind`` over a blackboard directory and a submit log under ``tmp_path``; building again over
    the same ``tmp_path`` is a restart. ``builds`` drives the native builds a test waits for. Infrastructure retries wait
    ``infra_backoff`` with ``sleep`` (none by default, so a retry goes at once), never past one typical test before
    ``tests_end_by``."""

    from hyperloom_multibranch.blackboard.tests.factories import FakeClock

    clock = clock or FakeClock()
    blackboard = LocalBlackboard(tmp_path / "blackboard", Writer(Role.TOOLBOX, "toolbox"), clock=clock)
    executor = executor or ScriptedExecutor()
    fake, repo = FakePlanner(), repo or FakeRepo()
    planner = planner or fake
    stores = ToolboxStores(
        log=SubmissionLog(tmp_path / "toolbox" / "submissions.jsonl", "campaign-1"),
        sink=wrap_sink(blackboard) if wrap_sink else blackboard,  # type: ignore[arg-type]
        health=blackboard,
        claims=blackboard,
        records=blackboard,
        builds=builds,
    )
    toolbox = kind(
        stores,
        executor,
        AcceptanceSetup(
            repo,
            planner,
            active_image,
            workload_kind,
            aiter_builds_missing=aiter_builds_missing,
            golden=golden,
            source_changes=source_changes,
            served_base=served_base or ServerBase(),
        ),
        tools=tools(blackboard) if tools else None,  # type: ignore[arg-type]
        tuning=ToolboxTuning(
            policy=policy,
            clock=clock,
            infra_backoff_seconds=infra_backoff,
            sleep=sleep or asyncio.sleep,
            tests_end_by=tests_end_by,
        ),
    )
    return Rig(toolbox, executor, fake, repo, blackboard, tmp_path, clock)


async def settle() -> None:
    """Let the tasks the toolbox started run until they block."""

    for _ in range(20):
        await asyncio.sleep(0)


class BackendSpy:
    """The real measurement backend, with the calls it was given kept."""

    def __init__(self, backend) -> None:  # type: ignore[no-untyped-def]
        self._backend, self.calls = backend, []

    def run_test(self, call):  # type: ignore[no-untyped-def]
        self.calls.append(call)
        return self._backend.run_test(call)

    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        return getattr(self._backend, name)


#: The branches the toolbox tests lease cards for: a lease is recorded in the blackboard only for a branch its lineage opened.
LEASING_BRANCHES = ("agent", "b1", "b2", "b02", "b03", "branch-1")


def lineage_blackboard(
    root: Path, branches: tuple[str, ...] = LEASING_BRANCHES, clock: Callable[[], float] = time.time
) -> LocalBlackboard:
    """The toolbox's handle on a blackboard in ``root`` whose lineage opened ``branches`` from the root, as the scheduler
    does before a branch runs; callable from a running event loop."""

    async def seed() -> None:
        scheduler = LocalBlackboard(root, Writer(Role.SCHEDULER, "scheduler"), clock=clock)
        await scheduler.record_lineage(LineageEvent(LineageKind.ROOT, INTEGRATION_BRANCH, commit_id="c0"))
        for branch in branches:
            await scheduler.record_lineage(LineageEvent(LineageKind.OPEN, branch, from_commit="c0"))

    with ThreadPoolExecutor(1) as seeding:
        seeding.submit(asyncio.run, seed()).result()
    return LocalBlackboard(root, Writer(Role.TOOLBOX, "toolbox"), clock=clock)


def freeze_base_at(session: Path, commit: str) -> None:
    """Freeze the fixture base as ``session``'s with its client pinned at ``commit``, the commit of the stand-in
    InferenceX repository a real runner checks out for the sheet."""
    base = base_launch()
    freeze_base(session, replace(base, client=replace(base.client, commit=commit)))


def pin_inferencex_at(commit: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin this install's InferenceX client at ``commit``, the stand-in repository's, so a base frozen there is on the
    pin."""
    monkeypatch.setattr(launch_session_base, "INFERENCEX_CLIENT_COMMIT", commit)


def pinned_runner_python(directory: Path, commit: str) -> str:
    """An interpreter a local runner template can name, as :func:`idle_cards_python`, whose install pins the
    InferenceX client at ``commit``: a runner reads its sheet's base through the same pin check as the application."""
    script = directory / "pinned-runner-python"
    code = (
        "import runpy, sys; from hyperloom.launch import session_base; "
        "session_base.INFERENCEX_CLIENT_COMMIT = sys.argv.pop(1); "
        f"runpy.run_module({IDLE_CARDS_PYTHON[2]!r}, run_name='__main__', alter_sys=True)"
    )
    script.write_text(f'#!/bin/sh\nexec {shlex.join((IDLE_CARDS_PYTHON[0], "-c", code, commit))} "$@"\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


def stage_runner_cache(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Name, as this host's runner cache, one below ``tmp`` that already holds a staging that verifies: a local toolbox
    tells its runners this host's cache, and the stand-in InferenceX repository is not at the commit the staging pins,
    so a runner that staged from it would refuse the staging. The runners also report lm-eval at its pin, which the
    staging names and CI does not install: a local sandbox passes ``PYTHONPATH`` on to the runner it starts."""
    monkeypatch.setenv(CACHE_ENV, str(stage_into(tmp / "runner-cache").parents[1]))
    pin = str(lm_eval_at_its_pin(tmp / "lm-eval-pin"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (pin, os.environ.get("PYTHONPATH")))))
