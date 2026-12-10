# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A bench that measures nothing: scripted tests and specialist sessions for the driver, and the files a real test
lands."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.measurement import AccuracyValue, FailureClass, RoundValue, TestResult, Validity
from hyperloom.contracts.recipe import DIGEST_PREFIX, Recipe, RecipeDelta, apply
from hyperloom.bringup.trees import TreeIdentity
from hyperloom.measure.compile import LocalBlobStore
from hyperloom_multibranch.enablement.deliverable import Deliverable
from hyperloom_multibranch.enablement.driver import Combo, Driver
from hyperloom_multibranch.enablement.grading import Records, TestRun
from hyperloom_multibranch.enablement.setup_commands import SetupRunner
from hyperloom_multibranch.scheduling.settings import InferenceXShape, KernelOptimizer, Workload
from inference_suite import INFERENCEX_CLIENT_COMMIT
from inference_suite.contracts import (
    BaseLaunch,
    ClientLaunch,
    ImageFacts,
    LaunchModel,
    LaunchPoint,
    LaunchQuery,
    LaunchSource,
    SourceKind,
    Topology,
    VersionBasis,
)
from inference_suite.contracts import Workload as LaunchWorkload
from inference_suite.contracts.config import GoldenUse
from inference_suite.contracts.launch import (
    FrameworkCheck,
    Launch,
    LaunchArg,
    LaunchEnv,
    LayerSource,
    ToolPins,
    VersionCheck,
)
from inference_suite.contracts.layout import RunLayout

IMAGE = DIGEST_PREFIX + "a" * 64
CONC = 4
IMPORT_FAILURE = (
    "Traceback (most recent call last):\n"
    '  File "/opt/sglang/sglang/srt/models/registry.py", line 41, in load\n'
    "ImportError: cannot import name 'Glm5' from 'sglang.srt.models'\n"
)
WEIGHT_FAILURE = (
    "loading weights\n"
    "Traceback (most recent call last):\n"
    '  File "/opt/sglang/sglang/srt/model_loader/loader.py", line 88, in load_weights\n'
    "KeyError: 'model.layers.0.mlp.gate_proj.weight'\n"
)


def workload(model: str = "org/model") -> Workload:
    """An InferenceX workload of sglang at TP 1 and the rig's concurrency."""
    return Workload(model, "sglang", 1, CONC, "bf16", "mi355x", KernelOptimizer.FORGE, InferenceXShape(1024, 1024))


def base_launch() -> BaseLaunch:
    """The base launch the rig's tests are measured on: sglang with one flag and one variable of its own."""
    return BaseLaunch(
        query=LaunchQuery(
            model_id="org/model",
            framework="sglang",
            board="mi355x",
            workload=LaunchWorkload.FIXED,
            concurrencies=(CONC,),
            isl=1024,
            osl=1024,
        ),
        source=LaunchSource(kind=SourceKind.USER_FILE, path="launch.sh", files={"launch.sh": "c" * 64}),
        point=LaunchPoint(conc=CONC, exact=True),
        image=ImageFacts(run=None, recipe=None, framework_version=None, version_basis=VersionBasis.NOT_APPLICABLE),
        framework="sglang",
        entrypoint=("python3", "-m", "sglang.launch_server"),
        model=LaunchModel("org/model", "/models/model"),
        topology=Topology(tp=1),
        args=("--attention-backend", "triton"),
        env={"BASE_ENV": "1"},
        client=ClientLaunch(tool="aiperf", commit=INFERENCEX_CLIENT_COMMIT),
        resolved_unix=1_700_000_000,
    )


def _landed_launch(directory: Path, recipe: Recipe) -> None:
    """Write the ``launch.json`` of a round that ran ``recipe`` on :func:`base_launch`, its launch on the user layer
    and the runner's own on theirs."""
    base = base_launch()
    flags = recipe.launch.server_args.split()
    args = [LaunchArg(name, (value,), LayerSource.BASE) for name, value in zip(base.args[::2], base.args[1::2])]
    args += [LaunchArg(flag, (), LayerSource.USER) for flag in flags]
    env = [LaunchEnv(name, str(value), LayerSource.BASE) for name, value in base.env.items()]
    env += [LaunchEnv(name, value, LayerSource.USER) for name, value in recipe.launch.envs.items()]
    launch = Launch(
        base=base,
        config_sha256="0" * 64,
        golden_use=GoldenUse.APPLY,
        entrypoint=("/usr/bin/python3", "-m", "sglang.launch_server"),
        args=(*args, LaunchArg("--port", ("30000",), LayerSource.GUARD)),
        env_sources=(*env, LaunchEnv("ROCR_VISIBLE_DEVICES", "0", LayerSource.GUARD)),
        framework=FrameworkCheck("sglang", "0.5.21", "/usr/bin/python3", None, VersionCheck.NOT_APPLICABLE),
        tools=ToolPins("0" * 64),
    )
    layout = RunLayout(directory / "measure-0")
    layout.root.mkdir(parents=True)
    layout.launch.write_text(json.dumps(launch.to_document()), encoding="utf-8")


@dataclass(frozen=True)
class Fate:
    """What one scripted test does: serve at ``accuracy``, die with ``server_log``, or fail for the machine."""

    accuracy: float | None = None
    server_log: str = ""
    infra: str = ""
    refusal: str = ""


def serves(accuracy: float = 0.8) -> Fate:
    return Fate(accuracy=accuracy)


def dies(server_log: str = IMPORT_FAILURE) -> Fate:
    return Fate(server_log=server_log)


@dataclass
class FakeBench:
    """A bench whose tests end as ``fates`` say, in order, and whose sessions deliver ``deliveries``, in order."""

    directory: Path
    fates: Sequence[Fate]
    deliveries: Sequence[Deliverable] = ()
    accepted: Recipe = field(default_factory=lambda: Recipe(base_image_digest=IMAGE))
    tested: list[RecipeDelta] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    landed: list[Path] = field(default_factory=list)
    sources_changed: int = 0

    async def test(self, change: RecipeDelta) -> TestRun:
        fate = self.fates[len(self.tested)]
        self.tested.append(change)
        number = len(self.tested)
        if fate.refusal:
            return TestRun(None, refusal=fate.refusal)
        landed = self.directory / "tests" / f"t{number}"
        landed.mkdir(parents=True)
        if fate.infra:
            return TestRun(_failed(number, Validity.MEASUREMENT_FAILED, FailureClass.INFRA, fate.infra), landed)
        if fate.accuracy is None:
            (landed / "server.log").write_text(fate.server_log, encoding="utf-8")
            reason = "server_died: the server exited before it was ready"
            return TestRun(_failed(number, Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE, reason), landed)
        _landed_launch(landed, apply(self.accepted, change))
        result = TestResult(
            request_id=f"t{number}",
            validity=Validity.SUCCEEDED,
            rounds=(RoundValue("measure", CONC, {GRADED_OUTPUT: 100.0}),),
            accuracy=(AccuracyValue("gsm8k", ACCURACY_METRICS[0], fate.accuracy),),
        )
        return TestRun(result, landed)

    async def keep(self, change: RecipeDelta) -> None:
        self.accepted = apply(self.accepted, change)

    async def author(self, round_number: int, task: str) -> Deliverable:
        self.tasks.append(task)
        return self.deliveries[round_number - 1]

    def source_changed(self) -> None:
        self.sources_changed += 1

    def land(self, backups: Path) -> None:
        self.landed.append(backups)


def _failed(number: int, validity: Validity, failure: FailureClass, reason: str) -> TestResult:
    return TestResult(request_id=f"t{number}", validity=validity, failure_class=failure, failure_reason=reason)


@dataclass
class Rig:
    """A driver on a :class:`FakeBench` in ``directory``, with the blob store its patches go into."""

    directory: Path
    bench: FakeBench
    driver: Driver
    blobs: LocalBlobStore
    commands: list[str]


def rig(
    directory: Path,
    fates: Sequence[Fate],
    deliveries: Sequence[Deliverable] = (),
    *,
    model: str = "org/model",
    trees: tuple[TreeIdentity, ...] = (),
    exit_codes: Sequence[int] = (),
    stack_changed: Callable[[], str] = lambda: "",
) -> Rig:
    """A rig whose setup commands are recorded in ``Rig.commands`` and exit with ``exit_codes`` in order, 0 past
    them."""
    commands: list[str] = []

    def run(command: str, env: dict[str, str]) -> tuple[int, str]:
        commands.append(command)
        return (exit_codes[len(commands) - 1] if len(commands) <= len(exit_codes) else 0), "ran"

    bench = FakeBench(directory, fates, deliveries)
    driver = Driver(
        bench,
        Combo(workload(model), trees),
        Records(directory, directory / "bringup"),
        directory / "rounds",
        SetupRunner(directory / "rounds", run),
        stack_changed,
    )
    return Rig(directory, bench, driver, LocalBlobStore(directory / "blobs"), commands)
