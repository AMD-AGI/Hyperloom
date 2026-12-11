# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A bench that measures nothing: scripted tests and specialist sessions for the driver, the files a real test
lands, and a stand-in for the commands an install runs."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.measurement import AccuracyValue, FailureClass, RoundValue, TestResult, Validity
from hyperloom.contracts.recipe import DIGEST_PREFIX, Recipe, RecipeDelta, apply
from hyperloom.bringup.trees import TreeIdentity
from hyperloom.measure.compile import LocalBlobStore
from hyperloom_multibranch.enablement.deliverable import Deliverable
from hyperloom_multibranch.enablement.driver import Combo, Driver
from hyperloom_multibranch.enablement.grading import Records, TestRun
from hyperloom_multibranch.enablement.in_place import Replaced
from hyperloom_multibranch.enablement.installs import Installer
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


#: The interpreter the rig's server runs, and the wheel a checkout or a build tree is packaged as unless a test names
#: others.
IMAGE_PYTHON = "/image/bin/python"
SGLANG_WHEEL = "sglang-0.5.9-py3-none-any.whl"
_ABI = 'HYPERLOOM_TORCH_ABI={"torch_version": "2.11.0+rocm7.2", "hip_version": "7.2", "python_version": "3.12", "is_rocm": true}'


def sglang_tree(root: Path) -> None:
    """An SGLang checkout at ``root``: its ``python/`` with a ROCm extra, and its ``sgl-kernel/``."""
    (root / "python").mkdir(parents=True, exist_ok=True)
    (root / "sgl-kernel").mkdir(exist_ok=True)
    (root / "python" / "pyproject.toml").write_text(
        "[project.optional-dependencies]\nsrt_hip = ['torch']\n", encoding="utf-8"
    )


@dataclass
class Shell:
    """Stands in for ``subprocess.run`` under an installer. A command fails when it holds a word of ``failing``. A
    probe of installed packages answers from ``image``, the distributions of the server's interpreter, or, in a
    trial venv, from ``image`` with ``venv`` over it. A clone is an SGLang checkout, and a wheel build writes the
    next of ``wheels``. An install into the server's interpreter that succeeds lays ``lands`` over ``image``."""

    image: dict[str, str] = field(default_factory=lambda: {"sglang": "0.5.0", "amd-aiter": "0.1.5"})
    venv: dict[str, str] = field(default_factory=dict)
    lands: dict[str, str] = field(default_factory=dict)
    wheels: list[str] = field(default_factory=lambda: [SGLANG_WHEEL])
    failing: tuple[str, ...] = ()
    calls: list[list[str]] = field(default_factory=list)

    def __call__(self, argv: Sequence[object], **options: object) -> SimpleNamespace:
        words = [str(word) for word in argv]
        self.calls.append(words)
        command = " ".join(words)
        if any(word in command for word in self.failing):
            return SimpleNamespace(returncode=1, stdout="", stderr="it failed")
        return SimpleNamespace(returncode=0, stdout=self._said(words, command), stderr="")

    def installs(self, python: str = IMAGE_PYTHON) -> list[list[str]]:
        """The arguments of each ``pip install`` run with ``python``, after ``install``."""
        return [call[4:] for call in self.calls if call[:4] == [python, "-m", "pip", "install"]]

    def _said(self, words: list[str], command: str) -> str:
        in_venv = "/venv/bin/python" in words[0]
        if "named={'torch'" in command:
            return "torch==2.11.0+rocm7.2\n"
        if "artifact_digest" in command:
            held = {**self.image, **self.venv} if in_venv else self.image
            names = [re.split(r"[\[<>=!~ ;@]", spec)[0] for spec in words[3:]]
            return json.dumps({n: {"version": held[n], "artifact_digest": "sha256:0"} for n in names if n in held})
        if "is_rocm" in command:
            return _ABI
        if "sysconfig" in command:
            return "/venv/site-packages\n"
        if "m.version(" in command:
            return "2.11.0\n"
        if "rev-parse" in command:
            return "c" * 40 + "\n"
        if "tag -l" in command:
            return "v0.1.0\n"
        if words[:2] == ["git", "-C"] and "init" in words:
            sglang_tree(Path(words[2]))
        for option in ("--wheel-dir", "--dist-dir"):
            if option in words:
                (Path(words[words.index(option) + 1]) / self.wheels.pop(0)).write_bytes(b"wheel")
        if not in_venv and words[1:4] == ["-m", "pip", "install"]:
            self.image.update(self.lands)
        return ""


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
    #: How many tests had run when the bench was moved to another stack, one entry each time.
    restacked: list[int] = field(default_factory=list)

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

    async def restack(self) -> None:
        self.restacked.append(len(self.tested))

    def land(self, backups: Path) -> Sequence[Replaced]:
        self.landed.append(backups)
        return ()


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
    shell: Shell


def rig(
    directory: Path,
    fates: Sequence[Fate],
    deliveries: Sequence[Deliverable] = (),
    *,
    model: str = "org/model",
    trees: tuple[TreeIdentity, ...] = (),
    exit_codes: Sequence[int] = (),
    stack_changed: Callable[[], str] = lambda: "",
    shell: Shell | None = None,
) -> Rig:
    """A rig whose setup commands are recorded in ``Rig.commands`` and exit with ``exit_codes`` in order, 0 past
    them, and whose installs run on ``shell``."""
    shell = shell or Shell()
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
        Installer("sglang", directory / "rounds", shell, IMAGE_PYTHON),
        stack_changed,
    )
    return Rig(directory, bench, driver, LocalBlobStore(directory / "blobs"), commands, shell)
