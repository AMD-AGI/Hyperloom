# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The bench on a session's measuring half: a fake toolbox, the real repository and worktree, a stand-in for the
agent CLI."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.common.agentx_early_stop import EarlyStopMode
from hyperloom.contracts.measurement import Validity
from hyperloom.contracts.recipe import ComponentChange, ConfigDelta, RecipeDelta
from hyperloom.measure.compile import ComponentLayout, LocalBlobStore, PackageBase, UnsupportedComponentError
from hyperloom.measure.pins import ActiveImage
from hyperloom.measure.points import CanonicalMeasurement
from hyperloom.measure.surface import MeasurementSurface
from hyperloom.measure.tests._recipes import write_tree
from hyperloom_common.gpu_card import SESSION_CARD_ENV, GpuCard
from hyperloom_multibranch.enablement import bench as bench_module
from hyperloom_multibranch.enablement.bench import BenchSetup, LocalBench, Stage, stage_on
from hyperloom_multibranch.enablement.grading import Records, grade_test
from hyperloom_multibranch.enablement.tests.rig import CONC, IMAGE, base_launch, workload
from hyperloom_multibranch.repo.git_repo import GitExperimentRepo
from hyperloom_multibranch.scheduling.clock import Clock
from hyperloom_multibranch.scheduling.layout import create_session
from hyperloom_multibranch.scheduling.local_peers import (
    InferenceXCheckout,
    MeasuredSession,
    MeasurementHost,
    workload_environment,
)
from hyperloom_multibranch.specialist import worktree as worktree_module
from hyperloom_multibranch.specialist.agent_session import DONE_FILE, AgentCommand, AgentLaunchSpec
from hyperloom_multibranch.specialist.worktree import Upstream
from hyperloom_multibranch.toolbox.tests.fake import FakeToolbox, FakeWiring
from hyperloom_multibranch.toolbox.tests.fake_model import FakeToolboxConfig
from hyperloom_multibranch.toolbox.toolbox import AcceptanceSetup
from inference_suite import INFERENCEX_CLIENT_COMMIT

INSTALLED = "def load():\n    return 1\n"
REPAIRED = "def load():\n    return 2\n"
UPSTREAM = Upstream("https://github.com/sgl-project/sglang", "a" * 40)

#: What a stand-in session does in its worktree and workspace.
Work = Callable[[Path, Path], None]


class Sessions:
    """Stands in for the AI work socket: a launch does the session's work at once, and then reads as exited."""

    def __init__(self) -> None:
        self.work: Work = lambda worktree, workspace: None
        self.specs: list[AgentLaunchSpec] = []

    async def launch(self, spec: AgentLaunchSpec) -> SimpleNamespace:
        self.specs.append(spec)
        self.work(spec.cwd, spec.workspace)
        return SimpleNamespace(task_id=spec.task_id)

    async def poll(self, handle: SimpleNamespace) -> SimpleNamespace:
        return SimpleNamespace(state="exited")

    async def cancel(self, handle: SimpleNamespace) -> None:
        raise AssertionError("a session that exited is not cancelled")

    async def collect(self, handle: SimpleNamespace) -> None:
        return None


class Cards:
    """Stands in for the cards a stage measures on: one card described, and for a toolbox what acceptance is to
    judge its tests against."""

    on_this_machine = True

    def card(self) -> GpuCard:
        return GpuCard("AMD Instinct MI355X", "75a3", "gfx950", 256, 294912, 8000.0, 2400)

    def toolbox(self, setup: object, blackboard: object, acceptance: AcceptanceSetup, spec: object) -> AcceptanceSetup:
        return acceptance


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PackageBase:
    """sglang installed below ``tmp_path``, the only package this image holds."""
    root = write_tree(tmp_path / "image" / "sglang", {"__init__.py": "", "srt/a.py": INSTALLED})
    installed = PackageBase("sglang", root, "sglang", "0.5.0")

    def locate(layout: ComponentLayout) -> PackageBase:
        if layout.import_name != "sglang":
            raise UnsupportedComponentError(f"package {layout.import_name} is not installed in this image")
        return installed

    monkeypatch.setattr(worktree_module, "locate_source", locate)
    monkeypatch.setattr(bench_module, "locate_source", locate)
    monkeypatch.setattr(bench_module, "component_upstream", lambda component: UPSTREAM)
    monkeypatch.setattr(bench_module, "POLL_SECONDS", 0.0)
    return installed


@pytest.fixture
def sessions(monkeypatch: pytest.MonkeyPatch) -> Sessions:
    stand_in = Sessions()
    monkeypatch.setattr(bench_module, "local_runner", lambda logs: stand_in)
    return stand_in


def _stage(directory: Path, package: PackageBase, blobs: LocalBlobStore | None = None) -> Stage:
    """The measuring half of a session in ``directory`` on a fake toolbox, its patches in ``blobs`` when given."""
    layout = create_session(directory, "model", Clock())
    blobs = blobs or LocalBlobStore(layout.blobs)
    repo = GitExperimentRepo(layout.repo, blobs)
    toolbox = FakeToolbox(FakeToolboxConfig(image_digest=IMAGE, main_concurrency=(CONC,)), wiring=FakeWiring(repo=repo))
    frozen = SimpleNamespace(path=layout.toolbox / "base_launch.json", launch=base_launch())
    canonical = CanonicalMeasurement(layout.toolbox / "c.yaml", MeasurementSurface({}), CONC, frozen_base=frozen.launch)
    measured = MeasuredSession(frozen, {}, repo, canonical, toolbox)  # type: ignore[arg-type]
    return Stage(measured, BenchSetup(layout, workload(str(package.path)), blobs, "", "", EarlyStopMode.SHADOW), IMAGE)


async def _bench(tmp_path: Path, package: PackageBase) -> LocalBench:
    """A bench that moves, after an install, to a new session beside its first one."""
    first = _stage(tmp_path / "work", package)

    async def restage() -> Stage:
        return _stage(tmp_path / "work-after-install", package, first.setup.blobs)

    return await LocalBench.on(first, AgentCommand("claude", "claude"), restage)


def _repairs(done: dict[str, object]) -> Work:
    """A session that repairs ``srt/a.py`` in its worktree and delivers ``done``."""

    def work(worktree: Path, workspace: Path) -> None:
        (worktree / "python" / "sglang" / "srt" / "a.py").write_text(REPAIRED, encoding="utf-8")
        (workspace / DONE_FILE).write_text(json.dumps(done), encoding="utf-8")

    return work


async def test_a_session_delivers_its_worktree_change_as_a_patch_and_its_launch_change(
    tmp_path: Path, package: PackageBase, sessions: Sessions
) -> None:
    bench = await _bench(tmp_path, package)
    sessions.work = _repairs({"summary": "s", "proposal_set": [{"extra_envs": {"SGLANG_USE_AITER": "0"}}]})

    delivered = await bench.author(1, "the mandate")

    (change,) = delivered.patches
    assert (change.component, change.upstream_repo, change.upstream_ref) == ("sglang", UPSTREAM.repo, UPSTREAM.commit)
    assert delivered.config.envs == {"SGLANG_USE_AITER": "0"} and delivered.refusal == ""
    (spec,) = sessions.specs
    assert spec.gpus == 0 and not spec.mcp_servers and spec.cwd in delivered.sources
    assert str(spec.workspace / DONE_FILE) in (spec.workspace / "system_prompt.md").read_text(encoding="utf-8")
    assert "the mandate" in (spec.workspace / "prompt.md").read_text(encoding="utf-8")


async def test_a_kept_patch_is_in_the_next_worktree_and_lands_over_the_installed_package(
    tmp_path: Path, package: PackageBase, sessions: Sessions
) -> None:
    bench = await _bench(tmp_path, package)
    sessions.work = _repairs({})
    delivered = await bench.author(1, "the mandate")

    await bench.keep(delivered.change)
    seen: list[str] = []
    sessions.work = lambda worktree, workspace: seen.append((worktree / "python/sglang/srt/a.py").read_text())
    again = await bench.author(2, "the mandate")
    bench.land(tmp_path / "landed")

    assert seen == [REPAIRED] and again.patches == ()
    assert [patch.sha256 for patch in bench.accepted.component("sglang").patches] == [
        delivered.patches[0].add_patches[0].sha256
    ]
    assert (package.path / "srt" / "a.py").read_text(encoding="utf-8") == REPAIRED
    assert [path.read_text(encoding="utf-8") for path in (tmp_path / "landed").iterdir()] == [INSTALLED]


async def test_a_change_that_cannot_lie_over_the_installed_package_is_the_deliverables_refusal(
    tmp_path: Path, package: PackageBase, sessions: Sessions
) -> None:
    bench = await _bench(tmp_path, package)

    def repairs_a_file_that_moved_on(worktree: Path, workspace: Path) -> None:
        _repairs({})(worktree, workspace)
        (package.path / "srt" / "a.py").write_text("def load():\n    raise RuntimeError\n", encoding="utf-8")

    sessions.work = repairs_a_file_that_moved_on

    delivered = await bench.author(1, "the mandate")

    assert "does not lay over the installed packages" in delivered.refusal and delivered.patches == ()


@pytest.mark.parametrize(("done", "why"), [(None, "cannot be read"), ("[]", "must hold an object")])
async def test_a_session_without_a_readable_result_delivers_a_refusal(
    tmp_path: Path, package: PackageBase, sessions: Sessions, done: str | None, why: str
) -> None:
    bench = await _bench(tmp_path, package)
    if done is not None:
        sessions.work = lambda worktree, workspace: (workspace / DONE_FILE).write_text(done, encoding="utf-8")

    delivered = await bench.author(1, "the mandate")

    assert "the session's result was not taken" in delivered.refusal and why in delivered.refusal


async def test_the_installed_packages_are_laid_out_again_once_they_changed(
    tmp_path: Path, package: PackageBase, sessions: Sessions
) -> None:
    bench = await _bench(tmp_path, package)
    seen: list[str] = []
    sessions.work = lambda worktree, workspace: seen.append((worktree / "python/sglang/srt/a.py").read_text())
    await bench.author(1, "the mandate")

    (package.path / "srt" / "a.py").write_text(REPAIRED, encoding="utf-8")
    bench.source_changed()
    await bench.author(2, "the mandate")

    assert seen == [INSTALLED, REPAIRED]


async def test_after_an_install_the_bench_measures_in_a_new_session_that_carries_every_kept_change(
    tmp_path: Path, package: PackageBase, sessions: Sessions
) -> None:
    bench = await _bench(tmp_path, package)
    sessions.work = _repairs({})
    patch = (await bench.author(1, "the mandate")).change
    flag = RecipeDelta(config=ConfigDelta(server_args="--disable-cuda-graph"))
    await bench.keep(patch)
    await bench.keep(flag)
    kept = bench.accepted

    await bench.restack()
    run = await bench.test(RecipeDelta())
    seen: list[str] = []
    sessions.work = lambda worktree, workspace: seen.append((worktree / "python/sglang/srt/a.py").read_text())
    await bench.author(2, "the mandate")
    await bench.close()

    assert bench.accepted == kept and seen == [REPAIRED]
    assert run.result is not None and run.result.validity is Validity.SUCCEEDED
    assert run.directory is not None and run.directory.is_relative_to(tmp_path / "work-after-install")


async def test_a_test_is_measured_on_the_accepted_recipe_and_a_refused_change_says_why(
    tmp_path: Path, package: PackageBase, sessions: Sessions
) -> None:
    bench = await _bench(tmp_path, package)
    flag = RecipeDelta(config=ConfigDelta(server_args="--disable-cuda-graph"))
    unknown_patch = RecipeDelta(components=(ComponentChange("sglang", remove_patches=("patch/sglang/x.patch",)),))

    baseline = await bench.test(RecipeDelta())
    changed = await bench.test(flag)
    refused = await bench.test(unknown_patch)
    await bench.close()

    graded = grade_test(baseline, workload(), Records(tmp_path, tmp_path / "bringup"))
    assert graded.passed and graded.reading.value and graded.reading.accuracy == pytest.approx(0.93, abs=0.05)
    assert changed.result is not None and changed.result.validity is Validity.SUCCEEDED
    assert refused.result is None and "delta_not_applicable" in refused.refusal


def test_a_stage_is_the_measuring_half_of_a_session_whose_tests_carry_source_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repair is made of patches, files and installs: the stage's acceptance keeps source changes, in the stage's own
    session directory."""
    asked = workload("/models/model")
    for name in (*workload_environment(asked), SESSION_CARD_ENV):
        monkeypatch.setenv(name, "")
    layout = create_session(tmp_path, "model", Clock())
    setup = BenchSetup(layout, asked, LocalBlobStore(layout.blobs), "", "", EarlyStopMode.SHADOW)
    image = ActiveImage("registry.example/sglang:v1", IMAGE)
    host = MeasurementHost(Cards(), image, InferenceXCheckout(INFERENCEX_CLIENT_COMMIT, "/opt/tools/inferencex/client"))

    stage = stage_on(host, setup, base_launch())

    acceptance = stage.measured.toolbox
    assert (acceptance.source_changes, acceptance.session_dir) == (True, layout.root)  # type: ignore[attr-defined]
