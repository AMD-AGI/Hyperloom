# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The launch script of the commit FINAL chose is the launch a test of that commit is seeded with at the primary
concurrency, less what a launch file cannot carry, and a session given it as ``--reference-script`` freezes that
launch as its base."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import pytest

from hyperloom.contracts.recipe import ComponentPatches, ConfigDelta, LaunchConfig, PatchRef, Recipe, RecipeDelta
from hyperloom.measure.points import MEASUREMENT_SEED, default_canonical, generate_points, launch_carriers
from hyperloom.measure.tests._recipes import IMAGE, clear_workload_env
from hyperloom.measure.tests.test_points import agentx_source, environment, load
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.orchestrator.actions.executors.tests.test_suite_accuracy_round import _agentx_base
from hyperloom.orchestrator.actions.executors.workload._workload_envs import default_baseline_config
from hyperloom.orchestrator.state.base_launch import freeze_base
from hyperloom_multibranch.blackboard.knowledge.final_launch import (
    NO_FINAL_CHOICE,
    ChosenLaunch,
    final_launch_script,
    write_launch_script,
)
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from hyperloom_multibranch.scheduling.session_base import freeze_session_base
from hyperloom_multibranch.scheduling.settings import InferenceXShape, KernelOptimizer, Workload
from inference_suite.argv import split_args_preserving_json
from inference_suite.contracts import BaseLaunch, SourcePointLaunch
from inference_suite.recipe import sources

MODEL = "/models/Llama-3.1-8B-Instruct"
COMMIT = "4f0c2d1"
SESSION = "MB-20260101T000000Z-0a1b2c3d"
#: A launch each framework's script starts on two cards (llama.cpp reads every launch as TP 1), a flag of its own.
LAUNCHES = {
    "sglang": (2, f"python3 -m sglang.launch_server --model-path {MODEL} --tp 2 --mem-fraction-static 0.7"),
    "vllm": (2, f"vllm serve {MODEL} --tensor-parallel-size 2 --max-num-seqs 64"),
    "atom": (2, f"python3 -m atom.entrypoints.openai_server --model {MODEL} -tp 2 --kv_cache_dtype fp8"),
    "llamacpp": (1, "llama-server -m /models/llama.gguf --n-gpu-layers 99"),
}
CHANGE = LaunchConfig(server_args='--chat-template-kwargs {"enable_thinking":false}', envs={"HSA_XNACK": "1"})


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No recipe source is read, and the renderer's process environment names no workload."""

    def unread(*_: object) -> NoReturn:
        raise AssertionError("a recipe source was read")

    monkeypatch.setattr(sources, "_inferencex", unread)
    clear_workload_env(monkeypatch, tmp_path)


def _workload(framework: str, tp: int) -> Workload:
    model = "/models/llama.gguf" if framework == "llamacpp" else MODEL
    return Workload(model, framework, tp, 16, "fp8", "mi355x", KernelOptimizer.FORGE, InferenceXShape(1024, 512))


def _chosen(launch: LaunchConfig = CHANGE, conc: int = 16, **recipe: object) -> ChosenLaunch:
    return ChosenLaunch(SESSION, COMMIT, Recipe(base_image_digest=IMAGE, launch=launch, **recipe), conc)


def _frozen(tmp_path: Path, framework: str, script: str) -> BaseLaunch:
    """The base a session of ``framework`` freezes from the launch file ``script``."""
    tp, _ = LAUNCHES[framework]
    path = tmp_path / f"{framework}-{len(list(tmp_path.iterdir()))}.sh"
    path.write_text(script)
    return freeze_session_base(tmp_path / f"{path.stem}-toolbox", _workload(framework, tp), str(path)).launch


@pytest.mark.parametrize("framework", sorted(LAUNCHES))
def test_a_session_given_the_script_freezes_the_launch_it_states(tmp_path: Path, framework: str) -> None:
    base = _frozen(tmp_path, framework, LAUNCHES[framework][1] + "\nexport AITER_LOG_LEVEL=WARNING\n")

    script = final_launch_script(base, _chosen())
    again = _frozen(tmp_path, framework, script.text)

    assert script.unread == ""
    assert again.args == (*base.args, "--chat-template-kwargs", '{"enable_thinking":false}')
    assert again.env == {"AITER_LOG_LEVEL": "WARNING", "HSA_XNACK": "1"}
    assert (again.topology, again.model.path) == (base.topology, base.model.path)


def test_a_recipe_variable_the_freeze_refuses_is_a_caveat_of_the_script(tmp_path: Path) -> None:
    base = _frozen(tmp_path, "sglang", LAUNCHES["sglang"][1])

    script = final_launch_script(base, _chosen(LaunchConfig(envs={"TMPDIR": "/scratch", "HSA_XNACK": "1"})))

    assert script.unread == "a session refuses a base launch that sets TMPDIR"
    assert "export TMPDIR=/scratch" in script.text and "takes it as --reference-script" not in script.text
    with pytest.raises(PeersUnavailable, match="the base launch sets env TMPDIR"):
        _frozen(tmp_path, "sglang", script.text)


def test_a_base_whose_args_spell_no_topology_gets_its_flags(tmp_path: Path) -> None:
    """A base taken from a recipe source holds its topology apart from its args."""
    base = _frozen(tmp_path, "sglang", LAUNCHES["sglang"][1])
    base = replace(base, args=("--mem-fraction-static", "0.7"))

    again = _frozen(tmp_path, "sglang", final_launch_script(base, _chosen(LaunchConfig())).text)

    assert again.args == ("--mem-fraction-static", "0.7", "--tensor-parallel-size", "2")
    assert again.topology == base.topology


def _measured(point: Path) -> tuple[list[str], dict[str, str]]:
    """The server argv and variables the point of a test launches with."""
    envs, carried = launch_carriers(load(point))
    return split_args_preserving_json(carried), {name: str(value) for name, value in envs.items()}


def _stated(script: str) -> tuple[list[str], dict[str, str]]:
    """The flags after the model and the exports a launch script states."""
    exports = dict(line.removeprefix("export ").split("=", 1) for line in script.splitlines() if line[:7] == "export ")
    command = script.split("\n\n", 1)[1].replace("\\\n", " ")
    return split_args_preserving_json(command)[5:], exports


def test_the_script_states_what_a_test_of_the_recipe_launches_at_the_primary_concurrency(tmp_path: Path) -> None:
    """Less the engine seed the measurement pins and the stall watchdog its renderer sets; the test's variables hold
    the script's among the workload's own."""
    by_conc = {4: ("--tp", "2", "--cuda-graph-max-bs", "4"), 32: ("--tp", "2", "--cuda-graph-max-bs", "32")}
    launches = tuple(SourcePointLaunch(conc, args, {"SGLANG_USE_AITER": str(conc)}) for conc, args in by_conc.items())
    base = _agentx_base(golden=None)
    base = replace(
        base,
        args=by_conc[32],
        topology=replace(base.topology, tp=2),
        point=replace(base.point, source_concs=(4, 32), source_launches=launches),
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=4,
        config_path=default_baseline_config(),
        model_path=str(model),
        frozen_base=base,
    )
    launch = LaunchConfig("--cuda-graph-max-bs 32 --enable-torch-compile", {"HSA_XNACK": "1"})
    delta = RecipeDelta(config=ConfigDelta(server_args=launch.server_args, envs=launch.envs))

    (point,) = generate_points(
        environment(LocalBlobStore(tmp_path / "blobs"), tmp_path, delta=delta), canonical, tmp_path / "points"
    )

    args, env = _stated(final_launch_script(base, _chosen(launch, conc=4)).text)
    measured_args, measured_env = _measured(point)
    harness = ["--random-seed", str(MEASUREMENT_SEED), "--watchdog-timeout", "1800"]
    assert [*args, *harness] == measured_args
    assert env == {"HSA_XNACK": "1", "SGLANG_USE_AITER": "4"} and env.items() <= measured_env.items()


def test_an_agentx_script_leaves_out_the_golden_layer_and_what_the_recipe_removes(tmp_path: Path) -> None:
    """Less the golden layer, the pinned seed and the variable a test's environment adds for its tuned-config log; the
    script spells the topology the test takes from its workload."""
    base = _agentx_base()
    base = replace(base, topology=replace(base.topology, tp=2), args=(*base.args, "--enable-dp-attention"))
    golden = base.golden_al
    assert golden is not None and golden.args and golden.env
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=agentx_source(tmp_path / "bench" / "benchmark.yaml", 32),
        model_path=str(model),
        frozen_base=base,
    )
    launch = LaunchConfig("--max-running-requests 77", {"HSA_XNACK": "1"}, ("--enable-dp-attention",))
    delta = RecipeDelta(
        config=ConfigDelta(server_args=launch.server_args, envs=launch.envs, remove_args=launch.remove_args)
    )

    (point,) = generate_points(
        environment(LocalBlobStore(tmp_path / "blobs"), tmp_path, delta=delta), canonical, tmp_path / "points"
    )

    script = final_launch_script(base, _chosen(launch, conc=32))
    args, env = _stated(script.text)
    measured_args, measured_env = _measured(point)
    assert "--enable-dp-attention" not in args and "hyperloom-launch-controls" not in script.text
    topology = ["--tensor-parallel-size", "2"]  # a test takes its TP from the workload, a launch file from the flags
    assert sorted([*args, *golden.args, "--random-seed", str(MEASUREMENT_SEED)]) == sorted([*measured_args, *topology])
    assert {**env, **golden.env, "AITER_LOG_TUNED_CONFIG": "1"} == measured_env
    assert script.unread == ""


def test_a_recipe_with_patches_is_named_as_more_than_the_script_rebuilds(tmp_path: Path) -> None:
    base = _frozen(tmp_path, "sglang", LAUNCHES["sglang"][1])
    patched = ComponentPatches(
        "sglang",
        "https://github.com/sgl-project/sglang",
        "a" * 40,
        (PatchRef("patch/sglang/0001-fuse.patch", "b" * 64),),
    )

    script = final_launch_script(base, _chosen(components=(patched,), unexpressed=("setup_commands:pip-install-fuse",)))

    head = [line for line in script.text.splitlines() if line.startswith("#")]
    assert any("does not rebuild the measured environment" in line for line in head)
    assert any("patch sglang: patch/sglang/0001-fuse.patch" in line for line in head)
    assert any("unexpressed: setup_commands:pip-install-fuse" in line for line in head)
    assert any(COMMIT in line and SESSION in line for line in head) and any(base.digest() in line for line in head)


def _layout(tmp_path: Path, base: BaseLaunch | None) -> SessionLayout:
    layout = SessionLayout(tmp_path / SESSION)
    layout.final.mkdir(parents=True)
    if base is not None:
        freeze_base(layout.toolbox, base)
    return layout


def test_close_writes_the_script_over_the_one_an_earlier_close_left(tmp_path: Path) -> None:
    base = _frozen(tmp_path, "sglang", LAUNCHES["sglang"][1])
    layout = _layout(tmp_path, base)
    layout.launch_script.write_text("stale\n")

    written = write_launch_script(layout.launch_script, layout.toolbox, _chosen())

    assert (written.status, written.path, written.reference_caveat) == ("finished", layout.launch_script, "")
    assert layout.launch_script.read_text() == final_launch_script(base, _chosen()).text


def test_a_session_without_a_final_choice_keeps_no_script(tmp_path: Path) -> None:
    layout = _layout(tmp_path, None)
    layout.launch_script.write_text("stale\n")

    skipped = write_launch_script(layout.launch_script, layout.toolbox, None)

    assert (skipped.status, skipped.reason, skipped.path) == ("skipped", NO_FINAL_CHOICE, None)
    assert not layout.launch_script.exists()


def test_a_script_that_cannot_be_written_is_reported_failed_and_none_is_left(tmp_path: Path) -> None:
    layout = _layout(tmp_path, _frozen(tmp_path, "sglang", LAUNCHES["sglang"][1]))
    layout.launch_script.write_text("stale\n")
    (layout.toolbox / "base_launch.json").write_text("{}")

    failed = write_launch_script(layout.launch_script, layout.toolbox, _chosen())

    assert failed.status == "failed" and "BaseLaunch" in failed.reason and failed.path is None
    assert not layout.launch_script.exists()
