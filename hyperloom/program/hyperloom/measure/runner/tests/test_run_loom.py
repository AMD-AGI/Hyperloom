# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A native model package through compilation, the runner, the grid and the round's real launch composer.

The round plays a synthetic server and client, recording the launch it would have run. No Python server loads the
runner's import watch.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from hyperloom.contracts.recipe import ComponentChange, ConfigDelta, RecipeDelta, apply
from hyperloom.measure.compile import COMPONENT_LAYOUTS, EnvironmentCompiler, LocalBlobStore, PatchApplyError
from hyperloom.measure.loom_package import take_loom_snapshot
from hyperloom.measure.manifest import ResultManifest
from hyperloom.measure.points import PointError, default_canonical, generate_points, generate_profile_point
from hyperloom.measure.runner.tests.test_run import _go, _sheet, _status, env, key  # noqa: F401 - fixtures
from hyperloom.measure.spec import Config
from hyperloom.measure.tests._recipes import IMAGE, clear_workload_env, git_patch, put_patch, write_tree
from hyperloom.measure.tests.bundle_factory import stage_into
from hyperloom.measure.user_tree import USER_TREE_ENV
from hyperloom.rounds.suite import rounds as suite_rounds
from hyperloom.rounds.tests.rehearsal import READY, LaunchAttempt, LaunchScenario, ScriptedRounds
from hyperloom.rounds.tests.test_suite_scriptable import _loom_session
from hyperloom.rounds.workload.workload_envs import WorkloadShape
from hyperloom.session.base import freeze_server_pins
from hyperloom.session.prelude_reader import launched_root
from inference_suite.compose import RoundFacts, compose
from inference_suite.contracts.launch import Launch, VersionCheck

PROGRAM = "program/llm.loom"
WEIGHTS = "parameter/weights.gguf"
DEPLOYMENT = '{"model":{"path":"model.json"},"name":"candidate"}\n'
PRESET = {
    "execution": {"rows": 4},
    "request": {"sampling": {"top_p": 0.95}},
    "workload": {"max_tokens": 128},
}


@pytest.fixture
def package(tmp_path, monkeypatch, env):
    clear_workload_env(monkeypatch, tmp_path)
    monkeypatch.setenv("FRAMEWORK", "loom")
    point, base = _loom_session(tmp_path)
    model = Path(point["benchmark"]["model"])
    card = json.loads((model / "model.json").read_text())
    card["presets"] = {"chat": PRESET}
    (model / "model.json").write_text(json.dumps(card) + "\n")
    write_tree(model, {PROGRAM: "stock\n", WEIGHTS: "weights", "tokenizer.json": "{}", "deployment.json": DEPLOYMENT})
    tree = take_loom_snapshot(model, tmp_path / "snapshot", COMPONENT_LAYOUTS["loom"])
    monkeypatch.setenv(USER_TREE_ENV, str(tree.directory))
    env[USER_TREE_ENV] = str(tree.directory)
    monkeypatch.setenv("MODEL_PATH", str(model))
    monkeypatch.setenv(suite_rounds.TOOL_CACHE_ENV, str(stage_into(tmp_path / "runner-cache")))
    monkeypatch.setattr(suite_rounds, "resolve_probe_python", lambda framework: sys.executable)
    monkeypatch.setattr(suite_rounds, "client_only_server_url", lambda: None)
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=64,
        frozen_base=base,
        model_path=str(tree.path),
        shape=WorkloadShape(),
    )
    return tree, canonical


def _request(tmp_path, package, purpose, changes):
    tree, canonical = package
    blobs = LocalBlobStore(tmp_path / "in" / "blobs")
    recipe = launched_root("loom", os.environ, IMAGE)
    delta = RecipeDelta()
    if changes:
        before = {path: (tree.path / path).read_text() for path in changes if (tree.path / path).is_file()}
        patch = git_patch(tmp_path / "up", {PROGRAM: "stock\n", **before}, changes)
        ref = put_patch(blobs, "candidate.patch", patch)
        delta = RecipeDelta(components=(ComponentChange("loom", add_patches=(ref,)),))
    if purpose == "final":
        recipe, delta = apply(recipe, delta), RecipeDelta()
    compiled = EnvironmentCompiler(blobs, IMAGE).compile(recipe, delta)
    (root,) = compiled.roots
    assert (root.kind, root.id, root.dist_version) == ("tree", "loom", tree.sha256)
    levels = (1, 64) if purpose == "final" else (64,)
    if purpose == "profile":
        points = generate_profile_point(compiled, canonical, tmp_path / "points")
    else:
        points = generate_points(
            compiled, canonical, tmp_path / "points", concurrency=levels, accuracy=purpose == "final"
        )
    sheet = _sheet(config=[Config.of(p.read_text()).to_document() for p in points], environment=compiled.to_document())
    sheet["meta"]["purpose"] = purpose
    sheet["procedure"]["base_launch"] = canonical.frozen_base.to_document()
    if purpose == "profile":
        sheet["kind"] = purpose
        sheet["procedure"]["rounds"]["warmup"] = 0
    if purpose == "final":
        sheet["procedure"].update(prep="conc_sweep", accuracy=True)
    return sheet


def _play(monkeypatch, base, *, wrong_model=None, server_log=""):
    launches = []

    def run_round(config, *, cancel=None):
        if wrong_model is not None:
            config = replace(config, server=replace(config.server, model_path=str(wrong_model)))
        launch = compose(config, base, RoundFacts("0" * 64, "0.3.0", VersionCheck.NOT_APPLICABLE))
        assert isinstance(launch, Launch), launch
        launches.append(launch)
        attempt = LaunchAttempt(
            outcome=READY,
            server_log=server_log,
            metrics={"output_throughput": 42.0, "completed_requests": 64},
            eval_scores={"exact_match,strict-match": 0.9} if config.eval.enabled else None,
        )
        return ScriptedRounds(LaunchScenario((attempt,)), launch=launch).run_round(config, cancel=cancel)

    monkeypatch.setattr(suite_rounds, "run_round", run_round)
    return launches


@pytest.mark.parametrize(
    ("purpose", "patched"), [("baseline", False), ("explore", True), ("final", False), ("final", True)]
)
def test_the_native_server_and_client_use_the_tests_package(tmp_path, env, monkeypatch, package, purpose, patched):
    tree, canonical = package
    card = json.loads((tree.path / "model.json").read_text())
    card["presets"]["chat"]["execution"]["rows"] = 8
    deployment = DEPLOYMENT.replace('"name"', '"definition":{"pending_requests":128},"name"')
    changes = {PROGRAM: "patched\n", "deployment.json": deployment, "model.json": json.dumps(card, sort_keys=True)}
    if not patched:
        changes = {}
    sheet = _request(tmp_path, package, purpose, changes)
    (tree.origin / PROGRAM).write_text("later operator edit\n")
    (tree.origin / "tokenizer.json").write_text('{"changed":true}')
    launches = _play(monkeypatch, canonical.frozen_base)

    assert _go(tmp_path, env, sheet) == 0, _status(tmp_path)

    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["outcome"]["returncode"] == 0, manifest["outcome"]
    assert manifest["surface_sha256"] == canonical.surface.sha256
    copy = tmp_path / "scratch" / "test" / "farm" / "loom"
    model = copy / "deployment.json"
    assert len(launches) >= len(sheet["config"])
    for launch in launches:
        assert launch.argv[0] == "loom-serve" and f"--model={model}" in launch.argv
        assert not any(arg.startswith(("--print_device_statistics", "--device_profiling_")) for arg in launch.argv)
        assert launch.env["MODEL_PATH"] == str(copy)
    for index in range(len(sheet["config"])):
        point = yaml.safe_load((copy.parents[1] / f"point_{index}.yaml").read_text())["benchmark"]
        assert point["model"] == point["envs"]["MODEL_PATH"] == str(copy)
    assert (copy / PROGRAM).read_text() == changes.get(PROGRAM, "stock\n")
    assert (tree.path / PROGRAM).read_text() == "stock\n"
    assert (copy / "tokenizer.json").read_text() == "{}"
    assert (copy / WEIGHTS).samefile(tree.origin / WEIGHTS)


@pytest.mark.parametrize(
    "edit", [{"tokenizer.json": '{"changed":true}'}, {"config.json": "{}"}, {"generation_config.json": "{}"}]
)
def test_an_edit_of_the_operators_package_changes_no_later_tests_surface(tmp_path, env, monkeypatch, package, edit):
    tree, canonical = package
    write_tree(tree.origin, edit)
    sheet = _request(tmp_path, package, "explore", {PROGRAM: "patched\n"})
    _play(monkeypatch, canonical.frozen_base)

    assert _go(tmp_path, env, sheet) == 0, _status(tmp_path)
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["outcome"]["returncode"] == 0, manifest["outcome"]
    assert manifest["surface_sha256"] == canonical.surface.sha256


@pytest.mark.parametrize(
    "preset",
    [
        {**PRESET, "request": {"sampling": {"top_p": 0.5}}},
        {**PRESET, "workload": {"max_tokens": 1}},
        {**PRESET, "execution": {"rows": 8, "max_tokens": 1}},
        {"execution": {"rows": 8}},
    ],
)
def test_a_patch_cannot_change_or_remove_preset_defaults(tmp_path, env, package, preset):
    tree, _ = package
    card = json.loads((tree.path / "model.json").read_text())
    card["presets"]["chat"] = preset
    with pytest.raises(PatchApplyError, match="model.json presets"):
        _request(tmp_path, package, "explore", {"model.json": json.dumps(card)})


@pytest.mark.parametrize(
    "setting", [{"model": {"path": "model.json", "preset": "other"}}, {"definition": {"max_tokens": 1}}]
)
def test_a_deployment_cannot_switch_presets_or_override_the_token_limit(tmp_path, env, package, setting):
    deployment = {**json.loads(DEPLOYMENT), **setting}
    with pytest.raises(PatchApplyError, match="deployment.json"):
        _request(tmp_path, package, "final", {"deployment.json": json.dumps(deployment)})


@pytest.mark.parametrize("preset", [(), ("--preset", "chat")])
def test_the_session_holds_the_loom_preset_even_without_operator_pins(tmp_path, package, preset):
    _, canonical = package
    base = canonical.frozen_base
    canonical = replace(canonical, frozen_base=replace(base, args=(*base.args, *preset)))
    pins = freeze_server_pins(tmp_path, canonical, ())
    assert pins.args == preset
    assert pins.unset == (() if preset else ("--preset",))
    assert freeze_server_pins(tmp_path, canonical, ("preset",)) == pins


@pytest.mark.parametrize("args", ["--print_device_statistics=true", "--device_profiling_mode=dispatch-events"])
def test_a_measured_recipe_cannot_enable_hal_instrumentation(tmp_path, package, args):
    _, canonical = package
    compiler = EnvironmentCompiler(LocalBlobStore(tmp_path / "blobs"), IMAGE)
    delta = RecipeDelta(config=ConfigDelta(server_args=args))
    compiled = compiler.compile(launched_root("loom", os.environ, IMAGE), delta)
    with pytest.raises(
        PointError,
        match="reserved for profile tests, not the measured launch: (print-device-statistics|device-profiling-mode) is set",
    ):
        generate_points(compiled, canonical, tmp_path / "points")


def test_loom_profile_collects_shutdown_statistics_without_torch(tmp_path, env, monkeypatch, package):
    _, canonical = package
    sheet = _request(tmp_path, package, "profile", {PROGRAM: "candidate\n"})
    log = "IREE HAL device statistics:\nsession=0 dispatch q4k count=4 total=8.00 ms avg=2.00 ms\n"
    launches = _play(monkeypatch, canonical.frozen_base, server_log=log)
    assert _go(tmp_path, env, sheet) == 0, _status(tmp_path)
    manifest = ResultManifest.from_bytes((tmp_path / "out/manifest.json").read_bytes())
    assert manifest.outcome.returncode == 0, manifest.outcome
    assert manifest.surface_sha256 == canonical.surface.sha256
    assert "profile/loom-hal.json" in {entry.path for entry in manifest.files}
    (launch,) = launches
    assert "--print_device_statistics=true" in launch.argv
    assert "--device_profiling_mode=dispatch-events,executable-metadata" in launch.argv
    assert "--device_profiling_flush_interval_ms=5" in launch.argv
    assert launch.env.get("PROFILE") != "1"
    assert (Path(launch.env["MODEL_PATH"]) / PROGRAM).read_text() == "candidate\n"
    trace = tmp_path / "out/files/profile/loom-hal.json"
    assert json.loads(trace.read_text())["dispatches"] == {"q4k": {"count": 4, "total_ms": 8.0}}


def test_loom_profile_without_statistics_is_not_a_success(tmp_path, env, monkeypatch, package):
    _, canonical = package
    sheet = _request(tmp_path, package, "profile", {})
    queues_only = (
        "IREE HAL device statistics:\n  dispatch_function_total=0 ns\n  session=1 host_queue p=0 q=0 execute\n"
    )
    _play(monkeypatch, canonical.frozen_base, server_log=queues_only)
    assert _go(tmp_path, env, sheet) == 0, _status(tmp_path)
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert manifest["outcome"]["returncode"] != 0
    assert not list((tmp_path / "out").rglob("loom-hal.json"))


@pytest.mark.parametrize("path", ["tokenizer.json", "generation_config.json", WEIGHTS])
def test_a_loom_patch_cannot_change_fixed_inputs(tmp_path, package, path):
    with pytest.raises(PatchApplyError, match=path):
        _request(tmp_path, package, "explore", {path: "replacement\n"})


def test_a_loom_baseline_without_a_tree_cannot_serve_the_original_package(tmp_path, env, package):
    sheet = _request(tmp_path, package, "baseline", {})
    sheet["environment"]["roots"] = []

    assert _go(tmp_path, env, sheet) == 3
    assert "model package" in _status(tmp_path)["message"]


def test_a_patched_deployment_cannot_redirect_the_server_to_the_original_model(tmp_path, env, package):
    tree, _ = package
    redirect = DEPLOYMENT.replace("model.json", str(tree.origin / "model.json"))
    with pytest.raises(PatchApplyError, match="deployment.json"):
        _request(tmp_path, package, "explore", {"deployment.json": redirect})


def test_the_runner_still_refuses_a_package_the_compile_did_not_check(tmp_path, env, monkeypatch, package):
    tree, _ = package
    monkeypatch.setattr("hyperloom.measure.compile._check_model_package", lambda root, blobs: None)
    redirect = DEPLOYMENT.replace("model.json", str(tree.origin / "model.json"))
    sheet = _request(tmp_path, package, "explore", {"deployment.json": redirect})

    assert _go(tmp_path, env, sheet) == 3
    assert "deployment.json" in _status(tmp_path)["message"]


def test_a_round_that_launched_the_original_package_is_not_a_candidate_measurement(tmp_path, env, monkeypatch, package):
    tree, canonical = package
    sheet = _request(tmp_path, package, "explore", {PROGRAM: "patched\n"})
    _play(monkeypatch, canonical.frozen_base, wrong_model=tree.origin)

    assert _go(tmp_path, env, sheet) == 0, _status(tmp_path)

    outcome = json.loads((tmp_path / "out" / "manifest.json").read_text())["outcome"]
    assert outcome["failure_class"] == "infra" and outcome["failure_reason"].startswith("inert_patch:"), outcome
    assert str(tree.origin) in outcome["failure_reason"]
