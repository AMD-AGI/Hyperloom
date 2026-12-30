# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from hyperloom.common.benchmark_config import read_benchmark_point
from hyperloom.common.outside_facts import AITER_LOG_TUNED_CONFIG_ENV
from hyperloom.common.outside_facts.rule_pack import default_pack
from hyperloom.contracts.measurement import AttachmentRef, Purpose, TestKind, TestRequest
from hyperloom.contracts.recipe import ConfigDelta, KernelArtifact, KernelKind, RecipeDelta
from hyperloom.launch.agentx_benchmark import AgentXWorkload, write_agentx_benchmark
from hyperloom.measure.compile import (
    BaseImageMismatchError,
    EnvironmentCompiler,
    LocalBlobStore,
    PackageBase,
)
from hyperloom.rounds.shipped_configs import SHIPPED_CONFIGS_DIR
from hyperloom.measure import points
from hyperloom.measure.points import (
    AGENTX_PROFILE_STEPS,
    CANONICAL_FILE,
    MEASUREMENT_SEED,
    PointError,
    QualityGate,
    accept_measurement,
    default_canonical,
    generate_points,
    generate_profile_point,
    launch_carriers,
    served_launch,
)
from hyperloom.measure.points import _limit_agentx_capture, _seeded
from hyperloom.launch.server_pins import ServerPins
from hyperloom.measure.surface import MeasurementSurface, SurfaceViolation
from hyperloom.measure.tests._recipes import IMAGE, clear_workload_env, recipe_with, sha
from hyperloom.rounds.workload.workload_envs import (
    BenchmarkTarget,
    default_baseline_config,
    LaunchLayer,
    materialize_benchmark_config,
    materialize_config_with_envs,
    MaterializeOptions,
    WorkloadShape,
)
from hyperloom.rounds.suite.config import suite_config
from hyperloom.rounds.agentx_point import enable_profile
from hyperloom.rounds.tests._agentx_point import agentx_base
from hyperloom.rounds.tests.test_suite_config import _settings
from hyperloom.launch.frozen_base import server_base
from hyperloom.launch.tests._frozen_base import freeze_base
from inference_suite.contracts import SourcePointLaunch

SERVER_ARGS = "--max-running-requests 77 --enable-dp-attention"
#: The recipe's launch as a point runs it: with the engine seed pinned, since neither the recipe nor the base names one.
SEEDED_ARGS = f"{SERVER_ARGS} --random-seed {MEASUREMENT_SEED}"


@pytest.fixture(autouse=True)
def clean_process_env(monkeypatch, tmp_path):
    """The renderer reads the workload from the process environment; start from a known, empty one."""

    clear_workload_env(monkeypatch, tmp_path)


@pytest.fixture()
def model(tmp_path):
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text("{}")
    return path


@pytest.fixture()
def canonical(tmp_path, model):
    return default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=default_baseline_config(),
        model_path=str(model),
        shape=WorkloadShape(),
    )


@pytest.fixture()
def blobs(tmp_path):
    return LocalBlobStore(tmp_path / "blobs")


def agentx_source(path: Path, conc: int) -> Path:
    """The benchmark YAML an AgentX session at ``conc`` binds, written as the session writes it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    write_agentx_benchmark(
        path,
        AgentXWorkload(framework="sglang", model="Qwen/Qwen3-8B", precision="fp8", tp=2, ep=1, conc=conc),
    )
    return path


def environment(blobs, tmp_path, recipe=None, delta=None):
    base = PackageBase("sglang", tmp_path, None, None)
    return EnvironmentCompiler(blobs=blobs, active_image_digest=IMAGE, locator=lambda _l: base).compile(
        recipe or recipe_with(), delta or RecipeDelta()
    )


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def test_one_point_per_concurrency_with_run_eval_and_launch_from_the_request(canonical, blobs, tmp_path):
    delta = RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS, envs={"HSA_FORCE_FINE_GRAIN_PCIE": "1"}))
    env = environment(blobs, tmp_path, delta=delta)

    points = generate_points(env, canonical, tmp_path / "points", concurrency=(8, 64), accuracy=True)

    configs = [load(path) for path in points]
    assert [c["benchmark"]["envs"]["CONC"] for c in configs] == ["8", "64"]
    assert {c["benchmark"]["envs"]["RUN_EVAL"] for c in configs} == {"true"}
    envs = configs[0]["benchmark"]["envs"]
    assert envs["HSA_FORCE_FINE_GRAIN_PCIE"] == "1"
    assert "--max-running-requests 77" in envs["EXTRA_SGLANG_ARGS"]


def test_a_point_is_named_by_its_place_and_level_and_the_profile_point_by_its_kind(canonical, blobs, tmp_path):
    env = environment(blobs, tmp_path)

    points = generate_points(env, canonical, tmp_path / "points", concurrency=(8, 64))
    profile = generate_profile_point(env, canonical, tmp_path / "profile")

    assert points == (tmp_path / "points" / "point-0-c8.yaml", tmp_path / "points" / "point-1-c64.yaml")
    assert profile == (tmp_path / "profile" / "point-profile.yaml",)
    assert sorted(p.name for p in (tmp_path / "points").iterdir()) == ["point-0-c8.yaml", "point-1-c64.yaml"]
    assert [p.name for p in (tmp_path / "profile").iterdir()] == ["point-profile.yaml"]


def test_run_eval_follows_the_request_and_concurrency_defaults_to_the_primary_point(canonical, blobs, tmp_path):
    (point,) = generate_points(environment(blobs, tmp_path), canonical, tmp_path / "points")

    envs = load(point)["benchmark"]["envs"]
    assert (envs["RUN_EVAL"], envs["CONC"]) == ("false", "32")


def test_kernel_table_reaches_the_yaml_as_an_attachment_placeholder(canonical, blobs, tmp_path):
    blobs.put(b"table")
    artifact = KernelArtifact(
        KernelKind.GEMM,
        "bf16",
        "kernel/g.csv",
        sha(b"table"),
        {"load": {"via": "env_file", "env": "AITER_CONFIG_GEMM_BF16"}},
    )
    env = environment(blobs, tmp_path, delta=RecipeDelta(add_kernels=(artifact,)))

    (point,) = generate_points(env, canonical, tmp_path / "points")

    value = load(point)["benchmark"]["envs"]["AITER_CONFIG_GEMM_BF16"]
    assert value == "${HL_ATTACH:" + env.attachments[0].id + "}"


@pytest.mark.parametrize("name", ["ISL", "HYPERLOOM_EVAL_LIMIT", "RUN_EVAL", "NUM_PROMPTS", "DATASET_PATH"])
def test_recipe_that_sets_a_workload_or_eval_variable_is_refused_before_rendering(canonical, blobs, tmp_path, name):
    delta = RecipeDelta(config=ConfigDelta(envs={name: "1"}))
    env = environment(blobs, tmp_path, delta=delta)

    with pytest.raises(SurfaceViolation, match=name):
        generate_points(env, canonical, tmp_path / "points")
    assert not list((tmp_path / "points").glob("*.yaml"))


@pytest.mark.parametrize("profile", [False, True])
def test_a_recipe_that_sets_a_variable_the_session_pins_for_every_point_is_refused_before_rendering(
    canonical, blobs, tmp_path, profile
):
    pinned = replace(canonical, pinned_envs=frozenset({"CUSTOM_DIR", "STEPS"}))
    env = environment(blobs, tmp_path, delta=RecipeDelta(config=ConfigDelta(envs={"STEPS": "8", "OTHER": "1"})))
    generate = generate_profile_point if profile else generate_points

    with pytest.raises(SurfaceViolation, match="the launch environment sets STEPS, which the session pins"):
        generate(env, pinned, tmp_path / "points")
    assert not list((tmp_path / "points").glob("*.yaml"))
    generate_points(env, canonical, tmp_path / "unpinned")


@pytest.mark.parametrize(
    ("name", "value"),
    [("HYPERLOOM_EVAL_LIMIT", "5"), ("DATASET_PATH", "prompts.jsonl")],
)
def test_a_point_whose_surface_drifted_from_the_canonical_one_is_refused(
    canonical, blobs, tmp_path, monkeypatch, name, value
):
    env = environment(blobs, tmp_path)
    if name == "DATASET_PATH":
        (tmp_path / value).write_text('{"prompt": "a"}\n')
        value = str(tmp_path / value)
    monkeypatch.setenv(name, value)

    with pytest.raises(SurfaceViolation, match="changes the measurement surface"):
        generate_points(env, canonical, tmp_path / "points")


@pytest.fixture()
def dataset(tmp_path, monkeypatch):
    """A 39-prompt dataset the session's shell exports; request it before ``canonical``, which renders with it."""
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps({"prompt": f"question {index}"}) + "\n" for index in range(39)))
    monkeypatch.setenv("DATASET_PATH", str(path))
    return path


def _num_prompts(path: Path) -> int:
    return load(path)["benchmark"]["envs"]["NUM_PROMPTS"]


def test_every_point_of_a_dataset_session_sends_the_whole_file_at_any_concurrency(dataset, canonical, blobs, tmp_path):
    paths = generate_points(environment(blobs, tmp_path), canonical, tmp_path / "points", concurrency=(1, 32, 64))

    assert [_num_prompts(path) for path in (tmp_path / "canonical" / CANONICAL_FILE, *paths)] == [39] * 4
    # A runner renders the point again where the file may not be: the point's own count stands.
    dataset.unlink()
    assert (
        _num_prompts(
            materialize_config_with_envs(
                paths[0], tmp_path / "again", options=MaterializeOptions(shape=WorkloadShape())
            )
        )
        == 39
    )


def test_a_dataset_this_host_cannot_count_refuses_the_canonical_and_the_request(dataset, canonical, blobs, tmp_path):
    dataset.write_text('{"text": "no prompt"}\n')

    with pytest.raises(PointError, match=f"{dataset} cannot be counted on this host.*{dataset}:1 holds no 'prompt'"):
        generate_points(environment(blobs, tmp_path), canonical, tmp_path / "points")
    with pytest.raises(PointError, match=str(dataset)):
        default_canonical(
            tmp_path / "again", primary_concurrency=32, config_path=default_baseline_config(), shape=WorkloadShape()
        )
    assert not list((tmp_path / "points").glob("*.yaml"))


def test_a_launch_variable_the_renderer_drops_is_refused(canonical, blobs, tmp_path):
    delta = RecipeDelta(config=ConfigDelta(envs={"LD_PRELOAD": "/x.so"}))
    env = environment(blobs, tmp_path, delta=delta)

    with pytest.raises(PointError, match="dropped or changed launch variables LD_PRELOAD"):
        generate_points(env, canonical, tmp_path / "points")


@pytest.mark.parametrize("levels", [(0,), (4, 4), (-1,)])
def test_concurrency_must_be_distinct_positive_integers(canonical, blobs, tmp_path, levels):
    with pytest.raises(PointError, match="distinct positive integers"):
        generate_points(environment(blobs, tmp_path), canonical, tmp_path / "points", concurrency=levels)


def request_for(delta: RecipeDelta, **kwargs) -> TestRequest:
    return TestRequest(
        kind=TestKind.TEST, purpose=Purpose.EXPLORE, branch_id="b1", parent_commit="c" * 40, delta=delta, **kwargs
    )


def test_acceptance_compiles_and_generates_points_for_a_request(canonical, blobs, tmp_path):
    compiler = EnvironmentCompiler(blobs, IMAGE, locator=lambda _l: PackageBase("sglang", tmp_path, None, None))
    delta = RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS))
    request = request_for(delta, concurrency=(16,), accuracy=True)

    accepted = accept_measurement(request, recipe_with(), compiler, canonical, tmp_path / "points")

    assert accepted.environment.recipe.launch.server_args == SERVER_ARGS
    envs = load(accepted.points[0])["benchmark"]["envs"]
    assert (envs["CONC"], envs["RUN_EVAL"]) == ("16", "true")


def test_acceptance_refuses_a_request_on_another_image_before_generating_anything(canonical, blobs, tmp_path):
    compiler = EnvironmentCompiler(blobs, "sha256:" + "e" * 64)

    with pytest.raises(BaseImageMismatchError):
        accept_measurement(request_for(RecipeDelta()), recipe_with(), compiler, canonical, tmp_path / "points")
    assert not (tmp_path / "points").exists()


# --- profile points ------------------------------------------------------------------------------------------------


def test_a_profile_point_carries_the_profiler_settings_and_the_recipes_launch(canonical, blobs, tmp_path):
    delta = RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS, envs={"HSA_FORCE_FINE_GRAIN_PCIE": "1"}))

    (point,) = generate_profile_point(environment(blobs, tmp_path, delta=delta), canonical, tmp_path / "points")

    config = load(point)
    envs = config["benchmark"]["envs"]
    assert config["benchmark"]["profiler"]["torch_profiler"]["enabled"] is True
    assert envs["PROFILE"] == "1" and json.loads(envs["PROFILE_EXTRA_BODY"])["num_steps"] > 0
    assert "--enable-profile-cuda-graph" in envs["EXTRA_SGLANG_ARGS"]
    assert "--max-running-requests 77" in envs["EXTRA_SGLANG_ARGS"], "the profile runs the candidate's launch"
    assert envs["HSA_FORCE_FINE_GRAIN_PCIE"] == "1"
    assert (envs["CONC"], envs["RUN_EVAL"]) == ("32", "false")


def _seed_values(text: str) -> list[str]:
    tokens = text.split()
    return [tokens[i + 1] for i, token in enumerate(tokens[:-1]) if token == "--random-seed"]


def test_every_point_and_the_profile_point_pin_the_engine_seed_the_recipe_leaves_unset(canonical, blobs, tmp_path):
    env = environment(blobs, tmp_path, delta=RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS)))

    points = generate_points(env, canonical, tmp_path / "points", concurrency=(8, 64))
    (profile,) = generate_profile_point(env, canonical, tmp_path / "profile")

    for point in (*points, profile):
        extra = load(point)["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"]
        assert _seed_values(extra) == [str(MEASUREMENT_SEED)], f"{point.name} launches with a fixed seed: {extra}"
        assert "--max-running-requests 77" in extra


@pytest.mark.parametrize("spelled", ["--random-seed 7", "--random_seed 7"])
def test_a_seed_the_recipe_names_is_the_one_the_point_launches_with(canonical, blobs, tmp_path, spelled):
    delta = RecipeDelta(config=ConfigDelta(server_args=f"{SERVER_ARGS} {spelled}"))

    (point,) = generate_points(environment(blobs, tmp_path, delta=delta), canonical, tmp_path / "points")

    extra = load(point)["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"]
    assert spelled in extra
    assert _seed_values(extra) == (["7"] if spelled.startswith("--random-seed") else []), extra


def test_a_seed_the_base_launch_names_is_kept_and_a_framework_without_a_seed_option_gets_none():
    base = {"benchmark": {"framework": "sglang", "envs": {"EXTRA_SGLANG_ARGS": "--tp 8 --random-seed=5"}}}
    vllm = {"benchmark": {"framework": "vllm", "envs": {"EXTRA_VLLM_ARGS": "--tp 8"}}}
    atom = {"benchmark": {"framework": "atom", "envs": {"EXTRA_ATOM_ARGS": "--tp 8"}}}

    assert _seeded(SERVER_ARGS, base) == SERVER_ARGS
    assert _seeded(SERVER_ARGS, vllm) == f"{SERVER_ARGS} --seed {MEASUREMENT_SEED}"
    assert _seeded(SERVER_ARGS, atom) == SERVER_ARGS


def test_a_profile_point_replays_graphs_node_by_node_so_the_profiler_records_every_replay(canonical, blobs, tmp_path):
    (profile,) = generate_profile_point(environment(blobs, tmp_path), canonical, tmp_path / "profile")
    (normal,) = generate_points(environment(blobs, tmp_path), canonical, tmp_path / "normal")

    assert load(profile)["benchmark"]["envs"]["DEBUG_CLR_GRAPH_PACKET_CAPTURE"] == "0"
    assert "DEBUG_CLR_GRAPH_PACKET_CAPTURE" not in load(normal)["benchmark"]["envs"], (
        "a measured point replays as shipped"
    )


def test_a_profile_point_names_the_c_stacks_of_its_snapshot_dump_without_addr2line(canonical, blobs, tmp_path):
    """The graph-capture profile dumps the allocator's snapshot after the capture; addr2line's answers killed it."""
    (profile,) = generate_profile_point(environment(blobs, tmp_path), canonical, tmp_path / "profile")
    (normal,) = generate_points(environment(blobs, tmp_path), canonical, tmp_path / "normal")

    envs = load(profile)["benchmark"]["envs"]
    symbolize = default_pack().env_default("torch_symbolize_mode")
    assert "--enable-profile-cuda-graph" in envs["EXTRA_SGLANG_ARGS"]
    assert envs[symbolize.name] == symbolize.value
    assert symbolize.name not in load(normal)["benchmark"]["envs"], "a measured point runs as shipped"


@pytest.mark.parametrize("framework", ["sglang", "vllm", "atom"])
def test_every_shipped_profile_configuration_replays_graphs_node_by_node_and_no_baseline_does(framework):
    """The setting is the HIP runtime's, so the vLLM and ATOM profiles carry it as the SGLang one does."""

    configs = SHIPPED_CONFIGS_DIR
    profile = load(configs / f"profile_{framework}.yaml")["benchmark"]["envs"]
    baseline = load(configs / f"baseline_{framework}.yaml")["benchmark"]["envs"]

    assert profile["DEBUG_CLR_GRAPH_PACKET_CAPTURE"] == "0"
    assert "DEBUG_CLR_GRAPH_PACKET_CAPTURE" not in baseline


def test_a_llamacpp_profile_point_turns_on_rocprofv3_at_the_canonical_workload(tmp_path, model, blobs):
    config = SHIPPED_CONFIGS_DIR / "baseline_llamacpp.yaml"
    canonical = default_canonical(
        tmp_path / "canonical", primary_concurrency=8, config_path=config, model_path=str(model), shape=WorkloadShape()
    )

    (profile,) = generate_profile_point(environment(blobs, tmp_path), canonical, tmp_path / "profile")

    point = read_benchmark_point(profile)
    assert point.rocprofv3_profiler and not point.torch_profiler
    assert (point.framework, str(point.envs["CONC"])) == ("llamacpp", "8")


def test_a_normal_point_does_not_turn_the_profiler_on(canonical, blobs, tmp_path):
    (point,) = generate_points(environment(blobs, tmp_path), canonical, tmp_path / "points")

    config = load(point)
    assert "PROFILE" not in config["benchmark"]["envs"]
    assert config["benchmark"].get("profiler", {}).get("torch_profiler", {}).get("enabled") is not True


def test_a_profile_point_may_lower_the_output_length_but_not_change_the_rest_of_the_surface(canonical, blobs, tmp_path):
    def at(**shape):
        return replace(canonical, materialize={**canonical.materialize, "shape": WorkloadShape(**shape)})

    env = environment(blobs, tmp_path)
    generate_profile_point(env, at(osl=8), tmp_path / "ok")  # the output length is the profile's own to size

    with pytest.raises(SurfaceViolation, match="envs.ISL"):
        generate_profile_point(env, at(isl=16), tmp_path / "bad")


def test_acceptance_generates_the_profile_point_for_a_profile_request(canonical, blobs, tmp_path):
    compiler = EnvironmentCompiler(blobs, IMAGE, locator=lambda _l: PackageBase("sglang", tmp_path, None, None))
    request = TestRequest(
        kind=TestKind.PROFILE, purpose=Purpose.PROFILE, branch_id="b1", parent_commit="c" * 40, delta=RecipeDelta()
    )

    accepted = accept_measurement(request, recipe_with(), compiler, canonical, tmp_path / "points")

    assert len(accepted.points) == 1
    assert load(accepted.points[0])["benchmark"]["envs"]["PROFILE"] == "1"


# --- AgentX points -------------------------------------------------------------------------------------------------


@pytest.fixture()
def agentx_canonical(tmp_path, model):
    return default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=agentx_source(tmp_path / "bench" / "benchmark.yaml", 32),
        model_path=str(model),
        shape=WorkloadShape(),
    )


def test_an_agentx_canonical_is_what_the_main_flow_renders_for_the_workload(tmp_path, model, agentx_canonical):
    source = agentx_source(tmp_path / "single" / "benchmark.yaml", 32)

    main_flow = materialize_benchmark_config(
        source,
        tmp_path / "main",
        target=BenchmarkTarget(model_path=str(model)),
        options=MaterializeOptions(shape=WorkloadShape()),
    )

    rendered = load(tmp_path / "canonical" / "canonical.yaml")
    assert CANONICAL_FILE == "canonical.yaml", "the name callers read the rendered canonical by"
    assert rendered == load(main_flow)
    bench = rendered["benchmark"]
    assert bench["envs"]["RUN_EVAL"] == "false"
    assert "benchmark_script" not in bench
    assert agentx_canonical.surface.fields["benchmark.benchmark_script"] is None
    assert json.loads(agentx_canonical.surface.fields["model_files"]) == {"config.json": sha(b"{}")}


@pytest.mark.parametrize("level", [8, 64])
def test_an_agentx_point_is_what_the_main_flow_hands_the_round_for_the_recipe_and_concurrency(
    agentx_canonical, blobs, tmp_path, model, level
):
    delta = RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS, envs={"HSA_FORCE_FINE_GRAIN_PCIE": "1"}))
    env = environment(blobs, tmp_path, delta=delta)
    source = agentx_source(tmp_path / "single" / "benchmark.yaml", level)

    (point,) = generate_points(env, agentx_canonical, tmp_path / "points", concurrency=(level,))

    main_flow = materialize_benchmark_config(
        source,
        tmp_path / "main",
        launch=LaunchLayer(SERVER_ARGS, {"HSA_FORCE_FINE_GRAIN_PCIE": "1", "RUN_EVAL": "false"}),
        target=BenchmarkTarget(model_path=str(model)),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    rendered = load(point)
    assert rendered == load(main_flow)
    envs = rendered["benchmark"]["envs"]
    assert (envs["CONC"], envs["RUN_EVAL"]) == (level, "false")
    assert not {"NUM_PROMPTS", "NUM_WARMUPS", "EXTRA_SGLANG_ARGS", "HSA_FORCE_FINE_GRAIN_PCIE"} & envs.keys()
    launch = rendered["benchmark"]["agentx"]["launch_overrides"]
    assert launch["append_args"] == SERVER_ARGS.split()
    assert launch["env"] == {"HSA_FORCE_FINE_GRAIN_PCIE": "1", AITER_LOG_TUNED_CONFIG_ENV: "1"}


def test_an_inferencex_point_is_seeded_with_the_server_base_it_is_rendered_with(tmp_path, model, blobs):
    base = replace(agentx_base(), args=("--tp", "2", "--mem-fraction-static", "0.71"))
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=default_baseline_config(),
        model_path=str(model),
        server_base=server_base(base),
        shape=WorkloadShape(),
    )
    delta = RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS))

    (point,) = generate_points(environment(blobs, tmp_path, delta=delta), canonical, tmp_path / "points")

    args = load(point)["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"].split()
    assert args[:4] == ["--tp", "2", "--mem-fraction-static", "0.71"]
    assert "--max-running-requests" in args


@pytest.mark.parametrize(
    "server_args",
    ["--enable-torch-compile", "--cuda-graph-max-bs 32 --enable-torch-compile"],
    ids=["a change", "a change and the session's own value restated"],
)
def test_each_point_is_seeded_with_the_source_launch_at_its_own_concurrency(tmp_path, model, blobs, server_args):
    """A value the recipe restates from the session's launch (32, at 32) leaves each point the source's own there."""
    by_conc = {4: ("--tp", "2", "--cuda-graph-max-bs", "4"), 32: ("--tp", "2", "--cuda-graph-max-bs", "32")}
    launches = tuple(SourcePointLaunch(conc, args, {}) for conc, args in by_conc.items())
    base = agentx_base()
    base = replace(base, args=by_conc[32], point=replace(base.point, source_concs=(4, 32), source_launches=launches))
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=default_baseline_config(),
        model_path=str(model),
        frozen_base=base,
        shape=WorkloadShape(),
    )
    delta = RecipeDelta(config=ConfigDelta(server_args=server_args))

    points = generate_points(
        environment(blobs, tmp_path, delta=delta), canonical, tmp_path / "points", concurrency=(4, 32)
    )

    for point, graphs in zip(points, ("4", "32"), strict=True):
        args = load(point)["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"].split()
        assert [args[i + 1] for i, token in enumerate(args) if token == "--cuda-graph-max-bs"] == [graphs]
        assert "--enable-torch-compile" in args


def test_a_profile_point_on_a_frozen_base_leaves_out_what_the_recipe_restates_of_the_base(tmp_path, model, blobs):
    base = replace(agentx_base(), args=("--tp", "2", "--cuda-graph-max-bs", "32"))
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=default_baseline_config(),
        model_path=str(model),
        frozen_base=base,
        shape=WorkloadShape(),
    )
    restated = RecipeDelta(config=ConfigDelta(server_args="--cuda-graph-max-bs 32 --enable-torch-compile"))
    changed = RecipeDelta(config=ConfigDelta(server_args="--enable-torch-compile"))

    (point,) = generate_profile_point(environment(blobs, tmp_path, delta=restated), canonical, tmp_path / "restated")
    (other,) = generate_profile_point(environment(blobs, tmp_path, delta=changed), canonical, tmp_path / "changed")

    args = load(point)["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"]
    assert args == load(other)["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"]
    assert "--enable-torch-compile" in args.split()


def test_a_point_seeded_at_another_concurrency_holds_the_sessions_pinned_flags():
    by_conc = {4: ("--tp", "2", "--cuda-graph-max-bs", "4"), 32: ("--tp", "2", "--cuda-graph-max-bs", "32")}
    launches = tuple(SourcePointLaunch(conc, args, {}) for conc, args in by_conc.items())
    base = agentx_base()
    base = replace(base, args=by_conc[32], point=replace(base.point, source_concs=(4, 32), source_launches=launches))
    pins = ServerPins(("--cuda-graph-max-bs", "32"))
    canonical = points.CanonicalMeasurement(Path("c.yaml"), MeasurementSurface({}), 32, frozen_base=base, pins=pins)

    assert canonical.seed_at(4)["server_base"].args.split()[:4] == ["--tp", "2", "--cuda-graph-max-bs", "32"]


def test_an_agentx_point_runs_on_the_sessions_frozen_base_as_the_main_flow_composes_it(
    tmp_path, model, blobs, monkeypatch
):
    base = agentx_base()
    base = replace(
        base,
        topology=replace(base.topology, tp=2),
        client=replace(base.client, env={"WEKA_LOADER_OVERRIDE": "corpus"}),
    )
    session = tmp_path / "session"
    freeze_base(session, base)
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=agentx_source(tmp_path / "bench" / "benchmark.yaml", 32),
        model_path=str(model),
        server_base=server_base(base),
        shape=WorkloadShape(),
    )
    delta = RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS, envs={"HSA_FORCE_FINE_GRAIN_PCIE": "1"}))

    (point,) = generate_points(environment(blobs, tmp_path, delta=delta), canonical, tmp_path / "points")

    monkeypatch.setenv("HYPERLOOM_CURRENT_SESSION_DIR", str(session))
    main_flow = materialize_benchmark_config(
        agentx_source(tmp_path / "single" / "benchmark.yaml", 32),
        tmp_path / "main",
        launch=LaunchLayer(SEEDED_ARGS, {"HSA_FORCE_FINE_GRAIN_PCIE": "1", "RUN_EVAL": "false"}),
        target=BenchmarkTarget(model_path=str(model)),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    rendered = load(point)
    assert rendered == load(main_flow)
    launch = rendered["benchmark"]["agentx"]["launch_overrides"]
    assert launch["replace_args"] is True
    assert launch["append_args"][: len(base.args)] == list(base.args)
    rendered["benchmark"]["timeout_seconds"] = 7200
    user = suite_config(rendered, base, _settings()).server.user
    assert user.args_add == tuple(SEEDED_ARGS.split())
    assert user.env_set["HSA_FORCE_FINE_GRAIN_PCIE"] == "1"


@pytest.mark.parametrize("agentx", [False, True], ids=["inferencex", "agentx"])
def test_what_a_test_serves_a_recipe_with_is_the_launch_its_point_carries(tmp_path, model, blobs, agentx):
    """An agent is served this: the point's arguments, the renderer's own and the seed pin among them, and its
    environment less what the measurement and the runner set."""

    base = agentx_base()
    base = replace(
        base,
        topology=replace(base.topology, tp=2),
        client=replace(base.client, env={"WEKA_LOADER_OVERRIDE": "corpus"}),
        args=(*base.args, "--mem-fraction-static", "0.71"),
        env={**base.env, "SGLANG_BASE_SETTING": "1"},
    )
    config = agentx_source(tmp_path / "bench" / "benchmark.yaml", 32) if agentx else default_baseline_config()
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=config,
        model_path=str(model),
        frozen_base=base,
        shape=WorkloadShape(),
    )
    delta = RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS, envs={"HSA_FORCE_FINE_GRAIN_PCIE": "1"}))
    compiled = environment(blobs, tmp_path, delta=delta)

    (point,) = generate_points(compiled, canonical.seeded_by_session(), tmp_path / "points")
    served = served_launch(canonical, compiled.recipe.launch)

    envs, args = launch_carriers(load(point))
    assert served.args == args
    assert served.env == {name: str(envs[name]) for name in served.env}
    assert {"SGLANG_BASE_SETTING", "HSA_FORCE_FINE_GRAIN_PCIE"} <= served.env.keys()
    assert not {"CONC", "TP", "ROCR_VISIBLE_DEVICES", "RUN_EVAL"} & served.env.keys()


def test_a_recipe_is_served_on_the_session_s_own_launch_not_the_source_s_at_the_primary_level(tmp_path, model):
    """Every test but a sweep's runs on the session's own base launch, so the launch a recipe is served is that one
    even where the source publishes another for the primary concurrency."""

    by_conc = {4: ("--tp", "2", "--cuda-graph-max-bs", "4"), 32: ("--tp", "2", "--cuda-graph-max-bs", "32")}
    launches = tuple(SourcePointLaunch(conc, args, {}) for conc, args in by_conc.items())
    base = agentx_base()
    base = replace(base, args=by_conc[32], point=replace(base.point, source_concs=(4, 32), source_launches=launches))
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=4,
        config_path=default_baseline_config(),
        model_path=str(model),
        frozen_base=base,
        shape=WorkloadShape(),
    )

    served = served_launch(canonical, recipe_with().launch)

    args = served.args.split()
    assert [args[i + 1] for i, token in enumerate(args) if token == "--cuda-graph-max-bs"] == ["32"]


#: A base option an AgentX recipe turns off, the way an agent's kept change drops a default feature.
BASE_OPTION = "--enable-dp-attention"


def _canonical_on_a_base_with(option, tmp_path, model):
    base = agentx_base()
    base = replace(
        base,
        topology=replace(base.topology, tp=2),
        client=replace(base.client, env={"WEKA_LOADER_OVERRIDE": "corpus"}),
        args=(*base.args, option, "--mem-fraction-static", "0.8"),
    )
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=agentx_source(tmp_path / "bench" / "benchmark.yaml", 32),
        model_path=str(model),
        server_base=server_base(base),
        shape=WorkloadShape(),
    )
    return base, canonical


def test_an_agentx_point_on_the_frozen_base_drops_a_base_option_the_recipe_removes(tmp_path, model, blobs):
    base, canonical = _canonical_on_a_base_with(BASE_OPTION, tmp_path, model)
    delta = RecipeDelta(config=ConfigDelta(remove_args=(BASE_OPTION,)))

    (point,) = generate_points(environment(blobs, tmp_path, delta=delta), canonical, tmp_path / "points")

    rendered = load(point)
    launch = rendered["benchmark"]["agentx"]["launch_overrides"]
    assert BASE_OPTION not in launch["append_args"]
    assert "--mem-fraction-static" in launch["append_args"]
    rendered["benchmark"]["timeout_seconds"] = 7200
    assert suite_config(rendered, base, _settings()).server.user.args_remove == (BASE_OPTION,)


def test_an_agentx_point_on_the_frozen_base_whose_renderer_keeps_a_removed_option_is_refused(
    tmp_path, model, blobs, monkeypatch
):
    _base, canonical = _canonical_on_a_base_with(BASE_OPTION, tmp_path, model)
    rendered = points.materialize_benchmark_config

    def keeping(*args, **kwargs):
        path = rendered(*args, **kwargs)
        config = load(path)
        config["benchmark"]["agentx"]["launch_overrides"]["append_args"].append("--enable_dp_attention")
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return path

    monkeypatch.setattr(points, "materialize_benchmark_config", keeping)
    delta = RecipeDelta(config=ConfigDelta(remove_args=(BASE_OPTION,)))

    with pytest.raises(PointError, match=f"the renderer did not remove launch arguments {BASE_OPTION}"):
        generate_points(environment(blobs, tmp_path, delta=delta), canonical, tmp_path / "points")


def _effective_seed(argv: list[str]) -> str | None:
    """The seed the engine's argument parser resolves from ``argv``: the last one given, in either spelling."""
    seeds = []
    for i, token in enumerate(argv):
        name, assigned, value = token.partition("=")
        if name.replace("_", "-") == "--random-seed" and (assigned or i + 1 < len(argv)):
            seeds.append(value if assigned else argv[i + 1])
    return seeds[-1] if seeds else None


@pytest.mark.parametrize(
    ("base_seed", "effective"),
    [
        (("--random-seed", "42"), "42"),
        (("--random-seed=42",), "42"),
        (("--random_seed", "42"), "42"),
        ((), str(MEASUREMENT_SEED)),
    ],
    ids=["base-seed", "base-seed-equals", "base-seed-underscore", "base-without-seed"],
)
def test_an_agentx_point_on_the_frozen_base_keeps_the_seed_the_base_sets(tmp_path, model, blobs, base_seed, effective):
    base = agentx_base()
    base = replace(
        base,
        topology=replace(base.topology, tp=2),
        client=replace(base.client, env={"WEKA_LOADER_OVERRIDE": "corpus"}),
        args=(*base.args, *base_seed),
    )
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=agentx_source(tmp_path / "bench" / "benchmark.yaml", 32),
        model_path=str(model),
        server_base=server_base(base),
        shape=WorkloadShape(),
    )
    env = environment(blobs, tmp_path, delta=RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS)))

    (point,) = generate_points(env, canonical, tmp_path / "points", concurrency=(8,))
    (profile,) = generate_profile_point(env, canonical, tmp_path / "profile")

    for rendered in (point, profile):
        launch = load(rendered)["benchmark"]["agentx"]["launch_overrides"]
        assert launch["replace_args"] is True
        assert _effective_seed(launch["append_args"]) == effective, launch["append_args"]
        assert "--max-running-requests" in launch["append_args"]


def test_an_agentx_point_whose_recipe_launch_is_unseen_adds_no_seed(agentx_canonical, blobs, tmp_path):
    env = environment(blobs, tmp_path, delta=RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS)))

    (point,) = generate_points(env, agentx_canonical, tmp_path / "points", concurrency=(8,))

    assert load(point)["benchmark"]["agentx"]["launch_overrides"]["append_args"] == SERVER_ARGS.split()


#: An option of the launch resolved from the InferenceX recipe, which the recipe's own arguments lack.
RESOLVED_OPTION = "--enable-linear-replayssm-spec"


def test_an_agentx_point_removes_the_options_of_the_resolved_launch_the_recipe_removes(
    agentx_canonical, blobs, tmp_path
):
    delta = RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS, remove_args=(RESOLVED_OPTION,)))
    env = environment(blobs, tmp_path, delta=delta)

    (point,) = generate_points(env, agentx_canonical, tmp_path / "points", concurrency=(8,))
    (profile,) = generate_profile_point(env, agentx_canonical, tmp_path / "profile")

    for config in (point, profile):
        assert load(config)["benchmark"]["agentx"]["launch_overrides"]["remove_args"] == [RESOLVED_OPTION]


def test_a_point_that_resolves_no_launch_of_its_own_refuses_a_removal_it_cannot_make(canonical, blobs, tmp_path):
    delta = RecipeDelta(config=ConfigDelta(remove_args=(RESOLVED_OPTION,)))
    env = environment(blobs, tmp_path, delta=delta)

    with pytest.raises(PointError, match=f"only an AgentX point .* so {RESOLVED_OPTION} would stay"):
        generate_points(env, canonical, tmp_path / "points")


def test_an_agentx_point_whose_renderer_drops_a_removal_is_refused(agentx_canonical, blobs, tmp_path, monkeypatch):
    rendered = points.materialize_benchmark_config

    def dropping(*args, **kwargs):
        path = rendered(*args, **kwargs)
        config = load(path)
        config["benchmark"]["agentx"]["launch_overrides"]["remove_args"] = []
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return path

    monkeypatch.setattr(points, "materialize_benchmark_config", dropping)
    delta = RecipeDelta(config=ConfigDelta(remove_args=(RESOLVED_OPTION,)))
    env = environment(blobs, tmp_path, delta=delta)

    with pytest.raises(PointError, match=f"the renderer did not remove launch arguments {RESOLVED_OPTION}"):
        generate_points(env, agentx_canonical, tmp_path / "points")


def test_an_agentx_workload_has_no_accuracy_test(agentx_canonical, blobs, tmp_path):
    with pytest.raises(PointError, match="no accuracy test"):
        generate_points(environment(blobs, tmp_path), agentx_canonical, tmp_path / "points", accuracy=True)
    assert not (tmp_path / "points").exists()


@pytest.mark.parametrize("name", ["LD_PRELOAD", "PYTHONPATH"])
def test_an_agentx_launch_variable_a_variant_may_not_set_is_refused_as_on_the_inferencex_path(
    agentx_canonical, blobs, tmp_path, name
):
    delta = RecipeDelta(config=ConfigDelta(envs={name: "/x.so"}))
    env = environment(blobs, tmp_path, delta=delta)

    with pytest.raises(PointError, match=f"dropped or changed launch variables {name}"):
        generate_points(env, agentx_canonical, tmp_path / "points")


def test_an_agentx_profile_point_is_the_main_flows_agentx_profile_of_the_recipe(
    agentx_canonical, blobs, tmp_path, model
):
    env = environment(blobs, tmp_path, delta=RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS)))
    source = agentx_source(tmp_path / "single" / "benchmark.yaml", 32)

    (point,) = generate_profile_point(env, agentx_canonical, tmp_path / "points")

    main_flow = materialize_benchmark_config(
        source,
        tmp_path / "main",
        launch=LaunchLayer(SERVER_ARGS, {"RUN_EVAL": "false"}),
        target=BenchmarkTarget(model_path=str(model)),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    _limit_agentx_capture(main_flow)  # the one difference: the window is sized to the result's cap
    enable_profile(main_flow)
    rendered = load(point)
    assert rendered == load(main_flow)
    assert rendered["benchmark"]["profiler"]["torch_profiler"]["enabled"] is True
    assert rendered["benchmark"]["profiler"]["torch_profiler"]["num_steps"] == AGENTX_PROFILE_STEPS
    assert "PROFILE" not in rendered["benchmark"]["envs"]
    assert rendered["benchmark"]["agentx"]["launch_overrides"]["append_args"] == SERVER_ARGS.split()


def test_an_agentx_profile_captures_half_the_main_flows_steps_unless_its_point_names_a_count(tmp_path):
    named, unnamed = tmp_path / "named.yaml", tmp_path / "unnamed.yaml"
    named.write_text(
        yaml.safe_dump({"benchmark": {"profiler": {"torch_profiler": {"num_steps": 64}}}}), encoding="utf-8"
    )
    unnamed.write_text(yaml.safe_dump({"benchmark": {"framework": "sglang"}}), encoding="utf-8")

    _limit_agentx_capture(named)
    _limit_agentx_capture(unnamed)

    assert load(named)["benchmark"]["profiler"]["torch_profiler"]["num_steps"] == 64
    assert load(unnamed)["benchmark"]["profiler"]["torch_profiler"]["num_steps"] == AGENTX_PROFILE_STEPS == 256 // 2


def test_acceptance_generates_the_agentx_profile_point_for_a_profile_request(agentx_canonical, blobs, tmp_path):
    compiler = EnvironmentCompiler(blobs, IMAGE, locator=lambda _l: PackageBase("sglang", tmp_path, None, None))
    request = TestRequest(
        kind=TestKind.PROFILE, purpose=Purpose.PROFILE, branch_id="b1", parent_commit="c" * 40, delta=RecipeDelta()
    )

    accepted = accept_measurement(request, recipe_with(), compiler, agentx_canonical, tmp_path / "points")

    (point,) = accepted.points
    assert load(point)["benchmark"]["profiler"]["torch_profiler"]["enabled"] is True


def test_an_inferencex_point_is_what_the_inferencex_renderer_hands_the_round(canonical, blobs, tmp_path, model):
    delta = RecipeDelta(config=ConfigDelta(server_args=SERVER_ARGS, envs={"HSA_FORCE_FINE_GRAIN_PCIE": "1"}))
    env = environment(blobs, tmp_path, delta=delta)

    (point,) = generate_points(env, canonical, tmp_path / "points", concurrency=(8,), accuracy=True)

    expected = materialize_config_with_envs(
        default_baseline_config(),
        tmp_path / "direct",
        launch=LaunchLayer(SEEDED_ARGS, {"HSA_FORCE_FINE_GRAIN_PCIE": "1", "CONC": "8", "RUN_EVAL": "true"}),
        target=BenchmarkTarget(model_path=str(model)),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    rendered = load(point)
    assert rendered == load(expected)
    assert rendered["benchmark"]["envs"]["RUN_EVAL"] == "true" and "NUM_PROMPTS" in rendered["benchmark"]["envs"]


# --- a canonical names no benchmark script --------------------------------------------------------------------------


@pytest.fixture()
def cold_checkout(tmp_path):
    """A fresh InferenceX cache with its benchmark library and no launcher."""

    benchmarks = tmp_path / "InferenceX" / "benchmarks"
    benchmarks.mkdir(parents=True)
    (benchmarks / "benchmark_lib.sh").write_text("# library\n")
    return benchmarks.parent


def cold_canonical(tmp_path, model, checkout):
    """The canonical measurement as a session takes it at start."""

    return default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=default_baseline_config(),
        model_path=str(model),
        gpu_type="mi355x",
        inferencex_path=str(checkout),
        shape=WorkloadShape(),
    )


@pytest.mark.parametrize("checkout", ["InferenceX", "not-a-checkout"])
def test_a_canonical_names_no_benchmark_script_so_none_is_hashed(tmp_path, model, cold_checkout, checkout):
    """inference_suite drives load itself, so a point names no benchmark script whatever the checkout holds."""

    canonical = cold_canonical(tmp_path, model, tmp_path / checkout)

    assert canonical.surface.fields["benchmark_script_sha256"] is None


@pytest.fixture()
def xdit_canonical(tmp_path, model, monkeypatch):
    monkeypatch.setenv("FRAMEWORK", "xdit")
    monkeypatch.setenv("XDIT_MODEL_NAME", "black-forest-labs/FLUX.2-dev")
    return default_canonical(
        tmp_path / "xdit-canonical",
        primary_concurrency=1,
        config_path=default_baseline_config(),
        model_path=str(model),
        shape=WorkloadShape(),
    )


QUALITY_REF = AttachmentRef("quality_ref", "file", "a" * 64)


def test_a_scriptable_point_establishes_its_quality_reference_into_its_output(xdit_canonical, blobs, tmp_path):
    env = environment(blobs, tmp_path)
    (point,) = generate_points(env, replace(xdit_canonical, quality=QualityGate()), tmp_path / "points", accuracy=True)

    envs = load(point)["benchmark"]["envs"]
    assert envs["HYPERLOOM_QUALITY_REF_WRITE"] == "quality_ref/reference.png"
    assert envs["HYPERLOOM_QUALITY_REF"] == ""
    assert envs["XDIT_MODEL_NAME"] == "black-forest-labs/FLUX.2-dev"


def test_a_scriptable_test_compares_with_the_reference_it_ships(xdit_canonical, blobs, tmp_path):
    request = TestRequest(
        kind=TestKind.TEST,
        purpose=Purpose.EXPLORE,
        parent_commit="c" * 40,
        branch_id="b1",
        delta=RecipeDelta(config=ConfigDelta(envs={"XDIT_ATTENTION_BACKEND": "aiter"})),
        accuracy=True,
    )
    base = PackageBase("sglang", tmp_path, None, None)
    compiler = EnvironmentCompiler(blobs=blobs, active_image_digest=IMAGE, locator=lambda _l: base)

    canonical = replace(xdit_canonical, quality=QualityGate(QUALITY_REF))
    accepted = accept_measurement(request, recipe_with(), compiler, canonical, tmp_path / "points")

    envs = load(accepted.points[0])["benchmark"]["envs"]
    assert envs["HYPERLOOM_QUALITY_REF"] == "${HL_ATTACH:quality_ref}"
    assert envs["HYPERLOOM_QUALITY_REF_WRITE"] == ""
    assert accepted.environment.attachments[-1] == QUALITY_REF


def test_a_scriptable_test_is_named_the_image_in_a_directory_reference(xdit_canonical, blobs, tmp_path):
    reference = AttachmentRef("quality_ref", "dir", "b" * 64)
    env = environment(blobs, tmp_path)
    (point,) = generate_points(env, replace(xdit_canonical, quality=QualityGate(reference)), tmp_path / "points")

    envs = load(point)["benchmark"]["envs"]
    assert envs["HYPERLOOM_QUALITY_REF"] == "${HL_ATTACH:quality_ref}/reference.png"
    assert envs["HYPERLOOM_QUALITY_REF_WRITE"] == ""


def test_a_scriptable_test_may_not_change_what_its_script_makes(xdit_canonical, blobs, tmp_path):
    delta = RecipeDelta(config=ConfigDelta(server_args="--num_inference_steps 20"))
    with pytest.raises(SurfaceViolation, match=r"options\.--num_inference_steps"):
        generate_points(environment(blobs, tmp_path, delta=delta), xdit_canonical, tmp_path / "points")


def test_a_scriptable_profile_runs_the_program_its_tests_measure(xdit_canonical, blobs, tmp_path):
    (point,) = generate_profile_point(environment(blobs, tmp_path), xdit_canonical, tmp_path / "profile")

    envs = load(point)["benchmark"]["envs"]
    canonical = load(tmp_path / "xdit-canonical" / CANONICAL_FILE)["benchmark"]["envs"]
    for name in ("XDIT_NUM_ITERATIONS", "XDIT_WARMUP_CALLS", "XDIT_USE_TORCH_COMPILE"):
        assert str(envs[name]) == str(canonical[name])
    assert str(envs["PROFILE"]) == "1"
    assert envs["HYPERLOOM_QUALITY_REF"] == envs["HYPERLOOM_QUALITY_REF_WRITE"] == ""
