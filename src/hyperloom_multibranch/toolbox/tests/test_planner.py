# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Acceptance through the real hosted-measurement compile, points and surface check."""

from __future__ import annotations

from pathlib import Path

import pytest

import yaml

from hyperloom.common.outside_facts import AITER_LOG_TUNED_CONFIG_ENV
from hyperloom.contracts.measurement import (
    TABLE_EXERCISED,
    TABLE_NOT_EXERCISED,
    TABLE_NOT_OBSERVABLE,
    Purpose,
    TableHits,
    TestKind,
)
from hyperloom.contracts.recipe import ComponentChange, ConfigDelta, LaunchConfig, RecipeDelta
from hyperloom.inference_optimizer.cli.benchmark_config import AgentXWorkload, write_agentx_benchmark
from hyperloom.measure.compile import EnvironmentCompiler, LocalBlobStore, PackageBase
from hyperloom.measure.farm import server_environment
from hyperloom.measure.points import AcceptedMeasurement, default_canonical
from hyperloom.measure.tests._recipes import IMAGE, clear_workload_env, recipe_with
from hyperloom.rounds.workload.workload_envs import (
    default_baseline_config,
    WorkloadShape,
)
from hyperloom_multibranch.contracts.toolbox import RequestRejected, WorkloadKind
from hyperloom_multibranch.toolbox.planner import HIT_LOGGING_ON, HostedPlanner
from hyperloom_multibranch.toolbox.table_hits import read_table_hits
from hyperloom_multibranch.toolbox.tests.helpers import FakeRepo, build, req
from hyperloom_multibranch.toolbox.tests.kernel_rows import BETA_NEW, csv_text
from hyperloom_multibranch.toolbox.tests.test_table_hits import MERGED, MISS, ROW_16_34816, Session, a8w8_hit


@pytest.fixture(autouse=True)
def clean_process_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clear_workload_env(monkeypatch, tmp_path)


def _planner(tmp_path: Path) -> HostedPlanner:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=default_baseline_config(),
        model_path=str(model),
        shape=WorkloadShape(),
    )
    base = PackageBase("sglang", tmp_path, None, None)
    compiler = EnvironmentCompiler(LocalBlobStore(tmp_path / "blobs"), IMAGE, lambda _layout: base)
    return HostedPlanner(compiler, canonical, tmp_path / "points")


async def test_a_request_is_accepted_with_its_compiled_environment_and_points(tmp_path: Path) -> None:
    rig = build(tmp_path, repo=FakeRepo(recipe_with()), planner=_planner(tmp_path))
    request_id = await rig.submit_drain(req(server_args="--max-running-requests 77", concurrency=(8, 64)))
    accepted = rig.executor.jobs[0].environment
    assert isinstance(accepted, AcceptedMeasurement) and len(accepted.points) == 2
    assert (await rig.blackboard.record(request_id)).result is not None


async def test_a_launch_variable_that_changes_the_workload_is_a_surface_refusal(tmp_path: Path) -> None:
    rig = build(tmp_path, repo=FakeRepo(recipe_with()), planner=_planner(tmp_path))
    change = RecipeDelta(config=ConfigDelta(envs={"ISL": "4096"}))
    with pytest.raises(RequestRejected) as refused:
        await rig.toolbox.submit_test(req(change=change))
    assert refused.value.code == "surface_mismatch"
    assert rig.blackboard._state().requests == {}


async def test_a_component_that_cannot_be_applied_is_refused_by_acceptance(tmp_path: Path) -> None:
    rig = build(tmp_path, repo=FakeRepo(recipe_with()), planner=_planner(tmp_path))
    change = RecipeDelta(components=(ComponentChange("nonexistent"),))
    with pytest.raises(RequestRejected) as refused:
        await rig.toolbox.submit_test(req(change=change))
    assert refused.value.code == "delta_not_applicable"


async def test_an_accuracy_test_whose_launch_serves_less_context_than_its_evaluation_is_refused_with_the_minimum(
    tmp_path: Path,
) -> None:
    rig = build(tmp_path, repo=FakeRepo(recipe_with()), planner=_planner(tmp_path))
    with pytest.raises(RequestRejected) as refused:
        await rig.toolbox.submit_test(req(server_args="--context-length 2304"))  # an InferenceX explore: accuracy on
    assert refused.value.code == "context_below_eval"
    assert "Serve at least 8192 tokens" in refused.value.reason and "--context-length 2304" in refused.value.reason
    assert rig.blackboard._state().requests == {} and rig.toolbox._log.entries() == []


async def test_a_check_refuses_what_acceptance_refuses_and_accepts_nothing_either_way(tmp_path: Path) -> None:
    rig = build(tmp_path, repo=FakeRepo(recipe_with()), planner=_planner(tmp_path))

    with pytest.raises(RequestRejected) as refused:
        await rig.toolbox.check_test(req(server_args="--context-length 2304"))
    await rig.toolbox.check_test(req(server_args="--max-running-requests 77"))

    assert refused.value.code == "context_below_eval"
    assert rig.blackboard._state().requests == {} and rig.toolbox._log.entries() == []
    assert rig.executor.jobs == [] and not (await rig.toolbox.queue_state()).queued_by_branch


async def test_the_minimum_context_follows_the_point_the_evaluation_runs_on(tmp_path: Path) -> None:
    rig = build(tmp_path, repo=FakeRepo(recipe_with()), planner=_planner(tmp_path))
    change = RecipeDelta(config=ConfigDelta(server_args="--context-length 2304", envs={"MAX_MODEL_LEN": "4096"}))
    with pytest.raises(RequestRejected) as refused:
        await rig.toolbox.submit_test(req(change=change))
    assert refused.value.code == "context_below_eval" and "Serve at least 4096 tokens" in refused.value.reason


@pytest.mark.parametrize(
    "server_args", ["--context-length 8192", "--context-length=16384", "--max-running-requests 77"]
)
async def test_a_launch_that_serves_the_evaluation_context_or_sets_none_is_accepted(
    tmp_path: Path, server_args: str
) -> None:
    rig = build(tmp_path, repo=FakeRepo(recipe_with()), planner=_planner(tmp_path))
    await rig.submit_drain(req(server_args=server_args))
    assert len(rig.executor.jobs) == 1


async def test_a_profile_test_carries_no_evaluation_and_is_not_held_to_its_context(tmp_path: Path) -> None:
    rig = build(tmp_path, repo=FakeRepo(recipe_with()), planner=_planner(tmp_path))
    await rig.toolbox.submit_test(
        req(kind=TestKind.PROFILE, purpose=Purpose.PROFILE, server_args="--context-length 2304")
    )
    await rig.toolbox.drain()
    assert len(rig.executor.jobs) == 1 and rig.executor.jobs[0].request.accuracy is False


def _agentx_planner(tmp_path: Path) -> HostedPlanner:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    source = tmp_path / "benchmark.yaml"
    write_agentx_benchmark(
        source, AgentXWorkload(framework="sglang", model="Qwen/Qwen3-8B", precision="fp8", tp=2, ep=1, conc=32)
    )
    canonical = default_canonical(
        tmp_path / "canonical", primary_concurrency=32, config_path=source, model_path=str(model), shape=WorkloadShape()
    )
    base = PackageBase("sglang", tmp_path, None, None)
    compiler = EnvironmentCompiler(LocalBlobStore(tmp_path / "blobs"), IMAGE, lambda _layout: base)
    return HostedPlanner(compiler, canonical, tmp_path / "points")


ENV = AITER_LOG_TUNED_CONFIG_ENV


def _server_env_values(accepted: AcceptedMeasurement) -> list[object]:
    """What each planned point launches its server with for ``AITER_LOG_TUNED_CONFIG``, as the executor reads it."""
    return [server_environment(yaml.safe_load(path.read_text())).get(ENV) for path in accepted.points]


@pytest.mark.parametrize(
    "fields",
    [{"concurrency": (8, 64)}, {"purpose": Purpose.BASELINE}, {"kind": TestKind.PROFILE, "purpose": Purpose.PROFILE}],
    ids=["explore", "baseline", "profile"],
)
async def test_every_point_of_every_test_asks_its_server_for_aiter_hits(tmp_path: Path, fields: dict) -> None:
    rig = build(tmp_path, repo=FakeRepo(recipe_with()), planner=_planner(tmp_path))
    await rig.submit_drain(req(**fields))
    accepted = rig.executor.jobs[0].environment
    assert len(accepted.points) == len(fields.get("concurrency", (0,)))
    assert _server_env_values(accepted) == [HIT_LOGGING_ON] * len(accepted.points)
    assert accepted.environment.envs[ENV] == HIT_LOGGING_ON, "the variable is the environment's, not the recipe's"
    assert ENV not in accepted.environment.recipe.launch.envs


@pytest.mark.parametrize("purpose", [Purpose.EXPLORE, Purpose.BASELINE], ids=["explore", "baseline"])
async def test_an_agentx_point_launches_its_server_with_aiter_hits_which_its_renderer_does_not_set(
    tmp_path: Path, purpose: Purpose
) -> None:
    rig = build(
        tmp_path, repo=FakeRepo(recipe_with()), planner=_agentx_planner(tmp_path), workload_kind=WorkloadKind.AGENTX
    )
    await rig.submit_drain(req(purpose=purpose, concurrency=(8, 64)))
    accepted = rig.executor.jobs[0].environment
    for path in accepted.points:
        bench = yaml.safe_load(path.read_text())["benchmark"]
        assert bench["agentx"]["launch_overrides"]["env"][ENV] == HIT_LOGGING_ON
        assert ENV not in bench["envs"], "an AgentX server is launched from the overrides, not from benchmark.envs"
    assert len(accepted.points) == 2


@pytest.mark.parametrize(
    ("parent_envs", "change"),
    [
        ({ENV: HIT_LOGGING_ON}, RecipeDelta(config=ConfigDelta(server_args="--max-num-seqs 256"))),
        ({}, RecipeDelta(config=ConfigDelta(envs={ENV: HIT_LOGGING_ON}))),
        ({ENV: HIT_LOGGING_ON}, RecipeDelta(config=ConfigDelta(unset_envs=(ENV,)))),
    ],
    ids=["the parent sets it", "the delta sets it", "the delta unsets it"],
)
async def test_a_recipe_that_sets_the_variable_to_the_same_value_or_unsets_it_is_measured_as_any_other(
    tmp_path: Path, parent_envs: dict[str, str], change: RecipeDelta
) -> None:
    repo = FakeRepo(recipe_with(launch=LaunchConfig(envs=parent_envs)))
    rig = build(tmp_path, repo=repo, planner=_planner(tmp_path))
    await rig.submit_drain(req(change=change))
    assert _server_env_values(rig.executor.jobs[0].environment) == [HIT_LOGGING_ON]


@pytest.mark.parametrize("where", ["parent", "delta"])
async def test_a_recipe_that_launches_with_another_value_is_refused_and_the_reason_names_the_variable(
    tmp_path: Path, where: str
) -> None:
    parent = recipe_with(launch=LaunchConfig(envs={ENV: "0"} if where == "parent" else {}))
    change = RecipeDelta(config=ConfigDelta(envs={ENV: "0"} if where == "delta" else {}, server_args="--x 1"))
    rig = build(tmp_path, repo=FakeRepo(parent), planner=_planner(tmp_path))
    with pytest.raises(RequestRejected) as refused:
        await rig.toolbox.submit_test(req(change=change))
    assert refused.value.code == "delta_not_applicable"
    assert f"{ENV}=0" in refused.value.reason and "every measured point runs with" in refused.value.reason
    assert rig.blackboard._state().requests == {} and rig.executor.jobs == []


def _one_table(hits: tuple[TableHits, ...]) -> TableHits:
    """The hits of the one table the planned recipe loads."""
    assert len(hits) == 1, hits
    return hits[0]


async def test_a_table_no_hit_names_is_not_exercised_under_the_planner_and_not_observable_without_it(
    tmp_path: Path,
) -> None:
    """A planned test's points ask for hits, so a log with none says "not exercised"; a point that did not ask cannot."""
    session = Session(tmp_path)
    artifact = session.put(csv_text(BETA_NEW))
    delta = RecipeDelta(add_kernels=(artifact,))
    accepted = _agentx_planner(tmp_path).plan(req(change=delta), recipe_with())
    session.log(MISS)

    planned = _one_table(read_table_hits(accepted.environment, accepted.points, session.output))
    unasked = _one_table(read_table_hits(accepted.environment, (session.point(),), session.output))

    assert (planned.status, planned.rows, planned.rows_hit) == (TABLE_NOT_EXERCISED, 4, 0), planned
    assert planned.reason == "aiter logged no hit at all"
    assert unasked.status == TABLE_NOT_OBSERVABLE
    assert unasked.reason is not None and unasked.reason.startswith("not every server log of the test holds a hit line")
    assert "AITER_LOG_TUNED_CONFIG" not in unasked.reason, "the planner sets it on every point; nobody is asked to"


async def test_a_table_a_hit_names_is_exercised_under_the_planner(tmp_path: Path) -> None:
    session = Session(tmp_path)
    artifact = session.put(csv_text(BETA_NEW))
    accepted = _agentx_planner(tmp_path).plan(req(change=RecipeDelta(add_kernels=(artifact,))), recipe_with())
    session.log(MISS, a8w8_hit(ROW_16_34816, MERGED, asked_m=12))

    planned = _one_table(read_table_hits(accepted.environment, accepted.points, session.output))

    assert (planned.status, planned.rows_hit, planned.hit_lines) == (TABLE_EXERCISED, 1, 1), planned


@pytest.mark.parametrize(
    ("kind", "purpose", "seeded"),
    [
        (TestKind.SWEEP, Purpose.HEALTH, True),
        (TestKind.SWEEP, Purpose.FINAL, False),
        (TestKind.TEST, Purpose.HEALTH, False),
    ],
)
def test_only_a_concurrency_sweep_seeds_each_level_with_the_recipes_launch_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: TestKind, purpose: Purpose, seeded: bool
) -> None:
    """FINAL benches its levels on one server, so they keep the session's own launch."""
    from types import SimpleNamespace

    from hyperloom.measure.points import CanonicalMeasurement
    from hyperloom.measure.surface import MeasurementSurface
    from hyperloom_multibranch.scheduling.requests import integration_test_request
    from hyperloom_multibranch.toolbox import planner

    frozen = SimpleNamespace(point=SimpleNamespace(source_launches=()))
    canonical = CanonicalMeasurement(tmp_path / "c.yaml", MeasurementSurface({}), 16, {}, frozen)  # type: ignore[arg-type]
    taken: list[CanonicalMeasurement] = []
    monkeypatch.setattr(
        planner, "accept_measurement", lambda request, parent, compiler, canon, out: taken.append(canon)
    )
    request = integration_test_request(kind, purpose, "c0ffee", concurrency=(8, 16, 32))

    HostedPlanner(SimpleNamespace(), canonical, tmp_path / "points").plan(request, None)  # type: ignore[arg-type]

    assert (taken[0].frozen_base is frozen) is seeded


def test_a_scriptable_sessions_points_run_the_quality_gate_its_reference_gives_the_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from hyperloom.measure.points import CanonicalMeasurement
    from hyperloom.measure.surface import MeasurementSurface
    from hyperloom_multibranch.toolbox import planner

    canonical = CanonicalMeasurement(tmp_path / "c.yaml", MeasurementSurface({}), 1)
    taken: list[CanonicalMeasurement] = []
    monkeypatch.setattr(
        planner, "accept_measurement", lambda request, parent, compiler, canon, out: taken.append(canon)
    )
    gate, asked = object(), []
    quality = SimpleNamespace(gate=lambda request: asked.append(request) or gate)
    request = req()

    HostedPlanner(SimpleNamespace(), canonical, tmp_path / "points", quality).plan(request, None)  # type: ignore[arg-type]

    assert asked == [request] and taken[0].quality is gate
    HostedPlanner(SimpleNamespace(), canonical, tmp_path / "points").plan(request, None)  # type: ignore[arg-type]
    assert taken[1].quality is None
