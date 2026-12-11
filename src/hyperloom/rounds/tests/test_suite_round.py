# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which points run on inference_suite, and the round each runs as: its run_dir, lifecycle, seed and refusals."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from hyperloom.launch.tests._session_base import freeze_base
from hyperloom.rounds.cancel_channel import CancelScope, use_cancel_scope
from hyperloom.rounds.workload import agentx_checkpoint
from hyperloom.rounds.suite import held_test
from hyperloom.rounds.suite import rounds as suite_rounds
from hyperloom.rounds.suite.held_test import HeldPass, HeldTest, RoundPurpose
from hyperloom.rounds.workload.agentx_checkpoint import (
    CHECKPOINT_ARTIFACT_NAME,
    AgentxCheckpoint,
    checkpoint_summary,
    read_checkpoint,
)
from hyperloom.rounds.grid.grid_base import GridRound, run_grid_suite_round
from hyperloom.rounds.subprocess_kill import (
    AGENTX_EARLY_STOP_RETURNCODE,
    BOOT_BUDGET_ENV,
    ORCHESTRATOR_CANCELLED_RETURNCODE,
)
from hyperloom.rounds.failed_step import failed_step_error_class
from hyperloom.rounds.suite.config import MEASURED_SEED, WARMUP_SEED
from hyperloom.rounds.suite.rounds import (
    RUN_DIR_PREFIX,
    TOOL_CACHE_ENV,
    SuiteRound,
    SuiteRoundRefused,
    inherited_env_names,
    run_suite_round,
    session_route,
    suite_route,
)
from hyperloom.rounds.tests.test_suite_config import _base, _launch, _point, _seeded
from hyperloom.orchestrator.rehearsal import READY, LaunchAttempt, LaunchScenario, ScriptedRounds, VirtualClock
from hyperloom.launch.server_pins import ServerPins, write_server_pins
from inference_suite.compose import Refusal, RoundFacts, compose
from inference_suite.contracts import FailedStep, Lifecycle, LifecycleMode, RunStatus, SuiteConfig
from inference_suite.contracts.launch import Launch, VersionCheck

_STAGED = b'{"schema": "inference-suite-staging/1", "tools": {}}\n'


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    freeze_base(session_dir, _base("sglang"))
    cache = tmp_path / "tools"
    cache.mkdir()
    (cache / "staging_manifest.json").write_bytes(_STAGED)
    monkeypatch.setenv(TOOL_CACHE_ENV, str(cache))
    monkeypatch.setattr(suite_rounds, "resolve_probe_python", lambda framework: f"/venv/{framework}/python")
    monkeypatch.setattr(suite_rounds, "client_only_server_url", lambda: None)
    return session_dir


def _write_point(path: Path, **envs: str) -> Path:
    point = _point("sglang", RUN_EVAL="false", **envs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(point), encoding="utf-8")
    return path


def _rounds(count: int = 1) -> ScriptedRounds:
    attempts = tuple(LaunchAttempt(outcome=READY, duration_sec=10.0) for _ in range(count))
    return ScriptedRounds(scenario=LaunchScenario(attempts=attempts), clock=VirtualClock())


def test_a_point_of_a_session_with_a_frozen_base_runs_on_the_suite(session: Path, tmp_path: Path) -> None:
    route = suite_route(session)

    assert route is not None
    assert route.base_path == session / "base_launch.json"
    assert route.framework_python == "/venv/sglang/python"
    assert route.manifest_sha256 is not None


@pytest.mark.parametrize("unfrozen", ["unfrozen", None], ids=["a session that froze no base", "no session"])
def test_a_round_without_a_frozen_base_is_refused_as_an_invalid_config(tmp_path: Path, unfrozen: str | None) -> None:
    session = None if unfrozen is None else tmp_path / unfrozen
    if session is not None:
        session.mkdir()

    with pytest.raises(SuiteRoundRefused) as refused:
        suite_route(session)

    assert refused.value.error_class == failed_step_error_class(FailedStep.CONFIG_INVALID)


def test_every_point_of_a_session_with_a_frozen_base_runs_on_the_suite(session) -> None:
    """The route is the session's: no point, scriptable or serving, falls back to the benchmark backend."""
    assert suite_route(session) == session_route(session)


def test_a_client_only_session_runs_external_rounds_against_its_server(session, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(suite_rounds, "client_only_server_url", lambda: "http://10.0.0.2:30000")
    rounds = _rounds()
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    point = _write_point(tmp_path / "slot" / "point.yaml")
    route = suite_route(session)
    assert route is not None and route.server_url == "http://10.0.0.2:30000"

    ran = run_suite_round(route, SuiteRound(point, point.parent, Lifecycle(LifecycleMode.OWN)), on_poll=lambda: None)

    assert ran.report.run_status is RunStatus.COMPLETED
    (config,) = [call.config for call in rounds.calls]
    assert config.lifecycle.mode is LifecycleMode.EXTERNAL
    assert (config.server.host, config.server.port) == ("10.0.0.2", 30000)


def _seeded_point(path: Path, **envs: str) -> Path:
    """A point the way the main flow writes it: the session base's args below its own."""
    point = _seeded(_point("sglang", RUN_EVAL="false", **envs), _base("sglang"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(point), encoding="utf-8")
    return path


def _round_config(session: Path, point: Path, monkeypatch: pytest.MonkeyPatch) -> SuiteConfig:
    rounds = _rounds()
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    run_suite_round(
        suite_route(session), SuiteRound(point, point.parent, Lifecycle(LifecycleMode.OWN)), on_poll=lambda: None
    )
    (call,) = rounds.calls
    return call.config


def _composed(config: SuiteConfig) -> Launch | Refusal:
    return compose(config, _base("sglang"), RoundFacts("0" * 64, "0.0.0", VersionCheck.NOT_APPLICABLE))


def test_the_pins_a_session_froze_reach_the_server_config_of_each_round(session, tmp_path, monkeypatch) -> None:
    pins = ServerPins(("--mem-fraction-static", "0.8"), ("--cuda-graph-max-bs",))
    write_server_pins(session, pins)

    assert suite_route(session).pins == pins
    server = _round_config(session, _seeded_point(tmp_path / "slot" / "point.yaml"), monkeypatch).server
    assert (server.pinned_args, server.pinned_unset) == (pins.args, pins.unset)


def test_a_session_without_pins_writes_a_config_with_no_pin_keys(session, tmp_path, monkeypatch) -> None:
    config = _round_config(session, _seeded_point(tmp_path / "slot" / "point.yaml"), monkeypatch)

    assert suite_route(session).pins == ServerPins()
    assert "pinned_args" not in config.to_document()["server"]
    assert "pinned_unset" not in config.to_document()["server"]


def test_a_round_that_changes_a_pinned_flag_is_refused_before_its_server_starts(session, tmp_path, monkeypatch) -> None:
    write_server_pins(session, ServerPins(("--mem-fraction-static", "0.8")))
    point = _seeded_point(tmp_path / "slot" / "point.yaml", EXTRA_SGLANG_ARGS="--mem-fraction-static 0.9")

    refusal = _composed(_round_config(session, point, monkeypatch))

    assert isinstance(refusal, Refusal)
    assert refusal.step is FailedStep.PINNED_ARG_CHANGED
    assert "--mem-fraction-static 0.8 is pinned" in refusal.detail


def test_a_round_that_sets_a_flag_pinned_unset_is_refused_before_its_server_starts(session, tmp_path, monkeypatch):
    write_server_pins(session, ServerPins(unset=("--cuda-graph-max-bs",)))
    point = _seeded_point(tmp_path / "slot" / "point.yaml")

    refusal = _composed(_round_config(session, point, monkeypatch))

    assert isinstance(refusal, Refusal)
    assert refusal.step is FailedStep.PINNED_ARG_CHANGED
    assert "--cuda-graph-max-bs is pinned unset" in refusal.detail


def test_a_round_that_keeps_every_pinned_flag_composes_its_launch(session, tmp_path, monkeypatch) -> None:
    write_server_pins(session, ServerPins(("--mem-fraction-static", "0.8"), ("--max-total-tokens",)))
    point = _seeded_point(tmp_path / "slot" / "point.yaml")

    assert isinstance(_composed(_round_config(session, point, monkeypatch)), Launch)


def test_each_round_writes_a_fresh_run_dir_so_a_retry_in_the_same_directory_runs(session, tmp_path, monkeypatch):
    rounds = _rounds(2)
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    route = suite_route(session)
    point = _write_point(tmp_path / "slot" / "point.yaml")
    request = SuiteRound(point, tmp_path / "slot", Lifecycle(LifecycleMode.OWN))

    first = run_suite_round(route, request, on_poll=lambda: None)
    second = run_suite_round(route, request, on_poll=lambda: None)

    assert [first.layout.root.name, second.layout.root.name] == [f"{RUN_DIR_PREFIX}0", f"{RUN_DIR_PREFIX}1"]
    assert second.report.run_status is RunStatus.COMPLETED


@pytest.mark.parametrize(("warmup", "seed"), [(False, MEASURED_SEED), (True, WARMUP_SEED)])
def test_a_discarded_warmup_round_draws_its_prompts_with_the_warmup_seed(session, tmp_path, monkeypatch, warmup, seed):
    rounds = _rounds()
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    point = _write_point(tmp_path / "slot" / "point.yaml")
    lifecycle = Lifecycle(LifecycleMode.BOOT, str(point.parent)) if warmup else Lifecycle(LifecycleMode.OWN)

    run_suite_round(suite_route(session), SuiteRound(point, point.parent, lifecycle, warmup), on_poll=lambda: None)

    (config,) = [call.config for call in rounds.calls]
    assert config.fixed.seed == seed
    assert config.lifecycle == lifecycle


@pytest.mark.parametrize(("warmup", "dataset"), [(False, "/data/prompts.jsonl"), (True, None)])
def test_a_discarded_warmup_round_of_a_dataset_point_sends_random_prompts(
    session, tmp_path, monkeypatch, warmup, dataset
):
    rounds = _rounds()
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    point = _write_point(tmp_path / "slot" / "point.yaml", DATASET_PATH="/data/prompts.jsonl")
    lifecycle = Lifecycle(LifecycleMode.BOOT, str(point.parent)) if warmup else Lifecycle(LifecycleMode.OWN)

    run_suite_round(suite_route(session), SuiteRound(point, point.parent, lifecycle, warmup), on_poll=lambda: None)

    (config,) = [call.config for call in rounds.calls]
    assert (config.fixed.dataset and config.fixed.dataset.path) == dataset


@pytest.mark.parametrize(
    ("session_mask", "hip_mask", "gpus"),
    [("4,5,6,7", None, (4, 5)), (None, None, (0, 1)), ("4,5,6,7", "2,3", (6, 7))],
)
def test_a_point_without_a_gpu_mask_runs_on_the_first_cards_of_the_sessions_mask(
    session, tmp_path, monkeypatch, session_mask, hip_mask, gpus
) -> None:
    for name, mask in (("ROCR_VISIBLE_DEVICES", session_mask), ("HIP_VISIBLE_DEVICES", hip_mask)):
        if mask is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, mask)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    rounds = _rounds()
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    request = _maskless_round(tmp_path / "slot" / "point.yaml")

    run_suite_round(suite_route(session), request, on_poll=lambda: None)

    (config,) = [call.config for call in rounds.calls]
    assert config.server.gpus == gpus


def test_a_session_mask_narrower_than_the_launch_refuses_a_point_without_one(session, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "7")
    request = _maskless_round(tmp_path / "slot" / "point.yaml")

    with pytest.raises(SuiteRoundRefused) as refused:
        run_suite_round(suite_route(session), request, on_poll=lambda: None)

    assert refused.value.error_class == failed_step_error_class(FailedStep.CONFIG_INVALID)
    assert "ROCR_VISIBLE_DEVICES='7' holds 1 GPUs; the launch needs 2" in refused.value.detail


def _maskless_round(path: Path) -> SuiteRound:
    _write_point(path)
    point = yaml.safe_load(path.read_text(encoding="utf-8"))
    del point["benchmark"]["envs"]["ROCR_VISIBLE_DEVICES"]
    path.write_text(yaml.safe_dump(point), encoding="utf-8")
    return SuiteRound(path, path.parent, Lifecycle(LifecycleMode.OWN))


def _portless_point(path: Path) -> Path:
    """A point that names no ``PORT``, as every round the server lifecycle does not hold (a profile round) is."""
    _write_point(path)
    point = yaml.safe_load(path.read_text(encoding="utf-8"))
    del point["benchmark"]["envs"]["PORT"]
    path.write_text(yaml.safe_dump(point), encoding="utf-8")
    return path


def test_each_round_of_a_point_without_a_port_boots_on_a_free_port_of_its_own(session, tmp_path, monkeypatch) -> None:
    # Such a round used to listen on the launcher's default 8888: two profile rounds on one machine, or one beside a
    # co-tenant holding 8888 on a shared host, failed with port_in_use before the profiler ran.
    free = iter((23001, 23002))
    monkeypatch.setattr(suite_rounds, "pick_server_port", lambda: next(free))
    rounds = _rounds(2)
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    points = [_portless_point(tmp_path / f"slot{i}" / "point.yaml") for i in range(2)]
    written = [point.read_text(encoding="utf-8") for point in points]

    for point in points:
        request = SuiteRound(point, point.parent, Lifecycle(LifecycleMode.OWN))
        run_suite_round(suite_route(session), request, on_poll=lambda: None)

    assert [call.config.server.port for call in rounds.calls] == [23001, 23002]
    assert [point.read_text(encoding="utf-8") for point in points] == written, (
        "the port goes into the round, not the point"
    )


def test_a_point_that_names_its_port_keeps_it(session, tmp_path, monkeypatch) -> None:
    # The server lifecycle pins PORT (inject_lifecycle) so every round it holds reaches the one server it keeps up.
    monkeypatch.setattr(suite_rounds, "pick_server_port", lambda: pytest.fail("a named port was replaced"))
    rounds = _rounds()
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    point = _write_point(tmp_path / "slot" / "point.yaml", PORT="8123")

    run_suite_round(
        suite_route(session),
        SuiteRound(point, point.parent, Lifecycle(LifecycleMode.OWN)),
        on_poll=lambda: None,
    )

    (config,) = [call.config for call in rounds.calls]
    assert config.server.port == 8123


def test_a_round_given_a_port_runs_on_it_whatever_its_point_names(session, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(suite_rounds, "pick_server_port", lambda: pytest.fail("the round's port was replaced"))
    rounds = _rounds(2)
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    points = [
        _write_point(tmp_path / "named" / "point.yaml", PORT="8123"),
        _portless_point(tmp_path / "p" / "point.yaml"),
    ]
    written = [point.read_text(encoding="utf-8") for point in points]

    for point in points:
        request = SuiteRound(point, point.parent, Lifecycle(LifecycleMode.OWN), port=23007)
        run_suite_round(suite_route(session), request, on_poll=lambda: None)

    assert [call.config.server.port for call in rounds.calls] == [23007, 23007]
    assert [point.read_text(encoding="utf-8") for point in points] == written


@pytest.mark.parametrize(("budget", "ready"), [(None, "10800"), ("14400", "18000"), ("5400", "10800")])
def test_a_rounds_framework_ready_timeout_follows_the_boot_budget_of_its_test(
    session, tmp_path, monkeypatch, budget, ready
) -> None:
    """The measurement backend names a test's boot budget in the environment; the round carries it into its config and
    the guard holds the framework's own ready timeout past it."""
    if budget is None:
        monkeypatch.delenv(BOOT_BUDGET_ENV, raising=False)
    else:
        monkeypatch.setenv(BOOT_BUDGET_ENV, budget)
    rounds = _rounds()
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    point = _write_point(tmp_path / "slot" / "point.yaml")

    run_suite_round(
        suite_route(session),
        SuiteRound(point, point.parent, Lifecycle(LifecycleMode.OWN)),
        on_poll=lambda: None,
    )

    (config,) = [call.config for call in rounds.calls]
    assert config.deadlines.boot_budget_sec == (None if budget is None else float(budget))
    entry = {entry.name: entry for entry in _launch(config, _base("sglang")).env_sources}["SGLANG_WARMUP_TIMEOUT"]
    assert entry.value == ready


@pytest.mark.parametrize("budget", ["soon", "0", "-5", "inf"])
def test_a_boot_budget_that_is_not_a_positive_number_refuses_the_round(session, tmp_path, monkeypatch, budget) -> None:
    monkeypatch.setenv(BOOT_BUDGET_ENV, budget)
    point = _write_point(tmp_path / "slot" / "point.yaml")
    lifecycle = Lifecycle(LifecycleMode.OWN)

    with pytest.raises(SuiteRoundRefused) as refused:
        run_suite_round(suite_route(session), SuiteRound(point, point.parent, lifecycle), on_poll=lambda: None)

    assert refused.value.error_class == failed_step_error_class(FailedStep.CONFIG_INVALID)
    assert BOOT_BUDGET_ENV in refused.value.detail


def test_the_round_sees_the_host_environment_but_not_its_gpu_masks() -> None:
    names = inherited_env_names({"PATH": "/bin", "HF_HOME": "/hf", "ROCR_VISIBLE_DEVICES": "0", "BASH_FUNC_x%%": "()"})

    assert names == ("HF_HOME", "PATH")


def test_a_cache_with_nothing_staged_refuses_the_round_as_staging_missing(session, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(TOOL_CACHE_ENV, str(tmp_path / "empty"))
    point = _write_point(tmp_path / "slot" / "point.yaml")
    lifecycle = Lifecycle(LifecycleMode.OWN)

    with pytest.raises(SuiteRoundRefused) as refused:
        run_suite_round(suite_route(session), SuiteRound(point, point.parent, lifecycle), on_poll=lambda: None)

    assert refused.value.error_class == failed_step_error_class(FailedStep.STAGING_MISSING)


def test_a_point_that_does_not_translate_refuses_the_round_as_config_invalid(session, tmp_path) -> None:
    point = _write_point(tmp_path / "slot" / "point.yaml")
    route = suite_route(session)
    _write_point(point, TP="4")
    lifecycle = Lifecycle(LifecycleMode.OWN)

    with pytest.raises(SuiteRoundRefused) as refused:
        run_suite_round(route, SuiteRound(point, point.parent, lifecycle), on_poll=lambda: None)

    assert refused.value.error_class == failed_step_error_class(FailedStep.CONFIG_INVALID)
    assert "TP 4" in refused.value.detail


def test_the_actions_cancel_scope_cancels_the_round_and_each_poll_is_heard(session, tmp_path, monkeypatch) -> None:
    rounds = _rounds()
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    point = _write_point(tmp_path / "slot" / "point.yaml")
    lifecycle = Lifecycle(LifecycleMode.OWN)
    scope = CancelScope()
    scope.cancel(reason="the coordinator stopped the action")
    polls: list[None] = []

    with use_cancel_scope(scope):
        result = run_suite_round(
            suite_route(session), SuiteRound(point, point.parent, lifecycle), on_poll=lambda: polls.append(None)
        )

    assert result.report.failed_step is FailedStep.CANCELLED
    assert result.report.failure_detail == "the coordinator stopped the action"
    assert polls


def test_a_point_naming_an_unknown_framework_runs_on_the_suite_and_is_refused_there(session, tmp_path) -> None:
    point = _write_point(tmp_path / "slot" / "point.yaml")
    document = yaml.safe_load(point.read_text(encoding="utf-8"))
    document["benchmark"]["framework"] = "tgi"
    point.write_text(yaml.safe_dump(document), encoding="utf-8")
    route = suite_route(session)
    lifecycle = Lifecycle(LifecycleMode.OWN)

    with pytest.raises(SuiteRoundRefused) as refused:
        run_suite_round(route, SuiteRound(point, point.parent, lifecycle), on_poll=lambda: None)

    assert refused.value.error_class == failed_step_error_class(FailedStep.CONFIG_INVALID)


def _grid_round(point: Path, checkpoint: AgentxCheckpoint) -> GridRound:
    return GridRound(
        config_path=point,
        output_dir=point.parent,
        timeout_sec=600,
        checkpoint=checkpoint,
    )


@pytest.fixture
def due_checkpoint(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """A checkpoint that is due as the round starts and reads ``candidate`` as the round's median."""
    monkeypatch.setattr(agentx_checkpoint, "AGENTX_CHECKPOINT_SEC", 0.0)

    def reads(candidate: float) -> None:
        monkeypatch.setattr(agentx_checkpoint, "workspace_checkpoint_p50", lambda root: candidate)

    return reads


@pytest.mark.parametrize("held", [False, True], ids=["own-server", "held-test"])
def test_a_round_trailing_its_checkpoint_is_stopped_and_exits_as_an_early_stop(
    session, tmp_path, monkeypatch, due_checkpoint, held
) -> None:
    monkeypatch.setattr(suite_rounds, "run_round", _rounds().run_round)
    due_checkpoint(90.0)
    point = _write_point(tmp_path / "slot" / "point.yaml")
    round_ = _grid_round(point, AgentxCheckpoint(100.0, enforce=True))
    if held:
        # The one round of a held test of a point measured once, which the AgentX point a checkpoint judges is.
        monkeypatch.setattr(held_test, "warms_up", lambda config_path: False)
        round_ = replace(round_, held=HeldPass(HeldTest(point.parent), RoundPurpose.MEASURE))

    ended = run_grid_suite_round(suite_route(session), round_, env_drop=frozenset(), on_poll=lambda: None)

    ruling = read_checkpoint(point.parent)
    assert ended.returncode == AGENTX_EARLY_STOP_RETURNCODE
    assert ended.detail == checkpoint_summary(ruling) and ruling["stopped"] is True


def test_a_shadow_checkpoint_records_the_ruling_and_lets_the_round_finish(
    session, tmp_path, monkeypatch, due_checkpoint
) -> None:
    monkeypatch.setattr(suite_rounds, "run_round", _rounds().run_round)
    due_checkpoint(90.0)
    point = _write_point(tmp_path / "slot" / "point.yaml")

    ended = run_grid_suite_round(
        suite_route(session),
        _grid_round(point, AgentxCheckpoint(100.0, enforce=False)),
        env_drop=frozenset(),
        on_poll=lambda: None,
    )

    ruling = read_checkpoint(point.parent)
    assert ended.returncode == 0
    assert (ruling["trails"], ruling["stopped"]) == (True, False)


def test_an_earlier_rounds_stop_ruling_does_not_turn_a_cancel_into_an_early_stop(
    session, tmp_path, monkeypatch, due_checkpoint
) -> None:
    monkeypatch.setattr(suite_rounds, "run_round", _rounds().run_round)
    due_checkpoint(100.0)
    point = _write_point(tmp_path / "slot" / "point.yaml")
    (point.parent / CHECKPOINT_ARTIFACT_NAME).write_text(json.dumps({"stopped": True}), encoding="utf-8")
    scope = CancelScope()
    scope.cancel(reason="the coordinator stopped the action")

    with use_cancel_scope(scope):
        ended = run_grid_suite_round(
            suite_route(session),
            _grid_round(point, AgentxCheckpoint(100.0, enforce=True)),
            env_drop=frozenset(),
            on_poll=lambda: None,
        )

    assert ended.returncode == ORCHESTRATOR_CANCELLED_RETURNCODE
    assert read_checkpoint(point.parent)["stopped"] is False
