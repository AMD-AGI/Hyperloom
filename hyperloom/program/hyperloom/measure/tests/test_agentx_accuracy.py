# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An AgentX accuracy test, from its acceptance to its scores: one server of its own, serving the candidate's launch
without the acceptance simulation, answers GSM8K and runs no replay.

The point, the grid and the suite config are the real ones; only the round itself is played (``ScriptedRounds``)."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.contracts.measurement import AccuracyValue, Purpose, TestKind, TestRequest
from hyperloom.contracts.recipe import ConfigDelta, RecipeDelta
from hyperloom.measure.compile import EnvironmentCompiler, LocalBlobStore, PackageBase
from hyperloom.measure.local import LocalMeasurementBackend
from hyperloom.measure.points import PointError, accept_measurement, default_canonical
from hyperloom.measure.socket import SessionFacts, TestCall, TestOutcome
from hyperloom.measure.tests._recipes import IMAGE, clear_workload_env, recipe_with
from hyperloom.measure.tests.test_points import agentx_source
from hyperloom.rounds.suite import rounds as suite_rounds
from hyperloom.rounds.tests._agentx_point import agentx_base
from hyperloom.rounds.tests.rehearsal import READY, STAGE_FAILED, LaunchAttempt, LaunchScenario, ScriptedRounds
from hyperloom.rounds.workload.workload_envs import WorkloadShape
from hyperloom.toolbox.hosted_executor import _measured_values
from inference_suite.contracts import LifecycleMode, SuiteConfig, WorkloadKind

_CONC = 32
_STRICT = "exact_match,strict-match"
_BASE = replace(agentx_base(), topology=replace(agentx_base().topology, tp=2))
_REQUEST = TestRequest(TestKind.ACCURACY, Purpose.FINAL, "integration", "c1", accuracy=True)


@pytest.fixture(autouse=True)
def staged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clear_workload_env(monkeypatch, tmp_path)
    cache = tmp_path / "tools"
    cache.mkdir()
    (cache / "staging_manifest.json").write_text("{}")
    monkeypatch.setenv(suite_rounds.TOOL_CACHE_ENV, str(cache))
    monkeypatch.setattr(suite_rounds, "resolve_probe_python", lambda framework: sys.executable)
    monkeypatch.setattr(suite_rounds, "client_only_server_url", lambda: None)


def _accept(tmp_path: Path, request: TestRequest):
    """``request`` accepted for a candidate that sets one server flag on the session's frozen base."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=_CONC,
        config_path=agentx_source(tmp_path / "bench" / "benchmark.yaml", _CONC),
        model_path=str(model),
        frozen_base=_BASE,
        shape=WorkloadShape(),
    )
    compiler = EnvironmentCompiler(
        blobs=LocalBlobStore(tmp_path / "blobs"),
        active_image_digest=IMAGE,
        locator=lambda _component: PackageBase("sglang", tmp_path, None, None),
    )
    request = replace(request, delta=RecipeDelta(config=ConfigDelta(server_args="--cuda-graph-max-bs 64")))
    return accept_measurement(request, recipe_with(), compiler, canonical, tmp_path / "points")


def _tested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attempt: LaunchAttempt
) -> tuple[list[SuiteConfig], TestOutcome, tuple[Path, ...]]:
    """The accuracy test run by the local backend, its one round playing ``attempt``: the rounds' configs, the outcome
    and the points."""
    accepted = _accept(tmp_path, _REQUEST)
    rounds = ScriptedRounds(LaunchScenario(attempts=(attempt,)))
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    call = TestCall(
        points=accepted.points,
        output_dir=tmp_path / "out",
        timeout_sec=4500,
        cwd=str(tmp_path),
        task_id="t-1",
        kind="accuracy",
        accuracy=True,
        session_facts=SessionFacts(base_launch=_BASE),
    )
    outcome = LocalMeasurementBackend().run_test(call)
    return [played.config for played in rounds.calls], outcome, accepted.points


def test_it_boots_a_server_of_its_own_evaluates_and_runs_no_replay(tmp_path, monkeypatch) -> None:
    attempt = LaunchAttempt(READY, eval_scores={_STRICT: 0.93})

    (config,), outcome, points = _tested(tmp_path, monkeypatch, attempt)

    assert (config.lifecycle.mode, config.workload, config.agentx) == (LifecycleMode.OWN, WorkloadKind.NONE, None)
    assert (config.eval.enabled, config.eval.concurrency, config.eval.max_tokens_cap) == (True, _CONC, 16384)
    assert (config.eval.limit, config.deadlines.round_sec) == (None, 4500)
    assert config.server.real_acceptance and {"--cuda-graph-max-bs", "64"} <= set(config.server.user.args_add)
    assert SuiteConfig.from_document(json.loads(json.dumps(config.to_document()))) == config
    assert (outcome.returncode, [round_.phase for round_ in outcome.rounds]) == (0, ["accuracy"])
    rounds, accuracy = _measured_values(_REQUEST, SimpleNamespace(points=points), outcome)
    assert (rounds, accuracy) == ((), (AccuracyValue("gsm8k", _STRICT, 0.93, "lm_eval=scripted"),))


@pytest.mark.parametrize(
    "attempt",
    [LaunchAttempt(READY, eval_failed=True), LaunchAttempt(STAGE_FAILED, stage="engine_init")],
    ids=["the eval fails", "the server does not start"],
)
def test_one_that_gives_no_score_fails(tmp_path, monkeypatch, attempt) -> None:
    _, outcome, _ = _tested(tmp_path, monkeypatch, attempt)

    assert outcome.returncode != 0 and outcome.failure_class
    assert [(round_.phase, round_.accuracy) for round_ in outcome.rounds] == [("accuracy", ())]


def test_a_replay_that_asks_for_an_evaluation_beside_it_is_refused(tmp_path) -> None:
    with pytest.raises(PointError, match="an accuracy test runs it alone"):
        _accept(tmp_path, replace(_REQUEST, kind=TestKind.TEST))
