# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The local backend's long-context check: on the test's own server after its measured rounds, before its teardown, with
no second boot.

``run_grid`` and the server lifecycle are stubbed as the other local-backend tests stub them; the server the check talks to
is a real HTTP server on a free local port that the test's held round brings up. Nothing about the test's rounds, its
output directory or its outcome may depend on the check.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.long_context import (
    LONG_CONTEXT_HELD,
    LONG_CONTEXT_REAL_ACCEPTANCE,
    PROMPT_NOT_RUN,
    PROMPT_OK,
)
from hyperloom.inference_optimizer import framework_registry
from hyperloom.measure import local
from hyperloom.measure.local import LocalMeasurementBackend, TestCallRefused
from hyperloom.measure.long_context.outputs import read_outputs
from hyperloom.measure.long_context.plan import LONG_CONTEXT_DIR
from hyperloom.measure.long_context.tests.support import PROMPTS, FakeServer, free_port, staged_plan
from hyperloom.measure.phases import LONG_CONTEXT
from hyperloom.measure.socket import SessionFacts
from hyperloom.orchestrator.actions.executors import CHECK_SERVER_ENVS
from hyperloom.orchestrator.actions.stop_attribution import SESSION_TIME_EXHAUSTED_CLASS
from inference_suite.tests.test_base_launch_contract import _base
from hyperloom.measure.tests.test_local_backend import _agentx_point, _call, _Grid, _point

SKIPPED = "long_context_check skipped: test failed"
CONTEXT_FLAG_ENV = framework_registry.FRAMEWORKS["sglang"].extra_args_env


class _Servers:
    """The servers rounds bring up, each a real HTTP server; ``started`` names the rounds that booted one, and ``asked``
    the requests each server had when it was stopped.

    ``port`` is the lifecycle's own pick, a free port; a server listens where the round's ``server_lifecycle`` says, as a
    real one would."""

    def __init__(self, monkeypatch, *, eligible: bool = True, framework: str = "sglang") -> None:
        self.port = free_port()
        self.live: FakeServer | None = None
        self.started: list[str] = []
        self.asked: list[int] = []
        self.teardowns = 0
        self.flushes = 0
        self._lock = threading.Lock()
        monkeypatch.setattr(
            local,
            "resolve_lifecycle_params",
            lambda path: {"eligible": eligible, "port": self.port, "framework": framework, "reason": "not eligible"},
        )
        monkeypatch.setattr(local, "teardown_variant_server", lambda slot: self.stop() or [])

    def start(self, name: str, port: int) -> None:
        self.live = FakeServer(port=port).__enter__()
        self.started.append(name)

    def stop(self) -> None:
        with self._lock:
            self.teardowns += 1
            if self.live is not None:
                self.asked.append(len(self.live.requests))
                self.flushes += self.live.flushes
                self.live.__exit__(None, None, None)
                self.live = None


class _CheckGrid(_Grid):
    """``run_grid`` that brings a server up for a round that holds one when none is up; a round with a scripted answer
    brings none up."""

    def __init__(self, tmp_path: Path, servers: _Servers) -> None:
        super().__init__(tmp_path)
        self.servers = servers

    async def __call__(self, **kwargs: Any):
        name = kwargs["grid"][0].name
        lifecycle = kwargs["launch"].server_lifecycle
        if lifecycle and self.servers.live is None and name not in self.answers:
            self.servers.start(name, lifecycle["port"])
        return await super().__call__(**kwargs)


@pytest.fixture
def cache(monkeypatch, tmp_path: Path) -> Path:
    root = tmp_path / "runner-cache"
    monkeypatch.setenv("HYPERLOOM_RUNNER_CACHE", str(root))
    return root


def _grid(monkeypatch, tmp_path: Path, **servers: Any) -> _CheckGrid:
    grid = _CheckGrid(tmp_path, _Servers(monkeypatch, **servers))
    monkeypatch.setattr(local, "run_grid", grid)
    return grid


def _run(tmp_path: Path, cache: Path, *, served: int = 4096, **call: Any):
    point = _point(tmp_path, "served", MAX_MODEL_LEN=served)
    plan = call.pop("long_context", None) or staged_plan(cache)
    call = {"long_context": plan, **call}
    return LocalMeasurementBackend().run_test(_call(tmp_path, point, **call))


def test_a_planned_test_asks_its_own_server_after_its_measured_round_and_boots_no_other(monkeypatch, tmp_path, cache):
    grid = _grid(monkeypatch, tmp_path)

    outcome = _run(tmp_path, cache)

    assert [kwargs["grid"][0].name for kwargs in grid.calls] == ["test"], "no second boot"
    assert grid.calls[0]["launch"].server_lifecycle["cleanup"] is False, "the round leaves the server up for the check"
    assert (grid.servers.started, grid.servers.teardowns) == (["test"], 1), "one server, torn down after the check"
    found = read_outputs(tmp_path / "out")
    assert [e.status for e in found.prompts] == [PROMPT_OK] * PROMPTS and found.served_context == 4096
    assert found.boot_seconds == pytest.approx(0.0, abs=0.5), "no server was booted for the check"
    assert grid.servers.flushes == 1, "the prefix cache was flushed before the check"
    assert (outcome.returncode, outcome.failure_class) == (0, None)


def test_the_check_is_apart_from_the_test_its_files_are_the_tests_own(monkeypatch, tmp_path, cache):
    _grid(monkeypatch, tmp_path)

    _run(tmp_path, cache)

    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [LONG_CONTEXT_DIR, "server_arm"]


def test_the_check_adds_a_phase_for_its_questions_and_the_phases_still_tile_the_test(monkeypatch, tmp_path, cache):
    _grid(monkeypatch, tmp_path)

    outcome = _run(tmp_path, cache)

    names = [p.name for p in outcome.phases]
    assert names.count(LONG_CONTEXT) == 1 and names.index("kernel_tables") < names.index(LONG_CONTEXT)
    assert names.index(LONG_CONTEXT) < names.index("teardown"), "the check runs before the server's teardown"
    for earlier, later in zip(outcome.phases, outcome.phases[1:]):
        assert earlier.started_at + earlier.seconds == pytest.approx(later.started_at, abs=1e-6), "no time is lost"


def test_a_test_whose_round_failed_runs_no_check(monkeypatch, tmp_path, cache):
    grid = _grid(monkeypatch, tmp_path)
    grid.answers["test"] = grid.result(
        "test", status="failed", returncode=2, error="the server died", error_class="crash"
    )

    outcome = _run(tmp_path, cache)

    assert [kwargs["grid"][0].name for kwargs in grid.calls] == ["test"]
    assert (outcome.returncode, SKIPPED in outcome.stderr) == (2, True)
    assert not (tmp_path / "out" / LONG_CONTEXT_DIR).exists()


def test_a_launch_that_serves_too_little_context_sends_no_prompt_and_the_test_still_succeeds(
    monkeypatch, tmp_path, cache
):
    grid = _grid(monkeypatch, tmp_path)

    outcome = _run(tmp_path, cache, served=2048)

    assert [kwargs["grid"][0].name for kwargs in grid.calls] == ["test"] and grid.servers.asked == [0]
    found = read_outputs(tmp_path / "out")
    assert found.stopped.startswith("served context too short: the launch serves 2048 tokens, the check needs 2176")
    assert {e.status for e in found.prompts} == {PROMPT_NOT_RUN} and outcome.returncode == 0


def test_a_context_flag_in_the_server_arguments_wins_over_the_points_max_model_len(monkeypatch, tmp_path, cache):
    grid = _grid(monkeypatch, tmp_path)
    point = _point(tmp_path, "flagged", MAX_MODEL_LEN=100000, **{CONTEXT_FLAG_ENV: "--context-length 1500"})
    call = _call(tmp_path, point, long_context=staged_plan(cache))

    LocalMeasurementBackend().run_test(call)

    assert "the launch serves 1500 tokens" in read_outputs(tmp_path / "out").stopped


def test_a_framework_that_cannot_hold_a_server_up_leaves_the_prompts_unrun_with_that_reason(
    monkeypatch, tmp_path, cache
):
    grid = _grid(monkeypatch, tmp_path, eligible=False)

    outcome = _run(tmp_path, cache)

    found = read_outputs(tmp_path / "out")
    assert "the test's server was not held up for the check" in found.stopped
    assert {e.status for e in found.prompts} == {PROMPT_NOT_RUN}
    assert len(grid.calls) == 1 and grid.servers.started == [] and outcome.returncode == 0


class _ReapingGrid(_CheckGrid):
    """``run_grid`` that also takes a round's server down when its lifecycle asks for cleanup, as the real one does."""

    async def __call__(self, **kwargs: Any):
        results = await super().__call__(**kwargs)
        lifecycle = kwargs["launch"].server_lifecycle
        if lifecycle and lifecycle.get("cleanup", True):
            self.servers.stop()
        return results


def _agentx_run(monkeypatch, tmp_path: Path, cache: Path, *, golden: bool, answers: dict[str, dict] | None = None):
    """An AgentX test that plans the check, on a session base with or without a golden layer; its grid and outcome."""
    grid = _ReapingGrid(tmp_path, _Servers(monkeypatch))
    monkeypatch.setattr(local, "run_grid", grid)
    for name, fields in (answers or {}).items():
        grid.answers[name] = grid.result(name, **fields)
    watched: list[bool] = []
    booting = local._booting
    monkeypatch.setattr(local, "_booting", lambda run, point, args: watched.append(True) or booting(run, point, args))
    base = _base() if golden else _base(golden_al=None)
    call = _call(
        tmp_path,
        _agentx_point(tmp_path, monkeypatch),
        long_context=staged_plan(cache),
        session_facts=SessionFacts(base_launch=base),
    )
    outcome = LocalMeasurementBackend().run_test(call)
    grid.watched = watched
    return grid, outcome


def _names(grid: _CheckGrid) -> list[str]:
    return [kwargs["grid"][0].name for kwargs in grid.calls]


def test_an_agentx_test_without_a_golden_layer_asks_its_measured_server_before_its_teardown(
    monkeypatch, tmp_path, cache
):
    grid, outcome = _agentx_run(monkeypatch, tmp_path, cache, golden=False)

    assert _names(grid) == ["test"], "no second boot"
    assert grid.calls[0]["launch"].server_lifecycle["cleanup"] is False, "the round leaves its server up for the check"
    assert grid.servers.started == ["test"] and grid.servers.asked == [PROMPTS] and grid.servers.flushes == 1
    found = read_outputs(tmp_path / "out")
    assert [e.status for e in found.prompts] == [PROMPT_OK] * PROMPTS and found.server == LONG_CONTEXT_HELD
    names = [p.name for p in outcome.phases]
    assert names.index(LONG_CONTEXT) < names.index("teardown")
    assert (outcome.returncode, outcome.failure_class) == (0, None)


def test_an_agentx_test_with_a_golden_layer_asks_a_check_server_booted_once_its_measured_server_is_down(
    monkeypatch, tmp_path, cache
):
    grid, outcome = _agentx_run(monkeypatch, tmp_path, cache, golden=True)

    assert _names(grid) == ["test", "check_server"]
    measured, boot = (call["launch"] for call in grid.calls)
    assert measured.server_lifecycle["cleanup"] is True, "the measured server is not held past its round"
    assert (boot.lifecycle_boot_only, boot.server_lifecycle["cleanup"]) == (True, False)
    assert boot.server_lifecycle == {**measured.server_lifecycle, "cleanup": False}, "the same port and pid directory"
    assert grid.calls[1]["recipe"].base.extra_envs == dict(CHECK_SERVER_ENVS), "the real-acceptance compose"
    assert grid.servers.started == ["test", "check_server"] and grid.servers.asked == [0, PROMPTS]
    assert grid.watched == [True], "the check server's boot is bounded by its round, not by the test's boot guard"
    found = read_outputs(tmp_path / "out")
    assert [e.status for e in found.prompts] == [PROMPT_OK] * PROMPTS
    assert found.server == LONG_CONTEXT_REAL_ACCEPTANCE
    assert grid.servers.live is None, "the check server is torn down"
    assert (outcome.returncode, outcome.failure_class) == (0, None)


def test_a_check_server_that_does_not_start_leaves_the_check_incomplete_and_the_test_succeeds(
    monkeypatch, tmp_path, cache
):
    failed = {"status": "failed", "returncode": 1, "error": "the server exited 1\nTraceback", "error_class": "crash"}
    grid, outcome = _agentx_run(monkeypatch, tmp_path, cache, golden=True, answers={"check_server": failed})

    assert _names(grid) == ["test", "check_server"] and grid.servers.asked == [0]
    found = read_outputs(tmp_path / "out")
    assert found.stopped == "check server did not start: the server exited 1 Traceback"
    assert {e.status for e in found.prompts} == {PROMPT_NOT_RUN} and found.server == LONG_CONTEXT_REAL_ACCEPTANCE
    assert (outcome.returncode, outcome.failure_class) == (0, None)


def test_a_check_server_boot_the_run_stopped_leaves_the_check_incomplete_and_the_measured_test_stands(
    monkeypatch, tmp_path, cache
):
    stopped = {"status": "failed", "returncode": 1, "error_class": SESSION_TIME_EXHAUSTED_CLASS}
    grid, outcome = _agentx_run(monkeypatch, tmp_path, cache, golden=True, answers={"check_server": stopped})

    assert _names(grid) == ["test", "check_server"]
    found = read_outputs(tmp_path / "out")
    assert found.stopped == f"check server did not start: {SESSION_TIME_EXHAUSTED_CLASS}"
    assert {e.status for e in found.prompts} == {PROMPT_NOT_RUN} and outcome.returncode == 0


@pytest.mark.parametrize("golden", [True, False], ids=["golden", "no-golden"])
def test_a_failed_agentx_test_runs_no_check_and_boots_no_check_server(monkeypatch, tmp_path, cache, golden):
    failed = {"status": "failed", "returncode": 2, "error": "the server died", "error_class": "crash"}
    grid, outcome = _agentx_run(monkeypatch, tmp_path, cache, golden=golden, answers={"test": failed})

    assert _names(grid) == ["test"]
    assert (outcome.returncode, SKIPPED in outcome.stderr) == (2, True)
    assert not (tmp_path / "out" / LONG_CONTEXT_DIR).exists()


def test_an_agentx_test_that_plans_no_long_context_check_holds_no_server_past_its_round(monkeypatch, tmp_path, cache):
    grid = _ReapingGrid(tmp_path, _Servers(monkeypatch))
    monkeypatch.setattr(local, "run_grid", grid)
    call = _call(
        tmp_path,
        _agentx_point(tmp_path, monkeypatch),
        session_facts=SessionFacts(base_launch=_base(golden_al=None)),
    )

    outcome = LocalMeasurementBackend().run_test(call)

    assert _names(grid) == ["test"] and grid.calls[0]["launch"].server_lifecycle["cleanup"] is True
    assert grid.servers.asked == [0] and grid.servers.flushes == 0
    assert not (tmp_path / "out" / LONG_CONTEXT_DIR).exists()
    assert outcome.returncode == 0


def test_a_call_naming_a_set_that_is_not_staged_is_refused_before_any_server_starts(monkeypatch, tmp_path, cache):
    grid = _grid(monkeypatch, tmp_path)
    plan = staged_plan(tmp_path / "elsewhere")

    with pytest.raises(TestCallRefused, match=f"long-context set {plan.prompt_set} cannot be used: .*not staged"):
        _run(tmp_path, cache, long_context=plan)

    assert grid.calls == []


def test_a_set_whose_file_differs_from_the_plans_hash_is_refused_naming_both_hashes(monkeypatch, tmp_path, cache):
    grid = _grid(monkeypatch, tmp_path)
    plan = staged_plan(cache)

    with pytest.raises(TestCallRefused, match="the sheet names " + "1" * 64):
        _run(tmp_path, cache, long_context=type(plan)(plan.prompt_set, "1" * 64, plan.length))

    assert grid.calls == []


@pytest.mark.parametrize("kind", ["profile", "repro"])
def test_a_profile_or_repro_test_does_not_run_the_check(tmp_path, cache, kind):
    call = _call(tmp_path, kind=kind, long_context=staged_plan(cache))

    with pytest.raises(TestCallRefused, match=f"a {kind} test does not run the long-context check"):
        local._validate_checks(call)
