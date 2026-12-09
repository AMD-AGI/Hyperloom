# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The grid's callers on a session that froze a base: their rounds run on inference_suite, played by ScriptedRounds.

The contract: a conc sweep arm boots one server on its first rung, measures that rung on it, reuses it for every rung
after, and every rung serves the same launch; the arm's server and an explore variant's server are reaped with
``stop`` on the directory their rounds shared it through, however the rounds ended; explore launches one server once
per round, starts no variant its session or phase budget cannot fit, launches none that only restates the argv or
environment of the session's base, and under ``--no-source-changes`` none that names a file of the session; a
specialist rebench is one round that owns its server on the port it reports.
"""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from hyperloom.common.deadline import Deadline
from hyperloom.orchestrator.conc_sweep import runner as conc_sweep
from hyperloom.inference_optimizer.session.paths import ENV_CURRENT_SESSION_DIR
from hyperloom.orchestrator.actions.executors.serving import _server_lifecycle
from hyperloom.orchestrator.actions.executors.grid._grid_base import TS_SKIPPED_DEDUP, VariantResult
from hyperloom.orchestrator.actions.executors._suite import rounds as suite_rounds
from hyperloom.orchestrator.actions.executors import explore as explore_module
from hyperloom.orchestrator.actions.executors.explore import BASELINE_NOOP, NAMES_SESSION_FILE, ExploreExecutor
from hyperloom.orchestrator.actions.executors.tests.test_grid_suite_round import _HOT, suite  # noqa: F401
from hyperloom.orchestrator.rehearsal import READY, LaunchAttempt, LaunchScenario, ScriptedRounds, VirtualClock
from hyperloom.orchestrator.rehearsal import installed_clock
from hyperloom.orchestrator.specialists.rebench import RebenchBenchmark, RebenchServer, run_specialist_rebench
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.tests._session_base import freeze_base, session_base
from inference_suite.contracts import LifecycleMode, Workload, WorkloadKind
from inference_suite.tests.test_compose import _launch

_PORT = 30123


@pytest.fixture
def eligible(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every point lifecycle-eligible on ``_PORT``."""
    params = {"eligible": True, "framework": "sglang", "port": _PORT, "reason": ""}
    monkeypatch.setattr(_server_lifecycle, "resolve_lifecycle_params", lambda _path: params)
    monkeypatch.setattr(conc_sweep, "resolve_lifecycle_params", lambda _path: params)


def _rounds(monkeypatch: pytest.MonkeyPatch, count: int) -> ScriptedRounds:
    attempts = tuple(LaunchAttempt(outcome=READY, metrics=_HOT) for _ in range(count))
    rounds = ScriptedRounds(scenario=LaunchScenario(attempts=attempts), clock=VirtualClock(), launch=_launch())
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    return rounds


def _session(suite: SimpleNamespace) -> Path:
    return suite.point.parent / "session"


def _sweep(monkeypatch, suite: SimpleNamespace, concs: list[int]) -> list:
    """Sweep both arms over ``concs`` and return the config of every round played."""
    rounds = _rounds(monkeypatch, 2 * len(concs))
    state = replace(
        SharedState.load_or_init(_session(suite)),
        framework="sglang",
        tp=2,
        conc=concs[0],
        isl=1024,
        osl=1024,
        baseline_config_path=str(suite.point),
        current_best={"extra_envs": {"SGLANG_X": "1"}},
        cumulative_gain_validated=5.0,
        conc_sweep_concs=list(concs),
    )
    state.save(_session(suite))

    def materialize(src: Path, out_dir: Path, **_kw: object) -> Path:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(src, Path(out_dir) / "conc_sweep_base.with_envs.yaml"))

    monkeypatch.setattr(conc_sweep, "prepare_grid_benchmark_config", materialize)
    with installed_clock(rounds.clock):
        payload = asyncio.run(conc_sweep.run_conc_sweep(_session(suite)))
    assert payload["summary"]["successful_pairs"] == len(concs), payload
    return [call.config for call in rounds.calls]


def test_a_conc_sweep_arm_boots_on_its_first_rung_reuses_one_launch_and_is_reaped(
    monkeypatch,
    suite,
    eligible,
):
    configs = _sweep(monkeypatch, suite, [8, 16])

    arms: dict[str, list] = {}
    for config in configs:
        arms.setdefault(config.lifecycle.pid_dir, []).append(config)
    assert len(arms) == 2
    for pid_dir, (boot, reuse) in arms.items():
        assert Path(pid_dir).name.startswith("server_")
        assert (boot.lifecycle.mode, reuse.lifecycle.mode) == (LifecycleMode.BOOT, LifecycleMode.REUSE)
        assert boot.workload is WorkloadKind.FIXED and boot.fixed.concurrency == 8
        assert reuse.fixed.concurrency == 16
        assert boot.server == reuse.server
        assert Path(pid_dir) in suite.stopped


def test_a_conc_sweep_arm_whose_only_rung_booted_its_server_is_reaped_when_the_arm_ends(
    monkeypatch,
    suite,
    eligible,
):
    configs = _sweep(monkeypatch, suite, [8])

    assert [config.lifecycle.mode for config in configs] == [LifecycleMode.BOOT] * 2
    assert {Path(config.lifecycle.pid_dir) for config in configs} <= set(suite.stopped)


@pytest.mark.parametrize("outcome", ["measured", "raised"])
def test_an_explore_variants_server_is_reaped_through_its_slot(monkeypatch, suite, eligible, tmp_path, outcome):
    async def grid(**_kw):
        if outcome == "raised":
            raise RuntimeError("the grid broke")
        return []

    monkeypatch.setattr(explore_module, "run_grid", grid)
    state = SharedState()
    state.baseline_tput = 800.0
    task = SimpleNamespace(
        task_id="explore-1",
        params={
            "config_path": str(suite.point),
            "output_dir": str(tmp_path / "explore"),
            "base_tput": 800.0,
            "keep_threshold_pct": 1.0,
            "grid": [{"name": "v0", "extra_args": "--max-running-requests 64", "extra_envs": {}}],
        },
    )

    run = ExploreExecutor(session_dir=_session(suite))(SimpleNamespace(task=task, extra={"shared_state": state}))
    if outcome == "raised":
        with pytest.raises(RuntimeError, match="the grid broke"):
            asyncio.run(run)
    else:
        asyncio.run(run)

    slot = tmp_path / "explore" / "v00_v0"
    assert suite.stopped == [slot]


def test_a_specialist_rebench_runs_one_round_that_owns_its_server_on_the_port_it_reports(monkeypatch, suite, tmp_path):
    rounds = _rounds(monkeypatch, 1)

    result = asyncio.run(
        run_specialist_rebench(
            output_dir=tmp_path / "rebench",
            benchmark=RebenchBenchmark(config_path=suite.point),
            server=RebenchServer(extra_envs={"RUN_EVAL": "false"}, port=_PORT),
        )
    )

    assert result["ok"] is True, result
    assert result["output_throughput"] == pytest.approx(_HOT["output_throughput"])
    (config,) = (call.config for call in rounds.calls)
    assert config.lifecycle.mode is LifecycleMode.OWN
    assert config.server.port == result["port"] == _PORT


def _explore(
    monkeypatch,
    suite: SimpleNamespace,
    tmp_path: Path,
    rows: list[dict],
    state: SharedState,
    *,
    rounds: ScriptedRounds | None = None,
    phase_deadline: Deadline | None = None,
    **params,
):
    """Run explore over ``rows`` on played rounds, which play no eval; return its result and the rounds launched."""
    rounds = rounds or _rounds(monkeypatch, 2 * len(rows))
    task = SimpleNamespace(
        task_id="explore-1",
        params={
            "config_path": str(suite.point),
            "output_dir": str(tmp_path / "explore"),
            "base_tput": 800.0,
            "keep_threshold_pct": 1.0,
            "baseline_double_run": False,
            "grid": [{"extra_envs": {"RUN_EVAL": "false"}, **row} for row in rows],
            **params,
        },
    )
    executor = ExploreExecutor(session_dir=_session(suite))
    with installed_clock(rounds.clock):
        extra = {"shared_state": state, "phase_deadline": phase_deadline}
        result = asyncio.run(executor(SimpleNamespace(task=task, extra=extra)))
    return result, rounds.calls


def test_explore_benches_two_rows_that_launch_one_server_once(monkeypatch, suite, tmp_path):
    """The second row spells the first row's change twice, and the server applies the last spelling."""
    state = SharedState.load_or_init(_session(suite))
    state.baseline_tput = _HOT["output_throughput"]
    rows = [
        {"name": "v_a", "extra_args": "--max-running-requests 64"},
        {"name": "v_b", "extra_args": "--max-running-requests 32 --max-running-requests 64"},
    ]

    result, calls = _explore(monkeypatch, suite, tmp_path, rows, state, base_tput=_HOT["output_throughput"])

    assert len(calls) == 1, result
    assert [(row["name"], row["reason"]) for row in result["skipped_dup"]] == [("v_b", "round_dup")]


@pytest.mark.parametrize(
    ("session_minutes", "phase_sec", "error_class"),
    [(3.0, None, "session_time_exhausted"), (600.0, 10.0, "phase_time_exhausted")],
    ids=["session", "phase"],
)
def test_explore_starts_no_variant_the_budget_cannot_fit(
    monkeypatch, suite, tmp_path, session_minutes, phase_sec, error_class
):
    """A variant expected to take 600s starts neither with about 60s of the session left nor with 10s of the phase."""
    state = SharedState.load_or_init(_session(suite))
    state.baseline_tput = 800.0
    state.max_minutes = session_minutes
    rows = [{"name": "v_too_long", "extra_args": "--max-running-requests 64"}]
    rounds = _rounds(monkeypatch, 1)
    phase = None if phase_sec is None else Deadline.after(phase_sec, now=rounds.clock.monotonic())

    result, calls = _explore(
        monkeypatch, suite, tmp_path, rows, state, rounds=rounds, phase_deadline=phase, baseline_runtime_sec=600.0
    )

    assert calls == []
    assert result["error_class"] == error_class
    assert "1 variant(s) went unmeasured" in result["error"]
    assert result["explore_search_update"]["tested"] == {}


_RECIPE_ARGS = ("--mem-fraction-static", "0.8", "--chunked-prefill-size", "16384")
_RECIPE_ENV = {"SGLANG_USE_AITER": "1", "OMP_NUM_THREADS": "1"}


def _serve_the_recipe_base(suite: SimpleNamespace, monkeypatch, workload: Workload) -> None:
    """Freeze a base whose recipe sets ``_RECIPE_ARGS`` and ``_RECIPE_ENV``, and bind ``suite.point`` to it."""
    session = _session(suite)
    monkeypatch.setenv(ENV_CURRENT_SESSION_DIR, str(session))
    base = session_base(_RECIPE_ARGS, _RECIPE_ENV)
    if workload is Workload.AGENTX:
        base = replace(base, query=replace(base.query, workload=Workload.AGENTX, isl=None, osl=None))
        document = yaml.safe_load(suite.point.read_text(encoding="utf-8"))
        document["benchmark"]["agentx"] = {"enabled": True, "launch_overrides": {"version": 1}}
        suite.point.write_text(yaml.safe_dump(document), encoding="utf-8")
    freeze_base(session, base)


@pytest.mark.parametrize("workload", [Workload.FIXED, Workload.AGENTX], ids=["fixed", "agentx"])
def test_explore_launches_no_variant_that_only_restates_the_recipe_base(
    monkeypatch, suite, eligible, tmp_path, workload
):
    """The base's own argv and env are already in effect, so restating them launches the base again.

    A restatement is answered without a launch, ahead of the round or at its turn, and its ledger row says why;
    a variant that changes one of the recipe's values still runs.
    """
    _serve_the_recipe_base(suite, monkeypatch, workload)
    launched: list[str] = []

    async def run_grid(*, grid, **_kw):
        (variant,) = grid
        launched.append(variant.name)
        return [VariantResult(variant.name, variant.extra_server_args, dict(variant.extra_envs), status="failed")]

    monkeypatch.setattr(explore_module, "run_grid", run_grid)
    rows = [
        {"name": "restates-recipe-env", "extra_envs": dict(_RECIPE_ENV)},
        {"name": "changes-recipe-arg", "extra_args": "--chunked-prefill-size 8192", "extra_envs": {}},
        {"name": "restates-recipe-args", "extra_args": " ".join(_RECIPE_ARGS), "extra_envs": {}},
        {"name": "changes-recipe-env", "extra_envs": {"SGLANG_USE_AITER": "0"}},
    ]
    state = SharedState.load_or_init(_session(suite))
    state.baseline_tput = 800.0

    result, _ = _explore(monkeypatch, suite, tmp_path, rows, state)

    assert launched == ["changes-recipe-arg", "changes-recipe-env"]
    assert [(row["name"], row["reason"]) for row in result["skipped_dup"]] == [
        ("restates-recipe-env", BASELINE_NOOP),
        ("restates-recipe-args", BASELINE_NOOP),
    ]
    ledger = {row["name"]: row for row in result["explore_search_update"]["tested"].values()}
    for name in ("restates-recipe-env", "restates-recipe-args"):
        assert (ledger[name]["outcome"], ledger[name]["reason"]) == (TS_SKIPPED_DEDUP, BASELINE_NOOP)


@pytest.mark.parametrize("flag", [True, False], ids=["under the flag", "without it"])
def test_explore_launches_no_variant_naming_a_session_file_under_no_source_changes(monkeypatch, suite, tmp_path, flag):
    """Every grid reaches the round, the automatic bench's included, which admits nothing: rows recorded before a
    resume turned the flag on and rows under the ``extra_server_args`` key among them. Under the flag a variant that
    points the server at a file of the session is answered without a launch, and its ledger row says why, so the
    proposal queue moves past it."""
    session = _session(suite)
    scratch = session / "runs" / "specialist" / "spec-1" / "scratch"
    scratch.mkdir(parents=True)
    template, table = scratch / "template.jinja", scratch / "tuned.csv"
    for written in (template, table):
        written.write_text("x", encoding="utf-8")
    launched: list[str] = []

    async def run_grid(*, grid, **_kw):
        (variant,) = grid
        launched.append(variant.name)
        return [VariantResult(variant.name, variant.extra_server_args, dict(variant.extra_envs), status="failed")]

    monkeypatch.setattr(explore_module, "run_grid", run_grid)
    rows = [
        {"name": "templated", "extra_args": f"--chat-template {template}"},
        {"name": "aliased", "extra_server_args": f"--completion-template {template}"},
        {"name": "tuned", "extra_envs": {"RUN_EVAL": "false", "AITER_CONFIG_GEMM_BF16": str(table)}},
        {"name": "plain", "extra_args": "--max-running-requests 64"},
    ]
    state = SharedState.load_or_init(session)
    state.baseline_tput = 800.0
    state.no_source_changes = flag

    result, _ = _explore(monkeypatch, suite, tmp_path, rows, state)

    refused = ["templated", "aliased", "tuned"] if flag else []
    assert launched == [row["name"] for row in rows if row["name"] not in refused]
    assert [(row["name"], row["reason"]) for row in result["skipped_dup"]] == [
        (name, NAMES_SESSION_FILE) for name in refused
    ]
    ledger = {row["name"]: row for row in result["explore_search_update"]["tested"].values()}
    for name in refused:
        assert (ledger[name]["outcome"], ledger[name]["reason"]) == (TS_SKIPPED_DEDUP, NAMES_SESSION_FILE)
