# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A grid whose session froze a base runs its rounds on inference_suite, played here by ``ScriptedRounds``.

The contract: the measured, a caller's warmup, a caller's boot and a caller's reuse round are each one round with its
own run_dir; a launch that names no server runs the variant as one round that owns its server, which is stopped on the
variant's slot however the round ended; a caller's warmup round boots the caller's server and draws prompts of its own,
a caller's last reuse round takes the caller's server down, a failed step and a refusal map to their error classes, a
variant the session budget cannot admit is skipped unlaunched, and a session that froze no base runs nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from hyperloom.launch.tests._frozen_base import freeze_base
from hyperloom.rounds.grid import grid_base, grid_runner
from hyperloom.rounds.suite import rounds as suite_rounds
from hyperloom.rounds.failed_step import failed_step_error_class
from hyperloom.rounds.grid.grid_runner import GridLaunch, GridRecipe, GridVariant
from hyperloom.rounds.grid.grid_runner import run_grid
from hyperloom.rounds.suite.config import MEASURED_SEED
from hyperloom.rounds.suite.rounds import RUN_DIR_PREFIX, TOOL_CACHE_ENV
from hyperloom.rounds.workload.workload_envs import LaunchLayer
from hyperloom.rounds.suite.config import WARMUP_SEED
from hyperloom.rounds.tests.test_suite_config import _MODEL, _base
from hyperloom.rounds.tests.rehearsal import READY, STAGE_FAILED, LaunchAttempt, LaunchScenario, ScriptedRounds
from hyperloom.rounds.tests.rehearsal import VirtualClock
from hyperloom.rounds.tests.rehearsal.scenario import ScenarioError
from hyperloom.rounds.failure_evidence import ARGV_INVALID, ENGINE_CAPACITY
from hyperloom.rounds.round_stops import RUN_CANCELLED_CLASS
from inference_suite.contracts import FailedStep, LifecycleMode, RunLayout, WorkloadKind
from inference_suite.runtime.process import Reaped
from inference_suite.tests.test_compose import _launch

_HOT = {"output_throughput": 4701.6, "completed_requests": 64}
_COLD = {"output_throughput": 270.9, "completed_requests": 64}
_SCRUBBED_ENV = "GRID_SUITE_TEST_UNSET"
_CAPACITY_SERVER_LOG = (
    "(EngineCore pid=7) ERROR core.py:1349] EngineCore failed to start.\n"
    "(EngineCore pid=7) Traceback (most recent call last):\n"
    + "".join(f"(EngineCore pid=7)     frame {i}\n" for i in range(55))
    + "(EngineCore pid=7) ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (237).\n"
    "(APIServer pid=1) RuntimeError: Engine core initialization failed. Failed core proc(s): {}\n"
)


def _point(path: Path) -> Path:
    envs = {"TP": 2, "CONC": 8, "ISL": 256, "OSL": 256, "NUM_PROMPTS": 64, "NUM_WARMUPS": 2, "RUN_EVAL": "false"}
    bench = {
        "framework": "sglang",
        "model": _MODEL,
        "precision": "bf16",
        "run_mode": "local",
        "benchmark_script": "sglang_mi300x.sh",
        "envs": envs,
        "timeout_seconds": 600,
        "profiler": {"torch_profiler": {"enabled": False}},
        "gpu_selection": {"auto": False},
    }
    path.write_text(yaml.safe_dump({"benchmark": bench}), encoding="utf-8")
    return path


@pytest.fixture
def suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    session = tmp_path / "session"
    session.mkdir()
    freeze_base(session, _base("sglang"))
    cache = tmp_path / "tools"
    cache.mkdir()
    (cache / "staging_manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv(TOOL_CACHE_ENV, str(cache))
    monkeypatch.setenv(_SCRUBBED_ENV, "1")
    monkeypatch.setattr(grid_runner, "session_dir", lambda: session)
    monkeypatch.setattr(suite_rounds, "resolve_probe_python", lambda framework: sys.executable)
    monkeypatch.setattr(suite_rounds, "client_only_server_url", lambda: None)
    stopped: list[Path] = []

    def record_stop(pid_dir):
        stopped.append(Path(pid_dir))
        return Reaped((), ())

    monkeypatch.setattr(grid_runner, "stop", record_stop)
    monkeypatch.setattr(grid_base, "stop", record_stop)
    return SimpleNamespace(point=_point(tmp_path / "point.yaml"), out=tmp_path / "out", stopped=stopped)


def _play(
    monkeypatch,
    suite: SimpleNamespace,
    *attempts: LaunchAttempt,
    launch: GridLaunch = GridLaunch(),
    extra_envs: dict[str, str] | None = None,
    unset_envs: list[str] | None = None,
    name: str = "vA",
):
    rounds = ScriptedRounds(scenario=LaunchScenario(attempts=attempts), clock=VirtualClock(), launch=_launch())
    monkeypatch.setattr(suite_rounds, "run_round", rounds.run_round)
    recipe = GridRecipe(suite.point, base=LaunchLayer(extra_envs=extra_envs))
    row = asyncio.run(
        run_grid(variant=GridVariant(name, unset_envs=unset_envs), output_root=suite.out, recipe=recipe, launch=launch)
    )
    return row, rounds.calls, suite.out / f"variant_00_{name}"


def test_a_variant_whose_launch_names_no_server_is_one_round_that_owns_its_server(monkeypatch, suite):
    row, calls, slot = _play(monkeypatch, suite, LaunchAttempt(outcome=READY, metrics=_HOT))

    assert row.status == "succeeded", row
    assert row.output_throughput == pytest.approx(_HOT["output_throughput"])
    (config,) = (call.config for call in calls)
    assert (config.lifecycle.mode, config.fixed.seed) == (LifecycleMode.OWN, MEASURED_SEED)
    assert row.workspace == str(slot / f"{RUN_DIR_PREFIX}0")
    assert row.report_path == str(RunLayout(slot / f"{RUN_DIR_PREFIX}0").report)
    assert suite.stopped == [slot]


def test_a_variants_server_is_stopped_when_its_measured_round_raises(monkeypatch, suite):
    def run_round(config, *, cancel=None):
        raise RuntimeError("the round broke")

    monkeypatch.setattr(suite_rounds, "run_round", run_round)

    with pytest.raises(RuntimeError, match="the round broke"):
        asyncio.run(run_grid(variant=GridVariant("vA"), output_root=suite.out, recipe=GridRecipe(suite.point)))

    assert suite.stopped == [suite.out / "variant_00_vA"]


def test_the_pids_that_outlive_a_stopped_variants_server_are_named_on_its_row(monkeypatch, suite):
    monkeypatch.setattr(suite_rounds, "cancel_scope_listener", _cancelled_scope)
    monkeypatch.setattr(grid_runner, "stop", lambda pid_dir: Reaped((), (4242,)))

    row, _, _ = _play(monkeypatch, suite, LaunchAttempt(outcome=READY, metrics=_HOT))

    assert row.status == "skipped"
    assert row.nonfatal_warnings == ["server_survived_teardown:4242"]


def test_a_callers_warmup_round_boots_the_server_its_measured_round_reuses_on_other_prompts(
    monkeypatch, suite, tmp_path
):
    """The rounds of a test whose caller holds the server: a discarded bench boots it, the measured one reuses it."""
    pid_dir = tmp_path / "arm"
    held = {"pid_dir": str(pid_dir), "port": 30001}
    warmup_row, (warmup_call,), warmup_slot = _play(
        monkeypatch,
        suite,
        LaunchAttempt(outcome=READY, metrics=_COLD),
        launch=GridLaunch(server_lifecycle={**held, "cleanup": False}, warmup_round=True),
        name="warmup",
    )
    assert pid_dir not in suite.stopped, "the warmup leaves the caller's server up"
    measured_row, (measured_call,), slot = _play(
        monkeypatch,
        suite,
        LaunchAttempt(outcome=READY, metrics=_HOT),
        launch=GridLaunch(server_lifecycle={**held, "cleanup": True}, server_already_ready=True),
    )

    assert (warmup_row.status, measured_row.status) == ("succeeded", "succeeded"), (warmup_row, measured_row)
    assert warmup_row.output_throughput == pytest.approx(_COLD["output_throughput"])
    assert measured_row.output_throughput == pytest.approx(_HOT["output_throughput"])
    warmup, measured = warmup_call.config, measured_call.config
    assert (warmup.lifecycle.mode, warmup.lifecycle.pid_dir) == (LifecycleMode.BOOT, str(pid_dir))
    assert (measured.lifecycle.mode, measured.lifecycle.pid_dir) == (LifecycleMode.REUSE, str(pid_dir))
    assert (warmup.fixed.seed, measured.fixed.seed) == (WARMUP_SEED, MEASURED_SEED)
    assert warmup.server.port == measured.server.port == 30001
    assert warmup_row.workspace == str(warmup_slot / f"{RUN_DIR_PREFIX}0")
    assert measured_row.workspace == str(slot / f"{RUN_DIR_PREFIX}0")
    assert pid_dir in suite.stopped, "the last round takes it down"


@pytest.mark.parametrize("extra_envs", [{}, {"RUN_EVAL": "true", "NUM_PROMPTS": "1"}])
def test_a_callers_boot_round_boots_its_server_and_leaves_it_up(monkeypatch, suite, tmp_path, extra_envs):
    """A boot-only launch runs no load and no eval, whatever the point's client knobs say and without a phase env."""
    pid_dir = tmp_path / "arm"
    lifecycle = {"cleanup": False, "pid_dir": str(pid_dir), "port": 30001}
    row, calls, slot = _play(
        monkeypatch,
        suite,
        LaunchAttempt(outcome=READY),
        launch=GridLaunch(server_lifecycle=lifecycle, lifecycle_boot_only=True),
        extra_envs=extra_envs,
    )

    assert row.status == "succeeded", row
    assert row.note == "server_lifecycle_boot_only"
    (config,) = (call.config for call in calls)
    assert (config.lifecycle.mode, config.lifecycle.pid_dir) == (LifecycleMode.BOOT, str(pid_dir))
    assert config.workload is WorkloadKind.NONE
    assert config.fixed is None
    assert not config.eval.enabled
    assert config.server.port == 30001
    assert pid_dir not in suite.stopped


@pytest.mark.parametrize(("cleanup", "stops_caller"), [(False, False), (True, True)])
def test_a_callers_reuse_round_reuses_its_server_and_the_last_one_takes_it_down(
    monkeypatch, suite, tmp_path, cleanup, stops_caller
):
    pid_dir = tmp_path / "arm"
    lifecycle = {"cleanup": cleanup, "pid_dir": str(pid_dir), "port": 30001}
    row, calls, _ = _play(
        monkeypatch,
        suite,
        LaunchAttempt(outcome=READY, metrics=_HOT),
        launch=GridLaunch(server_lifecycle=lifecycle, server_already_ready=True),
    )

    assert row.status == "succeeded", row
    (config,) = (call.config for call in calls)
    assert (config.lifecycle.mode, config.lifecycle.pid_dir) == (LifecycleMode.REUSE, str(pid_dir))
    assert (pid_dir in suite.stopped) is stops_caller


def test_a_round_stopped_at_a_step_fails_the_variant_under_that_steps_class(monkeypatch, suite):
    row, _, slot = _play(monkeypatch, suite, LaunchAttempt(outcome=STAGE_FAILED, stage="argv_parse"))

    assert row.status == "failed"
    assert row.error_class == ARGV_INVALID
    assert row.workspace == str(slot / f"{RUN_DIR_PREFIX}0")


def test_a_server_that_exits_on_a_capacity_error_fails_the_variant_as_engine_capacity(monkeypatch, suite):
    row, _, _ = _play(
        monkeypatch, suite, LaunchAttempt(outcome=STAGE_FAILED, stage="engine_init", server_log=_CAPACITY_SERVER_LOG)
    )

    assert row.status == "failed"
    assert row.error_class == ENGINE_CAPACITY


def test_a_cancelled_round_is_the_runs_own_stop(monkeypatch, suite):
    """The variant a cancel reaches is skipped, and its server stopped once."""
    monkeypatch.setattr(suite_rounds, "cancel_scope_listener", _cancelled_scope)
    row, calls, slot = _play(monkeypatch, suite, LaunchAttempt(outcome=READY, metrics=_HOT))

    assert row.status == "skipped"
    assert row.error_class == RUN_CANCELLED_CLASS
    assert len(calls) == 1
    assert suite.stopped == [slot]


def test_a_round_refused_before_it_ran_fails_as_staging_missing_and_says_why_in_the_log(
    monkeypatch, suite, tmp_path, caplog
):
    monkeypatch.setenv(TOOL_CACHE_ENV, str(tmp_path / "unstaged"))

    with caplog.at_level("WARNING", logger=grid_runner.log.name):
        row, calls, _ = _play(monkeypatch, suite, LaunchAttempt(outcome=READY, metrics=_HOT))

    assert row.status == "failed"
    assert row.error_class == FailedStep.STAGING_MISSING.value
    assert not calls
    (refusal,) = [r for r in caplog.records if "refused before it ran" in r.getMessage()]
    assert row.error in refusal.getMessage() and refusal.exc_info is not None


@pytest.mark.parametrize("unset_envs", [None, [_SCRUBBED_ENV]], ids=["inherited", "unset"])
def test_a_variants_unset_envs_are_not_inherited_by_its_rounds(monkeypatch, suite, unset_envs):
    _, calls, _ = _play(monkeypatch, suite, LaunchAttempt(outcome=READY, metrics=_HOT), unset_envs=unset_envs)

    (config,) = (call.config for call in calls)
    assert (_SCRUBBED_ENV in config.server.env_inherit) is (unset_envs is None)


def test_the_servers_a_round_starts_are_pinned_to_the_cpus_the_host_names(monkeypatch, suite):
    cpus = tuple(sorted(os.sched_getaffinity(0))[:2])
    monkeypatch.setenv("HYPERLOOM_SERVER_CPUS", ",".join(str(cpu) for cpu in cpus))
    _, calls, _ = _play(monkeypatch, suite, LaunchAttempt(outcome=READY, metrics=_HOT))

    assert [call.config.server.cpus for call in calls] == [cpus]


def test_server_cpus_that_name_no_cpu_list_refuse_the_round_as_an_invalid_config(monkeypatch, suite):
    monkeypatch.setenv("HYPERLOOM_SERVER_CPUS", "all")
    row, calls, _ = _play(monkeypatch, suite, LaunchAttempt(outcome=READY))

    assert row.status == "failed" and row.error_class == failed_step_error_class(FailedStep.CONFIG_INVALID), row
    assert "HYPERLOOM_SERVER_CPUS" in row.error
    assert not calls


def test_a_point_without_a_frozen_base_is_refused_as_an_invalid_config_and_runs_nothing(monkeypatch, suite, tmp_path):
    monkeypatch.setattr(grid_runner, "session_dir", lambda: tmp_path / "no_base")
    row, calls, _ = _play(monkeypatch, suite, LaunchAttempt(outcome=READY))

    assert row.status == "failed" and row.error_class == failed_step_error_class(FailedStep.CONFIG_INVALID), row
    assert not calls


class _Scope:
    reason = "operator cancelled"


class _cancelled_scope:
    def __enter__(self):
        return _Scope()

    def __exit__(self, *exc):
        return False


def _agentx(point: Path) -> None:
    document = yaml.safe_load(point.read_text())
    launch = {"replace_args": True, "append_args": list(_base("sglang").args)}
    document["benchmark"]["agentx"] = {"enabled": True, "launch_overrides": launch}
    document["benchmark"]["envs"]["WEKA_LOADER_OVERRIDE"] = "/traces"
    point.write_text(yaml.safe_dump(document), encoding="utf-8")


@pytest.mark.parametrize(
    ("ready", "mode"), [(False, LifecycleMode.BOOT), (True, LifecycleMode.REUSE)], ids=["boots", "reuses"]
)
def test_an_agentx_round_holds_the_server_its_caller_asked_for(monkeypatch, suite, tmp_path, ready, mode):
    """A held AgentX round boots the server the rounds after it reuse; one that owned its own would boot again."""
    _agentx(suite.point)
    played = []

    def run_round(config, *, cancel=None):  # ScriptedRounds plays no AgentX load: the round's shape is the contract
        played.append(config)
        raise ScenarioError("the round is not played")

    monkeypatch.setattr(suite_rounds, "run_round", run_round)
    held = {"cleanup": False, "pid_dir": str(tmp_path / "held"), "port": 30001}
    launch = GridLaunch(server_lifecycle=held, server_already_ready=ready)

    with contextlib.suppress(ScenarioError):
        asyncio.run(
            run_grid(variant=GridVariant("vA"), output_root=suite.out, recipe=GridRecipe(suite.point), launch=launch)
        )

    assert [(c.workload, c.lifecycle.mode, c.lifecycle.pid_dir) for c in played] == [
        (WorkloadKind.AGENTX, mode, held["pid_dir"])
    ]
