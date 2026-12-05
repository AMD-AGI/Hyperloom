# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom enablement``: the flags it takes, the session it asks for, the handover it leaves and its exit code."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.contracts.enablement_handover import (
    HANDOVER_FILE,
    Handover,
    HandoverIdentity,
    Rebuild,
    Verdict,
    read_handover,
)
from hyperloom.inference_optimizer.cli import SessionEnd, optimize_args
from hyperloom.orchestrator.enablement import cli
from hyperloom.orchestrator.enablement.handover import writer
from hyperloom.orchestrator.enablement.handover.writer import LaneEnd, handover_dir, write_stopped_handover
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.tests._session_base import freeze_session_base
from inference_suite.contracts.launch import LaunchArg, LaunchEnv, LayerSource

from ._handover_session import measured_baseline

CLOSURE = {"interpreter": "/usr/bin/python3", "interpreter_tag": "3.12.3", "distributions": {"sglang": "0.5.21"}}
IDENTITY = HandoverIdentity(
    session_id="session-1",
    writer_version="1.2.1",
    model="org/model",
    framework="sglang",
    board="mi355x",
    workload="fixed",
    tp=1,
    ep=1,
)


# --- the flags -------------------------------------------------------------------------------------------------------


def test_the_help_lists_the_exposed_flags_and_no_other() -> None:
    parser = cli.build_parser()
    listed = {flag for action in parser._actions for flag in action.option_strings if flag.startswith("--")}

    assert listed == cli.EXPOSED_FLAGS | {"--help", "--verbose", "--enablement"}


@pytest.mark.parametrize(
    "argv",
    [
        ["--target-gain", "10"],
        ["--no-kernel"],
        ["--nodes", "2"],
        ["--enable-conc-sweep"],
        ["--degraded-pr"],
        ["--warm-replay-min-confidence", "0.5"],
        ["--quantize"],
        ["--enablement", "off"],
        ["--max-h", "1"],
    ],
)
def test_a_flag_of_optimize_alone_is_a_usage_error(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as refused:
        cli.build_parser().parse_args(["--model", "/models/m", *argv])

    assert refused.value.code == 2
    assert "usage: hyperloom enablement" in capsys.readouterr().err


def test_the_session_runs_no_optimization_whatever_the_flags() -> None:
    args = cli.build_parser().parse_args(
        ["--model", "/models/m", "--framework", "vllm", "--enablement", "eval", "--max-hours", "3", "-v"]
    )

    session = cli.session_args(args)

    assert (session.no_framework_agent, session.no_kernel, session.no_warm_replay) == (True, True, True)
    assert (session.enable_conc_sweep, session.degraded_kb) == (False, True)
    assert (session.research_scout, session.static_recon, session.recipe_sediment) == (False, False, False)
    assert (str(session.model), session.framework, session.enablement) == ("/models/m", "vllm", "eval")
    assert (session.max_hours, session.verbose) == (3.0, 1)


def test_what_the_command_does_not_take_is_at_the_default_of_optimize() -> None:
    session = vars(cli.session_args(cli.build_parser().parse_args(["--model", "/models/m"])))
    optimize = vars(optimize_args(["--model", "/models/m", *cli.FIXED_OPTIMIZE_ARGV]))

    assert session == optimize


# --- the exit code ---------------------------------------------------------------------------------------------------


def _enabled(*unexpressed: str) -> Handover:
    rebuild = Rebuild.NO if unexpressed else Rebuild.FROM_HANDOVER
    verdict = Verdict(enabled=True, origin="boot", rebuild=rebuild, rebuild_reason="r", baseline_throughput=1500.0)
    return Handover(identity=IDENTITY, verdict=verdict, launch="sha256:" + "a" * 64, unexpressed=unexpressed)


@pytest.mark.parametrize(
    ("handover", "code"),
    [
        (_enabled(), 0),
        (_enabled("launch_env:LD_PRELOAD", "patch:fix.patch"), 0),
        (_enabled("active_runtime"), 5),
        (_enabled("active_runtime", "setup_commands:" + "b" * 64), 5),
        (
            Handover(
                identity=IDENTITY,
                verdict=Verdict(
                    enabled=False,
                    origin="boot",
                    rebuild=Rebuild.NO,
                    rebuild_reason="the combo was not enabled",
                    stop_reason="enablement_attempts_exhausted",
                ),
            ),
            1,
        ),
    ],
)
def test_the_exit_code_is_read_from_the_handover(handover: Handover, code: int) -> None:
    assert cli.exit_code(handover) == code


# --- the conclusion --------------------------------------------------------------------------------------------------


def _session(tmp_path: Path, *, stop_reason: str, throughput: float) -> SessionEnd:
    """A stopped session whose lane never opened; a positive ``throughput`` is the baseline it anchored."""
    base = freeze_session_base(tmp_path, args=("--attention-backend", "triton"), env={"BASE_ENV": "1"})
    state = SharedState.load_or_init(tmp_path)
    state.session_id, state.framework = "session-1", "sglang"
    state.set_stop_reason(stop_reason)
    if throughput > 0:
        measured = measured_baseline(
            tmp_path,
            base,
            args=[LaunchArg("--attention-backend", ("triton",), LayerSource.BASE)],
            env=[LaunchEnv("BASE_ENV", "1", LayerSource.BASE)],
        )
        state.baseline_tput, state.baseline_accuracy = throughput, 0.72
        state.last_baseline = {"workspace": measured.run_dir}
    return SessionEnd(tmp_path, state, stop_reason)


@pytest.fixture
def _readable_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(writer.keep_probe, "probe_keep_environment", lambda *_a, **_k: (dict(CLOSURE), {}))


@pytest.mark.usefixtures("_readable_environment")
def test_a_baseline_that_needed_no_repair_is_handed_over_as_measured(tmp_path: Path, capsys) -> None:
    end = _session(tmp_path, stop_reason="cycle_end_done", throughput=1500.0)

    assert cli.conclude(end) == 0

    handover = read_handover(handover_dir(tmp_path))
    verdict = handover.verdict
    assert (verdict.enabled, verdict.origin, verdict.rebuild) == (True, "none", Rebuild.FROM_HANDOVER)
    assert (verdict.baseline_throughput, verdict.accuracy) == (1500.0, 0.72)
    assert handover.components == () and handover.unexpressed == ()
    assert handover.environment.setup is None and handover.environment.files == ()
    out = capsys.readouterr().out
    assert f"Handover          : {handover_dir(tmp_path).resolve()}" in out
    assert "enabled (nothing to repair)" in out
    assert f"--enablement-handover {handover_dir(tmp_path).resolve()}" in out


@pytest.mark.parametrize("stop_reason", ["host_gpus_unavailable", "server_argv_invalid", "time_exhausted", "signal"])
def test_a_session_that_anchored_no_baseline_hands_over_why_it_stopped(tmp_path: Path, capsys, stop_reason) -> None:
    end = _session(tmp_path, stop_reason=stop_reason, throughput=0.0)

    assert cli.conclude(end) == 1

    directory = handover_dir(tmp_path)
    handover = read_handover(directory)
    assert sorted(path.name for path in directory.iterdir()) == [HANDOVER_FILE]
    verdict = handover.verdict
    assert (verdict.enabled, verdict.origin, verdict.stop_reason) == (False, "none", stop_reason)
    out = capsys.readouterr().out
    assert f"not enabled (stop_reason={stop_reason})" in out and "Next step" not in out


@pytest.mark.usefixtures("_readable_environment")
def test_a_run_interrupted_after_its_baseline_is_not_handed_over_as_enabled(tmp_path: Path) -> None:
    end = _session(tmp_path, stop_reason="signal", throughput=1500.0)

    assert cli.conclude(end) == 1
    assert read_handover(handover_dir(tmp_path)).verdict.stop_reason == "signal"


@pytest.mark.parametrize("origin", ["boot", "eval"])
def test_a_lane_cut_short_hands_over_its_origin_and_the_stop_reason(tmp_path: Path, origin: str) -> None:
    end = _session(tmp_path, stop_reason="time_exhausted", throughput=0.0)
    end.state.enablement.record_launch_observation(log="RuntimeError: no kernel image", observation_path="")
    if origin == "eval":
        end.state.enablement.origin = "eval"

    assert cli.conclude(end) == 1
    verdict = read_handover(handover_dir(tmp_path)).verdict
    assert (verdict.enabled, verdict.origin, verdict.stop_reason) == (False, origin, "time_exhausted")


def test_the_handover_the_lane_left_is_the_one_concluded_on(tmp_path: Path, capsys) -> None:
    end = _session(tmp_path, stop_reason="enablement_attempts_exhausted", throughput=0.0)
    left = write_stopped_handover(tmp_path, end.state, LaneEnd("boot", "enablement_attempts_exhausted"))
    end.state.enablement.record_handover(left.relative_to(tmp_path).as_posix())
    before = (left / HANDOVER_FILE).read_bytes()

    assert cli.conclude(end) == 1
    assert (left / HANDOVER_FILE).read_bytes() == before
    assert "stop_reason=enablement_attempts_exhausted" in capsys.readouterr().out


def test_a_handover_the_lane_could_not_write_is_not_replaced(tmp_path: Path, capsys) -> None:
    end = _session(tmp_path, stop_reason="cycle_end_done", throughput=1500.0)
    end.state.enablement.record_handover_failure("OSError: disk full")

    assert cli.conclude(end) == 1
    assert not (handover_dir(tmp_path) / HANDOVER_FILE).exists()
    assert "left no handover" in capsys.readouterr().err


def test_a_supervisor_restart_ends_a_leg_and_leaves_no_handover(tmp_path: Path) -> None:
    end = _session(tmp_path, stop_reason="supervisor_restart_requested", throughput=0.0)

    assert cli.conclude(end) == 1
    assert not handover_dir(tmp_path).exists()


# --- the entry -------------------------------------------------------------------------------------------------------


def test_a_multi_node_cluster_is_refused_before_any_session(monkeypatch, capsys) -> None:
    monkeypatch.setenv("INFERENCE_OPTIMIZER_NODES", "2")
    monkeypatch.setattr(cli, "run_session", lambda *_a: pytest.fail("a session started"))

    with pytest.raises(SystemExit) as refused:
        cli.main(["--model", "/models/m"])

    assert refused.value.code == 2
    assert "does not support a multi-node cluster" in capsys.readouterr().err


def test_the_entry_runs_the_session_and_concludes_on_its_handover(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("INFERENCE_OPTIMIZER_NODES", raising=False)
    end = _session(tmp_path, stop_reason="host_gpus_unavailable", throughput=0.0)
    asked: list[object] = []

    def _run(args, _usage_error) -> SessionEnd:
        asked.append((str(args.model), args.no_kernel, args.no_framework_agent, args.enablement))
        return end

    monkeypatch.setattr(cli, "run_session", _run)

    assert cli.main(["--model", "/models/m", "--enablement", "launch"]) == 1
    assert asked == [("/models/m", True, True, "launch")]
    assert read_handover(handover_dir(tmp_path)).verdict.stop_reason == "host_gpus_unavailable"


def test_a_busy_session_lock_ends_as_it_does_for_optimize(monkeypatch) -> None:
    from hyperloom.inference_optimizer.cli.session_setup import SESSION_BUSY_EXIT_CODE

    def _busy(*_a) -> SessionEnd:
        raise SystemExit(SESSION_BUSY_EXIT_CODE)

    monkeypatch.delenv("INFERENCE_OPTIMIZER_NODES", raising=False)
    monkeypatch.setattr(cli, "run_session", _busy)

    with pytest.raises(SystemExit) as refused:
        cli.main(["--model", "/models/m"])

    assert refused.value.code == 3
