# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GEAK uses its supported clients; Hyperloom owns canonical AgentX validation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

from hyperloom.orchestrator.actions.executors.serving._server_lifecycle import GpuHandoff
from hyperloom.orchestrator.actions.executors.workload._agentx_switch import (
    build_agentx_workload_spec,
    geak_grading_fields,
)
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.state.shared_state import SharedState

from inference_suite.contracts import LaunchDelta
from inference_suite.pins import INFERENCEX_CLIENT_COMMIT
from inference_suite.staging import CLIENT_ROOT_ENV, CLIENT_SCRIPT
from inference_suite.tests.test_compose import _launch

from ._geak_helpers import measured_in_suite_round, stop_geak_before_launch


@pytest.fixture(autouse=True)
def _isolate_workload_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in tuple(os.environ):
        if key.startswith(("AGENTX_", "HYPERLOOM_PROFILE_")) or key in {
            "HYPERLOOM_AGENTX",
            "HYPERLOOM_PERF_METRIC",
            "E2E_METRIC",
            "FRAMEWORK",
            "MODEL_PATH",
            "GPU_TYPE",
            "INFERENCEX_PATH",
            "INFERENCE_SUITE_TOOL_CACHE",
            "INFERENCE_OPTIMIZER_EXTRA_ENV",
            "INFERENCE_OPTIMIZER_SERVER_ARGS",
            "CONC",
            "ISL",
            "OSL",
            "NUM_PROMPTS",
            "NUM_WARMUPS",
            "RANDOM_RANGE_RATIO",
            "SEED",
            "TP",
            "MAX_MODEL_LEN",
            "GPU_MEMORY_UTILIZATION",
            "ROCR_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
        }:
            monkeypatch.delenv(key, raising=False)


#: GEAK's ``E2E_METRIC`` value -> the ``metric_basis`` that must ride with it.
_BASIS_OF = {
    "output": "aggregate_output_tok_s",
    "e2e_norm_intvty_p50": "e2e_norm_intvty_p50",
}


#: The measured round: the accepted change as its candidate layer over the base's ``--tp 8``.
_ACCEPTED_LAUNCH = _launch(
    candidate=LaunchDelta(args_add=("--accepted-flag", "1"), env_set={"ACCEPTED_SETTING": "1"}),
)
#: Its flags GEAK reproduces: no topology (GEAK owns it), no structured value, no round layer.
_ACCEPTED_FLAGS = (
    "--disable-radix-cache --context-length 65536 --accepted-flag 1 --speculative-algorithm EAGLE"
    " --speculative-num-steps 3 --watchdog-timeout 600 --enable-metrics"
)


def _coord(
    tmp_path: Path, *, framework: str = "sglang", agentx: bool = True, metric: str = "e2e_norm_intvty_p50"
) -> Coordinator:
    benchmarks = tmp_path / "InferenceX" / "benchmarks"
    benchmarks.mkdir(parents=True)
    for name in ("benchmark_lib.sh", f"{framework}_mi355x.sh"):
        (benchmarks / name).write_text("# stub\n", encoding="utf-8")
    recipe = tmp_path / "baseline.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "framework": framework,
                    "model": "/models/accepted",
                    "runner_type": "mi355x",
                    "inferencex_path": str(benchmarks.parent),
                    **({"agentx": {"enabled": True}} if agentx else {"benchmark_script": f"{framework}_mi355x.sh"}),
                    "envs": {
                        "CONC": 6,
                        "ISL": 2048,
                        "OSL": 1536,
                        "NUM_PROMPTS": 73,
                        "NUM_WARMUPS": 3,
                        "RANDOM_RANGE_RATIO": 0.25,
                        "SEED": 41,
                        "TP": 2,
                        "ROCR_VISIBLE_DEVICES": "6,7",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    coord = Coordinator.__new__(Coordinator)
    coord.session_dir = tmp_path
    coord.shared_state = SharedState(
        baseline_config_path=str(recipe),
        benchmark_mode="agentx" if agentx else "synthetic",
        agentx_backend="inferencex" if agentx else "",
        framework=framework,
        model_path="/models/accepted",
        gpu_type="mi355x",
        tp=2,
        isl=2048,
        osl=1536,
        conc=6,
        baseline_tput=100.0,
        current_best={
            "action": "explore",
            "tput": 140.0,
            "extra_server_args": "--accepted-flag 1",
            "extra_envs": {"ACCEPTED_SETTING": "1"},
            "remove_args": ["--obsolete-flag"],
            "unset_envs": ["OBSOLETE_SETTING"],
            "args_mode": "replace",
        },
        current_best_measurement={
            "tput": 140.0,
            "resolved_server_launch_flags": "--accepted-flag 1",
            "benchmark_workspace": str(tmp_path / "accepted_run"),
        },
    )
    if agentx:
        coord.shared_state.current_best_measurement.pop("resolved_server_launch_flags")
        measured_in_suite_round(coord.shared_state, tmp_path / "accepted_run", _ACCEPTED_LAUNCH)
    coord.shared_state.current_best_measurement["declared_launch_identity"] = coord.writeback.build_env_spec()[
        "launch_identity"
    ]
    coord.phase_kernel._record_geak_kernel_journey = lambda _result: None
    return coord


async def _handoff(coord: Coordinator, monkeypatch: pytest.MonkeyPatch) -> dict:
    stop_geak_before_launch(monkeypatch)
    await coord.phase_kernel._run_geak_kernel_phase(from_phase="KERNEL")
    return json.loads((coord.session_dir / "geak" / "handoff.json").read_text(encoding="utf-8"))


_GPUS_FREE = GpuHandoff(reaped=[], busy=[], holders=[], unverified="")


def _gpus_at_handoff(
    monkeypatch: pytest.MonkeyPatch, answer: GpuHandoff | Exception
) -> list[tuple[Path, list[int] | None]]:
    """Answer the hand-off's GPU check with ``answer``; return the (session dir, cards) it was asked about."""
    asked: list[tuple[Path, list[int] | None]] = []

    def _check(session_dir: Path, cards: list[int] | None, *, timeout_sec: float) -> GpuHandoff:
        asked.append((Path(session_dir), cards))
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(
        "hyperloom.orchestrator.actions.executors.serving._server_lifecycle.free_gpus_for_handoff", _check
    )
    return asked


def _launch_mock_runner(coord: Coordinator, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict]:
    """Let the phase reach the runner launch; return the env of each launch."""
    coord.phase_kernel._geak_timeouts = lambda: (60, 90, False)
    launches: list[dict] = []

    def _start_runner(_cmd, *, env, **_kwargs):
        launches.append(dict(env))
        process = Mock(returncode=0)
        process.communicate.return_value = ("", "")
        return process

    monkeypatch.setattr("hyperloom.orchestrator.phases.kernel_geak_dispatch.subprocess.Popen", _start_runner)
    return launches


@pytest.mark.parametrize("framework", ["sglang", "vllm"])
@pytest.mark.asyncio
async def test_native_handoff_keeps_supported_schema_and_seeds_geaks_own_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, framework: str
) -> None:
    coord = _coord(tmp_path, framework=framework)
    monkeypatch.setenv("FRAMEWORK", "vllm" if framework == "sglang" else "sglang")
    monkeypatch.setenv("MODEL_PATH", "/models/wrong")
    monkeypatch.setenv("GPU_TYPE", "mi300x")
    monkeypatch.setenv("TP", "8")
    monkeypatch.setenv("CONC", "99")

    handoff = await _handoff(coord, monkeypatch)

    assert handoff["schema_version"] == 3
    assert handoff["bench_launcher"] == "native"
    assert handoff["workload_spec"]["kind"] == "agentx_trace_replay"
    assert (
        not {
            "bench_client",
            "inferencex_path",
            "bench_client_config",
            "benchmark_mode",
            "workload_identity",
            "launch_recipe",
            "launch_server_script",
        }
        & handoff.keys()
    )
    assert handoff["e2e_metric"] == "e2e_norm_intvty_p50"
    assert handoff["framework"] == framework
    assert handoff["model_path"] == "/models/accepted"
    assert handoff["gpu_type"] == "mi355x"
    assert handoff["workload"] == {"isl": 2048, "osl": 1536, "conc": 6}
    assert handoff["gpu_pin"]["var"] == "ROCR_VISIBLE_DEVICES"
    assert handoff["gpu_pin"]["ids"] == [6, 7]
    assert handoff["gpu_ids"] == "6,7"
    assert handoff["gpu_ids_space"] == "absolute"
    assert handoff["tp"] == 2
    assert handoff["accepted_flags"] == ""
    assert handoff["baseline_env_spec"]["config"]["server_launch_flags"] == _ACCEPTED_FLAGS
    assert "ACCEPTED_SETTING=1" in handoff["accepted_env"]
    assert handoff["same_config_reference_status"] == "unverified"
    assert handoff["same_config_reference_verification_status"] == "unverified_workload"
    assert handoff["orchestrator_best_tput_same_config"] == 0.0
    assert handoff["raw_baseline_tput"] == 0.0
    spec = handoff["baseline_env_spec"]
    assert spec["launch_identity"] == handoff["same_config_reference_identity"]
    assert spec["config"]["remove_args"] == ["--obsolete-flag"]
    assert spec["config"]["unset_envs"] == ["OBSOLETE_SETTING"]
    assert spec["launch_json"] == str(tmp_path / "accepted_run" / "launch.json")
    assert spec["config"]["args_mode"] == "replace"


@pytest.mark.asyncio
async def test_the_handoff_names_the_gpu_by_the_session_label_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """GEAK reads the card itself; a product/ISA pin beside the label would be a second, stale description of it."""
    coord = _coord(tmp_path)
    coord.shared_state.gpu_type = "r9700"

    handoff = await _handoff(coord, monkeypatch)

    assert handoff["gpu_type"] == "r9700"
    assert not {"expected_target", "expected_gfx"} & set(handoff)


@pytest.mark.parametrize("level", ["stable_std", "auto"])
@pytest.mark.asyncio
async def test_the_handoff_carries_the_perf_level_the_session_declared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: str
):
    """GEAK picks its hardware-counter set from it on the W7900."""
    coord = _coord(tmp_path)
    coord.shared_state.gpu_power_settings = {
        "declared": {"perf_level": level},
        "observed": {"0": {"perf_level": level}},
    }

    handoff = await _handoff(coord, monkeypatch)

    assert handoff["gpu_perf_level"] == level


@pytest.mark.parametrize(
    "gpu_power_settings",
    [{}, {"declared": {}}, {"declared": {"power_cap_w": 200.0}, "observed": {"0": {"perf_level": "auto"}}}],
    ids=["none-read", "none-declared", "cap-only"],
)
@pytest.mark.asyncio
async def test_an_undeclared_perf_level_is_left_to_geak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gpu_power_settings: dict
):
    """An observed level is not one the run asked for, so GEAK keeps its own default."""
    coord = _coord(tmp_path)
    coord.shared_state.gpu_power_settings = gpu_power_settings

    handoff = await _handoff(coord, monkeypatch)

    assert "gpu_perf_level" not in handoff


@pytest.mark.asyncio
async def test_an_agentx_handoff_declares_the_trace_the_accepted_round_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coord = _coord(tmp_path)
    artifacts = tmp_path / "accepted_run" / "client" / "aiperf_artifacts"
    artifacts.mkdir(parents=True)
    dataset = {"loader": "semianalysis_cc_traces_weka_062126", "num_dataset_entries": 393}
    (artifacts / "profile_export_aiperf.json").write_text(json.dumps({"metadata": {"dataset": dataset}}))

    spec = (await _handoff(coord, monkeypatch))["workload_spec"]

    assert (spec["kind"], spec["corpus"], spec["canonical_corpus"]) == (
        "agentx_trace_replay",
        "semianalysis_cc_traces_weka_062126",
        "semianalysis_cc_traces_weka_062126",
    )
    assert (spec["num_entries"], spec["canonical_num_entries"], spec["concurrency"]) == (393, 393, 6)
    assert spec["metric_basis"] == geak_grading_fields(None)["metric_basis"]


@pytest.mark.asyncio
async def test_an_mlperf_agentx_handoff_keeps_the_graded_mlperf_workload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GEAK picks its client from the kind, so an MLPerf session must not be handed the trace-replay one."""
    coord = _coord(tmp_path)
    recipe = Path(coord.shared_state.baseline_config_path)
    document = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    mlperf = build_agentx_workload_spec(document["benchmark"]["envs"], env={"CONC": "6"})
    document["benchmark"]["workload_spec"] = mlperf
    recipe.write_text(yaml.safe_dump(document), encoding="utf-8")

    spec = (await _handoff(coord, monkeypatch))["workload_spec"]

    assert {key: spec[key] for key in ("kind", "client", "scenario", "corpus", "num_entries")} == {
        key: mlperf[key] for key in ("kind", "client", "scenario", "corpus", "num_entries")
    }
    assert spec["kind"] == "agentx_mlperf_agentic"
    assert spec["concurrency"] == 6


@pytest.mark.asyncio
async def test_native_handoff_reproduces_the_measured_launch_json_without_searching_server_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coord = _coord(tmp_path)
    (tmp_path / "accepted_run" / "server.log").write_text(
        "+ python -m sglang.launch_server --model-path /m --log-only-flag 1\n", encoding="utf-8"
    )
    handoff = await _handoff(coord, monkeypatch)
    config = handoff["baseline_env_spec"]["config"]
    assert config["server_launch_flags"] == _ACCEPTED_FLAGS
    framework_bin = str(Path(_ACCEPTED_LAUNCH.framework.python).parent)
    extra_envs = dict(config["extra_envs"])
    path = extra_envs.pop("PATH")
    assert path.startswith(framework_bin + os.pathsep)
    assert extra_envs == {
        "SGLANG_USE_AITER": "1",
        "ACCEPTED_SETTING": "1",
        "SGLANG_SIMULATE_ACC_LEN": "3.48",
    }
    assert "native_server_launch" not in handoff
    assert handoff["bench_launcher"] == "native"


@pytest.mark.asyncio
async def test_an_agentx_round_without_launch_json_is_not_handed_to_geak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coord = _coord(tmp_path)
    (tmp_path / "accepted_run" / "launch.json").unlink()
    with pytest.raises(ValueError, match="launch.json"):
        await _handoff(coord, monkeypatch)


@pytest.mark.asyncio
async def test_native_handoff_does_not_depend_on_inferencex_shell_launchers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coord = _coord(tmp_path)
    (tmp_path / "InferenceX" / "benchmarks" / "sglang_mi355x.sh").unlink()
    handoff = await _handoff(coord, monkeypatch)
    assert "launch_server_script" not in handoff
    assert handoff["bench_launcher"] == "native"


@pytest.mark.parametrize(
    ("metric_override", "expected_metric"),
    [
        (None, "e2e_norm_intvty_p50"),
        ("intvty_v1", "e2e_norm_intvty_p50"),
        ("composite_v1", "output"),
        ("output", "output"),
    ],
)
@pytest.mark.asyncio
async def test_agentx_geak_metric_aligned_result_is_only_a_proposal_proxy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    metric_override: str | None,
    expected_metric: str,
) -> None:
    if metric_override is not None:
        monkeypatch.setenv("HYPERLOOM_PERF_METRIC", metric_override)
    coord = _coord(tmp_path, metric=expected_metric)
    # Seed a DIFFERENT axis so the assertion below proves the handoff overrides the
    # inherited env rather than happening to agree with it.
    monkeypatch.setenv("E2E_METRIC", "total")
    launches = _launch_mock_runner(coord, monkeypatch, tmp_path)
    _gpus_at_handoff(monkeypatch, _GPUS_FREE)
    with caplog.at_level("INFO", logger="hyperloom.orchestrator.phases.kernel_geak_dispatch"):
        await coord.phase_kernel._run_geak_kernel_phase(from_phase="KERNEL")

    handoff = json.loads((tmp_path / "geak" / "handoff.json").read_text(encoding="utf-8"))
    [captured_env] = launches
    assert (handoff["e2e_metric"], captured_env["E2E_METRIC"]) == (expected_metric, expected_metric)
    assert handoff["workload_spec"] == {"kind": "agentx_trace_replay", "concurrency": 6, **geak_grading_fields(None)}
    assert "INFERENCEX_BENCH_SERVING" not in captured_env
    assert handoff["same_config_reference_status"] == "unverified"
    assert handoff["same_config_reference_verification_status"] == "unverified_workload"
    assert handoff["orchestrator_best_tput_same_config"] == 0.0
    assert handoff["raw_baseline_tput"] == 0.0
    assert "canonical AgentX validation remains in Hyperloom" in caplog.text
    assert coord.shared_state.benchmark_mode == "agentx"
    assert coord.shared_state.current_best["tput"] == 140.0
    assert coord.shared_state.geak_result["error_class"] == "no_result_json"


@pytest.mark.asyncio
async def test_gpus_a_leftover_server_still_holds_are_not_handed_to_geak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coord = _coord(tmp_path)
    launches = _launch_mock_runner(coord, monkeypatch, tmp_path)
    holder = "pgid=274559 python3 -m sglang.launch_server"
    asked = _gpus_at_handoff(
        monkeypatch,
        GpuHandoff(reaped=[274559], busy=[(6, 281000.0, 288000.0)], holders=[holder], unverified=""),
    )

    await coord.phase_kernel._run_geak_kernel_phase(from_phase="KERNEL")

    # The recipe pins ROCR_VISIBLE_DEVICES=6,7, which the measured round ran on as absolute cards 6 and 7.
    assert asked == [(tmp_path, [6, 7])]
    assert launches == []
    result = coord.shared_state.geak_result
    assert (result["status"], result["error_class"]) == ("error", "gpus_busy_at_handoff")
    assert "GPU6 281000/288000 MiB" in result["error"]
    assert holder in result["error"]


@pytest.mark.asyncio
async def test_gpus_that_cannot_be_checked_are_still_handed_to_geak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    coord = _coord(tmp_path)
    launches = _launch_mock_runner(coord, monkeypatch, tmp_path)
    _gpus_at_handoff(
        monkeypatch,
        GpuHandoff(reaped=[], busy=[], holders=[], unverified="card(s) [7] are not among the 4 GPUs the kernel lists"),
    )

    with caplog.at_level("WARNING", logger="hyperloom.orchestrator.phases.kernel_geak_dispatch"):
        await coord.phase_kernel._run_geak_kernel_phase(from_phase="KERNEL")

    assert len(launches) == 1
    assert coord.shared_state.geak_result["error_class"] == "no_result_json"
    assert "cannot confirm GPUs [6, 7] are free" in caplog.text


def _geak_returns_a_win(coord: Coordinator, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Let the runner leave an ``ok`` result.json."""
    coord.phase_kernel._geak_timeouts = lambda: (60, 90, False)

    def _start_runner(_cmd, **_kwargs):
        (tmp_path / "geak" / "result.json").write_text(
            json.dumps({"status": "ok", "throughput_speedup": 1.39, "accepted_config": {"flags": "", "env": ""}}),
            encoding="utf-8",
        )
        process = Mock(returncode=0)
        process.communicate.return_value = ("", "")
        return process

    monkeypatch.setattr("hyperloom.orchestrator.phases.kernel_geak_dispatch.subprocess.Popen", _start_runner)
    coord.phase_kernel._record_geak_candidate = lambda _result: True
    coord.bus = Mock(append_and_seq=AsyncMock())


def _gpu_checks(monkeypatch: pytest.MonkeyPatch, answers: list[GpuHandoff]) -> list[list[int] | None]:
    """Answer successive GPU checks from ``answers``; return the cards each one was asked about."""
    asked: list[list[int] | None] = []

    def _check(_session_dir: Path, cards: list[int] | None, *, timeout_sec: float) -> GpuHandoff:
        asked.append(cards)
        return answers[min(len(asked), len(answers)) - 1]

    monkeypatch.setattr(
        "hyperloom.orchestrator.actions.executors.serving._server_lifecycle.free_gpus_for_handoff", _check
    )
    return asked


@pytest.mark.asyncio
async def test_the_rebench_gets_the_gpus_geak_hands_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coord = _coord(tmp_path, agentx=False)
    _geak_returns_a_win(coord, monkeypatch, tmp_path)
    asked = _gpu_checks(monkeypatch, [_GPUS_FREE])
    rebenches: list[tuple[str, list[int] | None]] = []

    async def _rebench(*, reason: str, handoff_cards: list[int] | None) -> None:
        rebenches.append((reason, handoff_cards))

    coord.phase_kernel._revalidate_geak_candidate = _rebench

    await coord.phase_kernel._run_geak_kernel_phase(from_phase="KERNEL")

    assert asked == [[6, 7]]
    assert rebenches == [("geak_e2e_win", [6, 7])]


@pytest.mark.asyncio
async def test_a_measured_rebench_waits_for_its_gpus_and_runs_even_when_they_stay_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    coord = _coord(tmp_path, agentx=False)
    holder = "pgid=8812 python3 -m sglang.launch_server"
    asked = _gpu_checks(
        monkeypatch, [GpuHandoff(reaped=[], busy=[(6, 120000.0, 288000.0)], holders=[holder], unverified="")]
    )
    coord.writeback.geak_rebench_params = lambda *, reason: {"grid": []}
    measured: list[tuple[str, int]] = []

    async def _measure(task) -> dict:
        measured.append((task.kind, len(asked)))
        return {"status": "failed"}

    async def _settle(_task, _result) -> None:
        return None

    coord.sub = Mock(execute_covered=_measure)
    coord.writeback.is_promotable_result = lambda _kind, _result: False
    coord.writeback.handle_unpromotable_result = _settle

    with caplog.at_level("ERROR", logger="hyperloom.orchestrator.phases.kernel_geak_dispatch"):
        await coord.phase_kernel._revalidate_geak_candidate(reason="geak_e2e_win", handoff_cards=[6, 7])

    assert asked == [[6, 7]]
    assert measured == [("explore", 1)]
    assert "geak rebench: GPUs still hold VRAM after GEAK returned: GPU6 120000/288000 MiB" in caplog.text
    assert holder in caplog.text


@pytest.mark.asyncio
async def test_a_rebench_settled_without_measuring_does_not_wait_for_gpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coord = _coord(tmp_path, agentx=False)
    asked = _gpu_checks(monkeypatch, [_GPUS_FREE])
    coord.writeback.geak_rebench_params = lambda *, reason: {"skipped": True, "reason": "geak_no_material"}
    settled: list[bool] = []
    coord.writeback.settle_geak_no_material = lambda: settled.append(True)

    await coord.phase_kernel._revalidate_geak_candidate(reason="geak_e2e_win", handoff_cards=[6, 7])

    assert settled == [True]
    assert asked == []


@pytest.mark.asyncio
async def test_a_defect_in_the_gpu_check_raises_instead_of_handing_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coord = _coord(tmp_path)
    launches = _launch_mock_runner(coord, monkeypatch, tmp_path)
    _gpus_at_handoff(monkeypatch, TypeError("defect"))

    with pytest.raises(TypeError, match="defect"):
        await coord.phase_kernel._run_geak_kernel_phase(from_phase="KERNEL")

    assert launches == []


@pytest.mark.parametrize(
    ("metric_override", "expected_metric"),
    [(None, "output"), ("intvty_v1", "e2e_norm_intvty_p50"), ("composite_v1", "output"), ("output", "output")],
)
@pytest.mark.asyncio
async def test_synthetic_handoff_keeps_existing_protocol_and_metric_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric_override: str | None, expected_metric: str
) -> None:
    coord = _coord(tmp_path, agentx=False)
    if metric_override is not None:
        monkeypatch.setenv("HYPERLOOM_PERF_METRIC", metric_override)
    monkeypatch.setenv("INFERENCE_SUITE_TOOL_CACHE", str(tmp_path / "tools"))

    handoff = await _handoff(coord, monkeypatch)

    assert handoff["bench_client"] == "inferencex"
    assert handoff["inferencex_path"] == str(tmp_path / "tools" / "inferencex" / INFERENCEX_CLIENT_COMMIT)
    assert handoff["bench_launcher"] == "native"
    assert handoff["workload_spec"] == {"kind": "synthetic_isl_osl"}
    assert not {"bench_client_config", "launch_recipe", "launch_server_script"} & handoff.keys()
    assert handoff["e2e_metric"] == expected_metric
    assert handoff["same_config_reference_status"] == "verified"
    assert handoff["same_config_reference_verification_status"] == "verified_observed"
    assert handoff["orchestrator_best_tput_same_config"] == pytest.approx(140.0)
    assert handoff["raw_baseline_tput"] == pytest.approx(100.0)
    assert handoff["bench_protocol"] == {
        "random_range_ratio": 0.25,
        "num_prompts": 73,
        "num_warmups": 3,
        "seed": 41,
    }


@pytest.mark.asyncio
async def test_a_fixed_handoff_points_geaks_inferencex_client_at_the_staged_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coord = _coord(tmp_path, agentx=False)
    monkeypatch.setenv("INFERENCE_SUITE_TOOL_CACHE", str(tmp_path / "tools"))
    launches = _launch_mock_runner(coord, monkeypatch, tmp_path)
    _gpus_at_handoff(monkeypatch, _GPUS_FREE)

    await coord.phase_kernel._run_geak_kernel_phase(from_phase="KERNEL")

    handoff = json.loads((tmp_path / "geak" / "handoff.json").read_text(encoding="utf-8"))
    [captured_env] = launches
    assert captured_env["INFERENCEX_BENCH_SERVING"] == str(CLIENT_SCRIPT)
    assert captured_env[CLIENT_ROOT_ENV] == handoff["inferencex_path"]
