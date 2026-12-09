# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A verified correctness fix may KEEP a bounded throughput drop."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.orchestrator.actions.executors.integrate_patch import IntegratePatchExecutor
from hyperloom.orchestrator.actions.executors._integrate_attempt import IntegrateAttempt
from hyperloom.orchestrator.actions.executors.integrate._integrate_bench import _bench_row
from hyperloom.orchestrator.actions.executors.tests.test_explore_decode_speed_guard import _grid_row
from hyperloom.orchestrator.actions.executors.workload._workload_envs import LaunchLayer
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.measurement.runtime_findings import persist_runtime_findings, scan_server_log
from hyperloom.orchestrator.state.shared_state import SharedState

ENV_LOG = "WARNING [envs.py:2128] Unknown vLLM environment variable detected: VLLM_FOO\n"
DISABLED_LOG = "WARNING [compilation.py:1183] Disabling fuse_rope_kvcache.\n"
TRACEBACK_LOG = 'Traceback (most recent call last):\n  File "x.py", line 1, in f\nRuntimeError: bad output\n'
CLEAN_LOG = "server ready\n"
FINDING = "vllm.unknown_env:VLLM_FOO"


def _slot(tmp_path: Path, name: str, log_text: str) -> str:
    slot = tmp_path / name
    slot.mkdir()
    (slot / "server.log").write_text(log_text, encoding="utf-8")
    report = scan_server_log(str(slot / "server.log"), "vllm", declared_env=("VLLM_FOO",))
    persist_runtime_findings(report, slot=slot)
    return str(slot / "launch_evidence.json")


def _state(tmp_path: Path) -> SharedState:
    return SharedState(
        baseline_tput=1000.0,
        current_best={"tput": 1000.0},
        current_best_measurement={
            "launch_evidence_path": _slot(tmp_path, "before", ENV_LOG + DISABLED_LOG + TRACEBACK_LOG)
        },
    )


async def _gate(
    tmp_path: Path,
    *,
    after_log: str,
    tput: float,
    accuracy_pass: bool | None,
    finding: str = FINDING,
    state_fields: dict | None = None,
    bench_fields: dict | None = None,
):
    state = _state(tmp_path)
    for key, value in (state_fields or {}).items():
        setattr(state, key, value)
    attempt = IntegrateAttempt(
        task_id="t-int",
        specialist_task_id="t-spec",
        shared_state=state,
        done_payload={"payload": {"resolves_finding": finding}},
        output_root=tmp_path / "run",
    )
    return await IntegratePatchExecutor(session_dir=tmp_path / "session")._gate_perf(
        attempt=attempt,
        params={"base_tput": 1000.0, "keep_threshold_pct": 1.0},
        bench_result={
            "output_throughput": tput,
            "launch_evidence_path": _slot(tmp_path, "after", after_log),
            **(bench_fields or {}),
        },
        gate_evidence={"accuracy_pass": accuracy_pass},
    )


@pytest.mark.asyncio
async def test_verified_fix_keeps_a_small_drop(tmp_path):
    out = await _gate(tmp_path, after_log=CLEAN_LOG, tput=985.0, accuracy_pass=True)

    assert (out["status"], out["keep_reason"], out["resolves_finding"]) == ("kept", "correctness_fix", FINDING)
    assert out["reason"] == f"correctness fix {FINDING} verified at throughput delta -1.50%"


@pytest.mark.asyncio
async def test_fix_still_detected_reverts_with_reason(tmp_path):
    out = await _gate(tmp_path, after_log=ENV_LOG, tput=985.0, accuracy_pass=True)

    assert out["status"] == "reverted"
    assert out["reason"] == (
        "throughput delta -1.50% < keep_threshold 1.00%; "
        f"correctness fix {FINDING} refused: {FINDING} is still detected on the candidate run"
    )


@pytest.mark.asyncio
async def test_fix_drop_over_allowance_reverts(tmp_path):
    out = await _gate(tmp_path, after_log=CLEAN_LOG, tput=960.0, accuracy_pass=True)

    assert out["status"] == "reverted"
    assert out["reason"] == (
        "throughput delta -4.00% < keep_threshold 1.00%; "
        f"correctness fix {FINDING} refused: throughput delta -4.00% exceeds the 3.0% correctness-fix allowance"
    )


@pytest.mark.asyncio
async def test_fix_without_accuracy_is_accuracy_unavailable(tmp_path):
    out = await _gate(tmp_path, after_log=CLEAN_LOG, tput=985.0, accuracy_pass=None)

    assert out["status"] == "accuracy_unavailable_reject"


@pytest.mark.asyncio
async def test_restoring_a_disabled_fast_path_keeps_a_small_drop(tmp_path):
    finding = "feature_disabled:fuse_rope_kvcache"
    out = await _gate(tmp_path, after_log=CLEAN_LOG, tput=985.0, accuracy_pass=True, finding=finding)

    assert (out["status"], out["keep_reason"], out["resolves_finding"]) == ("kept", "correctness_fix", finding)


@pytest.mark.asyncio
async def test_traceback_finding_cannot_claim_the_allowance(tmp_path):
    out = await _gate(
        tmp_path, after_log=CLEAN_LOG, tput=985.0, accuracy_pass=True, finding="runtime.traceback:RuntimeError"
    )

    assert out["status"] == "reverted"
    assert out["reason"].endswith("runtime.traceback cannot justify a correctness fix")


@pytest.mark.asyncio
async def test_fix_over_the_latency_budget_reverts(tmp_path):
    out = await _gate(
        tmp_path,
        after_log=CLEAN_LOG,
        tput=985.0,
        accuracy_pass=True,
        state_fields={"latency_budget_ms": 100.0},
        bench_fields={"e2el_mean_ms": 5000.0},
    )

    assert out["status"] == "reverted"
    assert out["reason"] == (
        f"throughput delta -1.50% < keep_threshold 1.00%; correctness fix {FINDING} refused: latency_budget_exceeded"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state_fields", "reason"),
    [
        pytest.param({"power_budget_w": 700.0}, "power_budget_exceeded", id="total"),
        pytest.param({"power_budget_per_gpu_w": {"4": 300.0}}, "gpu_power_budget_exceeded", id="per-gpu"),
    ],
)
async def test_fix_over_the_power_budget_reverts(tmp_path, state_fields, reason):
    """The correctness-fix route runs after a REVERT, so it must apply the power budget itself, as it does latency."""
    out = await _gate(
        tmp_path,
        after_log=CLEAN_LOG,
        tput=985.0,
        accuracy_pass=True,
        state_fields=state_fields,
        bench_fields={"gpu_power_by_gpu_w": {"4": 400.0, "5": 400.0}},
    )

    assert out["status"] == "reverted"
    assert out["reason"] == (
        f"throughput delta -1.50% < keep_threshold 1.00%; correctness fix {FINDING} refused: {reason}"
    )


def _intvty_axes(p50: float, output: float, error_rate: float = 0.0, total: float = 2000.0) -> dict:
    return {
        "e2e_norm_intvty_p90": 100.0,
        "e2e_norm_intvty_p50": p50,
        "output_throughput": output,
        "total_throughput": total,
        "duration_seconds": 60.0,
        "request_error_rate": error_rate,
    }


async def _intvty_gate(tmp_path: Path, *, p50: float, output: float, error_rate: float = 0.0, total: float = 2000.0):
    return await _gate(
        tmp_path,
        after_log=CLEAN_LOG,
        tput=output,
        accuracy_pass=True,
        state_fields={
            "grading": {"objective": "e2e_norm_intvty_p90", "noise_pct": 2.0},
            "current_best": _intvty_axes(100.0, 1000.0),
        },
        bench_fields=_intvty_axes(p50, output, error_rate, total),
    )


@pytest.mark.asyncio
async def test_intvty_fix_keeps_and_names_the_axis(tmp_path):
    out = await _intvty_gate(tmp_path, p50=99.0, output=1000.0)

    assert (out["status"], out["keep_reason"]) == ("kept", "correctness_fix")
    assert out["reason"] == f"correctness fix {FINDING} verified at interactivity p50 delta -1.00%"


@pytest.mark.asyncio
async def test_intvty_fix_with_a_total_throughput_collapse_reverts(tmp_path):
    out = await _intvty_gate(tmp_path, p50=99.0, output=1000.0, total=1200.0)

    assert out["status"] == "reverted"
    assert out["reason"] == (
        "interactivity p50 100.0->99.0 did not clear the interactivity KEEP gate; "
        f"correctness fix {FINDING} refused: total_throughput fell outside the 2.0% noise band"
    )


@pytest.mark.asyncio
async def test_intvty_fix_with_an_output_drop_alone_keeps(tmp_path):
    out = await _intvty_gate(tmp_path, p50=99.0, output=600.0)

    assert (out["status"], out["keep_reason"]) == ("kept", "correctness_fix")


@pytest.mark.asyncio
async def test_intvty_fix_that_fails_extra_requests_names_the_gate(tmp_path):
    out = await _intvty_gate(tmp_path, p50=99.0, output=1000.0, error_rate=1.0)

    assert out["status"] == "reverted"
    assert out["reason"] == (
        "interactivity p50 100.0->99.0 did not clear the interactivity KEEP gate; "
        f"correctness fix {FINDING} refused: rounds are not comparable (extra_failed_requests)"
    )


#: Each user's decode speed in tokens per second as the TPOT a round reports, in milliseconds.
def _tpot(decode_speed: float) -> float:
    return 1000.0 / decode_speed


@pytest.mark.asyncio
@pytest.mark.parametrize(("candidate_speed", "kept"), [(47.0, False), (48.0, True)])
async def test_intvty_fix_holds_decode_speed_within_the_floor_of_the_baseline(tmp_path, candidate_speed, kept):
    """The parent already slipped 5% from the baseline; a fix within the 2% band of it still owes the root's floor."""
    out = await _gate(
        tmp_path,
        after_log=CLEAN_LOG,
        tput=1000.0,
        accuracy_pass=True,
        state_fields={
            "grading": {"objective": "e2e_norm_intvty_p90", "noise_pct": 2.0},
            "current_best": {**_intvty_axes(100.0, 1000.0), "tpot_p50_ms": _tpot(47.5)},
            "baseline_perf": {**_intvty_axes(95.0, 1000.0), "tpot_p50_ms": _tpot(50.0)},
        },
        bench_fields={**_intvty_axes(99.0, 1000.0), "tpot_p50_ms": _tpot(candidate_speed)},
    )

    if kept:
        assert (out["status"], out["keep_reason"]) == ("kept", "correctness_fix")
    else:
        assert out["status"] == "reverted"
        assert out["reason"].endswith(
            f"correctness fix {FINDING} refused: decode_speed_below_root: fell more than 5.0% below the baseline"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("candidate_speed", "kept"), [(47.0, False), (48.0, True)])
async def test_intvty_fix_on_the_bench_row_the_grid_builds_is_held_to_its_decode_speed(tmp_path, candidate_speed, kept):
    """The integrate lane grades ``_bench_row`` on the grid's row, not a hand-built measurement: the TPOT must reach it."""
    measured = {
        **_intvty_axes(99.0, 1000.0),
        "total_token_throughput": 2000.0,
        "input_throughput": 1000.0,
        "completed_requests": 100,
        "requested_requests": 100,
        "tpot_p50_ms": _tpot(candidate_speed),
    }
    variant, row = _grid_row(tmp_path, measured)
    bench = _bench_row(row, variant, LaunchLayer(), tmp_path / "config.yaml")
    out = await _gate(
        tmp_path,
        after_log=CLEAN_LOG,
        tput=1000.0,
        accuracy_pass=True,
        state_fields={
            "grading": {"objective": "e2e_norm_intvty_p90", "noise_pct": 2.0},
            "current_best": {**_intvty_axes(100.0, 1000.0), "tpot_p50_ms": _tpot(47.5)},
            "baseline_perf": {**_intvty_axes(95.0, 1000.0), "tpot_p50_ms": _tpot(50.0)},
        },
        bench_fields={key: value for key, value in bench.items() if key != "launch_evidence_path"},
    )

    assert (out["status"] == "kept") is kept
    if not kept:
        assert out["reason"].endswith(
            f"correctness fix {FINDING} refused: decode_speed_below_root: fell more than 5.0% below the baseline"
        )


def _coord(tmp_path: Path) -> Coordinator:
    coord = Coordinator.__new__(Coordinator)
    coord.session_dir = tmp_path
    coord.shared_state = SharedState(baseline_tput=1000.0, current_best={"tput": 1000.0}, model_path="/models/m")
    return coord


def test_lift_promotes_a_correctness_fix_below_the_anchor(tmp_path):
    coord = _coord(tmp_path)
    winner = {
        "name": "t-spec",
        "output_throughput": 985.0,
        "keep_reason": "correctness_fix",
        "resolves_finding": FINDING,
        "attribution_eligible": False,
    }

    assert coord.writeback.lift_to_current_best("integrate_patch", 985.0, winner) is True
    entry = coord.shared_state.optimization_stack[-1]
    assert (entry["keep_reason"], entry["resolves_finding"], entry["attribution_eligible"]) == (
        "correctness_fix",
        FINDING,
        False,
    )


def test_lift_still_holds_an_ordinary_winner_below_the_anchor(tmp_path):
    coord = _coord(tmp_path)

    assert (
        coord.writeback.lift_to_current_best("integrate_patch", 985.0, {"name": "t", "output_throughput": 985.0})
        is False
    )
    assert coord.shared_state.optimization_stack == []
