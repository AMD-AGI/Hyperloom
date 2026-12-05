# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An explore variant is graded on the P50 decode speed its round measured, against an anchor that carries one."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.common.perf_metric import DECODE_SPEED_P50, GRADED_INTVTY, TPOT_P50_MS, VERDICT_KEEP
from hyperloom.orchestrator.actions.executors.explore import _ExploreRound
from hyperloom.orchestrator.actions.executors.grid._grid_base import GridVariant
from hyperloom.orchestrator.actions.executors.grid._variant_rows import _measured_row, _VariantOutcome, _VariantSlot
from hyperloom.orchestrator.actions.executors.integrate._integrate_bench import _bench_row
from hyperloom.orchestrator.actions.executors.integrate._integrate_perf_gate import _GateBasis, _grade_throughput
from hyperloom.orchestrator.actions.executors.workload._workload_envs import LaunchLayer

# The session's anchor: a full round's measurement, as baseline promotion and current_best hold it.
_ANCHOR = {
    "output_throughput": 183.44,
    "input_throughput": 25801.36,
    "total_throughput": 25984.80,
    "e2e_norm_intvty_p90": 22.56,
    "e2e_norm_intvty_p50": 56.55,
    "duration_seconds": 924.98,
    "request_error_rate": 0.0,
    TPOT_P50_MS: 20.0,
}


def _round_measurement(*, intvty_p50: float, tpot_p50_ms: float) -> dict:
    # What the grid runner reads off the round's report (``round_measurement``), TPOT percentiles included.
    return {
        "output_throughput": _ANCHOR["output_throughput"],
        "input_throughput": _ANCHOR["input_throughput"],
        "total_token_throughput": _ANCHOR["total_throughput"],
        "completed_requests": 400,
        "requested_requests": 400,
        "duration_seconds": _ANCHOR["duration_seconds"],
        "e2e_norm_intvty_p90": _ANCHOR["e2e_norm_intvty_p90"],
        "e2e_norm_intvty_p50": intvty_p50,
        "tpot_mean_ms": tpot_p50_ms,
        "tpot_p50_ms": tpot_p50_ms,
        "tpot_p90_ms": tpot_p50_ms * 1.5,
        "request_error_rate": 0.0,
    }


def _grid_row(tmp_path: Path, measurement: dict):
    variant = GridVariant(name="v1", extra_server_args="--max-num-seqs 32")
    proc = SimpleNamespace(run_dir=tmp_path / "run", returncode=0, detail="")
    measured = SimpleNamespace(round=SimpleNamespace(proc=proc, started_unix=0.0))
    return variant, _measured_row(_VariantSlot(0, variant, tmp_path), _VariantOutcome(measured, measurement, []))


def _explore_round() -> _ExploreRound:
    rnd = _ExploreRound.__new__(_ExploreRound)
    rnd.ss = SimpleNamespace(
        current_best=dict(_ANCHOR),
        baseline_perf=dict(_ANCHOR),
        baseline_tput=_ANCHOR["output_throughput"],
        grading={"objective": GRADED_INTVTY, "noise_pct": 5.0},
        framework="vllm",
        benchmark_mode="",
        tp=1,
        agentx_accuracy=False,
    )
    rnd.keep_threshold_pct = 2.0
    rnd.running_perf = None
    rnd.running_tput = rnd.base_tput = _ANCHOR["output_throughput"]
    rnd.round_id, rnd.ws_sig, rnd.framework = "round-1", "sig", "vllm"
    rnd.winners = []
    rnd.forcing = set()
    # No baseline accuracy, so the accuracy gate rules nothing and the graded verdict stands.
    rnd.accuracy_reference = SimpleNamespace(score=0.0)
    rnd.recorded = []
    rnd._record = lambda gv, row: rnd.recorded.append(row)
    # The stack a KEEP folds onto, as ``_keep`` reads it.
    rnd.inherited_args = rnd.args = ""
    rnd.args_mode, rnd.remove_args = "append", []
    rnd.point = SimpleNamespace(agentx=True)
    rnd.envs, rnd.unset_envs = {}, []
    rnd.grade_on_intvty = True
    rnd.measured_against = dict
    return rnd


def _settled(tmp_path: Path, *, intvty_gain_pct: float, slower_decode_pct: float) -> dict:
    variant, row = _grid_row(
        tmp_path,
        _round_measurement(
            intvty_p50=_ANCHOR["e2e_norm_intvty_p50"] * (1.0 + intvty_gain_pct / 100.0),
            tpot_p50_ms=_ANCHOR[TPOT_P50_MS] / (1.0 - slower_decode_pct / 100.0),
        ),
    )
    rnd = _explore_round()
    asyncio.run(rnd._settle(variant, variant, row, tmp_path, None))
    return {**rnd.recorded[-1], "winners": rnd.winners, "running_perf": rnd.running_perf}


def test_the_grid_row_carries_the_round_s_p50_tpot(tmp_path):
    _, row = _grid_row(tmp_path, _round_measurement(intvty_p50=60.0, tpot_p50_ms=21.0))

    assert row.tpot_p50_ms == pytest.approx(21.0)
    assert row.to_dict()[TPOT_P50_MS] == pytest.approx(21.0)


def test_an_explore_variant_with_a_median_gain_and_unchanged_decode_keeps(tmp_path):
    settled = _settled(tmp_path, intvty_gain_pct=10.0, slower_decode_pct=0.0)

    assert (settled["outcome"], settled["reason"]) == ("KEEP", "")
    # The winner carries the TPOT on to current_best and the round's running anchor, so the next variant and the
    # promotion re-grade both hold it to this decode speed.
    assert settled[TPOT_P50_MS] == pytest.approx(_ANCHOR[TPOT_P50_MS])
    assert settled["winners"][0][TPOT_P50_MS] == pytest.approx(_ANCHOR[TPOT_P50_MS])
    assert settled["running_perf"][DECODE_SPEED_P50] == pytest.approx(1000.0 / _ANCHOR[TPOT_P50_MS])


def test_the_integrate_bench_row_built_on_the_grid_row_is_graded_on_its_decode_speed(tmp_path):
    """The integrate lane grades ``_bench_row`` (``VariantResult.to_dict``), the same row explore grades."""
    variant, row = _grid_row(
        tmp_path, _round_measurement(intvty_p50=_ANCHOR["e2e_norm_intvty_p50"] * 1.1, tpot_p50_ms=_ANCHOR[TPOT_P50_MS])
    )
    bench = _bench_row(row, variant, LaunchLayer(), tmp_path / "config.yaml")

    graded = _grade_throughput(
        _explore_round().ss, bench, _GateBasis(base_tput=_ANCHOR["output_throughput"], keep_threshold_pct=2.0)
    )

    assert bench[TPOT_P50_MS] == pytest.approx(_ANCHOR[TPOT_P50_MS])
    assert (graded.graded.verdict, graded.graded.refused_by) == (VERDICT_KEEP, "")


@pytest.mark.parametrize(
    ("slower_decode_pct", "outcome", "refused_by"),
    [(4.0, "KEEP", ""), (6.0, "REVERT", "decode_speed_regressed,decode_speed_below_root")],
    ids=["inside-the-band", "past-the-band"],
)
def test_an_explore_variant_is_held_to_the_decode_speed_it_measured(tmp_path, slower_decode_pct, outcome, refused_by):
    """The guard is judged on the explore lane, not skipped: 4% slower decode is inside the 5% band and the 5% root
    floor, 6% is past both."""
    settled = _settled(tmp_path, intvty_gain_pct=10.0, slower_decode_pct=slower_decode_pct)

    assert (settled["outcome"], settled["reason"].split(" ")[0]) == (outcome, refused_by)
