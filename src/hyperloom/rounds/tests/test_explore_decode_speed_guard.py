# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An explore variant is graded on the P50 decode speed its round measured, against an anchor that carries one."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.common.perf_metric import TPOT_P50_MS
from hyperloom.rounds.grid.grid_base import GridVariant
from hyperloom.rounds.grid.variant_rows import _measured_row, _VariantOutcome, _VariantSlot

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


def test_the_grid_row_carries_the_round_s_p50_tpot(tmp_path):
    _, row = _grid_row(tmp_path, _round_measurement(intvty_p50=60.0, tpot_p50_ms=21.0))

    assert row.tpot_p50_ms == pytest.approx(21.0)
    assert row.to_dict()[TPOT_P50_MS] == pytest.approx(21.0)
