# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Guards on matched requests (arbor/measure/matched.py): a change that reorders which requests complete in the window
moves the raw p50 interactivity; on the requests both runs completed it does not."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arbor.measure import matched


def _rec(conv, turn, itl_ms, osl=100, e2e_ms=None, phase="profiling", **extra):
    return {
        "metadata": {"conversation_id": conv, "turn_index": turn, "benchmark_phase": phase, **extra},
        "metrics": {
            "inter_token_latency": {"value": itl_ms, "unit": "ms"},
            "output_sequence_length": {"value": osl},
            "request_latency": {"value": e2e_ms if e2e_ms is not None else itl_ms * osl, "unit": "ms"},
        },
    }


def _write(iter_dir: Path, records, where="agentic_run/aiperf_artifacts") -> Path:
    d = iter_dir / where
    d.mkdir(parents=True, exist_ok=True)
    (d / matched.RECORDS).write_text("".join(json.dumps(r) + "\n" for r in records))
    return iter_dir


def test_records_keep_the_measured_window_s_completed_requests(tmp_path: Path) -> None:
    it = _write(
        tmp_path / "iter_3",
        [
            _rec("c1", 0, 10.0),
            _rec("c1", 1, 12.0),
            _rec("c2", 0, 9.0, phase="warmup"),  # warmup: out
            _rec("c3", 0, 8.0, was_cancelled=True),  # cancelled: out
            {"metadata": {"conversation_id": "c4", "turn_index": 0, "benchmark_phase": "profiling"}, "error": "boom"},
        ],
    )
    recs = matched.read(it)
    assert set(recs) == {("c1", 0), ("c1", 1)}
    assert recs[("c1", 0)]["tpot_ms"] == 10.0 and recs[("c1", 0)]["e2e_s_per_token"] == pytest.approx(0.01)


def test_a_host_s_bench_records_are_found_too(tmp_path: Path) -> None:
    it = _write(tmp_path / "iter_4", [_rec("c1", 0, 10.0)], where="host_bench/run1/client/aiperf_artifacts")
    assert set(matched.read(it)) == {("c1", 0)}
    assert matched.read(tmp_path / "nothing") == {}


def test_readings_follow_the_bench_s_definitions() -> None:
    recs = {(i, 0): {"tpot_ms": float(t), "e2e_s_per_token": t / 1000.0} for i, t in enumerate([10, 20, 30, 40, 50])}
    assert matched.reading(recs, "p50_interactivity") == pytest.approx(1000 / 30)
    assert matched.reading(recs, "p90_interactivity") == pytest.approx(1000 / 46)  # interpolated p90 TPOT
    assert matched.reading(recs, "e2e_norm_intvty_p50") == pytest.approx(1 / 0.03)


def _run(pairs):
    return {k: {"tpot_ms": t, "e2e_s_per_token": t / 1000.0} for k, t in pairs}


def test_a_reordered_mix_moves_the_raw_p50_but_not_the_matched_one() -> None:
    # The kept run: 60 short-context requests (fast decode) and 40 long ones (slow decode).
    short = [((f"s{i}", 0), 10.0) for i in range(60)]
    long_ = [((f"l{i}", 0), 30.0) for i in range(40)]
    kept = _run(short + long_)
    # The candidate serves every request exactly as fast, but its scheduling lets 40 more long requests into the
    # window: the raw p50 falls from 1000/10 to 1000/30, a "regression" the requests never had.
    extra = [((f"x{i}", 0), 30.0) for i in range(40)]
    cand = _run(short + long_ + extra)
    raw_kept, raw_cand = matched.reading(kept, "p50_interactivity"), matched.reading(cand, "p50_interactivity")
    assert raw_cand < raw_kept * 0.9, "the raw p50 moved"
    out = matched.compare(["p50_interactivity", "total_throughput"], cand, kept)
    assert list(out) == ["p50_interactivity"], "only per-request metrics are matched"
    row = out["p50_interactivity"]
    assert row["used"] and row["n"] == 100 and row["share"] == 1.0 and row["ratio"] == pytest.approx(1.0)


def test_a_real_slowdown_shows_on_the_matched_set_too() -> None:
    kept = _run([((f"r{i}", 0), 10.0 + i % 5) for i in range(50)])
    cand = _run([((f"r{i}", 0), (10.0 + i % 5) * 1.2) for i in range(50)])
    row = matched.compare(["p50_interactivity"], cand, kept)["p50_interactivity"]
    assert row["used"] and row["ratio"] == pytest.approx(1 / 1.2, rel=1e-3)


def test_too_few_requests_in_common_leave_the_raw_reading_to_decide() -> None:
    kept = _run([((f"k{i}", 0), 10.0) for i in range(100)])
    few = _run([((f"k{i}", 0), 10.0) for i in range(20)])  # 20 in common: under 30
    half = _run([((f"k{i}", 0), 10.0) for i in range(40)])  # 40 in common: 40 % of the kept run's
    assert "under 30" in matched.compare(["p50_interactivity"], few, kept)["p50_interactivity"]["why"]
    assert not matched.compare(["p50_interactivity"], half, kept)["p50_interactivity"]["used"]
    assert (
        matched.compare(["p50_interactivity"], {}, kept)["p50_interactivity"]["why"]
        == "no per-request records for the candidate"
    )
