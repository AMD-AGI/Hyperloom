# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The gate on matched requests (arbor/measure/matched.py): a host's band guards and the pack's second axis read the
candidate against the kept tree on the requests both runs completed, and fall back to the raw readings, saying why,
when that cannot run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arbor.measure import guards, matched
from arbor.measure.gate import Claim, Evidence, Kept, Reading, run_gate
from arbor.measure.intents import KEEP, REVERT
from arbor.policy import claude_loop
from arbor.state import CampaignState


def _rec(conv, turn, itl_ms, osl=100):
    return {
        "metadata": {"conversation_id": conv, "turn_index": turn, "benchmark_phase": "profiling"},
        "metrics": {
            "inter_token_latency": {"value": itl_ms},
            "output_sequence_length": {"value": osl},
            "request_latency": {"value": itl_ms * osl},
        },
    }


def _write(run_dir: Path, records, where="agentic_run/aiperf_artifacts") -> Path:
    d = run_dir / where
    d.mkdir(parents=True, exist_ok=True)
    (d / matched.RECORDS).write_text("".join(json.dumps(r) + "\n" for r in records))
    return run_dir


def _row(ratio, used=True, n=100):
    return {
        "used": used,
        "n": n,
        "share": 1.0,
        "ratio": ratio,
        "candidate": round(100 * ratio, 4),
        "kept": 100.0,
        **({} if used else {"why": "12 requests in common"}),
    }


# ── A host's band guard ────────────────────────────────────────────────────────────────────────────────────────────

GUARD = {
    "guards": [
        {"metric": "p50_interactivity", "direction": "max", "band_pct": 5.0},
        {"metric": "ttft_p90", "direction": "min", "band_pct": 5.0},
    ]
}
REF = {"p50_interactivity": 100.0, "ttft_p90": 2.0}


def test_a_guard_holds_on_the_matched_requests_when_only_the_mix_moved_the_raw_reading():
    bench = {"p50_interactivity": 66.0, "ttft_p90": 2.0}
    assert guards.check(GUARD, bench, REF)["broken"], "raw: 34 % under the kept tree"
    out = guards.check(GUARD, bench, REF, {"p50_interactivity": _row(1.0)})
    assert out["broken"] == [] and len(out["held"]) == 2
    assert out["held"][0] == (
        "p50_interactivity 100 against the kept tree's 100 on 100 matched requests "
        "(+0.0 %, band 5 %; raw 66 against 100)"
    )


def test_a_real_slowdown_breaks_the_guard_on_the_matched_requests_too():
    out = guards.check(GUARD, {"p50_interactivity": 99.0, "ttft_p90": 2.0}, REF, {"p50_interactivity": _row(0.9)})
    assert [line.split()[0] for line in out["broken"]] == ["p50_interactivity"]


def test_a_guard_without_a_matched_reading_is_judged_raw_as_before():
    bench = {"p50_interactivity": 66.0, "ttft_p90": 2.0}
    assert guards.check(GUARD, bench, REF, {"p50_interactivity": _row(1.0, used=False)}) == guards.check(
        GUARD, bench, REF
    )


# ── The pack's second axis ─────────────────────────────────────────────────────────────────────────────────────────

OBJ = {
    "kind": "maximize_perf",
    "metric": "total_throughput",
    "direction": "max",
    "measurement": {
        "threshold_rel": 1.02,
        "noise_band_pct": 2.0,
        "secondary_metric": "p50_interactivity",
        "secondary_direction": "max",
        "secondary_noise_band_pct": 5.0,
        "secondary_regression_cap_pct": 10.0,
    },
}
OK = {"passed": True}


def _bench(tput, p50):
    return {"status": "ok", "total_throughput": tput, "p50_interactivity": p50, "num_requests_successful": 100}


def test_a_throughput_gain_is_kept_when_the_second_axis_holds_on_the_matched_requests():
    # Throughput +20 %; the raw p50 falls 30 % because more long requests completed inside the window.
    raw = run_gate(
        OBJ, Reading(_bench(1200.0, 70.0), OK, True), Kept(1000.0, secondary_best=100.0), Claim(intent="WIN")
    )
    assert raw.verdict == REVERT, raw.reason
    g = run_gate(
        OBJ,
        Reading(_bench(1200.0, 70.0), OK, True),
        Kept(1000.0, secondary_best=100.0),
        Claim(intent="WIN"),
        Evidence(matched={"p50_interactivity": _row(1.0)}),
    )
    assert g.verdict == KEEP and g.booked, g.reason
    assert "[p50_interactivity on 100 matched requests; raw 70]" in g.reason
    assert g.secondary_value == 70.0, "the row books the raw reading"


def test_a_real_second_axis_loss_still_reverts_on_the_matched_requests():
    g = run_gate(
        OBJ,
        Reading(_bench(1200.0, 99.0), OK, True),
        Kept(1000.0, secondary_best=100.0),
        Claim(intent="WIN"),
        Evidence(matched={"p50_interactivity": _row(0.7)}),
    )
    assert g.verdict == REVERT


def test_the_second_axis_falls_back_to_raw_when_matching_could_not_run():
    for m in ({"p50_interactivity": _row(1.0, used=False)}, {}, None, {"other": _row(1.0)}):
        g = run_gate(
            OBJ,
            Reading(_bench(1200.0, 70.0), OK, True),
            Kept(1000.0, secondary_best=100.0),
            Claim(intent="WIN"),
            Evidence(matched=m),
        )
        assert g.verdict == REVERT and "matched requests" not in g.reason, m
    # No bar on the second axis yet: nothing to scale, the axis is neutral as before.
    g = run_gate(
        OBJ,
        Reading(_bench(1200.0, 70.0), OK, True),
        Kept(1000.0, secondary_best=None),
        Claim(intent="WIN"),
        Evidence(matched={"p50_interactivity": _row(1.0)}),
    )
    assert g.verdict == KEEP and "matched requests" not in g.reason


# ── The loop: the reference, the readings, the fallback ────────────────────────────────────────────────────────────

MEAS = {
    "secondary_metric": "p50_interactivity",
    "guards": [
        {"metric": "p90_interactivity", "direction": "max", "band_pct": 5.0},
        {"metric": "p50_interactivity", "direction": "max", "band_pct": 5.0},
        {"metric": "request_error_rate", "max_pct": 1.0},
    ],
}


def test_the_matched_metrics_are_the_second_axis_and_the_band_guards_per_request_metrics():
    assert claude_loop._matched_metrics(MEAS) == ["p50_interactivity", "p90_interactivity"]
    assert claude_loop._matched_metrics({"secondary_metric": "ttft_p90"}) == []


def test_the_kept_run_is_the_reference_only_when_it_left_records(tmp_path: Path):
    kept = _write(tmp_path / "iter_3", [_rec(f"c{i}", 0, 10.0) for i in range(40)])
    ref = claude_loop._request_ref(kept, {"p50_interactivity": 95.0, "p90_interactivity": True}, MEAS, 5)
    assert ref == {"dir": "iter_3", "row": 5, "readings": {"p50_interactivity": 95.0}}
    assert claude_loop._request_ref(tmp_path / "iter_4", {"p50_interactivity": 95.0}, MEAS, 6) == {}
    assert claude_loop._request_ref(kept, {"total_throughput": 1.0}, {"secondary_metric": "ttft_p90"}, 6) == {}


def test_a_candidate_is_read_against_the_kept_run_with_both_raw_readings(tmp_path: Path):
    st = CampaignState()
    st.lessons = [{"decision": "BASELINE"}] + [{"decision": "REVERT"}] * 4
    # The kept run: 40 short requests and 30 long ones. The candidate: the same requests as fast, 30 more long ones.
    mix = [_rec(f"s{i}", 0, 10.0) for i in range(40)] + [_rec(f"l{i}", 0, 30.0) for i in range(30)]
    st.request_ref = claude_loop._request_ref(_write(tmp_path / "iter_3", mix), {"p50_interactivity": 100.0}, MEAS, 5)
    cand = _write(tmp_path / "iter_6", mix + [_rec(f"x{i}", 0, 30.0) for i in range(30)])
    ok = {"status": "ok", "p50_interactivity": 40.0, "p90_interactivity": 33.0}
    out = claude_loop._matched_readings(st, tmp_path, cand, ok, MEAS)
    assert set(out) == {"p50_interactivity", "p90_interactivity"}
    row = out["p50_interactivity"]
    assert row["used"] and row["n"] == 70 and row["ratio"] == pytest.approx(1.0)
    assert row["raw"] == 40.0 and row["raw_kept"] == 100.0
    assert out["p90_interactivity"]["raw_kept"] is None, "a reading the kept run's bench did not report"

    # Off, or nothing to read: no matched readings at all.
    assert claude_loop._matched_readings(st, tmp_path, cand, ok, {**MEAS, "matched_requests": False}) is None
    assert claude_loop._matched_readings(st, tmp_path, cand, {"status": "failed"}, MEAS) is None
    assert claude_loop._matched_readings(st, tmp_path, cand, ok, {"secondary_metric": "ttft_p90"}) is None


@pytest.mark.parametrize(
    "row,why",
    [
        ({"decision": "REBASELINE"}, "REBASELINE"),
        ({"decision": "ROUND_AB"}, "ROUND_AB"),
        ({"decision": "KEEP", "retracts": {"iteration": 3}}, "a retraction"),
    ],
)
def test_a_bar_moved_since_the_kept_run_leaves_the_raw_reading_to_decide(tmp_path: Path, row, why):
    st = CampaignState()
    st.lessons = [{"decision": "BASELINE"}] * 5
    mix = [_rec(f"s{i}", 0, 10.0) for i in range(40)]
    st.request_ref = claude_loop._request_ref(_write(tmp_path / "iter_3", mix), {"p50_interactivity": 100.0}, MEAS, 5)
    cand = _write(tmp_path / "iter_6", mix)
    ok = {"status": "ok", "p50_interactivity": 100.0}
    assert claude_loop._matched_readings(st, tmp_path, cand, ok, MEAS)["p50_interactivity"]["used"]
    st.lessons.append({"decision": "KEEP", "iteration": 4})  # an ordinary KEEP after it moves nothing
    assert claude_loop._matched_readings(st, tmp_path, cand, ok, MEAS)["p50_interactivity"]["used"]
    st.lessons.append(row)
    out = claude_loop._matched_readings(st, tmp_path, cand, ok, MEAS)["p50_interactivity"]
    assert not out["used"] and f"the bar moved since the kept tree's run ({why})" in out["why"]


def test_without_a_reference_or_with_its_records_gone_the_raw_reading_decides(tmp_path: Path):
    st = CampaignState()
    cand = _write(tmp_path / "iter_1", [_rec(f"s{i}", 0, 10.0) for i in range(40)])
    ok = {"status": "ok", "p50_interactivity": 100.0}
    out = claude_loop._matched_readings(st, tmp_path, cand, ok, MEAS)["p50_interactivity"]
    assert not out["used"] and out["why"] == "the kept tree's run left no per-request records"
    st.request_ref = {"dir": "iter_0", "row": 0, "readings": {}}  # a fork that did not copy the kept run
    out = claude_loop._matched_readings(st, tmp_path, cand, ok, MEAS)["p50_interactivity"]
    assert not out["used"] and out["why"] == "no per-request records for the kept tree"


def test_the_reference_survives_a_save_and_an_older_session_loads_without_it(tmp_path: Path):
    st = CampaignState()
    st.request_ref = {"dir": "iter_3", "row": 5, "readings": {"p50_interactivity": 95.0}}
    st.save(tmp_path / "session.json")
    assert CampaignState.load(tmp_path / "session.json").request_ref == st.request_ref
    raw = json.loads((tmp_path / "session.json").read_text())
    raw.pop("request_ref")
    (tmp_path / "session.json").write_text(json.dumps(raw))
    assert CampaignState.load(tmp_path / "session.json").request_ref == {}


# ── The root baseline's records are the first reference ────────────────────────────────────────────────────────────


def test_the_root_baseline_s_replays_are_the_reference_for_iteration_1(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from arbor import master

    line = (
        '{"metadata":{"conversation_id":"c\'$i\'","turn_index":0,"benchmark_phase":"profiling"},'
        '"metrics":{"inter_token_latency":{"value":10},"output_sequence_length":{"value":100},'
        '"request_latency":{"value":1000}}}'
    )
    bench = tmp_path / "bench.sh"
    bench.write_text(
        "#!/usr/bin/env bash\n"
        'd="$(dirname "$BENCH_OUTPUT")/agentic_run/aiperf_artifacts"; mkdir -p "$d"\n'
        f"for i in $(seq 1 40); do echo '{line}'; done > \"$d/profile_export.jsonl\"\n"
        'echo \'{"status":"ok","tput":100,"p50_interactivity":90}\' > "$BENCH_OUTPUT"\n'
    )
    session = tmp_path / "s"
    session.mkdir()
    config = {
        "mode": "component",
        "component": {"seconds": 0},
        "session_root": str(session),
        "docker_container": "@host",
        "port": 18000,
        "bench_script": str(bench),
    }
    objective = {
        "metric": "tput",
        "direction": "max",
        "measurement": {"secondary_metric": "p50_interactivity", "bench_repeats": 2},
    }
    campaign = SimpleNamespace(config=config, pack=SimpleNamespace(objective=objective))
    monkeypatch.setattr(claude_loop, "_start_server", lambda cfg, *a, **k: 4242)
    monkeypatch.setattr(claude_loop, "_wait_healthy", lambda cfg, timeout=600: True)
    monkeypatch.setattr(claude_loop, "_stop_server", lambda *a, **k: None)
    CampaignState().save(session / "session.json")
    master._root_baseline(campaign, session / "session.json", None, session)
    st = CampaignState.load(session / "session.json")
    assert st.request_ref == {"dir": "root_baseline", "row": 1, "readings": {"p50_interactivity": 90.0}}
    assert len(matched.read(session / "root_baseline")) == 40, "both replays' records, one request each"
