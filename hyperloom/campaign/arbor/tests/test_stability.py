# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""FIX-STABILITY: a fix for a failure on the kept tree, held to a cap when the harness sees the failure before it and
not after it."""

from __future__ import annotations

from arbor.measure import stability
from arbor.measure.gate import Claim, Evidence, Kept, Reading, run_gate
from arbor.measure.intents import KEEP, REVERT, resolve
from arbor.policy.claude_loop import _extract_class
from arbor.state import CampaignState, Recorded

OBJ = {
    "kind": "maximize_perf",
    "metric": "tput",
    "direction": "max",
    "measurement": {"threshold_rel": 1.01, "noise_band_pct": 1.0},
}
OK = {"passed": True}
HANG = "[rank3]: Watchdog caught collective operation timeout: WorkNCCL(SeqNum=812, OpType=_ALLGATHER_BASE)"


def _bench(v):
    return {"status": "ok", "tput": v, "num_requests_successful": 300}


def _session(tmp_path, own_log="INFO engine step\n"):
    lessons = [
        {"iteration": 16, "decision": "KEEP", "metric": 13298.0},
        {"iteration": 23, "decision": "INVALID", "reason": "bench did not run (timed out after 3600 s)"},
        {"iteration": 24, "decision": "REVERT", "metric": 10092.0, "reason": "regressed"},
        {"iteration": 25, "decision": "PROBE", "metric": 0.0},
    ]
    for k, text in ((24, f"INFO ok\n{HANG}\n"), (26, own_log)):
        (tmp_path / f"iter_{k}").mkdir()
        (tmp_path / f"iter_{k}" / stability.LOG_FILE).write_text(text)
    return lessons


def test_the_failure_is_read_from_a_cited_iteration_since_the_last_keep(tmp_path):
    lessons = _session(tmp_path)
    s = stability.check(
        tmp_path,
        lessons,
        26,
        "DONE: THP offload buffer\nINTENT: FIX-STABILITY\nFAILURE: iter-24",
        stability.Bar({}, 13298.0),
    )
    assert s["before"]["iteration"] == 24 and HANG[:40] in s["before"]["evidence"][0]
    assert any("24.1% below the best" in e for e in s["before"]["evidence"])
    assert s["own"] == []
    # Its row alone is evidence too: a bench that timed out.
    s = stability.check(tmp_path, lessons, 26, "**FAILURE:** iter-23", stability.Bar({}, 13298.0))
    assert s["before"]["iteration"] == 23 and "timed out" in s["before"]["evidence"][0]


def test_a_citation_from_before_the_last_keep_or_without_a_signal_is_no_evidence(tmp_path):
    lessons = _session(tmp_path)
    s = stability.check(tmp_path, lessons, 26, "FAILURE: iter-12, iter-25", stability.Bar({}, 13298.0))
    assert s["before"] is None
    assert (
        "iter-12 is not after the last KEEP (iter-16)" in s["why"] and "iter-25 shows no stability signal" in s["why"]
    )
    bare = stability.check(tmp_path, lessons, 26, "DONE: x", stability.Bar({}, 13298.0))
    assert bare["why"] == "no FAILURE: iter-K line"


def test_a_revert_for_its_own_change_s_serving_failure_is_never_the_kept_tree_s(tmp_path):
    lessons = _session(tmp_path)
    lessons[2].update(verdict="REVERT", cause="broke", reason="the server hung or died under this change")
    s = stability.check(tmp_path, lessons, 26, "FAILURE: iter-24", stability.Bar({}, 13298.0))
    assert s["before"] is None and "iter-24 was reverted as its own change's failure" in s["why"]


def test_the_kept_tree_shows_a_failure_when_a_serve_no_candidate_is_blamed_for_shows_the_same_line(tmp_path):
    lessons = [
        {"iteration": 16, "decision": "KEEP"},
        {"iteration": 20, "verdict": "REVERT", "cause": "broke"},
        {"iteration": 21, "verdict": "NOT_MEASURED", "cause": "environment"},
        {"iteration": 22, "verdict": "NOT_MEASURED", "cause": "bench_failed+answers"},
        {"iteration": 23, "verdict": "NOT_MEASURED", "cause": "agent_failed"},
    ]
    for k, name, text in (
        (20, stability.LOG_FILE, HANG),
        (21, stability.CONTROL_LOG, "INFO ok\n" + HANG),
        (22, stability.LOG_FILE, "HSA_STATUS_ERROR_OUT_OF_RESOURCES"),
        (23, stability.LOG_FILE, HANG),
        (12, stability.LOG_FILE, HANG),
    ):
        (tmp_path / f"iter_{k}" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f"iter_{k}" / name).write_text(text + "\n")
    mine = ["[rank0]: Watchdog caught collective operation timeout: WorkNCCL(SeqNum=9)"]

    assert stability.base_failure(tmp_path, lessons, 24, {}, mine) == f"iter-21: {HANG}", "the control's own log"
    assert stability.base_failure(tmp_path, lessons, 24, {}, ["HSA_STATUS_ERROR_X"]).startswith("iter-22: HSA_")
    assert stability.base_failure(tmp_path, lessons, 24, {}, ["GPU Hang"]) is None, "another failure than theirs"
    assert stability.base_failure(tmp_path, lessons, 24, {}, []) is None, "the candidate's log shows no signal"
    assert stability.base_failure(tmp_path, lessons[:2] + lessons[4:], 24, {}, mine) is None, (
        "a REVERT is its candidate's, and a NOT MEASURED iteration whose agent never ran served nothing"
    )
    assert stability.base_failure(tmp_path, [*lessons, {"iteration": 23, "decision": "KEEP"}], 24, {}, mine) is None, (
        "a KEEP since: another kept tree"
    )


def test_the_gate_holds_a_stability_fix_to_its_cap_only_with_its_evidence(tmp_path):
    lessons = _session(tmp_path)
    ev = stability.check(tmp_path, lessons, 26, "FAILURE: iter-24", stability.Bar({}, 13298.0))
    fix = run_gate(
        OBJ, Reading(_bench(13161.0), OK, True), Kept(13298.0), Claim(intent="FIX-STABILITY"), Evidence(stability=ev)
    )
    assert fix.verdict == KEEP and fix.intent.name == "FIX-STABILITY"
    assert "stability fix ships" in fix.reason and "iter-24's failure is gone" in fix.reason
    assert (
        run_gate(
            OBJ,
            Reading(_bench(12700.0), OK, True),
            Kept(13298.0),
            Claim(intent="FIX-STABILITY"),
            Evidence(stability=ev),
        ).verdict
        == REVERT
    )
    # The same reading as a FIX, or with no failure on record: past the noise band.
    assert run_gate(OBJ, Reading(_bench(13161.0), OK, True), Kept(13298.0), Claim(intent="FIX")).verdict == REVERT
    bare = run_gate(
        OBJ,
        Reading(_bench(13161.0), OK, True),
        Kept(13298.0),
        Claim(intent="FIX-STABILITY"),
        Evidence(stability=stability.check(tmp_path, lessons, 26, "", stability.Bar({}, 13298.0))),
    )
    assert bare.verdict == REVERT and bare.intent.name == "FIX" and "gated as a FIX" in bare.reason


def test_a_fix_whose_own_run_shows_the_failure_is_reverted(tmp_path):
    lessons = _session(tmp_path, own_log=f"INFO\n{HANG}\n")
    ev = stability.check(tmp_path, lessons, 26, "FAILURE: iter-24", stability.Bar({}, 13298.0))
    g = run_gate(
        OBJ, Reading(_bench(13400.0), OK, True), Kept(13298.0), Claim(intent="FIX-STABILITY"), Evidence(stability=ev)
    )
    assert g.verdict == REVERT and "shows in its own run" in g.reason


def test_a_pack_names_its_own_signals_and_cap(tmp_path):
    lessons = _session(tmp_path)
    (tmp_path / "iter_25").mkdir()
    (tmp_path / "iter_25" / stability.LOG_FILE).write_text("kfd: svm_range_restore_work stuck\n")
    meas = {**OBJ["measurement"], "stability_signals": [r"svm_range_restore_work"], "stability_regression_cap_pct": 0.5}
    ev = stability.check(tmp_path, lessons, 26, "FAILURE: iter-25", stability.Bar(meas, 13298.0))
    assert ev["before"]["iteration"] == 25
    g = run_gate(
        {**OBJ, "measurement": meas},
        Reading(_bench(13161.0), OK, True),
        Kept(13298.0),
        Claim(intent="FIX-STABILITY"),
        Evidence(stability=ev),
    )
    assert g.verdict == REVERT and "0.5% cap" in g.reason


def test_the_intent_parses_rebases_the_bars_and_is_no_drought():
    assert resolve("A-STABILITY").name == "FIX-STABILITY"
    assert _extract_class("DONE: THP buffer\n**INTENT: FIX-STABILITY**") == "A-STABILITY"
    s = CampaignState()
    s.record(KEEP, Recorded(iteration=1, change="win", tier="config", claim_class="WIN", metric=13298.0))
    barren = s.barren_streak
    s.record(
        KEEP,
        Recorded(
            iteration=2, change="thp", tier="config", claim_class="FIX-STABILITY", metric=13161.0, advanced_metric=False
        ),
    )
    assert s.best_metric == 13161.0 and s.barren_streak == barren
