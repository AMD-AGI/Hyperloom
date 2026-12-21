# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.collect.kb: a session directory as arbor-v1 records for Hyperloom's Experience KB.

A small synthetic session stands in for a campaign: a baseline, a KEEP with a patch, an iteration that escalated
and whose agent failed, and a KEEP after the campaign's last end (not final yet). The end-to-end test projects the
export through the arbor-v1 mapping with the copy of hyperloom_kb Arbor carries.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from arbor.collect import kb
from arbor.collect.__main__ import main
from arbor.collect.kb import files
from arbor.collect.kb.export import Sources, export
from arbor.collect.kb.layout import iso
from arbor.collect.kb.records import objective_of
from arbor.collect.kb.session import read_campaign_logs
from arbor.tests.test_kb import NEEDS_COPY

T0 = 1_794_000_000.0
PACK = "agentx-test-c8"
DIGEST = "sha256:" + "a" * 64
FLAGS = '--max-model-len 4096 --speculative-config \'{"method":"mtp","num_speculative_tokens":2}\''


def _iso(seconds: float) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(seconds, dt.timezone.utc).isoformat()


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _lessons() -> list[dict]:
    scope = {"image": DIGEST, "concurrency": 8, "isl": None, "osl": None}
    return [
        {"iteration": 0, "decision": "BASELINE", "metric": 100.0, "change": "baseline measurement", "ts": T0 + 10},
        {
            "iteration": 1,
            "decision": "KEEP",
            "verdict": "KEEP",
            "metric": 110.0,
            "secondary": 20.0,
            "booked": True,
            "frontier": False,
            "change": "[A1] m-dir step 1 (WIN) — raise max-num-seqs",
            "tier": "config",
            "claim_class": "B",
            "ts": T0 + 1000,
            "started": T0 + 100,
            "wall_s": 900.0,
            "scope": scope,
        },
        {
            "iteration": 2,
            "decision": "REVERT",
            "verdict": "REVERT",
            "metric": 0.0,
            "change": "iteration 2 (agent error: claude exited 1)",
            "tier": "config",
            "claim_class": "A",
            "ts": T0 + 2000,
            "started": T0 + 1100,
            "scope": scope,
        },
        {
            "iteration": 2,
            "decision": "ESCALATE",
            "change": "forced escalation to framework",
            "tier": "framework",
            "ts": T0 + 2001,
        },
        {
            "iteration": 3,
            "decision": "KEEP",
            "verdict": "KEEP",
            "metric": 120.0,
            "change": "m-dir step 2",
            "tier": "framework",
            "intent": "WIN",
            "ts": T0 + 4000,
            "started": T0 + 3100,
            "scope": scope,
        },
    ]


def _trace() -> list[dict]:
    worker = f"# {PACK} — iteration\n- Best: 110.0\n"
    rows = []
    for sid, t, prompt in (
        ("w1", T0 + 120, f"# {PACK} — iteration\n- Best: 100.0\n"),
        ("w2", T0 + 1200, worker),
        ("c1", T0 + 800, "# Arbor Critic\nreview"),
    ):
        rows += [
            {"ts": _iso(t), "event": "user_prompt", "claude_session_id": sid, "prompt": prompt},
            {"ts": _iso(t + 50), "event": "turn_end", "claude_session_id": sid},
        ]
    return rows


@pytest.fixture()
def session(tmp_path: Path) -> Path:
    root = tmp_path / "sessions" / "c8-test"
    pack = tmp_path / "packs" / PACK
    (pack / "validator").mkdir(parents=True)
    (pack / "pack.yaml").write_text("objective:\n  measurement:\n    threshold_rel: 1.01\n    noise_band_pct: 0.5\n")
    bench = pack / "validator" / "bench.sh"
    bench.write_text("#!/bin/sh\necho bench\n")
    digests = {f"/arbor/packs/{PACK}/validator/bench.sh": hashlib.sha256(bench.read_bytes()).hexdigest()}
    (root / "reports" / "trace").mkdir(parents=True)
    (root / "session.json").write_text(
        json.dumps(
            {
                "identity": "inference:agentx:mi355x:vllm:fp4:testmodel:c8:tp1:tput",
                "pack_name": PACK,
                "metric_name": "total_throughput_per_gpu",
                "metric_unit": "tok/s/GPU",
                "metric_direction": "max",
                "baseline": 100.0,
                "baseline_secondary": 18.0,
                "workload_kind": "serving",
                "start_epoch": T0,
                "validator_digests": digests,
                "lessons": _lessons(),
                "best_metric": 120.0,
            }
        )
    )
    (root / "reports" / "trace" / "meta.json").write_text(
        json.dumps(
            {
                "config": {
                    "model_name": "org/TestModel",
                    "framework": "vllm",
                    "tp": 1,
                    "concurrency": 8,
                    "gpu_ids": "0",
                    "server_flags": FLAGS,
                    "server_env": {"PRECISION": "fp4", "DURATION": "600"},
                }
            }
        )
    )
    _jsonl(root / "reports" / "trace" / "events.jsonl", _trace())
    _jsonl(
        root / "ledger.jsonl",
        [
            {"id": "h1", "type": "ASSUMPTION", "claim": "more seqs help", "iteration": 1, "ts": T0 + 500},
            {
                "id": "f1",
                "type": "FACT",
                "claim": "seqs capped at 64",
                "evidence": "eval/eval_seqs.json",
                "iteration": 1,
                "ts": T0 + 900,
            },
        ],
    )
    _jsonl(root / "lifecycle.jsonl", [{"at": _iso(T0 + 3000), "kind": "event", "name": "end"}])
    (root / "directions.json").write_text(json.dumps({"directions": [{"id": "m-dir"}]}))
    it1 = root / "iter_1"
    it1.mkdir()
    (it1 / "patch.diff").write_text("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-1\n+2\n")
    (it1 / "bench_output.json").write_text(json.dumps({"total_throughput_per_gpu": 110.0, "output_throughput": 9.0}))
    (it1 / "agg_test.json").write_text(
        json.dumps({"hw": "mi355x", "dataset": {"hf_dataset_name": "org/traces"}, "scenario_type": "agentic-coding"})
    )
    (root / "iter_2").mkdir()
    (root / "iter_2" / "patch.diff").write_text("reverted change\n")
    return root


def _units(session: Path, tmp_path: Path, **kw) -> dict[str, dict]:
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"], **kw))
    return {u["unit_id"].split("/")[-1]: u for u in doc["units"]}


def test_one_record_per_gated_iteration_and_only_final_ones_collect(session, tmp_path):
    units = _units(session, tmp_path)
    assert sorted(units) == ["iter_1", "iter_2", "iter_3"]
    assert units["iter_1"]["excluded"] is None and units["iter_2"]["excluded"] is None
    assert units["iter_3"]["excluded"]  # no end follows it yet


def test_framework_record_fields(session, tmp_path):
    u = _units(session, tmp_path)["iter_1"]
    assert u["objective"] == "total_throughput_per_gpu@v1"
    assert u["identity"]["gpu"] == "mi355x" and u["identity"]["bench"] == "agentx" and u["identity"]["conc"] == 8.0
    assert u["identity"]["image"] == DIGEST and u["identity"]["num_gpus"] == 1.0
    assert u["baseline"]["best_before"] == 100.0 and u["baseline"]["campaign_baseline"] == 100.0
    assert u["change"]["intent"] == "WIN"  # claim class B through Arbor's aliases
    assert u["change"]["patch"].endswith("iter_1/patch.diff")
    assert u["rationale"]["roadmap_items"] == ["A1"] and u["rationale"]["directions"] == ["m-dir"]
    assert u["rationale"]["reasoning"].startswith("ASSUMPTION h1 [open]: more seqs help")
    assert u["reflection"]["findings"][0].startswith("FACT f1 [open]")
    assert u["outcome"]["delta_pct"] == 10.0 and u["outcome"]["output_throughput"] == 9.0
    assert u["created_at"] == iso(T0 + 100) and u["completed_at"] == iso(T0 + 1000)
    extra = u["provenance"]["extra"]
    assert extra["max_model_len"] == 4096.0 and extra["speculative_draft_count"] == 2.0
    assert extra["gate_threshold_rel"] == 1.01 and extra["dataset"] == "org/traces"
    assert extra["worker_seconds"] == 50.0 and extra["critic_seconds"] == 50.0
    assert extra["ledger_fact"] == 1.0 and extra["ledger_assumption"] == 1.0
    # fields still under review stay in provenance (metadata) until promoted
    assert "best_secondary_before" not in u["baseline"]
    assert extra["campaign_baseline_secondary"] == 18.0


def test_agent_error_placeholder_and_annotations(session, tmp_path):
    u = _units(session, tmp_path)["iter_2"]
    assert u["change"]["summary"] is None
    assert u["outcome"]["reason"] == "claude exited 1"
    assert u["change"]["patch"] is None  # only a KEEP links its patch
    assert u["change"]["intent"] == "FIX"
    assert u["notes"] == {"escalate": "forced escalation to framework"}
    assert u["baseline"]["best_before"] == 110.0  # the worker prompt's "- Best:"


def test_a_record_carries_its_iterations_knowledge_searches_and_the_campaigns_plan(session, tmp_path):
    searches = [
        {"ts": iso(T0 + 120), "iteration": 1, "verb": "find", "query": "fp8 gemm", "hits": ["kf@abc:a.md#L1-9"]},
        {"ts": iso(T0 + 1200), "iteration": 2, "verb": "get", "query": "kf@abc:b.md#L4-6"},
    ]
    (session / "knowledge").mkdir()
    (session / "knowledge" / "queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in searches))
    files._queries_by_iteration.cache_clear()

    units = _units(session, tmp_path)

    assert files._queries_by_iteration.cache_info().misses == 1, "the log is read once, not once per record"
    for name, searched in (("iter_1", searches[0]), ("iter_2", searches[1])):
        [slice_] = [p for p in units[name]["raw_logs"] if p.endswith(f"{name}/knowledge-queries.jsonl")]
        assert [json.loads(line) for line in Path(slice_).read_text().splitlines()] == [searched]
        [plan] = [p for p in units[name]["raw_logs"] if p.endswith(f"{name}/plan/directions.json")]
        assert json.loads(Path(plan).read_text()) == {"directions": [{"id": "m-dir"}]}
        assert units[name]["rationale"]["directions"] == (["m-dir"] if name == "iter_1" else [])


def test_campaign_log_takes_precedence(session, tmp_path):
    log = tmp_path / "campaign.log"
    log.write_text(
        "[arbor] === Iteration 2 ===\n[arbor] tier=config best=111.5 null_streak=0\n"
        "[arbor] Critic: APPROVE — fine\n[arbor] Gate: REVERT (A) — slower\n"
    )
    assert read_campaign_logs([log])[2].best == 111.5
    u = _units(session, tmp_path, campaign_logs=[log])["iter_2"]
    assert u["baseline"]["best_before"] == 111.5
    assert u["reflection"]["critic"] == "APPROVE — fine"
    assert any(p.endswith("iter_2/campaign-log.txt") for p in u["raw_logs"])


def test_resume_leaves_final_records_unchanged(session, tmp_path):
    before = _units(session, tmp_path)
    data = json.loads((session / "session.json").read_text())
    data["lessons"].append(
        {"iteration": 4, "decision": "REVERT", "metric": 115.0, "change": "x", "ts": T0 + 6000, "started": T0 + 5000}
    )
    (session / "session.json").write_text(json.dumps(data))
    with (session / "lifecycle.jsonl").open("a") as out:
        out.write(json.dumps({"at": _iso(T0 + 7000), "kind": "event", "name": "end"}) + "\n")
    after = _units(session, tmp_path)
    assert after["iter_1"] == before["iter_1"] and after["iter_2"] == before["iter_2"]
    assert after["iter_3"]["excluded"] is None and after["iter_4"]["excluded"] is None


def test_only_the_campaign_s_end_makes_an_iteration_final(session, tmp_path):
    """Since arbor.host 2.3 every command's end fires ``end``: one that handed over (a worker's report, a rolling
    hand-off), paused or can be resumed is not the campaign's, and leaves its iterations open."""
    with (session / "lifecycle.jsonl").open("a") as out:
        for outcome in ("handed_over", "paused", "resumable"):
            out.write(json.dumps({"at": _iso(T0 + 7000), "kind": "event", "name": "end", "outcome": outcome}) + "\n")
            # What an `end` callback (this export, say) and a failed fire journal beside it: entries named for the
            # event that are not the event, and carry no outcome.
            for kind in ("callback", "event_error"):
                out.write(json.dumps({"at": _iso(T0 + 7000), "kind": kind, "name": "end"}) + "\n")
    assert _units(session, tmp_path)["iter_3"]["excluded"], "the campaign goes on"
    with (session / "lifecycle.jsonl").open("a") as out:
        out.write(json.dumps({"at": _iso(T0 + 7100), "kind": "event", "name": "end", "outcome": "finished"}) + "\n")
    assert _units(session, tmp_path)["iter_3"]["excluded"] is None


def test_cli_as_an_end_callback_waits_for_the_campaign_s_end(session, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ARBOR_SESSION", str(session))
    monkeypatch.setenv("ARBOR_EVENT", "end")
    monkeypatch.setenv("ARBOR_EVENT_JSON", json.dumps({"name": "end", "reason": "reported", "outcome": "handed_over"}))
    monkeypatch.setattr(kb, "run", lambda *a, **k: pytest.fail("exported at a hand-over"))
    assert main(["kb", "--out", str(tmp_path / "out")]) == 0
    assert "handed_over (reported), not the campaign's: nothing exported" in capsys.readouterr().out


def test_objective_table():
    assert (
        objective_of({"metric_name": "output_throughput", "metric_unit": "tok/s/chip"})
        == "output_throughput_per_gpu@v1"
    )
    assert (
        objective_of({"metric_name": "total_throughput", "metric_unit": "tok/s/GPU"}) == "total_throughput_per_gpu@v1"
    )
    assert objective_of({"metric_name": "total_throughput", "metric_unit": "tok/s"}) is None
    assert objective_of({"metric_name": "score", "metric_unit": SCORE_UNIT}) == "score_vs_target@v1"
    # another pack's metric named score, without the target-score unit, is not this objective
    assert objective_of({"metric_name": "score", "metric_unit": "points"}) is None
    assert objective_of({"metric_name": "score"}) is None


SCORE_UNIT = "min(total/1000, intvty_p90/200); sqrt of the product once both >= 1"  # a made-up target


def _as_score_campaign(session: Path) -> None:
    """The fixture as a campaign scored against a target: the bars become ratios, the bench writes the score's terms
    and names p90 interactivity intvty_p90, as AgentX packs scored against a target point do. The figures are made
    up."""
    data = json.loads((session / "session.json").read_text())
    data.update(metric_name="score", metric_unit=SCORE_UNIT, baseline=1.0, best_metric=1.2)
    for row in data["lessons"]:
        row["metric"] = row["metric"] / 100.0 if row.get("metric") else row.get("metric")
    (session / "session.json").write_text(json.dumps(data))
    events = session / "reports" / "trace" / "events.jsonl"  # the worker prompts' "- Best:" lines, as ratios too
    text = events.read_text().replace("- Best: 100.0", "- Best: 1.0")
    events.write_text(text.replace("- Best: 110.0", "- Best: 1.1"))
    (session / "iter_1" / "bench_output.json").write_text(
        json.dumps(
            {
                "total_throughput_per_gpu": 1100.0,
                "output_throughput": 20.0,
                "intvty_p50": 260.0,
                "intvty_p90": 240.0,
                "r_t": 1.1,
                "r_i": 1.2,
                "score_T": 1000.0,
                "score_I": 200.0,
                "score": 1.1,
            }
        )
    )


def test_a_score_campaign_reads_its_score_terms_and_targets(session, tmp_path):
    _as_score_campaign(session)
    units = _units(session, tmp_path)
    u = units["iter_1"]
    assert u["objective"] == "score_vs_target@v1"
    assert u["outcome"]["score"] == 1.1 and u["outcome"]["delta_pct"] == 10.0  # against the baseline score 1.0
    assert u["outcome"]["total_throughput_per_gpu"] == 1100.0
    assert (u["outcome"]["p50_interactivity"], u["outcome"]["p90_interactivity"]) == (260.0, 240.0)
    extra = u["provenance"]["extra"]
    assert (extra["score_r_t"], extra["score_r_i"]) == (1.1, 1.2)
    assert (extra["score_target_total_throughput_per_gpu"], extra["score_target_p90_interactivity"]) == (1000.0, 200.0)
    # an iteration that measured nothing has no ratios; its targets are the ones session.json metric_unit states
    extra2 = units["iter_2"]["provenance"]["extra"]
    assert extra2["score_r_t"] is None and units["iter_2"]["outcome"]["score"] is None
    assert (extra2["score_target_total_throughput_per_gpu"], extra2["score_target_p90_interactivity"]) == (
        1000.0,
        200.0,
    )


def test_another_objective_carries_no_score_terms(session, tmp_path):
    extra = _units(session, tmp_path)["iter_1"]["provenance"]["extra"]
    assert not any(key.startswith("score_") for key in extra)


@NEEDS_COPY
def test_mapping_projects_a_score_campaign(session, tmp_path):
    _as_score_campaign(session)
    summary = kb.run(session, tmp_path / "out", kb.Sources([tmp_path / "packs"]), dry_run=True)
    assert summary["collect"]["status"] == "dry_run", summary["collect"]
    receipt = json.loads((tmp_path / "out" / kb.RECEIPT).read_text())
    assert receipt["counts"]["collected"] == 2 and receipt["counts"]["errors"] == 0


def test_unreadable_session(tmp_path):
    (tmp_path / "s").mkdir()
    summary = kb.run(tmp_path / "s", tmp_path / "out")
    assert summary["units"] == 0 and summary["collect"]["status"] == "skipped"


def test_cli_reads_the_session_from_a_callback_environment(session, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ARBOR_SESSION", str(session))
    monkeypatch.delenv("HYPERLOOM_KB_URL", raising=False)
    assert main(["kb", "--out", str(tmp_path / "out"), "--pack-root", str(tmp_path / "packs")]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["units"] == 3 and summary["collect"]["status"] == "not_collected"
    assert (tmp_path / "out" / "arbor-kb-export.json").is_file()


@NEEDS_COPY
def test_mapping_projects_every_final_record(session, tmp_path):
    summary = kb.run(session, tmp_path / "out", kb.Sources([tmp_path / "packs"]), dry_run=True)
    assert summary["collect"]["status"] == "dry_run", summary["collect"]
    receipt = json.loads((tmp_path / "out" / kb.RECEIPT).read_text())
    assert receipt["counts"]["collected"] == 2 and receipt["counts"]["errors"] == 0
    assert [s["unit_id"].split("/")[-1] for s in receipt["skipped"]] == ["iter_3"]


def test_a_session_format_the_adapter_does_not_read_is_refused_by_name(session, tmp_path, monkeypatch):
    from arbor.collect.kb import session as adapter

    monkeypatch.setattr(adapter, "session_format", lambda _dir: 3)
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"]))
    assert doc["units"] == [] and "session format 3" in doc["session"]["read_error"]


def test_the_export_records_the_session_format_and_arbor_version(session, tmp_path):
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"]))
    assert doc["session"]["session_format"] == 0 and doc["session"]["arbor_session_interface"] >= 2
    assert doc["units"][0]["provenance"]["extra"]["session_format"] == 0.0


def test_eval_files_a_resume_rewrites_do_not_change_a_final_record(session, tmp_path):
    import os

    evals = session / "eval"
    evals.mkdir()
    (evals / "eval_seqs.json").write_text('{"seqs": 64}\n')
    os.utime(evals / "eval_seqs.json", (T0 + 900, T0 + 900))  # written during iteration 1, which names it
    out = tmp_path / "out"
    first = export(session, out, Sources([tmp_path / "packs"]))
    manifest = out / "files" / "iter_1" / "arbor-iteration.json"
    before = manifest.read_bytes()
    assert any(p.endswith("iter_1/eval/eval/eval_seqs.json") for p in first["units"][0]["raw_logs"])
    (evals / "eval_seqs.json").write_text('{"seqs": 128}\n')  # a resumed campaign rewrites it later
    os.utime(evals / "eval_seqs.json", (T0 + 9000, T0 + 9000))
    export(session, out, Sources([tmp_path / "packs"]))
    assert manifest.read_bytes() == before
    assert (out / "files" / "iter_1" / "eval" / "eval" / "eval_seqs.json").read_text() == '{"seqs": 64}\n'


FAKE_KEY = "sk-ant-" + "x" * 24


def _with_transcript(session: Path, tmp_path: Path, text: str) -> Path:
    transcript = tmp_path / "claude" / "w1.jsonl"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(text)
    meta_path = session / "reports" / "trace" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["claude_sessions"] = [{"session_id": "w1", "transcript_path": str(transcript), "first_seen": _iso(T0 + 120)}]
    meta_path.write_text(json.dumps(meta))
    return transcript


def test_a_file_with_a_credential_is_left_out_and_the_record_says_why(session, tmp_path):
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 2, "cache_read_input_tokens": 900}
    _with_transcript(
        session,
        tmp_path,
        json.dumps({"message": {"model": "m1", "usage": usage}})
        + "\n"
        + json.dumps({"tool_result": f"ANTHROPIC_API_KEY={FAKE_KEY}"})
        + "\n",
    )
    summary = kb.run(session, tmp_path / "out", kb.Sources([tmp_path / "packs"]))
    manifest = json.loads((tmp_path / "out" / "files" / "iter_1" / "arbor-iteration.json").read_text())
    left = [o for o in manifest["omitted"] if o["path"] == "claude/w1.jsonl"]
    assert left and left[0]["why"] == "credential-shaped values" and "line 2" in left[0]["found"][0]
    assert FAKE_KEY not in json.dumps(manifest) and FAKE_KEY not in json.dumps(summary)
    assert all(
        "w1.jsonl" not in p
        for p in json.loads((tmp_path / "out" / "arbor-kb-export.json").read_text())["units"][0]["raw_logs"]
    )
    assert any("claude/w1.jsonl left out" in w for w in summary["warnings"])


def test_usage_is_four_counts_not_one_sum(session, tmp_path):
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 2, "cache_read_input_tokens": 900}
    _with_transcript(session, tmp_path, json.dumps({"message": {"model": "m1", "usage": usage}}) + "\n")
    extra = _units(session, tmp_path)["iter_1"]["provenance"]["extra"]
    assert (extra["claude_usage_input"], extra["claude_usage_output"]) == (10.0, 5.0)
    assert (extra["claude_usage_cache_creation"], extra["claude_usage_cache_read"]) == (2.0, 900.0)
    assert extra["agent_model"] == "m1" and "claude_usage_total" not in extra


def test_rows_with_a_credential_keep_the_record_out(session, tmp_path):
    with (session / "ledger.jsonl").open("a") as out:
        out.write(
            json.dumps({"id": "f9", "type": "FACT", "claim": f"key {FAKE_KEY}", "iteration": 1, "ts": T0 + 950}) + "\n"
        )
    u = _units(session, tmp_path)["iter_1"]
    assert u["excluded"].startswith("the iteration's own rows") and FAKE_KEY not in u["excluded"]


def test_a_host_bench_and_keeps_are_stored_and_other_runs_keep_their_requests(session, tmp_path):
    host = session / "iter_1" / "host_bench" / "run1"
    (host / "client" / "aiperf_artifacts").mkdir(parents=True)
    (host / "report.json").write_text('{"ok": true}\n')
    request = {
        "metadata": {"benchmark_phase": "profiling", "request_start_ns": 5, "was_cancelled": False, "worker_id": "w"},
        "metrics": {"time_to_first_token": {"value": 1.5, "unit": "ms"}, "http_req_total": {"value": 2}},
    }
    (host / "client" / "aiperf_artifacts" / "profile_export.jsonl").write_text(json.dumps(request) + "\n")
    (session / "keeps" / "0001").mkdir(parents=True)
    (session / "keeps" / "0001" / "keep.json").write_text(json.dumps({"number": 1, "iteration": 1}))
    (session / "iter_2" / "agentic_run" / "aiperf_artifacts").mkdir(parents=True)
    (session / "iter_2" / "agentic_run" / "aiperf_artifacts" / "profile_export.jsonl").write_text(
        json.dumps(request) + "\n"
    )
    export(session, tmp_path / "out", Sources([tmp_path / "packs"]))
    files = tmp_path / "out" / "files"
    m1 = {f["path"]: f for f in json.loads((files / "iter_1" / "arbor-iteration.json").read_text())["files"]}
    assert "iter_1/host_bench/run1/report.json" in m1 and "keeps/0001/keep.json" in m1
    assert "reduced" not in m1["iter_1/host_bench/run1/client/aiperf_artifacts/profile_export.jsonl"]  # a KEEP
    m2 = {f["path"]: f for f in json.loads((files / "iter_2" / "arbor-iteration.json").read_text())["files"]}
    slim = m2["iter_2/agentic_run/aiperf_artifacts/profile_export.jsonl"]
    assert slim["reduced"] == "overseer-requests.v1" and slim["original_bytes"] > slim["bytes"]
    row = json.loads((files / "iter_2/agentic_run/aiperf_artifacts/profile_export.jsonl").read_text())
    assert row == {
        "metadata": {"benchmark_phase": "profiling", "request_start_ns": 5, "was_cancelled": False},
        "metrics": {"time_to_first_token": {"value": 1.5}},
    }


def test_a_bar_replay_that_disagrees_with_arbor_fails_loudly(session, tmp_path, monkeypatch, capsys):
    data = json.loads((session / "session.json").read_text())
    data["best_metric"] = 999.0
    (session / "session.json").write_text(json.dumps(data))
    monkeypatch.delenv("HYPERLOOM_KB_URL", raising=False)
    assert (
        main(["kb", "--session", str(session), "--out", str(tmp_path / "out"), "--pack-root", str(tmp_path / "packs")])
        == 1
    )
    assert "disagrees with session.json best_metric 999.0" in capsys.readouterr().err


def test_an_end_journaled_in_whole_seconds_covers_a_row_written_in_the_same_second(session, tmp_path):
    # Arbor journals events to the second ("2026-11-11T23:50:37Z"); the last gate row, written a fraction of a
    # second before `end` fires, has a sub-second ts in that same second. It is final at that end.
    data = json.loads((session / "session.json").read_text())
    last = data["lessons"][-1]
    last["ts"] = T0 + 4000.7
    (session / "session.json").write_text(json.dumps(data))
    with (session / "lifecycle.jsonl").open("a") as out:
        out.write(
            json.dumps({"at": "2026-11-11T00:00:00Z", "kind": "event", "name": "end"}).replace(
                "2026-11-11T00:00:00Z", _iso(T0 + 4000).split(".")[0].split("+")[0] + "Z"
            )
            + "\n"
        )
    units = _units(session, tmp_path)
    assert units["iter_3"]["excluded"] is None


def test_without_trace_meta_the_config_comes_from_the_invocation(session, tmp_path):
    # meta.json is written by the agents' trace hooks; a campaign without them still names its config in
    # invocation.json, which every start writes.
    meta_path = session / "reports" / "trace" / "meta.json"
    config = json.loads(meta_path.read_text())["config"]
    meta_path.unlink()
    cfg = tmp_path / "configs" / "c8.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps(config))
    (session / "invocation.json").write_text(json.dumps({"command": "run", "params": {"config": str(cfg)}}))
    ident = _units(session, tmp_path)["iter_1"]["identity"]
    assert (ident["model"], ident["framework"], ident["conc"], ident["tp"]) == ("org/TestModel", "vllm", 8.0, 1.0)


def test_the_summary_is_kept_beside_the_export_since_a_callback_s_output_goes_nowhere(session, tmp_path, monkeypatch):
    monkeypatch.delenv("HYPERLOOM_KB_URL", raising=False)
    summary = kb.run(session, tmp_path / "out", kb.Sources([tmp_path / "packs"]))
    kept = json.loads((tmp_path / "out" / kb.SUMMARY).read_text())
    assert kept["collect"] == summary["collect"] and kept["collect"]["status"] == "not_collected"
    assert kept["units"] == 3


def test_arbor_s_newer_agent_failure_placeholder_is_no_summary_either(session, tmp_path):
    data = json.loads((session / "session.json").read_text())
    data["lessons"][2]["change"] = "iteration 2 (agent did not run: No module named 'claude_agent_sdk')"
    (session / "session.json").write_text(json.dumps(data))
    u = _units(session, tmp_path)["iter_2"]
    assert u["change"]["summary"] is None
    assert u["outcome"]["reason"] == "No module named 'claude_agent_sdk'"


def test_a_relative_config_path_in_the_invocation_resolves_from_arbor_s_root(session, tmp_path, monkeypatch):
    # `arbor run --config configs/x.json` records the path as given; the end callback may run from elsewhere.
    from arbor import version

    meta_path = session / "reports" / "trace" / "meta.json"
    config = json.loads(meta_path.read_text())["config"]
    meta_path.unlink()
    root = tmp_path / "arbor-root"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "c8.json").write_text(json.dumps(config))
    (session / "invocation.json").write_text(json.dumps({"command": "run", "params": {"config": "configs/c8.json"}}))
    monkeypatch.setattr(version, "ROOT", root)
    monkeypatch.chdir(tmp_path)
    assert _units(session, tmp_path)["iter_1"]["identity"]["model"] == "org/TestModel"


# ---------------------------------------------------------------- the p90 interactivity objective
def _as_p90_campaign(session: Path, metric: str = "p90_interactivity") -> None:
    """The fixture's campaign optimizing the 90th-percentile per-user decode rate: the bar 100.0, iteration 1 read
    110.0 (made-up readings)."""
    doc = json.loads((session / "session.json").read_text())
    doc.update(metric_name=metric, metric_unit="tok/s/user")
    (session / "session.json").write_text(json.dumps(doc))
    (session / "iter_1" / "bench_output.json").write_text(
        json.dumps({metric: 110.0, "total_throughput_per_gpu": 900.0})
    )


@pytest.mark.parametrize("metric", ["p90_interactivity", "intvty_p90"])
def test_a_p90_interactivity_campaign_is_the_p90_objective_and_reads_it(session, tmp_path, metric):
    _as_p90_campaign(session, metric)
    u = _units(session, tmp_path)["iter_1"]
    assert u["objective"] == "p90_interactivity@v1"
    assert u["outcome"]["p90_interactivity"] == 110.0 and u["outcome"]["delta_pct"] == 10.0


def test_every_other_objective_row_reads_as_before():
    table = {
        ("output_throughput", "tok/s/chip"): "output_throughput_per_gpu@v1",
        ("output_throughput", "tok/s/GPU"): "output_throughput_per_gpu@v1",
        ("total_throughput_per_gpu", None): "total_throughput_per_gpu@v1",
        ("total_throughput", "tok/s/GPU"): "total_throughput_per_gpu@v1",
        ("p50_interactivity", None): "p50_interactivity@v1",
        ("mean_interactivity", None): "mean_interactivity@v1",
        ("score", SCORE_UNIT): "score_vs_target@v1",
        ("intvty_p50", None): None,
        ("p99_interactivity", None): None,
    }
    assert {k: objective_of({"metric_name": k[0], "metric_unit": k[1]}) for k in table} == table


@NEEDS_COPY
def test_mapping_projects_a_p90_campaign(session, tmp_path):
    _as_p90_campaign(session)
    summary = kb.run(session, tmp_path / "out", kb.Sources([tmp_path / "packs"]), dry_run=True)
    assert summary["collect"]["status"] == "dry_run", summary["collect"]
    receipt = json.loads((tmp_path / "out" / kb.RECEIPT).read_text())
    assert receipt["counts"]["collected"] == 2 and receipt["counts"]["errors"] == 0


# ---------------------------------------------------------------- validators pinned outside the pack's folder
def _pinned_outside(session: Path, tmp_path: Path, body: bytes = b"#!/bin/sh\necho bench\n") -> Path:
    """The fixture's session as a launch that ran its bench from its own folder, not the pack's: the pinned path is
    /workspace/launch/validator/bench.sh. A validator root holding a copy of the file whose bytes are ``body``."""
    pinned = (session.parent.parent / "packs" / PACK / "validator" / "bench.sh").read_bytes()
    doc = json.loads((session / "session.json").read_text())
    doc["validator_digests"] = {"/workspace/launch/validator/bench.sh": hashlib.sha256(pinned).hexdigest()}
    (session / "session.json").write_text(json.dumps(doc))
    root = tmp_path / "launch-inputs" / "validators"
    root.mkdir(parents=True)
    (root / "bench.sh").write_bytes(body)
    return root.parent


def test_a_validator_pinned_outside_the_pack_is_found_in_a_validator_root_by_name_and_digest(session, tmp_path):
    root = _pinned_outside(session, tmp_path)
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"], validator_roots=[root]))
    assert doc["checks"]["pack"] == "linked"
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    assert u["provenance"]["extra"]["validators_outside_pack"] == "/workspace/launch/validator/bench.sh"
    assert u["provenance"]["extra"]["gate_threshold_rel"] == 1.01, "the pack copy's gate settings are read"
    assert any(p.endswith("/validators/bench.sh") for p in u["raw_logs"])


def test_a_file_of_the_same_name_with_other_bytes_is_not_the_pinned_validator(session, tmp_path):
    root = _pinned_outside(session, tmp_path, body=b"#!/bin/sh\necho another bench\n")
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"], validator_roots=[root]))
    assert doc["checks"]["pack"].endswith("does not hold /workspace/launch/validator/bench.sh as the session pinned it")
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    extra = u["provenance"]["extra"]
    assert "validators_outside_pack" not in extra and "gate_threshold_rel" not in extra, "no pack, no gate settings"


def test_without_a_validator_root_such_a_session_reads_as_today_and_carries_no_new_key(session, tmp_path):
    _pinned_outside(session, tmp_path)
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"]))
    assert doc["checks"]["pack"].endswith("does not hold /workspace/launch/validator/bench.sh as the session pinned it")
    assert all("validators_outside_pack" not in u["provenance"]["extra"] for u in doc["units"])


def test_a_validator_pinned_inside_the_pack_must_still_be_the_pack_copy_s_own(session, tmp_path):
    """A root holding the right bytes does not excuse an in-pack pinned file that the pack copy does not match."""
    bench = tmp_path / "packs" / PACK / "validator" / "bench.sh"
    good = bench.read_bytes()
    bench.write_bytes(b"#!/bin/sh\necho changed\n")
    root = tmp_path / "launch-inputs"
    (root / "validator").mkdir(parents=True)
    (root / "validator" / "bench.sh").write_bytes(good)
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"], validator_roots=[root]))
    assert "does not hold" in doc["checks"]["pack"]


def test_the_manual_command_takes_validator_roots(session, tmp_path, monkeypatch, capsys):
    root = _pinned_outside(session, tmp_path)
    monkeypatch.delenv("HYPERLOOM_KB_URL", raising=False)
    assert (
        main(
            [
                "kb",
                "--session",
                str(session),
                "--out",
                str(tmp_path / "out"),
                "--pack-root",
                str(tmp_path / "packs"),
                "--validator-root",
                str(root),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["checks"]["pack"] == "linked"


def test_the_manual_commands_three_lists_each_reach_the_export_as_themselves(session, tmp_path, monkeypatch, capsys):
    """The command hands the export its pack roots, its campaign logs and its validator roots in one value: the
    pack is linked only through the first and the last, and the bar is the log's only through the second."""
    root = _pinned_outside(session, tmp_path)
    log = tmp_path / "campaign.log"
    log.write_text(
        "[arbor] === Iteration 2 ===\n[arbor] tier=config best=111.5 null_streak=0\n"
        "[arbor] Critic: APPROVE — fine\n[arbor] Gate: REVERT (A) — slower\n"
    )
    monkeypatch.delenv("HYPERLOOM_KB_URL", raising=False)
    assert (
        main(
            [
                "kb",
                "--session",
                str(session),
                "--out",
                str(tmp_path / "out"),
                "--pack-root",
                str(tmp_path / "packs"),
                "--campaign-log",
                str(log),
                "--validator-root",
                str(root),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["checks"]["pack"] == "linked"
    document = json.loads((tmp_path / "out" / kb.DOCUMENT).read_text())
    [second] = [u for u in document["units"] if u["unit_id"].endswith("iter_2")]
    assert second["baseline"]["best_before"] == 111.5, "the bar as the campaign's log printed it"


def test_a_transcript_under_a_folder_this_host_may_not_enter_is_left_out_not_a_crash(session, tmp_path, monkeypatch):
    """The trace names each agent's transcript by its absolute path; where it lies under a folder this host may not
    enter (another account's home), stat raises PermissionError. The export goes on without it, as without a
    transcript that does not exist."""
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 2, "cache_read_input_tokens": 900}
    transcript = _with_transcript(session, tmp_path, json.dumps({"message": {"model": "m1", "usage": usage}}) + "\n")
    closed, stat = str(transcript.parent), Path.stat

    def no_entry(self, *a, **k):
        if str(self).startswith(closed):
            raise PermissionError(13, "Permission denied", str(self))
        return stat(self, *a, **k)

    monkeypatch.setattr(Path, "stat", no_entry)
    u = _units(session, tmp_path)["iter_1"]
    assert all("w1.jsonl" not in p for p in u["raw_logs"]) and u["provenance"]["extra"]["claude_usage_input"] is None


def test_a_collection_error_that_quotes_the_token_is_said_without_it(tmp_path, monkeypatch, caplog):
    """The client is given the token, and an error of its can quote the header it could not send (http.client does,
    for a token that ends in a line break): neither the report nor the debug record holds it."""
    import logging
    import sys
    import types

    token = "not-a-real-token-for-this-test"

    def collect(*args, **kwargs):
        raise ValueError(f"Invalid header value b'Bearer {token}\\n'")

    fake = types.ModuleType("hyperloom_kb.collect")
    fake.collect = collect
    monkeypatch.setitem(sys.modules, "hyperloom_kb", types.ModuleType("hyperloom_kb"))
    monkeypatch.setitem(sys.modules, "hyperloom_kb.collect", fake)
    monkeypatch.setattr(kb.install, "add_to_path", lambda: None)
    monkeypatch.setenv("HYPERLOOM_KB_URL", "https://kb.example")
    monkeypatch.setenv("HYPERLOOM_KB_TOKEN", token + "\n")
    with caplog.at_level(logging.DEBUG, logger="arbor.collect.kb"):
        got = kb._collect(tmp_path / "doc.json", tmp_path / "receipt.json", dry_run=False)
    assert got["status"] == "error" and got["why"].startswith("ValueError: Invalid header value")
    assert token not in got["why"] and "<redacted>" in got["why"]
    assert "the collection failed" in caplog.text and token not in caplog.text


# ---------------------------------------------------------------- the identity string's form
def _restate(session: Path, identity: str, config: dict | None = None, hw: str | None = "mi355x") -> None:
    """The fixture's session with another identity string, config keys added, and the AgentX summary's hw (None:
    none)."""
    doc = json.loads((session / "session.json").read_text())
    (session / "session.json").write_text(json.dumps({**doc, "identity": identity}))
    meta = session / "reports" / "trace" / "meta.json"
    m = json.loads(meta.read_text())
    meta.write_text(json.dumps({"config": {**m["config"], **(config or {})}}))
    agg = json.loads((session / "iter_1" / "agg_test.json").read_text())
    agg.pop("hw")
    (session / "iter_1" / "agg_test.json").write_text(json.dumps({**agg, **({"hw": hw} if hw else {})}))


ARBOR_FORMS = {  # identity string -> (bench, gpu), as main reads them; the config has no gpu_type
    "inference:agentx:mi355x:vllm:fp4:testmodel:c8:tp1:tput": ("agentx", "mi355x"),
    "inference:agentx:mi355x:vllm:fp4:testmodel": ("agentx", "mi355x"),
    "plan:8k1k:mi350x:vllm:bf16:testmodel:c8:tp1": ("8k1k", "mi350x"),
    "site:1k1k:mi300x:vllm:fp8:testmodel": ("1k1k", "mi300x"),  # another first word, the framework 4th
}


@pytest.mark.parametrize("name", ARBOR_FORMS)
def test_an_arbor_identity_reads_as_it_always_did(session, tmp_path, name):
    """Arbor's own form, <kind>:<bench>:<gpu>:<framework>:<precision>:…, by its kind or by the framework as its
    fourth field: every identity field, the run id and provenance.extra's keys as main gives them."""
    before = _units(session, tmp_path / "fixture")["iter_1"]
    _restate(session, name, {"bench_script": "/arbor/packs/p/validator/bench_quick.sh"}, hw="mi325x")
    u = _units(session, tmp_path / "restated")["iter_1"]
    bench, gpu = ARBOR_FORMS[name]
    assert u["identity"] == {
        "gpu": gpu,
        "num_gpus": 1.0,
        "image": DIGEST,
        "model": "org/TestModel",
        "precision": "fp4",
        "tp": 1.0,
        "framework": "vllm",
        "bench": bench,
        "conc": 8.0,
    }
    assert u["run_id"] == f"{name}@{int(T0)}" and sorted(u["provenance"]["extra"]) == sorted(
        before["provenance"]["extra"]
    ), "no key is added: absent, not null"


def test_an_identity_without_its_kind_reads_by_its_two_anchors(session, tmp_path):
    """agentx:mi355x:vllm:… (no kind): read by position from the start, every field was one place off (bench
    mi355x, gpu vllm). The config's framework as the third field and c<concurrency> after the fifth show the form."""
    _restate(session, "agentx:mi355x:vllm:fp4:testmodel:c8:tp1:tput", {"server_env": {"DURATION": "600"}}, hw=None)
    u = _units(session, tmp_path)["iter_1"]
    assert (u["identity"]["bench"], u["identity"]["gpu"], u["identity"]["precision"]) == ("agentx", "mi355x", "fp4")
    assert u["run_id"] == f"agentx:mi355x:vllm:fp4:testmodel:c8:tp1:tput@{int(T0)}", "the run id is not rewritten"


@pytest.mark.parametrize(
    "name",
    [
        "abtool:testmodel:c8_point:run-0001",  # a runner's own run name: by position bench = the model
        "tool:testmodel:vllm:run-0001",  # the framework third, and no c<concurrency>: not the form
        "agentx:mi355x:vllm:fp4:testmodel:c16:tp1",  # c16 is not the config's concurrency (8)
        "agentx:mi355x:VLLM:fp4:testmodel:c8:tp1",  # the framework compared exactly
        "agentx:mi355x:vllm:c8",  # c<N> as the fourth field does not count
        "tool:testmodel:vllm:run-0001:c8",  # a tool's name, the framework third, c<N> right after: not read
    ],
)
def test_a_string_of_no_known_form_gives_no_field(session, tmp_path, name):
    _restate(session, name)
    u = _units(session, tmp_path)["iter_1"]
    assert u["identity"]["bench"] is None and u["identity"]["gpu"] == "mi355x", "gpu: the bench summary's hw"
    assert u["run_id"] == f"{name}@{int(T0)}" and "identity_stated" not in u["provenance"]["extra"]


def test_an_uploader_states_what_no_source_holds_and_the_record_says_so(session, tmp_path):
    _restate(session, "abtool:testmodel:c8_point:run-0001", hw=None)
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"]), stated={"bench": "agentx", "gpu": "mi355x"})
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    assert (u["identity"]["bench"], u["identity"]["gpu"]) == ("agentx", "mi355x")
    assert u["provenance"]["extra"]["identity_stated"] == "bench,gpu"


def test_a_stated_gpu_is_stored_as_every_other_source_of_it_is_and_a_blank_one_is_none(session, tmp_path):
    """--gpu ' MI355X ' is stored mi355x, as a config's gpu_type MI355X is; a stated bench is stripped, and one of
    spaces is no value (a record is never replaced: a spelling stays)."""
    _restate(session, "abtool:testmodel:c8_point:run-0001", hw=None)
    doc = export(
        session, tmp_path / "out", Sources([tmp_path / "packs"]), stated={"bench": " agentx ", "gpu": " MI355X "}
    )
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    assert (u["identity"]["bench"], u["identity"]["gpu"]) == ("agentx", "mi355x")
    doc = export(session, tmp_path / "out2", Sources([tmp_path / "packs"]), stated={"bench": " ", "gpu": "mi355x"})
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    assert u["identity"]["bench"] is None and u["provenance"]["extra"]["identity_stated"] == "gpu"


def test_a_stated_value_never_replaces_one_a_source_holds(session, tmp_path):
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"]), stated={"bench": "other", "gpu": "mi300x"})
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    assert (u["identity"]["bench"], u["identity"]["gpu"]) == ("agentx", "mi355x")
    assert "identity_stated" not in u["provenance"]["extra"]


def test_the_summary_shows_the_stated_values_and_a_missing_bench_with_the_script_s_name_as_a_hint(session, tmp_path):
    _restate(
        session, "abtool:testmodel:c8_point:run-0001", {"bench_script": "/arbor/packs/agentx/validator/bench_agentx.sh"}
    )
    said = kb.run(session, tmp_path / "out", kb.Sources([tmp_path / "packs"]), dry_run=True)
    assert "--bench" in said["bench_missing"] and "suggests `agentx`" in said["bench_missing"]
    assert "stated" not in said
    said = kb.run(
        session, tmp_path / "out2", kb.Sources([tmp_path / "packs"]), dry_run=True, stated={"bench": "agentx"}
    )
    assert said["stated"] == {"bench": {"value": "agentx", "records": 3}} and "bench_missing" not in said


def test_a_session_whose_sources_hold_bench_and_gpu_has_no_identity_lines_in_its_summary(session, tmp_path):
    said = kb.run(session, tmp_path / "out", kb.Sources([tmp_path / "packs"]), dry_run=True)
    assert "stated" not in said and "bench_missing" not in said


@NEEDS_COPY
def test_a_record_without_bench_or_gpu_is_not_collected_and_the_mapping_says_why(session, tmp_path):
    _restate(session, "my-own-run-7", hw=None)
    summary = kb.run(session, tmp_path / "out", kb.Sources([tmp_path / "packs"]), dry_run=True)
    assert summary["collect"]["status"] == "dry_run", summary["collect"]
    receipt = json.loads((tmp_path / "out" / kb.RECEIPT).read_text())
    assert receipt["counts"]["collected"] == 0 and receipt["counts"]["errors"] == 0
    why = {s["unit_id"].split("/")[-1]: s for s in receipt["skipped"]}
    assert sorted(why) == ["iter_1", "iter_2", "iter_3"]
    assert "bench and gpu" in json.dumps(why["iter_1"]) and "--bench" in json.dumps(why["iter_1"])


def test_the_manual_command_takes_bench_and_gpu_and_the_export_marks_them(session, tmp_path, monkeypatch, capsys):
    _restate(session, "abtool:testmodel:c8_point:run-0001", hw=None)
    monkeypatch.delenv("HYPERLOOM_KB_URL", raising=False)
    assert (
        main(
            [
                "kb",
                "--session",
                str(session),
                "--out",
                str(tmp_path / "out"),
                "--pack-root",
                str(tmp_path / "packs"),
                "--bench",
                "agentx",
                "--gpu",
                "mi355x",
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["stated"]["gpu"] == {"value": "mi355x", "records": 3}
    doc = json.loads((tmp_path / "out" / "arbor-kb-export.json").read_text())
    assert {u["identity"]["bench"] for u in doc["units"]} == {"agentx"}
    assert {u["provenance"]["extra"]["identity_stated"] for u in doc["units"]} == {"bench,gpu"}


@NEEDS_COPY
def test_a_record_with_a_bench_and_no_gpu_is_not_collected_and_the_mapping_says_why(session, tmp_path):
    _restate(session, "abtool:testmodel:c8_point:run-0001", hw=None)
    summary = kb.run(
        session, tmp_path / "out", kb.Sources([tmp_path / "packs"]), dry_run=True, stated={"bench": "agentx"}
    )
    assert summary["collect"]["status"] == "dry_run", summary["collect"]
    receipt = json.loads((tmp_path / "out" / kb.RECEIPT).read_text())
    assert receipt["counts"]["collected"] == 0
    why = {s["unit_id"].split("/")[-1]: s for s in receipt["skipped"]}
    assert "bench and gpu" in json.dumps(why["iter_1"]) and "identity is missing" not in json.dumps(why["iter_1"])


# ---------------------------------------------------------------- a stated precision
def test_an_uploader_states_a_precision_no_source_holds_and_never_one_a_source_holds(session, tmp_path):
    """server_env has no PRECISION and the string is of no known form: --precision fills it, marked; with PRECISION
    in server_env (the fixture's fp4) a stated one is not taken."""
    _restate(session, "abtool:testmodel:c8_point:run-0001", {"server_env": {"DURATION": "600"}})
    doc = export(
        session, tmp_path / "out", Sources([tmp_path / "packs"]), stated={"bench": "agentx", "precision": " fp8 "}
    )
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    assert u["identity"]["precision"] == "fp8" and u["provenance"]["extra"]["identity_stated"] == "bench,precision"
    _restate(session, "abtool:testmodel:c8_point:run-0001", {"server_env": {"PRECISION": "fp4"}})
    doc = export(
        session, tmp_path / "out2", Sources([tmp_path / "packs"]), stated={"bench": "agentx", "precision": "fp8"}
    )
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    assert u["identity"]["precision"] == "fp4" and u["provenance"]["extra"]["identity_stated"] == "bench"


def test_the_manual_command_takes_precision(session, tmp_path, monkeypatch, capsys):
    _restate(session, "abtool:testmodel:c8_point:run-0001", {"server_env": {"DURATION": "600"}}, hw=None)
    monkeypatch.delenv("HYPERLOOM_KB_URL", raising=False)
    assert (
        main(
            [
                "kb",
                "--session",
                str(session),
                "--out",
                str(tmp_path / "out"),
                "--pack-root",
                str(tmp_path / "packs"),
                "--bench",
                "agentx",
                "--gpu",
                "mi355x",
                "--precision",
                "fp8",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["stated"]["precision"] == {"value": "fp8", "records": 3}


@NEEDS_COPY
def test_a_session_with_no_precision_anywhere_is_collected_once_all_three_are_stated(session, tmp_path):
    """A string of no known form and no server_env.PRECISION: with bench and gpu stated alone nothing is collected,
    and the mapping's reason names precision among what may be stated; with precision stated too, the final records
    are."""
    _restate(session, "serve:agentx:mi355x:sglang:fp4:testmodel:c8", {"server_env": {"DURATION": "600"}}, hw=None)
    kb.run(
        session,
        tmp_path / "out",
        kb.Sources([tmp_path / "packs"]),
        dry_run=True,
        stated={"bench": "agentx", "gpu": "mi355x"},
    )
    receipt = json.loads((tmp_path / "out" / kb.RECEIPT).read_text())
    assert receipt["counts"]["collected"] == 0 and "--precision" in json.dumps(receipt["skipped"])
    kb.run(
        session,
        tmp_path / "out2",
        kb.Sources([tmp_path / "packs"]),
        dry_run=True,
        stated={"bench": "agentx", "gpu": "mi355x", "precision": "fp4"},
    )
    receipt = json.loads((tmp_path / "out2" / kb.RECEIPT).read_text())
    assert receipt["counts"]["collected"] == 2 and receipt["counts"]["errors"] == 0, receipt.get("skipped")


# ---------------------------------------------------------------- transcripts: usage, model, a screen's false alarm
def _rows(response_id: str, model: str, usage: dict, blocks: int) -> list[dict]:
    """One assistant response as Claude Code writes it: a row per content block, each with the response's id, model
    and usage (made-up values)."""
    return [
        {
            "type": "assistant",
            "message": {
                "id": response_id,
                "model": model,
                "role": "assistant",
                "usage": usage,
                "content": [{"type": "text", "text": f"block {i}"}],
            },
        }
        for i in range(blocks)
    ]


def test_a_response_written_as_several_rows_counts_its_usage_once(session, tmp_path):
    u1 = {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 2, "cache_read_input_tokens": 100}
    u2 = {"input_tokens": 1, "output_tokens": 7, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 50}
    rows = _rows("msg_a", "m1", u1, 3) + _rows("msg_b", "m1", u2, 2)
    _with_transcript(session, tmp_path, "".join(json.dumps(r) + "\n" for r in rows))
    extra = _units(session, tmp_path)["iter_1"]["provenance"]["extra"]
    assert (extra["claude_usage_input"], extra["claude_usage_output"]) == (11.0, 12.0)
    assert (extra["claude_usage_cache_creation"], extra["claude_usage_cache_read"]) == (2.0, 150.0)


def test_a_response_counts_once_over_all_the_iteration_s_files_with_the_largest_value_of_each_count(session, tmp_path):
    """A response is (message.id, requestId). Its rows may carry a smaller count than its last (a streamed first
    block: output 8 where the response wrote 10,347), and a sub-agent's file may repeat it with such a count: the
    largest value of each count is the response's (made-up values)."""
    small = {"input_tokens": 3, "output_tokens": 8, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 40}
    whole = {
        "input_tokens": 3,
        "output_tokens": 10_347,
        "cache_creation_input_tokens": 5,
        "cache_read_input_tokens": 40,
    }
    other = {"input_tokens": 1, "output_tokens": 2, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    rows = [{**r, "requestId": "req_1"} for r in _rows("msg_a", "m1", small, 1) + _rows("msg_a", "m1", whole, 2)]
    rows += [{**r, "requestId": rid} for rid in ("req_2", "req_3") for r in _rows("msg_b", "m1", other, 1)]
    transcript = _with_transcript(session, tmp_path, "".join(json.dumps(r) + "\n" for r in rows))
    (transcript.with_suffix("") / "subagents").mkdir(parents=True)
    copy = [{**r, "requestId": "req_1"} for r in _rows("msg_a", "m1", small, 1)]
    (transcript.with_suffix("") / "subagents" / "a1.jsonl").write_text(json.dumps(copy[0]) + "\n")
    extra = _units(session, tmp_path)["iter_1"]["provenance"]["extra"]
    assert (extra["claude_usage_input"], extra["claude_usage_output"]) == (5.0, 10_351.0)
    assert (extra["claude_usage_cache_creation"], extra["claude_usage_cache_read"]) == (5.0, 40.0)


def test_the_gate_row_s_agent_model_stays_when_no_transcript_is_readable(session, tmp_path):
    doc = json.loads((session / "session.json").read_text())
    for row in doc["lessons"]:
        if row["iteration"] == 1:
            row["provenance"] = {"agent_model": "model-of-the-row"}
    (session / "session.json").write_text(json.dumps(doc))
    assert _units(session, tmp_path)["iter_1"]["provenance"]["extra"]["agent_model"] == "model-of-the-row"


def test_the_gate_row_s_agent_model_wins_over_the_transcripts_model(session, tmp_path):
    """The gate row's model carries what only it knows (a context setting, ``[1m]``); the transcripts' model is read
    only when the row has none (made-up names)."""
    doc = json.loads((session / "session.json").read_text())
    for row in doc["lessons"]:
        if row["iteration"] == 1:
            row["provenance"] = {"agent_model": "model-of-the-row[1m]"}
    (session / "session.json").write_text(json.dumps(doc))
    u = {"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    _with_transcript(session, tmp_path, json.dumps(_rows("msg_a", "model-of-the-row", u, 1)[0]) + "\n")
    extra = _units(session, tmp_path)["iter_1"]["provenance"]["extra"]
    assert extra["agent_model"] == "model-of-the-row[1m]" and extra["claude_usage_input"] == 1.0


def test_the_transcript_model_is_the_responses_model_not_a_synthetic_row_s(session, tmp_path):
    u = {"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    rows = _rows("msg_a", "m1", u, 2) + _rows("msg_b", "m1", u, 1) + _rows("msg_c", "<synthetic>", u, 1)
    _with_transcript(session, tmp_path, "".join(json.dumps(r) + "\n" for r in rows))
    assert _units(session, tmp_path)["iter_1"]["provenance"]["extra"]["agent_model"] == "m1"


@NEEDS_COPY
def test_a_transcript_the_kb_client_s_screen_refuses_is_left_out_and_the_record_is_collected(session, tmp_path):
    """A tool's help text in a transcript (a made-up line in the shape of one, built from two parts so that this
    file holds no such line) trips the KB client's bearer-token format on raw logs, which skips the whole record.
    Arbor's own screen runs the client's test first and leaves that file out instead, as it does for its own
    findings."""
    help_text = "  --hf-token [HF_TOKEN]   The token to use as HTTP " + "bearer" + " authorization for remote files."
    help_line = {
        "type": "user",
        "message": {"role": "user", "content": [{"type": "tool_result", "content": help_text}]},
    }
    _with_transcript(session, tmp_path, json.dumps(help_line) + "\n")
    summary = kb.run(session, tmp_path / "out", kb.Sources([tmp_path / "packs"]), dry_run=True)
    receipt = json.loads((tmp_path / "out" / kb.RECEIPT).read_text())
    assert receipt["counts"]["collected"] == 2 and receipt["counts"]["errors"] == 0, receipt.get("skipped")
    manifest = json.loads((tmp_path / "out" / "files" / "iter_1" / "arbor-iteration.json").read_text())
    assert [o["path"] for o in manifest["omitted"]] == ["claude/w1.jsonl"]
    assert any("claude/w1.jsonl left out" in w for w in summary["warnings"])


def _named_elsewhere(session: Path, tmp_path: Path) -> Path:
    """The trace names the worker's transcript on a disk this host does not have (a campaign node's); a copy, with a
    sub-agent's transcript, sits in an unpacked archive here. The archive root is returned."""
    elsewhere = Path("/nonexistent-node-disk/runs/r1/.claude/projects/p")
    meta_path = session / "reports" / "trace" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["claude_sessions"] = [
        {"session_id": "w1", "transcript_path": str(elsewhere / "w1.jsonl"), "first_seen": _iso(T0 + 120)}
    ]
    meta_path.write_text(json.dumps(meta))
    archive = tmp_path / "archive" / "projects" / "p"
    (archive / "w1" / "subagents").mkdir(parents=True)
    u = {"input_tokens": 4, "output_tokens": 2, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    (archive / "w1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows("msg_a", "m1", u, 2)))
    (archive / "w1" / "subagents" / "a1.jsonl").write_text(json.dumps(_rows("msg_s", "m2", u, 1)[0]) + "\n")
    return tmp_path / "archive" / "projects"


def test_a_transcript_root_reads_a_transcript_named_on_another_disk_and_the_record_says_so(session, tmp_path):
    archive = _named_elsewhere(session, tmp_path)
    root = (Path("/nonexistent-node-disk/runs/r1/.claude/projects"), archive)
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"], transcript_roots=[root]))
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    assert u["provenance"]["extra"]["transcripts_mapped"] == 2.0
    assert u["provenance"]["extra"]["agent_model"] == "m1" and u["provenance"]["extra"]["claude_usage_input"] == 8.0
    manifest = json.loads((tmp_path / "out" / "files" / "iter_1" / "arbor-iteration.json").read_text())
    by_path = {f["path"]: f for f in manifest["files"]}
    assert by_path["claude/w1.jsonl"]["mapped"] is True and by_path["claude/w1/subagents/a1.jsonl"]["mapped"] is True
    meta = json.loads((session / "reports" / "trace" / "meta.json").read_text())
    assert meta["claude_sessions"][0]["transcript_path"].startswith("/nonexistent-node-disk/"), "nothing edited"


def test_without_a_transcript_root_such_a_transcript_is_not_read_and_no_key_is_written(session, tmp_path):
    _named_elsewhere(session, tmp_path)
    u = _units(session, tmp_path)["iter_1"]
    assert (
        "transcripts_mapped" not in u["provenance"]["extra"] and u["provenance"]["extra"]["claude_usage_input"] is None
    )


def test_the_manual_command_takes_a_transcript_root(session, tmp_path, monkeypatch, capsys):
    archive = _named_elsewhere(session, tmp_path)
    monkeypatch.delenv("HYPERLOOM_KB_URL", raising=False)
    assert (
        main(
            [
                "kb",
                "--session",
                str(session),
                "--out",
                str(tmp_path / "out"),
                "--pack-root",
                str(tmp_path / "packs"),
                "--transcript-root",
                f"/nonexistent-node-disk/runs/r1/.claude/projects={archive}",
            ]
        )
        == 0
    )
    doc = json.loads((tmp_path / "out" / "arbor-kb-export.json").read_text())
    assert {u["unit_id"].split("/")[-1]: u for u in doc["units"]}["iter_1"]["provenance"]["extra"][
        "transcripts_mapped"
    ] == 2.0


def test_a_bench_output_that_names_it_total_throughput_gives_total_throughput_per_gpu(session, tmp_path):
    """Arbor's objective table (arbor/objective.py KNOWN) holds total_throughput as tok/s/GPU; a launch set's
    validator may write it under that name only (made-up readings)."""
    (session / "iter_1" / "bench_output.json").write_text(json.dumps({"total_throughput": 110.0}))
    outcome = _units(session, tmp_path)["iter_1"]["outcome"]
    assert outcome["total_throughput_per_gpu"] == 110.0 and outcome["delta_pct"] == 10.0


def test_an_aggregate_under_agentic_run_is_read_and_linked_with_its_folder(session, tmp_path):
    it1 = session / "iter_1"
    doc = json.loads((it1 / "agg_test.json").read_text())
    doc["request_metrics"] = {"latency": {"ttft": {"p50": 0.25}}}
    (it1 / "agentic_run").mkdir()
    (it1 / "agentic_run" / "agg_test.json").write_text(json.dumps(doc))
    (it1 / "agg_test.json").unlink()
    u = _units(session, tmp_path)["iter_1"]
    extra = u["provenance"]["extra"]
    assert (extra["dataset"], extra["scenario"]) == ("org/traces", "agentic-coding")
    assert u["outcome"]["p50_ttft_s"] == 0.25
    manifest = json.loads((tmp_path / "out" / "files" / "iter_1" / "arbor-iteration.json").read_text())
    assert "iter_1/agentic_run/agg_test.json" in [f["path"] for f in manifest["files"]]


def test_a_transcript_root_without_from_finds_the_named_file_by_its_name_anywhere_below_it(session, tmp_path):
    """``--transcript-root DIR``: a copy whose layout is not the recorded one (an unpacked archive of the session's
    transcripts) is found by the file name the trace gives, with its sub-agents' folder beside it."""
    archive = _named_elsewhere(session, tmp_path)
    moved = tmp_path / "unpacked" / "traces" / "x"
    moved.parent.mkdir(parents=True)
    (archive / "p").rename(moved)
    (tmp_path / "unpacked" / "not-named.jsonl").write_text("{}\n")
    doc = export(
        session, tmp_path / "out", Sources([tmp_path / "packs"], transcript_roots=[(None, tmp_path / "unpacked")])
    )
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    assert u["provenance"]["extra"]["transcripts_mapped"] == 2.0 and u["provenance"]["extra"]["agent_model"] == "m1"
    manifest = json.loads((tmp_path / "out" / "files" / "iter_1" / "arbor-iteration.json").read_text())
    assert sorted(f["path"] for f in manifest["files"] if f.get("mapped")) == [
        "claude/w1.jsonl",
        "claude/w1/subagents/a1.jsonl",
    ]
    assert all("not-named" not in f["path"] for f in manifest["files"])


def test_two_files_of_the_named_name_below_a_root_are_no_tie_and_neither_is_taken(session, tmp_path):
    archive = _named_elsewhere(session, tmp_path)
    (archive / "q").mkdir()
    (archive / "q" / "w1.jsonl").write_text((archive / "p" / "w1.jsonl").read_text())
    doc = export(session, tmp_path / "out", Sources([tmp_path / "packs"], transcript_roots=[(None, archive)]))
    u = {x["unit_id"].split("/")[-1]: x for x in doc["units"]}["iter_1"]
    assert (
        "transcripts_mapped" not in u["provenance"]["extra"] and u["provenance"]["extra"]["claude_usage_input"] is None
    )


def test_the_manual_command_takes_a_transcript_root_without_from(session, tmp_path, monkeypatch, capsys):
    archive = _named_elsewhere(session, tmp_path)
    monkeypatch.delenv("HYPERLOOM_KB_URL", raising=False)
    assert (
        main(
            [
                "kb",
                "--session",
                str(session),
                "--out",
                str(tmp_path / "out"),
                "--pack-root",
                str(tmp_path / "packs"),
                "--transcript-root",
                str(archive),
            ]
        )
        == 0
    )
    doc = json.loads((tmp_path / "out" / "arbor-kb-export.json").read_text())
    assert {u["unit_id"].split("/")[-1]: u for u in doc["units"]}["iter_1"]["provenance"]["extra"][
        "transcripts_mapped"
    ] == 2.0


def test_the_bench_hash_is_the_pinned_digest_of_the_script_the_config_names(session, tmp_path):
    """A pack's bench need not be named bench.sh: the config's bench_script names the one the campaign ran."""
    doc = json.loads((session / "session.json").read_text())
    doc["validator_digests"] = {
        "/arbor/packs/p/validator/bench_agentx.sh": "1" * 64,
        "/arbor/packs/p/validator/correctness.sh": "2" * 64,
    }
    (session / "session.json").write_text(json.dumps(doc))
    meta_path = session / "reports" / "trace" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["config"]["bench_script"] = "/workspace/arbor/packs/p/validator/bench_agentx.sh"
    meta_path.write_text(json.dumps(meta))
    assert _units(session, tmp_path)["iter_1"]["provenance"]["extra"]["bench_sha256"] == "1" * 64


def test_the_bench_hash_of_a_pack_with_a_bench_sh_and_no_bench_script_is_as_before(session, tmp_path):
    extra = _units(session, tmp_path)["iter_1"]["provenance"]["extra"]
    digests = json.loads((session / "session.json").read_text())["validator_digests"]
    assert extra["bench_sha256"] == next(v for k, v in digests.items() if k.endswith("/validator/bench.sh"))


def test_a_root_given_to_a_second_export_into_the_same_out_links_the_transcripts_the_first_missed(session, tmp_path):
    """A final iteration's transcript list is kept by its first export and reused by every later one into the same
    --out. One made without the root (no transcript linked) must not hide the ones a root now finds."""
    archive = _named_elsewhere(session, tmp_path)
    first = export(session, tmp_path / "out", Sources([tmp_path / "packs"]))
    assert (
        "transcripts_mapped"
        not in {u["unit_id"].split("/")[-1]: u for u in first["units"]}["iter_1"]["provenance"]["extra"]
    )
    again = export(session, tmp_path / "out", Sources([tmp_path / "packs"], transcript_roots=[(None, archive)]))
    u = {x["unit_id"].split("/")[-1]: x for x in again["units"]}["iter_1"]
    assert u["provenance"]["extra"]["transcripts_mapped"] == 2.0 and u["provenance"]["extra"]["agent_model"] == "m1"


def test_a_later_export_that_finds_fewer_transcripts_keeps_the_final_list(session, tmp_path):
    """The other way round the list stays as it is: an export without the root, after one with it, links the copies
    the first one kept (a final record does not change)."""
    archive = _named_elsewhere(session, tmp_path)
    export(session, tmp_path / "out", Sources([tmp_path / "packs"], transcript_roots=[(None, archive)]))
    later = export(session, tmp_path / "out", Sources([tmp_path / "packs"]))
    u = {x["unit_id"].split("/")[-1]: x for x in later["units"]}["iter_1"]
    assert (
        u["provenance"]["extra"]["transcripts_mapped"] == 2.0 and u["provenance"]["extra"]["claude_usage_input"] == 8.0
    )
