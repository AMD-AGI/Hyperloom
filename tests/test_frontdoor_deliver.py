# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The deliverables: a finished session in, the files Hyperloom 1.x's readers look for out.

The session here is made by hand in the shape the engine leaves one: its rows hold every value as text, its benches
write the throughput for each GPU and for the whole server, and the launch it ended on is in
``workspace_config.json``. The figures are invented.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom import cli
from hyperloom.frontdoor import deliver, session

ROOT = Path(__file__).resolve().parent.parent
ONE_X_SCHEMA = ROOT / "hyperloom-1.0" / "src" / "hyperloom" / "inference_optimizer" / "breakdown" / "schema.py"


def _bench(per_gpu: float, gpus: int) -> dict:
    return {
        "output_throughput": per_gpu, "output_throughput_total": per_gpu * gpus, "median_ttft_s": 0.4,
        "p90_ttft_s": 0.6, "median_tpot_ms": 9.5, "p90_tpot_ms": 9.8, "p90_interactivity": 100.0,
        "num_requests_successful": 40, "duration_s": 50.0, "status": "ok",
    }  # fmt: skip


def _row(iteration: int, decision: str, metric: float, change: str) -> dict:
    """A row as the engine writes one: every value is text."""
    return {
        "iteration": str(iteration), "decision": decision, "metric": str(metric), "change": change, "tier": "config",
        "ts": str(1800000000.0 + 600 * iteration), "started": str(1800000000.0 + 600 * iteration - 300), "wall_s": "300.0",
    }  # fmt: skip


@pytest.fixture
def finished(tmp_path) -> Path:
    return finished_session(tmp_path)


def finished_session(tmp_path) -> Path:
    """A session of a campaign at TP2 that kept two changes of five benched, and ended at its deadline."""
    session_dir = tmp_path / "workspace" / "my-model" / "20270115T000000Z-abcd1234"
    engine = session_dir / "engine"
    for folder in ("root_baseline", "iter_2", "iter_5", "iter_5/accuracy"):
        (engine / folder).mkdir(parents=True)
    manifest = {
        "schema": session.MANIFEST_SCHEMA, "session_id": session_dir.name, "created_utc": "20270115T000000Z",
        "hyperloom_version": "2.0.0.dev0", "model": "/models/my-model", "framework": "vllm", "gpu_type": "mi355x",
        "campaign": {"model": "/models/my-model", "framework": "vllm", "tp": 2, "conc": 8, "isl": 1024, "osl": 512,
                     "max_hours": 1.5, "target_tput": None, "max_model_len": 8192},
        "recorded": {"precision": "fp8", "framework_version": "0.9"}, "noted": [],
        "user_data_path": str(tmp_path / "workspace"),
        "engine": {"root": "/engine", "commit": "0123abcd"}, "starts": [{"utc": "20270115T000000Z", "pid": 4242, "argv": []}],
    }  # fmt: skip
    config = {
        "model_name": "my-model", "server_flags": "--max-num-seqs 256 --block-size 16",
        "server_env": {"A": "1", "HF_TOKEN": "secret-value", "ISL": "1024"},
    }  # fmt: skip
    rows = [
        _row(0, "BASELINE", 1000.0, "baseline measurement"),
        _row(1, "PROBE", 0.0, "m-map — wrote the dossier"),
        {"iteration": "1", "decision": "MAP_ROUND", "change": "map round 1"},
        _row(2, "KEEP", 1100.0, "m-kv — added --kv-cache-dtype fp8"),
        _row(3, "REVERT", 1090.0, "m-attn — another backend"),
        _row(4, "REVERT", 0.0, "m-norm — the server did not start"),
        _row(5, "KEEP", 1200.0, "m-block — set --block-size 32"),
        _row(6, "INVALID", 0.0, "m-other — broke the gate"),
        {"iteration": "6", "decision": "ESCALATE", "change": "forced escalation"},
    ]
    files = {
        session_dir / "manifest.json": manifest,
        session_dir / "engine_config.json": config,
        engine / "exit.json": {"schema": "arbor.exit/1", "reason": "deadline", "outcome": "finished", "iteration": 6,
                               "keeps": 2, "ts": "2027-01-15T01:30:00Z", "arbor": {"version": "0.11.0", "commit": "0123abcd"}},
        engine / "session.json": {"baseline": 1000.0, "best_metric": 1200.0, "metric_name": "output_throughput",
                                  "metric_direction": "max", "iteration": 6, "start_epoch": 1799971200.0, "lessons": rows},
        engine / "root_baseline" / "bench_output.json": _bench(1000.0, 2),
        engine / "iter_2" / "bench_output.json": _bench(1100.0, 2),
        engine / "iter_5" / "bench_output.json": _bench(1200.0, 2),
        engine / "baseline_accuracy.json": {"score": 0.88, "n": 1319},
        engine / "iter_5" / "accuracy" / "accuracy.json": {"score": 0.87, "golden": 0.88},
        engine / "workspace_config.json": {"workspace_config": {
            "server_flags": "--max-num-seqs 256 --block-size 32 --kv-cache-dtype fp8",
            "server_env": {"A": "2", "HF_TOKEN": "secret-value", "ISL": "1024", "NEW": "x y"}}},
    }  # fmt: skip
    for path, document in files.items():
        path.write_text(json.dumps(document))
    (engine / "landed.patch").write_text("diff --git a/x b/x\n")
    return session_dir


def _one_x_keys(name: str) -> set[str]:
    """The fields 1.x's schema declares for one of its typed blocks, read from its source."""
    import ast

    for node in ast.parse(ONE_X_SCHEMA.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return {item.target.id for item in node.body if isinstance(item, ast.AnnAssign)}
    raise AssertionError(f"1.x's schema has no {name}")


def test_the_breakdown_has_1x_s_envelope_and_only_fields_1x_s_schema_declares(finished):
    deliver.write(finished)
    document = json.loads((finished / "session_breakdown.json").read_text())
    assert document["schema_version"] == "hyperloom.session_breakdown.v6.1"
    assert set(document) <= _one_x_keys("SessionBreakdown")
    for block, name in (
        (document["metadata"], "V6Metadata"), (document["metadata"]["session"], "V6MetadataSession"),
        (document["metadata"]["task_config"], "V6TaskConfig"), (document["metadata"]["versions"], "V6MetadataVersions"),
        (document["outcome"], "V6Outcome"), (document["outcome"]["variants"], "V6OutcomeVariants"),
        (document["outcome"]["validation"], "V6OutcomeValidation"), (document["close"], "V6Close"),
        (document["close"]["final_recipe"], "V6FinalRecipe"), *((event, "V6TimelineEvent") for event in document["timeline"]),
    ):  # fmt: skip
        assert set(block) <= _one_x_keys(name), f"{name}: {sorted(set(block) - _one_x_keys(name))}"
    assert document["outcome"]["status"] in ("completed", "failed", "aborted")
    assert document["close"]["status"] in ("running", "succeeded", "failed", "degraded")


def test_the_outcome_is_the_whole_server_s_throughput_and_the_last_kept_change_s_reading(finished):
    deliver.write(finished)
    outcome = json.loads((finished / "session_breakdown.json").read_text())["outcome"]
    assert (outcome["stop_reason"], outcome["status"], outcome["stage_reached"]) == (
        "deadline",
        "completed",
        "optimize",
    )
    assert outcome["baseline"]["output_throughput"] == 2000.0 and outcome["baseline"]["accuracy"] == 0.88
    assert outcome["baseline"]["measured"]["output_throughput_per_gpu"] == 1000.0
    final = outcome["final"]
    assert (final["output_throughput"], final["accuracy"], final["gain_pct"]) == (2400.0, 0.87, 20.0)
    assert final["action_path"] == ["m-kv", "m-block"]
    # What the mean latencies would be was not measured: null, never 0.
    assert final["ttft_mean_ms"] is None and final["e2el_mean_ms"] is None
    assert (
        outcome["validation"]["validated_total_gain_pct"] is None
        and outcome["validation"]["chain_total_gain_pct"] == 20.0
    )
    assert outcome["variants"] == {
        "bench_runs": 5,
        "distinct": 5,
        "kept": 2,
        "reverted": 1,
        "failed": 2,
        "keep_rate_pct": 40.0,
    }


def test_the_kept_launch_is_told_apart_from_the_one_the_campaign_started_from(finished):
    deliver.write(finished)
    document = json.loads((finished / "session_breakdown.json").read_text())
    final = document["outcome"]["final"]
    assert final["extra_server_args"] == "--block-size 32 --kv-cache-dtype fp8"
    assert final["extra_envs"] == {"A": "2", "NEW": "x y"}
    assert document["close"]["final_recipe"]["throughput"] == 2400.0
    task = document["metadata"]["task_config"]
    assert task["launch_server_args"] == "--max-num-seqs 256 --block-size 16"
    assert (task["model_name"], task["framework_name"], task["tp"], task["conc"], task["precision"]) == (
        "my-model",
        "vllm",
        2,
        8,
        "fp8",
    )


def test_the_base_launch_s_source_is_reported_without_what_a_url_can_carry_of_a_credential(finished):
    deliver.write(finished)
    assert "base_launch" not in json.loads((finished / "session_breakdown.json").read_text())["metadata"]
    (finished / "base_launch.json").write_text(json.dumps({
        "schema": "hyperloom-base-launch/1", "args": ["--x"], "topology": {"tp": 2, "ep": 1}, "image": {"run": None},
        "source": {"kind": "user_file", "path": "https://user:pw@example.com/launch.sh?sig=abc#frag", "repo": None, "commit": "c0ffee"},
    }))  # fmt: skip
    deliver.write(finished)
    document = json.loads((finished / "session_breakdown.json").read_text())
    assert document["metadata"]["base_launch"] == {
        "source": {"kind": "user_file", "path": "https://example.com/launch.sh", "repo": None, "commit": "c0ffee"},
        "image": {"run": None},
        "topology": {"tp": 2, "ep": 1},
    }
    assert "args" not in document["metadata"]["base_launch"]


def test_the_final_figure_names_the_launch_that_serves_it_again(finished):
    deliver.write(finished)
    final = json.loads((finished / "session_breakdown.json").read_text())["outcome"]["final"]
    assert final["invocation"] == {
        "framework_args": "--max-num-seqs 256 --block-size 32 --kv-cache-dtype fp8",
        "framework_args_source": "kept_launch",
        "workspace": None,
    }


def test_a_suite_round_s_own_record_gives_the_mean_latencies_1x_published(finished):
    """With the bench of record, each measurement leaves the front door's ``bench.json``: its figures are used, and
    of several replays the mean, as the engine books them."""
    for folder, runs in (("root_baseline", ("",)), ("iter_5", ("run1", "run2"))):
        for index, run in enumerate(runs):
            out = finished / "engine" / folder / "host_bench" / run
            out.mkdir(parents=True)
            (out / "bench.json").write_text(json.dumps({
                "status": "ok", "source": "inference_suite", "output_throughput": 1000.0 + 300 * (folder == "iter_5") + 100 * index,
                "output_throughput_total": 2000.0 + 600 * (folder == "iter_5") + 200 * index, "ttft_mean_ms": 400.0 + 20 * index,
                "e2el_mean_ms": 9000.0, "tpot_p90_ms": 10.0,
            }))  # fmt: skip
    (finished / "engine" / "iter_5" / "host_bench" / "failed").mkdir()
    (finished / "engine" / "iter_5" / "host_bench" / "failed" / "bench.json").write_text(
        json.dumps({"status": "failed: no"})
    )
    deliver.write(finished)
    outcome = json.loads((finished / "session_breakdown.json").read_text())["outcome"]
    assert (outcome["baseline"]["output_throughput"], outcome["baseline"]["ttft_mean_ms"]) == (2000.0, 400.0)
    assert (
        outcome["baseline"]["measured"]["by"] == "inference_suite"
        and outcome["baseline"]["measured"]["tpot_p90_ms"] == 10.0
    )
    final = outcome["final"]
    assert (final["output_throughput"], final["ttft_mean_ms"], final["e2el_mean_ms"]) == (2700.0, 410.0, 9000.0)
    assert final["measured"]["output_throughput_per_gpu"] == 1350.0 and final["gain_pct"] == 35.0


def test_the_timeline_has_the_baseline_and_one_event_for_each_iteration(finished):
    deliver.write(finished)
    timeline = json.loads((finished / "session_breakdown.json").read_text())["timeline"]
    assert [(event["id"], event["kind"], event["status"]) for event in timeline] == [
        ("baseline", "baseline", "succeeded"), ("iter-1", "probe", "succeeded"), ("iter-2", "keep", "succeeded"),
        ("iter-3", "revert", "succeeded"), ("iter-4", "revert", "succeeded"), ("iter-5", "keep", "succeeded"),
        ("iter-6", "invalid", "failed"),
    ]  # fmt: skip
    assert (
        timeline[2]["ext"]["output_throughput_per_gpu"] == 1100.0
        and timeline[4]["ext"]["output_throughput_per_gpu"] is None
    )
    assert timeline[2]["start_time"] == "2027-01-15T08:15:00Z" and timeline[2]["end_time"] == "2027-01-15T08:20:00Z"


def test_the_session_s_identity_and_times(finished):
    deliver.write(finished)
    held = json.loads((finished / "session_breakdown.json").read_text())["metadata"]
    assert held["session"]["session_id"] == finished.name and held["session"]["session_dir"] == str(finished)
    assert held["session"]["user_data_path"] == str(finished.parent.parent)
    assert (held["session"]["created_at_utc"], held["session"]["ended_at_utc"]) == (
        "2027-01-15T00:00:00Z",
        "2027-01-15T01:30:00Z",
    )
    assert (held["session"]["max_minutes"], held["session"]["elapsed_minutes"], held["session"]["pid"]) == (
        90,
        90.0,
        4242,
    )
    assert held["versions"]["tools"]["engine"]["commit"] == "0123abcd" and held["warnings"] == []


def test_no_secret_is_written_anywhere(finished):
    written = deliver.write(finished)
    for path in written:
        assert "secret-value" not in path.read_text(), path
    assert "# export HF_TOKEN=<redacted; supply manually>" in (finished / "current_setting.sh").read_text()


def test_current_setting_is_the_kept_launch_in_1x_s_form(finished):
    deliver.write(finished)
    assert (finished / "current_setting.sh").read_text() == (
        "#!/usr/bin/env bash\n"
        "# Auto-generated by hyperloom — current best launch recipe.\n"
        "export MODEL=/models/my-model\n"
        "export TP=2\n"
        "export GPU_TYPE=mi355x\n"
        "export A=2\n"
        "# export HF_TOKEN=<redacted; supply manually>\n"
        "export NEW='x y'\n"
        "\n"
        "vllm serve $MODEL --max-num-seqs 256 --block-size 32 --kv-cache-dtype fp8\n"
    )


def test_final_json_and_the_report_for_a_person(finished):
    deliver.write(finished)
    final = json.loads((finished / "reports" / "final.json").read_text())
    assert (final["baseline_tput"], final["current_best"]["throughput"], final["current_best"]["gain_pct"]) == (
        2000.0,
        2400.0,
        20.0,
    )
    assert (final["stop_reason"], final["status"], final["optimization_stack_len"], final["iterations"]) == (
        "deadline",
        "completed",
        2,
        6,
    )
    assert final["report_complete"] is True and final["cumulative_gain_validated"] is None
    report = (finished / "reports" / "final.md").read_text()
    assert report.startswith("# my-model on vllm: +20.0%\n")
    assert "It benched 5 changes and kept 2." in report
    assert "| Baseline | 2,000.0 | 0.8800 |" in report and "| The kept launch | 2,400.0 | 0.8700 |" in report
    assert "- Iteration 5: m-block — set --block-size 32" in report
    assert (finished / "patches" / "landed.patch").read_text() == "diff --git a/x b/x\n"


def test_the_lessons_of_a_run_are_its_iterations_in_order(finished):
    record = json.loads((finished / "engine" / "session.json").read_text())
    record["lessons"][3].update(reason="the gate kept it", findings='["m-kv-dispatch", "m-kv-projection"]')
    (finished / "engine" / "session.json").write_text(json.dumps(record))
    lessons = deliver.Records(finished).lessons()
    assert [(row["iteration"], row["decision"]) for row in lessons] == [
        (1, "PROBE"), (2, "KEEP"), (3, "REVERT"), (4, "REVERT"), (5, "KEEP"), (6, "INVALID"),
    ]  # fmt: skip
    assert lessons[1] == {
        "iteration": 2, "decision": "KEEP", "change": "m-kv — added --kv-cache-dtype fp8", "reason": "the gate kept it",
        "findings": ["m-kv-dispatch", "m-kv-projection"], "tier": "config", "output_throughput_per_gpu": 1100.0,
    }  # fmt: skip
    assert lessons[3]["output_throughput_per_gpu"] is None and lessons[0]["findings"] == []


def test_the_directions_of_a_run_are_its_map_with_each_state_and_why(finished):
    assert deliver.Records(finished).directions() == []
    (finished / "engine" / "directions.json").write_text(json.dumps({"version": "2", "directions": [
        {"id": "m-kv", "title": "fp8 KV cache", "kind": "increment", "tier": "config", "status": "done", "why": "kept at iteration 2", "keeps": 1, "rank": 2,
         "ceiling": "+12 % tok/s", "measured": True},
        {"id": "m-async", "title": "Async scheduling", "kind": "increment", "tier": "config", "status": "below_floor", "why": "already the default", "keeps": 0},
        {"id": "m-attn", "title": "Another backend", "kind": "increment", "tier": "config", "status": "open", "why": ""},
        {"title": "no id"},
    ]}))  # fmt: skip
    directions = deliver.Records(finished).directions()
    assert [(d["id"], d["status"], d["why"], d["keeps"]) for d in directions] == [
        ("m-kv", "done", "kept at iteration 2", 1), ("m-async", "below_floor", "already the default", 0), ("m-attn", "open", "", 0),
    ]  # fmt: skip
    assert set(directions[0]) == {
        "id",
        "title",
        "kind",
        "tier",
        "status",
        "why",
        "keeps",
        "ceiling",
        "measured",
        "rank",
    }
    assert (directions[0]["ceiling"], directions[0]["measured"], directions[0]["rank"]) == ("+12 % tok/s", True, 2.0)
    assert (directions[1]["ceiling"], directions[1]["measured"], directions[1]["rank"]) == ("", False, None)
    # The report has the map as a table: the ranked ones first, then the others in the map's order.
    deliver.write(finished)
    report = (finished / "reports" / "final.md").read_text()
    table = report.split("## What the campaign considered")[1].split("## Files")[0]
    rows = [line for line in table.splitlines() if line.startswith("| ") and not line.startswith("| ---")][1:]
    assert rows == [
        "| fp8 KV cache | +12 % tok/s (measured) | done: kept at iteration 2 | 1 |",
        "| Async scheduling | not estimated | below_floor: already the default |  |",
        "| Another backend | not estimated | open |  |",
    ]


def test_an_empty_patch_is_no_deliverable(finished):
    """A campaign whose kept changes are all in the launch leaves an empty patch."""
    (finished / "engine" / "landed.patch").write_text("")
    written = deliver.write(finished)
    assert len(written) == 4 and not (finished / "patches" / "landed.patch").exists()
    assert "landed_patch" not in json.loads((finished / "session_breakdown.json").read_text())["close"]["artifacts"]
    assert "landed.patch" not in (finished / "reports" / "final.md").read_text()


def _with_a_ceiling(finished: Path, peak: float = 10000.0) -> None:
    """Give the session's manifest a roofline ceiling of ``peak`` tok/s, as a new session records one."""
    manifest = json.loads((finished / "manifest.json").read_text())
    manifest["roofline"] = {
        "available": True, "throughput_unit": "tok/s", "theoretical_peak_tok_per_sec": peak,
        "roofline_mem_ceiling_tok_per_sec": peak * 1.5, "roofline_cmp_ceiling_tok_per_sec": peak * 4,
        "roofline_bound_kind": "memory",
        "roofline_provenance": {"formula": "perfmodel", "launch_quantization": "", "launch_dtype": "", "runtime_tp": 2},
    }  # fmt: skip
    (finished / "manifest.json").write_text(json.dumps(manifest))


def test_the_reports_show_the_session_against_its_roofline_ceiling(finished):
    """1.x's roofline in the three reports, from the ceiling the session recorded and its own throughputs."""
    _with_a_ceiling(finished)
    deliver.write(finished)
    final = json.loads((finished / "reports" / "final.json").read_text())
    held = final["roofline_comparison"]
    assert held["mode"] == "before_after" and held["ceilings_comparable"] is True
    # The whole server's throughput at both ends, against one ceiling: 2,000 and 2,400 of 10,000 tok/s.
    assert (held["baseline"]["achieved_tok_per_sec"], held["baseline"]["within_roofline_pct"]) == (2000.0, 20.0)
    assert (held["latest"]["achieved_tok_per_sec"], held["latest"]["within_roofline_pct"]) == (2400.0, 24.0)
    assert held["delta"]["within_roofline_pct"] == 4.0 and held["delta"]["compute_pct"] is None
    assert held["baseline"]["snapshot_id"] == 1 and held["latest"]["snapshot_id"] == 2
    report = (finished / "reports" / "final.md").read_text()
    assert "## Roofline Comparison" in report and "**Roofline ceiling:** 10,000.0 tok/s" in report
    assert "| Achieved output_throughput | 2,000.0 tok/s | 2,400.0 tok/s | — |" in report
    assert "| Within roofline % | 20.0% | 24.0% | +4.0 |" in report
    progress = json.loads((finished / "session_breakdown.json").read_text())["close"]["roofline_progress"]
    assert set(progress) <= _one_x_keys("V6RooflineProgress")
    assert progress["ceiling_tok_per_sec"] == 10000.0 and progress["target_tok_per_sec"] == 7000.0
    assert [(point["label"], point["tput"], point["gain_pct"]) for point in progress["trajectory"]] == [
        ("baseline", 2000.0, 0.0), ("m-kv", 2200.0, 10.0), ("m-block", 2400.0, 20.0),
    ]  # fmt: skip
    assert all(set(point) <= _one_x_keys("V6RooflineTrajectoryPoint") for point in progress["trajectory"])
    assert progress["current_best_pct_of_ceiling"] == 24.0 and progress["cumulative_gain_pct"] == 20.0


def test_a_session_with_no_ceiling_has_no_roofline_section_and_a_progress_with_none(finished):
    deliver.write(finished)  # a session from before the ceiling, or on a card that gave none
    assert "roofline_comparison" not in json.loads((finished / "reports" / "final.json").read_text())
    assert "Roofline" not in (finished / "reports" / "final.md").read_text()
    progress = json.loads((finished / "session_breakdown.json").read_text())["close"]["roofline_progress"]
    assert progress["ceiling_available"] is False and progress["ceiling_tok_per_sec"] is None
    assert progress["baseline_tput"] == 2000.0 and progress["current_best_tput"] == 2400.0


def test_a_campaign_that_kept_nothing_has_one_roofline_snapshot(finished):
    _with_a_ceiling(finished)
    record = json.loads((finished / "engine" / "session.json").read_text())
    record["lessons"] = [row for row in record["lessons"] if row.get("decision") != "KEEP"]
    (finished / "engine" / "session.json").write_text(json.dumps(record))
    deliver.write(finished)
    held = json.loads((finished / "reports" / "final.json").read_text())["roofline_comparison"]
    assert held["mode"] == "single_snapshot" and "delta" not in held
    assert "| Metric | Value |" in (finished / "reports" / "final.md").read_text()


def test_a_campaign_that_kept_nothing_ends_on_its_baseline(finished):
    record = json.loads((finished / "engine" / "session.json").read_text())
    record["lessons"] = [row for row in record["lessons"] if row["decision"] != "KEEP"]
    (finished / "engine" / "session.json").write_text(json.dumps(record))
    (finished / "engine" / "workspace_config.json").unlink()
    deliver.write(finished)
    outcome = json.loads((finished / "session_breakdown.json").read_text())["outcome"]
    assert outcome["final"]["output_throughput"] == 2000.0 and outcome["final"]["gain_pct"] == 0.0
    assert outcome["final"]["extra_server_args"] == "" and outcome["final"]["action_path"] == []
    assert (
        "Nothing: the launch is the one the campaign started from." in (finished / "reports" / "final.md").read_text()
    )
    assert "vllm serve $MODEL --max-num-seqs 256 --block-size 16\n" in (finished / "current_setting.sh").read_text()


def test_a_campaign_that_left_nothing_still_gets_its_files_with_nulls_and_a_word_on_what_is_missing(finished):
    for name in ("exit.json", "session.json", "workspace_config.json", "baseline_accuracy.json", "landed.patch"):
        (finished / "engine" / name).unlink()
    for folder in ("root_baseline", "iter_2", "iter_5"):
        (finished / "engine" / folder / "bench_output.json").unlink()
    written = deliver.write(finished)
    assert len(written) == 4
    document = json.loads((finished / "session_breakdown.json").read_text())
    outcome = document["outcome"]
    assert (outcome["status"], outcome["stop_reason"], outcome["stage_reached"]) == (
        "aborted",
        "no_exit_record",
        "start",
    )
    assert outcome["baseline"]["output_throughput"] is None and outcome["final"]["output_throughput"] is None
    assert outcome["final"]["gain_pct"] is None and outcome["variants"]["keep_rate_pct"] is None
    assert len(document["metadata"]["warnings"]) == 2 and document["close"]["status"] == "failed"
    final = json.loads((finished / "reports" / "final.json").read_text())
    assert final["report_complete"] is False and final["baseline_tput"] is None
    assert "not measured" in (finished / "reports" / "final.md").read_text()


@pytest.mark.parametrize(
    "outcome,status", [("refused", "failed"), ("broken", "failed"), ("paused", "aborted"), ("resumable", "aborted")]
)
def test_the_engine_s_outcome_becomes_1x_s_status(finished, outcome, status):
    record = json.loads((finished / "engine" / "exit.json").read_text())
    record["outcome"] = outcome
    (finished / "engine" / "exit.json").write_text(json.dumps(record))
    deliver.write(finished)
    document = json.loads((finished / "session_breakdown.json").read_text())
    assert document["outcome"]["status"] == status and document["close"]["status"] == "failed"


def test_hyperloom_session_breakdown_writes_them_again(finished, capsys):
    assert cli.main(["session", "breakdown", str(finished)]) == 0
    lines = capsys.readouterr().out.splitlines()
    # The breakdown first and its line, as 1.x prints them; then the other files.
    assert [line for line in lines if line.startswith("Wrote ")] == [
        f"Wrote {finished / name}"
        for name in (
            "session_breakdown.json",
            "reports/final.json",
            "reports/final.md",
            "current_setting.sh",
            "patches/landed.patch",
        )
    ]
    assert lines[1].startswith("session_id=") and len(lines) == 6
    assert cli.main(["session", "breakdown", str(finished / "nowhere")]) == 2
    assert "session-dir does not exist" in capsys.readouterr().err


def test_the_breakdown_command_takes_1x_s_command_line_and_prints_what_1x_prints(
    finished, tmp_path, monkeypatch, capsys
):
    """A 1.x user names the session with --session-dir, or not at all under a launcher that set the variable."""
    assert deliver.main(["--session-dir", str(finished)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"Wrote {finished.resolve() / 'session_breakdown.json'}"
    assert lines[1].startswith(f"session_id={finished.name}  claw_session_id=(none)  stop_reason=")
    assert "  gain_validated=" in lines[1] and "  geak=0  adopted=2  events=" in lines[1] and lines[1].count("  ") == 8
    assert {line.split(" ", 1)[0] for line in lines[2:]} == {"Wrote"}  # then the other files it wrote

    monkeypatch.setenv(deliver.ENV_SESSION, str(finished))
    assert deliver.main([]) == 0 and deliver.main([str(finished)]) == 0  # the variable, and 2.0's bare word
    capsys.readouterr()

    before = (finished / "session_breakdown.json").stat().st_mtime_ns
    assert deliver.main(["--dry-run", "--print"]) == 0  # nothing is written; the line, then the whole document
    out = capsys.readouterr().out
    assert not out.startswith("Wrote") and json.loads(out.split("\n", 1)[1])["schema_version"].startswith(
        "hyperloom.session_breakdown"
    )
    assert (finished / "session_breakdown.json").stat().st_mtime_ns == before

    elsewhere = tmp_path / "out" / "breakdown.json"
    assert deliver.main(["--session-dir", str(finished), "-o", str(elsewhere), "-v"]) == 0
    assert (
        capsys.readouterr().out.splitlines()[0] == f"Wrote {elsewhere}"
        and json.loads(elsewhere.read_text())["timeline"]
    )
    assert (finished / "session_breakdown.json").stat().st_mtime_ns == before  # the session is not touched


def test_the_breakdown_command_s_refusals_are_1x_s(finished, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(deliver.ENV_SESSION, raising=False)
    assert deliver.main(["--session-dir", str(tmp_path / "nowhere")]) == 2
    assert capsys.readouterr().err.strip() == f"ERROR: session-dir does not exist: {(tmp_path / 'nowhere').resolve()}"
    assert deliver.main([]) == 2 and "no session is named" in capsys.readouterr().err
    assert deliver.main(["--session-dir", str(tmp_path)]) == 2 and "holds no session" in capsys.readouterr().err
    assert deliver.main([str(finished), "--session-dir", str(finished)]) == 2
    blocked = tmp_path / "a-file"
    blocked.write_text("")
    assert deliver.main(["--session-dir", str(finished), "-o", str(blocked / "x.json")]) == 1  # a write that failed
    assert capsys.readouterr().err.count("ERROR: ") == 2


def test_the_breakdown_s_host_is_where_the_session_ran_not_where_the_report_is_written(finished):
    """A report written again on another machine (a login node, after the fact) names the session's own host."""
    manifest = json.loads((finished / "manifest.json").read_text())
    manifest["starts"] = [{"utc": "20270115T000000Z", "pid": 1, "host": "node-a", "argv": []},
                          {"utc": "20270115T040000Z", "pid": 2, "host": "node-b", "argv": []}]  # fmt: skip
    (finished / "manifest.json").write_text(json.dumps(manifest))
    deliver.write(finished)
    held = json.loads((finished / "session_breakdown.json").read_text())["metadata"]["session"]
    assert held["host"] == "node-b"  # the last job's
    assert session.start(["--conc", "8"])["host"]  # every start keeps the host it ran on


def test_the_report_says_which_points_of_a_sweep_could_not_be_read_and_why(finished):
    """A campaign whose kept change mends a fault of the launch it began with: the sweep's baseline dies, and the
    table's "not measured" alone would not say so."""
    summary = {
        "schema_version": "2.1", "status": "partial", "concs": [8, 64],
        "baseline": {"points": [
            {"conc": 8, "status": "succeeded", "output_throughput": 2000.0},
            {"conc": 64, "status": "failed", "error": "the server died: EngineCore fatal error in gemm_a16w16 | see the round's log"},
        ]},
        "optimized": {"points": [{"conc": 8, "status": "succeeded"}, {"conc": 64, "status": "succeeded"}]},
        "comparison": [
            {"conc": 8, "baseline_value": 2000.0, "optimized_value": 2400.0, "delta_pct": 20.0},
            {"conc": 64, "baseline_value": None, "optimized_value": 6700.0, "delta_pct": None},
        ],
        "summary": {"metric": "output_throughput", "successful_pairs": 1},
    }  # fmt: skip
    (finished / "reports").mkdir(exist_ok=True)
    (finished / "reports" / "conc_sweep_summary.json").write_text(json.dumps(summary))
    deliver.write(finished)
    report = (finished / "reports" / "final.md").read_text()
    assert "| 64 | not measured | 6,700.0 | not measured |" in report
    assert (
        "The launch the campaign began with could not be read at concurrency 64: the server died: EngineCore fatal "
        "error in gemm_a16w16 / see the round's log." in report
    )
    assert "The launch the campaign kept could not be read" not in report


def test_current_setting_keeps_a_bench_variable_that_the_base_launch_names_itself(finished):
    """ISL, OSL and NUM_GPUS are in the server's environment for the engine's bench, and a delivered launch leaves
    them out. One the session's base launch names is the launch's own, and stays."""
    deliver.write(finished)
    assert "export ISL=" not in (finished / "current_setting.sh").read_text()
    base = finished / "base_launch.json"
    record = json.loads(base.read_text()) if base.is_file() else {}
    record["env"] = {**(record.get("env") or {}), "ISL": "1024"}
    base.write_text(json.dumps(record))
    deliver.write(finished)
    assert "export ISL=1024\n" in (finished / "current_setting.sh").read_text()


def test_the_names_the_front_door_adds_for_the_bench_are_the_ones_the_config_writes():
    from hyperloom.frontdoor import session

    assert session.BENCH_ENV == ("ISL", "OSL", "NUM_GPUS")
