"""Focused coverage for the additive SBD V6 bootstrap fields and stages."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.inference_optimizer.breakdown import exporter
from hyperloom.inference_optimizer.session.sbd_v6 import (
    SCHEMA_VERSION_V6,
    read_timeline_events,
    write_timeline_event_at,
)

pytestmark = pytest.mark.usefixtures("process_environ")


def read_timeline_event(session_dir: Path, event_type: str) -> dict | None:
    matching = [event for event in read_timeline_events(session_dir) if event["type"] == event_type]
    return matching[-1] if matching else None


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_v6_blocks_are_additive_to_the_rest_of_the_document(tmp_path):
    state = {
        "session_id": "session-v6",
        "model_name": "Qwen-Test",
        "model_path": "/models/qwen-test",
        "framework": "sglang",
        "gpu_type": "MI300X",
        "ep": 4,
        "compute_partition": {"mode": "CPX", "partitions": 8},
        "phase": "CLOSE",
        "start_ts": "2026-08-27T01:00:00+00:00",
        "stop_ts": "2026-08-27T02:00:00+00:00",
        "stop_reason": "target_reached",
        "tick": 9,
        "baseline_tput": 100.0,
        "baseline_accuracy": 0.75,
        "current_best": {
            "tput": 125.0,
            "extra_envs": {"SGLANG_USE_AITER": "1"},
            "extra_server_args": "--watchdog-timeout 1800",
        },
        "cumulative_gain_validated": 25.0,
        "operator_extra_env": {"TP": "8"},
        "operator_server_args": "--context-length 11264",
        "model_info": {
            "model_type": "qwen3",
            "num_hidden_layers": 36,
            "attention_type": "GQA",
            "num_experts": None,
        },
    }
    manifest = {
        "session_id": "session-v6",
        "created_at_utc": "2026-08-27T01:00:00+00:00",
        "host": "test-host",
        "code_revision": "abc1234",
        "pid": 42,
        "max_minutes": 180,
        "model_name": "Qwen-Test",
        "model_path": "/models/qwen-test",
        "framework": "sglang",
        "framework_version": "0.5.17",
        "gpu_type": "MI300X",
        "tp": 8,
        "workload": {
            "conc": 64,
            "isl": 1024,
            "osl": 1024,
            "precision": "bf16",
            "max_model_len": 11264,
        },
        "objective": {"kind": "throughput", "value": 120.0},
    }
    _write_json(tmp_path / "state.json", state)
    _write_json(tmp_path / "manifest.json", manifest)

    before = exporter.build(tmp_path)
    write_timeline_event_at(
        tmp_path,
        {
            "type": "install",
            "kind": "install",
            "status": "succeeded",
            "start_time": "2026-08-27T00:58:00+00:00",
            "end_time": "2026-08-27T00:59:00+00:00",
            "ext": {"run_kind": "fresh", "hard_fail_step_id": None, "runtime_snapshot": {}, "steps": []},
        },
    )
    write_timeline_event_at(
        tmp_path,
        {
            "type": "model_gate",
            "kind": "model_gate",
            "status": "succeeded",
            "start_time": "2026-08-27T00:59:00+00:00",
            "end_time": "2026-08-27T01:00:00+00:00",
            "ext": {"run_kind": "fresh", "checks": []},
        },
    )

    after = exporter.build(tmp_path)

    assert after["schema_version"] == SCHEMA_VERSION_V6
    v6_keys = {"exported_at_utc", "metadata", "outcome", "timeline", "close"}
    assert {key: value for key, value in after.items() if key not in v6_keys} == {
        key: value for key, value in before.items() if key not in v6_keys
    }
    # The optimizer's revision is session identity, not a version block entry.
    assert after["metadata"]["session"]["code_revision"] == "abc1234"
    assert after["metadata"]["task_config"]["launch_env"] == {"TP": "8"}
    assert after["metadata"]["task_config"]["ep"] == 4
    assert after["metadata"]["task_config"]["compute_partition"] == {
        "mode": "CPX",
        "partitions": 8,
    }
    assert after["outcome"]["status"] == "completed"
    assert after["outcome"]["stage_reached"] == "close"
    assert "token_usage" not in after["outcome"]
    # Only the durable events.
    assert [event["type"] for event in after["timeline"]] == ["install", "model_gate"]
    # No CLOSE step was ever recorded, so the close-out has no evidence.
    assert after["close"]["status"] == "failed"
    assert after["close"]["steps"] == []
    # ``close`` is a top-level key, never a timeline event.
    assert all(event["type"] != "close" for event in after["timeline"])


def test_the_exported_launch_env_never_carries_a_credential(tmp_path):
    _write_json(
        tmp_path / "state.json",
        {"session_id": "session-v6", "operator_extra_env": {"TP": "8", "OPENAI_API_KEY": "plaintext"}},
    )
    _write_json(tmp_path / "manifest.json", {"session_id": "session-v6"})

    launch_env = exporter.build(tmp_path)["metadata"]["task_config"]["launch_env"]

    assert launch_env == {"TP": "8", "OPENAI_API_KEY": "[REDACTED]"}


def test_the_exported_launch_env_masks_a_generic_custom_headers_env(tmp_path):
    headers = "Authorization: Bearer placeholder-not-a-secret"
    _write_json(
        tmp_path / "state.json",
        {"session_id": "session-v6", "operator_extra_env": {"TP": "8", "SERVICE_CUSTOM_HEADERS": headers}},
    )
    _write_json(tmp_path / "manifest.json", {"session_id": "session-v6"})

    document = exporter.build(tmp_path)

    assert document["metadata"]["task_config"]["launch_env"] == {"TP": "8", "SERVICE_CUSTOM_HEADERS": "[REDACTED]"}
    assert "placeholder-not-a-secret" not in json.dumps(document)


def test_a_re_export_masks_a_credential_a_legacy_fragment_recorded_in_plaintext(tmp_path):
    from hyperloom.inference_optimizer.breakdown.recorder.recorder import recorder_for

    _write_json(
        tmp_path / "state.json",
        {"session_id": "session-v6", "operator_extra_env": {"TP": "8", "OPENAI_API_KEY": "plaintext-test-value"}},
    )
    _write_json(tmp_path / "manifest.json", {"session_id": "session-v6"})
    # A fragment recorded before the recorder masked values: written raw, as the old snapshot did.
    legacy_env = {"TP": "8", "OPENAI_API_KEY": "plaintext-test-value", "HF_TOKEN": "plaintext-test-value"}
    recorder_for(tmp_path, producer="coordinator").record_upsert_singleton(
        "metadata", {"task_config": {"launch_env": legacy_env}}
    )

    launch_env = exporter.build(tmp_path)["metadata"]["task_config"]["launch_env"]

    assert launch_env == {"TP": "8", "OPENAI_API_KEY": "[REDACTED]", "HF_TOKEN": "[REDACTED]"}


def test_an_invalid_v6_event_is_reported_without_disturbing_the_rest(tmp_path):
    before = exporter.build(tmp_path)
    path = tmp_path / "reports" / "sbd_v6" / "timeline" / "000001-install.json"
    path.parent.mkdir(parents=True)
    path.write_text("{invalid", encoding="utf-8")

    after = exporter.build(tmp_path)

    assert after["outcome"] == before["outcome"]
    assert any("timeline.install" in warning for warning in after["metadata"]["warnings"])
    assert after["timeline"] == []


def test_timeline_reads_ignore_flat_files_without_mutating_session(tmp_path):
    _write_json(
        tmp_path / "reports" / "sbd_v6" / "install.json",
        {
            "type": "install",
            "kind": "install",
            "status": "succeeded",
            "start_time": "2026-08-27T01:00:00+00:00",
            "end_time": "2026-08-27T01:01:00+00:00",
            "ext": {"run_kind": "fresh", "steps": []},
        },
    )
    _write_json(
        tmp_path / "reports" / "sbd_v6" / "model_gate.json",
        {
            "type": "model_gate",
            "kind": "model_gate",
            "status": "succeeded",
            "start_time": "2026-08-27T01:02:00+00:00",
            "end_time": "2026-08-27T01:03:00+00:00",
            "ext": {"run_kind": "fresh", "checks": []},
        },
    )

    before = {path.name: path.read_bytes() for path in (tmp_path / "reports" / "sbd_v6").iterdir()}

    assert read_timeline_events(tmp_path) == []
    assert read_timeline_event(tmp_path, "install") is None
    assert not (tmp_path / "reports" / "sbd_v6" / "timeline").exists()
    after = {path.name: path.read_bytes() for path in (tmp_path / "reports" / "sbd_v6").iterdir()}
    assert after == before


def test_timeline_writer_does_not_migrate_flat_files(tmp_path):
    fresh_install = {
        "type": "install",
        "kind": "install",
        "status": "succeeded",
        "start_time": "2026-08-27T01:00:00+00:00",
        "end_time": "2026-08-27T01:01:00+00:00",
        "ext": {"run_kind": "fresh", "steps": []},
    }
    _write_json(tmp_path / "reports" / "sbd_v6" / "install.json", fresh_install)
    _write_json(
        tmp_path / "reports" / "sbd_v6" / "model_gate.json",
        {
            "type": "model_gate",
            "kind": "model_gate",
            "status": "succeeded",
            "start_time": "2026-08-27T01:02:00+00:00",
            "end_time": "2026-08-27T01:03:00+00:00",
            "ext": {"run_kind": "fresh", "checks": []},
        },
    )

    write_timeline_event_at(
        tmp_path,
        {
            "type": "install",
            "kind": "install",
            "status": "succeeded",
            "start_time": "2026-08-27T02:00:00+00:00",
            "end_time": "2026-08-27T02:01:00+00:00",
            "ext": {"run_kind": "resume", "steps": []},
        },
    )

    assert [(event["type"], event["ext"]["run_kind"]) for event in read_timeline_events(tmp_path)] == [
        ("install", "resume")
    ]
    assert (tmp_path / "reports" / "sbd_v6" / "timeline" / "000001-install.json").is_file()
    assert json.loads((tmp_path / "reports" / "sbd_v6" / "install.json").read_text(encoding="utf-8")) == (fresh_install)


@pytest.mark.parametrize(
    ("left_in_state", "stage"),
    [
        ({"roofline_snapshots": [{"snapshot_id": 1}], "last_baseline": {"status": "succeeded"}}, "roofline"),
        ({"last_profile_trace": "/runs/profile/trace.json.gz", "baseline_tput": 100.0}, "profile"),
        ({"roofline_failure_streak": 1, "last_baseline": {"status": "succeeded"}}, "roofline"),
        ({"last_profile_status": "failed", "baseline_tput": 100.0}, "profile"),
        ({"last_baseline": {"status": "failed"}}, "baseline"),
        ({"warm_start_ts": "2026-01-01T00:00:00Z"}, "warm_start"),
        ({}, "install"),
    ],
)
def test_a_prelude_session_with_no_typed_event_names_the_last_stage_that_left_something_in_state(left_in_state, stage):
    """A stage counts by its product or by the record of its failure: a failed roofline's streak, a profile's status."""
    from hyperloom.inference_optimizer.breakdown.collectors.v6 import _stage_reached

    assert _stage_reached({"phase": "PRELUDE", **left_in_state}, "", []) == stage
