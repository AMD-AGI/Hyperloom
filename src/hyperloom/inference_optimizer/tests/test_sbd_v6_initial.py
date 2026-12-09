"""Focused coverage for the additive SBD V6 bootstrap fields and stages."""

from __future__ import annotations

import argparse
import subprocess
import asyncio
import json
import logging
import os
from pathlib import Path

import pytest

from hyperloom.inference_optimizer.breakdown import exporter
from hyperloom.inference_optimizer.breakdown.collectors.v6 import collect_v6_timeline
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


def _gate_args(model: Path, **overrides) -> argparse.Namespace:
    values = {
        "model": str(model),
        "model_display_name": model.name,
        "framework": "sglang",
        "gpu_type": "MI300X",
        "isl": 1024,
        "osl": 1024,
        "allow_mm_text_fallback": True,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _seed_state(session_dir: Path, monkeypatch, model: Path) -> None:
    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(session_dir))
    from hyperloom.orchestrator.state.shared_state import SharedState

    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "reports").mkdir(parents=True, exist_ok=True)
    SharedState(session_id="sbd-v6-test", model_name=model.name, model_path=str(model)).save(session_dir)


def _write_model_config(model: Path, payload: dict) -> None:
    _write_json(model / "config.json", payload)
    (model / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _model_gate_from_breakdown(session_dir: Path) -> dict:
    breakdown = json.loads((session_dir / "session_breakdown.json").read_text(encoding="utf-8"))
    assert breakdown["schema_version"] == SCHEMA_VERSION_V6
    assert breakdown["schema_version"] == "hyperloom.session_breakdown.v6.1"
    assert breakdown["outcome"]["status"] == "failed"
    assert breakdown["outcome"]["stage_reached"] == "model_gate"
    return next(event for event in breakdown["timeline"] if event["type"] == "model_gate")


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


def test_an_install_step_that_reports_no_status_is_recorded_applied():
    from hyperloom.inference_optimizer.cli import install_event

    event = install_event._begin_install_event(
        argparse.Namespace(resume_from=None, no_kernel=True, enable_roofline=False)
    )
    install_event._run_install_step(
        event, step_id="validate_credentials", category="check", action=lambda: None, detail={"exit_code": 0}
    )
    install_event._run_install_step(event, step_id="check_shm_disk", category="check", action=lambda: {"status": ""})

    assert event["ext"]["steps"] == [
        {
            "step_id": "validate_credentials",
            "category": "check",
            "status": "applied",
            "skip_reason": None,
            "detail": {"exit_code": 0},
        },
        {"step_id": "check_shm_disk", "category": "check", "status": "applied", "skip_reason": None},
    ]


def test_install_event_stays_pending_until_session_creation(tmp_path):
    from hyperloom.inference_optimizer.cli import preflight
    from hyperloom.inference_optimizer.cli import install_event

    args = argparse.Namespace(resume_from=None, no_kernel=True, enable_roofline=False)
    event = install_event._begin_install_event(args)
    install_event._run_install_step(
        event,
        step_id="load_dotenv",
        category="normalize",
        action=lambda: {
            "status": "already_present",
            "skip_reason": None,
            "detail": {"vars_loaded": 0, "source": "/repo/.env"},
        },
    )
    install_event._run_install_step(
        event,
        step_id="check_shm_disk",
        category="check",
        action=lambda: {
            "status": "warned",
            "skip_reason": None,
            "detail": {"shm_free_gib": 8.0, "min_gib": 16},
        },
    )
    preflight._finish_install_event(
        event,
        args=args,
        runtime=preflight.PreflightRuntime(
            benchmark_python="python",
            resolved_urls=("", "https://api.openai.com/v1"),
        ),
    )

    assert not (tmp_path / "reports" / "sbd_v6" / "timeline").exists()
    install_event._persist_install_event(args, tmp_path)

    persisted = read_timeline_event(tmp_path, "install")
    assert persisted is not None
    assert persisted["status"] == "degraded"
    assert [step["step_id"] for step in persisted["ext"]["steps"]] == [
        "load_dotenv",
        "check_shm_disk",
    ]
    assert persisted["ext"]["runtime_snapshot"]["provider_mode"] == "openai"


@pytest.mark.parametrize("failure", [SystemExit(2), KeyboardInterrupt()])
def test_expected_preflight_exit_does_not_create_session(tmp_path, monkeypatch, failure):
    import hyperloom.inference_optimizer.cli as optimizer_cli
    from hyperloom.inference_optimizer.cli import install_event
    from hyperloom.inference_optimizer.session.paths import ENV_CURRENT_SESSION_DIR

    workspace = tmp_path / "sessions"
    model = tmp_path / "Qwen-Test"
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)
    monkeypatch.setattr(
        optimizer_cli,
        "clean_stale_aiter_locks",
        lambda: {"dir": "", "deleted": 0, "skipped_fresh": 0, "errors": 0},
    )

    def fail_preflight(args):
        event = install_event._begin_install_event(args)

        def reject_credentials():
            raise failure

        install_event._run_install_step(
            event,
            step_id="validate_credentials",
            category="check",
            action=reject_credentials,
        )

    monkeypatch.setattr(optimizer_cli, "_preflight", fail_preflight)
    args = optimizer_cli._build_parser().parse_args(["optimize", "--model", str(model)])

    with pytest.raises(type(failure)) as exc:
        asyncio.run(optimizer_cli._run_optimize(args))

    if isinstance(failure, SystemExit):
        assert exc.value.code == 2
    assert ENV_CURRENT_SESSION_DIR not in os.environ
    assert not workspace.exists() or not list(workspace.rglob("session_breakdown.json"))


@pytest.mark.parametrize("failure", [SystemExit(2), KeyboardInterrupt()])
def test_expected_resume_preflight_exit_does_not_mutate_session(tmp_path, monkeypatch, failure):
    import hyperloom.inference_optimizer.cli as optimizer_cli
    from hyperloom.inference_optimizer.cli import install_event
    from hyperloom.inference_optimizer.session.paths import ENV_CURRENT_SESSION_DIR

    workspace = tmp_path / "sessions"
    resume_dir = workspace / "Qwen-Test" / "existing-session"
    _write_json(resume_dir / "session_breakdown.json", {"sentinel": "unchanged"})
    before = {
        path.relative_to(resume_dir).as_posix(): path.read_bytes() for path in resume_dir.rglob("*") if path.is_file()
    }
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)
    monkeypatch.setattr(
        optimizer_cli,
        "clean_stale_aiter_locks",
        lambda: {"dir": "", "deleted": 0, "skipped_fresh": 0, "errors": 0},
    )

    def fail_preflight(args):
        event = install_event._begin_install_event(args)

        def reject_environment():
            raise failure

        install_event._run_install_step(
            event,
            step_id="validate_environment",
            category="check",
            action=reject_environment,
        )

    monkeypatch.setattr(optimizer_cli, "_preflight", fail_preflight)
    args = optimizer_cli._build_parser().parse_args(["optimize", "--resume-from", str(resume_dir)])

    with pytest.raises(type(failure)):
        asyncio.run(optimizer_cli._run_optimize(args))

    after = {
        path.relative_to(resume_dir).as_posix(): path.read_bytes() for path in resume_dir.rglob("*") if path.is_file()
    }
    assert after == before
    assert ENV_CURRENT_SESSION_DIR not in os.environ
    assert not list(workspace.rglob("*failed-attempt*"))


def test_unwrapped_preflight_failure_is_persisted_as_failed(tmp_path, monkeypatch):
    import hyperloom.inference_optimizer.cli as optimizer_cli
    from hyperloom.inference_optimizer.cli import preflight
    from hyperloom.inference_optimizer.session.paths import ENV_CURRENT_SESSION_DIR

    workspace = tmp_path / "sessions"
    model = tmp_path / "Qwen-Test"
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)
    monkeypatch.setattr(
        optimizer_cli,
        "clean_stale_aiter_locks",
        lambda: {"dir": "", "deleted": 0, "skipped_fresh": 0, "errors": 0},
    )
    monkeypatch.setattr(preflight, "load_dotenv_fallback", lambda: None)
    monkeypatch.setattr(preflight, "provider_only_mode", lambda: "")
    monkeypatch.setattr(preflight, "load_kernel_agent_env_fallback", lambda: None)

    def fail_runtime_paths():
        raise RuntimeError("runtime path resolution failed")

    monkeypatch.setattr(preflight, "derive_runtime_paths", fail_runtime_paths)
    args = optimizer_cli._build_parser().parse_args(["optimize", "--model", str(model)])

    with pytest.raises(RuntimeError, match="runtime path resolution failed"):
        asyncio.run(optimizer_cli._run_optimize(args))

    session_dir = Path(os.environ[ENV_CURRENT_SESSION_DIR])
    install = read_timeline_event(session_dir, "install")
    assert install is not None
    assert install["status"] == "failed"
    assert install["end_time"]
    assert install["ext"]["hard_fail_step_id"] == "unhandled_preflight"
    failure = install["ext"]["steps"][-1]
    assert failure["step_id"] == "unhandled_preflight"
    assert failure["error_class"] == "RuntimeError"
    assert failure["message"] == "runtime path resolution failed"
    assert install["id"] == "install:0:install"
    assert install["process_status"] == "failed"
    assert (
        install["failure"]
        == install["ext"]["failure"]
        == {
            "stage": "unhandled_preflight",
            "error_class": "RuntimeError",
            "message": "runtime path resolution failed",
        }
    )
    breakdown = json.loads((session_dir / "session_breakdown.json").read_text(encoding="utf-8"))
    assert breakdown["outcome"]["status"] == "failed"


def _resume_into_a_failing_preflight(monkeypatch, resume_dir: Path) -> None:
    """Resume ``resume_dir`` through ``optimize`` with a preflight that opens its install event, then raises."""
    import hyperloom.inference_optimizer.cli as optimizer_cli
    from hyperloom.inference_optimizer.cli import install_event

    monkeypatch.setattr(
        optimizer_cli,
        "clean_stale_aiter_locks",
        lambda: {"dir": "", "deleted": 0, "skipped_fresh": 0, "errors": 0},
    )

    def fail_preflight(args):
        install_event._begin_install_event(args)
        raise RuntimeError("resume preflight failed")

    monkeypatch.setattr(optimizer_cli, "_preflight", fail_preflight)
    args = optimizer_cli._build_parser().parse_args(["optimize", "--resume-from", str(resume_dir)])

    with pytest.raises(RuntimeError, match="resume preflight failed"):
        asyncio.run(optimizer_cli._run_optimize(args))


def test_resume_preflight_failure_uses_isolated_session(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.session.paths import ENV_CURRENT_SESSION_DIR

    workspace = tmp_path / "sessions"
    resume_dir = workspace / "Qwen-Test" / "active-session"
    model = tmp_path / "Qwen-Test"
    _seed_state(resume_dir, monkeypatch, model)
    _write_json(resume_dir / "manifest.json", {"schema_version": 4, "session_id": "sbd-v6-test"})
    original_install = {
        "type": "install",
        "kind": "install",
        "status": "succeeded",
        "start_time": "2026-08-27T01:00:00+00:00",
        "end_time": "2026-08-27T01:01:00+00:00",
        "ext": {"run_kind": "fresh", "steps": []},
    }
    original_install_public = json.loads(json.dumps(original_install))
    write_timeline_event_at(resume_dir, original_install)
    _write_json(resume_dir / "session_breakdown.json", {"sentinel": "active"})
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)
    _resume_into_a_failing_preflight(monkeypatch, resume_dir)

    assert read_timeline_events(resume_dir) == [original_install_public]
    assert json.loads((resume_dir / "session_breakdown.json").read_text(encoding="utf-8")) == {"sentinel": "active"}
    failed_session = Path(os.environ[ENV_CURRENT_SESSION_DIR])
    assert failed_session != resume_dir
    install = read_timeline_event(failed_session, "install")
    assert install is not None
    assert install["status"] == "failed"
    assert install["ext"]["run_kind"] == "resume"


def test_resume_preflight_failure_does_not_overwrite_completed_outcome(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.session.paths import ENV_CURRENT_SESSION_DIR
    from hyperloom.orchestrator.state.shared_state import SharedState

    workspace = tmp_path / "sessions"
    resume_dir = workspace / "Qwen-Test" / "completed-session"
    model = tmp_path / "Qwen-Test"
    _seed_state(resume_dir, monkeypatch, model)
    state = SharedState.load_or_init(resume_dir)
    state.phase = "CLOSE"
    state.stop_reason = "target_reached"
    state.save(resume_dir)
    _write_json(resume_dir / "manifest.json", {"schema_version": 4, "session_id": "sbd-v6-test"})
    write_timeline_event_at(
        resume_dir,
        {
            "type": "install",
            "kind": "install",
            "status": "succeeded",
            "start_time": "2026-08-27T01:00:00+00:00",
            "end_time": "2026-08-27T01:01:00+00:00",
            "ext": {"run_kind": "fresh", "steps": []},
        },
    )
    exporter.write_breakdown_json(resume_dir)
    original_breakdown = (resume_dir / "session_breakdown.json").read_bytes()
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)
    _resume_into_a_failing_preflight(monkeypatch, resume_dir)

    assert (resume_dir / "session_breakdown.json").read_bytes() == original_breakdown
    assert [(event["type"], event["status"]) for event in read_timeline_events(resume_dir)] == [
        ("install", "succeeded")
    ]
    failed_session = Path(os.environ[ENV_CURRENT_SESSION_DIR])
    assert failed_session != resume_dir
    breakdown = json.loads((failed_session / "session_breakdown.json").read_text(encoding="utf-8"))
    assert breakdown["outcome"]["status"] == "failed"
    assert breakdown["timeline"][-1]["type"] == "install"
    assert breakdown["timeline"][-1]["status"] == "failed"


@pytest.mark.parametrize("invalid_artifact", ["missing", "manifest", "state"])
def test_invalid_resume_preflight_failure_does_not_mutate_requested_directory(
    tmp_path,
    monkeypatch,
    invalid_artifact,
):
    import hyperloom.inference_optimizer.cli as optimizer_cli
    from hyperloom.inference_optimizer.cli import install_event
    from hyperloom.inference_optimizer.session.paths import ENV_CURRENT_SESSION_DIR

    workspace = tmp_path / "sessions"
    resume_dir = workspace / "not-a-session"
    _write_json(resume_dir / "session_breakdown.json", {"sentinel": "unchanged"})
    if invalid_artifact != "missing":
        manifest = resume_dir / "manifest.json"
        state = resume_dir / "state.json"
        manifest.write_text(
            "{invalid" if invalid_artifact == "manifest" else json.dumps({"session_id": "not-a-session"}),
            encoding="utf-8",
        )
        state.write_text(
            "{invalid" if invalid_artifact == "state" else json.dumps({"session_id": "not-a-session"}),
            encoding="utf-8",
        )
    before = {
        path.relative_to(resume_dir).as_posix(): path.read_bytes() for path in resume_dir.rglob("*") if path.is_file()
    }
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)
    monkeypatch.setattr(
        optimizer_cli,
        "clean_stale_aiter_locks",
        lambda: {"dir": "", "deleted": 0, "skipped_fresh": 0, "errors": 0},
    )

    def fail_preflight(args):
        install_event._begin_install_event(args)
        raise RuntimeError("invalid resume preflight failed")

    monkeypatch.setattr(optimizer_cli, "_preflight", fail_preflight)
    args = optimizer_cli._build_parser().parse_args(["optimize", "--resume-from", str(resume_dir)])

    with pytest.raises(RuntimeError, match="invalid resume preflight failed"):
        asyncio.run(optimizer_cli._run_optimize(args))

    after = {
        path.relative_to(resume_dir).as_posix(): path.read_bytes() for path in resume_dir.rglob("*") if path.is_file()
    }
    assert after == before
    assert not (resume_dir / "runtime").exists()
    assert not (resume_dir / "reports").exists()
    failed_session = Path(os.environ[ENV_CURRENT_SESSION_DIR])
    assert failed_session != resume_dir
    assert "failed-attempt" in failed_session.parent.name
    install = read_timeline_event(failed_session, "install")
    assert install is not None
    assert install["status"] == "failed"


def test_timeline_history_retains_fresh_and_resume_events(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.cli import model_gate

    write_timeline_event_at(
        tmp_path,
        {
            "type": "install",
            "kind": "install",
            "status": "succeeded",
            "start_time": "2026-08-27T01:00:00+00:00",
            "end_time": "2026-08-27T01:01:00+00:00",
            "ext": {"run_kind": "fresh", "steps": []},
        },
    )
    timestamps = iter(
        (
            "2026-08-27T01:02:00+00:00",
            "2026-08-27T01:03:00+00:00",
            "2026-08-27T02:02:00+00:00",
            "2026-08-27T02:03:00+00:00",
            "2026-08-27T02:04:00+00:00",
        )
    )
    monkeypatch.setattr(model_gate, "now_iso", lambda **_kwargs: next(timestamps))
    fresh_args = _gate_args(tmp_path / "model")
    model_gate._start_model_gate(fresh_args, tmp_path)
    model_gate._finish_model_gate(fresh_args, tmp_path)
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
    resume_args = _gate_args(tmp_path / "model", resume_from=str(tmp_path))
    model_gate._record_resumed_model_gate(resume_args, tmp_path)

    expected = [
        ("install", "succeeded", "fresh"),
        ("model_gate", "succeeded", "fresh"),
        ("install", "succeeded", "resume"),
        ("model_gate", "skipped", "resume"),
    ]
    assert [
        (event["type"], event["status"], event["ext"]["run_kind"]) for event in read_timeline_events(tmp_path)
    ] == expected
    assert [
        (event["type"], event["status"], event["ext"]["run_kind"]) for event in collect_v6_timeline(tmp_path, [])
    ] == expected
    latest_gate = read_timeline_event(tmp_path, "model_gate")
    assert latest_gate is not None
    assert latest_gate["ext"]["run_kind"] == "resume"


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


def _stub_preflight_steps(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.cli import preflight
    from hyperloom.orchestrator.actions.executors import _benchmark_interpreter

    monkeypatch.setattr(_benchmark_interpreter, "_resolve_probe_python", lambda *_args, **_kwargs: "python")
    monkeypatch.setattr(
        preflight.subprocess, "run", lambda argv, **_kwargs: subprocess.CompletedProcess(argv, 0, b"", b"")
    )
    monkeypatch.setattr(preflight, "provider_only_mode", lambda: "")
    monkeypatch.setattr(preflight, "load_dotenv_fallback", lambda: None)
    monkeypatch.setattr(preflight, "load_kernel_agent_env_fallback", lambda: None)
    monkeypatch.setattr(preflight, "derive_runtime_paths", lambda: None)
    monkeypatch.setattr(preflight, "restore_provider_only_mode", lambda *_args: None)
    monkeypatch.setattr(preflight, "apply_gateway_model_defaults", lambda: None)
    monkeypatch.setattr(preflight, "validate_credentials", lambda: None)
    monkeypatch.setattr(preflight, "_ensure_python_sdks", lambda *_args: None)
    monkeypatch.setattr(preflight, "_export_llm_endpoints", lambda: ("", ""))
    monkeypatch.setattr(preflight, "_check_shm_disk", lambda: None)
    monkeypatch.setattr(preflight, "_check_platform_tuning", lambda: None)
    monkeypatch.setattr(preflight, "_ensure_bench_serving_deps", lambda *_args: None)
    monkeypatch.setattr(preflight, "_check_serving_framework", lambda *_args: None)
    monkeypatch.setattr(preflight, "_check_agent_cli", lambda: None)
    monkeypatch.setattr(preflight.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        preflight,
        "_run_ir3_preflight",
        lambda _args: {"status": "applied", "skip_reason": None},
    )
    monkeypatch.setattr(
        preflight,
        "_emit_preflight_diagnostics",
        lambda **_kwargs: {"status": "applied", "skip_reason": None},
    )
    return argparse.Namespace(
        resume_from=None,
        degraded_kb=True,
        framework="sglang",
        no_kernel=True,
        enable_roofline=False,
    )


def test_preflight_records_install_steps_in_execution_order(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.cli import preflight
    from hyperloom.inference_optimizer.session.sbd_v6 import pending_install_event

    args = _stub_preflight_steps(tmp_path, monkeypatch)

    preflight._preflight(args)

    event = pending_install_event(args)
    assert event is not None
    assert [step["step_id"] for step in event["ext"]["steps"]] == [
        "load_dotenv",
        "load_kernel_agent_env",
        "validate_server_args",
        "apply_gateway_model_defaults",
        "validate_credentials",
        "ensure_python_sdks",
        "check_shm_disk",
        "check_platform_tuning",
        "ensure_bench_serving_deps",
        "check_serving_framework",
        "check_kernel_tuning_clis",
        "ir3_pr_monitor_probe",
        "diagnostics_snapshot",
    ]
    steps = {step["step_id"]: step for step in event["ext"]["steps"]}
    assert steps["check_kernel_tuning_clis"]["status"] == "skipped"
    assert steps["check_kernel_tuning_clis"]["skip_reason"] == "no_kernel"


def test_preflight_propagates_install_event_finalize_failure(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.cli import preflight

    args = _stub_preflight_steps(tmp_path, monkeypatch)

    def finish_fails(*_args, **_kwargs):
        raise KeyError("install event finalize")

    monkeypatch.setattr(preflight, "_finish_install_event", finish_fails)

    with pytest.raises(KeyError):
        preflight._preflight(args)


def test_begin_install_event_propagates_pending_event_failure(monkeypatch):
    from hyperloom.inference_optimizer.cli import install_event
    from hyperloom.inference_optimizer.session import sbd_v6

    def attach_fails(*_args, **_kwargs):
        raise RuntimeError("cannot attach install event")

    monkeypatch.setattr(sbd_v6, "set_pending_install_event", attach_fails)

    with pytest.raises(RuntimeError):
        install_event._begin_install_event(argparse.Namespace(resume_from=None))


def test_mark_pending_install_event_failed_propagates_lookup_failure(monkeypatch):
    from hyperloom.inference_optimizer.cli import install_event
    from hyperloom.inference_optimizer.session import sbd_v6

    def lookup_fails(*_args, **_kwargs):
        raise RuntimeError("cannot read install event")

    monkeypatch.setattr(sbd_v6, "pending_install_event", lookup_fails)

    with pytest.raises(RuntimeError):
        install_event._mark_pending_install_event_failed(argparse.Namespace(resume_from=None), ValueError("boom"))


def test_ir3_unreachable_uses_v6_reason_without_changing_v5_state_reason(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.cli import preflight

    monkeypatch.setattr(preflight, "_workspace_root_resolve", lambda: tmp_path)
    monkeypatch.setattr(preflight.subprocess, "run", lambda *_args, **_kwargs: None)
    args = argparse.Namespace(degraded_kb=False, degraded_pr=False)

    outcome = preflight._run_ir3_preflight(args)

    assert args.pr_degraded_reason == "ir3_auto"
    assert outcome["status"] == "warned"
    assert outcome["skip_reason"] == "ir3_unreachable"
    assert outcome["detail"]["pr_monitor"] == {
        "enabled": False,
        "reason": "ir3_unreachable",
    }


@pytest.mark.parametrize(
    ("scenario", "failed_gate_id", "expected_statuses"),
    [
        ("unsupported", "unsupported_model_arch", ["failed", "skipped", "skipped"]),
        ("config", "model_config_compat", ["passed", "failed", "skipped"]),
        ("context", "context_window", ["passed", "passed", "failed"]),
    ],
)
def test_each_model_gate_failure_is_written_to_final_sbd(
    tmp_path,
    monkeypatch,
    scenario,
    failed_gate_id,
    expected_statuses,
):
    from hyperloom.inference_optimizer.cli import model_gate

    model = tmp_path / scenario
    if scenario == "unsupported":
        _write_model_config(
            model,
            {
                "architectures": ["Gemma3ForConditionalGeneration"],
                "model_type": "gemma3",
            },
        )
    elif scenario == "config":
        _write_json(
            model / "config.json",
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "max_position_embeddings": 2048,
            },
        )
    else:
        _write_model_config(
            model,
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "max_position_embeddings": 2048,
            },
        )
    session_dir = tmp_path / f"session-{scenario}"
    _seed_state(session_dir, monkeypatch, model)
    args = _gate_args(model)
    model_gate._start_model_gate(args, session_dir)

    if scenario == "unsupported":
        assert model_gate._preflight_unsupported_model_arch(args, session_dir) is True
    else:
        assert model_gate._preflight_unsupported_model_arch(args, session_dir) is False
        if scenario == "config":
            assert model_gate._preflight_model_config_compat(args, session_dir) is True
        else:
            assert model_gate._preflight_model_config_compat(args, session_dir) is False
            assert model_gate._preflight_context_window(args, session_dir) is True

    event = _model_gate_from_breakdown(session_dir)
    assert event["status"] == "failed"
    assert event["ext"]["failed_gate_id"] == failed_gate_id
    assert [check["gate_id"] for check in event["ext"]["checks"]] == [
        "unsupported_model_arch",
        "model_config_compat",
        "context_window",
    ]
    assert [check["status"] for check in event["ext"]["checks"]] == expected_statuses
    assert "breakdown_written" not in event["ext"]["failure"]["artifacts"]


def test_cli_written_preflight_events_carry_the_envelope_the_schema_requires(tmp_path, monkeypatch):
    from jsonschema import validate

    from hyperloom.inference_optimizer.breakdown.workflow_contract import workflow_schema
    from hyperloom.inference_optimizer.cli import install_event, model_gate
    from hyperloom.inference_optimizer.session.manifest import write_manifest

    model = tmp_path / "short-context"
    _write_model_config(
        model,
        {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "max_position_embeddings": 2048},
    )
    session_dir = tmp_path / "session"
    _seed_state(session_dir, monkeypatch, model)
    args = _gate_args(model, resume_from=None)
    write_manifest(session_dir, args=args, session_id="sbd-v6-test")
    install_event._begin_install_event(args)
    install_event._persist_install_event(args, session_dir)
    model_gate._start_model_gate(args, session_dir)
    assert model_gate._preflight_unsupported_model_arch(args, session_dir) is False
    assert model_gate._preflight_model_config_compat(args, session_dir) is False
    assert model_gate._preflight_context_window(args, session_dir) is True

    breakdown = json.loads((session_dir / "session_breakdown.json").read_text(encoding="utf-8"))
    validate(instance=breakdown, schema=workflow_schema())
    install, gate = breakdown["timeline"]
    assert (install["type"], install["id"], install["process_status"]) == ("install", "install:0:install", "succeeded")
    assert install["failure"] is None
    assert (gate["type"], gate["id"], gate["process_status"]) == ("model_gate", "model_gate:0:model_gate", "failed")
    assert gate["failure"] == gate["ext"]["failure"]
    assert (gate["failure"]["stage"], gate["failure"]["error_class"]) == (
        "context_window",
        "model_context_window_too_small",
    )
    assert gate["failure"]["message"].startswith("model max_position_embeddings=2048")
    for event in (install, gate):
        assert event["business_outcome"] is None
        assert event["blocked_by"] is None


def test_resume_model_gate_records_three_explicit_skips(tmp_path):
    from hyperloom.inference_optimizer.cli import model_gate

    args = _gate_args(tmp_path / "model")
    model_gate._record_resumed_model_gate(
        args,
        tmp_path,
        workload_overrides={
            "model_path": "/models/resumed",
            "model_name": "resumed-model",
            "framework": "vllm",
            "gpu_type": "MI355X",
        },
    )

    event = read_timeline_event(tmp_path, "model_gate")
    assert event is not None
    assert event["status"] == "skipped"
    assert event["ext"]["run_kind"] == "resume"
    assert event["ext"]["skip_reason"] == "resume"
    assert event["ext"]["workload"]["model_path"] == "/models/resumed"
    assert event["ext"]["workload"]["model_name"] == "resumed-model"
    assert event["ext"]["workload"]["framework"] == "vllm"
    assert event["ext"]["workload"]["gpu_type"] == "MI355X"
    assert [check["skip_reason"] for check in event["ext"]["checks"]] == [
        "resume",
        "resume",
        "resume",
    ]


def test_model_gate_event_write_failure_does_not_change_gate_result(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.cli import model_gate
    from hyperloom.inference_optimizer.session import sbd_v6

    model = tmp_path / "healthy"
    _write_model_config(
        model,
        {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "max_position_embeddings": 8192,
        },
    )
    monkeypatch.setattr(
        sbd_v6,
        "write_timeline_event_at",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk unavailable")),
    )

    args = _gate_args(model)
    model_gate._start_model_gate(args, tmp_path)

    assert model_gate._preflight_unsupported_model_arch(args, tmp_path) is False
    breakdown = exporter.build(tmp_path)
    assert any("sbd_v6.write.model_gate.start" in warning for warning in breakdown["metadata"]["warnings"])


@pytest.mark.parametrize(
    ("record_event", "component", "message"),
    [
        ("_finish_model_gate", "model_gate.finish", "failed to finalize SBD V6 model-gate event"),
        ("_record_resumed_model_gate", "model_gate.resume", "failed to record resumed SBD V6 model-gate event"),
    ],
)
def test_a_model_gate_event_the_disk_refuses_is_kept_as_a_v6_warning(
    tmp_path, monkeypatch, caplog, record_event, component, message
):
    from hyperloom.inference_optimizer.cli import model_gate
    from hyperloom.inference_optimizer.session import sbd_v6

    full = OSError(28, "No space left on device")

    def disk_full(*_args, **_kwargs):
        raise full

    monkeypatch.setattr(sbd_v6, "write_timeline_event_at", disk_full)
    with caplog.at_level(logging.WARNING, logger=model_gate.log.name):
        getattr(model_gate, record_event)(_gate_args(tmp_path / "model"), tmp_path)

    assert sbd_v6.read_write_warnings(tmp_path) == [
        f"sbd_v6.write.{component}: OSError: [Errno 28] No space left on device"
    ]
    (record,) = [r for r in caplog.records if r.getMessage() == message]
    assert record.exc_info[1] is full


def test_fail_fast_writers_that_raise_do_not_mask_the_context_gate(tmp_path, monkeypatch, capsys, caplog):
    from hyperloom.inference_optimizer import breakdown
    from hyperloom.inference_optimizer.cli import model_gate
    from hyperloom.inference_optimizer.session import sbd_v6
    from hyperloom.orchestrator.actions.executors import report

    model = tmp_path / "short-context"
    _write_model_config(
        model,
        {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "max_position_embeddings": 2048},
    )
    session_dir = tmp_path / "session"
    _seed_state(session_dir, monkeypatch, model)
    stop_report_failed = OSError(28, "No space left on device")
    breakdown_failed = OSError(5, "Input/output error")

    def write_stop_report(*_args, **_kwargs):
        raise stop_report_failed

    def write_breakdown_json(_session_dir):
        raise breakdown_failed

    monkeypatch.setattr(report, "write_stop_report", write_stop_report)
    monkeypatch.setattr(breakdown, "write_breakdown_json", write_breakdown_json)
    args = _gate_args(model)
    with caplog.at_level(logging.WARNING, logger=model_gate.log.name):
        assert model_gate._preflight_context_window(args, session_dir) is True

    stderr = capsys.readouterr().err.splitlines()
    assert stderr[:2] == [
        "WARNING: failed to persist context-window stop report: OSError(28, 'No space left on device')",
        "WARNING: failed to write session_breakdown.json on context fail-fast: OSError(5, 'Input/output error')",
    ]
    assert stderr[2].startswith("ERROR: model max_position_embeddings=2048 < required ")
    assert sbd_v6.read_write_warnings(session_dir) == [
        "sbd_v6.write.model_gate.context.breakdown: OSError: [Errno 5] Input/output error"
    ]
    traced = {r.getMessage(): r.exc_info[1] for r in caplog.records if r.exc_info}
    assert traced["context-window stop report persist failed"] is stop_report_failed
    assert traced["session_breakdown.json write failed on context fail-fast"] is breakdown_failed


def test_model_gate_fail_fast_writes_breakdown_once(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer import breakdown
    from hyperloom.inference_optimizer.cli import model_gate

    writes: list[Path] = []
    monkeypatch.setattr(breakdown, "write_breakdown_json", lambda session_dir: writes.append(Path(session_dir)))

    model_gate._write_model_gate_breakdown(tmp_path, failure_label="test")

    assert writes == [tmp_path]


def test_model_gate_projection_failure_does_not_change_gate_result(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.cli import model_gate

    model = tmp_path / "healthy"
    _write_model_config(
        model,
        {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "max_position_embeddings": 8192,
        },
    )
    monkeypatch.setattr(
        model_gate,
        "_load_model_gate_event",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad V6 projection")),
    )

    assert model_gate._preflight_unsupported_model_arch(_gate_args(model), tmp_path) is False


def test_install_event_write_failure_is_exported_as_v6_warning(tmp_path, monkeypatch):
    from hyperloom.inference_optimizer.cli import install_event
    from hyperloom.inference_optimizer.session import sbd_v6

    args = argparse.Namespace(resume_from=None, no_kernel=True, enable_roofline=False)
    install_event._begin_install_event(args)
    monkeypatch.setattr(
        sbd_v6,
        "write_timeline_event_at",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("install disk unavailable")),
    )

    install_event._persist_install_event(args, tmp_path)

    breakdown = exporter.build(tmp_path)
    assert any("sbd_v6.write.install.event" in warning for warning in breakdown["metadata"]["warnings"])


def test_missing_pending_install_event_is_exported_as_v6_warning(tmp_path):
    from hyperloom.inference_optimizer.cli import install_event

    install_event._persist_install_event(argparse.Namespace(), tmp_path)

    breakdown = exporter.build(tmp_path)
    assert any("pending install event is unavailable" in warning for warning in breakdown["metadata"]["warnings"])


def test_fresh_model_gate_with_only_soft_skips_succeeds(tmp_path):
    from hyperloom.inference_optimizer.cli import model_gate

    args = _gate_args(tmp_path / "model")
    model_gate._start_model_gate(args, tmp_path)
    for order, gate_id in enumerate(model_gate._MODEL_GATE_ORDER, start=1):
        model_gate._record_model_gate_check(
            args,
            tmp_path,
            {
                "gate_id": gate_id,
                "order": order,
                "status": "skipped",
                "skip_reason": "soft_pass",
                "detail": {},
            },
        )
    model_gate._finish_model_gate(args, tmp_path)

    event = read_timeline_event(tmp_path, "model_gate")
    assert event is not None
    assert event["status"] == "succeeded"
    assert event["ext"]["skip_reason"] is None


def test_preflight_failure_session_dir_error_reaches_the_caller(monkeypatch, tmp_path):
    import hyperloom.inference_optimizer.cli as optimizer_cli

    def new_session_dir(*_a, **_k):
        raise OSError("no space left")

    monkeypatch.setattr(optimizer_cli, "_mark_pending_install_event_failed", lambda args, exc: {})
    monkeypatch.setattr(optimizer_cli, "_new_preflight_failure_session_dir", new_session_dir)

    with pytest.raises(OSError, match="no space left"):
        optimizer_cli._persist_preflight_failure_artifacts(argparse.Namespace(), RuntimeError("preflight"))


def test_preflight_failure_breakdown_error_reaches_the_caller(monkeypatch, tmp_path):
    import hyperloom.inference_optimizer.cli as optimizer_cli

    def write_breakdown_json(*_a, **_k):
        raise RuntimeError("breakdown writer bug")

    monkeypatch.setattr(optimizer_cli, "_mark_pending_install_event_failed", lambda args, exc: {})
    monkeypatch.setattr(optimizer_cli, "_new_preflight_failure_session_dir", lambda *_a, **_k: tmp_path)
    monkeypatch.setattr(optimizer_cli, "_persist_install_event", lambda *_a, **_k: None)
    monkeypatch.setattr("hyperloom.inference_optimizer.breakdown.write_breakdown_json", write_breakdown_json)

    with pytest.raises(RuntimeError, match="breakdown writer bug"):
        optimizer_cli._persist_preflight_failure_artifacts(argparse.Namespace(), RuntimeError("preflight"))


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
