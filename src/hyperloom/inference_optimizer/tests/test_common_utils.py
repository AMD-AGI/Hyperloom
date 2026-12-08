# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Consolidated sole-cover unit tests for common/utility modules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


# hyperloom_common.env


def test_common_env_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom_common import env

    monkeypatch.delenv("HL_BOOL", raising=False)
    assert env.env_bool("HL_BOOL", default=True) is True
    monkeypatch.setenv("HL_BOOL", " YES ")
    assert env.env_bool("HL_BOOL") is True
    monkeypatch.setenv("HL_BOOL", "0")
    assert env.env_bool("HL_BOOL", default=True) is False

    monkeypatch.setenv("HL_INT", " 7 ")
    assert env.env_int("HL_INT") == 7
    monkeypatch.setenv("HL_INT", "bad")
    with pytest.raises(env.EnvValueError):
        env.env_int("HL_INT", default=3)

    monkeypatch.setenv("HL_FLOAT", " 2.5 ")
    assert env.env_float("HL_FLOAT") == pytest.approx(2.5)
    monkeypatch.setenv("HL_FLOAT", "")
    assert env.env_float("HL_FLOAT", default=1.25) == pytest.approx(1.25)


# hyperloom_common.io


def test_common_atomic_writes_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom_common import io

    text_path = tmp_path / "nested" / "value.txt"
    io.atomic_write_text(text_path, "hello", options=io.WriteOptions(make_parents=True))
    assert text_path.read_text(encoding="utf-8") == "hello"

    json_path = tmp_path / "data.json"
    io.atomic_write_json(json_path, {"b": 2, "a": 1}, fmt=io.JsonFormat(indent=None, trailing_newline=True))
    assert json_path.read_text(encoding="utf-8") == '{"a": 1, "b": 2}\n'

    def _boom(_tmp, _dst):
        raise OSError("replace failed")

    monkeypatch.setattr(io.os, "replace", _boom)
    with pytest.raises(OSError, match="replace failed"):
        io.atomic_write_text(tmp_path / "will_fail.txt", "x")
    assert not list(tmp_path.glob(".will_fail.txt.*.tmp"))


def test_common_io_bytes_and_safe_mtime_edges(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from hyperloom_common import io

    path = tmp_path / "nested" / "payload.bin"
    io.atomic_write_bytes(path, b"abc", options=io.WriteOptions(make_parents=True, fsync=True, mode=0o777))
    assert path.read_bytes() == b"abc"
    assert path.stat().st_mode & 0o777 == 0o700

    assert io.safe_mtime(tmp_path / "missing") == 0.0

    def _boom_replace(*_args, **_kwargs):
        raise OSError("replace failed")

    monkeypatch.setattr(io.os, "replace", _boom_replace)
    with pytest.raises(OSError, match="replace failed"):
        io.atomic_write_bytes(tmp_path / "will_fail.bin", b"x")
    assert not list(tmp_path.glob(".will_fail.bin.*.tmp"))


# common.gain_math


def test_gain_math_branches() -> None:
    from hyperloom.common import gain_math

    assert gain_math.gain_pct(0, 100.0) is None
    assert gain_math.gain_pct(120.0, 0.0) is None
    assert gain_math.gain_pct(110.0, 100.0) == pytest.approx(10.0)

    assert gain_math.gain_pct_or_zero(120.0, 0.0) == 0.0
    assert gain_math.gain_pct_or_zero(90.0, 100.0) == pytest.approx(-10.0)

    assert gain_math.incremental_gain_pct(120.0, 0.0) is None
    assert gain_math.incremental_gain_pct(110.0, 100.0) == pytest.approx(10.0)


# hyperloom_common.llm.llm_config


def test_llm_config_parse_and_derive_edges() -> None:
    from hyperloom_common.llm.llm_config import (
        claude_sdk_env_options,
        derive_openai_base_url,
    )
    from hyperloom_common.llm.llm_headers import parse_custom_headers

    assert parse_custom_headers(None) == {}
    assert parse_custom_headers("   ") == {}
    assert parse_custom_headers('{"X-Team": " hyperloom ", "": "drop"}') == {"X-Team": "hyperloom"}
    assert parse_custom_headers("{not json}\nX-Fallback: yes") == {"X-Fallback": "yes"}

    assert derive_openai_base_url(None) is None
    assert derive_openai_base_url("   ") is None
    assert derive_openai_base_url("https://gw.example/Unified") == "https://gw.example/Unified/v1"
    assert derive_openai_base_url("https://gw.example/custom") == "https://gw.example/custom"

    assert claude_sdk_env_options(env={}) == {}


# inference_optimizer.cli.credentials


def test_credentials_validate_and_reset_claude_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.inference_optimizer.cli import credentials

    for key in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        credentials._validate_credentials()
    assert exc.value.code == 2

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://anthropic.example")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key")
    credentials._validate_credentials()

    monkeypatch.setenv("HOME", str(tmp_path))
    credentials._reset_claude_config_to_upstream("anthropic-test-key", "https://anthropic.example")
    cfg_path = tmp_path / ".claude" / "config.json"
    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert payload["primaryApiKey"] == "anthropic-test-key"
    assert payload["customApiUrl"] == "https://anthropic.example"
    assert oct(cfg_path.stat().st_mode & 0o777) == "0o600"
    credentials._reset_claude_config_to_upstream("ignored", "https://anthropic.example")


def test_reset_claude_config_leaves_file_alone_for_oauth_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """primaryApiKey is API-credits billing; with only a subscription token there is no key to write, so the installers' no-op behaviour applies here too."""
    from hyperloom.inference_optimizer.cli import credentials

    oauth_env = "_".join(("CLAUDE", "CODE", "OAUTH", "TOKEN"))
    monkeypatch.setenv(oauth_env, "sk-ant-oat01-fake")
    monkeypatch.delenv("_".join(("ANTHROPIC", "API", "KEY")), raising=False)
    monkeypatch.delenv("_".join(("ANTHROPIC", "AUTH", "TOKEN")), raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))
    # Pre-seeded so "left alone" is observable rather than indistinguishable from "was never going to be written".
    cfg_path = tmp_path / ".claude" / "config.json"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text('{"customApiUrl": "https://operator.example"}\n', encoding="utf-8")

    credentials._reset_claude_config_to_upstream("sk-ant-oat01-fake", "https://api.anthropic.com")

    assert json.loads(cfg_path.read_text(encoding="utf-8")) == {"customApiUrl": "https://operator.example"}


def test_reset_claude_config_refuses_a_token_that_also_sits_in_the_key_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one shape where this guard is the only thing standing in the way."""
    from hyperloom.inference_optimizer.cli import credentials

    token = "sk-ant-oat01-same"
    monkeypatch.setenv("_".join(("CLAUDE", "CODE", "OAUTH", "TOKEN")), token)
    monkeypatch.setenv("_".join(("ANTHROPIC", "API", "KEY")), token)
    monkeypatch.delenv("_".join(("ANTHROPIC", "AUTH", "TOKEN")), raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))

    credentials._reset_claude_config_to_upstream(token, "https://api.anthropic.com")

    payload = json.loads((tmp_path / ".claude" / "config.json").read_text(encoding="utf-8"))
    assert payload["primaryApiKey"] == "", "the subscription token must never be persisted"
    assert payload["customApiUrl"] == "https://api.anthropic.com"


def test_reset_claude_config_preserves_existing_file_for_oauth_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An operator's logged-in Claude config survives an oauth-only preflight."""
    from hyperloom.inference_optimizer.cli import credentials

    oauth_env = "_".join(("CLAUDE", "CODE", "OAUTH", "TOKEN"))
    monkeypatch.setenv(oauth_env, "sk-ant-oat01-fake")
    monkeypatch.delenv("_".join(("ANTHROPIC", "API", "KEY")), raising=False)
    monkeypatch.delenv("_".join(("ANTHROPIC", "AUTH", "TOKEN")), raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))
    cfg_path = tmp_path / ".claude" / "config.json"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text('{"theme": "light", "oauthAccount": {"emailAddress": "a@b.c"}}\n', encoding="utf-8")

    credentials._reset_claude_config_to_upstream("", "https://api.anthropic.com")

    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert payload == {"theme": "light", "oauthAccount": {"emailAddress": "a@b.c"}}


# inference_optimizer.cli.recover


def test_recover_session_status_and_run_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.inference_optimizer.cli import recover
    import hyperloom.inference_optimizer.breakdown as breakdown_mod
    import hyperloom.inference_optimizer.trace.langfuse_emitter as emitter
    from hyperloom.inference_optimizer.session.session_paths import BREAKDOWN_FILENAME

    session = tmp_path / "session"
    session.mkdir()
    (session / "state.json").write_text('{"close_sequence_done": true}', encoding="utf-8")
    (session / BREAKDOWN_FILENAME).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        emitter,
        "read_receipt",
        lambda _session_dir: {"counts": {"breakdown_recorded": 1}, "counts_final": True},
    )
    status = recover._session_recovery_status(session)
    assert status["looks_complete"] is True
    assert status["counts_final"] is True

    assert recover._run_recover_session(argparse.Namespace(session_dir=tmp_path / "missing", force=False)) == 2
    assert recover._run_recover_session(argparse.Namespace(session_dir=session, force=False)) == 0

    calls: list[str] = []
    monkeypatch.setattr(
        recover,
        "_session_recovery_status",
        lambda _s: {
            "looks_complete": False,
            "close_done": False,
            "breakdown_exists": False,
            "breakdown_recorded": False,
            "counts_final": False,
        },
    )
    monkeypatch.setattr(
        breakdown_mod,
        "write_breakdown_json",
        lambda s: calls.append("write") or s / BREAKDOWN_FILENAME,
    )
    monkeypatch.setattr(breakdown_mod, "patch_breakdown_langfuse", lambda s: calls.append("patch"))
    monkeypatch.setattr(
        breakdown_mod, "package_session_artifacts", lambda s: calls.append("package") or s / "bundle.zip"
    )
    monkeypatch.setattr(emitter, "flush_session", lambda s: calls.append("flush"))
    monkeypatch.setattr(emitter, "record_session_breakdown", lambda s: calls.append("record"))
    rc = recover._run_recover_session(argparse.Namespace(session_dir=session, force=True))
    assert rc == 0
    assert calls == ["write", "flush", "patch", "record", "package"]

    monkeypatch.setattr(breakdown_mod, "write_breakdown_json", lambda _s: (_ for _ in ()).throw(RuntimeError("boom")))
    assert recover._run_recover_session(argparse.Namespace(session_dir=session, force=True)) == 1


def test_recover_session_nonfatal_langfuse_and_package_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.inference_optimizer.cli import recover
    import hyperloom.inference_optimizer.breakdown as breakdown_mod
    import hyperloom.inference_optimizer.trace.langfuse_emitter as emitter

    session = tmp_path / "session"
    session.mkdir()
    calls: list[str] = []
    monkeypatch.setattr(
        recover,
        "_session_recovery_status",
        lambda _s: {
            "looks_complete": False,
            "close_done": False,
            "breakdown_exists": False,
            "breakdown_recorded": False,
            "counts_final": False,
        },
    )
    monkeypatch.setattr(
        breakdown_mod, "write_breakdown_json", lambda s: calls.append("write") or s / "session_breakdown.json"
    )
    monkeypatch.setattr(emitter, "flush_session", lambda _s: (_ for _ in ()).throw(OSError("langfuse down")))
    monkeypatch.setattr(
        breakdown_mod, "package_session_artifacts", lambda _s: (_ for _ in ()).throw(OSError("zip failed"))
    )

    rc = recover._run_recover_session(argparse.Namespace(session_dir=session, force=True))
    assert rc == 0
    assert calls == ["write"]


def test_recover_looks_complete_requires_breakdown_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.inference_optimizer.cli import recover
    import hyperloom.inference_optimizer.breakdown as breakdown_mod
    import hyperloom.inference_optimizer.trace.langfuse_emitter as emitter
    from hyperloom.inference_optimizer.session.session_paths import BREAKDOWN_FILENAME

    session = tmp_path / "session"
    session.mkdir()
    (session / "state.json").write_text('{"close_sequence_done": true}', encoding="utf-8")
    monkeypatch.setattr(
        emitter,
        "read_receipt",
        lambda _session_dir: {"counts": {"breakdown_recorded": 1}, "counts_final": True},
    )

    # A recorded breakdown that is no longer on disk must not read as complete.
    status = recover._session_recovery_status(session)
    assert status["close_done"] is True
    assert status["breakdown_recorded"] is True
    assert status["breakdown_exists"] is False
    assert status["looks_complete"] is False

    rebuilt: list[Path] = []
    monkeypatch.setattr(
        breakdown_mod,
        "write_breakdown_json",
        lambda s: rebuilt.append(s) or s / BREAKDOWN_FILENAME,
    )
    monkeypatch.setattr(breakdown_mod, "patch_breakdown_langfuse", lambda _s: None)
    monkeypatch.setattr(breakdown_mod, "package_session_artifacts", lambda _s: None)
    monkeypatch.setattr(emitter, "flush_session", lambda _s: None)
    monkeypatch.setattr(emitter, "record_session_breakdown", lambda _s: None)

    assert recover._run_recover_session(argparse.Namespace(session_dir=session, force=False)) == 0
    assert rebuilt == [session]


# agents.framework helpers


def test_framework_isolation_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.agents.framework import isolation
    from hyperloom.agents.framework.models import Candidate
    from hyperloom_common.env import EnvValueError

    repo_url = "https://github.com/sgl-project/sglang.git"
    candidate = Candidate(ref="PR:42")
    assert isolation._repo_cache_dir(repo_url, tmp_path).name == "https---github-com-sgl-project-sglang-git"
    assert isolation.checkout_ref(candidate.ref) == "refs/pull/42/head"
    assert isolation.checkout_ref("main") == "main"

    usage = SimpleNamespace(free=2 * 1024**3)
    monkeypatch.setattr(isolation.shutil, "disk_usage", lambda _p: usage)
    monkeypatch.setenv("FRAMEWORK_EXPLORER_DISK_MIN_GB", "bad")
    with pytest.raises(EnvValueError, match="FRAMEWORK_EXPLORER_DISK_MIN_GB"):
        isolation.disk_preflight(tmp_path / "typo", n_candidates=1)
    monkeypatch.setenv("FRAMEWORK_EXPLORER_DISK_MIN_GB", "1.0")
    isolation.disk_preflight(tmp_path / "ok", n_candidates=1, per_candidate_gb=0.5)
    with pytest.raises(isolation.DiskPreflightError, match="insufficient disk"):
        isolation.disk_preflight(tmp_path / "bad", n_candidates=3, per_candidate_gb=1.0)

    git_calls: list[tuple[list[str], Path | None]] = []
    monkeypatch.setattr(isolation, "_run_git", lambda args, cwd=None, timeout_sec=1800: git_calls.append((args, cwd)))
    repo_dir = isolation.prepare_repo_cache(repo_url, tmp_path)
    assert git_calls[-1][0][:3] == ["git", "clone", "--mirror"]
    repo_dir.mkdir(parents=True, exist_ok=True)
    assert isolation.prepare_repo_cache(repo_url, tmp_path) == repo_dir
    assert git_calls[-1][0] == ["git", "fetch", "--all", "--tags", "--prune"]

    isolation._fetch_candidate_ref(repo_dir, Candidate(ref="main"))
    assert git_calls[-1][0] == ["git", "fetch", "--all", "--tags", "--prune"]
    isolation._fetch_candidate_ref(repo_dir, candidate)
    assert "refs/pull/42/head:refs/pull/42/head" in git_calls[-1][0]


# orchestrator.roles.base — retry / backoff


def test_retry_policy_from_env_and_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.orchestrator.roles import base
    from hyperloom.orchestrator.roles.base import RetryPolicy
    from hyperloom_common.env import EnvValueError

    monkeypatch.setenv("HL_RETRY_ATTEMPTS", "0")
    monkeypatch.setenv("HL_RETRY_BASE_S", " ")
    monkeypatch.setenv("HL_RETRY_MULT", "1.5")
    monkeypatch.setenv("HL_RETRY_JITTER_S", "2")
    policy = RetryPolicy.from_env("HL_RETRY")
    assert policy.max_attempts == 1
    assert policy.base_delay_s == 1.0
    assert policy.max_delay_s == 30.0
    assert policy.multiplier == 1.5
    assert policy.jitter_s == 2.0

    for name, raw in (("HL_RETRY_BASE_S", "bad"), ("HL_RETRY_MAX_S", "inf"), ("HL_RETRY_MULT", "-1")):
        with monkeypatch.context() as scoped:
            scoped.setenv(name, raw)
            with pytest.raises(EnvValueError, match=name):
                RetryPolicy.from_env("HL_RETRY")

    monkeypatch.setattr(base.random, "uniform", lambda _lo, _hi: 0.25)
    assert RetryPolicy(base_delay_s=2.0, max_delay_s=3.0, multiplier=10.0, jitter_s=0.5).delay_for(2) == 3.25


# orchestrator.state.objective


def test_tput_objective_unmeasured_is_not_reached() -> None:
    from hyperloom.orchestrator.state.objective import TargetTputObjective

    obj = TargetTputObjective(target_tput_per_gpu=100.0)
    state = SimpleNamespace(current_best={}, baseline_tput=0.0)
    assert obj.reached(state) is False
    assert obj.describe() == "target_tput_per_gpu=100.0"


# inference_optimizer.protocol.intent


def test_validate_envelope_structural_errors() -> None:
    from hyperloom.inference_optimizer.protocol.intent import IntentValidationError, validate_envelope

    with pytest.raises(IntentValidationError):
        validate_envelope("not a dict")  # type: ignore[arg-type]
    with pytest.raises(IntentValidationError):
        validate_envelope({})
    with pytest.raises(IntentValidationError):
        validate_envelope({"intents": "x"})
    with pytest.raises(IntentValidationError):
        validate_envelope({"intents": ["x"]})
    with pytest.raises(IntentValidationError):
        validate_envelope({"intents": [{"intent_type": "alert"}]})
    with pytest.raises(IntentValidationError):
        validate_envelope({"intents": [{"intent_type": "alert", "payload": "x"}]})
    with pytest.raises(IntentValidationError):
        validate_envelope({"intents": [{"intent_type": "bad_type", "payload": {}}]})


# inference_optimizer.session.paths


def test_paths_helpers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from hyperloom.inference_optimizer.session import paths

    assert paths._sanitize_model_basename("   ") == "session"
    assert paths._sanitize_model_basename("/a/b/Model:X") == "Model_X"

    monkeypatch.setenv(paths.ENV_OVERRIDE_ASSET_ROOT, str(tmp_path))
    assert paths.asset_root() == tmp_path
    monkeypatch.setenv(paths.ENV_USER_DATA_PATH, str(tmp_path / "does_not_exist"))
    assert paths.workspace_root() == tmp_path / "does_not_exist"


# orchestrator.specialists.profile


def test_coerce_bool_and_infer_scope() -> None:
    from hyperloom.orchestrator.specialists import profile as sp

    assert sp.resolve_specialist_profile({"mode": "patch", "bench": "yes"}).bench is True
    assert sp.resolve_specialist_profile({"mode": "patch", "bench": "off"}).bench is False
    assert sp.resolve_specialist_profile({"mode": "patch", "bench": "???"}).bench is sp.DEFAULT_BENCH

    profile = sp.resolve_specialist_profile({})
    assert profile.scope == sp.SCOPE_FREEFORM


# orchestrator.actions.executors._accuracy_gate


def test_parse_quality_gate_paths(tmp_path: Path) -> None:
    from hyperloom.measure.tests.run_dirs import write_scriptable_run_dir
    from hyperloom.orchestrator.actions.executors import _accuracy_gate as ag

    assert ag.parse_quality_gate(tmp_path)["quality_gate"] is None

    run_dir = tmp_path / "suite_run_0"
    run_dir.mkdir()
    (run_dir / "report.json").write_text("{not valid json", encoding="utf-8")
    res = ag.parse_quality_gate(tmp_path)
    assert res["quality_gate"] is None
    assert "parse error" in res["error"]

    write_scriptable_run_dir(run_dir, None)
    res2 = ag.parse_quality_gate(tmp_path)
    assert res2["quality_gate"] is None

    write_scriptable_run_dir(run_dir, {"passed": True})
    res3 = ag.parse_quality_gate(tmp_path)
    assert res3["quality_gate"] == {"passed": True}


# inference_optimizer.trace.trace_env


def test_env_flag_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom_common import env as common_env

    monkeypatch.setenv("HL_TEST_FLAG", "on")
    assert common_env.env_flag("HL_TEST_FLAG") is True
    monkeypatch.setenv("HL_TEST_FLAG", "off")
    assert common_env.env_flag("HL_TEST_FLAG") is False
    monkeypatch.setenv("HL_TEST_FLAG", "maybe")
    assert common_env.env_flag("HL_TEST_FLAG", default=True) is True
    monkeypatch.delenv("HL_TEST_FLAG", raising=False)
    assert common_env.env_flag("HL_TEST_FLAG", default=False) is False
