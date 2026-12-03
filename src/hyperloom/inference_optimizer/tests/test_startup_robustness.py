# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the startup-robustness preflight + launch-info wire format (cli.py)."""

from __future__ import annotations

import json
import os
import time

import pytest

from hyperloom.inference_optimizer import cli
from hyperloom.inference_optimizer.cli import credentials as cli_credentials

_OAUTH_ENV = "_".join(("CLAUDE", "CODE", "OAUTH", "TOKEN"))
_OPENAI_KEY = "_".join(("OPENAI", "API", "KEY"))
_ANTHROPIC_KEY = "_".join(("ANTHROPIC", "API", "KEY"))


# _validate_credentials
@pytest.fixture
def clean_creds_env(monkeypatch):
    for var in (
        "OPENAI_BASE_URL",
        "ANTHROPIC_BASE_URL",
        "_".join(("OPENAI", "API", "KEY")),
        "_".join(("ANTHROPIC", "API", "KEY")),
        "_".join(("ANTHROPIC", "AUTH", "TOKEN")),
        "_".join(("DEEPSEEK", "API", "KEY")),
        "DEEPSEEK_BASE_URL",
        _OAUTH_ENV,
    ):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    "env",
    [
        pytest.param(
            {"ANTHROPIC_BASE_URL": "https://api.anthropic.com", _OPENAI_KEY: "openai-fake-token"},
            id="openai-key-with-anthropic-url",
        ),
        pytest.param(
            {_OAUTH_ENV: "sk-ant-oat01-fake", "OPENAI_BASE_URL": "https://gw.example.com/v1"},
            id="oauth-with-bare-openai-base-url",
        ),
        pytest.param(
            {"ANTHROPIC_BASE_URL": "https://gw.example.com/anthropic", _ANTHROPIC_KEY: "gw-key", _OPENAI_KEY: "gw-key"},
            id="gateway-anthropic-url-with-bare-openai-key",
        ),
        pytest.param(
            {"OPENAI_BASE_URL": "https://gw.example.com/v1", _ANTHROPIC_KEY: "sk-ant-real"},
            id="openai-gateway-with-foreign-anthropic-key",
        ),
        pytest.param(
            {"ANTHROPIC_BASE_URL": "https://gw.example.com/anthropic", _OPENAI_KEY: "sk-openai-real"},
            id="anthropic-gateway-with-foreign-openai-key",
        ),
        pytest.param(
            {"OPENAI_BASE_URL": "https://gw.example.com/v1", _OPENAI_KEY: "ak-gw", _ANTHROPIC_KEY: "sk-ant-real"},
            id="gateway-key-plus-foreign-anthropic-key",
        ),
        pytest.param(
            {"OPENAI_BASE_URL": "https://gw.example.com/v1", _OPENAI_KEY: "ak-gw", _ANTHROPIC_KEY: "ak-gw"},
            id="mirrored-key-without-its-own-base-url",
        ),
    ],
)
def test_validate_credentials_rejects_a_cross_provider_pairing(clean_creds_env, capsys, env):
    """Each case leaves one side to borrow the other's key or base URL, which Hyperloom never does."""
    for name, value in env.items():
        clean_creds_env.setenv(name, value)
    with pytest.raises(SystemExit) as exc_info:
        cli_credentials._validate_credentials()
    assert exc_info.value.code == 2
    assert "Conflicting LLM credentials" in capsys.readouterr().err


def test_validate_credentials_warns_when_api_key_shadows_oauth(clean_creds_env, capsys):
    """The Claude CLI prefers the API key, so the subscription would go unused."""
    clean_creds_env.setenv(_OAUTH_ENV, "sk-ant-oat01-fake")
    clean_creds_env.setenv("_".join(("ANTHROPIC", "API", "KEY")), "sk-ant-api")
    cli_credentials._validate_credentials()
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert _OAUTH_ENV in err
    assert "_".join(("ANTHROPIC", "API", "KEY")) in err


def test_validate_credentials_warns_when_oauth_widens_an_openai_only_deploy(clean_creds_env, capsys):
    """A stray token silently moves orchestration off the configured gateway."""
    clean_creds_env.setenv(_OAUTH_ENV, "sk-ant-oat01-fake")
    clean_creds_env.setenv("_".join(("OPENAI", "API", "KEY")), "ak-openai")
    clean_creds_env.setenv("OPENAI_BASE_URL", "https://gw.example.com/v1")
    cli_credentials._validate_credentials()
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "OPENAI_BASE_URL" in err


def test_validate_credentials_exits_2_when_no_key(clean_creds_env, capsys):
    """A base URL without any key is rejected."""
    clean_creds_env.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    with pytest.raises(SystemExit) as exc_info:
        cli_credentials._validate_credentials()
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "usable endpoint/key pair" in err


def test_emit_launch_info_writes_json_file(tmp_path, capsys):
    session_dir = tmp_path / "sess"
    session_dir.mkdir()
    out_file = tmp_path / "subdir" / "launch.json"
    cli._emit_launch_info(
        cli.LaunchInfo(
            pid=7777,
            session_dir=session_dir,
            session_id="sid",
            run_log="",
            gpu_type="mi300x",
            framework="vllm",
            model="m",
        ),
        launch_info_file=str(out_file),
    )
    assert out_file.exists()
    data = json.loads(out_file.read_text())
    assert data["pid"] == 7777
    assert data["session_dir"] == str(session_dir)
    assert data["session_id"] == "sid"
    assert data["framework"] == "vllm"
    assert data["manifest"] == str(session_dir / "manifest.json")
    out = capsys.readouterr().out
    assert "Launch info file" in out
    assert str(out_file) in out


def test_launch_info_is_emitted_on_resume_too():
    """``--resume-from`` reuses the launch template, so its ``--launch-info-file`` must be honoured.

    The health check reads pid and session_dir from that file; a resume that skips it leaves the launcher unable
    to identify the optimizer it just started.
    """
    from .conftest import cli_call_sequence

    for path in ("_resume_session", "_seed_fresh_session"):
        assert "_emit_launch_info" in cli_call_sequence(path), f"{path} does not emit launch info"


def test_clean_stale_aiter_locks_auto_discovers_via_env_override(
    tmp_path,
    monkeypatch,
):
    """``$INFERENCE_OPTIMIZER_AITER_JIT_DIR`` resolves when no explicit dir is passed."""
    (tmp_path / "build").mkdir()
    stale_lock = tmp_path / "build" / "lock_module_z"
    stale_lock.write_text("x")
    stale_mtime = time.time() - 30 * 60
    os.utime(stale_lock, (stale_mtime, stale_mtime))
    monkeypatch.setenv("INFERENCE_OPTIMIZER_AITER_JIT_DIR", str(tmp_path))
    stats = cli.clean_stale_aiter_locks(stale_minutes=5)
    assert stats["dir"] in {str(tmp_path), str(tmp_path / "build")}
    assert stats["deleted"] == 1
    assert not stale_lock.exists()
