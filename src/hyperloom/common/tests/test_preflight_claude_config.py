# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The preflight's credential checks and its reset of the Claude CLI configuration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_credentials_validate_and_reset_claude_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.common.preflight import credentials

    for key in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        credentials.validate_credentials()
    assert exc.value.code == 2

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://anthropic.example")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key")
    credentials.validate_credentials()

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
    from hyperloom.common.preflight import credentials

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
    from hyperloom.common.preflight import credentials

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
    from hyperloom.common.preflight import credentials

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
