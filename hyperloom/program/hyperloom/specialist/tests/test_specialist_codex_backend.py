# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Specialist Codex CLI and Agent SDK integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from hyperloom_common.llm import llm_config

import hyperloom.specialist.backends.cli_config as cli_config
from hyperloom.specialist.backends.codex import codex_mcp_config, write_private_codex_config

AGENT_BACKEND_CLAUDE = llm_config.AGENT_BACKEND_CLAUDE
AGENT_BACKEND_CODEX = llm_config.AGENT_BACKEND_CODEX
SpecialistAgentUnavailableError = cli_config.SpecialistAgentUnavailableError
build_specialist_env = cli_config.build_specialist_env
preferred_agent_backend = llm_config.preferred_agent_backend

# Every provider-shape signal ``llm_config`` consults, so a test can pin an exact deployment shape instead of
# inheriting the developer's own gateway.
_PROVIDER_ENV_KEYS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_CUSTOM_HEADERS",
    "LLM_GATEWAY_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_CUSTOM_HEADERS",
)

_OPENAI_ONLY_ENV: dict[str, str] = {
    "OPENAI_BASE_URL": "https://gateway.invalid/Unified/v1",
    "OPENAI_API_KEY": "openai-side-key",
}
_ANTHROPIC_ONLY_ENV: dict[str, str] = {
    "ANTHROPIC_BASE_URL": "https://gateway.invalid/Anthropic",
    "ANTHROPIC_API_KEY": "anthropic-side-key",
}
_BOTH_CONFIGURED_ENV: dict[str, str] = {**_OPENAI_ONLY_ENV, **_ANTHROPIC_ONLY_ENV}


def _pin_provider_env(monkeypatch: pytest.MonkeyPatch, shape: dict[str, str]) -> None:
    """Clear every provider signal, then set exactly ``shape``."""
    for key in _PROVIDER_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in shape.items():
        monkeypatch.setenv(key, value)


# Backend selection per credential shape


@pytest.mark.parametrize(
    ("shape_name", "shape", "expected"),
    [
        ("openai_only", _OPENAI_ONLY_ENV, AGENT_BACKEND_CODEX),
        ("anthropic_only", _ANTHROPIC_ONLY_ENV, AGENT_BACKEND_CLAUDE),
        ("both_configured", _BOTH_CONFIGURED_ENV, AGENT_BACKEND_CLAUDE),
        # Nothing configured keeps the historical default, so a deployment that authenticates the Claude CLI by other
        # means (a logged-in CLI, Bedrock) is untouched by this selection.
        ("unconfigured", {}, AGENT_BACKEND_CLAUDE),
    ],
)
def test_agent_backend_follows_the_credential_shape(
    monkeypatch: pytest.MonkeyPatch,
    shape_name: str,
    shape: dict[str, str],
    expected: str,
) -> None:
    """Only the shape that cannot drive Claude at all is redirected to Codex."""
    _pin_provider_env(monkeypatch, shape)
    monkeypatch.setattr(llm_config, "claude_agent_sdk_installed", lambda: True)
    monkeypatch.setattr(llm_config, "codex_agent_sdk_installed", lambda: True)
    assert preferred_agent_backend() == expected, shape_name


# Codex JSONL parsers


# Secure Codex specialist integration regressions


def test_specialist_env_drops_the_retired_gateway_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A name the child can no longer authenticate with is not worth forwarding."""
    monkeypatch.delenv("HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_GATEWAY_KEY", "gateway-key-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/Unified/v1")

    child_env = build_specialist_env()

    assert "LLM_GATEWAY_KEY" not in child_env


def test_codex_mcp_env_accepts_identical_benign_existing_value(
    tmp_path: Path,
) -> None:
    """An identical non-reserved child value is safe to forward by name."""

    mcp_path = tmp_path / "mcp-benign.json"
    mcp_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "local": {
                        "type": "stdio",
                        "command": "python",
                        "env": {"SHARED_BENIGN_SETTING": "same-value"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    lines, additions = codex_mcp_config(
        str(mcp_path),
        source={"SHARED_BENIGN_SETTING": "same-value"},
        child_env={"SHARED_BENIGN_SETTING": "same-value"},
        protected_env_names=frozenset(),
    )

    assert 'env_vars = ["SHARED_BENIGN_SETTING"]' in lines
    assert additions == {}


def _write_mcp_config(tmp_path: Path, servers: dict[str, Any]) -> str:
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return str(path)


def test_load_mcp_servers_validates_without_naming_any_cli(tmp_path: Path) -> None:
    """Both renderers read this list, so what it rejects is rejected for either CLI."""
    servers = cli_config.load_mcp_servers(
        _write_mcp_config(
            tmp_path,
            {
                "web": {"url": "https://mcp.example.invalid/x", "headers": {"Authorization": "Bearer ${TOKEN}"}},
                "local": {"command": "node", "args": ["srv.js"], "env": {"MODE": "fast"}},
            },
        )
    )

    web, local = servers
    assert web.is_http and web.url == "https://mcp.example.invalid/x"
    assert web.headers == (("Authorization", "Bearer ${TOKEN}"),)
    assert not local.is_http and local.command == "node" and local.args == ("srv.js",)
    assert local.env == (("MODE", "fast"),)


@pytest.mark.parametrize(
    ("server", "message"),
    [
        ({"type": "sse", "url": "https://x.invalid"}, "unsupported transport"),
        ({"url": "https://x.invalid", "command": "node", "type": "http", "extra": 1}, "unsupported HTTP fields"),
        ({"url": "ftp://x.invalid"}, "invalid HTTP URL"),
        ({"url": "https://user:pw@x.invalid"}, "embeds credentials"),
        ({"command": "node", "args": [1]}, "args must be a list of strings"),
        ({"command": "node", "env": {"LD_PRELOAD": "x"}}, "unsafe or invalid env entry"),
    ],
)
def test_load_mcp_servers_rejects_what_no_cli_may_run(tmp_path: Path, server: dict[str, Any], message: str) -> None:
    with pytest.raises(cli_config.SpecialistAgentUnavailableError, match=message):
        cli_config.load_mcp_servers(_write_mcp_config(tmp_path, {"srv": server}))


def test_a_role_past_ascii_reads_back_whole_from_the_codex_config(tmp_path: Path) -> None:
    """A character past the Basic Multilingual Plane would be a JSON surrogate-pair escape, which TOML refuses."""
    role = 'Be naïve 😀 about "quotes" and \\ backslashes\nacross lines.'

    config = write_private_codex_config(codex_home=tmp_path / ".codex", developer_instructions=role, mcp_lines=[])

    assert tomllib.loads(config.read_text(encoding="utf-8"))["developer_instructions"] == role
