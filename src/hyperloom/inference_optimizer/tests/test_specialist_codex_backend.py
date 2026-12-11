# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Specialist Codex CLI and Agent SDK integration."""

from __future__ import annotations

import json
import stat
import subprocess
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from hyperloom_common.llm import llm_config
from hyperloom.common import agent_cli
from hyperloom.common.deadline import Deadline
from hyperloom.common.env_safety import AGENT_CLI_ENV_NAMES, AGENT_CLI_HOST_ENV_NAMES, AGENT_CLI_SECRET_ENV_NAMES

import hyperloom.agent_runtime.agent_cli_config as agent_cli_config
import hyperloom.orchestrator.specialists.subprocess_ as sp
from hyperloom.orchestrator.specialists.subprocess_types import SpecialistSpawn
from hyperloom.inference_optimizer.trace import parse_usage as pu

AGENT_BACKEND_CLAUDE = llm_config.AGENT_BACKEND_CLAUDE
AGENT_BACKEND_CODEX = llm_config.AGENT_BACKEND_CODEX
SpecialistAgentUnavailableError = agent_cli_config.SpecialistAgentUnavailableError
build_specialist_env = agent_cli_config.build_specialist_env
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
    "HYPERLOOM_CODEX_SANDBOX_MODE",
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


def _write_executable(path: Path, body: str) -> Path:
    """Write an executable shell script at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return path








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






















# Codex runtime resolution


def test_resolve_codex_executable_prefers_explicit_then_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit config wins, then ``codex`` on PATH, then the SDK's runtime."""
    assert agent_cli.resolve_codex_executable("/opt/custom/codex") == "/opt/custom/codex"

    bin_dir = tmp_path / "bin"
    on_path = _write_executable(bin_dir / "codex", "#!/usr/bin/env bash\nexit 0\n")
    monkeypatch.setenv("PATH", str(bin_dir))
    assert agent_cli.resolve_codex_executable() == str(on_path)


def test_resolve_claude_executable_prefers_the_pin_then_the_record_then_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HYPERLOOM_CLAUDE_CLI_PATH wins, then the installer's GEAK_CLAUDE_BIN record, then ``claude`` on PATH."""
    pinned = _write_executable(tmp_path / "pin" / "claude", "#!/usr/bin/env bash\nexit 0\n")
    recorded = _write_executable(tmp_path / "local" / "claude", "#!/usr/bin/env bash\nexit 0\n")
    on_path = _write_executable(tmp_path / "bin" / "claude", "#!/usr/bin/env bash\nexit 0\n")
    monkeypatch.setenv("PATH", str(on_path.parent))
    monkeypatch.setenv("HYPERLOOM_CLAUDE_CLI_PATH", str(pinned))
    monkeypatch.setenv("GEAK_CLAUDE_BIN", str(recorded))
    assert agent_cli.resolve_claude_executable() == str(pinned)

    monkeypatch.delenv("HYPERLOOM_CLAUDE_CLI_PATH")
    assert agent_cli.resolve_claude_executable() == str(recorded)

    monkeypatch.delenv("GEAK_CLAUDE_BIN")
    assert agent_cli.resolve_claude_executable() == str(on_path)


def test_resolve_claude_executable_reports_absence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing or non-executable pin resolves to nothing rather than a name that cannot run."""
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.delenv("HYPERLOOM_CLAUDE_CLI_PATH", raising=False)
    monkeypatch.delenv("GEAK_CLAUDE_BIN", raising=False)
    assert agent_cli.resolve_claude_executable() == ""

    not_executable = tmp_path / "claude"
    not_executable.write_text("", encoding="utf-8")
    monkeypatch.setenv("HYPERLOOM_CLAUDE_CLI_PATH", str(not_executable))
    monkeypatch.setenv("GEAK_CLAUDE_BIN", str(not_executable))
    assert agent_cli.resolve_claude_executable() == ""


def test_resolve_codex_executable_falls_back_to_the_sdk_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pod that never ran the npm install still finds the pinned runtime."""
    monkeypatch.setenv("PATH", "/nonexistent")
    resolved = agent_cli.resolve_codex_executable()
    # The SDK runtime is an install-time dependency of ``openai-codex``; when it is absent the resolver reports that
    # rather than guessing a name.
    if resolved:
        assert Path(resolved).exists()
        assert Path(resolved).name == "codex"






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

    lines, additions = agent_cli_config.codex_mcp_config(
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
    servers = agent_cli_config.load_mcp_servers(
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
    with pytest.raises(agent_cli_config.SpecialistAgentUnavailableError, match=message):
        agent_cli_config.load_mcp_servers(_write_mcp_config(tmp_path, {"srv": server}))
