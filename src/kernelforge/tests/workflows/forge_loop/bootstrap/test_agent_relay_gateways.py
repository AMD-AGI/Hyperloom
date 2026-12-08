"""Relay profiles reach a gateway only through their own provider's line."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import kernelforge.agent_backends.claude as claude_module
from kernelforge.agent_backends.base import AgentRuntimeConfig
from kernelforge.workflows.forge_loop.bootstrap.relay import config_for_profile
from kernelforge.config import Config
from kernelforge.workflows.forge_loop.search.agent_relay import AgentProfile

_LINE_ENV = (
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_CUSTOM_HEADERS",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_CUSTOM_HEADERS",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
)

_CLAUDE = AgentProfile("claude", "claude", "claude-opus-5")
_CODEX = AgentProfile("codex", "codex", "gpt-6-astra")


@pytest.fixture
def clean_env(monkeypatch):
    for name in _LINE_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _anthropic_line(env) -> None:
    env.setenv("ANTHROPIC_BASE_URL", "https://gw.example/llm-proxy")
    env.setenv("ANTHROPIC_AUTH_TOKEN", "anthropic-secret")
    env.setenv("ANTHROPIC_CUSTOM_HEADERS", "user: jiaqliu\nAuthorization: Bearer other")


def _openai_line(env) -> None:
    env.setenv("OPENAI_BASE_URL", "https://gw.example/llm-proxy/v1")
    env.setenv("OPENAI_API_KEY", "openai-secret")
    env.setenv("OPENAI_CUSTOM_HEADERS", "user: jiaqliu\nx-api-key: other")


@pytest.mark.parametrize(
    ("configure", "profile", "primary"),
    [(_anthropic_line, _CODEX, "claude"), (_openai_line, _CLAUDE, "codex")],
    ids=["codex-beside-an-anthropic-line", "claude-beside-an-openai-line"],
)
def test_a_relay_profile_never_borrows_the_other_line(clean_env, tmp_path, configure, profile, primary):
    configure(clean_env)
    config = Config(workspace=str(tmp_path), agent_backend=primary, agent_options={"primary_only": True})

    assert config_for_profile(config, profile, primary_provider=primary).agent_options == {}


def test_primary_keeps_its_own_options_and_never_borrows(clean_env, tmp_path):
    _openai_line(clean_env)
    config = Config(workspace=str(tmp_path), agent_backend="claude", agent_options={"claude_only": True})

    assert config_for_profile(config, _CLAUDE, primary_provider="claude").agent_options == {"claude_only": True}


def test_claude_probe_reaches_the_endpoint_its_runtime_names(clean_env, monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["env"] = kwargs.get("env")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"result": "OK"}), stderr="")

    monkeypatch.setattr(claude_module.subprocess, "run", fake_run)
    backend = claude_module.ClaudeBackend(
        AgentRuntimeConfig(
            provider="claude",
            model="claude-opus-5",
            options={"env": {"ANTHROPIC_BASE_URL": "https://gw.example/llm-proxy"}},
        )
    )

    backend.probe(cwd=".")

    assert captured["env"]["ANTHROPIC_BASE_URL"] == "https://gw.example/llm-proxy"


def test_claude_probe_inherits_the_process_environment_without_runtime_env(clean_env, monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["env"] = kwargs.get("env", "unset")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"result": "OK"}), stderr="")

    monkeypatch.setattr(claude_module.subprocess, "run", fake_run)
    claude_module.ClaudeBackend(AgentRuntimeConfig(provider="claude", model="claude-opus-5")).probe(cwd=".")

    assert captured["env"] is None
