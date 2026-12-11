# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the startup-robustness preflight + launch-info wire format (cli.py)."""

from __future__ import annotations

import argparse

import pytest

from hyperloom_common.llm import llm_config
from hyperloom.common.preflight import credentials as cli_credentials
from hyperloom.common.preflight import model_catalog

_OAUTH_ENV = "_".join(("CLAUDE", "CODE", "OAUTH", "TOKEN"))
_OPENAI_KEY = "_".join(("OPENAI", "API", "KEY"))
_ANTHROPIC_KEY = "_".join(("ANTHROPIC", "API", "KEY"))
_ANTHROPIC_TOKEN = "_".join(("ANTHROPIC", "AUTH", "TOKEN"))


# validate_credentials
@pytest.fixture
def clean_creds_env(monkeypatch):
    for var in (
        "OPENAI_BASE_URL",
        "ANTHROPIC_BASE_URL",
        "_".join(("OPENAI", "API", "KEY")),
        "_".join(("ANTHROPIC", "API", "KEY")),
        "_".join(("ANTHROPIC", "AUTH", "TOKEN")),
        _OAUTH_ENV,
        "CLAUDE_CODE_USE_BEDROCK",
    ):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    "env",
    [
        pytest.param({_OPENAI_KEY: "fake-token", "OPENAI_BASE_URL": "https://gateway.example/v1"}, id="single-gateway"),
        pytest.param(
            {"ANTHROPIC_BASE_URL": "https://api.anthropic.com", _ANTHROPIC_KEY: "anthropic-fake-token"},
            id="anthropic-only-entrypoint",
        ),
        pytest.param({_ANTHROPIC_TOKEN: "anthropic-fake-token"}, id="anthropic-auth-token-only"),
        pytest.param({_ANTHROPIC_KEY: "anthropic-fake-token"}, id="official-anthropic-key-only"),
        pytest.param({_OPENAI_KEY: "openai-fake-token"}, id="official-openai-key-only"),
        pytest.param({_OAUTH_ENV: "sk-ant-oat01-fake"}, id="oauth-token-only"),
        pytest.param({"CLAUDE_CODE_USE_BEDROCK": "1"}, id="bedrock-only"),
        pytest.param(
            {_OAUTH_ENV: "sk-ant-oat01-fake", _OPENAI_KEY: "ak-openai", "OPENAI_BASE_URL": "https://gw.example.com/v1"},
            id="oauth-alongside-configured-openai-side",
        ),
        pytest.param(
            {
                "OPENAI_BASE_URL": "https://gw.example.com/v1",
                "ANTHROPIC_BASE_URL": "https://gw.example.com",
                _OPENAI_KEY: "ak-gw",
                _ANTHROPIC_KEY: "ak-gw",
            },
            id="one-gateway-configured-on-both-sides",
        ),
        pytest.param(
            {
                "OPENAI_BASE_URL": "https://api.openai.com/v1",
                _OPENAI_KEY: "sk-openai",
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
                _ANTHROPIC_KEY: "sk-ant",
            },
            id="dual-entry-with-distinct-keys",
        ),
    ],
)
def test_validate_credentials_accepts_each_legal_shape(clean_creds_env, env):
    """Every configured side has its own key, plus its own base URL or the official one that key implies."""
    for name, value in env.items():
        clean_creds_env.setenv(name, value)
    cli_credentials.validate_credentials()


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
        cli_credentials.validate_credentials()
    assert exc_info.value.code == 2
    assert "Conflicting LLM credentials" in capsys.readouterr().err


@pytest.mark.parametrize(
    "anthropic_env",
    [
        pytest.param(("_".join(("ANTHROPIC", "API", "KEY")), "sk-ant-api"), id="api-key"),
        pytest.param((_OAUTH_ENV, "sk-ant-oat01-fake"), id="oauth-token"),
    ],
)
def test_validate_credentials_accepts_implied_endpoints_on_both_sides(clean_creds_env, anthropic_env):
    """A key that implies its own official endpoint never borrows the other side's, so it pairs with a bare OPENAI_API_KEY."""
    clean_creds_env.setenv(*anthropic_env)
    clean_creds_env.setenv("_".join(("OPENAI", "API", "KEY")), "ak-openai")
    cli_credentials.validate_credentials()


def test_validate_credentials_warns_when_api_key_shadows_oauth(clean_creds_env, capsys):
    """The Claude CLI prefers the API key, so the subscription would go unused."""
    clean_creds_env.setenv(_OAUTH_ENV, "sk-ant-oat01-fake")
    clean_creds_env.setenv("_".join(("ANTHROPIC", "API", "KEY")), "sk-ant-api")
    cli_credentials.validate_credentials()
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert _OAUTH_ENV in err
    assert "_".join(("ANTHROPIC", "API", "KEY")) in err


def test_validate_credentials_warns_when_oauth_widens_an_openai_only_deploy(clean_creds_env, capsys):
    """A stray token silently moves orchestration off the configured gateway."""
    clean_creds_env.setenv(_OAUTH_ENV, "sk-ant-oat01-fake")
    clean_creds_env.setenv("_".join(("OPENAI", "API", "KEY")), "ak-openai")
    clean_creds_env.setenv("OPENAI_BASE_URL", "https://gw.example.com/v1")
    cli_credentials.validate_credentials()
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "OPENAI_BASE_URL" in err


def test_validate_credentials_does_not_warn_when_anthropic_side_was_intended(clean_creds_env, capsys):
    """An explicit Anthropic key means the dual-sided shape was deliberate."""
    clean_creds_env.setenv(_OAUTH_ENV, "sk-ant-oat01-fake")
    clean_creds_env.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    clean_creds_env.setenv("_".join(("ANTHROPIC", "API", "KEY")), "sk-ant-api")
    clean_creds_env.setenv("_".join(("OPENAI", "API", "KEY")), "ak-openai")
    clean_creds_env.setenv("OPENAI_BASE_URL", "https://gw.example.com/v1")
    cli_credentials.validate_credentials()
    assert "orchestration runs on the Claude subscription" not in capsys.readouterr().err


def test_validate_credentials_oauth_only_is_not_warned_about(clean_creds_env, capsys):
    clean_creds_env.setenv(_OAUTH_ENV, "sk-ant-oat01-fake")
    cli_credentials.validate_credentials()
    assert "WARNING" not in capsys.readouterr().err


def test_validate_credentials_exits_2_when_no_key(clean_creds_env, capsys):
    """A base URL without any key is rejected."""
    clean_creds_env.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    with pytest.raises(SystemExit) as exc_info:
        cli_credentials.validate_credentials()
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "usable endpoint/key pair" in err


def test_validate_credentials_names_the_missing_pair(clean_creds_env, capsys):
    with pytest.raises(SystemExit):
        cli_credentials.validate_credentials()
    err = capsys.readouterr().err
    missing_line = err.split("Missing required credential(s):")[1].split("\n")[0]
    assert "usable endpoint/key pair" in missing_line
    assert "OPENAI_API_KEY" in missing_line
    assert "CLAUDE_CODE_OAUTH_TOKEN" in missing_line


# resolve_llm_endpoints
@pytest.mark.parametrize(
    ("env", "anthropic_url", "openai_url"),
    [
        pytest.param(
            {_OAUTH_ENV: "sk-ant-oat01-fake"},
            "https://api.anthropic.com",
            "",
            id="oauth-only-implies-official-anthropic",
        ),
        pytest.param(
            {"OPENAI_BASE_URL": "https://gateway.example/v1"},
            "",
            "https://gateway.example/v1",
            id="openai-only-leaves-anthropic-unset",
        ),
        pytest.param(
            {"ANTHROPIC_BASE_URL": "https://gateway.example/anthropic"},
            "https://gateway.example/anthropic",
            "",
            id="anthropic-only-leaves-openai-unset",
        ),
        pytest.param(
            {_ANTHROPIC_KEY: "anthropic-fake-token"}, "https://api.anthropic.com", "", id="official-anthropic-key-only"
        ),
        pytest.param(
            {_OPENAI_KEY: "openai-fake-token"}, "", "https://api.openai.com/v1", id="official-openai-key-only"
        ),
        pytest.param(
            {
                _OPENAI_KEY: "ak-gw",
                _ANTHROPIC_KEY: "ak-gw",
                "OPENAI_BASE_URL": "https://gw.example.com/api/v1/llm-proxy/v1",
                "ANTHROPIC_BASE_URL": "https://gw.example.com/api/v1/llm-proxy",
            },
            "https://gw.example.com/api/v1/llm-proxy",
            "https://gw.example.com/api/v1/llm-proxy/v1",
            id="one-gateway-under-both-names",
        ),
        pytest.param(
            {
                "ANTHROPIC_BASE_URL": "https://deepseek.example/anthropic",
                "OPENAI_BASE_URL": "https://deepseek.example/v1",
            },
            "https://deepseek.example/anthropic",
            "https://deepseek.example/v1",
            id="dual-protocol-gateway-keeps-both-sides",
        ),
        pytest.param(
            {"ANTHROPIC_BASE_URL": "https://api.deepseek.com/anthropic", _ANTHROPIC_KEY: "deepseek-fake-token"},
            "https://api.deepseek.com/anthropic",
            "",
            id="deepseek-anthropic-only-leaves-openai-unset",
        ),
        pytest.param(
            {_ANTHROPIC_KEY: "anthropic-fake-token", _OPENAI_KEY: "openai-fake-token"},
            "https://api.anthropic.com",
            "https://api.openai.com/v1",
            id="both-official-keys-no-urls",
        ),
        pytest.param(
            {"ANTHROPIC_BASE_URL": "https://api.anthropic.com", "OPENAI_BASE_URL": "https://api.openai.com/v1"},
            "https://api.anthropic.com",
            "https://api.openai.com/v1",
            id="both-kept-distinct",
        ),
        pytest.param({}, "", "", id="neither-set-returns-empty"),
    ],
)
def test_resolve_llm_endpoints_reads_each_side_from_its_own_env(clean_creds_env, env, anthropic_url, openai_url):
    """Each side resolves to its own base URL, else to the official one its own key implies, else to nothing."""
    for name, value in env.items():
        clean_creds_env.setenv(name, value)
    assert cli_credentials.resolve_llm_endpoints() == (anthropic_url, openai_url)


def test_openai_key_only_makes_claude_follow_codex_before_preflight(clean_creds_env):
    """Key-only official OpenAI must select Codex orchestration before preflight writes OPENAI_BASE_URL."""
    clean_creds_env.setenv("_".join(("OPENAI", "API", "KEY")), "openai-fake-token")
    assert llm_config.is_openai_only() is True


def test_anthropic_only_makes_codex_follow_claude(clean_creds_env):
    clean_creds_env.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    clean_creds_env.setenv("_".join(("ANTHROPIC", "API", "KEY")), "anthropic-fake-token")
    assert llm_config.is_anthropic_only() is True


# _validate_and_resolve_claude_model catalog candidates
def _record_probed_urls(monkeypatch, catalog: set[str]) -> list[str]:
    probed: list[str] = []

    def fake_probe(*, base_url: str, api_key: str):
        probed.append(base_url)
        return catalog if api_key else None

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", fake_probe)
    return probed


def test_catalog_probe_skips_keyless_anthropic_side_and_uses_the_gateway(clean_creds_env):
    """A stray subscription token must not cost the gateway its verification."""
    clean_creds_env.setenv(_OAUTH_ENV, "sk-ant-oat01-fake")
    clean_creds_env.setenv("_".join(("OPENAI", "API", "KEY")), "ak-openai")
    clean_creds_env.setenv("OPENAI_BASE_URL", "https://gw.example.com/v1")
    probed = _record_probed_urls(clean_creds_env, {"claude-opus-5"})
    args = argparse.Namespace(claude_model="claude-opus-5")

    model_catalog._validate_and_resolve_claude_model(
        args, ("https://api.anthropic.com", "https://gw.example.com/v1"), claude_follows_codex=False
    )

    assert probed == ["https://gw.example.com/v1"]


def test_catalog_probe_keeps_anthropic_side_when_it_has_its_own_key(clean_creds_env):
    """A keyed Anthropic side still owns the Claude catalog, gateway untouched."""
    clean_creds_env.setenv("_".join(("ANTHROPIC", "API", "KEY")), "sk-ant-api")
    clean_creds_env.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    clean_creds_env.setenv("_".join(("OPENAI", "API", "KEY")), "ak-openai")
    clean_creds_env.setenv("OPENAI_BASE_URL", "https://gw.example.com/v1")
    probed = _record_probed_urls(clean_creds_env, {"claude-opus-5"})
    args = argparse.Namespace(claude_model="claude-opus-5")

    model_catalog._validate_and_resolve_claude_model(
        args, ("https://api.anthropic.com", "https://gw.example.com/v1"), claude_follows_codex=False
    )

    assert probed == ["https://api.anthropic.com"]


# clean_stale_aiter_locks
