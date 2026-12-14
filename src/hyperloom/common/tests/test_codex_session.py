# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract tests for the shared Codex Agent SDK loader and gateway settings."""

from __future__ import annotations

import json
import sys

import pytest

from hyperloom.common import codex_session as cs

_CODEX_ENV = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_CUSTOM_HEADERS",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_CUSTOM_HEADERS",
    "LLM_GATEWAY_KEY",
)

_SECRET = "sk-do-not-leak-this-value"


@pytest.fixture(autouse=True)
def _clear_codex_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test from a known-empty Codex environment."""
    for name in _CODEX_ENV:
        monkeypatch.delenv(name, raising=False)


def _gateway_env(**extra: str) -> dict[str, str]:
    """Build a minimal OpenAI-compatible gateway environment."""
    env = {
        "OPENAI_API_KEY": _SECRET,
        "OPENAI_BASE_URL": "https://gateway.example/api/v1/llm-proxy/Unified/v1",
    }
    env.update(extra)
    return env


def _override_value(overrides: tuple[str, ...], key: str) -> str:
    """Return the value of one ``key=value`` Codex override."""
    for override in overrides:
        name, sep, value = override.partition("=")
        if sep and name == key:
            return value
    raise AssertionError(f"override {key!r} not found in {overrides!r}")


# --------------------------------------------------------------------------- # Gateway override construction
# --------------------------------------------------------------------------- #


def test_provider_overrides_pass_the_key_env_name_not_its_value():
    """The API key must reach Codex by variable NAME only."""
    overrides = cs.resolve_codex_provider_config(env=_gateway_env()).overrides

    assert _override_value(overrides, "model_providers.hyperloom.env_key") == '"OPENAI_API_KEY"'
    assert not any(_SECRET in override for override in overrides)


def test_provider_overrides_select_the_responses_wire_api():
    """Codex talks to the gateway over the OpenAI Responses protocol."""
    overrides = cs.resolve_codex_provider_config(env=_gateway_env()).overrides

    assert _override_value(overrides, "model_provider") == '"hyperloom"'
    assert _override_value(overrides, "model_providers.hyperloom.wire_api") == '"responses"'
    assert (
        _override_value(overrides, "model_providers.hyperloom.base_url")
        == '"https://gateway.example/api/v1/llm-proxy/Unified/v1"'
    )
    assert _override_value(overrides, "model_providers.hyperloom.name") == '"hyperloom"'


def test_resolved_provider_config_keeps_literal_header_values_out_of_overrides():
    """Literal gateway headers travel through private child env variables."""
    env = _gateway_env(OPENAI_CUSTOM_HEADERS="user: ntid42")
    original = dict(env)

    resolved = cs.resolve_codex_provider_config(env=env)

    header_env_name = json.loads(_override_value(resolved.overrides, "model_providers.hyperloom.env_http_headers.user"))
    assert header_env_name.startswith("HYPERLOOM_CODEX_HTTP_HEADER_")
    assert dict(resolved.env_additions) == {header_env_name: "ntid42"}
    assert not any("ntid42" in override for override in resolved.overrides)
    assert env == original


def test_resolved_provider_config_references_existing_env_for_derived_header_secret():
    """An exact ``${VAR}`` header reference stays name-based end to end."""
    env = _gateway_env(
        OPENAI_CUSTOM_HEADERS="Ocp-Apim-Subscription-Key: ${OPENAI_API_KEY}",
    )

    resolved = cs.resolve_codex_provider_config(env=env)

    assert (
        _override_value(
            resolved.overrides,
            "model_providers.hyperloom.env_http_headers.Ocp-Apim-Subscription-Key",
        )
        == '"OPENAI_API_KEY"'
    )
    assert resolved.env_additions == ()
    assert not any(_SECRET in override for override in resolved.overrides)


def test_an_anthropic_side_endpoint_is_not_a_codex_gateway():
    """The OpenAI side reads only its own variables: an Anthropic endpoint and its headers are never borrowed."""
    env = {
        "OPENAI_API_KEY": _SECRET,
        "ANTHROPIC_BASE_URL": "https://gateway.example/api/v1/llm-proxy/Anthropic",
        "ANTHROPIC_CUSTOM_HEADERS": "Ocp-Apim-Subscription-Key: ${OPENAI_API_KEY}",
    }

    with pytest.raises(cs.CodexSessionUnavailableError, match="OPENAI_BASE_URL is not set"):
        cs.resolve_codex_provider_config(env=env)


def test_provider_overrides_reject_a_header_codex_cannot_express():
    """A header name outside the TOML bare-key charset must fail loudly."""
    with pytest.raises(cs.CodexSessionUnavailableError, match="not a valid Codex config key"):
        cs.resolve_codex_provider_config(env=_gateway_env(OPENAI_CUSTOM_HEADERS="x.api.key: value"))


def test_provider_overrides_require_an_explicit_base_url():
    """Codex needs the gateway endpoint; guessing one would misroute traffic."""
    with pytest.raises(cs.CodexSessionUnavailableError, match="OPENAI_BASE_URL"):
        cs.resolve_codex_provider_config(env={"OPENAI_API_KEY": _SECRET})


def test_provider_overrides_require_a_credential():
    """A missing credential fails before the SDK spends a turn.

    ``LLM_GATEWAY_KEY`` is retired, so a host carrying only that name counts as
    uncredentialed rather than as a gateway deployment.
    """
    with pytest.raises(cs.CodexSessionUnavailableError, match="OPENAI_API_KEY"):
        cs.resolve_codex_provider_config(
            env={
                "OPENAI_BASE_URL": "https://gateway.example/Unified/v1",
                "LLM_GATEWAY_KEY": _SECRET,
            }
        )


def test_env_key_is_openai_api_key():
    """Codex reads its key from OPENAI_API_KEY."""
    overrides = cs.resolve_codex_provider_config(env=_gateway_env(LLM_GATEWAY_KEY="b")).overrides

    assert _override_value(overrides, "model_providers.hyperloom.env_key") == '"OPENAI_API_KEY"'


# --------------------------------------------------------------------------- # SDK loading
# --------------------------------------------------------------------------- #


def test_load_codex_sdk_reports_a_missing_install(monkeypatch):
    """A missing SDK must name the package and how to install it."""
    monkeypatch.setitem(sys.modules, "openai_codex", None)

    with pytest.raises(cs.CodexSessionUnavailableError, match="openai_codex is not installed"):
        cs.load_codex_sdk()


def test_load_codex_sdk_returns_the_installed_module():
    """The happy path hands back the real SDK module."""
    sdk = pytest.importorskip("openai_codex")

    assert cs.load_codex_sdk() is sdk
