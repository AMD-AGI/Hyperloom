# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for gateway attribution headers."""

from __future__ import annotations

import json

import pytest

from hyperloom_common.llm import llm_attribution
from hyperloom_common.llm.llm_attribution import AttributionHeader
from hyperloom_common.llm.llm_headers import parse_custom_headers

_ATTR = llm_attribution.ATTRIBUTION_ENV
_CLAW = llm_attribution.CLAW_SESSION_ID_ENV
_ANTHROPIC = llm_attribution.ANTHROPIC_CUSTOM_HEADERS_ENV
_OPENAI = llm_attribution.OPENAI_CUSTOM_HEADERS_ENV


@pytest.fixture(autouse=True)
def _reset_published_phase() -> None:
    """Keep the process-wide phase from leaking between tests."""
    llm_attribution.set_current_phase("")


@pytest.fixture
def shapes(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Register a preset exercising every value shape; return its environment."""
    monkeypatch.setitem(
        llm_attribution.PRESETS,
        "shapes",
        (
            AttributionHeader("x-combined", "combined", ("session", "component", "phase")),
            AttributionHeader("x-raw", "raw", ("session", "component")),
        ),
    )
    return {_ATTR: "shapes", _CLAW: "claw-abc"}


def _env(**overrides: str) -> dict[str, str]:
    """An environment selecting the LiteLLM preset with a session id."""
    return {_ATTR: "litellm", _CLAW: "claw-abc", **overrides}


class TestUnselected:
    """An operator who selects no gateway must observe no change at all."""

    def test_unknown_gateway_emits_nothing(self) -> None:
        assert llm_attribution.call_headers(component="geak", env=_env(**{_ATTR: "nope"})) == {}


class TestValueShapes:
    """Gateways disagree about the shape of a value, not about its content."""

    def test_raw_omits_the_field_prefix(self, shapes: dict[str, str]) -> None:
        # An identifier slot wants the value itself, not "session=<id>".
        assert llm_attribution.call_headers(component="geak", env=shapes)["x-raw"] == "claw-abc"


class TestPresets:
    """Presets are the whole configuration surface, so they are checked here."""

    @pytest.mark.parametrize(
        ("header", "reason"),
        [
            (AttributionHeader("x litellm tags", "combined", ("session",)), "not a TOML bare key"),
            (AttributionHeader("x-litellm-tags", "sentence", ("session",)), "unknown shape"),
            (AttributionHeader("x-litellm-tags", "combined", ()), "selects no fields"),
        ],
    )
    def test_an_unusable_preset_header_is_refused(self, header: AttributionHeader, reason: str) -> None:
        """Adding a gateway is the only way to reach these, so they fail loudly."""
        with pytest.raises(ValueError, match=reason):
            llm_attribution._validate_presets({"acme": (header,)})


class TestOpenAIFallbackIsNotBroken:
    """resolve_openai_client_config reads Anthropic headers only while the OpenAI variable parses empty; creating it would drop gateway auth."""

    def test_existing_openai_variable_is_still_enriched(self) -> None:
        env = {_ANTHROPIC: "Ocp-Apim-Subscription-Key: secret", _OPENAI: "X-Other: 1"}
        llm_attribution.inject_env(env, component="geak", source=_env())
        parsed = parse_custom_headers(env[_OPENAI], env={})
        assert parsed["X-Other"] == "1"
        assert "x-litellm-tags" in parsed


class TestNestedInjectionRefines:
    """A child names itself and keeps the ambient fields it cannot restate."""

    #: A child environment as it reaches the second process: gateway auth the
    #: operator set, plus the tag its parent wrote on the way out.
    def _spawned(self, **parent: str) -> dict[str, str]:
        """Return a child env carrying a parent's tag, with this process reset."""
        child = {_ANTHROPIC: "Ocp-Apim-Subscription-Key: secret"}
        llm_attribution.set_current_phase("KERNEL_AGENT")
        llm_attribution.inject_env(
            child,
            component="forge",
            operation="forge_loop",
            source=_env(),
            **parent,
        )
        # The child is a new interpreter: no published phase, no session id, and CLAW_SESSION_ID is on no env_safety
        # allowlist so it does not travel.
        llm_attribution.set_current_phase("")
        return child

    def _tags(self, child: dict[str, str]) -> str:
        """The tag value the child would send."""
        return parse_custom_headers(child[_ANTHROPIC], env={})["x-litellm-tags"]

    def test_an_explicit_phase_replaces_the_inherited_one_and_an_empty_one_removes_it(self) -> None:
        replaced, removed = self._spawned(), self._spawned()
        llm_attribution.inject_env(replaced, component="fusion", phase="CLOSE", source={_ATTR: "litellm"})
        llm_attribution.inject_env(removed, component="fusion", phase="", source={_ATTR: "litellm"})
        assert self._tags(replaced) == "application=hyperloom,session=claw-abc,component=fusion,phase=CLOSE"
        assert self._tags(removed) == "application=hyperloom,session=claw-abc,component=fusion"

    def test_json_form_is_read_back_without_expanding_its_reference(self) -> None:
        child = {_ANTHROPIC: json.dumps({"Ocp-Apim-Subscription-Key": "${GATEWAY_KEY}"})}
        llm_attribution.set_current_phase("KERNEL_AGENT")
        llm_attribution.inject_env(child, component="forge", source=_env())
        llm_attribution.set_current_phase("")
        llm_attribution.inject_env(child, component="fusion", source={_ATTR: "litellm"})
        decoded = json.loads(child[_ANTHROPIC])
        assert decoded["Ocp-Apim-Subscription-Key"] == "${GATEWAY_KEY}"
        assert "phase=KERNEL_AGENT" in decoded["x-litellm-tags"]


class TestSelfInjectionDoesNotAccumulate:
    """Writing the tag into our own environment must not pin ambient state."""

    def _tags(self, env: dict[str, str]) -> str:
        return parse_custom_headers(env[_ANTHROPIC], env={})["x-litellm-tags"]

    def test_a_stale_action_does_not_survive_its_scope(self) -> None:
        own = dict(_env())
        with llm_attribution.current_action_scope("kernel_opt"):
            llm_attribution.inject_env(own, component="forge", source=own)
        assert "type=kernel_opt" in self._tags(own)

        llm_attribution.inject_env(own, component="forge", source=own)
        assert "type=" not in self._tags(own)


class TestSdkEnvOverlay:
    """claude_agent_sdk merges options.env over the inherited environment."""

    def test_overlay_reports_only_variables_it_changes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_ATTR, "litellm")
        monkeypatch.setenv(_CLAW, "claw-abc")
        monkeypatch.setenv(_ANTHROPIC, "Ocp-Apim-Subscription-Key: secret")
        monkeypatch.delenv(_OPENAI, raising=False)
        assert set(llm_attribution.sdk_env_overlay(component="framework")) == {_ANTHROPIC}
