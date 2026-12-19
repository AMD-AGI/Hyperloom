# Copyright Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for free-form Supervisor persistence and backend routing."""

from __future__ import annotations

import asyncio

import pytest

from kernelforge.agent_backends.base import (
    AgentCapabilities,
    AgentProviderUnavailableError,
    AgentRunResult,
    AgentRunSpec,
)
from kernelforge.config import Config
from kernelforge.workflows.forge_loop.roles.supervisor import (
    SupervisorBackendFailure,
    make_supervisor_fn,
)

_GATEWAY_ENV = (
    "OPENAI_BASE_URL",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_CUSTOM_HEADERS",
    "SAFE_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_CUSTOM_HEADERS",
)


def _provider_overrides() -> tuple[str, ...]:
    from kernelforge.agent_backends.codex import _provider_config

    return _provider_config().overrides


def test_the_codex_gateway_is_the_openai_line_alone(monkeypatch):
    """Codex speaks the OpenAI-compatible protocol, so only OPENAI_* applies."""
    from kernelforge.agent_backends.codex import CodexUnavailableError

    for k in _GATEWAY_ENV:
        monkeypatch.delenv(k, raising=False)
    # A complete Anthropic line belongs to Claude and does not enable this one; a retired key is no key.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gw.example/api/v1/llm-proxy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "user: alice")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://direct/v1")
    monkeypatch.setenv("SAFE_API_KEY", "safe")
    with pytest.raises(CodexUnavailableError, match="OPENAI_API_KEY"):
        _provider_overrides()

    monkeypatch.setenv("OPENAI_API_KEY", "openai")
    overrides = _provider_overrides()
    assert 'model_providers.forge.base_url="https://direct/v1"' in overrides
    assert not any("alice" in o or "env_http_headers" in o for o in overrides)


def test_provider_overrides_forward_every_header_by_variable_name(monkeypatch):
    """All of the provider's headers reach codex, and no secret is copied into its config."""
    for k in _GATEWAY_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://direct/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "openai")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "user: alice\nOcp-Apim-Subscription-Key: ${OPENAI_API_KEY}")

    overrides = _provider_overrides()

    assert 'model_providers.forge.env_key="OPENAI_API_KEY"' in overrides
    assert 'model_providers.forge.env_http_headers.Ocp-Apim-Subscription-Key="OPENAI_API_KEY"' in overrides
    assert any(o.startswith("model_providers.forge.env_http_headers.user=") for o in overrides)
    assert not any("openai" in o or "alice" in o for o in overrides)


def test_supervisor_backend_initialization_failure_reaches_the_runner(
    tmp_path,
    monkeypatch,
) -> None:
    """Loop setup never builds the backend; the first review's failure reaches the runner's review boundary."""
    calls = 0

    def unavailable_factory(runtime, **_kwargs):
        """Simulate unavailable primary and fallback providers."""
        nonlocal calls
        calls += 1
        raise AgentProviderUnavailableError("codex unavailable; fallback claude unavailable")

    monkeypatch.setattr(
        "kernelforge.agent_backends.registry.create_registered_backend",
        unavailable_factory,
    )
    config = Config(
        workspace=str(tmp_path),
        agent_backend="codex",
        agent_model="gpt-5.3-codex",
        agent_precheck=False,
        agent_fallback_provider="claude",
    )

    supervisor_fn = make_supervisor_fn(
        gpu_target="gfx942",
        program_md="Optimize the kernel.",
        backend="codex",
        config=config,
    )

    assert calls == 0
    with pytest.raises(AgentProviderUnavailableError, match="^codex unavailable; fallback claude unavailable$"):
        asyncio.run(
            supervisor_fn(
                digest="iteration stalled",
                reason="plateau",
                workspace=str(tmp_path),
            )
        )
    assert calls == 1
    assert getattr(supervisor_fn, "backend_name") == "codex"


def test_supervisor_api_failure_is_not_parsed_or_repaired(
    tmp_path,
    monkeypatch,
) -> None:
    calls = 0

    class ApiFailureBackend:
        name = "codex"

        async def run(self, spec, usage=None):
            nonlocal calls
            calls += 1
            return AgentRunResult(
                text="SDK error text is not a Supervisor Ruling.",
                end_reason="api_error",
                stderr_tail="gateway unavailable",
            )

    def fake_factory(runtime, **_kwargs):
        backend = ApiFailureBackend()
        backend.runtime = runtime
        return backend

    monkeypatch.setattr(
        "kernelforge.agent_backends.registry.create_registered_backend",
        fake_factory,
    )
    supervisor_fn = make_supervisor_fn(
        gpu_target="gfx942",
        config=Config(
            workspace=str(tmp_path),
            agent_backend="codex",
            agent_model="gpt-codex-test",
            agent_precheck=False,
        ),
    )

    with pytest.raises(SupervisorBackendFailure, match="^gateway unavailable$"):
        asyncio.run(
            supervisor_fn(
                digest="iteration stalled",
                reason="plateau",
                workspace=str(tmp_path),
                iteration=4,
            )
        )

    assert calls == 1
    supervisor_dir = tmp_path / "forge_experiments" / "supervisor"
    record = (supervisor_dir / "intervention_iter_004.md").read_text(encoding="utf-8")
    assert "(failed — SupervisorBackendFailure: gateway unavailable)" in record
    assert "SDK error text" not in record
    assert not (supervisor_dir / "latest.md").exists()


def test_supervisor_provider_switch_clears_backend_specific_runtime(
    tmp_path,
    monkeypatch,
):
    """Do not pass a failed implementer's executable or options into its fallback."""
    captured = {}

    class FakeClaudeBackend:
        """Expose the resolved fallback runtime."""

        name = "claude"

        async def run(
            self,
            spec: AgentRunSpec,
            usage=None,
        ) -> AgentRunResult:
            """Return one empty best-effort Supervisor response."""
            return AgentRunResult()

    def fake_factory(runtime, **_kwargs):
        """Capture the runtime selected for the Supervisor."""
        captured["runtime"] = runtime
        backend = FakeClaudeBackend()
        backend.runtime = runtime
        return backend

    monkeypatch.setattr(
        "kernelforge.agent_backends.registry.create_registered_backend",
        fake_factory,
    )
    config = Config(
        agent_backend="codex",
        agent_cli="/opt/bin/codex",
        agent_precheck=False,
        agent_fallback_provider="claude",
        agent_options={"codex_only": True},
    )

    supervisor_fn = make_supervisor_fn(gpu_target="gfx942", backend="claude", config=config)
    asyncio.run(
        supervisor_fn(
            digest="iteration stalled",
            reason="plateau",
            workspace=str(tmp_path),
        )
    )

    runtime = captured["runtime"]
    assert runtime.provider == "claude"
    assert runtime.executable == ""
    assert runtime.options == {}


def test_codex_supervisor_uses_shared_backend_config_and_usage(
    tmp_path,
    monkeypatch,
):
    """Pass model, safety, timeout, effort, and usage through AgentBackend."""
    captured: dict[str, object] = {}

    class FakeCodexBackend:
        """Capture one normalized Supervisor run."""

        name = "codex"
        capabilities = AgentCapabilities()

        async def run(
            self,
            spec: AgentRunSpec,
            usage=None,
        ) -> AgentRunResult:
            """Record the spec and usage accumulator."""
            captured["spec"] = spec.resolved(self.runtime)
            captured["usage"] = usage
            return AgentRunResult(
                text=(
                    "# Current ruling\n\n"
                    "The fused merge remains untested. Revisit it with "
                    "race-free shared-memory staging."
                )
            )

    def fake_factory(runtime, **kwargs):
        """Capture one registered runtime and return the fake backend."""
        captured["runtime"] = runtime
        captured["factory_kwargs"] = kwargs
        backend = FakeCodexBackend()
        backend.runtime = runtime
        return backend

    monkeypatch.setattr(
        "kernelforge.agent_backends.registry.create_registered_backend",
        fake_factory,
    )
    config = Config(
        workspace=str(tmp_path),
        agent_backend="codex",
        agent_model="gpt-codex-supervisor-test",
        agent_sandbox_mode="bypass",
        agent_timeout_sec=77,
        agent_reasoning_effort="medium",
        agent_precheck=False,
        agent_fallback_provider="",
    )
    usage = object()
    supervisor_fn = make_supervisor_fn(
        gpu_target="gfx942",
        program_md="Optimize the kernel.",
        backend="codex",
        config=config,
        usage=usage,
    )

    reply = asyncio.run(
        supervisor_fn(
            digest="iteration stalled",
            reason="plateau",
            workspace=str(tmp_path),
        )
    )

    spec = captured["spec"]
    runtime = captured["runtime"]
    assert isinstance(spec, AgentRunSpec)
    assert runtime.provider == "codex"
    assert runtime.sandbox_mode == "bypass"
    assert captured["factory_kwargs"] == {}
    assert captured["usage"] is usage
    assert spec.model == "gpt-codex-supervisor-test"
    assert spec.timeout_sec == 77
    # ``agent_reasoning_effort="medium"`` is the operator's value and it wins.
    assert spec.reasoning_effort == "medium"
    assert spec.writable is False
    assert spec.protected_globs == ["*"]
    assert spec.provider_options == {}
    assert spec.tool_policy.read is True
    assert spec.tool_policy.write is False
    assert reply.startswith("# Current ruling")
    assert "race-free shared-memory staging" in reply
    assert getattr(supervisor_fn, "backend_name") == "codex"
