"""Tests for the pluggable Agent provider registry."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

import kernelforge.agent_backends.codex as codex_backend
import hyperloom_common.entry_points as entry_points
import kernelforge.agent_backends.registry as registry
from kernelforge.agent_backends import (
    AgentCapabilities,
    AgentRuntimeSettings,
    AgentProvider,
    AgentProviderUnavailableError,
    AgentRunResult,
    create_registered_backend,
    get_agent_provider,
    register_agent_provider,
    resolve_agent_runtime,
)
from kernelforge.agent_backends.runtime import agent_runtime
from kernelforge.config import Config


@pytest.fixture(autouse=True)
def _isolate_provider_registry(isolated_provider_registry):
    """Apply the shared registry isolation to every test in this module."""


@pytest.fixture
def only_registered_providers(isolated_provider_registry, monkeypatch):
    """Empty the registry so a test's own registration order is the only order.

    ``select_default_agent_provider`` falls back to registration order when no
    available provider claims the model, so any provider the environment
    happens to make available wins that fallback. A test measuring the order it
    registers itself must therefore not inherit the built-ins: the answer has
    to be the same whether or not the optional claude/codex SDKs are installed.
    """
    monkeypatch.setattr(registry, "_providers", {})


@dataclass
class _FakeBackend:
    """Provide the minimum backend behavior required by registry tests."""

    name: str
    unavailable: bool = False

    def preflight(self) -> None:
        """Fail preflight when the test requests an unavailable provider."""
        if self.unavailable:
            raise AgentProviderUnavailableError(self.name)

    async def run(self, spec, usage=None) -> AgentRunResult:
        """Return a deterministic result for protocol compatibility."""
        return AgentRunResult(text=spec.user_prompt)


def _register_fake(
    name: str,
    *,
    unavailable: bool = False,
    model: str = "fake-model",
) -> AgentProvider:
    """Register and return one deterministic fake provider."""

    def factory(runtime):
        """Construct one fake backend from generic runtime config."""
        return _FakeBackend(name=runtime.provider, unavailable=unavailable)

    provider = AgentProvider(
        name=name,
        factory=factory,
        default_model=model,
        capabilities=AgentCapabilities(resumable=True),
    )
    register_agent_provider(provider)
    return provider


def _register_owning_fake(
    name: str,
    *,
    owns_prefix: str,
    unavailable: bool = False,
    credentialed: bool = False,
) -> AgentProvider:
    """Register a fake provider that claims one model-name prefix."""

    def factory(runtime):
        """Construct one fake backend from generic runtime config."""
        return _FakeBackend(name=runtime.provider, unavailable=unavailable)

    provider = AgentProvider(
        name=name,
        factory=factory,
        default_model=f"{name}-model",
        availability=(lambda: False) if unavailable else (lambda: True),
        credentialed=lambda _env: credentialed,
        owns_model=lambda model, prefix=owns_prefix: model.strip().lower().startswith(prefix),
    )
    register_agent_provider(provider)
    return provider


def test_builtin_model_ownership_predicates() -> None:
    """Recognize each built-in provider's model family without env coupling."""
    claude = get_agent_provider("claude")
    codex = get_agent_provider("codex")
    assert claude.default_model == "claude-opus-5-5"
    assert codex.default_model == "gpt-6-astra"
    assert claude.owns_model("claude-opus-5")
    assert not claude.owns_model("gpt-5.6")
    assert codex.owns_model("gpt-5.6")
    # The gateway's deployment name is suffixed; the family predicate has to
    # keep recognising it or the default id routes to no provider at all.
    assert codex.owns_model("gpt-5.6-sol")
    assert codex.owns_model(codex.default_model)
    assert codex.owns_model("o3-mini")
    assert codex.owns_model("internal-codex-preview")
    assert not codex.owns_model("olmo-7b")
    assert not codex.owns_model("orca-2")
    assert not codex.owns_model("openchat-3.5")
    assert not codex.owns_model("claude-opus-5")
    assert not codex.owns_model("")


def test_provider_probe_failure_does_not_retry_another_model() -> None:
    attempted_models = []

    class Backend(_FakeBackend):
        def probe(self, *, cwd, usage=None):
            del cwd, usage
            attempted_models.append(self.runtime.model)
            raise AgentProviderUnavailableError("model not served")

    def factory(runtime):
        backend = Backend(name=runtime.provider)
        backend.runtime = runtime
        return backend

    register_agent_provider(
        AgentProvider(
            name="modelprobe",
            factory=factory,
            default_model="future-model",
            capabilities=AgentCapabilities(probe=True),
        )
    )
    runtime = resolve_agent_runtime("modelprobe")
    with pytest.raises(AgentProviderUnavailableError, match="model not served"):
        create_registered_backend(runtime, probe_cwd="/tmp")

    assert attempted_models == ["future-model"]


def test_fallback_provider_failure_raises_combined_error() -> None:
    """When both the primary and fallback providers fail, both names are reported."""
    _register_fake("offlinecli", unavailable=True)
    _register_fake("backupcli", unavailable=True)
    runtime = resolve_agent_runtime("offlinecli", settings=AgentRuntimeSettings(fallback_provider="backupcli"))
    with pytest.raises(
        AgentProviderUnavailableError,
        match="offlinecli unavailable:.*fallback backupcli unavailable",
    ):
        create_registered_backend(runtime)


def test_broken_entry_point_is_isolated(monkeypatch) -> None:
    """A plugin that fails to load is recorded and skipped, not raised."""

    class _EntryPoint:
        name = "brokencli"

        @staticmethod
        def load():
            raise RuntimeError("boom")

    class _EntryPoints:
        @staticmethod
        def select(*, group):
            if group == registry.PROVIDER_ENTRY_POINT_GROUP:
                return [_EntryPoint()]
            return []

    monkeypatch.setattr(entry_points.metadata, "entry_points", _EntryPoints)
    monkeypatch.setattr(registry, "_plugins_loaded", False)
    monkeypatch.setattr(registry, "_plugin_errors", {})
    registry.discover_agent_providers(force=True)
    assert "brokencli" in registry._plugin_errors
    with pytest.raises(ValueError, match="plugin error"):
        get_agent_provider("brokencli")


def test_two_entry_points_with_one_name_record_the_second_as_a_plugin_error(monkeypatch) -> None:
    """The helper yields both; the registry keeps the first and records the duplicate."""
    first, second = (AgentProvider(name="dupcli", factory=lambda _runtime: None, default_model="m") for _ in range(2))

    def _entry(provider):
        class _EntryPoint:
            name = "dupcli"

            @staticmethod
            def load():
                return lambda: provider

        return _EntryPoint()

    class _EntryPoints:
        @staticmethod
        def select(*, group):
            return [_entry(first), _entry(second)] if group == registry.PROVIDER_ENTRY_POINT_GROUP else []

    monkeypatch.setattr(entry_points.metadata, "entry_points", _EntryPoints)
    monkeypatch.setattr(registry, "_plugins_loaded", False)
    monkeypatch.setattr(registry, "_plugin_errors", {})
    monkeypatch.setattr(registry, "_providers", {})
    registry.discover_agent_providers(force=True)
    assert registry._providers["dupcli"] is first
    assert "already registered" in registry._plugin_errors["dupcli"]


def test_a_plugin_does_not_outrank_a_provider_whose_credential_is_absent(
    only_registered_providers,
) -> None:
    """A plugin declares no credential, so it must not take an unconfigured box.

    The credential key leads the ranking, so answering it optimistically for a
    provider that cannot be asked would hand ``auto`` to whichever plugin
    happens to be installed on every box without a first-party key.
    """
    register_agent_provider(
        AgentProvider(
            name="firstparty",
            factory=lambda runtime: _FakeBackend(name=runtime.provider),
            default_model="firstparty-model",
            credentialed=lambda env: False,
        )
    )
    _register_fake("vendorcli")
    assert registry.select_default_agent_provider().name == "firstparty"


def test_a_provider_whose_check_raises_is_skipped(only_registered_providers) -> None:
    """A raising provider predicate counts as "no" instead of breaking the selection."""

    def _broken(_model):
        raise RuntimeError("model table unreadable")

    register_agent_provider(
        AgentProvider(
            name="brokencli",
            factory=lambda runtime: _FakeBackend(name=runtime.provider),
            default_model="broken-model",
            owns_model=_broken,
        )
    )
    _register_owning_fake("goodcli", owns_prefix="good")

    assert registry.select_default_agent_provider("good-1").name == "goodcli"


def test_custom_provider_uses_generic_runtime() -> None:
    """Construct a custom backend without changing any core dispatch code."""
    _register_fake("testcli")
    runtime = resolve_agent_runtime(
        "testcli", settings=AgentRuntimeSettings(executable="/tmp/testcli", timeout_sec=77, options={"flag": "value"})
    )

    backend = create_registered_backend(runtime)

    assert backend.name == "testcli"
    assert backend.runtime == runtime
    assert backend.capabilities.resumable
    assert runtime.model == "fake-model"
    assert runtime.options == {"flag": "value"}


def test_external_entry_point_provider_is_discovered(monkeypatch) -> None:
    """Load a provider through the public Python entry-point contract."""

    def external_factory(runtime):
        """Construct one backend loaded from an external entry point."""
        return _FakeBackend(runtime.provider)

    provider = AgentProvider(
        name="externalcli",
        factory=external_factory,
        default_model="external-model",
    )

    class _EntryPoint:
        """Model the importlib metadata entry-point surface used by registry."""

        name = "externalcli"

        @staticmethod
        def load():
            """Return the external provider factory."""
            return lambda: provider

    class _EntryPoints:
        """Return only entries belonging to the requested provider group."""

        @staticmethod
        def select(*, group):
            """Filter fake entries by the public provider group."""
            assert group == registry.PROVIDER_ENTRY_POINT_GROUP
            return [_EntryPoint()]

    monkeypatch.setattr(entry_points.metadata, "entry_points", _EntryPoints)
    monkeypatch.setattr(registry, "_plugins_loaded", False)

    assert get_agent_provider("externalcli") is provider


@pytest.mark.parametrize(
    ("backend", "fallback"),
    [("nosuchcli", ""), ("claude", "nosuchcli")],
)
def test_an_unregistered_provider_is_refused_when_its_runtime_is_resolved(backend, fallback) -> None:
    """Config holds the names as data; resolving the runtime is where an unknown one is refused."""
    config = Config(agent_backend=backend, agent_fallback_provider=fallback)

    with pytest.raises(ValueError, match="unknown agent provider 'nosuchcli'"):
        agent_runtime(config)


def test_builtin_codex_uses_generic_fallback_on_preflight(monkeypatch) -> None:
    """Apply the same registry fallback path to a built-in CLI provider."""
    monkeypatch.setattr(codex_backend, "_load_codex_sdk", object)
    _register_fake("codexbackup", model="fallback-model")
    runtime = resolve_agent_runtime(
        "codex",
        settings=AgentRuntimeSettings(executable="/tmp/definitely-missing-codex", fallback_provider="codexbackup"),
    )

    backend = create_registered_backend(runtime)

    assert backend.name == "codexbackup"
    assert "not executable" in backend.fallback_reason
