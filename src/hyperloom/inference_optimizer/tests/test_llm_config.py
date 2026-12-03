# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ast
import json
import logging
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

import hyperloom
from hyperloom_common.llm import llm_config
from hyperloom_common.llm.llm_config import (
    ANTHROPIC_CREDENTIAL_ENV_ORDER,
    DEFAULT_ANTHROPIC_VERSION,
    LLMConfigError,
    chat_completion,
    apply_reasoning_effort,
    build_http_timeout,
    claude_sdk_env_options,
    get_anthropic_client,
    get_async_anthropic_client,
    get_async_openai_client,
    get_openai_client,
    provider_model_defaults,
    resolve_openai_client_config,
)

_LEGACY_KEY = "_".join(("DEEPSEEK", "API", "KEY"))
_OPENAI_KEY = "_".join(("OPENAI", "API", "KEY"))


def test_apply_reasoning_effort_sends_max_as_the_gateway_level():
    """``max`` is a Claude level this gateway 400s on, so it goes as ``xhigh``."""
    out = apply_reasoning_effort({"model": "m"}, env={"HYPERLOOM_REASONING_EFFORT": "max"})
    assert out["reasoning_effort"] == "xhigh"


_CODEX_ONLY_ENV = {
    "_".join(("OPENAI", "API", "KEY")): "openai-token",
    "OPENAI_BASE_URL": "https://llm-api.amd.com/Unified/v1",
}


def test_codex_only_deployment_is_unchanged():
    """No Anthropic side present: resolution is exactly the explicit OpenAI config."""
    assert resolve_openai_client_config(env=dict(_CODEX_ONLY_ENV)).as_kwargs() == {
        "api_key": "openai-token",
        "base_url": "https://llm-api.amd.com/Unified/v1",
    }


@pytest.mark.parametrize(
    ("claude_sdk", "codex_sdk", "env", "expected"),
    [
        (False, True, {}, llm_config.AGENT_BACKEND_CODEX),
        (True, False, {}, llm_config.AGENT_BACKEND_CLAUDE),
        (True, True, {}, llm_config.AGENT_BACKEND_CLAUDE),
        (True, True, {"OPENAI_API_KEY": "sk"}, llm_config.AGENT_BACKEND_CODEX),
        (True, True, {"ANTHROPIC_API_KEY": "sk"}, llm_config.AGENT_BACKEND_CLAUDE),
        (True, False, {"OPENAI_API_KEY": "sk"}, llm_config.AGENT_BACKEND_CODEX),
        (False, True, {"OPENAI_BASE_URL": "https://gw/v1"}, llm_config.AGENT_BACKEND_CODEX),
        # A retired key names no credential on either side, so the tie falls back to the SDK and Claude keeps it.
        (True, True, {"OPENAI_BASE_URL": "https://gw/v1", "LLM_GATEWAY_KEY": "gw"}, llm_config.AGENT_BACKEND_CLAUDE),
        # The one shape a managed gateway decides: it holds the Anthropic side
        # against a real OpenAI key that would otherwise win on its own.
        (
            True,
            True,
            {"CLAUDE_CODE_USE_BEDROCK": "1", "OPENAI_API_KEY": "sk"},
            llm_config.AGENT_BACKEND_CLAUDE,
        ),
    ],
)
def test_preferred_agent_backend_ranks_credentials_then_sdk(
    monkeypatch: pytest.MonkeyPatch,
    claude_sdk: bool,
    codex_sdk: bool,
    env: dict[str, str],
    expected: str,
) -> None:
    monkeypatch.setattr(llm_config, "claude_agent_sdk_installed", lambda: claude_sdk)
    monkeypatch.setattr(llm_config, "codex_agent_sdk_installed", lambda: codex_sdk)
    assert llm_config.preferred_agent_backend(env) == expected


def test_provider_model_defaults_supplies_a_model_for_a_known_gateway():
    """A gateway serving only its own models must not get the AMD Claude id."""
    defaults = provider_model_defaults(
        {
            "ANTHROPIC_BASE_URL": "https://api.deepseek.com/anthropic",
            "OPENAI_BASE_URL": "https://api.deepseek.com/v1",
            "_".join(("ANTHROPIC", "API", "KEY")): "sk-ds",
            "_".join(("OPENAI", "API", "KEY")): "sk-ds",
        }
    )
    assert defaults == {
        "CLAUDE_MODEL": "deepseek-v4-pro",
        "CODEX_MODEL": "deepseek-v4-pro",
        "GEAK_CLAUDE_MODEL": "deepseek-v4-pro",
    }


def test_provider_model_defaults_resolves_a_retired_config_too():
    """The legacy spelling must reach the same model, without preflight."""
    defaults = provider_model_defaults({_LEGACY_KEY: "sk-ds"})
    assert defaults["CLAUDE_MODEL"] == "deepseek-v4-pro"
    assert defaults["CODEX_MODEL"] == "deepseek-v4-pro"


def test_claude_sdk_env_options_from_deepseek_key_only():
    opts = claude_sdk_env_options(
        model="deepseek-v4-pro",
        env={"_".join(("DEEPSEEK", "API", "KEY")): "deepseek-token"},
    )
    assert opts["setting_sources"] == []
    child_env = opts["env"]
    assert child_env["ANTHROPIC_BASE_URL"] == "https://api.deepseek.com/anthropic"
    assert child_env["_".join(("ANTHROPIC", "API", "KEY"))] == "deepseek-token"
    assert child_env["_".join(("ANTHROPIC", "AUTH", "TOKEN"))] == "deepseek-token"
    assert child_env["ANTHROPIC_MODEL"] == "deepseek-v4-pro"


# ---- client construction (get_openai_client / get_async_openai_client) ----
class _FakeSDKClient:
    """Stand-in for an ``openai`` SDK client class; records its kwargs."""

    kind = ""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeSyncSDKClient(_FakeSDKClient):
    kind = "OpenAI"


class _FakeAsyncSDKClient(_FakeSDKClient):
    kind = "AsyncOpenAI"


def _install_fake_openai_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the lazy ``import openai`` at recording stand-ins."""
    module = types.ModuleType("openai")
    module.OpenAI = _FakeSyncSDKClient
    module.AsyncOpenAI = _FakeAsyncSDKClient
    monkeypatch.setitem(sys.modules, "openai", module)


def test_get_client_omits_timeout_when_unset(monkeypatch):
    """No ``timeout`` kwarg at all, so the SDK applies its own default."""
    _install_fake_openai_sdk(monkeypatch)
    assert "timeout" not in get_async_openai_client(env={_OPENAI_KEY: "tok"}).kwargs


def test_get_client_raises_clearly_without_the_openai_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(LLMConfigError, match="openai SDK not installed"):
        get_async_openai_client(env={_OPENAI_KEY: "tok"})
    with pytest.raises(LLMConfigError, match="openai SDK not installed"):
        get_openai_client(env={_OPENAI_KEY: "tok"})


# ---- Anthropic client construction ----
class _FakeHttpxClient:
    """Stand-in for an ``httpx`` client class; records its kwargs."""

    kind = ""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeSyncHttpxClient(_FakeHttpxClient):
    kind = "Client"


class _FakeAsyncHttpxClient(_FakeHttpxClient):
    kind = "AsyncClient"


def _install_fake_httpx(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the lazy ``import httpx`` at recording stand-ins."""
    module = types.ModuleType("httpx")
    module.Client = _FakeSyncHttpxClient
    module.AsyncClient = _FakeAsyncHttpxClient
    monkeypatch.setitem(sys.modules, "httpx", module)


_ANTHROPIC_KEY = "_".join(("ANTHROPIC", "API", "KEY"))
_ANTHROPIC_TOKEN = "_".join(("ANTHROPIC", "AUTH", "TOKEN"))


def test_get_anthropic_client_timeout_plumbing(monkeypatch):
    _install_fake_httpx(monkeypatch)
    assert "timeout" not in get_anthropic_client(env={_ANTHROPIC_KEY: "k"}).kwargs
    sentinel = object()
    assert get_async_anthropic_client(env={_ANTHROPIC_KEY: "k"}, timeout=sentinel).kwargs["timeout"] is sentinel


def test_get_anthropic_client_requires_a_key(monkeypatch):
    _install_fake_httpx(monkeypatch)
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY"):
        get_anthropic_client(env={"ANTHROPIC_BASE_URL": "https://api.anthropic.com"})


def test_get_anthropic_client_raises_clearly_without_httpx(monkeypatch):
    monkeypatch.setitem(sys.modules, "httpx", None)
    with pytest.raises(LLMConfigError, match="httpx not installed"):
        get_anthropic_client(env={_ANTHROPIC_KEY: "k"})
    with pytest.raises(LLMConfigError, match="httpx not installed"):
        get_async_anthropic_client(env={_ANTHROPIC_KEY: "k"})


# ---- anthropic_completion / aanthropic_completion over the HTTP transport ----
# The streamed reply itself is read in src/hyperloom_common/llm/tests/test_anthropic_messages.py.
_MESSAGE_BODY = {
    "content": [
        {"type": "text", "text": "hello "},
        {"type": "tool_use", "id": "x"},
        {"type": "text", "text": "world"},
    ],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 21, "output_tokens": 7},
}


def _events(body: dict[str, Any]) -> bytes:
    """``body``, a whole Messages reply, as the server-sent events that stream it."""
    events: list[dict[str, Any]] = [{"type": "message_start", "message": {"content": [], "usage": {}}}]
    for index, block in enumerate(body["content"]):
        text = block["type"] == "text"
        events.append(
            {"type": "content_block_start", "index": index, "content_block": {**block, "text": ""} if text else block}
        )
        if text:
            delta = {"type": "text_delta", "text": block["text"]}
            events.append({"type": "content_block_delta", "index": index, "delta": delta})
    events.append({"type": "message_delta", "delta": {"stop_reason": body["stop_reason"]}, "usage": body["usage"]})
    events.append({"type": "message_stop"})
    return b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)


class _FakeAnthropicResponse:
    """One canned reply, streamed as the events of ``body``; a failed ``status_code`` carries ``text`` instead."""

    def __init__(self, *, status_code: int = 200, body: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self._content = text.encode() if status_code >= 400 else _events(body)

    def read(self) -> bytes:
        return self._content

    async def aread(self) -> bytes:
        return self._content

    def iter_bytes(self) -> Any:
        yield self._content

    async def aiter_bytes(self) -> Any:
        yield self._content

    def __enter__(self) -> "_FakeAnthropicResponse":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    async def __aenter__(self) -> "_FakeAnthropicResponse":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _FakeAnthropicTransport:
    """Records ``/v1/messages`` streams; the reply serves ``with`` and ``async with`` alike."""

    def __init__(self, response: Any = None) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def stream(self, method: str, path: str, *, json: Any, **_kw: Any) -> Any:
        self.calls.append({"method": method, "path": path, "json": json})
        return self._response


def test_anthropic_version_is_defined_once_in_llm_config():
    """The header value must live here alone; four modules used to hardcode it."""
    source = Path(llm_config.__file__).read_text(encoding="utf-8")
    assert source.count('"2023-06-01"') == 1
    assert DEFAULT_ANTHROPIC_VERSION == "2023-06-01"


# ---- re-dialling a connection that never came up ----
_PROXY_ENVS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")


def _proxy_env(monkeypatch: pytest.MonkeyPatch, proxy: str | None) -> None:
    """Leave exactly ``proxy`` in the environment, so the client's route is the one the test names."""
    for name in _PROXY_ENVS:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    if proxy is not None:
        monkeypatch.setenv("HTTPS_PROXY", proxy)


def _record_dials(
    monkeypatch: pytest.MonkeyPatch,
    httpx: Any,
    *,
    failures: int,
    failure: type[BaseException] | None = None,
) -> list[Any]:
    """Fail the first ``failures`` dials of a real transport, then answer; returns the requests as they arrive."""
    dials: list[Any] = []
    error = failure or httpx.ConnectError

    def handle_request(self: Any, request: Any) -> Any:
        dials.append(request)
        if len(dials) <= failures:
            raise error("connection refused", request=request)
        return httpx.Response(200, content=_events(_MESSAGE_BODY))

    async def handle_async_request(self: Any, request: Any) -> Any:
        return handle_request(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request)
    monkeypatch.setattr(llm_config, "_ANTHROPIC_CONNECT_BACKOFF_S", 0.0)
    return dials


_GATEWAY_ENV = {_ANTHROPIC_KEY: "k", "ANTHROPIC_BASE_URL": "https://gw.invalid"}
# A whole-call budget short enough that one connect timeout spends it, as a real one does when ``timeout`` is unset.
_BUDGET_S = 0.05


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy", [None, "http://proxy.invalid:8080"])
async def test_aanthropic_messages_redials_the_same_way(monkeypatch, proxy):
    httpx = pytest.importorskip("httpx")
    _proxy_env(monkeypatch, proxy)
    dials = _record_dials(monkeypatch, httpx, failures=llm_config.ANTHROPIC_CONNECT_RETRIES)
    client = get_async_anthropic_client(env=_GATEWAY_ENV)
    assert bool(client._mounts) is (proxy is not None)
    result = await llm_config.aanthropic_messages(client, model="claude")
    assert result.text == "hello world"
    assert len(dials) == llm_config.ANTHROPIC_CONNECT_RETRIES + 1


def test_anthropic_messages_stops_redialling_at_its_deadline(monkeypatch):
    """``timeout_s`` bounds the whole call: with ``timeout`` unset one connect timeout spends the budget, and a POST
    sent after it would bill a completion the reader is already bound to drop."""
    httpx = pytest.importorskip("httpx")
    _proxy_env(monkeypatch, None)
    dials: list[Any] = []

    def handle_request(self: Any, request: Any) -> Any:
        dials.append(request)
        time.sleep(_BUDGET_S)
        raise httpx.ConnectTimeout("connect timed out", request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    started = time.monotonic()
    with pytest.raises(httpx.ConnectTimeout):
        llm_config.anthropic_completion(
            request=llm_config.AnthropicCompletionRequest(
                model="claude", messages=[], max_tokens=16, timeout_s=_BUDGET_S
            ),
            env=_GATEWAY_ENV,
        )
    # The connect failure reaches the caller instead of a late dial, so no second POST goes out and the backoff
    # never runs.
    assert len(dials) == 1
    assert time.monotonic() - started < llm_config._ANTHROPIC_CONNECT_BACKOFF_S


def test_build_http_timeout_takes_explicit_write_and_pool():
    timeout = build_http_timeout(connect=1.0, read=2.0, write=3.0, pool=4.0)
    assert (timeout.write, timeout.pool) == (3.0, 4.0)


def test_build_http_timeout_without_httpx_degrades_to_sdk_defaults(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "httpx", None)
    with caplog.at_level(logging.WARNING, logger="hyperloom_common.llm.llm_config"):
        assert build_http_timeout(connect=1.0, read=2.0) is None
    assert "httpx unavailable" in caplog.text


# ---- chat_completion ----
class _SyncStubCompletions:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def create(self, **params: Any) -> Any:
        self.calls.append(params)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


class _SyncStubClient:
    def __init__(self, outcome: Any) -> None:
        self.completions = _SyncStubCompletions(outcome)
        self.chat = types.SimpleNamespace(completions=self.completions)


def test_chat_completion_flattens_choice_and_keeps_usage_verbatim():
    usage = types.SimpleNamespace(prompt_tokens=11, completion_tokens=7)
    choice = types.SimpleNamespace(message=types.SimpleNamespace(content="hello"), finish_reason="stop")
    client = _SyncStubClient(types.SimpleNamespace(choices=[choice], usage=usage))
    result = chat_completion(client, model="m", messages=[])
    assert (result.text, result.finish_reason) == ("hello", "stop")
    assert result.usage is usage
    assert client.completions.calls == [{"model": "m", "messages": []}]


# ---- client-ownership guard ----
_MIGRATED_CALL_SITES = ("orchestrator/roles/codex.py",)

# ``a.b.create`` attribute chains that only llm_config may call directly.
_SANCTIONED_ONLY_ENDPOINTS = ("chat.completions.create", "responses.create")


def _call_site_trees() -> list[tuple[str, ast.Module]]:
    root = Path(hyperloom.__file__).resolve().parent
    return [(rel, ast.parse((root / rel).read_text(encoding="utf-8"))) for rel in _MIGRATED_CALL_SITES]


def _dotted_attribute_chain(node: ast.AST) -> str:
    """Render the trailing attribute chain of a call target, e.g. ``responses.create``."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join(reversed(parts))


def test_migrated_call_sites_do_not_import_the_openai_sdk():
    """Client ownership is llm_config's; these call sites ask it for a client."""
    offenders: list[str] = []
    for rel, tree in _call_site_trees():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                offenders += [f"{rel}:{node.lineno}" for a in node.names if a.name.split(".")[0] == "openai"]
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "openai":
                offenders.append(f"{rel}:{node.lineno}")
    assert not offenders, f"OpenAI clients must come from llm_config.get_*_openai_client(): {offenders}"


def test_migrated_call_sites_make_no_bare_llm_api_calls():
    """No call site may reach an LLM endpoint itself; llm_config owns every call."""
    offenders: list[str] = []
    for rel, tree in _call_site_trees():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            chain = _dotted_attribute_chain(node.func)
            if any(chain.endswith(endpoint) for endpoint in _SANCTIONED_ONLY_ENDPOINTS):
                offenders.append(f"{rel}:{node.lineno} calls .{chain}(")
    assert not offenders, f"LLM calls must go through llm_config's entry points: {offenders}"


# ---- anthropic_completion / aanthropic_completion: transport selection ----
_ANTHROPIC_KEY = "_".join(("ANTHROPIC", "API", "KEY"))
_ANTHROPIC_TOKEN = "_".join(("ANTHROPIC", "AUTH", "TOKEN"))
_OAUTH_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
_OAUTH_VALUE = "sk-ant-oat01-fake"


class _ClosingAnthropicTransport(_FakeAnthropicTransport):
    """Sync transport that records whether the caller closed it."""

    def __init__(self, response: Any = None) -> None:
        super().__init__(response)
        self.closed = False

    def __enter__(self) -> "_ClosingAnthropicTransport":
        return self

    def __exit__(self, *_exc: Any) -> bool:
        self.closed = True
        return False


class _ClosingAsyncAnthropicTransport(_ClosingAnthropicTransport):
    async def __aenter__(self) -> "_ClosingAsyncAnthropicTransport":
        return self

    async def __aexit__(self, *_exc: Any) -> bool:
        self.closed = True
        return False


class _FakeOneShotClient:
    """Stands in for the Claude CLI client; records the completion arguments."""

    instances: list["_FakeOneShotClient"] = []

    def __init__(
        self,
        timeout_s: float = 60.0,
        env: Any = None,
        component: str = "",
        operation: str = "",
    ) -> None:
        self.timeout_s = timeout_s
        self.env = env
        self.component = component
        self.operation = operation
        self.calls: list[dict[str, Any]] = []
        _FakeOneShotClient.instances.append(self)

    def messages(self, **kwargs: Any) -> llm_config.AnthropicMessageResult:
        self.calls.append(kwargs)
        return llm_config.AnthropicMessageResult(
            text="cli reply",
            stop_reason="end_turn",
            usage={"input_tokens": 3, "output_tokens": 2},
        )

    async def amessages(self, **kwargs: Any) -> llm_config.AnthropicMessageResult:
        return self.messages(**kwargs)


@pytest.fixture
def fake_one_shot(monkeypatch: pytest.MonkeyPatch) -> type[_FakeOneShotClient]:
    """Replace the Claude CLI client where ``_one_shot_client`` imports it."""
    from hyperloom_common.llm import claude_oneshot

    _FakeOneShotClient.instances = []
    monkeypatch.setattr(claude_oneshot, "ClaudeOneShotClient", _FakeOneShotClient)
    return _FakeOneShotClient


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({_ANTHROPIC_KEY: "sk-ant-key"}, llm_config.ANTHROPIC_TRANSPORT_HTTP),
        ({_ANTHROPIC_TOKEN: "gateway-bearer"}, llm_config.ANTHROPIC_TRANSPORT_HTTP),
        ({_OAUTH_ENV: _OAUTH_VALUE}, llm_config.ANTHROPIC_TRANSPORT_SDK),
        # The CLI prefers a key over the subscription token, so the transport that key authenticates must win here
        # too.
        ({_ANTHROPIC_KEY: "sk-ant-key", _OAUTH_ENV: _OAUTH_VALUE}, llm_config.ANTHROPIC_TRANSPORT_HTTP),
        ({}, ""),
        ({_OAUTH_ENV: "   "}, ""),
    ],
)
def test_anthropic_transport_follows_the_credential_that_can_authenticate(env, expected):
    assert llm_config.anthropic_transport(env) == expected


def test_anthropic_transport_ready_is_false_without_a_credential():
    assert llm_config.anthropic_transport_ready({}) is False


def test_ensure_available_rejects_a_missing_cli_binary(monkeypatch):
    """The SDK only spawns `claude`; an importable package with no reachable binary still cannot serve a call, and failing here beats failing at the first call."""
    from hyperloom_common.llm import claude_oneshot

    monkeypatch.setattr(claude_oneshot, "_load_sdk", lambda: types.SimpleNamespace(__file__=None))
    monkeypatch.setattr(claude_oneshot.shutil, "which", lambda _name: None)

    with pytest.raises(RuntimeError, match="claude CLI is not available"):
        claude_oneshot.ensure_available()


def test_ensure_available_accepts_a_cli_on_path(monkeypatch):
    from hyperloom_common.llm import claude_oneshot

    monkeypatch.setattr(claude_oneshot, "_load_sdk", lambda: types.SimpleNamespace(__file__=None))
    monkeypatch.setattr(claude_oneshot.shutil, "which", lambda _name: "/usr/bin/claude")

    claude_oneshot.ensure_available()


@pytest.mark.parametrize("binary_name", ["claude", "claude.exe"])
def test_ensure_available_accepts_either_bundled_binary_name(monkeypatch, tmp_path, binary_name):
    """The SDK ships the binary under a platform-dependent name."""
    from hyperloom_common.llm import claude_oneshot

    bundled = tmp_path / "_bundled"
    bundled.mkdir()
    (bundled / ".gitignore").write_text("*\n", encoding="utf-8")
    (bundled / binary_name).write_text("#!/bin/sh\n", encoding="utf-8")
    fake_sdk = types.SimpleNamespace(__file__=str(tmp_path / "__init__.py"))
    monkeypatch.setattr(claude_oneshot, "_load_sdk", lambda: fake_sdk)
    monkeypatch.setattr(claude_oneshot.shutil, "which", lambda _name: None)

    claude_oneshot.ensure_available()
    assert claude_oneshot._locate_cli(fake_sdk) == str(bundled / binary_name)


@pytest.mark.parametrize(
    ("sdk_error", "expected"),
    [(None, True), (RuntimeError("claude_agent_sdk not installed"), False)],
)
def test_anthropic_transport_ready_probes_the_sdk_for_a_subscription_token(monkeypatch, sdk_error, expected):
    from hyperloom_common.llm import claude_oneshot

    def _probe() -> None:
        if sdk_error is not None:
            raise sdk_error

    monkeypatch.setattr(claude_oneshot, "ensure_available", _probe)
    assert llm_config.anthropic_transport_ready({_OAUTH_ENV: _OAUTH_VALUE}) is expected


def test_anthropic_completion_posts_to_the_messages_api_when_a_key_is_configured(monkeypatch):
    client = _ClosingAnthropicTransport(_FakeAnthropicResponse(body=_MESSAGE_BODY))
    monkeypatch.setattr(llm_config, "get_anthropic_client", lambda **_kw: client)

    result = llm_config.anthropic_completion(
        request=llm_config.AnthropicCompletionRequest(
            model="claude-opus-5", messages=[{"role": "user", "content": "hi"}], max_tokens=64, system="sys"
        ),
        env={_ANTHROPIC_KEY: "sk-ant-key"},
    )

    assert result.text == "hello world"
    assert client.calls[0]["path"] == "/v1/messages"
    assert client.calls[0]["json"] == {
        "model": "claude-opus-5",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 64,
        "system": "sys",
        "stream": True,
    }
    assert client.closed, "the HTTP client must be closed once the completion returns"


def test_anthropic_completion_drives_the_claude_cli_for_a_subscription_token(monkeypatch, fake_one_shot):
    def _refuse(**_kw: Any) -> Any:
        raise AssertionError("a subscription token must not reach the Messages API")

    monkeypatch.setattr(llm_config, "get_anthropic_client", _refuse)

    result = llm_config.anthropic_completion(
        request=llm_config.AnthropicCompletionRequest(
            model="claude-opus-5",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=64,
            system="sys",
            timeout_s=12.0,
        ),
        env={_OAUTH_ENV: _OAUTH_VALUE},
    )

    assert result.text == "cli reply"
    assert result.stop_reason == "end_turn"
    client = fake_one_shot.instances[0]
    assert client.timeout_s == 12.0
    assert client.calls[0] == {
        "model": "claude-opus-5",
        "messages": [{"role": "user", "content": "hi"}],
        "system": "sys",
        "max_tokens": 64,
    }


def test_anthropic_completion_raises_when_no_credential_is_configured():
    with pytest.raises(LLMConfigError) as excinfo:
        llm_config.anthropic_completion(
            request=llm_config.AnthropicCompletionRequest(
                model="claude-opus-5", messages=[{"role": "user", "content": "hi"}], max_tokens=8
            ),
            env={},
        )
    message = str(excinfo.value)
    for name in ANTHROPIC_CREDENTIAL_ENV_ORDER:
        assert name in message, f"the error must name every credential form: {name}"


@pytest.mark.asyncio
async def test_aanthropic_completion_drives_the_claude_cli_for_a_subscription_token(monkeypatch, fake_one_shot):
    def _refuse(**_kw: Any) -> Any:
        raise AssertionError("a subscription token must not reach the Messages API")

    monkeypatch.setattr(llm_config, "get_async_anthropic_client", _refuse)

    result = await llm_config.aanthropic_completion(
        request=llm_config.AnthropicCompletionRequest(
            model="claude-opus-5", messages=[{"role": "user", "content": "hi"}], max_tokens=64
        ),
        env={_OAUTH_ENV: _OAUTH_VALUE},
    )

    assert result.text == "cli reply"
    assert fake_one_shot.instances[0].calls[0]["max_tokens"] == 64


@pytest.mark.asyncio
async def test_aanthropic_completion_raises_when_no_credential_is_configured():
    with pytest.raises(LLMConfigError):
        await llm_config.aanthropic_completion(
            request=llm_config.AnthropicCompletionRequest(
                model="claude-opus-5", messages=[{"role": "user", "content": "hi"}], max_tokens=8
            ),
            env={},
        )


def test_claude_sdk_env_options_disables_advisor_tool_by_default():
    """Claude Code's advisor-tool beta header (rejected by strict gateways) is disabled by default; an operator preset is preserved."""
    opts = claude_sdk_env_options(env={"_".join(("ANTHROPIC", "API", "KEY")): "ak-anthropic"})
    assert opts["env"]["CLAUDE_CODE_DISABLE_ADVISOR_TOOL"] == "1"

    preset = claude_sdk_env_options(
        env={
            "_".join(("ANTHROPIC", "API", "KEY")): "ak-anthropic",
            "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "0",
        }
    )
    assert preset["env"]["CLAUDE_CODE_DISABLE_ADVISOR_TOOL"] == "0"
