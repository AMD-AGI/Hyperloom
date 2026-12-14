# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract tests for the shared Codex Agent SDK session helper."""

from __future__ import annotations

import asyncio
import errno
import inspect
import json
import shutil
import sys
from pathlib import Path
from typing import Any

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
    "CODEX_HOME",
    "HYPERLOOM_CODEX_SANDBOX_MODE",
    "HYPERLOOM_RUNTIME_DIR",
)

_SECRET = "sk-do-not-leak-this-value"

# The operator-facing sandbox contract, spelled out rather than imported: a rename of the variable or of an accepted
# value is a breaking change for every deployment that set it, so it has to fail here.
_SANDBOX_MODE_ENV = "HYPERLOOM_CODEX_SANDBOX_MODE"
_WRITABLE_ROOTS = (Path("/tmp/out"),)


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


def _use_gateway_env(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    """Export the gateway environment into the process, which every Codex session inherits."""
    for key, value in _gateway_env(**extra).items():
        monkeypatch.setenv(key, value)


def _override_value(overrides: tuple[str, ...], key: str) -> str:
    """Return the value of one ``key=value`` Codex override."""
    for override in overrides:
        name, sep, value = override.partition("=")
        if sep and name == key:
            return value
    raise AssertionError(f"override {key!r} not found in {overrides!r}")


# --------------------------------------------------------------------------- # Fake SDK
# --------------------------------------------------------------------------- #


class _FakeSandbox:
    """Sentinels standing in for ``openai_codex.Sandbox``."""

    read_only = "read-only"
    workspace_write = "workspace-write"
    full_access = "full-access"


class _FakeApprovalMode:
    """Sentinels standing in for ``openai_codex.ApprovalMode``."""

    deny_all = "deny_all"
    auto_review = "auto_review"


class _FakeSDKModule:
    """Fake exposing only the sandbox presets, for the selection helper."""

    Sandbox = _FakeSandbox


class _FakeUsageBreakdown:
    """``TokenUsageBreakdown`` stand-in."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def model_dump(self) -> dict[str, Any]:
        return dict(self._payload)


class _FakeTurnResult:
    """``TurnResult`` stand-in."""

    def __init__(
        self,
        *,
        final_response: str | None = "done",
        usage: Any = None,
        error: Any = None,
    ) -> None:
        self.final_response = final_response
        self.usage = usage
        self.error = error


class _FakeTurnHandle:
    """``AsyncTurnHandle`` stand-in that can hang until interrupted."""

    def __init__(self, record: dict[str, Any], *, result: Any, hang: bool, honor_interrupt: bool) -> None:
        self._record = record
        self._result = result
        self._hang = hang
        self._honor_interrupt = honor_interrupt
        self._interrupted = asyncio.Event()
        record["interrupt_calls"] = 0

    async def run(self) -> Any:
        if self._hang:
            await self._interrupted.wait()
            raise RuntimeError("turn interrupted")
        return self._result

    async def interrupt(self) -> None:
        self._record["interrupt_calls"] += 1
        if self._honor_interrupt:
            self._interrupted.set()


class _FakeThread:
    """``AsyncThread`` stand-in."""

    id = "thread-fake"

    def __init__(self, record: dict[str, Any], *, result: Any, hang: bool, honor_interrupt: bool) -> None:
        self._record = record
        self._result = result
        self._hang = hang
        self._honor_interrupt = honor_interrupt
        # A serial, not id(self): the tests below count distinct threads, and a reset frees the previous one, after
        # which CPython hands the same heap address to its replacement often enough to fail the count in CI.
        record["threads_made"] = record.get("threads_made", 0) + 1
        self._serial = record["threads_made"]

    async def turn(self, prompt: str, **options: Any) -> _FakeTurnHandle:
        self._record["prompt"] = prompt
        self._record["turn_options"] = options
        self._record.setdefault("turn_prompts", []).append(prompt)
        self._record.setdefault("turn_threads", []).append(self._serial)
        return _FakeTurnHandle(
            self._record,
            result=self._result,
            hang=self._hang,
            honor_interrupt=self._honor_interrupt,
        )


class _FakeAsyncCodex:
    """``AsyncCodex`` stand-in usable as an async context manager."""

    def __init__(
        self,
        config: Any,
        record: dict[str, Any],
        *,
        result: Any,
        hang: bool,
        honor_interrupt: bool,
        thread_start_error: Exception | None,
    ) -> None:
        record["config"] = config
        self._record = record
        self._result = result
        self._hang = hang
        self._honor_interrupt = honor_interrupt
        self._thread_start_error = thread_start_error

    async def __aenter__(self) -> "_FakeAsyncCodex":
        codex_home = Path(self._record["config"].kwargs["env"]["CODEX_HOME"])
        self._record["codex_home_at_enter"] = str(codex_home)
        self._record["codex_home_exists_at_enter"] = codex_home.is_dir()
        self._record["codex_home_mode_at_enter"] = codex_home.stat().st_mode & 0o777
        return self

    async def __aexit__(self, *_exc: Any) -> bool:
        codex_home = Path(self._record["config"].kwargs["env"]["CODEX_HOME"])
        self._record["codex_home_exists_when_closed"] = codex_home.is_dir()
        self._record["closed"] = True
        return False

    async def thread_start(self, **options: Any) -> _FakeThread:
        self._record["thread_options"] = options
        self._record["thread_start_calls"] = self._record.get("thread_start_calls", 0) + 1
        if self._thread_start_error is not None:
            raise self._thread_start_error
        return _FakeThread(
            self._record,
            result=self._result,
            hang=self._hang,
            honor_interrupt=self._honor_interrupt,
        )


def _install_fake_sdk(
    monkeypatch: pytest.MonkeyPatch,
    *,
    result: Any = None,
    hang: bool = False,
    honor_interrupt: bool = True,
    thread_start_error: Exception | None = None,
) -> dict[str, Any]:
    """Point :func:`load_codex_sdk` at a fake SDK and return its record dict."""
    record: dict[str, Any] = {}
    turn_result = result if result is not None else _FakeTurnResult()

    class _Config:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    def _async_codex(config: Any) -> _FakeAsyncCodex:
        return _FakeAsyncCodex(
            config,
            record,
            result=turn_result,
            hang=hang,
            honor_interrupt=honor_interrupt,
            thread_start_error=thread_start_error,
        )

    fake_sdk = type(
        "_FakeCodexSDK",
        (),
        {
            "CodexConfig": _Config,
            "AsyncCodex": staticmethod(_async_codex),
            "ApprovalMode": _FakeApprovalMode,
            "Sandbox": _FakeSandbox,
            "CodexError": type("CodexError", (Exception,), {}),
        },
    )
    monkeypatch.setattr(cs, "load_codex_sdk", lambda: fake_sdk)
    if hasattr(cs, "_probe_codex_sandbox_capability"):
        monkeypatch.setattr(cs, "_probe_codex_sandbox_capability", lambda **_kwargs: True)
    return record


def _install_transient_codex_home_cleanup_race(
    monkeypatch: pytest.MonkeyPatch,
    *,
    busy_failures: int,
    late_recreations: int = 0,
) -> dict[str, Any]:
    """Make cleanup encounter busy writes and post-delete recreation."""
    original_cleanup = cs.tempfile.TemporaryDirectory.cleanup
    state: dict[str, Any] = {"calls": 0, "home": None}

    def _racing_cleanup(temporary: Any) -> None:
        state["calls"] += 1
        home = Path(temporary.name)
        state["home"] = home
        pack = home / "pack"
        if state["calls"] <= busy_failures:
            if state["calls"] == 1:
                temporary._finalizer.detach()
            pack.mkdir(parents=True, exist_ok=True)
            (pack / f"late-{state['calls']}").write_text("late", encoding="utf-8")
            raise OSError(errno.ENOTEMPTY, "Directory not empty", str(pack))

        original_cleanup(temporary)
        recreation_index = state["calls"] - busy_failures
        if recreation_index <= late_recreations:
            pack.mkdir(parents=True)
            (pack / f"recreated-{recreation_index}").write_text("late", encoding="utf-8")

    monkeypatch.setattr(cs.tempfile.TemporaryDirectory, "cleanup", _racing_cleanup)
    return state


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


# --------------------------------------------------------------------------- # Sandbox and approval selection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("mode", ["workspace-write", "read-only"])
def test_codex_sandbox_is_read_only_without_writable_roots(mode):
    """Contained modes preserve read-only semantics without a write scope."""
    assert cs.codex_sandbox(_FakeSDKModule, writable_roots=(), sandbox_mode=mode) == _FakeSandbox.read_only


def test_codex_sandbox_bypass_is_full_access_without_writable_roots():
    """External isolation, not declared roots, is authoritative in bypass mode."""
    assert cs.codex_sandbox(_FakeSDKModule, writable_roots=(), sandbox_mode="bypass") == _FakeSandbox.full_access


def test_codex_sandbox_bypass_mode_lifts_the_preset_sandbox_for_a_write_scope():
    """``bypass`` must hand a writing session full access."""
    sandbox = cs.codex_sandbox(_FakeSDKModule, writable_roots=_WRITABLE_ROOTS, sandbox_mode="bypass")

    assert sandbox == _FakeSandbox.full_access


def test_codex_sandbox_workspace_write_mode_scopes_a_declared_write_scope():
    """A host that can sandbox keeps Codex's scoped write preset."""
    sandbox = cs.codex_sandbox(_FakeSDKModule, writable_roots=_WRITABLE_ROOTS, sandbox_mode="workspace-write")

    assert sandbox == _FakeSandbox.workspace_write


def test_codex_sandbox_read_only_mode_outranks_a_declared_write_scope():
    """``read-only`` is a ceiling: a declared write scope must not raise it."""
    sandbox = cs.codex_sandbox(_FakeSDKModule, writable_roots=_WRITABLE_ROOTS, sandbox_mode="read-only")

    assert sandbox == _FakeSandbox.read_only


def test_codex_sandbox_rejects_an_unresolved_mode():
    """Choosing a preset for an unknown mode would silently change containment."""
    with pytest.raises(cs.CodexSessionUnavailableError, match=_SANDBOX_MODE_ENV):
        cs.codex_sandbox(_FakeSDKModule, writable_roots=_WRITABLE_ROOTS, sandbox_mode="Bypass")


def test_resolve_codex_sandbox_mode_defaults_to_workspace_write():
    """An omitted setting must never silently grant full filesystem access."""
    assert cs._resolve_codex_sandbox_mode(sandbox_mode="", source={}) == "workspace-write"


def test_resolve_codex_sandbox_mode_reads_the_operator_variable():
    """A deployment may explicitly select a contained preset."""
    assert cs._resolve_codex_sandbox_mode(sandbox_mode="", source={_SANDBOX_MODE_ENV: " Read-Only "}) == "read-only"


def test_resolve_codex_sandbox_mode_allows_bypass_with_mode_opt_in():
    """Explicit bypass in the deployment environment permits full access."""
    assert cs._resolve_codex_sandbox_mode(sandbox_mode="", source={_SANDBOX_MODE_ENV: "bypass"}) == "bypass"


def test_resolve_codex_sandbox_mode_requires_the_environment_mode_opt_in_for_bypass():
    """A caller argument cannot replace the operator-owned mode opt-in."""
    with pytest.raises(cs.CodexSessionUnavailableError, match=_SANDBOX_MODE_ENV):
        cs._resolve_codex_sandbox_mode(sandbox_mode="bypass", source={})


def test_resolve_codex_sandbox_mode_reads_the_process_environment(monkeypatch):
    """Callers that pass no environment inherit the app-server's own."""
    monkeypatch.setenv(_SANDBOX_MODE_ENV, "read-only")

    assert cs._resolve_codex_sandbox_mode(sandbox_mode="", source=cs._effective_env()) == "read-only"


def test_resolve_codex_sandbox_mode_prefers_an_explicit_mode():
    """A caller that states its mode outranks the deployment-wide setting."""
    resolved = cs._resolve_codex_sandbox_mode(
        sandbox_mode=" Read-Only ",
        source={_SANDBOX_MODE_ENV: "workspace-write"},
    )

    assert resolved == "read-only"


def test_resolve_codex_sandbox_mode_rejects_an_unknown_value():
    """A typo must name the variable and every accepted mode, not degrade silently."""
    with pytest.raises(cs.CodexSessionUnavailableError) as excinfo:
        cs._resolve_codex_sandbox_mode(sandbox_mode="", source={_SANDBOX_MODE_ENV: "full-access"})

    message = str(excinfo.value)
    assert _SANDBOX_MODE_ENV in message
    assert "full-access" in message
    for mode in ("bypass", "workspace-write", "read-only"):
        assert mode in message


@pytest.mark.parametrize(("returncode", "expected"), [(0, True), (1, False)])
def test_probe_codex_sandbox_executes_a_real_bwrap_sandbox(monkeypatch, returncode, expected):
    """The capability check executes mount isolation instead of only finding bwrap."""
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def _runner(argv: list[str], **kwargs: Any) -> Any:
        calls.append((argv, kwargs))
        return type("_Completed", (), {"returncode": returncode})()

    monkeypatch.setattr(cs.subprocess, "run", _runner)

    available = cs._run_bwrap_probe("/probe/bin/bwrap", source={"PATH": "/probe/bin"})

    assert available is expected
    assert calls[0][0] == [
        "/probe/bin/bwrap",
        "--unshare-user",
        "--unshare-net",
        "--ro-bind",
        "/",
        "/",
        "/bin/true",
    ]
    assert calls[0][1]["timeout"] > 0


def test_probe_binds_each_working_root_and_checks_it_is_writable(tmp_path, monkeypatch):
    """Codex creates its protected paths in every working root, so the probe must try the same write."""
    calls: list[list[str]] = []

    def _runner(argv: list[str], **_kwargs: Any) -> Any:
        calls.append(argv)
        return type("_Completed", (), {"returncode": 0})()

    monkeypatch.setattr(cs.subprocess, "run", _runner)

    assert cs._run_bwrap_probe("/probe/bin/bwrap", source={"PATH": "/probe/bin"}, roots=(tmp_path,))

    root = str(tmp_path)
    assert calls[0] == [
        "/probe/bin/bwrap",
        "--unshare-user",
        "--unshare-net",
        "--ro-bind",
        "/",
        "/",
        "--bind",
        root,
        root,
        "/bin/sh",
        "-c",
        'for d; do test -w "$d" || exit 1; done',
        "sh",
        root,
    ]


def test_probe_result_is_cached_per_set_of_working_roots(tmp_path, monkeypatch):
    """A pass for no roots must not answer for a directory the sandbox cannot write."""
    fake_bwrap = tmp_path / "bwrap"
    fake_bwrap.write_text("")
    monkeypatch.setattr(cs.shutil, "which", lambda *_args, **_kwargs: str(fake_bwrap))
    monkeypatch.setattr(cs, "_run_bwrap_probe", lambda _bwrap, *, source, roots=(): not roots)
    monkeypatch.setattr(cs, "_BWRAP_PROBE_CACHE", {})

    assert cs._probe_codex_sandbox_capability(source={}) is True
    assert cs._probe_codex_sandbox_capability(source={}, roots=(tmp_path,)) is False


def test_probe_skips_a_working_root_that_does_not_exist(tmp_path, monkeypatch):
    """Codex skips missing writable roots, so the probe must not bind them."""
    seen: list[tuple[Any, ...]] = []
    fake_bwrap = tmp_path / "bwrap"
    fake_bwrap.write_text("")
    monkeypatch.setattr(cs.shutil, "which", lambda *_args, **_kwargs: str(fake_bwrap))
    monkeypatch.setattr(cs, "_run_bwrap_probe", lambda _bwrap, *, source, roots=(): seen.append(roots) or True)
    monkeypatch.setattr(cs, "_BWRAP_PROBE_CACHE", {})

    assert cs._probe_codex_sandbox_capability(source={}, roots=(tmp_path, tmp_path / "missing"))

    assert seen == [(tmp_path,)]


def test_run_codex_turn_defaults_to_workspace_write_for_a_write_scope(tmp_path, monkeypatch):
    """A writing turn uses the least-privilege usable preset by default."""
    output = tmp_path / "out"
    output.mkdir()
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch)
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="analyze", timeout_sec=5.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m", writable_roots=(output,)),
            developer_instructions="i",
        )
    )

    assert record["thread_options"]["sandbox"] == _FakeSandbox.workspace_write
    assert record["turn_options"]["sandbox"] == _FakeSandbox.workspace_write


def test_run_codex_turn_honors_the_sandbox_mode_variable(tmp_path, monkeypatch):
    """Thread and turn must both follow the deployment's sandbox mode."""
    output = tmp_path / "out"
    output.mkdir()
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch, **{_SANDBOX_MODE_ENV: "read-only"})
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="analyze", timeout_sec=5.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m", writable_roots=(output,)),
            developer_instructions="i",
        )
    )

    assert record["thread_options"]["sandbox"] == _FakeSandbox.read_only
    assert record["turn_options"]["sandbox"] == _FakeSandbox.read_only


def test_run_codex_turn_overlays_partial_env_on_the_process_environment(tmp_path, monkeypatch):
    """Policy, credentials, config and child launch share one effective environment."""
    monkeypatch.setenv(_SANDBOX_MODE_ENV, "read-only")
    monkeypatch.setenv("OPENAI_API_KEY", _SECRET)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/Unified/v1")
    output = tmp_path / "out"
    output.mkdir()
    record = _install_fake_sdk(monkeypatch)

    monkeypatch.setenv("CALLER_ONLY", "present")
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="analyze", timeout_sec=5.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m", writable_roots=(output,)),
            developer_instructions="i",
        )
    )

    assert record["thread_options"]["sandbox"] == _FakeSandbox.read_only
    assert record["turn_options"]["sandbox"] == _FakeSandbox.read_only
    child_env = record["config"].kwargs["env"]
    assert child_env["CALLER_ONLY"] == "present"
    assert child_env[_SANDBOX_MODE_ENV] == "read-only"
    assert child_env["OPENAI_API_KEY"] == _SECRET


def test_run_codex_turn_uses_full_access_for_bypass_without_write_roots(tmp_path, monkeypatch):
    """External isolation remains authoritative when no roots are declared."""
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch, **{_SANDBOX_MODE_ENV: "bypass"})
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="inspect", timeout_sec=5.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        )
    )

    assert record["thread_options"]["sandbox"] == _FakeSandbox.full_access
    assert record["turn_options"]["sandbox"] == _FakeSandbox.full_access


def test_run_codex_turn_does_not_fallback_when_the_bwrap_probe_fails(tmp_path, monkeypatch):
    """A contained mode with unusable bwrap fails closed before app-server work."""
    record = _install_fake_sdk(monkeypatch)
    monkeypatch.setattr(cs, "_probe_codex_sandbox_capability", lambda **_kwargs: False)

    with pytest.raises(cs.CodexSessionUnavailableError, match="bubblewrap"):
        _use_gateway_env(monkeypatch)
        asyncio.run(
            cs.run_codex_turn(
                request=cs.CodexTurnRequest(prompt="inspect", timeout_sec=5.0),
                config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
                developer_instructions="i",
            )
        )

    assert "config" not in record


def test_run_codex_turn_names_a_working_directory_the_sandbox_cannot_write(tmp_path, monkeypatch):
    """A working root bwrap cannot write must fail at start, naming the directory, not mid-turn."""
    record = _install_fake_sdk(monkeypatch)
    writable = tmp_path / "out"
    writable.mkdir()
    monkeypatch.setattr(cs, "_probe_codex_sandbox_capability", lambda *, source, roots=(): not roots)

    with pytest.raises(cs.CodexSessionUnavailableError) as excinfo:
        _use_gateway_env(monkeypatch)
        asyncio.run(
            cs.run_codex_turn(
                request=cs.CodexTurnRequest(prompt="inspect", timeout_sec=5.0),
                config=cs.CodexSessionConfig(cwd=tmp_path, model="m", writable_roots=(writable,)),
                developer_instructions="i",
            )
        )

    assert str(tmp_path) in str(excinfo.value)
    assert str(writable) in str(excinfo.value)
    assert "config" not in record


def test_run_codex_turn_rejects_an_unknown_sandbox_mode_before_starting(tmp_path, monkeypatch):
    """A misconfigured sandbox mode must fail before a thread is opened."""
    record = _install_fake_sdk(monkeypatch)

    with pytest.raises(cs.CodexSessionUnavailableError, match=_SANDBOX_MODE_ENV):
        _use_gateway_env(monkeypatch, **{_SANDBOX_MODE_ENV: "sandboxed"})
        asyncio.run(
            cs.run_codex_turn(
                request=cs.CodexTurnRequest(prompt="analyze", timeout_sec=5.0),
                config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
                developer_instructions="i",
            )
        )

    assert "config" not in record


def test_run_codex_turn_denies_approvals_and_scopes_writes(tmp_path, monkeypatch):
    """The unattended turn must deny approvals and write only where told."""
    workspace = tmp_path / "workspace"
    output = tmp_path / "out"
    workspace.mkdir()
    output.mkdir()
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch)
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="analyze", timeout_sec=30.0),
            config=cs.CodexSessionConfig(
                cwd=workspace,
                model="gpt-5.6-sol",
                writable_roots=(output,),
            ),
            developer_instructions="instructions",
        )
    )

    thread_options = record["thread_options"]
    assert thread_options["approval_mode"] == _FakeApprovalMode.deny_all
    assert thread_options["sandbox"] == _FakeSandbox.workspace_write
    assert thread_options["cwd"] == str(workspace)
    assert thread_options["model"] == "gpt-5.6-sol"
    assert thread_options["model_provider"] == cs.CODEX_PROVIDER_NAME
    assert thread_options["developer_instructions"] == "instructions"

    # Turn-level options gate the tools for the turn that actually runs, so they are set explicitly rather than
    # inherited from the thread.
    turn_options = record["turn_options"]
    assert turn_options["approval_mode"] == _FakeApprovalMode.deny_all
    assert turn_options["sandbox"] == _FakeSandbox.workspace_write
    assert record["prompt"] == "analyze"

    overrides = record["config"].kwargs["config_overrides"]
    assert "features.memories=false" in overrides
    assert 'web_search="disabled"' in overrides
    assert _override_value(overrides, "sandbox_workspace_write.writable_roots") == f'["{output.resolve()}"]'


def test_codex_session_keeps_the_shell_tool_by_default(tmp_path, monkeypatch):
    """Specialists run commands, so a session carries Codex's shell unless it opts out."""
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch)
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="p", timeout_sec=30.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        )
    )

    overrides = record["config"].kwargs["config_overrides"]
    assert not any(override.startswith("features.shell_tool") for override in overrides)


def test_codex_session_withholds_the_shell_tool_when_configured(tmp_path, monkeypatch):
    """``shell_tool=False`` removes ``exec_command`` and ``write_stdin`` from the model's tool list."""
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch)
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="p", timeout_sec=30.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m", shell_tool=False),
            developer_instructions="i",
        )
    )

    overrides = record["config"].kwargs["config_overrides"]
    assert _override_value(overrides, "features.shell_tool") == "false"


@pytest.mark.parametrize(("configured", "sent"), [("max", "xhigh"), ("low", "low"), ("", None)])
def test_codex_session_runs_at_the_configured_reasoning_effort(tmp_path, monkeypatch, configured, sent):
    """``HYPERLOOM_REASONING_EFFORT`` reaches Codex as the gateway can name it; unset leaves Codex's own default."""
    record = _install_fake_sdk(monkeypatch)
    _use_gateway_env(monkeypatch)
    monkeypatch.setenv("HYPERLOOM_REASONING_EFFORT", configured)
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="p", timeout_sec=30.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        )
    )

    overrides = record["config"].kwargs["config_overrides"]
    efforts = [o for o in overrides if o.startswith("model_reasoning_effort=")]
    assert efforts == ([] if sent is None else [f'model_reasoning_effort="{sent}"'])


def test_codex_session_opens_a_new_thread_after_a_timed_out_turn(tmp_path, monkeypatch):
    """An interrupted turn must not be resumed by the next turn on the same thread."""
    record = _install_fake_sdk(monkeypatch, hang=True)

    _use_gateway_env(monkeypatch, HYPERLOOM_RUNTIME_DIR=str(tmp_path / "runtime"))

    async def _run() -> None:
        async with cs.CodexSession(
            cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        ) as session:
            for _ in range(2):
                with pytest.raises(cs.CodexSessionTimeoutError):
                    await session.turn(cs.CodexTurnRequest("tick", timeout_sec=0.05))

    asyncio.run(_run())

    assert record["thread_start_calls"] == 2
    assert len(set(record["turn_threads"])) == 2


def test_run_codex_turn_keeps_literal_headers_only_in_the_child_environment(tmp_path, monkeypatch):
    """Resolved header values must never enter app-server launch arguments."""
    record = _install_fake_sdk(monkeypatch)
    header_secret = "subscription-secret-value"

    _use_gateway_env(
        monkeypatch,
        OPENAI_CUSTOM_HEADERS=f"Ocp-Apim-Subscription-Key: {header_secret}",
    )
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="inspect", timeout_sec=30.0),
            config=cs.CodexSessionConfig(
                cwd=tmp_path,
                model="gpt-5.6-sol",
            ),
            developer_instructions="instructions",
        )
    )

    config_kwargs = record["config"].kwargs
    overrides = config_kwargs["config_overrides"]
    header_env_name = json.loads(
        _override_value(
            overrides,
            "model_providers.hyperloom.env_http_headers.Ocp-Apim-Subscription-Key",
        )
    )
    assert config_kwargs["env"][header_env_name] == header_secret
    assert not any(header_secret in override for override in overrides)


def test_run_codex_turn_uses_a_read_only_sandbox_with_no_write_scope(tmp_path, monkeypatch):
    """No writable roots means no writable-roots override and a read-only sandbox."""
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch)
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="inspect", timeout_sec=30.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="gpt-5.6-sol"),
            developer_instructions="instructions",
        )
    )

    assert record["thread_options"]["sandbox"] == _FakeSandbox.read_only
    overrides = record["config"].kwargs["config_overrides"]
    assert not any(override.startswith("sandbox_workspace_write.writable_roots") for override in overrides)


def test_run_codex_turn_isolates_codex_home_under_the_runtime_dir(tmp_path, monkeypatch):
    """Each run gets a mode-0700 runtime home removed after the client closes."""
    runtime_dir = tmp_path / "runtime"
    homes: list[str] = []
    records: list[dict[str, Any]] = []

    def _capture(record: dict[str, Any]) -> None:
        homes.append(record["config"].kwargs["env"]["CODEX_HOME"])
        records.append(record)

    for _ in range(2):
        record = _install_fake_sdk(monkeypatch)
        _use_gateway_env(monkeypatch, HYPERLOOM_RUNTIME_DIR=str(runtime_dir))
        asyncio.run(
            cs.run_codex_turn(
                request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
                config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
                developer_instructions="i",
            )
        )
        _capture(record)

    assert homes[0] != homes[1]
    assert all(Path(home).parent == runtime_dir for home in homes)
    assert all(record["codex_home_exists_at_enter"] for record in records)
    assert all(record["codex_home_mode_at_enter"] == 0o700 for record in records)
    assert all(record["codex_home_exists_when_closed"] for record in records)
    assert not Path(homes[0]).exists()
    assert not Path(homes[1]).exists()


def test_run_codex_turn_retries_busy_cleanup_and_repeated_late_writes(tmp_path, monkeypatch):
    """Transient ENOTEMPTY and post-delete recreation cannot mask success."""
    runtime_dir = tmp_path / "runtime"
    race = _install_transient_codex_home_cleanup_race(
        monkeypatch,
        busy_failures=2,
        late_recreations=2,
    )
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch, HYPERLOOM_RUNTIME_DIR=str(runtime_dir))
    session = asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        )
    )

    assert session.text == "done"
    assert record["closed"] is True
    assert race["calls"] == 5
    assert race["home"] == Path(record["codex_home_at_enter"])
    assert not race["home"].exists()


def test_run_codex_turn_reports_persistent_busy_cleanup_without_leaking_details(tmp_path, monkeypatch):
    """A bounded cleanup failure is explicit, redacted, and retains the turn."""
    monkeypatch.setattr(cs, "_CODEX_HOME_CLEANUP_TIMEOUT_SEC", 0.02)
    monkeypatch.setattr(cs, "_CODEX_HOME_CLEANUP_GRACE_SEC", 0.0)
    monkeypatch.setattr(cs, "_CODEX_HOME_CLEANUP_INITIAL_BACKOFF_SEC", 0.001)
    monkeypatch.setattr(cs, "_CODEX_HOME_CLEANUP_MAX_BACKOFF_SEC", 0.005)
    attempts = 0
    home: Path | None = None

    def _always_busy(temporary: Any) -> None:
        nonlocal attempts, home
        attempts += 1
        home = Path(temporary.name)
        if attempts == 1:
            temporary._finalizer.detach()
        pack = home / "pack"
        pack.mkdir(parents=True, exist_ok=True)
        raise OSError(errno.EBUSY, "Device or resource busy", str(pack / "secret-fragment"))

    monkeypatch.setattr(cs.tempfile.TemporaryDirectory, "cleanup", _always_busy)
    record = _install_fake_sdk(monkeypatch)

    try:
        with pytest.raises(cs.CodexHomeCleanupError) as excinfo:
            _use_gateway_env(monkeypatch, HYPERLOOM_RUNTIME_DIR=str(tmp_path / "runtime"))
            asyncio.run(
                cs.run_codex_turn(
                    request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
                    config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
                    developer_instructions="i",
                )
            )

        assert attempts >= 2
        assert home == Path(record["codex_home_at_enter"])
        assert str(home) in str(excinfo.value)
        assert "resource-busy" in str(excinfo.value)
        assert "pack" not in str(excinfo.value)
        assert "secret-fragment" not in str(excinfo.value)
        assert home.is_dir()
    finally:
        if home is not None and home.exists():
            shutil.rmtree(home)


def test_run_codex_turn_places_codex_home_under_the_first_writable_root(tmp_path, monkeypatch):
    """An output root is preferred when no runtime directory is configured."""
    output = tmp_path / "out"
    output.mkdir()
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch)
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m", writable_roots=(output,)),
            developer_instructions="i",
        )
    )

    codex_home = Path(record["codex_home_at_enter"])
    assert codex_home.parent == output
    assert record["codex_home_mode_at_enter"] == 0o700
    assert not codex_home.exists()


def test_run_codex_turn_uses_cwd_as_the_run_local_codex_home_fallback(tmp_path, monkeypatch):
    """Read-only sessions avoid both operator home and system temp storage."""
    run_dir = tmp_path / "run-output"
    run_dir.mkdir()
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch)
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
            config=cs.CodexSessionConfig(cwd=run_dir, model="m"),
            developer_instructions="i",
        )
    )

    codex_home = Path(record["codex_home_at_enter"])
    assert codex_home.parent == run_dir
    assert record["codex_home_exists_when_closed"] is True
    assert not codex_home.exists()


def test_run_codex_turn_rejects_a_codex_home_inside_a_source_checkout(tmp_path, monkeypatch):
    """Neither the configured runtime path nor fallback may pollute source."""
    source_root = tmp_path / "source"
    source_root.mkdir()
    (source_root / ".git").mkdir()
    record = _install_fake_sdk(monkeypatch)

    with pytest.raises(cs.CodexSessionUnavailableError, match="source checkout"):
        _use_gateway_env(monkeypatch, HYPERLOOM_RUNTIME_DIR=str(source_root / "runtime"))
        asyncio.run(
            cs.run_codex_turn(
                request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
                config=cs.CodexSessionConfig(cwd=source_root, model="m"),
                developer_instructions="i",
            )
        )

    assert "config" not in record
    assert not (source_root / "runtime").exists()


def test_run_codex_turn_identifies_hyperloom_to_the_app_server(tmp_path, monkeypatch):
    """The SDK client identity must name Hyperloom, not the SDK default."""
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch)
    asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        )
    )

    kwargs = record["config"].kwargs
    assert kwargs["client_name"] == "hyperloom"
    assert kwargs["client_title"] == "Hyperloom"
    assert kwargs["cwd"] == str(tmp_path)


# --------------------------------------------------------------------------- # Timeout and failure handling
# --------------------------------------------------------------------------- #


def test_run_codex_turn_interrupts_a_turn_that_outlives_its_timeout(tmp_path, monkeypatch):
    """An overrunning turn is interrupted and reported, never left running."""
    record = _install_fake_sdk(monkeypatch, hang=True)

    with pytest.raises(cs.CodexSessionTimeoutError, match=r"timed out after 0\.05s"):
        _use_gateway_env(monkeypatch)
        asyncio.run(
            cs.run_codex_turn(
                request=cs.CodexTurnRequest(prompt="p", timeout_sec=0.05),
                config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
                developer_instructions="i",
            )
        )

    assert record["interrupt_calls"] == 1
    assert record["closed"] is True
    assert not Path(record["codex_home_at_enter"]).exists()


def test_run_codex_turn_cancels_a_turn_that_ignores_the_interrupt(tmp_path, monkeypatch):
    """A turn that will not stop must still be cancelled, not leaked."""
    monkeypatch.setattr(cs, "_INTERRUPT_TIMEOUT_SEC", 0.05)
    record = _install_fake_sdk(monkeypatch, hang=True, honor_interrupt=False)

    with pytest.raises(cs.CodexSessionTimeoutError):
        _use_gateway_env(monkeypatch)
        asyncio.run(
            cs.run_codex_turn(
                request=cs.CodexTurnRequest(prompt="p", timeout_sec=0.05),
                config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
                developer_instructions="i",
            )
        )

    assert record["interrupt_calls"] == 1
    assert not Path(record["codex_home_at_enter"]).exists()


def test_run_codex_turn_preserves_cancellation_across_a_transient_cleanup_race(tmp_path, monkeypatch):
    """Caller cancellation still waits for secure CODEX_HOME removal."""
    race = _install_transient_codex_home_cleanup_race(monkeypatch, busy_failures=1)
    record = _install_fake_sdk(monkeypatch, hang=True, honor_interrupt=False)

    async def _cancel_running_turn() -> None:
        _use_gateway_env(monkeypatch)
        task = asyncio.create_task(
            cs.run_codex_turn(
                request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
                config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
                developer_instructions="i",
            )
        )
        while "codex_home_at_enter" not in record:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_cancel_running_turn())

    assert race["calls"] == 2
    assert record["closed"] is True
    assert not Path(record["codex_home_at_enter"]).exists()


def test_run_codex_turn_wraps_sdk_failures_with_context(tmp_path, monkeypatch):
    """An SDK failure surfaces as a Codex session error naming the cause."""
    race = _install_transient_codex_home_cleanup_race(monkeypatch, busy_failures=1)
    record = _install_fake_sdk(monkeypatch, thread_start_error=RuntimeError("app-server refused the handshake"))

    with pytest.raises(cs.CodexSessionError, match="app-server refused the handshake"):
        _use_gateway_env(monkeypatch)
        asyncio.run(
            cs.run_codex_turn(
                request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
                config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
                developer_instructions="i",
            )
        )

    assert race["calls"] == 2
    assert record["closed"] is True
    assert not Path(record["codex_home_at_enter"]).exists()


def test_run_codex_turn_fails_before_starting_when_the_gateway_is_unconfigured(tmp_path, monkeypatch):
    """A misconfigured gateway must fail without opening a thread."""
    record = _install_fake_sdk(monkeypatch)

    with pytest.raises(cs.CodexSessionUnavailableError):
        asyncio.run(
            cs.run_codex_turn(
                request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
                config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
                developer_instructions="i",
            )
        )

    assert "config" not in record


def test_load_codex_sdk_reports_a_missing_install(monkeypatch):
    """A missing SDK must name the package and how to install it."""
    monkeypatch.setitem(sys.modules, "openai_codex", None)

    with pytest.raises(cs.CodexSessionUnavailableError, match="openai_codex is not installed"):
        cs.load_codex_sdk()


def test_load_codex_sdk_returns_the_installed_module():
    """The happy path hands back the real SDK module."""
    sdk = pytest.importorskip("openai_codex")

    assert cs.load_codex_sdk() is sdk


# --------------------------------------------------------------------------- # Result and usage normalization
# --------------------------------------------------------------------------- #


def test_run_codex_turn_normalizes_usage(tmp_path, monkeypatch):
    """The turn's token usage is normalized into the canonical four-key dict, input counting only uncached tokens."""
    result = _FakeTurnResult(
        final_response="  wrote the report  ",
        usage=type(
            "_Usage",
            (),
            {
                "last": _FakeUsageBreakdown(
                    {
                        "input_tokens": 120,
                        "output_tokens": 34,
                        "cached_input_tokens": 12,
                        "reasoning_output_tokens": 4096,
                    }
                )
            },
        ),
    )
    _install_fake_sdk(monkeypatch, result=result)

    _use_gateway_env(monkeypatch)
    session = asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        )
    )

    assert session.text == "wrote the report"
    assert session.error == ""
    assert session.usage == {
        "input_tokens": 108,
        "output_tokens": 34,
        "cache_read_input_tokens": 12,
        "reasoning_output_tokens": 4096,
    }


def test_run_codex_turn_surfaces_an_in_band_turn_error(tmp_path, monkeypatch):
    """A turn that completes carrying an error is not a success."""
    error = type("_Error", (), {"message": "rate limit exceeded"})()
    _install_fake_sdk(monkeypatch, result=_FakeTurnResult(final_response=None, error=error))

    _use_gateway_env(monkeypatch)
    session = asyncio.run(
        cs.run_codex_turn(
            request=cs.CodexTurnRequest(prompt="p", timeout_sec=5.0),
            config=cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        )
    )

    assert session.error == "rate limit exceeded"
    assert session.text == ""


def test_normalize_codex_usage_reads_only_the_last_turn():
    """``total`` accumulates across the thread; only ``last`` describes this turn."""
    usage = type(
        "_Usage",
        (),
        {
            "last": _FakeUsageBreakdown({"input_tokens": 7, "output_tokens": 9}),
            "total": _FakeUsageBreakdown({"input_tokens": 700, "output_tokens": 900}),
        },
    )

    assert cs.normalize_codex_usage(usage)["input_tokens"] == 7


def test_normalize_codex_usage_accepts_a_plain_mapping():
    """Mapping-shaped usage is normalized the same way as the typed model."""
    assert cs.normalize_codex_usage({"last": {"input_tokens": 3, "output_tokens": 4}}) == {
        "input_tokens": 3,
        "output_tokens": 4,
        "cache_read_input_tokens": 0,
        "reasoning_output_tokens": 0,
    }


def test_normalize_codex_usage_tolerates_missing_and_malformed_counts():
    """Token accounting is diagnostic; a bad count must not sink a good run."""
    assert cs.normalize_codex_usage(None) == {}
    assert cs.normalize_codex_usage(object()) == {}
    assert cs.normalize_codex_usage({"last": {"input_tokens": "abc", "output_tokens": True}}) == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "reasoning_output_tokens": 0,
    }


# --------------------------------------------------------------------------- # Long-lived sessions
# --------------------------------------------------------------------------- #


async def _drain(session: cs.CodexSession, prompts: tuple[str, ...]) -> None:
    """Run each prompt as one turn on an already-started session."""
    for prompt in prompts:
        await session.turn(cs.CodexTurnRequest(prompt, timeout_sec=5.0))


def test_codex_session_reuses_one_thread_across_turns(tmp_path, monkeypatch):
    """Continuity is the point: a second turn must not re-seed a new thread."""
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch, HYPERLOOM_RUNTIME_DIR=str(tmp_path / "runtime"))

    async def _run() -> None:
        async with cs.CodexSession(
            cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        ) as session:
            await _drain(session, ("tick 1", "tick 2", "tick 3"))

    asyncio.run(_run())

    assert record["thread_start_calls"] == 1
    assert record["turn_prompts"] == ["tick 1", "tick 2", "tick 3"]
    assert len(set(record["turn_threads"])) == 1


def test_codex_session_starts_a_new_thread_after_a_reset(tmp_path, monkeypatch):
    """Compaction drops the conversation; the next turn opens a fresh thread."""
    record = _install_fake_sdk(monkeypatch)

    _use_gateway_env(monkeypatch, HYPERLOOM_RUNTIME_DIR=str(tmp_path / "runtime"))

    async def _run() -> None:
        async with cs.CodexSession(
            cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        ) as session:
            await _drain(session, ("before",))
            session.reset_thread()
            await _drain(session, ("after",))

    asyncio.run(_run())

    assert record["thread_start_calls"] == 2
    assert len(set(record["turn_threads"])) == 2


def test_codex_session_keeps_codex_home_alive_until_close(tmp_path, monkeypatch):
    """The private state directory is session-scoped, not per turn."""
    record = _install_fake_sdk(monkeypatch)
    seen: list[bool] = []

    async def _run() -> None:
        _use_gateway_env(monkeypatch, HYPERLOOM_RUNTIME_DIR=str(tmp_path / "runtime"))
        session = cs.CodexSession(
            cs.CodexSessionConfig(cwd=tmp_path, model="m"),
            developer_instructions="i",
        )
        await session.start()
        try:
            for prompt in ("first", "second"):
                await session.turn(cs.CodexTurnRequest(prompt, timeout_sec=5.0))
                seen.append(Path(record["codex_home_at_enter"]).is_dir())
        finally:
            await session.aclose()

    asyncio.run(_run())

    assert seen == [True, True]
    assert not Path(record["codex_home_at_enter"]).exists()


def test_codex_session_close_is_idempotent(tmp_path, monkeypatch):
    """A caller closes backends in a ``finally``; a double close is normal."""
    _install_fake_sdk(monkeypatch)

    async def _run() -> None:
        _use_gateway_env(monkeypatch, HYPERLOOM_RUNTIME_DIR=str(tmp_path / "runtime"))
        session = cs.CodexSession(cs.CodexSessionConfig(cwd=tmp_path, model="m"))
        await session.start()
        await session.aclose()
        await session.aclose()

    asyncio.run(_run())


def test_codex_session_turn_forwards_the_output_schema(tmp_path, monkeypatch):
    """Each turn carries its own structured-output constraint."""
    record = _install_fake_sdk(monkeypatch)
    schema = {"type": "object", "additionalProperties": False, "properties": {}, "required": []}

    _use_gateway_env(monkeypatch, HYPERLOOM_RUNTIME_DIR=str(tmp_path / "runtime"))

    async def _run() -> None:
        async with cs.CodexSession(cs.CodexSessionConfig(cwd=tmp_path, model="m")) as session:
            await session.turn(cs.CodexTurnRequest("p", timeout_sec=5.0, output_schema=schema))

    asyncio.run(_run())

    assert record["turn_options"]["output_schema"] == schema


def test_codex_session_turn_before_start_is_rejected(tmp_path):
    """A turn on an unstarted session is a caller bug, not a provider failure."""
    session = cs.CodexSession(cs.CodexSessionConfig(cwd=tmp_path, model="m"))

    with pytest.raises(cs.CodexSessionError, match="not started"):
        asyncio.run(session.turn(cs.CodexTurnRequest("p", timeout_sec=5.0)))


# --------------------------------------------------------------------------- # Installed-SDK contract
# --------------------------------------------------------------------------- #


def test_installed_codex_sdk_exposes_the_api_this_module_drives():
    """Guard the SDK surface so an upgrade fails here, not mid-session."""
    sdk = pytest.importorskip("openai_codex")

    assert {"read_only", "workspace_write", "full_access"} <= set(sdk.Sandbox.__members__)
    assert "deny_all" in sdk.ApprovalMode.__members__
    config_fields = sdk.CodexConfig.__dataclass_fields__
    for field_name in ("codex_bin", "config_overrides", "cwd", "env", "client_name", "client_title"):
        assert field_name in config_fields, field_name
    for method in ("thread_start", "close"):
        assert hasattr(sdk.AsyncCodex, method), method
    assert hasattr(sdk.AsyncThread, "turn")
    assert "output_schema" in inspect.signature(sdk.AsyncThread.turn).parameters
    for method in ("run", "interrupt"):
        assert hasattr(sdk.AsyncTurnHandle, method), method
    for attr in ("final_response", "items", "usage", "error"):
        assert attr in sdk.TurnResult.__annotations__, attr
