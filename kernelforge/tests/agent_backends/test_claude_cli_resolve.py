# Copyright Advanced Micro Devices, Inc. All rights reserved.

"""Tests for robust claude CLI resolution (RCA root cause 1): env override, PATH discovery, and graceful fallback when
the binary is absent, plus offline preflight validation of an explicitly configured CLI.
"""

from __future__ import annotations

import os
import stat
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kernelforge.agent_backends.base import (
    AgentHook,
    AgentHooks,
    AgentRunSpec,
    AgentRuntimeConfig,
)
from kernelforge.agent_backends.claude import (
    ClaudeBackend,
    ClaudeUnavailableError,
    _prepare_claude_environment,
    _sdk_hooks,
    resolve_claude_cli,
)


def _make_exe(path):
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def _make_cli(path, version_line):
    path.write_text(f"#!/bin/sh\necho '{version_line}'\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def test_env_override_generic_agent_cli(tmp_path, monkeypatch):
    exe = _make_cli(tmp_path / "claude", "2.1.0 (Claude Code)")
    monkeypatch.setenv("FORGE_AGENT_CLI", exe)
    assert resolve_claude_cli() == exe


def test_env_override_naming_another_providers_cli_is_ignored(tmp_path, monkeypatch, caplog):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    claude = _make_cli(bindir / "claude", "2.1.0 (Claude Code)")
    monkeypatch.setenv("FORGE_AGENT_CLI", _make_cli(tmp_path / "codex", "codex-cli 0.9.0"))
    monkeypatch.setenv("PATH", str(bindir))

    assert resolve_claude_cli() == claude
    assert "ignoring FORGE_AGENT_CLI" in caplog.text


def test_bundled_sdk_cli_is_the_last_resort(tmp_path, monkeypatch):
    bundled = _make_cli(tmp_path / "bundled-claude", "2.1.0 (Claude Code)")
    monkeypatch.delenv("FORGE_AGENT_CLI", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("kernelforge.agent_backends.claude._bundled_claude_cli", lambda: bundled)

    result = resolve_claude_cli()

    # A host may carry Claude Code at one of the fixed system paths, which outrank the bundled copy.
    assert result == bundled or (result.startswith(("/usr/", "/opt/")) and os.access(result, os.X_OK))


def test_bundled_sdk_cli_points_at_the_sdk_package():
    import claude_agent_sdk

    from kernelforge.agent_backends.claude import _bundled_claude_cli

    found = _bundled_claude_cli()
    assert found in ("", str(Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"))


def test_explicit_runtime_cli_path(tmp_path, monkeypatch):
    exe = _make_exe(tmp_path / "claude")
    monkeypatch.delenv("FORGE_AGENT_CLI", raising=False)
    assert resolve_claude_cli(exe) == exe


def test_env_override_ignored_when_not_executable(tmp_path, monkeypatch):
    # A non-existent override must not be returned; falls through to which/search, ending at either a real executable
    # on this host or the bare name.
    bad = str(tmp_path / "nope")
    monkeypatch.setenv("FORGE_AGENT_CLI", bad)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    result = resolve_claude_cli()
    assert result != bad
    assert result == "claude" or (os.path.isfile(result) and os.access(result, os.X_OK))


@pytest.mark.parametrize("invalid", ["missing", "directory", "not-executable"])
def test_explicit_cli_pin_is_not_replaced_by_discovery(tmp_path, monkeypatch, invalid):
    """Keep a bad explicit pin selected so validation can report it."""
    good = _make_exe(tmp_path / "claude")
    bad_path = tmp_path / "bad-pin"
    if invalid == "directory":
        bad_path.mkdir()
    elif invalid == "not-executable":
        _make_exe(bad_path)
        real_access = os.access
        monkeypatch.setattr(os, "access", lambda path, mode: str(path) != str(bad_path) and real_access(path, mode))
    bad = str(bad_path)
    monkeypatch.setenv("FORGE_AGENT_CLI", good)
    which = Mock(return_value=good)
    monkeypatch.setattr("kernelforge.agent_backends.claude.shutil.which", which)

    assert resolve_claude_cli(bad) == bad
    which.assert_not_called()


def test_path_discovery(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = _make_exe(bindir / "claude")
    monkeypatch.delenv("FORGE_AGENT_CLI", raising=False)
    monkeypatch.setenv("PATH", str(bindir))
    assert resolve_claude_cli() == exe


def test_resolve_returns_existing_or_bare(tmp_path, monkeypatch):
    # With no env override and a stripped PATH, the resolver returns either a real existing executable (a common
    # prefix on this host) or the bare name "claude" as last resort -- never a stale path that does not exist.
    monkeypatch.delenv("FORGE_AGENT_CLI", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    result = resolve_claude_cli()
    assert result == "claude" or (os.path.isfile(result) and os.access(result, os.X_OK))


@pytest.fixture
def preflight_backend(monkeypatch, tmp_path):
    """Construct normally but forbid any SDK query or model probe."""
    query = Mock(side_effect=AssertionError("preflight must not query the SDK"))
    monkeypatch.setattr("kernelforge.agent_backends.claude._load_claude_sdk", lambda: (query, Mock()))
    probe = Mock(side_effect=AssertionError("preflight must not probe a model"))
    monkeypatch.setattr(ClaudeBackend, "probe", probe)
    monkeypatch.delenv("FORGE_AGENT_CLI", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    backend = ClaudeBackend(AgentRuntimeConfig(provider="claude", model="claude-test"))
    yield backend
    query.assert_not_called()
    probe.assert_not_called()


def test_preflight_leaves_the_unpinned_cli_to_the_backend(tmp_path, monkeypatch, preflight_backend):
    """Without an explicit executable there is nothing to validate, so nothing is launched."""
    monkeypatch.setenv("FORGE_AGENT_CLI", _make_exe(tmp_path / "claude"))
    run = Mock(side_effect=AssertionError("an unpinned CLI must not be launched"))
    monkeypatch.setattr(subprocess, "run", run)

    assert preflight_backend.preflight() is None

    run.assert_not_called()


@pytest.mark.parametrize("output", [b"other tool 1.0", b""])
def test_preflight_rejects_wrong_explicit_cli(tmp_path, monkeypatch, preflight_backend, output):
    exe = _make_exe(tmp_path / "claude")
    preflight_backend.runtime = replace(preflight_backend.runtime, executable=exe)
    run = Mock(return_value=subprocess.CompletedProcess([exe, "--version"], 0, output, b""))
    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(ClaudeUnavailableError, match="does not appear to be Claude") as exc:
        preflight_backend.preflight()

    assert exe in str(exc.value)
    run.assert_called_once_with([exe, "--version"], capture_output=True, timeout=10, check=False)


def test_preflight_rejects_explicit_cli_timeout(tmp_path, monkeypatch, preflight_backend):
    exe = _make_exe(tmp_path / "claude")
    preflight_backend.runtime = replace(preflight_backend.runtime, executable=exe)
    timeout = subprocess.TimeoutExpired([exe, "--version"], 10)
    run = Mock(side_effect=timeout)
    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(ClaudeUnavailableError, match="version check failed") as exc:
        preflight_backend.preflight()

    assert exc.value.__cause__ is timeout
    run.assert_called_once_with([exe, "--version"], capture_output=True, timeout=10, check=False)


@pytest.mark.parametrize("selection", ["path", "command"])
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_preflight_accepts_only_the_explicit_cli_version(tmp_path, monkeypatch, preflight_backend, selection, stream):
    exe = _make_exe(tmp_path / "selected-claude")
    other = _make_exe(tmp_path / "other-claude")
    pin = exe if selection == "path" else "selected-claude"
    preflight_backend.runtime = replace(preflight_backend.runtime, executable=pin)
    monkeypatch.setenv("FORGE_AGENT_CLI", other)
    which = Mock(side_effect=lambda name: exe if name == "selected-claude" else other)
    monkeypatch.setattr("kernelforge.agent_backends.claude.shutil.which", which)
    output = {"stdout": b"", "stderr": b""}
    output[stream] = b"2.1.0 (Claude Code)\n"
    run = Mock(return_value=subprocess.CompletedProcess([exe, "--version"], 0, **output))
    monkeypatch.setattr(subprocess, "run", run)

    assert preflight_backend.preflight() is None

    run.assert_called_once_with([exe, "--version"], capture_output=True, timeout=10, check=False)
    if selection == "path":
        which.assert_not_called()


@pytest.mark.parametrize("invalid", ["missing", "directory", "not-executable"])
def test_preflight_rejects_bad_explicit_pin_despite_working_default(tmp_path, monkeypatch, preflight_backend, invalid):
    good = _make_exe(tmp_path / "claude")
    bad_path = tmp_path / "bad-pin"
    if invalid == "directory":
        bad_path.mkdir()
    elif invalid == "not-executable":
        _make_exe(bad_path)
        real_access = os.access
        monkeypatch.setattr(os, "access", lambda path, mode: str(path) != str(bad_path) and real_access(path, mode))
    bad = str(bad_path)
    preflight_backend.runtime = replace(preflight_backend.runtime, executable=bad)
    monkeypatch.setenv("FORGE_AGENT_CLI", good)
    which = Mock(side_effect=lambda name: good if name == "claude" else None)
    monkeypatch.setattr("kernelforge.agent_backends.claude.shutil.which", which)
    run = Mock(side_effect=AssertionError("a bad pin must not launch a different CLI"))
    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(ClaudeUnavailableError, match="Claude CLI is not executable") as exc:
        preflight_backend.preflight()

    assert bad in str(exc.value)
    assert all(call.args[0] != "claude" for call in which.call_args_list)
    run.assert_not_called()


@pytest.mark.parametrize("error_type", [FileNotFoundError, PermissionError, OSError])
def test_preflight_wraps_native_launch_errors(tmp_path, monkeypatch, preflight_backend, error_type):
    exe = _make_exe(tmp_path / "claude")
    preflight_backend.runtime = replace(preflight_backend.runtime, executable=exe)
    error = error_type("native launch failure")
    run = Mock(side_effect=error)
    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(ClaudeUnavailableError, match="version check failed: native launch failure") as exc:
        preflight_backend.preflight()

    assert exc.value.__cause__ is error
    run.assert_called_once_with([exe, "--version"], capture_output=True, timeout=10, check=False)


def test_preflight_rejects_nonzero_version_even_if_it_mentions_claude(tmp_path, monkeypatch, preflight_backend):
    exe = _make_exe(tmp_path / "claude")
    preflight_backend.runtime = replace(preflight_backend.runtime, executable=exe)
    run = Mock(return_value=subprocess.CompletedProcess([exe, "--version"], 7, b"Claude Code", b"loader failed"))
    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(ClaudeUnavailableError, match="does not appear to be Claude") as exc:
        preflight_backend.preflight()

    assert "loader failed" in str(exc.value)
    run.assert_called_once_with([exe, "--version"], capture_output=True, timeout=10, check=False)


def test_validate_runtime_needs_no_sdk_or_backend_instance(tmp_path, monkeypatch):
    exe = _make_exe(tmp_path / "claude")
    runtime = AgentRuntimeConfig(provider="claude", model="claude-test", executable=exe)
    sdk = Mock(side_effect=AssertionError("CLI validation must not load the SDK"))
    prepare = Mock(side_effect=AssertionError("CLI validation must not rewrite the environment"))
    probe = Mock(side_effect=AssertionError("CLI validation must not probe a model"))
    monkeypatch.setattr("kernelforge.agent_backends.claude._load_claude_sdk", sdk)
    monkeypatch.setattr("kernelforge.agent_backends.claude._prepare_claude_environment", prepare)
    monkeypatch.setattr(ClaudeBackend, "probe", probe)
    run = Mock(return_value=subprocess.CompletedProcess([exe, "--version"], 0, b"Claude Code", b""))
    monkeypatch.setattr(subprocess, "run", run)

    assert ClaudeBackend.validate_runtime(runtime) is None

    sdk.assert_not_called()
    prepare.assert_not_called()
    probe.assert_not_called()
    run.assert_called_once_with([exe, "--version"], capture_output=True, timeout=10, check=False)


def test_claude_backend_maps_additional_directories(tmp_path):
    """Map provider-neutral read directories to Claude SDK add_dirs."""
    backend = object.__new__(ClaudeBackend)
    backend.runtime = AgentRuntimeConfig(
        provider="claude",
        model="claude-test",
    )
    extra = tmp_path / "read-only"
    spec = AgentRunSpec(
        system_prompt="Inspect references.",
        user_prompt="Prepare the driver.",
        cwd=str(tmp_path),
        additional_directories=[str(extra)],
    )

    options = backend._provider_options(spec)

    assert options["add_dirs"] == [str(extra)]


def test_claude_probe_checks_selected_model_with_configured_gateway(
    tmp_path,
    monkeypatch,
):
    backend = object.__new__(ClaudeBackend)
    backend.runtime = AgentRuntimeConfig(
        provider="claude",
        model="claude-opus-5",
        executable="/usr/bin/claude",
    )
    monkeypatch.setattr(backend, "preflight", lambda: None)
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            returncode=0,
            stdout='{"result":"OK"}',
            stderr="",
        )

    monkeypatch.setattr(
        "kernelforge.agent_backends.claude.subprocess.run",
        fake_run,
    )
    result = backend.probe(cwd=str(tmp_path))

    assert result.text == "OK"
    assert captured["command"][captured["command"].index("--model") + 1] == ("claude-opus-5")
    assert captured["kwargs"]["cwd"] == str(tmp_path)


def test_claude_probe_rejects_unsupported_model(tmp_path, monkeypatch):
    backend = object.__new__(ClaudeBackend)
    backend.runtime = AgentRuntimeConfig(
        provider="claude",
        model="claude-opus-5",
        executable="/usr/bin/claude",
    )
    monkeypatch.setattr(backend, "preflight", lambda: None)
    monkeypatch.setattr(
        "kernelforge.agent_backends.claude.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="model not available",
        ),
    )

    with pytest.raises(ClaudeUnavailableError, match="model not available"):
        backend.probe(cwd=str(tmp_path))


def test_claude_probe_waits_out_a_gateway_slower_than_a_minute(tmp_path, monkeypatch):
    backend = object.__new__(ClaudeBackend)
    backend.runtime = AgentRuntimeConfig(
        provider="claude",
        model="claude-opus-5",
        executable="/usr/bin/claude",
    )
    monkeypatch.setattr(backend, "preflight", lambda: None)
    answers_after_sec = 90

    def slow_gateway(command, **kwargs):
        if kwargs["timeout"] < answers_after_sec:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SimpleNamespace(returncode=0, stdout='{"result":"OK"}', stderr="")

    monkeypatch.setattr("kernelforge.agent_backends.claude.subprocess.run", slow_gateway)

    assert backend.probe(cwd=str(tmp_path)).text == "OK"


def test_claude_hook_mapping_is_environment_independent():
    """Translate populated and empty hook attributes deterministically."""
    callback = object()

    class FakeMatcher:
        """Record keyword arguments passed to the SDK matcher."""

        def __init__(self, **kwargs):
            """Store normalized matcher options."""
            self.kwargs = kwargs

    translated = _sdk_hooks(
        AgentHooks(
            pre_tool_use=[
                AgentHook(
                    matcher="Edit",
                    callback=callback,
                    timeout_sec=7,
                ),
            ],
            stop=[AgentHook(matcher="", callback=callback)],
        ),
        FakeMatcher,
    )

    assert set(translated) == {"PreToolUse", "Stop"}
    assert translated["PreToolUse"][0].kwargs == {
        "hooks": [callback],
        "matcher": "Edit",
        "timeout": 7,
    }
    assert translated["Stop"][0].kwargs == {"hooks": [callback]}


def test_prepare_claude_environment_keeps_the_operators_route(monkeypatch):
    """Apply the root sandbox flag and leave the operator's route alone."""

    def fake_geteuid() -> int:
        """Simulate a root process in any CI environment."""
        return 0

    monkeypatch.setattr(os, "geteuid", fake_geteuid)
    monkeypatch.delenv("IS_SANDBOX", raising=False)
    monkeypatch.setenv(
        "ANTHROPIC_BASE_URL",
        "https://gateway.example/llm-gateway/",
    )

    _prepare_claude_environment()

    assert os.environ["IS_SANDBOX"] == "1"
    assert os.environ["ANTHROPIC_BASE_URL"] == "https://gateway.example/llm-gateway"


def test_prepare_claude_environment_drops_a_duplicated_version_suffix(monkeypatch):
    """The CLI appends /v1/messages, so a base already carrying /v1 404s."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example/llm-proxy/v1")

    _prepare_claude_environment()

    assert os.environ["ANTHROPIC_BASE_URL"] == "https://gateway.example/llm-proxy"


def test_prepare_claude_environment_expands_only_the_credential_header_refs(monkeypatch):
    """The CLI reads this variable itself, so a credential ${VAR} is resolved first; any other name would hand the
    CLI a secret its environment does not carry, so it is sent as written."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "expanded-secret")
    monkeypatch.setenv("GITHUB_TOKEN", "github-secret")
    monkeypatch.setenv(
        "ANTHROPIC_CUSTOM_HEADERS",
        "Ocp-Apim-Subscription-Key: ${ANTHROPIC_API_KEY}\nX-Token: ${GITHUB_TOKEN}",
    )

    _prepare_claude_environment()

    expected = "Ocp-Apim-Subscription-Key: expanded-secret\nX-Token: ${GITHUB_TOKEN}"
    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"] == expected


def test_prepare_claude_environment_leaves_plain_headers_alone(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "user: alice")
    _prepare_claude_environment()
    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"] == "user: alice"


def test_prepare_claude_environment_rewrites_json_headers(monkeypatch):
    """The CLI understands only the newline form, so normalize JSON into it."""
    monkeypatch.setenv(
        "ANTHROPIC_CUSTOM_HEADERS",
        '{"Ocp-Apim-Subscription-Key": "sub123", "user": "alice"}',
    )

    _prepare_claude_environment()

    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"] == ("Ocp-Apim-Subscription-Key: sub123\nuser: alice")


def test_prepare_claude_environment_keeps_unparseable_headers(monkeypatch):
    """Nothing parses out, so leave the operator's value for the CLI to reject."""
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "no-colon-here")
    _prepare_claude_environment()
    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"] == "no-colon-here"
