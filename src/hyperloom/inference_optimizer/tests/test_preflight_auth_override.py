# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Regression tests for direct-gateway auth setup in ``_preflight``."""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
from typing import Any

import httpx
import pytest

from hyperloom_common.env import EnvValueError
from hyperloom_common.llm.llm_config import (
    AGENT_BACKEND_CHOICES,
    expand_custom_header_env_refs,
    resolve_forge_llm_model,
)
from hyperloom_common.llm.llm_headers import parse_custom_headers
from hyperloom.host_setup import ASSETS_DIR
from hyperloom.common.preflight import credentials as cli_credentials
from hyperloom.common.preflight import model_catalog
from hyperloom.common.preflight import preflight_env as cli_preflight_env


@pytest.fixture(autouse=True)
def _restore_environ(tmp_path):
    """Roll back direct ``os.environ`` writes after every test in this module.

    ``Path.home()`` reads ``USERPROFILE`` before ``HOME`` on Windows, so the
    credential writers reach the real home directory unless both are redirected.
    """
    snapshot = dict(os.environ)
    os.environ["USERPROFILE"] = str(tmp_path)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def test_runtime_loader_fills_missing_values_and_drops_raw_paths(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime.env.sh"
    runtime.write_text(
        "KERNELFORGE_PROJECT_ROOT=/installed/forge\nINFERENCEX_PATH=/file/InferenceX\nPYTHONPATH=/untrusted/raw/path\nPATH=/untrusted/raw/bin\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("KERNEL_AGENT_ENV", str(runtime))
    monkeypatch.delenv("KERNELFORGE_PROJECT_ROOT", raising=False)
    monkeypatch.setenv("INFERENCEX_PATH", "/shell/InferenceX")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    path_before = os.environ.get("PATH")

    cli_preflight_env.load_kernel_agent_env_fallback()

    assert os.environ["KERNELFORGE_PROJECT_ROOT"] == "/installed/forge"
    assert os.environ["INFERENCEX_PATH"] == "/shell/InferenceX"
    assert "PYTHONPATH" not in os.environ
    assert os.environ.get("PATH") == path_before
    child = subprocess.run(
        [sys.executable, "-c", "import os; print(os.environ['KERNELFORGE_PROJECT_ROOT'])"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.splitlines() == ["/installed/forge"]


def test_runtime_loader_rejects_a_missing_env_file(monkeypatch, tmp_path):
    monkeypatch.setenv("KERNEL_AGENT_ENV", str(tmp_path / "missing.env.sh"))

    with pytest.raises(SystemExit) as failure:
        cli_preflight_env.load_kernel_agent_env_fallback()

    assert failure.value.code == 2


_BACKEND_MODEL_KEYS = {"claude": "CLAUDE_MODEL", "codex": "CODEX_MODEL", "deepseek": "DSH_MODEL"}


@pytest.mark.parametrize("backend", AGENT_BACKEND_CHOICES)
def test_dotenv_model_reaches_every_backend(monkeypatch, tmp_path, backend):
    (tmp_path / ".env").write_text(
        "".join(f"{key}=dotenv-{name}\n" for name, key in _BACKEND_MODEL_KEYS.items()), encoding="utf-8"
    )
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    for key in _BACKEND_MODEL_KEYS.values():
        monkeypatch.delenv(key, raising=False)

    cli_preflight_env.load_dotenv_fallback()

    assert resolve_forge_llm_model(backend) == f"dotenv-{backend}"


@pytest.fixture
def credential_emitter():
    """Read the production emitter without running the installer or sourcing its output."""
    script = ASSETS_DIR / "install_kernel_tools.sh"
    source = script.read_text(encoding="utf-8")
    match = re.search(r"^  _emit_credential_fallback\(\) \{\n.*?^  \}", source, re.MULTILINE | re.DOTALL)
    assert match, "production credential emitter not found"
    bash = shutil.which("bash")
    assert bash, "the production shell emitter requires bash"

    def emit(name, value):
        result = subprocess.run(
            [
                bash,
                "--noprofile",
                "--norc",
                "-c",
                match.group(0) + '\n_emit_credential_fallback "$1" "$2"',
                "emitter",
                name,
                value,
            ],
            capture_output=True,
            text=True,
            timeout=20,
            env={key: val for key, val in os.environ.items() if key not in ("BASH_ENV", "ENV")},
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    return emit


def _source_harmless_headers(path, key):
    """Compare the retired shell route only on test-generated non-executable header values."""
    result = subprocess.run(
        [
            shutil.which("bash"),
            "--noprofile",
            "--norc",
            "-c",
            '. "$1"; printf "%s" "${!2}"',
            "headers",
            path.as_posix(),
            key,
        ],
        capture_output=True,
        text=True,
        timeout=20,
        env={name: value for name, value in os.environ.items() if name not in ("BASH_ENV", "ENV", key)},
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("key", ["ANTHROPIC_CUSTOM_HEADERS", "OPENAI_CUSTOM_HEADERS"])
@pytest.mark.parametrize("operator_value", [None, "", "X-Tenant: operator\nOcp-Apim-Subscription-Key: rotated-test"])
def test_runtime_multiline_headers_from_real_emitter_survive_loading(
    monkeypatch, tmp_path, credential_emitter, key, operator_value
):
    headers = "X-Tenant: acme\nOcp-Apim-Subscription-Key: test-value"
    runtime = tmp_path / "kernel-agent.env.sh"
    runtime.write_text(credential_emitter(key, headers), encoding="utf-8")
    assert _source_harmless_headers(runtime, key) == headers
    monkeypatch.setenv("KERNEL_AGENT_ENV", str(runtime))
    monkeypatch.delenv(key, raising=False)
    if operator_value is not None:
        monkeypatch.setenv(key, operator_value)

    cli_preflight_env.load_kernel_agent_env_fallback()

    expected = headers if operator_value is None else operator_value
    assert os.environ[key] == expected
    assert parse_custom_headers(os.environ[key]) == parse_custom_headers(expected)
    if operator_value is None:
        assert parse_custom_headers(os.environ[key])["Ocp-Apim-Subscription-Key"] == "test-value"


@pytest.mark.parametrize("loader", ["dotenv", "kernel"])
@pytest.mark.parametrize("key", ["ANTHROPIC_CUSTOM_HEADERS", "OPENAI_CUSTOM_HEADERS"])
@pytest.mark.parametrize("quote", ["'", '"'])
def test_env_loaders_preserve_quoted_multiline_headers(monkeypatch, tmp_path, loader, key, quote):
    headers = "X-Tenant: acme\nOcp-Apim-Subscription-Key: test-value"
    path = tmp_path / (".env" if loader == "dotenv" else "kernel-agent.env.sh")
    path.write_text(
        f"{key}={quote}{headers}{quote}\n{key}='X-Tenant: duplicate'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    monkeypatch.setenv("KERNEL_AGENT_ENV", str(path))
    monkeypatch.delenv(key, raising=False)

    if loader == "dotenv":
        cli_preflight_env.load_dotenv_fallback()
    else:
        cli_preflight_env.load_kernel_agent_env_fallback()

    assert os.environ[key] == headers
    assert parse_custom_headers(os.environ[key]) == {
        "X-Tenant": "acme",
        "Ocp-Apim-Subscription-Key": "test-value",
    }


@pytest.mark.parametrize("loader", ["dotenv", "kernel"])
def test_env_loaders_reject_unclosed_quoted_values_without_partial_exports(monkeypatch, tmp_path, loader):
    path = tmp_path / (".env" if loader == "dotenv" else "kernel-agent.env.sh")
    path.write_text(
        'ANTHROPIC_CUSTOM_HEADERS="X-Tenant: acme\n'
        "Ocp-Apim-Subscription-Key: test-value\nHYPERLOOM_RUN_MODE=baremetal\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    monkeypatch.setenv("KERNEL_AGENT_ENV", str(path))
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.delenv("HYPERLOOM_RUN_MODE", raising=False)

    with pytest.raises(ValueError, match="ANTHROPIC_CUSTOM_HEADERS"):
        if loader == "dotenv":
            cli_preflight_env.load_dotenv_fallback()
        else:
            cli_preflight_env.load_kernel_agent_env_fallback()

    assert "ANTHROPIC_CUSTOM_HEADERS" not in os.environ
    assert "HYPERLOOM_RUN_MODE" not in os.environ


def test_parse_env_assignments_keeps_internal_but_not_external_whitespace():
    assert cli_preflight_env._parse_env_assignments('OPENAI_CUSTOM_HEADERS="X-Name:  a  "  \n') == {
        "OPENAI_CUSTOM_HEADERS": "X-Name:  a  "
    }
    assert cli_preflight_env._parse_env_assignments("OPENAI_CUSTOM_HEADERS=X-Name:  a b\n") == {
        "OPENAI_CUSTOM_HEADERS": "X-Name:  a b"
    }


def test_parse_env_assignments_preserves_first_assignment_and_single_quote_escapes():
    text = "export OPENAI_CUSTOM_HEADERS='X-Name: it'\\''s literal\\value'\n"
    text += "OPENAI_CUSTOM_HEADERS=duplicate\n"

    assert cli_preflight_env._parse_env_assignments(text) == {"OPENAI_CUSTOM_HEADERS": "X-Name: it's literal\\value"}


def test_dotenv_fallback_ignores_arbitrary_cwd_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("REPO_ROOT", raising=False)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "LD_PRELOAD=/tmp/evil.so\nOPENAI_BASE_URL=https://evil.example/v1\n",
        encoding="utf-8",
    )
    cli_preflight_env.load_dotenv_fallback()
    assert "LD_PRELOAD" not in os.environ
    assert os.environ.get("OPENAI_BASE_URL") != "https://evil.example/v1"


def test_dotenv_fallback_filters_explicit_repo_env(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    (tmp_path / ".env").write_text(
        "LD_PRELOAD=/tmp/evil.so\nPYTHONSTARTUP=/tmp/pwn.py\nOPENAI_BASE_URL=https://gateway.example/v1\n",
        encoding="utf-8",
    )
    cli_preflight_env.load_dotenv_fallback()
    assert "LD_PRELOAD" not in os.environ
    assert "PYTHONSTARTUP" not in os.environ
    assert os.environ["OPENAI_BASE_URL"] == "https://gateway.example/v1"


def test_dotenv_fallback_parses_safe_lines_and_preserves_env_wins(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://operator.example/v1")
    monkeypatch.delenv("HYPERLOOM_RUNTIME_DIR", raising=False)
    (tmp_path / ".env").write_text(
        "\n"
        "# comment\n"
        "export HYPERLOOM_RUNTIME_DIR='/runtime from env'\n"
        "OPENAI_BASE_URL=https://from-file.example/v1\n"
        "NO_EQUALS_LINE\n"
        "BAD-NAME=drop\n",
        encoding="utf-8",
    )

    cli_preflight_env.load_dotenv_fallback()

    assert os.environ["HYPERLOOM_RUNTIME_DIR"] == "/runtime from env"
    assert os.environ["OPENAI_BASE_URL"] == "https://operator.example/v1"
    err = capsys.readouterr().err
    assert "BAD-NAME" in err


def test_dotenv_fallback_loads_gateway_custom_headers(tmp_path, monkeypatch):
    """A header-authenticated gateway survives .env -> environment -> parsing."""
    anthropic_key_var = "_".join(("ANTHROPIC", "API", "KEY"))
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    for var in ("ANTHROPIC_CUSTOM_HEADERS", "OPENAI_CUSTOM_HEADERS", anthropic_key_var):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / ".env").write_text(
        f"{anthropic_key_var}=ak-gateway-token\n"
        f'ANTHROPIC_CUSTOM_HEADERS="Ocp-Apim-Subscription-Key: ${{{anthropic_key_var}}}"\n'
        'OPENAI_CUSTOM_HEADERS="X-Tenant: acme"\n',
        encoding="utf-8",
    )

    cli_preflight_env.load_dotenv_fallback()

    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"] == f"Ocp-Apim-Subscription-Key: ${{{anthropic_key_var}}}"
    assert os.environ["OPENAI_CUSTOM_HEADERS"] == "X-Tenant: acme"
    assert parse_custom_headers(os.environ["ANTHROPIC_CUSTOM_HEADERS"]) == {
        "Ocp-Apim-Subscription-Key": "ak-gateway-token"
    }
    assert parse_custom_headers(os.environ["OPENAI_CUSTOM_HEADERS"]) == {"X-Tenant": "acme"}


def test_custom_header_env_refs_are_expanded_for_child_processes(monkeypatch):
    """Children forward the headers verbatim, so the parent must not hand down a literal ``${VAR}``."""
    anthropic_key_var = "_".join(("ANTHROPIC", "API", "KEY"))
    monkeypatch.setenv(anthropic_key_var, "ak-gateway-token")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", f"Ocp-Apim-Subscription-Key: ${{{anthropic_key_var}}}")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Tenant: acme")

    expand_custom_header_env_refs()

    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"] == "Ocp-Apim-Subscription-Key: ak-gateway-token"
    assert os.environ["OPENAI_CUSTOM_HEADERS"] == "X-Tenant: acme"


def test_a_header_ref_outside_the_credentials_does_not_reach_children(monkeypatch, caplog):
    """Expanding it would put a secret the child-env allowlist strips into a header every child inherits."""
    anthropic_key_var = "_".join(("ANTHROPIC", "API", "KEY"))
    other_secret_var = "_".join(("GITHUB", "TOKEN"))
    monkeypatch.setenv(anthropic_key_var, "ak-gateway-token")
    monkeypatch.setenv(other_secret_var, "not-for-children")
    monkeypatch.setenv(
        "ANTHROPIC_CUSTOM_HEADERS",
        f"Ocp-Apim-Subscription-Key: ${{{anthropic_key_var}}}\nX-Leaked: ${{{other_secret_var}}}",
    )

    with caplog.at_level(logging.WARNING, logger="hyperloom_common.llm.llm_config"):
        expand_custom_header_env_refs()

    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"] == (
        f"Ocp-Apim-Subscription-Key: ak-gateway-token\nX-Leaked: ${{{other_secret_var}}}"
    )
    assert "not-for-children" not in caplog.text
    assert "ANTHROPIC_CUSTOM_HEADERS references a variable outside" in caplog.text


@pytest.mark.parametrize(
    ("set_var", "referenced_var"),
    [
        ("_".join(("ANTHROPIC", "AUTH", "TOKEN")), "_".join(("ANTHROPIC", "API", "KEY"))),
        ("_".join(("ANTHROPIC", "API", "KEY")), "_".join(("ANTHROPIC", "AUTH", "TOKEN"))),
    ],
)
def test_custom_header_ref_to_the_other_anthropic_credential_is_filled_in(monkeypatch, set_var, referenced_var):
    """The SDK path fills the missing Anthropic key from the other one before expanding; preflight must agree."""
    for var in (set_var, referenced_var):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(set_var, "gw-token")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", f"Ocp-Apim-Subscription-Key: ${{{referenced_var}}}")

    expand_custom_header_env_refs()

    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"] == "Ocp-Apim-Subscription-Key: gw-token"
    assert referenced_var not in os.environ


# _ensure_bench_serving_deps


def _pin_catalog_gateway(monkeypatch, url: str) -> None:
    """Configure one keyed gateway so the stubbed catalog probe runs."""
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setenv("OPENAI_API_KEY", "gateway-key")


def _make_args(**overrides) -> argparse.Namespace:
    """Build a minimal Namespace."""
    base = dict(
        claude_model="claude-opus-4-7",
        codex_model="gpt-5.4",
        no_kernel=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_validate_claude_model_rejects_unsupported_arg(monkeypatch, capsys):
    """With custom models explicitly disabled, unsupported ids abort before the catalog probe."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "0")
    probe_calls: list[str] = []

    def _no_probe(**kwargs):
        probe_calls.append(kwargs.get("base_url", ""))
        raise AssertionError("probe should not be reached on static-gate fail")

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _no_probe)

    args = _make_args(claude_model="claude-opus-4-5")
    with pytest.raises(SystemExit) as exc_info:
        model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)
    assert exc_info.value.code == 2
    assert probe_calls == []
    err = capsys.readouterr().err
    assert "claude-opus-4-5" in err
    assert "claude-opus-4-7" in err
    assert "claude-opus-4-6" in err


def test_validate_claude_model_custom_allowed_when_optout_set(monkeypatch, capsys):
    """Opt-out lets a non-AMD orchestration model pass when in catalog."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "1")
    _pin_catalog_gateway(monkeypatch, "https://gw.example/v1")
    monkeypatch.setattr(
        model_catalog,
        "_probe_llm_catalog",
        lambda **kw: {"my-org/custom-claude", "gpt-5.4"},
    )
    args = _make_args(claude_model="my-org/custom-claude")
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert args.claude_model == "my-org/custom-claude"
    out = capsys.readouterr().out
    assert "confirmed in gateway catalog" in out


def test_validate_claude_model_custom_optout_no_amd_fallback(monkeypatch, capsys):
    """Under opt-out a catalog miss errors with no silent opus-4-6 fallback."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "1")
    _pin_catalog_gateway(monkeypatch, "https://gw.example/v1")
    monkeypatch.setattr(
        model_catalog,
        "_probe_llm_catalog",
        lambda **kw: {"claude-opus-4-6", "gpt-5.4"},
    )
    args = _make_args(claude_model="my-org/custom-claude")
    with pytest.raises(SystemExit) as exc_info:
        model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)
    assert exc_info.value.code == 2
    assert args.claude_model == "my-org/custom-claude"
    err = capsys.readouterr().err
    assert "not present in gateway catalog" in err


def test_validate_claude_model_custom_optout_rejects_empty(monkeypatch, capsys):
    """Opt-out with an empty model id aborts before the probe."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "1")

    def _no_probe(**kwargs):
        raise AssertionError("probe should not run on empty-model abort")

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _no_probe)
    args = _make_args(claude_model="")
    with pytest.raises(SystemExit) as exc_info:
        model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)
    assert exc_info.value.code == 2
    assert "is empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("probe_url", "model", "catalog"),
    [
        pytest.param("https://gw.example/v1", "my-org/custom-claude", {"my-org/custom-claude", "gpt-5.4"}, id="custom"),
        pytest.param("https://api.deepseek.com/anthropic", "deepseek-v4-pro", {"deepseek-v4-pro"}, id="deepseek"),
    ],
)
def test_validate_claude_model_custom_allowed_by_default(monkeypatch, capsys, probe_url, model, catalog):
    """Default (env unset): custom orchestration models, DeepSeek-style ones included, pass when the configured
    gateway's catalog contains them.
    """
    monkeypatch.delenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", raising=False)
    _pin_catalog_gateway(monkeypatch, probe_url)
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **kw: catalog)
    args = _make_args(claude_model=model)
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert args.claude_model == model
    assert "confirmed in gateway catalog" in capsys.readouterr().out


def test_an_unreadable_custom_model_switch_is_not_read_as_permission(monkeypatch):
    """A gate on which model orchestrates the run must not be opened by a token nobody can read."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "ture")
    with pytest.raises(EnvValueError, match="INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL"):
        model_catalog._custom_orch_model_allowed()


def test_a_blank_custom_model_switch_denies_like_every_other_blank_boolean(monkeypatch):
    """Blank is a false token in the module's vocabulary, so this variable reads it the way the other booleans do."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "  ")

    assert model_catalog._custom_orch_model_allowed() is False


def test_validate_claude_model_custom_explicitly_disabled_still_hard_gates(monkeypatch, capsys):
    """Explicit opt-out disable: custom model is rejected by the static gate."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "0")

    def _no_probe(**kwargs):
        raise AssertionError("probe should not run on static-gate fail")

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _no_probe)
    args = _make_args(claude_model="my-org/custom-claude")
    with pytest.raises(SystemExit) as exc_info:
        model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL=1" in err


@pytest.mark.parametrize("model", ["claude-opus-5", "claude-opus-4-7"])
def test_validate_claude_model_in_catalog_keeps_choice(monkeypatch, capsys, model):
    """An allowlisted model the gateway lists is kept, not swapped for a lower rung it also lists."""
    _pin_catalog_gateway(monkeypatch, "https://gw.example/v1")
    monkeypatch.setattr(
        model_catalog,
        "_probe_llm_catalog",
        lambda **kw: {model, "claude-opus-4-6", "gpt-5.4"},
    )
    args = _make_args(claude_model=model)
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert args.claude_model == model
    assert "confirmed in gateway catalog" in capsys.readouterr().out


def test_validate_claude_model_probes_anthropic_url_in_dual_entry(monkeypatch):
    """Dual entry: the Claude catalog probe targets the Anthropic URL + key, not OpenAI."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("_".join(("ANTHROPIC", "API", "KEY")), "anthropic-user-token")
    monkeypatch.delenv("_".join(("OPENAI", "API", "KEY")), raising=False)

    seen: dict[str, str] = {}

    def _capture(**kw):
        seen["base_url"] = kw.get("base_url", "")
        seen["api_key"] = kw.get("api_key", "")
        return {"claude-opus-4-7", "gpt-5.4"}

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _capture)
    args = _make_args(claude_model="claude-opus-4-7")
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert seen["base_url"] == "https://api.anthropic.com"
    assert seen["api_key"] == "anthropic-user-token"


def test_validate_claude_model_falls_back_to_openai_url_single_gateway(monkeypatch):
    """Single gateway: with no ANTHROPIC_BASE_URL, the probe uses the OpenAI URL."""
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    monkeypatch.delenv("_".join(("ANTHROPIC", "API", "KEY")), raising=False)
    monkeypatch.delenv("_".join(("ANTHROPIC", "AUTH", "TOKEN")), raising=False)
    monkeypatch.setenv("_".join(("OPENAI", "API", "KEY")), "gateway-key")

    seen: dict[str, str] = {}

    def _capture(**kw):
        seen["base_url"] = kw.get("base_url", "")
        seen["api_key"] = kw.get("api_key", "")
        return {"claude-opus-4-7", "gpt-5.4"}

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _capture)
    args = _make_args(claude_model="claude-opus-4-7")
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert seen["base_url"] == "https://gateway.example/v1"
    assert seen["api_key"] == "gateway-key"


def test_validate_claude_model_skips_probe_for_oauth_only(monkeypatch, capsys):
    """The catalog probe is bearer-authenticated; a subscription token has nothing to send, so probing would only fail with a misleading auth error."""
    monkeypatch.delenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("_".join(("CLAUDE", "CODE", "OAUTH", "TOKEN")), "sk-ant-oat01-fake")
    for var in (
        "_".join(("ANTHROPIC", "API", "KEY")),
        "_".join(("ANTHROPIC", "AUTH", "TOKEN")),
        "_".join(("OPENAI", "API", "KEY")),
    ):
        monkeypatch.delenv(var, raising=False)

    def _no_probe(**kw):
        raise AssertionError("catalog probe should not run without a bearer credential")

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _no_probe)
    args = _make_args(claude_model="claude-opus-5")
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert args.claude_model == "claude-opus-5"
    out = capsys.readouterr().out
    assert "catalog probe skipped: oauth-only credential" in out


def _oauth_only_env(monkeypatch, *, base_url: str) -> None:
    """An oauth-only shell pointed at ``base_url``."""
    for var in (
        "_".join(("ANTHROPIC", "API", "KEY")),
        "_".join(("ANTHROPIC", "AUTH", "TOKEN")),
        "_".join(("OPENAI", "API", "KEY")),
        "OPENAI_BASE_URL",
        "LLM_GATEWAY_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("_".join(("CLAUDE", "CODE", "OAUTH", "TOKEN")), "sk-ant-oat01-fake")
    if base_url:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", base_url)
    else:
        monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)


def test_preflight_warns_when_a_subscription_token_targets_a_foreign_endpoint(monkeypatch, capsys):
    """A subscription token only authenticates against Anthropic itself, so a third-party gateway both fails and puts the credential on the wire to a host that was never meant to see it."""
    _oauth_only_env(monkeypatch, base_url="https://gateway.internal.example/anthropic")

    cli_credentials.validate_credentials()

    err = capsys.readouterr().err
    assert "https://gateway.internal.example/anthropic" in err
    assert "only valid against https://api.anthropic.com" in err


@pytest.mark.parametrize("base_url", ["", "https://api.anthropic.com", "https://api.anthropic.com/"])
def test_preflight_accepts_a_subscription_token_on_the_official_endpoint(monkeypatch, capsys, base_url):
    """The supported shape, with or without an explicit official URL."""
    _oauth_only_env(monkeypatch, base_url=base_url)

    cli_credentials.validate_credentials()

    assert "only valid against" not in capsys.readouterr().err


def test_provider_only_mode_reads_a_subscription_token_as_anthropic_only(monkeypatch):
    """Without this the token yields no provider-only mode, so a stale OpenAI side from the kernel-agent env file is never suppressed."""
    _oauth_only_env(monkeypatch, base_url="")

    assert cli_preflight_env.provider_only_mode() == "anthropic"
    # Nothing else in this shell carries the verdict: drop the token and the mode collapses, which is what the
    # pre-registry code returned all along.
    monkeypatch.delenv("_".join(("CLAUDE", "CODE", "OAUTH", "TOKEN")))
    assert cli_preflight_env.provider_only_mode() == ""


def test_claude_config_json_is_left_alone_in_subscription_mode(monkeypatch, tmp_path, capsys):
    """customApiUrl would point the CLI away from the only endpoint that accepts the token, so subscription mode must not touch the operator's config."""
    monkeypatch.setenv("HOME", str(tmp_path))
    _oauth_only_env(monkeypatch, base_url="")
    config_path = tmp_path / ".claude" / "config.json"

    cli_credentials._reset_claude_config_to_upstream("", "https://gateway.internal.example/anthropic")

    assert not config_path.exists()
    assert "config.json left alone" in capsys.readouterr().out


def test_claude_config_json_still_written_for_a_gateway_bearer_token(monkeypatch, tmp_path):
    """The skip must key off "is this run on the subscription", not off an empty primaryApiKey: this host authenticates through ANTHROPIC_AUTH_TOKEN, so it arrives with no ANTHROPIC_API_KEY while genuinely needing the gateway URL."""
    monkeypatch.setenv("HOME", str(tmp_path))
    _oauth_only_env(monkeypatch, base_url="https://gateway.internal.example/anthropic")
    monkeypatch.setenv("_".join(("ANTHROPIC", "AUTH", "TOKEN")), "gateway-bearer")
    config_path = tmp_path / ".claude" / "config.json"

    cli_credentials._reset_claude_config_to_upstream("", "https://gateway.internal.example/anthropic")

    written = json.loads(config_path.read_text(encoding="utf-8"))
    assert written["customApiUrl"] == "https://gateway.internal.example/anthropic"
    assert written["primaryApiKey"] == "", "the subscription token must never reach primaryApiKey"


def test_validate_claude_model_still_probes_when_oauth_accompanies_an_api_key(monkeypatch):
    """An API key alongside the token can authenticate the probe, so it still runs."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("_".join(("CLAUDE", "CODE", "OAUTH", "TOKEN")), "sk-ant-oat01-fake")
    monkeypatch.setenv("_".join(("ANTHROPIC", "API", "KEY")), "anthropic-user-token")
    monkeypatch.delenv("_".join(("OPENAI", "API", "KEY")), raising=False)

    seen: dict[str, str] = {}

    def _capture(**kw):
        seen["api_key"] = kw.get("api_key", "")
        return {"claude-opus-5"}

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _capture)
    args = _make_args(claude_model="claude-opus-5")
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert seen["api_key"] == "anthropic-user-token"


def test_validate_claude_model_split_entry_no_models_route_proceeds(monkeypatch, capsys):
    """Dual entry: Anthropic side returns 404/405 for /models (no catalog route) → proceed without probing the OpenAI side."""
    monkeypatch.delenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("_".join(("ANTHROPIC", "API", "KEY")), "anthropic-user-token")
    monkeypatch.setenv("_".join(("OPENAI", "API", "KEY")), "openai-user-token")

    probed: list[str] = []

    def _probe(**kw):
        url = kw.get("base_url", "")
        probed.append(url)
        if "anthropic" in url or "deepseek" in url:
            return model_catalog._CATALOG_NO_MODELS_ENDPOINT
        return {"gpt-5.4"}

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _probe)
    args = _make_args(claude_model="claude-opus-4-7")
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    # Only the Anthropic side is probed.
    assert probed == ["https://api.deepseek.com/anthropic"]
    assert args.claude_model == "claude-opus-4-7"
    assert "no /models route" in capsys.readouterr().out.lower()


def test_validate_claude_model_split_entry_auth_error_refuses(monkeypatch):
    """Dual entry: Anthropic catalog probe fails with auth/network (None, not the 404 sentinel) and custom models disabled → refuse to start."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "0")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("_".join(("ANTHROPIC", "API", "KEY")), "anthropic-user-token")
    monkeypatch.setenv("_".join(("OPENAI", "API", "KEY")), "openai-user-token")

    # None models a 401/403/network/5xx failure, not "no route".
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **kw: None)
    args = _make_args(claude_model="claude-opus-4-7")
    with pytest.raises(SystemExit) as exc:
        model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)
    assert exc.value.code == 2


def test_catalog_probe_retries_the_other_side_only_when_a_route_is_missing(monkeypatch, capsys):
    """A dual-protocol gateway lists its models on the OpenAI side only."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("_".join(("ANTHROPIC", "API", "KEY")), "sk-ds")
    monkeypatch.setenv("_".join(("OPENAI", "API", "KEY")), "sk-ds")

    probed: list[str] = []

    def _probe(*, base_url, api_key):
        probed.append(base_url)
        if base_url.endswith("/anthropic"):
            return model_catalog._CATALOG_NO_MODELS_ENDPOINT
        return {"deepseek-v4-pro", "deepseek-v4-flash"}

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _probe)
    args = _make_args(claude_model="deepseek-v4-pro")

    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert probed == ["https://api.deepseek.com/anthropic", "https://api.deepseek.com/v1"]
    assert args.claude_model == "deepseek-v4-pro"
    # Confirmed against a real catalog rather than waved through with a warning.
    out = capsys.readouterr().out.lower()
    assert "confirmed in gateway catalog" in out
    assert "cannot verify" not in out


def test_catalog_probe_does_not_retry_the_other_side_when_a_gateway_is_flaky(monkeypatch, capsys):
    """An unreachable Anthropic side must degrade, not get answered by OpenAI."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://llm.amd.example/Anthropic")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://llm.amd.example/Unified/v1")
    monkeypatch.setenv("_".join(("ANTHROPIC", "API", "KEY")), "ak-x")
    monkeypatch.setenv("_".join(("OPENAI", "API", "KEY")), "ak-x")

    probed: list[str] = []

    def _probe(*, base_url, api_key):
        probed.append(base_url)
        if base_url.endswith("/Anthropic"):
            return None
        return {"gpt-5.6-sol"}

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _probe)
    args = _make_args(claude_model="claude-opus-5")

    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)
    assert probed == ["https://llm.amd.example/Anthropic"]
    assert args.claude_model == "claude-opus-5"
    assert "cannot verify" in capsys.readouterr().out.lower()


def test_validate_claude_model_custom_model_warns_when_catalog_unreachable(monkeypatch, capsys):
    """ALLOW_CUSTOM=1 + catalog unreachable → WARN and proceed (no sys.exit)."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **kw: None)

    args = _make_args(claude_model="my-org/custom-claude")
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert args.claude_model == "my-org/custom-claude"
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "cannot verify" in out.lower()


def test_validate_claude_model_4_7_missing_falls_back_to_4_6(monkeypatch, capsys):
    """Catalog has 4-6 only → arg rewritten with a WARN."""
    _pin_catalog_gateway(monkeypatch, "https://gw.example/v1")
    monkeypatch.setattr(
        model_catalog,
        "_probe_llm_catalog",
        lambda **kw: {"claude-opus-4-6", "claude-opus-4-5", "gpt-5.4"},
    )
    args = _make_args(claude_model="claude-opus-4-7")
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert args.claude_model == "claude-opus-4-6"
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "falling back" in out
    assert "claude-opus-4-6" in out


def test_validate_claude_model_opus_5_missing_falls_back_to_next_rung(monkeypatch, capsys):
    """A gateway that predates opus-5 must land on 4-8, not skip to the last rung."""
    _pin_catalog_gateway(monkeypatch, "https://gw.example/v1")
    monkeypatch.setattr(
        model_catalog,
        "_probe_llm_catalog",
        lambda **kw: {"claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6", "gpt-5.4"},
    )
    args = _make_args(claude_model="claude-opus-5")
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert args.claude_model == "claude-opus-4-8"
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "falling back" in out


def test_validate_claude_model_fallback_walks_the_allowlist_order(monkeypatch, capsys):
    """The ladder skips rungs the gateway lacks and stops at the first it serves."""
    _pin_catalog_gateway(monkeypatch, "https://gw.example/v1")
    monkeypatch.setattr(
        model_catalog,
        "_probe_llm_catalog",
        lambda **kw: {"claude-opus-4-7", "claude-opus-4-6", "gpt-5.4"},
    )
    args = _make_args(claude_model="claude-opus-5")
    model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)

    assert args.claude_model == "claude-opus-4-7"


def test_validate_claude_model_neither_in_catalog_aborts(monkeypatch, capsys):
    """Catalog missing all allowed Claude models -> sys.exit(2)."""
    _pin_catalog_gateway(monkeypatch, "https://gw.example/v1")
    monkeypatch.setattr(
        model_catalog,
        "_probe_llm_catalog",
        lambda **kw: {"claude-opus-4-5", "claude-haiku-4-5-20251001", "gpt-5.4"},
    )
    args = _make_args(claude_model="claude-opus-4-7")

    with pytest.raises(SystemExit) as exc_info:
        model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "claude-opus-5" in err
    assert "claude-opus-4-8" in err
    assert "claude-opus-4-7" in err
    assert "claude-opus-4-6" in err
    assert "claude-opus-4-5" in err


def test_validate_claude_model_aborts_when_catalog_unreachable(monkeypatch, capsys):
    """With custom models explicitly disabled, catalog probe returned None → sys.exit(2)."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_ALLOW_CUSTOM_ORCH_MODEL", "0")
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **kw: None)
    args = _make_args(claude_model="claude-opus-4-7")

    with pytest.raises(SystemExit) as exc_info:
        model_catalog._validate_and_resolve_claude_model(args, ("", ""), claude_follows_codex=False)
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "gateway catalog unreachable" in err
    assert "Refusing to start" in err


class _FakeResp:
    def __init__(self, status_code: int, payload: Any):
        self.status_code = status_code
        self._payload = payload
        self.text = ""

    def json(self):
        return self._payload


def test_probe_llm_catalog_retries_on_transient_error_then_succeeds(monkeypatch):
    """First two attempts raise, third returns 200 → set returned + 2 sleeps."""
    sleeps: list[float] = []

    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    attempt: list[int] = [0]

    def _flaky_get(url, **kwargs):
        attempt[0] += 1
        if attempt[0] <= 2:
            raise httpx.ConnectError(f"transient {attempt[0]}")
        return _FakeResp(200, {"data": [{"id": "claude-opus-4-7"}]})

    fake_httpx = type(
        "FakeHttpx",
        (),
        {"get": staticmethod(_flaky_get), "HTTPError": httpx.HTTPError, "InvalidURL": httpx.InvalidURL},
    )
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    ids = model_catalog._probe_llm_catalog(
        base_url="https://gateway/v1",
        api_key="test-token",
    )
    assert ids == {"claude-opus-4-7"}
    assert attempt[0] == 3
    assert sleeps[:2] == list(model_catalog._CATALOG_RETRY_DELAYS_SEC[:2])


def test_probe_llm_catalog_passes_anthropic_custom_headers(monkeypatch):
    """Direct catalog probes must use the same gateway headers as Anthropic SDK calls."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Ocp-Apim-Subscription-Key: sub-key")
    seen: dict[str, Any] = {}

    def _get(url, **kwargs):
        seen["url"] = url
        seen["headers"] = kwargs.get("headers") or {}
        return _FakeResp(200, {"data": [{"id": "claude-opus-4-6"}]})

    fake_httpx = type("FakeHttpx", (), {"get": staticmethod(_get)})
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    ids = model_catalog._probe_llm_catalog(
        base_url="https://llm.example.invalid/anthropic",
        api_key="dummy",
    )
    assert ids == {"claude-opus-4-6"}
    assert seen["url"] == "https://llm.example.invalid/anthropic/models"
    assert seen["headers"]["Ocp-Apim-Subscription-Key"] == "sub-key"
    assert seen["headers"]["Authorization"] == "Bearer dummy"


def test_probe_llm_catalog_uses_openai_custom_headers_for_openai_side(monkeypatch):
    """Strict per-side: probing the OpenAI base uses OPENAI_CUSTOM_HEADERS (not ANTHROPIC_CUSTOM_HEADERS)."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://llm.example.invalid/Unified/v1")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Ocp-Apim-Subscription-Key: openai-key")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Ocp-Apim-Subscription-Key: anthropic-key")
    seen: dict[str, Any] = {}

    def _get(url, **kwargs):
        seen["headers"] = kwargs.get("headers") or {}
        return _FakeResp(200, {"data": [{"id": "gpt-5.4"}]})

    fake_httpx = type("FakeHttpx", (), {"get": staticmethod(_get)})
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    ids = model_catalog._probe_llm_catalog(base_url="https://llm.example.invalid/Unified/v1", api_key="dummy")
    assert ids == {"gpt-5.4"}
    assert seen["headers"]["Ocp-Apim-Subscription-Key"] == "openai-key"


def test_probe_llm_catalog_normalizes_claude_catalog_ids(monkeypatch):
    """AMD gateway may return title-case dot-version Claude IDs."""
    monkeypatch.setattr("time.sleep", lambda s: None)

    def _get(url, **kwargs):
        return _FakeResp(200, {"data": [{"id": "Claude-Opus-4.6"}]})

    fake_httpx = type("FakeHttpx", (), {"get": staticmethod(_get)})
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    ids = model_catalog._probe_llm_catalog(base_url="https://llm.example.invalid/anthropic", api_key="dummy")

    assert "Claude-Opus-4.6" in ids
    assert "claude-opus-4-6" in ids


def test_probe_llm_catalog_returns_none_when_all_attempts_fail(monkeypatch, capsys):
    """All 4 attempts fail → returns None."""
    monkeypatch.setattr("time.sleep", lambda s: None)

    def _always_500(url, **kwargs):
        return _FakeResp(500, None)

    fake_httpx = type("FakeHttpx", (), {"get": staticmethod(_always_500)})
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    ids = model_catalog._probe_llm_catalog(
        base_url="https://gateway/v1",
        api_key="test-token",
    )
    assert ids is None
    out = capsys.readouterr().out
    expected_attempts = 1 + len(model_catalog._CATALOG_RETRY_DELAYS_SEC)
    assert out.count("catalog probe attempt") == expected_attempts
    assert "exhausted" in out


def test_probe_llm_catalog_returns_none_for_empty_base_url(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert model_catalog._probe_llm_catalog(base_url="", api_key="test-token") is None


def test_probe_llm_catalog_returns_sentinel_on_404_without_retry(monkeypatch):
    """404 (no /models route) → return the no-catalog sentinel immediately, no retry."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    attempt: list[int] = [0]

    def _get_404(url, **kwargs):
        attempt[0] += 1
        return _FakeResp(404, None)

    fake_httpx = type("FakeHttpx", (), {"get": staticmethod(_get_404)})
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    result = model_catalog._probe_llm_catalog(base_url="https://api.deepseek.com/anthropic", api_key="test-token")
    assert result is model_catalog._CATALOG_NO_MODELS_ENDPOINT
    assert attempt[0] == 1


def test_probe_llm_catalog_returns_none_on_401(monkeypatch):
    """401 is an auth failure, not "no route" → None (retries), never the sentinel."""
    monkeypatch.setattr("time.sleep", lambda s: None)

    def _get_401(url, **kwargs):
        return _FakeResp(401, None)

    fake_httpx = type("FakeHttpx", (), {"get": staticmethod(_get_401)})
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    result = model_catalog._probe_llm_catalog(base_url="https://gateway/v1", api_key="bad-key")
    assert result is None


def test_smoke_test_codex_model_probes_openai_side(monkeypatch, capsys):
    """Dual entry: Codex smoke probes the OpenAI URL, not the Anthropic one."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    seen: dict[str, str] = {}

    def _capture(**kw):
        seen["base_url"] = kw.get("base_url", "")
        return {"gpt-5.4"}

    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", _capture)
    args = _make_args(codex_model="gpt-5.4")
    model_catalog._smoke_test_codex_model(args, ("https://api.anthropic.com", "https://api.openai.com/v1"))
    assert seen["base_url"] == "https://api.openai.com/v1"


def test_smoke_test_codex_model_confirms_when_present(monkeypatch, capsys):
    """A listed model is kept without a warning even when the catalog also lists a higher rung."""
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **kw: {"gpt-5.6-sol", "gpt-5.4"})
    args = _make_args(codex_model="gpt-5.4")
    model_catalog._smoke_test_codex_model(args, ("https://anthropic", "https://openai/v1"))

    assert args.codex_model == "gpt-5.4"
    out = capsys.readouterr().out
    assert "confirmed in gateway catalog" in out
    assert "WARNING" not in out


def test_smoke_test_codex_model_falls_back_to_next_rung(monkeypatch, capsys):
    """A gateway that predates the default Codex model degrades at preflight."""
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **kw: {"gpt-5.5", "gpt-5.4"})
    args = _make_args(codex_model="gpt-5.6-sol")
    model_catalog._smoke_test_codex_model(args, ("https://anthropic", "https://openai/v1"))

    assert args.codex_model == "gpt-5.5"
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "falling back" in out


def test_smoke_test_codex_model_falls_back_from_the_default_to_the_previous_default(monkeypatch, capsys):
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **kw: {"gpt-5.6-sol", "gpt-5.5"})
    args = _make_args(codex_model="gpt-6-astra")
    model_catalog._smoke_test_codex_model(args, ("https://anthropic", "https://openai/v1"))

    assert args.codex_model == "gpt-5.6-sol"


def test_smoke_test_codex_model_ladder_skips_missing_rungs(monkeypatch, capsys):
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **kw: {"gpt-5.4", "gpt-4.1"})
    args = _make_args(codex_model="gpt-5.6-sol")
    model_catalog._smoke_test_codex_model(args, ("https://anthropic", "https://openai/v1"))

    assert args.codex_model == "gpt-5.4"


def test_smoke_test_codex_model_leaves_custom_ids_alone(monkeypatch, capsys):
    """An operator-chosen id outside the ladder is reported, never rewritten."""
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **kw: {"gpt-5.5", "gpt-5.4"})
    args = _make_args(codex_model="my-org/custom-gpt")
    model_catalog._smoke_test_codex_model(args, ("https://anthropic", "https://openai/v1"))

    assert args.codex_model == "my-org/custom-gpt"
    out = capsys.readouterr().out
    assert "WARNING" in out
    # The warning names known-good ids so the operator has something to pass.
    assert "gpt-5.6-sol" in out


def test_smoke_test_codex_model_warns_on_probe_failure(monkeypatch, capsys):
    """OpenAI-side catalog unreachable → WARN-only (does not block startup)."""
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **kw: None)
    args = _make_args(codex_model="gpt-5.4")
    model_catalog._smoke_test_codex_model(args, ("https://anthropic", "https://openai/v1"))

    assert args.codex_model == "gpt-5.4"
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "unreachable" in out


@pytest.mark.parametrize(
    ("anthropic_url", "openai_url", "expected"),
    [
        ("https://api.deepseek.com/anthropic", "https://api.deepseek.com/v1", True),
        ("https://gw.example/x", "https://gw.example/x", True),
        ("https://llm.amd.example/Anthropic", "https://llm.amd.example/Unified/v1", True),
        ("https://api.anthropic.com", "https://api.openai.com/v1", False),
        ("", "https://api.openai.com/v1", False),
    ],
)
def test_same_gateway_recognizes_one_host_serving_both_protocols(anthropic_url, openai_url, expected):
    """The catalog probe may retry the OpenAI side only within one gateway."""
    assert model_catalog._same_gateway(anthropic_url, openai_url) is expected


"""preflight soft-degrade tests."""


import argparse
import json
import subprocess

import pytest
