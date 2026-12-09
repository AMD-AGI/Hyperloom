# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What preflight's env steps tell an operator: the names they loaded, and a remedy a wheel install can act on.

A wheel has no ``src/`` tree and a bare-metal host is no container, so the kernel-agent env errors name the
installed ``install.sh``, the place the file is looked for and the names it may set; the ``.env`` and kernel-agent
loaders name every variable they set, never its value.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from hyperloom.inference_optimizer.cli import preflight_env

from ._kernel_tools_harness import RUNTIME_ENV_SH, install_sh_function

_SECRET = "sk-not-for-the-log"


def _private_file(path: Path, text: str) -> Path:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


def _clean_env(**extra: str) -> dict[str, str]:
    return {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/"), **extra}


def _assert_actionable_outside_a_checkout(err: str) -> None:
    # The installer beside this module, wherever the package is installed; no other path into a checkout.
    assert preflight_env._INSTALL_SH.is_file()
    assert f"bash {preflight_env._INSTALL_SH}" in err
    assert "src/hyperloom" not in err.replace(str(preflight_env._INSTALL_SH), "")
    assert "this container" not in err and "this checkout" not in err
    assert (
        "$KERNEL_AGENT_ENV, else ${TMPDIR:-/tmp}/hyperloom-<uid>-<hash of the runtime dir>/kernel-agent.env.sh" in err
    )
    assert "ANTHROPIC_API_KEY" in err and "OPENAI_BASE_URL" in err
    assert "--no-kernel does not skip this step" in err
    assert "not $HYPERLOOM_RUNTIME_DIR/kernel-agent.env.sh or $USER_DATA_PATH/runtime/kernel-agent.env.sh" in err


def test_a_kernel_agent_env_file_with_no_supported_name_lists_the_accepted_names(tmp_path, capsys):
    env_file = _private_file(tmp_path / "private" / "kernel-agent.env.sh", f"UNRELATED_TOKEN={_SECRET}\n")

    with mock.patch.dict(os.environ, _clean_env(KERNEL_AGENT_ENV=str(env_file)), clear=True):
        with pytest.raises(SystemExit) as stopped:
            preflight_env._load_kernel_agent_env_fallback()
    err = capsys.readouterr().err

    assert stopped.value.code == 2
    assert f"{env_file} sets no supported kernel-agent variables" in err
    _assert_actionable_outside_a_checkout(err)
    assert _SECRET not in err


def test_a_missing_kernel_agent_env_file_names_the_installed_installer(tmp_path, capsys):
    missing = tmp_path / "private" / "kernel-agent.env.sh"

    with mock.patch.dict(os.environ, _clean_env(KERNEL_AGENT_ENV=str(missing)), clear=True):
        with pytest.raises(SystemExit) as stopped:
            preflight_env._load_kernel_agent_env_fallback()
    err = capsys.readouterr().err

    assert stopped.value.code == 2
    assert f"kernel-agent env file not found at {missing}" in err
    _assert_actionable_outside_a_checkout(err)


def test_a_kernel_agent_env_set_to_its_legacy_place_is_named_as_ignored(tmp_path, capsys):
    workspace = tmp_path / "workspace"
    legacy = _private_file(workspace / "runtime" / "kernel-agent.env.sh", f"ANTHROPIC_API_KEY={_SECRET}\n")
    shell = _clean_env(
        REPO_ROOT="/nonexistent-checkout",
        USER_DATA_PATH=str(workspace),
        KERNEL_AGENT_ENV=str(legacy),
        TMPDIR=str(tmp_path / "tmp"),
    )

    with mock.patch.dict(os.environ, shell, clear=True):
        derived = preflight_env._kernel_agent_env_candidate()
        with pytest.raises(SystemExit) as stopped:
            preflight_env._load_kernel_agent_env_fallback()
    err = capsys.readouterr().err

    assert derived != str(legacy)
    assert stopped.value.code == 2
    assert f"kernel-agent env file not found at {derived}" in err
    assert f"$KERNEL_AGENT_ENV is set to {legacy}, which is ignored" in err
    assert "point $KERNEL_AGENT_ENV at it, or unset $KERNEL_AGENT_ENV and re-run install.sh" in err
    _assert_actionable_outside_a_checkout(err)
    assert _SECRET not in err


def test_a_missing_kernel_agent_env_file_elsewhere_says_nothing_of_the_legacy_place(tmp_path, capsys):
    missing = tmp_path / "private" / "kernel-agent.env.sh"
    shell = _clean_env(USER_DATA_PATH=str(tmp_path / "workspace"), KERNEL_AGENT_ENV=str(missing))

    with mock.patch.dict(os.environ, shell, clear=True):
        with pytest.raises(SystemExit):
            preflight_env._load_kernel_agent_env_fallback()

    assert "which is ignored" not in capsys.readouterr().err


def test_an_unresolvable_kernel_agent_env_file_names_the_installed_installer(capsys):
    with mock.patch.dict(os.environ, _clean_env(REPO_ROOT="/nonexistent-checkout"), clear=True):
        with pytest.raises(SystemExit) as stopped:
            preflight_env._load_kernel_agent_env_fallback()
    err = capsys.readouterr().err

    assert stopped.value.code == 2
    assert "none of $KERNEL_AGENT_ENV, $HYPERLOOM_RUNTIME_DIR, $USER_DATA_PATH is set" in err
    _assert_actionable_outside_a_checkout(err)


def test_the_dotenv_loader_names_the_variables_it_set_and_not_their_values(tmp_path, capsys):
    checkout = tmp_path / "checkout"
    checkout.mkdir(mode=0o755)
    _private_file(checkout / ".env", f"HF_TOKEN={_SECRET}\nVLLM_LOGGING_LEVEL=DEBUG\nHF_HOME=/already/set\n")

    with mock.patch.dict(os.environ, _clean_env(REPO_ROOT=str(checkout), HF_HOME="/shell/wins"), clear=True):
        outcome = preflight_env._load_dotenv_fallback()
        assert os.environ["HF_HOME"] == "/shell/wins"
    out = capsys.readouterr().out

    assert outcome["detail"]["vars_loaded"] == 2
    assert f"loaded 2 missing var(s) from {checkout / '.env'} (env wins): HF_TOKEN, VLLM_LOGGING_LEVEL" in out
    assert _SECRET not in out and "DEBUG" not in out


def test_the_kernel_agent_loader_names_the_variables_it_set_and_not_their_values(tmp_path, capsys):
    env_file = _private_file(
        tmp_path / "private" / "kernel-agent.env.sh",
        f"ANTHROPIC_API_KEY={_SECRET}\nGEAK_RUN_MODE=local\n",
    )

    with mock.patch.dict(os.environ, _clean_env(KERNEL_AGENT_ENV=str(env_file)), clear=True):
        outcome = preflight_env._load_kernel_agent_env_fallback()
    out = capsys.readouterr().out

    assert outcome["detail"]["vars_loaded"] == 2
    assert f"loaded 2 kernel-agent var(s) from {env_file} (env wins): ANTHROPIC_API_KEY, GEAK_RUN_MODE" in out
    assert _SECRET not in out


def test_install_sh_names_the_dotenv_variables_it_loaded_and_not_their_values(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir(mode=0o755)
    _private_file(
        checkout / ".env",
        f"VLLM_LOGGING_LEVEL=DEBUG\nHF_TOKEN={_SECRET}\nHF_HOME=/already/set\nHF_TOKEN=again\n",
    )
    script = "\n".join(
        [
            f". {shlex.quote(RUNTIME_ENV_SH.as_posix())}",
            *(install_sh_function(name) for name in ("log", "warn", "die", "preflight_load_dotenv")),
            "preflight_load_dotenv",
        ]
    )
    shell = _clean_env(REPO_ROOT=str(checkout), HF_HOME="/shell/wins")
    proc = subprocess.run(
        ["bash", "-c", script], cwd=checkout, env=shell, capture_output=True, text=True, timeout=30, check=False
    )

    assert proc.returncode == 0, proc.stderr
    assert f"loaded 2 missing var(s) from {checkout}/.env (env wins): HF_TOKEN, VLLM_LOGGING_LEVEL" in proc.stdout
    assert _SECRET not in proc.stdout + proc.stderr and "DEBUG" not in proc.stdout + proc.stderr
