# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What ``install.sh`` tells an operator about its ``.env`` load: the names of the variables it set, never their values."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

from ._kernel_tools_harness import INSTALL_SH

_SECRET = "sk-not-for-the-log"


def _private_file(path: Path, text: str) -> Path:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


def _clean_env(**extra: str) -> dict[str, str]:
    return {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/"), **extra}


def test_install_sh_names_the_dotenv_variables_it_loaded_once_and_not_their_values(tmp_path):
    """``bash install.sh --check-only`` as an operator runs it: the top-level load names what it set, once."""
    checkout = tmp_path / "checkout"
    checkout.mkdir(mode=0o755)
    _private_file(
        checkout / ".env",
        f"VLLM_LOGGING_LEVEL=DEBUG\nHF_TOKEN={_SECRET}\nANTHROPIC_BASE_URL=https://gateway.invalid\n"
        f"ANTHROPIC_API_KEY={_SECRET}-anthropic\nHF_HOME=/from/dotenv\nOPENAI_API_KEY=\nHF_TOKEN=again\n",
    )
    # The credentials preflight asks llm_config under $PYTHON (runtime_env_llm_config), so that one query runs on this
    # interpreter; every other call fails as an interpreter that cannot import hyperloom would, which stops the check
    # right after preflight, before any network step.
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.write_text(
        f'#!/bin/sh\ncase "$1:$2" in\n  -c:*llm_config*) exec {shlex.quote(sys.executable)} "$@" ;;\nesac\nexit 1\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    (tmp_path / "home").mkdir()
    (tmp_path / "tmp").mkdir()
    shell = _clean_env(
        HOME=str(tmp_path / "home"),
        TMPDIR=str(tmp_path / "tmp"),
        REPO_ROOT=str(checkout),
        USER_DATA_PATH=str(tmp_path / "workspace"),
        PYTHON=str(python),
        HF_HOME="/shell/wins",
    )
    proc = subprocess.run(
        ["bash", INSTALL_SH.as_posix(), "--check-only"],
        cwd=tmp_path,
        env=shell,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    output = proc.stdout + proc.stderr

    # The credentials preflight ran on what the top-level load set, and its own repeat of the load added no line.
    assert "credentials preflight: at least one self-consistent provider side present" in proc.stdout, output
    names = "ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL, HF_TOKEN, OPENAI_API_KEY, VLLM_LOGGING_LEVEL"
    assert f"[inference-optimizer] loaded 5 missing var(s) from {checkout}/.env (env wins): {names}\n" in proc.stdout
    assert output.count("missing var(s) from") == 1, output
    assert _SECRET not in output and "DEBUG" not in output and "/from/dotenv" not in output
