# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The one change to the carried installer: run for Hyperloom 2.0 (``HYPERLOOM_SETUP_HOST_ONLY=1``) it does its host
phases, writes what it found to the file under its root, and leaves credentials and its own closing words out.

The real script runs here, with the stand-in Python and framework of ``test_setup_selected_python`` and the hotfix
phase stood in for: nothing is downloaded and nothing outside the test's directory is written.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

from test_setup_selected_python import _INSTALLER, _python_owner, _write

from hyperloom import host_setup
from hyperloom.host_setup import hostfile

ROOT = Path(__file__).resolve().parents[3]
_ARGS = ("--install-framework", "none", "--yes", "--frameworks", "atom")


def _run(
    tmp_path: Path, python: Path, *, host_only: bool, args: tuple[str, ...] = _ARGS
) -> subprocess.CompletedProcess[str]:
    text = _INSTALLER.read_text(encoding="utf-8")
    marker = '\nmain "$@"\n'
    assert marker in text
    library = _write(tmp_path / "installer-lib.sh", text.replace(marker, "\n"))
    _write(tmp_path / "runtime_env.sh", (_INSTALLER.parent / "runtime_env.sh").read_text(encoding="utf-8"))
    runner = _write(
        tmp_path / "runner.sh",
        f"source {shlex.quote(library.as_posix())}\n"
        "rocm-smi() { :; }\n"
        "amd-smi() { printf 'MARKET_NAME: AMD Instinct MI300X\\nTARGET_GRAPHICS_VERSION: gfx942\\n'; }\n"
        "rocminfo() { printf 'gfx942\\n'; }\n"
        "check_torch_rocm_shared_libs() { :; }\n"
        "check_rocm_toolchain_alignment() { :; }\n"
        "check_torch_triton_alignment() { :; }\n"
        "export_rocm_sdk_toolchain_root() { :; }\n"
        "apply_rocm_profiler_hotfix() { echo HOTFIX_PHASE_RAN; }\n"
        'main "$@"\n',
    )
    env = {
        key: value for key, value in os.environ.items() if not key.startswith(("ANTHROPIC_", "OPENAI_", "HYPERLOOM_"))
    }
    for key in ("VIRTUAL_ENV", "FRAMEWORK_ENV", "FRAMEWORKS", "USER_DATA_PATH", "KERNEL_OPT_BACKEND_ORDER",
                "CLAUDE_CODE_OAUTH_TOKEN", "LLM_GATEWAY_KEY"):  # fmt: skip
        env.pop(key, None)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env.update(
        HOME=home.as_posix(),
        REPO_ROOT=tmp_path.as_posix(),
        USER_DATA_PATH=(tmp_path / "workspace").as_posix(),
        PYTHON=python.as_posix(),
        INFERENCE_OPTIMIZER_FORCE_PYTHON="1",
        PYTHONPATH=ROOT.as_posix(),
        ROCM_PROFILER_HOTFIX_TARGET_LIB_DIR=(tmp_path / "absent-rocm-libs").as_posix(),
        # A credential in the environment, which 1.x's own run writes to its .env.
        ANTHROPIC_API_KEY="sk-ant-a-test-value",
    )
    if host_only:
        env[host_setup.ENV_HOST_ONLY] = "1"
    return subprocess.run(["bash", runner.as_posix(), *args], cwd=tmp_path, env=env, text=True, capture_output=True)


def test_the_host_phases_run_and_the_file_holds_what_was_found_and_no_credential(tmp_path: Path) -> None:
    python, _ = _python_owner(tmp_path)
    result = _run(tmp_path, python, host_only=True)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "base preflight OK" in result.stdout and "HOTFIX_PHASE_RAN" in result.stdout
    file = tmp_path / ".env"
    found = hostfile.read(file)
    assert found["FRAMEWORK"] == "atom" and found["HYPERLOOM_FRAMEWORK_ENV"] == "shared"
    assert found["USER_DATA_PATH"] == (tmp_path / "workspace").as_posix()
    assert hostfile.credentials_in(file) == []
    assert "sk-ant-a-test-value" not in file.read_text() + result.stdout + result.stderr
    # Its closing words are 1.x's, for 1.x's skills: 2.0's setup says its own.
    assert "Open this folder in Cursor" not in result.stdout and "install complete" not in result.stdout


def test_without_the_switch_the_script_is_1x_s_and_writes_the_credential(tmp_path: Path) -> None:
    """The control: the same run as 1.x makes it. What keeps the credential out above is the switch."""
    python, _ = _python_owner(tmp_path)
    result = _run(tmp_path, python, host_only=False)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "ANTHROPIC_API_KEY" in hostfile.credentials_in(tmp_path / ".env")
    assert "install complete" in result.stdout


def test_check_only_writes_nothing_with_the_switch(tmp_path: Path) -> None:
    python, _ = _python_owner(tmp_path)
    result = _run(tmp_path, python, host_only=True, args=("--check-only", *_ARGS))
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "verification pass complete" in result.stdout
    assert not (tmp_path / ".env").exists() and not (tmp_path / "workspace").exists()


def test_verify_hotfix_is_only_that_and_says_when_nothing_is_installed(tmp_path: Path) -> None:
    python, _ = _python_owner(tmp_path)
    result = _run(tmp_path, python, host_only=True, args=("--verify-hotfix",))
    assert result.returncode == 1
    assert "run setup without --verify-hotfix first" in result.stderr
    assert "base preflight" not in result.stdout and not (tmp_path / ".env").exists()
