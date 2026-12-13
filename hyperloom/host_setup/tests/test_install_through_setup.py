# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom setup --install-framework`` with the carried installer itself: the real script takes the words setup
gives it, runs its phases, writes the host file, and setup carries on under the Python that file names.

The script's own framework phase is stood in for (its routes have their tests beside this one): the stand-in leaves
what an install into an environment of its own leaves, a Python under the environment's root. That Python is a
script that records how it was called. Nothing is downloaded and nothing outside the test's directory is written.
"""

from __future__ import annotations

import os
import shlex
import shutil
import sys
from pathlib import Path

import pytest
from test_setup_selected_python import _INSTALLER, _python_owner, _write

from hyperloom import host_setup
from hyperloom.frontdoor import setup
from hyperloom.host_setup import hostfile

ROOT = Path(__file__).resolve().parents[3]
#: The stand-in for the script's framework phase: an environment whose Python answers every probe and records a call
#: of a module.
_FRAMEWORK_PHASE = """\
install_requested_framework() {
  echo "FRAMEWORK_PHASE install=${INSTALL_FRAMEWORK} env=${FRAMEWORK_ENV} check=${CHECK_ONLY} dry=${DRY_RUN} deps=${HYPERLOOM_CACHE_DIR:-}"
  if [ "$CHECK_ONLY" -eq 1 ] || [ "$DRY_RUN" -eq 1 ]; then return 0; fi
  mkdir -p "${VLLM_VENV_ROOT}/bin"
  printf '%s\\n' '#!/usr/bin/env bash' 'if [ "$1" = "-m" ]; then printf "%s\\n" "$PYTHONPATH" "$@" > "$(dirname "$0")/../called"; fi' 'exit 0' \\
    > "${VLLM_VENV_ROOT}/bin/python"
  chmod 755 "${VLLM_VENV_ROOT}/bin/python"
}
"""


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A host whose Python has a ROCm torch and no framework, and the real installer with its checks of the machine
    stood in for."""
    python, owner = _python_owner(tmp_path)
    shutil.rmtree(owner / "packages" / "atom")  # a host with no framework at all
    text = _INSTALLER.read_text(encoding="utf-8")
    marker = '\nmain "$@"\n'
    assert marker in text
    library = _write(tmp_path / "script" / "installer-lib.sh", text.replace(marker, "\n"))
    _write(tmp_path / "script" / "runtime_env.sh", (_INSTALLER.parent / "runtime_env.sh").read_text(encoding="utf-8"))
    installer = _write(
        tmp_path / "script" / "install.sh",
        f"source {shlex.quote(library.as_posix())}\n"
        "rocm-smi() { :; }\n"
        "amd-smi() { printf 'MARKET_NAME: AMD Instinct MI300X\\nTARGET_GRAPHICS_VERSION: gfx942\\n'; }\n"
        "rocminfo() { printf 'gfx942\\n'; }\n"
        "check_torch_rocm_shared_libs() { :; }\n"
        "check_rocm_toolchain_alignment() { :; }\n"
        "check_torch_triton_alignment() { :; }\n"
        "export_rocm_sdk_toolchain_root() { :; }\n"
        "apply_rocm_profiler_hotfix() { echo HOTFIX_PHASE_RAN; }\n"
        f'{_FRAMEWORK_PHASE}main "$@"\n',
    )
    monkeypatch.setattr(host_setup, "INSTALLER", installer)
    monkeypatch.setattr(sys, "executable", python.as_posix())  # the Python setup is run with, as the installer sees it
    home = tmp_path / "home"
    home.mkdir()
    held = type("Host", (), {})()
    held.workspace = tmp_path / "workspace"
    held.venv = tmp_path / "vllm venv"
    held.environ = {
        "PATH": os.environ["PATH"], "HOME": home.as_posix(), "USER_DATA_PATH": held.workspace.as_posix(),
        "ANTHROPIC_API_KEY": "sk-ant-a-test-value", "PYTHONPATH": "/somewhere/else",
    }  # fmt: skip
    return held


def test_an_install_into_an_environment_of_its_own_hands_setup_to_that_python(host, capfd):
    words = ["--install-framework", "vllm", "--vllm-venv-root", host.venv.as_posix(), "--deps-root", "/deps"]
    assert setup.run(words, host.environ) == 0
    out = capfd.readouterr().out
    # The script took setup's words, ran for the host alone, and chose an environment of its own for vLLM.
    assert "FRAMEWORK_PHASE install=vllm env=isolated check=0 dry=0 deps=/deps" in out
    assert "Phase 1: base preflight OK" in out and "HOTFIX_PHASE_RAN" in out and "install complete" not in out
    file = hostfile.path(host.workspace)
    found = hostfile.read(file)
    python = (host.venv / "bin" / "python").as_posix()
    assert found["FRAMEWORK"] == "vllm" and found["HYPERLOOM_FRAMEWORK_ENV"] == "isolated"
    assert found["VLLM_VENV_ROOT"] == host.venv.as_posix() and found["VLLM_PYTHON"] == python
    assert hostfile.credentials_in(file) == [] and "sk-ant-a-test-value" not in file.read_text() + out
    # Setup's own steps were handed to the environment's Python, with this tree first on its module path.
    assert (host.venv / "called").read_text().splitlines() == [f"{ROOT}:/somewhere/else", "-m", "hyperloom", "setup"]
    assert f"the serving Python is {python}: setup carries on under it" in out
    assert f"run Hyperloom with its Python, as `PYTHONPATH={ROOT} '{python}' -m hyperloom ...`" in out


def test_a_check_and_a_dry_run_of_an_install_make_nothing(host, capfd):
    words = ["--install-framework", "vllm", "--vllm-venv-root", host.venv.as_posix()]
    environ = {**host.environ, "HYPERLOOM_BENCH": "engine"}
    setup.run([*words, "--dry-run"], environ)
    setup.run([*words, "--check-only"], environ)
    out = capfd.readouterr().out
    assert "FRAMEWORK_PHASE install=vllm env=isolated check=0 dry=1" in out
    assert "FRAMEWORK_PHASE install=vllm env=isolated check=1 dry=0" in out
    assert "would verify the serving framework once it is installed" in out
    assert not host.workspace.exists() and not host.venv.exists()


def test_a_flag_the_script_does_not_take_would_fail_here(host, capfd):
    """Every flag setup forwards is one the script's own parser takes: each is given at once."""
    words = ["--install-framework", "vllm", "--framework-env", "isolated", "--vllm-venv-root", host.venv.as_posix(),
             "--deps-root", "/deps", "--frameworks", "vllm,sglang", "--skip-base-check"]  # fmt: skip
    assert setup.run(words, host.environ) == 0
    err = capfd.readouterr().err
    assert "unknown option" not in err and "skipping Phase 1 base preflight" in err
    assert (host.venv / "called").is_file()
