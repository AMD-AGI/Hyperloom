# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for preflight PATH/LD_LIBRARY_PATH derivation (replaces hyperloom.env.sh)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.inference_optimizer.cli import preflight as cli_preflight
from hyperloom.inference_optimizer.cli import preflight_env as cli_preflight_env


@pytest.fixture(autouse=True)
def _restore_environment(tmp_path):
    snapshot = dict(os.environ)
    # Preflight resolves credential/config files under the home directory; keep it off the operator's.
    home = tmp_path / "home"
    home.mkdir()
    os.environ["HOME"] = str(home)
    os.environ["USERPROFILE"] = str(home)
    yield
    os.environ.clear()
    os.environ.update(snapshot)


@pytest.mark.parametrize("framework", [None, "atom", "sglang", "xdit", "custom"])
def test_other_frameworks_do_not_activate_the_vllm_venv(monkeypatch, framework):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("VLLM_VENV_ROOT", "/unrelated/vllm")
    monkeypatch.delenv("FRAMEWORK", raising=False)
    if framework is not None:
        monkeypatch.setenv("FRAMEWORK", framework)

    cli_preflight_env._derive_runtime_paths()

    assert str(Path("/unrelated/vllm") / "bin") not in os.environ["PATH"].split(os.pathsep)
    assert os.environ["VLLM_VENV_ROOT"] == "/unrelated/vllm"


@pytest.mark.parametrize("framework", [None, "atom", "vllm"])
@pytest.mark.parametrize("environment_framework", [None, "sglang"])
@pytest.mark.usefixtures("process_environ")
def test_preflight_derives_paths_from_the_actual_framework_argument(
    monkeypatch, tmp_path, framework, environment_framework
):
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    kernel_env = tmp_path / "kernel-agent.env.sh"
    kernel_env.write_text("GEAK_CLAUDE_MODEL=file-model\n", encoding="utf-8")
    monkeypatch.setenv("KERNEL_AGENT_ENV", str(kernel_env))
    monkeypatch.delenv("USER_DATA_PATH", raising=False)
    monkeypatch.delenv("FRAMEWORK", raising=False)
    if environment_framework is not None:
        monkeypatch.setenv("FRAMEWORK", environment_framework)
    monkeypatch.setenv("VLLM_VENV_ROOT", "/isolated/vllm")
    monkeypatch.setenv("PATH", "/usr/bin")

    class ReachedCredentials(Exception):
        pass

    def stop_before_external_work():
        raise ReachedCredentials

    monkeypatch.setattr(cli_preflight, "_validate_credentials", stop_before_external_work)
    with pytest.raises(ReachedCredentials):
        cli_preflight._preflight(SimpleNamespace(framework=framework))

    expected_framework = framework or environment_framework
    assert os.environ.get("FRAMEWORK") == expected_framework
    assert (str(Path("/isolated/vllm") / "bin") in os.environ["PATH"].split(os.pathsep)) == (
        expected_framework == "vllm"
    )


@pytest.mark.parametrize("layout", ["target", "src"])
def test_runtime_paths_make_known_source_roots_importable_by_children(monkeypatch, tmp_path, layout):
    root = tmp_path / "installed checkout"
    source = root / "src" if layout == "src" else root
    source.mkdir(parents=True)
    (source / "hyperloom").mkdir()
    (source / "runtime_checkout_probe.py").write_text("VALUE = 'checkout'\n", encoding="utf-8")
    monkeypatch.setenv("REPO_ROOT", str(root))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "operator-imports"))

    cli_preflight_env._derive_runtime_paths()
    cli_preflight_env._derive_runtime_paths()

    paths = os.environ["PYTHONPATH"].split(os.pathsep)
    assert paths.count(str(source)) == 1
    assert str(tmp_path / "operator-imports") in paths
    child = subprocess.run(
        [sys.executable, "-c", "import runtime_checkout_probe"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert child.returncode == 0, child.stderr


@pytest.mark.parametrize("mode", ["baremetal", "docker"])
def test_preflight_runtime_file_reaches_children_without_shell_source(monkeypatch, tmp_path, mode):
    repo = Path(cli_preflight.__file__).resolve().parents[4]
    runtime = tmp_path / "kernel-agent.env.sh"
    runtime.write_text(
        "PYTHON=/host/python\nVIRTUAL_ENV=/host/venv\nINFERENCE_OPTIMIZER_FORCE_PYTHON=1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REPO_ROOT", str(repo))
    monkeypatch.setenv("KERNEL_AGENT_ENV", str(runtime))
    monkeypatch.setenv("HYPERLOOM_RUN_MODE", mode)
    monkeypatch.setenv("PYTHON", sys.executable)
    monkeypatch.setenv("VIRTUAL_ENV", "")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_FORCE_PYTHON", "1")
    monkeypatch.delenv("PYTHONPATH", raising=False)

    class ReachedCredentials(Exception):
        pass

    def check_child_before_external_work():
        child = subprocess.run(
            [sys.executable, "-c", "import hyperloom; print('runtime-child')"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert child.returncode == 0, child.stderr
        assert child.stdout.strip() == "runtime-child"
        assert os.environ["PYTHON"] == sys.executable
        assert os.environ["VIRTUAL_ENV"] == ""
        raise ReachedCredentials

    monkeypatch.setattr(cli_preflight, "_validate_credentials", check_child_before_external_work)
    with pytest.raises(ReachedCredentials):
        cli_preflight._preflight(SimpleNamespace(framework="atom"))


@pytest.mark.parametrize("package_root", ["site-packages", "dist-packages"])
def test_runtime_paths_do_not_cross_contaminate_site_packages(monkeypatch, tmp_path, package_root):
    (tmp_path / package_root / "hyperloom").mkdir(parents=True)
    monkeypatch.setenv("REPO_ROOT", str(tmp_path / package_root))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "operator-imports"))

    cli_preflight_env._derive_runtime_paths()

    assert str(tmp_path / package_root) not in os.environ["PYTHONPATH"].split(os.pathsep)


def test_prepend_path_adds_and_dedups(monkeypatch):
    monkeypatch.setenv("PATH", os.pathsep.join(("/usr/bin", "/bin")))
    cli_preflight_env._prepend_path("PATH", "/opt/x/bin")
    assert os.environ["PATH"] == f"/opt/x/bin{os.pathsep}/usr/bin{os.pathsep}/bin"
    # Idempotent: already leading -> unchanged.
    cli_preflight_env._prepend_path("PATH", "/opt/x/bin")
    assert os.environ["PATH"] == f"/opt/x/bin{os.pathsep}/usr/bin{os.pathsep}/bin"
    # Existing-but-not-leading -> moved to front, not duplicated.
    cli_preflight_env._prepend_path("PATH", "/bin")
    assert os.environ["PATH"] == f"/bin{os.pathsep}/opt/x/bin{os.pathsep}/usr/bin"


def test_prepend_path_empty_entry_noop(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    cli_preflight_env._prepend_path("PATH", "")
    assert os.environ["PATH"] == "/usr/bin"


def test_derive_runtime_paths_rocm_and_venv(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.setenv("VIRTUAL_ENV", "/venv")
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm")
    monkeypatch.delenv("VLLM_VENV_ROOT", raising=False)

    cli_preflight_env._derive_runtime_paths()

    path_parts = os.environ["PATH"].split(os.pathsep)
    # ROCm prepended last of the two -> leads; venv follows; system last.
    assert path_parts[0] == str(Path("/opt/rocm") / "bin")
    assert str(Path("/venv") / "bin") in path_parts
    assert os.environ["LD_LIBRARY_PATH"].startswith(str(Path("/opt/rocm") / "lib"))


def test_derive_runtime_paths_isolated_vllm_leads(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm")
    monkeypatch.setenv("VLLM_VENV_ROOT", "/opt/vllm-venv")
    monkeypatch.setenv("FRAMEWORK", "vllm")

    cli_preflight_env._derive_runtime_paths()

    # vLLM venv prepended last -> must lead PATH.
    assert os.environ["PATH"].split(os.pathsep)[0] == str(Path("/opt/vllm-venv") / "bin")


def test_derive_runtime_paths_noop_without_roots(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("VLLM_VENV_ROOT", raising=False)
    ld_before = os.environ.get("LD_LIBRARY_PATH")

    cli_preflight_env._derive_runtime_paths()

    assert os.environ["PATH"] == "/usr/bin"
    # No ROCM_PATH -> LD_LIBRARY_PATH must be untouched.
    assert os.environ.get("LD_LIBRARY_PATH") == ld_before


def test_rocm_sdk_wheel_lib_dirs_detects_therock_layout(tmp_path, monkeypatch):
    core_root = tmp_path / "_rocm_sdk_core"
    core_lib = core_root / "lib"
    core_host_math_lib = core_lib / "host-math" / "lib"
    core_sysdeps_lib = core_lib / "rocm_sysdeps" / "lib"
    core_host_math_lib.mkdir(parents=True)
    core_sysdeps_lib.mkdir(parents=True)
    devel_root = tmp_path / "_rocm_sdk_devel"
    devel_lib = devel_root / "lib"
    devel_host_math_lib = devel_lib / "host-math" / "lib"
    devel_host_math_lib.mkdir(parents=True)

    def fake_find_spec(name):
        origins = {
            "_rocm_sdk_core": core_root / "__init__.py",
            "_rocm_sdk_devel": devel_root / "__init__.py",
        }
        origin = origins.get(name)
        return None if origin is None else SimpleNamespace(origin=str(origin))

    monkeypatch.setattr(cli_preflight_env.importlib.util, "find_spec", fake_find_spec)

    dirs = cli_preflight_env._rocm_sdk_wheel_lib_dirs()

    assert str(devel_lib) in dirs
    assert str(devel_host_math_lib) in dirs
    assert str(core_lib) in dirs
    assert str(core_host_math_lib) in dirs
    assert str(core_sysdeps_lib) in dirs


def test_rocm_sdk_wheel_lib_dirs_detects_libraries_package(tmp_path, monkeypatch):
    # Real TheRock layout seen on rocm10/gfx950 images: _rocm_sdk_core +
    # _rocm_sdk_libraries only, no _rocm_sdk_devel. The math/DNN libraries
    # (MIOpen, rocBLAS, hipBLASLt, RCCL, ...) live under _rocm_sdk_libraries.
    core_root = tmp_path / "_rocm_sdk_core"
    core_lib = core_root / "lib"
    core_lib.mkdir(parents=True)
    libraries_root = tmp_path / "_rocm_sdk_libraries"
    libraries_lib = libraries_root / "lib"
    libraries_lib.mkdir(parents=True)

    def fake_find_spec(name):
        origins = {
            "_rocm_sdk_core": core_root / "__init__.py",
            "_rocm_sdk_libraries": libraries_root / "__init__.py",
        }
        origin = origins.get(name)
        return None if origin is None else SimpleNamespace(origin=str(origin))

    monkeypatch.setattr(cli_preflight_env.importlib.util, "find_spec", fake_find_spec)

    dirs = cli_preflight_env._rocm_sdk_wheel_lib_dirs()

    assert str(core_lib) in dirs
    assert str(libraries_lib) in dirs


def test_rocm_sdk_wheel_lib_dirs_absent_on_standard_rocm_image(monkeypatch):
    # No _rocm_sdk_core/_rocm_sdk_devel packages installed at all.
    monkeypatch.setattr(cli_preflight_env.importlib.util, "find_spec", lambda name: None)

    assert cli_preflight_env._rocm_sdk_wheel_lib_dirs() == []


def test_derive_runtime_paths_adds_rocm_sdk_wheel_dirs(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("VLLM_VENV_ROOT", raising=False)
    monkeypatch.setattr(
        cli_preflight_env,
        "_rocm_sdk_wheel_lib_dirs",
        lambda: ["/opt/venv/_rocm_sdk_core/lib", "/opt/venv/_rocm_sdk_devel/lib/host-math/lib"],
    )

    cli_preflight_env._derive_runtime_paths()

    ld_parts = os.environ["LD_LIBRARY_PATH"].split(os.pathsep)
    assert "/opt/venv/_rocm_sdk_core/lib" in ld_parts
    assert "/opt/venv/_rocm_sdk_devel/lib/host-math/lib" in ld_parts


def test_derive_runtime_paths_noop_when_no_rocm_sdk_wheel(monkeypatch):
    # Standard /opt/rocm image without the TheRock wheel packages -> detection
    # must no-op, preserving pre-fix behavior exactly.
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setattr(cli_preflight_env, "_rocm_sdk_wheel_lib_dirs", list)

    cli_preflight_env._derive_runtime_paths()

    assert os.environ.get("LD_LIBRARY_PATH") is None


def _wheel_root(tmp_path: Path, package: str, *libs: str) -> Path:
    """A ``_rocm_sdk_*`` package root carrying ``libs`` under ``lib/``."""
    root = tmp_path / package
    (root / "lib").mkdir(parents=True)
    for lib in libs:
        (root / "lib" / lib).write_bytes(b"")
    return root


def test_rocm_path_points_at_the_wheel_carrying_the_unversioned_library(tmp_path, monkeypatch):
    """The file decides, not the package: only devel ships the development symlink."""
    core = _wheel_root(tmp_path, "_rocm_sdk_core", "librocm_smi64.so.1")
    devel = _wheel_root(tmp_path, "_rocm_sdk_devel", "librocm_smi64.so", "librocm_smi64.so.1")
    monkeypatch.setattr(cli_preflight_env, "_rocm_sdk_wheel_roots", lambda: [core, devel])
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm")  # Common default; a wheel install never creates it.

    cli_preflight_env._derive_rocm_path()

    assert os.environ["ROCM_PATH"] == str(devel)


def test_an_existing_rocm_path_is_left_alone(tmp_path, monkeypatch):
    devel = _wheel_root(tmp_path, "_rocm_sdk_devel", "librocm_smi64.so")
    installed = tmp_path / "opt-rocm"
    installed.mkdir()
    monkeypatch.setattr(cli_preflight_env, "_rocm_sdk_wheel_roots", lambda: [devel])
    monkeypatch.setenv("ROCM_PATH", str(installed))

    cli_preflight_env._derive_rocm_path()

    assert os.environ["ROCM_PATH"] == str(installed)


def test_no_wheel_leaves_rocm_path_untouched(monkeypatch):
    monkeypatch.setattr(cli_preflight_env, "_rocm_sdk_wheel_roots", list)
    monkeypatch.delenv("ROCM_PATH", raising=False)

    cli_preflight_env._derive_rocm_path()

    assert "ROCM_PATH" not in os.environ


def test_a_wheel_without_the_unversioned_library_is_not_selected(tmp_path, monkeypatch):
    """librocm_smi64.so.1 alone is what core ships, and the ctypes load does not find it."""
    core = _wheel_root(tmp_path, "_rocm_sdk_core", "librocm_smi64.so.1")
    monkeypatch.setattr(cli_preflight_env, "_rocm_sdk_wheel_roots", lambda: [core])
    monkeypatch.delenv("ROCM_PATH", raising=False)

    cli_preflight_env._derive_rocm_path()

    assert "ROCM_PATH" not in os.environ
