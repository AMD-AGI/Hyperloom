# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A serving framework's version: its operator pin, else the one installed where it is served."""

from __future__ import annotations

import sys

import hyperloom.common.provenance as _prov
from hyperloom.common.provenance import framework_distribution_version, pinned_framework_version
from hyperloom.tests.session_fixtures import (  # noqa: F401  (autouse)
    _isolate_session_layout_env,
    _kfd_nodes_in_pci_order,
    _no_node_power_management,
    _no_readable_cards,
)


def test_code_revision_falls_back_when_git_absent(monkeypatch):
    def _boom(*a, **k):
        raise FileNotFoundError("git not installed")

    monkeypatch.setattr(_prov.subprocess, "run", _boom)
    assert _prov.detect_code_revision({"HYPERLOOM_CODE_REVISION": "envrev"}, probe=True) == "envrev"


# --- isolated framework venv ------------------------------------------------


def _installed(venv_root, name: str, version: str) -> str:
    """A distribution installed under ``venv_root`` and nowhere this process looks."""
    site = venv_root / "lib" / "python3.12" / "site-packages"
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n")
    bin_dir = venv_root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "python3.12").symlink_to(sys.executable)
    (bin_dir / "python").symlink_to("python3.12")
    return str(bin_dir / "python")


def _resolved(python_exe: str) -> dict[str, str]:
    return {"HYPERLOOM_RESOLVED_FRAMEWORK": "vllm", "HYPERLOOM_RESOLVED_FRAMEWORK_PYTHON": python_exe}


def test_a_framework_in_its_own_venv_is_still_versioned(tmp_path):
    """``--framework-env isolated`` is the default for vLLM, whose ROCm wheel pins its own torch."""
    python_exe = _installed(tmp_path / "vllm-venv", "vllm", "0.27.1+rocm723")
    assert framework_distribution_version(_resolved(python_exe), "vllm") == "0.27.1+rocm723"


def test_resolved_vllm_venv_versions_vllm_and_aiter(tmp_path):
    venv_root = tmp_path / "vllm-venv"
    python_exe = _installed(venv_root, "vllm", "0.29.0+rocm723")
    info = venv_root / "lib" / "python3.12" / "site-packages" / "amd_aiter-0.1.19.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.4\nName: amd-aiter\nVersion: 0.1.19\n")

    assert framework_distribution_version(_resolved(python_exe), "vllm") == "0.29.0+rocm723"
    assert framework_distribution_version(_resolved(python_exe), "aiter") == "0.1.19"


def test_a_develop_checkout_reached_through_a_pth_file_is_versioned(tmp_path):
    """``setup.py develop`` leaves vLLM's metadata in the checkout, which only the venv's ``.pth`` puts on the path."""
    import subprocess as _sp

    venv_root = tmp_path / "vllm-venv"
    _sp.run([sys.executable, "-m", "venv", "--without-pip", str(venv_root)], check=True)
    checkout = tmp_path / "vllm-src"
    info = checkout / "vllm.egg-info"
    info.mkdir(parents=True)
    (info / "PKG-INFO").write_text("Metadata-Version: 2.1\nName: vllm\nVersion: 0.29.0+rocm100\n")
    (site,) = (venv_root / "lib").glob("python*/site-packages")
    (site / "easy-install.pth").write_text(f"{checkout}\n")

    assert framework_distribution_version(_resolved(str(venv_root / "bin" / "python")), "vllm") == "0.29.0+rocm100"


def test_an_operator_pin_still_wins_over_the_resolved_interpreter(tmp_path, monkeypatch):
    from hyperloom.recipe_kb.identity import detect_framework_version

    python_exe = _installed(tmp_path / "vllm-venv", "vllm", "0.27.1+rocm723")
    for name, value in {**_resolved(python_exe), "VLLM_VERSION": "0.28.0-rc1"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("FRAMEWORK", raising=False)

    assert detect_framework_version("vllm") == "0.28.0-rc1"


def test_an_interpreter_whose_prefix_yields_nothing_falls_back(tmp_path):
    """No ``site-packages`` under the prefix means the derivation failed."""
    gone = _resolved(str(tmp_path / "gone" / "bin" / "python"))
    assert framework_distribution_version(gone, "vllm") == framework_distribution_version({}, "vllm")


def test_a_real_venv_without_the_distribution_is_authoritative(tmp_path):
    """A resolved venv that genuinely lacks the package must not be papered over."""
    venv_root = tmp_path / "vllm-venv"
    (venv_root / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
    bin_dir = venv_root / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").symlink_to(sys.executable)

    assert framework_distribution_version(_resolved(str(bin_dir / "python")), "vllm") == ""


def _only_installed(**versions: str):
    """An ``_im.version`` stub where anything unlisted is genuinely absent.

    Every component is answered explicitly, so the test does not depend on how broadly the caller catches.
    """
    from importlib.metadata import PackageNotFoundError

    def _version(dist: str) -> str:
        try:
            return versions[dist]
        except KeyError:
            raise PackageNotFoundError(dist) from None

    return _version


def test_therock_rocm_sdk_core_distribution_is_versioned(monkeypatch):
    monkeypatch.setattr(_prov._im, "version", _only_installed(**{"rocm-sdk-core": "10.0.0"}))

    assert framework_distribution_version({}, "rocm") == "10.0.0"


def test_the_framework_venvs_torch_is_the_one_recorded(tmp_path):
    """The isolated vLLM overlay pins its own torch and that is the build actually serving; recording the
    orchestrator's names a build the run never executed on.
    """
    venv_root = tmp_path / "vllm-venv"
    python_exe = _installed(venv_root, "vllm", "0.29.0+rocm723")
    info = venv_root / "lib" / "python3.12" / "site-packages" / "torch-2.12.0+git6bbd260.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.4\nName: torch\nVersion: 2.12.0+git6bbd260\n")

    assert framework_distribution_version(_resolved(python_exe), "torch") == "2.12.0+git6bbd260"


def test_explicit_versions_outrank_each_other_in_order():
    env = {"ROCM_VERSION": "9.9.9", "HIP_VERSION": "9.0", "AITER_VERSION": "0.1.20", "VLLM_VERSION": "0.30.0"}
    assert pinned_framework_version(env, "rocm") == "9.9.9"
    assert pinned_framework_version(env, "aiter") == "0.1.20"
    assert pinned_framework_version(env, "vllm") == "0.30.0"
    assert pinned_framework_version(env, "sglang") == ""


def test_the_aiter_ref_the_installer_resolved_is_a_pin():
    """``install_baremetal.sh`` exports ``AITER_REF`` and persists it to ``.env``; nothing wrote the other two."""
    assert pinned_framework_version({"AITER_REF": "v0.1.9"}, "aiter") == "v0.1.9"


def test_an_operator_aiter_commit_outranks_the_installer_ref():
    """A commit is the finer pin, so an explicit one must not be displaced by the tag the installer chose."""
    assert pinned_framework_version({"AITER_COMMIT": "abc123", "AITER_REF": "v0.1.9"}, "aiter") == "abc123"


def test_the_probe_reads_the_distribution_aiter_renamed_itself_to(monkeypatch):
    """AITER renamed its distribution to ``amd-aiter`` at v0.1.8, so the old lookup found nothing on any new host."""
    monkeypatch.setattr(_prov._im, "version", _only_installed(**{"amd-aiter": "0.1.9"}))

    assert framework_distribution_version({}, "aiter") == "0.1.9"


def test_the_unrelated_pypi_aiter_is_never_recorded_as_the_amd_one(monkeypatch):
    """``aiter`` on PyPI is a 2019 async-iterator library. Its version looks like an answer and is not one."""
    monkeypatch.setattr(_prov._im, "version", _only_installed(aiter="0.13.20191203"))

    assert framework_distribution_version({}, "aiter") == ""


def test_an_installer_venv_root_is_not_consulted(tmp_path):
    """The version read is of a resolution preflight made; this does not perform one."""
    root = tmp_path / "installer-venv"
    _installed(root, "vllm", "0.27.1+rocm723")
    assert framework_distribution_version({"VLLM_VENV_ROOT": str(root)}, "vllm") != "0.27.1+rocm723"


def test_the_session_framework_version_outranks_its_own_pin(monkeypatch):
    """FRAMEWORK_VERSION, which --framework-version sets, beats the session framework's own <FW>_VERSION."""
    from hyperloom.recipe_kb.identity import detect_framework_version

    env = {"FRAMEWORK": "sglang", "FRAMEWORK_VERSION": "0.5.9", "SGLANG_VERSION": "0.5.1", "VLLM_VERSION": "0.21.0"}
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert (pinned_framework_version(env, "sglang"), pinned_framework_version(env, "vllm")) == ("0.5.9", "0.21.0")
    assert detect_framework_version("sglang") == "0.5.9"
    assert detect_framework_version("vllm") == "0.21.0"
