# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A serving framework's version: its operator pin, else the one installed in this interpreter."""

from __future__ import annotations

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

    assert framework_distribution_version("rocm") == "10.0.0"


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

    assert framework_distribution_version("aiter") == "0.1.9"


def test_the_unrelated_pypi_aiter_is_never_recorded_as_the_amd_one(monkeypatch):
    """``aiter`` on PyPI is a 2019 async-iterator library. Its version looks like an answer and is not one."""
    monkeypatch.setattr(_prov._im, "version", _only_installed(aiter="0.13.20191203"))

    assert framework_distribution_version("aiter") == ""


def test_an_operator_pin_wins_over_the_installed_version(monkeypatch):
    from hyperloom.recipe_kb.identity import detect_framework_version

    monkeypatch.setattr(_prov._im, "version", _only_installed(vllm="0.27.1+rocm723"))
    monkeypatch.setenv("VLLM_VERSION", "0.28.0-rc1")
    monkeypatch.delenv("FRAMEWORK", raising=False)

    assert detect_framework_version("vllm") == "0.28.0-rc1"


def test_the_session_framework_version_outranks_its_own_pin(monkeypatch):
    """FRAMEWORK_VERSION, which --framework-version sets, beats the session framework's own <FW>_VERSION."""
    from hyperloom.recipe_kb.identity import detect_framework_version

    env = {"FRAMEWORK": "sglang", "FRAMEWORK_VERSION": "0.5.9", "SGLANG_VERSION": "0.5.1", "VLLM_VERSION": "0.21.0"}
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert (pinned_framework_version(env, "sglang"), pinned_framework_version(env, "vllm")) == ("0.5.9", "0.21.0")
    assert detect_framework_version("sglang") == "0.5.9"
    assert detect_framework_version("vllm") == "0.21.0"
