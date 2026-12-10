# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An install is tried in a throwaway venv, and only what the trial resolved reaches the server's interpreter."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.orchestrator.enablement.runtime.build_utils import ROCM_CONSTRAINTS_FILE, WHEELS_DIR
from hyperloom_multibranch.enablement.deliverable import BUILD, RUNTIME, InstallRequest
from hyperloom_multibranch.enablement.installs import (
    EnvironmentChanged,
    Installer,
    InstallRefused,
)
from hyperloom_multibranch.enablement.tests.rig import IMAGE_PYTHON, SGLANG_WHEEL, Shell

AITER_WHEEL = "amd_aiter-0.1.9-cp312-cp312-linux_x86_64.whl"


def _installer(tmp_path: Path, shell: Shell, framework: str = "sglang") -> Installer:
    return Installer(framework, tmp_path, shell, IMAGE_PYTHON)


def _trial(tmp_path: Path) -> Path:
    return tmp_path / "round-001" / "install"


def test_a_package_is_installed_in_place_at_the_version_the_trial_resolved_under_its_rocm_constraints(
    tmp_path: Path, shell: Shell
) -> None:
    shell.venv = shell.lands = {"transformers": "4.57.1"}
    installer = _installer(tmp_path, shell)
    request = InstallRequest(RUNTIME, {"packages": ["transformers>=4.57"], "index_url": "https://idx.test/simple"})

    tried = installer.try_out(1, request, ())
    assert shell.installs() == [], "the trial runs in its venv alone"
    made = installer.install(tried)

    constraints = str(_trial(tmp_path) / ROCM_CONSTRAINTS_FILE)
    assert shell.installs() == [
        ["--constraint", constraints, "--extra-index-url", "https://idx.test/simple", "transformers==4.57.1"]
    ]
    assert Path(constraints).read_text(encoding="utf-8") == "torch==2.11.0+rocm7.2\n"
    assert made.changed == {"transformers": "4.57.1"} and installer.touched


def test_a_framework_ref_is_installed_as_the_wheel_built_from_its_checkout_never_editable(
    tmp_path: Path, shell: Shell
) -> None:
    shell.venv = {"transformers": "4.57.1"}
    shell.lands = {"sglang": "0.5.9", "transformers": "4.57.1"}
    installer = _installer(tmp_path, shell)

    tried = installer.try_out(1, InstallRequest(RUNTIME, {"ref": "v0.5.9", "packages": ["transformers==4.57.1"]}), ())
    made = installer.install(tried)

    wheels = _trial(tmp_path) / WHEELS_DIR
    constraints = ["--constraint", str(_trial(tmp_path) / ROCM_CONSTRAINTS_FILE)]
    assert tried.wheels == (wheels / SGLANG_WHEEL,) and tried.resolved["ref"] == "c" * 40
    assert shell.installs() == [
        [*constraints, "--no-index", "--no-deps", "--force-reinstall", "--find-links", str(wheels), "sglang==0.5.9"],
        [*constraints, "sglang[srt_hip]==0.5.9", "transformers==4.57.1"],
    ]
    assert made.changed == {"sglang": "0.5.9", "transformers": "4.57.1"}


def test_a_ref_is_installed_with_the_rocm_extra_its_trial_installed_which_holds_its_dependencies(
    tmp_path: Path, shell: Shell
) -> None:
    shell.lands = {"sglang": "0.5.9", "transformers": "4.60.0"}
    installer = _installer(tmp_path, shell)

    made = installer.install(installer.try_out(1, InstallRequest(RUNTIME, {"ref": "v0.5.9"}), ()))

    assert shell.installs()[-1][2:] == ["sglang[srt_hip]==0.5.9"]
    assert made.changed == {"sglang": "0.5.9", "transformers": "4.60.0"}, "what the extra brought in is recorded"


def test_a_compiled_build_is_installed_as_the_wheel_packaged_from_its_tree(tmp_path: Path, shell: Shell) -> None:
    shell.wheels = [AITER_WHEEL]
    installer = _installer(tmp_path, shell)

    tried = installer.try_out(1, InstallRequest(BUILD, {"component": "aiter", "ref": "PR:77"}), ())
    made = installer.install(tried)

    first, second = shell.installs()
    assert first[2:] == [
        "--no-index",
        "--no-deps",
        "--force-reinstall",
        "--find-links",
        str(_trial(tmp_path) / WHEELS_DIR),
        "amd-aiter==0.1.9",
    ]
    assert second[2:] == ["amd-aiter==0.1.9"]
    assert tried.resolved["versions"]["aiter_ref"] == "PR:77" and tried.replaces == {"amd-aiter"}
    assert made.changed == {"amd-aiter": "0.1.5"}, "a rebuilt distribution counts as changed at the same version"


@pytest.mark.parametrize(
    ("request_", "failing", "said"),
    [
        (InstallRequest(RUNTIME, {"packages": ["transformers==9"]}), ("pip install",), "the trial install failed"),
        (InstallRequest(RUNTIME, {"ref": "v0.5.9"}), ("pip wheel",), "did not build"),
        (InstallRequest(BUILD, {"component": "aiter", "ref": "v0.1.9"}), ("pip install",), "the build of aiter failed"),
        (InstallRequest(BUILD, {"component": "aiter", "ref": "v0.1.9"}), ("pip wheel",), "no wheel was built"),
    ],
)
def test_a_trial_that_fails_leaves_the_servers_interpreter_untouched(
    tmp_path: Path, shell: Shell, request_: InstallRequest, failing: tuple[str, ...], said: str
) -> None:
    shell.failing = failing

    installer = _installer(tmp_path, shell)

    with pytest.raises(InstallRefused, match=said) as refused:
        installer.try_out(1, request_, ())

    assert not refused.value.unsupported and not installer.touched
    assert not [call for call in shell.calls if call[0] == IMAGE_PYTHON and "install" in call]


@pytest.mark.parametrize("pulled", ["amd-aiter", "sglang-kernel"])
def test_a_trial_that_would_bring_in_an_index_build_of_an_unlabelled_rocm_package_is_refused(
    tmp_path: Path, shell: Shell, pulled: str
) -> None:
    shell.venv = {"sglang": "0.6.0", pulled: "0.2.0"}

    with pytest.raises(InstallRefused, match=f"an index's build of {pulled}"):
        _installer(tmp_path, shell).try_out(1, InstallRequest(RUNTIME, {"packages": ["sglang==0.6.0"]}), ())

    assert shell.installs() == []


@pytest.mark.parametrize(
    ("framework", "request_"),
    [
        ("vllm", InstallRequest(RUNTIME, {"ref": "v0.11.0"})),
        ("atom", InstallRequest(RUNTIME, {"packages": ["transformers==4.57.1"]})),
        ("sglang", InstallRequest(BUILD, {"component": "torch"})),
    ],
)
def test_a_request_the_framework_cannot_carry_out_is_unsupported(
    tmp_path: Path, shell: Shell, framework: str, request_: InstallRequest
) -> None:
    with pytest.raises(InstallRefused) as refused:
        _installer(tmp_path, shell, framework).try_out(1, request_, ())

    assert refused.value.unsupported and shell.installs() == []


def test_an_index_named_with_a_credential_is_refused(tmp_path: Path, shell: Shell) -> None:
    request = InstallRequest(RUNTIME, {"packages": ["demo==1"], "index_url": "https://user:hunter2@idx.test/simple"})

    with pytest.raises(InstallRefused, match="holds a credential"):
        _installer(tmp_path, shell).try_out(1, request, ())

    assert shell.calls == []


def test_an_install_that_replaces_a_component_a_kept_patch_is_cut_against_is_refused(
    tmp_path: Path, shell: Shell
) -> None:
    with pytest.raises(InstallRefused, match="replaces sglang, which a kept patch is cut against"):
        _installer(tmp_path, shell).try_out(1, InstallRequest(RUNTIME, {"ref": "v0.5.9"}), ("sglang",))

    assert shell.installs() == []


def test_an_install_that_breaks_off_in_place_is_an_environment_changed(tmp_path: Path, shell: Shell) -> None:
    shell.venv = shell.lands = {"transformers": "4.57.1"}
    installer = _installer(tmp_path, shell)
    tried = installer.try_out(1, InstallRequest(RUNTIME, {"packages": ["transformers==4.57.1"]}), ())
    shell.failing = (f"{IMAGE_PYTHON} -m pip install",)

    with pytest.raises(EnvironmentChanged, match="pip install failed"):
        installer.install(tried)

    assert installer.touched


def test_an_install_that_leaves_torch_without_rocm_is_an_environment_changed(tmp_path: Path, shell: Shell) -> None:
    installer = _installer(tmp_path, shell)
    tried = installer.try_out(1, InstallRequest(RUNTIME, {"packages": ["transformers==4.57.1"]}), ())
    shell.failing = (f"{IMAGE_PYTHON} -c import torch",)

    with pytest.raises(EnvironmentChanged, match="no longer a ROCm build"):
        installer.install(tried)
