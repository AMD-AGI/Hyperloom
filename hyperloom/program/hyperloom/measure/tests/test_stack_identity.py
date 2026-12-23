# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The identity of the software stack: the same stack gives the same identity, a change to an installed distribution or
an editable source tree gives another."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hyperloom.measure.docs import PREFIXED_SHA256_RE
from hyperloom.measure.stack_identity import StackProbeError, stack_identity
from hyperloom.measure.tests._user_trees import operator_checkout, snapshot
from hyperloom.measure.user_tree import USER_TREE_ENV

#: The import names of the components a vLLM stack covers, by the distribution that provides each.
PROVIDED = {"torch": "torch", "pytorch-triton-rocm": "triton", "amd-aiter": "aiter", "vllm": "vllm"}


def _install(site: Path, dist: str, version: str, *, editable_from: Path | None = None) -> Path:
    """A distribution ``dist`` at ``version`` in ``site``, providing its import name; returns its dist-info."""

    info = site / f"{dist.replace('-', '_')}.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    (info / "top_level.txt").write_text(PROVIDED[dist] + "\n")
    (info / "RECORD").write_text(f"{PROVIDED[dist]}/__init__.py,sha256=AAAA,0\n")
    if editable_from is not None:
        url = {"url": editable_from.as_uri(), "dir_info": {"editable": True}}
        (info / "direct_url.json").write_text(json.dumps(url))
    return info


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        check=True,
        capture_output=True,
    )


def _rocm_tools(bin_dir: Path, root: Path) -> None:
    """A ``hipcc`` and a ``hipconfig`` in ``bin_dir``, the latter printing ``root`` as ROCm's."""

    bin_dir.mkdir(parents=True, exist_ok=True)
    scripts = {
        "hipcc": "echo 'HIP version: 6.4.43484'\necho 'AMD clang version 19.0.0git'\necho 'Target: x'\n",
        "hipconfig": f"[ \"$1\" = --rocmpath ] && printf '%s' '{root}'\n",
    }
    for name, body in scripts.items():
        (bin_dir / name).write_text("#!/bin/sh\n" + body)
        (bin_dir / name).chmod(0o755)


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A ROCm whose ``bin``, first on ``PATH``, holds its ``hipcc`` and ``hipconfig``, and a site directory first on
    ``sys.path`` holding a vLLM stack."""

    rocm = tmp_path / "rocm"
    (rocm / ".info").mkdir(parents=True)
    (rocm / ".info" / "version").write_text("6.4.1-120\n")
    _rocm_tools(rocm / "bin", rocm)
    monkeypatch.setenv("PATH", f"{rocm / 'bin'}:/usr/bin:/bin")
    site = tmp_path / "site-packages"
    for dist in PROVIDED:
        _install(site, dist, "1.0")
    monkeypatch.syspath_prepend(str(site))
    return site


def test_a_stack_is_identified_the_same_until_an_installed_distribution_changes(site: Path) -> None:
    first = stack_identity("vllm")

    assert PREFIXED_SHA256_RE.fullmatch(first.digest)
    assert first.ref == "hyperloom-stack/vllm-1.0"
    assert stack_identity("vllm") == first and stack_identity("vllm").digest == first.digest

    (site / "vllm.dist-info" / "RECORD").write_text("vllm/__init__.py,sha256=BBBB,0\n")
    rewritten = stack_identity("vllm")
    assert rewritten.digest != first.digest

    _install(site, "amd-aiter", "1.1")
    assert stack_identity("vllm").digest != rewritten.digest


def test_a_framework_run_from_the_operator_s_checkout_is_identified_by_its_snapshot_not_a_distribution(
    site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = snapshot(operator_checkout(tmp_path / "a", {"f.py": "x = 1\n"}), tmp_path / "a-tree")
    other = snapshot(operator_checkout(tmp_path / "b", {"f.py": "x = 2\n"}), tmp_path / "b-tree")
    monkeypatch.setenv(USER_TREE_ENV, str(first.directory))
    custom = stack_identity("custom")

    assert custom.ref == "hyperloom-stack/custom-tree" and not any(fact.startswith("vllm.") for fact in custom.facts)
    assert custom.facts["custom.tree"] == first.sha256
    (site / "vllm.dist-info" / "RECORD").write_text("vllm/__init__.py,sha256=BBBB,0\n")
    assert stack_identity("custom") == custom
    monkeypatch.setenv(USER_TREE_ENV, str(other.directory))
    assert stack_identity("custom").digest != custom.digest
    monkeypatch.delenv(USER_TREE_ENV)
    with pytest.raises(StackProbeError, match=USER_TREE_ENV):
        stack_identity("custom")


def test_the_loom_stack_pins_both_the_package_and_the_installed_sdk(
    site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = snapshot(operator_checkout(tmp_path / "model", {"model.json": "{}"}), tmp_path / "tree")
    monkeypatch.setenv(USER_TREE_ENV, str(tree.directory))
    monkeypatch.setitem(PROVIDED, "hrx-loom", "loom")
    sdk = _install(site, "hrx-loom", "0.3.0")
    stack = stack_identity("loom")
    assert stack.ref == "hyperloom-stack/loom-tree"
    assert stack.facts["loom.tree"] == tree.sha256 and stack.facts["hrx-loom.version"] == "0.3.0"
    (sdk / "RECORD").write_text("bin/loom-serve,sha256=BBBB,0\n")
    changed = stack_identity("loom")
    assert changed.digest != stack.digest
    monkeypatch.setitem(PROVIDED, "another-sdk", "loom")
    _install(site, "another-sdk", "1.0")
    assert stack_identity("loom").digest != changed.digest


def test_an_editable_install_is_identified_by_its_tree_head_diff_and_untracked_files(
    site: Path, tmp_path: Path
) -> None:
    repo = tmp_path / "aiter"
    repo.mkdir()
    (repo / ".gitignore").write_text("build/\n")
    (repo / "kernel.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "first")
    _install(site, "amd-aiter", "1.0", editable_from=repo)
    seen = [stack_identity("vllm").digest]

    (repo / "build").mkdir()
    (repo / "build" / "module.so").write_text("ignored")
    assert stack_identity("vllm").digest == seen[-1], "a file git ignores is not the stack"

    (repo / "kernel.py").write_text("x = 2\n")
    seen.append(stack_identity("vllm").digest)
    (repo / "new.py").write_text("y = 1\n")
    seen.append(stack_identity("vllm").digest)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "second")
    seen.append(stack_identity("vllm").digest)
    (repo / "models").symlink_to(tmp_path)
    (repo / "vendor").mkdir()
    _git(repo / "vendor", "init", "-q")
    seen.append(stack_identity("vllm").digest)

    assert len(set(seen)) == len(seen), "the diff, an untracked file, link or repository and a new HEAD each change it"


def test_an_editable_tree_is_identified_the_same_whatever_the_account_configures_for_git(
    site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "aiter"
    repo.mkdir()
    (repo / "kernel.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "first")
    (repo / "kernel.py").write_text("x = 2\n")
    (repo / "new.py").write_text("y = 1\n")
    _install(site, "amd-aiter", "1.0", editable_from=repo)
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "bare-home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "bare-home"))
    unconfigured = stack_identity("vllm").digest

    home = tmp_path / "home"
    (home / "git").mkdir(parents=True)
    (home / ".gitconfig").write_text("[diff]\n\tnoprefix = true\n")
    (home / "git" / "ignore").write_text("*.py\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))

    assert stack_identity("vllm").digest == unconfigured


def test_a_rocm_installed_as_wheels_is_identified_by_the_root_hipconfig_prints(
    site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conventional = stack_identity("vllm")
    tree = site / "_rocm_sdk_devel"
    (tree / ".info").mkdir(parents=True)
    (tree / ".info" / "version").write_text("10.0.0\n")
    _rocm_tools(tmp_path / "venv" / "bin", tree)
    monkeypatch.setenv("PATH", f"{tmp_path / 'venv' / 'bin'}:/usr/bin:/bin")

    wheels = stack_identity("vllm")

    assert wheels.facts["rocm"] == "10.0.0" and conventional.facts["rocm"] == "6.4.1-120"
    assert wheels.digest != conventional.digest


def test_a_stack_missing_a_component_or_its_rocm_is_not_identified(
    site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(StackProbeError, match=r"no installed distribution provides xfuser"):
        stack_identity("xdit")

    # A Radeon host can also have hipconfig and hipcc in /usr/bin.
    tools = tmp_path / "bare" / "bin"
    _rocm_tools(tools, tmp_path / "bare")
    monkeypatch.setenv("PATH", str(tools))
    with pytest.raises(
        StackProbeError, match=r"hipconfig --rocmpath printed '.*/bare', which holds no ROCm version file"
    ):
        stack_identity("vllm")

    (tools / "hipconfig").unlink()
    with pytest.raises(StackProbeError, match="no hipconfig is on PATH"):
        stack_identity("vllm")

    (tools / "hipcc").unlink()
    with pytest.raises(StackProbeError, match="no hipcc is on PATH"):
        stack_identity("vllm")
