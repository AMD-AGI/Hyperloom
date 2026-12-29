# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import logging
import os
import shutil
import subprocess
from dataclasses import replace

import pytest

from hyperloom.measure.compile import PackageBase, UnsupportedComponentError
from hyperloom.specialist import upstream as upstream_module
from hyperloom.specialist import worktree as worktree_module
from hyperloom.specialist.tests.test_specialist_worktree import answering, tagged_upstream, timing_out
from hyperloom.specialist.worktree import SourceBase, Upstream, installed_upstream

KERNEL, HEADER = b"__global__ void k() {}\n", b"#pragma once\n"
AITER = "https://github.com/ROCm/aiter"


def _write(path, data=b"x\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _aiter_install(root, meta, version=None):
    """aiter's package under ``root`` with build outputs a text patch never changes, and its csrc under ``meta``: a
    wheel's ``aiter_meta`` beside the package, which its ``install_mode`` file then names, or ``root`` itself, as a
    develop install keeps it."""
    package = root / "aiter"
    if meta != root:
        _write(package / "install_mode", b"install\n")
    _write(package / "__init__.py", b"from .jit import core\n")
    _write(package / "jit" / "core.py", b"AITER_CSRC_DIR = 'csrc'\n")
    _write(package / "jit" / "module_aiter_core.so", b"\x7fELF")
    _write(package / "jit" / "build" / "module_gemm" / "build" / "kernel.cu", KERNEL)
    _write(package / "jit" / "hyperloom_jit_backup" / "jit_build_1" / "module_gemm" / "log.txt")
    _write(package / "jit" / "flydsl_cache" / "combine_launch_0" / "kernel.txt")
    _write(meta / "csrc" / "kernels" / "gemm.cu", KERNEL)
    _write(meta / "csrc" / "include" / "gemm.h", HEADER)
    _write(meta / "csrc" / "cpp_itfs" / "__pycache__" / "utils.cpython-310.pyc", b"\x00compiled")
    _write(meta / "csrc" / "opus_gemm" / "gen_co" / "gfx950" / "opus_gemm_256x128.co", b"\x7fELF")
    _write(meta / "hsa" / "gfx950" / "gemm.co", b"\x7fELF")
    _write(meta / "hsa" / "codegen.py", b"ARCHS = ('gfx950',)\n")
    return PackageBase("aiter", package, "amd-aiter", version)


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True).stdout.decode().strip()


def _develop_install(checkout):
    """aiter installed in develop mode from a git checkout, its version naming the checkout's commit."""
    _aiter_install(checkout, checkout)
    _git(checkout, "init", "--quiet")
    _git(checkout, "remote", "add", "origin", AITER)
    _git(checkout, "add", "--all")
    identity = ("-c", "user.name=t", "-c", "user.email=t@t")
    _git(checkout, *identity, "commit", "--quiet", "--no-gpg-sign", "-m", "aiter")
    commit = _git(checkout, "rev-parse", "HEAD")
    return PackageBase("aiter", checkout / "aiter", "amd-aiter", f"0.1.23.dev183+g{commit[:9]}.d20261008"), commit


def _tracked(path):
    listing = subprocess.run(["git", "ls-files"], cwd=path, capture_output=True, check=True).stdout.decode()
    return sorted(listing.split())


@pytest.fixture
def editable(tmp_path):
    return _develop_install(tmp_path / "aiter-checkout")[0]


@pytest.fixture
def worktree(tmp_path, editable, monkeypatch):
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: editable)
    base = SourceBase(tmp_path / "source")
    base.build(["aiter"])
    worktree = base.worktree("s1", tmp_path / "s1")
    worktree.sync("c0", [])
    return worktree


EXPECTED = ["aiter/__init__.py", "aiter/jit/core.py", "csrc/include/gemm.h", "csrc/kernels/gemm.cu", "hsa/codegen.py"]


def test_the_base_lays_out_aiter_s_package_and_its_csrc_without_build_outputs(tmp_path, editable, monkeypatch):
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: editable)
    base = SourceBase(tmp_path / "source")
    base.build(["aiter"])

    assert _tracked(base.path) == EXPECTED


def test_a_rebuilt_code_object_never_becomes_a_change(worktree):
    _write(worktree.path / "csrc" / "opus_gemm" / "gen_co" / "gfx950" / "opus_gemm_256x128.co", b"\x7fELF rebuilt")

    assert worktree.diff("aiter") == ""


def test_a_wheel_install_of_aiter_is_refused_as_it_names_no_full_upstream_commit(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    installed = _aiter_install(site, site / "aiter_meta", "0.1.23.dev183+ge7d2453f2.d20261008")
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: installed)
    base = SourceBase(tmp_path / "source")

    with pytest.raises(UnsupportedComponentError, match="no git checkout") as refused:
        base.build(["aiter"])
    assert "ge7d2453f2" in str(refused.value)
    assert installed_upstream(installed) is None


def test_a_develop_install_s_upstream_is_its_checkout_s_commit(tmp_path):
    installed, commit = _develop_install(tmp_path / "aiter-checkout")

    assert installed_upstream(installed) == Upstream(AITER, commit)


RELEASE = "0.1.30.post2"
#: aiter's repository at a release: the sources a wheel installs, and a code object the installed runtime builds again.
RELEASED = {
    "aiter/__init__.py": b"from .jit import core\n",
    "aiter/jit/core.py": b"AITER_CSRC_DIR = 'csrc'\n",
    "csrc/kernels/gemm.cu": KERNEL,
    "csrc/include/gemm.h": HEADER,
    "hsa/codegen.py": b"ARCHS = ('gfx950',)\n",
    "hsa/gfx950/gemm.co": b"\x7fELF as released",
    "setup.py": b"from setuptools import setup\n",
}


def _release_install(site, meta):
    """aiter installed from a release wheel: its version names no commit and its metadata declares no repository."""
    installed = _aiter_install(site, meta, RELEASE)
    _write(site / f"amd_aiter-{RELEASE}.dist-info" / "METADATA", f"Name: amd-aiter\nVersion: {RELEASE}\n".encode())
    return installed


@pytest.mark.parametrize(("meta", "laid"), [("", EXPECTED), ("aiter_meta", sorted([*EXPECTED, "aiter/install_mode"]))])
def test_a_release_wheel_of_aiter_is_laid_out_at_the_commit_of_its_version_s_tag(tmp_path, monkeypatch, meta, laid):
    site = tmp_path / "site-packages"
    installed = _release_install(site, site / meta)
    commit = tagged_upstream(tmp_path / "upstream", RELEASED, f"v{RELEASE}")
    asked = answering(monkeypatch, tmp_path / "upstream")
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: installed)
    base = SourceBase(tmp_path / "source")
    base.build(["aiter"])

    assert installed_upstream(installed) == Upstream(AITER, commit)
    assert asked == [(AITER, f"v{RELEASE}")]
    assert _tracked(base.path) == laid


@pytest.mark.parametrize("meta", ["", "aiter_meta"])
def test_a_release_wheel_of_aiter_whose_csrc_is_not_its_tag_s_is_refused(tmp_path, monkeypatch, caplog, meta):
    site = tmp_path / "site-packages"
    installed = _release_install(site, site / meta)
    _write(site / meta / "csrc" / "kernels" / "gemm.cu", KERNEL + b"// patched by the image's build\n")
    tagged_upstream(tmp_path / "upstream", RELEASED, f"v{RELEASE}")
    answering(monkeypatch, tmp_path / "upstream")
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: installed)

    with pytest.raises(UnsupportedComponentError, match=f"aiter {RELEASE} at .* names no upstream commit") as refused:
        SourceBase(tmp_path / "source").build(["aiter"])
    assert "csrc/kernels/gemm.cu" in str(refused.value) and "csrc/kernels/gemm.cu" in caplog.text
    assert "no git checkout" not in str(refused.value)


def test_a_release_wheel_of_aiter_whose_tag_holds_nothing_of_a_tree_laid_out_is_refused(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    installed = _release_install(site, site)
    held = {path: data for path, data in RELEASED.items() if not path.startswith("csrc/")}
    tagged_upstream(tmp_path / "upstream", held, f"v{RELEASE}")
    answering(monkeypatch, tmp_path / "upstream")
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: installed)

    with pytest.raises(UnsupportedComponentError, match="holds no source file under csrc"):
        SourceBase(tmp_path / "source").build(["aiter"])


def test_a_release_wheel_of_aiter_whose_metadata_is_not_installed_is_asked_of_no_repository(
    tmp_path, monkeypatch, caplog
):
    site = tmp_path / "site-packages"
    installed = _aiter_install(site, site, RELEASE)
    asked = answering(monkeypatch, tmp_path / "no-upstream")

    assert installed_upstream(installed) is None
    assert asked == []
    assert "its metadata is not installed beside it" in caplog.text


def test_the_build_of_the_base_refuses_aiter_whose_repository_is_none_with_what_git_said(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    installed = _release_install(site, site)
    asked = answering(monkeypatch, tmp_path / "no-upstream")
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: installed)

    with pytest.raises(UnsupportedComponentError, match="does not appear to be a git repository"):
        SourceBase(tmp_path / "source").build(["aiter"])
    assert len(asked) == 1


TABLE = "aiter/configs/model_configs/dsv4_bf16_tuned_gemm.csv"
AS_RELEASED = b"gfx,cu_num,M,N,K,kernelName\ngfx950,304,16,32,64,gemm_a\n"
AS_TUNED = AS_RELEASED + b"gfx950,304,32,32,64,gemm_b\n"
#: A file with rows that is no tuned table: it lies outside the directory aiter's layout names as tuned.
SHAPES = "aiter/ops/shapes.csv"
#: A source file beside the tuned tables, which is no table.
BESIDE_TABLES = "aiter/configs/__init__.py"


def _tuned_release(tmp_path, monkeypatch):
    """aiter from a release wheel on an image that tuned one of its tables since, and the commit of its version's tag,
    which holds the table as released."""
    site = tmp_path / "site-packages"
    installed = _release_install(site, site)
    _write(site / TABLE, AS_TUNED)
    _write(site / SHAPES, b"M,N,K\n")
    _write(site / BESIDE_TABLES, b"")
    released = RELEASED | {TABLE: AS_RELEASED, SHAPES: b"M,N,K\n", BESIDE_TABLES: b""}
    commit = tagged_upstream(tmp_path / "upstream", released, f"v{RELEASE}")
    answering(monkeypatch, tmp_path / "upstream")
    return installed, commit


def test_a_release_wheel_of_aiter_whose_tuned_tables_were_rewritten_is_its_tag_s_commit_and_says_how_many(
    tmp_path, monkeypatch, caplog
):
    installed, commit = _tuned_release(tmp_path, monkeypatch)

    with caplog.at_level(logging.INFO, logger=upstream_module.__name__):
        assert installed_upstream(installed) == Upstream(AITER, commit)
    said = [record.getMessage() for record in caplog.records if record.levelno == logging.INFO]
    assert said == [
        f"1 tuned files below {installed.path} are not the commit's and are left out of the comparison with it"
    ]


@pytest.mark.parametrize("changed", ["aiter/jit/core.py", SHAPES, BESIDE_TABLES])
def test_a_release_wheel_of_aiter_with_tuned_tables_whose_sources_were_changed_too_names_no_upstream(
    tmp_path, monkeypatch, caplog, changed
):
    installed, _commit = _tuned_release(tmp_path, monkeypatch)
    _write(installed.path.parent / changed, b"# changed by the image's build\n")

    assert installed_upstream(installed) is None
    assert f"1 source files of tag v{RELEASE} of {AITER} are not installed unchanged ({changed})" in caplog.text


def test_a_release_installed_in_place_whose_tuned_tables_were_rewritten_names_the_checkout_s_commit(
    tmp_path, monkeypatch
):
    checkout = tmp_path / "aiter-checkout"
    _write(checkout / TABLE, AS_RELEASED)
    developed, commit = _develop_install(checkout)
    _write(checkout / TABLE, AS_TUNED)
    answering(monkeypatch, tmp_path / "no-upstream")

    assert installed_upstream(replace(developed, dist_version=RELEASE)) == Upstream(AITER, commit)


def test_a_release_installed_in_place_from_a_checkout_names_the_checkout_s_commit(tmp_path, monkeypatch):
    developed, commit = _develop_install(tmp_path / "aiter-checkout")
    asked = answering(monkeypatch, tmp_path / "no-upstream")

    assert installed_upstream(replace(developed, dist_version=RELEASE)) == Upstream(AITER, commit)
    assert asked == []


def test_a_checkout_s_index_is_not_written_when_a_release_installed_in_place_from_it_is_resolved(tmp_path, monkeypatch):
    checkout = tmp_path / "aiter-checkout"
    developed, commit = _develop_install(checkout)
    touched = developed.path / "jit" / "core.py"
    later = touched.stat().st_mtime + 3600
    os.utime(touched, (later, later))
    index = (checkout / ".git" / "index").read_bytes()
    answering(monkeypatch, tmp_path / "no-upstream")

    assert installed_upstream(replace(developed, dist_version=RELEASE)) == Upstream(AITER, commit)
    assert (checkout / ".git" / "index").read_bytes() == index
    assert not (checkout / ".git" / "index.lock").exists()


@pytest.mark.parametrize("changed", ["aiter/jit/core.py", "csrc/kernels/gemm.cu", "hsa/codegen.py"])
def test_a_release_installed_in_place_from_a_checkout_whose_files_were_changed_names_no_upstream(
    tmp_path, monkeypatch, changed
):
    developed, _commit = _develop_install(tmp_path / "aiter-checkout")
    _write(tmp_path / "aiter-checkout" / changed, b"# changed and not committed\n")
    asked = answering(monkeypatch, tmp_path / "no-upstream")

    assert installed_upstream(replace(developed, dist_version=RELEASE)) is None
    assert asked == []


def test_a_release_in_an_environment_inside_another_repository_does_not_take_that_repository_s_commit(
    tmp_path, monkeypatch
):
    project = tmp_path / "project"
    _write(project / "README.md")
    _git(project, "init", "--quiet")
    _git(project, "remote", "add", "origin", "https://github.com/example/project")
    _git(project, "add", "--all")
    _git(project, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "--quiet", "--no-gpg-sign", "-m", "project")
    installed = _aiter_install(project / ".venv" / "site-packages", project / ".venv" / "site-packages", RELEASE)
    asked = answering(monkeypatch, tmp_path / "no-upstream")

    assert installed_upstream(installed) is None
    assert asked == []


def _in_a_repository_tracking_a_name_that_is_no_text(tmp_path, monkeypatch):
    """A release wheel in an environment inside a project's repository, which tracks a file whose name is no UTF-8."""
    project = tmp_path / "project"
    _write(project / "README.md")
    os.close(os.open(os.fsencode(project / "caf") + b"\xe9.txt", os.O_CREAT | os.O_WRONLY))
    _git(project, "init", "--quiet")
    _git(project, "add", "--all")
    _git(project, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "--quiet", "--no-gpg-sign", "-m", "project")
    site = project / ".venv" / "site-packages"
    return _aiter_install(site, site, RELEASE), "UnicodeDecodeError"


def _in_place_from_a_checkout_whose_git_runs_out_of_its_time(tmp_path, monkeypatch):
    """A release installed in place from its checkout, where git reads the listing and then no longer answers."""
    developed, _commit = _develop_install(tmp_path / "aiter-checkout")
    timing_out(monkeypatch, "rev-parse")
    return replace(developed, dist_version=RELEASE), "TimeoutExpired"


def _with_an_install_mode_that_is_no_file(tmp_path, monkeypatch):
    """A release wheel whose ``install_mode``, which says where its csrc lies, is a directory."""
    site = tmp_path / "site-packages"
    installed = _release_install(site, site)
    (installed.path / "install_mode").mkdir()
    tagged_upstream(tmp_path / "upstream", RELEASED, f"v{RELEASE}")
    return installed, "install_mode"


@pytest.mark.parametrize(
    "unreadable",
    [
        _in_a_repository_tracking_a_name_that_is_no_text,
        _in_place_from_a_checkout_whose_git_runs_out_of_its_time,
        _with_an_install_mode_that_is_no_file,
    ],
)
def test_a_release_whose_install_cannot_be_read_names_no_upstream_says_why_and_raises_nothing(
    tmp_path, monkeypatch, caplog, unreadable
):
    answering(monkeypatch, tmp_path / "upstream")
    installed, why = unreadable(tmp_path, monkeypatch)
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: installed)

    with caplog.at_level(logging.WARNING, logger=upstream_module.__name__):
        assert installed_upstream(installed) is None
    assert f"{installed.path} names no upstream commit: " in caplog.text and why in caplog.text
    with pytest.raises(UnsupportedComponentError, match=f"aiter {RELEASE} at .* names no upstream commit.*{why}"):
        SourceBase(tmp_path / "source").build(["aiter"])


def test_an_aiter_without_meta_trees_lays_out_its_package_alone(tmp_path, monkeypatch):
    checkout = tmp_path / "aiter-checkout"
    installed, _ = _develop_install(checkout)
    shutil.rmtree(checkout / "csrc")
    shutil.rmtree(checkout / "hsa")
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: installed)
    base = SourceBase(tmp_path / "source")
    base.build(["aiter"])
    worktree = base.worktree("s1", tmp_path / "s1")
    _write(worktree.path / "aiter" / "ops.py", b"y = 2\n")

    assert _tracked(base.path) == ["aiter/__init__.py", "aiter/jit/core.py"]
    assert worktree.changed("aiter").written == ("aiter/ops.py",)


def _edit(worktree):
    csrc, jit = worktree.path / "csrc", worktree.path / "aiter" / "jit"
    _write(csrc / "kernels" / "gemm.cu", b"__global__ void k() { /* split-k 1 */ }\n")
    _write(csrc / "kernels" / "moe.cu", KERNEL)
    (csrc / "include" / "gemm.h").unlink()
    _write(csrc / "kernels" / "__pycache__" / "moe.cpython-310.pyc", b"\x00compiled")
    _write(jit / "build" / "module_moe" / "build" / "moe.cu", KERNEL)
    _write(jit / "hyperloom_jit_backup" / "jit_build_2" / "log.txt")
    _write(jit / "flydsl_cache" / "combine_launch_1" / "kernel.txt")
    _write(jit / "module_moe.so", b"\x7fELF")


def _files(patch):
    return sorted(line.split(" b/")[-1] for line in patch.splitlines() if line.startswith("diff --git"))


def test_a_change_to_aiter_covers_its_csrc_and_leaves_out_build_outputs(worktree):
    _edit(worktree)

    changes = worktree.changed("aiter")

    assert _files(worktree.diff("aiter")) == ["csrc/include/gemm.h", "csrc/kernels/gemm.cu", "csrc/kernels/moe.cu"]
    assert (changes.written, changes.deleted) == (
        ("csrc/kernels/gemm.cu", "csrc/kernels/moe.cu"),
        ("csrc/include/gemm.h",),
    )


def test_a_diff_from_a_commit_covers_aiter_s_csrc(worktree):
    root = worktree.commit()
    _edit(worktree)

    assert _files(worktree.diff_from(root, "aiter")) == [
        "csrc/include/gemm.h",
        "csrc/kernels/gemm.cu",
        "csrc/kernels/moe.cu",
    ]


def test_a_diff_between_two_stacks_covers_aiter_s_csrc(worktree):
    _edit(worktree)
    after = worktree.diff("aiter")

    assert _files(worktree.diff_between(worktree.commit(), [], after, "aiter")) == _files(after)


def test_a_sync_lays_a_csrc_patch_over_the_installed_sources(worktree):
    _write(worktree.path / "csrc" / "kernels" / "gemm.cu", b"// patched\n")
    landed = worktree.diff("aiter").encode()

    worktree.sync("c1", [landed])

    assert (worktree.path / "csrc" / "kernels" / "gemm.cu").read_bytes() == b"// patched\n"
    assert worktree.diff("aiter") == ""


def test_a_worktree_reads_the_checkout_s_third_party_headers_without_tracking_them(tmp_path, monkeypatch):
    checkout = tmp_path / "aiter-checkout"
    _write(checkout / "3rdparty" / "composable_kernel" / "include" / "ck" / "ck.hpp", HEADER)
    editable = _develop_install(checkout)[0]
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: editable)
    base = SourceBase(tmp_path / "source")
    base.build(["aiter"])
    worktree = base.worktree("s1", tmp_path / "s1")

    assert (worktree.path / "3rdparty" / "composable_kernel" / "include" / "ck" / "ck.hpp").read_bytes() == HEADER
    assert not any(path.startswith("3rdparty") for path in _tracked(worktree.path))
    assert "3rdparty" not in worktree.diff("aiter")
    worktree.sync("c0", [])
    assert (worktree.path / "3rdparty" / "composable_kernel" / "include" / "ck" / "ck.hpp").exists(), "a sync keeps it"


def test_an_edit_through_a_worktree_s_third_party_tree_never_reaches_the_installed_checkout(tmp_path, monkeypatch):
    checkout = tmp_path / "aiter-checkout"
    installed = checkout / "3rdparty" / "composable_kernel" / "include" / "ck" / "ck.hpp"
    _write(installed, HEADER)
    editable = _develop_install(checkout)[0]
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: editable)
    base = SourceBase(tmp_path / "source")
    base.build(["aiter"])
    worktree = base.worktree("s1", tmp_path / "s1")

    (worktree.path / "3rdparty" / "composable_kernel" / "include" / "ck" / "ck.hpp").write_bytes(b"// edited\n")

    assert installed.read_bytes() == HEADER, "every test builds against the installed checkout"
