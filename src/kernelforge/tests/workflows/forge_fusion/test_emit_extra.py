# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Cover emit helper branches: empty repo, classify, export failure, restore prune."""

from __future__ import annotations

import subprocess

from kernelforge.workflows.forge_fusion import emit
from kernelforge.workflows.forge_fusion.emit import (
    _classify,
    FusionFiles,
    export_artifacts,
    restore_exported_changes,
)
from kernelforge.workflows.forge_fusion.models import FusionArtifacts


def _init_repo(repo):
    for args in (
        ["init", "-q"],
        ["-c", "user.email=a@b.c", "-c", "user.name=t", "commit", "--allow-empty", "-qm", "base"],
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


def test_classify_new_kernel_and_wiring():
    assert _classify("dir/foo_fused.py", "/m/lfm2.py") == "new_kernel"
    assert _classify("dir/fusion_helper.py", "/m/lfm2.py") == "new_kernel"
    assert _classify("dir/lfm2.py", "/m/lfm2.py") == "framework_wiring_edit"
    assert _classify("dir/other.py", "/m/lfm2.py") == "framework_wiring_edit"


def test_export_nongit_sets_repo_root(tmp_path):
    """The manifest must carry the repo_root the patch paths are relative to, so Hyperloom applies against the SAME root (site-packages, not a git toplevel)."""
    repo, src, out = _nongit_pkg(tmp_path)
    src.write_text("FUSED = 1\ndef forward(x):\n    return x\n", encoding="utf-8")
    arts = export_artifacts(str(repo), FusionFiles(str(src)), out / "fusion.patch", pristine_dir=str(out / ".pristine"))
    assert arts.patch is not None
    assert arts.repo_root == str(repo.resolve())
    assert arts.to_dict()["repo_root"] == str(repo.resolve())


def test_snapshot_returns_empty_when_main_source_fails(tmp_path, monkeypatch):
    """#8: if the MAIN source snapshot fails, return "" so export does not treat the edited source as a brand-new file."""
    from kernelforge.workflows.forge_fusion import pipeline as cli

    repo, src, out = _nongit_pkg(tmp_path)

    real_copy = cli.shutil.copy2

    def flaky_copy(s, d, *a, **k):
        if str(s) == str(src):
            raise OSError("disk full")
        return real_copy(s, d, *a, **k)

    monkeypatch.setattr(cli.shutil, "copy2", flaky_copy)
    assert cli._snapshot_fusion_source(str(repo), str(src), out) == ""


def test_export_empty_repo_root(tmp_path):
    arts = export_artifacts("", FusionFiles("/src.py"), tmp_path / "out" / "fusion.patch")
    assert isinstance(arts, FusionArtifacts)
    assert arts.patch is None and arts.changes == []


def _nongit_pkg(tmp_path):
    """A non-git 'pip install' style framework dir + a pristine snapshot of its src."""
    repo = tmp_path / "vllm_pkg"
    (repo / "models").mkdir(parents=True)
    src = repo / "models" / "qwen3.py"
    pristine_text = "def forward(x):\n    return x\n"
    src.write_text(pristine_text, encoding="utf-8")
    pristine = tmp_path / "out" / ".pristine" / "models"
    pristine.mkdir(parents=True)
    (pristine / "qwen3.py").write_text(pristine_text, encoding="utf-8")
    return repo, src, tmp_path / "out"


def test_export_nongit_emits_new_author_module(tmp_path):
    """An author-created fused module (no pristine snapshot) IS emitted as a new file."""
    repo, src, out = _nongit_pkg(tmp_path)
    new_mod = repo / "models" / "qwen3_fused_kernel.py"
    new_mod.write_text("def fused(): return 1\n", encoding="utf-8")  # no snapshot => new
    arts = export_artifacts(str(repo), FusionFiles(str(src)), out / "fusion.patch", pristine_dir=str(out / ".pristine"))
    assert any(c["path"] == "models/qwen3_fused_kernel.py" for c in arts.changes)
    assert "b/models/qwen3_fused_kernel.py" in (out / "fusion.patch").read_text()


def test_restore_nongit_reverts_from_snapshot(tmp_path):
    """Non-git restore rewrites the live source back to the pristine snapshot."""
    repo, src, out = _nongit_pkg(tmp_path)
    src.write_text("EDITED = True\n", encoding="utf-8")
    arts = FusionArtifacts()
    arts.patch = str(out / "fusion.patch")
    arts.changes = [{"path": "models/qwen3.py", "kind": "framework_wiring_edit"}]
    restore_exported_changes(str(repo), arts, pristine_dir=str(out / ".pristine"))
    assert src.read_text() == "def forward(x):\n    return x\n"


def test_export_no_scoped_paths(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    _init_repo(repo)
    # source_file empty and no fused-marked untracked files -> nothing scoped.
    arts = export_artifacts(str(repo), FusionFiles(""), tmp_path / "out" / "fusion.patch")
    assert arts.patch is None and arts.changes == []


def test_export_handles_subprocess_error(tmp_path, monkeypatch):
    repo = tmp_path / "r"
    repo.mkdir()
    _init_repo(repo)

    def boom(*a, **k):
        raise OSError("git gone")

    monkeypatch.setattr(emit, "_fusion_scoped_paths", boom)
    arts = export_artifacts(str(repo), FusionFiles("/src.py"), tmp_path / "out" / "fusion.patch")
    assert arts.patch is None and arts.changes == []


def test_restore_removes_untracked_and_prunes_dirs(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    _init_repo(repo)
    sub = repo / "a" / "b"
    sub.mkdir(parents=True)
    f = sub / "foo_fused.py"
    f.write_text("# kernel\n")
    arts = FusionArtifacts(changes=[{"path": "a/b/foo_fused.py"}], patch="/tmp/x.patch")
    restore_exported_changes(str(repo), arts)
    assert not f.exists()
    # empty parent dirs pruned back toward repo root
    assert not (repo / "a").exists()


def test_export_git_scopes_untracked_modules_to_this_recipe(tmp_path):
    """Same scoping on the git route: only this recipe's untracked module is added."""
    repo = tmp_path / "r"
    (repo / "models").mkdir(parents=True)
    src = repo / "models" / "qwen3.py"
    src.write_text("def forward(x):\n    return x\n", encoding="utf-8")
    _init_repo(repo)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=a@b.c", "-c", "user.name=t", "commit", "-qm", "src"],
        check=True,
        capture_output=True,
        text=True,
    )
    (repo / "models" / "qwen3_fused_recipe_one.py").write_text("one\n", encoding="utf-8")
    mine = repo / "models" / "qwen3_fused_recipe_two.py"
    mine.write_text("two\n", encoding="utf-8")
    src.write_text("FUSED_TWO = 1\ndef forward(x):\n    return x\n", encoding="utf-8")

    arts = export_artifacts(str(repo), FusionFiles(str(src), fused_module=str(mine)), tmp_path / "out" / "fusion.patch")

    paths = {c["path"] for c in arts.changes}
    assert "models/qwen3_fused_recipe_two.py" in paths
    assert "models/qwen3_fused_recipe_one.py" not in paths
