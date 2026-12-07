# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The declared write boundary, enforced at both kernel-patch apply shapes: whole-file and snapshot."""

from __future__ import annotations

from hyperloom.inference_optimizer.write_scope import READABLE_ENV, WRITABLE_ENV, encode_paths
from hyperloom.orchestrator.kernel import apply_kernel_patch as akp

_BODY = "import torch\n\n\ndef fused_moe(x):\n    return x\n"


def test_whole_file_mode_refused_outside_boundary(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)

    target = tmp_path / "outside" / "fused_moe.py"
    target.parent.mkdir(parents=True)
    target.write_text(f"# PRISTINE\n{_BODY}", encoding="utf-8")
    patch = tmp_path / "patch.py"
    patch.write_text(f"# PATCHED\n{_BODY}", encoding="utf-8")

    result = akp.apply_kernel_patch(
        akp.KernelPatchRequest(
            patch_path=patch,
            target_file=target,
            backup_root=tmp_path / "backup",
            kernel_id="k-whole-outside",
            skip_rebuild=True,
        )
    )

    assert result["status"] == "failed"
    assert result["error_class"] == "write_boundary"
    assert target.read_text(encoding="utf-8") == f"# PRISTINE\n{_BODY}"


def test_snapshot_write_target_outside_boundary_is_refused(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)

    repo_root = tmp_path / "repo"
    target = repo_root / "kernel.py"
    target.parent.mkdir(parents=True)
    target.write_text("VALUE = 1\n", encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "kernel.py").write_text("VALUE = 2\n", encoding="utf-8")
    patch = tmp_path / "forge.patch"
    patch.write_text(
        "diff --git a/kernel.py b/kernel.py\n--- a/kernel.py\n+++ b/kernel.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n",
        encoding="utf-8",
    )

    result = akp.apply_kernel_patch(
        akp.KernelPatchRequest(
            patch_path=patch,
            target_file=target,
            backup_root=tmp_path / "backups",
            snapshot_dir=snapshot,
            repo_root=repo_root,
            kernel_id="k-snapshot-outside",
        )
    )

    assert result["status"] == "failed"
    assert result["error_class"] == "write_boundary"
    assert target.read_text(encoding="utf-8") == "VALUE = 1\n"


def test_snapshot_delete_target_outside_boundary_is_refused(tmp_path, monkeypatch):
    """Defect-2 regression: a DELETE descriptor has no file in ``snapshot_dir`` to mirror.

    Walking ``snapshot_dir`` with ``rglob`` finds nothing for a DELETE and silently
    permits it; checking the manifest descriptors directly does not.
    """
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)

    repo_root = tmp_path / "repo"
    dead = repo_root / "dead.py"
    dead.parent.mkdir(parents=True)
    dead.write_text("old\nline\n", encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()  # empty: a DELETE mirrors no content here
    patch = tmp_path / "forge.patch"
    patch.write_text(
        "diff --git a/dead.py b/dead.py\n"
        "deleted file mode 100644\n"
        "--- a/dead.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-old\n"
        "-line\n",
        encoding="utf-8",
    )

    result = akp.apply_kernel_patch(
        akp.KernelPatchRequest(
            patch_path=patch,
            target_file=dead,
            backup_root=tmp_path / "backups",
            snapshot_dir=snapshot,
            repo_root=repo_root,
            kernel_id="k-snapshot-delete-outside",
        )
    )

    assert result["status"] == "failed"
    assert result["error_class"] == "write_boundary"
    assert dead.exists()


def test_no_boundary_declared_whole_file_mode_is_not_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(WRITABLE_ENV, raising=False)
    monkeypatch.delenv(READABLE_ENV, raising=False)

    target = tmp_path / "fused_moe.py"
    target.write_text(f"# PRISTINE\n{_BODY}", encoding="utf-8")
    patch = tmp_path / "patch.py"
    patch.write_text(f"# PATCHED\n{_BODY}", encoding="utf-8")

    result = akp.apply_kernel_patch(
        akp.KernelPatchRequest(
            patch_path=patch,
            target_file=target,
            backup_root=tmp_path / "backup",
            kernel_id="k-no-boundary-whole",
            skip_rebuild=True,
        )
    )

    assert result["status"] == "ok"
    assert target.read_text(encoding="utf-8") == f"# PATCHED\n{_BODY}"


def test_no_boundary_declared_snapshot_mode_is_not_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(WRITABLE_ENV, raising=False)
    monkeypatch.delenv(READABLE_ENV, raising=False)

    repo_root = tmp_path / "repo"
    target = repo_root / "kernel.py"
    target.parent.mkdir(parents=True)
    target.write_text("VALUE = 1\n", encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "kernel.py").write_text("VALUE = 2\n", encoding="utf-8")
    patch = tmp_path / "forge.patch"
    patch.write_text(
        "diff --git a/kernel.py b/kernel.py\n--- a/kernel.py\n+++ b/kernel.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n",
        encoding="utf-8",
    )

    result = akp.apply_kernel_patch(
        akp.KernelPatchRequest(
            patch_path=patch,
            target_file=target,
            backup_root=tmp_path / "backups",
            snapshot_dir=snapshot,
            repo_root=repo_root,
            kernel_id="k-no-boundary-snapshot",
        )
    )

    assert result["status"] == "ok"
    assert target.read_text(encoding="utf-8") == "VALUE = 2\n"


def test_a_snapshot_without_a_declared_repo_is_checked_against_the_root_the_apply_uses(tmp_path, monkeypatch):
    """A fusion snapshot names no repo and lets ``_snapshot_plan`` derive one from the target.

    Refusing every such request outright would be safe and useless: it would disable that
    route for every bounded session. The check derives the same root instead, so a target
    inside the boundary is admitted and the apply goes ahead.
    """
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)

    target = allowed / "kernel.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "kernel.py").write_text("VALUE = 2\n", encoding="utf-8")
    patch = tmp_path / "forge.patch"
    patch.write_text(
        "diff --git a/kernel.py b/kernel.py\n--- a/kernel.py\n+++ b/kernel.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n",
        encoding="utf-8",
    )

    result = akp.apply_kernel_patch(
        akp.KernelPatchRequest(
            patch_path=patch,
            target_file=target,
            backup_root=tmp_path / "backups",
            snapshot_dir=snapshot,
            kernel_id="k-snapshot-no-repo",
            skip_rebuild=True,
        )
    )

    assert result.get("error_class") != "write_boundary", result
