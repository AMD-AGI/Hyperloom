# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit coverage for non-diff tuned-artifact integration: ``_resolve_artifact_specs`` sandbox validation, and
installing an artifact through the attempt's change window and taking it back."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from hyperloom.orchestrator.actions.executors.patching import _patch_artifacts as patch_artifacts
from hyperloom.orchestrator.actions.executors.integrate._integrate_apply import _install_artifacts
from hyperloom.orchestrator.delivery import change
from hyperloom.orchestrator.delivery.change import ChangeWindow, open_window
from hyperloom.orchestrator.delivery import ledger
from hyperloom.orchestrator.loop.sub_agent_runner import RunnerContext
from hyperloom.orchestrator.state.task_registry import Task


def _make_workspace(tmp_path: Path) -> Path:
    """A specialist workspace whose ``worktree`` holds an authored artifact."""
    ws = tmp_path / "workspace"
    (ws / "worktree").mkdir(parents=True)
    return ws


def _make_ctx(task_id: str, params: dict) -> RunnerContext:
    task = Task(
        task_id=task_id,
        kind="integrate_patch",
        state="queued",
        params=params,
        idempotency_key=task_id,
        requires_lanes=tuple(),
    )
    return RunnerContext(task=task, lease=None, extra={})


# ---- _resolve_artifact_specs: sandbox validation ----
def test_resolve_artifact_specs_valid(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path)
    src = ws / "worktree" / "tuned.json"
    src.write_text('{"x": 1}', encoding="utf-8")

    fw = tmp_path / "framework"
    (fw / "vllm" / "configs").mkdir(parents=True)
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(fw)])

    specs, errors = patch_artifacts._resolve_artifact_specs(
        specialist_workspace=ws,
        explicit_artifacts=[
            {
                "source": "tuned.json",
                "target": "vllm/configs/tuned.json",
                "kind": "config_json",
                "description": "tuned GEMM config",
            }
        ],
        done_payload=None,
    )

    assert errors == []
    assert len(specs) == 1
    spec = specs[0]
    assert spec.source == src.resolve()
    assert spec.target == (fw / "vllm" / "configs" / "tuned.json").resolve()
    assert spec.rel_target == "vllm/configs/tuned.json"
    assert spec.root == fw.resolve()
    assert spec.kind == "config_json"
    assert spec.description == "tuned GEMM config"


def test_resolve_artifact_specs_reads_done_payload(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path)
    (ws / "worktree" / "a.json").write_text("{}", encoding="utf-8")
    fw = tmp_path / "framework"
    (fw / "vllm").mkdir(parents=True)
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(fw)])

    specs, errors = patch_artifacts._resolve_artifact_specs(
        specialist_workspace=ws,
        explicit_artifacts=None,
        done_payload={"artifacts_written": [{"source": "a.json", "target": "vllm/a.json"}]},
    )
    assert errors == []
    assert len(specs) == 1


def test_resolve_artifact_specs_source_not_found(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path)
    fw = tmp_path / "framework"
    fw.mkdir()
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(fw)])

    specs, errors = patch_artifacts._resolve_artifact_specs(
        specialist_workspace=ws,
        explicit_artifacts=[{"source": "missing.json", "target": "x.json"}],
        done_payload=None,
    )
    assert specs == []
    assert errors == [{"artifact": "missing.json", "error": "source_not_found"}]


def test_resolve_artifact_specs_source_outside_workspace(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    fw = tmp_path / "framework"
    fw.mkdir()
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(fw)])

    specs, errors = patch_artifacts._resolve_artifact_specs(
        specialist_workspace=ws,
        explicit_artifacts=[{"source": str(outside), "target": "x.json"}],
        done_payload=None,
    )
    assert specs == []
    assert errors == [{"artifact": str(outside), "error": "source_outside_workspace"}]


def test_resolve_artifact_specs_target_escapes_root(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path)
    (ws / "worktree" / "a.json").write_text("{}", encoding="utf-8")
    fw = tmp_path / "framework"
    fw.mkdir()
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(fw)])

    specs, errors = patch_artifacts._resolve_artifact_specs(
        specialist_workspace=ws,
        explicit_artifacts=[{"source": "a.json", "target": "../escape.json"}],
        done_payload=None,
    )
    assert specs == []
    assert errors == [{"artifact": "../escape.json", "error": "target_unresolved_or_escapes_root"}]


def test_resolve_artifact_specs_missing_source_or_target(tmp_path, monkeypatch):
    ws = _make_workspace(tmp_path)
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(tmp_path)])

    specs, errors = patch_artifacts._resolve_artifact_specs(
        specialist_workspace=ws,
        explicit_artifacts=[{"source": "a.json"}],
        done_payload=None,
    )
    assert specs == []
    assert len(errors) == 1
    assert errors[0]["error"] == "missing_source_or_target"


# ---- installing through the change window, and taking it back ----
def _spec(source: Path, target: Path, rel: str) -> patch_artifacts._ArtifactSpec:
    resolved = target.resolve()
    root = Path(str(resolved)[: -len(rel)]) if rel and str(resolved).endswith(rel) else resolved.parent
    return patch_artifacts._ArtifactSpec(source=source.resolve(), target=resolved, rel_target=rel, root=root)


def _window(tmp_path: Path) -> ChangeWindow:
    return open_window(tmp_path / "session", "integrate_patch", "t")


def test_install_then_undo_restores_a_clobbered_target(tmp_path):
    src = tmp_path / "src.json"
    src.write_text("NEW", encoding="utf-8")
    target = tmp_path / "fw" / "cfg.json"
    target.parent.mkdir(parents=True)
    target.write_text("ORIGINAL", encoding="utf-8")
    window = _window(tmp_path)

    applied, errors = _install_artifacts(window, [_spec(src, target, "fw/cfg.json")])

    assert errors == []
    assert [(row["rel_target"], row["existed"], row["source"]) for row in applied] == [
        ("fw/cfg.json", True, str(src.resolve()))
    ]
    assert Path(applied[0]["backup"]).read_text(encoding="utf-8") == "ORIGINAL"
    assert target.read_text(encoding="utf-8") == "NEW"

    assert window.undo().restored == (str(target.resolve()),)
    assert target.read_text(encoding="utf-8") == "ORIGINAL"


def test_install_then_undo_deletes_a_created_target(tmp_path):
    src = tmp_path / "src.json"
    src.write_text("NEW", encoding="utf-8")
    target = tmp_path / "fw" / "configs" / "new_cfg.json"
    (tmp_path / "fw").mkdir()
    window = _window(tmp_path)

    applied, errors = _install_artifacts(window, [_spec(src, target, "fw/configs/new_cfg.json")])

    assert errors == []
    assert (applied[0]["existed"], applied[0]["backup"]) == (False, None)
    assert target.read_text(encoding="utf-8") == "NEW"

    window.undo()
    assert not target.parent.exists()


def test_a_target_installed_twice_goes_back_to_what_it_held_first_however_often_it_is_undone(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text("B", encoding="utf-8")
    second.write_text("C", encoding="utf-8")
    target = tmp_path / "fw" / "cfg.json"
    target.parent.mkdir()
    target.write_text("A", encoding="utf-8")
    window = _window(tmp_path)

    applied, errors = _install_artifacts(
        window, [_spec(first, target, "fw/cfg.json"), _spec(second, target, "fw/cfg.json")]
    )

    assert errors == []
    assert target.read_text(encoding="utf-8") == "C"
    assert [Path(row["backup"]).read_text(encoding="utf-8") for row in applied] == ["A", "A"]

    window.undo()
    assert target.read_text(encoding="utf-8") == "A"
    window.undo()
    assert target.read_text(encoding="utf-8") == "A"


def test_an_install_that_cannot_be_recorded_leaves_the_target_as_it_was(tmp_path, monkeypatch):
    source = tmp_path / "new.json"
    source.write_text("B", encoding="utf-8")
    other = tmp_path / "other.json"
    other.write_text("D", encoding="utf-8")
    target = tmp_path / "target.json"
    target.write_text("A", encoding="utf-8")
    window = _window(tmp_path)

    def full(_directory, _writes):
        raise OSError("no space left on device")

    monkeypatch.setattr(change, "record_writes", full)
    applied, errors = _install_artifacts(
        window, [_spec(source, target, "target.json"), _spec(other, tmp_path / "second.json", "second.json")]
    )

    assert applied == []
    assert [row["artifact"] for row in errors] == ["target.json", "second.json"]
    assert "no space left" in errors[0]["error"]
    assert target.read_text(encoding="utf-8") == "A"
    assert not (tmp_path / "second.json").exists()


@pytest.mark.parametrize("predates", [False, True], ids=["created by the patch", "predates the attempt"])
def test_an_artifact_over_a_file_the_attempts_patch_wrote_goes_back_to_what_the_attempt_found(tmp_path, predates):
    """The artifact's target is a file a patch of the same attempt wrote first. What the attempt found there, a file
    or nothing, is what an undo leaves: not the patch's content."""
    repo = _git_repo(tmp_path / "fw")
    target = repo / "X.json"
    if predates:
        target.write_text("ORIGINAL\n", encoding="utf-8")
    source = tmp_path / "tuned.json"
    source.write_text("ARTIFACT", encoding="utf-8")
    old = "-ORIGINAL\n" if predates else ""
    header = "--- a/X.json\n" if predates else "--- /dev/null\n"
    hunk = "@@ -1 +1 @@\n" if predates else "@@ -0,0 +1 @@\n"
    patch = (
        f"{header}+++ b/X.json\n{hunk}{old}+PATCH\n"
        "--- a/src.py\n+++ b/src.py\n@@ -1,2 +1,2 @@\n def f():\n-    return 1\n+    return 2\n"
    )
    window = _window(tmp_path)
    window.land(repo, patch, "001.patch")
    assert target.read_text(encoding="utf-8") == "PATCH\n"

    applied, errors = _install_artifacts(window, [_spec(source, target, "X.json")])

    assert errors == []
    assert applied[0]["existed"] is predates
    assert target.read_text(encoding="utf-8") == "ARTIFACT"

    window.undo()
    assert (target.read_text(encoding="utf-8") if predates else target.exists()) == (
        "ORIGINAL\n" if predates else False
    )
    assert (repo / "src.py").read_text(encoding="utf-8") == "def f():\n    return 1\n"


def _git_repo(path: Path) -> Path:
    """A one-commit git tree holding ``src.py`` at ``return 1``."""
    path.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        GIT_AUTHOR_NAME="T",
        GIT_AUTHOR_EMAIL="t@t.local",
        GIT_COMMITTER_NAME="T",
        GIT_COMMITTER_EMAIL="t@t.local",
    )
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True, env=env)
    (path / "src.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(path), "commit", "-m", "init"], check=True, capture_output=True, env=env)
    return path


@pytest.mark.parametrize("existed", [False, True])
def test_restore_never_follows_a_replaced_target_symlink(tmp_path, existed):
    unrelated = tmp_path / "unrelated"
    unrelated.write_text("DO NOT TOUCH")
    target = tmp_path / "candidate"
    try:
        target.symlink_to(unrelated)
    except OSError:
        pytest.skip("file symlinks unavailable")
    backup = tmp_path / "original.bak"
    backup.write_text("ORIGINAL")
    record = {
        "target": str(target),
        "existed": existed,
        "backup": str(backup) if existed else None,
        "pre_image_sha256": ledger.file_digest(backup) if existed else "",
    }
    restored, errors = ledger.restore_records([record])
    assert unrelated.read_text() == "DO NOT TOUCH"
    if existed:
        assert errors
        assert restored == []
    else:
        assert not errors
        assert restored == [str(target)]
        assert not target.is_symlink()


# ---- _resolve_artifact_target: absolute-within-root (Option A) ------------
def test_resolve_artifact_target_absolute_outside_roots_rejected(tmp_path, monkeypatch):
    """An absolute target OUTSIDE every framework root must stay rejected."""
    fw = tmp_path / "aiter"
    (fw / "configs").mkdir(parents=True)
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(fw)])
    assert patch_artifacts._resolve_artifact_target("/etc/passwd") is None


def test_resolve_artifact_target_pip_root_does_not_double_the_package_name(tmp_path, monkeypatch):
    """A package-prefixed target must land beside the package, not under it.

    A pip-installed root IS the package dir, so joining ``vllm/...`` onto it
    yields ``.../vllm/vllm/...``. Nothing downstream catches that: the install
    site mkdirs the parent and copies, so the write reports success while the
    runtime never reads the path.
    """
    pkg = tmp_path / "dist-packages" / "vllm"
    (pkg / "model_executor" / "configs").mkdir(parents=True)
    (pkg / "__init__.py").touch()
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(pkg)])

    out = patch_artifacts._resolve_artifact_target("vllm/model_executor/configs/E=8.json")
    assert out is not None
    target, rel, root = out
    assert target == (pkg / "model_executor" / "configs" / "E=8.json").resolve()
    assert rel == "model_executor/configs/E=8.json"
    assert root == pkg.resolve()


def test_resolve_artifact_target_pip_root_still_joins_a_bare_target_directly(tmp_path, monkeypatch):
    """A target that does not repeat the package name keeps the direct join."""
    pkg = tmp_path / "dist-packages" / "vllm"
    (pkg / "model_executor" / "configs").mkdir(parents=True)
    (pkg / "__init__.py").touch()
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(pkg)])

    out = patch_artifacts._resolve_artifact_target("model_executor/configs/E=8.json")
    assert out is not None
    assert out[0] == (pkg / "model_executor" / "configs" / "E=8.json").resolve()


def test_resolve_artifact_target_checkout_root_is_unaffected(tmp_path, monkeypatch):
    """A checkout has no ``__init__.py`` at its root, so only the direct join applies."""
    checkout = tmp_path / "sgl-workspace" / "vllm"
    (checkout / "vllm" / "configs").mkdir(parents=True)
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(checkout)])

    out = patch_artifacts._resolve_artifact_target("vllm/configs/E=8.json")
    assert out is not None
    assert out[0] == (checkout / "vllm" / "configs" / "E=8.json").resolve()


def test_resolve_artifact_target_absolute_with_dotdot_rejected(tmp_path, monkeypatch):
    """An absolute target containing ``..`` is rejected even if it would
    normalise inside a root."""
    fw = tmp_path / "aiter"
    (fw / "configs").mkdir(parents=True)
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(fw)])
    assert patch_artifacts._resolve_artifact_target(str(fw / "configs" / ".." / ".." / "x.csv")) is None


def test_resolve_artifact_specs_absolute_target_records_relative_rel_target(tmp_path, monkeypatch):
    """An absolute target inside a framework root must be recorded with a
    FRAMEWORK-RELATIVE ``rel_target`` so the KEEP source-snapshot (which treats
    rel_target as framework-relative via ``snapshot_source_layer``) captures the
    installed artifact."""
    fw = tmp_path / "aiter"
    (fw / "configs" / "model_configs").mkdir(parents=True)
    ws = tmp_path / "ws"
    (ws / "worktree" / "artifacts").mkdir(parents=True)
    (ws / "worktree" / "artifacts" / "tuned.csv").write_text("x", encoding="utf-8")
    monkeypatch.setattr(patch_artifacts, "resolve_kernel_search_roots", lambda: [str(fw)])
    abs_target = str(fw / "configs" / "model_configs" / "tuned.csv")
    specs, errors = patch_artifacts._resolve_artifact_specs(
        specialist_workspace=ws,
        explicit_artifacts=[{"source": "artifacts/tuned.csv", "target": abs_target, "kind": "k"}],
        done_payload=None,
    )
    assert errors == [], errors
    assert len(specs) == 1
    assert specs[0].target == (fw / "configs" / "model_configs" / "tuned.csv").resolve()
    assert specs[0].rel_target == "configs/model_configs/tuned.csv"
    assert specs[0].root == fw.resolve()
