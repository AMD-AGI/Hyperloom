# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The write boundary is enforced at the two places the apply stage actually calls it.

Driving ``_resolve_apply_root`` and ``_unusable_artifact_refusal`` rather than the helpers
they call: a test that calls ``framework_root_refused_by_boundary`` itself passes whether
or not the apply stage is wired to it, which is how an unwired checkpoint can look covered.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from hyperloom.inference_optimizer.write_scope import READABLE_ENV, WRITABLE_ENV, encode_paths
from hyperloom.orchestrator.actions.executors._integrate_attempt import IntegrateAttempt
from hyperloom.orchestrator.actions.executors.integrate._integrate_apply import (
    ApplyStageMixin,
    _unusable_artifact_refusal,
)


class _Stage(ApplyStageMixin):
    """The apply stage with only what ``_resolve_apply_root`` reaches for."""

    def __init__(self, session_dir: Path) -> None:
        self.session_dir = session_dir


@dataclass
class _Specs:
    target: Path


@dataclass
class _Deliverable:
    """Only the two fields ``_unusable_artifact_refusal`` reads."""

    artifact_specs: list[_Specs]
    artifact_runtime_errors: list[str]


def _patch_file(tmp_path: Path, name: str, target: str) -> Path:
    patch = tmp_path / name
    patch.write_text(
        f"diff --git a/{target} b/{target}\n--- a/{target}\n+++ b/{target}\n@@ -1 +1 @@\n-old\n+new\n",
        encoding="utf-8",
    )
    return patch


@dataclass
class _Runtime:
    source_root: str
    venv_root: str = ""


@dataclass
class _Provisioned:
    """Enough of a provision result for ``attempt.runtime_source_root`` to name a tree."""

    runtime: _Runtime
    ok: bool = True


def _resolve(root: Path, patch: Path, session_dir: Path) -> tuple[Path | None, dict | None]:
    """``_resolve_apply_root`` for an acquired runtime tree, the branch that settles a root directly.

    That branch skips patch-root resolution entirely, so it is the one where a checkpoint
    living inside the resolver would never run.
    """
    attempt = IntegrateAttempt(
        task_id="t", specialist_task_id="spec", provision_result=_Provisioned(_Runtime(str(root)))
    )
    return asyncio.run(_Stage(session_dir)._resolve_apply_root(attempt, {}, [patch]))


def test_the_apply_stage_refuses_a_patch_whose_target_is_outside_the_boundary(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)
    # The acquired runtime tree itself sits outside the boundary, which is the shape the
    # runtime_source_root branch used to settle without ever consulting the boundary.
    runtime_root = tmp_path / "acquired-runtime"
    runtime_root.mkdir()
    (runtime_root / "outside.py").write_text("old\n", encoding="utf-8")

    root, refusal = _resolve(runtime_root, _patch_file(tmp_path, "p.patch", "outside.py"), tmp_path)

    assert root is None
    assert refusal is not None
    assert refusal["error_class"] == "patch_refused_by_write_boundary"
    assert str(runtime_root / "outside.py") in refusal["error"][0]


def test_a_boundary_refusal_is_not_reported_as_an_unresolved_root(tmp_path, monkeypatch):
    """Reporting it as ``framework_root_unresolved`` would send the specialist off to author
    against a different tree, which the boundary refuses just as flatly."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)
    runtime_root = tmp_path / "acquired-runtime"
    runtime_root.mkdir()

    _, refusal = _resolve(runtime_root, _patch_file(tmp_path, "p.patch", "outside.py"), tmp_path)

    assert refusal["error_class"] != "framework_root_unresolved"
    assert "write boundary" in refusal["advisory"]


def test_the_apply_stage_admits_a_patch_whose_target_is_inside_the_boundary(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "inside.py").write_text("old\n", encoding="utf-8")
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)

    root, refusal = _resolve(allowed, _patch_file(tmp_path, "p.patch", "inside.py"), tmp_path)

    assert refusal is None
    assert root == allowed


def test_the_apply_stage_admits_any_patch_when_no_boundary_is_declared(tmp_path, monkeypatch):
    monkeypatch.delenv(WRITABLE_ENV, raising=False)
    monkeypatch.delenv(READABLE_ENV, raising=False)
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    (runtime_root / "anywhere.py").write_text("old\n", encoding="utf-8")

    root, refusal = _resolve(runtime_root, _patch_file(tmp_path, "p.patch", "anywhere.py"), tmp_path)

    assert refusal is None
    assert root == runtime_root


def test_an_unreadable_patch_is_refused_rather_than_checked_against_what_loaded(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)

    root, refusal = _resolve(allowed, tmp_path / "never-written.patch", tmp_path)

    assert root is None
    assert refusal["error_class"] == "patch_refused_by_write_boundary"


def test_the_apply_stage_refuses_an_artifact_that_lands_outside_the_boundary(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)
    outside = tmp_path / "elsewhere" / "tuned.json"
    deliverable = _Deliverable(artifact_specs=[_Specs(target=outside)], artifact_runtime_errors=[])

    refusal = _unusable_artifact_refusal(IntegrateAttempt(task_id="t", specialist_task_id="spec"), deliverable)

    assert refusal is not None
    assert refusal["error_class"] == "artifact_refused_by_write_boundary"
    assert refusal["artifact_errors"] == [str(outside)]


def test_an_artifact_inside_the_boundary_is_admitted(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)
    deliverable = _Deliverable(artifact_specs=[_Specs(target=allowed / "tuned.json")], artifact_runtime_errors=[])

    assert _unusable_artifact_refusal(IntegrateAttempt(task_id="t", specialist_task_id="spec"), deliverable) is None


def test_a_runtime_unready_artifact_still_outranks_the_boundary_refusal(tmp_path, monkeypatch):
    """The older check names a problem with the artifact's contents, which no choice of
    destination fixes, so it has to be the one reported."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)
    deliverable = _Deliverable(
        artifact_specs=[_Specs(target=tmp_path / "elsewhere" / "tuned.json")],
        artifact_runtime_errors=["placeholder rows"],
    )

    refusal = _unusable_artifact_refusal(IntegrateAttempt(task_id="t", specialist_task_id="spec"), deliverable)

    assert refusal["error_class"] == "artifact_not_runtime_ready"


# --- the boundary must resolve a patch target the way the apply resolves it ------------


def _patch_naming(tmp_path: Path, name: str, target: str) -> Path:
    """A diff whose headers spell the target exactly as ``target``, with no a/ b/ prefix."""
    patch = tmp_path / name
    patch.write_text(
        f"diff --git a/{target} b/{target}\n--- {target}\n+++ {target}\n@@ -1 +1 @@\n-x = 1\n+x = 2\n",
        encoding="utf-8",
    )
    return patch


def test_a_target_spelled_relative_to_the_run_dir_is_not_the_boundarys_to_refuse(tmp_path, monkeypatch):
    """Seen live: a specialist spelled the target `ws/optimization/model_run_opt.py` against a
    root already ending in `ws/optimization`, and the boundary refused
    `.../ws/optimization/ws/optimization/...`. The pre-existing missing-target check rejects
    that spelling anyway, on main as much as here, so the boundary must not be what reports
    it -- a refusal naming the boundary tells the specialist to move the file, when the real
    advice is to fix the path."""
    root = tmp_path / "ws" / "optimization"
    root.mkdir(parents=True)
    module = root / "model_run_opt.py"
    module.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([module]))
    monkeypatch.delenv(READABLE_ENV, raising=False)
    patch = _patch_naming(tmp_path, "deep.patch", "ws/optimization/model_run_opt.py")

    _, refusal = _resolve(root, patch, tmp_path)

    assert refusal["error_class"] == "patch_target_missing"


def test_a_target_the_apply_writes_outside_the_boundary_is_refused(tmp_path, monkeypatch):
    """The same mismatch in the dangerous direction, and the one the boundary alone can catch.

    Both `root/opt/sub/x.py` and `root/sub/x.py` exist, so the missing-target check passes on
    the unstripped spelling and `_commit_strip_level` prefers -p1 on the tie -- the apply
    writes `root/sub/x.py`, outside the declared `opt/`. Reading the target at a fixed level
    permitted it."""
    root = tmp_path / "tree"
    (root / "opt" / "sub").mkdir(parents=True)
    (root / "sub").mkdir()
    (root / "opt" / "sub" / "x.py").write_text("x = 1\n", encoding="utf-8")
    (root / "sub" / "x.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([root / "opt"]))
    monkeypatch.delenv(READABLE_ENV, raising=False)
    patch = _patch_naming(tmp_path, "escape.patch", "opt/sub/x.py")

    _, refusal = _resolve(root, patch, tmp_path)

    assert refusal is not None
    assert refusal["error_class"] == "patch_refused_by_write_boundary"
    assert str(root / "sub" / "x.py") in refusal["error"][0]


def test_a_patch_declaring_no_resolvable_target_is_refused_under_a_boundary(tmp_path, monkeypatch):
    """No targets means no destinations to check, which would otherwise read as nothing to refuse."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)
    patch = tmp_path / "empty.patch"
    patch.write_text("not a diff at all\n", encoding="utf-8")

    _, refusal = _resolve(allowed, patch, tmp_path)

    assert refusal is not None
    assert refusal["error_class"] == "patch_refused_by_write_boundary"
