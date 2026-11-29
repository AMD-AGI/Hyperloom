# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The warm replay's code overlays, landed through one change window, and the revert of its kernel half."""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from hyperloom_common.patch_apply import Refusal, named_files

from ....delivery.change import ChangeWindow, Present, Unsettled, Written, open_window
from ....delivery.checkout import Checkout, checkout_of, dirty_paths, read_blob
from ..patching.patch_conflict_merge import STRATEGY_THREE_WAY, MergeRefused, merge_onto

log = logging.getLogger(__name__)

#: The key of ``warm_replay_pending`` that names the change window the overlays were landed through. It is saved
#: before the first write, so whoever settles the replay, in this process or the next, finds every file it wrote.
RECIPE_WINDOW_KEY = "recipe_window"

_OWNER = "replay_warm_recipe"
_NOTHING_TO_UNDO: dict[str, Any] = {"ok": True, "errors": []}


class _OverlayText(NamedTuple):
    content: str
    reason: str


@dataclass(frozen=True)
class _OverlayTree:
    """Where an overlay lands: the top of the checkout that tracks its recorded root, which a git diff's paths are
    relative to, or the root itself when no checkout does."""

    path: Path
    checkout: Checkout | None


class _NotLanded(Exception):
    """An overlay the tree took by no rung; the message is what the last one said."""


def window_rollback(window: ChangeWindow) -> dict[str, Any]:
    """Undo ``window``, reported the way every restore of a replay half is."""
    outcome = window.undo()
    if isinstance(outcome, Unsettled):
        log.warning("warm replay: the recipe overlays could not be taken back: %s", outcome.errors)
        return {"ok": False, "errors": [f"recipe:{error}" for error in outcome.errors]}
    return {"ok": True, "errors": [], "restored": list(outcome.restored)}


def _refused_warm_replay(patches: list[Any], failure: str) -> dict[str, Any]:
    return {
        "required": True,
        "status": "failed",
        "patches": [],
        "applied": [],
        "failed_ref": str((patches[0] or {}).get("patch_file") or ""),
        "failure": failure,
        "rolled_back": True,
        "rollback": dict(_NOTHING_TO_UNDO),
    }


def _overlay_trees(roots: list[str]) -> dict[str, _OverlayTree]:
    """The tree of each recorded root that is there. Two roots inside one checkout are one tree."""
    trees: dict[str, _OverlayTree] = {}
    for root in dict.fromkeys(root for root in roots if root and Path(root).is_dir()):
        checkout = checkout_of(root)
        trees[root] = _OverlayTree(checkout.top if checkout else Path(root), checkout and replace(checkout, below=""))
    return trees


def _warm_patch_text(patch: Mapping[str, Any]) -> _OverlayText:
    content = str(patch.get("patch_content") or "")
    patch_ref = str(patch.get("patch_ref") or "")
    patch_file = str(patch.get("patch_file") or "")
    if content:
        return _OverlayText(content, "")
    if not patch_ref:
        log.warning("baseline_executor: patch entry has no content/ref, skipping: %s", patch_file)
        return _OverlayText("", "missing_artifact")
    try:
        return _OverlayText(Path(patch_ref).read_text(encoding="utf-8", errors="replace"), "")
    except FileNotFoundError:
        log.warning("baseline_executor: patch_ref not found: %s", patch_ref)
        return _OverlayText("", "missing_artifact")
    except OSError as exc:
        log.warning("baseline_executor: cannot read patch_ref %s: %s", patch_ref, exc)
        return _OverlayText("", "artifact_read_failed")


def _unusable_patch_reason(content: str, patch_file: str) -> str:
    from ....specialists.patch_safety import is_unified_diff, patch_escapes_tree, patch_file_targets

    if not is_unified_diff(content) or "GIT binary patch" in content:
        log.warning("baseline_executor: skipping warm patch %s — not a unified diff", patch_file)
        return "unsafe_or_non_text_diff"
    escape = patch_escapes_tree(content)
    if escape is not None:
        log.warning("baseline_executor: skipping warm patch %s — path escapes tree: %r", patch_file, escape)
        return "path_escapes_tree"
    if all(side in ("", "/dev/null") for pair in patch_file_targets(content) for side in pair):
        return "missing_touched_paths"
    return ""


def _screened_overlays(patches: list[Any]) -> list[_OverlayText]:
    overlays: list[_OverlayText] = []
    for patch in patches:
        read = _warm_patch_text(patch)
        reason = read.reason or _unusable_patch_reason(read.content, str(patch.get("patch_file") or ""))
        overlays.append(_OverlayText(read.content, reason))
    return overlays


def _refusal_before_apply(
    patches: list[Any], roots: list[str], trees: Mapping[str, _OverlayTree], overlays: list[_OverlayText]
) -> dict[str, Any] | None:
    """Why the timeline cannot start: an overlay names no tree that is there, or is not one to apply."""
    if not any(roots):
        return _refused_warm_replay(patches, "missing_target_repo")
    absent = next((root for root in roots if root not in trees), None)
    if absent is not None:
        return {**_refused_warm_replay(patches, "apply_root_absent"), "target_repo": absent}
    rejected = next((idx for idx, overlay in enumerate(overlays) if overlay.reason), -1)
    if rejected < 0:
        return None
    ref, reason = str(patches[rejected].get("patch_file") or ""), overlays[rejected].reason
    return {
        **_refused_warm_replay(patches, reason),
        "patches": [{"patch_ref": ref, "status": "failed", "reason": reason}],
        "failed_ref": ref,
        "rolled_back": False,
    }


async def _land_overlay(window: ChangeWindow, tree: _OverlayTree, text: str, label: str) -> str:
    """Land one overlay in its tree; the status word of how it got there.

    A checkout takes an overlay that no longer applies as written only as a clean three-way merge from the blobs the
    overlay names: a region both sides rewrote is not the replay's to resolve.

    Raises:
        _NotLanded: The tree took the overlay by no rung. Nothing of it was written.
        OSError: The tree could not be read or written, or git could not be run.
    """
    landed = window.land(tree.path, text, label)
    if isinstance(landed, Written):
        return "applied" if tree.checkout else "applied_nogit"
    if isinstance(landed, Present):
        held = named_files(tree.path, text)
        if held:
            # Also when HEAD holds them: the stack entry of a promoted replay names a source snapshot, and the
            # window's files are what that snapshot is taken of.
            window.claim(tree.path, held, label)
        return "present_in_dirty_worktree" if tree.checkout and dirty_paths(tree.checkout, held) else "already_present"
    if tree.checkout is None or landed.reason is not Refusal.DOES_NOT_APPLY:
        raise _NotLanded(landed.detail)
    with tempfile.TemporaryDirectory(prefix="hyperloom-merge-") as scratch:
        merge = await merge_onto(tree.path, text, Path(scratch), read_base=partial(read_blob, tree.checkout))
        if isinstance(merge, MergeRefused):
            raise _NotLanded(f"{landed.detail}{merge.note()}")
        if merge.strategy != STRATEGY_THREE_WAY:
            raise _NotLanded(f"{landed.detail}{merge.note()}; only a three-way merge without conflicts is replayed")
        window.place(tree.path, merge.change, merge.strategy, text, label)
    return "applied_3way"


async def _land_overlays(
    window: ChangeWindow,
    patches: list[Any],
    trees: list[_OverlayTree],
    overlays: list[_OverlayText],
    patch_log_dir: Path,
) -> list[dict[str, Any]]:
    """Land the overlays in timeline order, stopping at the first the tree does not take; one row per overlay reached."""
    statuses: list[dict[str, Any]] = []
    for idx, patch in enumerate(patches):
        patch_file = str(patch.get("patch_file") or "")
        tree = trees[idx]
        status: dict[str, Any] = {
            "patch_ref": patch_file,
            "timeline_index": patch.get("timeline_index", idx),
            "target_repo": str(tree.path),
        }
        statuses.append(status)
        patch_path = patch_log_dir / f"{idx:03d}_{Path(patch_file).stem or 'patch'}.diff"
        try:
            patch_path.write_text(overlays[idx].content, encoding="utf-8")
            landed = await _land_overlay(window, tree, overlays[idx].content, patch_path.name)
        except (_NotLanded, OSError) as exc:
            log.warning("baseline_executor: warm patch apply failed for %s: %s", patch_file, exc)
            reason = "git_apply_failed" if tree.checkout else "nogit_apply_failed"
            status.update(status="failed", reason=reason, detail=str(exc)[:500])
            break
        status.update(status=landed, applied_patch=str(patch_path))
    return statuses


async def _apply_warm_patches(
    params: Mapping[str, Any],
    output_dir: Path,
    session_dir: Path,
    save_window: Callable[[str], bool],
) -> dict[str, Any]:
    """Replay the code overlays of the task's recipe timeline, each into the tree it was taken from.

    Every write goes through one change window, whose id ``save_window`` makes durable in the session state before
    the first of them. One overlay failing voids the replay: the window is undone here, once, and the report says
    whether every file came back.

    Returns:
        The replay's report: ``status`` is ``prepared``, with one row per overlay under ``patches``, or ``failed``
        with ``failure``, ``failed_ref`` and the ``rollback`` report.

    Raises:
        OSError: A recorded root could not be asked whether a checkout tracks it. Nothing was written.
    """
    patches = list(params["patches"])
    roots = [str(patch.get("framework_root") or "").strip() for patch in patches]
    trees = _overlay_trees(roots)
    overlays = _screened_overlays(patches)
    if (refusal := _refusal_before_apply(patches, roots, trees, overlays)) is not None:
        return refusal
    try:
        window = open_window(session_dir, _OWNER, output_dir.name)
    except OSError as exc:
        log.warning("baseline_executor: no change window for the warm replay: %s", exc)
        return _refused_warm_replay(patches, f"change_window_failed:{type(exc).__name__}")
    if not save_window(window.id):
        return {
            **_refused_warm_replay(patches, "pending_state_persist_failed"),
            "window": window.id,
            "rollback": window_rollback(window),
        }
    patch_log_dir = output_dir / "warm_patches"
    patch_log_dir.mkdir(parents=True, exist_ok=True)
    statuses = await _land_overlays(window, patches, [trees[root] for root in roots], overlays, patch_log_dir)
    last = statuses[-1]
    report = {
        "required": True,
        "status": "prepared",
        "patches": statuses,
        "applied": [
            {"patch_file": status["patch_ref"], "status": status["status"]}
            for status in statuses
            if status["status"] != "failed"
        ],
        "failed_ref": "",
        "window": window.id,
        "rolled_back": False,
    }
    if last["status"] != "failed":
        return report
    rollback = window_rollback(window)
    return {
        **report,
        "status": "failed",
        "failed_ref": last["patch_ref"],
        "failure": last["reason"],
        "rolled_back": rollback["ok"],
        "rollback": rollback,
    }


def _stamp_warm_patch_outcome(
    result: dict[str, Any], application: Mapping[str, Any], params: Mapping[str, Any]
) -> None:
    """Carry the overlay replay's report into the round's result, for the prelude to grade and record."""
    if not application:
        return
    if application["applied"]:
        result["warm_patches_applied"] = list(application["applied"])
    result["warm_patch_result"] = dict(application)
    result["warm_kernel_apply_results"] = list(params.get("warm_kernel_apply_results") or [])


def restore_warm_kernel_snapshots(
    snapshots: list[dict[str, Any]],
) -> dict[str, Any]:
    """Restore exact kernel target bytes captured before each mutation."""
    errors: list[str] = []
    for snapshot in reversed(snapshots):
        target = Path(str(snapshot.get("target") or ""))
        try:
            if snapshot.get("existed"):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(Path(str(snapshot.get("backup") or "")).read_bytes())
                if snapshot.get("mode") is not None:
                    target.chmod(int(snapshot["mode"]))
            elif target.exists() or target.is_symlink():
                target.unlink()
            if snapshot.get("existed"):
                expected = Path(str(snapshot.get("backup") or "")).read_bytes()
                if not target.is_file() or target.read_bytes() != expected:
                    raise OSError("kernel restore verification failed")
            elif target.exists() or target.is_symlink():
                raise OSError("kernel target still exists after restore")
        except OSError as exc:
            errors.append(f"{target}:{type(exc).__name__}:{exc}")
    return {"ok": not errors, "errors": errors}


def revert_warm_kernel_patches(
    applied: list[dict[str, Any]],
    snapshots: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Rollback kernels exactly, reporting every failure."""
    from .._kernel_agent_tool import _maybe_revert_kernel_patch

    errors: list[str] = []
    for apply_result in reversed(applied):
        if not apply_result.get("manifest_path"):
            continue
        try:
            reverted = _maybe_revert_kernel_patch(apply_result)
            # The kernel owner answers a second revert of one apply with ``skipped``: the files are already back.
            if reverted.get("status") != "ok" and not reverted.get("already_reverted"):
                raise RuntimeError(
                    str(
                        reverted.get("error")
                        or reverted.get("reason")
                        or f"kernel revert status={reverted.get('status')}"
                    )
                )
        except Exception as exc:  # isolation boundary: one applied warm-kernel patch revert
            log.warning("warm-kernel KB: revert failed", exc_info=True)
            errors.append(f"{type(exc).__name__}:{exc}")
    if snapshots:
        restored = restore_warm_kernel_snapshots(snapshots)
        errors.extend(restored.get("errors") or [])
    return {"ok": not errors, "errors": errors}
