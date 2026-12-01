# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How a settled warm replay keeps or takes back the overlays it landed, and what its optimization_stack entry
records about them."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..actions.executors.benchmark_run.warm_patches import RECIPE_WINDOW_KEY, window_rollback
from ..delivery.change import reopen_window
from ..delivery.checkout import checkout_of
from ..delivery.ledger import WrittenFile
from ..enablement.runtime.adapters import get_adapter
from ..source_snapshot import MANIFEST_NAME, SourceLayer, snapshot_source_layer

log = logging.getLogger(__name__)

# A unified-diff overlay that landed. ``applied_nogit`` is what a tree no checkout tracks reports when it is written;
# on a pip-installed framework it is the only status an overlay can land under.
_LANDED_PATCH_STATUSES = frozenset({"applied", "applied_3way", "applied_nogit", "present_in_dirty_worktree"})

_SNAPSHOT_SLOT = "replay_warm_recipe"
_KEEP_MESSAGE = "hyperloom KEEP replay_warm_recipe"


def replayed_patch_refs(result: Mapping[str, Any]) -> list[str]:
    refs: list[str] = []
    for item in result.get("warm_patches_applied") or []:
        if not isinstance(item, dict) or item.get("status") not in _LANDED_PATCH_STATUSES:
            continue
        ref = str(item.get("patch_file") or "")
        if ref:
            refs.append(ref)
    return refs


def replayed_trees(result: Mapping[str, Any]) -> list[str]:
    """The trees the replay's overlays landed in, in the order the timeline first reached each."""
    rows = (result.get("warm_patch_result") or {}).get("patches") or []
    return list(dict.fromkeys(str(row["target_repo"]) for row in rows if isinstance(row, Mapping)))


#: The statuses a replay records from its recipe overlays on; the window's id is written before the first of them.
_RECIPE_STATUSES = frozenset({"preparing_required_recipe", "benchmarking"})


def _window_id(pending: Mapping[str, Any]) -> str:
    return str(pending.get(RECIPE_WINDOW_KEY) or "")


def promote_recipe_window(session_dir: str | Path, pending: Mapping[str, Any]) -> None:
    """Keep the overlays of the pending replay: commit them on every checkout that holds one, then accept the window.

    Every integrate_patch candidate sets a checkout's uncommitted work aside before it applies, so overlays left
    uncommitted would be benched away from every candidate after the promotion. A tree no checkout tracks holds them
    as written.

    Raises:
        OSError: The window could not be read, a commit was refused, or the record could not be made durable. Undoing
            the window takes back every commit made so far.
        ValueError: The window's record is not one this build wrote.
    """
    window = reopen_window(Path(session_dir), _window_id(pending))
    for root in dict.fromkeys(write.root for write in window.written()):
        checkout = checkout_of(root)
        if checkout is not None:
            window.commit(checkout, _KEEP_MESSAGE)
    window.accept()


def rollback_recipe_window(session_dir: str | Path, pending: Mapping[str, Any]) -> dict[str, Any]:
    """Take back the overlays of the pending replay, a promotion commit included; the restore report.

    A replay that never reached its overlays names no window and owes nothing. One recorded at or past them without
    a window was not written by this build, and what it left in the trees cannot be taken back from here.
    """
    window_id = _window_id(pending)
    if not window_id:
        if pending.get("status") in _RECIPE_STATUSES:
            return {"ok": False, "errors": ["recipe: the replay reached its overlays and records no change window"]}
        return {"ok": True, "errors": []}
    try:
        window = reopen_window(Path(session_dir), window_id)
    except (OSError, ValueError) as error:
        return {"ok": False, "errors": [f"recipe:{window_id}:{error}"]}
    return window_rollback(window)


def warm_replay_source_layer(pending: Mapping[str, Any], session_dir: str | Path, framework: str) -> dict[str, Any]:
    """The ``source_patch`` handles for the overlays a promoted warm replay left on its tree, or {} when it holds none.

    The overlays stay on the framework tree as part of current_best, so they need the durable snapshot an
    integrate_patch KEEP records: a resume onto a stock tree installs the kept layers from it.
    """
    window_id = _window_id(pending)
    by_root: dict[str, list[WrittenFile]] = {}
    for write in reopen_window(Path(session_dir), window_id).written() if window_id else ():
        by_root.setdefault(write.root, []).append(write)
    if not by_root:
        return {}
    root_text, written = next(iter(by_root.items()))
    handles: dict[str, Any] = {"scope": "source_patch", "framework_root": root_text, "source_layer_landed": True}
    # A stack entry names one framework root, so a replay that patched several is recorded as not reproducible.
    if len(by_root) > 1:
        return handles
    root = Path(root_text)
    try:
        checkout = checkout_of(root)
        base_sha = checkout.head if checkout else ""
        snap = snapshot_source_layer(
            SourceLayer(
                framework_root=root,
                base_sha=base_sha,
                rel_paths=[write.path for write in written],
                declared_ops={write.path: "delete" if write.op == "delete" else "upsert" for write in written},
                import_root=get_adapter(framework).source_import_root(root_text),
            ),
            dest_dir=Path(session_dir) / "optimization_stack" / "src" / _SNAPSHOT_SLOT,
            provenance="replay_warm_recipe",
        )
    except OSError:
        log.exception("warm replay: snapshotting the applied overlays under %s failed", root)
        return handles
    if not snap:
        return handles
    return {
        **handles,
        "source_snapshot": snap["snapshot_dir"],
        "source_manifest": str(Path(snap["snapshot_dir"]) / MANIFEST_NAME),
        "source_snapshot_complete": bool(snap["complete"]),
        "source_import_root": snap["import_root"],
        "target_files": [str(row["rel"]) for row in snap["files"]],
        "base_sha": base_sha,
    }
