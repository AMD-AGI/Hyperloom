# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a patch comes from, which tree it applies to, and the stack it belongs to."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from hyperloom_common.fs_utils import read_text_nofollow
from hyperloom.inference_optimizer.framework_paths import (
    framework_apply_tree,
    resolve_framework_tree,
    resolve_kernel_search_roots,
    resolve_session_framework_root,
)
from hyperloom.inference_optimizer.write_scope import writes_are_bounded
from hyperloom_common.unified_diff import strip_path_components

from ....specialists.patch_safety import patch_file_targets, resolve_patch_apply_root
from ._nogit_patch import _is_within
from ._patch_snapshot import _commit_strip_level

log = logging.getLogger(__name__)


def _acquiring_round(params: dict[str, Any]) -> bool:
    """True for an enablement round, except a launch-only bench.

    A launch-only bench carries a pre-built ``runtime_override`` and may
    acquire nothing of its own.
    """
    return bool(params.get("enablement")) and not params.get("enablement_launch_only")


def _done_field(done_payload: dict[str, Any] | None, key: str) -> Any:
    """Read ``key`` from a specialist done payload, top level or nested under ``payload``."""
    if not isinstance(done_payload, dict):
        return None
    if done_payload.get(key):
        return done_payload[key]
    inner = done_payload.get("payload")
    return inner.get(key) if isinstance(inner, dict) else None


def _read_done_payload(workspace: Path) -> dict[str, Any] | None:
    """Read and parse ``specialist_done.json`` from a workspace.

    Args:
        workspace (Path): The specialist task workspace directory.

    Returns:
        dict[str, Any] | None: The parsed payload, or ``None`` when the
        file is absent or cannot be parsed.
    """
    done = workspace / "specialist_done.json"
    if not done.exists():
        return None
    try:
        return json.loads(read_text_nofollow(done))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning(
            "integrate_patch: failed to parse %s: %r",
            done,
            exc,
        )
        return None


def resolved_explicit_root(explicit: str) -> Path | None:
    """Resolve a declared framework root, or ``None`` when it is not a directory.

    Args:
        explicit: The declared ``framework_source_root``.

    Returns:
        The resolved directory, or ``None`` when it is unreadable or absent.
    """
    try:
        resolved = Path(explicit).resolve()
    except (OSError, RuntimeError):
        log.warning(
            "integrate_patch: framework_source_root override %r could not be resolved",
            explicit,
        )
        return None
    if not resolved.is_dir():
        log.warning(
            "integrate_patch: framework_source_root override %r does not exist",
            explicit,
        )
        return None
    return resolved


def _read_patch_texts(patch_paths: list[Path] | None) -> list[str]:
    """Return the diff text of every patch that could be read.

    Args:
        patch_paths: Patch files to read.

    Returns:
        The texts that were readable; a shorter list than ``patch_paths`` means
        some patch is missing or unreadable.
    """
    texts: list[str] = []
    for patch in patch_paths or []:
        try:
            texts.append(patch.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return texts


def _sole_patch_root(
    done_payload: dict[str, Any] | None,
    patch_paths: list[Path],
    *,
    specialist_workspace: Path,
) -> str | None:
    """Return the one apply root recorded for every patch, or ``None``.

    Only metadata covering the selected patch set can replace target
    resolution. Unselected patches cannot supply or contradict its root.
    A patch outside the specialist workspace deliberately uses full-set
    content resolution: the specialist cannot attest its path.

    Args:
        done_payload: The originating specialist's done payload, if any.
        patch_paths: The complete patch set selected for this integration.
        specialist_workspace: Workspace used to resolve recorded patch paths.

    Returns:
        The sole recorded root, or ``None``.
    """
    raw = (done_payload or {}).get("patch_roots")
    if not isinstance(raw, dict) or not patch_paths:
        return None
    try:
        selected = {patch.resolve() for patch in patch_paths}
    except (OSError, RuntimeError, ValueError):
        return None
    covered: set[Path] = set()
    roots: set[str] = set()
    for recorded_patch, root in raw.items():
        if not isinstance(recorded_patch, str) or not recorded_patch.strip():
            continue
        try:
            resolved = _resolve_patch_paths(
                specialist_workspace=specialist_workspace,
                explicit_patches=[recorded_patch],
                done_payload=None,
            )
        except (OSError, RuntimeError, ValueError):
            return None
        for patch in resolved:
            if patch not in selected:
                continue
            if not isinstance(root, str) or not root.strip():
                return None
            covered.add(patch)
            try:
                root_path = Path(root).expanduser()
                if not root_path.is_absolute():
                    root_path = specialist_workspace / root_path
                roots.add(str(root_path.resolve()))
            except (OSError, RuntimeError, ValueError):
                return None
    return roots.pop() if covered == selected and len(roots) == 1 else None


def framework_root_refused_by_boundary(root: Path, patch_paths: list[Path] | None = None) -> str | None:
    """The declared boundary's refusal of ``root`` for these patches, or ``None``.

    The one checkpoint every branch that settles a framework root must call, so a
    future branch that resolves a root its own way still cannot land patches
    without checking in here -- the check does not live inside any one branch.

    The refusal is returned rather than reduced to a flag so the caller can report the
    boundary as the cause. Collapsing it into "no usable root" would send the specialist
    back to re-author against a different root, which no boundary will accept either.
    """
    from ....framework.write_boundary import refuse_targets

    if not writes_are_bounded():
        return None
    paths = patch_paths or []
    texts = _read_patch_texts(paths)
    # A patch that could not be read contributes no targets, so checking the remainder
    # would pass on content the apply step still lands. Under a boundary, refuse instead.
    if len(texts) != len(paths):
        refusal = (
            f"{len(paths) - len(texts)} of {len(paths)} patches could not be read, so their targets "
            "cannot be checked against the declared write boundary"
        )
        log.warning("integrate_patch: %s", refusal)
        return refusal
    destinations: list[Path] = []
    for text in texts:
        resolved = _patch_destinations(root, text)
        if resolved is None:
            refusal = f"a patch declares no target this boundary can resolve against {root}"
            log.warning("integrate_patch: %s", refusal)
            return refusal
        destinations += resolved
    refusal = refuse_targets(destinations)
    if refusal is not None:
        log.warning("integrate_patch: %s", refusal)
    return refusal


def _patch_destinations(root: Path, text: str) -> list[Path] | None:
    """Where ``text`` would land under ``root``, or ``None`` when it names no usable target.

    Resolved with the apply's own helpers rather than re-derived: ``_commit_strip_level``
    picks the ``-p`` level that makes the most targets exist, and that level decides the file
    the patch really writes. A diff header may carry extra leading components -- a specialist
    writing the path relative to the run directory rather than the tree -- and reading it at a
    fixed level names a different file than the apply touches, in both directions.
    """
    pairs = patch_file_targets(text)
    if not pairs:
        return None
    level = _commit_strip_level(root, pairs)
    return [
        root / strip_path_components(raw, level)
        for old, new in pairs
        for raw in (old, new)
        if raw and raw != "/dev/null"
    ]


def _resolve_framework_root(
    explicit: str | None,
    patch_paths: list[Path] | None = None,
    patch_texts: list[str] | None = None,
    recorded_root: str | None = None,
) -> Path | None:
    """Pick one unambiguous framework root under the shared Patch rules.

    A ``recorded_root`` — carried from the authoring stage through
    ``done_payload["patch_roots"]`` — is authoritative and skips probing
    entirely.

    Without a recorded root, the decision falls through to
    :func:`~...specialists.patch_safety.resolve_patch_apply_root`. Without any
    patches to place, the declared root wins, then the session's root, then
    the root the session's framework tree is edited at: its checkout, or the
    install root of a pip-installed package.

    Args:
        explicit: Declared framework root.
        patch_paths: Patch files to place; unreadable ones are skipped.
        patch_texts: Patch diffs already in memory, placed alongside
            ``patch_paths``.
        recorded_root: The apply root recorded at authoring time, if any.

    Returns:
        The resolved root, or ``None`` when the patches name no single tree.
    """
    if recorded_root:
        return resolved_explicit_root(recorded_root)

    explicit_path: Path | None = None
    if explicit:
        explicit_path = resolved_explicit_root(explicit)
        if explicit_path is None:
            return None

    texts = [str(text) for text in (patch_texts or []) if str(text).strip()]
    texts.extend(_read_patch_texts(patch_paths))
    has_patch_input = bool(patch_paths or patch_texts)
    if has_patch_input:
        session_root = resolve_session_framework_root()
        # The search roots do not necessarily hold it: they discover the
        # unprefixed env var, while the session root also answers to
        # <FRAMEWORK>_REPO_PATH and <FRAMEWORK>_DIR. Leaving it out turns the
        # tree under optimisation into a non-candidate, and default_root cannot
        # stand in -- that is consulted only for a create-only set, which has no
        # pre-image to match.
        session_path = Path(session_root) if session_root else None
        roots = [Path(root) for root in resolve_kernel_search_roots()]
        resolution = resolve_patch_apply_root(
            texts,
            explicit_root=explicit_path,
            candidate_roots=tuple(filter(None, [session_path, *roots])),
            default_root=session_path,
        )
        if resolution.root is None:
            log.warning(
                "integrate_patch: Patch root resolution rejected: %s%s",
                resolution.reason,
                (f" matches={[str(root) for root in resolution.matches]!r}" if resolution.matches else ""),
            )
        return resolution.root

    if explicit_path is not None:
        return explicit_path
    session_root = resolve_session_framework_root()
    if session_root and Path(session_root).is_dir():
        return Path(session_root)
    framework = os.environ.get("FRAMEWORK", "")
    if not framework:
        return None
    tree = framework_apply_tree(resolve_framework_tree(framework))
    return tree.root if tree is not None else None


def _resolve_patch_paths(
    *,
    specialist_workspace: Path,
    explicit_patches: list[str] | None,
    done_payload: dict[str, Any] | None,
) -> list[Path]:
    """Resolve the list of patch files to apply.

    ``params.patches`` when given, else ``specialist_done.patches_written``: a file the specialist left in its
    workspace without naming it is not part of its deliverable.
    Entries normalised to absolute Paths; missing ones logged + dropped.

    Security: a resolved patch path must live inside the specialist workspace
    (or its worktree); an absolute path pointing outside the sandbox is dropped.
    Both sides are ``resolve()``-d first so a symlinked workspace still matches.

    Args:
        specialist_workspace: The specialist task workspace relative paths resolve against.
        explicit_patches: Explicit patch paths from params, or ``None``.
        done_payload: The parsed ``specialist_done.json`` payload, or ``None``.

    Returns:
        The resolved, existing patch files as absolute Paths.
    """
    candidates: list[str] = []
    if explicit_patches:
        candidates.extend(str(p) for p in explicit_patches)
    elif done_payload and isinstance(done_payload.get("patches_written"), list):
        candidates.extend(str(p) for p in done_payload["patches_written"] if p)

    allowed_roots = [
        (specialist_workspace / "worktree").resolve(),
        specialist_workspace.resolve(),
    ]

    out: list[Path] = []
    for c in candidates:
        p = Path(c)
        # Resolve relative paths against the specialist workspace + worktree.
        if not p.is_absolute():
            for base in (
                specialist_workspace / "worktree",
                specialist_workspace,
            ):
                cand = base / c
                if cand.exists():
                    p = cand
                    break
        if not p.exists():
            log.warning(
                "integrate_patch: patch %r not found (specialist_workspace=%s)",
                c,
                specialist_workspace,
            )
            continue
        resolved = p.resolve()
        if not any(_is_within(resolved, root) for root in allowed_roots):
            log.warning(
                "integrate_patch: patch %r resolves outside the specialist workspace (%s); dropping for safety",
                c,
                specialist_workspace,
            )
            continue
        out.append(resolved)
    return out


__all__ = [
    "_read_done_payload",
    "_resolve_framework_root",
    "_resolve_patch_paths",
    "framework_root_refused_by_boundary",
    "resolved_explicit_root",
]
