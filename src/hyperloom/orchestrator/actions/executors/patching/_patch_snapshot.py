# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Path-scoped patch snapshot / restore / commit primitives for git worktrees."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from hyperloom_common.git_safety import safe_directory_args
from hyperloom_common.unified_diff import strip_path_components

from ....specialists.patch_safety import patch_file_targets
from .._git import _run_git_cp
from ._nogit_patch import _P_LEVELS, _PATCH_DEV_NULL


def _target_resolves(framework_root: Path, raw: str, lvl: int) -> bool:
    """Whether patch target ``raw`` stripped at ``-p<lvl>`` names an existing path."""
    if not raw or raw == _PATCH_DEV_NULL:
        return False
    try:
        return (framework_root / strip_path_components(raw, lvl)).exists()
    except OSError:
        return False


def _commit_strip_level(framework_root: Path, pairs: list[tuple[str, str]]) -> int:
    """Pick the ``-p`` strip level resolving the most targets to existing files."""
    best_lvl, best_hits = 1, -1
    for lvl in _P_LEVELS:
        hits = sum(_target_resolves(framework_root, raw, lvl) for old, new in pairs for raw in (new, old))
        if hits > best_hits:
            best_hits, best_lvl = hits, lvl
    return best_lvl


def _split_patch_targets(
    framework_root: Path, pairs: list[tuple[str, str]], upserted: list[str], deleted: list[str]
) -> None:
    """Append one patch's upserted and deleted targets that are not listed yet."""
    lvl = _commit_strip_level(framework_root, pairs)
    for old, new in pairs:
        rel_new = strip_path_components(new, lvl) if new and new != _PATCH_DEV_NULL else None
        rel_old = strip_path_components(old, lvl) if old and old != _PATCH_DEV_NULL else None
        try:
            new_exists = bool(rel_new) and (framework_root / rel_new).exists()
        except OSError:
            new_exists = False
        if rel_new and new_exists:
            if rel_new not in upserted:
                upserted.append(rel_new)
        elif rel_old:
            if rel_old not in deleted:
                deleted.append(rel_old)


def _patch_touched_paths_split(framework_root: Path, patches: list[Path]) -> tuple[list[str], list[str]]:
    """Classify applied patch targets as upserted or deleted."""
    upserted: list[str] = []
    deleted: list[str] = []
    for patch in patches:
        try:
            text = patch.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        pairs = patch_file_targets(text)
        if pairs:
            _split_patch_targets(framework_root, pairs, upserted, deleted)
    return upserted, deleted


def _patch_touched_paths(framework_root: Path, patches: list[Path]) -> list[str]:
    """Repo-relative paths to stage, for callers that need no upsert/delete split."""
    upserted, deleted = _patch_touched_paths_split(framework_root, patches)
    return list(dict.fromkeys(upserted + deleted))


def _patch_touched_paths_from_text(patch_content: str) -> list[str]:
    """Repo-relative paths a diff's headers may resolve to, before it is applied."""
    paths: list[str] = []
    for pair in patch_file_targets(patch_content):
        for raw in pair:
            if raw in (_PATCH_DEV_NULL, ""):
                continue
            for level in _P_LEVELS:
                path = Path(strip_path_components(raw, level))
                if not path.is_absolute() and ".." not in path.parts:
                    paths.append(path.as_posix())
    return list(dict.fromkeys(paths))


def _index_entries(repo_path: str, paths: list[str]) -> dict[str, str]:
    """Map each tracked path to its ``git ls-files -s`` record."""
    result = subprocess.run(
        ["git", *safe_directory_args(["ls-files", "-s", "-z", "--", *paths], cwd=repo_path)],
        cwd=repo_path,
        capture_output=True,
        timeout=30,
        check=True,
    )
    entries: dict[str, str] = {}
    for record in result.stdout.decode(errors="replace").split("\0"):
        if record:
            entries[record.partition("\t")[2]] = record
    return entries


def _create_patch_snapshot(
    repo_path: str,
    patch_contents: list[str],
    output_dir: Path,
) -> dict[str, Any]:
    """Snapshot the worktree content, mode and index entry of patch-touched paths."""
    touched = list(
        dict.fromkeys(path for content in patch_contents for path in _patch_touched_paths_from_text(content))
    )
    if not touched:
        raise ValueError("patch has no touched text paths")
    snapshot_dir = output_dir / "warm_patch_snapshot"
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    root = Path(repo_path).resolve()
    index_entries = _index_entries(repo_path, touched)
    rows: list[dict[str, Any]] = []
    for index, rel in enumerate(touched):
        target = (root / rel).resolve()
        target.relative_to(root)
        if (root / rel).is_symlink():
            raise ValueError(f"patch target must not be a symlink: {rel}")
        backup = snapshot_dir / f"{index:04d}.bin"
        existed = target.is_file() and not target.is_symlink()
        mode = target.stat().st_mode & 0o7777 if existed else None
        if existed:
            backup.write_bytes(target.read_bytes())
        rows.append(
            {
                "path": rel,
                "existed": existed,
                "mode": mode,
                "backup": str(backup) if existed else "",
                "index_entry": index_entries.get(rel, ""),
            }
        )
    manifest_path = snapshot_dir / "manifest.json"
    manifest = {
        "repo_path": str(root),
        "paths": rows,
        "manifest_path": str(manifest_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _snapshot_backup_bytes(row: dict[str, Any]) -> bytes:
    """The content a snapshot row backed up for its path."""
    return Path(str(row.get("backup") or "")).read_bytes()


def _restore_worktree_path(target: Path, row: dict[str, Any]) -> None:
    """Put one snapshotted path back on disk: its backed-up bytes and mode, or absent when it did not exist."""
    if row.get("existed"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_snapshot_backup_bytes(row))
        if row.get("mode") is not None:
            target.chmod(int(row["mode"]))
    elif target.exists() or target.is_symlink():
        target.unlink()


def _restore_index_entry(repo: str, rel: str, entry: str) -> None:
    """Put ``rel``'s git index entry back to ``entry``, removing it when the snapshot recorded none."""
    if not entry:
        subprocess.run(
            ["git", "update-index", "--force-remove", "--", rel],
            cwd=repo,
            capture_output=True,
            timeout=15,
            check=True,
        )
        return
    metadata, entry_path = entry.split("\t", 1)
    mode, blob, stage = metadata.split()
    if stage != "0" or entry_path != rel:
        raise ValueError("unsupported pre-existing unmerged index entry")
    subprocess.run(
        ["git", "update-index", "--cacheinfo", mode, blob, rel],
        cwd=repo,
        capture_output=True,
        timeout=15,
        check=True,
    )


def _verify_restored_row(repo: str, row: dict[str, Any], entry: str) -> None:
    """Raise unless the worktree bytes and the index entry came back exactly as the snapshot recorded them."""
    rel = str(row.get("path") or "")
    target = Path(repo) / rel
    if row.get("existed"):
        if not target.is_file() or target.read_bytes() != _snapshot_backup_bytes(row):
            raise OSError("worktree restore verification failed")
    elif target.exists() or target.is_symlink():
        raise OSError("removed path still exists after restore")
    if _index_entries(repo, [rel]).get(rel, "") != entry:
        raise OSError("index restore verification failed")


def _restore_snapshot_row(repo: str, row: dict[str, Any]) -> str:
    """Restore one snapshotted path and its index entry; return why it failed, or ``""`` when it took."""
    rel = str(row.get("path") or "")
    entry = str(row.get("index_entry") or "").strip()
    try:
        _restore_worktree_path(Path(repo) / rel, row)
        _restore_index_entry(repo, rel, entry)
        _verify_restored_row(repo, row, entry)
    except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return f"{rel}:{type(exc).__name__}:{exc}"
    return ""


def _restore_patch_snapshot(manifest: dict[str, Any]) -> dict[str, Any]:
    """Restore exact touched paths/index entries; never reset unrelated work."""
    repo = str(manifest.get("repo_path") or "")
    errors: list[str] = []
    for row in manifest.get("paths") or []:
        if not isinstance(row, dict):
            continue
        failure = _restore_snapshot_row(repo, row)
        if failure:
            errors.append(failure)
    return {"ok": not errors, "errors": errors}


def _git_commit_kept(
    framework_root: Path,
    message: str,
    paths: list[str],
) -> tuple[bool, str]:
    """Commit only the patch-touched ``paths`` to git for cross-cycle durability."""
    if not paths:
        return True, "no patch-touched paths to commit"
    cp_add = _run_git_cp(["-C", str(framework_root), "add", "-A", "--", *paths], timeout=60.0)
    if cp_add is None:
        return False, "git add spawn failed"
    if cp_add.returncode != 0:
        return False, f"git add failed: {cp_add.stderr.strip()}"
    cp = _run_git_cp(
        [
            "-C",
            str(framework_root),
            "-c",
            "user.email=hyperloom@local",
            "-c",
            "user.name=Hyperloom",
            "commit",
            "-q",
            "-m",
            message,
        ],
        timeout=60.0,
    )
    if cp is None:
        return False, "git commit spawn failed"
    if cp.returncode == 0:
        return True, ""
    if "nothing to commit" in (cp.stdout + cp.stderr).lower():
        return True, "nothing to commit"
    return False, cp.stderr.strip()


def harvest_realized_diff(
    framework_root: Path,
    rel_paths: list[str],
    dest_path: Path,
) -> str:
    """Render what a KEEP actually landed as one canonical ``-p1`` diff."""
    paths = [path for path in (str(raw or "").strip() for raw in rel_paths) if path]
    if not paths:
        return ""
    cp = _run_git_cp(
        ["-C", str(framework_root), "diff", "HEAD^", "HEAD", "--", *paths],
        timeout=120.0,
    )
    if cp is None or cp.returncode != 0:
        return ""
    text = cp.stdout or ""
    if not text.strip():
        return ""
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text(text, encoding="utf-8")
    except OSError:
        return ""
    return str(dest_path)


__all__ = [
    "_commit_strip_level",
    "_create_patch_snapshot",
    "_git_commit_kept",
    "_patch_touched_paths",
    "_patch_touched_paths_from_text",
    "_patch_touched_paths_split",
    "_restore_patch_snapshot",
    "harvest_realized_diff",
]
