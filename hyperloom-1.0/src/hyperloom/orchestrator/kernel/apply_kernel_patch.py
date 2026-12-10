#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Apply an optimized kernel file with source/artifact backup and fast revert."""

from __future__ import annotations

import json
import os
import py_compile
import re
import shlex
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, NamedTuple

from hyperloom_common.timeutil import now_iso
from hyperloom_common.unified_diff import PatchOp, PatchTarget, repo_relative_manifest

from .patch_jit_cache import (
    _invalidate_aiter_cpp_itfs_cache,
    _invalidate_aiter_jit_build,
    _target_is_in_aiter_cpp_itfs,
    _target_uses_aiter_jit,
    _within_root,
)
from .patch_rebuild import (
    PYTHON_SOURCE_SUFFIXES,
    _REBUILD_MODE_RUNTIME_JIT,
    _detect_strategy,
    _discover_artifacts,
    _rebuild_ok_to_proceed,
    _run_strategy_rebuild,
    _runtime_jit_invalidation_error,
)
from .patch_restore import (
    clear_python_kernel_caches,
    restore_backed_up_artifacts,
    restore_cpp_itfs_cache_state,
    restore_jit_build_state,
    restore_source_backups,
    write_revert_outcome,
)
from .patch_snapshot import PatchRefused, apply_snapshot, contained_dest, path_hash
from .patch_source_check import validate_patch_source


_UNSAFE_COMMAND_CHARS_RE = re.compile(r"[;&|`$<>\r\n]")
_SHELL_COMMAND_NAMES = {"bash", "dash", "sh", "zsh", "ksh"}


def _coerce_rebuild_command(rebuild_command: "list[str] | str | None") -> list[str]:
    """Return a rebuild argv, never a shell command string.

    A string rebuild_command is tokenised with shlex and run argv-only
    (shell=False) instead of ``bash -lc <str>``, so it cannot inject shell
    control operators. A legitimate argv (already a list, or a plain-command
    string like ``ninja -C build``) is unaffected; only commands that rely on
    shell syntax are rejected.
    """
    if not rebuild_command:
        return []
    if isinstance(rebuild_command, str):
        try:
            argv = shlex.split(rebuild_command)
        except ValueError as exc:
            raise ValueError(f"invalid rebuild_command: {exc}") from exc
    else:
        argv = [str(part) for part in rebuild_command]
    if not argv:
        return []
    if any(_UNSAFE_COMMAND_CHARS_RE.search(part) for part in argv):
        raise ValueError("rebuild_command must be argv-like and cannot contain shell control operators")
    if any("\x00" in part for part in argv):
        raise ValueError("rebuild_command contains invalid control characters")
    exe = Path(argv[0]).name.lower()
    if exe in _SHELL_COMMAND_NAMES and any(part in {"-c", "-lc"} for part in argv[1:]):
        raise ValueError("rebuild_command must not invoke a shell command string")
    return argv


_MANIFEST_NAME = "manifest.json"


def _safe_name(value: str) -> str:
    """Sanitize a filename component to a safe, short identifier."""
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)
    return cleaned[:80] or "kernel_agent"


_MAX_BACKUP_DIR_ATTEMPTS: int = 200


def _claim_backup_dir(backup_root: Path, kernel_id: str, target: Path) -> Path:
    """Create a backup directory this apply alone owns.

    ``mkdir(exist_ok=False)`` makes the claim atomic against a concurrent caller,
    which a constant or absent ``kernel_id`` would otherwise let reuse a name.
    """
    base = Path(backup_root) / f"{_safe_name(kernel_id or target.stem)}_{path_hash(target)}"
    for suffix in range(1, _MAX_BACKUP_DIR_ATTEMPTS + 1):
        candidate = base if suffix == 1 else base.with_name(f"{base.name}-{suffix}")
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"_claim_backup_dir: {base} still taken after {_MAX_BACKUP_DIR_ATTEMPTS} suffixes")


def _copy_to_backup(path: Path, backup_dir: Path, group: str) -> dict[str, str]:
    """Copy a file into the backup tree and return the manifest entry."""
    dst = backup_dir / group / f"{path_hash(path)}_{path.name}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dst)
    return {"path": str(path), "backup_path": str(dst)}


class _BackupDeletion(NamedTuple):
    deleted: list[str]
    issues: list[dict[str, Any]]


def _delete_recorded_backups(candidates: set[str], backup_root: Path) -> _BackupDeletion:
    deleted: list[str] = []
    issues: list[dict[str, Any]] = []
    for raw in sorted(path for path in candidates if path):
        path = Path(raw)
        if path.resolve() == backup_root:
            issues.append(
                {
                    "kind": "untrusted_backup",
                    "path": str(path),
                    "error": "backup path equals manifest directory",
                }
            )
            continue
        if not _within_root(path, backup_root):
            issues.append({"kind": "untrusted_backup", "path": str(path)})
            continue
        try:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            deleted.append(str(path))
        except OSError as exc:
            issues.append(
                {
                    "kind": "delete_failed",
                    "path": str(path),
                    "error": str(exc),
                }
            )
    return _BackupDeletion(deleted, issues)


def revert_kernel_patch(manifest_path: str | Path) -> dict[str, Any]:
    """Revert a previously applied kernel patch from its manifest.

    Restores backed-up artifacts and source, clears Python caches when the
    target is Python, and restores recorded AITER build state and serving modules.
    The manifest is updated in place with the reverted status.

    Args:
        manifest_path (str | Path): Path to the apply manifest JSON file.

    Returns:
        dict[str, Any]: A result dict with ``status``, ``manifest_path``,
            ``restored_paths`` and ``reverted_at``.
    """
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"manifest is not a JSON object: {manifest_file}")
    if str(manifest.get("status") or "") == "reverted":
        # An apply that reverted itself and is then unwound again by the stack would
        # otherwise report restoring-from-nothing as an unfinished teardown, on a tree
        # that is in fact clean, and every retry would repeat it.
        return {
            "status": "skipped",
            "manifest_path": str(manifest_file),
            "restored_paths": list(manifest.get("restored_paths") or []),
            "reverted_at": manifest.get("reverted_at"),
            "already_reverted": True,
        }
    # The manifest is untrusted at revert time: confine every copy source to
    # the apply-time backup tree (this manifest's own directory).
    backup_root = manifest_file.resolve().parent
    steps = [
        restore_backed_up_artifacts(manifest, backup_root),
        restore_source_backups(manifest, backup_root),
        restore_jit_build_state(manifest, backup_root),
        restore_cpp_itfs_cache_state(manifest),
    ]
    return write_revert_outcome(manifest_file, manifest, steps)


def finalize_kernel_patch(manifest_path: str | Path) -> dict[str, Any]:
    """Delete backups after an integrated patch becomes the new baseline."""
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"manifest is not a JSON object: {manifest_file}")
    manifest_status = str(manifest.get("status") or "")
    if manifest_status == "finalized":
        return {
            "status": "ok",
            "manifest_path": str(manifest_file),
            "reason": "already finalized",
        }
    if manifest_status not in {"applied", "finalized_partial"}:
        return {
            "status": "failed",
            "manifest_path": str(manifest_file),
            "error": f"cannot finalize manifest in state {manifest_status!r}",
        }
    backup_root = manifest_file.resolve().parent
    deletion = _delete_recorded_backups(_recorded_backup_paths(manifest), backup_root)
    deleted = deletion.deleted
    issues = deletion.issues

    manifest["status"] = "finalized_partial" if issues else "finalized"
    manifest["finalized_at"] = now_iso(timespec="auto")
    manifest["finalize_deleted"] = deleted
    if issues:
        manifest["finalize_issues"] = issues
    manifest_file.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "status": "partial" if issues else "ok",
        "manifest_path": str(manifest_file),
        "deleted": deleted,
        "issues": issues,
    }


def _recorded_backup_paths(manifest: dict[str, Any]) -> set[str]:
    candidates: set[str] = set()
    for entry in manifest.get("artifacts") or []:
        candidates.add(str(entry.get("backup_path") or ""))
    for entry in manifest.get("source_backups") or []:
        candidates.add(str(entry.get("backup_path") or ""))
    source_backup = manifest.get("source_backup") or {}
    candidates.add(str(source_backup.get("backup_path") or ""))
    for key in ("jit_build_backup", "cpp_itfs_cache_backup"):
        record = manifest.get(key) or {}
        candidates.add(str(record.get("backup_path") or ""))
        candidates.add(str(record.get("modules_backup_path") or ""))
    return candidates


def _multi_root_strategies(live_paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Compute the set of distinct rebuild strategies across edited files.

    A multi-file patch can touch files in several framework roots (e.g. a
    ``csrc/*.cu`` plus an ``aiter/ops/triton/*.py``). Driving rebuild off the
    primary target alone would skip compilation for companion compiled files, so
    derive ``compiled``/rebuild from the **whole** edited set.

    One root can yield several rebuild modes -- SGLang's ``kernels/jit``
    sources defer to the runtime while its ``kernels/aot/csrc`` sources still
    need the editable install -- so the identity of a rebuild is the root
    *and* the mode. Deduplicating on the root alone would keep whichever file
    the patch happened to list first and silently skip the other's rebuild.

    Args:
        live_paths (Iterable[Path]): The live target paths the patch writes.

    Returns:
        list[dict[str, Any]]: One strategy dict per distinct root and rebuild
            mode that needs a rebuild (compiled roots only), each as returned
            by :func:`_detect_strategy`.
    """
    seen: set[tuple[str, str]] = set()
    strategies: list[dict[str, Any]] = []
    for p in live_paths:
        strat = _detect_strategy(p)
        if not strat["compiled"]:
            continue
        key = (strat["root"] or str(p.parent), strat["rebuild_mode"])
        if key in seen:
            continue
        seen.add(key)
        strategies.append(strat)
    return strategies


@dataclass(frozen=True)
class KernelPatchRequest:
    """One kernel patch to land: what to apply, where, and how to rebuild.

    Attributes:
        patch_path: The replacement source file, or (snapshot mode) the unified
            diff manifest.
        target_file: The primary file (drives timing/rebuild root).
        backup_root: Root directory for backups and the manifest.
        kernel_id: Identifier for the kernel being patched.
        artifact_paths: Explicit compiled artifacts to back up in addition to
            discovered ones.
        rebuild_command: Override rebuild argv; a string is shlex-split and run
            argv-only (shell=False), never via ``bash -lc``. Commands using
            shell control operators, or invoking ``bash``/``sh`` with
            ``-c``/``-lc``, return ``status='failed'`` with
            ``error_class='invalid_rebuild_command'``.
        rebuild_timeout_sec: Rebuild subprocess timeout in seconds.
        skip_rebuild: When ``True``, skip the rebuild step.
        dry_run: Prepare backups/manifest only, without applying.
        snapshot_dir: When set, enables snapshot mode and holds byte-exact final
            contents mirrored at each write path.
        repo_root: Root the repo-relative snapshot paths resolve against.
        producer_manifest: Canonical producer manifest recorded for deployment
            provenance.
    """

    patch_path: str | Path
    target_file: str | Path
    backup_root: str | Path
    kernel_id: str = ""
    artifact_paths: Iterable[str] | None = None
    rebuild_command: list[str] | str | None = None
    rebuild_timeout_sec: int = 1800
    skip_rebuild: bool = False
    dry_run: bool = False
    snapshot_dir: str | Path | None = None
    repo_root: str | Path | None = None
    producer_manifest: str | Path | None = None


def apply_kernel_patch(request: KernelPatchRequest) -> dict[str, Any]:
    """Apply an optimized kernel file with backup and rebuild.

    Two modes:

    - **snapshot mode** (``snapshot_dir`` given): ``patch_path`` is a unified
      diff used only as a *manifest* of intended changes; the byte-exact final
      contents come from ``snapshot_dir``. The whole multi-file set lands
      atomically (all-or-nothing) or the repo is left untouched — see
      :func:`apply_snapshot`. This is the path that satisfies the "entire patch
      lands byte-for-byte or nothing changes" contract.
    - **legacy full-source mode** (no ``snapshot_dir``): ``patch_path`` is a
      complete replacement file for a single ``target_file`` (whole-file copy).

    Both back up the prior state, rebuild compiled targets, and revert
    automatically on rebuild failure.

    Args:
        request (KernelPatchRequest): The patch, its target, and the rebuild options.

    Returns:
        dict[str, Any]: A result dict with ``status`` and, on success, the
            manifest path, target, backup dir, compiled flag, artifact count,
            cache-clear / rebuild / jit-build records.
    """
    try:
        if request.snapshot_dir is not None:
            return _apply_kernel_patch_snapshot(request)
        return _apply_whole_file_patch(request)
    except PatchRefused as refusal:
        return refusal.result


def _patch_rebuild_argv(request: KernelPatchRequest) -> list[str]:
    try:
        return _coerce_rebuild_command(request.rebuild_command) if request.rebuild_command else []
    except ValueError as exc:
        raise PatchRefused({"status": "failed", "error_class": "invalid_rebuild_command", "error": str(exc)}) from exc


@dataclass(frozen=True)
class _PatchDeployment:
    target: Path
    backup_dir: Path
    manifest_path: Path
    manifest: dict[str, Any]

    def persist(self) -> None:
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def record(self, key: str, value: Any) -> None:
        self.manifest[key] = value
        self.persist()


class _RebuildPlan(NamedTuple):
    strategies: list[dict[str, Any]]
    jit_strategy: dict[str, Any]
    jit_target: Path
    jit_build_dir: Path | None
    cpp_itfs_target: Path
    command_override: list[str]
    timeout_sec: int


class _RebuildRecords(NamedTuple):
    rebuild: dict[str, Any]
    jit_build_backup: dict[str, Any]
    cpp_itfs_cache_backup: dict[str, Any]


def _rebuild_not_run() -> _RebuildRecords:
    return _RebuildRecords(
        rebuild={"status": "skipped", "reason": "source-only patch or skip_rebuild=true"},
        jit_build_backup={"status": "skipped", "reason": "rebuild not run"},
        cpp_itfs_cache_backup={"status": "skipped", "reason": "rebuild not run", "is_cpp_itfs": False},
    )


def _refuse_untrusted_jit_strategies(jit_strategies: Iterable[dict[str, Any]]) -> None:
    for strategy in jit_strategies:
        invalidation_error = _runtime_jit_invalidation_error(strategy)
        if invalidation_error:
            raise PatchRefused(
                {"status": "failed", "error_class": "aiter_jit_invalidation_failed", "error": invalidation_error}
            )


def _invalidate_and_rebuild(deployment: _PatchDeployment, plan: _RebuildPlan) -> _RebuildRecords:
    jit_build_backup = _invalidate_jit_build(deployment, plan)
    cpp_itfs_cache_backup = _invalidate_cpp_itfs_cache(deployment, plan)
    return _RebuildRecords(
        rebuild=_rebuild_patched_roots(deployment, plan),
        jit_build_backup=jit_build_backup,
        cpp_itfs_cache_backup=cpp_itfs_cache_backup,
    )


def _invalidate_jit_build(deployment: _PatchDeployment, plan: _RebuildPlan) -> dict[str, Any]:
    backup = _invalidate_aiter_jit_build(plan.jit_target, deployment.backup_dir, jit_build_dir=plan.jit_build_dir)
    invalidation_error = _runtime_jit_invalidation_error(plan.jit_strategy, backup)
    if backup.get("status") in {"ok", "clean"}:
        # Persist the backup record before rebuild so a failure can still restore.
        deployment.record("jit_build_backup", backup)
    if backup.get("status") != "failed" and not invalidation_error:
        return backup
    revert = revert_kernel_patch(deployment.manifest_path)
    detail = invalidation_error or str(backup.get("error") or "") or str(backup.get("reason") or "")
    raise PatchRefused(
        {
            "status": "failed",
            "error_class": "aiter_jit_invalidation_failed",
            "error": f"AITER JIT cache invalidation failed: {detail}",
            "manifest_path": str(deployment.manifest_path),
            "jit_build_backup": backup,
            "revert": revert,
        }
    )


def _invalidate_cpp_itfs_cache(deployment: _PatchDeployment, plan: _RebuildPlan) -> dict[str, Any]:
    backup = _invalidate_aiter_cpp_itfs_cache(plan.cpp_itfs_target, deployment.backup_dir)
    if backup.get("status") == "ok":
        # Persist before rebuild so a failure can restore the moved-aside cache.
        deployment.record("cpp_itfs_cache_backup", backup)
        return backup
    if backup.get("status") != "failed":
        return backup
    # The manifest owns the source/JIT backups.
    revert = revert_kernel_patch(deployment.manifest_path)
    raise PatchRefused(
        {
            "status": "failed",
            "error_class": "aiter_cpp_itfs_invalidation_failed",
            "error": f"aiter cpp_itfs runtime cache invalidation failed: {backup.get('error')}",
            "manifest_path": str(deployment.manifest_path),
            "cpp_itfs_cache_backup": backup,
            "revert": revert,
        }
    )


def _rebuild_patched_roots(deployment: _PatchDeployment, plan: _RebuildPlan) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for strategy in plan.strategies:
        record = _run_strategy_rebuild(
            strategy,
            command_override=plan.command_override,
            fallback_cwd=deployment.target.parent,
            timeout_sec=plan.timeout_sec,
        )
        if not _rebuild_ok_to_proceed(record):
            revert = revert_kernel_patch(deployment.manifest_path)
            raise PatchRefused(
                {
                    "status": "failed",
                    "error": "rebuild failed; original source/artifacts restored",
                    "manifest_path": str(deployment.manifest_path),
                    "rebuild": record,
                    "revert": revert,
                }
            )
    return record


def _finish_apply(
    deployment: _PatchDeployment,
    records: _RebuildRecords,
    cache_clear: dict[str, Any],
    compiled: bool,
) -> dict[str, Any]:
    manifest = deployment.manifest
    manifest["status"] = "applied"
    manifest["applied_at"] = now_iso(timespec="auto")
    manifest["rebuild"] = records.rebuild
    manifest["cache_clear"] = cache_clear
    # Surface skipped reasons too, for manifest auditing and integrate verification.
    if records.jit_build_backup.get("status") in {"ok", "clean", "skipped"}:
        manifest["jit_build_backup"] = records.jit_build_backup
    if records.cpp_itfs_cache_backup.get("status") in {"ok", "skipped"}:
        manifest["cpp_itfs_cache_backup"] = records.cpp_itfs_cache_backup
    deployment.persist()
    return {
        "status": "ok",
        "manifest_path": str(deployment.manifest_path),
        "target_file": str(deployment.target),
        "backup_dir": str(deployment.backup_dir),
        "compiled": compiled,
        "artifact_count": len(deployment.manifest["artifacts"]),
        "cache_clear": cache_clear,
        "rebuild": records.rebuild,
        "jit_build_backup": records.jit_build_backup,
        "cpp_itfs_cache_backup": records.cpp_itfs_cache_backup,
    }


def _apply_whole_file_patch(request: KernelPatchRequest) -> dict[str, Any]:
    patch = Path(request.patch_path).resolve()
    target = Path(request.target_file).resolve()
    if not patch.is_file():
        raise PatchRefused({"status": "failed", "error": f"patch_path does not exist: {patch}"})
    if not target.is_file():
        raise PatchRefused({"status": "failed", "error": f"target_file does not exist: {target}"})
    try:
        strategy = _detect_strategy(target)
        validate_patch_source(patch, target)
    except (ValueError, OSError, py_compile.PyCompileError) as exc:
        raise PatchRefused({"status": "failed", "error": str(exc)}) from exc
    # Coerce/validate the rebuild_command BEFORE any file mutation so an
    # invalid (shell-control) command fails all-or-nothing instead of aborting
    # after the patch is already copied onto the live target.
    command_override = _patch_rebuild_argv(request)
    if not request.skip_rebuild:
        _refuse_untrusted_jit_strategies([strategy])

    deployment = _prepare_whole_file_apply(request, patch, target, strategy)
    if request.dry_run:
        return {"status": "ok", "dry_run": True, "manifest_path": str(deployment.manifest_path)}

    shutil.copy2(patch, target)
    cache_clear = (
        clear_python_kernel_caches(target)
        if target.suffix.lower() in PYTHON_SOURCE_SUFFIXES
        else {"status": "skipped", "reason": "not a python source target"}
    )

    compiled = bool(strategy["compiled"])
    records = _rebuild_not_run()
    if compiled and not request.skip_rebuild:
        jit_build_dir = str(strategy.get("jit_build_dir") or "").strip()
        records = _invalidate_and_rebuild(
            deployment,
            _RebuildPlan(
                strategies=[strategy],
                jit_strategy=strategy,
                jit_target=target,
                jit_build_dir=Path(jit_build_dir) if jit_build_dir else None,
                cpp_itfs_target=target,
                command_override=command_override,
                timeout_sec=request.rebuild_timeout_sec,
            ),
        )
    return _finish_apply(deployment, records, cache_clear, compiled)


def _prepare_whole_file_apply(
    request: KernelPatchRequest,
    patch: Path,
    target: Path,
    strategy: dict[str, Any],
) -> _PatchDeployment:
    backup_dir = _claim_backup_dir(Path(request.backup_root), request.kernel_id, target)
    source_backup = _copy_to_backup(target, backup_dir, "source")
    artifacts: list[dict[str, str]] = []
    if strategy["compiled"]:
        found = _discover_artifacts(strategy["artifact_roots"], request.artifact_paths)
        artifacts = [_copy_to_backup(path, backup_dir, "artifacts") for path in found]
    manifest: dict[str, Any] = {
        "status": "prepared",
        "kernel_id": request.kernel_id,
        "patch_path": str(patch),
        "target_file": str(target),
        "source_backup": source_backup,
        "artifacts": artifacts,
        "strategy": {
            "compiled": strategy["compiled"],
            "root": strategy["root"],
            "deploy_roots": [str(path) for path in strategy.get("deploy_roots") or []],
            "rebuild_modes": [strategy["rebuild_mode"]],
            "jit_build_dirs": ([strategy["jit_build_dir"]] if strategy.get("jit_build_dir") else []),
        },
        "created_at": now_iso(timespec="auto"),
    }
    if request.producer_manifest:
        manifest["producer_manifest"] = str(Path(request.producer_manifest).resolve())
    backup_dir.mkdir(parents=True, exist_ok=True)
    deployment = _PatchDeployment(target, backup_dir, backup_dir / _MANIFEST_NAME, manifest)
    deployment.persist()
    return deployment


class _SnapshotPlan(NamedTuple):
    patch: Path
    target: Path
    descriptors: list[PatchTarget]
    repo_root: Path
    deploy_roots: list[Path]
    write_paths: list[Path]
    rebuild_strategies: list[dict[str, Any]]
    jit_strategies: list[dict[str, Any]]
    command_override: list[str]


def _apply_kernel_patch_snapshot(request: KernelPatchRequest) -> dict[str, Any]:
    """Snapshot-mode apply: land an entire multi-file patch atomically.

    See :func:`apply_kernel_patch` for the contract. The diff at
    ``request.patch_path`` is parsed only as a manifest; contents come from
    ``request.snapshot_dir``. Rebuild and JIT/cpp_itfs invalidation are
    driven off the **whole** edited set so companion compiled files are not
    missed, and all-or-nothing spans
    apply to rebuild (a rebuild failure restores every touched path).

    Raises:
        PatchRefused: When the patch cannot be validated, landed or rebuilt.
    """
    plan = _snapshot_plan(request)
    deployment = _prepare_snapshot_apply(request, plan)
    if request.dry_run:
        return {"status": "ok", "dry_run": True, "manifest_path": str(deployment.manifest_path)}

    touched = _land_snapshot(request, deployment, plan)
    cache_clear: dict[str, Any] = {"status": "skipped", "reason": "no python source target"}
    for path in plan.write_paths:
        if path.suffix.lower() in PYTHON_SOURCE_SUFFIXES:
            cache_clear = clear_python_kernel_caches(path)

    compiled = bool(plan.rebuild_strategies)
    records = _rebuild_not_run()
    if compiled and not request.skip_rebuild:
        jit_build_dir = _snapshot_jit_build_dir(plan)
        records = _invalidate_and_rebuild(
            deployment,
            _RebuildPlan(
                strategies=plan.rebuild_strategies,
                jit_strategy=plan.jit_strategies[0] if plan.jit_strategies else {},
                jit_target=next((path for path in plan.write_paths if _target_uses_aiter_jit(path)), plan.target),
                jit_build_dir=Path(jit_build_dir) if jit_build_dir else None,
                cpp_itfs_target=next(
                    (path for path in plan.write_paths if _target_is_in_aiter_cpp_itfs(path)), plan.target
                ),
                command_override=plan.command_override,
                timeout_sec=request.rebuild_timeout_sec,
            ),
        )
    result = _finish_apply(deployment, records, cache_clear, compiled)
    result["touched"] = touched
    return result


def _snapshot_plan(request: KernelPatchRequest) -> _SnapshotPlan:
    patch = Path(request.patch_path).resolve()
    target = Path(request.target_file).resolve()
    if not patch.is_file():
        raise PatchRefused({"status": "failed", "error": f"patch_path does not exist: {patch}"})
    try:
        descriptors = repo_relative_manifest(patch.read_text(encoding="utf-8", errors="replace"))
    except ValueError as exc:
        raise PatchRefused({"status": "failed", "error": f"unparseable patch: {exc}"}) from exc
    primary_strategy = _detect_strategy(target)
    # Coerce/validate rebuild_command BEFORE any file mutation (all-or-nothing).
    command_override = _patch_rebuild_argv(request)
    resolved_root = str(request.repo_root or "") or primary_strategy["root"]
    if not resolved_root:
        raise PatchRefused(
            {
                "status": "failed",
                "error": (
                    "snapshot mode requires a known repo root (pass repo_root or a "
                    f"target under a known framework root): {target}"
                ),
            }
        )
    repo_root = Path(resolved_root)
    # A caller-named repo is a declaration, not the guess rejected above.
    deploy_roots = [Path(path) for path in primary_strategy.get("deploy_roots") or []] or [repo_root]
    write_paths = _snapshot_write_paths(descriptors, repo_root, deploy_roots)
    rebuild_strategies = _multi_root_strategies(write_paths)
    jit_strategies = [
        strategy
        for strategy in rebuild_strategies
        if strategy.get("jit_build_dir") or strategy.get("rebuild_mode") == _REBUILD_MODE_RUNTIME_JIT
    ]
    if len(jit_strategies) > 1:
        raise PatchRefused({"status": "failed", "error": "snapshot spans multiple AITER JIT roots"})
    if not request.skip_rebuild:
        _refuse_untrusted_jit_strategies(jit_strategies)
    return _SnapshotPlan(
        patch=patch,
        target=target,
        descriptors=descriptors,
        repo_root=repo_root,
        deploy_roots=deploy_roots,
        write_paths=write_paths,
        rebuild_strategies=rebuild_strategies,
        jit_strategies=jit_strategies,
        command_override=command_override,
    )


def _snapshot_write_paths(
    descriptors: list[PatchTarget],
    repo_root: Path,
    deploy_roots: list[Path],
) -> list[Path]:
    write_paths: list[Path] = []
    for desc in descriptors:
        try:
            dest = contained_dest(repo_root, desc.path, deploy_roots=deploy_roots)
        except ValueError as exc:
            raise PatchRefused({"status": "failed", "error": str(exc), "path": desc.path}) from exc
        if desc.op is PatchOp.WRITE:
            write_paths.append(dest)
    return write_paths


def _prepare_snapshot_apply(request: KernelPatchRequest, plan: _SnapshotPlan) -> _PatchDeployment:
    backup_dir = _claim_backup_dir(Path(request.backup_root), request.kernel_id, plan.target)
    backup_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, str]] = []
    if plan.rebuild_strategies:
        roots: list[Path] = []
        for strategy in plan.rebuild_strategies:
            roots.extend(strategy["artifact_roots"])
        found = _discover_artifacts(roots, request.artifact_paths)
        artifacts = [_copy_to_backup(path, backup_dir, "artifacts") for path in found]
    manifest: dict[str, Any] = {
        "status": "prepared",
        "kernel_id": request.kernel_id,
        "patch_path": str(plan.patch),
        "target_file": str(plan.target),
        "mode": "snapshot",
        "descriptors": [asdict(desc) for desc in plan.descriptors],
        "artifacts": artifacts,
        "strategy": {
            "compiled": bool(plan.rebuild_strategies),
            "root": str(plan.repo_root),
            "deploy_roots": [str(path) for path in plan.deploy_roots],
            "rebuild_modes": sorted({strategy["rebuild_mode"] for strategy in plan.rebuild_strategies}),
            "jit_build_dirs": sorted(
                {str(strategy["jit_build_dir"]) for strategy in plan.jit_strategies if strategy.get("jit_build_dir")}
            ),
        },
        "created_at": now_iso(timespec="auto"),
    }
    if request.producer_manifest:
        manifest["producer_manifest"] = str(Path(request.producer_manifest).resolve())
    deployment = _PatchDeployment(plan.target, backup_dir, backup_dir / _MANIFEST_NAME, manifest)
    deployment.persist()
    return deployment


def _land_snapshot(request: KernelPatchRequest, deployment: _PatchDeployment, plan: _SnapshotPlan) -> list[str]:
    applied = apply_snapshot(
        descriptors=plan.descriptors,
        snapshot_dir=request.snapshot_dir,
        repo_root=plan.repo_root,
        deploy_roots=plan.deploy_roots,
        backup_dir=deployment.backup_dir,
    )
    if applied["status"] != "ok":
        raise PatchRefused(
            {
                "status": "failed",
                "error": applied.get("error"),
                "path": applied.get("path"),
                "manifest_path": str(deployment.manifest_path),
            }
        )
    deployment.manifest["source_backups"] = applied["source_backups"]
    # Keep a singular source_backup for the primary (legacy manifest readers).
    for entry in applied["source_backups"]:
        if Path(entry["path"]) == deployment.target and entry.get("backup_path"):
            deployment.manifest["source_backup"] = {"path": entry["path"], "backup_path": entry["backup_path"]}
            break
    deployment.persist()
    mismatch = _snapshot_mismatch(request, plan)
    if mismatch:
        revert_kernel_patch(deployment.manifest_path)
        raise PatchRefused({"status": "failed", "error": mismatch, "manifest_path": str(deployment.manifest_path)})
    return applied["touched"]


def _snapshot_mismatch(request: KernelPatchRequest, plan: _SnapshotPlan) -> str:
    snap = Path(request.snapshot_dir)
    for desc in plan.descriptors:
        dest = contained_dest(plan.repo_root, desc.path, deploy_roots=plan.deploy_roots)
        if desc.op is PatchOp.DELETE:
            if dest.exists():
                return f"post-verify: {desc.path} not deleted"
            continue
        src = snap / desc.path
        if src.is_symlink():
            if not dest.is_symlink() or os.readlink(dest) != os.readlink(src):
                return f"post-verify symlink mismatch: {desc.path}"
        elif dest.read_bytes() != src.read_bytes():
            return f"post-verify content mismatch: {desc.path}"
    return ""


def _snapshot_jit_build_dir(plan: _SnapshotPlan) -> str:
    jit_strategy = plan.jit_strategies[0] if plan.jit_strategies else {}
    return str(jit_strategy.get("jit_build_dir") or "").strip()
