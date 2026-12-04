# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Copy enablement round deliverables into ``reports/enablement/<task_id>/``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hyperloom_common.coerce import first_text
from hyperloom_common.io import WriteOptions, atomic_write_text
from hyperloom_common.fs_utils import read_bytes_nofollow, regular_files_nofollow
from hyperloom.inference_optimizer.session.session_paths import (
    enablement_round_dir,
    runs_dir,
)
from hyperloom.inference_optimizer.breakdown.round_archive import (
    ROLE_ARTIFACT_PREIMAGE,
    ROLE_ARTIFACT_SOURCE,
    ROLE_LAUNCH_CONFIG,
    ROLE_PATCH,
    ROLE_PATCH_EVIDENCE,
    ROLE_PROMPT,
    ROLE_SERVER_LOG,
    ROLE_SPECIALIST_RESULT,
    RoundArchive,
)

# A patch is a few KB; anything this large is a stray build output and would eat into the archive's per-session
# budget.
_FILE_SIZE_LIMIT = 2 * 1024 * 1024
_PATCHES_DIR = "patches"

# Server logs routinely exceed _FILE_SIZE_LIMIT, so they are truncated rather than skipped.
_SERVER_LOG_TAIL_LIMIT = 1024 * 1024

_LOG_TRUNCATION_NOTE = "[hyperloom] truncated: the first {dropped} bytes are missing; the tail follows.\n"


def _archive_copy(archive: RoundArchive, role: str, src: Path, dest: Path, *, child_written: bool = False) -> None:
    """Copy ``src`` to ``dest`` and record it as ``role`` when it exists and is under the size limit.

    ``child_written``: the file lives where a demoted specialist can replace it, so a symlink is refused, not followed.
    """
    try:
        if child_written:
            data = read_bytes_nofollow(src, limit=_FILE_SIZE_LIMIT)
        elif src.is_file() and src.stat().st_size <= _FILE_SIZE_LIMIT:
            data = src.read_bytes()
        else:
            return
    except OSError:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    archive.record(role, dest)


_ARTIFACTS_DIR = "artifacts"
_PREIMAGE_SUFFIX = ".orig"


def archived_patch(session_dir: str | Path, task_id: str, patch: str | Path) -> Path:
    """Where round ``task_id`` archives the patch it applied from ``patch``."""
    return enablement_round_dir(Path(session_dir), task_id) / _PATCHES_DIR / Path(patch).name


def archived_artifact(session_dir: str | Path, task_id: str, idx: int, target: str) -> Path:
    """Where round ``task_id`` archives the ``idx``-th artifact it installed, at ``target``.

    Named by the round-local index so a reader addresses a copy by name rather
    than by position in the archive directory.
    """
    return enablement_round_dir(Path(session_dir), task_id) / _ARTIFACTS_DIR / f"{idx:03d}_{Path(target).name}"


def archived_preimage(artifact: Path) -> Path:
    """Where the file an archived ``artifact`` replaced is kept, beside it."""
    return artifact.with_name(artifact.name + _PREIMAGE_SUFFIX)


def _copy_log_tail(src: Path, dest: Path, limit: int = _SERVER_LOG_TAIL_LIMIT) -> bool:
    """Copy at most the last ``limit`` bytes of ``src`` to ``dest``."""
    if not src.is_file():
        return False
    dropped = max(0, src.stat().st_size - limit)
    with src.open("rb") as fh:
        if dropped:
            fh.seek(dropped)
        # Bounded here and not by EOF: the stat above can under-report a log that is still being appended to.
        raw = fh.read(limit)
    # The seek lands mid-codepoint, so the decode has to be lenient.
    text = raw.decode("utf-8", errors="ignore")
    if dropped:
        text = _LOG_TRUNCATION_NOTE.format(dropped=dropped) + text
    atomic_write_text(dest, text, options=WriteOptions(make_parents=True))
    return True


def snapshot_round(session_dir: str | Path, res: dict[str, Any]) -> RoundArchive:
    """Archive one enablement round's deliverables and report what landed.

    Rounds the phase synthesises carry no task id and no deliverables, and are
    skipped rather than colliding on a shared directory.

    Args:
        session_dir: The session root directory.
        res: The ``integrate_patch`` result for an enablement round.

    Returns:
        RoundArchive: One record per deliverable that landed. A copy the size
        ceiling refused leaves no record, so no consumer is handed a path that
        resolves to nothing. Patches the round never applied are recorded under
        :data:`ROLE_PATCH_EVIDENCE`, never :data:`ROLE_PATCH`.
    """
    task_id = first_text(res.get("specialist_task_id"))
    root = Path(session_dir)
    archive = RoundArchive(root)
    if not task_id:
        return archive
    round_dir = enablement_round_dir(root, task_id)
    round_dir.mkdir(parents=True, exist_ok=True)

    copied: set[str] = set()
    for applied in res.get("patches_applied") or []:
        src = Path(str(applied))
        _archive_copy(archive, ROLE_PATCH, src, archived_patch(root, task_id, src), child_written=True)
        # Marked seen even when refused, so the sweep below does not retry it.
        copied.add(src.name)

    workspace = runs_dir(root, "specialist", task_id)
    for name, role in (("specialist_done.json", ROLE_SPECIALIST_RESULT), ("prompt.md", ROLE_PROMPT)):
        _archive_copy(archive, role, workspace / name, round_dir / name, child_written=True)

    # Disk scans include rejected output: preserve evidence, not accepted patches.
    for base in (workspace, workspace / "worktree"):
        for src in (
            *regular_files_nofollow(base, _PATCHES_DIR, (".patch",)),
            *regular_files_nofollow(base, _PATCHES_DIR, (".diff",)),
        ):
            if src.name not in copied:
                _archive_copy(
                    archive, ROLE_PATCH_EVIDENCE, src, round_dir / "attempted_patches" / src.name, child_written=True
                )
                copied.add(src.name)

    for idx, art in enumerate(res.get("artifacts_applied") or []):
        copy = archived_artifact(root, task_id, idx, str(art.get("target") or ""))
        source = first_text(art.get("source"))
        backup = first_text(art.get("backup"))
        if source:
            _archive_copy(archive, ROLE_ARTIFACT_SOURCE, Path(source), copy)
        if backup:
            _archive_copy(archive, ROLE_ARTIFACT_PREIMAGE, Path(backup), archived_preimage(copy))

    accepted_config = first_text(res.get("enablement_accepted_config_path"))
    if accepted_config:
        _archive_copy(archive, ROLE_LAUNCH_CONFIG, Path(accepted_config), round_dir / "launch_config.yaml")

    # Only a round that reached a bench has one: a rejected patch or a broken build never started a server, so an
    # absent log is normal.
    bench = res.get("bench_result")
    server_log = first_text(bench.get("server_log_path")) if isinstance(bench, dict) else ""
    if server_log and _copy_log_tail(Path(server_log), round_dir / "server.log"):
        archive.record(ROLE_SERVER_LOG, round_dir / "server.log")

    return archive


__all__ = ["archived_artifact", "archived_patch", "archived_preimage", "snapshot_round"]
