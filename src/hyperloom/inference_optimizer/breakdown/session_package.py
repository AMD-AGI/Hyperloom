# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Bundle a session's consumer-facing artifacts into a single zip under the destination root.

The root is ``HYPERLOOM_SESSION_PACKAGE_DEST``, else the session's own archive (``<session dir>/archive``), on the storage
the session is on. A deployment that collects packages elsewhere names that place in the environment.

A root with the setgid bit (a group-shared archive, ``2770``) is one the accounts of one group write in turn: the directories
made below it get its mode, and every file is a new one renamed into place with that mode less the execute bits, so the
next account replaces it, never opens it (:mod:`hyperloom_common.shared_storage`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from hyperloom_common.env import env_flag
from hyperloom_common.shared_storage import (
    SHARED_DIR_MODE,
    copy_shared_file,
    make_shared_dirs,
    replace_shared_file,
    write_shared_bytes,
)
from hyperloom.common.env_safety import redact_secret_env_values
from hyperloom.common.session_files import pins_hold_credentials
from inference_suite.contracts.layout import (
    AGENTX_TIMELINE,
    CONFIG_FILE,
    GPU_METRICS,
    POWER,
    KV_METRICS,
    LAUNCH_FILE,
    PHASE_MARKS,
    REPORT_FILE,
)

from ..session.optimization_journal import JOURNAL_FILENAME
from ..session.paths import PRIVATE_SESSION_SUBDIRS, archive_root, is_path_within
from ..session.session_paths import BRINGUP_SEGMENT, ENABLEMENT_SEGMENT

log = logging.getLogger(__name__)

ENV_PACKAGE_DEST_ROOT = "HYPERLOOM_SESSION_PACKAGE_DEST"

# Also lay the curated files down loose (uncompressed, relative tree) under the dest root so a consumer can fetch one
# file without unzipping.
ENV_PACKAGE_LOOSE = "HYPERLOOM_SESSION_PACKAGE_LOOSE"

#: Subdir under the dest root where bundles land.
PACKAGE_SUBDIR = "hyperloom-session-packages"

MANIFEST_JSON_NAME = "PACKAGE_MANIFEST.json"
MANIFEST_TXT_NAME = "PACKAGE_MANIFEST.txt"
PACKAGE_SCHEMA_VERSION = 3

# The must-ship partition: durable coordinator state, the final report,
# and the source trees every bring-up observation was normalised against.
# Literal relative paths, never globs.
RESERVED_PATHS: tuple[str, ...] = (
    "storage/coordinator.db",
    "state.json",
    "manifest.json",
    "session_breakdown.json",
    "reports/final.json",
    f"reports/{BRINGUP_SEGMENT}/trees.json",
)

# Curated artifact selection, relative to session_dir.
PACKAGE_GLOBS: tuple[str, ...] = (
    # ── top-level core ────────────────────────────────────────────────
    "session_breakdown.json",
    "state.json",
    "manifest.json",
    "current_setting.sh",
    # ── final report ──────────────────────────────────────────────────
    "reports/final.json",
    # ── bring-up ladder: pinned source trees, one JSON per attempt ────
    f"reports/{BRINGUP_SEGMENT}/**",
    # ── reports/ ──────────────────────────────────────────────────────
    f"reports/{ENABLEMENT_SEGMENT}/**",
    # ── the enablement KEEP's source overlay ──────────────────────────
    # Every ``snapshot_ref`` in ``session_breakdown.json`` points in here. The
    # replay-sufficiency verdict certifies that the accepted stack's files were
    # captured; without the capture in the bundle the reference resolves to
    # nothing on the consumer's side, so a "sufficient" recipe would ship with
    # its own evidence missing. Scoped to ``enablement/`` rather than the whole
    # directory: this is the only writer under it, and a broader glob would
    # silently adopt whatever lands there next.
    f"optimization_stack/{ENABLEMENT_SEGMENT}/**",
    "reports/final.md",
    f"reports/{JOURNAL_FILENAME}",
    "reports/kernel_optimization_summary.json",
    "reports/kernel_roofline.json",
    "reports/conc_sweep_summary.json",
    f"runs/**/{KV_METRICS}",
    f"runs/**/{AGENTX_TIMELINE}",
    f"runs/**/{GPU_METRICS}",
    f"runs/**/{POWER}",
    "reports/sbd_v6/timeline/*.json",
    "reports/sbd_v6/write_warnings.jsonl",
    "reports/trace/*.jsonl",
    # ── target analysis ───────────────────────────────────────────────
    "target_analysis/target_baseline.json",
    "target_analysis/target_analysis_report.md",
    # ── coordinator DB ────────────────────────────────────────────────
    "storage/coordinator.db",
    # ── TraceLens analysis/report family (dynamic <ts>/<tl-id> subdirs) ─
    "kernel-agent/runs/**/tracelens/analysis.md",
    "kernel-agent/runs/**/tracelens/tracelens_report.json",
    "kernel-agent/runs/**/tracelens/summary.json",
    "kernel-agent/runs/**/tracelens/priority_data.json",
    "kernel-agent/runs/**/kernel_candidates.json",
    "kernel-agent/runs/**/trace_input_manifest.json",
    "kernel-agent/runs/**/tracelens/category_findings/*.md",
    "kernel-agent/runs/**/tracelens/system_findings/*.md",
    "kernel-agent/runs/**/tracelens/perf_report_csvs/*.csv",
    # ── an inference_suite round's run_dir: its client result, its report, the launch and config it ran, its phase
    # instants (small JSON; NOT the trace blobs) ─
    "runs/**/inferencex_result.json",
    f"runs/**/{REPORT_FILE}",
    f"runs/**/{LAUNCH_FILE}",
    f"runs/**/{CONFIG_FILE}",
    f"runs/**/{PHASE_MARKS}",
    "runs/gemm_tuning/**/final_report.json",
    "runs/gemm_tuning/**/best_results.json",
    "runs/specialist/**/specialist_done.json",
    "runs/recover/**/result.json",
    # ── per-attempt server logs, gzipped by the run slot. Bulky, so last ──
    "runs/**/attempts/*/server.log.gz",
)

# Hard safety caps so a pathological session can't blow up the bundle.
_MAX_FILES = 5000
_MAX_TOTAL_BYTES = 256 * 1024 * 1024  # 256 MB
# Ceiling for the reserved partition, which the caps above do not apply to.
# Exceeding it is flagged in the manifest.
_MAX_RESERVED_BYTES = 64 * 1024 * 1024  # 64 MB


def _dest_root(session_dir: Path) -> Path:
    """The destination root of ``session_dir``'s package: ``HYPERLOOM_SESSION_PACKAGE_DEST``, else the session's archive."""
    override = (os.environ.get(ENV_PACKAGE_DEST_ROOT) or "").strip()
    return Path(override) if override else archive_root(session_dir)


def _loose_enabled() -> bool:
    """Whether to also drop loose (unzipped) copies. Defaults to True."""
    return env_flag(ENV_PACKAGE_LOOSE, default=True)


# ``state.json`` keeps the operator's ``--extra-env`` values in plaintext because ``--resume`` re-exports them from
# there, so the session dir copy cannot be masked; the copy that leaves the session can.
_STATE_JSON_REL = "state.json"
_STATE_ENV_FIELDS: tuple[str, ...] = ("operator_extra_env",)


def _exported_state_bytes(path: Path) -> bytes:
    """``state.json`` as it may leave the session: every operator env pin's credential masked.

    Raises ``OSError`` when the file cannot be read or is not a JSON object, so the caller records it as not written
    rather than shipping values it could not inspect.
    """
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise OSError(f"{path.name} is not valid JSON") from exc
    if not isinstance(state, dict):
        raise OSError(f"{path.name} is not a JSON object")
    for field in _STATE_ENV_FIELDS:
        env = state.get(field)
        if isinstance(env, dict):
            state[field] = redact_secret_env_values(env)
        elif env:
            state[field] = "[REDACTED]"
    return json.dumps(state, indent=2).encode("utf-8")


def _group_mode(root: Path) -> int | None:
    """The mode asked of what is made below a destination root with the setgid bit (a group-shared archive, ``2770``):
    the root's own, never wider than the shared modes (``2775``, so never writable by others); ``None`` for a root
    without it, which is written as one account's. Whether a mode asked is given or masked by the umask is
    :mod:`hyperloom_common.shared_storage`'s to decide (:func:`~hyperloom_common.shared_storage.parent_is_shared`),
    for the archive as for the loose copies beside it."""
    try:
        info = os.stat(root)
    except OSError:
        return None
    return stat.S_IMODE(info.st_mode) & SHARED_DIR_MODE if info.st_mode & stat.S_ISGID else None


#: The zip below a root of one account's, as ``mkstemp`` made it before.
_PRIVATE_ZIP_MODE = 0o600


def _make_dirs(path: Path, shared: int | None) -> None:
    if shared is None:
        path.mkdir(parents=True, exist_ok=True)
    else:
        make_shared_dirs(path, mode=shared)


def _file_mode(shared: int) -> int:
    return shared & 0o666


def _copy_loose_tree(
    included: list[tuple[Path, str, int]],
    loose_dir: Path,
    shared: int | None = None,
) -> tuple[list[tuple[str, int]], list[str]]:
    """Copy each included file into ``loose_dir`` preserving its relative tree; below a root the group shares
    (``shared``, :func:`_group_mode`) each one replaces what is there by rename."""
    _make_dirs(loose_dir, shared)
    copied: list[tuple[str, int]] = []
    failed: list[str] = []
    for src, rel, sz in included:
        dst = loose_dir / rel
        try:
            _make_dirs(dst.parent, shared)
            if rel == _STATE_JSON_REL:
                data = _exported_state_bytes(src)
                if shared is None:
                    dst.write_bytes(data)
                else:
                    write_shared_bytes(dst, data, mode=_file_mode(shared))
                sz = len(data)
            elif shared is None:
                shutil.copy2(src, dst)
            else:
                copy_shared_file(src, dst, mode=_file_mode(shared))
            copied.append((rel, sz))
        except OSError:
            failed.append(rel)
            log.warning("session package: failed to copy loose file %s", rel)
    return copied, failed


def _write_loose_manifest(loose_dir: Path, manifest: dict, shared: int | None = None) -> None:
    """Write the manifest pair describing the loose tree."""
    try:
        for name, text in (
            (MANIFEST_JSON_NAME, json.dumps(manifest, indent=2)),
            (MANIFEST_TXT_NAME, _manifest_text(manifest)),
        ):
            if shared is None:
                (loose_dir / name).write_text(text, encoding="utf-8")
            else:
                write_shared_bytes(loose_dir / name, text.encode("utf-8"), mode=_file_mode(shared))
    except OSError:
        log.warning("session package: failed to write loose manifest")


_DATABASE_REL = "storage/coordinator.db"


def _holds_credential(session_dir: Path) -> bool:
    """Whether the operator's pins hold a credential (those ``state.json`` records and those this run exports): the bus
    stores the launches that carry them, so the coordinator database then never leaves the session. A ``state.json``
    that cannot be read counts as holding one."""
    try:
        state = json.loads((session_dir / _STATE_JSON_REL).read_text(encoding="utf-8"))
    except FileNotFoundError:
        state = {}
    except (OSError, ValueError):
        return True
    return pins_hold_credentials(state if isinstance(state, dict) else {})


def _is_packageable(path: Path, session_dir: Path) -> bool:
    """Whether ``path`` is a regular file resolving inside ``session_dir``."""
    return is_path_within(path, session_dir) and path.is_file()


def _iter_session_files(session_dir: Path) -> list[Path]:
    """All files under session_dir (one walk), so glob matching is a single pass instead of N globs each re-walking the tree."""
    out: list[Path] = []
    for dp, dn, fn in os.walk(session_dir):
        if Path(dp) == session_dir:
            dn[:] = [d for d in dn if d not in PRIVATE_SESSION_SUBDIRS]
        for f in fn:
            out.append(Path(dp) / f)
    return out


def _select(session_dir: Path) -> tuple[list[Path], list[str], list[str]]:
    """Return (matched absolute paths, unmatched globs, refused paths).

    The returned paths are in packing priority order: :data:`RESERVED_PATHS`
    first in its own order, then every other match in :data:`PACKAGE_GLOBS`
    order, sorted by relative path within a single pattern.

    A glob is reported "unmatched" only when it selected zero files; one
    whose matches all failed the session boundary, or were already taken by
    :data:`RESERVED_PATHS`, still counts as a hit. The coordinator database of
    a session that holds a credential is never selected.

    Args:
        session_dir: Session directory whose files are matched against the
            reserved paths and the package globs.

    Returns:
        A tuple of the matched absolute paths in priority order, the
        patterns that matched nothing, and the relative paths refused by
        the boundary check.
    """
    by_rel = {p.relative_to(session_dir).as_posix(): p for p in _iter_session_files(session_dir)}
    if _DATABASE_REL in by_rel and _holds_credential(session_dir):
        del by_rel[_DATABASE_REL]

    matched: list[Path] = []
    seen: set[Path] = set()
    refused: set[str] = set()

    def _admit(path: Path, rel: str) -> None:
        """Take ``path`` unless it fails the boundary check or is a dup."""
        if not _is_packageable(path, session_dir):
            refused.add(rel)
            log.warning(
                "session package: refusing %s (not a regular file inside the session)",
                rel,
            )
            return
        if path not in seen:
            seen.add(path)
            matched.append(path)

    for rel in RESERVED_PATHS:
        path = by_rel.get(rel)
        if path is not None:
            _admit(path, rel)

    unmatched_globs: list[str] = []
    for pattern in PACKAGE_GLOBS:
        hits = sorted(rel for rel in by_rel if _glob_match(rel, pattern))
        if not hits:
            unmatched_globs.append(pattern)
            continue
        for rel in hits:
            _admit(by_rel[rel], rel)
    return matched, unmatched_globs, sorted(refused)


def _segment_regex(segment: str) -> str:
    """Translate one glob segment to a regex that cannot cross ``/``.

    Args:
        segment: A single ``/``-delimited component of a glob pattern.

    Returns:
        A regex source string matching that component and nothing else.
    """
    out: list[str] = []
    for ch in segment:
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(ch))
    return "".join(out)


@lru_cache(maxsize=256)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a package glob into an anchored regex.

    ``*`` and ``?`` stay inside one path segment; ``**`` spans zero or more
    whole directories, which is neither of the things ``fnmatch`` does.

    Args:
        pattern: Glob pattern relative to the session dir.

    Returns:
        A compiled, fully anchored regex for that pattern.
    """
    parts = pattern.split("/")
    out: list[str] = []
    for i, seg in enumerate(parts):
        last = i == len(parts) - 1
        if seg == "**":
            # Trailing ``**`` takes the whole remaining path; an interior one
            # takes zero or more whole directories.
            out.append(".*" if last else "(?:[^/]+/)*")
        else:
            out.append(_segment_regex(seg))
            if not last:
                out.append("/")
    return re.compile("".join(out) + r"\Z")


def _glob_match(rel: str, pattern: str) -> bool:
    """Whether ``rel`` matches ``pattern``, with ``**`` spanning ``/``.

    Args:
        rel: POSIX-style relative path to test.
        pattern: Glob pattern, possibly containing ``**``.

    Returns:
        ``True`` when ``rel`` matches ``pattern``.
    """
    return _compile_glob(pattern).match(rel) is not None


@dataclass(frozen=True)
class PackPlan:
    """What the curated selection and the caps decided for one session's package.

    Shared by every manifest of that package; only what each copy actually
    wrote differs between them.
    """

    session_dir: Path
    session_id: str
    missing_globs: list[str]
    truncated: bool = False
    dropped_files: list[str] | None = None
    refused_files: list[str] | None = None
    reserved_overflow: bool = False


def _build_manifest(plan: PackPlan, included: list[tuple[str, int]], failed_files: list[str] | None = None) -> dict:
    """Build the manifest dict describing a session package."""
    total = sum(sz for _, sz in included)
    dropped = list(plan.dropped_files or [])
    failed = list(failed_files or [])
    refused = list(plan.refused_files or [])
    truncated = plan.truncated
    return {
        "schema_version": PACKAGE_SCHEMA_VERSION,
        "packaged_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_id": plan.session_id,
        "session_dir": str(plan.session_dir),
        "included_count": len(included),
        "included_total_bytes": total,
        "included_files": [{"path": rel, "bytes": sz} for rel, sz in included],
        "unmatched_globs": plan.missing_globs,
        "selection_globs": list(PACKAGE_GLOBS),
        "reserved_paths": list(RESERVED_PATHS),
        # True when a cap dropped something selected (consult dropped_files);
        # the caps skip a file and keep packing.
        "truncated": truncated,
        # True only when the must-ship partition exceeded its own ceiling.
        "reserved_overflow": plan.reserved_overflow,
        "dropped_files": dropped,
        # Selected but absent: writes that failed, and entries refused for resolving outside the session or not being
        # regular files.
        "failed_files": failed,
        "refused_files": refused,
        # One flag a consumer can gate on instead of checking each list.
        "complete": not (truncated or dropped or failed or refused),
    }


def _manifest_text(manifest: dict) -> str:
    """Render a manifest dict as a human-readable text summary."""
    lines = [
        "Hyperloom session artifact package",
        f"  session_id   : {manifest.get('session_id') or '?'}",
        f"  packaged_at  : {manifest.get('packaged_at_utc')}",
        f"  source dir   : {manifest.get('session_dir')}",
        f"  files        : {manifest.get('included_count')}",
        f"  total bytes  : {manifest.get('included_total_bytes')}",
        f"  complete     : {manifest.get('complete')}",
        f"  truncated    : {manifest.get('truncated')}",
        "",
        "Included files (verified written):",
    ]
    if manifest.get("reserved_overflow"):
        lines.insert(
            1,
            "  !! RESERVED PARTITION OVERFLOWED — a must-ship artifact is MISSING",
        )
    for entry in manifest.get("included_files") or []:
        lines.append(f"  + {entry['path']}  ({entry['bytes']} B)")
    dropped = manifest.get("dropped_files") or []
    if dropped:
        lines.append("")
        lines.append("DROPPED (bundle hit size/count cap — package is INCOMPLETE):")
        for d in dropped:
            lines.append(f"  ! {d}")
    failed = manifest.get("failed_files") or []
    if failed:
        lines.append("")
        lines.append("FAILED TO WRITE (selected but NOT in this package):")
        for f in failed:
            lines.append(f"  ! {f}")
    refused = manifest.get("refused_files") or []
    if refused:
        lines.append("")
        lines.append("REFUSED (not a regular file inside the session; NOT in this package):")
        for r in refused:
            lines.append(f"  ! {r}")
    missing = manifest.get("unmatched_globs") or []
    if missing:
        lines.append("")
        lines.append("Selection patterns that matched nothing (informational):")
        for g in missing:
            lines.append(f"  - {g}")
    lines.append("")
    return "\n".join(lines)


def _pack(
    session_dir: Path,
    matched: list[Path],
) -> tuple[list[tuple[Path, str, int]], bool, bool, list[str], int]:
    """Apply the safety caps to a priority-ordered selection.

    The reserved set is packed against its own ceiling; everything else
    against the bundle caps. A file that does not fit is skipped rather
    than ending the pack.

    Args:
        session_dir: Resolved session root, used to derive relative paths.
        matched: Selected absolute paths in packing priority order.

    Returns:
        A tuple of the ``(path, relative path, size)`` triples to write,
        whether a cap dropped anything, whether the reserved partition
        blew its own ceiling, the dropped relative paths, and the total
        byte size of the triples.
    """
    reserved = set(RESERVED_PATHS)
    selected: list[tuple[Path, str, int]] = []
    reserved_bytes = 0
    optional_bytes = 0
    optional_count = 0
    truncated = False
    reserved_overflow = False
    dropped: list[str] = []

    for path in matched:
        rel = path.relative_to(session_dir).as_posix()
        try:
            size = path.stat().st_size
        except OSError:
            # Vanished between the walk and here; the write would fail anyway.
            log.warning("session package: cannot stat %s, skipping", rel)
            continue

        if rel in reserved:
            if reserved_bytes + size > _MAX_RESERVED_BYTES:
                reserved_overflow = True
                truncated = True
                dropped.append(rel)
                log.error(
                    "session package: MUST-SHIP artifact %s (%d bytes) does not fit "
                    "the reserved ceiling of %d bytes — the bundle is missing an "
                    "artifact a post-mortem needs.",
                    rel,
                    size,
                    _MAX_RESERVED_BYTES,
                )
                continue
            selected.append((path, rel, size))
            reserved_bytes += size
            continue

        if optional_count >= _MAX_FILES or optional_bytes + size > _MAX_TOTAL_BYTES:
            truncated = True
            dropped.append(rel)
            continue
        selected.append((path, rel, size))
        optional_bytes += size
        optional_count += 1

    if dropped:
        log.warning(
            "session package: hit size/count cap, dropped %d file(s) "
            "(included=%d, bytes=%d). Manifest flagged truncated=true.",
            len(dropped),
            len(selected),
            reserved_bytes + optional_bytes,
        )
    return selected, truncated, reserved_overflow, dropped, reserved_bytes + optional_bytes


def deliverable(session_dir: Path | str, expected: Iterable[tuple[str, str]]) -> set[tuple[str, str]]:
    """Return which of ``expected``'s payloads this bundle would hand a consumer.

    ``expected`` pairs each session-relative path with the sha256 its recorder
    took of it, or ``""`` where none was taken; the same path may appear under
    two digests, and at most one of them can be satisfied by what is on disk. A
    payload is deliverable when the curated selection matches its path, the
    session holds it as a regular file resolving inside itself, it alone fits
    the byte cap, and -- where a digest was recorded -- the bytes still hash to
    it.

    Judged against what this session would actually ship, by running the same
    selection and the same caps the packer runs, not against the per-file
    ceiling alone. The budget is spent in selection order and unrelated files
    sorted ahead of a payload do consume it: a payload the cap drops is a
    payload the consumer will not have, and reporting it deliverable would ship
    a ``sufficient`` recipe with its own evidence missing. A refusal here is not
    over content the recipe does not name -- it is over bytes it names and will
    not get.
    """
    try:
        sd = Path(session_dir).resolve()
    except OSError:
        log.debug("session package: deliverable scan failed for %s", session_dir, exc_info=True)
        return set()
    try:
        matched, _unmatched, _refused = _select(sd)
        packed, _truncated, _overflow, _dropped, _total = _pack(sd, matched)
    except OSError:
        log.debug("session package: deliverable pack simulation failed for %s", sd, exc_info=True)
        return set()
    shipping = {rel for _path, rel, _size in packed}
    out: set[tuple[str, str]] = set()
    for raw_path, raw_digest in expected:
        rel = str(raw_path).strip("/")
        if rel not in shipping:
            continue
        candidate = sd / rel
        digest = str(raw_digest or "")
        if _digest_matches(candidate, digest):
            out.add((rel, digest))
    return out


def _digest_matches(path: Path, expected_sha256: str) -> bool:
    """Whether ``path`` still hashes to the digest its recorder took, if any."""
    if not expected_sha256:
        return True
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha256
    except OSError:
        log.debug("session package: could not re-read %s to verify its digest", path, exc_info=True)
        return False


def package_session_artifacts(
    session_dir: Path | str,
    *,
    session_id: str = "",
) -> Path | None:
    """Bundle curated artifacts of ``session_dir`` into one zip under the dest root (default ``<session_dir>/archive``)."""
    sd = Path(session_dir).resolve()
    if not sd.is_dir():
        log.warning("session package skipped: session_dir not a dir: %s", sd)
        return None

    sid = (session_id or "").strip() or sd.name
    matched, missing_globs, refused = _select(sd)
    if not matched:
        log.warning("session package skipped: no artifacts matched in %s", sd)
        return None

    selected, truncated, reserved_overflow, dropped, total = _pack(sd, matched)
    plan = PackPlan(
        session_dir=sd,
        session_id=sid,
        missing_globs=missing_globs,
        truncated=truncated,
        dropped_files=dropped,
        refused_files=refused,
        reserved_overflow=reserved_overflow,
    )

    root = _dest_root(sd)
    shared = _group_mode(root)
    out_dir = root / PACKAGE_SUBDIR
    _make_dirs(out_dir, shared)
    target = out_dir / f"{sid}.zip"

    # Atomic write: build into a new zip beside the target, then rename it over the target. Its mode is decided as the
    # loose copies' is: the root's below shared storage, else masked by the umask; one account's own stays 0600.
    zip_mode = _PRIVATE_ZIP_MODE if shared is None else _file_mode(shared)
    with (
        replace_shared_file(target, mode=zip_mode) as handle,
        zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as zf,
    ):
        written, write_failures = _write_zip_members(zf, selected)
        # Built here so it describes the members that exist, not the ones that were selected.
        manifest = _build_manifest(plan, written, write_failures)
        zf.writestr(MANIFEST_JSON_NAME, json.dumps(manifest, indent=2))
        zf.writestr(MANIFEST_TXT_NAME, _manifest_text(manifest))

    log.info(
        "session package: wrote %s (%d files, %d bytes pre-zip, complete=%s)",
        target,
        len(written),
        total,
        manifest["complete"],
    )

    # Also lay the same files down loose (uncompressed, original tree) straight under the dest root so a consumer
    # can grab one file without unzip.
    if _loose_enabled():
        try:
            copied, loose_failures = _copy_loose_tree(selected, root, shared)
            _write_loose_manifest(root, _build_manifest(plan, copied, loose_failures), shared)
            log.info(
                "session package: copied %d loose files into %s",
                len(copied),
                root,
            )
        except OSError:
            log.exception("session package: loose copy failed (non-fatal)")

    return target


def _write_zip_members(
    zf: zipfile.ZipFile,
    selected: list[tuple[Path, str, int]],
) -> tuple[list[tuple[str, int]], list[str]]:
    """Add the selected files to ``zf``; return the ``(rel, size)`` written and the rels that failed."""
    written: list[tuple[str, int]] = []
    write_failures: list[str] = []
    for p, rel, sz in selected:
        try:
            if rel == _STATE_JSON_REL:
                data = _exported_state_bytes(p)
                zf.writestr(rel, data)
                sz = len(data)
            else:
                zf.write(p, arcname=rel)
            written.append((rel, sz))
        except OSError:
            write_failures.append(rel)
            log.warning("session package: failed to add %s", rel)
    return written, write_failures
