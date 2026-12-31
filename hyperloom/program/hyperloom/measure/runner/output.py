# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Make the files a test left what its result may carry, and list them with their sizes and hashes.

The result's manifest lists every file below the output directory, and the result is refused when they add up to more
than the sheet allows (``max_total_bytes``, 4 GiB by default) or hold a link. Before the list is made, what is no
result of the test is taken out and what is only a diagnosis of it is made small, in this order:

1. The replay client's installation in an AgentX workspace (:func:`drop_agentx_runtime`) is removed: a Python
   environment with links and downloaded wheels, the tool's and not the test's.
2. aiperf's diagnostic exports (:func:`gzip_aiperf_diagnostics`) are gzipped. Its copy of the engine's ``/metrics``
   (``server_metrics_export.json``, hundreds of MB on a long round) and its per-slice summaries are read only by a
   person diagnosing the round; the one reader in the sandbox, the round's KV telemetry, has read the first by the
   time the test returns. The exports the host reads (``profile_export.jsonl``, ``profile_export_aiperf.json``,
   ``logs/aiperf.log``) stay as they are.
3. A profile's traces (:func:`fit_traces`), when the output is over the cap: every trace written uncompressed is
   gzipped (the trace analysis reads ``.json.gz`` as it reads ``.json``), and if that is not enough only the traces of
   the primary rank are kept (rank 0 of each parallel dimension a file's path states): the steady-state window every
   rank records is the same program, and the analysis reads one rank. What was done is recorded in
   :data:`TRACE_FIT_FILE` below the output directory.
4. A failed test's output (:func:`fit_failed_output`), when it is over the cap: its verdict is decided before the
   list is made and its files only diagnose it, so its largest are left out rather than the whole result; the logs
   and records the failure is read from are kept, the logs cut to their end if they alone are over the cap.

:func:`signed_files` does steps 2 to 4 and makes the list (:func:`inventory`). An output still over the cap after
them, and any link or special file, is refused there. Links are neither followed nor touched by any step.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
from pathlib import Path

from hyperloom.measure import fsafe
from hyperloom.measure.failures import OUTPUT_TOO_LARGE, UNSAFE_OUTPUT
from hyperloom.measure.live_log import LIVE_LOGS
from hyperloom.measure.manifest import RESERVED_NAMES, ManifestFile
from hyperloom.measure.profile_traces import PROFILE_DIR, is_trace_file
from hyperloom.measure.runner.rounds import ROUNDS_FILE
from hyperloom.measure.runner.service import RunnerFailure
from inference_suite.contracts.layout import REPORT_FILE, SERVER_LOG, RunLayout

__all__ = [
    "AIPERF_DIAGNOSTICS",
    "TRACE_FIT_FILE",
    "OutputRejected",
    "drop_agentx_runtime",
    "fit_failed_output",
    "fit_traces",
    "gzip_aiperf_diagnostics",
    "gzip_in_place",
    "inventory",
    "signed_files",
]

#: Where the replay client of an AgentX round is installed, inside the round's workspace.
AGENTX_RUNTIME_DIR = ".agentx-runtime"
_GZIP_SUFFIX = ".gz"
#: The exports gzipped wherever they are below the output: no reader outside the round's own telemetry.
AIPERF_DIAGNOSTICS = frozenset(
    {
        "server_metrics_export.json",
        "profile_export_aiperf_timeslices.csv",
        "profile_export_aiperf_timeslices.json",
    }
)
_LEVEL = 6
_CHUNK = 1 << 20
#: The record of what was done to fit the traces, below the output directory (not a trace: its name ends otherwise).
TRACE_FIT_FILE = "trace_fit.record"
#: A rank a trace's path below the profile states, a word of its own: SGLang's ``<id>-TP-1-DP-0``, vLLM's
#: ``dp0_pp0_tp1_pcp0_dcp0_ep1_rank1`` or ``rank1``, ATOM's directory ``rank_1``.
_RANK = re.compile(r"(?<![^-_./])(?:TP|DP|EP|PP|PCP|DCP|RANK)[-_]?(\d+)(?![^-_./])", re.IGNORECASE)
_LAYOUT = RunLayout(Path())
#: The logs a failed test is classified and diagnosed from (``log_causes.failure_logs``, ``live_log``): cut to their
#: end when they alone are over the cap, never left out.
_FAILURE_LOGS = frozenset({SERVER_LOG, *LIVE_LOGS, _LAYOUT.client_stderr.name, _LAYOUT.eval_stderr.name})
#: The records the host reads a result's rounds and failed step from (``hosted``): small, and kept whole.
_FAILURE_RECORDS = frozenset({REPORT_FILE, ROUNDS_FILE})


class OutputRejected(RunnerFailure):
    """The output cannot be listed: it holds a link or special file, or it is larger than the sheet allows."""


def drop_agentx_runtime(files_dir: Path) -> None:
    """Remove the replay client's installation from every AgentX workspace below ``files_dir``.

    A link in its place, or an output directory that is itself a link, is left for :func:`inventory` to refuse.
    """
    if files_dir.is_symlink():
        return
    for current, directories, _ in os.walk(files_dir):
        if AGENTX_RUNTIME_DIR in directories:
            directories.remove(AGENTX_RUNTIME_DIR)
            installation = Path(current, AGENTX_RUNTIME_DIR)
            if not installation.is_symlink():
                shutil.rmtree(installation)


def _regular_files(root: Path) -> list[Path]:
    """Every regular file below ``root``, links neither followed nor counted."""
    found = []
    for current, _, names in os.walk(root):
        for name in names:
            path = Path(current, name)
            if path.is_file() and not path.is_symlink():
                found.append(path)
    return found


def _total_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in _regular_files(root))


def gzip_in_place(path: Path) -> bool:
    """Replace the regular file ``path`` with ``<path>.gz`` (level 6, no name and no time in it, read in pieces: the
    file can be larger than memory). Nothing is done, and ``False`` returned, when ``path`` is a link or cannot be
    opened, or ``<path>.gz`` already exists. When the write fails the partial ``<path>.gz`` is removed, ``path`` kept,
    and the error raised."""
    target = path.with_name(path.name + _GZIP_SUFFIX)
    try:
        source_fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    with os.fdopen(source_fd, "rb") as source:
        try:
            raw = open(target, "xb")
        except FileExistsError:
            return False
        try:
            with raw, gzip.GzipFile(filename="", mode="wb", compresslevel=_LEVEL, fileobj=raw, mtime=0) as sink:
                shutil.copyfileobj(source, sink, length=_CHUNK)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    path.unlink()
    return True


def _gzip_kept(path: Path) -> bool:
    """:func:`gzip_in_place`, the export left as it is when it cannot be written (a full disk): it is only a
    diagnostic, and a failed write must not cost the round's result."""
    try:
        return gzip_in_place(path)
    except OSError:
        return False


def gzip_aiperf_diagnostics(files_dir: Path) -> list[str]:
    """Gzip every :data:`AIPERF_DIAGNOSTICS` export below ``files_dir``; the relative paths of those gzipped, sorted.
    Nothing is done below an output directory that is itself a link."""
    root = Path(files_dir)
    if root.is_symlink():
        return []
    exports = [path for path in _regular_files(root) if path.name in AIPERF_DIAGNOSTICS]
    return sorted(str(path.relative_to(root)) for path in exports if _gzip_kept(path))


def fit_traces(files_dir: Path, max_total_bytes: int) -> str | None:
    """Fit the traces below ``files_dir/profile`` so the output is at most ``max_total_bytes``, as far as compressing
    them and keeping the primary rank's can; a note of what was done, ``None`` when nothing was needed."""
    root = Path(files_dir)
    profile = root / PROFILE_DIR
    before = _total_bytes(root)
    if before <= max_total_bytes or not profile.is_dir() or profile.is_symlink():
        return None
    compressed = _compress(profile)
    record: dict[str, object] = {"max_total_bytes": max_total_bytes, "bytes_before": before, "compressed": compressed}
    dropped: list[str] = []
    if _total_bytes(root) > max_total_bytes:
        dropped = _drop_secondary_ranks(profile)
        record["dropped_secondary_ranks"] = dropped
    after = _total_bytes(root)
    record["bytes_after"] = after
    (root / TRACE_FIT_FILE).write_text(json.dumps(record, sort_keys=True, indent=1), encoding="utf-8")
    fits = "fits" if after <= max_total_bytes else "still does not fit"
    return (
        f"the profile's output was {before} bytes, over the cap of {max_total_bytes}: {len(compressed)} "
        f"trace(s) compressed, {len(dropped)} trace(s) of secondary ranks dropped, {after} bytes now "
        f"({fits}; {TRACE_FIT_FILE})"
    )


def _compress(profile: Path) -> list[str]:
    """Gzip every uncompressed trace below ``profile`` in place; the relative paths of those compressed."""
    traces = [path for path in sorted(_regular_files(profile)) if is_trace_file(path.name)]
    return [
        str(path.relative_to(profile))
        for path in traces
        if not path.name.endswith(_GZIP_SUFFIX) and gzip_in_place(path)
    ]


def _is_primary(name: str) -> bool:
    """Whether a trace file is of rank 0 in every parallel dimension its path states (a path that states none is)."""
    return all(int(rank) == 0 for rank in _RANK.findall(name))


def _drop_secondary_ranks(profile: Path) -> list[str]:
    """Remove the traces below ``profile`` that are not the primary rank's, when one that is remains; those removed."""
    traces = [path for path in sorted(_regular_files(profile)) if is_trace_file(path.name)]
    named = [(path, str(path.relative_to(profile))) for path in traces]
    if not any(_is_primary(name) for _, name in named):
        return []
    secondary = [(path, name) for path, name in named if not _is_primary(name)]
    for path, _ in secondary:
        path.unlink()
    return [name for _, name in secondary]


def fit_failed_output(files_dir: Path, max_total_bytes: int) -> str | None:
    """Fit a failed test's output under ``max_total_bytes``: remove its largest files, one at a time, but never one the
    failure is read from (:data:`_FAILURE_LOGS`, :data:`_FAILURE_RECORDS`); then, while still over, cut the largest of
    those logs to its end, where the crash is. A note of what was done, ``None`` when nothing was needed."""
    sized = sorted(((path.stat().st_size, path) for path in _regular_files(files_dir)), reverse=True)
    excess = sum(size for size, _ in sized) - max_total_bytes
    done = []
    for size, path in sized:
        if excess <= 0:
            break
        if path.name in _FAILURE_LOGS | _FAILURE_RECORDS:
            continue
        path.unlink()
        done.append(f"left out {path.relative_to(files_dir)} ({size} bytes)")
        excess -= size
    for size, path in sized:
        if excess <= 0:
            break
        if path.name in _FAILURE_LOGS:
            kept = max(size - excess, 0)
            _keep_tail(path, kept)
            done.append(f"cut {path.relative_to(files_dir)} to its last {kept} of {size} bytes")
            excess -= size - kept
    if not done:
        return None
    return f"the failed test's output was over the cap of {max_total_bytes} bytes: {'; '.join(done)}"


def _keep_tail(path: Path, kept: int) -> None:
    """Replace ``path`` with its last ``kept`` bytes, copied in pieces: the log can be larger than memory."""
    scratch = path.with_name(path.name + ".tail")
    with path.open("rb") as source, scratch.open("wb") as sink:
        source.seek(-kept, os.SEEK_END)
        shutil.copyfileobj(source, sink, length=_CHUNK)
    os.replace(scratch, path)


def inventory(files_dir: Path, *, max_total_bytes: int) -> tuple[ManifestFile, ...]:
    """Every regular file below ``files_dir``, hashed through the descriptor that was checked.

    Raises:
        OutputRejected: ``unsafe_output`` for a symlink or special file anywhere below or a name the bundle owns,
            ``output_too_large`` when the files add up to more than ``max_total_bytes``.
    """
    try:
        root_fd = fsafe.open_root(files_dir)
    except (fsafe.UnsafeEntry, fsafe.MissingEntry) as exc:
        raise OutputRejected(UNSAFE_OUTPUT, f"the output directory is not usable: {exc}") from exc
    entries: list[ManifestFile] = []
    total = 0
    try:
        for relative in fsafe.walk_regular_files(root_fd):
            if relative in RESERVED_NAMES:
                raise OutputRejected(UNSAFE_OUTPUT, f"{relative} is a name the bundle owns")
            fd = fsafe.open_beneath(root_fd, relative)
            try:
                sha256, size = fsafe.sha256_and_size(fd)
            finally:
                os.close(fd)
            total += size
            if total > max_total_bytes:
                raise OutputRejected(OUTPUT_TOO_LARGE, f"the output exceeds {max_total_bytes} bytes")
            entries.append(ManifestFile(relative, size, sha256))
    except fsafe.UnsafeEntry as exc:
        raise OutputRejected(UNSAFE_OUTPUT, str(exc)) from exc
    finally:
        os.close(root_fd)
    return tuple(entries)


def signed_files(files_dir: Path, max_total_bytes: int, *, failed: bool) -> tuple[tuple[ManifestFile, ...], list[str]]:
    """The files below ``files_dir`` as the manifest lists them, and the notes of what was done to fit them under
    ``max_total_bytes``: aiperf's diagnostic exports gzipped, a profile's traces fitted and, for a test that
    ``failed``, its largest files left out.

    Raises:
        OutputRejected: The output still cannot be listed (:func:`inventory`).
    """
    gzip_aiperf_diagnostics(files_dir)
    notes = [fit_traces(files_dir, max_total_bytes)]
    if failed:
        notes.append(fit_failed_output(files_dir, max_total_bytes))
    return inventory(files_dir, max_total_bytes=max_total_bytes), [note for note in notes if note]
