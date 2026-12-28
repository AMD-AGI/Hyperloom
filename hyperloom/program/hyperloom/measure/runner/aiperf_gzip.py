# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Gzip the replay client's large diagnostic exports before the output is inventoried.

aiperf writes two exports into a round's ``aiperf_artifacts`` that only a person diagnosing the round reads: its copy of
the engine's ``/metrics`` (``server_metrics_export.json``, hundreds of MB on a long round) and its per-slice summary
(``profile_export_aiperf_timeslices.csv`` / ``.json``). The only reader in the sandbox, the round's KV telemetry, has
read the first by the time the test returns; nothing on the host reads either. Downloading them uncompressed is most of
a result's bytes, so each is replaced with ``<name>.gz`` before the inventory hashes and signs what is on disk. The
exports the host reads (``profile_export.jsonl``, ``profile_export_aiperf.json``, ``logs/aiperf.log``) are left as they
are.
"""

from __future__ import annotations

import gzip
import os
import shutil
from pathlib import Path

__all__ = ["AIPERF_DIAGNOSTICS", "GZIP_SUFFIX", "gzip_aiperf_diagnostics", "gzip_in_place"]

GZIP_SUFFIX = ".gz"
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


def gzip_in_place(path: Path) -> bool:
    """Replace the regular file ``path`` with ``<path>.gz`` (level 6, read in pieces: the file can be larger than
    memory). Nothing is done, and ``False`` returned, when ``path`` is a link or ``<path>.gz`` already exists. When the
    write fails the partial ``<path>.gz`` is removed, ``path`` kept, and the error raised."""
    target = path.with_name(path.name + GZIP_SUFFIX)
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


def gzip_aiperf_diagnostics(files_dir: Path) -> list[str]:
    """Gzip every :data:`AIPERF_DIAGNOSTICS` export below ``files_dir``; the relative paths of those gzipped. Links are
    neither followed nor touched (the inventory refuses them); an export that cannot be written is kept as it is."""
    root = Path(files_dir)
    if root.is_symlink():
        return []
    done = []
    for current, _, names in os.walk(root):
        for name in sorted(AIPERF_DIAGNOSTICS.intersection(names)):
            path = Path(current, name)
            if path.is_file() and not path.is_symlink() and _gzip_kept(path):
                done.append(str(path.relative_to(root)))
    return sorted(done)


def _gzip_kept(path: Path) -> bool:
    """:func:`gzip_in_place`, the export left as it is when it cannot be (a full disk): it is only a diagnostic, and a
    failed write must not cost the round's result."""
    try:
        return gzip_in_place(path)
    except OSError:
        return False
