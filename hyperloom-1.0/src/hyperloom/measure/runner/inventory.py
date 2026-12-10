# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""List the files a test left in the output directory, with their sizes and hashes."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from hyperloom.measure import fsafe
from hyperloom.measure.failures import OUTPUT_TOO_LARGE, UNSAFE_OUTPUT
from hyperloom.measure.manifest import RESERVED_NAMES, ManifestFile

__all__ = [
    "OutputRejected",
    "drop_agentx_runtime",
    "inventory",
]


#: Where the replay client of an AgentX round is installed, inside the round's workspace: a Python environment
#: with links and the wheels it downloaded. It is the tool's installation, not a result of the test.
AGENTX_RUNTIME_DIR = ".agentx-runtime"


class OutputRejected(Exception):
    """The output cannot be listed: it holds a link or special file, or it is larger than the sheet allows."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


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


def inventory(files_dir: Path, *, max_total_bytes: int) -> tuple[ManifestFile, ...]:
    """Every regular file below ``files_dir``, hashed through the descriptor that was checked.

    Raises:
        OutputRejected: ``unsafe_output`` for a symlink or special file anywhere below, ``output_too_large`` when the
            files add up to more than ``max_total_bytes``.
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
