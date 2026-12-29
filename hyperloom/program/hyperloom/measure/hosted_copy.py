# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Copying a hosted result's listed files out of the sandbox, each checked against the size its manifest lists.

The byte count :meth:`~hyperloom.sandbox.socket.Sandbox.copy_out` returns is compared with the size the signed manifest
lists. A file whose count differs raises :class:`DownloadIncomplete`: the download, not the result, is what failed, and
the attempt ends as an infrastructure failure (``result_download_incomplete``) that is retried in a new sandbox. Only a
download whose every count matches goes on to verification, whose refusals (size, hash, signature, a missing file) stay
final.
"""

from __future__ import annotations

from pathlib import Path

from hyperloom.measure.manifest import ManifestFile
from hyperloom.sandbox.socket import Sandbox

__all__ = [
    "DOWNLOAD_BUDGET_SEC",
    "DownloadIncomplete",
    "copy_listed",
]

#: The seconds a sandbox is kept alive for, on top of the slack, while its result is copied out of it.
DOWNLOAD_BUDGET_SEC = 900.0


class DownloadIncomplete(Exception):
    """A listed file whose copy brought another byte count than the manifest lists."""

    def __init__(self, path: str, received: int, listed: int) -> None:
        super().__init__(f"{path}: {received} bytes received, the manifest lists {listed}")
        self.path, self.received, self.listed = path, received, listed


def copy_listed(handle: Sandbox, files_root: str, entry: ManifestFile, target: Path) -> None:
    """Copy one listed file to ``target``; a copy that does not bring the listed size raises
    :class:`DownloadIncomplete`."""
    received = handle.copy_out(f"{files_root}/{entry.path}", target)
    if received != entry.size:
        raise DownloadIncomplete(entry.path, received, entry.size)
