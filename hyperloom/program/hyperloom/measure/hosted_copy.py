# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Copying a hosted result's listed files out of the sandbox, again when a copy is cut short.

A transfer of the platform's file API can end with fewer (or more) bytes than the file holds and no error, or break
off mid-stream with a transport error (:class:`~hyperloom.sandbox.socket.SandboxUnavailable`). Either is one failed
copy: the byte count :meth:`~hyperloom.sandbox.socket.Sandbox.copy_out` returns is compared with the size the signed
manifest lists, and a file whose count differs, or whose copy broke off, is copied again from the same sandbox, at most
:data:`RECOPIES` more times. The copies are spaced by a backoff that doubles from :data:`BACKOFF_FIRST_SEC` up to
:data:`BACKOFF_MAX_SEC`, and no copy starts once :data:`DOWNLOAD_BUDGET_SEC` would be spent before it, so a flaky link
gets minutes to recover instead of a rerun of the whole test in a new sandbox. A file that still has not arrived whole
raises :class:`DownloadIncomplete`: the download, not the result, is what failed, and the attempt ends as an
infrastructure failure (``result_download_incomplete``) that is retried in a new sandbox. A sandbox that has ended
(:class:`~hyperloom.sandbox.socket.SandboxGone`) or a file that is not there is not copied again. Only a download whose
every count matches goes on to verification, whose refusals (size, hash, signature, a missing file) stay final.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

from hyperloom.measure.manifest import ManifestFile
from hyperloom.sandbox.socket import Sandbox, SandboxUnavailable

__all__ = [
    "BACKOFF_FIRST_SEC",
    "BACKOFF_MAX_SEC",
    "DOWNLOAD_BUDGET_SEC",
    "RECOPIES",
    "DownloadIncomplete",
    "copy_listed",
]

log = logging.getLogger(__name__)

#: How many more times a result file is copied when a copy does not bring the whole file (8 copies in all).
RECOPIES = 7
#: The wait before the first re-copy; each later wait doubles it, up to :data:`BACKOFF_MAX_SEC`.
BACKOFF_FIRST_SEC = 2.0
BACKOFF_MAX_SEC = 30.0
#: The seconds one file's copies may take, waits included: no copy starts that the budget would not cover the wait to.
DOWNLOAD_BUDGET_SEC = 900.0

#: The waits and the clock (module-level so a test can replace them without sleeping).
_sleep: Callable[[float], None] = time.sleep
_monotonic: Callable[[], float] = time.monotonic


class DownloadIncomplete(Exception):
    """A listed file none of whose copies brought the byte count the manifest lists."""

    def __init__(self, path: str, received: int, listed: int, why: str) -> None:
        super().__init__(f"{path}: {received} bytes received, the manifest lists {listed} ({why})")
        self.path, self.received, self.listed, self.why = path, received, listed, why


def backoff(recopy: int) -> float:
    """The wait before re-copy number ``recopy`` (1-based): doubling from the first wait, capped."""
    return min(BACKOFF_MAX_SEC, BACKOFF_FIRST_SEC * 2 ** (recopy - 1))


def _copy_once(handle: Sandbox, source: str, target: Path) -> tuple[int, str | None]:
    """The bytes one copy received, and ``None`` or why it broke off (a transport error, the bytes on disk counted)."""
    target.unlink(missing_ok=True)  # a copy that breaks off before it opens the target counts none of an earlier one's
    try:
        return handle.copy_out(source, target), None
    except SandboxUnavailable as exc:
        received = target.stat().st_size if target.exists() else 0
        return received, f"the transfer broke off: {type(exc).__name__}: {exc}"


def copy_listed(handle: Sandbox, files_root: str, entry: ManifestFile, target: Path) -> None:
    """Copy one listed file to ``target``; a copy that does not bring the listed size (short, long, or broken off) is
    made again after a backoff, at most :data:`RECOPIES` more times within :data:`DOWNLOAD_BUDGET_SEC`, and a file that
    still has not arrived raises :class:`DownloadIncomplete`. ``SandboxGone`` and ``FileNotFoundError`` pass through."""
    source = f"{files_root}/{entry.path}"
    started = _monotonic()
    for copy in range(1, RECOPIES + 2):
        received, broke_off = _copy_once(handle, source, target)
        if broke_off is None and received == entry.size:
            return
        why = broke_off or ("it came back short" if received < entry.size else "it came back long")
        elapsed = _monotonic() - started
        wait = backoff(copy)
        last = copy > RECOPIES or elapsed + wait >= DOWNLOAD_BUDGET_SEC
        then = "the download is incomplete" if last else f"copying it again in {wait:g} s"
        log.warning(
            "%s: copy %d received %s bytes, the manifest lists %d, %.1f s in (%s); %s",
            *(entry.path, copy, received, entry.size, elapsed, why, then),
        )
        if last:
            raise DownloadIncomplete(
                entry.path, received, entry.size, f"{copy} copies in {elapsed:.0f} s, the last: {why}"
            )
        _sleep(wait)
