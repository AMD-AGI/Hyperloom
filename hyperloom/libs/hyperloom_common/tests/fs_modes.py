# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Directory modes and umasks the tests of shared storage set up."""

from __future__ import annotations

import contextlib
import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest


def setgid_dir(path: Path, mode: int = 0o2775) -> Path:
    """``path``, made when missing, with the setgid ``mode`` (by default storage set up to be shared: setgid,
    group-writable, closed to others); the test is skipped where the filesystem does not keep the setgid bit."""
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(mode)
    if not path.stat().st_mode & stat.S_ISGID:
        pytest.skip("this filesystem does not keep the setgid bit for the test user")
    return path


@contextlib.contextmanager
def umasked(mask: int) -> Iterator[None]:
    """This process's umask is ``mask`` inside the block and what it was after."""
    previous = os.umask(mask)
    try:
        yield
    finally:
        os.umask(previous)
