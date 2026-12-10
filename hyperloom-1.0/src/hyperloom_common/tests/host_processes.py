# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Polling and read-only ``/proc`` scans shared by the tests of processes a sandbox starts on this host."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hyperloom_common import proctree


def wait_until(predicate: Callable[[], object], seconds: float = 30.0) -> object:
    """``predicate()`` once it is true, polled every 50 ms; an ``AssertionError`` when it is not within ``seconds``."""
    until = time.monotonic() + seconds
    while not (value := predicate()):
        assert time.monotonic() < until, "timed out waiting"
        time.sleep(0.05)
    return value


def read_when_present(sandbox: Any, path: str, seconds: float = 30.0) -> bytes:
    """What ``path`` in ``sandbox`` holds, empty or not, once it is there; ``wait_until``'s error when it is not."""

    def read() -> tuple[bytes] | None:
        try:
            return (sandbox.read_file(path),)
        except FileNotFoundError:
            return None

    return wait_until(read, seconds)[0]  # type: ignore[index]


def pids_where(test: Callable[[bytes], bool], file: str = "cmdline") -> list[int]:
    """The processes of this host whose ``/proc/<pid>/<file>`` passes ``test``; one that ends while read is skipped."""
    found = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                if test(Path(f"/proc/{entry}/{file}").read_bytes()):
                    found.append(int(entry))
            except OSError:
                continue
    return found


def named(name: str) -> list[int]:
    """The running processes of this host whose argv[0] is ``name``."""
    pids = pids_where(lambda cmdline: cmdline.split(b"\0")[0] == name.encode())
    return [pid for pid in pids if proctree.running(pid)]
