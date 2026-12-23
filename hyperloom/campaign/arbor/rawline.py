# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A line written with one ``os.write`` and no lock, for the places that must use neither a logger nor ``print``.

A signal handler runs on the main thread between two bytecodes, possibly inside a ``print`` or a logger's call.
A watchdog's last step runs while the main thread may be stuck holding any lock. In both, a buffered stream that
is entered twice raises "reentrant call", a logger can wait for its lock, and a formatted traceback reads source
files, which a hung file system never gives back: the stop or the exit the code is there for would not come.

``write`` does none of that, and ``where`` says where an error came from, read from the traceback's own frames.
This module imports nothing of the package, so any module can import it at its top.
"""

from __future__ import annotations

import os
import sys

#: How far a traceback is followed, and how many of its last places a line shows.
FRAMES_READ = 1000
FRAMES_SHOWN = 6


def where(exc: BaseException | None) -> str:
    """Where ``exc`` came from, as ``file:line < file:line``: the place that raised it first, then its callers up
    to the handler; "" when there is no error or it has no traceback. No source file is read and no lock is
    taken."""
    places: list[str] = []
    tb = getattr(exc, "__traceback__", None)
    for _ in range(FRAMES_READ):
        if tb is None:
            break
        places = [*places[-(FRAMES_SHOWN - 1) :], f"{os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno}"]
        tb = tb.tb_next
    return " < ".join(reversed(places))


def write(msg: str, prefix: str = "", exc_info: BaseException | None = None, err: bool = False) -> None:
    """``[arbor] <prefix><msg>`` as one line on standard output, or with ``err`` on standard error (a warning that
    a host's reading of the output should not gain); with ``exc_info``, the line ends with where that error came
    from. It never raises on a stream that is closed or not there: the caller goes on."""
    came = where(exc_info)
    line = f"[arbor] {prefix}{msg}" + (f" (at {came})" if came else "") + "\n"
    try:
        os.write((sys.stderr if err else sys.stdout).fileno(), line.encode())
    except (OSError, ValueError, AttributeError):  # no stream to write to: the caller goes on
        pass
