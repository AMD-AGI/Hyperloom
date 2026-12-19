# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Loading the runtime's C API and the marker library through ctypes.

`ruppell run` puts the paths in the environment (RUPPELL_TOOL_LIB,
RUPPELL_MARKER_LIB) and the ROCm profiler SDK has already loaded the tool
library into this process; loading the same path again returns that handle.

The library says what it is (runtime/src/build_info.h): the number of its C API, the version and the commit
it was built from. `tool()` refuses a library whose number is not `ABI`; `ruppell run` reads the same from
the file before it starts a command (`built`), and refuses another build's library (`another_build`).
"""

from __future__ import annotations

import ctypes
import os
from typing import Any, Dict, Optional

#: The number of the tool library's C API as `tool()` binds it: RUPPELL_TOOL_ABI in
#: runtime/src/build_info.h. The two move together, in one commit.
ABI = 1

_MARK = b"@(#)ruppell-tool "

_tool: Optional[ctypes.CDLL] = None
_marker: Optional[ctypes.CDLL] = None


def parse_mark(mark: str) -> Dict[str, Any]:
    """A library's build mark, 'abi=1 version=0.15.0 commit=SHA', as {"abi": 1, "version", "commit"}. A value
    the build did not know ("unknown") is None, and so is one the mark does not carry."""
    fields = dict(w.split("=", 1) for w in mark.split() if "=" in w)

    def known(key: str) -> Optional[str]:
        return None if fields.get(key) in (None, "", "unknown") else fields[key]

    abi = fields.get("abi", "")
    return {"abi": int(abi) if abi.isdigit() else None, "version": known("version"), "commit": known("commit")}


def built(path: str) -> Optional[Dict[str, Any]]:
    """What the tool library at ``path`` says it is, read from the file: nothing is loaded, so this is safe
    in `ruppell run`, before the command starts. None from a file with no build mark: a library built before
    the mark existed, or not a tool library."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    at = data.find(_MARK)
    if at < 0:
        return None
    end = data.find(b"\0", at)
    return parse_mark(data[at + len(_MARK) : end if end >= 0 else at + 200].decode("ascii", "replace"))


def another_build(found: Optional[Dict[str, Any]], commit: Optional[str]) -> Optional[str]:
    """Why a tool library (``found``: what `built` read) is not the build of this package, whose commit is
    ``commit``; None when it is, and when the commits cannot be compared (either one unknown)."""
    if found is None:
        return "it carries no build mark, so an older ruppell built it"
    if found["abi"] != ABI:
        return f"its C API is number {found['abi']} and this package binds number {ABI}"
    mine = (commit or "").split("+")[0]  # "+dirty": the same commit, with changes
    if found["commit"] and mine and found["commit"] != mine:
        return f"it was built from commit {found['commit'][:12]} and this package is commit {mine[:12]}"
    return None


def tool() -> Optional[ctypes.CDLL]:
    global _tool
    if _tool is None:
        path = os.environ.get("RUPPELL_TOOL_LIB")
        if not path:
            return None
        lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        # Another build's library is refused here, before a call is bound: with one that lacks a function
        # the calls below would be skipped, and the run would record less without saying so.
        abi = lib.ruppell_abi() if hasattr(lib, "ruppell_abi") else None
        if abi != ABI:
            raise RuntimeError(
                f"{path} is another build's tool library (its C API is number {abi}, this package "
                f"binds number {ABI}): build it again from this tree (runtime/build.sh)"
            )
        lib.ruppell_build.restype = ctypes.c_char_p
        lib.ruppell_active.restype = ctypes.c_int
        lib.ruppell_push.argtypes = [ctypes.c_uint64]
        lib.ruppell_push.restype = ctypes.c_int
        lib.ruppell_pop.restype = ctypes.c_int
        lib.ruppell_define.argtypes = [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.ruppell_define.restype = ctypes.c_int
        lib.ruppell_capture_key.argtypes = [ctypes.c_uint64]
        lib.ruppell_capture_key.restype = ctypes.c_int
        lib.ruppell_step_fields.argtypes = [ctypes.c_uint64, ctypes.c_char_p]
        lib.ruppell_step_fields.restype = ctypes.c_int
        lib.ruppell_step_cpu.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.ruppell_step_cpu.restype = ctypes.c_int
        lib.ruppell_flush.argtypes = []
        lib.ruppell_flush.restype = ctypes.c_int
        lib.ruppell_detail.argtypes = [ctypes.c_int]
        lib.ruppell_detail.restype = ctypes.c_int
        # Every function below is in both tools at this ABI number: a library that lacked one was refused above.
        lib.ruppell_counters.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64]  # gray-parrot's counter steps
        lib.ruppell_counters.restype = ctypes.c_int
        lib.ruppell_counter_groups.argtypes = []
        lib.ruppell_counter_groups.restype = ctypes.c_int
        lib.ruppell_push_collective.argtypes = [ctypes.c_uint64]  # a collective call paired with its scope
        lib.ruppell_push_collective.restype = ctypes.c_int
        lib.ruppell_call_enter.argtypes = [ctypes.c_uint64]  # collective calls as ranges (calls.bin)
        lib.ruppell_call_enter.restype = ctypes.c_int
        lib.ruppell_call_exit.argtypes = []
        lib.ruppell_call_exit.restype = ctypes.c_int
        # One platform's alone, which is no sign of an older build: the callers ask which tool this is.
        if hasattr(lib, "ruppell_device_rate"):  # the ROCm tool's: the device service's read rate
            lib.ruppell_device_rate.argtypes = [ctypes.c_double]
            lib.ruppell_device_rate.restype = ctypes.c_int
        _tool = lib
    return _tool


def marker() -> ctypes.CDLL:
    global _marker
    if _marker is None:
        path = os.environ.get("RUPPELL_MARKER_LIB")
        if not path:
            raise RuntimeError("RUPPELL_MARKER_LIB is not set: start the program with `python -m ruppell run`")
        lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        lib.ruppell_marker_launch.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong]
        lib.ruppell_marker_launch.restype = ctypes.c_int
        _marker = lib
    return _marker
