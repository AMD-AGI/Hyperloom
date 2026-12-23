# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The CPU op tree (RUPPELL_CPU_OPS; on by default): aten ops recorded on host
threads through PyTorch's RecordFunction callbacks (runtime/src/cpu_ops.cpp),
timestamped by the platform tool, which also times ruppell's scopes (the
module tree). `ruppell.init()` starts it:

    unset, or 1             ops with their inputs (dims, types, strides, scalar values)
    RUPPELL_CPU_OPS=names   ops by name only (no input capture, cheaper)
    RUPPELL_CPU_OPS=0       off

On by default: its cost under detail sampling was within the sampled tracer's
own round-to-round spread. On by default only, a process that cannot record it
(no library, one built for another torch, a tool that does not record it) runs
without it and says why; asked for with RUPPELL_CPU_OPS, it is refused.

Each op's autograd sequence number is recorded too (RUPPELL_CPU_OPS_SEQ=0 turns
it off): a forward op with the scope it ran in, a backward function (autograd's
engine thread, where no module hook runs) with its number, so the analysis can
attribute backward kernels to the forward scope they differentiate.

The library is built for one torch (runtime/build_cpu_ops.sh writes the
version beside it); loading it into another is refused.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional

from ruppell import _lib

_ops: Optional[ctypes.CDLL] = None


def mode() -> Optional[str]:
    """None when turned off (RUPPELL_CPU_OPS=0 or off), "names", or "inputs" (unset and any other value)."""
    v = os.environ.get("RUPPELL_CPU_OPS", "")
    if v in ("0", "off"):
        return None
    return "names" if v == "names" else "inputs"


def start() -> bool:
    """Start recording ops in this process. False when turned off, or when on by default and this
    process cannot record them (a line on stderr says why); asked for, a process that cannot is refused."""
    global _ops
    m = mode()
    if m is None or _ops is not None:
        return _ops is not None
    try:
        _ops = _start(m)
    except Exception as e:
        if os.environ.get("RUPPELL_CPU_OPS"):
            raise
        print(
            f"[ruppell] pid {os.getpid()}: no CPU op tree (on by default; RUPPELL_CPU_OPS=0 turns it off): {e}",
            file=sys.stderr,
            flush=True,
        )
        return False
    return True


def _start(m: str) -> ctypes.CDLL:
    tool = _lib.tool()
    if tool is None:
        raise RuntimeError("no ruppell tool is loaded in this process")
    if tool.ruppell_cpu_ops_enabled() != 1:
        raise RuntimeError(
            "the tool is not recording the CPU op tree in this process (one built before it was on by "
            "default records it only with RUPPELL_CPU_OPS=1)"
        )
    import torch  # the library links libtorch: the traced process's must be loaded first

    path = os.environ.get("RUPPELL_CPU_OPS_LIB") or os.path.join(
        os.path.dirname(os.environ["RUPPELL_TOOL_LIB"]), "libruppell_cpu_ops.so"
    )
    stamp = os.path.join(os.path.dirname(path), "CPU_OPS_TORCH")
    built_for = Path(stamp).read_text().strip() if os.path.exists(stamp) else None
    if built_for != torch.__version__:
        raise RuntimeError(
            f"{path} was built for torch {built_for}, this process runs {torch.__version__}; "
            "rebuild it with runtime/build_cpu_ops.sh using this python"
        )
    lib = ctypes.CDLL(path)
    lib.ruppell_cpu_ops_start.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
    lib.ruppell_cpu_ops_start.restype = ctypes.c_int
    lib.ruppell_cpu_ops_count.restype = ctypes.c_uint64
    lib.ruppell_cpu_ops_pause.argtypes = [ctypes.c_int]
    lib.ruppell_cpu_ops_pause.restype = ctypes.c_int

    def addr(name: str) -> int:
        return ctypes.cast(getattr(tool, name), ctypes.c_void_p).value

    if (
        os.environ.get("RUPPELL_CPU_OPS_SEQ", "1") != "0"
        and hasattr(tool, "ruppell_op_seq")
        and hasattr(lib, "ruppell_cpu_ops_seq")
    ):
        lib.ruppell_cpu_ops_seq.argtypes = [ctypes.c_void_p]
        lib.ruppell_cpu_ops_seq(addr("ruppell_op_seq"))
    rc = lib.ruppell_cpu_ops_start(
        addr("ruppell_op_enter"), addr("ruppell_op_exit"), addr("ruppell_op_define"), 1 if m == "inputs" else 0
    )
    if rc != 0:
        raise RuntimeError(f"ruppell_cpu_ops_start failed ({rc})")
    return lib


def pause(paused: bool) -> None:
    """Pause or resume recording ops (detail sampling: ruppell.detail calls it,
    so ops are recorded in the steps whose kernels are, and at startup)."""
    if _ops is not None:
        _ops.ruppell_cpu_ops_pause(1 if paused else 0)


def count() -> int:
    """Ops recorded so far in this process."""
    return int(_ops.ruppell_cpu_ops_count()) if _ops is not None else 0
