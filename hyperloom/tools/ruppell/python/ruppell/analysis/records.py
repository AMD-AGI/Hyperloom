# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The record layouts: the numpy dtypes of the files a traced process writes (they mirror
``runtime/src/records.h`` exactly), their constants, and the readers of one file."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
from ruppell import formats
from ruppell.refusal import Refusal

#: a record's unsigned field of 8, 4 and 2 bytes, low byte first
U8 = "<u8"
U4 = "<u4"
U2 = "<u2"
#: fields that several records have
CORR = "corr"
EXT = "ext"
START = "start"
END = "end"
THREAD_ID = "thread_id"
KIND = "kind"
VALUE = "value"

RECORD_VERSION = 1  # ROCm
MARKER_BIT = np.uint64(1 << 63)
MARKER_KERNEL = "ruppell_step_marker"
CAP_BEGIN, CAP_END, CAP_INSTANTIATE, CAP_LAUNCH, CAP_OP, CAP_KEY = 1, 2, 3, 4, 5, 6
CAP_OP_STREAM, CAP_EVENT_RECORD, CAP_EVENT_WAIT = 10, 11, 12  # ROCm, a capture across streams

DISPATCH_DT = np.dtype(
    [
        (CORR, U8),
        (EXT, U8),
        (START, U8),
        (END, U8),
        ("kernel_id", U8),
        ("dispatch_id", U8),
        ("queue_id", U8),
        ("agent_id", U8),
        (THREAD_ID, U8),
        ("gx", U4),
        ("gy", U4),
        ("gz", U4),
        ("wx", U4),
        ("wy", U4),
        ("wz", U4),
    ]
)
API_DT = np.dtype(
    [
        (CORR, U8),
        (EXT, U8),
        (START, U8),
        (END, U8),
        (THREAD_ID, U8),
        (KIND, U4),
        ("op", U4),
    ]
)
CAP_DT = np.dtype([(KIND, U8), (THREAD_ID, U8), ("ts", U8), ("a", U8), ("b", U8), ("c", U8), ("d", U8)])
SELF_DT = np.dtype([(START, U8), (END, U8), ("records", U8)])
# records.h's ruppell_copy_rec: copies.bin, memory copies
COPY_DT = np.dtype(
    [
        (CORR, U8),
        (EXT, U8),
        (START, U8),
        (END, U8),
        ("bytes", U8),
        ("stream_id", U8),
        ("dst_device", U8),
        ("src_device", U8),
        ("graph_node_id", U8),
        (THREAD_ID, U8),
        ("graph_id", U4),
        (KIND, U4),
        ("direction", U4),
        (VALUE, U4),
    ]
)
COPY_MEMCPY, COPY_MEMSET = 1, 2
# gray-parrot (records.h: ruppell_counter_rec, ruppell_device_counter_rec):
# counters.bin and device_counters.bin; the contract is docs/gray-parrot/records.md
COUNTER_DT = np.dtype(
    [
        ("key0", U8),
        ("key1", U8),
        ("seq", U8),
        ("agent", U8),
        ("step", U4),
        ("group", U2),
        ("counter", U2),
        (VALUE, "<f8"),
    ]
)
DEVICE_COUNTER_DT = np.dtype(
    [
        ("t0", U8),
        ("t1", U8),
        ("agent", U8),
        ("step", U4),
        ("group", U2),
        ("counter", U2),
        (VALUE, "<f8"),
    ]
)
# a copy's direction from the platform's own code (rocprofiler_memory_copy_operation_t)
COPY_DIRECTION = {
    "rocm": {1: "HtoH", 2: "HtoD", 3: "DtoH", 4: "DtoD"},
}


def copy_name(platform: str, kind: int, direction: int) -> str:
    """A copy's name in every output: "Memcpy HtoD", "Memset"."""
    if int(kind) == COPY_MEMSET:
        return "Memset"
    return "Memcpy " + COPY_DIRECTION.get(platform, {}).get(int(direction), "?")


def _by_corr(keys: np.ndarray, corr: np.ndarray, val: np.ndarray) -> np.ndarray:
    """For each key, the value of the row with that correlation id (0 when none)."""
    if not len(keys) or not len(corr):
        return np.zeros(len(keys), dtype=np.uint64)
    o = np.argsort(corr, kind="stable")
    c, v = corr[o], val[o]
    pos = np.clip(np.searchsorted(c, keys), 0, len(c) - 1)
    return np.where(c[pos] == keys, v[pos], 0).astype(np.uint64)


# CPU op tree (records.h: ruppell_op_rec); kind 1 aten op, 2 ruppell scope, 3 an op's
# autograd sequence number (t1; id the forward op's scope, depth 1 for a backward function)
OP_DT = np.dtype([("t0", U8), ("t1", U8), (THREAD_ID, U8), ("id", U8), (KIND, U4), ("depth", U4)])
OP_ATEN, OP_SCOPE, OP_SEQ = range(1, 4)  # the three kinds, numbered as the lines above say
EVAL_PREFIX = "autograd::engine::evaluate_function: "  # autograd's wrapper around each backward node
# scope ids made by the analysis for backward kernels: "bwd:<forward scope>" (BWD_SCOPE_BASE
# + the forward scope's id) and "bwd:op:<backward function>" for a forward op outside any scope
BWD_SCOPE_BASE = 1 << 48
BWD_OP_SCOPE_BASE = 1 << 49
# NVTX and ROCTX ranges (records.h: ruppell_range_rec): kind 1 push to pop on one
# thread, 2 start to end, 3 a mark; names in ranges.tsv (id, domain, text)
RANGE_DT = np.dtype(
    [
        ("t0", U8),
        ("t1", U8),
        (THREAD_ID, U8),
        ("end_thread_id", U8),
        ("name", U8),
        ("payload", U8),
        (KIND, U4),
        ("depth", U4),
        ("payload_type", U4),
        ("category", U4),
    ]
)
RANGE_PUSH, RANGE_START, RANGE_MARK = 1, 2, 3
RANGE_KIND = {RANGE_PUSH: "push", RANGE_START: "start", RANGE_MARK: "mark"}
assert (DISPATCH_DT.itemsize, API_DT.itemsize, CAP_DT.itemsize, SELF_DT.itemsize) == (96, 48, 56, 24)
assert (COPY_DT.itemsize, RANGE_DT.itemsize) == (96, 64)

# how a kernel or a copy was attributed, numbered from 0 in this order (HOW_NAMES names each)
HOW_NONE, HOW_EAGER, HOW_GRAPH, HOW_GRAPH_NOSCOPE, HOW_BACKWARD = range(5)
HOW_NAMES = {
    HOW_NONE: "none",
    HOW_EAGER: "eager",
    HOW_GRAPH: "graph",
    HOW_GRAPH_NOSCOPE: "graph:no-scope",
    HOW_BACKWARD: "backward",
}


def _bin(path: str, dt: np.dtype, truncated: Optional[Dict[str, int]] = None) -> np.ndarray:
    """Records of one file. A process killed mid-write leaves a partial record
    at the end: it is dropped, and its size noted in ``truncated``."""
    if not os.path.exists(path):
        return np.zeros(0, dtype=dt)
    size = os.path.getsize(path)
    if size % dt.itemsize and truncated is not None:
        truncated[os.path.basename(path)] = size % dt.itemsize
    return np.fromfile(path, dtype=dt, count=size // dt.itemsize)


def _tsv(path: str) -> List[List[str]]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip()]


def record_dtypes(platform: str) -> Dict[str, np.dtype]:
    """Each record file's dtype, by file name: what a process of ``platform`` wrote it with."""
    return {
        "dispatch.bin": DISPATCH_DT,
        "api.bin": API_DT,
        "capture.bin": CAP_DT,
        "self.bin": SELF_DT,
        "copies.bin": COPY_DT,
        "ops.bin": OP_DT,
        "ranges.bin": RANGE_DT,
        "calls.bin": RANGE_DT,
        "counters.bin": COUNTER_DT,
        "device_counters.bin": DEVICE_COUNTER_DT,
    }


def check_record_format(path: str, meta: Dict, platform: str) -> None:
    """Refuse a process's records when its meta.json says they are not in the format this ruppell reads:
    another format's name (formats.RECORDS), or a record size that is not the dtype's the file is read with.
    Read with other layouts, the records would be garbage with no error. A meta.json from before the format
    was written says neither, and its records are read as they always were."""
    fmt = (meta or {}).get("record_format")
    if fmt is not None and fmt != formats.RECORDS:
        raise Refusal(
            f"{path}: its records are in format {fmt}, and this ruppell reads {formats.RECORDS}; analyse "
            "them with the ruppell that recorded them (the run's run.json names its commit), or record again"
        )
    dtypes = record_dtypes(platform)
    for name, size in ((meta or {}).get("record_sizes") or {}).items():
        if name in dtypes and dtypes[name].itemsize != size:
            raise Refusal(
                f"{path}: a record of {name} is {size} bytes there, and this ruppell reads "
                f"{dtypes[name].itemsize}; analyse them with the ruppell that recorded them, or record again"
            )
