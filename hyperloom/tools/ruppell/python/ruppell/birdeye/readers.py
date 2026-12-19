# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every source birdeye reads, as one normalized kernel table.

One row per GPU activity (kernel, memcpy, memset), in numpy columns:

| column | meaning |
| --- | --- |
| `rank` | index into `Kernels.ranks` (one per process that ran GPU work) |
| `device`, `stream` | GPU and stream (ROCm: queue) the activity ran on |
| `name` | index into `Kernels.names`: the demangled full name; `short()` gives the short one |
| `start`, `end` | GPU times, ns, in the source's own time base |
| `kind` | 0 kernel, 1 memcpy, 2 memset (the source's event kind) |
| `step` | step id, -1 outside every step |
| `scope` | index into `scopes` (ruppell's module path), -1 none |
| `op` | index into `ops`: the aten op (CPU op tree, PyTorch profiler) or ruppell scope's op, -1 none |
| `sig` | index into `sigs`: the op's (input dims, input types), -1 none |
| `inst` | the op invocation (launch group) the activity belongs to |
| `launch` | 0 unknown, 1 eager, 2 graph replay |
| `linked` | the launching call is in the source |

Readers, each reusing what ruppell already has:

- a ruppell run directory: `engine.analyze_run` (graph join, steps, scopes,
  the CPU op tree, backward attribution), not a second parser;
- ruppell's Chrome trace (`ruppell export`): its kernel events carry scope,
  op, step and attribution;
- a PyTorch profiler (Kineto) trace, `.json` or `.json.gz`: each kernel's op
  is the innermost `cpu_op` open on the thread of the runtime call that
  launched it (same correlation id), as TraceLens links them; steps from
  ruppell's step markers when the trace has them, else `ProfilerStep#N`;
- a rocprofv3 kernel-trace CSV (`validate.witness._read_csv`): kernels, no
  ops; steps from ruppell's step markers (`validate.witness._marker_steps`).
"""

from __future__ import annotations

import glob
import gzip
import json
import os
from typing import List

from ruppell.birdeye.chrome_trace import _read_ruppell_chrome
from ruppell.birdeye.kernels import (
    ALL_STEP_COLS,
    COLL_KEYS,
    COLS,
    KIND_KERNEL,
    KIND_MEMCPY,
    KIND_MEMSET,
    KIND_NAMES,
    Kernels,
    LAUNCH_EAGER,
    LAUNCH_GRAPH,
    LAUNCH_NAMES,
    LAUNCH_UNKNOWN,
    all_steps_of_steps,
    load_kernels,
    recorded_steps,
    save_kernels,
    step_keys,
    step_kind,
    steps_as_recorded,
)
from ruppell.birdeye.kineto import GPU_CATS, PROFILER_STEP, RUNTIME_CATS, STEP_ANN, _read_torch
from ruppell.birdeye.parts import (
    Builder,
    KD_SUFFIX,
    LISTED,
    MARKER_COLS,
    file_digest,
    kernel_symbol,
    launch_ids,
    marker_columns,
    merge_plan,
    part_meta,
    remap_ids,
)
from ruppell.birdeye.rocprofv3 import _is_rocpd, read_rocpd, read_rocprof, rocpd_files
from ruppell.birdeye.ruppell_run import (
    RuppellPart,
    read_ruppell,
    ruppell_facts,
    ruppell_finish,
    ruppell_info,
    ruppell_parts,
)
from ruppell.refusal import Refusal

__all__ = [
    "ALL_STEP_COLS",
    "Builder",
    "COLL_KEYS",
    "COLS",
    "FORMATS",
    "GPU_CATS",
    "KD_SUFFIX",
    "KIND_KERNEL",
    "KIND_MEMCPY",
    "KIND_MEMSET",
    "KIND_NAMES",
    "Kernels",
    "LAUNCH_EAGER",
    "LAUNCH_GRAPH",
    "LAUNCH_NAMES",
    "LAUNCH_UNKNOWN",
    "LISTED",
    "MARKER_COLS",
    "PROFILER_STEP",
    "RUNTIME_CATS",
    "RuppellPart",
    "STEP_ANN",
    "all_steps_of_steps",
    "detect",
    "file_digest",
    "kernel_symbol",
    "launch_ids",
    "load_kernels",
    "marker_columns",
    "merge_plan",
    "part_meta",
    "read",
    "read_json",
    "read_rocpd",
    "read_rocprof",
    "read_ruppell",
    "recorded_steps",
    "remap_ids",
    "rocpd_files",
    "ruppell_facts",
    "ruppell_finish",
    "ruppell_info",
    "ruppell_parts",
    "save_kernels",
    "step_keys",
    "step_kind",
    "steps_as_recorded",
]


FORMATS = ("ruppell", "rocprof", "rocpd", "kineto")
# the formats the code below tells apart, by name
RUPPELL = "ruppell"
ROCPROF = "rocprof"
ROCPD = "rocpd"
KINETO = "kineto"


def detect(src: str) -> str:
    if not os.path.exists(src):
        raise Refusal(f"{src}: no such file or directory")
    if os.path.isdir(src):
        from ruppell.engine import process_dirs

        if process_dirs(src):
            return RUPPELL
        if glob.glob(os.path.join(src, "**", "*kernel_trace.csv"), recursive=True):
            return ROCPROF
        if rocpd_files(src):
            return ROCPD
        if _json_files(src):
            return KINETO
        from ruppell.engine import refuse_untraced

        refuse_untraced(src)  # a run whose command was started without the runtime says so first
        raise Refusal(f"{src}: no ruppell records, rocprofv3 CSV or database, or JSON trace found")
    low = src.lower()
    if low.endswith((".db", ".sqlite")) and _is_rocpd(src):
        return ROCPD
    if low.endswith(".csv"):
        return ROCPROF
    if low.endswith((".json", ".json.gz")):
        return KINETO
    raise Refusal(f"{src}: cannot tell its format; pass --format")


def _json_files(d: str) -> List[str]:
    out = sorted(glob.glob(os.path.join(d, "*.json")) + glob.glob(os.path.join(d, "*.json.gz")))
    return [p for p in out if not os.path.basename(p).startswith(("run.", "report.", "witness.", "census"))]


def read(src: str, fmt: str = "auto") -> Kernels:
    fmt = detect(src) if fmt == "auto" else fmt
    if fmt == RUPPELL:
        return read_ruppell(src)
    if fmt == ROCPD:
        return read_rocpd(src)
    if fmt == ROCPROF:
        return read_rocprof(src)
    if fmt == KINETO:
        return read_json(src)
    raise Refusal(f"unknown format {fmt}")


def _load_json(path: str):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def read_json(src: str) -> Kernels:
    paths = _json_files(src) if os.path.isdir(src) else [src]
    if not paths:
        raise Refusal(f"{src}: no JSON trace")
    traces = [(p, _load_json(p)) for p in paths]
    chrome = [
        isinstance(t, dict) and isinstance((t.get("otherData") or {}).get("ruppell", {}).get("processes"), list)
        for _, t in traces
    ]
    if any(chrome):
        if len(traces) > 1:
            raise Refusal(f"{src}: one ruppell Chrome trace at a time (it holds every rank already)")
        return _read_ruppell_chrome(*traces[0])
    info = {
        "format": KINETO,
        "source": os.path.abspath(src),
        "profiler": "PyTorch profiler (Kineto)",
        "files": [file_digest(p) for p in paths],
        "same_clock": len(paths) == 1,
        "coverage": [],
        "notes": [],
        "op_tree": True,
    }
    if len(paths) > 1:
        info["notes"].append("several files: each has its own time base, so start skew across ranks is not computed")
    b = Builder(info)
    for i, (path, tr) in enumerate(traces):
        _read_torch(tr, path, b, i)
    t = b.build()
    rup = [isinstance(tr, dict) and (tr.get("otherData") or {}).get("ruppell") for _, tr in traces]
    if all(rup):
        info["profiler"] = "ruppell, PyTorch-profiler form (ruppell export --format torch / ruppell tracelens)"
        info["limitations"] = rup[0].get("limitations")
        info["op_tree"] = bool(rup[0].get("cpu_op_tree"))
    return t
