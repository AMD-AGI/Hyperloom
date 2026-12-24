# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One process's records, read from its directory, and the refusals of a directory that has none."""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np
from ruppell.analysis.nccl import _read_nccl
from ruppell.analysis.records import (
    API_DT,
    CAP_DT,
    COPY_DT,
    DISPATCH_DT,
    OP_DT,
    RANGE_DT,
    RECORD_VERSION,
    SELF_DT,
    _bin,
    _tsv,
    check_record_format,
)
from ruppell.refusal import Refusal

RUN_JSON = "run.json"
DISPATCH_BIN = "dispatch.bin"


def process_dirs(path: str) -> List[str]:
    """The process directories of a run: `path` itself (one process) or its
    subdirectories that hold records (a run, one per process)."""
    if os.path.exists(os.path.join(path, DISPATCH_BIN)) or os.path.exists(os.path.join(path, "meta.json")):
        return [path]
    return sorted(
        d
        for d in glob.glob(os.path.join(path, "*"))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, DISPATCH_BIN))
    )


def refuse_untraced(path: str) -> None:
    """Refuse a run directory whose launch says it was never traced: `ruppell run` or `ruppell env` started
    the command without the runtime (run.json: mode "off", under RUPPELL_FAIL_OPEN=1). Such a run has no
    records and is not a profile. Returns when the launch does not say so."""
    try:
        with open(os.path.join(path, RUN_JSON)) as f:
            launch = json.load(f)
    except (OSError, ValueError):
        return
    if launch.get("mode") == "off":
        raise Refusal(
            f"{path} was not traced: its command was started without the runtime "
            f"({launch.get('untraced') or 'run.json says mode off'}); there are no records"
        )


def refuse_no_records(path: str) -> None:
    """Refuse a directory that holds no process records. When its launch says why, that comes first."""
    refuse_untraced(path)
    raise Refusal(
        f"no process records under {path}: give the directory `ruppell run --out` wrote"
        + ("" if os.path.isdir(path) else " (this one does not exist)")
    )


def _read_meta(path: str) -> dict:
    """What a process's tool wrote of itself (meta.json): empty for a process without one."""
    mp = os.path.join(path, "meta.json")
    if not os.path.exists(mp):
        return {}
    try:
        with open(mp) as f:
            return json.load(f)
    except ValueError:
        # killed while rewriting it (tools before the atomic rename): refuse rather than read
        # records with a guessed layout.
        raise Refusal(f"{path}: meta.json unreadable and the platform unknown; refusing")


def _op_sigs(path: str) -> Dict[int, dict]:
    """The operations' signatures (ops.tsv), by id: the record of each, or its name alone where the record
    does not parse."""
    sigs: Dict[int, dict] = {}
    for r in _tsv(os.path.join(path, "ops.tsv")):
        # a process killed mid-write can leave a partial line: skip what does not parse
        if len(r) > 1 and r[0].isdigit():
            try:
                sigs[int(r[0])] = json.loads(r[1])
            except ValueError:
                sigs[int(r[0])] = {"name": r[1]}
    return sigs


def _range_names(path: str) -> Dict[int, tuple]:
    """The ranges' names (ranges.tsv): id -> (domain, text)."""
    names: Dict[int, tuple] = {}
    for r in _tsv(os.path.join(path, "ranges.tsv")):
        if len(r) >= 2 and r[0].isdigit():
            names[int(r[0])] = (r[1], r[2] if len(r) > 2 else "")
    return names


def _definitions(path: str) -> tuple:
    """What the process defined (defs.tsv): each definition by id, as (its kind, its name, its attributes),
    and apart from them the context values it gave of itself, by name."""
    defs: Dict[int, tuple] = {}
    context: Dict[str, object] = {}
    for r in _tsv(os.path.join(path, "defs.tsv")):
        if len(r) < 4:
            continue
        try:
            attrs = json.loads(r[3])
        except ValueError:
            attrs = {"raw": r[3]}
        if r[1] == "context":
            context[r[2]] = attrs.get("value", attrs)
        else:
            defs[int(r[0])] = (r[1], r[2], attrs)
    return defs, context


def _step_records(path: str) -> tuple:
    """What the process recorded of its steps (steps.tsv): each step's fields, and the CPU times its window
    began and ended at (None for one not recorded)."""
    fields: Dict[int, dict] = defaultdict(dict)
    cpu: Dict[int, list] = defaultdict(lambda: [None, None])
    for r in _tsv(os.path.join(path, "steps.tsv")):
        if len(r) < 3:
            continue
        try:
            step, ts, obj = int(r[0]), int(r[1]), json.loads(r[2])
        except ValueError:
            continue
        if "_cpu" in obj and len(obj) == 1:
            cpu[step][0 if obj["_cpu"] == 1 else 1] = ts
        else:
            fields[step].update(obj)
    return fields, cpu


def _run_info(path: str) -> dict:
    """The launch's record of the run (run.json): beside the process's directory, else in it; empty with
    neither."""
    run_json = os.path.join(os.path.dirname(path.rstrip("/")), RUN_JSON)
    if not os.path.exists(run_json):
        run_json = os.path.join(path, RUN_JSON)
    if not os.path.exists(run_json):
        return {}
    with open(run_json) as f:
        info: dict = json.load(f)
    return info


class Proc:
    """Everything one traced process wrote."""

    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path.rstrip("/"))
        self.meta = _read_meta(path)
        self.platform = self.meta.get("platform", "rocm") if self.meta else "rocm"
        want = RECORD_VERSION
        if self.meta and self.meta.get("record_version") != want:
            raise Refusal(
                f"{path}: record version {self.meta.get('record_version')} != {want} "
                f"for platform {self.platform}; refusing"
            )
        check_record_format(path, self.meta, self.platform)
        self.truncated: Dict[str, int] = {}
        self.api = self._records("api.bin", API_DT)
        self.d = self._records("dispatch.bin", DISPATCH_DT)
        self.cap = self._records("capture.bin", CAP_DT)
        # copies and sets: a run without copies.bin predates them (or ran with RUPPELL_COPIES=0)
        cp = os.path.join(path, "copies.bin")
        self.copies_recorded = os.path.exists(cp)
        self.copies = self._records("copies.bin", COPY_DT)
        self.ops = self._records("ops.bin", OP_DT)
        self.op_sigs: Dict[int, dict] = _op_sigs(path)
        # NVTX and ROCTX ranges: a run without ranges.bin predates them or ran without RUPPELL_NVTX
        rp = os.path.join(path, "ranges.bin")
        self.ranges_recorded = os.path.exists(rp)
        self.ranges = self._records("ranges.bin", RANGE_DT)
        self.range_names: Dict[int, tuple] = _range_names(path)  # id -> (domain, text)
        # an adapter's collective calls recorded as ranges (calls.h; RUPPELL_COLLECTIVE_MARK=range
        # or both): name is the call's kind
        self.calls = self._records("calls.bin", RANGE_DT)
        self.nccl = _read_nccl(os.path.join(path, "nccl.tsv"), self.platform)
        self.self_ = self._records("self.bin", SELF_DT)
        self.kernels: Dict[int, str] = {
            int(r[0]): (r[1] if len(r) > 1 else "") for r in _tsv(os.path.join(path, "kernels.tsv"))
        }
        self.api_ops: Dict[int, str] = {int(r[0]): r[1] for r in _tsv(os.path.join(path, "api_ops.tsv")) if len(r) > 1}
        self.defs, self.context = _definitions(path)
        self.step_fields, self.step_cpu = _step_records(path)
        self.clock = [tuple(int(x) for x in r) for r in _tsv(os.path.join(path, "clock.tsv")) if len(r) == 4]
        self.run_info = _run_info(path)

    def _records(self, name: str, dt: np.dtype, note: bool = True) -> np.ndarray:
        """One record file of the process, whole. A slice of a process reads its part of each
        (ruppell.slices.SliceProc). ``note``: whether a partial last record is noted in ``truncated``."""
        return _bin(os.path.join(self.path, name), dt, self.truncated if note else None)

    @property
    def records_complete(self) -> bool:
        """Whether the records end at a flush after the process's last work: the
        profiler's final flush (meta.json `final`), or a flush its adapter
        marked complete at shutdown (context `records_complete`). A process
        killed between the periodic flushes is neither: what it recorded after
        its last flush is gone, and `dropped_records` does not count it.

        Never when a record file has a failed write (meta.json `write_errors`:
        a full disk, a quota): the counts are of records made, and the files
        hold fewer. The tool writes `final` only after a last flush that
        succeeded, so a failed one leaves the records incomplete unless the
        adapter's own flush had ended them."""
        if self.write_errors:
            return False
        finalized = self.meta.get("final", True) if self.meta else False
        return bool(finalized) or bool(self.context.get("records_complete"))

    @property
    def write_errors(self) -> Dict[str, str]:
        """The record files whose writes failed, with the system's reason (meta.json `write_errors`)."""
        e = self.meta.get("write_errors") if self.meta else None
        return dict(e) if isinstance(e, dict) else {}

    @property
    def engine_steps_recorded(self) -> int:
        """The engine steps whose fields the process recorded, traced or not (steps.tsv)."""
        return sum(1 for f in self.step_fields.values() if f.get("phase") == "engine")

    @property
    def label(self) -> str:
        rank = self.context.get("rank")
        role = self.context.get("role")
        if rank is not None:
            return f"rank {rank}" + (f" ({role})" if role else "")
        return self.name
