# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""ruppell's Chrome trace (``ruppell export``) as a kernel table."""

from __future__ import annotations

import dataclasses
import json
import os
import re
from collections import defaultdict
from typing import Dict, List

import numpy as np

from ruppell.birdeye.kernels import COLL_KEYS, Kernels, LAUNCH_EAGER, LAUNCH_GRAPH, step_kind
from ruppell.birdeye.parts import Builder, _Intern, _ns, file_digest

# the pids of ruppell's Chrome trace: a process's GPUs take those from FIRST_GPU_PID on, PIDS_A_PROCESS a
# process in the processes' order; the lower ones are the processes themselves
FIRST_GPU_PID = 10000
PIDS_A_PROCESS = 100


@dataclasses.dataclass
class _Trace:
    """What a Chrome trace of ruppell's holds for the table: its processes' names by pid and, by process, its
    kernel events, the correlation ids of its API calls and its steps."""

    pname: Dict[int, str]
    rows: Dict[int, List[dict]]
    api_corr: Dict[int, set]
    steps: Dict[int, List[dict]]


def _trace(tr: dict) -> _Trace:
    """The events of a trace, by process."""
    pname: Dict[int, str] = {}
    for e in tr["traceEvents"]:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            pname[e.get("pid")] = (e.get("args") or {}).get("name", "")
    rows: Dict[int, List[dict]] = defaultdict(list)
    api_corr: Dict[int, set] = defaultdict(set)
    steps: Dict[int, List[dict]] = defaultdict(list)
    for e in tr["traceEvents"]:
        if e.get("ph") != "X":
            continue
        cat, pid = e.get("cat"), int(e.get("pid", 0))
        if cat == "kernel" and pid >= FIRST_GPU_PID:
            rows[(pid - FIRST_GPU_PID) // PIDS_A_PROCESS].append(e)
        elif cat == "hip_api" and pid < FIRST_GPU_PID:
            api_corr[(pid - 1) // 10].add((e.get("args") or {}).get("corr"))
        elif cat == "step" and pid >= FIRST_GPU_PID:
            a = dict(e.get("args") or {})
            s0 = _ns(e["ts"])
            steps[(pid - FIRST_GPU_PID) // PIDS_A_PROCESS].append(
                {"step": int(a.pop("step")), "start": s0, "end": s0 + _ns(e.get("dur", 0)), "fields": a}
            )
    return _Trace(pname, rows, api_corr, steps)


def _info(path: str, rep: dict) -> dict:
    """The table's info for a trace (``rep``: the report ruppell's export put in it)."""
    builds = [p.get("build") for p in rep.get("processes", []) if p.get("build")]
    return {
        "format": "kineto",
        "source": os.path.abspath(path),
        "profiler": "ruppell (Chrome trace from ruppell export)",
        "files": [file_digest(path)],
        "same_clock": True,
        "coverage": [],
        "notes": [],
        "build": builds[0] if builds else None,
        "limitations": rep.get("limitations"),
        "window": rep.get("window"),
        "merge": rep.get("merge"),
        "op_tree": False,
    }


def _device(e: dict, pname: Dict[int, str]) -> int:
    """The GPU a kernel event ran on: the one its process's name says, else its pid."""
    mm = re.search(r"GPU (?:agent )?(\d+)$", pname.get(e.get("pid"), ""))
    return int(mm.group(1)) if mm else int(e.get("pid", 0))


def _stream(a: dict) -> int:
    """The stream a kernel event's arguments name, or its queue."""
    if "stream" in a:
        return int(a["stream"])
    q = a.get("queue")
    return int(q, 16) if isinstance(q, str) and q.startswith("0x") else int(q or 0)


def _op_columns(args: list, info: dict) -> dict:
    """Each kernel's scope, op and signature, as Builder.add takes them: the op the export wrote, else the
    scope's. ``info`` is told when a kernel has an op of its own."""
    ops_i, scopes_i, sigs_i = _Intern(), _Intern(), _Intern()
    op_idx, scope_idx, sig_idx = [], [], []
    for a in args:
        sc = a.get("scope") if isinstance(a.get("scope"), dict) else None
        opd = a.get("op") if isinstance(a.get("op"), dict) else None
        scope_idx.append(scopes_i(sc.get("name") if sc else None))
        if opd:
            info["op_tree"] = True
            op_idx.append(ops_i(str(opd.get("name"))))
            sig_idx.append(
                sigs_i(json.dumps([opd.get("dims"), opd.get("types")], default=str))
                if opd.get("dims") is not None
                else -1
            )
        else:
            op_idx.append(ops_i(str(sc.get("op") or sc.get("name")) if sc else None))
            sig_idx.append(-1)
    return {
        "ops": ops_i.items,
        "op_idx": np.array(op_idx, np.int64),
        "scopes": scopes_i.items,
        "scope_idx": np.array(scope_idx, np.int64),
        "sigs": [tuple(json.loads(s)) for s in sigs_i.items],
        "sig_idx": np.array(sig_idx, np.int64),
    }


def _coll_columns(args: list) -> dict:
    """The collective call beside each kernel's scope, as Builder.add takes them."""
    colls_i = _Intern()  # the collective call ruppell's export put beside the scope
    coll_idx = np.array(
        [
            colls_i(json.dumps({k: a["collective"].get(k) for k in COLL_KEYS}, sort_keys=True, default=str))
            if isinstance(a.get("collective"), dict)
            else -1
            for a in args
        ],
        np.int64,
    )
    return {"colls": [json.loads(s) for s in colls_i.items], "coll_idx": coll_idx}


def _launch_columns(args: list, known: set) -> dict:
    """Each kernel's launch group, how it was launched and whether its launching call is in the trace
    (``known``: the process's API calls' correlation ids), as Builder.add takes them."""
    att = [str(a.get("attribution", "")) for a in args]
    graph = np.array([x.startswith("graph") or "graph" in a for x, a in zip(att, args)], bool)
    corr = [a.get("corr") for a in args]
    # one op per launching call (eager), one per replayed kernel: the
    # PyTorch-profiler export's op per launch, which TraceLens reads
    inst_key = _Intern()
    inst = np.array(
        [inst_key(("k", i)) if g else inst_key(("c", c)) for i, (g, c) in enumerate(zip(graph, corr))], np.int64
    )
    linked = np.array([c in known for c in corr], bool)
    return {"inst": inst, "launch": np.where(graph, LAUNCH_GRAPH, LAUNCH_EAGER), "linked": linked}


def _add_process(b: Builder, k: int, trace: _Trace, procs: dict) -> None:
    """One process of the trace as a part of the table, with its coverage entry (``procs``: the report's
    processes, by label)."""
    info, pname = b.info, trace.pname
    evs = trace.rows[k]
    label = pname.get(10 * k + 1, f"process {k}").split(": host")[0]
    m = re.match(r"rank (\d+)", label)
    n = len(evs)
    args = [e.get("args") or {} for e in evs]
    names_i = _Intern()
    name_idx = np.array([names_i(str(a.get("kernel", e.get("name")))) for a, e in zip(args, evs)], np.int64)
    start = np.array([_ns(e["ts"]) for e in evs], np.int64)
    end = start + np.array([_ns(e.get("dur", 0)) for e in evs], np.int64)
    launches = _launch_columns(args, trace.api_corr.get(k, set()))
    step = np.array([int(a["step"]) if a.get("step") is not None else -1 for a in args], np.int64)
    b.add(
        {"rank": int(m.group(1)) if m else None, "process": label, "source_label": label},
        n,
        names=names_i.items,
        name_idx=name_idx,
        start=start,
        end=end,
        device=np.array([_device(e, pname) for e in evs], np.int64),
        stream=np.array([_stream(a) for a in args], np.int64),
        step=step,
        steps=[dict(s, kind=step_kind(s["fields"])) for s in trace.steps.get(k, [])],
        **_op_columns(args, info),
        **_coll_columns(args),
        **launches,
    )
    linked = launches["linked"]
    pr = procs.get(label, {})
    info["coverage"].append(
        {
            "process": label,
            "kernels": n,
            "unlinked_kernels": int((~linked).sum()),
            "attributed_share": pr.get("attributed_share"),
            "attributed_by": pr.get("attributed_by"),
            "unattributed": (pr.get("unattributed") or [])[:10],
            "dropped_records": pr.get("dropped_records"),
            "records_complete": pr.get("records_complete"),
        }
    )


def _read_ruppell_chrome(path: str, tr: dict) -> Kernels:
    from ruppell.limits import for_run

    rep = tr["otherData"]["ruppell"]
    trace = _trace(tr)
    procs = {p.get("label"): p for p in rep.get("processes", [])}
    info = _info(path, rep)
    b = Builder(info)
    for k in sorted(trace.rows):
        _add_process(b, k, trace, procs)
    info["steps_from"] = "ruppell steps (exported with the trace)"
    if not info["limitations"]:
        # exported before limitations travelled with the trace: ruppell's base ones
        info["limitations"] = for_run(None, cpu_ops=info["op_tree"])
    return b.build()
