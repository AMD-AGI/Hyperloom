# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The viewer's server, the index on the wire (server.py): /api/index, in columns, serialized and
compressed once."""

from __future__ import annotations

import gzip
import json

from ruppell.view.server_base import _plain


def dict_of(values):
    names = sorted({v for v in values if v is not None})
    pos = {n: i for i, n in enumerate(names)}
    return names, [pos[v] if v is not None else -1 for v in values]


def delta(xs):
    return [xs[0]] + [b - a for a, b in zip(xs, xs[1:])] if xs else []


def _step_columns(st: list) -> dict:
    """The run's steps, the columns that hold one plain value a step."""
    return {
        "rows": [s["rows"] for s in st],
        "running": [s["running"] for s in st],
        "ctx_max": [s["ctx_max"] for s in st],
        "busy": [s["busy"] for s in st],
        "skew": [s["skew"] for s in st],
        # the table shows the slowest rank's kernel time and the largest wait (per rank: /api/analysis)
        "kernel_max": [max(s["kernel_ns"].values(), default=0) for s in st],
        "wait_max": [None if s["comm_wait_ns"] is None else max(s["comm_wait_ns"].values(), default=0) for s in st],
        "idle_max": [max((s.get("idle_ns") or {}).values(), default=0) for s in st],
    }


def _step_notes(st: list) -> dict:
    """What only some steps carry, by the step's id."""
    return {
        "refused": {str(s["step"]): s["comm_refused"] for s in st if s.get("comm_refused")},
        "host_blocks": {str(s["step"]): s["host_blocks"] for s in st if s["host_blocks"]},
        "counted": [s["step"] for s in st if s.get("counted")],
    }


def _wire_steps(st: list) -> dict:
    """The run's step table in columns: ids and starts as differences, a name as its place in the sorted list
    of its column's names."""
    kinds, kind = dict_of([s["kind"] for s in st])
    phases, phase = dict_of([s["phase"] for s in st])
    tops, top = dict_of([s["top"] for s in st])
    lasts, last = dict_of([s.get("last") for s in st])
    return {
        "step": delta([s["step"] for s in st]),
        "start": delta([s["start"] for s in st]),
        "period": [s["period_ns"] for s in st],
        "kinds": kinds,
        "kind": kind,
        "phases": phases,
        "phase": phase,
        "tops": tops,
        "top": top,
        **_step_columns(st),
        "lasts": lasts,
        "last": last,
        **_step_notes(st),
    }


def _wire_meta(m: dict, base: dict) -> dict:
    """One process's meta on the wire. ``base``: each step's start and period in the run's step table."""
    sc = m["scopes"]
    classes, cls = dict_of([(v.get("op") or v.get("name")) for v in sc.values()])
    ms = m["steps"]
    mk, mkind = dict_of([s["fields"].get("kind") for s in ms])
    mp, mphase = dict_of([s["fields"].get("phase") for s in ms])
    return {
        **{k: v for k, v in m.items() if k not in ("scopes", "graphs", "steps", "colls", "report", "nccl", "counters")},
        "scope_ids": delta([int(k) for k in sc]),
        "scope_classes": classes,
        "scope_cls": cls,
        # a rank's step bounds as offsets from the run's step table (same step id): small numbers
        "steps": {
            "step": delta([s["step"] for s in ms]),
            "start": [s["start"] - base[s["step"]][0] if s["step"] in base else s["start"] for s in ms],
            "len": [
                (s["end"] - s["start"]) - base[s["step"]][1] if s["step"] in base else s["end"] - s["start"] for s in ms
            ],
            "rel": [1 if s["step"] in base else 0 for s in ms],
            "kinds": mk,
            "kind": mkind,
            "phases": mp,
            "phase": mphase,
        },
    }


class Wire:
    """A run's index as /api/index sends it. Reads the run's ``index``, ``procs`` and ``other``, and keeps
    the serialized body in ``_index_body``."""

    def index_body(self):
        """/api/index, serialized and compressed once. The wire form is columnar
        and carries only what the UI draws (static/app.js `expand` rebuilds the
        objects): over a jump host at tens of KB/s the bytes are the wait."""
        if self._index_body is None:
            body = json.dumps(self.wire(), separators=(",", ":"), default=_plain).encode()
            self._index_body = (body, gzip.compress(body, 9))
        return self._index_body

    def wire(self) -> dict:
        procs = [p["dir"] for p in self.index["processes"]]
        st = self.index["steps"]
        steps = _wire_steps(st)
        base = {s["step"]: (s["start"], s["period_ns"]) for s in st}
        metas = {}
        for pn, p in self.procs.items():
            metas[pn] = _wire_meta(p.meta, base)
        rest = {k: v for k, v in self.index.items() if k not in ("steps", "findings", "facts")}
        # findings travel as a summary; their occurrences come with /api/findings
        fs = [{k: v for k, v in f.items() if k != "occurrences"} for f in self.index.get("findings") or []]
        cmp_ = {"label": self.other.label, "run": self.other.run_dir} if self.other else None
        return {**rest, "procs": procs, "steps": steps, "metas": metas, "findings": fs, "compare": cmp_, "wire": 3}
