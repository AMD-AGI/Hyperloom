# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The normalized kernel table birdeye reads every source as (``ruppell.birdeye.readers`` says what its
columns mean), a run's steps as columns, and the table kept as files."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np

from ruppell.engine import short_name

KIND_KERNEL, KIND_MEMCPY, KIND_MEMSET = 0, 1, 2
KIND_NAMES = {KIND_KERNEL: "kernel", KIND_MEMCPY: "memcpy", KIND_MEMSET: "memset"}
LAUNCH_UNKNOWN, LAUNCH_EAGER, LAUNCH_GRAPH = 0, 1, 2
LAUNCH_NAMES = {LAUNCH_UNKNOWN: "unknown", LAUNCH_EAGER: "eager", LAUNCH_GRAPH: "graph"}
# a collective call's fields in the table (the rank and how it was launched stay out, so one
# call kind is one entry across ranks)
COLL_KEYS = ("op", "backend", "dtype", "numel", "bytes", "world")

COLS = {
    "rank": np.int32,
    "device": np.int64,
    "stream": np.int64,
    "name": np.int32,
    "start": np.int64,
    "end": np.int64,
    "kind": np.int8,
    "step": np.int64,
    "scope": np.int32,
    "op": np.int32,
    "sig": np.int32,
    "inst": np.int64,
    "launch": np.int8,
    "linked": bool,
    "coll": np.int32,
}
# every step a rank recorded, traced or not (Kernels.all_steps): the rank, the step id, its kind (index into
# step_kinds), whether it is an engine step, when it began and ended on the host (ns on the rank's own
# profiler clock, the one its GPU times are on; -1: not recorded), and whether it was traced
ALL_STEP_COLS = {
    "rank": np.int32,
    "step": np.int64,
    "kind": np.int32,
    "engine": bool,
    "host_begin": np.int64,
    "host_end": np.int64,
    "traced": bool,
}
PLAIN_STEP = "step"  # the kind of a step that records neither a kind nor a phase


def step_kind(fields: dict) -> str:
    """A step's kind: an engine step's kind (decode, prefill, mixed), else its
    phase (capture, warmup, a named startup step), else "step".

    A startup step is named for its phase whatever kind it carries: a warmup
    that runs a decode step records the kind "decode" with the phase "warmup",
    and is no decode step of the serving. Counted as one, it joins the engine's
    decode steps in every table by step kind, with its first-use costs, and on
    a sampled run it is weighed as they are, though startup is never sampled."""
    if not fields:
        return PLAIN_STEP
    phase = fields.get("phase")
    if phase is not None and str(phase) != "engine":
        return str(phase)
    return str(fields.get("kind") or phase or PLAIN_STEP)


def recorded_steps(step_fields: Dict[int, dict], step_cpu: Dict[int, list], traced) -> dict:
    """Every step a process recorded, traced or not, in the order of their ids, as columns.

    A step is in the analysis (``steps``) only when both of its marker kernels were recorded. With kernel
    records off (detail sampling, RUPPELL_DETAIL=K/N) the API launches no marker, and still writes the step's
    fields and the host times it began and ended (steps.tsv: engine.Proc.step_fields and step_cpu). So these
    are the run's steps, and ``traced`` says which of them have a GPU period.

    Columns: step, kind (step_kind), phase (the fields' phase; None without one), host_begin and host_end
    (ns on the process's profiler clock, the one its GPU times are on; -1: not recorded), traced, and fields
    (JSON text). ``traced``: the ids of the analysis's steps (Analysis.step_list)."""
    traced = {int(s) for s in traced}
    ids = sorted(set(step_fields) | set(step_cpu) | traced)
    kind, phase, fields = [], [], []
    begin, end = np.full(len(ids), -1, np.int64), np.full(len(ids), -1, np.int64)
    for i, s in enumerate(ids):
        f = step_fields.get(s) or {}
        cpu = step_cpu.get(s) or (None, None)
        kind.append(step_kind(f))
        phase.append(None if f.get("phase") is None else str(f["phase"]))
        if cpu[0] is not None:
            begin[i] = cpu[0]
        if cpu[1] is not None:
            end[i] = cpu[1]
        fields.append(json.dumps(f))
    return {
        "step": np.array(ids, np.int64),
        "kind": kind,
        "phase": phase,
        "host_begin": begin,
        "host_end": end,
        "traced": np.array([s in traced for s in ids], bool),
        "fields": fields,
    }


def steps_as_recorded(steps: List[dict]) -> dict:
    """A part's steps as recorded_steps' columns, for a source whose steps are all it knows of them (a
    profiler's trace, a Chrome trace): each one traced, none with a host time, in the order of their ids.
    The fields stay as they are (dicts)."""
    steps = sorted(steps, key=lambda s: int(s["step"]))
    f = [s.get("fields") or {} for s in steps]
    n = len(steps)
    return {
        "step": np.array([int(s["step"]) for s in steps], np.int64),
        "kind": [s.get("kind") or step_kind(x) for s, x in zip(steps, f)],
        "phase": [None if x.get("phase") is None else str(x["phase"]) for x in f],
        "host_begin": np.full(n, -1, np.int64),
        "host_end": np.full(n, -1, np.int64),
        "traced": np.ones(n, bool),
        "fields": f,
    }


def step_keys(*tables: Dict[str, np.ndarray]) -> List[np.ndarray]:
    """One number per (rank, step) of each table (its "rank" and "step" columns): the same number for the same
    rank and step in every table, so steps of one table are found in another. A step id can be any size (an
    adapter numbers its named startup steps from 2**40, a program as it likes), so the ids are numbered in
    their order first: a rank and a step id never share bits."""
    steps = [np.asarray(t["step"], np.int64) for t in tables]
    uniq, inv = np.unique(np.concatenate(steps) if steps else np.zeros(0, np.int64), return_inverse=True)
    n = max(len(uniq), 1)
    out, at = [], 0
    for t, st in zip(tables, steps):
        out.append(np.asarray(t["rank"], np.int64) * n + inv[at : at + len(st)])
        at += len(st)
    return out


def all_steps_of_steps(steps: Dict[str, np.ndarray], step_fields: List[dict]) -> Dict[str, np.ndarray]:
    """Kernels.steps as Kernels.all_steps, for a table that holds only its traced steps: in the order of
    rank and step id."""
    n = len(steps["step"])
    o = np.lexsort((steps["step"], steps["rank"]))
    engine = np.array([(f or {}).get("phase") == "engine" for f in step_fields], bool)
    return {
        "rank": steps["rank"][o].astype(np.int32),
        "step": steps["step"][o].astype(np.int64),
        "kind": steps["kind"][o].astype(np.int32),
        "engine": engine[o] if n else engine,
        "host_begin": np.full(n, -1, np.int64),
        "host_end": np.full(n, -1, np.int64),
        "traced": np.ones(n, bool),
    }


class Kernels:
    """The normalized kernel table, its steps, ranks and provenance."""

    def __init__(self):
        self.c: Dict[str, np.ndarray] = {k: np.zeros(0, dt) for k, dt in COLS.items()}
        self.names: List[str] = []
        self.ops: List[str] = []
        self.scopes: List[str] = []
        self.sigs: List[tuple] = []
        # collective calls (an adapter's): op, backend, dtype, numel, bytes, world
        self.colls: List[dict] = []
        self.ranks: List[dict] = []
        # steps: rank, step id, GPU start and end (ns), kind (index into step_kinds), fields
        self.steps: Dict[str, np.ndarray] = {
            "rank": np.zeros(0, np.int32),
            "step": np.zeros(0, np.int64),
            "start": np.zeros(0, np.int64),
            "end": np.zeros(0, np.int64),
            "kind": np.zeros(0, np.int32),
        }
        self.step_fields: List[dict] = []
        self.step_kinds: List[str] = []
        # every step a rank recorded (ALL_STEP_COLS), traced or not: `steps` holds the traced ones. A run
        # recorded with detail sampling has more of these than of `steps`; another source's are its steps
        self.all_steps: Dict[str, np.ndarray] = {k: np.zeros(0, dt) for k, dt in ALL_STEP_COLS.items()}
        self.info: dict = {}
        # what the database keeps beside birdeye's columns (ruppell.db): row for row, a profiler's own ids
        # for each launch (dispatch, kernel, correlation, queue; a copy's bytes and direction), and the
        # step-marker dispatches the rows leave out, as columns with the rank (the witness reads both)
        self.extra: Dict[str, np.ndarray] = {}
        self.markers: Dict[str, np.ndarray] = {}
        self._short: Optional[List[str]] = None

    def __len__(self) -> int:
        return len(self.c["start"])

    def __getattr__(self, k):
        c = self.__dict__.get("c")
        if c is not None and k in c:
            return c[k]
        raise AttributeError(k)

    @property
    def dur(self) -> np.ndarray:
        return self.c["end"] - self.c["start"]

    def short(self) -> List[str]:
        if self._short is None:
            self._short = [short_name(n) for n in self.names]
        return self._short

    def select(
        self, mask: np.ndarray, steps_mask: Optional[np.ndarray] = None, all_steps_mask: Optional[np.ndarray] = None
    ) -> "Kernels":
        """The rows in ``mask`` (and the steps in ``steps_mask``), sharing the name lists. ``all_steps_mask``:
        which of every recorded step (``all_steps``) the selection holds. Without it, a selection of steps
        holds the steps selected and no untraced one: it does not say which of those it covers."""
        t = Kernels()
        t.c = {k: v[mask] for k, v in self.c.items()}
        for k in ("names", "ops", "scopes", "sigs", "colls", "ranks", "step_kinds", "info", "_short"):
            setattr(t, k, getattr(self, k))
        sm = steps_mask if steps_mask is not None else np.ones(len(self.steps["step"]), bool)
        t.steps = {k: v[sm] for k, v in self.steps.items()}
        t.step_fields = [f for f, keep in zip(self.step_fields, sm.tolist()) if keep]
        am = all_steps_mask
        if am is None and steps_mask is None:
            am = np.ones(len(self.all_steps["step"]), bool)
        elif am is None:
            every, kept = step_keys(self.all_steps, t.steps)
            am = self.all_steps["traced"] & np.isin(every, kept)
        t.all_steps = {k: v[am] for k, v in self.all_steps.items()}
        return t


def save_kernels(t: Kernels, d: str) -> None:
    """The table as one .npy per column (memory-mapped by load_kernels) and its lists in
    kernels.json: how the viewer's index keeps it, for tables over any selection."""
    os.makedirs(d, exist_ok=True)
    for k, v in t.c.items():
        np.save(os.path.join(d, f"c_{k}.npy"), np.ascontiguousarray(v))
    for k, v in t.steps.items():
        np.save(os.path.join(d, f"s_{k}.npy"), np.ascontiguousarray(v))
    for k, v in t.all_steps.items():
        np.save(os.path.join(d, f"a_{k}.npy"), np.ascontiguousarray(v))
    meta = {
        "names": t.names,
        "ops": t.ops,
        "scopes": t.scopes,
        "sigs": [list(s) for s in t.sigs],
        "colls": t.colls,
        "ranks": t.ranks,
        "step_kinds": t.step_kinds,
        "step_fields": t.step_fields,
        "info": t.info,
    }
    with open(os.path.join(d, "kernels.json"), "w") as f:
        json.dump(meta, f, default=str)


def load_kernels(d: str) -> Kernels:
    t = Kernels()
    with open(os.path.join(d, "kernels.json")) as f:
        meta = json.load(f)
    t.c = {k: np.load(os.path.join(d, f"c_{k}.npy"), mmap_mode="r") for k in COLS}
    t.steps = {k: np.load(os.path.join(d, f"s_{k}.npy")) for k in ("rank", "step", "start", "end", "kind")}
    t.names, t.ops, t.scopes, t.colls = meta["names"], meta["ops"], meta["scopes"], meta["colls"]
    t.sigs = [tuple(s) for s in meta["sigs"]]
    t.ranks, t.step_kinds, t.step_fields, t.info = meta["ranks"], meta["step_kinds"], meta["step_fields"], meta["info"]
    if all(os.path.exists(os.path.join(d, f"a_{k}.npy")) for k in ALL_STEP_COLS):
        t.all_steps = {k: np.load(os.path.join(d, f"a_{k}.npy")) for k in ALL_STEP_COLS}
    else:  # saved before the table kept every recorded step: its steps are what it knows
        t.all_steps = all_steps_of_steps(t.steps, t.step_fields)
    return t
