# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The parts a kernel table is built of, one a rank: what a reader gives of a rank (``Builder.add``), how
the parts make one table (``merge_plan``, ``Builder.build``), and what the readers share."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ruppell.birdeye.kernels import COLS, KIND_KERNEL, Kernels, LAUNCH_UNKNOWN, step_kind, steps_as_recorded
from ruppell.engine import MARKER_KERNEL


class _Intern:
    def __init__(self):
        self.items: List = []
        self.index: Dict = {}

    def __call__(self, v) -> int:
        if v is None:
            return -1
        j = self.index.get(v)
        if j is None:
            j = self.index[v] = len(self.items)
            self.items.append(v)
        return j

    def map(self, values: Sequence) -> np.ndarray:
        return np.array([self(v) for v in values], dtype=np.int64)


KD_SUFFIX = re.compile(r"(?:\.kd| \[clone \.kd\])$")


def kernel_symbol(name: str) -> str:
    """A kernel's name without the `.kd` of its kernel-descriptor symbol, which
    ROCm's PyTorch profiler (Kineto) keeps (`foo.kd`, demangled `f(...) [clone
    .kd]`) and a ruppell run does not, so every source names a kernel alike
    (MI350, torch 2.13: every Kineto name matched a ruppell one once stripped)."""
    return KD_SUFFIX.sub("", name)


# a step-marker dispatch's columns in the database (ruppell.db's markers): its place among the process's
# dispatches as the source holds them, its times, the profiler's ids (-1: none) and ruppell's marker code
# (step << 2 | 1 begin or 2 end; -1 for a profiler that knows none)
MARKER_COLS = ("seq", "start", "end", "dispatch_id", "kernel_id", "corr", "queue", "code")


def marker_columns(rows: List[dict]) -> Dict[str, np.ndarray]:
    """Marker dispatches (dicts with start and end, and whichever of MARKER_COLS and the name the
    source has) as columns."""

    def ival(v):
        return -1 if v is None else int(v)

    out = {
        k: np.array([ival(r.get(k, i if k == "seq" else None)) for i, r in enumerate(rows)], np.int64)
        for k in MARKER_COLS
    }
    out["name"] = np.array([str(r.get("name") or "") for r in rows], object)
    return out


def launch_ids(rows: List[dict], keys=("dispatch_id", "kernel_id", "corr", "queue", "bytes", "direction")):
    """A profiler's own ids for each row (dicts; None: -1), as Kernels.extra columns."""
    return {k: np.array([-1 if r.get(k) is None else int(r[k]) for r in rows], np.int64) for k in keys}


def _seq_markers(rows: List[dict]) -> List[dict]:
    """The step-marker dispatches among a process's rows, each with its place among them."""
    return [{**r, "seq": i} for i, r in enumerate(rows) if MARKER_KERNEL in r.get("name", "")]


# the columns holding indices into a list, and the list each indexes
LISTED = {"name": "names", "op": "ops", "scope": "scopes", "sig": "sigs", "coll": "colls"}


def remap_ids(m: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Part-local indices ``v`` (-1 for none) through ``m``, local to global."""
    out = np.full(len(v), -1, np.int32)
    ok = v >= 0
    out[ok] = m[v[ok]]
    return out


def part_meta(p: dict) -> dict:
    """A Builder part without its rows: what merge_plan needs."""
    return {
        "rank": p["rank"],
        "n": p["n"],
        "lists": p["lists"],
        "steps": p["steps"],
        "all_steps": p.get("all_steps"),
        "inst_max": int(p["inst"].max()) if p["n"] else -1,
    }


def _plan_ranks(info: dict, metas: List[dict]) -> List[dict]:
    """The parts' ranks, each labelled: by its number where the source names it, else in the order the source
    lists its processes, which a note then says."""
    any_known = any(m["rank"].get("rank") is not None for m in metas)
    ranks = []
    for i, m in enumerate(metas):
        r = m["rank"]
        if r.get("rank") is not None:
            r["label"] = f"rank {r['rank']}"
        else:
            r["label"] = f"process {i}" if any_known else f"rank {i}"
            r["rank_from"] = "order"
        ranks.append(r)
    if not any_known and metas:
        info.setdefault("notes", []).append(
            "ranks are numbered in the order the source lists processes; it does not name them"
        )
    return ranks


def _plan_lists(metas: List[dict]) -> dict:
    """The table's lists, in the order parts and their lists come, each part's local-to-global index maps,
    and the base of each part's op invocations."""
    g = {lst: _Intern() for lst in LISTED.values()}
    maps, inst_base = [], []
    base = 0
    for m in metas:
        maps.append({col: g[lst].map(m["lists"][lst]) for col, lst in LISTED.items()})
        inst_base.append(base)
        if m["n"]:
            base = (m["inst_max"] + base if m["inst_max"] >= 0 else -1) + 1
    return {
        **{lst: g[lst].items for lst in LISTED.values()},
        "maps": maps,
        "inst_base": inst_base,
    }


def _plan_steps(metas: List[dict], kinds: _Intern) -> dict:
    """The parts' steps as the table's columns, and their fields: a step's kind is numbered by ``kinds``."""
    srank, sstep, sstart, send, skind, sfields = [], [], [], [], [], []
    for i, m in enumerate(metas):
        for s in m["steps"]:
            srank.append(i)
            sstep.append(int(s["step"]))
            sstart.append(int(s["start"]))
            send.append(int(s["end"]))
            skind.append(kinds(s.get("kind") or step_kind(s.get("fields") or {})))
            sfields.append(s.get("fields") or {})
    return {
        "step_fields": sfields,
        "steps": {
            "rank": np.array(srank, np.int32),
            "step": np.array(sstep, np.int64),
            "start": np.array(sstart, np.int64),
            "end": np.array(send, np.int64),
            "kind": np.array(skind, np.int32),
        },
    }


def _plan_all_steps(metas: List[dict], kinds: _Intern) -> dict:
    """Every recorded step of the parts as the table's columns (a part's own, or its steps when it has no
    more to say), with their phases and fields, row for row."""
    every = [m.get("all_steps") or steps_as_recorded(m["steps"]) for m in metas]

    def col(k, dt):
        return np.concatenate([np.asarray(a[k]).astype(dt) for a in every]) if every else np.zeros(0, dt)

    all_steps = {
        "rank": np.concatenate([np.full(len(a["step"]), i, np.int32) for i, a in enumerate(every)])
        if every
        else np.zeros(0, np.int32),
        "step": col("step", np.int64),
        "kind": np.array([kinds(k) for a in every for k in a["kind"]], np.int32),
        "engine": np.array([p == "engine" for a in every for p in a["phase"]], bool),
        "host_begin": col("host_begin", np.int64),
        "host_end": col("host_end", np.int64),
        "traced": col("traced", bool),
    }
    return {
        "all_steps": all_steps,
        "all_step_phase": [p for a in every for p in a["phase"]],
        "all_step_fields": [f for a in every for f in a["fields"]],
    }


def merge_plan(info: dict, metas: List[dict]) -> dict:
    """How parts (one rank each, with part-local lists) make one table: the global lists, in
    the order parts and their lists come; each part's local-to-global index maps and the
    base of its op invocations; the ranks, labelled; the steps; and every recorded step
    (``all_steps``: a part's own, recorded_steps', or its steps when it has no more to say;
    their phases and fields, row for row, are ``all_step_phase`` and ``all_step_fields``). The step
    kinds are numbered by the steps first, so a kind only untraced steps have comes after them.
    Builder.build applies it with numpy, ruppell.db in DuckDB, one part per worker process."""
    ranks = _plan_ranks(info, metas)
    kinds = _Intern()
    steps = _plan_steps(metas, kinds)
    recorded = _plan_all_steps(metas, kinds)
    return {**_plan_lists(metas), "ranks": ranks, "step_kinds": kinds.items, **steps, **recorded}


@dataclasses.dataclass(frozen=True)
class Columns:
    """One rank's rows as a reader has them, column by column (``Builder.rows_of``). The ``*_idx`` are per-row
    indices into the part's own lists (-1 for none); ``inst``, per-row launch-group ids, unique within the
    part; ``inst0``, where rows without ``inst`` start counting. A column not given takes the table's
    default."""

    name_idx: object
    start: object
    end: object
    device: object = None
    stream: object = None
    kind: object = None
    step: object = None
    op_idx: object = None
    scope_idx: object = None
    sig_idx: object = None
    inst: object = None
    launch: object = None
    linked: object = None
    coll_idx: object = None
    inst0: int = 0


#: The columns a reader gives ``Builder.add``: ``Columns``' but ``inst0``.
_ADDED = tuple(f.name for f in dataclasses.fields(Columns) if f.name != "inst0")


@dataclasses.dataclass(frozen=True)
class _Rest:
    """What a reader gives ``Builder.add`` of a rank beside its columns: the part's own lists, its steps, and
    what the database keeps (``Builder.add`` says what each is)."""

    names: List[str]
    ops: Optional[List] = None
    scopes: Optional[List] = None
    sigs: Optional[List] = None
    colls: Optional[List] = None
    steps: Optional[List[dict]] = None
    extra: Optional[Dict[str, np.ndarray]] = None
    markers: Optional[List[dict]] = None
    all_steps: Optional[dict] = None


class Builder:
    """Collects one part per rank and interns names, ops, scopes and
    signatures into one table."""

    def __init__(self, info: dict):
        self.info = info
        self.parts: List[dict] = []

    @staticmethod
    def lists_of(names=None, ops=None, scopes=None, sigs=None, colls=None):
        """A part's own lists and, for each list given, the map from its positions into them: (lists, maps).
        Needs no rows, so a part taken a block of rows at a time (the database's worker) maps every block
        through the same lists. A list not given has no map (its column is -1 throughout)."""
        li = {lst: _Intern() for lst in LISTED.values()}

        def to(lst, intern):
            if lst is None:
                return None
            return intern.map(lst) if lst else np.zeros(0, np.int64)

        maps = {
            "name": to([kernel_symbol(x) for x in names] if names is not None else None, li["names"]),
            "op": to(ops, li["ops"]),
            "scope": to(scopes, li["scopes"]),
            "sig": to(
                [json.dumps(x, sort_keys=True, default=str) if x is not None else None for x in sigs]
                if sigs is not None
                else None,
                li["sigs"],
            ),
            "coll": to(
                [json.dumps(c, sort_keys=True, default=str) if c else None for c in colls]
                if colls is not None
                else None,
                li["colls"],
            ),
        }
        return {lst: i.items for lst, i in li.items()}, maps

    @staticmethod
    def rows_of(n: int, maps: dict, **columns) -> dict:
        """``n`` rows' columns as a part holds them, from a reader's (``Columns``' fields, as keywords): the
        ``*_idx`` through ``maps`` (lists_of), the rest in the table's types."""
        c = Columns(**columns)

        def col(v, dt, fill):
            if v is None:
                return np.full(n, fill, dt)
            return np.asarray(v).astype(dt, copy=False)

        def remap(m, idx):
            if m is None or idx is None:
                return np.full(n, -1, np.int32)
            idx = np.asarray(idx, dtype=np.int64)
            out = np.full(n, -1, np.int32)
            ok = idx >= 0
            out[ok] = m[idx[ok]]
            return out

        return {
            "name": remap(maps["name"], c.name_idx),
            "start": col(c.start, np.int64, 0),
            "end": col(c.end, np.int64, 0),
            "device": col(c.device, np.int64, 0),
            "stream": col(c.stream, np.int64, 0),
            "kind": col(c.kind, np.int8, KIND_KERNEL),
            "step": col(c.step, np.int64, -1),
            "op": remap(maps["op"], c.op_idx),
            "scope": remap(maps["scope"], c.scope_idx),
            "sig": remap(maps["sig"], c.sig_idx),
            "inst": col(c.inst, np.int64, -1)
            if c.inst is not None
            else np.arange(c.inst0, c.inst0 + n, dtype=np.int64),
            "launch": col(c.launch, np.int8, LAUNCH_UNKNOWN),
            "linked": col(c.linked, bool, False),
            "coll": remap(maps["coll"], c.coll_idx),
        }

    def add(self, rank: dict, n: int, **given):
        """One rank: its rows as keywords (``Columns``' fields but ``inst0``) and, beside them, ``names``,
        ``ops``, ``scopes``, ``sigs`` and ``colls`` (the part's own lists), ``steps``, ``extra``, ``markers``
        and ``all_steps``. ``*_idx``: per-row indices into the part's own lists
        (-1 for none); ``inst``: per-row launch-group ids, unique within the part;
        ``colls``: collective calls as dicts (op, backend, dtype, numel, bytes, world);
        ``extra``: the database's own columns, row for row (Kernels.extra); ``markers``: the
        rank's step-marker dispatches as dicts (marker_columns); ``all_steps``: every step the
        rank recorded, traced or not (recorded_steps' columns), for a source that knows of more
        steps than it has kernels for."""
        cols = {k: given.pop(k) for k in _ADDED if k in given}
        c, rest = Columns(**cols), _Rest(**given)
        # indices into the part's own lists; merge_plan maps them to the table's. A list whose index
        # column is not given is not interned.
        lists, maps = self.lists_of(
            rest.names if c.name_idx is not None else None,
            rest.ops if c.op_idx is not None else None,
            rest.scopes if c.scope_idx is not None else None,
            rest.sigs if c.sig_idx is not None else None,
            rest.colls if c.coll_idx is not None else None,
        )
        part = {
            "rank": rank,
            "n": n,
            **self.rows_of(n, maps, **cols),
            "steps": rest.steps or [],
            "all_steps": rest.all_steps,
            "extra": {k: np.asarray(v, np.int64) for k, v in (rest.extra or {}).items()},
            "markers": marker_columns(rest.markers or []),
        }
        part["lists"] = lists
        self.parts.append(part)

    def build(self) -> Kernels:
        plan = merge_plan(self.info, [part_meta(p) for p in self.parts])
        t = Kernels()
        t.info = self.info
        t.ranks = plan["ranks"]
        t.c = self._columns(plan)
        t.names, t.ops, t.scopes, t.step_kinds = plan["names"], plan["ops"], plan["scopes"], plan["step_kinds"]
        t.sigs = [tuple(json.loads(s)) for s in plan["sigs"]]
        t.colls = [json.loads(s) for s in plan["colls"]]
        t.steps = plan["steps"]
        t.step_fields = plan["step_fields"]
        t.all_steps = plan["all_steps"]
        self._database_columns(t)
        return t

    def _columns(self, plan: dict) -> Dict[str, np.ndarray]:
        """The table's columns: each part's, with its list indices and its op invocations made the table's by
        ``plan`` (merge_plan)."""
        cols = {k: [] for k in COLS}
        for i, p in enumerate(self.parts):
            n = p["n"]
            cols["rank"].append(np.full(n, i, np.int32))
            for k in COLS:
                if k == "rank":
                    continue
                v = p[k]
                if k in LISTED:
                    v = remap_ids(plan["maps"][i][k], v)
                elif k == "inst":
                    v = np.where(v >= 0, v + plan["inst_base"][i], -1)
                cols[k].append(v)
        out = {}
        for k, dt in COLS.items():
            out[k] = np.concatenate(cols[k]).astype(dt, copy=False) if cols[k] else np.zeros(0, dt)
        return out

    def _database_columns(self, t: Kernels) -> None:
        """What the database keeps beside the table's columns, put on ``t``: each part's own ids, row for row,
        and the step-marker dispatches with their rank."""
        for k in sorted({k for p in self.parts for k in p["extra"]}):
            t.extra[k] = np.concatenate([p["extra"].get(k, np.full(p["n"], -1, np.int64)) for p in self.parts])
        if any(len(p["markers"]["start"]) for p in self.parts):
            t.markers = {k: np.concatenate([p["markers"][k] for p in self.parts]) for k in self.parts[0]["markers"]}
            t.markers["rank"] = np.concatenate(
                [np.full(len(p["markers"]["start"]), i, np.int32) for i, p in enumerate(self.parts)]
            )


def file_digest(path: str) -> dict:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": os.path.abspath(path), "bytes": os.path.getsize(path), "sha256": h.hexdigest()[:16]}


def _ns(x) -> int:
    return int(round(float(x) * 1000.0))


def _assign_steps(starts: np.ndarray, iv: List[Tuple[int, int, int]]) -> np.ndarray:
    """Step id per time point: the step whose [start, end] holds it, -1 none."""
    out = np.full(len(starts), -1, np.int64)
    if not iv or not len(starts):
        return out
    iv = sorted(iv)
    s = np.array([x[0] for x in iv], np.int64)
    e = np.array([x[1] for x in iv], np.int64)
    sid = np.array([x[2] for x in iv], np.int64)
    k = np.searchsorted(s, starts, side="right") - 1
    kc = np.clip(k, 0, None)
    ok = (k >= 0) & (starts <= e[kc])
    out[ok] = sid[kc[ok]]
    return out
