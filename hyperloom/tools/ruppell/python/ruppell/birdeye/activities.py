# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What birdeye's tables read, and one analysis over it: a source's activities in DuckDB with the small lists
beside them (``Source``), and the class, the categories and the parent op an analysis gives each row
(``Ctx``)."""

from __future__ import annotations

import dataclasses
import re
from typing import Dict, List, Optional

import numpy as np

from ruppell.birdeye.readers import COLS, Kernels, LAUNCH_GRAPH, all_steps_of_steps
from ruppell.classify import categories, classes, op_category
from ruppell.limits import is_collective


# TraceLens's own collective names (TraceEventUtils.get_communication_regexes at e34b294)
TRACELENS_COMM = re.compile(r"nccl|rccl|cross_device_reduce", re.IGNORECASE)
# TraceLens re-buckets ROCm 7.1's copy kernels as memcpy (TraceEventUtils.is_rocm_legacy_memcpy)
LEGACY_MEMCPY = re.compile(
    r"^(MEMORY_COPY_(HOST_TO_DEVICE|DEVICE_TO_HOST|DEVICE_TO_DEVICE)"
    r"|__amd_rocclr_copyBuffer(Rect)?(Aligned)?)(\.kd)?$"
)
COMP, COMM, MEMCPY = 0, 1, 2
UNION_CC, UNION_ALL = 3, 4  # the class sets beyond the three classes: comp ∪ comm, everything
# the tables' units: an activity's times are in ns; a table's are in microseconds or milliseconds, and its
# shares in percent
NS_PER_US = 1000.0
NS_PER_MS = 1e6
AS_PERCENT = 100
# the columns of the relation ``activities`` a Source holds
ACT_COLS = (
    "seq",
    "rank",
    "device",
    "stream",
    "name_id",
    "start_ns",
    "end_ns",
    "kind",
    "step",
    "scope_id",
    "op_id",
    "sig_id",
    "inst",
    "launch",
    "linked",
    "coll_id",
)
KCOL = {
    "name": "name_id",
    "start": "start_ns",
    "end": "end_ns",
    "scope": "scope_id",
    "op": "op_id",
    "sig": "sig_id",
    "coll": "coll_id",
}


def _need():
    from ruppell.db.builder import need

    return need()


@dataclasses.dataclass(frozen=True)
class Parts:
    """The small parts of a source, in Python: the name, op, scope, signature and collective lists the rows'
    ids index, the ranks, and the steps (as Kernels.steps) with their kinds and their fields."""

    names: List[str] = dataclasses.field(default_factory=list)
    ops: List[Optional[str]] = dataclasses.field(default_factory=list)
    scopes: List[Optional[str]] = dataclasses.field(default_factory=list)
    sigs: List[tuple] = dataclasses.field(default_factory=list)
    colls: List[dict] = dataclasses.field(default_factory=list)
    ranks: List[dict] = dataclasses.field(default_factory=list)
    step_kinds: List[str] = dataclasses.field(default_factory=list)
    steps: Dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    step_fields: List[dict] = dataclasses.field(default_factory=list)


class Source:
    """What the tables read: a DuckDB connection whose relation ``activities`` holds the rows
    (ACT_COLS: birdeye's normalized columns, seq their order), and in Python the small parts:
    the name, op, scope, signature and collective lists the ids index, the ranks, the steps
    (as Kernels.steps, with their fields and kinds), every recorded step, traced or not (as
    Kernels.all_steps; without it, the steps) and the provenance. ``Source.of(Kernels)``
    puts a table in memory; ``ruppell.birdeye.source()`` opens a source's database."""

    def __init__(
        self,
        con,
        info: dict,
        parts: Parts,
        kernels: Optional[Kernels] = None,
        all_steps: Optional[Dict[str, np.ndarray]] = None,
    ):
        self.con, self.info, self.names, self.ops, self.scopes = con, info, parts.names, parts.ops, parts.scopes
        self.sigs, self.colls, self.ranks, self.step_kinds = parts.sigs, parts.colls, parts.ranks, parts.step_kinds
        steps, step_fields = parts.steps, parts.step_fields
        self.steps, self.step_fields = steps, step_fields
        self.all_steps = (
            all_steps if all_steps is not None else (all_steps_of_steps(steps, step_fields) if steps else {})
        )
        self._kernels = kernels
        self._short: Optional[List[str]] = None
        # what one analysis computed and another over this source asks again (the rules after the tables): each
        # rank's timeline, each step's unions and the aligned collectives are the costly passes of a large run,
        # kept per collective classifier (Ctx.comm_mode), which decides each row's class
        self.memo: Dict[tuple, object] = {}

    @classmethod
    def of(cls, t: Kernels) -> "Source":
        duckdb, pa = _need()
        con = duckdb.connect()
        cols = {"seq": np.arange(len(t), dtype=np.int64)}
        for k in ACT_COLS[1:]:
            cols[k] = t.c[next((c for c, v in KCOL.items() if v == k), k)]
        con.register("activities", pa.table(cols))
        # a table made by hand with its steps alone (tests, a caller's own) has no all_steps: its steps then
        every = t.all_steps if len(t.all_steps["step"]) or not len(t.steps["step"]) else None
        parts = Parts(t.names, t.ops, t.scopes, t.sigs, t.colls, t.ranks, t.step_kinds, t.steps, t.step_fields)
        return cls(con, t.info, parts, kernels=t, all_steps=every)

    def short(self) -> List[str]:
        if self._short is None:
            from ruppell.engine import short_name

            self._short = [short_name(n) for n in self.names]
        return self._short

    def kernels(self) -> Kernels:
        """The rows as birdeye's Kernels table (in memory)."""
        if self._kernels is not None:
            return self._kernels
        # the table's columns only: a ruppell run's database has 15 more per row (schema 2)
        r = self.con.execute(
            f"SELECT {', '.join(KCOL.get(k, k) for k in COLS)} FROM activities ORDER BY seq"
        ).fetchnumpy()
        t = Kernels()
        t.c = {k: np.asarray(r[KCOL.get(k, k)]).astype(dt, copy=False) for k, dt in COLS.items()}
        t.names, t.ops, t.scopes, t.sigs, t.colls = self.names, self.ops, self.scopes, self.sigs, self.colls
        t.ranks, t.step_kinds, t.steps = self.ranks, self.step_kinds, self.steps
        t.step_fields, t.info = self.step_fields, self.info
        if self.all_steps:
            t.all_steps = self.all_steps
        self._kernels = t
        return t

    # small helpers over the connection
    def q(self, sql: str, params=None) -> List[tuple]:
        return self.con.execute(sql, params or []).fetchall()

    def qn(self, sql: str, params=None) -> Dict[str, np.ndarray]:
        return self.con.execute(sql, params or []).fetchnumpy()

    def register(self, name: str, cols: Dict[str, np.ndarray]):
        _, pa = _need()
        self.con.register(name, pa.table(cols))


class Ctx:
    """One analysis: the source, the classifier, and the view ``a`` it derives: per row its
    duration d, kind class cls (COMP, COMM, MEMCPY), kernel category cat (ruppell.classify: by its
    name, and where the name gives no hint, by its op and its module), parent category pcat
    (an op name that decides it, else the kernel's) and parent op code (the op, or for a kernel
    with none: "graph" a graph replay, "runtime" an eager launch, "unlinked" its launching call
    is not in the source, "" the source records no launches, rocprofv3)."""

    def __init__(self, s: Source, comm: str = "ruppell"):
        self.s = s
        self.comm_mode = comm
        is_comm = TRACELENS_COMM.search if comm == "tracelens" else is_collective
        names = s.names
        # the categories in force: ruppell's, then any a host's rules file adds (classify.user)
        self.categories = categories()
        # a category for each (name, op, scope) that occurs: the same call the run database's `classes` is
        # filled by, so a table and a query on `kernels.category` give one answer
        tri = s.q("SELECT DISTINCT name_id, op_id, scope_id FROM activities")
        cats = classes(names, s.ops, s.scopes, tri)
        if comm == "tracelens":
            # the category map follows the chosen classifier for collectives
            cats = [
                "comm" if TRACELENS_COMM.search(names[int(t[0])]) else ("other" if c == "comm" else c)
                for t, c in zip(tri, cats)
            ]
        s.register(
            "_tc",
            {
                "name_id": np.array([t[0] for t in tri], np.int32),
                "op_id": np.array([t[1] for t in tri], np.int32),
                "scope_id": np.array([t[2] for t in tri], np.int32),
                "cat": np.array([self.categories.index(c) for c in cats], np.int32),
            },
        )
        s.register(
            "_nm",
            {
                "name_id": np.arange(len(names), dtype=np.int32),
                "comm": np.array([bool(is_comm(n)) for n in names], bool),
                "legacy": np.array([bool(LEGACY_MEMCPY.match(n)) for n in names], bool),
            },
        )
        op_cat = [self.categories.index(c) if (c := op_category(o)) else -1 for o in s.ops]
        s.register("_oc", {"op_id": np.arange(len(s.ops), dtype=np.int32), "ocat": np.array(op_cat, np.int32)})
        n = len(s.ops)
        self.base = int(s.q("SELECT coalesce(min(start_ns), 0) FROM activities")[0][0])
        self.step_u: Optional[np.ndarray] = None
        self.pnames = list(s.ops) + ["graph", "runtime", "unlinked", ""]
        unlinked = n + 2 if s.info.get("launches_recorded", True) else n + 3
        s.con.execute(f"""
            CREATE OR REPLACE TEMP VIEW a AS
            SELECT x.seq, x.rank, x.stream, x.name_id, x.start_ns AS s, x.end_ns AS e, x.end_ns - x.start_ns AS d,
                   x.kind, x.step, x.scope_id, x.op_id, x.sig_id, x.inst, x.launch, x.linked, x.coll_id,
                   tc.cat,
                   CASE WHEN x.kind = 1 OR (x.kind = 0 AND nm.legacy) THEN {MEMCPY}
                        WHEN nm.comm AND x.kind <> 2 THEN {COMM} ELSE {COMP} END AS cls,
                   CASE WHEN x.op_id >= 0 AND oc.ocat >= 0 THEN oc.ocat ELSE tc.cat END AS pcat,
                   CASE WHEN x.op_id >= 0 THEN x.op_id WHEN x.launch = {LAUNCH_GRAPH} THEN {n}
                        WHEN x.linked THEN {n + 1} ELSE {unlinked} END AS code
            FROM activities x LEFT JOIN _nm nm ON nm.name_id = x.name_id LEFT JOIN _oc oc ON oc.op_id = x.op_id
                 LEFT JOIN _tc tc ON tc.name_id = x.name_id AND tc.op_id = x.op_id AND tc.scope_id = x.scope_id""")


def _rank_name(s: Source, i: int) -> str:
    return s.ranks[i]["label"]
