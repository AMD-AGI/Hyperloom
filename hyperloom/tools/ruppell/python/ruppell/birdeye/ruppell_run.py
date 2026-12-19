# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A ruppell run directory as a kernel table: its processes' analyses, a part a working process."""

from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np

from ruppell.birdeye.kernels import (
    COLL_KEYS,
    KIND_KERNEL,
    KIND_MEMCPY,
    KIND_MEMSET,
    Kernels,
    LAUNCH_EAGER,
    LAUNCH_GRAPH,
    recorded_steps,
    step_kind,
)
from ruppell.birdeye.parts import Builder, _Intern
from ruppell.refusal import Refusal

# a kernel's scope key where a range of the program's own stands for its scope: this less the range's name id
# (ruppell's scope ids are above 0)
FIRST_RANGE_KEY = -2
NO_CAPTURE = -2  # the capture of a graph that records none


def _uniq_index(values: np.ndarray):
    u, inv = np.unique(values, return_inverse=True)
    return u, inv.reshape(-1)


def _sorted_member(x: np.ndarray, sorted_vals: np.ndarray) -> np.ndarray:
    """np.isin(x, sorted_vals) for sorted ``sorted_vals`` (duplicates allowed), by binary search."""
    if not len(sorted_vals):
        return np.zeros(len(x), bool)
    i = np.searchsorted(sorted_vals, x)
    return sorted_vals[np.clip(i, 0, len(sorted_vals) - 1)] == x


def read_ruppell(run_dir: str, res: Optional[dict] = None) -> Kernels:
    """``res``: analyze_run's result when the caller has it already (the viewer's index)."""
    from ruppell.engine import analyze_run

    res = res or analyze_run(run_dir)
    facts = [ruppell_facts(a) for a in res["analyses"]]
    work = [a for a, f in zip(res["analyses"], facts) if f["has_work"]]
    if not work:
        raise Refusal(f"{run_dir}: no process ran kernels")
    wf = [f for f in facts if f["has_work"]]
    info = ruppell_info(wf, res["merge"], os.path.abspath(run_dir))
    b = Builder(info)
    for rank, n, cols, coverage, _ in ruppell_parts(work):
        b.add(rank, n, **cols)
        info["coverage"].append(coverage)
    ruppell_finish(info, wf)
    return b.build()


def ruppell_facts(a) -> dict:
    """What the run's info needs of one process, small and picklable, so that a worker per
    process can return it (ruppell.db): whether it ran kernels, its build, host and platform,
    and, for the merge across ranks (engine.merge_report), its engine steps' fingerprints, how many it
    recorded, and whether its rank schedules its own batch."""
    p = a.proc
    r = a.report
    return {
        "label": p.label,
        "host": p.name.rsplit("-", 1)[0],
        "run_info": p.run_info,
        "platform": p.platform,
        "meta": p.meta,
        "op_tree": bool(len(p.ops)),
        "copies_recorded": p.copies_recorded,
        "has_work": bool(len(p.d) and (~a.is_marker).any()),
        "incomplete": bool(r["steps"].get("engine_steps")) and not r["records_complete"],
        "rank_batches": p.context.get("rank_batches"),
        "engine_steps_recorded": p.engine_steps_recorded,
        "engine_steps": [
            {"step": s["step"], "fields": {"phase": "engine", "fingerprint": s["fields"].get("fingerprint")}}
            for s in a.step_list
            if s["fields"].get("phase") == "engine"
        ],
    }


def ruppell_info(facts: List[dict], merge: dict, source: str) -> dict:
    """The run's info from its working processes' facts, before their parts are added."""
    f0 = facts[0]
    builds = {f["label"]: f["run_info"] for f in facts}
    hosts = {f["host"] for f in facts}
    return {
        "format": "ruppell",
        "source": source,
        "profiler": f"ruppell ({f0['platform']}, ROCm profiler SDK)",
        "platform": f0["platform"],
        "build": f0["run_info"],
        "builds_differ": len({json.dumps(b, sort_keys=True) for b in builds.values()}) > 1,
        "op_tree": any(f["op_tree"] for f in facts),
        "same_clock": len(hosts) == 1,
        "merge": merge,
        "coverage": [],
        "notes": [],
    }


def ruppell_finish(info: dict, facts: List[dict]) -> None:
    """The run's info after its parts: copies, limitations, the note on several hosts."""
    from ruppell.limits import for_run

    incomplete = any(f["incomplete"] for f in facts)
    info["copies_recorded"] = all(f["copies_recorded"] for f in facts)
    # the record says whether kernel records were switched off and on (detail sampling): a report reads it
    # here, not from how many steps have kernels
    info["detail_sampled"] = any(
        bool(f["meta"].get("detail_toggles") or f["meta"].get("detail_sampling")) for f in facts
    )
    info["limitations"] = for_run(
        facts[0]["meta"], cpu_ops=info["op_tree"], incomplete=incomplete, copies=info["copies_recorded"]
    )
    if len({f["host"] for f in facts}) > 1:
        info["notes"].append(
            "processes on several hosts: start skew across ranks is not computed "
            "(clock alignment across nodes is untested)"
        )


class RuppellPart:
    """One working process's rows for the table: its kernels, then its memory copies and sets. In two steps,
    so that a caller can take the rows a block at a time. The database's worker does: a rank's columns held
    whole doubled its peak memory.

    - **Once, for the whole rank** (here): the part's lists (kernel names, scopes, ops, signatures, collective
      calls), each row's index into them, and each row's op invocation. These need every row at once: a pass
      for the distinct values, a sort. They are kept in the narrowest type that holds them.
    - **Per block of rows** (`rows`): everything else, gathered from the records and the analysis.
    """

    def __init__(self, a):
        self.a = a
        work = np.nonzero(~a.is_marker)[0]
        self._name_rows(work)
        scope_ops = self._scope_rows(work)
        co = self._op_rows(work, scope_ops)
        self._coll_rows(work)
        self._inst_rows(work, co)
        self._facts()

    def _name_rows(self, work: np.ndarray) -> None:
        """The part's names, its kernels' then its copies', and each row's index into them; and how many rows
        it has of each."""
        a = self.a
        p, d = a.proc, a.proc.d
        n = len(work)
        uk, kinv = _uniq_index(d["kernel_id"][work])
        names = [a.kernel_name.get(int(k), f"kernel_{int(k)}") for k in uk.tolist()]
        # memory copies and sets (copies.bin) follow the kernels in this rank's rows
        cp = p.copies
        m = len(cp)
        self.work, self.n_kernels, self.n_copies, self.n = work, n, m, n + m
        # copies: one invocation each, named by kind and direction ("Memcpy HtoD", "Memset")
        cnames = sorted(set(a.copy_names))
        cidx = np.array([len(names) + cnames.index(x) for x in a.copy_names], np.int64) if m else np.zeros(0, np.int64)
        self.names = names + cnames
        # what each list entry is, whatever its place in the list (``keys``): a slice of a process has the
        # entries its rows use, and the process's lists are their union, in the order below
        self.name_keys = [(0, int(k)) for k in uk.tolist()] + [(1, c) for c in cnames]
        self.name_idx = np.concatenate([kinv, cidx]).astype(np.int32)
        del uk, kinv, cidx

    def _scope_rows(self, work: np.ndarray) -> list:
        """The part's scopes and each row's index into them. Returns each scope's op, by which the ops' list
        begins."""
        a = self.a
        p = a.proc
        n, m = self.n_kernels, self.n_copies
        # a kernel without a ruppell scope takes its NVTX (ROCTX) range, as "nvtx:<range>"
        # (ruppell's scopes stay innermost, ranges sit outside them); those
        # keys are FIRST_RANGE_KEY - the range's name id, apart from ruppell's scope ids (> 0)
        ksc = a.scope[work].astype(np.int64)
        nv = a.nvtx[work] if len(p.ranges) else np.full(n, -1, np.int64)
        by_range = (ksc <= 0) & (nv >= 0)
        if by_range.any():
            ksc = np.where(by_range, FIRST_RANGE_KEY - p.ranges["name"][np.clip(nv, 0, None)].astype(np.int64), ksc)
        sc = np.concatenate([ksc, a.copy_scope.astype(np.int64)]) if m else ksc
        del ksc, nv, by_range
        us_, sinv = _uniq_index(sc)
        del sc
        scope_names, scope_ops = [], []
        for s in us_.tolist():
            if s <= FIRST_RANGE_KEY:
                dom, text = p.range_names.get(FIRST_RANGE_KEY - s, ("?", "?"))
                lbl = "nvtx:" + (text if dom in ("default", "roctx") else f"{dom}:{text}")
                scope_names.append(lbl)
                scope_ops.append(lbl)
                continue
            si = a.scope_info(s) if s > 0 else None
            scope_names.append(si["name"] if si else None)
            scope_ops.append(str(si.get("op") or si["name"]) if si else None)
        known = np.array([x is not None for x in scope_names], bool)
        self.scopes = scope_names
        self.scope_keys = [int(x) for x in us_.tolist()]
        self.sig_keys: List[int] = []
        self.scope_idx = np.where(known[sinv], sinv, -1).astype(np.int32)
        del sinv
        return scope_ops

    def _op_rows(self, work: np.ndarray, scope_ops: list) -> np.ndarray:
        """The part's ops and signatures and each row's index into them: a scope's op first, then the aten ops.
        Returns each kernel's op record (its index in the process's ops, -1 none)."""
        a = self.a
        p = a.proc
        n, m = self.n_kernels, self.n_copies
        co = a.cpu_op[work]
        has_op = co >= 0
        ops_list: List[Optional[str]] = list(scope_ops)  # op index space: scope ops first, then aten ops
        op_idx = self.scope_idx.copy()
        sigs: List[Optional[tuple]] = []
        sig_idx = np.full(n + m, -1, np.int32)
        if has_op.any():
            sig_id = p.ops["id"][co[has_op]].astype(np.int64)
            ug, ginv = _uniq_index(sig_id)
            del sig_id
            self.sig_keys = [int(g) for g in ug.tolist()]
            base = len(ops_list)
            for g in ug.tolist():
                sg = p.op_sigs.get(int(g), {})
                ops_list.append(str(sg.get("name", f"op {g}")))
                sigs.append((sg.get("dims"), sg.get("types")))
            op_idx[:n][has_op] = base + ginv  # copies have no aten op
            sig_idx[:n][has_op] = ginv
            del ginv
        self.ops, self.op_idx, self.sigs, self.sig_idx = ops_list, op_idx, sigs, sig_idx
        return co

    def _coll_rows(self, work: np.ndarray) -> None:
        """The part's collective calls and each row's index into them."""
        from ruppell.engine import NCCL_DTYPE, NCCL_OP

        a = self.a
        p, d = a.proc, a.proc.d
        n, m = self.n_kernels, self.n_copies
        # the collective call that launched each kernel (an adapter's), with what
        # NCCL chose for it (its profiler plugin's record: algorithm, protocol, channels). A
        # kernel NCCL recorded but no adapter did takes its call from NCCL's record. Copies: none.
        tasks = (p.nccl or {}).get("tasks", [])
        nt = getattr(a, "nccl_task", np.full(len(d), -1, np.int64))[work]
        tkind = _Intern()
        tk = np.full(n, -1, np.int64)
        for j in np.nonzero(nt >= 0)[0].tolist():
            k = tasks[int(nt[j])]
            tk[j] = tkind((k["func"], k["datatype"], k["count"], k["algo"], k["proto"], k["channels"], k["comm"]))
        del nt
        # number NCCL's task kinds by their values, not by which row met one first: the order of the calls
        # below then depends on the calls alone, and is the same for a slice of the process as for all of it
        by_value = sorted(
            range(len(tkind.items)), key=lambda i: tuple((0, v) if v is not None else (1, 0) for v in tkind.items[i])
        )
        kinds = [tkind.items[i] for i in by_value]
        if len(by_value):
            place = np.empty(len(by_value), np.int64)
            place[by_value] = np.arange(len(by_value))
            tk = np.where(tk >= 0, place[np.clip(tk, 0, None)], -1)
        # the distinct (call, task) pairs in their sorted order, through one integer key that sorts as the
        # pairs do (np.unique over the pairs as columns took 41 s on a rank of 42 M kernels; this, 2 s)
        span = len(kinds) + 1
        ukey, pinv = np.unique(a.coll[work].astype(np.int64) * span + (tk + 1), return_inverse=True)
        del tk
        upair = np.stack([ukey // span, ukey % span - 1])
        pinv = pinv.reshape(-1)
        coll_list = []
        for c, ti in upair.T.tolist():
            ci = a.coll_info(c) if c > 0 else None
            call = {k: ci.get(k) for k in COLL_KEYS} if ci else None
            if ti >= 0:
                func, dt, cnt, algo, proto, ch, comm = kinds[ti]
                if call is None:
                    dname, size = NCCL_DTYPE.get(dt, (dt, None))
                    call = {
                        "op": NCCL_OP.get(func, func),
                        "backend": "nccl",
                        "dtype": dname,
                        "numel": cnt,
                        "bytes": cnt * size if size else None,
                        "world": p.nccl["comms"].get(comm, {}).get("ranks"),
                    }
                call = {**call, "algo": algo, "proto": proto, "channels": ch}
            coll_list.append(call)
        has_call = np.array([x is not None for x in coll_list], bool)
        self.colls = coll_list
        # what each entry is, whatever its place: the call's kind and NCCL's task kind (None: none)
        self.coll_keys = [(int(c), kinds[ti] if ti >= 0 else None) for c, ti in upair.T.tolist()]
        self.coll_idx = np.concatenate([np.where(has_call[pinv], pinv, -1), np.full(m, -1, np.int64)]).astype(np.int32)
        del pinv

    def _inst_rows(self, work: np.ndarray, co: np.ndarray) -> None:
        """Each row's op invocation (``co``: each kernel's op record, -1 none).

        The op invocation: with the CPU op tree, the aten op record (eager) or
        (op record, graph, replay) for a replayed kernel; otherwise the launching
        call (eager) or the kernel itself (one op per replayed kernel, as the
        PyTorch-profiler export writes it). Its key is (type, key 1, key 2), in values that mean the same
        in a slice of the process as in all of it:
          0  eager, no op       the launching call's correlation id
          1  eager, an op       the op record's row in the file
          2  replayed, an op    the op record's row; the graph's capture and the replay's number in it
          3  replayed, no op    the kernel's own row among the process's
        A copy is an invocation of its own, after every kernel's.
        ``inst`` numbers the keys in their order: the rows are sorted by key and numbered where it changes,
        the keys compared one at a time, never stacked.
        """
        a = self.a
        p, d = a.proc, a.proc.d
        n, m = self.n_kernels, self.n_copies
        has_op = co >= 0
        replayed = getattr(a, "is_replayed", np.zeros(len(d), bool))[work]
        typ = np.where(replayed, np.where(has_op, 2, 3), np.where(has_op, 1, 0)).astype(np.int8)
        del replayed, has_op
        rows = getattr(p, "rows", None) or {}  # a slice of a process: its rows' numbers in each file
        own = self.row_numbers(work)
        op_row = np.where(co >= 0, rows["ops.bin"][np.clip(co, 0, None)], -1) if "ops.bin" in rows else co
        k1 = np.where(typ == 0, d["corr"][work].astype(np.int64), np.where(typ == 3, own, op_row))
        del co, op_row, own
        # the graph by its capture (NO_CAPTURE: none), and the replay's number among that graph's in the whole
        # process
        captures = [NO_CAPTURE if g.get("capture") is None else int(g["capture"]) for g in a.graphs]
        capture = np.array(captures + [NO_CAPTURE], np.int64)
        replay = self.replay_numbers(work)
        span = int(len(getattr(a, "launch_corr", ()))) + 2
        if n and int(replay.max()) + 1 >= span:
            raise RuntimeError(
                f"{p.name}: replay {int(replay.max())} of a graph, with {span - 2} graph launches recorded"
            )
        k2 = np.where(typ == 2, (capture[a.graph[work]] + 2) * span + (replay + 1), 0)
        del replay
        # kept for a slice of a process only: its rows are numbered with the other slices', by these keys
        self.inst_key = (typ, k1, k2) if getattr(p, "plan", None) is not None else None
        order = np.lexsort((k2, k1, typ))
        new = np.ones(n, bool)
        if n > 1:
            differ = np.zeros(n - 1, bool)
            for k in (typ, k1, k2):
                ks = k[order]
                differ |= ks[1:] != ks[:-1]
                del ks
            new[1:] = differ
            del differ
        inst = np.empty(n, np.int64)
        inst[order] = np.cumsum(new) - 1
        del order, new
        self.inst = np.concatenate([inst, (inst.max() + 1 if n else 0) + np.arange(m, dtype=np.int64)]) if m else inst

    def _facts(self) -> None:
        """What goes with the rows: the launching calls' ids, the rank, its steps and its coverage entry."""
        from ruppell.census import _offset

        a = self.a
        p = a.proc
        # whether each launching call is in the records: a binary search in the calls' sorted correlation
        # ids (np.unique of 136 M calls' ids took 108 s on one rank; sorting them, 1 s)
        self.api_corr = np.sort(p.api["corr"]) if len(p.api) else np.zeros(0, np.uint64)
        self.rank = {
            "rank": p.context.get("rank"),
            "process": p.name,
            "source_label": p.label,
            "pid": p.meta.get("pid"),
            "clock_offset_ns": _offset(a),
        }
        self.steps = [
            {
                "step": s["step"],
                "start": s["start"],
                "end": s["end"],
                "fields": s["fields"],
                "kind": step_kind(s["fields"]),
            }
            for s in a.step_list
        ]
        r = a.report
        self.coverage = {
            "process": p.label,
            "attributed_share": r["attributed_share"],
            "attributed_by": r["attributed_by"],
            "unattributed": r["unattributed"][:10],
            "dropped_records": r["dropped_records"],
            "records_complete": r["records_complete"],
            "partial_record_bytes_dropped": r["partial_record_bytes_dropped"],
            "graph_replays_refused": r["graph_summary"].get("replays_refused"),
            "graph_replays": r["graph_summary"].get("replays"),
            "kernels_outside_any_step": r["steps"].get("kernels_outside_any_step"),
            "every_kernel_in_exactly_one_step": r["steps"].get("every_kernel_in_exactly_one_step"),
            "cpu_ops_gpu_time_share": (r.get("cpu_ops") or {}).get("gpu_time_share_with_an_op"),
            "copies": r.get("copies"),
            "nvtx_gpu_time_share": ((r.get("nvtx") or {}).get("kernels_in_a_range") or {}).get(
                "share_of_work_gpu_time"
            ),
        }

    def all_steps(self) -> dict:
        """Every step the process recorded, traced or not (recorded_steps). For a process whole: a slice of
        one knows its own traced steps only (ruppell.db.sliced puts the slices' together)."""
        p = self.a.proc
        return recorded_steps(p.step_fields, p.step_cpu, [s["step"] for s in self.a.step_list])

    def row_numbers(self, work: np.ndarray) -> np.ndarray:
        """Each kernel row's number among the process's kernel rows, in the file's order (the table's row
        order, ``seq``). The process whole: 0, 1, 2, ... A slice of it: its dispatches' rows in the file,
        less the markers before each (ruppell.slices.SlicePlan.row_numbers)."""
        plan = getattr(self.a.proc, "plan", None)
        if plan is None:
            return np.arange(len(work), dtype=np.int64)
        return plan.row_numbers(self.a.proc.rows["dispatch.bin"][work])

    def replay_numbers(self, work: np.ndarray) -> np.ndarray:
        """Each kernel row's replay number among its graph's replays in the whole process (-1: not a joined
        replay). A slice's analysis numbers its own replays from 0: the graph's replays in the slices
        before are added (``replay_base`` on the slice's Proc, by the graph's capture)."""
        a = self.a
        replay = a.replay[work].astype(np.int64)
        base = getattr(a.proc, "replay_base", None)
        if base:
            shift = np.array([base.get(g.get("capture"), 0) for g in a.graphs] + [0], np.int64)
            replay = np.where(replay >= 0, replay + shift[a.graph[work]], replay)
        return replay

    def keys(self) -> dict:
        """Each list's entries by what they are, in the list's order. The order is the keys' own (as Python
        sorts them), so the union of several slices' keys, sorted, is the order the whole process's lists
        have: kernels by id, then copies by name; scopes by id; a scope's op, then aten ops by signature id;
        signatures by id; collective calls by kind, then NCCL's task kind by its values."""

        def kind(k):
            return (0,) if k is None else (1,) + tuple((0, v) if v is not None else (1, 0) for v in k)

        return {
            "names": self.name_keys,
            "scopes": self.scope_keys,
            "ops": [(0, s) for s in self.scope_keys] + [(1, g) for g in self.sig_keys],
            "sigs": self.sig_keys,
            "colls": [(c, kind(k)) for c, k in self.coll_keys],
        }

    def lists(self) -> dict:
        """The part's lists, as Builder.add and Builder.lists_of name them."""
        return {"names": self.names, "ops": self.ops, "scopes": self.scopes, "sigs": self.sigs, "colls": self.colls}

    def rows(self, i0: int, i1: int):
        """Rows i0..i1 (kernels first, then copies): (their columns for Builder.rows_of, the columns the
        database adds, row for row)."""
        from ruppell.engine import COPY_MEMSET, HOW_GRAPH, HOW_GRAPH_NOSCOPE

        a = self.a
        p, d, n = a.proc, a.proc.d, self.n_kernels
        w = self.work[min(i0, n) : min(i1, n)]  # the block's kernels
        c0, c1 = max(i0 - n, 0), max(i1 - n, 0)  # and its copies
        cp = p.copies[c0:c1]
        nk, nc = len(w), c1 - c0
        cat = (lambda x, y: np.concatenate([np.asarray(x), np.asarray(y)])) if nc else (lambda x, y: np.asarray(x))
        dw = lambda f: d[f][w]  # noqa: E731  a field of the block's dispatches,
        #                                                           gathered when asked for: never the records whole
        replayed = getattr(a, "is_replayed", np.zeros(len(d), bool))[w]
        c_replayed = (cp["graph_node_id"] != 0) | np.isin(a.copy_how[c0:c1], [HOW_GRAPH, HOW_GRAPH_NOSCOPE])
        cols = {
            "name_idx": self.name_idx[i0:i1],
            "start": cat(dw("start").astype(np.int64), cp["start"].astype(np.int64)),
            "end": cat(dw("end").astype(np.int64), cp["end"].astype(np.int64)),
            "device": cat(dw("agent_id").astype(np.int64), cp["dst_device"].astype(np.int64)),
            "stream": cat(dw("queue_id").astype(np.int64), cp["stream_id"].astype(np.int64)),
            "kind": cat(
                np.full(nk, KIND_KERNEL, np.int8),
                np.where(cp["kind"] == COPY_MEMSET, KIND_MEMSET, KIND_MEMCPY).astype(np.int8),
            ),
            "step": cat(a.step[w], a.copy_step[c0:c1]),
            "op_idx": self.op_idx[i0:i1],
            "scope_idx": self.scope_idx[i0:i1],
            "sig_idx": self.sig_idx[i0:i1],
            "inst": self.inst[i0:i1],
            "launch": cat(
                np.where(replayed, LAUNCH_GRAPH, LAUNCH_EAGER), np.where(c_replayed, LAUNCH_GRAPH, LAUNCH_EAGER)
            ),
            "linked": cat(_sorted_member(dw("corr"), self.api_corr), _sorted_member(cp["corr"], self.api_corr)),
            "coll_idx": self.coll_idx[i0:i1],
        }
        # what the database keeps beside birdeye's columns, row for row (ruppell.db): the launch's
        # correlation and dispatch ids, the grid and block, the graph join (the analysis's graph,
        # replay and node; -1 eager), and a copy's bytes and direction (-1 for kernels)
        neg = lambda k, dt=np.int64: np.full(k, -1, dt)  # noqa: E731
        i64 = lambda x: np.asarray(x).astype(np.int64)  # noqa: E731
        extra = {
            "corr": cat(i64(dw("corr")), i64(cp["corr"])),
            "dispatch_id": cat(i64(dw("dispatch_id")), neg(nc)),
            "kernel_id": cat(i64(dw("kernel_id")), neg(nc)),
            "queue": cat(i64(dw("queue_id")), neg(nc)),
            "graph": cat(a.graph[w].astype(np.int32), neg(nc, np.int32)),
            "replay": cat(self.replay_numbers(w), neg(nc)),
            "node": cat(a.node[w].astype(np.int32), neg(nc, np.int32)),
            **{
                f"{g}_{x}": cat(dw(f"{c}{x}").astype(np.int32), neg(nc, np.int32))
                for g, c in (("grid", "g"), ("block", "w"))
                for x in "xyz"
            },
            "bytes": cat(neg(nk), i64(cp["bytes"])),
            "direction": cat(neg(nk, np.int32), cp["direction"].astype(np.int32)),
        }
        return cols, extra


def ruppell_parts(analyses):
    """Each working process's rows, whole: (rank, n, its columns for Builder.add, its coverage entry, the
    columns the database adds, row for row). The database's worker takes them a block at a time instead
    (RuppellPart.rows)."""
    for a in analyses:
        part = RuppellPart(a)
        cols, extra = part.rows(0, part.n)
        yield (
            part.rank,
            part.n,
            {**part.lists(), **cols, "steps": part.steps, "all_steps": part.all_steps()},
            part.coverage,
            extra,
        )
