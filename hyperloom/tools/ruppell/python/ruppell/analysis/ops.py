# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The CPU operation tree: each kernel's operation, and the scope of a backward kernel."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from ruppell.analysis.records import (
    BWD_OP_SCOPE_BASE,
    BWD_SCOPE_BASE,
    EVAL_PREFIX,
    HOW_BACKWARD,
    OP_ATEN,
    OP_SCOPE,
    OP_SEQ,
)

SCOPE = "scope"


def _open_ops(ops, oi, at, points):
    """The points of one thread in time order, each with the ops open on the thread at it, outermost first.
    ``oi``: the thread's ops, as indices into ``ops``; ``at``: the points' times; ``points``: what each point
    is, given back with its stack. At equal times an op starts before a point, a point comes before an op
    ends, and a longer op starts first. The stack is the sweep's own list: read it at once, or copy it.
    """
    t = np.concatenate([ops["t0"][oi], at, ops["t1"][oi]])
    typ = np.concatenate([np.zeros(len(oi), np.int8), np.ones(len(points), np.int8), np.full(len(oi), 2, np.int8)])
    ref = np.concatenate([oi, points, oi])
    tie = np.concatenate([-(ops["t1"][oi] - ops["t0"][oi]).astype(np.int64), np.zeros(len(points) + len(oi), np.int64)])
    stack: List[int] = []
    for j in np.lexsort((tie, typ, t)).tolist():
        kind, r = int(typ[j]), int(ref[j])
        if kind == 0:
            stack.append(r)
        elif kind == 1:
            yield r, stack
        elif stack and stack[-1] == r:
            stack.pop()
        elif r in stack:
            stack.remove(r)


def _forward_seq_scopes(fwd) -> Dict[int, int]:
    """Each forward op's autograd sequence number -> the innermost scope open when it ran, from the forward
    ops' sequence records (the first record of a number is kept)."""
    seq_scope: Dict[int, int] = {}
    for s, sid in zip(fwd["t1"].tolist(), fwd["id"].tolist()):
        if sid:
            seq_scope.setdefault(int(s), int(sid))
    return seq_scope


class CpuOps:
    """The part of the analysis that gives a kernel its CPU operation, and a backward kernel its scope.

    Its methods are ``ruppell.engine.Analysis``'s own: ``self`` is the analysis, and the arrays they read are the
    ones its ``__init__`` and its other parts make.
    """

    # CPU op tree
    def _cpu_ops(self):
        """RUPPELL_CPU_OPS runs: each kernel's aten op is the innermost op open
        on its launching thread at its launch point (the launching call's
        start; for a replayed kernel, its launch while the graph was captured).
        ``cpu_op``: index into proc.ops, -1 when none. ``cpu_stack``: for a
        replayed kernel under more than one op, index into ``cpu_stacks``, the
        ops open at its capture, outermost first (the export nests them; the
        capture itself is outside any exported window); -1 otherwise."""
        p, d = self.proc, self.proc.d
        n = len(d)
        self.cpu_op = np.full(n, -1, dtype=np.int64)
        self.cpu_stack = np.full(n, -1, dtype=np.int64)
        self.cpu_stacks: List[tuple] = []
        stack_ids: Dict[tuple, int] = {}
        replayed = getattr(self, "is_replayed", np.zeros(n, bool))
        ops = p.ops
        if not len(ops) or not n:
            return
        aten = np.nonzero(ops["kind"] == OP_ATEN)[0]
        want = np.nonzero(self.launch_ts > 0)[0]
        for tid in np.unique(self.launch_tid[want]).tolist():
            oi = aten[ops["thread_id"][aten] == tid]
            ki = want[self.launch_tid[want] == tid]
            if not len(oi):
                continue
            for r, stack in _open_ops(ops, oi, self.launch_ts[ki], ki):
                if not stack:
                    continue
                self.cpu_op[r] = stack[-1]
                if len(stack) > 1 and replayed[r]:
                    self.cpu_stack[r] = self._cpu_stack_id(tuple(stack), stack_ids)

    def _cpu_stack_id(self, key: tuple, ids: Dict[tuple, int]) -> int:
        """The index in ``cpu_stacks`` of a stack of open ops, added there when it is new."""
        sid = ids.get(key)
        if sid is None:
            sid = ids[key] = len(self.cpu_stacks)
            self.cpu_stacks.append(key)
        return sid

    def _eager_break_ops(self):
        """vLLM's breakable CUDA graphs replay an eager break's Python function directly, not
        through torch.ops, so its op (`vllm::unified_attention_with_output`) has no record at
        replay. The adapter's scope around it (op ``eager_break``, one id per capture: attribute
        ``capture``) is first pushed by add_eager's capture-time call, inside that op.
        ``eager_op``: such a scope id -> index into proc.ops of the innermost aten op open on its
        thread at that first push (the export puts it back around the scope's replays)."""
        p = self.proc
        self.eager_op: Dict[int, int] = {}
        self.eager_first: Dict[int, int] = {}  # its first push: index into proc.ops
        ops = p.ops
        if not len(ops):
            return
        eb = [
            k
            for k, v in p.defs.items()
            if v[0] == SCOPE and isinstance(v[2], dict) and v[2].get("op") == "eager_break" and "capture" in v[2]
        ]
        if not eb:
            return
        sc = np.nonzero((ops["kind"] == OP_SCOPE) & np.isin(ops["id"], np.asarray(eb, dtype=ops["id"].dtype)))[0]
        first = self.eager_first
        for j in sc[np.argsort(ops["t0"][sc], kind="stable")].tolist():
            first.setdefault(int(ops["id"][j]), j)
        aten = np.nonzero(ops["kind"] == OP_ATEN)[0]
        by_tid: Dict[int, list] = {}
        for s, j in first.items():
            by_tid.setdefault(int(ops["thread_id"][j]), []).append((int(ops["t0"][j]), s))
        for tid, q in by_tid.items():
            tmax = max(t for t, _ in q)
            oi = aten[(ops["thread_id"][aten] == tid) & (ops["t0"][aten] <= tmax)]
            if not len(oi):
                continue
            at = np.array([x for x, _ in q], dtype=np.uint64)
            for r, stack in _open_ops(ops, oi, at, np.array([s for _, s in q], dtype=np.int64)):
                if stack:
                    self.eager_op[r] = stack[-1]

    def _backward_scopes(self):
        """Training: a kernel launched inside a backward function (RecordFunction
        scope BACKWARD_FUNCTION) takes the scope of the forward op it
        differentiates. No module hook runs in the backward: the kernel carries
        no scope, or only the coarse one of the code that called backward()
        (DLRMv4 runs autograd's GPU work on the calling thread, inside
        `pipeline._backward`), so the backward function's scope
        replaces it. The backward function carries the forward op's autograd
        sequence number, and the forward op recorded the innermost scope open
        when it ran (RUPPELL_OP_SEQ records). Scope "bwd:<forward scope>", or
        "bwd:op:<backward function>" when the forward op ran outside any scope
        or there is none (AccumulateGrad); ``how`` is "backward".

        Autograd's engine wraps each node in "autograd::engine::evaluate_function:
        <node>": the node's own record, then its post-hooks (DDP's gradient
        all-reduce runs in AccumulateGrad's), then the accumulation of its
        outputs into the next nodes' input buffers. A kernel anywhere in the
        wrapper belongs to the node (in one run 364 ms of DDP all-reduce and 63
        ms of input-buffer adds, over 8 ranks and 5 steps, lay outside the
        node's own record)."""
        p, d = self.proc, self.proc.d
        ops = p.ops
        self.backward_link = None
        if not len(ops) or not len(d):
            return
        seqr = ops[ops["kind"] == OP_SEQ]
        bwd = seqr[seqr["depth"] == 1]
        if not len(bwd):
            return
        seq_scope = _forward_seq_scopes(seqr[seqr["depth"] == 0])
        # the backward functions' own intervals: their aten records, by thread and start
        bseq = {(int(t), int(t0)): int(s) for t, t0, s in zip(bwd["thread_id"], bwd["t0"], bwd["t1"])}
        aten = np.nonzero(ops["kind"] == OP_ATEN)[0]
        node = np.array([(int(ops["thread_id"][i]), int(ops["t0"][i])) in bseq for i in aten.tolist()], dtype=bool)
        wrap_sigs = [s for s, v in p.op_sigs.items() if str(v.get("name", "")).startswith(EVAL_PREFIX)]
        wrap = np.isin(ops["id"][aten], np.array(wrap_sigs, dtype=np.uint64)) & ~node
        if not node.any():
            return
        bi = aten[node | wrap]
        wrap_seq = self._wrapper_seqs(aten[node], aten[wrap], bseq)
        cand = np.nonzero((self.launch_ts > 0) & ~self.is_marker)[0]
        linked = by_op = 0
        for tid in np.unique(ops["thread_id"][bi]).tolist():
            oi = bi[ops["thread_id"][bi] == tid]
            ki = cand[self.launch_tid[cand] == tid]
            if not len(ki):
                continue
            for r, stack in _open_ops(ops, oi, self.launch_ts[ki], ki):
                if not stack:
                    continue
                o = stack[-1]
                seq = bseq.get((int(tid), int(ops["t0"][o])), wrap_seq.get(o))
                sid = seq_scope.get(seq) if seq is not None else None
                if sid is not None and sid in p.defs and p.defs[sid][0] == SCOPE:
                    bid = self._backward_scope_of(sid)
                    linked += 1
                else:
                    bid = self._backward_op_scope(o)
                    by_op += 1
                self.scope[r] = bid
                self.how[r] = HOW_BACKWARD
        self.backward_link = {
            "backward_functions": int(node.sum()),
            "wrappers": int(wrap.sum()),
            "forward_ops_with_scope": len(seq_scope),
            "kernels_by_forward_scope": linked,
            "kernels_by_backward_op": by_op,
        }

    def _wrapper_seqs(self, nodes, wraps, bseq: dict) -> Dict[int, int]:
        """Each wrapper's node: the first node record starting inside it, on its thread. ``nodes`` and ``wraps``
        are indices into proc.ops; the result is a wrapper's index -> its node's sequence number (``bseq``: a
        node's, by its thread and start)."""
        ops = self.proc.ops
        wrap_seq: Dict[int, int] = {}
        for tid in np.unique(ops["thread_id"][wraps]).tolist():
            ni = nodes[ops["thread_id"][nodes] == tid]
            ni = ni[np.argsort(ops["t0"][ni], kind="stable")]
            nt0 = ops["t0"][ni]
            for w in wraps[ops["thread_id"][wraps] == tid].tolist():
                j = int(np.searchsorted(nt0, ops["t0"][w]))
                if j < len(ni) and nt0[j] <= ops["t1"][w]:
                    wrap_seq[w] = bseq[(int(tid), int(nt0[j]))]
        return wrap_seq

    def _backward_scope_of(self, sid: int) -> int:
        """The scope "bwd:<forward scope>" of the forward scope ``sid``, defined when it is first met."""
        p = self.proc
        bid = BWD_SCOPE_BASE + sid
        if bid not in p.defs:
            _, name, attrs = p.defs[sid]
            p.defs[bid] = (SCOPE, f"bwd:{name}", {**attrs, "phase": "backward"})
        return bid

    def _backward_op_scope(self, o: int) -> int:
        """The scope "bwd:op:<backward function>" of the backward function at ``o`` in proc.ops, defined when
        it is first met."""
        p = self.proc
        sig = int(p.ops["id"][o])
        fn = p.op_sigs.get(sig, {}).get("name", f"op {sig}")
        fn = fn.split(": ", 1)[-1]
        bid = BWD_OP_SCOPE_BASE + sig
        if bid not in p.defs:
            p.defs[bid] = (SCOPE, f"bwd:op:{fn}", {"op": fn, "phase": "backward"})
        return bid

    def _cpu_ops_report(self, work: np.ndarray) -> dict:
        p, d = self.proc, self.proc.d
        ops = p.ops
        dur = (d["end"] - d["start"]).astype(np.int64)
        has = work & (self.cpu_op >= 0)
        rep = getattr(self, "is_replayed", np.zeros(len(d), bool))
        t_work = int(dur[work].sum())
        return {
            "aten_ops": int((ops["kind"] == OP_ATEN).sum()),
            "scope_intervals": int((ops["kind"] == OP_SCOPE).sum()),
            "signatures": len(p.op_sigs),
            "threads": int(len(np.unique(ops["thread_id"]))),
            # records of no known kind: the file was written out of record
            # alignment (a forked child writing into it, before the runtime's
            # child_after_fork), so everything after the first is suspect
            "malformed_records": int((~np.isin(ops["kind"], (OP_ATEN, OP_SCOPE, OP_SEQ))).sum()),
            "kernels_with_an_op": int(has.sum()),
            "of_kernels": int(work.sum()),
            "gpu_time_share_with_an_op": (int(dur[has].sum()) / t_work) if t_work else None,
            "replayed_kernels_with_an_op": int((has & rep).sum()),
            "of_replayed": int((work & rep).sum()),
        }

    def op_info(self, i: int) -> Optional[dict]:
        """The aten op record ``i`` of proc.ops: name, dims, types, strides and
        concrete values (None in records from before they were kept), times."""
        if i < 0:
            return None
        r = self.proc.ops[i]
        sig = self.proc.op_sigs.get(int(r["id"]), {})
        return {
            "name": sig.get("name", f"op {int(r['id'])}"),
            "dims": sig.get("dims"),
            "types": sig.get("types"),
            "strides": sig.get("strides"),
            "concrete": sig.get("concrete"),
            "t0": int(r["t0"]),
            "t1": int(r["t1"]),
            "thread": int(r["thread_id"]),
        }
