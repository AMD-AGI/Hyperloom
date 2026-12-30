# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Graph replays joined to their captures."""

from __future__ import annotations

import dataclasses
import os
from typing import Dict, List, Optional

import numpy as np
from ruppell.analysis.names import _base, demangle, short_name
from ruppell.analysis.records import (
    CAP_BEGIN,
    CAP_END,
    CAP_EVENT_RECORD,
    CAP_EVENT_WAIT,
    CAP_INSTANTIATE,
    CAP_KEY,
    CAP_LAUNCH,
    CAP_OP,
    CAP_OP_STREAM,
    HOW_GRAPH,
    HOW_GRAPH_NOSCOPE,
)

STABLE = "stable"
CAPTURE = "capture"


def _depth_first(parents: List[set]) -> List[int]:
    """Nodes 0..n-1 in creation order, with their parents: the order the HIP runtime enqueues a
    graph captured across streams. Depth-first from each root in creation order, children in
    creation order, a node emitted once all its parents are: a whole branch before the next
    (MI350X, ROCm 7.2.3, every replay of graphs on 2 and 4 streams)."""
    n = len(parents)
    children: List[List[int]] = [[] for _ in range(n)]
    for j, ps in enumerate(parents):
        for i in ps:
            children[i].append(j)
    done = [False] * n
    out: List[int] = []

    def ready(j):
        return not done[j] and all(done[i] for i in parents[j])

    for r in range(n):
        if not ready(r):
            continue
        done[r] = True
        out.append(r)
        stack = [[r, 0]]
        while stack:
            top = stack[-1]
            ch = children[top[0]]
            if top[1] >= len(ch):
                stack.pop()
                continue
            c = ch[top[1]]
            top[1] += 1
            if ready(c):
                done[c] = True
                out.append(c)
                stack.append([c, 0])
    return out + [j for j in range(n) if not done[j]]


def _by_level(parents: List[set]) -> List[int]:
    """The order of HIP's classic executor (DEBUG_HIP_GRAPH_CLASSIC_PATH=1, ROCm 10.1): all branches, level by level."""
    level: List[int] = []
    for ps in parents:
        level.append(1 + max((level[p] for p in ps), default=0))
    return sorted(range(len(level)), key=level.__getitem__)


@dataclasses.dataclass
class _Replays:
    """A process's replayed dispatches, in the order of (correlation id, dispatch id) and grouped by replay:
    the dispatches one graph launch issued."""

    idx: np.ndarray  # the replayed dispatches, as indices into the process's dispatches
    kid: np.ndarray  # their kernel ids
    start: np.ndarray  # each replay's first place in ``idx``
    size: np.ndarray  # each replay's number of dispatches
    cap: np.ndarray  # each replay's capture (-1: none recorded)


@dataclasses.dataclass
class _Graph:
    """One capture with its replays, while they are joined."""

    cap: Optional[dict]  # the capture's record (None: its launches name no capture)
    index: int  # its place in the analysis's ``graphs``
    rep: dict  # its entry there
    gsel: np.ndarray  # its replays, as indices into the replays' groups, in order
    sizes: np.ndarray  # each of those replays' number of dispatches
    replays: _Replays


@dataclasses.dataclass
class _Fit:
    """An order of a capture's operations that its replays fit, and what the join reads of it."""

    graph: int  # the graph's place in the analysis's ``graphs``
    order: str  # the order's name
    check: dict  # the kernel check's result
    per: int  # the dispatches of a replay that fits
    use: list  # the captured operation at each of those positions
    n_mem: int  # the capture's memory operations
    ok_count: np.ndarray  # per replay: it has ``per`` dispatches
    rows: np.ndarray  # (replays with ``per`` dispatches, per): places in the replayed dispatches
    usual: np.ndarray  # the graph's usual kernel sequence
    same: np.ndarray  # per row of ``rows``: it runs the usual sequence
    ext_ops: Optional[np.ndarray] = None  # per position: the operation's external id,
    ts_ops: Optional[np.ndarray] = None  # the time it was launched at during capture,
    tid_ops: Optional[np.ndarray] = None  # and the thread that launched it


class GraphJoin:
    """The part of the analysis that joins the kernels a graph replayed to the launches recorded at its capture.

    Its methods are ``ruppell.engine.Analysis``'s own: ``self`` is the analysis, and the arrays they read are the
    ones its ``__init__`` and its other parts make.
    """

    # graphs
    def _workaround(self, name: str):
        """An analysis-time workaround's decision (ruppell.workarounds), by its switch and the profiler
        SDK version this process's records were written with (meta.json), not the one analysing them."""
        from ruppell import workarounds

        found = {"rocprofiler_sdk": {"version": (self.proc.meta or {}).get("sdk_version")}}
        return workarounds.decide(name, dict(os.environ), found, self.proc.platform)

    def _join_graphs(self):
        """Join each graph's replays to the launches recorded at its capture, capture by capture: every
        replay is joined or refused with a reason, and each capture gets its entry in ``graphs``."""
        caps, launch_cap = self._read_captures()
        replays = self._replays(launch_cap)
        if replays is None:
            return
        # replays grouped by capture in one sort (thousands of breakable segments
        # times hundreds of thousands of replays is too many to scan per capture)
        by_cap = np.argsort(replays.cap, kind=STABLE)
        caps_u, first, count = np.unique(replays.cap[by_cap], return_index=True, return_counts=True)
        for ci, f0, nrep in zip(caps_u.tolist(), first.tolist(), count.tolist()):
            gsel = by_cap[f0 : f0 + nrep]  # groups (replays) of this capture, in order
            graph = self._new_graph(caps[ci] if ci >= 0 else None, ci, gsel, replays)
            fit = self._fit(graph) if graph.cap is not None else None
            if fit is not None:
                self._join_fit(graph, fit)
                self._recorrelate(graph, fit)

    def _read_captures(self):
        """The capture records, read in the order they were written: the captures that ended with a graph,
        and for each graph launch the capture its exec came from (-1: none recorded)."""
        # Handles are reused: PyTorch destroys each hipGraph_t right after
        # instantiating it, so every capture can get the same graph address, and
        # exec handles freed with one capture pass come back in the next. So
        # handles are resolved in record order, to the capture current at the
        # time: a capture gets an id when it ends, an instantiate binds its exec
        # to the graph's current capture, a launch to its exec's current one.
        pending_key: Dict[int, int] = {}
        open_cap: Dict[int, dict] = {}
        caps: List[dict] = []
        graph_cur: Dict[int, int] = {}
        exec_cur: Dict[int, int] = {}
        launch_corr, launch_cap = [], []
        for c in self.proc.cap.tolist():
            kind, tid, ts, a, b, cc, dd = c
            if kind == CAP_KEY:
                pending_key[tid] = a
            elif kind == CAP_BEGIN:
                open_cap[tid] = {
                    "stream": a,
                    "key_id": b or pending_key.pop(tid, 0),
                    "ops": [],
                    "ts": ts,
                    "graph": 0,
                    "seq": [],
                    "info": {},
                }
            elif kind == CAP_OP and tid in open_cap:
                open_cap[tid]["seq"].append(("op", len(open_cap[tid]["ops"])))
                open_cap[tid]["ops"].append((a, b, cc, dd, ts, tid))
            elif kind == CAP_OP_STREAM and tid in open_cap:
                open_cap[tid]["info"][a] = (b, cc, dd == 1)  # corr -> (stream, kernel name id, stream known)
            elif kind == CAP_EVENT_RECORD and tid in open_cap:
                open_cap[tid]["seq"].append(("record", a, b))  # event, stream
            elif kind == CAP_EVENT_WAIT and tid in open_cap:
                open_cap[tid]["seq"].append(("wait", a, b))  # stream, event
            elif kind == CAP_END:
                cap = open_cap.pop(tid, None)
                if cap is not None and cc == 1 and b:
                    cap["graph"] = b
                    graph_cur[b] = len(caps)
                    caps.append(cap)
            elif kind == CAP_INSTANTIATE:
                exec_cur[a] = graph_cur.get(b, -1)
            elif kind == CAP_LAUNCH:
                launch_corr.append(cc)
                launch_cap.append(exec_cur.get(a, -1))
        self.captures = len(caps)
        self.launch_corr = np.array(launch_corr, dtype=np.uint64)
        self.n_launches = len(launch_corr)
        return caps, launch_cap

    def _replays(self, launch_cap: List[int]) -> Optional[_Replays]:
        """The dispatches that graph launches issued, grouped by replay, with each replay's capture
        (``launch_cap``: each launch's). None when the process has no dispatch or no launch, or no dispatch
        of a launch."""
        d = self.proc.d
        if not len(d) or not self.n_launches:
            return None
        lc = self.launch_corr
        order = np.argsort(lc)
        lc_sorted = lc[order]
        lcap = np.array(launch_cap, dtype=np.int64)[order]
        pos = np.searchsorted(lc_sorted, d["corr"])
        pos_c = np.minimum(pos, len(lc_sorted) - 1)
        replayed = lc_sorted[pos_c] == d["corr"]
        self.is_replayed = replayed
        idx = np.nonzero(replayed)[0]
        if not len(idx):
            return None
        cap_of = lcap[pos_c[idx]]
        # order by (corr, dispatch id): position within each replay
        o = np.lexsort((d["dispatch_id"][idx], d["corr"][idx]))
        idx, cap_of = idx[o], cap_of[o]
        corr = d["corr"][idx]
        new_group = np.ones(len(idx), dtype=bool)
        new_group[1:] = corr[1:] != corr[:-1]
        group_start = np.nonzero(new_group)[0]
        group_size = np.diff(np.append(group_start, len(idx)))
        group_cap = cap_of[group_start]
        kid = d["kernel_id"][idx]
        return _Replays(idx=idx, kid=kid, start=group_start, size=group_size, cap=group_cap)

    def _new_graph(self, cap: Optional[dict], ci: int, gsel: np.ndarray, replays: _Replays) -> _Graph:
        """A capture's entry in ``graphs``, begun: what is known of it before its replays are looked at. A
        launch whose graph has no capture record (``cap`` None) is refused here, with the reason."""
        p = self.proc
        gi = len(self.graphs)
        key_name = None
        if cap and cap["key_id"] and cap["key_id"] in p.defs:
            key_name = p.defs[cap["key_id"]][1]
        rep = {
            "graph": hex(int(cap["graph"])) if cap else None,
            "capture": int(ci),
            "key": key_name,
            "replays": int(len(gsel)),
            "captured_kernel_launches": None,
            "captured_memory_ops": None,
            "joined": False,
            "reason": None,
        }
        self.graphs.append(rep)
        sizes = replays.size[gsel]
        rep["dispatches_per_replay"] = {str(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))}
        if cap is None:
            rep["reason"] = (
                "no capture record for this launch's graph (captured before tracing started, or not by stream capture)"
            )
        return _Graph(cap=cap, index=gi, rep=rep, gsel=gsel, sizes=sizes, replays=replays)

    def _fit(self, graph: _Graph) -> Optional[_Fit]:
        """The order of a capture's operations that its replays fit. None when none does: the graph is
        refused, with what was tried as its reason."""
        rep = graph.rep
        # The orders the runtime may have enqueued the capture in: on one stream, the
        # capture's; across streams, first depth-first, then the capture's, then by level. The first whose kernels
        # match the replays' (where the capture named them) is joined; none, and the graph is refused.
        orders, rep["capture_streams"] = self._capture_orders(graph.cap)
        tried: List[str] = []
        for order_name, ops in orders:
            fit = self._try_order(graph, order_name, ops, tried)
            if fit is not None:
                return fit
        rep["reason"] = "; ".join(tried) if len(tried) > 1 or orders[0][0] != CAPTURE else tried[0]
        return None

    def _try_order(self, graph: _Graph, order_name: str, ops: list, tried: List[str]) -> Optional[_Fit]:
        """A capture's operations in one order against its replays. None when the replays do not fit it,
        with the reason added to ``tried``."""
        rep, sizes, replays = graph.rep, graph.sizes, graph.replays
        n_kern = sum(1 for o_ in ops if o_[3] == 1)
        n_mem = sum(1 for o_ in ops if o_[3] == 2)
        rep["captured_kernel_launches"], rep["captured_memory_ops"] = n_kern, n_mem
        # Replay by replay (every replay joined or refused with a
        # reason): a replay joins when it has as many dispatches as the
        # capture calls for and runs the graph's usual kernel sequence. One
        # odd replay among 17,503 once refused a whole graph.
        if n_mem == 0:
            if not (sizes == n_kern).any():
                tried.append(f"no replay has as many dispatches as the capture's {n_kern} kernel launches")
                return None
            per, use = n_kern, [o_ for o_ in ops if o_[3] == 1]
        else:
            # A memory operation in a graph may run as no blit kernel (on a
            # DMA engine), one, or several (once 1,575 dispatches for
            # 1,568 launches and 6 memory operations). Align the capture to
            # the graph's usual replay by kind, never by count alone: an
            # equal count can hide another arrangement.
            aligned = self._align_memory_ops(ops, graph)
            if aligned is None:
                tried.append(
                    f"no replay has as many dispatches as the capture ({n_kern} kernel launches, "
                    f"{n_mem} memory operations), and no alignment of its memory operations "
                    f"to blit kernels fits"
                )
                return None
            per, use = aligned
        ok_count = sizes == per
        gsel_ok = graph.gsel[ok_count]
        starts = replays.start[gsel_ok]
        rows = starts[:, None] + np.arange(per)[None, :]  # (replays, per) indices into idx
        seq = replays.kid[rows]
        uniq, inv, cnt = np.unique(seq, axis=0, return_inverse=True, return_counts=True)
        usual = uniq[int(np.argmax(cnt))]  # the graph's usual sequence
        check = self._check_kernels(use, usual, graph.cap)
        if check["result"] == "mismatch":
            tried.append(f"in {order_name} order, {check['reason']}")
            return None
        same = inv.ravel() == int(np.argmax(cnt))
        return _Fit(
            graph=graph.index,
            order=order_name,
            check=check,
            per=per,
            use=use,
            n_mem=n_mem,
            ok_count=ok_count,
            rows=rows,
            usual=usual,
            same=same,
        )

    def _join_fit(self, graph: _Graph, fit: _Fit) -> None:
        """The replays that fit joined: the graph's entry says how many and how, and each joined dispatch
        takes its scope and its launch from the captured operation at its position."""
        rep, d, replays = graph.rep, self.proc.d, graph.replays
        gsel, sizes, idx = graph.gsel, graph.sizes, replays.idx
        ok_count, same = fit.ok_count, fit.same
        rep["order"], rep["kernel_check"] = fit.order, fit.check
        if fit.n_mem:
            rep["memory_ops_aligned_to_blit_kernels"] = True
        refused = {
            "different dispatch count": int((~ok_count).sum()),
            "different kernel sequence": int((~same).sum()),
        }
        rep["replays_joined"] = int(same.sum())
        rep["replays_refused"] = sum(refused.values())
        rep["replays_refused_by_reason"] = {k: v for k, v in refused.items() if v}
        rep["replays_with_a_different_kernel_sequence"] = refused["different kernel sequence"]
        if rep["replays_refused"]:
            bad = np.concatenate([np.nonzero(~ok_count)[0], np.nonzero(ok_count)[0][~same]])[:5]
            rep["refused_replays_sample"] = [
                {
                    "replay": int(b),
                    "of": int(len(gsel)),
                    "dispatches": int(sizes[b]),
                    "start": int(d["start"][idx[replays.start[gsel[b]]]]),
                }
                for b in sorted(bad.tolist())
            ]
        rows = fit.rows[same]
        rep["joined"] = True
        rep["join_mode"] = "position in replay, by dispatch id" + (
            ", the capture in depth-first order" if fit.order.startswith("depth-first") else ""
        )
        rep["replay_queue_ids"] = (
            sorted(int(q) for q in np.unique(d["queue_id"][idx[rows.ravel()]])) if len(rows) else []
        )
        rep["replay_queues"] = len(rep["replay_queue_ids"])
        fit.ext_ops = np.array([o_[2] for o_ in fit.use], dtype=np.uint64)
        fit.ts_ops = np.array([o_[4] for o_ in fit.use], dtype=np.uint64)
        fit.tid_ops = np.array([o_[5] for o_ in fit.use], dtype=np.uint64)
        self._attribute(fit, idx[rows], np.nonzero(ok_count)[0][same])

    def _attribute(self, fit: _Fit, drows: np.ndarray, replay_no: np.ndarray) -> None:
        """drows: (replays, per) dispatch indices in graph order."""
        per = fit.per
        flat = drows.ravel()
        posflat = np.tile(np.arange(per), len(drows))
        scope_ids, coll_ids = self._ext_to_scope(fit.ext_ops[posflat])
        self.scope[flat] = scope_ids
        self.coll[flat] = coll_ids
        self.how[flat] = np.where(scope_ids > 0, HOW_GRAPH, HOW_GRAPH_NOSCOPE)
        self.graph[flat] = fit.graph
        self.replay[flat] = np.repeat(replay_no, per)
        self.node[flat] = posflat
        self.launch_ts[flat] = fit.ts_ops[posflat]
        self.launch_tid[flat] = fit.tid_ops[posflat]

    def _recorrelate(self, graph: _Graph, fit: _Fit) -> None:
        """A joined graph's short replays completed where their missing dispatches are found under another
        call's correlation id, and the graph's entry brought to what was rejoined."""
        # Repair: the SDK has tagged a replay's dispatches on a graph's
        # second queue with another call's correlation id (4 MoE
        # kernels on queue 0x3, once in 17,503 replays). A replay short by
        # k is completed only when its dispatch-id range has exactly k
        # gaps, dispatches with those ids exist, and filling them in gives
        # the graph's usual kernel sequence exactly. The workaround replay_recorrelation
        # (RUPPELL_WA_REPLAY_RECORRELATION=off: such replays stay refused).
        rep, sizes, per = graph.rep, graph.sizes, fit.per
        rejoined = []
        recorrelate = self._workaround("replay_recorrelation")
        if not recorrelate.applied and (sizes < per).any():
            rep["replay_recorrelation"] = f"off ({recorrelate.why})"
        for b in np.nonzero(sizes < per)[0].tolist() if recorrelate.applied else []:
            found = self._missing_dispatches(graph, fit, b)
            if found is None:
                continue
            extra, both = found
            self._attribute(fit, both[None, :], np.array([b]))
            self.is_replayed[extra] = True
            rejoined.append(self._rejoined(b, extra))
        if rejoined:
            rep["replays_rejoined_after_recorrelation"] = rejoined
            rep["replays_joined"] += len(rejoined)
            n = rep["replays_refused_by_reason"].get("different dispatch count", 0) - len(rejoined)
            if n:
                rep["replays_refused_by_reason"]["different dispatch count"] = n
            else:
                rep["replays_refused_by_reason"].pop("different dispatch count", None)
            rep["replays_refused"] = sum(rep["replays_refused_by_reason"].values())

    def _missing_dispatches(self, graph: _Graph, fit: _Fit, b: int):
        """The dispatches that complete the short replay ``b`` of a graph: (those found under another
        correlation id, the whole replay in dispatch-id order), or None when its gaps cannot be filled so
        that it runs the graph's usual kernel sequence."""
        d, replays = self.proc.d, graph.replays
        s0 = int(replays.start[graph.gsel[b]])
        mine = replays.idx[s0 : s0 + int(graph.sizes[b])]
        ids = d["dispatch_id"][mine].astype(np.int64)
        inner = np.setdiff1d(np.arange(ids.min(), ids.max() + 1), ids)
        short = fit.per - int(graph.sizes[b]) - len(inner)
        if short < 0:
            return None
        if self._did_order is None:
            self._did_order = np.argsort(d["dispatch_id"], kind=STABLE)
            self._did_sorted = d["dispatch_id"][self._did_order].astype(np.int64)
        # the missing ids lie in the replay's range, or just past its ends
        for after in range(short + 1):
            gap = np.concatenate(
                [
                    np.arange(ids.min() - (short - after), ids.min()),
                    inner,
                    np.arange(ids.max() + 1, ids.max() + 1 + after),
                ]
            )
            pos = np.searchsorted(self._did_sorted, gap)
            if (pos >= len(self._did_sorted)).any() or (
                self._did_sorted[np.minimum(pos, len(self._did_sorted) - 1)] != gap
            ).any():
                continue
            extra = self._did_order[pos]
            if self.is_replayed[extra].any():
                continue  # already another replay's
            both = np.concatenate([mine, extra])
            both = both[np.argsort(d["dispatch_id"][both], kind="stable")]
            if np.array_equal(d["kernel_id"][both], fit.usual):
                return extra, both
        return None

    def _rejoined(self, b: int, extra: np.ndarray) -> dict:
        """What the graph's entry says of a replay completed with the dispatches ``extra``: how many they
        are, the correlation ids they were recorded under and the calls those belong to, and their queues."""
        p, d = self.proc, self.proc.d
        foreign = sorted({int(c) for c in d["corr"][extra]})
        ops = []
        for c in foreign:
            j = np.nonzero(p.api["corr"] == c)[0]
            ops.append(p.api_ops.get(int(p.api["op"][j[0]])) if len(j) else None)
        return {
            "replay": int(b),
            "recorrelated_dispatches": int(len(extra)),
            "their_correlation_ids": foreign,
            "which_belong_to": ops,
            "queues": sorted({hex(int(q)) for q in d["queue_id"][extra]}),
        }

    def _capture_orders(self, cap):
        """The orders to join a capture's operations in, and the number of streams it used (None:
        not recorded). On one stream, or in older records without streams, the capture's order.
        Across streams, depth-first first (_depth_first), then the capture's, then _by_level. The graph is rebuilt
        from each operation's stream and the events that link streams: operations on a stream are
        a chain, and a stream that waits on an event recorded on a captured stream joins the
        capture after the event's operations. An operation on a stream that never joined the
        capture is not in the graph (relaxed capture mode lets a thread launch elsewhere)."""
        ops, info = cap["ops"], cap.get("info") or {}
        if not ops or any(o_[1] not in info or not info[o_[1]][2] for o_ in ops):
            return [(CAPTURE, ops)], None
        member = {cap["stream"]}
        tail: Dict[int, set] = {cap["stream"]: set()}
        events: Dict[int, set] = {}
        parents: List[set] = []
        keep: List[int] = []
        for item in cap["seq"]:
            if item[0] == "op":
                s = info[ops[item[1]][1]][0]
                if s in member:
                    parents.append(set(tail.get(s, ())))
                    tail[s] = {len(keep)}
                    keep.append(item[1])
            elif item[0] == "record":  # event, stream
                if item[2] in member:
                    events[item[1]] = set(tail.get(item[2], ()))
            elif item[2] in events:  # a wait: stream, event
                member.add(item[1])
                tail[item[1]] = set(tail.get(item[1], ())) | events[item[2]]
        captured = [ops[i] for i in keep]
        n_streams = len({info[o_[1]][0] for o_ in captured})
        orders = [(CAPTURE, captured)]
        if n_streams > 1:
            dfs = [captured[j] for j in _depth_first(parents)]
            if dfs != captured:
                orders.insert(0, ("depth-first", dfs))
            orders.append(("by level", [captured[j] for j in _by_level(parents)]))
        if len(keep) < len(ops):
            # Launches on a stream the rebuilt graph never linked: a stream outside the capture, or a link
            # this tool did not see. Every launch in the capture's order comes first, as in older records.
            orders = [(CAPTURE, ops)] + [(f"{name}, linked streams only", o) for name, o in orders]
        return orders, n_streams

    def _named_positions(self, use, usual, cap) -> list:
        """The positions whose captured launch the capture named: (the position, the captured kernel's
        name, the kernel id the replays run there)."""
        info, defs = cap.get("info") or {}, self.proc.defs
        pairs = []
        for k, o_ in enumerate(use):
            nid = info.get(o_[1], (0, 0, False))[1] if o_[3] == 1 else 0
            if nid and nid in defs and defs[nid][0] == "kernel":
                pairs.append((k, defs[nid][1], int(usual[k])))
        return pairs

    def _check_kernels(self, use, usual, cap) -> dict:
        """Each position's replayed kernel against the captured launch joined to it, by name, where
        the capture named it: HIP's name at capture (hipKernelNameRef*) against
        the code object's (kernels.tsv), as symbols, then demangled. A captured name that no
        replayed kernel has is skipped, not counted against the order: only a name the replays do
        run, at another position, is a mismatch."""
        pairs = self._named_positions(use, usual, cap)
        if not pairs:
            return {"result": "not recorded"}
        cache = self._captured_name
        todo = [nm for _, nm, _ in pairs if nm not in cache]
        if todo:
            cache.update(demangle(todo))
        seen = {_base(self.proc.kernels.get(kk, "")) for kk in {int(x) for x in usual}} | {
            self.kernel_name.get(int(kk), "") for kk in {int(x) for x in usual}
        }
        checked = skipped = 0
        for k, nm, kk in pairs:
            if _base(nm) not in seen and cache[nm] not in seen:
                skipped += 1
                continue
            checked += 1
            if _base(nm) != _base(self.proc.kernels.get(kk, "")) and cache[nm] != self.kernel_name.get(kk, ""):
                return {
                    "result": "mismatch",
                    "positions": checked,
                    "skipped": skipped,
                    "reason": f"at position {k} the capture launched {short_name(cache[nm])} and the replays "
                    f"ran {short_name(self.kernel_name.get(kk, '?'))}",
                }
        return {"result": "match" if checked else "names not comparable", "positions": checked, "skipped": skipped}

    BLIT = "__amd_rocclr_"

    def _align_memory_ops(self, ops, graph: _Graph):
        """Map a graph's captured operations onto its usual replay, where a
        memory operation ran as zero or more blit kernels (the runtime's
        `__amd_rocclr_copyBuffer*` / `fillBuffer*`): each kernel launch takes
        the next non-blit dispatch, each memory operation the blit dispatches
        of its kind that follow. Returns (dispatches per replay, the op for
        each position) or None when the sequence does not fit."""
        sizes, api_ops = graph.sizes, self.proc.api_ops
        vals, cnt = np.unique(sizes, return_counts=True)
        m = int(vals[np.argmax(cnt)])
        b = int(np.nonzero(sizes == m)[0][0])
        s0 = int(graph.replays.start[graph.gsel[b]])
        names = [self.kernel_name.get(int(k), "") for k in graph.replays.kid[s0 : s0 + m]]
        blit = [n.startswith(self.BLIT) for n in names]
        use, j = [], 0
        for o in ops:
            if o[3] == 1:  # a kernel launch
                if j >= m or blit[j]:
                    return None
                use.append(o)
                j += 1
            elif o[3] == 2:  # a memory operation
                opname = api_ops.get(int(o[0]), "")
                kind = "fill" if "Memset" in opname else "copy"
                while j < m and blit[j] and kind in names[j][len(self.BLIT) :].lower():
                    use.append(o)
                    j += 1
        return (m, use) if j == m else None

    def _eager_launch_points(self):
        """An eager kernel's launch point: its launching call's start and thread (a replayed
        kernel has its launch during capture from the graph join). The CPU op tree and the
        NVTX ranges and the collective calls recorded as ranges are matched against these, so they
        are found only when one of them was recorded."""
        p, d = self.proc, self.proc.d
        n = len(d)
        if not n or not len(p.api) or not (len(p.ops) or len(p.ranges) or len(p.calls)):
            return
        replayed = getattr(self, "is_replayed", np.zeros(n, bool))
        eager = ~replayed & ~self.is_marker
        if eager.any():
            ao = np.argsort(p.api["corr"], kind=STABLE)
            ac = p.api["corr"][ao]
            pos = np.clip(np.searchsorted(ac, d["corr"]), 0, len(ac) - 1)
            hit = eager & (ac[pos] == d["corr"])
            self.launch_ts[hit] = p.api["start"][ao][pos][hit]
            self.launch_tid[hit] = p.api["thread_id"][ao][pos][hit]
