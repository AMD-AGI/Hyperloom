# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One process's part of the viewer's bundle: its columns, its tracks, its step rows and its meta.json."""

from __future__ import annotations

import dataclasses
import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from ruppell.engine import HOW_NAMES, NCCL_DTYPE, OP_SCOPE, RANGE_KIND, Analysis, Proc, short_name
from ruppell.view.index_base import (
    CATEGORIES,
    DERIVED_COUNTER,
    HOST_BLOCK_NS,
    IDLE_NS,
    VERSION,
    WAIT_CALL,
    all_categories,
    category,
    gaps_in_steps,
)

STABLE = "stable"
COPIES = "copies"
LEFT = "left"
RIGHT = "right"
FUNC = "func"
DATATYPE = "datatype"
ALGO = "algo"
PROTO = "proto"
PERCENT = "percent"
GPU = "gpu"


def _save(d: str, name: str, a: np.ndarray) -> None:
    np.save(os.path.join(d, name + ".npy"), np.ascontiguousarray(a))


def _busy(starts: np.ndarray, ends: np.ndarray) -> int:
    """Length of the union of intervals."""
    if not len(starts):
        return 0
    o = np.argsort(starts, kind=STABLE)
    s, e = starts[o].astype(np.int64), ends[o].astype(np.int64)
    run_end = np.maximum.accumulate(e)
    gap = s[1:] > run_end[:-1]
    tot = int(run_end[-1] - s[0])
    tot -= int((s[1:][gap] - run_end[:-1][gap]).sum())
    return tot


def _inverse(order: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``idx`` (indices into the unsorted records, -1 for none) as indices into the sorted ones."""
    if not len(order):
        return np.full(len(idx), -1, np.int64)
    inv = np.empty(len(order), np.int64)
    inv[order] = np.arange(len(order))
    return np.where(idx >= 0, inv[np.clip(idx, 0, len(order) - 1)], -1)


def _range_label(p: Proc, name_id: int) -> str:
    dom, text = p.range_names.get(int(name_id), ("?", "?"))
    return text if dom in ("default", "roctx") else f"{dom}:{text}"


# what of an analysis's report a process's meta.json keeps
_META_REPORT = (
    "dispatches",
    "attributed_share",
    "attributed_by",
    "graph_summary",
    "dropped_records",
    "records_complete",
    "cpu_ops",
    "copies",
    "nvtx",
    "collectives",
    "steps",
)


@dataclasses.dataclass
class _Samples:
    """The device's samples as rows, a row a reading of one counter over one interval, with what each counter
    is."""

    t0: np.ndarray
    t1: np.ndarray
    val: np.ndarray
    ctr: np.ndarray
    info: Dict[int, dict]  # each counter's name, unit, set, group and how its readings are reduced
    derived: List[int]  # the counters computed from the readings: their rows are drawn first


def _step_readings(dev: np.ndarray, info: Dict[int, dict]) -> dict:
    """The readings of the counter steps, by step and by the counter's name."""
    readings: Dict[str, Dict[str, float]] = defaultdict(dict)
    rd = dev[dev["step"] != 0] if len(dev) else dev
    for s_, cid, v in zip(rd["step"].tolist(), rd["counter"].tolist(), rd["value"].tolist()):
        n = info.get(int(cid), {}).get("name", f"counter {cid}")
        readings[str(int(s_))][n] = readings[str(int(s_))].get(n, 0.0) + float(v)
    return dict(readings)


class _ProcIndex:
    def __init__(self, a: Analysis, out: str, name: str, log):
        self.a, self.p = a, a.proc
        self.dir = os.path.join(out, name)
        self.name = name
        os.makedirs(self.dir, exist_ok=True)
        self.log = log

    def build(self) -> dict:
        a, d = self.a, self.p.d
        work = ~a.is_marker
        idx = np.nonzero(work)[0]
        streams = np.unique(d["queue_id"][idx]) if len(idx) else np.zeros(0, np.uint64)
        # kernel names: one dictionary per process
        knames: Dict[int, str] = {
            int(k): a.kernel_name.get(int(k), str(int(k))) for k in np.unique(d["kernel_id"][idx])
        }
        kid_list = sorted(knames)
        # sort kernels by (stream, start)
        o = idx[np.lexsort((d["start"][idx], d["queue_id"][idx]))]
        self.order = o
        self.tracks: List[dict] = []
        cols = self.cols = self._kernel_cols(o, knames, kid_list)
        self._gpu_tracks(streams, d["queue_id"][o])
        ccols = self._copy_cols()
        acols = self._api_cols()
        rcols = self._range_cols(o)
        ocols = self._op_cols(o)
        ncols, self.nccl_meta = self._nccl()
        dcols, kcols = self._counters(o)
        self.dev_cols = dcols
        for k, v in {**cols, **ccols, **acols, **rcols, **ocols, **ncols, **dcols, **kcols}.items():
            _save(self.dir, k, v)
        self.api_cols, self.op_cols, self.range_cols, self.copy_cols = acols, ocols, rcols, ccols
        # the kernel dictionary's own category is the name's alone; a kernel's is in k_cat
        kcat = np.array([category(knames[k]) for k in kid_list], dtype=np.uint8)
        self.kid_list, self.knames, self.kcat = kid_list, knames, kcat
        return {
            "streams": len(streams),
            "kernels": len(o),
            "api": len(acols["a_start"]),
            "ops": len(ocols["o_start"]),
            "ranges": len(rcols["r_start"]),
            "copies": len(ccols["c_start"]),
        }

    def _kernel_cols(self, o: np.ndarray, knames: Dict[int, str], kid_list: list) -> dict:
        """The kernels' columns, in the order ``o`` (by stream, then start)."""
        a, d = self.a, self.p.d
        kid_pos = {k: i for i, k in enumerate(kid_list)}
        cols = {
            "k_start": d["start"][o].astype(np.uint64),
            "k_end": d["end"][o].astype(np.uint64),
            "k_name": np.array([kid_pos[int(k)] for k in d["kernel_id"][o]], dtype=np.int32)
            if len(o)
            else np.zeros(0, np.int32),
            "k_scope": a.scope[o].astype(np.int64),
            "k_how": a.how[o].astype(np.int8),
            "k_graph": a.graph[o].astype(np.int32),
            "k_replay": a.replay[o].astype(np.int64),
            "k_node": a.node[o].astype(np.int32),
            "k_step": a.step[o].astype(np.int64),
            "k_corr": d["corr"][o].astype(np.uint64),
            "k_op": (a.cpu_op[o] if hasattr(a, "cpu_op") else np.full(len(o), -1)).astype(np.int64),
            "k_coll": a.coll[o].astype(np.int64),
            # NCCL's or RCCL's own record of the launch (nccl.tsv): an index into the n_* columns
            "k_nccl": getattr(a, "nccl_task", np.full(len(d), -1, np.int64))[o].astype(np.int64),
            "k_grid": np.stack([d["gx"][o], d["gy"][o], d["gz"][o]], 1).astype(np.uint32),
            "k_block": np.stack([d["wx"][o], d["wy"][o], d["wz"][o]], 1).astype(np.uint32),
        }
        cols["k_cat"] = self._kernel_cats(cols, o, knames, kid_list)
        return cols

    def _kernel_cats(self, cols: dict, o: np.ndarray, knames: Dict[int, str], kid_list: list) -> np.ndarray:
        """Each kernel's category: its name's, and where the name gives no hint, its op's and its module's. The
        op and the scope are named as birdeye's reader names them (readers.RuppellPart): the aten op the kernel
        ran under, else its scope's op; so the timeline and the tables give a kernel one category."""
        a, p = self.a, self.p
        if not len(o):
            return np.zeros(0, np.uint8)
        kop = a.cpu_op[o].astype(np.int64) if hasattr(a, "cpu_op") else np.full(len(o), -1, np.int64)
        sig = (
            np.where(kop >= 0, p.ops["id"][np.clip(kop, 0, None)].astype(np.int64), -1)
            if len(p.ops)
            else np.full(len(o), -1, np.int64)
        )
        tri, inv = np.unique(
            np.stack([cols["k_name"].astype(np.int64), cols["k_scope"], sig], 1), axis=0, return_inverse=True
        )
        tcat = np.zeros(len(tri), np.uint8)
        for i, (n, sc, g) in enumerate(tri.tolist()):
            si = a.scope_info(sc) if sc > 0 else None
            op = (
                str(p.op_sigs.get(g, {}).get("name", f"op {g}"))
                if g >= 0
                else (str(si.get("op") or si["name"]) if si else None)
            )
            tcat[i] = category(knames[kid_list[n]], op, si["name"] if si else None)
        return tcat[np.asarray(inv).reshape(-1)]

    def _gpu_tracks(self, streams: np.ndarray, stream_of: np.ndarray) -> None:
        """A track a stream, over the kernels' columns."""
        a, tracks = self.a, self.tracks
        compute = {int(q) for q in getattr(a, "compute_queues", [])}
        for q in streams.tolist():
            lo, hi = np.searchsorted(stream_of, q, LEFT), np.searchsorted(stream_of, q, RIGHT)
            tracks.append(
                {
                    "kind": GPU,
                    "stream": int(q),
                    "lo": int(lo),
                    "hi": int(hi),
                    "compute": int(q) in compute,
                    "label": f"stream {q}" + (" · compute" if int(q) in compute else ""),
                }
            )

    def _copy_cols(self) -> dict:
        """Copies and fills: their columns, and one track, by start."""
        a, p, tracks = self.a, self.p, self.tracks
        cp = p.copies
        co = np.argsort(cp["start"], kind=STABLE) if len(cp) else np.zeros(0, np.int64)
        self.copy_names = sorted(set(a.copy_names)) if len(cp) else []
        cpos = {n: i for i, n in enumerate(self.copy_names)}
        ccols = {
            "c_start": cp["start"][co].astype(np.uint64),
            "c_end": np.maximum(cp["end"][co], cp["start"][co]).astype(np.uint64),
            "c_bytes": cp["bytes"][co].astype(np.uint64),
            "c_stream": cp["stream_id"][co].astype(np.uint64),
            "c_name": np.array([cpos[a.copy_names[i]] for i in co.tolist()], np.int32)
            if len(co)
            else np.zeros(0, np.int32),
            "c_step": a.copy_step[co].astype(np.int64) if len(co) else np.zeros(0, np.int64),
            "c_scope": a.copy_scope[co].astype(np.int64) if len(co) else np.zeros(0, np.int64),
            "c_corr": cp["corr"][co].astype(np.uint64),
        }
        if len(co):
            tracks.append({"kind": COPIES, "lo": 0, "hi": int(len(co)), "label": "copies and fills"})
        return ccols

    def _api_cols(self) -> dict:
        """Host API calls, by (thread, start): their columns, and a track a thread."""
        p, tracks = self.p, self.tracks
        api = p.api
        ao = np.lexsort((api["start"], api["thread_id"])) if len(api) else np.zeros(0, np.int64)
        acols = {
            "a_start": api["start"][ao].astype(np.uint64),
            "a_end": api["end"][ao].astype(np.uint64),
            "a_op": api["op"][ao].astype(np.uint32),
            "a_corr": api["corr"][ao].astype(np.uint64),
        }
        athread = api["thread_id"][ao]
        for th in np.unique(athread).tolist():
            lo, hi = np.searchsorted(athread, th, LEFT), np.searchsorted(athread, th, RIGHT)
            tracks.append(
                {"kind": "host", "thread": int(th), "lo": int(lo), "hi": int(hi), "label": f"host · thread {th}"}
            )
        return acols

    def _range_cols(self, o: np.ndarray) -> dict:
        """NVTX and ROCTX ranges, by (thread, start): their columns, a track a thread, and each kernel's range
        as a place among them (``k_nvtx``)."""
        a, p, cols, tracks = self.a, self.p, self.cols, self.tracks
        rg = p.ranges
        ro = np.lexsort((rg["t0"], rg["thread_id"])) if len(rg) else np.zeros(0, np.int64)
        rcols = {
            "r_start": rg["t0"][ro].astype(np.uint64),
            "r_end": np.maximum(rg["t1"][ro], rg["t0"][ro]).astype(np.uint64),
            "r_name": rg["name"][ro].astype(np.int64),
            "r_depth": np.minimum(rg["depth"][ro], 255).astype(np.uint8),
            "r_kind": rg["kind"][ro].astype(np.uint8),
            "r_parent": (
                _inverse(ro, getattr(a, "range_parent", np.full(len(rg), -1))[ro]) if len(ro) else np.zeros(0, np.int64)
            ),
        }
        cols["k_nvtx"] = _inverse(ro, a.nvtx[o]) if hasattr(a, "nvtx") and len(ro) else np.full(len(o), -1, np.int64)
        rthread = rg["thread_id"][ro]
        for th in np.unique(rthread).tolist():
            lo, hi = np.searchsorted(rthread, th, LEFT), np.searchsorted(rthread, th, RIGHT)
            tracks.append(
                {
                    "kind": "ranges",
                    "thread": int(th),
                    "lo": int(lo),
                    "hi": int(hi),
                    "label": f"ranges · thread {th}",
                    "depth": int(rcols["r_depth"][lo:hi].max()) + 1 if hi > lo else 1,
                }
            )
        return rcols

    def _op_cols(self, o: np.ndarray) -> dict:
        """The CPU op tree (RUPPELL_CPU_OPS): aten ops and scope intervals, by (thread, start): their columns, a
        track a thread, and each kernel's op as a place among them (``k_op``)."""
        a, p, cols, tracks = self.a, self.p, self.cols, self.tracks
        ops = p.ops
        oo = np.lexsort((ops["t0"], ops["thread_id"])) if len(ops) else np.zeros(0, np.int64)
        ocols = {
            "o_start": ops["t0"][oo].astype(np.uint64),
            "o_end": ops["t1"][oo].astype(np.uint64),
            "o_id": ops["id"][oo].astype(np.int64),
            "o_kind": ops["kind"][oo].astype(np.uint8),
            "o_depth": ops["depth"][oo].astype(np.uint8),
        }
        othread = ops["thread_id"][oo]
        self.cpu_stacks, self.eager_ops = [], {}
        if len(ops):
            cols["k_op"] = _inverse(oo, cols["k_op"])
            # the ops a replayed kernel was captured under, outermost first (the engine's cpu_stack: only
            # for kernels under more than one op), and the op an eager break was captured in (eager_op,
            # by its scope id), as indices into the sorted ops
            at = _inverse(oo, np.arange(len(ops)))
            if getattr(a, "cpu_stacks", None):
                cols["k_cstack"] = a.cpu_stack[o].astype(np.int32)
                self.cpu_stacks = [[int(at[j]) for j in st] for st in a.cpu_stacks]
            self.eager_ops = {str(s): int(at[j]) for s, j in getattr(a, "eager_op", {}).items()}
            if self.eager_ops:
                cols["k_eager"] = self._eager_breaks(o)
        for th in np.unique(othread).tolist():
            lo, hi = np.searchsorted(othread, th, LEFT), np.searchsorted(othread, th, RIGHT)
            tracks.append(
                {
                    "kind": "ops",
                    "thread": int(th),
                    "lo": int(lo),
                    "hi": int(hi),
                    "label": f"CPU ops · thread {th}",
                    "depth": int(ocols["o_depth"][lo:hi].max()) + 1 if hi > lo else 1,
                }
            )
        return ocols

    def _eager_breaks(self, o) -> np.ndarray:
        """For each kernel (in the order ``o``), the eager break it was launched in, by scope id (-1: none):
        vLLM replays an eager break's Python function, not its op, so its kernels carry another scope (the
        attention layer's); they are found, as the torch export finds them, inside the break's later
        intervals on their launching thread. Its first interval, the capture, has the real op around it."""
        a, ops = self.a, self.p.ops
        out = np.full(len(o), -1, np.int64)
        first = set(getattr(a, "eager_first", {}).values())
        ids = np.asarray(sorted(int(k) for k in a.eager_op), dtype=ops["id"].dtype)
        sel = [j for j in np.nonzero((ops["kind"] == OP_SCOPE) & np.isin(ops["id"], ids))[0].tolist() if j not in first]
        if not sel or not hasattr(a, "launch_ts"):
            return out
        sel = np.asarray(sel, np.int64)
        lt, ltid = a.launch_ts[o], a.launch_tid[o]
        for tid in np.unique(ops["thread_id"][sel]).tolist():
            s = sel[ops["thread_id"][sel] == tid]
            s = s[np.argsort(ops["t0"][s], kind="stable")]
            k = np.nonzero((ltid == tid) & (lt > 0))[0]
            j = np.searchsorted(ops["t0"][s], lt[k], RIGHT) - 1
            hit = (j >= 0) & (lt[k] <= ops["t1"][s][np.clip(j, 0, None)])
            out[k[hit]] = ops["id"][s[j[hit]]]
        return out

    def _nccl(self):
        """NCCL's or RCCL's launches (proc.nccl["tasks"], the engine's pairing in nccl_task) as columns,
        with their dictionaries: what the library chose for each kernel it ran."""
        nc = self.p.nccl
        if not nc or not nc.get("tasks"):
            return {}, None
        tasks = nc["tasks"]
        dicts = {
            k: sorted({str(t.get(k)) for t in tasks if t.get(k) is not None}) for k in (FUNC, DATATYPE, ALGO, PROTO)
        }
        pos = {k: {v: i for i, v in enumerate(vs)} for k, vs in dicts.items()}
        comms = sorted(nc.get("comms", {}))
        cpos = {c: i for i, c in enumerate(comms)}

        def col(key, dt=np.int64, idx=None):
            if idx is not None:
                return np.array(
                    [pos[idx].get(str(t.get(key)), -1) if t.get(key) is not None else -1 for t in tasks], np.int16
                )
            return np.array([t.get(key) if t.get(key) is not None else -1 for t in tasks], dt)

        span = np.array([(t["gpu_stop"] - t["gpu_start"]) if t.get("gpu_start") else -1 for t in tasks], np.int64)
        cols = {
            "n_func": col(FUNC, idx=FUNC),
            "n_dtype": col(DATATYPE, idx=DATATYPE),
            "n_algo": col(ALGO, idx=ALGO),
            "n_proto": col(PROTO, idx=PROTO),
            "n_seq": col("seq"),
            "n_count": col("count"),
            "n_channels": col("channels", np.int32),
            "n_warps": col("warps", np.int32),
            "n_parts": col("parts", np.int32),
            "n_comm": np.array([cpos.get(t["comm"], -1) for t in tasks], np.int32),
            "n_span": span,
        }
        meta = {
            **dicts,
            "dtypes": {k: list(v) for k, v in NCCL_DTYPE.items()},
            "comms": [{"id": str(c), **nc["comms"][c]} for c in comms],
            "pairing": getattr(self.a, "_nccl_pairing", None),
            "gpu_timer": nc.get("gpu_timer"),
            "dropped_lines": nc.get("dropped_lines"),
            "unparsed_lines": nc.get("unparsed_lines"),
        }
        return cols, meta

    def _counters(self, o: np.ndarray):
        """gray-parrot's records (docs/gray-parrot/records.md): device samples (step 0) as one row per
        counter, sorted by (counter, t0); readings per counter step; and per-kernel values, joined on
        the dispatch id. Adds the counter rows to ``tracks``."""
        from ruppell.gray_parrot import Counters

        p = self.p
        self.counter_meta = None
        if not any(os.path.exists(os.path.join(p.path, f)) for f in ("counters.bin", "device_counters.bin")):
            return {}, {}
        c = Counters(p.path)
        dev = c.device
        smp = dev[dev["step"] == 0] if len(dev) else dev
        s = self._device_samples(c, smp)
        dcols = self._device_cols(s)
        kcols = self._kernel_counters(c.values, o)
        self.counter_meta = {
            "meta": c.meta,
            "counters": {str(k): v for k, v in s.info.items()},
            "device_samples": int(len(smp)),
            "step_readings": _step_readings(dev, s.info),
            "per_kernel": int(len(kcols.get("kc_k", []))),
            "counter_steps": sorted(int(s) for s in getattr(self.a, "counter_step_ids", set())),
        }
        return dcols, kcols

    def _device_samples(self, c, smp: np.ndarray) -> _Samples:
        """The device's samples (``smp``, of the counters ``c``) as rows, with the activity computed from them."""
        p = self.p
        info = {
            int(r["counter"]): {
                "name": r["name"],
                "unit": r["unit"],
                "set": r["set"],
                "group": r["group"],
                "reduce": r["reduce"],
            }
            for r in c.rows
        }
        t0s, t1s, vs, cs = smp["t0"], smp["t1"], smp["value"].astype(np.float64), smp["counter"].astype(np.uint16)
        derived_ids: List[int] = []
        if len(smp) and p.platform == "rocm":
            # ROCm's readings are raw counts over each interval: their activity (GPU, CU and MFMA busy, HBM GB/s,
            # the clock; gray_parrot/pm.py) as counters of their own, numbered from DERIVED_COUNTER, drawn first
            from ruppell.gray_parrot import derived, pm

            mnames, m0, m1, mvals, _ = pm.samples(p.path)
            units = {n: u for n, u, _ in derived.ACTIVITY}
            for j, name in mnames.items():
                ok = ~np.isnan(mvals[:, j])
                cid = DERIVED_COUNTER + j
                derived_ids.append(cid)
                info[cid] = {
                    "name": name,
                    "unit": units.get(name, ""),
                    "set": "activity",
                    "group": -1,
                    "reduce": "derived",
                }
                t0s, t1s = np.concatenate([t0s, m0[ok]]), np.concatenate([t1s, m1[ok]])
                vs = np.concatenate([vs, mvals[ok, j]])
                cs = np.concatenate([cs, np.full(int(ok.sum()), cid, np.uint16)])
        return _Samples(t0s, t1s, vs, cs, info, derived_ids)

    def _device_cols(self, s: _Samples) -> dict:
        """The samples' columns, sorted by (counter, start), and a track a counter."""
        t0s, t1s, vs, cs, info, derived_ids = s.t0, s.t1, s.val, s.ctr, s.info, s.derived
        tracks = self.tracks
        so = np.lexsort((t0s, cs)) if len(cs) else np.zeros(0, np.int64)
        dcols = {
            "d_t0": t0s[so].astype(np.uint64),
            "d_t1": t1s[so].astype(np.uint64),
            "d_val": vs[so].astype(np.float64),
            "d_ctr": cs[so].astype(np.uint16),
        }
        ctr = dcols["d_ctr"]
        present = np.unique(ctr).tolist()
        for cid in [x for x in derived_ids if x in present] + [x for x in present if x not in derived_ids]:
            lo, hi = np.searchsorted(ctr, cid, LEFT), np.searchsorted(ctr, cid, RIGHT)
            ci = info.get(cid, {"name": f"counter {cid}", "unit": ""})
            unit = ci["unit"]
            tracks.append(
                {
                    "kind": "counter",
                    "counter": int(cid),
                    "lo": int(lo),
                    "hi": int(hi),
                    "label": ci["name"],
                    "unit": "GB/s" if unit == "bytes" else "%" if unit == PERCENT else unit,
                    "scale": "rate" if unit == "bytes" else PERCENT if unit == PERCENT else "mean",
                }
            )
        return dcols

    def _kernel_counters(self, vals: np.ndarray, o: np.ndarray) -> dict:
        """The per-kernel values as columns, joined to the kernels (in the order ``o``) on the dispatch id."""
        p = self.p
        kcols = {}
        if len(vals) and p.platform == "rocm" and len(o):
            did = p.d["dispatch_id"][o]
            order = np.argsort(did, kind=STABLE)
            pos = np.searchsorted(did[order], vals["key0"])
            ok = (pos < len(order)) & (did[order][np.clip(pos, 0, len(order) - 1)] == vals["key0"])
            k = order[np.clip(pos, 0, len(order) - 1)][ok]
            ko = np.argsort(k, kind=STABLE)
            kcols = {
                "kc_k": k[ko].astype(np.int64),
                "kc_ctr": vals["counter"][ok][ko].astype(np.uint16),
                "kc_val": vals["value"][ok][ko].astype(np.float64),
            }
        return kcols

    def steps(self) -> List[dict]:
        a = self.a
        cols = self.cols
        dur = (cols["k_end"] - cols["k_start"]).astype(np.int64)
        step = cols["k_step"]
        order = np.argsort(step, kind=STABLE)
        sstep = step[order]
        # module class per scope id
        cls = {sid: (v[2].get("op") or v[1]) for sid, v in self.p.defs.items() if v[0] == "scope"}
        long_api = self._long_calls()
        idle = self.idle_gaps()
        idle_by = defaultdict(int)
        for g in idle:
            idle_by[g["step"]] += g["ns"]
        cc = self.copy_cols
        corder = np.argsort(cc["c_step"], kind=STABLE)
        csorted = cc["c_step"][corder]
        rows = []
        for s in a.step_list:
            sid = s["step"]
            lo, hi = np.searchsorted(sstep, sid, LEFT), np.searchsorted(sstep, sid, RIGHT)
            ki = order[lo:hi]
            kn = int(dur[ki].sum())
            # the collectives' part of it: the step's work is the rest (a collective that waits is longer)
            comm_ns = int(dur[ki][np.asarray(cols["k_cat"])[ki] == CATEGORIES.index("comm")].sum())
            # copies and fills are GPU work too: busy is the union of both, as the census counts it
            ci = corder[np.searchsorted(csorted, sid, "left") : np.searchsorted(csorted, sid, "right")]
            busy = _busy(
                np.concatenate([cols["k_start"][ki], cc["c_start"][ci]]),
                np.concatenate([cols["k_end"][ki], cc["c_end"][ci]]),
            )
            by = self._module_time(ki, dur, cls)
            blocks = self._host_blocks(s, long_api)
            f = s["fields"]
            rows.append(
                {
                    "step": sid,
                    "start": int(s["start"]),
                    "end": int(s["end"]),
                    "period_ns": int(s["end"] - s["start"]),
                    "kernel_ns": kn,
                    "comm_ns": comm_ns,
                    "busy_ns": busy,
                    "kind": f.get("kind") or f.get("phase"),
                    "phase": f.get("phase"),
                    "rows": f.get("rows"),
                    "running": f.get("running_requests"),
                    "ctx_max": max(f.get("context_lengths") or [0])
                    if isinstance(f.get("context_lengths"), list)
                    else None,
                    "top": by.most_common(1)[0][0] if by else None,
                    "host_blocks": blocks,
                    "idle_ns": int(idle_by.get(sid, 0)),
                    # counted by gray-parrot: its kernels were serialized, so its times are not the program's
                    "counted": sid in getattr(a, "counter_step_ids", set()),
                    # left out of every time, as the report and the census leave it out: a counter step,
                    # and the step after it (the engine's untimed steps; RUPPELL_UNTIMED_AFTER_COUNTER)
                    "untimed": sid in getattr(a, "untimed_step_ids", set()),
                }
            )
        return rows

    def _long_calls(self) -> np.ndarray:
        """The API calls longer than HOST_BLOCK_NS that are not waits, as places among the calls."""
        api = self.api_cols
        long_api = np.nonzero((api["a_end"] - api["a_start"]) > HOST_BLOCK_NS)[0]
        # a call that waits for the GPU (an event or stream synchronize) is the host waiting, not blocking:
        # its cause is the GPU work it waits for (on a C32 AgentX run, most long calls in engine steps were waits)
        waits = {int(k) for k, v in self.p.api_ops.items() if WAIT_CALL.search(v)}
        if waits and len(long_api):
            long_api = long_api[~np.isin(api["a_op"][long_api], np.array(sorted(waits), np.uint32))]
        return long_api

    def _module_time(self, ki: np.ndarray, dur: np.ndarray, cls: dict) -> Counter:
        """The kernel time of the kernels ``ki`` by module class."""
        cols = self.cols
        by = Counter()
        if len(ki):
            sc = cols["k_scope"][ki]
            u, inv = np.unique(sc, return_inverse=True)
            t = np.bincount(inv.reshape(-1), weights=dur[ki])
            for uu, tt in zip(u.tolist(), t.tolist()):
                by[cls.get(int(uu), "unattributed")] += tt
        return by

    def _host_blocks(self, s: dict, long_api: np.ndarray) -> list:
        """The long calls that began inside the step ``s``."""
        api = self.api_cols
        cb, ce = s.get("cpu_begin"), s.get("cpu_end")
        blocks = []
        if len(long_api):
            lo_ts, hi_ts = (cb or s["start"]), (ce or s["end"])
            for j in long_api.tolist():
                if lo_ts <= int(api["a_start"][j]) <= max(hi_ts, s["end"]):
                    blocks.append(
                        {
                            "op": self.p.api_ops.get(int(api["a_op"][j]), str(int(api["a_op"][j]))),
                            "ms": round(int(api["a_end"][j] - api["a_start"][j]) / 1e6, 1),
                            "at_ns": int(api["a_start"][j]) - int(s["start"]),
                            "i": int(j),
                        }
                    )
        return blocks

    def idle_gaps(self) -> List[dict]:
        """Gaps of IDLE_NS or more inside an engine step with nothing on the GPU: no kernel on any
        stream and no copy (a compute stream alone has gaps other streams fill: a large serving run has hundreds of
        streams). A gap counts for its part inside the step (gaps_in_steps). Each with how much host API time
        overlaps it (none: the host was in no runtime call)."""
        if hasattr(self, "_idle"):
            return self._idle
        c, out = self.cols, []
        eng = sorted(
            (s for s in self.a.step_list if s["fields"].get("phase") in ("engine", None)), key=lambda s: s["start"]
        )
        if not eng or not len(c["k_start"]):
            self._idle = out
            return out
        s = np.concatenate([c["k_start"], self.copy_cols["c_start"]]).astype(np.int64)
        e = np.concatenate([c["k_end"], self.copy_cols["c_end"]]).astype(np.int64)
        o = np.argsort(s, kind=STABLE)
        s, e = s[o], np.maximum.accumulate(e[o])
        gap = s[1:] - e[:-1]
        j = np.nonzero(gap >= IDLE_NS)[0]
        g0, g1 = e[:-1][j], s[1:][j]
        st0 = np.array([x["start"] for x in eng], np.int64)
        st1 = np.array([x["end"] for x in eng], np.int64)
        places = gaps_in_steps(g0, g1, st0, st1, IDLE_NS)
        api = self.api_cols
        a_s = api["a_start"].astype(np.int64)
        ao = np.argsort(a_s, kind=STABLE)
        as_, ae_ = a_s[ao], api["a_end"].astype(np.int64)[ao]
        aem = np.maximum.accumulate(ae_) if len(ae_) else ae_
        for a_, b_, k_ in places:
            a0 = int(np.searchsorted(aem, a_, RIGHT))
            a1 = int(np.searchsorted(as_, b_, LEFT))
            ov = int(np.clip(np.minimum(ae_[a0:a1], b_) - np.maximum(as_[a0:a1], a_), 0, None).sum()) if a1 > a0 else 0
            out.append({"step": int(eng[k_]["step"]), "start": a_, "ns": b_ - a_, "api_ns": ov})
        self._idle = out
        return out

    def recorded(self) -> dict:
        p, a = self.p, self.a
        return {
            "cpu_ops": bool(len(p.ops)),
            "copies": bool(p.copies_recorded),
            "ranges": bool(p.ranges_recorded),
            "collectives": bool((a.coll > 0).any()) if len(a.coll) else False,
            "nccl": p.nccl is not None,
            # recorded only if a counter file holds a record: a refused session leaves an empty one
            "counters": any(
                os.path.exists(os.path.join(p.path, f)) and os.path.getsize(os.path.join(p.path, f)) > 0
                for f in ("counters.bin", "device_counters.bin")
            ),
            "truncated": dict(p.truncated),
        }

    def write_meta(self, label: str, rank, comm_wait: Optional[np.ndarray]) -> dict:
        if comm_wait is not None:
            _save(self.dir, "k_wait", comm_wait)
        p, a = self.p, self.a
        cols = self.cols
        t0 = int(min([cols["k_start"].min()] if len(cols["k_start"]) else [0]))
        t1 = int(max([cols["k_end"].max()] if len(cols["k_end"]) else [1]))
        self._track_spans()
        scopes = {
            int(k): {"name": v[1], "op": v[2].get("op"), "shape": v[2].get("shape")}
            for k, v in p.defs.items()
            if v[0] == "scope"
        }
        colls = self._colls()
        meta = {
            "version": VERSION,
            "process": p.name,
            "label": label,
            "rank": rank,
            "context": p.context,
            "platform": p.platform,
            "t0": t0,
            "t1": t1,
            "tracks": self.tracks,
            "categories": all_categories(),
            "kernels": [
                {"name": self.knames[k], "short": short_name(self.knames[k]), "cat": int(self.kcat[i])}
                for i, k in enumerate(self.kid_list)
            ],
            "scopes": scopes,
            "graphs": [g.get("key") for g in a.graphs],
            "how": HOW_NAMES,
            "api_ops": {str(k): v for k, v in p.api_ops.items()},
            "op_sigs": {str(k): v for k, v in p.op_sigs.items()},
            "cpu_stacks": self.cpu_stacks,
            "eager_ops": self.eager_ops,
            "range_names": {str(k): _range_label(p, k) for k in p.range_names},
            "range_kinds": {str(k): v for k, v in RANGE_KIND.items()},
            "copy_names": self.copy_names,
            "colls": colls,
            "recorded": self.recorded(),
            "nccl": self.nccl_meta,
            "counters": self.counter_meta,
            "steps": [
                {"step": s["step"], "start": int(s["start"]), "end": int(s["end"]), "fields": s["fields"]}
                for s in a.step_list
            ],
            "report": {k: a.report.get(k) for k in _META_REPORT},
        }
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f, default=str)
        return meta

    def _track_spans(self) -> None:
        """Each track's longest interval, and for the GPU's and the copies' their time."""
        cols = self.cols
        mem = CATEGORIES.index("memcpy")
        for tr in self.tracks:
            if tr["kind"] == GPU:
                s, e = cols["k_start"][tr["lo"] : tr["hi"]], cols["k_end"][tr["lo"] : tr["hi"]]
            elif tr["kind"] == "host":
                s, e = self.api_cols["a_start"][tr["lo"] : tr["hi"]], self.api_cols["a_end"][tr["lo"] : tr["hi"]]
            elif tr["kind"] == COPIES:
                s, e = self.copy_cols["c_start"], self.copy_cols["c_end"]
                tr["cat"] = mem
            elif tr["kind"] == "ranges":
                s, e = self.range_cols["r_start"][tr["lo"] : tr["hi"]], self.range_cols["r_end"][tr["lo"] : tr["hi"]]
            elif tr["kind"] == "counter":
                s, e = self.dev_cols["d_t0"][tr["lo"] : tr["hi"]], self.dev_cols["d_t1"][tr["lo"] : tr["hi"]]
            else:
                s, e = self.op_cols["o_start"][tr["lo"] : tr["hi"]], self.op_cols["o_end"][tr["lo"] : tr["hi"]]
            tr["max_dur"] = int((e - s).max()) if len(s) else 0
            if tr["kind"] in (GPU, COPIES):
                tr["ns"] = int((e - s).astype(np.int64).sum())

    def _colls(self) -> dict:
        """The collective calls the kernels were launched in, by id."""
        a, cols = self.a, self.cols
        colls = {}
        for cid in np.unique(cols["k_coll"]).tolist():
            if cid > 0:
                ci = a.coll_info(cid)
                if ci:
                    colls[str(cid)] = ci
        return colls
