# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The viewer's server, one slice's details (server.py): /api/slice (a kernel, an API call, a copy, a range,
a CPU op) and /api/peers (a kernel's counterparts on the other ranks)."""

from __future__ import annotations

from typing import List

import numpy as np

from ruppell.view.index import HOST_BLOCK_NS
from ruppell.view.server_base import Proc


class Details:
    """One slice of a run, with what it launched or was launched by. Reads the run's ``procs`` and ``T0``."""

    def _launch(self, p: Proc, corr: int, start_abs: int):
        j = p.api_by_corr(corr)
        if j < 0:
            return None
        c, m = p.cols, p.meta
        return {
            "op": m["api_ops"].get(str(int(c["a_op"][j])), str(int(c["a_op"][j]))),
            "i": j,
            "start": int(c["a_start"][j]) - self.T0,
            "end": int(c["a_end"][j]) - self.T0,
            "latency_ns": int(start_abs) - int(c["a_start"][j]),
            "track": next(
                (ti for ti, t in enumerate(m["tracks"]) if t["kind"] == "host" and t["lo"] <= j < t["hi"]), None
            ),
        }

    def _op(self, p: Proc, j: int) -> dict:
        """One aten op of the CPU op tree: its signature (name and, per input, dims, types, strides and
        scalar value; docs/cpu-ops.md), its time on the host, and its index among the process's ops."""
        c = p.cols
        op = dict(p.meta["op_sigs"].get(str(int(c["o_id"][j])), {}))
        op.update(i=int(j), ns=int(c["o_end"][j] - c["o_start"][j]))
        return op

    def _kernel_ops(self, p: Proc, i: int) -> dict:
        """The CPU ops above a kernel: the one that launched it, the ones it was captured under, and the one an
        eager break was captured in."""
        m, c = p.meta, p.cols
        op, captured, eager = None, [], None
        oi = int(c["k_op"][i])
        if oi >= 0 and "o_id" in c:
            op = self._op(p, oi)
            # a replayed kernel under more than one op at its capture: all of them, outermost first
            cs = int(c["k_cstack"][i]) if "k_cstack" in c else -1
            if cs >= 0:
                captured = [self._op(p, j) for j in m.get("cpu_stacks", [])[cs]]
        ke = int(c["k_eager"][i]) if "k_eager" in c else -1
        if ke >= 0 and str(ke) in m.get("eager_ops", {}):
            # vLLM's eager break replays its Python function, not its op: the op it was captured in
            eager = self._op(p, m["eager_ops"][str(ke)])
        return {"op": op, "captured": captured, "eager_op": eager}

    def _slice_kernel(self, p: Proc, i: int) -> dict:
        m, c = p.meta, p.cols
        sc = int(c["k_scope"][i])
        scope = m["scopes"].get(str(sc)) if sc > 0 else None
        g = int(c["k_graph"][i])
        step = int(c["k_step"][i])
        fields = next((s["fields"] for s in m["steps"] if s["step"] == step), None) if step >= 0 else None
        ki = int(c["k_name"][i])
        cid = int(c["k_coll"][i]) if "k_coll" in c else 0
        nv = int(c["k_nvtx"][i]) if "k_nvtx" in c else -1
        start = int(c["k_start"][i])
        return {
            "kind": "kernel",
            "name": p.kname[ki],
            "short": p.kshort[ki],
            "category": m["categories"][int(c["k_cat"][i])],
            "start": start - self.T0,
            "end": int(c["k_end"][i]) - self.T0,
            "scope": scope,
            "attribution": m["how"].get(str(int(c["k_how"][i]))) if isinstance(m["how"], dict) else None,
            "graph": {"key": m["graphs"][g], "replay": int(c["k_replay"][i]), "node": int(c["k_node"][i])}
            if g >= 0
            else None,
            "step": step,
            "step_fields": fields,
            **self._kernel_ops(p, i),
            "launch": self._launch(p, int(c["k_corr"][i]), start),
            "grid": np.asarray(c["k_grid"][i]).tolist(),
            "block": np.asarray(c["k_block"][i]).tolist(),
            "wait_ns": int(c["k_wait"][i]) if "k_wait" in c else 0,
            "collective": m.get("colls", {}).get(str(cid)) if cid > 0 else None,
            "ranges": p.range_path(nv) if nv >= 0 else [],
            "stream": self._stream_of(p, i),
            "nccl": self._nccl(p, int(c["k_nccl"][i]) if "k_nccl" in c else -1),
            "counters": self._kernel_counters(p, i),
            "step_counters": self._step_counters(p, step),
        }

    def _slice_api(self, p: Proc, i: int) -> dict:
        m, c = p.meta, p.cols
        dur = int(c["a_end"][i] - c["a_start"][i])
        return {
            "kind": "api",
            "name": m["api_ops"].get(str(int(c["a_op"][i])), str(int(c["a_op"][i]))),
            "start": int(c["a_start"][i]) - self.T0,
            "end": int(c["a_end"][i]) - self.T0,
            "corr": int(c["a_corr"][i]),
            "launched": self._launched(p, int(c["a_corr"][i])),
            "host_block": dur >= HOST_BLOCK_NS,
        }

    def _slice_copy(self, p: Proc, i: int) -> dict:
        m, c = p.meta, p.cols
        sc = int(c["c_scope"][i])
        start = int(c["c_start"][i])
        return {
            "kind": "copy",
            "name": m["copy_names"][int(c["c_name"][i])],
            "bytes": int(c["c_bytes"][i]),
            "start": start - self.T0,
            "end": int(c["c_end"][i]) - self.T0,
            "step": int(c["c_step"][i]),
            "scope": m["scopes"].get(str(sc)) if sc > 0 else None,
            "stream": int(c["c_stream"][i]),
            "launch": self._launch(p, int(c["c_corr"][i]), start),
        }

    def _slice_range(self, p: Proc, i: int) -> dict:
        m, c = p.meta, p.cols
        return {
            "kind": "range",
            "name": m["range_names"].get(str(int(c["r_name"][i])), "?"),
            "path": p.range_path(i),
            "range_kind": m.get("range_kinds", {}).get(str(int(c["r_kind"][i]))),
            "start": int(c["r_start"][i]) - self.T0,
            "end": int(c["r_end"][i]) - self.T0,
        }

    def _slice_op(self, p: Proc, i: int) -> dict:
        """A slice of the CPU op tree: an aten op with its signature, or a module scope."""
        m, c = p.meta, p.cols
        sig = m["op_sigs"].get(str(int(c["o_id"][i])), {}) if int(c["o_kind"][i]) == 1 else None
        sc = m["scopes"].get(str(int(c["o_id"][i]))) if int(c["o_kind"][i]) == 2 else None
        return {
            "kind": "op" if sig is not None else "scope",
            "name": (sig or {}).get("name") or (sc or {}).get("name"),
            "dims": (sig or {}).get("dims"),
            "types": (sig or {}).get("types"),
            "strides": (sig or {}).get("strides"),
            "concrete": (sig or {}).get("concrete"),
            "scope": sc,
            "start": int(c["o_start"][i]) - self.T0,
            "end": int(c["o_end"][i]) - self.T0,
        }

    def slice(self, pname: str, kind: str, i: int) -> dict:
        p = self.procs[pname]
        if kind == "k":
            return self._slice_kernel(p, i)
        if kind == "a":
            return self._slice_api(p, i)
        if kind == "c":
            return self._slice_copy(p, i)
        if kind == "r":
            return self._slice_range(p, i)
        return self._slice_op(p, i)

    def _nccl(self, p: Proc, ti: int):
        """NCCL's or RCCL's own record of a kernel's launch: what the library chose."""
        nm = p.meta.get("nccl")
        if ti < 0 or not nm:
            return None
        c = p.cols

        def pick(col, names):
            j = int(c[col][ti])
            return names[j] if 0 <= j < len(names) else None

        dt = pick("n_dtype", nm["datatype"])
        dname, size = (nm.get("dtypes") or {}).get(dt, [dt, None])
        comm = pick("n_comm", nm["comms"])
        count = int(c["n_count"][ti])
        span = int(c["n_span"][ti])
        return {
            "func": pick("n_func", nm["func"]),
            "algo": pick("n_algo", nm["algo"]),
            "proto": pick("n_proto", nm["proto"]),
            "dtype": dname,
            "count": count,
            "bytes": count * size if size and count >= 0 else None,
            "seq": int(c["n_seq"][ti]) if int(c["n_seq"][ti]) >= 0 else None,
            "channels": int(c["n_channels"][ti]),
            "warps": int(c["n_warps"][ti]) if int(c["n_warps"][ti]) >= 0 else None,
            "parts": int(c["n_parts"][ti]) if int(c["n_parts"][ti]) > 0 else 1,
            "gpu_span_ns": span if span >= 0 else None,
            "comm": comm,
        }

    def _kernel_counters(self, p: Proc, i: int):
        """gray-parrot's values for one kernel (per-kernel counting, ROCm), by counter name."""
        if "kc_k" not in p.cols or not len(p.cols["kc_k"]):
            return None
        k = np.asarray(p.cols["kc_k"])
        lo, hi = int(np.searchsorted(k, i, "left")), int(np.searchsorted(k, i, "right"))
        if hi <= lo:
            return None
        info = (p.meta.get("counters") or {}).get("counters", {})
        out = {}
        for cid, v in zip(np.asarray(p.cols["kc_ctr"][lo:hi]).tolist(), np.asarray(p.cols["kc_val"][lo:hi]).tolist()):
            ci = info.get(str(cid), {})
            out[ci.get("name", f"counter {cid}")] = {"value": v, "unit": ci.get("unit")}
        return out

    def _step_counters(self, p: Proc, step: int):
        """A step's own readings (gray-parrot's counter steps), and whether
        the step was counted (its kernels serialized, its times left out)."""
        cm = p.meta.get("counters") or {}
        if step < 0 or not cm:
            return None
        r = (cm.get("step_readings") or {}).get(str(step))
        info = {v["name"]: v.get("unit") for v in (cm.get("counters") or {}).values()}
        return {
            "counted": step in set(cm.get("counter_steps") or []),
            "readings": {n: {"value": v, "unit": info.get(n)} for n, v in (r or {}).items()},
        }

    def _stream_of(self, p: Proc, i: int):
        for ti, t in enumerate(p.meta["tracks"]):
            if t["kind"] == "gpu" and t["lo"] <= i < t["hi"]:
                return {"track": ti, "stream": t["stream"], "label": t["label"]}
        return None

    def _launched(self, p: Proc, corr: int, limit: int = 2000) -> dict:
        """What an API call launched: its kernels (by correlation id), at most ``limit``."""
        kc = np.asarray(p.cols["k_corr"])
        ix = np.nonzero(kc == corr)[0][:limit]
        if not len(ix):
            return {"kernels": 0}
        tracks = []
        for ti, t in enumerate(p.meta["tracks"]):
            if t["kind"] == "gpu":
                sel = ix[(ix >= t["lo"]) & (ix < t["hi"])]
                if len(sel):
                    tracks.append({"track": ti, "i": sel.tolist()})
        s, e = np.asarray(p.cols["k_start"])[ix], np.asarray(p.cols["k_end"])[ix]
        return {
            "kernels": int(len(ix)),
            "start": int(s.min()) - self.T0,
            "end": int(e.max()) - self.T0,
            "tracks": tracks,
        }

    def peers(self, pname: str, i: int) -> List[dict]:
        """The same kernel (same step, same name, same ordinal among that name's
        kernels in the step) on every process."""
        p = self.procs[pname]
        step, name = int(p.cols["k_step"][i]), p.kname[int(p.cols["k_name"][i])]
        if step < 0:
            return []

        def ordinal(q: Proc) -> np.ndarray:
            # name ids are per process
            if name not in q.kid:
                return np.zeros(0, np.int64)
            m = q.step_kernels(step)
            m = m[np.asarray(q.cols["k_name"])[m] == q.kid[name]]
            return m[np.argsort(np.asarray(q.cols["k_start"])[m], kind="stable")]

        mine = ordinal(p)
        k = int(np.nonzero(mine == i)[0][0])
        out = []
        for qn, q in self.procs.items():
            m = ordinal(q)
            if k < len(m):
                j = int(m[k])
                step_start = next((s["start"] for s in q.meta["steps"] if s["step"] == step), None)
                out.append(
                    {
                        "p": qn,
                        "label": q.meta["label"],
                        "i": j,
                        "start": int(q.cols["k_start"][j]) - self.T0,
                        "end": int(q.cols["k_end"][j]) - self.T0,
                        "wait_ns": int(q.cols["k_wait"][j]) if "k_wait" in q.cols else 0,
                        "track": (self._stream_of(q, j) or {}).get("track"),
                        "at_ns": int(q.cols["k_start"][j]) - self.T0 - step_start if step_start is not None else None,
                    }
                )
        return out
