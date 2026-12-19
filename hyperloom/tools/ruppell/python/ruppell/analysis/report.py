# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The analysis's report."""

from __future__ import annotations

from collections import Counter
from typing import List, Optional

import numpy as np
from ruppell.analysis.names import short_name
from ruppell.analysis.records import HOW_NAMES

ENGINE = "engine"


class Report:
    """The part of the analysis that writes its report, and names a scope.

    Its methods are ``ruppell.engine.Analysis``'s own: ``self`` is the analysis, and the arrays they read are the
    ones its ``__init__`` and its other parts make.
    """

    def _report(self) -> dict:
        p, d = self.proc, self.proc.d
        work = (~self.is_marker & ~self.is_profiler) if len(d) else np.zeros(0, bool)
        timed = work & ~self.untimed  # times leave counter steps out (_counter_steps)
        dur = (d["end"] - d["start"]).astype(np.int64) if len(d) else np.zeros(0, np.int64)
        t_total = int(dur[timed].sum()) if len(d) else 0
        t_attr = int(dur[timed & (self.scope > 0)].sum()) if len(d) else 0
        by = Counter(HOW_NAMES[int(h)] for h in self.how[work]) if len(d) else Counter()
        span = int(d["end"].max() - d["start"].min()) if len(d) else 0
        return {
            "process": p.name,
            "label": p.label,
            "context": p.context,
            "dispatch_rate_per_s": round(len(d) / (span / 1e9), 1) if span else None,
            "dispatches": {
                "total": int(len(d)),
                "work": int(work.sum()),
                "markers": int(self.is_marker.sum()),
                "profiler": int(self.is_profiler.sum()),
                "graph_replayed": int(getattr(self, "is_replayed", np.zeros(len(d), bool)).sum()),
            },
            "gpu_time_ns": {"work": t_total, "attributed": t_attr},
            "attributed_share": (t_attr / t_total) if t_total else None,
            "attributed_by": dict(by),
            "unattributed": self._unattributed(timed, dur),
            "graphs": {f"{g['key'] or 'capture ' + str(g['capture'])}": g for g in self.graphs},
            "graph_summary": self._graph_summary(),
            "steps": self._steps_report(),
            # memory copies and sets (None: the run predates copies.bin, or RUPPELL_COPIES=0)
            "copies": self._copies_report(),
            "cpu_ops": self._cpu_ops_report(timed) if len(p.ops) else None,
            # NVTX and ROCTX ranges (None: the run predates ranges.bin, or ran without RUPPELL_NVTX)
            "nvtx": self._ranges_report(timed),
            # collective calls from an adapter (None: the run has none)
            "collectives": self._collectives_report(timed),
            # hardware counters' steps, left out of every time above (None: the run has none; gray-parrot)
            "counter_steps": self._counter_steps_report(work),
            # NCCL's own records of its calls, paired with its kernels (None: no nccl.tsv)
            "nccl": self._nccl_report(),
            "backward_link": getattr(self, "backward_link", None),
            **self._records_report(),
        }

    def _unattributed(self, timed: np.ndarray, dur: np.ndarray) -> List[dict]:
        """The timed kernels that have no scope, by name: the 50 names launched most, each with its count and
        its GPU time."""
        d = self.proc.d
        un = Counter()
        un_t = Counter()
        if len(d):
            sel = timed & (self.scope == 0)
            kids, inv = np.unique(d["kernel_id"][sel], return_inverse=True)
            counts = np.bincount(inv, minlength=len(kids))
            times = np.bincount(inv, weights=dur[sel], minlength=len(kids))
            for k, c, t in zip(kids.tolist(), counts.tolist(), times.tolist()):
                nm = short_name(self.kernel_name.get(int(k), str(k)))
                un[nm] += int(c)
                un_t[nm] += int(t)
        return [{"kernel": k, "count": un[k], "gpu_time_ns": un_t[k]} for k, _ in un.most_common(50)]

    def _graph_summary(self) -> dict:
        """The graphs counted: the captures, the graphs joined and refused, and their replays."""
        return {
            "captures": getattr(self, "captures", 0),
            "graphs": len(self.graphs),
            "joined": sum(1 for g in self.graphs if g["joined"]),
            "refused": sum(1 for g in self.graphs if not g["joined"]),
            "replays": sum(g["replays"] for g in self.graphs),
            "replays_joined": sum(g.get("replays_joined", 0) for g in self.graphs),
            "replays_refused": sum(
                g.get("replays_refused", g["replays"] if not g["joined"] else 0) for g in self.graphs
            ),
            "keys_shared_by_several_graphs": sum(
                1 for k, v in Counter(g["key"] for g in self.graphs if g["key"]).items() if v > 1
            ),
        }

    def _first_engine_start(self):
        """When the first engine step starts (None without one). For a slice of a process: the process's."""
        p = self.proc
        engine_start = min((s["start"] for s in self.step_list if s["fields"].get("phase") == ENGINE), default=None)
        plan = getattr(p, "plan", None)
        if plan is not None:  # a slice: the first engine step is the process's
            engine_start = min(
                (
                    t
                    for s, t in zip(plan.step_ids.tolist(), plan.step_start.tolist())
                    if p.step_fields.get(s, {}).get("phase") == ENGINE
                ),
                default=None,
            )
        return engine_start

    def _steps_report(self) -> dict:
        """What the report says of the steps: how many there are and, when there are steps to place kernels
        among, how the kernels fell into them."""
        d = self.proc.d
        steps_rep = {"count": len(self.step_list)}
        if not len(d) or getattr(self, "_among", None) is None:
            return steps_rep
        gp = self._gpu_placed
        engine_start = self._first_engine_start()
        before = (d["start"] < engine_start) if engine_start is not None else np.zeros(len(d), bool)
        outside = gp & (self.step < 0) & ~self.is_profiler  # the profiler's WaitNs is not the program's
        ov = [a["end"] - b["start"] for a, b in zip(self.step_list, self.step_list[1:]) if b["start"] < a["end"]]
        steps_rep.update(
            {
                "engine_steps": sum(1 for s in self.step_list if s["fields"].get("phase") == ENGINE),
                "named_steps": dict(
                    Counter(
                        s["fields"].get("phase", "unnamed")
                        for s in self.step_list
                        if s["fields"].get("phase") != ENGINE
                    )
                ),
                "unpaired_markers": self.unpaired_markers,
                "markers_without_code": self.markers_without_code,
                "overlapping_steps": len(ov),
                "max_step_overlap_ns": int(max(ov)) if ov else 0,
                "rule_for_other_queues": "cpu owner" if self.cpu_rule else "gpu time",
                "compute_queues": [hex(q) for q in self.compute_queues],
                "kernels_inside_one_step": int((gp & (self._inside == 1)).sum()),
                "kernels_inside_more_than_one_step": int((gp & (self._inside > 1)).sum()),
                "kernels_straddling_a_step_end": int((gp & self._straddle).sum()),
                "kernels_outside_any_step": int(outside.sum()),
                "kernels_outside_any_step_before_first_engine_step": int((outside & before).sum()),
                "kernels_outside_any_step_after_first_engine_step": int((outside & ~before).sum()),
                "side_stream_kernels": int(self._side.sum()),
                "side_stream_kernels_owned": int((self._side & (self.step >= 0)).sum()),
                "side_stream_kernels_unowned_after_first_engine_step": int(
                    (self._side & (self.step < 0) & ~before).sum()
                ),
                "side_stream_kernels_running_outside_their_step": int(self.outside_owner.sum()),
            }
        )
        steps_rep["every_kernel_in_exactly_one_step"] = (
            steps_rep["kernels_inside_more_than_one_step"] == 0
            and steps_rep["kernels_straddling_a_step_end"] == 0
            and steps_rep["kernels_outside_any_step"] == 0
            and steps_rep["side_stream_kernels_owned"] == steps_rep["side_stream_kernels"]
        )
        steps_rep["every_kernel_after_first_engine_step_in_one_step"] = (
            steps_rep["kernels_outside_any_step_after_first_engine_step"] == 0
            and steps_rep["kernels_inside_more_than_one_step"] == 0
        )
        steps_rep["outside_or_straddling_after_first_engine_step"] = self._stray_detail(
            np.nonzero((outside | (gp & self._straddle)) & ~before)[0][:20]
        )
        return steps_rep

    def _records_report(self) -> dict:
        """What the report says of the records themselves: how many there are, what was dropped or could not be
        written, whether they are complete, the profiler's buffer and the build."""
        p = self.proc
        buf = p.meta.get("buffer", {})
        return {
            "records": {
                "api": int(len(p.api)),
                "capture": int(len(p.cap)),
                "kernel_symbols": len(p.kernels),
                "clock_pairs": len(p.clock),
                "graph_launches": self.n_launches,
            },
            "dropped_records": p.meta.get("dropped_records"),
            # false: the process ended before the profiler finalized; what it
            # recorded up to its last flush is here, anything after is not
            "finalized": p.meta.get("final", True) if p.meta else False,
            # finalized, or its adapter's shutdown flush (ruppell.flush(complete=True)); never with a failed write
            "records_complete": p.records_complete,
            # the record files whose writes failed, and the flushes of the profiler's buffers that failed
            "write_errors": p.write_errors,
            "flush_failures": int(p.meta.get("flush_failures") or 0) if p.meta else 0,
            "partial_record_bytes_dropped": p.truncated,
            "buffer": {
                **buf,
                "records_per_s": round(
                    (p.meta.get("records", {}).get("dispatch", 0) + p.meta.get("records", {}).get("api", 0))
                    / ((buf.get("last_callback_ts", 0) - buf.get("first_callback_ts", 0)) / 1e9),
                    1,
                )
                if buf.get("last_callback_ts", 0) > buf.get("first_callback_ts", 0)
                else None,
            },
            "build": p.run_info,
        }

    def _stray_detail(self, idx: np.ndarray) -> List[dict]:
        """Name each kernel that is not inside exactly one step, with what is
        known about why: who launched it, from which thread, inside which
        step's CPU window, and the GPU steps around it."""
        p, d = self.proc, self.proc.d
        if not len(idx):
            return []
        st = np.array([s["start"] for s in self.step_list], dtype=np.uint64)
        a = p.api
        ao = np.argsort(a["corr"]) if len(a) else None
        out = []
        for i in idx.tolist():
            name = self.kernel_name.get(int(d["kernel_id"][i]), "")
            k = int(np.searchsorted(st, d["start"][i], side="right")) - 1
            prev = self.step_list[k] if k >= 0 else None
            nxt = self.step_list[k + 1] if k + 1 < len(self.step_list) else None
            call = None
            if ao is not None:
                j = int(np.searchsorted(a["corr"][ao], d["corr"][i]))
                if j < len(ao) and a["corr"][ao[j]] == d["corr"][i]:
                    r = a[ao[j]]
                    t = int(r["start"])
                    owners = [
                        s["step"]
                        for s in self.step_list
                        if s["cpu_begin"] is not None
                        and s["cpu_end"] is not None
                        and s["cpu_begin"] <= t <= s["cpu_end"]
                    ]
                    call = {
                        "op": p.api_ops.get(int(r["op"])),
                        "thread": int(r["thread_id"]),
                        "launched_before_start_ns": int(d["start"][i]) - t,
                        "inside_cpu_window_of_steps": owners[:3],
                    }
            out.append(
                {
                    "kernel": short_name(name),
                    "queue": hex(int(d["queue_id"][i])),
                    "duration_ns": int(d["end"][i] - d["start"][i]),
                    "straddles_a_step_end": bool(self._straddle[i]),
                    "scope": self.scope_name(int(self.scope[i])) if self.scope[i] > 0 else None,
                    "launch": call,
                    "previous_step": prev
                    and {
                        "step": prev["step"],
                        "phase": prev["fields"].get("phase"),
                        "ended_ns_before": int(d["start"][i]) - int(prev["end"]),
                    },
                    "next_step": nxt
                    and {
                        "step": nxt["step"],
                        "phase": nxt["fields"].get("phase"),
                        "starts_ns_after": int(nxt["start"]) - int(d["end"][i]),
                    },
                }
            )
        return out

    def scope_name(self, sid: int) -> Optional[str]:
        v = self.proc.defs.get(int(sid))
        return v[1] if v and v[0] == "scope" else None

    def scope_info(self, sid: int) -> Optional[dict]:
        v = self.proc.defs.get(int(sid))
        if not v or v[0] != "scope":
            return None
        return {"id": int(sid), "name": v[1], **{k: x for k, x in v[2].items() if k != "parent"}}
