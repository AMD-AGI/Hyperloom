# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The viewer's server, one run against another (server.py): /api/compare."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import numpy as np

from ruppell.view.server_tables import Tables

if TYPE_CHECKING:
    from ruppell.view.server import Run


def _kind_summary(ss: list, total: int) -> dict:
    """The steps of one kind in a summary. ``total``: the periods of the steps of every kind, summed."""
    per = np.array([s["period_ns"] for s in ss], np.float64)
    rws = np.array([s["rows"] for s in ss if s.get("rows") is not None], np.float64)
    return {
        "steps": len(ss),
        "share": float(per.sum() / total),
        "period_p50_ns": float(np.median(per)),
        "period_p90_ns": float(np.quantile(per, 0.9)),
        "busy_p50": float(np.median([s["busy"] for s in ss])),
        "rows_p50": float(np.median(rws)) if len(rws) else None,
        "kernel_p50_ns": float(np.median([max(s["kernel_ns"].values(), default=0) for s in ss])),
        "wait_ns": int(sum(max(s["comm_wait_ns"].values(), default=0) for s in ss if s.get("comm_wait_ns"))),
        "idle_ns": int(sum(max((s.get("idle_ns") or {}).values(), default=0) for s in ss)),
        "host_blocks": sum(1 for s in ss if s.get("host_blocks")),
    }


def _bucket(r):
    """The batch a step of ``r`` rows falls in: the power of two at or below it (None without rows)."""
    if r is None or r <= 0:
        return None
    return 1 << int(np.log2(r))


def _batches(k: str, sa: list, sb: list) -> list:
    """The steps of kind ``k`` in two runs (``sa``, ``sb``), batch by batch: how many, and their period."""
    ga: Dict[int, list] = {}
    gb: Dict[int, list] = {}
    for src, dst in ((sa, ga), (sb, gb)):
        for s in src:
            b = _bucket(s.get("rows"))
            if b is not None:
                dst.setdefault(b, []).append(s["period_ns"])
    out = []
    for b in sorted(set(ga) | set(gb)):
        pa, pb = ga.get(b, []), gb.get(b, [])
        out.append(
            {
                "kind": k,
                "rows": f"{b}–{2 * b - 1}",
                "lo": b,
                "a_steps": len(pa),
                "b_steps": len(pb),
                "a_p50_ns": float(np.median(pa)) if pa else None,
                "b_p50_ns": float(np.median(pb)) if pb else None,
            }
        )
    return out


def _modules(run, steps, sample):
    """The first rank's GPU time by module over ``steps`` of ``run`` (at most ``sample`` of them, evenly
    spaced), and how many steps that was."""
    if not steps:
        return {}, 0
    ids = [s["step"] for s in steps]
    if len(ids) > sample:
        ids = [ids[int(i)] for i in np.linspace(0, len(ids) - 1, sample)]
    p0 = next(iter(run.procs))
    r = run.analysis({"group": "module", "steps": ids, "procs": [p0]})["processes"][p0]
    return {x["key"]: {"share": x["share"], "ns_per_step": x["ns"] / len(ids)} for x in r["rows"]}, len(ids)


def _module_rows(ma: dict, mb: dict) -> list:
    """Two runs' modules side by side: the 14 with the largest share in either, the largest first, and
    modules of one share in the order of their names (so that every start of the viewer shows the same)."""

    def top(x):
        return -max((ma.get(x) or {}).get("share", 0), (mb.get(x) or {}).get("share", 0))

    keys = sorted(sorted(set(ma) | set(mb)), key=top)[:14]
    return [{"key": x, "a": ma.get(x), "b": mb.get(x)} for x in keys]


class Compare(Tables):
    """A run compared with a second one, by kind of step and by batch. Reads the run's ``index``, ``procs``,
    ``label`` and ``run_dir``; the modules' GPU time is the tables' ``analysis``."""

    def _kinds(self):
        """The engine steps by kind (counter steps left out), with each kind's summary."""
        rows = [s for s in self.index["steps"] if s.get("phase") in ("engine", None) and not s.get("counted")]
        total = sum(s["period_ns"] for s in rows) or 1
        by: Dict[str, list] = {}
        for s in rows:
            by.setdefault(s["kind"] or "?", []).append(s)
        out = {}
        for k, ss in by.items():
            out[k] = _kind_summary(ss, total)
        return out, by

    def compare_with(self, other: "Run", sample: int = 1500) -> dict:
        """This run against another, aligned by kind of step and by batch rather than by time: per
        kind, the summary of each; per kind and batch (rows, in powers of two), the step period of
        each; and per kind, the first rank's GPU time by module (at most ``sample`` steps of the kind,
        evenly spaced)."""
        (ka, ba), (kb, bb) = self._kinds(), other._kinds()
        main = ("decode", "mixed", "prefill")
        kinds = [k for k in main if k in ka or k in kb] + sorted((set(ka) | set(kb)) - set(main))
        out = {
            "a": {
                "label": self.label,
                "run": self.run_dir,
                "ranks": len(self.procs),
                "steps": len(self.index["steps"]),
            },
            "b": {
                "label": other.label,
                "run": other.run_dir,
                "ranks": len(other.procs),
                "steps": len(other.index["steps"]),
            },
            "kinds": [{"kind": k, "a": ka.get(k), "b": kb.get(k)} for k in kinds],
            "batches": [],
            "modules": {},
        }
        for k in kinds:
            out["batches"] += _batches(k, ba.get(k, []), bb.get(k, []))
        for k in kinds:
            if k not in ka or k not in kb:
                continue
            ma, na = _modules(self, ba[k], sample)
            mb, nb = _modules(other, bb[k], sample)
            out["modules"][k] = {"steps": [na, nb], "rows": _module_rows(ma, mb)}
        return out
