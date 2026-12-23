# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checks of gray-parrot's counters on ROCm: what a counted run's records answer. Each subcommand prints
one JSON object.

    probe_check.py coverage RUN               each counter step's dispatches against the ones
                                              counted, graph replays apart; counts outside counter steps
    probe_check.py steps RUN [RUN ...]        steps' GPU time and CPU window by role: timing
                       [--phase engine]       steps, counter steps, the step after a counter step; by
                                              kind (decode, prefill) on a served load
    probe_check.py kernels RUN [RUN ...]      each kernel's median time in timing steps (or
                       [--phase engine]       --which after_counter, counter), per run, against the
                       [--which ROLE]         first run's
    probe_check.py files RUN                  off is off: each process's files and meta.json's counters
    probe_check.py witness RUN ROCPROF_DIR    counter values per kernel against rocprofv3's
                                              counter_collection.csv; dispatch ids against rocprofv3's
    probe_check.py device RUN [--counted RUN] the device service's reads (rate, read time, cumulative
                                              or not), and its totals per step against dispatch counts
    probe_check.py groups RUN                 each group's check at start, from meta.json
    probe_check.py stepscope RUN --counted RUN
                                              RUPPELL_COUNTER_SCOPE=step's readings, one per counter
                                              step, against a counted run's dispatch totals per step

A step's dispatches are its work kernels (the engine's step) and its two markers (their external id
carries the step). Counter values are summed over XCCs.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))

from ruppell.engine import MARKER_BIT, Analysis, Proc, process_dirs, short_name
from ruppell.gray_parrot import Counters, base_name

DETERMINISTIC_PREFIXES = ("SQ_WAVES", "SQ_INSTS_", "TCC_EA0_WRREQ")


def _q(x) -> Optional[dict]:
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return None
    return {
        "n": int(len(x)),
        "median": float(np.median(x)),
        "p10": float(np.percentile(x, 10)),
        "p90": float(np.percentile(x, 90)),
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
    }


def _step_of(a: Analysis) -> np.ndarray:
    """Each dispatch's step: the engine's for work kernels, the one in its code for a marker."""
    d = a.proc.d
    st = a.step.copy()
    mk = a.is_marker
    if mk.any():
        st[mk] = ((d["ext"][mk] & ~MARKER_BIT) >> np.uint64(2)).astype(np.int64)
    return st


def _counts_per_dispatch(c: Counters) -> Dict[int, int]:
    """dispatch id -> number of distinct counters with a value."""
    v = c.values
    if not len(v):
        return {}
    pairs = np.unique(np.stack([v["key0"], v["counter"].astype(np.uint64)], axis=1), axis=0)
    ids, n = np.unique(pairs[:, 0], return_counts=True)
    return dict(zip(ids.tolist(), n.tolist()))


def _group_sizes(c: Counters) -> Dict[int, int]:
    return c.group_sizes()


def coverage(run: str, steps_rule: Optional[str] = None) -> dict:
    """``steps_rule`` K/N: for a program that records no step fields (older graph_probe
    builds), its counter steps by the rule (id mod N >= N - K, ids from 1), each with the group
    its counted dispatches carry."""
    out = []
    for pdir in process_dirs(run):
        p = Proc(pdir)
        a = Analysis(p)
        c = Counters(pdir)
        d = p.d
        st = _step_of(a)
        rep = getattr(a, "is_replayed", np.zeros(len(d), bool))
        names = {k: short_name(v) for k, v in a.kernel_name.items()}
        csteps = {s["step"]: s["fields"]["counters"] for s in a.step_list if "counters" in s["fields"]}
        if not csteps and steps_rule:
            k, n = (int(x) for x in steps_rule.split("/"))
            hg = dict(zip(c.values["key0"].tolist(), c.values["group"].tolist()))
            for s_ in a.step_list:
                sid = s_["step"]
                if sid >= 1 and sid % n >= n - k:
                    gs = Counter(hg[int(x)] for x in d["dispatch_id"][st == sid].tolist() if int(x) in hg)
                    csteps[sid] = gs.most_common(1)[0][0] if gs else -1
        sizes = _group_sizes(c)
        have = _counts_per_dispatch(c)
        hdr = set(c.counted().tolist())
        did = d["dispatch_id"]
        in_cstep = np.isin(st, np.array(sorted(csteps), dtype=np.int64))
        counted = (
            np.array([int(x) in hdr or int(x) in have for x in did.tolist()], bool) if len(d) else np.zeros(0, bool)
        )
        full = np.zeros(len(d), bool)
        for i in np.nonzero(in_cstep)[0].tolist():
            g = csteps.get(int(st[i]))
            full[i] = have.get(int(did[i]), 0) >= sizes.get(int(g), 1 << 30)
        per_step = []
        missing = Counter()
        kind_of = {s["step"]: s["fields"].get("kind") for s in a.step_list}
        for s, g in sorted(csteps.items()):
            idx = np.nonzero(st == s)[0]
            n_full = int(full[idx].sum())
            per_step.append(
                {
                    "step": s,
                    "group": g,
                    "kind": kind_of.get(s),
                    "dispatches": int(len(idx)),
                    "counted": int(counted[idx].sum()),
                    "full": n_full,
                    "replayed": int(rep[idx].sum()),
                    "replayed_full": int((rep[idx] & full[idx]).sum()),
                }
            )
            for i in idx[~full[idx]].tolist():
                missing[names.get(int(d["kernel_id"][i]), "?")] += 1
        outside = counted & ~in_cstep
        known = set(did.tolist())
        # values of deterministic counters per kernel and grid: one value each when counting is exact
        det: Dict[tuple, set] = defaultdict(set)
        pos = {int(x): i for i, x in enumerate(did.tolist())}
        for r in c.rows:
            if r["group"] in c.device_groups or not r["name"].startswith(DETERMINISTIC_PREFIXES):
                continue
            v = c.values[(c.values["counter"] == r["counter"]) & (c.values["group"] == r["group"])]
            for dd, x in zip(v["key0"].tolist(), v["value"].tolist()):
                i = pos.get(dd)
                if i is not None:
                    det[(names.get(int(d["kernel_id"][i]), "?"), int(d["gx"][i]), r["name"])].add(x)
        meta = (p.meta.get("counters") or {}) if isinstance(p.meta.get("counters"), dict) else p.meta.get("counters")
        steps_full = sum(1 for x in per_step if x["full"] == x["dispatches"] and x["dispatches"])
        # collective kernels (RCCL's, vLLM's custom all-reduce): counted under serialization?
        from ruppell.limits import is_collective

        coll_ids = np.array([k for k, nm in a.kernel_name.items() if is_collective(nm)], dtype=np.uint64)
        is_c = np.isin(d["kernel_id"], coll_ids) if len(d) else np.zeros(0, bool)
        by_kind = Counter(x["kind"] for x in per_step)
        out.append(
            {
                "process": p.name,
                "label": p.label,
                "counters_meta": meta,
                "counter_steps": len(per_step),
                "counter_step_ids": sorted(csteps)[:1000],
                "counter_steps_by_kind": dict(by_kind),
                "collective_kernels_in_counter_steps": int((is_c & in_cstep).sum()),
                "collective_kernels_with_every_counter": int((is_c & full).sum()),
                "collective_kernel_names": sorted(
                    {names.get(int(k), "?") for k in np.unique(d["kernel_id"][is_c & in_cstep]).tolist()}
                )[:10],
                "counter_steps_every_dispatch_counted": steps_full,
                "dispatches_in_counter_steps": int(in_cstep.sum()),
                "counted_with_every_counter": int(full.sum()),
                "replayed_in_counter_steps": int((rep & in_cstep).sum()),
                "replayed_with_every_counter": int((rep & full).sum()),
                "counted_outside_counter_steps": int(outside.sum()),
                "counted_outside_by_step_offset": dict(
                    Counter(
                        min([int(st[i]) - s for s in csteps if int(st[i]) >= s] or [-1])
                        for i in np.nonzero(outside)[0].tolist()
                    )
                ),
                "counted_without_dispatch_record": len((hdr | set(have)) - known),
                "kernels_without_counters": dict(missing.most_common(20)),
                "deterministic_values": {
                    f"{k[0]} grid={k[1]} {k[2]}": sorted(v)[:4] + (["..."] if len(v) > 4 else [])
                    for k, v in sorted(det.items())[:40]
                },
                "deterministic_single_valued": sum(1 for v in det.values() if len(v) == 1),
                "deterministic_keys": len(det),
                "steps": per_step[:10] + per_step[-3:] if len(per_step) > 13 else per_step,
            }
        )
    return {"run": run, "processes": out}


def _role(s: dict, cs: set) -> str:
    return "counter" if s["step"] in cs else ("after_counter" if s["step"] - 1 in cs else "timing")


def steps(runs: List[str], phase: str = "replay") -> dict:
    """Each run's steps of ``phase`` (graph_probe's and the PyTorch demo's "replay", vLLM's and DLRM's
    "engine"): GPU time and CPU window by role (timing, counter, after a counter step), and for steps with a
    ``kind`` field (decode, prefill, mixed) by kind and role."""
    out = {}
    for run in runs:
        for pdir in process_dirs(run):
            a = Analysis(Proc(pdir))
            rs = [s for s in a.step_list if s["fields"].get("phase") == phase]
            cs = {s["step"] for s in rs if "counters" in s["fields"]}
            kinds = defaultdict(list)
            cpu = defaultdict(list)  # the host's side: the step's CPU window, begin to end (step_cpu)
            by_kind = defaultdict(list)
            for s in rs:
                k = _role(s, cs)
                kinds[k].append(s["end"] - s["start"])
                if s["fields"].get("kind"):
                    by_kind[f"{s['fields']['kind']}:{k}"].append(s["end"] - s["start"])
                if s.get("cpu_begin") is not None and s.get("cpu_end") is not None:
                    cpu[k].append(s["cpu_end"] - s["cpu_begin"])
            gaps = [b["start"] - a_["end"] for a_, b in zip(rs, rs[1:])]
            r = {k: _q(v) for k, v in kinds.items()}
            r["cpu_window"] = {k: _q(v) for k, v in cpu.items()}
            r["by_kind"] = {k: _q(v) for k, v in sorted(by_kind.items())}
            r["gap_to_next_step"] = _q(gaps)
            if r.get("counter") and r.get("timing"):
                r["counter_over_timing_median"] = r["counter"]["median"] / r["timing"]["median"]
            if r.get("after_counter") and r.get("timing"):
                r["after_over_timing_median"] = r["after_counter"]["median"] / r["timing"]["median"]
            out[f"{run}:{os.path.basename(pdir)}"] = r
    return out


def files(run: str) -> dict:
    """Off is off: per process, the files it wrote and meta.json's counters."""
    out = {}
    for pdir in process_dirs(run):
        p = Proc(pdir)
        out[p.label] = {"files": sorted(os.listdir(pdir)), "counters": p.meta.get("counters", "absent")}
    return {"run": run, "processes": out}


def kernels(runs: List[str], phase: str = "replay", which: str = "timing") -> dict:
    """Per kernel (name and grid): the median duration in the run's steps of ``phase`` of one role
    (``which``: timing, steps that neither carry counters nor follow a counter step; after_counter;
    counter), per run; and each run's medians over the first's."""
    per = {}
    for run in runs:
        acc: Dict[str, list] = defaultdict(list)
        for pdir in process_dirs(run):
            a = Analysis(Proc(pdir))
            d = a.proc.d
            rs = [s for s in a.step_list if s["fields"].get("phase") == phase]
            cs = {s["step"] for s in rs if "counters" in s["fields"]}
            timing = np.array(sorted(s["step"] for s in rs if _role(s, cs) == which), np.int64)
            sel = np.isin(a.step, timing) & ~a.is_marker
            for i in np.nonzero(sel)[0].tolist():
                acc[f"{short_name(a.kernel_name.get(int(d['kernel_id'][i]), '?'))} grid={int(d['gx'][i])}"].append(
                    int(d["end"][i] - d["start"][i])
                )
        per[run] = {k: float(np.median(v)) for k, v in acc.items()}
    base = per[runs[0]] if runs else {}
    ratios = {run: {k: v / base[k] for k, v in m.items() if base.get(k)} for run, m in per.items()}
    return {
        "median_ns": per,
        "over_first": ratios,
        "over_first_median": {run: float(np.median(list(r.values()))) if r else None for run, r in ratios.items()},
    }


def _rocprof_counters(rdir: str) -> List[dict]:
    rows = []
    for f in sorted(glob.glob(os.path.join(rdir, "**", "*counter_collection.csv"), recursive=True)):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                rows.append(r)
    return rows


def witness(run: str, rdir: str) -> dict:
    rp = _rocprof_counters(rdir)
    out: dict = {
        "rocprof_rows": len(rp),
        "rocprof_files": sorted(glob.glob(os.path.join(rdir, "**", "*.csv"), recursive=True)),
    }
    rp_kernel: Dict[int, str] = {}
    rp_vals: Dict[tuple, list] = defaultdict(list)
    for r in rp:
        try:
            dd = int(r["Dispatch_Id"])
        except (KeyError, ValueError):
            continue
        kn = short_name(r.get("Kernel_Name", ""))
        rp_kernel[dd] = kn
        rp_vals[(kn, r.get("Counter_Name", ""))].append(float(r.get("Counter_Value", "nan")))
    procs = []
    for pdir in process_dirs(run):
        p = Proc(pdir)
        a = Analysis(p)
        c = Counters(pdir)
        d = p.d
        names = {k: short_name(v) for k, v in a.kernel_name.items()}
        ids = {int(x): names.get(int(k), "?") for x, k in zip(d["dispatch_id"].tolist(), d["kernel_id"].tolist())}
        common = set(ids) & set(rp_kernel)
        same = sum(
            1
            for x in common
            if ids[x] == rp_kernel[x] or ids[x].startswith(rp_kernel[x]) or rp_kernel[x].startswith(ids[x])
        )
        res = {
            "process": p.name,
            "ruppell_dispatches": len(ids),
            "rocprof_dispatches": len(rp_kernel),
            "dispatch_ids_in_both": len(common),
            "same_kernel_name": same,
            "only_ruppell": len(set(ids) - set(rp_kernel)),
            "only_rocprof": len(set(rp_kernel) - set(ids)),
            "counters_meta": p.meta.get("counters"),
        }
        if c.recorded and len(c.values):
            gp_vals: Dict[tuple, list] = defaultdict(list)
            pos = {int(x): i for i, x in enumerate(d["dispatch_id"].tolist())}
            for r in c.dispatch_rows():
                v = c.values[(c.values["counter"] == r["counter"]) & (c.values["group"] == r["group"])]
                for dd, x in zip(v["key0"].tolist(), v["value"].tolist()):
                    i = pos.get(dd)
                    if i is not None:
                        gp_vals[(names.get(int(d["kernel_id"][i]), "?"), r["name"])].append(x)
            cmp = []
            for key in sorted(set(gp_vals) & set(rp_vals)):
                g, r_ = np.array(gp_vals[key]), np.array(rp_vals[key])
                cmp.append(
                    {
                        "kernel": key[0],
                        "counter": key[1],
                        "gp": _q(g),
                        "rocprof": _q(r_),
                        "distinct_equal": sorted(set(g.tolist())) == sorted(set(r_.tolist())),
                        "gp_within_rocprof_range": bool(g.min() >= r_.min() and g.max() <= r_.max()),
                    }
                )
            det = [x for x in cmp if x["counter"].startswith(DETERMINISTIC_PREFIXES)]
            res.update(
                {
                    "kernel_counter_pairs": len(cmp),
                    "deterministic_pairs": len(det),
                    "deterministic_distinct_equal": sum(1 for x in det if x["distinct_equal"]),
                    "deterministic_medians_equal": sum(1 for x in det if x["gp"]["median"] == x["rocprof"]["median"]),
                    "all_pairs_within_rocprof_range": sum(1 for x in cmp if x["gp_within_rocprof_range"]),
                    "pairs": cmp[:60],
                }
            )
        procs.append(res)
    out["processes"] = procs
    return out


def device(run: str, counted: Optional[str]) -> dict:
    out = []
    ref: Dict[str, float] = {}
    if counted:
        for pdir in process_dirs(counted):
            a = Analysis(Proc(pdir))
            c = Counters(pdir)
            st = _step_of(a)
            cs = [s["step"] for s in a.step_list if "counters" in s["fields"]]
            for r in {x["name"]: x for x in c.dispatch_rows()}.values():
                per = c.per_dispatch(r["name"])
                tot = []
                for s in cs:
                    ids = a.proc.d["dispatch_id"][st == s].tolist()
                    if ids and all(i in per for i in ids):
                        tot.append(sum(per[i] for i in ids))
                if tot:
                    ref[r["name"]] = float(np.median(tot))
                    ref[r["name"] + ":steps"] = len(tot)
    for pdir in process_dirs(run):
        p = Proc(pdir)
        a = Analysis(p)
        c = Counters(pdir)
        dv = c.device
        res = {
            "process": p.name,
            "meta": (p.meta.get("counters") or {}).get("device")
            if isinstance(p.meta.get("counters"), dict)
            else p.meta.get("counters"),
            "records": int(len(dv)),
            "dispatch_records": int(len(p.d)),
        }
        if len(dv):
            sm = np.unique(dv["t1"])  # one reading per read: its records share t1
            t1 = sm.astype(np.int64)
            t0 = np.array([int(dv["t0"][dv["t1"] == x][0]) for x in sm.tolist()], np.int64)
            span = (t1[-1] - t0[0]) / 1e9 if len(sm) > 1 else 0
            res.update(
                {
                    "samples": int(len(sm)),
                    "achieved_hz": (len(sm) - 1) / span if span else None,
                    "read_ns": _q(t1 - t0),
                    "interval_ns": _q(np.diff(t0)) if len(t0) > 1 else None,
                }
            )
            rs = [s for s in a.step_list if s["fields"].get("phase") == "replay"]
            per = {}
            for r in c.device_rows():
                x = dv[(dv["counter"] == r["counter"]) & (dv["group"] == r["group"])]
                x = x[np.argsort(x["t1"], kind="stable")]
                v = x["value"]
                diffs = np.diff(v)
                e = {
                    "values": _q(v),
                    "non_decreasing_share": float((diffs >= 0).mean()) if len(diffs) else None,
                    "zero_share": float((v == 0).mean()),
                    "distinct": int(len(np.unique(v))),
                }
                # the contract (records.md): each reading covers [t0, t1], contiguous with the last;
                # older records held the SDK's running count at each read
                contiguous = len(x) > 2 and float((x["t0"][1:] == x["t1"][:-1]).mean()) > 0.9
                cumulative = not contiguous and len(diffs) > 2 and bool((diffs >= 0).all()) and v[-1] > 0
                e["reads_as"] = "cumulative" if cumulative else ("per interval" if contiguous else "per read")
                if contiguous:
                    # the reads' own times are not in the contract's records: the interval between them
                    e["interval_ns"] = _q((x["t1"] - x["t0"])[1:])
                if rs and len(x) > 2:
                    lo, hi = rs[0]["start"], rs[-1]["end"]
                    w = x[(x["t0"] >= lo) & (x["t1"] <= hi)]
                    if len(w) > 2:
                        if contiguous:
                            # whole intervals: the values summed cover [first t0, last t1]
                            a_, b_ = int(w["t0"][0]), int(w["t1"][-1])
                            total = float(w["value"].sum())
                        else:
                            a_, b_ = int(w["t1"][0]), int(w["t0"][-1])
                            total = float(w["value"][-1] - w["value"][0]) if cumulative else float(w["value"][1:].sum())
                        inside = [s for s in rs if s["start"] >= a_ and s["end"] <= b_]
                        touching = [s for s in rs if s["end"] > a_ and s["start"] < b_]
                        e["window"] = {
                            "reads": int(len(w)),
                            "steps_inside": len(inside),
                            "steps_touching": len(touching),
                            "total": total,
                            "per_step": total / len(inside) if inside else None,
                            "per_step_low": total / len(touching) if touching else None,
                        }
                        if r["name"] in ref and inside:
                            e["window"]["counted_per_step"] = ref[r["name"]]
                            e["window"]["counted_steps"] = ref.get(r["name"] + ":steps")
                            e["window"]["ratio"] = (total / len(inside)) / ref[r["name"]] if ref[r["name"]] else None
                per[r["name"]] = e
            res["counters"] = per
        out.append(res)
    return {"run": run, "counted": counted, "counted_per_step": ref, "processes": out}


def stepscope(run: str, counted: str) -> dict:
    """RUPPELL_COUNTER_SCOPE=step's readings (device records with a step id), one per counter step, against the
    counted run's (the same program, RUPPELL_COUNTER_SCOPE=kernel) totals per counter step: each counted step's
    dispatches, markers included, all counted. Per counter: both runs' per-step totals, the ratio of their medians,
    and, on the steps both counted, each step's ratio."""
    ref: Dict[str, Dict[int, float]] = defaultdict(dict)
    for pdir in process_dirs(counted):
        a = Analysis(Proc(pdir))
        c = Counters(pdir)
        st = _step_of(a)
        cs = [s["step"] for s in a.step_list if "counters" in s["fields"]]
        for n in sorted({base_name(r["name"]) for r in c.dispatch_rows()}):
            per = c.per_dispatch(n)
            for s in cs:
                ids = a.proc.d["dispatch_id"][st == s].tolist()
                if ids and all(i in per for i in ids):
                    ref[n][int(s)] = ref[n].get(int(s), 0.0) + sum(per[i] for i in ids)
    out = []
    for pdir in process_dirs(run):
        p = Proc(pdir)
        c = Counters(pdir)
        dv = c.device[c.device["step"] > 0] if len(c.device) else c.device
        m = p.meta.get("counters") if isinstance(p.meta.get("counters"), dict) else {}
        res = {
            "process": p.name,
            "dispatch_meta": ((m.get("rocm") or {}).get("dispatch") if isinstance(m.get("rocm"), dict) else None),
            "records": int(len(dv)),
            "counter_steps": int(len(np.unique(dv["step"]))) if len(dv) else 0,
        }
        tot: Dict[str, Dict[int, float]] = defaultdict(dict)
        span: Dict[int, int] = {}
        for sid, cn, v, t0, t1 in zip(
            dv["step"].tolist(), dv["counter"].tolist(), dv["value"].tolist(), dv["t0"].tolist(), dv["t1"].tolist()
        ):
            n = base_name(c.name(cn))
            tot[n][int(sid)] = tot[n].get(int(sid), 0.0) + v
            span[int(sid)] = int(t1) - int(t0)
        res["reading_span_ns"] = _q(list(span.values()))
        per = {}
        for n, by in sorted(tot.items()):
            e = {"step_scope": _q(list(by.values()))}
            r = ref.get(n)
            if r:
                e["counted"] = _q(list(r.values()))
                mr = float(np.median(list(r.values())))
                e["ratio_of_medians"] = float(np.median(list(by.values()))) / mr if mr else None
                both = sorted(set(by) & set(r))
                rat = [by[s] / r[s] for s in both if r[s]]
                e["same_steps"] = len(both)
                e["ratio_same_steps"] = _q(rat)
                e["deterministic"] = n.startswith(DETERMINISTIC_PREFIXES)
            per[n] = e
        res["counters"] = per
        out.append(res)
    return {"run": run, "counted": counted, "processes": out}


def groups(run: str) -> dict:
    out = []
    for pdir in process_dirs(run):
        p = Proc(pdir)
        out.append({"process": p.name, "counters": p.meta.get("counters"), "tsv": len(Counters(pdir).rows)})
    return {"run": run, "processes": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cv = sub.add_parser("coverage")
    cv.add_argument("run")
    cv.add_argument("--steps", help="K/N: counter steps by rule, for a program that records no step fields")
    st = sub.add_parser("steps")
    st.add_argument("runs", nargs="+")
    st.add_argument(
        "--phase",
        default="replay",
        help="the steps' phase: replay (graph_probe, the PyTorch demo), engine (vLLM, DLRM)",
    )
    kn = sub.add_parser("kernels")
    kn.add_argument("runs", nargs="+")
    kn.add_argument("--phase", default="replay")
    kn.add_argument("--which", default="timing", choices=("timing", "after_counter", "counter"))
    w = sub.add_parser("witness")
    w.add_argument("run")
    w.add_argument("rocprof")
    dv = sub.add_parser("device")
    dv.add_argument("run")
    dv.add_argument("--counted")
    sub.add_parser("groups").add_argument("run")
    ss = sub.add_parser("stepscope")
    ss.add_argument("run")
    ss.add_argument("--counted", required=True)
    sub.add_parser("files").add_argument("run")
    a = ap.parse_args(argv)
    if a.cmd == "coverage":
        r = coverage(a.run, a.steps)
    elif a.cmd == "steps":
        r = steps(a.runs, a.phase)
    elif a.cmd == "kernels":
        r = kernels(a.runs, a.phase, a.which)
    elif a.cmd == "witness":
        r = witness(a.run, a.rocprof)
    elif a.cmd == "device":
        r = device(a.run, a.counted)
    elif a.cmd == "stepscope":
        r = stepscope(a.run, a.counted)
    elif a.cmd == "files":
        r = files(a.run)
    else:
        r = groups(a.run)
    json.dump(r, sys.stdout, indent=1, default=str)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
