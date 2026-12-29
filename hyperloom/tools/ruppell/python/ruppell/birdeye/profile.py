# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""profile.json: a report's facts in one file, for a host's gate, its map generator and its agents.

`ruppell birdeye` writes it beside REPORT.md and birdeye.json. A host took these facts by parsing the report's
prose, by typing numbers in, or by running SQL again over tables that held them: here each is a key, written
by code from a table or a key that exists.

- Every number comes from a sheet of the report, read by column name (``COLUMNS``; a test holds each column to
  birdeye's registry), from birdeye.json's own keys, or from the run's check. ``tables`` names the CSV behind
  each part.
- Two numbers are computed here: the requests in flight over the report's steps (census.running_over, the
  census's own count), and the shares by key summed over the step kinds.
- A part that does not apply is absent, not empty: no ``findings`` when the rules did not run, no
  ``collectives`` on one rank, no ``load`` on a source with no engine step.
- It follows the report's cut (--window, --steps, --rank, --scope) and says it (``window``, ``scope``),
  except the ``check``, which is the whole run's and says so.

docs/hosts.md has the file's keys, and ruppell.contract the stable ones.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from typing import Any, Dict, List, Optional

from ruppell import formats

log = logging.getLogger(__name__)

STEP_KIND = "step kind"
STEPS = "steps"
CATEGORY = "category"
PCT = "Percent of weighted time (%)"
CATEGORY_BY_STEP_KIND = "category_by_step_kind"

NAME = "profile.json"
#: ``kernels`` holds the TOP kernels by weighted time, and every one that is KERNEL_PCT percent or more of its
#: step kind's GPU kernel time
TOP, KERNEL_PCT = 30, 1.0

#: table -> the columns the profile takes of it, by name
COLUMNS: Dict[str, tuple] = {
    "step_coverage": (
        "rank",
        STEP_KIND,
        STEPS,
        "steps traced",
        "steps with kernels",
        "Percent of host time (%)",
        "requests_mean",
        "requests_mean (traced)",
        "rows_mean",
        "rows_mean (traced)",
    ),
    "steps": ("rank", STEP_KIND, STEPS, "period (µs)_median", "busy/period"),
    "category_by_step_kind": (STEP_KIND, CATEGORY, PCT),
    "op_by_step_kind": (STEP_KIND, "op", PCT),
    "module_by_step_kind": (STEP_KIND, "module", "pass", PCT),
    "kernel_by_step_kind": (
        STEP_KIND,
        CATEGORY,
        "name",
        "Count per step",
        "Kernel duration (µs) per step",
        "weighted time (ms)",
        "Percent of the step kind (%)",
        PCT,
    ),
    "coll_analysis": ("Collective", "Count", "Transfer (µs)_sum", "Wait (%)"),
    "category_by_rank": (
        CATEGORY,
        "ranks with it",
        "mean (ms)",
        "lowest (ms)",
        "highest (ms)",
        "spread (%)",
        "lowest rank",
        "highest rank",
    ),
}


def _num(v) -> Optional[float]:
    """A cell as a number: None for an empty cell and for one that is not a finite number."""
    if v is None or v == "" or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _int(v) -> Optional[int]:
    x = _num(v)
    return None if x is None else int(round(x))


def _name(v, none: str) -> str:
    return none if v is None or str(v) == "" else str(v)


def _rows(res: dict, table: str) -> List[dict]:
    """A sheet's rows as dicts of the columns the profile takes (COLUMNS); none for a sheet not written."""
    sheet = res["sheets"].get(table)
    if sheet is None:
        return []
    at = [sheet.col(c) for c in COLUMNS[table]]
    return [{c: r[i] for c, i in zip(COLUMNS[table], at)} for r in sheet.rows]


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


def recorded(info: dict, s: dict, context: Optional[dict] = None) -> dict:
    """How the run was recorded, from what the launch wrote (run.json, as the source's ``build``), what the
    report's rank recorded in its context, and what the report counted: the recording commit, the mode, the
    platform and its versions, whether the platform is one ruppell has been run on, the counters' switches,
    the detail rule the rank's adapter applied (``detail_rule``, as the adapter records it: which steps had
    their kernels recorded; absent for a run recorded before the key, and for a process with no adapter), and
    whether kernels were recorded for a sample of the steps, with the steps recorded and traced."""
    b = info.get("build") or {}
    sup = b.get("supported")
    return _clean(
        {
            "commit": b.get("commit"),
            "mode": b.get("mode"),
            "platform": b.get("platform") or info.get("platform"),
            "versions": b.get("versions"),
            "supported": sup.get("supported") if isinstance(sup, dict) else sup,
            "counters": b.get("counters") or None,
            "profiler": info.get("profiler"),
            "detail_rule": (context or {}).get("detail_rule"),
            "detail_sampled": s.get("detail_sampled"),
            "steps_recorded": s.get("steps_recorded"),
            "steps_traced": s.get("steps_traced"),
            "step_kinds_never_traced": s.get("step_kinds_never_traced") or None,
        }
    )


def window(info: dict) -> dict:
    """The report's cut: ``cut`` false for a report of every step; else the first and last step id, and for a
    cut by time (--window) the window as resolved, in seconds after the first engine step, and the steps that
    start in it."""
    w = info.get("time_window")
    if w:
        return _clean(
            {
                "cut": True,
                "by": "window",
                "from_first_step_s": w.get("from_first_step_s"),
                "steps": w.get("steps"),
                "steps_in_window": w.get("steps_in_window"),
            }
        )
    if info.get("steps_cut"):
        return {"cut": True, "by": STEPS, "steps": list(info["steps_cut"])}
    return {"cut": False}


def steps(res: dict, rank: str) -> Optional[dict]:
    """Each step kind of the report's rank, over every step the report covers, traced or not (step_coverage):
    the steps recorded, traced and with kernels, the kind's share of the host's time in engine steps, and the
    mean requests and rows of every step beside the traced ones'."""
    by = {}
    for r in _rows(res, "step_coverage"):
        if r["rank"] != rank:
            continue
        by[str(r["step kind"])] = _clean(
            {
                "recorded": _int(r["steps"]),
                "traced": _int(r["steps traced"]),
                "with_kernels": _int(r["steps with kernels"]),
                "host_time_pct": _num(r["Percent of host time (%)"]),
                "requests_mean": _num(r["requests_mean"]),
                "requests_mean_traced": _num(r["requests_mean (traced)"]),
                "rows_mean": _num(r["rows_mean"]),
                "rows_mean_traced": _num(r["rows_mean (traced)"]),
            }
        )
    return {"rank": rank, "by_kind": by} if by else None


def traced_steps(res: dict, rank: str) -> Optional[dict]:
    """Each step kind's traced steps in the report's cut, of its rank: how many, their median period, and the
    share of it the GPU was busy."""
    by = {}
    for r in _rows(res, STEPS):
        if r["rank"] != rank:
            continue
        busy = _num(r["busy/period"])
        by[str(r["step kind"])] = _clean(
            {
                "steps": _int(r["steps"]),
                "period_us_median": _num(r["period (µs)_median"]),
                "busy_pct": None if busy is None else 100.0 * busy,
            }
        )
    return {"rank": rank, "by_kind": by} if by else None


def load(info: dict, s: dict, con=None, cat: str = "d", check_file: Optional[dict] = None) -> Optional[dict]:
    """The requests in flight over the report's steps, of its rank, as the census counts them: a step's count
    holds until the next engine step begins (census.running_over). ``running_requests_time_weighted`` is the
    count the scheduler ran; ``requests_held_time_weighted`` the requests it held, where every step recorded
    it (an adapter whose scheduler holds more than it runs).

    ``check``: the load criterion's own comparison, when `ruppell check` was given the client's file: the
    client's in-flight count beside the census's over the client's phase, of this traced run. It is not a
    steady-state verdict: that takes an untraced run, and is the host's."""
    out = None
    if con is not None and info.get("format") == "ruppell":
        from ruppell import census, db

        cut = (info.get("time_window") or {}).get("steps") or info.get("steps_cut")
        got = census.running_over(db.rank_load(con, cat, int(s["rank_index"])), *(cut or (None, None)))
        if got:
            out = _clean(
                {
                    "of": "the report's steps, of its rank: a step's count holds until the next engine step begins",
                    "running_requests_time_weighted": got["running"],
                    "requests_held_time_weighted": got["held"],
                    "steps": got["steps"],
                    "seconds": got["seconds"],
                }
            )
    crit = next((v for v in ((check_file or {}).get("criteria") or {}).values() if v.get("id") == "load"), None)
    if crit and isinstance(crit.get("value"), dict):
        v = crit["value"]
        out = out or {}
        out["check"] = _clean(
            {
                "of": "the client's profiling phase, of this traced run (the check's load criterion)",
                "client_in_flight": v.get("aiperf"),
                "census": v.get("census"),
                "ratio": v.get("ratio"),
                "bound": v.get("bound"),
                "pass": crit.get("pass"),
            }
        )
    return out


def _by(res: dict, table: str, key) -> Optional[dict]:
    """A table by step kind as one map: each key's percent of weighted time, summed over the step kinds, the
    largest first. The shape a map generator takes."""
    d: Dict[str, float] = {}
    for r in _rows(res, table):
        p = _num(r[PCT])
        if p is not None:
            k = key(r)
            d[k] = d.get(k, 0.0) + p
    if not d:
        return None
    return {"unit": "percent", "shares": dict(sorted(d.items(), key=lambda kv: (-kv[1], kv[0])))}


def shares(res: dict, rank: str) -> Optional[dict]:
    """GPU kernel time of the report's rank, each step kind weighted to every step it stands for, in percent:
    by step kind, and by category, op and module, each summed over the step kinds, so each map sums to 100
    (less what a table leaves out). ``by_op`` is the one a map generator takes: an op's name says what it is;
    a category's or a wrapper module's may not."""
    kinds = _by(res, CATEGORY_BY_STEP_KIND, lambda r: str(r["step kind"]))
    if kinds is None:
        return None

    def module(r):
        m = _name(r["module"], "(no module)")
        return m if str(r["pass"] or "forward") == "forward" else f"{m} ({r['pass']})"

    return _clean(
        {
            "of": "GPU kernel time, each step kind weighted to every step it stands for; a map sums to 100 over every step kind",
            "unit": "percent",
            "rank": rank,
            "by_step_kind": kinds["shares"],
            "by_category": _by(res, CATEGORY_BY_STEP_KIND, lambda r: _name(r["category"], "(no category)")),
            "by_op": _by(res, "op_by_step_kind", lambda r: _name(r["op"], "(no op)")),
            "by_module": _by(res, "module_by_step_kind", module),
        }
    )


def kernels(res: dict) -> Optional[List[dict]]:
    """The kernels a plan starts from, by step kind: the TOP by weighted time, and every one that is
    KERNEL_PCT percent or more of its step kind; the largest first."""
    sheet = res["sheets"].get("kernel_by_step_kind")
    rows = _rows(res, "kernel_by_step_kind")
    if not rows:
        return None
    op = sheet.col("op") if "op" in sheet.columns else None  # the op most of the kernel's time runs under
    out = []
    for r, raw in zip(rows, sheet.rows):
        out.append(
            _clean(
                {
                    "kernel": str(r["name"]),
                    "category": _name(r["category"], "(no category)"),
                    "step_kind": str(r["step kind"]),
                    "weighted_ms": _num(r["weighted time (ms)"]),
                    "pct": _num(r[PCT]),
                    "pct_of_step_kind": _num(r["Percent of the step kind (%)"]),
                    "calls_per_step": _num(r["Count per step"]),
                    "us_per_step": _num(r["Kernel duration (µs) per step"]),
                    "op": None if op is None or raw[op] in (None, "") else str(raw[op]),
                }
            )
        )
    out.sort(key=lambda k: (-(k.get("weighted_ms") or 0.0), k["step_kind"], k["kernel"]))
    return [k for i, k in enumerate(out) if i < TOP or (k.get("pct_of_step_kind") or 0.0) >= KERNEL_PCT]


def collectives(res: dict) -> Optional[List[dict]]:
    """Each collective aligned across the ranks: how many, the time in transfer, and the share waiting."""
    out = [
        _clean(
            {
                "collective": str(r["Collective"]),
                "count": _int(r["Count"]),
                "transfer_us_sum": _num(r["Transfer (µs)_sum"]),
                "wait_pct": _num(r["Wait (%)"]),
            }
        )
        for r in _rows(res, "coll_analysis")
    ]
    return out or None


def timeline(s: dict, rank: str) -> Optional[dict]:
    """The GPU's time over the report's engine steps, of its rank: busy, idle, and in communication or copies
    not under computation, in percent of it."""
    t = s.get("engine_steps_timeline") or {}
    total = _num(t.get("total_time"))
    if not total or total <= 0:
        return None

    def pct(k):
        x = _num(t.get(k))
        return None if x is None else 100.0 * x / total

    return _clean(
        {
            "rank": rank,
            "steps": _int(t.get("steps")),
            "total_ms": total / 1e6,
            "busy_pct": pct("busy_time"),
            "idle_pct": pct("idle_time"),
            "exposed_comm_pct": pct("exposed_comm_time"),
            "exposed_memcpy_pct": pct("exposed_memcpy_time"),
        }
    )


def ranks_spread(res: dict) -> Optional[dict]:
    """By category, how the ranks differ: the mean, the lowest and the highest rank's time, and the spread."""
    out = {}
    for r in _rows(res, "category_by_rank"):
        out[_name(r["category"], "(no category)")] = _clean(
            {
                "ranks": _int(r["ranks with it"]),
                "mean_ms": _num(r["mean (ms)"]),
                "lowest_ms": _num(r["lowest (ms)"]),
                "highest_ms": _num(r["highest (ms)"]),
                "spread_pct": _num(r["spread (%)"]),
                "lowest_rank": _name(r["lowest rank"], ""),
                "highest_rank": _name(r["highest rank"], ""),
            }
        )
    return out or None


def attribution(info: dict, rank: str, check_file: Optional[dict] = None) -> Optional[dict]:
    """How much of the rank's work GPU time is attributed to a scope, and, when the check has them, the decode
    coverage and granularity criteria's values."""
    cov = next(
        (
            c
            for c in info.get("coverage") or []
            if str(c.get("process", "")) in (rank,) or str(c.get("process", "")).startswith(rank + " (")
        ),
        None,
    )
    out = {"attributed_share": _num(cov.get("attributed_share"))} if cov else {}
    for v in ((check_file or {}).get("criteria") or {}).values():
        if v.get("id") in ("decode_coverage", "decode_granularity") and v.get("value") is not None:
            out[v["id"]] = {"value": v["value"], "pass": v.get("pass")}
    return _clean(out) or None


def findings(res: dict) -> Optional[List[dict]]:
    """Each rule that ran, by its id: whether it fired, and why it was skipped when it was (neither fired nor
    passed). None when the rules did not run: that is not "no rule fired"."""
    rules = res.get("rules")
    if not rules:
        return None
    return [_clean({"id": r["id"], "fired": bool(r["fired"]), "skipped": r.get("skipped")}) for r in rules["rules"]]


#: part -> the tables behind it
TABLES = {
    "steps": ("step_coverage",),
    "traced_steps": (STEPS,),
    "shares": (CATEGORY_BY_STEP_KIND, "op_by_step_kind", "module_by_step_kind"),
    "kernels": ("kernel_by_step_kind",),
    "collectives": ("coll_analysis",),
    "ranks_spread": ("category_by_rank",),
}


def build(info: dict, res: dict, con=None, cat: str = "d") -> dict:
    """The profile of a report: ``info`` the source's, ``res`` the analysis (its sheets, summary, rules and
    carried check), ``con`` the source's open database (catalog ``cat``), for the load."""
    from ruppell.birdeye.report import limitations

    s = res["summary"]
    rank = s["rank"]
    src = str(info.get("source") or "")
    check_file = None
    if (res.get("check") or {}).get("from") == "check.json" and os.path.isdir(src):
        try:
            with open(os.path.join(src, "check.json"), encoding="utf-8") as f:
                check_file = json.load(f)
        except (OSError, ValueError):
            check_file = None
    context = {}
    if con is not None and info.get("format") == "ruppell":
        from ruppell import db

        context = db.rank_context(con, cat, int(s["rank_index"]))
    parts: Dict[str, Any] = {
        "recorded": recorded(info, s, context) or None,
        "check": res.get("check"),
        "window": window(info),
        # a report cut to the kernels under some scopes (--scope): every share below is then of those kernels,
        # not of the run, and the rules did not run
        "scope": info.get("scope_cut") or None,
        "steps": steps(res, rank),
        "traced_steps": traced_steps(res, rank),
        "load": load(info, s, con, cat, check_file),
        "shares": shares(res, rank),
        "kernels": kernels(res),
        "collectives": collectives(res),
        "timeline": timeline(s, rank),
        "ranks_spread": ranks_spread(res),
        "attribution": attribution(info, rank, check_file),
        "tracing_cost": s.get("traced_step_cost") or None,
        "findings": findings(res),
        "limitations": [_clean({"id": x.get("id"), "applies_to": x.get("applies_to")}) for x in limitations(info, res)]
        or None,
    }
    out = {
        formats.KEY: formats.of(NAME),
        "source": info.get("source"),
        "format": info.get("format"),
        "rank": rank,
        "ranks": list(s["ranks"]),
        **_clean(parts),
    }
    out["tables"] = {p: [f"{t}.csv" for t in ts if t in res["sheets"]] for p, ts in TABLES.items() if p in out}
    return out


def write(out_dir: str, info: dict, res: dict, con=None, cat: str = "d") -> str:
    """Write OUT/profile.json and return its path. A fault in building it is not the report's: the file then
    holds the error, a line on stderr says so, and the report stands."""
    path = os.path.join(out_dir, NAME)
    try:
        doc = build(info, res, con, cat)
    except Exception as e:  # the report is written; its profile must not take it away
        log.debug("the profile could not be made", exc_info=True)
        doc = {formats.KEY: formats.of(NAME), "source": info.get("source"), "error": f"{type(e).__name__}: {e}"}
        print(
            f"ruppell birdeye: [WARNING] {NAME} could not be made ({doc['error']}); the report is written. "
            f"Please report this.",
            file=sys.stderr,
        )
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, default=str)
    return path
