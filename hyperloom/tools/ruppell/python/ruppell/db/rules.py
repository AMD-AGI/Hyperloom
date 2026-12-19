# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Rules over a source's database: each rule is SQL over the
source's tables with a threshold, and when it fires it says where, how much, and what to look at next.

    python -m ruppell rules SRC [--steps A:B] [--rule id,...] [--set NAME=VALUE] [--out-format md|json] [--json FILE]
    from ruppell.db.rules import run; res = run(SRC)

A rule that needs a table the source lacks (the API calls of a ruppell run's database, schema 2) is
skipped with the reason. Thresholds are the defaults below (``THRESHOLDS``), overridable by name. The viewer's
findings read the three they share from here (``gap_ms``, ``block_ms``, ``short_us``: ruppell.view.index).

Serving, per rank, is the span of its engine steps (``engine_steps``; the whole rank when it has none):
a ruppell run's named steps (load_model, profile_run, capture_model, warmup) are startup. The launching
thread of a rank is its thread with the most API calls; calls on other threads (vLLM's output thread
waiting on an event) do not hold the launches, and are reported apart.

| rule | fires when | from |
| --- | --- | --- |
| idle_steps | engine steps whose GPU is busy less than ``idle_busy`` of their period hold ``idle_share`` of step time | the steps' busy time (birdeye's step unions) |
| gpu_gaps | the GPU of a rank sits idle ``gap_ms`` or longer inside an engine step (any gap, without steps); with each, the longest call of the launching thread during it. Gaps between steps, before the first and after the last are reported, not fired on. On a run recorded with detail sampling, the time kernel records were off is not a gap: it is reported apart | activities; API calls; every recorded step |
| sync_calls | synchronizing API calls (device, stream, event synchronize; synchronous copies and sets) on the launching thread leave the GPU idle for ``sync_share`` of serving: a call counts for the time nothing ran on the GPU while the thread was in it | API calls; activities |
| host_blocks | an API call on the launching thread while serving leaves the GPU idle ``block_ms`` or longer | API calls; activities |

A call that waits while the GPU works (a server's synchronize at the end of each step) is the step's own
wait: sync_calls and host_blocks report its time and do not fire on it.
| short_kernels | in some kind of engine step (prefill, decode) that holds ``short_of_rank`` of a rank's kernel time in engine steps, kernels under ``short_us`` are ``short_count`` of the kind's kernels and ``short_time`` of their time; a source with no engine step is judged whole | activities; the engine's steps |
| exposed_comm | communication not under computation is ``comm_share`` of the window | birdeye's GPU timeline |
| collective_wait | in some kind of engine step that holds ``wait_of_aligned`` of the aligned collective time in engine steps, collectives aligned across ranks wait ``wait_share`` of their time (untrusted when traced); each finding counts the launches that waited ``wait_ms`` on some rank; collectives outside the engine's steps are reported, not judged; a source with no engine step is judged whole | birdeye's collective alignment; the engine's steps |
| rank_skew | in some kind of engine step that holds ``skew_of_engine`` of the engine steps' kernel time without collectives, the steps whose ranks' kernel time (collectives left out) differs by ``skew`` of their mean are ``skew_steps`` of the kind's steps; skipped where a step is not the same work on every rank | activities; the engine's steps; the run's merge |
| small_gemm | GEMMs of ``small_m`` rows or fewer hold ``small_gemm_time`` of a rank's kernel time, collectives left out; skipped when the GEMM sheet is not made (no op shapes) | birdeye's GEMM sheet |
| unattributed | activity time with no op is ``noop_share`` of it | activities |
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from ruppell.db.rules_ctx import Ctx2, engine_steps
from ruppell.refusal import Refusal

NS_PER_MS = 1e6
NS_PER_US = 1000
MS_DECIMALS = 3  # a finding's time in ms is kept to the microsecond
DECIMALS = 4  # and its shares and ratios to four decimals
ALL_RANKS = "all"  # the rank of a finding that is of every rank together
# the two levels most of the default shares stand at; a threshold is still set by its own name
SMALL_SHARE = 0.05
LARGE_SHARE = 0.2
THRESHOLDS = {
    "idle_busy": 0.5,
    "idle_share": SMALL_SHARE,
    "gap_ms": 5.0,
    "sync_share": 0.01,
    "block_ms": 50.0,
    "short_us": 10.0,
    "short_count": 0.5,
    "short_time": LARGE_SHARE,
    "short_of_rank": SMALL_SHARE,
    "comm_share": SMALL_SHARE,
    "wait_share": LARGE_SHARE,
    "wait_of_aligned": SMALL_SHARE,
    "wait_ms": 1.0,
    "skew": LARGE_SHARE,
    "skew_steps": SMALL_SHARE,
    "skew_of_engine": SMALL_SHARE,
    "small_m": 16,
    "small_gemm_time": SMALL_SHARE,
    "noop_share": 0.1,
    "top": 5,
}
SYNC_CALL = re.compile(r"synchronize|^hip(memcpy|memset)(?!.*async)", re.IGNORECASE)


def _ms(ns) -> float:
    return round(float(ns) / NS_PER_MS, MS_DECIMALS)


def _steps_of(kind) -> str:
    """A kind's steps, in words. The steps of a source that names no kind (another profiler's steps) are of
    kind "step": plain "steps"."""
    return "steps" if kind in ("", "step") else f"{kind} steps"


def _idle_steps(c: Ctx2) -> dict:
    from ruppell.birdeye.analyses import UNION_ALL, _register_steps, step_unions

    s, th = c.s, c.th
    st = s.steps
    if not len(st["step"]):
        return {"skipped": "the source has no steps"}
    _register_steps(c.ctx)
    busy = step_unions(c.ctx)[:, UNION_ALL]
    period = (st["end"] - st["start"]).astype(np.int64)
    kinds = [s.step_kinds[k] for k in st["kind"].tolist()]
    ok = engine_steps(s) & (period > 0)
    frac = np.where(period > 0, busy / np.maximum(period, 1), 1.0)
    low = ok & (frac < th["idle_busy"])
    findings = []
    fired = False
    for r in sorted(set(st["rank"][ok].tolist())):
        m = ok & (st["rank"] == r)
        lm = low & (st["rank"] == r)
        tot = int(period[m].sum())
        idle = int((period[lm] - busy[lm]).sum())
        share = idle / tot if tot else 0.0
        worst = np.nonzero(lm)[0][np.argsort(-(period[lm] - busy[lm]), kind="stable")[: th["top"]]]
        findings.append(
            {
                "rank": c.label(r),
                "value": round(share, DECIMALS),
                "unit": "of step time idle in low-busy steps",
                "detail": f"{int(lm.sum())} of {int(m.sum())} steps busy under {th['idle_busy']:.0%}; worst: "
                + ", ".join(
                    f"step {int(st['step'][i])} ({kinds[i]}, {_ms(period[i])} ms, busy {frac[i]:.0%})" for i in worst
                ),
            }
        )
        fired |= share >= th["idle_share"]
    return {
        "fired": fired,
        "findings": findings,
        "advice": "The GPU waits on the host in these steps. Look at what the host did in them: their API "
        'calls (`ruppell sql RUN --steps A:B -e "SELECT name, sum(dur_ns) FROM api GROUP BY name"`), '
        "the CPU op tree (RUPPELL_CPU_OPS=1), the scheduler's step fields.",
    }


def _gap_rows(c: Ctx2, gap: int) -> list:
    """The gaps of ``gap`` ns or more on each rank's GPU (``_gaps``), each with its time inside engine steps and
    the step that holds most of it, and its time before the first step and after the last."""
    s = c.s
    # On a run recorded with detail sampling, nothing is recorded while kernel records are off: that time is
    # not a gap. Each such interval (_rec_off) stands in the list as if the GPU were busy through it, so a gap
    # ends where the records went off and the next begins where they came back.
    s.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _gaps AS SELECT rank, pe AS gs, st AS ge FROM (
            SELECT rank, start_ns AS st, max(end_ns) OVER (PARTITION BY rank ORDER BY start_ns, end_ns
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS pe
            FROM (SELECT rank, start_ns, end_ns FROM activities
                  UNION ALL SELECT rank, lo, hi FROM _rec_off))
        WHERE st - pe >= {gap}""")
    # each gap's time inside engine steps (and the step holding most of it), before the first and after the last
    return s.q("""
        SELECT g.rank, g.gs, g.ge, least(coalesce(sum(e.o), 0), g.ge - g.gs)::BIGINT, arg_max(e.step, e.o),
               arg_max(e.kind, e.o), greatest(least(g.ge, v.lo) - g.gs, 0)::BIGINT,
               greatest(g.ge - greatest(g.gs, v.hi), 0)::BIGINT
        FROM _gaps g JOIN _serve v ON v.rank = g.rank
        LEFT JOIN (SELECT g2.rank, g2.gs, e.step, e.kind, least(g2.ge, e.s1) - greatest(g2.gs, e.s0) AS o
                   FROM _gaps g2 JOIN _eng e ON e.rank = g2.rank AND e.s0 < g2.ge AND e.s1 > g2.gs) e
               ON e.rank = g.rank AND e.gs = g.gs
        GROUP BY g.rank, g.gs, g.ge, v.lo, v.hi""")


def _gap_hosts(c: Ctx2, tops: dict) -> Dict[tuple, tuple]:
    """What the launching thread did in each of the largest gaps: its longest API call there, and the part of
    the gap its calls cover. Empty for a source with no API calls."""
    from ruppell.birdeye.analyses import union_sql

    s = c.s
    host: Dict[tuple, tuple] = {}
    if c.api and any(tops.values()):
        t = [(r, x[2], x[3]) for r, v in tops.items() for x in v]
        s.register(
            "_gtop",
            {
                "rank": np.array([x[0] for x in t], np.int64),
                "gs": np.array([x[1] for x in t], np.int64),
                "ge": np.array([x[2] for x in t], np.int64),
            },
        )
        # the launching thread's calls during each gap, clipped to it: their union, and the longest
        s.con.execute("""CREATE OR REPLACE TEMP VIEW _gx AS SELECT g.rank, g.gs, g.ge, x.name, x.d,
                         greatest(x.start_ns, g.gs) AS s, least(x.end_ns, g.ge) AS e FROM _gtop g
                         JOIN _launch l ON l.rank = g.rank
                         JOIN _api x ON x.rank = g.rank AND x.thread = l.thread AND x.start_ns < g.ge AND x.end_ns > g.gs""")
        cover = {(int(r), int(gs), int(ge)): int(u) for r, gs, ge, u in s.q(union_sql("_gx", "rank, gs, ge"))}
        for r, gs, ge, name, d in s.q("SELECT rank, gs, ge, arg_max(name, d), max(d) FROM _gx GROUP BY rank, gs, ge"):
            k = (int(r), int(gs), int(ge))
            host[k] = (name, int(d), cover.get(k, 0) / max(k[2] - k[1], 1))
    return host


def _gap_details(c: Ctx2, r: int, tops: dict, host: dict) -> list:
    """A line a largest gap of rank ``r``: its time, its step, and what the launching thread did in it."""
    det = []
    for x in tops[r]:
        h = host.get((r, x[2], x[3]))
        det.append(
            f"{_ms(x[0] if c.has_eng else x[1])} ms"
            + (f" in step {x[4]} ({x[5]})" if c.has_eng else "")
            + (
                f", the launching thread in API calls {h[2]:.1%} of it, longest {h[0]} ({_ms(h[1])} ms)"
                if h
                else (", the launching thread in no API call" if c.api else "")
            )
        )
    return det


def _gap_finding(c: Ctx2, r: int, v: list, det: list) -> tuple:
    """Rank ``r``'s finding from its gaps ``v``, and whether it fires the rule."""
    th, off_ns = c.th, c.off_ns
    gap = int(th["gap_ms"] * NS_PER_MS)
    findings, fired = [], False
    ins = sum(x[0] for x in v)
    before = sum(x[6] for x in v)
    after = sum(x[7] for x in v)
    between = sum(x[1] for x in v) - ins - before - after
    if c.has_eng:
        n_in = sum(1 for x in v if x[0] >= gap)
        fired |= n_in > 0
        findings.append(
            {
                "rank": c.label(r),
                "value": _ms(ins),
                "unit": "ms of GPU idle inside steps",
                "ns": {
                    "inside": ins,
                    "between": between,
                    "before": before,
                    "after": after,
                    "records_off": off_ns.get(r, 0),
                },
                "detail": f"{n_in} gaps of {th['gap_ms']:g} ms or more inside steps; between steps "
                f"{_ms(between)} ms, before the first step {_ms(before)} ms, after the last "
                f"{_ms(after)} ms ({len(v)} gaps in all)"
                + (
                    f"; kernel records were off for {_ms(off_ns[r])} ms (detail sampling), which is in none of these"
                    if off_ns.get(r)
                    else ""
                )
                + ("; largest inside steps: " + "; ".join(det) if det else ""),
            }
        )
    else:
        fired = True
        findings.append(
            {
                "rank": c.label(r),
                "value": _ms(sum(x[1] for x in v)),
                "unit": "ms in gaps",
                "detail": f"{len(v)} gaps of {th['gap_ms']:g} ms or more; largest: " + "; ".join(det),
            }
        )
    return findings[0], fired


def _gpu_gaps(c: Ctx2) -> dict:
    th = c.th
    gap = int(th["gap_ms"] * NS_PER_MS)
    rows = _gap_rows(c, gap)
    if not rows:
        return {"fired": False, "findings": [], "advice": ""}
    by: Dict[int, list] = {}
    for r, gs, ge, ins, step, kind, before, after in rows:
        by.setdefault(int(r), []).append(
            (int(ins), int(ge - gs), int(gs), int(ge), step, kind, int(before), int(after))
        )
    key = (lambda x: (x[0], x[1])) if c.has_eng else (lambda x: (x[1], 0))
    tops = {
        r: [x for x in sorted(v, key=key, reverse=True) if x[0] or not c.has_eng][: th["top"]] for r, v in by.items()
    }
    host = _gap_hosts(c, tops)
    findings = []
    fired = False
    for r, v in sorted(by.items()):
        finding, hit = _gap_finding(c, r, v, _gap_details(c, r, tops, host))
        findings.append(finding)
        fired |= hit
    return {
        "fired": fired,
        "findings": findings,
        "advice": "Inside a step, nothing ran on the GPU for these gaps: it waited on the host. A gap with the "
        "launching thread inside one API call is that call (a synchronize, a copy, an allocation); "
        "with no call, it is host work outside the runtime (Python, the scheduler, sampling). Gaps "
        "between steps are the engine loop, or no work: a trace-paced benchmark leaves the server "
        "idle between requests.",
    }


def _sync_idle(c: Ctx2) -> dict:
    """{(rank, call): (the GPU's idle time in the launching thread's sync calls of that name while serving, the
    longest of one call)}."""
    s = c.s
    # the launching thread's sync calls while serving: the part of each during which nothing ran on the GPU.
    # A server that waits for each step with one synchronize spends most of serving in that call, with the
    # GPU at work on the step's own kernels: a wait, not a block
    return {
        (int(r), n): (int(t), int(mx))
        for r, n, t, mx in s.q(
            "SELECT rank, name, sum(idle)::BIGINT, max(idle) FROM ("
            + c.with_idle(
                "SELECT x.rank, x.start_ns, x.end_ns, x.d, x.name FROM _api x "
                "JOIN _sync y ON y.rank = x.rank AND y.op = x.op "
                "JOIN _launch l ON l.rank = x.rank AND l.thread = x.thread "
                "JOIN _serve v ON v.rank = x.rank AND x.start_ns BETWEEN v.lo AND v.hi"
            )
            + ") GROUP BY rank, name"
        )
    }


def _sync_finding(c: Ctx2, r: int, g: dict, idle: dict) -> tuple:
    """Rank ``r``'s finding from its sync calls ``g`` ({(on the launching thread, while serving): calls}), and
    whether it fires the rule."""
    th = c.th
    findings, fired = [], False
    lo, hi = c.serve[r]
    serving = (hi - lo) - c.serve_off.get(r, 0)  # a sampled run: the serving time its kernel records cover
    v = sorted(((*idle.get((r, n), (0, 0)), n, k, t) for t, n, k, _ in g.get((True, True), [])), reverse=True)
    in_calls, gpu_idle = sum(x[4] for x in v), sum(x[0] for x in v)
    share = gpu_idle / serving if serving > 0 else 0.0
    other = sum(x[0] for x in g.get((False, True), []))
    out = sum(x[0] for k, w in g.items() if not k[1] for x in w)
    findings.append(
        {
            "rank": c.label(r),
            "value": round(share, DECIMALS),
            "unit": "of serving time with the launching thread in a sync call and the GPU idle",
            "ns": {"in_sync_calls": in_calls, "gpu_idle_in_sync_calls": gpu_idle, "serving": serving},
            "detail": (
                "; ".join(
                    f"{n}: {k:,} calls, {_ms(t)} ms, the GPU idle {_ms(i)} ms of it (longest {_ms(mi)} ms in one call)"
                    for i, mi, n, k, t in v[: th["top"]]
                )
                or "none"
            )
            + f" (launching thread {c.launch[r]}); in sync calls in all {_ms(in_calls)} ms"
            + (f", {in_calls / (hi - lo):.1%} of the serving span" if hi > lo else "")
            + (
                f"; kernel records were off for {_ms(c.serve_off[r])} ms of serving (detail sampling), "
                f"where nothing is counted"
                if c.serve_off.get(r)
                else ""
            )
            + f"; other threads while serving {_ms(other)} ms; every thread outside serving {_ms(out)} ms",
        }
    )
    fired |= share >= th["sync_share"]
    return findings[0], fired


def _sync_calls(c: Ctx2) -> dict:
    s = c.s
    if not c.api:
        return {"skipped": "no API calls in this source (a ruppell run's database has them, schema 2)"}
    ops = [(int(r), int(o), n) for r, o, n in s.q("SELECT rank, op, name FROM d.api_ops") if SYNC_CALL.search(n or "")]
    if not ops:
        return {"fired": False, "findings": [], "advice": ""}
    s.register(
        "_sync", {"rank": np.array([x[0] for x in ops], np.int64), "op": np.array([x[1] for x in ops], np.int64)}
    )
    rows = s.q("""SELECT x.rank, x.thread = l.thread, x.start_ns BETWEEN v.lo AND v.hi, x.name, count(*),
                         sum(x.d)::BIGINT, max(x.d) FROM _api x JOIN _sync y ON y.rank = x.rank AND y.op = x.op
                  JOIN _launch l ON l.rank = x.rank JOIN _serve v ON v.rank = x.rank GROUP BY ALL""")
    by: Dict[int, dict] = {}
    for r, main, serving, n, k, t, mx in rows:
        by.setdefault(int(r), {}).setdefault((bool(main), bool(serving)), []).append((int(t), n, int(k), int(mx)))
    idle = _sync_idle(c)
    findings = []
    fired = False
    for r, g in sorted(by.items()):
        finding, hit = _sync_finding(c, r, g, idle)
        findings.append(finding)
        fired |= hit
    return {
        "fired": fired,
        "findings": findings,
        "advice": "A sync call counts for the time nothing ran on the GPU while the launching thread was in it: "
        "the thread launches nothing, and the GPU has nothing left to do. Replace synchronous copies "
        "with async ones on a stream and synchronize once per step, or not at all. A synchronize that "
        "waits while the GPU works on kernels already launched is not counted: it is the step's own "
        "wait. Sync calls on other threads (an output thread) do not hold the launches.",
    }


def _host_blocks(c: Ctx2) -> dict:
    s, th = c.s, c.th
    if not c.api:
        return {"skipped": "no API calls in this source (a ruppell run's database has them, schema 2)"}
    block = int(th["block_ms"] * NS_PER_MS)
    # the calls of block_ms or more, each with the part of it during which nothing ran on its rank's GPU
    rows = s.q(
        "SELECT rank, main, serving, name, d, idle FROM ("
        + c.with_idle(
            f"SELECT x.rank, x.start_ns, x.end_ns, x.d, x.name, x.thread = l.thread AS main, "
            f"x.start_ns BETWEEN v.lo AND v.hi AS serving FROM _api x JOIN _launch l ON l.rank = x.rank "
            f"JOIN _serve v ON v.rank = x.rank WHERE x.d >= {block}"
        )
        + ")"
    )
    if not rows:
        return {"fired": False, "findings": [], "advice": ""}
    by: Dict[int, dict] = {}
    for r, main, serving, n, d, idle in rows:
        cls = "main" if main and serving else ("other" if serving else "out")
        by.setdefault(int(r), {}).setdefault(cls, []).append((int(idle) if cls == "main" else int(d), int(d), n))
    findings = []
    for r, g in sorted(by.items()):
        mine = sorted(g.get("main", []), reverse=True)
        # a block: the launching thread held this long with nothing on the GPU. A call as long with the GPU at
        # work is a wait for that work (a synchronize at a step's end), reported apart
        v = [x for x in mine if x[0] >= block]
        waits = sorted((x[1:] for x in mine if x[0] < block), reverse=True)
        rest = [
            f"{w} {len(g[k])} calls, longest {max(g[k])[2]} {_ms(max(g[k])[1])} ms"
            for k, w in (("other", "other threads while serving:"), ("out", "outside serving (startup, shutdown):"))
            if g.get(k)
        ]
        if waits:
            rest.insert(
                0,
                f"{len(waits)} more calls of {th['block_ms']:g} ms or more with the GPU at work"
                + (" or its kernel records off" if c.off_ns.get(r) else "")
                + f" (a wait, not a block), longest {waits[0][1]} {_ms(waits[0][0])} ms",
            )
        findings.append(
            {
                "rank": c.label(r),
                "value": len(v),
                "unit": f"calls on the launching thread while serving that left the GPU idle "
                f"{th['block_ms']:g} ms or more",
                "detail": "; ".join(
                    [f"{n} {_ms(d)} ms, the GPU idle {_ms(i)} ms of it" for i, d, n in v[: th["top"]]] + rest
                ),
            }
        )
    return {
        "fired": any(f["value"] for f in findings),
        "findings": findings,
        "advice": "One runtime call held the launching thread this long while serving with nothing running on "
        "the GPU: an allocation, a graph capture, a wait on something other than GPU work, or a module "
        "load. Module loads (hipModuleLoad*) "
        "while serving are kernels compiled or loaded on first use (a JIT compile, lazy loading): warm "
        "those shapes up before serving. A call as long with the GPU at work is a wait for that work.",
    }


def short_kind(count_share: float, time_share: float, of_rank: float = 1.0, th: Optional[dict] = None) -> bool:
    """Whether short kernels stand out in a kind of step: they are ``short_count`` of its kernels and
    ``short_time`` of their time, and the kind holds ``short_of_rank`` of the rank's kernel time in engine
    steps (``of_rank``). The last keeps a kind that is next to nothing (one traced step of a rare kind) from
    firing a rule whose verdict a host reads without the finding. The rule's test, and the viewer's
    finding's (ruppell.view.index)."""
    th = th or THRESHOLDS
    return count_share >= th["short_count"] and time_share >= th["short_time"] and of_rank >= th["short_of_rank"]


def _short_kernels(c: Ctx2) -> dict:
    """A kind of engine step at a time: a rank's kernels in its prefill steps, in its decode steps. A report's
    kernels taken whole follow what was traced: a run that traces prefill, whose kernels are long, reads as
    having few short kernels, while its decode steps are what they are on a run that traces decode alone.
    Kernels outside the engine's steps (start-up) are not judged. A source with no engine step (another
    profiler's trace) is judged whole, a rank at a time."""
    th = c.th
    short = f"a.d::DOUBLE < {th['short_us']} * 1000"
    cols = (
        f"count(*), count(*) FILTER (WHERE {short}), sum(a.d)::BIGINT, "
        f"coalesce(sum(a.d) FILTER (WHERE {short}), 0)::BIGINT, count(*) FILTER (WHERE a.launch = 2)"
    )
    if c.has_eng:
        rows = c.s.q(
            f"SELECT a.rank, g.kind, {cols} FROM a JOIN _eng g ON g.rank = a.rank AND g.step = a.step "
            f"WHERE a.kind = 0 GROUP BY a.rank, g.kind ORDER BY a.rank, 5 DESC, g.kind"
        )
    else:
        rows = [
            (r, None, *x)
            for r, *x in c.s.q(f"SELECT a.rank, {cols} FROM a WHERE a.kind = 0 GROUP BY a.rank ORDER BY a.rank")
        ]
    total: Dict[int, int] = {}
    for r, _, _, _, t, _, _ in rows:
        total[r] = total.get(r, 0) + int(t)
    findings = []
    fired = False
    for r, kind, n, ns, t, ts, graph in rows:
        if not n:
            continue
        cs, tsh = ns / n, (ts / t if t else 0.0)
        of_rank = t / total[r] if kind is not None and total[r] else 1.0  # judged whole: the rank's all
        hit = short_kind(cs, tsh, of_rank, th)
        fired |= hit
        its = "its " + _steps_of(kind)
        f = {
            "rank": c.label(r),
            "value": round(tsh, DECIMALS),
            "unit": (f"of the kernel time of {its}" if kind is not None else "of kernel time")
            + f" in kernels under {th['short_us']:g} µs",
            "detail": f"{ns:,} of {n:,} kernels ({cs:.0%}); {graph / n:.0%} of kernels replayed from graphs",
        }
        if kind is not None:
            f.update(
                {"kind": kind, "count_share": round(cs, DECIMALS), "of_rank": round(of_rank, DECIMALS), "fired": hit}
            )
            small = short_kind(cs, tsh, 1.0, th) and not hit
            f["detail"] += f"; {its[4:]} hold {of_rank:.1%} of the rank's kernel time in engine steps" + (
                ""
                if hit
                else f"; too small a part of the rank's kernel time to fire the rule (under {th['short_of_rank']:.0%})"
                if small
                else "; under the rule's shares"
            )
        findings.append(f)
    return {
        "fired": fired,
        "findings": findings,
        "advice": "Many short kernels spend their time in launch and tail overheads. Fusing them (a compiled "
        "region, a fused kernel) shortens the step; graphs remove launch cost but not the kernels' own.",
    }


def _exposed_comm(c: Ctx2) -> dict:
    from ruppell.birdeye.analyses import rank_timelines

    th = c.th
    findings, fired = [], False
    for r, tl in sorted(rank_timelines(c.ctx).items()):
        tot = tl["total_time"]
        share = tl["exposed_comm_time"] / tot if tot else 0.0
        findings.append(
            {
                "rank": c.label(r),
                "value": round(share, DECIMALS),
                "unit": "of the window in exposed communication",
                "detail": f"communication {_ms(tl['total_comm_time'])} ms, exposed {_ms(tl['exposed_comm_time'])} ms",
            }
        )
        fired |= share >= th["comm_share"]
    return {
        "fired": fired,
        "findings": findings,
        "advice": "Communication not overlapped by computation adds to the step. Overlap it (communication on "
        "its own stream, fused all-reduce and norm), or check whether one rank arrives late "
        "(collective_wait).",
    }


def wait_kind(share: float, of_aligned: float = 1.0, th: Optional[dict] = None) -> bool:
    """Whether the collectives of a kind of step wait: the wait is ``wait_share`` of the kind's aligned
    collective time, and the kind holds ``wait_of_aligned`` of the aligned collective time in engine steps
    (``of_aligned``), so a kind that is next to nothing does not fire the rule. The rule's test, and the
    viewer's finding's (ruppell.view.index)."""
    th = th or THRESHOLDS
    return share >= th["wait_share"] and of_aligned >= th["wait_of_aligned"]


def _wait_whole(sh, th: dict, advice: str) -> dict:
    """A source with no engine step, judged whole: the wait's share of its aligned collective time."""
    tr = sum(r[8] or 0 for r in sh.rows)
    wt = sum(r[9] or 0 for r in sh.rows)
    if not (tr or wt):
        return {"skipped": "no collective launch aligned across ranks"}
    share = wt / (tr + wt)
    top = sorted(sh.rows, key=lambda r: -(r[9] or 0))[: th["top"]]
    return {
        "fired": share >= th["wait_share"],
        "findings": [
            {
                "rank": ALL_RANKS,
                "value": round(share, DECIMALS),
                "unit": "of aligned collective time waiting",
                "detail": "; ".join(
                    f"{r[0][:60]}: wait {round((r[9] or 0) / 1000, MS_DECIMALS)} ms per rank, {r[10] or 0:.0f}%"
                    for r in top
                ),
            }
        ],
        "advice": advice,
    }


def _wait_kinds(c: Ctx2, wait_ns: int) -> list:
    """Each kind of step's aligned launches (``_wl``): their count, transfer and wait, their steps, and those
    that waited ``wait_ns`` or more on some rank."""
    # each aligned launch once (its step and place), with its transfer, its wait summed over the ranks and the
    # longest wait of a rank; its kind is the first rank's step's (NULL: not an engine step)
    c.s.con.execute("""
        CREATE OR REPLACE TEMP TABLE _wl AS
        WITH l AS (SELECT k.step, k.pos, any_value(k.name_id) AS name_id, max(al.transfer) AS transfer,
                          sum(al.wait) AS wait, max(al.wait) AS longest
                   FROM _al al JOIN _c k ON k.seq = al.seq GROUP BY k.step, k.pos)
        SELECT l.*, g.kind FROM l LEFT JOIN _eng g ON g.rank = 0 AND g.step = l.step""")
    return c.s.q(f"""
        SELECT kind, count(*), sum(transfer)::BIGINT, sum(wait)::BIGINT, count(DISTINCT step),
               count(*) FILTER (WHERE longest >= {wait_ns}), count(DISTINCT step) FILTER (WHERE longest >= {wait_ns})
        FROM _wl GROUP BY kind ORDER BY kind IS NULL, 3 DESC, kind""")


def _wait_tops(c: Ctx2) -> Dict[Optional[str], list]:
    """{kind: its collectives by name, the longest wait first: (name, transfer, wait)}."""
    tops: Dict[Optional[str], list] = {}
    for kind, name, tr, wt in c.s.q("""
            SELECT w.kind, n.short, sum(w.transfer)::BIGINT, sum(w.wait)::BIGINT FROM _wl w
            JOIN _sn n ON n.name_id = w.name_id GROUP BY w.kind, n.short ORDER BY 4 DESC, n.short"""):
        tops.setdefault(kind, []).append((name, tr, wt))
    return tops


def _wait_detail(kind, counts: tuple, nr: int, tops: dict, th: dict) -> str:
    """A kind's detail: its collectives that wait longest, and how many of its launches waited long."""
    n, steps, long_n, long_steps = counts
    detail = "; ".join(
        f"{name[:60]}: wait {round(w / nr / NS_PER_MS, MS_DECIMALS)} ms per rank, "
        f"{100 * (w / nr) / (t + w / nr) if (t or w) else 0:.0f}%"
        for name, t, w in tops.get(kind, [])[: th["top"]]
    )
    detail += (
        f"; {n:,} launches in {steps:,} steps, {long_n:,} of them in {long_steps:,} steps waited "
        f"{th['wait_ms']:g} ms or more on some rank"
    )
    return detail


def _collective_wait(c: Ctx2) -> dict:
    """A kind of engine step at a time, on birdeye's alignment (a launch's wait on a rank is its duration less
    the launch's shortest over the ranks). Taken whole, the share follows what was traced: a run that traces
    prefill, whose collectives are long and wait little, reads as waiting little while its decode steps wait as
    they do on a run that traces decode alone. And start-up steps, where the ranks arrive far apart once, lift
    it. So: one finding per kind of engine step, which fires when the kind's wait is ``wait_share`` of its
    aligned collective time and the kind holds ``wait_of_aligned`` of the aligned time in engine steps; the
    collectives outside the engine's steps (start-up, no step) in a finding of their own, which never fires.
    A launch's kind is its step's on the first rank; where that rank has no such engine step (its records
    stop early, or the ranks schedule their own batches), the launch is with those that are not judged.
    A source with no engine step (another profiler's trace) is judged whole, as before."""
    from ruppell.birdeye.analyses import align_collectives, coll_analysis

    if len(c.s.ranks) < 2:
        return {"skipped": "one rank: nothing to align"}
    nr = align_collectives(c.ctx)
    sh = coll_analysis(c.ctx, nr)
    if sh is None:
        return {"skipped": "no collective kernels"}
    advice = (
        "A collective that waits is a rank arriving late, not slow transfer. Find the late rank's step "
        "work (`ruppell view`, rank view). Traced runs exaggerate it (limitation collective-wait)."
    )
    th = c.th
    if not c.has_eng:
        return _wait_whole(sh, th, advice)
    wait_ns = int(th["wait_ms"] * 1_000_000)
    kinds = _wait_kinds(c, wait_ns)
    if not kinds:
        return {"skipped": "no collective launch aligned across ranks"}
    tops = _wait_tops(c)
    # a kind's aligned time is its launches' on a rank: transfer, and the wait of a rank on average
    aligned = {kind: tr + wt / nr for kind, _, tr, wt, *_ in kinds}
    engine = sum(v for k, v in aligned.items() if k is not None)
    findings = []
    fired = False
    for kind, n, tr, wt, steps, long_n, long_steps in kinds:
        share = (wt / nr) / aligned[kind] if aligned[kind] else 0.0
        detail = _wait_detail(kind, (n, steps, long_n, long_steps), nr, tops, th)
        if kind is None:
            findings.append(
                {
                    "rank": ALL_RANKS,
                    "value": round(share, DECIMALS),
                    "kind": None,
                    "fired": False,
                    "unit": "of the aligned collective time outside the engine's steps waiting (start-up, "
                    "or no step: not judged)",
                    "detail": detail,
                }
            )
            continue
        of_aligned = aligned[kind] / engine if engine else 0.0
        hit = wait_kind(share, of_aligned, th)
        fired |= hit
        its = _steps_of(kind)
        small = wait_kind(share, 1.0, th) and not hit
        findings.append(
            {
                "rank": ALL_RANKS,
                "value": round(share, DECIMALS),
                "kind": kind,
                "of_aligned": round(of_aligned, DECIMALS),
                "fired": hit,
                "unit": f"of the aligned collective time of {its} waiting",
                "detail": detail
                + f"; {its} hold {of_aligned:.1%} of the aligned collective time in engine steps"
                + (f": too small a part to fire the rule (under {th['wait_of_aligned']:.0%})" if small else ""),
            }
        )
    return {"fired": fired, "findings": findings, "advice": advice}


def own_batches(merge: Optional[dict]) -> Optional[str]:
    """Why the ranks' steps cannot be compared one with another, from the run's cross-rank merge; None when
    they can. Each rank schedules its own batch (data-parallel attention: `rank_batches` is "own"), or the
    merge check failed (the step ids or the fingerprints differ): a step id is then not the same work on every
    rank. A source with no merge record (another profiler's trace) does not say either way, and "could not
    tell" is not "the same work": its ranks are not compared. The rule `rank_skew`'s and the viewer's
    finding's (ruppell.view.index)."""
    if not merge or "merge_ok" not in merge:
        return "the source has no record that a step is the same work on every rank (a ruppell run's merge)"
    if merge.get("rank_batches") == "own":
        return "each rank schedules its own batch: a step is not the same work on every rank"
    if merge.get("merge_ok") is False:
        return "the ranks' engine steps are not the same work (the run's merge check failed)"
    return None


def skew_kind(over_share: float, of_engine: float = 1.0, th: Optional[dict] = None) -> bool:
    """Whether the ranks disagree in a kind of step: the steps whose ranks differ by ``skew`` are ``skew_steps``
    of the kind's steps, and the kind holds ``skew_of_engine`` of the engine steps' kernel time, collectives
    left out (``of_engine``). The rule's test, and the viewer's finding's."""
    th = th or THRESHOLDS
    return over_share >= th["skew_steps"] and of_engine >= th["skew_of_engine"]


def _skew_kinds(c: Ctx2, nr: int) -> list:
    """Each engine step every rank has, with its skew (``_sk``), and by kind: the steps, those at ``skew`` or
    more, the median skew, and the kernel time of both."""
    from ruppell.birdeye.analyses import COMM

    th = c.th
    c.s.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _sk AS
        WITH t AS (SELECT g.step, g.rank, g.kind,
                          coalesce(sum(a.d) FILTER (WHERE a.kind = 0 AND a.cls <> {COMM}), 0)::BIGINT AS work
                   FROM _eng g LEFT JOIN a ON a.rank = g.rank AND a.step = g.step GROUP BY g.step, g.rank, g.kind)
        SELECT step, max(CASE WHEN rank = 0 THEN kind END) AS kind, sum(work)::BIGINT AS total,
               CASE WHEN avg(work) > 0 THEN (max(work) - min(work)) / avg(work) ELSE 0 END AS skew,
               min(work) AS lo, max(work) AS hi, first(rank ORDER BY work DESC, rank) AS hi_rank
        FROM t GROUP BY step HAVING count(*) = {nr} AND max(CASE WHEN rank = 0 THEN kind END) IS NOT NULL""")
    return c.s.q(f"""
        SELECT kind, count(*), count(*) FILTER (WHERE skew >= {th["skew"]}), median(skew), sum(total)::BIGINT,
               coalesce(sum(total) FILTER (WHERE skew >= {th["skew"]}), 0)::BIGINT
        FROM _sk GROUP BY kind ORDER BY 5 DESC, kind""")


def _skew_tops(c: Ctx2) -> Dict[str, list]:
    """{kind: a line a step whose ranks differ most, up to ``top`` of them}."""
    th = c.th
    tops: Dict[str, list] = {}
    for kind, step, skew, lo, hi, hr in c.s.q(f"""
            SELECT kind, step, skew, lo, hi, hi_rank FROM (
                SELECT *, row_number() OVER (PARTITION BY kind ORDER BY skew DESC, step) AS r FROM _sk
                WHERE skew >= {th["skew"]}) WHERE r <= {int(th["top"])} ORDER BY kind, r"""):
        tops.setdefault(kind, []).append(
            f"step {step} {skew:.1%} ({_ms(lo)} to {_ms(hi)} ms, the highest on {c.label(hr)})"
        )
    return tops


def _rank_skew(c: Ctx2) -> dict:
    """The ranks of a step did different amounts of work: a step's skew is the highest rank's kernel time less
    the lowest's, over the ranks' mean, of the kernels that are not collectives. A collective that waits is
    longer on the rank that waits, so with the collectives in, this would be `collective_wait` a second time;
    without them it says a rank ran more, or slower, kernels. A kind of engine step at a time, over the steps
    every rank has; it fires when the steps at ``skew`` or more are ``skew_steps`` of a kind's steps and the
    kind holds ``skew_of_engine`` of that kernel time. Skipped where a step is not the same work on every rank
    (``own_batches``)."""
    nr = len(c.s.ranks)
    if nr < 2:
        return {"skipped": "one rank: nothing to compare"}
    why = own_batches(c.s.info.get("merge"))
    if why:
        return {"skipped": why}
    if not c.has_eng:
        return {"skipped": "no engine steps"}
    th = c.th
    kinds = _skew_kinds(c, nr)
    if not kinds:
        return {"skipped": "no engine step that every rank has"}
    tops = _skew_tops(c)
    engine = sum(int(k[4]) for k in kinds)
    findings = []
    fired = False
    for kind, n, over, med, total, over_ns in kinds:
        of_engine = total / engine if engine else 0.0
        hit = skew_kind(over / n, of_engine, th)
        fired |= hit
        its = _steps_of(kind)
        small = skew_kind(over / n, 1.0, th) and not hit
        findings.append(
            {
                "rank": ALL_RANKS,
                "kind": kind,
                "value": round(over / n, DECIMALS),
                "steps": int(n),
                "over": int(over),
                "median": round(float(med or 0.0), DECIMALS),
                "of_engine": round(of_engine, DECIMALS),
                "fired": hit,
                # the steps over the skew by their time: a kind whose small steps differ is not one
                # whose large ones do
                "over_time": round(over_ns / total, DECIMALS) if total else 0.0,
                "unit": f"of {its} have ranks whose kernel time, collectives left out, differs by "
                f"{100 * th['skew']:g}% of their mean or more",
                "detail": f"{over:,} of {n:,} steps, which hold {over_ns / total if total else 0.0:.1%} of the kind's "
                f"kernel time; the median step's ranks differ by {float(med or 0.0):.1%}"
                + (f"; the largest: {'; '.join(tops[kind])}" if tops.get(kind) else "")
                + f"; {its} hold {of_engine:.1%} of the engine steps' kernel time without collectives"
                + (f": too small a part to fire the rule (under {th['skew_of_engine']:.0%})" if small else ""),
            }
        )
    return {
        "fired": fired,
        "findings": findings,
        "advice": "The ranks of one tensor-parallel group run the same program, so their kernel time in a step "
        "should agree once the collectives are left out. Where it does not, one rank ran more or slower "
        "kernels: compare the ranks of the largest steps (`ruppell view`, rank view), and look at that "
        "rank's device (clocks, temperature, another tenant).",
    }


def small_gemms(ctx, ri: int, th: Optional[dict] = None) -> Tuple[Optional[List[dict]], int, Optional[str]]:
    """Rank ``ri``'s GEMMs of ``small_m`` rows or fewer, from birdeye's GEMM sheet as the report makes it: an
    op's calls by shape and operand types, each call's time the union of the kernels it launched (an
    ``aten::mm`` can launch two: a count of kernels would say twice the calls at half the time). Returns the
    rows (op, B, M, N, K, dtype, count, ns, mean_ns, tb_s: the data a call moves over its time), the rank's
    time with the collectives left out (ns: the durations of every kernel and copy that is not a
    collective, also those under no torch op, summed; ops_summary's total is the same activities with each
    op call's overlapping kernels counted once), and None; or (None, 0, why) when the sheet is not made (no
    op shapes recorded, no kernels). The rule `small_gemm`'s, and the viewer's finding's
    (ruppell.view.index): one definition, the table's. Birdeye's table of op calls (``_inst``) is not there
    afterwards: a reader builds it (``analyses.instances``).

    The rows are of the aten GEMM ops with input dims alone (mm, addmm, bmm, baddbmm, matmul, linear,
    _scaled_mm): a GEMM launched under no torch op is not among them, so the share reads low on a run
    where much runs outside torch ops. And the sheet is of every step the report holds, start-up steps
    included, not weighed to the steps of a kind: its share follows what was traced, as the sheet does."""
    from ruppell.birdeye.analyses import COMM, GEMM_OPS, gemm, instances

    th = th or THRESHOLDS
    s = ctx.s
    # the rank's activities that are not collectives: how many (the sheet's "no kernels"), and their time
    n_all, total = s.q(f"SELECT count(*), coalesce(sum(d), 0)::BIGINT FROM a WHERE rank = {int(ri)} AND cls <> {COMM}")[
        0
    ]
    # the op calls with a kernel under a GEMM op, each whole: the GEMM sheet's rows come out as the report
    # makes them, without the table of every call of the rank (most of the rule's time on a long run)
    instances(ctx, ri, ops=[i for i, name in enumerate(s.ops) if name in GEMM_OPS])
    sh, why = gemm(ctx, int(n_all))
    # the table held a part of the rank's calls under the name of the whole one: gone, so that a reader who
    # does not build it fails instead of reading it
    s.con.execute("DROP TABLE IF EXISTS _inst")
    if sh is None:
        return None, 0, why
    total = int(total)
    at = {
        k: sh.col(k)
        for k in (
            "name",
            "param: B",
            "param: M",
            "param: N",
            "param: K",
            "param: dtype_A_B",
            "TB/s_mean",
            "Kernel Time (µs)_sum",
            "Kernel Time (µs)_mean",
            "name_count",
        )
    }
    rows = [
        {
            "op": r[at["name"]],
            "B": int(r[at["param: B"]]),
            "M": int(r[at["param: M"]]),
            "N": int(r[at["param: N"]]),
            "K": int(r[at["param: K"]]),
            "dtype": r[at["param: dtype_A_B"]],
            "count": int(r[at["name_count"]]),
            "ns": int(round(r[at["Kernel Time (µs)_sum"]] * NS_PER_US)),
            "mean_ns": r[at["Kernel Time (µs)_mean"]] * 1000.0,
            "tb_s": r[at["TB/s_mean"]],
        }
        for r in sh.rows
        if r[at["param: M"]] <= th["small_m"]
    ]
    return rows, total, None


def _small_gemm(c: Ctx2) -> dict:
    """GEMMs of ``small_m`` rows or fewer (decode-sized batches) hold ``small_gemm_time`` of a rank's kernel
    time, collectives left out. With so few rows a GEMM does little arithmetic for each weight it reads, so
    it is bound by memory bandwidth. A rank at a time, from birdeye's GEMM sheet (``small_gemms``), so the
    rule says what the table says, of the steps the table holds (a table by kind of engine step would let
    it judge a kind at a time); skipped with the sheet's reason when it is not made."""
    th = c.th
    findings, whys = [], []
    fired = False
    for ri in range(len(c.s.ranks)):
        rows, total, why = small_gemms(c.ctx, ri, th)
        if rows is None:
            whys.append(why)
            continue
        small = sum(r["ns"] for r in rows)
        share = small / total if total else 0.0
        hit = share >= th["small_gemm_time"]
        fired |= hit
        top = sorted(rows, key=lambda r: -r["ns"])[: th["top"]]
        findings.append(
            {
                "rank": c.label(ri),
                "value": round(share, DECIMALS),
                "small_ns": small,
                "work_ns": total,
                "shapes": len(rows),
                "fired": hit,
                "unit": f"of the rank's kernel time, collectives left out, is in GEMMs of {th['small_m']:g} rows "
                f"or fewer",
                "detail": "; ".join(
                    f"{r['op']} {(str(r['B']) + '×') if r['B'] > 1 else ''}{r['M']}×{r['N']}×{r['K']}: "
                    f"{r['count']:,} calls, {_ms(r['ns'])} ms, {r['mean_ns'] / NS_PER_US:.1f} µs a call"
                    + (f", {r['tb_s']:.2f} TB/s" if r["tb_s"] else "")
                    for r in top
                )
                or "no GEMM of so few rows",
            }
        )
    if not findings:
        return {"skipped": whys[0] if whys else "no rank"}
    return {
        "fired": fired,
        "findings": findings,
        "advice": "A GEMM of a few rows is bound by how fast it reads its weights, not by arithmetic: compare each "
        "one's rate with the GPU's memory bandwidth (the GEMM table; counters, if recorded). Batching more "
        "rows a step, or a kernel made for one row, is the lever.",
    }


def _unattributed(c: Ctx2) -> dict:
    th = c.th
    findings, fired = [], False
    for r, t, tn in c.s.q(
        "SELECT rank, sum(d)::BIGINT, coalesce(sum(d) FILTER (WHERE op_id < 0), 0)::BIGINT "
        "FROM a GROUP BY rank ORDER BY rank"
    ):
        share = tn / t if t else 0.0
        top = (
            c.s.q(
                f"SELECT n.short_name, sum(a.d)::BIGINT AS t FROM a JOIN d.names n USING (name_id) "
                f"WHERE a.rank = {r} AND a.op_id < 0 GROUP BY 1 ORDER BY t DESC, 1 LIMIT 3"
            )
            if share
            else []
        )
        findings.append(
            {
                "rank": c.label(r),
                "value": round(share, DECIMALS),
                "unit": "of activity time with no op",
                "detail": "largest: " + ", ".join(f"{n} ({_ms(x)} ms)" for n, x in top) if top else "",
            }
        )
        fired |= share >= th["noop_share"]
    return {
        "fired": fired,
        "findings": findings,
        "advice": "Kernels with no op are outside every scope the adapters and hooks know. An adapter for the "
        "framework, or RUPPELL_CPU_OPS=1, attributes them.",
    }


RULES = [
    ("idle_steps", "Steps where the GPU is mostly idle", _idle_steps),
    ("gpu_gaps", "Idle gaps on the GPU", _gpu_gaps),
    ("sync_calls", "Synchronizing API calls", _sync_calls),
    ("host_blocks", "API calls that block the host", _host_blocks),
    ("short_kernels", "Short kernels", _short_kernels),
    ("exposed_comm", "Exposed communication", _exposed_comm),
    ("collective_wait", "Collectives waiting on a late rank", _collective_wait),
    ("rank_skew", "Ranks that do different amounts of work in a step", _rank_skew),
    ("small_gemm", "Small GEMMs", _small_gemm),
    ("unattributed", "GPU time with no op", _unattributed),
]


def run(src: str, fmt: str = "auto", steps: Optional[Tuple[int, int]] = None, **asked) -> dict:
    """Every rule (or ``only``) over ``src``'s database (or an open ``source``, birdeye.source's);
    thresholds override THRESHOLDS by name. ``check``: on a ruppell run, the result also carries the run's
    check (``check``; validate.run_check.carried), as `ruppell rules` asks; birdeye, which carries it in its
    own file, does not. ``only``, ``source`` and ``check`` are given by name, beside the thresholds."""
    import time

    only, source, check = asked.pop("only", None), asked.pop("source", None), asked.pop("check", False)
    thresholds = asked
    th = {**THRESHOLDS, **{k: v for k, v in thresholds.items() if v is not None}}
    unknown_th = set(th) - set(THRESHOLDS)
    if unknown_th:
        raise Refusal(f"no threshold {sorted(unknown_th)}: thresholds are {sorted(THRESHOLDS)}")
    th["top"] = int(th["top"])
    unknown = set(only or []) - {r[0] for r in RULES}
    if unknown:
        raise Refusal(f"no rule {sorted(unknown)}: rules are {[r[0] for r in RULES]}")
    c = Ctx2(src, fmt, steps, th, source=source)
    out = []
    for rid, title, fn in RULES:
        if only and rid not in only:
            continue
        t0 = time.time()
        r = fn(c)
        out.append(
            {
                "id": rid,
                "title": title,
                "fired": bool(r.get("fired")),
                "skipped": r.get("skipped"),
                "findings": r.get("findings", []),
                "advice": r.get("advice", ""),
                "s": round(time.time() - t0, 2),
            }
        )
    res = {
        "source": c.s.info.get("source"),
        "steps": f"{steps[0]}:{steps[1]}" if steps else None,
        "thresholds": th,
        "rules": out,
        "fired": [r["id"] for r in out if r["fired"]],
    }
    if check:
        from ruppell.validate.run_check import carried, is_run

        if is_run(src, fmt):
            res["check"] = carried(src, source=(c.s.con, "d"))  # the source's own database, held open
    return res


def markdown(res: dict) -> List[str]:
    """The rules that fired, then the others, as REPORT.md's section; before them, the run's check in one
    line when the result carries it."""
    L = []
    if res.get("check"):
        from ruppell.validate.run_check import carried_line

        L += [carried_line(res["check"]), ""]
    for r in sorted(res["rules"], key=lambda r: (not r["fired"], r["skipped"] is not None)):
        mark = "**fired**" if r["fired"] else ("skipped: " + r["skipped"] if r["skipped"] else "passed")
        L.append(f"- **{r['title']}** (`{r['id']}`): {mark}")
        if r["fired"]:
            for f in r["findings"]:
                L.append(f"  - {f['rank']}: {f['value']} {f['unit']}" + (f"; {f['detail']}" if f.get("detail") else ""))
            L.append(f"  - *What to do:* {r['advice']}")
    return L


def dumps(res: dict) -> str:
    return json.dumps(res, indent=1, default=str)
