# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""After the run: each kernel recorded under a program-call scope gets its launch site.

adapters/inductor pushes one scope per call of an Inductor program, named `<prefix>.<regions>.g<k>`, whose
definition points at the program's site table (`table`: per site, in launch order, the kernel it launches,
its source FX nodes, its ATen ops). Within one call the program launches its sites in order, so the call's
kernels, in launch order, walk the table:
- a Triton site (an Inductor kernel, or a user kernel Inductor captured) takes the kernel of its name;
- an extern site (`extern:addmm`) or an op (`op:mylib.jagged_attention.default`) takes the next
  kernel whatever its name, and the kernels after it up to the one the next site names (a GEMM library can
  launch two kernels, an op several);
- a kernel the next site does not take is looked for a few sites ahead (sites that launched nothing), or, when
  it is site 0's, starts the program's next call (two calls in a row share the scope);
- what none of this places stays unplaced, and is counted.

    python3 -m ruppell.adapters.inductor.join RUN [--steps 0:199] [--json]
"""

from __future__ import annotations

import collections
import json
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

USER_PREFIX = "user:"

LOOKAHEAD = 8
VIEWS = {
    "aten.view",
    "aten.t",
    "aten.transpose",
    "aten.clone",
    "aten.expand",
    "aten._unsafe_view",
    "aten.split",
    "aten.permute",
    "aten.reshape",
    "aten.slice",
    "aten.select",
    "aten.squeeze",
    "aten.unsqueeze",
    "aten.split_with_sizes",
    "aten.alias",
    "aten.as_strided",
    "aten.repeat",
    "aten.cat",
}


def _named(kernel: str) -> bool:
    return bool(kernel) and not kernel.startswith(("extern:", "op:"))


def _takes(site_kernel: str, name: str) -> bool:
    """does a Triton site launch the kernel recorded as `name`"""
    want = site_kernel[5:] if site_kernel.startswith(USER_PREFIX) else site_kernel
    return name == want or name.startswith(want + "_") and site_kernel.startswith(USER_PREFIX)


def _launches(site_kernel: str, name: str) -> bool:
    """is the site a named Triton site that launches the kernel recorded as `name`"""
    return _named(site_kernel) and _takes(site_kernel, name)


def _ahead(kern: Sequence[str], name: str, start: int, stop: int) -> int:
    """The first site from `start` to before `stop` that launches `name`, or -1."""
    for m in range(start, min(len(kern), stop)):
        if _launches(kern[m], name):
            return m
    return -1


def match(names: Sequence[str], sites: Sequence[Sequence[Any]]) -> List[Tuple[int, str]]:
    """Per kernel of one run of a program-call scope, in launch order: (its site's index, how it was placed:
    "name", "position" or "none" with -1)."""
    n = len(sites)
    kern = [s[0] for s in sites]
    out: List[Tuple[int, str]] = []
    j = 0  # the next site expected
    extern = -1  # the extern site still taking kernels, or -1
    for name in names:
        while j < n and not kern[j]:  # a site whose launch the source did not show
            j += 1
        placed = None
        if j < n and _launches(kern[j], name):
            placed, j, extern = (j, "name"), j + 1, -1
        elif j < n and not _named(kern[j]):  # an extern site or an op: it takes this kernel
            placed, extern, j = (j, "position"), j, j + 1
        elif extern >= 0 and _ahead(kern, name, j, j + LOOKAHEAD) < 0:
            placed = (extern, "position")  # the open extern site's next kernel
        else:
            m = _ahead(kern, name, j + 1, j + LOOKAHEAD)
            if m < 0 and n and _launches(kern[0], name):
                m = 0  # the program's next call
            if m >= 0:
                placed, j, extern = (m, "name"), m + 1, -1
        out.append(placed or (-1, "none"))
    return out


def site_op(site: Sequence[Any]) -> str:
    """a site's op, as its name ends: a user kernel's or an extern's or an op's own name, else the ATen op a
    Triton site computes (the last of its ops that is not a view)"""
    kernel, _, aten = site
    if kernel.startswith(USER_PREFIX):
        return kernel[5:]
    if kernel.startswith("extern:"):
        return "aten." + kernel[7:]
    if kernel.startswith("op:"):
        return re.sub(r"\.default$", "", kernel[3:])
    real = [a for a in aten if a not in VIEWS]
    return (real or list(aten) or ["?"])[-1]


def join(a: Any, lo: int = 0, hi: int = 1 << 62) -> Dict[str, Any]:
    """An engine Analysis: per kernel of steps lo..hi under a program-call scope, its site; and the counts."""
    import numpy as np

    p, d = a.proc, a.proc.d
    defs = p.defs
    work = (a.step >= lo) & (a.step <= hi) & ~a.is_marker
    order = np.nonzero(work)[0]
    key = np.where(a.launch_ts[order] > 0, a.launch_ts[order], d["start"][order])
    order = order[np.argsort(key, kind="stable")]
    site = np.full(len(d), -1, dtype=np.int64)
    how = np.full(len(d), "", dtype=object)
    tables: Dict[int, Optional[list]] = {}
    runs: List[Tuple[int, List[int]]] = []  # consecutive kernels under one program-call scope
    last = None  # the scope of the kernel launched before
    for i in order.tolist():
        sid = int(a.scope[i])
        kind = defs.get(sid, ("", "", {}))
        if kind[0] == "scope" and kind[2].get("kind") == "program_call":
            if last == sid:
                runs[-1][1].append(i)
            else:
                runs.append((sid, [i]))
        last = sid
    for sid, idx in runs:
        tid = int(defs[sid][2]["table"])
        if tid not in tables:
            t = defs.get(tid)
            tables[tid] = t[2].get("sites") if t and t[0] == "program" else None
        sites = tables[tid]
        if not sites:
            continue
        names = [a.kernel_name.get(int(d["kernel_id"][i]), "") for i in idx]
        for i, (s, h) in zip(idx, match(names, sites)):
            site[i], how[i] = s, h
    dur = (d["end"] - d["start"]).astype(np.int64)
    under = np.zeros(len(d), bool)
    for _, idx in runs:
        under[idx] = True
    total = int(dur[work].sum())
    counts = collections.Counter(how[under].tolist())
    return {
        "site": site,
        "how": how,
        "under": under,
        "work": work,
        "dur": dur,
        "total_ns": total,
        "kernels": int(work.sum()),
        "under_program": int(under.sum()),
        "placed_by_name": counts.get("name", 0),
        "placed_by_position": counts.get("position", 0),
        "unplaced": counts.get("none", 0),
        "tables": tables,
    }


def report(run: str, lo: int = 0, hi: int = 199) -> Dict[str, Any]:
    """Per process: GPU time shares by scope and site op (`<scope>.<op>`), and the join's counts."""
    from ruppell.engine import analyze_run

    out = {}
    for a in analyze_run(run)["analyses"]:
        if not len(a.proc.d):
            continue
        j = join(a, lo, hi)
        if not j["under_program"]:
            continue
        p, defs = a.proc, a.proc.defs
        by = collections.Counter()
        for i in (j["work"].nonzero()[0]).tolist():
            sid = int(a.scope[i])
            name = defs[sid][1] if sid in defs else "(no scope)"
            if j["under"][i] and j["site"][i] >= 0:
                tid = int(defs[sid][2]["table"])
                name = f"{name}.{site_op(j['tables'][tid][j['site'][i]])}"
            by[name] += int(j["dur"][i])
        tot = j["total_ns"] or 1
        out[p.name] = {
            k: j[k]
            for k in ("kernels", "under_program", "placed_by_name", "placed_by_position", "unplaced", "total_ns")
        }
        out[p.name]["shares"] = [(k, round(v / tot, 4)) for k, v in by.most_common(40)]
    return out


def main(argv: List[str]) -> int:
    lo, hi = (int(x) for x in (argv[argv.index("--steps") + 1].split(":") if "--steps" in argv else (0, 199)))
    res = report(argv[0], lo, hi)
    if "--json" in argv:
        print(json.dumps(res, indent=1))
        return 0
    if not res:
        print(
            f"no kernel of steps {lo}-{hi} under a program call: the run had no programs level "
            "(RUPPELL_INDUCTOR), or ran no Inductor program"
        )
    for name, r in res.items():
        print(
            f"== {name}: {r['kernels']} kernels, {r['under_program']} under a program call; placed by name "
            f"{r['placed_by_name']}, by position {r['placed_by_position']}, unplaced {r['unplaced']}"
        )
        for k, v in r["shares"]:
            print(f"  {v:7.2%}  {k}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
