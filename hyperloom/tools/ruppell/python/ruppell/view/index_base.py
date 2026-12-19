# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What every part of the viewer's index reads: the bundle's version, the categories of a kernel, the
thresholds its findings are made with, and where an idle gap falls among the steps."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import numpy as np

from ruppell import classify
from ruppell.db.rules import THRESHOLDS as RULE


# 3: the categories are ruppell.classify's (2 had a list of the viewer's own, with other names and other answers)
# 4: the classifier's conv, state-space and loss, which number "marker" anew
# 5: a kernel's category is its (name, op, scope)'s, as the database's and birdeye's
# 6: an idle gap counts for its part inside a step, as the rules' gpu_gaps (5 listed only a gap whole inside one,
#    and so missed a step's idle head and tail)
VERSION = 9
# The one classifier's categories, in its order, then the viewer's own for ruppell's step markers. The page
# maps them onto its palette (static/util.js, CAT_VAR): a category added there needs a colour here too.
CATEGORIES = list(classify.CATEGORIES) + ["marker"]
DERIVED_COUNTER = 60000  # device activity computed from ROCm's readings: counter numbers from here (the viewer's rows)
# ns in a µs, in a ms and in a second
NS_PER_US = 1_000
NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000
# The thresholds of the host block, the idle gap and the short kernels (with the two shares that make them a
# finding, and the least share of the rank's kernel time a kind must hold, rules.short_kind), and those of the
# collective wait (rules.wait_kind) are the rules' own (ruppell.db.rules.THRESHOLDS, which `ruppell rules` prints): a finding of
# the page and a rule of the report then mean the same call, gap and kernel. The rest are the viewer's alone.
HOST_BLOCK_NS = int(RULE["block_ms"] * NS_PER_MS)  # an API call this long inside a step blocked the host (Findings)
IDLE_NS = int(RULE["gap_ms"] * NS_PER_MS)  # a gap this long on a compute stream inside a step (Findings)
WAIT_NS = int(RULE["wait_ms"] * NS_PER_MS)  # a collective that waited this long (Findings, stragglers)
SKEW = RULE["skew"]  # ranks' kernel time in a step, collectives left out, differing by this share of the mean
SHORT_NS = int(RULE["short_us"] * NS_PER_US)  # a kernel shorter than this is short (the rules' and birdeye's)
SMALL_M = int(RULE["small_m"])  # a GEMM with at most this many rows is bound by reading its weights (the rules')


def thresholds() -> dict:
    """The thresholds the findings were made with, in the units the page says them in. The bundle carries
    them (index.json's ``thresholds``), and the page's texts read them there: a text never spells one."""
    return {
        "block_ms": HOST_BLOCK_NS / NS_PER_MS,
        "gap_ms": IDLE_NS / NS_PER_MS,
        "wait_ms": WAIT_NS / NS_PER_MS,
        "skew": SKEW,
        "short_us": SHORT_NS / 1e3,
        "short_count": RULE["short_count"],
        "short_time": RULE["short_time"],
        "short_of_rank": RULE["short_of_rank"],
        "wait_share": RULE["wait_share"],
        "wait_of_aligned": RULE["wait_of_aligned"],
        "skew_steps": RULE["skew_steps"],
        "skew_of_engine": RULE["skew_of_engine"],
        "small_m": SMALL_M,
        "small_gemm_time": RULE["small_gemm_time"],
    }


# kernels that prepare work for another kernel of the same module: metadata, plans, schedules, index lists
SCHEDULER = re.compile(r"metadata|sched|plan(?!e)|prepare|indices|histogram|offsets|count_and_sort|align_block", re.I)
SEVERITY = ["critical", "serious", "warning", "info"]
WAIT_CALL = re.compile(r"Synchroniz|WaitEvent|EventQuery|StreamQuery|StreamWait", re.I)
SCHED_SHARE = 0.10  # preparation worth this share of the main kernel's time (Findings)


def gaps_in_steps(g0, g1, st0, st1, min_ns: int) -> List[Tuple[int, int, int]]:
    """Idle gaps placed in steps: (begin, end, index of the step) for each part of a gap [g0, g1] that lies
    inside a step [st0, st1] and is ``min_ns`` or longer. The steps are in time order and do not overlap.

    A gap counts for its part inside a step, as the rules' `gpu_gaps` counts it and as the page's step drawer
    shows it: a step that begins with nothing on the GPU (the gap began before the step) or ends so (the gap
    runs on past its end) has that idle time inside it. A gap over several steps is a place in each."""
    out: List[Tuple[int, int, int]] = []
    first = np.searchsorted(st1, g0, "right")  # the first step that ends after the gap begins
    last = np.searchsorted(st0, g1, "left")  # the first step that begins at or after the gap's end
    for a_, b_, k0, k1 in zip(np.asarray(g0).tolist(), np.asarray(g1).tolist(), first.tolist(), last.tolist()):
        for k_ in range(k0, k1):
            lo, hi = max(a_, int(st0[k_])), min(b_, int(st1[k_]))
            if hi - lo >= min_ns:
                out.append((lo, hi, k_))
    return out


def category(name: str, op: Optional[str] = None, scope: Optional[str] = None) -> int:
    """A kernel's category as an index into CATEGORIES: ruppell.classify's answer for its name, its op and
    its module, or "marker"."""
    return all_categories().index("marker" if classify.is_marker(name) else classify.categorize(name, op, scope))


def all_categories() -> List[str]:
    """CATEGORIES, then the categories a host's rules file adds (classify.user): after "marker", so that
    ruppell's own keep their numbers in every bundle."""
    return CATEGORIES + [c for c in classify.categories() if c not in CATEGORIES]
