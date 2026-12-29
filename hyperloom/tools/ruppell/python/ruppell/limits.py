# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a ruppell trace cannot be trusted for, in machine-readable form.

Every output (the Chrome trace, the TraceLens files, the census summary)
carries `limitations`: a list of {"id", "applies_to", "text"}, the ones that
hold for that run, and collective kernels carry `ruppell_limits` naming the
ones that apply to them. A reader that drops the metadata still has
LIMITATIONS.md beside the TraceLens files. The texts are docs/limitations.md's,
shortened; that page says why.

Collectives are named by kernel, one classifier for every output and check
(COLLECTIVE, below; ruppell.classify asks it first).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Optional

# RCCL/NCCL, vLLM's and AITER's custom all-reduce, quick reduce, MSCCL (RCCL's
# mscclKernel_*, DLRMv4's input all-to-all) and mscclpp, the
# one-shot/two-shot all-reduce kernels FlashInfer and TRT-LLM ship, and
# expert-parallel dispatch and combine (DeepEP's kernels, `deep_ep::*`, and
# kernels named ep_dispatch or ep_combine): tokens sent to the ranks that hold
# their experts and back, which is traffic between ranks, not computation
COLLECTIVE = re.compile(
    r"nccl|rccl|cross_device_reduce|all_?reduce|allgather|all_gather|reduce_?scatter|all_?to_?all|"
    r"quick_?reduce|msccl|custom_ar|one_?shot|two_?shot|lamport|mnnvl|deep_?ep|(^|[^a-z])ep_?(dispatch|combine)",
    re.IGNORECASE,
)


@lru_cache(maxsize=None)  # asked of every kernel, and a run has a few hundred names
def is_collective(kernel_name: str) -> bool:
    return bool(COLLECTIVE.search(kernel_name or ""))


LIMITS: Dict[str, Dict[str, str]] = {
    "collective-wait": {
        "applies_to": "collective kernels",
        "text": (
            "A collective kernel's time is transfer plus waiting for the slowest rank. Tracing changes which "
            "rank arrives last, so per-rank collective time and rank skew in a "
            "traced run do not describe the untraced server. Use the minimum across ranks per launch "
            "(the transfer estimate) for collective cost; do not rank optimization sites by collective wait."
        ),
    },
    "traced-latency": {
        "applies_to": "latency and throughput",
        "text": (
            "Tracing adds host time per traced kernel, by an amount that depends on the platform release "
            "(from under 1 us to about 3 us measured on ROCm). Compare kernel time within a run, not a traced "
            "run's latency or throughput with an untraced baseline. A run recorded with detail sampling has "
            "its own figure: traced_step_cost in birdeye.json, from its traced steps beside its untraced ones."
        ),
    },
    "detail-sampled": {
        "applies_to": "kernel records",
        "text": (
            "Detail sampling (RUPPELL_DETAIL=K/N): kernels are recorded in sampled steps only, plus startup, "
            "capture and warmup. Totals over the run are over the sampled steps."
        ),
    },
    "synthetic-cpu-intervals": {
        "applies_to": "host events of graph-replayed kernels",
        "text": (
            "A graph replay is one launch call; its interval is divided among the replay's kernels in node "
            "order. Those CPU intervals are synthetic; eager launches keep their real ones."
        ),
    },
    "module-ops": {
        "applies_to": "op names and shapes",
        "text": (
            "Without the CPU op tree, ops are modules (class or path) and the shape is the first input's; "
            "FLOP and roofline models keyed on aten ops do not apply."
        ),
    },
    "incomplete-records": {
        "applies_to": "the last seconds of the processes listed as incomplete_processes",
        "text": (
            "These processes ended without a final flush and without completing their adapter's flush at "
            "shutdown: killed after the tool's last periodic flush (RUPPELL_FLUSH_S, default 5 s), they "
            "lost what they recorded since, and their dropped_records does not count it. Their last steps "
            "are missing or cut short, and ranks then disagree on their engine steps. vLLM kills its "
            "workers this way with --shutdown-timeout 0 (its default): serve traced with "
            "--shutdown-timeout 60, or stop after two flush intervals of idle."
        ),
    },
    # birdeye's reports (ruppell/birdeye, docs/birdeye.md)
    "comm-by-name": {
        "applies_to": "communication time in birdeye's timeline and collective tables",
        "text": (
            "Collectives are recognized by kernel name (COLLECTIVE above, or TraceLens's nccl/rccl/"
            "cross_device_reduce with --comm tracelens). A collective kernel whose name matches no pattern "
            "counts as computation, and exposed communication is then understated."
        ),
    },
    "categories-by-name": {
        "applies_to": "kernel categories (Parent op category, category_summary, ops_summary_by_category)",
        "text": (
            "Kernel categories come from kernel names, and where a name gives no hint, from the op and the "
            "module the kernel ran under (ruppell/classify.py), never from what the kernel computes: a kernel "
            "that none of the three places is 'other', and a top-k that neither its name nor its module places "
            "is 'MoE'. Compare categories across runs, not as exact accounting."
        ),
    },
    "gemm-needs-shapes": {
        "applies_to": "birdeye's GEMM table",
        "text": (
            "FLOPs and bytes need each GEMM op's input dims and dtypes: the CPU op tree (RUPPELL_CPU_OPS=1) "
            "or a PyTorch profiler trace recorded with shapes. Without them the table is not written."
        ),
    },
    "memcpy-unrecorded": {
        "applies_to": "memcpy and memset time of ruppell runs without copies.bin",
        "text": (
            "This run has no copy records (a ruppell version before copies.bin, or RUPPELL_COPIES=0): no "
            "copy the DMA engines ran (copy and fill kernels are recorded). Their time counts as idle, and "
            "exposed and total memcpy time are understated."
        ),
    },
    "counter-steps": {
        "applies_to": "times of ruppell runs with hardware counters (gray-parrot, RUPPELL_COUNTERS)",
        "text": (
            "Counting serializes a counter step's kernels, so the counter steps (RUPPELL_COUNTER_STEPS; "
            "steps.tsv's `counters` field) are left out of every time: the engine's report, the census, "
            "birdeye's tables and the exports. Their kernels are still recorded and attributed, and carry "
            "the counters. Spans that include them (the timeline's total) count their time as idle. The step "
            "after each is left out too: its kernels ran as fast, but it spanned 7% longer on MI350X, the "
            "host refilling the queue after the counter step's drain (RUPPELL_UNTIMED_AFTER_COUNTER=0 keeps "
            "it). On ROCm, once a "
            "process has counted, every later launch costs the launching thread more (graph launches about 2x "
            "on MI350X): its timing steps are not those of a run without counters."
        ),
    },
    "nvtx-capture-time": {
        "applies_to": "NVTX (ROCTX) ranges of graph-replayed kernels",
        "text": (
            "A replayed kernel takes the range that was open when its graph was captured (its launch then), "
            "not the one around the replay: a range pushed around each graph launch covers no replayed "
            "kernel. Start/end ranges and marks attribute no kernel, and ranges attribute kernels, not "
            "copies."
        ),
    },
}


def for_run(
    meta: Optional[dict] = None,
    *,
    export: Optional[str] = None,
    cpu_ops: bool = False,
    incomplete: bool = False,
    copies: Optional[bool] = None,
) -> List[dict]:
    """The limitations that hold for a run (its tool meta) and an output kind
    (export="torch" for the PyTorch-profiler form); `incomplete` when a process
    with engine steps lost its last records (census incomplete_processes);
    `copies` False when the run has no copies.bin (None: not known here)."""
    meta = meta or {}
    ids = ["collective-wait", "traced-latency"]
    if meta.get("detail_toggles") or meta.get("detail_sampling"):
        ids.append("detail-sampled")
    if copies is False:
        ids.append("memcpy-unrecorded")
    nv = meta.get("nvtx") or {}
    if nv.get("enabled"):
        ids.append("nvtx-capture-time")
    if export == "torch":
        ids.append("synthetic-cpu-intervals")
    if not cpu_ops:
        ids.append("module-ops")
    if incomplete:
        ids.append("incomplete-records")
    return [{"id": i, **LIMITS[i]} for i in ids]


def markdown(limits: List[dict]) -> str:
    lines = [
        "# What these traces cannot be trusted for",
        "",
        "Written by ruppell beside its exported files; the same list is in each file's",
        "`otherData.ruppell.limitations`, and collective kernels carry `ruppell_limits`.",
        "",
    ]
    for x in limits:
        lines += [f"## {x['id']} ({x['applies_to']})", "", x["text"], ""]
    return "\n".join(lines)
