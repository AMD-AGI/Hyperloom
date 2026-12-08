# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Section 4a of the specialist prompt: the trace digest's roofline evidence of the latest snapshot."""

from __future__ import annotations

from typing import Any

from hyperloom.inference_optimizer import framework_registry

from ..specialists.prompt_inputs import SpecialistPromptInputs

# GPU share below which re-dispatching an op to another backend is not worth the
# equivalence work; keeps per-op glue out of the substitution directive.
_VENDOR_SUBSTITUTION_MIN_GPU_PCT = 5.0


def vendor_substitution_candidates(hot_kernels: Any) -> list[dict[str, Any]]:
    """Select hot kernels launched by an ``aten::`` op, worth re-dispatching to a different backend.

    An ``aten::`` host op means the kernel still runs through PyTorch's own dispatch, so
    an alternative backend is available to the call site. A vendor kernel that a
    framework op launches directly has nothing left to swap.

    Args:
        hot_kernels: The ``hot_kernels_top15`` rows from the roofline evidence.

    Returns:
        Qualifying rows ordered by descending GPU share.
    """
    if not isinstance(hot_kernels, list):
        return []
    rows: list[dict[str, Any]] = []
    for entry in hot_kernels:
        if not isinstance(entry, dict):
            continue
        if not str(entry.get("op") or "").startswith("aten::"):
            continue
        gpu_pct = entry.get("gpu_pct")
        if not isinstance(gpu_pct, (int, float)) or float(gpu_pct) < _VENDOR_SUBSTITUTION_MIN_GPU_PCT:
            continue
        rows.append(entry)
    rows.sort(key=lambda row: float(row.get("gpu_pct") or 0.0), reverse=True)
    return rows


def _vendor_substitution_directive(hot_kernels: Any) -> list[str]:
    """Render the backend-substitution directive for hot ATen ops (empty when none qualify)."""
    candidates = vendor_substitution_candidates(hot_kernels)
    if not candidates:
        return []
    rows = [
        "**Backend substitution — these kernels still dispatch through PyTorch:**",
        "",
        "| op | kernel | gpu_pct | category | module |",
        "|---|---|---:|---|---|",
    ]
    for entry in candidates:
        gpu_pct = float(entry.get("gpu_pct") or 0.0)
        rows.append(
            f"| {entry.get('op')} | {entry.get('name')} | {gpu_pct:.2f}% | "
            f"{entry.get('kernel_category') or ''} | {entry.get('module') or ''} |"
        )
    rows.extend(
        [
            "",
            "You may not rewrite the body of a kernel PyTorch owns. You MAY change "
            "which kernel the **call site** dispatches to, and when the call site is "
            "in the tree you are optimizing that is an ordinary source rewrite — "
            "same class as any other switch you author, behind its own default-off "
            "environment switch, with the original path kept as the fallback.",
            "",
            "Section 7 lists the accelerator libraries installed in this container. "
            "Read them to find an entry point matching the op's semantics and "
            "tensor layout, and verify equivalence on the real shapes before "
            "proposing it. An op holding a large share of device time is worth more "
            "than anything you can win from the glue around it.",
        ]
    )
    return rows


_DIGEST_READ_GUIDE = (
    "Use the `Read` tool on this path for the trace digest: its `## Executive Summary`, then each phase's op table "
    "(kernel, module, host op, shapes, category, GEMM roofline). `ops.csv` beside it holds every row. When the digest "
    "warns, the raw trace it names holds what it lacks: read that yourself, any way you need."
)


_HOT_KERNEL_COLUMNS = ("kernel_id", "name", "phase", "module", "op", "gpu_pct", "kernel_category", "bound_type")


def _hot_kernel_table(hot: list[dict[str, Any]]) -> list[str]:
    """The hot kernels as a table, the share of all stepped kernel time each."""
    rows = [
        "**Top hot kernels (share of all stepped kernel time):**",
        "",
        "| kernel_id | kernel | phase | module | op | gpu_pct | category | bound |",
        "|---|---|---|---|---|---:|---|---|",
    ]
    for kernel in hot:
        cells = [str(kernel.get(column) or "") for column in _HOT_KERNEL_COLUMNS]
        gpu_pct = kernel.get("gpu_pct")
        cells[0] = f"`{cells[0]}`"
        cells[5] = f"{float(gpu_pct):.2f}%" if isinstance(gpu_pct, (int, float)) else "—"
        rows.append(f"| {' | '.join(cells)} |")
    return [*rows, ""]


def _no_snapshot(framework: str) -> str:
    """What the section says while it has no evidence: that a snapshot is on its way, or that none will come for a
    framework that runs under no torch profiler, of which no roofline is enqueued."""
    if not framework_registry.torch_profiled(framework):
        return (
            f"(none — {framework} runs under no torch profiler, so this session records no roofline snapshot of it "
            "and none is in flight: do not wait for one.)"
        )
    return (
        "(none — no fresh roofline snapshot has been recorded yet. "
        "The Coordinator auto-enqueues `roofline` at the end of "
        "PRELUDE and again after every 10% watermark crossing; if "
        "you are seeing this, the snapshot is still in-flight.)"
    )


def roofline_evidence_section(inp: SpecialistPromptInputs) -> list[str]:
    """Render the ROOFLINE EVIDENCE section from ``inp.roofline_evidence``;
    empty evidence renders a heading + ``(none)`` placeholder.

    Args:
        inp: The specialist prompt inputs (reads ``roofline_evidence``).

    Returns:
        The rendered roofline-evidence section lines.
    """
    rows = ["## 4a. ROOFLINE EVIDENCE", ""]
    ev = inp.roofline_evidence
    if not ev:
        rows.append(_no_snapshot(inp.framework))
        return rows

    snap_id = ev.get("roofline_snapshot_id")
    if snap_id is not None:
        rows.append(f"**Roofline snapshot #{snap_id}**")
        rows.append("")

    summary = ev.get("executive_summary")
    if summary:
        rows.append("**Executive Summary:**")
        for label, key in (
            ("Compute %", "compute_pct"),
            ("Idle %", "idle_pct"),
            ("Exposed Comm %", "comm_pct"),
            ("Exposed memcpy %", "memcpy_pct"),
            ("Top bottleneck", "top_bottleneck"),
        ):
            val = summary.get(key)
            if val is None or val == "":
                continue
            if isinstance(val, (int, float)):
                rows.append(f"- {label}: {float(val):.1f}%")
            else:
                rows.append(f"- {label}: {val}")
        rows.append("")

    hot = ev.get("hot_kernels_top15")
    if hot:
        rows.extend(_hot_kernel_table(hot))

    directive = _vendor_substitution_directive(hot)
    if directive:
        rows.extend(directive)
        rows.append("")

    analysis_path = ev.get("analysis_md_path")
    if analysis_path:
        rows += [f"**Trace digest path:** `{analysis_path}`", "", _DIGEST_READ_GUIDE]
    return rows
