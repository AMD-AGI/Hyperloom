# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The op table of a trace's phase: each kernel with the module and host op that launched it, its inputs, its share, its
category, whether its source can be rewritten, and for a GEMM where it stands against the card's roofline.

A row is a kernel label (:func:`~.kernel_shares.kernel_label`) with the module and host op that launched it; its shapes
are the distinct tensor inputs of its calls, the most frequent first. Only what the trace
recorded is given: a kernel no host op or capture names keeps an empty op and no shapes.

A GEMM row's roofline is taken from its most frequent shape: ``2*M*N*K`` FLOPs and the bytes of A, B and the output, over
the mean time of that shape's calls, against the vendor peak of the session's card at the inputs' precision and its memory
bandwidth (:mod:`hyperloom_common.gpu_card`). A packed FP4 input holds two values per byte, so its K is twice the one its
shape says. Only a kernel whose own name is a GEMM's gets one: a split-K reduce, hipBLASLt's ``PostGSU`` epilogue or an
elementwise cast runs under the same host op but computes none of the GEMM.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from hyperloom_common.gpu_card import GpuCard

from .kernel_shares import COLLECTIVE, RUNTIME_COPY, GpuEvent, kernel_label

_US_PER_MS = 1000.0
_GB_PER_TB = 1000.0
_FP4 = "fp4"
#: Category of a kernel, from its host op and its name, the first that matches. A norm is tried before attention and GEMM
#: (``flashinfer::norm``, ``gemma_rmsnorm``), and ``gemma`` is not a GEMM.
_GEMM = r"gemm(?!a)|matmul|_scaled_mm|hipb_mm|^Cijk_"
_CATEGORIES = (
    ("Communication", re.compile(rf"{COLLECTIVE.pattern}|quickreduce|cross_device_reduce|custom_ar", re.IGNORECASE)),
    ("MoE", re.compile(r"moe|fused_experts|expert", re.IGNORECASE)),
    ("Normalization", re.compile(r"norm", re.IGNORECASE)),
    ("Attention", re.compile(r"attn|attention|fmha|\bmha|mla|flash_?attn|paged|sdpa|\bpa_", re.IGNORECASE)),
    ("GEMM", re.compile(rf"{_GEMM}|aten::(?:mm|addmm|bmm|linear)\b", re.IGNORECASE)),
    ("Quantization", re.compile(r"quant", re.IGNORECASE)),
)
#: A kernel that computes a GEMM, by its own name: the kernels a GEMM op launches around it (a split-K reduce, hipBLASLt's
#: ``PostGSU`` epilogue, an elementwise cast) compute none of it.
_GEMM_KERNEL = re.compile(_GEMM, re.IGNORECASE)
_NOT_GEMM_WORK = re.compile(r"reduce|PostGSU", re.IGNORECASE)
#: Kernels whose source no editable repository holds: vendor libraries and code a compiler generates at run time.
_NOT_REWRITABLE = (
    ("hipBLASLt / Tensile library kernel", re.compile(r"^Cijk_")),
    ("collective library kernel", re.compile(r"nccl|rccl", re.IGNORECASE)),
    ("MIOpen library kernel", re.compile(r"miopen", re.IGNORECASE)),
    ("PyTorch native kernel", re.compile(r"^at::|^\(anonymous namespace\)::elementwise_kernel")),
    ("rocPRIM / hipCUB library kernel", re.compile(r"^rocprim::|^hipcub::")),
    ("Inductor-generated Triton kernel", re.compile(r"^triton_(?:poi|red|per|tem)_")),
)
_SHAPE = re.compile(r"^\(([\d,]+)\) (.*)$")
#: Bytes per element of a dtype the profiler names (a packed FP4 element is one byte holding two values), and the precision
#: whose peak a GEMM of it is measured against.
_DTYPES = (
    ("float8", 1, "fp8"),
    ("float4", 1, _FP4),
    ("unsigned char", 1, _FP4),
    ("bfloat16", 2, "bf16"),
    ("half", 2, "fp16"),
    ("float", 4, "fp32"),
)
_MEMCPY = frozenset({"gpu_memcpy", "gpu_memset"})


@dataclass(frozen=True)
class Roofline:
    """A GEMM row against the card: achieved TFLOPS and TB/s, the bound its arithmetic intensity puts it under, and the
    percent of that bound's peak it reaches."""

    tflops: float
    tbps: float
    bound: str
    efficiency_percent: float


Inputs = tuple[str, ...]


@dataclass(frozen=True)
class OpRow:
    """One kernel of a phase with what launched it; see the module docstring. ``shapes`` are its distinct inputs with the
    calls of each, the most frequent first."""

    kernel: str
    label: str
    module: str
    op: str
    shapes: tuple[tuple[Inputs, int], ...]
    count: int
    time_ms: float
    percent: float
    category: str
    not_rewritable: str
    roofline: Roofline | None


def category(op: str, kernel: str, event_category: str = "kernel") -> str:
    """The category of a kernel from its host op and its name."""
    if event_category in _MEMCPY or kernel.startswith(RUNTIME_COPY):
        return "MemCpy"
    for name, pattern in _CATEGORIES:
        if pattern.search(op) or pattern.search(kernel):
            return name
    return "Other"


def not_rewritable(label: str) -> str:
    """Why no editable repository holds the kernel's source; empty when one may."""
    return next((why for why, pattern in _NOT_REWRITABLE if pattern.search(label)), "")


def _dtype(text: str) -> tuple[float, str] | None:
    lowered = text.lower()
    return next(((size, precision) for key, size, precision in _DTYPES if key in lowered), None)


def _matrices(shapes: Inputs) -> list[tuple[list[int], str]]:
    found = []
    for item in shapes:
        parsed = _SHAPE.match(item)
        dims = [int(d) for d in parsed.group(1).split(",")] if parsed else []
        if len(dims) == 2:
            found.append((dims, parsed.group(2)))
    return found


def computes_gemm(label: str) -> bool:
    """Whether a kernel computes a GEMM, by its label."""
    return bool(_GEMM_KERNEL.search(label)) and not _NOT_GEMM_WORK.search(label)


def gemm_roofline(shapes: Inputs, mean_us: float, card: GpuCard | None) -> Roofline | None:
    """The roofline of a GEMM call of ``shapes`` that lasts ``mean_us``; ``None`` when the shapes are not an ``(M,K)`` by
    ``(N,K)`` or ``(K,N)`` GEMM, its dtypes are unknown or the card names no peak."""
    matrices = _matrices(shapes)
    if len(matrices) < 2 or mean_us <= 0 or card is None or not card.memory_bandwidth_gbps:
        return None
    (a, a_type), (b, b_type) = matrices[0], matrices[1]
    a_dtype, b_dtype = _dtype(a_type), _dtype(b_type)
    if a_dtype is None or b_dtype is None:
        return None
    m, k = a
    n = b[0] if b[1] == k else b[1] if b[0] == k else None
    if n is None:
        return None
    packed = 2 if a_dtype[1] == _FP4 else 1
    peak = card.peak_tflops(a_dtype[1])
    if not peak:
        return None
    flops = 2.0 * m * n * k * packed
    moved = m * k * a_dtype[0] + n * k * b_dtype[0] + m * n * 2
    seconds = mean_us * 1e-6
    tflops, tbps = flops / seconds / 1e12, moved / seconds / 1e12
    bandwidth_tbps = card.memory_bandwidth_gbps / _GB_PER_TB
    compute = flops / moved >= peak / bandwidth_tbps
    efficiency = tflops / peak if compute else tbps / bandwidth_tbps
    return Roofline(round(tflops, 2), round(tbps, 3), "compute" if compute else "memory", round(100 * efficiency, 1))


def _row(key: tuple[str, str, str], group: list[GpuEvent], total_us: float, card: GpuCard | None) -> OpRow:
    label, module, op_name = key
    time_us = math.fsum(e.duration for e in group)
    by_shape: dict[Inputs, list[GpuEvent]] = defaultdict(list)
    for event in group:
        if event.inputs:
            by_shape[event.inputs].append(event)
    shapes = tuple(sorted(((inputs, len(calls)) for inputs, calls in by_shape.items()), key=lambda s: (-s[1], s[0])))
    kind = category(op_name, label, group[0].category)
    roofline = None
    if kind == "GEMM" and shapes and computes_gemm(label):
        main = by_shape[shapes[0][0]]
        roofline = gemm_roofline(shapes[0][0], math.fsum(e.duration for e in main) / len(main), card)
    return OpRow(
        kernel=Counter(e.name for e in group).most_common(1)[0][0],
        label=label,
        module=module,
        op=op_name,
        shapes=shapes,
        count=len(group),
        time_ms=time_us / _US_PER_MS,
        percent=100.0 * time_us / total_us,
        category=kind,
        not_rewritable=not_rewritable(label),
        roofline=roofline,
    )


def op_rows(events: Iterable[GpuEvent], card: GpuCard | None) -> tuple[OpRow, ...]:
    """The op table of a phase's kept ``events``, the largest share first. A GEMM row's roofline is that of its most
    frequent shape, over the calls of that shape alone."""
    groups: dict[tuple[str, str, str], list[GpuEvent]] = defaultdict(list)
    for event in events:
        groups[(kernel_label(event.name), event.launcher, event.op)].append(event)
    total_us = math.fsum(e.duration for group in groups.values() for e in group)
    if total_us <= 0:
        return ()
    rows = [_row(key, group, total_us, card) for key, group in groups.items()]
    return tuple(sorted(rows, key=lambda r: (-r.time_ms, r.label, r.module, r.op)))


__all__ = ["Inputs", "OpRow", "Roofline", "category", "computes_gemm", "gemm_roofline", "not_rewritable", "op_rows"]
