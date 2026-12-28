# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""gray-parrot: metrics derived from raw counter values (docs/gray-parrot/README.md).

The tool records raw values (counters.bin); every metric here is computed from them, with its formula
named, because the vendors' formulas change between versions (the profiler SDK's FETCH_SIZE did between
1.1.0 and 1.3.2) and leave things out (its MfmaFlops has no F8, F6F4, XF32 or I8, which FP8 models'
GEMMs use). Where the SDK has a definition (SDK 1.3.2) the metric follows it.

A kernel counts one group per counter step, so one metric's inputs can come from different steps: a
metric is evaluated on each input's mean over a kernel's samples (`evaluate`), and only when every input
was counted. ``inputs`` says which.

How busy the GPU is over an interval (``ACTIVITY``): shader_busy_pct, from GRBM_SPI_BUSY (an XCC's shader
engines have waves in flight). The device counting service's own reads are command-processor work.
GRBM_GUI_ACTIVE and GRBM_CP_BUSY count it, and GRBM_SPI_BUSY does not (an idle MI350X read 51% GUI-active
and 0.2% SPI-busy at 1 kHz, 77% and 0.3% at 10 kHz). Against the trace's share with a kernel running: equal
when idle; 42 against 47% and 93 against 99.7% on matmuls filling the GPU (kernel tails leave XCCs idle); a
kernel on one XCC counts an eighth, as the share is averaged over the XCCs. gpu_busy_pct (the SDK's
GPU_UTIL) is kept for runs that read GRBM_GUI_ACTIVE (before 0.12.2, or raw sets); it counts the reads,
20/56/91% of an idle GPU at 100 Hz/1 kHz/10 kHz, and is exact only when the GPU is busy.
"""

from __future__ import annotations

from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

#: a metric's unit
BYTES = "bytes"
FLOP = "FLOP"
PERCENT = "percent"
#: the bytes a memory request of each size moves
REQUEST_128 = 128
REQUEST_64 = 64
REQUEST_32 = 32
#: a share as a percent
PCT = 100.0

# ROCm: SQ_INSTS_VALU_MFMA_MOPS_<p> counts an MFMA's math operations divided by 512 (per the SDK's
# descriptions; MOPS_BF16 x 512 = 2*4096^3 exactly on MI350X)
MOPS = ("F16", "BF16", "F32", "F64", "I8", "F8", "XF32", "F6F4")
MOPS_SCALE = 512
# SQ_INSTS_VALU_FLOPS_FP<n> ("counts FLOPS per instruction ... excluding MFMA") counts a wave's instruction
# once, at its FLOPs per lane: x 64 lanes (wave64). Calibrated on MI350X: a mul on 2^24 elements read 2^18
# in fp32, fp16 and bf16 (the halves computed in fp32). A wave that runs with lanes masked off is counted
# whole.
VALU_FLOPS_SCALE = 64.0
VALU_PEAK = {"FP16": "vector_fp16", "FP32": "vector_fp32", "FP64": "vector_fp64"}


class Metric(NamedTuple):
    name: str
    unit: str
    formula: str
    inputs: Tuple[str, ...]
    fn: Callable[[Dict[str, float]], Optional[float]]


def _ratio(num: float, den: float) -> Optional[float]:
    return num / den if den else None


#: The counters the gfx9 metrics read: L2's read requests by size, its write requests, MFMA's math operations
#: by precision, and VALU's FLOPs by precision.
_RDREQ = ("TCC_EA0_RDREQ_128B", "TCC_EA0_RDREQ_64B", "TCC_EA0_RDREQ_32B")
_WRREQ = ("TCC_EA0_WRREQ", "TCC_EA0_WRREQ_64B")
_MFMA_MOPS = tuple(f"SQ_INSTS_VALU_MFMA_MOPS_{p}" for p in MOPS)
_VALU_FLOPS = ("SQ_INSTS_VALU_FLOPS_FP16", "SQ_INSTS_VALU_FLOPS_FP32", "SQ_INSTS_VALU_FLOPS_FP64")


def _gfx9_memory(add: Callable[..., None]) -> None:
    """L2's traffic with memory, and HBM's."""
    rd, wr = _RDREQ, _WRREQ
    add(
        "fetch_bytes",
        BYTES,
        "128*TCC_EA0_RDREQ_128B + 64*TCC_EA0_RDREQ_64B + 32*TCC_EA0_RDREQ_32B (the SDK's FETCH_SIZE, in bytes)",
        rd,
        lambda v: REQUEST_128 * v[rd[0]] + REQUEST_64 * v[rd[1]] + REQUEST_32 * v[rd[2]],
    )
    add(
        "write_bytes",
        BYTES,
        "32*(TCC_EA0_WRREQ - TCC_EA0_WRREQ_64B) + 64*TCC_EA0_WRREQ_64B (the SDK's WRITE_SIZE, in bytes)",
        wr,
        lambda v: REQUEST_32 * (v[wr[0]] - v[wr[1]]) + REQUEST_64 * v[wr[1]],
    )
    add(
        "hbm_read_bytes",
        BYTES,
        "32*TCC_EA0_RDREQ_DRAM_32B (a 64-byte request counts 2, a 128-byte one 4)",
        ("TCC_EA0_RDREQ_DRAM_32B",),
        lambda v: REQUEST_32 * v["TCC_EA0_RDREQ_DRAM_32B"],
    )
    add(
        "hbm_write_bytes",
        BYTES,
        "32*TCC_EA0_WRREQ_WRITE_DRAM_32B",
        ("TCC_EA0_WRREQ_WRITE_DRAM_32B",),
        lambda v: REQUEST_32 * v["TCC_EA0_WRREQ_WRITE_DRAM_32B"],
    )


def _gfx9_flops(add: Callable[..., None]) -> None:
    """The math done: MFMA's operations by precision and in all, VALU's FLOPs by precision and in all, and
    the two together."""
    mops, valu = _MFMA_MOPS, _VALU_FLOPS
    for p in MOPS:
        c = f"SQ_INSTS_VALU_MFMA_MOPS_{p}"
        add(
            f"mfma_ops_{p.lower()}",
            FLOP if p != "I8" else "OP",
            f"{MOPS_SCALE}*{c}",
            (c,),
            lambda v, c=c: MOPS_SCALE * v[c],
        )
    add(
        "mfma_flops",
        FLOP,
        f"{MOPS_SCALE}*(the eight SQ_INSTS_VALU_MFMA_MOPS_*), I8 included as operations",
        mops,
        lambda v: MOPS_SCALE * sum(v[c] for c in mops),
    )
    for c in valu:
        add(
            f"valu_flops_{c[-4:].lower()}",
            FLOP,
            f"{VALU_FLOPS_SCALE:g}*{c} (64 lanes a wave)",
            (c,),
            lambda v, c=c: VALU_FLOPS_SCALE * v[c],
        )
    add(
        "valu_flops",
        FLOP,
        f"{VALU_FLOPS_SCALE:g}*(SQ_INSTS_VALU_FLOPS_FP16 + _FP32 + _FP64): VALU outside MFMA",
        valu,
        lambda v: VALU_FLOPS_SCALE * sum(v[c] for c in valu),
    )
    add(
        "flops",
        FLOP,
        "mfma_flops + valu_flops",
        mops + valu,
        lambda v: MOPS_SCALE * sum(v[c] for c in mops) + VALU_FLOPS_SCALE * sum(v[c] for c in valu),
    )


def _gfx9_ratios(add: Callable[..., None]) -> None:
    """The caches' hit ratios, and the math done per byte moved."""
    rd, wr, mops, valu = _RDREQ, _WRREQ, _MFMA_MOPS, _VALU_FLOPS
    add(
        "l2_hit",
        "ratio",
        "TCC_HIT / (TCC_HIT + TCC_MISS)",
        ("TCC_HIT", "TCC_MISS"),
        lambda v: _ratio(v["TCC_HIT"], v["TCC_HIT"] + v["TCC_MISS"]),
    )
    add(
        "vl1d_hit",
        "ratio",
        "1 - TCP_CACHE_MISS / TCP_TOTAL_CACHE_ACCESSES",
        ("TCP_CACHE_MISS", "TCP_TOTAL_CACHE_ACCESSES"),
        lambda v: (
            None if not v["TCP_TOTAL_CACHE_ACCESSES"] else 1 - v["TCP_CACHE_MISS"] / v["TCP_TOTAL_CACHE_ACCESSES"]
        ),
    )
    add(
        "intensity",
        "FLOP/byte",
        "flops / (fetch_bytes + write_bytes): at L2's memory side",
        mops + valu + rd + wr,
        lambda v: _ratio(
            MOPS_SCALE * sum(v[c] for c in mops) + VALU_FLOPS_SCALE * sum(v[c] for c in valu),
            REQUEST_128 * v[rd[0]]
            + REQUEST_64 * v[rd[1]]
            + REQUEST_32 * v[rd[2]]
            + REQUEST_32 * (v[wr[0]] - v[wr[1]])
            + REQUEST_64 * v[wr[1]],
        ),
    )
    add(
        "intensity_hbm",
        "FLOP/byte",
        "flops / (hbm_read_bytes + hbm_write_bytes)",
        mops + valu + ("TCC_EA0_RDREQ_DRAM_32B", "TCC_EA0_WRREQ_WRITE_DRAM_32B"),
        lambda v: _ratio(
            MOPS_SCALE * sum(v[c] for c in mops) + VALU_FLOPS_SCALE * sum(v[c] for c in valu),
            REQUEST_32 * (v["TCC_EA0_RDREQ_DRAM_32B"] + v["TCC_EA0_WRREQ_WRITE_DRAM_32B"]),
        ),
    )


def _gfx9() -> List[Metric]:
    m: List[Metric] = []
    add = lambda name, unit, formula, inputs, fn: m.append(Metric(name, unit, formula, tuple(inputs), fn))  # noqa: E731
    _gfx9_memory(add)
    _gfx9_flops(add)
    _gfx9_ratios(add)
    return m


_ARCH = {"gfx950": _gfx9, "gfx942": _gfx9}


def metrics(arch: str) -> List[Metric]:
    """The metrics defined for an architecture (gfx950, gfx942), in order; [] for another."""
    f = _ARCH.get(arch)
    return f() if f else []


def evaluate(arch: str, means: Dict[str, float]) -> Dict[str, Optional[float]]:
    """Each metric whose inputs are all in ``means`` (a counter's mean over a kernel's samples, by the
    vendor's name): its value, or None where a ratio's denominator is 0. Metrics missing an input are
    left out."""
    out: Dict[str, Optional[float]] = {}
    for mt in metrics(arch):
        if all(c in means for c in mt.inputs):
            out[mt.name] = mt.fn(means)
    return out


def describe(arch: str) -> List[dict]:
    """The metrics as records carry them: name, unit, formula, inputs."""
    return [{"name": m.name, "unit": m.unit, "formula": m.formula, "inputs": list(m.inputs)} for m in metrics(arch)]


# ---- activity over an interval (the device service's readings, and RUPPELL_COUNTER_SCOPE=step's) -----------------

# compute units, SIMDs and XCCs where a run's meta.json has no agent record of them (runs before 0.12.0),
# for MI350X and MI355X, which are gfx950, and for MI300X, which is gfx942
DEVICE_FALLBACK = {"gfx950": {"cu": 256, "simd": 1024, "xcc": 8}, "gfx942": {"cu": 304, "simd": 1216, "xcc": 8}}

# name, unit, formula: GRBM_COUNT counts every clock and GRBM_GUI_ACTIVE the busy ones, each per XCC (summed
# over them here, so their ratio is their mean); the SQ cycle counters are summed over SEs and XCCs, per SIMD
# (MFMA) or per CU, in cycles: on gfx950 a bf16 GEMM filling the GPU reads SQ_BUSY_CU_CYCLES = 0.92 * elapsed * CUs,
# where the quad-cycles the counter's description names would give 3.7. "elapsed" is GRBM_COUNT / XCCs: the
# interval's clocks.
ACTIVITY = [
    (
        "shader_busy_pct",
        PERCENT,
        "100 * GRBM_SPI_BUSY / GRBM_COUNT (waves in flight, averaged over XCCs); the "
        "device service's reads do not count",
    ),
    (
        "gpu_busy_pct",
        PERCENT,
        "100 * GRBM_GUI_ACTIVE / GRBM_COUNT (the SDK's GPU_UTIL, averaged over XCCs); the "
        "device service's reads count as active",
    ),
    ("cu_busy_pct", PERCENT, "100 * SQ_BUSY_CU_CYCLES / (elapsed * CUs)"),
    (
        "mfma_busy_pct",
        PERCENT,
        "100 * SQ_VALU_MFMA_BUSY_CYCLES / (elapsed * SIMDs): the SDK's MfmaUtil over the interval, not over busy time",
    ),
    ("hbm_read_gbps", "GB/s", "32 * TCC_EA0_RDREQ_DRAM_32B / interval"),
    ("hbm_write_gbps", "GB/s", "32 * TCC_EA0_WRREQ_WRITE_DRAM_32B / interval"),
    ("waves_per_us", "1/us", "SQ_WAVES / interval"),
    ("clock_mhz", "MHz", "elapsed / interval"),
]


def device_scales(arch: str, agents=None) -> Dict[str, int]:
    """CUs, SIMDs and XCCs: the first agent record of the run that has them, else the architecture's."""
    for a in agents or []:
        if isinstance(a, dict) and a.get("cu") and a.get("simd") and a.get("xcc"):
            return {"cu": int(a["cu"]), "simd": int(a["simd"]), "xcc": int(a["xcc"]), "from": "agent"}
    f = DEVICE_FALLBACK.get(arch)
    return {**f, "from": f"{arch} default"} if f else {}


def activity(arch: str, v: Dict[str, float], dt_ns, scales: Dict[str, int]) -> Dict[str, object]:
    """Activity over an interval of ``dt_ns`` from its counters' totals ``v`` (the vendor's names), as ACTIVITY
    defines it: each metric whose counters were read. Scalars give floats (None where a denominator is 0);
    arrays, one interval per element, give arrays (nan there). gfx942 and gfx950 only."""
    import numpy as np

    if arch not in ("gfx950", "gfx942") or not scales:
        return {}
    scalar = np.ndim(dt_ns) == 0 and all(np.ndim(x) == 0 for x in v.values())
    dt = np.asarray(dt_ns, np.float64)
    a = {k: np.asarray(x, np.float64) for k, x in v.items()}
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        count = a.get("GRBM_COUNT")
        if count is not None:
            elapsed = count / scales["xcc"]
            if "GRBM_SPI_BUSY" in a:
                out["shader_busy_pct"] = PCT * a["GRBM_SPI_BUSY"] / count
            if "GRBM_GUI_ACTIVE" in a:
                out["gpu_busy_pct"] = PCT * a["GRBM_GUI_ACTIVE"] / count
            if "SQ_BUSY_CU_CYCLES" in a:
                out["cu_busy_pct"] = PCT * a["SQ_BUSY_CU_CYCLES"] / (elapsed * scales["cu"])
            if "SQ_VALU_MFMA_BUSY_CYCLES" in a:
                out["mfma_busy_pct"] = PCT * a["SQ_VALU_MFMA_BUSY_CYCLES"] / (elapsed * scales["simd"])
            out["clock_mhz"] = elapsed / dt * 1e3
        if "TCC_EA0_RDREQ_DRAM_32B" in a:
            out["hbm_read_gbps"] = 32.0 * a["TCC_EA0_RDREQ_DRAM_32B"] / dt
        if "TCC_EA0_WRREQ_WRITE_DRAM_32B" in a:
            out["hbm_write_gbps"] = 32.0 * a["TCC_EA0_WRREQ_WRITE_DRAM_32B"] / dt
        if "SQ_WAVES" in a:
            out["waves_per_us"] = a["SQ_WAVES"] / dt * 1e3
    if scalar:
        return {k: (float(x) if np.isfinite(x) else None) for k, x in out.items()}
    return {k: np.where(np.isfinite(x), x, np.nan) for k, x in out.items()}
