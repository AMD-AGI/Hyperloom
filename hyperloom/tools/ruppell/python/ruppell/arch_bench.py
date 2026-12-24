# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Measure one GPU's achievable rates and write them as an arch file, in
TraceLens's format (`TraceLens/Agent/Analysis/utils/arch/MI300X.json`: name,
mem_bw_gbps, memory_gb, max_achievable_tflops per matrix_/vector_ dtype), for
roofline times on a GPU without a bundled arch file.

  python3 -m ruppell.arch_bench --name MI350X -o MI350X.json [--device 0] [--quick]

What each number is, the best of several timed trials (HIP events, after a
warmup), on one GPU with nothing else running:
- mem_bw_gbps: the largest of a device-to-device copy (bytes read + written
  per second), a read-only sum, and an 8-row bf16 GEMM streaming a large weight
  once (the weight's bytes per second), the shape of serving's memory-bound
  GEMMs.
- matrix_<dtype>: torch.matmul on square operands (fp16, bf16, fp32 with TF32
  off, fp64), torch._scaled_mm (fp8: e4m3fn, or e4m3fnuz on gfx942),
  torch._int_mm (int8), at several sizes; 2·M·N·K per call.
- vector_<dtype>: a Triton kernel of dependent fused multiply-adds per element
  in registers (fp16, bf16, fp32, fp64); 2 FLOPs per FMA. It is what a plain
  kernel achieves: no packed math is forced. bf16 is computed in fp32
  registers, as bf16 elementwise kernels do; the rate rounded to bf16 after
  every operation is kept beside it, unused.
A dtype the GPU or this torch cannot run is left out, with the reason.
Every trial's time is kept under "ruppell" in the file, beside the GPU's name,
architecture, clocks as reported, and the torch and Triton versions.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from typing import Callable, Dict, List

log = logging.getLogger(__name__)

#: an operand takes at most this many bytes, and at most one part in _FREE_PARTS of the GPU's free memory
_MAX_BYTES = 4 << 30
_FREE_PARTS = 8
_F32_BYTES = 4  # a float32 element's
#: the rows of a decode-shaped GEMM, the shape of serving's memory-bound GEMMs
_DECODE_ROWS = 8
#: an int8 operand's values are drawn from [_INT8_LOW, -_INT8_LOW)
_INT8_LOW = -8
#: the sides of the square operands: a quick run takes the first two, and so does fp64
_MATRIX_SIZES = (4096, 8192, 16384)
#: a quick run's trials (--quick), in every benchmark
_QUICK_TRIALS = 3
#: the calls a trial times and the trials, for the matrix and the vector benchmarks: a quick run's, a full run's
_QUICK_COMPUTE, _FULL_COMPUTE = (3, _QUICK_TRIALS), (10, 5)
_FP32 = "fp32"  # a dtype's key in the arch file, and what bf16's vector math is computed in


def _timed(fn: Callable[[], None], reps: int, trials: int) -> List[float]:
    """Seconds per call, one value per trial."""
    import torch

    fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(trials):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) / 1000.0 / reps)
    return out


def mem_bw(dev, quick: bool) -> dict:
    import torch

    free, _ = torch.cuda.mem_get_info(dev)
    budget = min(_MAX_BYTES, free // _FREE_PARTS)  # the bytes an operand may take
    n = budget // _F32_BYTES * _F32_BYTES
    x = torch.empty(n // _F32_BYTES, dtype=torch.float32, device=dev).uniform_()
    y = torch.empty_like(x)
    reps, trials = (5, _QUICK_TRIALS) if quick else (20, 7)
    copy = _timed(lambda x=x, y=y: y.copy_(x), reps, trials)
    read = _timed(lambda x=x: x.sum(), reps, trials)
    del x, y
    # a decode-shaped GEMM (8 rows) streaming a bf16 weight once: what serving's memory-bound GEMMs reach,
    # above a copy's or a sum's (on MI350X, vLLM's own GEMMs read faster than a sum)
    k = 4096
    nw = max(budget // (2 * k), 1024)
    w = torch.empty(nw, k, dtype=torch.bfloat16, device=dev).uniform_()  # [out, in], as F.linear reads it
    v = torch.empty(_DECODE_ROWS, k, dtype=torch.bfloat16, device=dev).uniform_()
    gemv = _timed(lambda: torch.nn.functional.linear(v, w), reps, trials)
    gb = 2 * k * nw
    best = max(2 * n / min(copy), n / min(read), gb / min(gemv)) / 1e9
    return {"bytes": n, "copy_s": copy, "read_s": read, "gemv_weight_bytes": gb, "gemv_s": gemv, "gbps": round(best, 1)}


def _fp8_dtype(arch: str):
    import torch

    if "gfx942" in arch:
        return getattr(torch, "float8_e4m3fnuz", None)
    return getattr(torch, "float8_e4m3fn", None)


def matrix(dev, arch: str, quick: bool) -> Dict[str, dict]:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    sizes = _MATRIX_SIZES[:2] if quick else _MATRIX_SIZES
    reps, trials = _QUICK_COMPUTE if quick else _FULL_COMPUTE
    res: Dict[str, dict] = {}

    def run(key: str, make: Callable[[int], Callable[[], None]], dims=sizes):
        samples = {}
        try:
            for n in dims:
                fn = make(n)
                samples[n] = _timed(fn, reps, trials)
                del fn
                torch.cuda.empty_cache()
        except Exception as e:  # the GPU or this torch cannot: say so
            log.debug("a benchmark could not run", exc_info=True)
            res[key] = {"error": f"{type(e).__name__}: {e}"[:300], "samples_s": samples}
            return
        # 2·M·N·K a call, with M = N = K = n
        tf = max(2 * n * n * n / min(t) / 1e12 for n, t in samples.items())
        res[key] = {"tflops": round(tf, 1), "samples_s": {str(k): v for k, v in samples.items()}}

    def mm(dtype):
        def make(n):
            a = torch.randn(n, n, device=dev).to(dtype)
            b = torch.randn(n, n, device=dev).to(dtype)
            return lambda: torch.matmul(a, b)

        return make

    for key, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16), (_FP32, torch.float32)):
        run(f"matrix_{key}", mm(dt))
    run("matrix_fp64", mm(torch.float64), dims=sizes[:2])
    f8 = _fp8_dtype(arch)
    if f8 is not None:

        def make8(n):
            a = torch.randn(n, n, device=dev).to(f8)
            b = torch.randn(n, n, device=dev).to(f8).t()  # column-major, as _scaled_mm wants
            one = torch.ones((), device=dev)
            return lambda: torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)

        run("matrix_fp8", make8)
    else:
        res["matrix_fp8"] = {"error": "no float8 dtype in this torch"}

    def make_i8(n):
        a = torch.randint(_INT8_LOW, -_INT8_LOW, (n, n), device=dev, dtype=torch.int8)
        b = torch.randint(_INT8_LOW, -_INT8_LOW, (n, n), device=dev, dtype=torch.int8)
        return lambda: torch._int_mm(a, b)

    run("matrix_int8", make_i8)
    return res


def vector(dev, quick: bool) -> Dict[str, dict]:
    import torch

    try:
        import triton
        import triton.language as tl
    except ImportError as e:
        return {"error": f"no triton: {e}"}

    iters = 512
    block = 1024  # the elements one program of the kernel takes
    # the kernel's two compile-time constants: it takes them from this scope, not as arguments
    ITERS, BLOCK = tl.constexpr(iters), tl.constexpr(block)

    @triton.jit
    def fma_loop(x_ptr, n, a, b, F32: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m)
        if F32:
            x = x.to(tl.float32)
        av = a.to(x.dtype)
        bv = b.to(x.dtype)
        for _ in range(ITERS):
            x = x * av + bv
        tl.store(x_ptr + offs, x.to(x_ptr.dtype.element_ty), mask=m)

    n = 1 << (24 if quick else 26)
    reps, trials = _QUICK_COMPUTE if quick else _FULL_COMPUTE
    res: Dict[str, dict] = {}
    # bf16 in fp32 registers, as bf16 elementwise kernels compute (the GPUs have little bf16 vector math;
    # rounded to bf16 after every operation it is far slower: kept as vector_bf16_rounded, not used)
    for key, dt, f32 in (
        ("fp16", torch.float16, False),
        ("bf16", torch.bfloat16, True),
        ("bf16_rounded", torch.bfloat16, False),
        (_FP32, torch.float32, False),
        ("fp64", torch.float64, False),
    ):
        try:
            x = torch.full((n,), 0.5, dtype=dt, device=dev)
            grid = (triton.cdiv(n, block),)
            t = _timed(lambda: fma_loop[grid](x, n, 0.999, 0.001, F32=f32), reps, trials)
            res[f"vector_{key}"] = {
                "tflops": round(2 * iters * n / min(t) / 1e12, 1),
                "samples_s": t,
                "elements": n,
                "fma_per_element": iters,
                "computed_in": _FP32 if f32 else key,
            }
        except Exception as e:
            log.debug("the vector benchmark could not run", exc_info=True)
            res[f"vector_{key}"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return res


def measure(name: str, device: int = 0, quick: bool = False) -> dict:
    import torch

    dev = torch.device("cuda", device)
    torch.cuda.set_device(dev)
    p = torch.cuda.get_device_properties(dev)
    arch = f"sm_{p.major}{p.minor}" if torch.version.cuda else getattr(p, "gcnArchName", "")
    t0 = time.time()
    bw = mem_bw(dev, quick)
    mat = matrix(dev, arch, quick)
    vec = vector(dev, quick)
    rates = {
        k: v["tflops"]
        for k, v in {**mat, **vec}.items()
        if isinstance(v, dict) and "tflops" in v and not k.endswith("_rounded")
    }
    try:
        import triton

        tv = triton.__version__
    except ImportError:
        tv = None
    return {
        "name": name,
        "mem_bw_gbps": bw["gbps"],
        "memory_gb": round(p.total_memory / 2**30),
        "max_achievable_tflops": rates,
        "ruppell": {
            "what": "measured by ruppell.arch_bench: the best trial of each microbenchmark (see its docstring)",
            "device": {
                "name": p.name or torch.cuda.get_device_name(dev),
                "arch": arch,
                "multiprocessors": p.multi_processor_count,
                "clock_rate_khz": getattr(p, "clock_rate", None),
                "index": device,
            },
            "host": platform.node(),
            "torch": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
            "cuda": torch.version.cuda,
            "triton": tv,
            "quick": quick,
            "seconds": round(time.time() - t0, 1),
            "mem_bw": bw,
            "matrix": mat,
            "vector": vec,
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ruppell.arch_bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True, help="the arch file's name, e.g. MI350X")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="fewer sizes and trials (a smoke test)")
    a = ap.parse_args(argv)
    r = measure(a.name, a.device, a.quick)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(r, f, indent=2)
    print(json.dumps({k: r[k] for k in ("name", "mem_bw_gbps", "memory_gb", "max_achievable_tflops")}))
    errs = {
        k: v["error"]
        for part in ("matrix", "vector")
        for k, v in r["ruppell"][part].items()
        if isinstance(v, dict) and "error" in v
    }
    if errs:
        print("not measured:", json.dumps(errs), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
