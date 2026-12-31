# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The CPU op tree's op arguments against the torch profiler's, on the same ops.

Builds runtime/src/cpu_ops.cpp against this Python's torch (runtime/build_cpu_ops.sh;
needs g++ and torch's headers), registers it with Python callbacks standing in for
the platform tool, and runs a set of ops under torch.profiler with record_shapes at
the same time. For every op both saw, ruppell's signature must carry the same
`Input Dims`, `Input type`, `Input Strides` and `Concrete Inputs` as the profiler's
trace (the four fields TraceLens's perf models read).

  python3 tests/test_cpu_op_args_offline.py      (CPU only; skips without g++ or torch)
"""

import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("cpu op args offline: skipped (no torch)")
        return
    if not shutil.which("g++"):
        print("cpu op args offline: skipped (no g++)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, RUPPELL_BUILD=tmp, PYTHON=sys.executable)
        r = subprocess.run(
            ["bash", os.path.join(ROOT, "runtime", "build_cpu_ops.sh")], env=env, capture_output=True, text=True
        )
        assert r.returncode == 0, r.stderr[-3000:]
        lib = ctypes.CDLL(os.path.join(tmp, "libruppell_cpu_ops.so"))

        defs = {}
        clock = [0]
        ENTER = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32))
        EXIT = ctypes.CFUNCTYPE(None, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32)
        DEFINE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_char_p)

        def enter(depth):
            clock[0] += 1
            return clock[0]

        def define(sig, text):
            defs[int(sig)] = json.loads(text.decode())
            return 0

        cb = (ENTER(enter), EXIT(lambda s, t, d: None), DEFINE(define))
        lib.ruppell_cpu_ops_start.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
        lib.ruppell_cpu_ops_stop.restype = ctypes.c_int

        torch.manual_seed(0)
        a, b = torch.randn(8, 16), torch.randn(32, 16)
        x = torch.randn(2, 3, 10, 10)
        w = torch.randn(4, 3, 3, 3)
        q, k, v = (torch.randn(1, 2, 6, 8) for _ in range(3))
        nc = torch.randn(6, 10)[:, ::2]  # a non-contiguous view

        def ops():
            torch.mm(a, b.t())  # a transposed operand: its strides
            torch.addmm(torch.zeros(8, 32), a, b.t(), beta=0.5, alpha=2.0)
            F.conv2d(x, w, stride=2, padding=1)  # int lists
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.cat([a, a], dim=0)  # a tensor list
            a.narrow(1, 2, 5)
            torch.clamp(nc, min=0.1)  # a double
            torch.softmax(nc, dim=-1)
            nc.contiguous()
            torch.zeros(0).view(-1)

        assert (
            lib.ruppell_cpu_ops_start(
                ctypes.cast(cb[0], ctypes.c_void_p),
                ctypes.cast(cb[1], ctypes.c_void_p),
                ctypes.cast(cb[2], ctypes.c_void_p),
                1,
            )
            == 0
        )
        try:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
                ops()
            # a dynamic shape stays dynamic with the recorder on (a torch from 2.14 raises ConstraintViolationError if not)
            tokens = torch.randn(64, 7)
            torch._dynamo.mark_dynamic(tokens, 0)
            torch.compile(torch.trunc, backend="aot_eager")(tokens)
        finally:
            lib.ruppell_cpu_ops_stop()
        trace = os.path.join(tmp, "torch.json")
        prof.export_chrome_trace(trace)
        tev = [
            e
            for e in json.loads(Path(trace).read_text())["traceEvents"]
            if e.get("cat") == "cpu_op" and "Input Dims" in (e.get("args") or {})
        ]

        ours = {}
        for d in defs.values():
            ours.setdefault((d["name"], json.dumps(d.get("dims"))), []).append(d)
        checked, bad, seen = 0, [], set()
        for e in tev:
            a_ = e["args"]
            cands = ours.get((e["name"], json.dumps(a_["Input Dims"])), [])
            if not cands:
                continue
            want = {
                "types": a_["Input type"],
                "strides": a_.get("Input Strides"),
                "concrete": a_.get("Concrete Inputs"),
            }
            got = [{"types": c["types"], "strides": c.get("strides"), "concrete": c.get("concrete")} for c in cands]
            checked += 1
            seen.add(e["name"])
            if want not in got:
                bad.append((e["name"], want, got))
        for name, want, got in bad[:5]:
            print("MISMATCH", name, "\n  torch  ", want, "\n  ruppell", got)
        must = {
            "aten::mm",
            "aten::addmm",
            "aten::convolution",
            "aten::cat",
            "aten::narrow",
            "aten::clamp",
            "aten::_softmax",
            "aten::scaled_dot_product_attention",
        }
        assert must <= seen, sorted(must - seen)
        assert not bad, f"{len(bad)} of {checked} ops differ"
        mm = next(d for d in defs.values() if d["name"] == "aten::mm")
        assert mm["strides"] == [[16, 1], [1, 16]], mm  # the transposed operand
        conv = next(d for d in defs.values() if d["name"] == "aten::convolution")
        assert conv["concrete"][3] == "[2, 2]" and conv["types"][3] == "ScalarList", conv
        print(
            f"cpu op args offline: {checked} ops checked against torch {torch.__version__}'s profiler, "
            f"{len(seen)} distinct, 0 differ"
        )


if __name__ == "__main__":
    main()
