# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of backward attribution (training), on a synthetic run (no GPU).

    PYTHONPATH=python python3 tests/test_backward_offline.py

A training run launches backward kernels where no module hook runs: from
autograd's engine thread with no scope, or from the calling thread with only the
coarse scope of the code that called backward(). The CPU op tree records each op's
autograd sequence number (RUPPELL_OP_SEQ): a forward op with the scope it ran
in, a backward function with its number. The analysis gives a backward kernel
the scope "bwd:<forward scope>" of the forward op its enclosing backward
function differentiates, or "bwd:op:<backward function>" when that forward op
ran outside any scope, and leaves kernels outside any backward function alone.
"""

import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

from test_offline import A, D, LAUNCH_OP, make

from ruppell.engine import HOW_BACKWARD, analyze_run
from ruppell.export.chrome import build

O = struct.Struct("<4Q2I")  # ruppell_op_rec: t0, t1, thread_id, id, kind, depth
ATEN, SCOPE, SEQ = 1, 2, 3
MAIN, AUTOGRAD = 11, 22


def add_backward(path):
    with open(os.path.join(path, "kernels.tsv"), "a") as f:
        f.write("7\tk_bwd_mm\n8\tk_bwd_add\n9\tk_loose\n10\tk_bwd_buf\n11\tk_allreduce\n")
    sigs = {
        20: {"name": "aten::mm"},
        21: {"name": "MmBackward0"},
        22: {"name": "aten::mm"},
        23: {"name": "AddBackward0"},
        24: {"name": "aten::add"},
        25: {"name": "autograd::engine::evaluate_function: MmBackward0"},
        26: {"name": "autograd::engine::evaluate_function: torch::autograd::AccumulateGrad"},
    }
    with open(os.path.join(path, "ops.tsv"), "w") as f:
        f.writelines(f"{k}\t{json.dumps(v)}\n" for k, v in sigs.items())
    disp, api, ops = [], [], []
    t, corr, did = 10_000_000, 50_000, 9000
    # forward: aten::mm in scope 2 (layers.0.fc1) with sequence number 77, and
    # aten::add outside any scope with sequence number 99
    ops.append(O.pack(t, t + 100, MAIN, 20, ATEN, 0))
    ops.append(O.pack(t, 77, MAIN, 2, SEQ, 0))
    ops.append(O.pack(t + 200, t + 300, MAIN, 24, ATEN, 0))
    ops.append(O.pack(t + 200, 99, MAIN, 0, SEQ, 0))
    # backward on the autograd thread: MmBackward0 (seq 77), inside autograd's
    # wrapper, launches k_bwd_mm inside an inner aten::mm, and the wrapper then
    # launches k_bwd_buf after the node (the input-buffer add); AddBackward0
    # (seq 99, no wrapper) launches k_bwd_add; AccumulateGrad's wrapper (no node,
    # no sequence number) launches k_allreduce (DDP's post-hook); one kernel
    # launched outside any backward function stays unattributed
    b = t + 10_000
    ops.append(O.pack(b - 50, b + 1500, AUTOGRAD, 25, ATEN, 0))
    ops.append(O.pack(b, b + 1000, AUTOGRAD, 21, ATEN, 1))
    ops.append(O.pack(b, 77, AUTOGRAD, MAIN, SEQ, 1))
    ops.append(O.pack(b + 100, b + 900, AUTOGRAD, 22, ATEN, 2))
    ops.append(O.pack(b + 3000, b + 3600, AUTOGRAD, 26, ATEN, 0))
    # k_bwd_mm and k_allreduce carry the coarse scope of the code that called
    # backward() (scope 5, as DLRMv4's pipeline._backward): the backward
    # function's scope replaces it
    for k, (lt0, kid, ext) in enumerate(
        [(b + 200, 7, 5), (b + 2100, 8, 0), (b + 5000, 9, 0), (b + 1200, 10, 0), (b + 3100, 11, 5)]
    ):
        corr += 1
        api.append(A.pack(corr, ext, lt0, lt0 + 20, AUTOGRAD, 1, LAUNCH_OP))
        disp.append(D.pack(corr, ext, lt0 + 500, lt0 + 900, kid, did, 2, 7, AUTOGRAD, 64, 1, 1, 64, 1, 1))
        did += 1
    ops.append(O.pack(b + 2000, b + 2500, AUTOGRAD, 23, ATEN, 0))
    ops.append(O.pack(b + 2000, 99, AUTOGRAD, MAIN, SEQ, 1))
    for name, recs in [("dispatch.bin", disp), ("api.bin", api), ("ops.bin", ops)]:
        with open(os.path.join(path, name), "ab") as f:
            f.write(b"".join(recs))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        run = os.path.join(tmp, "train")
        make(run, replays=2)
        add_backward(run)
        res = analyze_run(run)
        a = res["analyses"][0]
        d = a.proc.d
        by_kernel = {}
        for i in range(len(d)):
            name = a.kernel_name[int(d["kernel_id"][i])]
            by_kernel[name] = (a.scope_name(int(a.scope[i])) if a.scope[i] > 0 else None, int(a.how[i]))
        assert by_kernel["k_bwd_mm"] == ("bwd:layers.0.fc1", HOW_BACKWARD), by_kernel["k_bwd_mm"]
        assert by_kernel["k_bwd_add"] == ("bwd:op:AddBackward0", HOW_BACKWARD), by_kernel["k_bwd_add"]
        assert by_kernel["k_bwd_buf"] == ("bwd:layers.0.fc1", HOW_BACKWARD), by_kernel["k_bwd_buf"]
        assert by_kernel["k_allreduce"] == ("bwd:op:torch::autograd::AccumulateGrad", HOW_BACKWARD), by_kernel[
            "k_allreduce"
        ]
        assert by_kernel["k_loose"][0] is None, by_kernel["k_loose"]
        # the forward kernels keep their own scopes
        assert by_kernel["k_fc1"][0] == "layers.0.fc1", by_kernel["k_fc1"]
        link = a.report["backward_link"]
        assert link == {
            "backward_functions": 2,
            "wrappers": 2,
            "forward_ops_with_scope": 1,
            "kernels_by_forward_scope": 2,
            "kernels_by_backward_op": 2,
        }, link
        assert a.report["attributed_by"].get("backward") == 4, a.report["attributed_by"]
        # the Chrome export draws aten ops and scopes, never the sequence-number records
        ev = build(run)["traceEvents"]
        host = [e for e in ev if e.get("cat") in ("cpu_op", "scope") and e.get("ph") == "X"]
        assert host and all(e["dur"] >= 0 for e in host), [e for e in host if e["dur"] < 0][:2]
        assert sum(1 for e in host if e["cat"] == "cpu_op") == 7, len(host)
    print("backward attribution offline: OK")


if __name__ == "__main__":
    main()
