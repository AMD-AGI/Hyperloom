# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of birdeye, ruppell's basic built-in report (no GPU).

    PYTHONPATH=python python3 tests/test_birdeye_offline.py

(a) The GPU timeline's arithmetic on intervals with known overlap, idle,
    communication and copies, exactly; the same inside steps (clipped to each
    step's period), the steps table, op invocations' direct time, and the
    collectives' alignment across ranks (transfer, waiting, start skew).
(b) The kernel-name category map on names from real traces (the PyTorch demo,
    MI350 DSV4.1 and DLRMv4 runs).
(c) Every reader on small inputs: a ruppell run (two ranks, engine steps), its
    Chrome trace and its PyTorch-profiler export (which must give the same
    numbers as the run), a rocprofv3 kernel trace, a PyTorch profiler trace
    (plain and gzipped); the compare and the CLI.

Exits nonzero on any failure.
"""

import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import numpy as np

from ruppell.birdeye import load, run
from ruppell.birdeye.analyses import analyze, dumps, timeline_ns, union_ns
from ruppell.classify import categorize
from ruppell.birdeye.compare import compare
from ruppell.birdeye.readers import (
    KIND_KERNEL,
    KIND_MEMCPY,
    LAUNCH_EAGER,
    LAUNCH_GRAPH,
    Builder,
    read_json,
)

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    if not cond:
        print("FAIL:", what)


def close(a, b, rel=1e-9, abs_=1e-12):
    return a is not None and b is not None and abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    return float(x) if x not in ("", None) else None


# ---- (a) arithmetic ----------------------------------------------------------------------------


def table_two_ranks():
    """Rank 0: computation [0,10) and [5,15) (one aten::mm invocation),
    communication [12,20) and [30,35), copies [18,25) and [40,42). Steps:
    0 = [0,20) decode, 1 = [28,45) prefill. Rank 1: the same, its
    collectives at [13,23) and [30,34)."""
    b = Builder(
        {"format": "test", "source": "synthetic", "same_clock": True, "coverage": [], "notes": [], "op_tree": True}
    )
    names = ["gemm_kernel", "ncclDevKernel_AllReduce_Sum", "Memcpy DtoD"]
    for r, comm in ((0, [(12, 20), (30, 35)]), (1, [(13, 23), (30, 34)])):
        iv = [
            (0, 10, 0, 0, 0, 0),
            (5, 15, 0, 0, 0, 0),
            (comm[0][0], comm[0][1], 1, KIND_KERNEL, -1, 0),
            (18, 25, 2, KIND_MEMCPY, 1, 0),
            (comm[1][0], comm[1][1], 1, KIND_KERNEL, -1, 1),
            (40, 42, 2, KIND_MEMCPY, 1, 1),
        ]
        b.add(
            {"rank": r},
            len(iv),
            names=names,
            name_idx=[x[2] for x in iv],
            start=[x[0] for x in iv],
            end=[x[1] for x in iv],
            kind=[x[3] for x in iv],
            step=[x[5] for x in iv],
            ops=["aten::mm", "aten::copy_"],
            op_idx=[x[4] for x in iv],
            inst=[0, 0, 1, 2, 3, 4],
            launch=[LAUNCH_EAGER] * 6,
            linked=[True] * 6,
            steps=[
                {"step": 0, "start": 0, "end": 20, "fields": {"phase": "engine", "kind": "decode"}},
                {"step": 1, "start": 28, "end": 45, "fields": {"phase": "engine", "kind": "prefill"}},
            ],
        )
    return b.build()


def test_arithmetic():
    s = np.array([0, 5, 12, 30, 18, 40], np.int64)
    e = np.array([10, 15, 20, 35, 25, 42], np.int64)
    cls = np.array([0, 0, 1, 1, 2, 2], np.int8)
    tl = timeline_ns(s, e, cls)
    want = {
        "computation_time": 15,
        "exposed_comm_time": 10,
        "exposed_memcpy_time": 7,
        "busy_time": 32,
        "idle_time": 10,
        "total_time": 42,
        "total_comm_time": 13,
        "total_memcpy_time": 9,
    }
    check(tl == want, f"timeline arithmetic {tl}")
    check(
        tl["computation_time"] + tl["exposed_comm_time"] + tl["exposed_memcpy_time"] + tl["idle_time"]
        == tl["total_time"],
        "timeline identity",
    )
    # [0,6) and [5,8) overlap, [10,20) and [20,30) touch: [0,8) and [10,30)
    u = union_ns([5, 0, 20, 10], [8, 6, 30, 20])
    check(u == {0: 28}, f"union of touching, overlapping and unordered intervals {u}")
    u = union_ns([0, 0, 0, 5], [10, 4, 10, 6])
    check(u == {0: 10}, f"union of nested and equal intervals {u}")
    u = union_ns([0, 5, 100, 0], [10, 15, 101, 2], [7, 7, 3, 3])
    check(u == {3: 3, 7: 15}, f"union per group {u}")
    # across the 1 ms buckets the unions are folded in: split at their edges, summed back exactly
    ms = 1_000_000
    u = union_ns([0, ms, 2 * ms - 5, 3 * ms + 7, 2 * ms], [ms, 2 * ms, 3 * ms + 9, 5 * ms, 2 * ms + 1])
    check(u == {0: 5 * ms}, f"union across buckets: touching at an edge, spanning several {u}")
    u = union_ns([ms - 1, 4 * ms + 2], [ms + 1, 4 * ms + 3])
    check(u == {0: 3}, f"union across buckets: an interval astride an edge, one far away {u}")
    tlb = timeline_ns([0, ms // 2, 3 * ms], [2 * ms, 3 * ms, 3 * ms + 10], [0, 1, 2])
    check(
        tlb["computation_time"] == 2 * ms
        and tlb["exposed_comm_time"] == ms
        and tlb["exposed_memcpy_time"] == 10
        and tlb["busy_time"] == 3 * ms + 10
        and tlb["idle_time"] == 0,
        f"timeline across buckets {tlb}",
    )

    t = table_two_ranks()
    res = analyze(t, comm="ruppell")
    sh = res["sheets"]
    tl0 = {r[1]: r[2] for r in sh["gpu_timeline"].rows if r[0] == "rank 0"}
    check(all(close(tl0[k], v / 1e6) for k, v in want.items()), f"gpu_timeline sheet, rank 0: {tl0}")
    mean = {r[1]: r[2] for r in sh["gpu_timeline"].rows if r[0] == "mean"}
    # rank 1: comm [13,23) and [30,34): comm 14, exposed comm [15,23) + [30,34) = 12, copies [18,25) minus
    # comp and comm -> [23,25) = 2, + [40,42) = 2 -> 4; busy [0,25) + [30,34) + [40,42) = 31
    check(
        close(mean["exposed_comm_time"], (10 + 12) / 2 / 1e6) and close(mean["busy_time"], (32 + 31) / 2 / 1e6),
        f"gpu_timeline mean over ranks {mean}",
    )
    by = {(r[0], r[1], r[3]): r[4] for r in sh["gpu_timeline_by_step_kind"].rows}
    check(
        close(by[("rank 0", "decode", "computation_time")], 15e-6)
        and close(by[("rank 0", "decode", "exposed_comm_time")], 5e-6)
        and close(by[("rank 0", "decode", "exposed_memcpy_time")], 0.0)
        and close(by[("rank 0", "decode", "idle_time")], 0.0)
        and close(by[("rank 0", "decode", "total_time")], 20e-6),
        "timeline inside decode steps (clipped)",
    )
    check(
        close(by[("rank 0", "prefill", "exposed_comm_time")], 5e-6)
        and close(by[("rank 0", "prefill", "exposed_memcpy_time")], 2e-6)
        and close(by[("rank 0", "prefill", "idle_time")], 10e-6)
        and close(by[("rank 0", "prefill", "total_time")], 17e-6),
        "timeline inside prefill steps",
    )
    st = {(r[0], r[1]): r for r in sh["steps"].rows}
    d0, p0 = st[("rank 0", "decode")], st[("rank 0", "prefill")]
    check(
        d0[2] == 1 and close(d0[4], 0.020) and close(d0[7], 0.020) and close(d0[8], 1.0) and close(d0[9], 3.0),
        f"steps table, decode {d0}",
    )
    check(close(p0[7], 0.007) and close(p0[8], 7 / 17) and close(p0[9], 1.0), f"steps table, prefill {p0}")
    ops = {r[0]: r for r in sh["ops_summary"].rows}
    # one aten::mm invocation of two overlapping kernels: its union, 15 ns; collectives excluded
    check(
        close(ops["aten::mm"][1], 0.015)
        and ops["aten::mm"][3] == 1
        and close(ops["aten::copy_"][1], 0.009)
        and ops["aten::copy_"][3] == 2
        and set(ops) == {"aten::mm", "aten::copy_"},
        f"ops_summary {ops}",
    )
    oc = {r[0]: r for r in sh["ops_summary_by_category"].rows}
    check(set(oc) == {"GEMM", "memcpy"} and close(oc["GEMM"][2], 15e-6), f"ops_summary_by_category {oc}")
    ks = {(r[1], r[2]): r for r in sh["kernel_summary"].rows}
    check(
        ks[("aten::mm", "gemm_kernel")][0] == "GEMM"
        and ks[("aten::mm", "gemm_kernel")][5] == 2
        and ks[("runtime", "ncclDevKernel_AllReduce_Sum")][0] == "comm"
        and len(ks) == 2,
        f"kernel_summary parents and categories {list(ks)}",
    )
    co = sh["coll_analysis"].rows[0]
    # aligned per step: min(8, 10) + min(5, 4) = 12 transfer; waiting (2 + 1) / 2 ranks; skew 1 and 0
    check(
        co[7] == 2 and close(co[8], 0.012) and close(co[9], 0.0015) and close(co[11], 0.0005) and close(co[12], 0.001),
        f"coll_analysis alignment {co}",
    )
    hist = sh["short_kernel_histogram"].rows
    check(sum(r[2] for r in hist) == 4, "short-kernel histogram counts every kernel under the threshold")
    tlc = {r[1]: r[2] for r in analyze(t, comm="tracelens")["sheets"]["gpu_timeline"].rows if r[0] == "rank 0"}
    check(close(tlc["total_comm_time"], 13e-6), "TraceLens's names find nccl too")


# ---- (b) categories ------------------------------------------------------------------------------

REAL_NAMES = [
    # MI350 (ROCm): DSV4.1 and DLRMv4
    ("void vllm::cross_device_reduce_1stage<__hip_bfloat16, 4>(vllm::RankData*, vllm::RankSignals, int)", "comm"),
    ("aiter::cross_device_reduce_2stage", "comm"),
    ("_mxfp8_linear_kernel", "GEMM"),
    ("mfma_moe1_silu_mul", "MoE"),
    ("aiter::fused_moe_", "MoE"),
    ("__amd_rocclr_copyBuffer", "memcpy"),
    ("__amd_rocclr_fillBufferAligned.kd", "memset"),
    ("aiter::add_rmsnorm_quant_kernel", "norm"),
    ("rmsnorm_mxfp8_quant_kernel_BLOCK_SIZE_KQ_2048_BLOCK_SIZE_KK_512_QUANT_BLOCK_SIZE_32", "norm"),
    ("_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle", "attention"),
    ("Cijk_Alik_Bljk_BBS_BH_MT128x128x64_MI16x16x1_SN_1LDSB1", "GEMM"),
    ("mscclKernel_Sum_int64_t", "comm"),
    ("triton_poi_fused_add_bitwise_and_bitwise_not_0", "triton"),
    ("_quantize_amax_kernel", "elementwise"),
    # sampling is not MoE routing; copies by name
    ("flashinfer::sampling::TopKTopPSamplingFromProbKernel<1024u>", "reduce"),
    ("void at::native::(anonymous namespace)::cunn_SoftMaxForward<4, float, float, float>", "reduce"),
    ("Memcpy DtoD", "memcpy"),
    ("Memset", "memset"),
    # MI355X (ROCm), served models on SGLang: names that say a top-k, a reduce or a GEMM for another reason
    ("_topk_topp_kernel", "reduce"),  # a sampler's top-k and top-p
    ("fast_topk_transform_fused", "attention"),  # the attention indexer's top-k and index transforms
    ("topk_topk_transform_paged_v2", "attention"),
    ("top_k_per_row_decode", "attention"),
    ("_quantize_fp4_indexer", "attention"),  # the indexer's own kernels go with it
    ("_pa_decode_sparse_kernel", "attention"),  # sparse paged decode says neither attn nor mla
    ("_aiter_sparse_decode_reduce", "attention"),  # and its reduce step is not a reduction
    (
        "void topkGatingSoftmax<4, 256, 4, 8, int>(float const*, bool const*, float*, int, int*, int*, int)",
        "MoE",
    ),  # a bare top-k is still MoE routing
    ("_router_gemv_split_k", "MoE"),  # the router's GEMV and gate
    ("_router_gate", "MoE"),
    ("_hc_mix_reduce_sinkhorn_vec", "other"),  # a hyper-connection mix: no class of its own, not a reduce
    ("void hc_prenorm_gemm_impl<4u, 4096u>", "GEMM"),  # while its GEMM stays one
]

# Names of a form, where no trace at hand gives the kernel's own: what each form must give
FORMS = [
    ("grouped_gemm_kernel", "GEMM"),  # a grouped GEMM is a GEMM, as aten::_grouped_mm is
    ("fused_moe_grouped_gemm", "MoE"),  # unless the name says MoE
    ("mxfp8_gemv_kernel", "GEMM"),  # a GEMV is one too
    ("fused_gemm_sqrsum_kernel", "norm"),  # a fused norm that names the GEMM before it
    ("igemm_fwd_gtcx2_nhwc_fp16_bx0_ex1_bt256x64x64", "conv"),  # an implicit-GEMM convolution is not a GEMM
    # a sampler's kernels that say sample, sampled or topp between underscores (served runs, MI350)
    ("_ZN5aiter20greedy_sample_kernelIfLi1024ELi16EEEvPKT_Piii", "reduce"),
    ("_gumbel_sample_kernel", "reduce"),
    ("_topp_sb_step_kernel", "reduce"),
    ("_combine_sampled_and_draft_tokens_kernel", "reduce"),
    ("_get_num_sampled_and_rejected_kernel", "reduce"),
    ("_temperature_kernel", "other"),  # its name says nothing of a sampler: its scope does
    ("hc_boundary_kernel", "other"),
    # expert-parallel dispatch and combine are traffic between ranks
    ("void deep_ep::intranode::dispatch<8>(int*, long*, int)", "comm"),
    ("void deep_ep::intranode::cached_notify_combine<8>(int*, int*)", "comm"),
    ("ep_dispatch_kernel", "comm"),
    ("ep_combine_fused", "comm"),
    ("step_combine_kernel", "other"),  # "ep" inside another word is not expert parallel
    ("early_stopping_kernel", "other"),  # "topp" inside another word is not a sampler's top-p
    ("resample_kernel", "other"),  # nor is "sample" inside another word
    # convolution, state-space and loss have classes of their own
    ("conv2d_fwd_kernel", "conv"),
    ("winograd_3x3_kernel", "conv"),
    ("mamba_selective_scan_fwd_kernel", "state-space"),
    ("selective_scan_kernel", "state-space"),
    ("cunn_ClassNLLCriterion_updateOutput_kernel", "loss"),
    ("nll_loss_forward_reduce_cuda_kernel_2d", "loss"),
    ("cross_entropy_fused_kernel", "loss"),
    ("log_softmax_forward_kernel", "reduce"),  # the softmax before a loss is a reduction, as anywhere
    ("deep_gemm_kernel", "GEMM"),
]


def test_by_step_kind():
    """Time by step kind, weighted to every step of the kind, on a table as a sampled run (RUPPELL_DETAIL=K/N)
    gives it: the steps are the traced ones, and every recorded step is in all_steps.
    - Decode: 6 steps recorded, 3 traced (0, 2 and 5; no kernel ran in step 5), with a GEMM of 10 ns in step 0
      and in step 2, and a collective of 6 ns in step 2. So decode's GEMM is 20/3 ns a traced step and 40
      weighted; its collective 2 a step and 12.
    - Prefill: 1 step, traced, with a GEMM of 30 ns: 30 weighted.
    - Mixed: 2 steps recorded, never traced: no row, and named.
    - A kernel outside every step is in neither table."""
    info = {"format": "test", "source": "synthetic", "same_clock": True, "coverage": [], "notes": [], "op_tree": False}
    names = ["gemm_kernel", "ncclDevKernel_AllReduce_Sum"]
    iv = [(0, 10, 0, 0), (40, 50, 0, 2), (50, 56, 1, 2), (120, 150, 0, 6), (200, 207, 0, -1)]  # start, end, name, step
    kinds = ["decode"] * 6 + ["prefill"] + ["mixed"] * 2
    traced = (0, 2, 5, 6)
    steps = [
        {
            "step": i,
            "start": 20 * i,
            "end": 20 * i + 19 + (16 if i == 6 else 0),
            "fields": {"phase": "engine", "kind": kinds[i]},
        }
        for i in traced
    ]
    every = {
        "step": np.arange(len(kinds)),
        "kind": kinds,
        "phase": ["engine"] * len(kinds),
        "host_begin": 1000 + 20 * np.arange(len(kinds)),
        "host_end": 1015 + 20 * np.arange(len(kinds)),
        "traced": np.array([i in traced for i in range(len(kinds))]),
        "fields": [json.dumps({"phase": "engine", "kind": k}) for k in kinds],
    }

    def table(all_steps, steps):
        b = Builder(dict(info))
        b.add(
            {"rank": 0},
            len(iv),
            names=names,
            name_idx=[x[2] for x in iv],
            start=[x[0] for x in iv],
            end=[x[1] for x in iv],
            kind=[KIND_KERNEL] * len(iv),
            step=[x[3] for x in iv],
            ops=[],
            op_idx=[-1] * len(iv),
            inst=list(range(len(iv))),
            launch=[LAUNCH_EAGER] * len(iv),
            linked=[True] * len(iv),
            steps=steps,
            all_steps=all_steps,
        )
        return b.build()

    res = analyze(table(every, steps))
    sheet = res["sheets"]["category_by_step_kind"]
    check(
        sheet.columns[2:5] == ["steps", "steps traced", "steps with kernels"],
        f"the step counts' columns {sheet.columns[2:5]}",
    )
    cat = {(r[0], r[1]): r for r in sheet.rows}
    comm = next(c for (k, c) in cat if k == "decode" and c != "GEMM")
    g, c, pf = cat[("decode", "GEMM")], cat[("decode", comm)], cat[("prefill", "GEMM")]
    check(
        g[2:5] == [6, 3, 2] and close(g[5], 2 / 3) and close(g[6], 0.020 / 3) and close(g[7], 40e-6),
        f"decode GEMM: 6 steps recorded, 3 traced, 2 with kernels, 20/3 ns a traced step, 40 ns weighted {g[2:8]}",
    )
    check(
        c[2:5] == [6, 3, 2] and close(c[5], 1 / 3) and close(c[6], 0.002) and close(c[7], 12e-6),
        f"decode collective: 2 ns a traced step, 12 ns weighted {c[2:8]}",
    )
    check(
        pf[2:5] == [1, 1, 1] and close(pf[6], 0.030) and close(pf[7], 30e-6),
        f"prefill GEMM: a kind traced in full keeps its sum {pf[2:8]}",
    )
    check(
        close(g[8], 100 * 40 / 52)
        and close(g[9], 100 * 40 / 82)
        and close(pf[8], 100.0)
        and close(pf[9], 100 * 30 / 82),
        "the shares are of the weighted time: of the kind, and of every kind",
    )
    check(
        len(cat) == 3 and close(sum(r[7] for r in cat.values()), 82e-6),
        "a kernel outside every step is in neither table",
    )
    ker = res["sheets"]["kernel_by_step_kind"].rows
    check(
        [(r[0], r[2]) for r in ker] == [("decode", "gemm_kernel"), ("prefill", "gemm_kernel"), ("decode", names[1])]
        and close(ker[0][8], 40e-6)
        and ker[0][1] == "GEMM",
        f"by kernel: the same weights, largest first {[(r[0], r[2]) for r in ker]}",
    )
    ksheet = res["sheets"]["kernel_by_step_kind"]
    ops_by_kind = {}
    for r in res["sheets"]["op_by_step_kind"].rows:
        ops_by_kind.setdefault(r[0], set()).add(r[1])
    check(
        ksheet.columns[-1] == "op" and all(r[-1] in ops_by_kind[r[0]] for r in ker),
        f"by kernel: the last column is the op most of the kernel's time runs under, an op of its step kind "
        f"({sorted({r[-1] for r in ker})})",
    )
    plain = {r[0]: r[2] for r in res["sheets"]["category_summary"].rows}
    check(
        close(plain["GEMM"], 0.057),
        "the plain category table still sums the sample (57 ns of GEMM), the step-less kernel included",
    )
    s = res["summary"]
    check(
        "mixed (2 steps)" in sheet.note and s["step_kinds_never_traced"] == {"mixed": 2},
        f"a kind recorded and never traced has no row, and is named ({sheet.note})",
    )
    check(
        (s["steps_recorded"], s["steps_traced"], s["engine_steps_recorded"], s["engine_steps_traced"]) == (9, 4, 9, 4),
        "the summary counts the rank's recorded and traced steps",
    )
    st = {r[1]: r for r in res["sheets"]["steps"].rows}
    rec = res["sheets"]["steps"].col("steps recorded")
    check(
        (st["decode"][2], st["decode"][3], st["decode"][rec]) == (3, 2, 6)
        and st["prefill"][rec] == 1
        and "mixed" not in st,
        f"the steps table: decode's 3 traced steps, 2 with kernels, of 6 recorded {st['decode'][2:4] + [st['decode'][rec]]}",
    )
    # a table that has its traced steps and nothing of the others (a Chrome trace, a profiler's, one made by
    # hand): the weight is 1, and a traced step in which no kernel ran still counts as a step
    res1 = analyze(table(None, steps))
    g1 = {(r[0], r[1]): r for r in res1["sheets"]["category_by_step_kind"].rows}[("decode", "GEMM")]
    check(
        g1[2:5] == [3, 3, 2]
        and close(g1[6], 0.020 / 3)
        and close(g1[7], 20e-6)
        and "step_kinds_never_traced" not in res1["summary"],
        f"without the recorded steps the weight is 1: decode's GEMM is its plain sum {g1[2:8]}",
    )
    # Step ids of any size, on more than one rank: an adapter numbers its named startup steps from 2**40, and a
    # rank's engine step 3 is not its named step 2**40 + 3, nor another rank's. Each rank: decode steps 3
    # (traced) and 4 (not), and the named step (traced)
    named = (1 << 40) + 3
    b = Builder(dict(info))
    for rank in (0, 1):
        ivr = [(0, 10, 3), (40, 47, named)]
        st2 = [
            {"step": 3, "start": 0, "end": 19, "fields": {"phase": "engine", "kind": "decode"}},
            {"step": named, "start": 40, "end": 59, "fields": {"phase": "load_model"}},
        ]
        ev = {
            "step": np.array([3, 4, named]),
            "kind": ["decode", "decode", "load_model"],
            "phase": ["engine", "engine", "load_model"],
            "host_begin": np.array([1000, 1020, 1040]),
            "host_end": np.array([1019, 1039, 1059]),
            "traced": np.array([True, False, True]),
            "fields": ["{}"] * 3,
        }
        b.add(
            {"rank": rank},
            2,
            names=names,
            name_idx=[0, 0],
            start=[x[0] for x in ivr],
            end=[x[1] for x in ivr],
            kind=[KIND_KERNEL] * 2,
            step=[x[2] for x in ivr],
            ops=[],
            op_idx=[-1, -1],
            inst=[0, 1],
            launch=[LAUNCH_EAGER] * 2,
            linked=[True] * 2,
            steps=st2,
            all_steps=ev,
        )
    t2 = b.build()
    for rank in (0, 1):
        r2 = {r[0]: r[2:4] for r in analyze(t2, rank=rank)["sheets"]["category_by_step_kind"].rows}
        check(
            r2 == {"decode": [2, 1], "load_model": [1, 1]},
            f"rank {rank} with a named step numbered from 2**40: each kind's recorded and traced steps {r2}",
        )
    sub = t2.select(t2.rank == 1, t2.steps["rank"] == 1)
    check(
        sorted(sub.all_steps["step"].tolist()) == [3, named] and bool((sub.all_steps["rank"] == 1).all()),
        f"a selection of one rank's steps holds that rank's recorded steps {sub.all_steps['step'].tolist()}",
    )


def test_sampled_run(tmp):
    """The same on records: a run recorded with detail sampling (test_offline.make_sampled: steps that wrote
    their fields and host times, and no marker or kernel). On each rank decode is traced 3 times in 8, prefill
    once in 3, mixed never. Every traced step holds 4,500 ns of kernels, so decode weighs 3 x 4,500 x 8/3 =
    36,000 ns and prefill 4,500 x 3 = 13,500."""
    from test_offline import make_sampled
    from ruppell.birdeye import run as be_run

    run_dir = os.path.join(tmp, "sampled")
    make_sampled(run_dir)
    out = os.path.join(tmp, "be_sampled")
    be_run(run_dir, out=out, rank="all")
    for d in (out, os.path.join(out, "rank_0"), os.path.join(out, "rank_1")):
        by = {}
        for r in rows(os.path.join(d, "category_by_step_kind.csv")):
            k = by.setdefault(r["step kind"], {"steps": int(r["steps"]), "traced": int(r["steps traced"]), "w": 0.0})
            k["w"] += float(r["weighted time (ms)"])
        check(
            set(by) == {"decode", "prefill"}
            and (by["decode"]["steps"], by["decode"]["traced"]) == (8, 3)
            and (by["prefill"]["steps"], by["prefill"]["traced"]) == (3, 1)
            and close(by["decode"]["w"], 36000e-6)
            and close(by["prefill"]["w"], 13500e-6),
            f"a sampled run, {os.path.basename(d)}: each kind's traced time weighed to its recorded steps {by}",
        )
    st = {(r["rank"], r["step kind"]): r for r in rows(os.path.join(out, "steps.csv"))}
    check(
        (st[("rank 0", "decode")]["steps"], st[("rank 0", "decode")]["steps recorded"]) == ("3", "8")
        and (st[("rank 1", "prefill")]["steps"], st[("rank 1", "prefill")]["steps recorded"]) == ("1", "3"),
        "a sampled run's steps table: the traced steps beside the recorded ones",
    )
    with open(os.path.join(out, "REPORT.md"), encoding="utf-8") as f:
        rep = f.read()
    with open(os.path.join(out, "birdeye.json"), encoding="utf-8") as f:
        s = json.load(f)["summary"]
    check(
        "**The run was recorded with detail sampling**: kernels were recorded for 4 of the 12 steps rank 0 ran "
        "(4 of its 12 engine steps)"
        in rep
        and "**rank from these**" in rep
        and "the weight is 1" not in rep
        and "Recorded and never traced, so without a row: mixed (1 step)." in rep,
        "the report says the run was sampled, from its records, and names the kind it never traced",
    )
    check(
        s["detail_sampled"] is True
        and (s["steps_recorded"], s["steps_traced"]) == (12, 4)
        and s["step_kinds_never_traced"] == {"mixed": 1},
        f"birdeye.json's summary holds the same {s.get('steps_recorded')}",
    )
    # a window of steps weighs to the window's recorded steps: steps 1 to 6 hold 4 decode steps (1 traced),
    # prefill's traced step, and the mixed one
    be_run(run_dir, out=os.path.join(tmp, "be_sampled_w"), steps=(1, 6))
    by = {}
    for r in rows(os.path.join(tmp, "be_sampled_w", "category_by_step_kind.csv")):
        k = by.setdefault(r["step kind"], [int(r["steps"]), int(r["steps traced"]), 0.0])
        k[2] += float(r["weighted time (ms)"])
    check(
        by["decode"][:2] == [4, 1]
        and close(by["decode"][2], 18000e-6)
        and by["prefill"][:2] == [1, 1]
        and close(by["prefill"][2], 4500e-6),
        f"--steps 1:6 weighs to the window's recorded steps {by}",
    )
    # phases: a traced step is in the phase its GPU start falls in, an untraced one where its host begin does.
    # Steps start 8.2 us apart, so the first 10 us hold steps 0 (traced) and 1 (not); both are decode steps
    t0 = (100000 - 10**9) / 1e9
    rp = analyze(load(run_dir), phases={"early": (t0, t0 + 10e-6), "late": (t0 + 10e-6, t0 + 1.0)})
    by = {}
    for r in rp["sheets"]["category_by_step_kind"].rows:
        k = by.setdefault(r[0], [r[2], r[3], 0.0])
        k[2] += r[7]
    check(
        by["early / decode"][:2] == [2, 1]
        and close(by["early / decode"][2], 9000e-6)
        and by["late / decode"][:2] == [6, 2]
        and close(by["late / decode"][2], 27000e-6)
        and by["late / prefill"][:2] == [3, 1]
        and rp["summary"]["step_kinds_never_traced"] == {"late / mixed": 1},
        f"--phase: each phase's kinds weigh to the phase's recorded steps {by}",
    )
    # The timeline: the window leaves out the idle time while kernel records were off. A step is 8,200 ns: a
    # GPU period of 5,300 with 4,450 busy, its host begin 60 ns before its first marker. The records are off
    # from step 1's host begin to step 3's (16,400 ns) and from step 5's to step 9's (32,800). The activities
    # span 78,700 ns, so the window is 29,500 with 4 x 4,450 = 17,800 busy and 11,700 idle; before, it read
    # 60,900 idle of 78,700. Inside the 4 traced engine steps: 3,400 idle of 21,200.
    tl = {r["type"]: float(r["time ms"]) for r in rows(os.path.join(out, "gpu_timeline.csv")) if r["rank"] == "rank 0"}
    check(
        close(tl["total_time"], 29500e-6) and close(tl["busy_time"], 17800e-6) and close(tl["idle_time"], 11700e-6),
        f"a sampled run's timeline leaves out the idle time while kernel records were off {tl}",
    )
    eng = s["engine_steps_timeline"]
    check(
        s["unrecorded_idle_ns"] == 49200
        and (eng["steps"], eng["total_time"], eng["idle_time"]) == (4, 21200, 3400)
        and "startup_steps_timeline" not in s,
        f"the summary: the time left out, and the engine steps' timeline {eng}",
    )
    lead = [ln for ln in rep.splitlines() if ln.startswith(("1. ", "2. "))]
    check(
        lead[0].startswith("1. GPU idle 16.0% inside rank 0's 4 traced engine steps")
        and lead[1].startswith("2. GPU idle 39.7% of the window")
        and "while the records were off is not in it" in lead[1]
        and "so the window leaves out the idle time while kernel records were off (0.049 ms on rank 0)" in rep,
        f"the report leads with the traced engine steps, then the window and what it leaves out {lead}",
    )
    from ruppell.db.rules import run as rules_run

    gaps = {r["id"]: r for r in rules_run(run_dir, gap_ms=0.001)["rules"]}["gpu_gaps"]
    f0 = gaps["findings"][0]
    # gaps of 1,000 ns or more: after step 0 up to where the records went off (3,040 ns), between steps 3 and 4
    # (3,300), after step 4 (3,040). Each end that touches a step has 200 ns inside its period: four ends, 800
    check(
        f0["ns"] == {"inside": 800, "between": 8580, "before": 0, "after": 0, "records_off": 49200}
        and not gaps["fired"]
        and "kernel records were off for 0.049 ms" in f0["detail"]
        and "(3 gaps in all)" in f0["detail"],
        f"gpu_gaps: the time the records were off is no gap between steps {f0['ns']}",
    )
    # sync_calls and host_blocks count a call for the time nothing ran on the GPU, and the time kernel records
    # were off is not such time. Two event waits on rank 0's launching thread: one wholly while the records
    # were off (16,200 ns), and one from the end of step 0's last kernel to 1,000 ns past where they went off
    # (4,040 ns, 3,040 of it with the records on and nothing running). Serving is 79,100 ns, 49,200 of it with
    # the records off
    import struct

    A = struct.Struct("<5Q2I")  # ruppell_api_rec
    d0 = os.path.join(run_dir, "host-200")
    with open(os.path.join(d0, "api_ops.tsv"), "a") as f:
        f.write("98\thipEventSynchronize\n")
    with open(os.path.join(d0, "api.bin"), "ab") as f:
        f.write(A.pack(999998, 0, 108140 + 100, 124540 - 100, 11, 1, 98))
        f.write(A.pack(999999, 0, 105100, 108140 + 1000, 11, 1, 98))
    res = {r["id"]: r for r in rules_run(run_dir, block_ms=0.001)["rules"]}
    sc, hb = res["sync_calls"]["findings"][0], res["host_blocks"]["findings"][0]
    check(
        sc["ns"] == {"in_sync_calls": 16200 + 4040, "gpu_idle_in_sync_calls": 3040, "serving": 79100 - 49200}
        and sc["value"] == round(3040 / 29900, 4)
        and "kernel records were off for 0.049 ms of serving" in sc["detail"],
        f"sync_calls on a sampled run: a wait while the records were off is not idle time {sc['ns']}",
    )
    check(
        hb["value"] == 1
        and hb["detail"].startswith("hipEventSynchronize 0.004 ms, the GPU idle 0.003 ms of it")
        and "with the GPU at work or its kernel records off (a wait, not a block), longest hipEventSynchronize 0.016 ms"
        in hb["detail"],
        f"host_blocks on a sampled run: the wait while the records were off is no block ({hb['detail'][:260]})",
    )


def test_tables(tmp):
    """birdeye's tables are declared once (birdeye/tables.py): every sheet is one of them, with its columns; a
    name that is not declared is refused, not dropped; a table's key names a row; the docs have every table."""
    from test_offline import make_sampled
    from ruppell.birdeye import compare, source, tables
    from ruppell.birdeye.analyses import RANK_SHEETS, SHEET_ORDER, analyze_source

    check(
        SHEET_ORDER == tables.ORDER
        and SHEET_ORDER[:3] == ("gpu_timeline", "gpu_timeline_by_step_kind", "kernel_summary")
        and SHEET_ORDER[-2:] == ("counters", "device_activity"),
        "the order of the sheets is the order they are declared in",
    )
    check(
        RANK_SHEETS
        == (
            "kernel_summary",
            "category_summary",
            "ops_summary",
            "ops_summary_by_category",
            "short_kernel_histogram",
            "short_kernels_summary",
            "GEMM",
            "category_by_step_kind",
            "kernel_by_step_kind",
            "module_by_step_kind",
            "op_by_step_kind",
        ),
        f"the sheets that are one rank's own are those declared so ({RANK_SHEETS})",
    )
    for call, what in (
        (lambda: tables.sheet("kernel_by_module", []), "a sheet"),
        (lambda: tables.ordered({"kernel_by_module": tables.Sheet("kernel_by_module", [], [])}), "a result"),
    ):
        try:
            call()
            check(False, f"{what} that is not declared is refused")
        except KeyError as e:
            check("tables.py" in str(e), f"{what} that is not declared is refused, and told where to declare it")
    try:
        tables.sheet("steps", [], more=["extra"])
        check(False, "a table with fixed columns takes no more")
    except ValueError:
        check(True, "a table with fixed columns takes no more")
    check(
        tables.sheet("category_by_rank", [], more=["rank 0 (ms)"]).columns[-1] == "rank 0 (ms)"
        and tables.TABLES["category_by_rank"].tail is not None,
        "a table by rank takes a column for each rank",
    )
    bad = [
        t.name
        for t in tables.TABLES.values()
        if not set(t.key) <= set(t.columns)
        or not t.key
        or not t.doc
        or t.scope not in (tables.RUN, tables.RANK, tables.PROCESS)
        or (t.compare and not set(t.compare.keys + t.compare.values + (t.compare.rank_by,)) <= set(t.columns))
    ]
    check(not bad, f"every declaration names its key, its scope and what it is, from its own columns ({bad})")
    check(
        [t["name"] for t in tables.describe()] == list(tables.ORDER) and json.dumps(tables.describe()),
        "the declarations are plain data, for a host's profile file",
    )
    # the compare's tables are the declarations', and the same as the list it had of its own
    was = [
        ("gpu_timeline", ["rank", "type"], ["time ms", "percent"]),
        (
            "category_summary",
            ["category"],
            ["Count", "Kernel duration (µs)_sum", "busy (µs)", "Percent of kernels time (%)"],
        ),
        ("ops_summary_by_category", ["op category"], ["Count", "total_direct_kernel_time_ms", "Percentage (%)"]),
        ("ops_summary", ["name"], ["Count", "total_direct_kernel_time_ms", "Percentage (%)"]),
        ("kernel_summary", ["Kernel name"], ["Kernel duration (µs)_sum", "Kernel duration (µs)_count"]),
        (
            "steps",
            ["rank", "step kind"],
            [
                "steps",
                "period (µs)_mean",
                "period (µs)_median",
                "busy (µs)_mean",
                "busy/period",
                "kernels per step_mean",
            ],
        ),
        (
            "coll_analysis",
            ["Collective"],
            ["Count", "Duration (µs)_sum", "Transfer (µs)_sum", "Wait (µs)_sum_mean_rank"],
        ),
    ]
    check(
        compare.TABLES == was and compare.RANK_BY["steps"] == "period (µs)_mean" and len(compare.RANK_BY) == 7,
        "the compare matches and shows what it did, from the declarations",
    )
    # on a run: every sheet carries its declaration and its columns, and no two rows share a key
    run_dir = os.path.join(tmp, "tables")
    make_sampled(run_dir)
    res = analyze_source(source(run_dir), rank="all")
    every = [res["sheets"]] + [b["sheets"] for b in res["by_rank"]]
    names = {k for sh in every for k in sh}
    check(
        {"gpu_timeline", "kernel_summary", "steps", "category_by_step_kind", "category_by_rank"} <= names,
        f"the run's sheets are computed ({sorted(names)})",
    )
    bad = []
    for sheets in every:
        for name, sh in sheets.items():
            t = tables.TABLES[name]
            if (
                sh.table is not t
                or sh.columns[: len(t.columns)] != list(t.columns)
                or any(len(r) != len(sh.columns) for r in sh.rows)
            ):
                bad.append((name, "columns"))
            keys = [tuple(r[sh.col(k)] for k in t.key) for r in sh.rows]
            if len(set(keys)) != len(keys):
                bad.append((name, "key"))
    check(not bad, f"every sheet has its declared columns, and its key names one row ({bad})")
    # the report reads a cell by its column's name, never by its place in the row
    import re

    src = "".join(
        Path(HERE, "..", "python", "ruppell", "birdeye", name).read_text(encoding="utf-8")
        for name in ("report.py", "report_md.py", "report_tables.py")
    )
    by_place = re.findall(r"\b(?:r|c|lo)\[\d+\]", src)
    check(not by_place and "_recs(" in src, f"the report reads no cell by its place in a row ({by_place[:5]})")
    page = Path(HERE, "..", "docs", "birdeye.md").read_text(encoding="utf-8")
    heads = [ln for ln in page.splitlines() if ln.startswith("### ")]
    missing = [n for n in tables.ORDER if not any(f"`{n}`" in h for h in heads)]
    check(not missing, f"docs/birdeye.md has a section for every table ({missing})")


def test_classes(tmp):
    """A kernel's category is its name's, and where the name gives no hint, or says only top-k, what its op and
    its module say (classify.categorize). On a run, the database, birdeye's tables and the viewer give one answer."""
    import collections
    import glob
    from test_offline import make_sampled
    from ruppell import classify, db
    from ruppell.birdeye import run as be_run
    from ruppell.view import index as vindex

    cases = [
        (("_temperature_kernel", "runner", "runner.sample_tokens"), "reduce"),  # its module is the sampler
        (("_fwd_kernel", "vllm::unified_attention_with_output", "model.layers.1.self_attn.attn"), "attention"),
        (("_fwd_kernel", None, None), "other"),  # the name alone says nothing
        (("_fwd_kernel", "Linear", "model.layers.1.mlp.down_proj"), "other"),  # nor does this module
        (("_x_kernel", None, "model.layers.5.self_attn.q_norm"), "norm"),  # the innermost part first
        (("_x_kernel", None, "bwd:model.layers.5.self_attn.q_norm"), "norm"),  # the backward pass's scope
        (("_x_kernel", "DeepseekV4FlashMLAAttention", None), "attention"),  # a module's class, as the op
        (("_x_kernel", None, "nvtx:attention_range"), "other"),  # a range is not a module
        (("_x_kernel", "aten::linear", "model.layers.5.self_attn.o_proj"), "GEMM"),  # an aten op decides first
        (("_topk_kernel", None, "model.layers.3.attn.indexer"), "attention"),  # a bare top-k: the indexer's
        (("_topk_kernel", None, "runner.sample_tokens"), "reduce"),  # the sampler's
        (("_topk_kernel", None, "model.layers.3.mlp.router"), "MoE"),  # the routing step, as before
        (("_topk_kernel", None, None), "MoE"),
        (("fused_moe_topk_kernel", None, "model.layers.3.attn.indexer"), "MoE"),  # its name says MoE
        (("Cijk_Alik_Bljk_BBS_BH", "aten::linear", "model.layers.2.self_attn.qkv_proj"), "GEMM"),  # a named kernel
        (("vectorized_elementwise_kernel", None, "model.layers.2.self_attn.attn"), "elementwise"),  # keeps its class
    ]
    got = [(args, classify.categorize(*args)) for args, _ in cases]
    bad = [(a, g, w) for (a, g), (_, w) in zip(got, cases) if g != w]
    check(not bad, f"the op and the module place a kernel whose name does not, and no other ({bad})")
    check(
        classify.categorize("_temperature_kernel") == classify.by_name("_temperature_kernel") == "other"
        and classify.categorize_many(["_temperature_kernel"]) == ["other"],
        "with no op and no module, the answer is the name's alone",
    )
    tri = [(0, -1, -1), (0, 0, 0), (1, 1, 1), (0, 0, 0)]
    check(
        classify.classes(["_t_kernel", "k_gemm_kernel"], ["runner", None], ["runner.sample_tokens", None], tri)
        == ["other", "reduce", "GEMM", "reduce"],
        "classes: a category for each (name, op, scope), none where the id is below 0",
    )

    # a run whose kernels need their module: k_fc1 under a norm, k_side under the sampler
    run_dir = os.path.join(tmp, "classes")
    procs = make_sampled(run_dir)
    for d in procs.values():
        p = os.path.join(d, "defs.tsv")
        text = Path(p).read_text()
        assert "layers.0.fc1" in text and "\tside\t" in text, text[:300]
        Path(p).write_text(
            text.replace("layers.0.fc1", "layers.0.input_layernorm").replace("\tside\t", "\trunner.sample_tokens\t")
        )
    out = os.path.join(tmp, "be_classes")
    be_run(run_dir, out=out, rank="all")
    con = db.connect(run_dir, quiet=True)
    rows_ = con.execute("SELECT DISTINCT name, op, scope, category FROM kernels").fetchall()
    bad = [(n, o, sc, c) for n, o, sc, c in rows_ if c != classify.categorize(n, o, sc)]
    check(rows_ and not bad, f"the database's kernels.category is the classifier's for its name, op and scope ({bad})")
    by_db = dict(con.execute("SELECT name, any_value(category) FROM kernels GROUP BY name").fetchall())
    by_name = dict(con.execute("SELECT name, category FROM names").fetchall())
    check(
        (by_db.get("k_fc1"), by_db.get("k_side"), by_db.get("k_attn")) == ("norm", "reduce", "attention")
        and (by_name.get("k_fc1"), by_name.get("k_side")) == ("other", "other"),
        f"the module places k_fc1 and k_side; names.category stays the name's own ({by_db}, {by_name})",
    )
    for rank, d in ((0, out), (1, os.path.join(out, "rank_1"))):
        want = dict(
            con.execute(f"""SELECT category, count(*) FROM (SELECT category, rank FROM kernels UNION ALL
                                    SELECT category, rank FROM copies) WHERE rank = {rank} GROUP BY 1""").fetchall()
        )
        got_ = {r["category"]: int(r["Count"]) for r in rows(os.path.join(d, "category_summary.csv"))}
        check(
            got_ == want and "norm" in got_ and "reduce" in got_,
            f"birdeye's category_summary of rank {rank} counts what the database's kernels and copies do ({got_}, {want})",
        )
    ks = {(r["Kernel name"], r["Parent op category"]) for r in rows(os.path.join(out, "kernel_summary.csv"))}
    check(
        ("k_fc1", "norm") in ks and ("k_side", "reduce") in ks,
        f"and kernel_summary's parent category follows ({sorted(ks)})",
    )
    want = dict(con.execute("SELECT category, count(*) FROM kernels GROUP BY 1").fetchall())
    con.close()
    vindex.build(run_dir)
    seen = collections.Counter()
    for meta in glob.glob(os.path.join(run_dir, "view", "*", "meta.json")):
        cats = json.loads(Path(meta).read_text())["categories"]
        k = np.load(os.path.join(os.path.dirname(meta), "k_cat.npy"))
        seen.update(cats[int(c)] for c in k.tolist())
    seen.pop("marker", None)
    check(dict(seen) == want, f"the viewer's category of every kernel is the database's ({dict(seen)}, {want})")


def test_classes_file(tmp):
    """A host's own rules (RUPPELL_CLASSES, --classes): they come before ruppell's, may name a new category,
    are recorded with the database, and a database built with other rules is rebuilt."""
    import collections
    import glob
    from test_offline import make_sampled
    from ruppell import classify, db
    from ruppell.birdeye import run as be_run
    from ruppell.db.builder import stale_reason, wanted
    from ruppell.refusal import Refusal
    from ruppell.view import index as vindex

    run_dir = os.path.join(tmp, "classes_file")
    make_sampled(run_dir)
    path = os.path.join(tmp, "classes.json")

    def write(rules, fmt=classify.FORMAT):
        Path(path).write_text(json.dumps({"format": fmt, "rules": rules}))

    saved = os.environ.get(classify.ENV)
    try:
        write(
            [
                {"category": "embedding", "name": "^k_side$"},
                {"category": "GEMM", "scope": "FC[12]$"},  # without regard to case
                {"category": "attention", "name": "k_act", "op": "no such op"},
            ]
        )  # every pattern must match
        os.environ[classify.ENV] = path
        u = classify.user()
        check(
            u is not None
            and len(u.rules) == 3
            and classify.categories()[-1] == "embedding"
            and classify.categories()[: len(classify.CATEGORIES)] == classify.CATEGORIES,
            "the rules are read, and a new category is listed after ruppell's",
        )
        got = [
            classify.categorize("k_side"),
            classify.categorize("k_fc1", "x", "layers.0.fc1"),
            classify.categorize("k_fc1"),
            classify.categorize("k_act", "x", "layers.0.act"),
            classify.categorize("k_attn", "x", "layers.0.fc1"),
        ]
        check(
            got == ["embedding", "GEMM", "other", "other", "GEMM"],
            f"a rule matches when every pattern it gives is found, and comes before ruppell's own ({got})",
        )
        out = os.path.join(tmp, "be_classes_file")
        be_run(run_dir, out=out)
        cs = {r["category"]: int(r["Count"]) for r in rows(os.path.join(out, "category_summary.csv"))}
        check(
            "embedding" in cs and "GEMM" in cs and "other" in cs, f"birdeye's tables have the host's categories ({cs})"
        )
        report = Path(out, "REPORT.md").read_text(encoding="utf-8")
        check("after 3 of the host's own" in report and u.digest in report, "the report's provenance names the rules")
        con = db.connect(run_dir, quiet=True)
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        by = dict(con.execute("SELECT name, any_value(category) FROM kernels GROUP BY name").fetchall())
        want = dict(con.execute("SELECT category, count(*) FROM kernels GROUP BY 1").fetchall())
        con.close()
        check(
            meta.get("classes") == u.digest and json.loads(meta["classes_rules"])["rules"] == u.rules,
            "the database records the rules, and their digest in its key",
        )
        check(
            (by.get("k_side"), by.get("k_fc1"), by.get("k_act")) == ("embedding", "GEMM", "other"),
            f"the database's kernels.category follows them ({by})",
        )
        vindex.build(run_dir)
        seen = collections.Counter()
        cats = None
        for m in glob.glob(os.path.join(run_dir, "view", "*", "meta.json")):
            cats = json.loads(Path(m).read_text())["categories"]
            k = np.load(os.path.join(os.path.dirname(m), "k_cat.npy"))
            seen.update(cats[int(c)] for c in k.tolist())
        seen.pop("marker", None)
        check(
            cats is not None
            and cats[: len(vindex.CATEGORIES)] == vindex.CATEGORIES
            and cats[-1] == "embedding"
            and dict(seen) == want,
            f"the viewer lists the host's category after its own, and agrees ({dict(seen)}, {want})",
        )
        # other rules, or none: the database is not reused
        dbp = os.path.join(run_dir, "ruppell.duckdb")
        check(
            stale_reason(dbp, wanted(run_dir, "ruppell")) is None,
            "the database is current under the rules it was built with",
        )
        write([{"category": "embedding", "name": "^k_side$"}])
        check(
            stale_reason(dbp, wanted(run_dir, "ruppell")) == "the classes file's rules changed",
            "other rules make it stale",
        )
        os.environ.pop(classify.ENV)
        check(
            stale_reason(dbp, wanted(run_dir, "ruppell")) == "the classes file's rules changed"
            and classify.categorize("k_side") == "other"
            and classify.categories() == classify.CATEGORIES,
            "and so does taking the file away, which leaves ruppell's own rules",
        )
        con = db.connect(run_dir, quiet=True)
        by = dict(con.execute("SELECT name, any_value(category) FROM kernels GROUP BY name").fetchall())
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        con.close()
        check(
            by.get("k_side") == "other" and meta.get("classes") == "" and meta.get("classes_rules") == "",
            f"rebuilt without the file, the database has ruppell's categories ({by.get('k_side')})",
        )
        # a file that is not one
        bad = [
            (lambda: Path(path).write_text("{not json"), "it is not JSON"),
            (lambda: write([], fmt="ruppell.classes/9"), 'its "format" is not'),
            (lambda: Path(path).write_text(json.dumps({"format": classify.FORMAT})), 'it has no list "rules"'),
            (lambda: write([{"name": "x"}]), "rule 1 has no category"),
            (
                lambda: write([{"category": "a", "name": "x"}, {"category": "b"}]),
                "rule 2 has no name, op or scope pattern",
            ),
            (lambda: write([{"category": "a", "scope": "("}]), "rule 1: its scope pattern is not a regular expression"),
            (lambda: write([{"category": "marker", "name": "x"}]), "is the viewer's own category"),
        ]
        for make_it, why in bad:
            make_it()
            try:
                classify.load(path)
                check(False, f"refused: {why}")
            except Refusal as e:
                check("not a classes file (" in str(e) and why in str(e), f"refused: {why} ({str(e)[-90:]})")
        try:
            classify.load(os.path.join(tmp, "no-such.json"))
            check(False, "a missing file is refused")
        except Refusal as e:
            check("the classes file cannot be read" in str(e), "a missing file is refused")
        # the commands' flag
        write([{"category": "embedding", "name": "^k_side$"}])
        cli_out = os.path.join(tmp, "be_classes_cli")
        env = {k: v for k, v in os.environ.items() if k != classify.ENV}
        p = subprocess.run(
            [sys.executable, "-m", "ruppell", "birdeye", run_dir, "--classes", path, "--out", cli_out],
            env={**env, "PYTHONPATH": os.path.join(HERE, "..", "python")},
            capture_output=True,
            text=True,
        )
        cs = (
            {r["category"] for r in rows(os.path.join(cli_out, "category_summary.csv"))} if p.returncode == 0 else set()
        )
        check("embedding" in cs, f"`ruppell birdeye --classes FILE` uses the file ({p.stderr.strip()[-200:]})")
        p = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruppell",
                "birdeye",
                run_dir,
                "--classes",
                os.path.join(tmp, "no-such.json"),
                "--out",
                cli_out,
            ],
            env={**env, "PYTHONPATH": os.path.join(HERE, "..", "python")},
            capture_output=True,
            text=True,
        )
        check(
            p.returncode == 2 and "the classes file cannot be read" in p.stderr and "Traceback" not in p.stderr,
            f"`--classes` with a missing file refuses in one line, exit 2 ({p.returncode})",
        )
    finally:
        os.environ.pop(classify.ENV, None)
        if saved is not None:
            os.environ[classify.ENV] = saved


def test_by_module(tmp):
    """The tables by step kind and module, and by step kind and op: the same activities as the tables by
    category and by kernel, grouped by the module (its layers' numbers folded, the backward pass apart) and by
    the op."""
    from test_offline import make_sampled
    from ruppell import classify
    from ruppell.birdeye import run as be_run

    got = [
        classify.module("model.layers.12.self_attn.attn"),
        classify.module("bwd:model.layers.3.mlp"),
        classify.module("model.layers.7"),
        classify.module("runner.sample_tokens"),
        classify.module(None),
        classify.pass_of("bwd:model.layers.3.mlp"),
        classify.pass_of("model.layers.3.mlp"),
        classify.pass_of(None),
    ]
    check(
        got
        == [
            "model.layers.*.self_attn.attn",
            "model.layers.*.mlp",
            "model.layers.*",
            "runner.sample_tokens",
            None,
            "backward",
            "forward",
            "forward",
        ],
        f"a scope's module folds the layers' numbers, and its pass is read ({got})",
    )
    run_dir = os.path.join(tmp, "by_module")
    procs = make_sampled(run_dir)
    for d in procs.values():  # a backward scope, and a second layer of the same module
        p = os.path.join(d, "defs.tsv")
        text = Path(p).read_text()
        assert "layers.0.fc2" in text and "layers.0.act" in text, text[:300]
        Path(p).write_text(text.replace("layers.0.fc2", "layers.1.fc1").replace("layers.0.act", "bwd:layers.0.act"))
    out = os.path.join(tmp, "be_by_module")
    be_run(run_dir, out=out, rank="all")
    for d in (out, os.path.join(out, "rank_1")):
        sheets = {n: rows(os.path.join(d, f"{n}_by_step_kind.csv")) for n in ("category", "kernel", "module", "op")}
        tot = {n: {} for n in sheets}
        for n, rs in sheets.items():
            for r in rs:
                tot[n][r["step kind"]] = tot[n].get(r["step kind"], 0.0) + float(r["weighted time (ms)"])
        same = all(
            set(tot[n]) == set(tot["category"]) and all(close(tot[n][k], tot["category"][k]) for k in tot[n])
            for n in tot
        )
        check(
            same and tot["category"],
            f"{os.path.basename(d)}: a kind's weighted time is the same by category, kernel, "
            f"module and op ({ {n: {k: round(v, 6) for k, v in t.items()} for n, t in tot.items()} })",
        )
        mods = {(r["step kind"], r["module"], r["pass"]) for r in sheets["module"]}
        check(
            ("decode", "layers.*.fc1", "forward") in mods
            and ("decode", "layers.*.act", "backward") in mods
            and ("decode", "layers.*.attn", "forward") in mods
            and not any("layers.0" in m[1] or "layers.1" in m[1] for m in mods),
            f"{os.path.basename(d)}: two layers of a module are one row, and the backward pass is apart ({sorted(mods)})",
        )
        fc1 = [r for r in sheets["module"] if (r["step kind"], r["module"]) == ("decode", "layers.*.fc1")]
        ks = {r["name"]: float(r["weighted time (ms)"]) for r in sheets["kernel"] if r["step kind"] == "decode"}
        check(
            len(fc1) == 1 and close(float(fc1[0]["weighted time (ms)"]), ks.get("k_fc1", 0) + ks.get("k_fc2", 0)),
            f"{os.path.basename(d)}: the folded module's time is its two layers' kernels' ({fc1[0]['weighted time (ms)'] if fc1 else None})",
        )
        ops = {r["op"] for r in sheets["op"]}
        check(
            ops and all(o in ("x", "graph", "runtime", "unlinked", "") for o in ops),
            f"{os.path.basename(d)}: the ops are kernel_summary's parent ops ({sorted(ops)})",
        )
    report = Path(out, "REPORT.md").read_text(encoding="utf-8")
    check(
        "module_by_step_kind.csv" in report
        and "`layers.*.fc1`" in report
        and "| pass |" in report.replace("| pass ", "| pass |", 1),
        "the report shows the modules, with the pass where a run has a backward one",
    )


def test_step_periods(tmp):
    """step_periods: every engine step a run recorded, traced or not, by rank, kind and requests, with its
    period on the host; and what a traced step costs beside an untraced one (traced_cost)."""
    from test_offline import SAMPLED_KINDS, SAMPLED_UNTRACED, make_sampled
    from ruppell.birdeye import run as be_run
    from ruppell.birdeye.analyses import traced_cost

    run_dir = os.path.join(tmp, "periods")
    make_sampled(run_dir)
    out = os.path.join(tmp, "be_periods")
    res = be_run(run_dir, out=out)
    got = rows(os.path.join(out, "step_periods.csv"))
    for rank in ("rank 0", "rank 1"):
        mine = [r for r in got if r["rank"] == rank]
        # the fixture's step r has kind SAMPLED_KINDS[r] and r + 1 running requests
        want = sorted(
            (SAMPLED_KINDS[r], r + 1, "no" if r in SAMPLED_UNTRACED else "yes") for r in range(len(SAMPLED_KINDS))
        )
        have = sorted((r["step kind"], int(r["requests"]), r["traced"]) for r in mine)
        check(
            have == want and all(int(r["steps"]) == 1 and float(r["host period (µs)_median"]) > 0 for r in mine),
            f"{rank}: every recorded step is a row, by kind and requests, traced or not ({len(have)} rows)",
        )
    be_run(run_dir, out=os.path.join(tmp, "be_periods_cut"), steps=(1, 6))
    n_cut = len(rows(os.path.join(tmp, "be_periods_cut", "step_periods.csv")))
    check(
        n_cut == 2 * 6 and res["tables"]["step_periods"] == 2 * len(SAMPLED_KINDS),
        f"a step range cuts it as it cuts the other tables ({n_cut} rows)",
    )
    # the cost: per kind, traced over untraced at the same number of requests, then the median over batch sizes
    r = [
        ["rank 0", "decode", 4, "yes", 10, 0, 130.0, 0],
        ["rank 0", "decode", 4, "no", 90, 0, 100.0, 0],
        ["rank 0", "decode", 8, "yes", 5, 0, 150.0, 0],
        ["rank 0", "decode", 8, "no", 40, 0, 100.0, 0],
        ["rank 0", "decode", 16, "yes", 2, 0, 900.0, 0],
        ["rank 0", "decode", 16, "no", 40, 0, 100.0, 0],  # too few traced
        ["rank 0", "decode", 32, "yes", 9, 0, 110.0, 0],  # none untraced
        ["rank 0", "prefill", 1, "no", 30, 0, 500.0, 0],
    ]
    c = traced_cost(r)
    check(
        set(c) == {"decode"}
        and close(c["decode"]["ratio"], 1.4)
        and c["decode"]["batches"] == 2
        and (c["decode"]["steps_traced"], c["decode"]["steps_untraced"]) == (15, 130),
        f"a traced step's cost is read at like batch sizes, where both have three steps or more ({c})",
    )
    check(
        close(c["decode"]["extra_us_per_step"], 40.0) and "extra_us_per_kernel" not in c["decode"],
        "the same in time: the traced median less the untraced one, the median over those batch sizes",
    )
    k = traced_cost(r, kernels={"decode": 20.0, "prefill": 900.0})["decode"]
    check(
        close(k["extra_us_per_kernel"], 2.0) and k["kernels_per_step"] == 20.0,
        f"spread over the kernels a traced step runs ({k['extra_us_per_kernel']} us a kernel)",
    )
    faster = traced_cost(
        [["rank 0", "decode", 4, "yes", 10, 0, 90.0, 0], ["rank 0", "decode", 4, "no", 90, 0, 100.0, 0]],
        kernels={"decode": 20.0},
    )["decode"]
    check(
        close(faster["extra_us_per_step"], -10.0) and "extra_us_per_kernel" not in faster,
        "a traced step that takes no longer has no cost per kernel",
    )
    from ruppell.birdeye.report_md import _traced_cost

    line = _traced_cost(
        {
            "decode": {
                **k,
                "ratio": 1.32,
                "batches": 3,
                "steps_traced": 380,
                "steps_untraced": 3261,
                "extra_us_per_step": 4300.0,
                "extra_us_per_kernel": 2.14,
                "kernels_per_step": 2010.0,
            }
        },
        "rank 0",
    )
    check(
        len(line) == 1
        and "takes 1.32 times an untraced one's time on the host" in line[0]
        and ", 4.30 ms more a step, 2.14 µs for each of the 2,010 kernels a traced step runs" in line[0]
        and _traced_cost(None, "rank 0") == []
        and _traced_cost({}, "rank 0") == [],
        f"the report says the cost as a ratio, in time and per kernel ({line[0][60:200] if line else line})",
    )
    check(
        "traced_step_cost" not in res["summary"],
        "a run with no batch size traced and untraced three times has no such figure",
    )
    from ruppell.birdeye import load
    from ruppell.birdeye.analyses import analyze

    mem = analyze(load(run_dir))
    check(
        "step_periods" not in mem["sheets"] and "untraced" in mem["skipped"].get("step_periods", ""),
        f"a table held in memory has no record of its untraced steps, and says so ({mem['skipped'].get('step_periods')})",
    )


def test_step_coverage(tmp):
    """step_coverage: each step kind's share of every recorded step and of the host's time in them, beside its
    traced steps and the load they ran; and what the report says of a kind the run never traced."""
    from test_offline import SAMPLED_KINDS, SAMPLED_UNTRACED, make, make_sampled
    from ruppell.birdeye import run as be_run

    run_dir = os.path.join(tmp, "coverage")
    make_sampled(run_dir)
    out = os.path.join(tmp, "be_coverage")
    be_run(run_dir, out=out)
    got = rows(os.path.join(out, "step_coverage.csv"))
    periods = rows(os.path.join(out, "step_periods.csv"))
    # the fixture's step r has kind SAMPLED_KINDS[r] and r + 1 running requests
    want = {}
    for r, kind in enumerate(SAMPLED_KINDS):
        w = want.setdefault(kind, {"all": [], "traced": []})
        w["all"].append(r + 1)
        if r not in SAMPLED_UNTRACED:
            w["traced"].append(r + 1)
    for rank in ("rank 0", "rank 1"):
        mine = {r["step kind"]: r for r in got if r["rank"] == rank}
        ok = set(mine) == set(want)
        for kind, w in want.items():
            m = mine.get(kind) or {}
            ok = (
                ok
                and int(m["steps"]) == len(w["all"])
                and int(m["steps traced"]) == len(w["traced"])
                and int(m["steps with kernels"]) == len(w["traced"])
                and close(float(m["requests_mean"]), sum(w["all"]) / len(w["all"]))
                and (
                    m["requests_mean (traced)"] == ""
                    if not w["traced"]
                    else close(float(m["requests_mean (traced)"]), sum(w["traced"]) / len(w["traced"]))
                )
            )
        check(
            ok,
            f"{rank}: a kind's steps, its traced ones and the requests each ran are the fixture's ({len(mine)} kinds)",
        )
        check(
            close(sum(float(r["Percent of steps (%)"]) for r in mine.values()), 100.0)
            and close(sum(float(r["Percent of host time (%)"]) for r in mine.values()), 100.0),
            f"{rank}: the kinds' shares of the steps and of the host's time each sum to 100%",
        )
        host = {}
        for r in periods:
            if r["rank"] == rank:
                host[r["step kind"]] = (
                    host.get(r["step kind"], 0.0) + int(r["steps"]) * float(r["host period (µs)_mean"]) / 1000.0
                )
        check(
            all(close(float(mine[k]["host time (ms)"]), host[k], 1e-9) for k in mine),
            f"{rank}: a kind's host time is step_periods' steps times their mean period",
        )
        never = [k for k, w in want.items() if not w["traced"]]
        check(
            all(
                float(mine[k]["host time traced (ms)"]) == 0
                and float(mine[k]["Percent of the kind's host time traced (%)"]) == 0
                for k in never
            )
            and bool(never),
            f"{rank}: a kind the run never traced has no traced host time ({never})",
        )
    with open(os.path.join(out, "REPORT.md"), encoding="utf-8") as f:
        report = f.read()
    check(
        "What the traced steps cover on rank 0" in report
        and "**mixed steps are" in report
        and "of its 1 step, none has kernels in the tables**: the tables hold nothing of it." in report
        and "of its 3 steps, only 1 has kernels in the tables**: what the tables say of it rests on that few." in report
        and "skip prefill, mixed and empty steps by default (`RUPPELL_DETAIL_SKIP`)" in report,
        "the report says what the traced steps cover, and names in bold a kind that is much of the time and untraced",
    )
    # a kind whose steps ran no row is no hole; traced steps that ran another load than the kind's are named
    from ruppell.birdeye.report_md import _coverage

    def rec(kind, pct, steps, traced, rows_all, rows_traced):
        return {
            "rank": "rank 0",
            "step kind": kind,
            "steps": steps,
            "Percent of host time (%)": pct,
            "steps traced": traced,
            "steps with kernels": traced,
            "rows_mean": rows_all,
            "rows_mean (traced)": rows_traced,
            "requests_mean": None,
            "requests_mean (traced)": None,
        }

    said = _coverage(
        [
            rec("prefill", 62.5, 101, 0, 7888.8, None),
            rec("decode", 31.3, 3610, 380, 5.39, 6.2),
            rec("empty", 6.2, 47, 0, 0.0, None),
        ],
        "rank 0",
    )
    check(
        len(said) == 3
        and "empty is 6.2% of the time, 0 of its 47 steps traced" in said[0]
        and said[1].startswith("**prefill steps are 62.5%")
        and not any(x.startswith("**empty") for x in said)
        and said[2]
        == "The traced decode steps are not the run's average decode step: 6.2 rows a step, against 5.4 over every one.",
        f"an idle kind is no hole, and a sample that ran another load is named ({said[1:]})",
    )
    check(
        _coverage([rec("decode", 100.0, 10, 10, 5.0, 5.0)], "rank 0") == [],
        "a run that traced every step has no coverage lines",
    )
    # a run traced in full: every step is traced, and the report has nothing to say of its coverage
    full = os.path.join(tmp, "coverage_full")
    make(
        os.path.join(full, "host-300"), replays=4, rank=0, engine=True, kinds=["decode", "prefill", "decode", "decode"]
    )
    be_run(full, out=os.path.join(tmp, "be_coverage_full"))
    got = rows(os.path.join(tmp, "be_coverage_full", "step_coverage.csv"))
    with open(os.path.join(tmp, "be_coverage_full", "REPORT.md"), encoding="utf-8") as f:
        report = f.read()
    check(
        got
        and all(
            r["steps"] == r["steps traced"] == r["steps with kernels"]
            and close(float(r["Percent of the kind's host time traced (%)"]), 100.0)
            for r in got
        )
        and "What the traced steps cover" not in report,
        f"on a run traced in full every step is traced, and the report says nothing of coverage ({len(got)} kinds)",
    )


def test_medians(tmp):
    """The medians beside the means: in `steps`, of a step's busy time and kernel time; in the tables by step
    kind, of a row's time in a step over the kind's traced steps, a step it did not run in counted as 0."""
    from test_offline import make_sampled
    from ruppell import db
    from ruppell.birdeye import run as be_run

    run_dir = os.path.join(tmp, "medians")
    make_sampled(run_dir)
    out = os.path.join(tmp, "be_medians")
    be_run(run_dir, out=out, rank="all")
    con = db.connect(run_dir, quiet=True)
    acts = "(SELECT rank, step, category, name, dur_ns FROM kernels UNION ALL SELECT rank, step, category, name, dur_ns FROM copies)"

    def padded(values, n):
        v = sorted([0.0] * (n - len(values)) + [float(x) for x in values])
        return (v[(n - 1) // 2] + v[n // 2]) / 2.0

    for rank, label, number in con.execute("SELECT rank, label, rank_number FROM ranks ORDER BY rank").fetchall():
        d = os.path.join(out, f"rank_{number}")
        steps_of = {}
        for kind, step in con.execute(f"SELECT kind, step FROM steps WHERE rank = {rank}").fetchall():
            steps_of.setdefault(kind, set()).add(step)
        for sheet_name, cols, key in (
            ("category", "a.category", ("category",)),
            ("kernel", "a.category, a.name", ("category", "name")),
        ):
            per = {}
            for kind, *k, step, ns in con.execute(f"""SELECT s.kind, {cols}, a.step, sum(a.dur_ns) FROM {acts} a
                                                      JOIN steps s ON s.rank = a.rank AND s.step = a.step
                                                      WHERE a.rank = {rank} GROUP BY ALL""").fetchall():
                per.setdefault((kind,) + tuple(k), []).append(ns)
            got = rows(os.path.join(d, f"{sheet_name}_by_step_kind.csv"))
            ok = bool(got) and len(got) == len(per)
            for r in got:
                k = (r["step kind"],) + tuple(r[c] for c in key)
                n = int(r["steps traced"])
                ok = (
                    ok
                    and k in per
                    and n == len(steps_of[r["step kind"]])
                    and close(float(r["Kernel duration (µs) per step_median"]), padded(per[k], n) / 1000.0)
                    and close(float(r["Kernel duration (µs) per step"]), sum(per[k]) / n / 1000.0)
                )
            check(
                ok,
                f"{label}: {sheet_name}_by_step_kind's median is of the row's time in each traced step of the kind, "
                f"zeros counted ({len(got)} rows)",
            )
        ktime = {}
        for kind, step, ns in con.execute(f"""SELECT s.kind, a.step, sum(a.dur_ns) FROM kernels a
                                              JOIN steps s ON s.rank = a.rank AND s.step = a.step
                                              WHERE a.rank = {rank} GROUP BY ALL""").fetchall():
            ktime.setdefault(kind, []).append(ns)
        mine = [r for r in rows(os.path.join(out, "steps.csv")) if r["rank"] == label]
        check(
            bool(mine)
            and all(
                close(
                    float(r["kernel time (µs) per step_median"]),
                    padded(ktime.get(r["step kind"], []), int(r["steps"])) / 1000.0,
                )
                and float(r["busy (µs)_median"]) > 0
                for r in mine
            ),
            f"{label}: steps' median kernel time is the median of each traced step's kernels ({len(mine)} kinds)",
        )
    check(
        padded([5, 9], 5) == 0 and padded([5, 9, 7], 5) == 5 and padded([5, 9], 4) == 2.5,
        "a row that runs in fewer than half of the steps has a median of 0",
    )
    # the report says so when a few long steps carry a kind's mean kernel time
    from ruppell.birdeye.report_md import _long_steps

    line = _long_steps(
        [
            {
                "rank": "rank 0",
                "step kind": "decode",
                "steps": 240,
                "kernel time (µs) per step_mean": 48200.0,
                "kernel time (µs) per step_median": 30950.0,
            },
            {
                "rank": "rank 0",
                "step kind": "prefill",
                "steps": 40,
                "kernel time (µs) per step_mean": 1010.0,
                "kernel time (µs) per step_median": 1000.0,
            },
            {
                "rank": "rank 1",
                "step kind": "decode",
                "steps": 240,
                "kernel time (µs) per step_mean": 90000.0,
                "kernel time (µs) per step_median": 30000.0,
            },
        ],
        "rank 0",
    )
    check(
        len(line) == 1
        and "decode" in line[0]
        and "48.2 ms" in line[0]
        and "30.9 ms" in line[0]
        and "prefill" not in line[0],
        f"the report names a kind whose mean kernel time a few long steps carry ({line})",
    )
    warm = [
        {
            "rank": "rank 0",
            "step kind": "server_warmup",
            "steps": 8,
            "kernel time (µs) per step_mean": 31000.0,
            "kernel time (µs) per step_median": 9200.0,
        }
    ]
    check(
        _long_steps(warm, "rank 0", ["decode", "prefill"]) == [] and len(_long_steps(warm, "rank 0")) == 1,
        "a startup step's kind is not named where the run has engine steps",
    )


def test_scope_cut(tmp):
    """--scope: every table cut to the activities under the scopes a glob names; a module's name takes both of
    its passes; '(no module)' and '!'; a pattern that matches nothing is refused."""
    from test_offline import make_sampled
    from ruppell.birdeye import Refusal, scope_cut
    from ruppell.birdeye import run as be_run

    scopes = [
        "layers.0.fc1",
        "layers.1.fc1",
        "bwd:layers.0.fc1",
        "layers.0.attn",
        "layers.0.attn.proj",
        "runner.sample",
    ]
    got = [
        scope_cut(scopes, p)
        for p in ("layers.*.fc1", "bwd:*", "layers.0.attn", "layers.0.attn*", "!runner.*", "(no module)")
    ]
    check(
        [c["ids"] for c in got] == [[0, 1, 2], [2], [3], [3, 4], [5], []]
        and [c["negated"] for c in got] == [False, False, False, False, True, False]
        and got[5]["none"],
        f"a module's name takes both of its passes, a trailing * what is under it ({[c['ids'] for c in got]})",
    )
    try:
        scope_cut(scopes, "decoder.*")
        refused = ""
    except Refusal as e:
        refused = str(e)
    check(
        "no scope matches" in refused and "runner.sample" in refused,
        f"a pattern that names no scope is refused ({refused})",
    )

    run_dir = os.path.join(tmp, "scope")
    make_sampled(run_dir)
    whole = os.path.join(tmp, "be_scope_whole")
    be_run(run_dir, out=whole)
    mods = rows(os.path.join(whole, "module_by_step_kind.csv"))
    names = sorted({r["module"] for r in mods})
    pick = next(m for m in names if m.endswith("fc1"))
    t_all = sum(float(r["weighted time (ms)"]) for r in mods)
    t_pick = sum(float(r["weighted time (ms)"]) for r in mods if r["module"] == pick)
    for pattern, want_t, keeps in (
        (pick, t_pick, lambda m: m == pick),
        ("!" + pick, t_all - t_pick, lambda m: m != pick),
    ):
        out = os.path.join(tmp, "be_scope_" + ("not" if pattern.startswith("!") else "in"))
        res = be_run(run_dir, out=out, scope=pattern)
        cut = rows(os.path.join(out, "module_by_step_kind.csv"))
        check(
            cut
            and all(keeps(r["module"]) for r in cut)
            and close(sum(float(r["weighted time (ms)"]) for r in cut), want_t, 1e-9),
            f"--scope {pattern}: the module table holds those modules, with the time they had ({len(cut)} rows)",
        )
        ks = rows(os.path.join(out, "kernel_by_step_kind.csv"))
        check(
            close(sum(float(r["weighted time (ms)"]) for r in ks), want_t, 1e-9),
            f"--scope {pattern}: the kernels' time is the same cut",
        )
        check(
            rows(os.path.join(out, "step_periods.csv")) == rows(os.path.join(whole, "step_periods.csv"))
            and [r["steps"] for r in rows(os.path.join(out, "steps.csv"))]
            == [r["steps"] for r in rows(os.path.join(whole, "steps.csv"))],
            f"--scope {pattern}: every step stays, and the tables of whole steps are what they were",
        )
        with open(os.path.join(out, "birdeye.json"), encoding="utf-8") as f:
            meta = json.load(f)
        with open(os.path.join(out, "REPORT.md"), encoding="utf-8") as f:
            report = f.read()
        check(
            meta["scope"]["pattern"] == pattern
            and meta["options"]["scope"] == pattern
            and res["rules_fired"] is None
            and not os.path.exists(os.path.join(out, "rules.json"))
            and f"`--scope {pattern}`" in report
            and "the rules are not run" in report,
            f"--scope {pattern}: the report and birdeye.json say what was cut, and the rules are not run",
        )
    with open(os.path.join(whole, "REPORT.md"), encoding="utf-8") as f:
        check("Cut to a scope" not in f.read(), "a report of the whole run says nothing of a scope")
    try:
        be_run(run_dir, out=os.path.join(tmp, "be_scope_none"), scope="decoder.*")
        refused = ""
    except Refusal as e:
        refused = str(e)
    check("no scope matches" in refused, f"birdeye refuses a scope the run has none of ({refused[:80]})")


def test_sampled_timeline():
    """The window of a sampled run when a kernel is in flight as the records go off: it keeps its time.
    Step 0 is traced, step 1 is not (its host begin at 150), step 2 is traced (host begin at 400). Kernels:
    10 to 60, 90 to 200 (50 ns past where the records went off), 410 to 480. The span is 470; the records were
    off for 250, 50 of them busy; so the window is 270, 230 of it busy and 40 idle."""
    b = Builder(
        {
            "format": "test",
            "source": "synthetic",
            "same_clock": True,
            "coverage": [],
            "notes": [],
            "op_tree": False,
            "detail_sampled": True,
        }
    )
    iv = [(10, 60, 0), (90, 200, 0), (410, 480, 2)]
    steps = [
        {"step": 0, "start": 0, "end": 100, "fields": {"phase": "engine", "kind": "decode"}},
        {"step": 2, "start": 400, "end": 500, "fields": {"phase": "engine", "kind": "decode"}},
    ]
    every = {
        "step": np.arange(3),
        "kind": ["decode"] * 3,
        "phase": ["engine"] * 3,
        "host_begin": np.array([0, 150, 400]),
        "host_end": np.array([100, 390, 500]),
        "traced": np.array([True, False, True]),
        "fields": ["{}"] * 3,
    }
    b.add(
        {"rank": 0},
        len(iv),
        names=["gemm_kernel"],
        name_idx=[0] * len(iv),
        start=[x[0] for x in iv],
        end=[x[1] for x in iv],
        kind=[KIND_KERNEL] * len(iv),
        step=[x[2] for x in iv],
        ops=[],
        op_idx=[-1] * len(iv),
        inst=list(range(len(iv))),
        launch=[LAUNCH_EAGER] * len(iv),
        linked=[True] * len(iv),
        steps=steps,
        all_steps=every,
    )
    res = analyze(b.build())
    tl = {r[1]: r[2] for r in res["sheets"]["gpu_timeline"].rows}
    check(
        close(tl["total_time"], 270e-6)
        and close(tl["busy_time"], 230e-6)
        and close(tl["idle_time"], 40e-6)
        and res["summary"]["unrecorded_idle_ns"] == 200
        and "rank 0 0.000 ms" in res["sheets"]["gpu_timeline"].note,
        f"a kernel in flight when the records go off keeps its time: a window of 270 ns, 40 idle {tl}",
    )


def test_by_rank(tmp):
    """Every rank's time side by side. In table_two_ranks the GEMM kernel takes 20 ns on both ranks, the copies
    9 ns on both, and the collective 13 ns on rank 0 and 14 on rank 1. And --rank takes several ranks: each one's
    own tables in a folder, the tables across ranks once."""
    from ruppell.birdeye.analyses import parse_ranks

    res = analyze(table_two_ranks())
    kr = {r[1]: r for r in res["sheets"]["kernel_by_rank"].rows}
    cols = res["sheets"]["kernel_by_rank"].columns
    check(
        cols[:2] == ["category", "name"] and cols[-2:] == ["rank 0 (ms)", "rank 1 (ms)"],
        f"kernel_by_rank: the stats, then a column of time per rank {cols[-2:]}",
    )
    g, c = kr["gemm_kernel"], kr["ncclDevKernel_AllReduce_Sum"]
    check(
        g[2] == 2
        and close(g[3], 20e-6)
        and close(g[4], 20e-6)
        and close(g[5], 20e-6)
        and close(g[6], 0.0)
        and close(g[-2], 20e-6)
        and close(g[-1], 20e-6),
        f"a kernel the ranks agree on: spread 0 {g[2:7]}",
    )
    check(
        close(c[3], 13.5e-6)
        and close(c[4], 13e-6)
        and close(c[5], 14e-6)
        and close(c[6], 100 / 13.5)
        and c[7:9] == ["rank 1", "rank 0"]
        and c[9:11] == [2, 2]
        and close(c[-2], 13e-6)
        and close(c[-1], 14e-6),
        f"the collective: 13 and 14 ns, spread 7.4%, rank 1 highest {c[3:9]}",
    )
    check([r[1] for r in res["sheets"]["kernel_by_rank"].rows][0] == "gemm_kernel", "largest mean first")
    cr = res["sheets"]["category_by_rank"].rows
    check(
        len(cr) == 3
        and close(sum(r[2] for r in cr), (20 + 13.5 + 9) * 1e-6)
        and [r[5] for r in cr if r[0] == "GEMM"] == [0.0],
        "category_by_rank: three categories, the same sums",
    )
    one = analyze(test_by_rank.one_rank())
    check(
        "kernel_by_rank" not in one["sheets"] and one["skipped"]["kernel_by_rank"] == "the source has one rank",
        "a source of one rank: no tables by rank, with why",
    )

    check(
        parse_ranks(None) is None
        and parse_ranks(3) == [3]
        and parse_ranks("3") == [3]
        and parse_ranks("all") == "all"
        and parse_ranks("0,1") == [0, 1]
        and parse_ranks("0-4") == [0, 1, 2, 3, 4]
        and parse_ranks("1-3,4-6") == [1, 2, 3, 4, 5, 6]
        and parse_ranks("2, 0-2") == [2, 0, 1],
        "--rank: a number, all, a list, ranges; each rank once, in the order given",
    )
    for bad in ("x", "3-1", "0,,1", "-1", "0-"):
        try:
            parse_ranks(bad)
            check(False, f"--rank {bad} refused")
        except ValueError as e:
            check("--rank " + bad in str(e), f"--rank {bad} refused")
    both = analyze(table_two_ranks(), rank="all")
    check(
        [b["dir"] for b in both["by_rank"]] == ["rank_0", "rank_1"]
        and both["summary"]["rank"] == "rank 0"
        and both["summary"]["ranks_written"] == ["rank 0", "rank 1"]
        and dumps({**both, "sheets": both["by_rank"][0]["sheets"], "skipped": {}})
        == dumps(
            {
                **res,
                "sheets": {k: v for k, v in res["sheets"].items() if k in both["by_rank"][0]["sheets"]},
                "skipped": {},
                "summary": both["summary"],
            }
        ),
        "--rank all: the first rank's own sheets are the report's",
    )
    r1 = analyze(table_two_ranks(), rank=1)
    check(
        "by_rank" not in r1
        and "by_rank" not in res
        and dumps({"sheets": both["by_rank"][1]["sheets"], "skipped": {}, "summary": {}})
        == dumps(
            {
                "sheets": {k: v for k, v in r1["sheets"].items() if k in both["by_rank"][1]["sheets"]},
                "skipped": {},
                "summary": {},
            }
        ),
        "--rank all: rank 1's folder holds what --rank 1 computes; one rank asked for has no folders",
    )
    rev = analyze(table_two_ranks(), rank="1,0")
    check(
        rev["summary"]["rank"] == "rank 1" and [b["dir"] for b in rev["by_rank"]] == ["rank_1", "rank_0"],
        "--rank 1,0: the first named is the report's rank",
    )
    try:
        analyze(table_two_ranks(), rank="0-3")
        check(False, "a range past the run's ranks is refused")
    except ValueError as e:
        check("no rank 2" in str(e), f"a range past the run's ranks is refused ({str(e)[:50]})")


def _one_rank():
    b = Builder(
        {"format": "test", "source": "synthetic", "same_clock": True, "coverage": [], "notes": [], "op_tree": False}
    )
    b.add(
        {"rank": 0},
        1,
        names=["gemm_kernel"],
        name_idx=[0],
        start=[0],
        end=[10],
        kind=[KIND_KERNEL],
        step=[-1],
        ops=[],
        op_idx=[-1],
        inst=[0],
        launch=[LAUNCH_EAGER],
        linked=[True],
        steps=[],
    )
    return b.build()


test_by_rank.one_rank = _one_rank


def test_categories():
    bad = [(n[:70], c, categorize(n)) for n, c in REAL_NAMES if categorize(n) != c]
    check(not bad, f"category map on real names: {bad}")
    bad = [(n[:70], c, categorize(n)) for n, c in FORMS if categorize(n) != c]
    check(not bad, f"category map on names of a form: {bad}")
    from ruppell.limits import is_collective

    check(
        all(is_collective(n) == (c == "comm") for n, c in REAL_NAMES + FORMS),
        "the collective classifier and the category map agree on which kernels are communication",
    )
    # one answer, whoever asks: the old import path, the list the database stores, and the viewer's column
    from ruppell import classify
    from ruppell.birdeye import categories as old_path
    from ruppell.view import index as vindex

    names = [n for n, _ in REAL_NAMES + FORMS]
    want = [c for _, c in REAL_NAMES + FORMS]
    check(
        old_path.categorize is classify.categorize
        and old_path.RULES is classify.RULES
        and classify.is_collective is is_collective,
        "the old import path and the collective test are the classifier's own",
    )
    check(classify.categorize_many(names) == want, "categorize_many, which the database's names table stores, agrees")
    got = [vindex.CATEGORIES[vindex.category(n)] for n in names]
    bad = [(n[:60], c, g) for n, c, g in zip(names, want, got) if g != c]
    check(not bad, f"the viewer's category of every name is the classifier's: {bad[:5]}")
    from ruppell.classify import op_category

    ops = {
        "aten::conv2d": "conv",
        "aten::_convolution": "conv",
        "aten::cross_entropy_loss": "loss",
        "aten::nll_loss_nd": "loss",
        "aten::linear": "GEMM",
        "aten::conv_tbc": None,
        "aten::log_softmax": None,
        "Conv2d": None,
    }
    got_ops = {o: op_category(o) for o in ops}
    check(got_ops == ops, f"an op's name decides a convolution and a loss, as it does a GEMM ({got_ops})")
    check(
        classify.CATEGORIES[:11]
        == ["GEMM", "attention", "MoE", "norm", "elementwise", "reduce", "comm", "memcpy", "memset", "triton", "other"]
        and classify.CATEGORIES[11:] == ["conv", "state-space", "loss"],
        "the classes added later are listed after the others, whose numbers stay",
    )
    check(
        vindex.CATEGORIES == classify.CATEGORIES + ["marker"]
        and vindex.CATEGORIES[vindex.category("ruppell_step_marker(unsigned long)")] == "marker"
        and classify.is_marker("void ruppell_step_marker(unsigned long)")
        and not classify.is_marker("fused_moe_kernel"),
        "the viewer adds one category of its own, for ruppell's step markers",
    )
    import re

    util = Path(HERE, "..", "python", "ruppell", "view", "static", "util.js").read_text(encoding="utf-8")
    var = re.search(r"export const CAT_VAR = \{(.*?)\};", util, re.S).group(1)
    coloured = set(re.findall(r"\"?([A-Za-z-]+)\"?: \"--c-", var))
    check(
        coloured == set(vindex.CATEGORIES),
        f"the page has a colour for every category, and for no other ({sorted(coloured ^ set(vindex.CATEGORIES))})",
    )


# ---- (c) readers ---------------------------------------------------------------------------------


def test_ruppell(tmp):
    from test_offline import make
    from ruppell.engine import analyze_run
    from ruppell.export.chrome import build
    from ruppell.export.torch_profiler import write_ranks

    run_dir = os.path.join(tmp, "serve")
    make(os.path.join(run_dir, "host-100"), rank=0, engine=True, side_late=True)
    make(os.path.join(run_dir, "host-101"), rank=1, engine=True, side_late=True)
    t = load(run_dir)
    check([r["label"] for r in t.ranks] == ["rank 0", "rank 1"], f"ruppell ranks {[r['label'] for r in t.ranks]}")
    check(
        int((t.rank == 0).sum()) == 25 and int((t.launch[t.rank == 0] == LAUNCH_GRAPH).sum()) == 20,
        "ruppell reader: 25 kernels on rank 0, 20 replayed",
    )
    check(bool(t.linked.all()) and set(t.ops) == {"x"} and len(t.scopes) == 5, "ruppell reader: linked, ops, scopes")
    check(len(t.steps["step"]) == 10 and set(t.step_kinds) == {"decode"}, "ruppell reader: 5 decode steps per rank")
    a = analyze_run(run_dir)["analyses"][0]
    d = a.proc.d[~a.is_marker]
    res = analyze(t)
    tl = {r[1]: r[2] for r in res["sheets"]["gpu_timeline"].rows if r[0] == "rank 0"}
    check(close(tl["total_time"], int(d["end"].max() - d["start"].min()) / 1e6), "ruppell: total time from the engine")
    st = res["sheets"]["steps"].rows[0]
    check(st[2] == 5 and close(st[9], 5.0) and close(st[11], 4.0) and close(st[12], 1.0), f"ruppell steps row {st}")
    w = load(run_dir, steps=(1, 3))
    check(int((w.rank == 0).sum()) == 15 and len(w.steps["step"]) == 6, "--steps 1:3 keeps three steps' kernels")
    # phases in realtime seconds through the clock pairs (sdk = realtime + 1e9 ns), as the census places them
    t0 = (100000 - 10**9) / 1e9
    rp = analyze(t, phases={"early": (t0, t0 + 10e-6), "late": (t0 + 10e-6, t0 + 1.0)})
    lab = {r[1]: r[2] for r in rp["sheets"]["steps"].rows if r[0] == "rank 0"}
    check(lab == {"early / decode": 2, "late / decode": 3}, f"--phase splits the step tables {lab}")
    check(
        len(rp["sheets"]["kernel_summary"].rows) == len(res["sheets"]["kernel_summary"].rows)
        and rp["summary"]["kernels"] == res["summary"]["kernels"],
        "--phase cuts nothing: the kernel tables are the whole run's",
    )
    # --window cuts every table to the steps that start in it (steps start 8.2 us apart; 12 us falls between steps 1 and 2)
    from ruppell.birdeye import parse_window, run as be_run, source

    sw = source(run_dir, window=parse_window("+0.000012:"))
    wi = sw.info["time_window"]
    check(
        wi["steps"] == [2, 4]
        and wi["steps_in_window"] == 6
        and len(sw.steps["step"]) == 6
        and int((sw.kernels().rank == 0).sum()) == 15,
        f"--window +12us: is steps 2..4 on both ranks {wi}",
    )
    sa = source(run_dir, window=parse_window(f"{t0}:{t0 + 12e-6}"))
    check(
        sa.info["time_window"]["steps"] == [0, 1] and len(sa.steps["step"]) == 4,
        "--window on the realtime clock: steps 0..1",
    )
    check(
        source(run_dir, window=parse_window(":+0.000004")).info["time_window"]["steps"] == [0, 0],
        "--window :+4us is the first step",
    )
    for bad, kw, what in [
        ("+5:", {}, "a window no step starts in"),
        ("+0:", {"steps": (1, 3)}, "--steps with --window"),
    ]:
        try:
            source(run_dir, window=parse_window(bad), **kw)
            check(False, f"refused: {what}")
        except ValueError as e:
            check(True, f"refused: {what} ({str(e)[:70]})")
    for bad in ("600", ":", "a:b"):
        try:
            parse_window(bad)
            check(False, f"--window {bad} refused")
        except ValueError:
            check(True, f"--window {bad} refused")
    rw = be_run(run_dir, out=os.path.join(tmp, "be_window"), window="+0.000012:")
    with open(os.path.join(tmp, "be_window", "REPORT.md"), encoding="utf-8") as f:
        rep = f.read()
    check(
        rw["window"]["steps"] == [2, 4]
        and "the 6 steps that start in the window +0.000012:" in rep
        and "Steps: 2:4" in rep
        and "Window in the source" not in rep,
        "birdeye --window: the report says which steps the window was",
    )
    with open(os.path.join(tmp, "be_window", "birdeye.json"), encoding="utf-8") as f:
        bw = json.load(f)
    check(
        bw["window"] == rw["window"]
        and bw["window"]["steps_in_window"] == 6
        and bw["options"]["window"] == "+0.000012:",
        "birdeye.json holds the window as resolved (its steps and times), beside the option as given",
    )
    # --rank all: the report as before, each rank's own tables in a folder, the tables across ranks once
    ra = be_run(run_dir, out=os.path.join(tmp, "be_all"), rank="all")
    one = be_run(run_dir, out=os.path.join(tmp, "be_r1"), rank=1)
    d0, d1 = os.path.join(tmp, "be_all", "rank_0"), os.path.join(tmp, "be_all", "rank_1")
    with open(os.path.join(tmp, "be_all", "REPORT.md"), encoding="utf-8") as f:
        rep = f.read()
    same = lambda a_, b_: Path(a_).read_bytes() == Path(b_).read_bytes()  # noqa: E731
    check(
        ra["rank_dirs"] == {"rank 0": d0, "rank 1": d1}
        and one["rank_dirs"] == {}
        and not os.path.exists(os.path.join(tmp, "be_r1", "rank_1")),
        "birdeye --rank all: a folder per rank; one rank asked for: none",
    )
    check(
        same(os.path.join(d0, "kernel_summary.csv"), os.path.join(tmp, "be_all", "kernel_summary.csv"))
        and same(os.path.join(d1, "kernel_summary.csv"), os.path.join(tmp, "be_r1", "kernel_summary.csv"))
        and same(os.path.join(d1, "kernel_by_step_kind.csv"), os.path.join(tmp, "be_r1", "kernel_by_step_kind.csv")),
        "birdeye --rank all: rank_1/ holds the tables --rank 1 writes, rank_0/ the report's",
    )
    check(
        not os.path.exists(os.path.join(d0, "gpu_timeline.csv"))
        and not os.path.exists(os.path.join(d0, "kernel_by_rank.csv"))
        and os.path.exists(os.path.join(tmp, "be_all", "kernel_by_rank.csv")),
        "birdeye --rank all: the tables across ranks are written once, not per rank",
    )
    check(
        "## Across ranks (`category_by_rank.csv`, `kernel_by_rank.csv`)" in rep
        and "`rank_1/` (rank 1)" in rep
        and "- `rank_1/`: rank 1's own tables" in rep,
        "the report has the ranks side by side, and names each rank's folder",
    )
    with open(os.path.join(tmp, "be_all", "birdeye.json"), encoding="utf-8") as f:
        bj = json.load(f)
    check(
        [b["dir"] for b in bj["by_rank"]] == ["rank_0", "rank_1"]
        and bj["by_rank"][1]["summary"]["rank"] == "rank 1"
        and bj["options"]["rank"] == "all",
        "birdeye.json names the folders, with each rank's summary",
    )

    # the run's Chrome trace and PyTorch-profiler export give the run's numbers
    chrome = os.path.join(tmp, "trace.json")
    with open(chrome, "w") as f:
        json.dump(build(run_dir), f)
    tc = read_json(chrome)
    rc = analyze(tc)
    check([r["label"] for r in tc.ranks] == ["rank 0", "rank 1"], "Chrome trace reader: ranks")
    same = all(
        close(a_[2], b_[2]) for a_, b_ in zip(res["sheets"]["gpu_timeline"].rows, rc["sheets"]["gpu_timeline"].rows)
    )
    check(
        same and len(res["sheets"]["gpu_timeline"].rows) == len(rc["sheets"]["gpu_timeline"].rows),
        "Chrome trace reader: the same gpu_timeline as the run",
    )
    k1 = sorted((r[2], r[5], round(r[4], 6)) for r in res["sheets"]["kernel_summary"].rows)
    k2 = sorted((r[2], r[5], round(r[4], 6)) for r in rc["sheets"]["kernel_summary"].rows)
    check(k1 == k2, "Chrome trace reader: the same kernel_summary as the run")
    check(rc["sheets"]["steps"].rows == res["sheets"]["steps"].rows, "Chrome trace reader: the same steps table")
    tdir = os.path.join(tmp, "tl")
    write_ranks(run_dir, tdir)
    tt = load(tdir)
    rt = analyze(tt)
    check(
        [r["label"] for r in tt.ranks] == ["rank 0", "rank 1"],
        f"torch export reader: ranks {[r['label'] for r in tt.ranks]}",
    )
    check(
        all(
            close(a_[2], b_[2]) for a_, b_ in zip(res["sheets"]["gpu_timeline"].rows, rt["sheets"]["gpu_timeline"].rows)
        ),
        "torch export reader: the same gpu_timeline as the run",
    )
    ops = {r[0] for r in rt["sheets"]["ops_summary"].rows}
    check("layers.*.fc1" in ops and rt["sheets"]["steps"].rows[0][2] == 5, f"torch export reader: ops by path {ops}")
    return run_dir


def test_report_says(tmp):
    """What a report must say for itself: the DuckDB that computed it (a script that redirects stderr hides the
    warning for an old one); and that the device sheet follows a cut to some steps."""
    from ruppell.birdeye.report import duckdb_row, duckdb_version
    from ruppell.view import synth

    old = duckdb_row("1.4.5")
    check(
        old[0] == "Computed with"
        and "older than 2.0" in old[1]
        and "pip install 'duckdb>=2.0'" in old[1]
        and duckdb_row("2.0.0") == ["Computed with", "DuckDB 2.0.0"],
        "the report's DuckDB line: the version, and the warning for one older than 2.0",
    )
    d = os.path.join(tmp, "counted")
    synth.make(d, ranks=1, steps=60, layers=2, seed=1)
    o_all, o_cut = os.path.join(tmp, "be_counted"), os.path.join(tmp, "be_counted_cut")
    run(d, out=o_all, rules=False)
    run(d, out=o_cut, steps=(10, 40), rules=False)
    whole, cut = (json.loads(Path(o, "birdeye.json").read_text(encoding="utf-8")) for o in (o_all, o_cut))
    rep_all, rep_cut = (Path(o, "REPORT.md").read_text(encoding="utf-8") for o in (o_all, o_cut))
    check(
        whole["duckdb"] == duckdb_version() and "| Computed with | DuckDB" in rep_all,
        "birdeye.json and REPORT.md name the DuckDB that computed the tables",
    )
    # the device sheet is made from the run database, so it follows the cut: the readings inside the cut's
    # steps' span, the steps of the cut by kind, and no note that it is the whole run's
    da_all, da_cut = (rows(os.path.join(o, "device_activity.csv")) for o in (o_all, o_cut))
    over_all, over_cut = ({r["over"]: r for r in da} for da in (da_all, da_cut))
    n_all, n_cut = (
        sum(int(float(r["steps"])) for r in da if r["over"] != "the run" and r["steps"]) for da in (da_all, da_cut)
    )
    check(
        da_cut
        and "device_activity" not in cut["notes_per_sheet"]
        and "device_activity" not in whole["notes_per_sheet"]
        and 0 < int(float(over_cut["the run"]["samples"])) < int(float(over_all["the run"]["samples"]))
        and 0 < n_cut <= 31
        and n_cut < n_all
        and "## Device activity" in rep_cut,
        f"a report cut to some steps has a device sheet of those steps, with no note ({over_cut['the run']['samples']} of "
        f"{over_all['the run']['samples']} readings, {n_cut} of {n_all} steps); a whole report covers the run",
    )


def test_rocprof(tmp):
    d = os.path.join(tmp, "rocprof")
    os.makedirs(d)
    head = [
        "Kind",
        "Agent_Id",
        "Queue_Id",
        "Stream_Id",
        "Thread_Id",
        "Dispatch_Id",
        "Kernel_Id",
        "Kernel_Name",
        "Correlation_Id",
        "Start_Timestamp",
        "End_Timestamp",
    ]
    ks = [
        ("ruppell_step_marker(unsigned long)", 1000, 1001),
        ("Cijk_Alik_Bljk_BBS_BH_MT64x16x128", 1010, 1050),
        ("void vllm::cross_device_reduce_1stage<__hip_bfloat16, 4>(vllm::RankData*)", 1050, 1080),
        ("__amd_rocclr_copyBuffer", 1080, 1090),
        ("ruppell_step_marker(unsigned long)", 1100, 1101),
        ("_mxfp8_linear_kernel", 2000, 2010),
    ]
    with open(os.path.join(d, "4242_kernel_trace.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for i, (n, s, e) in enumerate(ks):
            w.writerow(["KERNEL_DISPATCH", 4, "0x1", 0, 9, i + 1, i + 1, n, i + 1, s, e])
    with open(os.path.join(d, "4242_memory_copy_trace.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Kind",
                "Direction",
                "Stream_Id",
                "Source_Agent_Id",
                "Destination_Agent_Id",
                "Correlation_Id",
                "Start_Timestamp",
                "End_Timestamp",
            ]
        )
        w.writerow(["MEMORY_COPY", "DEVICE_TO_DEVICE", 0, 4, 4, 99, 1085, 1095])
    t = load(d)
    check(
        len(t.ranks) == 1
        and len(t.steps["step"]) == 1
        and int((t.step == 0).sum()) == 4
        and int((t.step < 0).sum()) == 1,
        "rocprof: one process, one step from the markers",
    )
    res = analyze(t)
    tl = {r[1]: r[2] for r in res["sheets"]["gpu_timeline"].rows if r[0] == "rank 0"}
    # copies: the rocclr copy kernel [1080,1090) (TraceLens's legacy rule) and the memory copy [1085,1095)
    check(
        close(tl["total_memcpy_time"], 15e-6)
        and close(tl["total_comm_time"], 30e-6)
        and close(tl["total_time"], 1000e-6),
        f"rocprof timeline {tl}",
    )
    check({r[0] for r in res["sheets"]["category_summary"].rows} == {"GEMM", "comm", "memcpy"}, "rocprof categories")
    ks_ = {r[1] for r in res["sheets"]["kernel_summary"].rows}
    check(ks_ == {""}, f"rocprof: no launches, no parent op {ks_}")


def kineto_trace():
    E = []

    def X(cat, name, ts, dur, **args):
        E.append(
            {
                "ph": "X",
                "cat": cat,
                "name": name,
                "pid": 0 if cat in ("kernel", "gpu_memcpy", "gpu_user_annotation") else 100,
                "tid": 7 if cat in ("kernel", "gpu_memcpy", "gpu_user_annotation") else 1,
                "ts": ts,
                "dur": dur,
                "args": args,
            }
        )

    bf = "c10::BFloat16"
    X("user_annotation", "ProfilerStep#7", 0, 100)
    X("gpu_user_annotation", "ProfilerStep#7", 10, 80)
    X("cpu_op", "aten::mm", 1, 10, **{"Input Dims": [[8, 2048], [2048, 2048]], "Input type": [bf, bf]})
    X("cuda_runtime", "hipLaunchKernel", 2, 1, correlation=1)
    X("kernel", "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x64x8", 20, 6.76, correlation=1, stream=7, device=0)
    X(
        "cpu_op",
        "aten::linear",
        12,
        10,
        **{"Input Dims": [[2, 4, 2048], [6144, 2048], [6144]], "Input type": [bf, bf, bf]},
    )
    X("cpu_op", "aten::addmm", 13, 8, **{"Input Dims": [[6144], [8, 2048], [2048, 6144]], "Input type": [bf, bf, bf]})
    X("cuda_runtime", "hipLaunchKernel", 14, 1, correlation=2)
    X("cuda_runtime", "hipLaunchKernel", 15, 1, correlation=3)
    X("kernel", "Cijk_Alik_Bljk_BBS_BH_MT64x16x128", 30, 7, correlation=2, stream=7, device=0)
    X("kernel", "_mxfp8_linear_kernel", 37, 1, correlation=3, stream=7, device=0)
    X("cuda_runtime", "hipGraphLaunch", 40, 2, correlation=4)
    X("kernel", "triton_poi_fused_add_0", 50, 2, correlation=4, stream=7, device=0)
    X("kernel", "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", 52, 3, correlation=4, stream=7, device=0)
    X("cpu_op", "aten::copy_", 44, 3)
    X("cuda_runtime", "hipMemcpyAsync", 45, 1, correlation=5)
    X("gpu_memcpy", "Memcpy DtoD (Device -> Device)", 60, 4, correlation=5, stream=7, device=0)
    X("kernel", "unlinked_kernel", 70, 1, correlation=99, stream=7, device=0)
    return {"traceEvents": E, "distributedInfo": {"rank": 3}, "displayTimeUnit": "ms"}


def test_kineto(tmp):
    p = os.path.join(tmp, "k.json")
    Path(p).write_text(json.dumps(kineto_trace()))
    pz = os.path.join(tmp, "k.json.gz")
    with gzip.open(pz, "wt") as f:
        json.dump(kineto_trace(), f)
    for path in (p, pz):
        out = os.path.join(tmp, "out_" + os.path.basename(path).replace(".", "_"))
        res = run(path, out=out)
        check(
            res["summary"]["rank"] == "rank 3" and res["summary"]["kernels"] == 6 and res["summary"]["unlinked"] == 1,
            f"kineto reader ({os.path.basename(path)}): rank, kernels, unlinked {res['summary']}",
        )
        g = {(r["name"], r["param: M"], r["param: N"], r["param: K"]): r for r in rows(os.path.join(out, "GEMM.csv"))}
        mm = g.get(("aten::mm", "8", "2048", "2048"))
        am = g.get(("aten::addmm", "8", "6144", "2048"))
        check(
            mm is not None
            and close(fnum(mm["GFLOPS_first"]), 0.067108864)
            and close(fnum(mm["Data Moved (MB)_first"]), 8.0625)
            and close(fnum(mm["FLOPS/Byte_first"]), 7.937984496124031)
            and close(fnum(mm["Kernel Time (µs)_sum"]), 6.76, rel=1e-6),
            f"kineto GEMM aten::mm {mm}",
        )
        # the innermost op (addmm inside linear) owns both its kernels: one invocation, their union
        check(
            am is not None and am["name_count"] == "1" and close(fnum(am["Kernel Time (µs)_sum"]), 8.0),
            f"kineto GEMM aten::addmm {am}",
        )
    ops = {r["name"]: r for r in rows(os.path.join(tmp, "out_k_json", "ops_summary.csv"))}
    check(
        set(ops) == {"aten::mm", "aten::addmm", "graph", "aten::copy_", "unlinked"}
        and close(fnum(ops["graph"]["total_direct_kernel_time_sum"]), 2.0)
        and ops["graph"]["Count"] == "1",
        f"kineto ops: no-op kernels under their launch, collectives excluded {list(ops)}",
    )
    ks = {r["Kernel name"]: r for r in rows(os.path.join(tmp, "out_k_json", "kernel_summary.csv"))}
    check(
        ks["triton_poi_fused_add_0"]["Parent cpu_op"] == "graph"
        and ks["triton_poi_fused_add_0"]["Parent op category"] == "triton"
        and ks["_mxfp8_linear_kernel"]["Parent op category"] == "GEMM",
        "kineto kernel_summary: parents and categories",
    )
    tl = {r["type"]: fnum(r["time ms"]) for r in rows(os.path.join(tmp, "out_k_json", "gpu_timeline.csv"))}
    check(
        close(tl["total_memcpy_time"], 0.004)
        and close(tl["total_comm_time"], 0.003)
        and close(tl["total_time"], 0.051),
        f"kineto timeline {tl}",
    )
    st = rows(os.path.join(tmp, "out_k_json", "steps.csv"))
    check(len(st) == 1 and st[0]["step kind"] == "ProfilerStep" and st[0]["steps"] == "1", f"kineto steps {st}")


def test_compare_cli(tmp, run_dir):
    from test_offline import make

    other = os.path.join(tmp, "serve3")
    make(os.path.join(other, "host-100"), rank=0, engine=True, replays=3)
    a = os.path.join(tmp, "rep_a")
    run(run_dir, out=a)
    res = compare(os.path.join(tmp, "cmp"), [a, other], ["base", "cand"])
    c = rows(os.path.join(tmp, "cmp", "compare_gpu_timeline.csv"))
    r = next(x for x in c if x["rank"] == "rank 0" and x["type"] == "busy_time")
    check(
        close(fnum(r["cand::time ms__diff"]), fnum(r["cand::time ms"]) - fnum(r["base::time ms"]))
        and close(fnum(r["cand::time ms__pct"]), (fnum(r["cand::time ms"]) / fnum(r["base::time ms"]) - 1) * 100),
        f"compare: diff and pct against the baseline {r}",
    )
    check(
        os.path.exists(os.path.join(tmp, "cmp", "COMPARE.md"))
        and os.path.exists(os.path.join(tmp, "cmp", "cand", "REPORT.md"))
        and "compare_steps" in {os.path.splitext(os.path.basename(f))[0] for f in res["files"]},
        "compare: report of a source, COMPARE.md",
    )
    import duckdb

    con = duckdb.connect(os.path.join(tmp, "cmp", "compare.duckdb"), read_only=True)
    db = con.execute("SELECT * FROM compare_gpu_timeline").fetchall()
    cols = [d[0] for d in con.description]
    n_rep = con.execute("SELECT tag, count(*) FROM report_gpu_timeline GROUP BY tag ORDER BY tag").fetchall()
    con.close()
    csv_rows = [[x[k] for k in cols] for x in c]
    check(
        cols == list(c[0])
        and [["" if v is None else (repr(v) if isinstance(v, float) else v) for v in r] for r in db] == csv_rows
        and n_rep
        == [
            ("base", len(rows(os.path.join(a, "gpu_timeline.csv")))),
            ("cand", len(rows(os.path.join(tmp, "cmp", "cand", "gpu_timeline.csv")))),
        ],
        f"compare.duckdb: the merge as its CSV, every report's rows ({n_rep})",
    )
    try:
        compare(os.path.join(tmp, "cmp3"), [a, other], ["x", "x"])
        check(False, "compare: repeated tags refused")
    except ValueError as e:
        check("repeat" in str(e), "compare: repeated tags refused")
    env = dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "python"))
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruppell",
            "birdeye",
            run_dir,
            "--out",
            os.path.join(tmp, "cli"),
            "--steps",
            "1:3",
            "--phase",
            "all=0:1e12",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    check(p.returncode == 0 and os.path.exists(os.path.join(tmp, "cli", "REPORT.md")), f"CLI birdeye {p.stderr[-800:]}")
    md = Path(tmp, "cli", "REPORT.md").read_text() if p.returncode == 0 else ""
    check(
        "## Coverage" in md and "## What stands out" in md and "steps 1:3" in md.replace("Steps: 1:3", "steps 1:3"),
        "REPORT.md sections",
    )
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruppell",
            "birdeye-compare",
            os.path.join(tmp, "cmp2"),
            a,
            os.path.join(tmp, "cli"),
            "--tags",
            "all,window",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    check(
        p.returncode == 0 and os.path.exists(os.path.join(tmp, "cmp2", "compare_category_summary.csv")),
        f"CLI birdeye-compare {p.stderr[-800:]}",
    )


def test_rocm_spellings():
    """ROCm's Kineto names keep the kernel descriptor's `.kd`; rocprofv3 7.2 writes Agent_Id as "Agent N"."""
    from ruppell.birdeye.readers import kernel_symbol
    from ruppell.validate.witness import _agent

    check(
        kernel_symbol("bwd_kernel_fuse.kd") == "bwd_kernel_fuse"
        and kernel_symbol("void f<int>(int*) [clone .kd]") == "void f<int>(int*)"
        and kernel_symbol("kd_kernel") == "kd_kernel"
        and kernel_symbol("Cijk_MT64x16x128") == "Cijk_MT64x16x128",
        "kernel names: the .kd suffix dropped, nothing else",
    )
    check(
        _agent("Agent 2") == 2 and _agent("4") == 4 and _agent("0x1") == 1 and _agent("") is None,
        "rocprofv3 Agent_Id: a number or 'Agent N'",
    )


def main():
    test_arithmetic()
    test_by_step_kind()
    test_sampled_timeline()
    test_categories()
    test_rocm_spellings()
    with tempfile.TemporaryDirectory() as tmp:
        test_by_rank(tmp)
        test_sampled_run(tmp)
        test_tables(tmp)
        test_classes(tmp)
        test_classes_file(tmp)
        test_by_module(tmp)
        test_step_periods(tmp)
        test_step_coverage(tmp)
        test_medians(tmp)
        test_scope_cut(tmp)
        run_dir = test_ruppell(tmp)
        test_report_says(tmp)
        test_rocprof(tmp)
        test_kineto(tmp)
        test_compare_cli(tmp, run_dir)
    print(f"birdeye offline: {len(PASSED)} checks passed, {len(FAILED)} failed")
    if FAILED:
        sys.exit(1)


if __name__ == "__main__":
    main()
