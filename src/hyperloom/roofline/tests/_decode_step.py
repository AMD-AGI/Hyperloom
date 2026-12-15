# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A decode step listed operator by operator, so a test can state the PerfModel ceiling it expects exactly.

Each operator is sized with the per-op formulas the unit tests pin on their own; what a test writes out by hand is
which operators a step runs, the width each one reads at and how many times it repeats.
"""

from __future__ import annotations

import dataclasses

from hyperloom.roofline import roofline_ceiling as rc


@dataclasses.dataclass(frozen=True)
class Op:
    """One operator of a decode step and how many times the step runs it."""

    flops: float
    moved: float
    repeat: int


def gemm(*, m: int, k: int, n: int, weight_bpe: float, act_bpe: float, repeat: int) -> Op:
    return Op(
        rc._gemm_flops(M=m, N=n, K=k), rc._gemm_bytes(M=m, N=n, K=k, weight_bpe=weight_bpe, act_bpe=act_bpe), repeat
    )


def moe(shape: rc._MoeShape, *, weight_bpe: float, act_bpe: float, repeat: int) -> Op:
    return Op(rc._fused_moe_flops(shape), rc._fused_moe_bytes(shape, weight_bpe=weight_bpe, act_bpe=act_bpe), repeat)


def decode_attention(
    *, batch: int, heads: int, kv_heads: int, head_dim: int, kv_len: int, act_bpe: float, repeat: int
) -> Op:
    shape = rc._SdpaShape(B=batch, N_Q=1, H_Q=heads, N_KV=kv_len, H_KV=kv_heads, d_h_qk=head_dim, d_h_v=head_dim)
    return Op(rc._sdpa_flops(shape, causal=False), rc._sdpa_bytes(shape, act_bpe), repeat)


def ceiling(ops: list[Op], *, batch: int, bandwidth_gbps: float, peak_tflops: float) -> float:
    """``batch`` tokens per step, the step being every op's slower side -- compute or memory -- times its repeat."""
    step = sum(op.repeat * max(op.flops / (peak_tflops * 1e12), op.moved / (bandwidth_gbps * 1e9)) for op in ops)
    return batch / step
