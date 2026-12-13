# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Analytic performance ceilings for the roofline.

Hyperloom 1.x's module, carried without the parts that read a 1.x session's state (the runtime workload, the
baseline's server args) and without the image-generation ceiling, which 2.0 serves no workload for. What is
here is as it was, but ``resolve_runtime_dtype``, which takes the launch's server args in place of the state.
``hyperloom.roofline.ceiling`` is 2.0's entry.
"""

from __future__ import annotations

import dataclasses as _dc
from dataclasses import dataclass
from typing import Any

from hyperloom_common.gpu_card import GpuCard
from hyperloom.roofline._carried import server_arg_value
from hyperloom.roofline.roofline_model_meta import (
    QUANT_WEIGHT_BYTES,
    ModelMeta,
    active_bytes,
    resolve_dtype_bytes,
)


#: The other tags a run's config or server args spell each precision as.
_PRECISION_SPELLINGS: dict[str, tuple[str, ...]] = {
    "bf16": ("bfloat16",),
    "fp16": ("float16",),
    "fp8": ("float8_e4m3fn", "float8_e5m2"),
    "fp4": ("mxfp4", "float4"),
    "fp32": ("float32",),
}
_PRECISION_TAGS: dict[str, str] = {
    tag: precision for precision, spellings in _PRECISION_SPELLINGS.items() for tag in (precision, *spellings)
}


@dataclass(frozen=True)
class RuntimeDtype:
    """Resolved runtime precision provenance for the roofline ceiling."""

    weight_dtype_bytes: float
    activation_dtype_bytes: float
    weight_dtype_tag: str
    quantization: str
    source: str
    compute_precision_tag: str = ""



def resolve_runtime_dtype(
    server_args: str,
    meta: "ModelMeta",
) -> RuntimeDtype:
    """Resolve the runtime weight/activation dtype from the actual run: the launch's server args."""
    args = server_args
    quant = server_arg_value(args, "--quantization").lower()
    dtype_arg = server_arg_value(args, "--dtype").lower()

    act_bytes = max(resolve_dtype_bytes(dtype_arg) if dtype_arg else 2.0, 2.0)

    if quant and quant in QUANT_WEIGHT_BYTES:
        wb = QUANT_WEIGHT_BYTES[quant]
        return RuntimeDtype(
            weight_dtype_bytes=wb,
            activation_dtype_bytes=act_bytes,
            weight_dtype_tag=quant,
            quantization=quant,
            source="server_args_quantization",
            compute_precision_tag=_compute_tag_for_bytes(wb),
        )
    # On-disk weights already sub-bf16 → pre-quantized checkpoint.
    meta_w_bytes = float(getattr(meta, "weight_dtype_bytes", 0.0) or 0.0)
    if 0 < meta_w_bytes < 2.0:
        wb = meta_w_bytes
        return RuntimeDtype(
            weight_dtype_bytes=wb,
            activation_dtype_bytes=act_bytes,
            weight_dtype_tag="quantization_config",
            quantization="quantization_config",
            source="quantization_config",
            compute_precision_tag=_compute_tag_for_bytes(wb),
        )
    if dtype_arg:
        b = resolve_dtype_bytes(dtype_arg)
        return RuntimeDtype(
            weight_dtype_bytes=b,
            activation_dtype_bytes=act_bytes,
            weight_dtype_tag=dtype_arg,
            quantization="none",
            source="server_args_dtype",
            compute_precision_tag=_compute_tag_for_bytes(b),
        )
    # No weight-quantization signal: serve at the checkpoint dtype, floored at bf16.
    cfg_b = min(meta_w_bytes, 2.0) if meta_w_bytes > 0 else 2.0
    return RuntimeDtype(
        weight_dtype_bytes=cfg_b,
        activation_dtype_bytes=act_bytes,
        weight_dtype_tag="config_torch_dtype",
        quantization="none",
        source="config_torch_dtype",
        compute_precision_tag=_compute_tag_for_bytes(cfg_b),
    )


def _compute_tag_for_bytes(weight_bytes: float) -> str:
    """Map weight bytes-per-element to the precision the compute ceiling is resolved at."""
    if weight_bytes <= 0.5:
        return "fp4"
    if weight_bytes <= 1.0:
        return "fp8"
    if weight_bytes <= 2.0:
        return "bf16"
    return "fp32"


def apply_runtime_dtype(meta: "ModelMeta", rt: RuntimeDtype) -> "ModelMeta":
    """Rescale runtime weights; experts stored at a precision of their own keep it."""
    import dataclasses as _dc

    cfg_b = float(meta.weight_dtype_bytes or 0.0)
    rt_b = float(rt.weight_dtype_bytes or 0.0)
    if cfg_b <= 0 or rt_b <= 0 or abs(cfg_b - rt_b) < 1e-9:
        return _dc.replace(meta, weight_dtype_bytes=rt_b or cfg_b)
    scale = rt_b / cfg_b
    # The override names one precision, so it reaches only the weights stored at the one it replaces.
    experts_follow = meta.expert_weight_dtype_bytes == cfg_b
    non_expert_bytes = int((meta.weight_bytes - meta.expert_weight_bytes) * scale)
    expert_bytes = int(meta.expert_weight_bytes * scale) if experts_follow else meta.expert_weight_bytes
    return _dc.replace(
        meta,
        weight_dtype_bytes=rt_b,
        expert_weight_dtype_bytes=rt_b if experts_follow else meta.expert_weight_dtype_bytes,
        weight_bytes=non_expert_bytes + expert_bytes,
        active_weight_bytes=active_bytes(non_expert_bytes, expert_bytes, meta.num_experts, meta.experts_per_tok),
        expert_weight_bytes=expert_bytes,
    )


def _compute_peak(target: ComputeTarget) -> tuple[float, str]:
    """Per-GPU ``(TFLOPS, convention)``: the card's vendor peak, else ``(0.0, "unknown")``."""
    precision = _PRECISION_TAGS.get(target.precision_tag.strip().lower())
    if precision is None:
        return 0.0, "unknown"
    vendor = target.card.peak_tflops(precision) if target.card is not None else None
    return (vendor, "vendor") if vendor else (0.0, "unknown")


def _bandwidth_bytes_per_sec(card: GpuCard | None, num_gpus: int) -> float:
    """The memory bandwidth of ``num_gpus`` of ``card``; ``0.0`` when unknown."""
    per_gpu = card.memory_bandwidth_gbps if card is not None else None
    return (per_gpu or 0.0) * 1e9 * max(num_gpus, 1)


def compute_kv_bytes_per_token(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: float,
) -> int:
    """KV cache footprint per generated token, summed over all layers (the ``2`` covers K + V)."""
    return int(2 * num_layers * num_kv_heads * head_dim * kv_dtype_bytes)


@dataclass(frozen=True)
class DecodeShape:
    """The serving shape a decode ceiling is evaluated at: input/output sequence lengths and concurrent requests."""

    isl: int
    osl: int
    concurrency: int


@dataclass(frozen=True)
class ComputeTarget:
    """The GPUs a ceiling is resolved for: the card, how many serve the model, and the TFLOPS precision."""

    card: GpuCard | None
    num_gpus: int
    precision_tag: str


def compute_theoretical_peak_output_tok_per_sec(
    meta: ModelMeta, shape: DecodeShape, *, card: GpuCard | None, num_gpus: int, kv_dtype_bytes: float
) -> float:
    """Decode-only memory-bound ceiling for ``output_throughput`` (returns 0.0, never raises, without a card bandwidth / on a degenerate divisor). ``meta.active_weight_bytes`` shrinks per-token IO for MoE."""
    bw_total_bytes_per_sec = _bandwidth_bytes_per_sec(card, num_gpus)
    if bw_total_bytes_per_sec <= 0:
        return 0.0
    batch = max(shape.concurrency, 1)
    kv_bytes = compute_kv_bytes_per_token(
        num_layers=meta.num_layers,
        num_kv_heads=meta.num_kv_heads,
        head_dim=meta.head_dim,
        kv_dtype_bytes=kv_dtype_bytes,
    )
    # Average KV-cache length during decode (isl + half of osl).
    kv_seq_len = max(int(shape.isl) + int(shape.osl) // 2, 1)
    # Per-decode-step weight IO; MoE uses the coupon activated-expert fraction ``1-(1-k/n)^B``; dense reads full
    # ``weight_bytes`` each step.
    weight_bytes, active_weight_bytes = meta.weight_bytes, meta.active_weight_bytes
    num_experts, experts_per_tok, expert_weight_bytes = meta.num_experts, meta.experts_per_tok, meta.expert_weight_bytes
    if num_experts > 0 and experts_per_tok > 0 and expert_weight_bytes > 0:
        non_expert_bytes = max(int(weight_bytes) - int(expert_weight_bytes), 0)
        activated_fraction = 1.0 - (1.0 - experts_per_tok / num_experts) ** batch
        effective_weight = non_expert_bytes + activated_fraction * int(expert_weight_bytes)
    else:
        effective_weight = float(
            int(active_weight_bytes) if active_weight_bytes and active_weight_bytes > 0 else int(weight_bytes)
        )
    bytes_per_token_total = effective_weight / batch + kv_bytes * kv_seq_len
    if bytes_per_token_total <= 0:
        return 0.0
    return bw_total_bytes_per_sec / bytes_per_token_total


def compute_compute_bound_ceiling_tok_per_sec(
    target: ComputeTarget, *, active_weight_bytes: int, weight_bytes: int, weight_dtype_bytes: float
) -> float:
    """Decode-only compute-bound ceiling for ``output_throughput``."""
    peak_tflops, _ = _compute_peak(target)
    if peak_tflops <= 0 or weight_dtype_bytes <= 0:
        return 0.0
    # B=1 per-token figure; fall back to dense weight_bytes when active is missing.
    active_b1 = int(active_weight_bytes) if active_weight_bytes and active_weight_bytes > 0 else int(weight_bytes)
    if active_b1 <= 0:
        return 0.0
    peak_flops_total = peak_tflops * 1e12 * max(target.num_gpus, 1)
    flops_per_token = 2.0 * active_b1 / float(weight_dtype_bytes)
    if flops_per_token <= 0:
        return 0.0
    return peak_flops_total / flops_per_token


@dataclass(frozen=True)
class RooflineBreakdown:
    """Decode roofline ceiling plus memory/compute side projections (PerfModel peak sums per-op max(t_mem,t_cmp), may differ from min(T_mem,T_cmp)). ``bound_kind`` ∈ {memory, compute, unknown} (unknown ⇒ peak 0)."""

    mem_tok_per_sec: float
    cmp_tok_per_sec: float
    peak_tok_per_sec: float
    bound_kind: str


_EMPTY_BREAKDOWN = RooflineBreakdown(0.0, 0.0, 0.0, "unknown")


def select_peak_and_bound(t_mem: float, t_cmp: float) -> tuple[float, str]:
    """Pick the dominant (lower) ceiling and its label from the memory- and compute-bound projections."""
    if t_mem <= 0 and t_cmp <= 0:
        return 0.0, "unknown"
    if t_cmp <= 0:
        return t_mem, "memory"
    if t_mem <= 0:
        return t_cmp, "compute"
    if t_cmp < t_mem:
        return t_cmp, "compute"
    return t_mem, "memory"


def _activation_kv_dtype_bytes(meta: ModelMeta) -> float:
    """Return the per-element byte size for activation/KV tensors."""
    return max(float(meta.weight_dtype_bytes or 2.0), 2.0)


# PerfModel per-op (bottom-up) roofline breakdown.

#: Sessions recorded before vendor peaks were used everywhere can carry the ``achievable`` convention.
_COMPUTE_PEAK_SOURCES = {
    "vendor": "the card's vendor dense peak",
    "unknown": "unavailable",
}


def resolve_compute_peak_provenance(target: ComputeTarget) -> dict[str, Any]:
    """Provenance for the compute-peak TFLOPS used by every compute ceiling."""
    tflops, convention = _compute_peak(target)
    return {
        "compute_peak_convention": convention,
        "compute_peak_tflops": tflops,
        "compute_peak_source": _COMPUTE_PEAK_SOURCES[convention],
    }


@_dc.dataclass(frozen=True)
class _MoeShape:
    """One MoE FFN forward: ``M`` tokens of width ``K`` routed to ``topk`` of ``num_experts`` experts of width ``N``."""

    M: int
    K: int
    N: int
    num_experts: int
    topk: int


def _fused_moe_flops(shape: _MoeShape) -> float:
    """FLOPs for one gated SwiGLU MoE forward (gate+up+down projections)."""
    M, K, N, topk = shape.M, shape.K, shape.N, shape.topk
    return 2.0 * M * K * N * topk * 2 + 2.0 * M * K * N * topk + M * K * (2 * topk - 1)


def _fused_moe_bytes(shape: _MoeShape, *, weight_bpe: float, act_bpe: float | None = None) -> float:
    """HBM bytes for one gated SwiGLU MoE forward using the coupon-collector active-expert count."""
    if act_bpe is None:
        act_bpe = weight_bpe
    M, K, N, num_experts, topk = shape.M, shape.K, shape.N, shape.num_experts, shape.topk
    e_active = num_experts * (1.0 - ((num_experts - topk) / num_experts) ** M)
    return (
        M * K * act_bpe  # input read
        + e_active * N * K * weight_bpe * 2  # gate + up weight reads
        + e_active * N * K * weight_bpe  # down weight reads
        + M * K * act_bpe  # output write
    )


@_dc.dataclass(frozen=True)
class OpBreakdown:
    """Per-operator roofline result from the PerfModel."""

    name: str
    flops: float  # total FLOPs across all layers
    bytes_moved: float  # total bytes across all layers
    ai: float  # arithmetic intensity = flops / bytes_moved
    time_s: float  # roofline time (s) across all layers
    bound: str  # "compute" | "memory"
    pct_time: float  # fraction of total forward time (0–1)


def _repeated_op_row(name: str, fl: float, by: float, rep: int, timing: tuple[float, str, float, float]) -> OpBreakdown:
    """The breakdown row for an op that runs ``rep`` times per forward, from one run's roofline timing."""
    t, side, _t_mem, _t_cmp = timing
    return OpBreakdown(
        name=name,
        flops=fl * rep,
        bytes_moved=by * rep,
        ai=(fl / by if by else 0.0),
        time_s=t * rep,
        bound=side,
        pct_time=0.0,  # filled after total is known
    )


@_dc.dataclass(frozen=True)
class PerfModelBreakdown:
    """Bottom-up per-op roofline breakdown via the PerfModel."""

    decode_tok_per_s: float
    prefill_tok_per_s: float
    decode_mem_tok_per_s: float
    decode_cmp_tok_per_s: float
    ops: list[OpBreakdown]
    bound_kind: str  # "compute" | "memory" | "unknown"
    hbm_bw_gbps: float
    peak_tflops: float


def _gemm_flops(*, M: int, N: int, K: int) -> float:
    """FLOPs for a bias-free matrix multiply (2*M*N*K)."""
    return 2.0 * M * N * K


def _gemm_bytes(
    *,
    M: int,
    N: int,
    K: int,
    weight_bpe: float,
    act_bpe: float | None = None,
) -> float:
    """HBM bytes for a bias-free matmul: read(act MK + weight KN) + write(act MN)."""
    a = act_bpe if act_bpe is not None else weight_bpe
    return M * K * a + K * N * weight_bpe + M * N * a


@_dc.dataclass(frozen=True)
class _SdpaShape:
    """One attention call: batch ``B``, query/KV lengths and head counts, and the QK / V head widths."""

    B: int
    N_Q: int
    H_Q: int
    N_KV: int
    H_KV: int
    d_h_qk: int
    d_h_v: int


def _sdpa_flops(shape: _SdpaShape, causal: bool) -> float:
    """FLOPs for scaled dot-product attention."""
    B, N_Q, H_Q, N_KV = shape.B, shape.N_Q, shape.H_Q, shape.N_KV
    flops_qk = B * H_Q * (2.0 * N_Q * N_KV * shape.d_h_qk)
    flops_pv = B * H_Q * (2.0 * N_Q * shape.d_h_v * N_KV)
    total = flops_qk + flops_pv
    if causal and N_Q == N_KV:
        total /= 2.0
    return total


def _sdpa_bytes(shape: _SdpaShape, bpe: float) -> float:
    """HBM bytes for SDPA: read Q, K, V + write output; causal masking skips compute, not reads."""
    s = shape
    elems = (
        s.B * s.N_Q * s.H_Q * s.d_h_qk  # Q read
        + s.B * s.N_KV * s.H_KV * s.d_h_qk  # K read
        + s.B * s.N_KV * s.H_KV * s.d_h_v  # V read
        + s.B * s.N_Q * s.H_Q * s.d_h_v  # output write
    )
    return float(elems) * bpe


def compute_roofline_from_perfmodel(
    *, meta: "ModelMeta", target: ComputeTarget, shape: DecodeShape
) -> "PerfModelBreakdown | None":
    """Bottom-up decode + prefill roofline using inlined GEMM/SDPA formulas."""
    n_gpus = max(target.num_gpus, 1)
    bw_gbps = _bandwidth_bytes_per_sec(target.card, n_gpus) / 1e9
    f_peak_tflops = _compute_peak(target)[0] * n_gpus
    if bw_gbps <= 0 or f_peak_tflops <= 0:
        return None
    bpe = float(meta.weight_dtype_bytes or 2.0)
    # Routed-expert weights may be a distinct precision (e.g. DeepSeek-V4 fp4 experts under fp8 attention); size the
    # MoE reads with it.
    expert_bpe = float(meta.expert_weight_dtype_bytes)
    # Activations (input/output) are at least bf16 even for quantized-weight models.
    act_bpe = _activation_kv_dtype_bytes(meta)

    hidden = meta.hidden_size
    ffn = meta.intermediate_size
    vocab = meta.vocab_size
    n_q_heads = meta.num_attention_heads
    n_kv_heads = meta.num_kv_heads
    hd = meta.head_dim or (hidden // n_q_heads if n_q_heads else 0)
    n_layers = meta.num_layers

    if not all((hidden, n_q_heads, n_kv_heads, hd, n_layers)):
        return None

    q_out = n_q_heads * hd
    kv_out = n_kv_heads * hd

    # Linear projections per layer: (name, K_in, N_out, repeat_per_forward).
    linears: list[tuple[str, int, int, int]] = [
        ("q_proj", hidden, q_out, n_layers),
        ("k_proj", hidden, kv_out, n_layers),
        ("v_proj", hidden, kv_out, n_layers),
        ("o_proj", q_out, hidden, n_layers),
    ]
    is_moe = meta.num_experts > 0 and meta.moe_intermediate_size > 0
    # A MoE checkpoint still runs a dense FFN in its ``first_k_dense_replace`` prefix, so the two are not mutually
    # exclusive: gate/up/down repeat over the dense layers and the MoE op over the MoE layers.
    if is_moe:
        n_moe_layers = meta.moe_layers or n_layers
        n_dense_ffn_layers = meta.dense_ffn_layers
    else:
        n_moe_layers = 0
        n_dense_ffn_layers = meta.dense_ffn_layers or n_layers
    if ffn and n_dense_ffn_layers > 0:
        linears += [
            ("gate_proj", hidden, ffn, n_dense_ffn_layers),
            ("up_proj", hidden, ffn, n_dense_ffn_layers),
            ("down_proj", ffn, hidden, n_dense_ffn_layers),
        ]
    if vocab:
        linears.append(("lm_head", hidden, vocab, 1))

    def _roofline_time(fl: float, by: float) -> tuple[float, str, float, float]:
        """Roofline time for one op given its FLOPs and byte traffic."""
        t_cmp = fl / (f_peak_tflops * 1e12)
        t_mem = by / (bw_gbps * 1e9)
        return max(t_cmp, t_mem), "compute" if t_cmp >= t_mem else "memory", t_mem, t_cmp

    def _forward(batch: int, s_q: int, s_kv: int) -> tuple[float, float, float, list[OpBreakdown]]:
        """Roofline-model one forward pass for the given shapes."""
        total_t = 0.0
        total_mem_t = 0.0
        total_cmp_t = 0.0
        op_rows: list[OpBreakdown] = []
        M = batch * s_q
        for name, K, N, rep in linears:
            fl = _gemm_flops(M=M, N=N, K=K)
            by = _gemm_bytes(M=M, N=N, K=K, weight_bpe=bpe, act_bpe=act_bpe)
            timing = _roofline_time(fl, by)
            t, _side, t_mem, t_cmp = timing
            total_t += t * rep
            total_mem_t += t_mem * rep
            total_cmp_t += t_cmp * rep
            op_rows.append(_repeated_op_row(name, fl, by, rep, timing))
        # MoE FFN: FusedMoE formula with batch-aware coupon E_active.
        if n_moe_layers > 0:
            # Latent-MoE decoders run the experts below the residual width.
            moe_hidden = meta.moe_hidden_size or hidden
            moe = _MoeShape(
                M=M, K=moe_hidden, N=meta.moe_intermediate_size, num_experts=meta.num_experts, topk=meta.experts_per_tok
            )
            fl_moe = _fused_moe_flops(moe)
            by_moe = _fused_moe_bytes(moe, weight_bpe=expert_bpe, act_bpe=act_bpe)
            timing_moe = _roofline_time(fl_moe, by_moe)
            t_moe, _side_moe, t_mem_moe, t_cmp_moe = timing_moe
            total_t += t_moe * n_moe_layers
            total_mem_t += t_mem_moe * n_moe_layers
            total_cmp_t += t_cmp_moe * n_moe_layers
            op_rows.append(_repeated_op_row("moe_fused", fl_moe, by_moe, n_moe_layers, timing_moe))
        # SDPA
        attn = _SdpaShape(B=batch, N_Q=s_q, H_Q=n_q_heads, N_KV=s_kv, H_KV=n_kv_heads, d_h_qk=hd, d_h_v=hd)
        fl_s = _sdpa_flops(attn, causal=s_q == s_kv)
        by_s = _sdpa_bytes(attn, act_bpe)
        timing_s = _roofline_time(fl_s, by_s)
        t_s, _side_s, t_mem_s, t_cmp_s = timing_s
        total_t += t_s * n_layers
        total_mem_t += t_mem_s * n_layers
        total_cmp_t += t_cmp_s * n_layers
        op_rows.append(_repeated_op_row("sdpa", fl_s, by_s, n_layers, timing_s))
        op_rows = [_dc.replace(op, pct_time=op.time_s / total_t) for op in op_rows]
        return total_t, total_mem_t, total_cmp_t, op_rows

    # Every guard above leaves positive sizes, bandwidth and peak, so every forward time below is positive.
    batch = max(shape.concurrency, 1)
    prefill_len = max(int(shape.isl), 1)
    t_dec, t_dec_mem, t_dec_cmp, ops_dec = _forward(batch, 1, max(int(shape.isl) + int(shape.osl) // 2, 1))
    t_pre, _, _, _ = _forward(1, prefill_len, prefill_len)
    return PerfModelBreakdown(
        decode_tok_per_s=batch / t_dec,
        prefill_tok_per_s=prefill_len / t_pre,
        decode_mem_tok_per_s=batch / t_dec_mem,
        decode_cmp_tok_per_s=batch / t_dec_cmp,
        ops=ops_dec,
        bound_kind="memory" if t_dec_mem >= t_dec_cmp else "compute",
        hbm_bw_gbps=bw_gbps,
        peak_tflops=f_peak_tflops,
    )
