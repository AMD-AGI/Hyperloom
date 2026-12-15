# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Analytic performance ceilings for the roofline snapshot."""

from __future__ import annotations

import dataclasses as _dc
from dataclasses import dataclass

from hyperloom_common.gpu_card import GpuCard
from hyperloom.roofline.roofline_model_meta import ModelMeta, active_bytes, load_model_meta


#: The other tags each precision is spelled as.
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


def _served_weight_bytes(meta: ModelMeta) -> float:
    """Bytes per weight the server reads with no quantization flag: the checkpoint's own dtype, at most bf16's two (a
    pre-quantized checkpoint keeps its own); bf16 when the checkpoint names none."""
    stored = float(meta.weight_dtype_bytes or 0.0)
    return min(stored, 2.0) if stored > 0 else 2.0


def _compute_tag_for_bytes(weight_bytes: float) -> str:
    """Map weight bytes-per-element to the precision the compute ceiling is resolved at."""
    if weight_bytes <= 0.5:
        return "fp4"
    if weight_bytes <= 1.0:
        return "fp8"
    if weight_bytes <= 2.0:
        return "bf16"
    return "fp32"


def apply_runtime_dtype(meta: ModelMeta, weight_dtype_bytes: float) -> ModelMeta:
    """Rescale the weights to ``weight_dtype_bytes`` per element; experts stored at a precision of their own keep it."""
    cfg_b = float(meta.weight_dtype_bytes or 0.0)
    rt_b = float(weight_dtype_bytes or 0.0)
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


def _compute_peak(target: ComputeTarget) -> float:
    """Per-GPU TFLOPS at the target's precision: the card's vendor peak, else ``0.0``."""
    precision = _PRECISION_TAGS.get(target.precision_tag.strip().lower())
    vendor = target.card.peak_tflops(precision) if precision is not None and target.card is not None else None
    return vendor or 0.0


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
    peak_tflops = _compute_peak(target)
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


def _lower_known(t_mem: float, t_cmp: float) -> float:
    """The lower of the memory- and compute-bound projections; one that could not be computed (0) never wins."""
    known = [side for side in (t_mem, t_cmp) if side > 0]
    return min(known) if known else 0.0


def _activation_kv_dtype_bytes(meta: ModelMeta) -> float:
    """Return the per-element byte size for activation/KV tensors."""
    return max(float(meta.weight_dtype_bytes or 2.0), 2.0)


def decode_ceiling_tok_per_sec(
    model_path: str, *, card: GpuCard | None, precision: str, tp: int, shape: DecodeShape
) -> float:
    """The decode output-throughput ceiling of the model at ``model_path`` served on ``tp`` of ``card`` at ``shape``;
    ``0.0`` without the card's memory bandwidth or a readable checkpoint."""
    # Without the memory side, the compute side alone would pass a memory-bound run off as compute-bound.
    if card is None or not card.memory_bandwidth_gbps:
        return 0.0
    meta = load_model_meta(model_path, precision_hint=precision)
    if meta is None:
        return 0.0
    weight_bytes = _served_weight_bytes(meta)
    meta = apply_runtime_dtype(meta, weight_bytes)
    target = ComputeTarget(card=card, num_gpus=tp, precision_tag=_compute_tag_for_bytes(weight_bytes))
    mem = compute_theoretical_peak_output_tok_per_sec(
        meta,
        shape,
        card=target.card,
        num_gpus=target.num_gpus,
        kv_dtype_bytes=_activation_kv_dtype_bytes(meta),
    )
    cmp = compute_compute_bound_ceiling_tok_per_sec(
        target,
        active_weight_bytes=meta.active_weight_bytes,
        weight_bytes=meta.weight_bytes,
        weight_dtype_bytes=meta.weight_dtype_bytes,
    )
    # Prefer the bottom-up PerfModel peak; legacy is the fallback.
    return perfmodel_decode_tok_per_sec(meta=meta, target=target, shape=shape) or _lower_known(mem, cmp)


# PerfModel per-op (bottom-up) roofline breakdown.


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


def perfmodel_decode_tok_per_sec(*, meta: ModelMeta, target: ComputeTarget, shape: DecodeShape) -> float:
    """Bottom-up decode roofline using inlined GEMM/SDPA/MoE formulas: each op takes the slower of its memory and compute
    time; ``0.0`` when the card has no bandwidth or compute peak or the config lacks an attention size."""
    n_gpus = max(target.num_gpus, 1)
    bw_gbps = _bandwidth_bytes_per_sec(target.card, n_gpus) / 1e9
    f_peak_tflops = _compute_peak(target) * n_gpus
    if bw_gbps <= 0 or f_peak_tflops <= 0:
        return 0.0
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
        return 0.0

    q_out = n_q_heads * hd
    kv_out = n_kv_heads * hd

    # Linear projections per forward: (K_in, N_out, repeat_per_forward) of q, k, v and o.
    linears: list[tuple[int, int, int]] = [
        (hidden, q_out, n_layers),
        (hidden, kv_out, n_layers),
        (hidden, kv_out, n_layers),
        (q_out, hidden, n_layers),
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
        # gate, up and down.
        linears += [
            (hidden, ffn, n_dense_ffn_layers),
            (hidden, ffn, n_dense_ffn_layers),
            (ffn, hidden, n_dense_ffn_layers),
        ]
    if vocab:
        linears.append((hidden, vocab, 1))  # lm_head

    def _seconds(flops: float, bytes_moved: float) -> float:
        """Roofline time of one op: the slower of its compute and its memory traffic."""
        return max(flops / (f_peak_tflops * 1e12), bytes_moved / (bw_gbps * 1e9))

    # One decode step of ``batch`` sequences, each attending over the average KV length (isl + half of osl).
    batch = max(shape.concurrency, 1)
    s_kv = max(int(shape.isl) + int(shape.osl) // 2, 1)
    step = sum(
        _seconds(_gemm_flops(M=batch, N=N, K=K), _gemm_bytes(M=batch, N=N, K=K, weight_bpe=bpe, act_bpe=act_bpe)) * rep
        for K, N, rep in linears
    )
    # MoE FFN: FusedMoE formula with batch-aware coupon E_active.
    if n_moe_layers > 0:
        # Latent-MoE decoders run the experts below the residual width.
        moe_hidden = meta.moe_hidden_size or hidden
        moe = _MoeShape(
            M=batch, K=moe_hidden, N=meta.moe_intermediate_size, num_experts=meta.num_experts, topk=meta.experts_per_tok
        )
        moe_bytes = _fused_moe_bytes(moe, weight_bpe=expert_bpe, act_bpe=act_bpe)
        step += _seconds(_fused_moe_flops(moe), moe_bytes) * n_moe_layers
    attn = _SdpaShape(B=batch, N_Q=1, H_Q=n_q_heads, N_KV=s_kv, H_KV=n_kv_heads, d_h_qk=hd, d_h_v=hd)
    step += _seconds(_sdpa_flops(attn, causal=s_kv == 1), _sdpa_bytes(attn, act_bpe)) * n_layers
    # Every guard above leaves positive sizes, bandwidth and peak, so the step time is positive.
    return batch / step
